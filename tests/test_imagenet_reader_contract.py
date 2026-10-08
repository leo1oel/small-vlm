"""Same-label experiment: real native routing, no label leakage, live gradients."""

import copy
import json

import pytest
import torch
from imagenet_reader_contract import ClassReader, Samples, TorchCheckpointTrainer, collate
from PIL import Image
from test_caption_structure import tiny_model


def batch():
    torch.manual_seed(81)
    return dict(
        pixel_patches=torch.randn(2, 4, 48),
        teacher_patches=torch.randn(2, 4, 48),
        pixel_attention_mask=torch.ones(2, 4, dtype=torch.bool),
        spatial_shapes=torch.tensor([[2, 2], [2, 2]]),
        image_position_ids=torch.tensor([[[0, 0], [1, 0], [0, 1], [1, 1]]]).repeat(2, 1, 1),
        labels=torch.tensor([7, 911]),
    )


@pytest.mark.parametrize("arm", ["native", "conditional", "probe"])
def test_labels_never_enter_backbone_and_gradients_reach_expected_path(arm):
    mode = "conditional_image_reader" if arm == "conditional" else "none"
    model = ClassReader(tiny_model(source_routed_attention_mode=mode), arm, 10, 42).train()
    values = batch()
    first = model(**values)
    other = model(**{**values, "labels": torch.tensor([102, 64])})
    torch.testing.assert_close(first.logits, other.logits, rtol=0, atol=0)
    expected = -first.logits.log_softmax(-1)[torch.arange(2), values["labels"]].mean()
    torch.testing.assert_close(first.loss, expected)
    first.loss.backward()
    assert model.classifier.weight.grad.abs().sum() > 0
    gradients = {n: p.grad for n, p in model.backbone.named_parameters()}
    if arm == "probe":
        assert not model.backbone.training
        assert all(g is None for g in gradients.values())
        assert model.pool.k.weight.grad.abs().sum() > 0
    else:
        assert any(g is not None and g.abs().sum() > 0 for g in gradients.values())
        if arm == "conditional":
            assert any(
                g is not None and g.abs().sum() > 0
                for n, g in gradients.items()
                if "conditional_image_o_proj" in n
            )


@pytest.mark.parametrize("mode", ["none", "conditional_image_reader"])
def test_identical_heads_and_text_query_readout(mode):
    backbone = tiny_model(source_routed_attention_mode=mode)
    native = ClassReader(backbone, "native" if mode == "none" else "conditional", 10, 42).eval()
    probe = ClassReader(copy.deepcopy(backbone), "probe", 10, 42).eval()
    torch.testing.assert_close(native.classifier.weight, probe.classifier.weight, rtol=0, atol=0)
    values = batch()
    actual = native(**values)
    actual.loss.backward()
    gradients = {n: p.grad.clone() for n, p in native.named_parameters() if p.grad is not None}
    native.zero_grad(set_to_none=True)
    # Independent public VLM forward, rather than the diagnostic backbone runner.
    output = backbone(
        input_ids=torch.tensor([[-200, 10], [-200, 10]]),
        attention_mask=torch.ones(2, 2, dtype=torch.long),
        images=list(values["pixel_patches"]),
        image_position_ids=list(values["image_position_ids"]),
        use_cache=False,
        output_hidden_states=True,
    )
    expected = output.hidden_states[-1][:, -1] @ native.classifier.weight.T
    (-expected.log_softmax(-1)[torch.arange(2), values["labels"]].mean()).backward()
    for name, parameter in native.named_parameters():
        assert (name in gradients) == (parameter.grad is not None), name
        if name in gradients:
            torch.testing.assert_close(
                gradients[name], parameter.grad, atol=2e-6, rtol=2e-5, msg=name
            )
    actual = actual.logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert not torch.equal(actual[0], actual[1])


def test_crop_is_reproducible_and_collation_shared(tmp_path):
    import numpy as np

    path = tmp_path / "image.png"
    Image.fromarray(np.random.default_rng(2).integers(0, 256, (300, 400, 3), dtype=np.uint8)).save(
        path
    )
    data = Samples([(path, 19)], 42, True)
    first = data[0]
    torch.rand(513)
    second = data[0]
    assert torch.equal(first["pixels"], second["pixels"])
    result = collate([first, second])
    assert result["labels"].tolist() == [19, 19]
    assert torch.equal(result["pixel_patches"][0], result["pixel_patches"][1])
    assert torch.isfinite(result["teacher_patches"]).all()
    gray = Samples([(path, 19)], 42, False, "gray")[0]
    assert gray["labels"] == 19
    torch.testing.assert_close(gray["pixels"], torch.full_like(gray["pixels"], 128 / 255))


def test_donors_change_class_without_changing_target_or_pairing_across_seeds():
    rows = [("a", 7), ("b", 7), ("c", 18), ("d", 219)]
    first = Samples(rows, 42, False, "donor")
    second = Samples(rows, 43, False, "donor")
    assert first.rows == rows and first.image_rows == second.image_rows
    assert all(a[1] != b[1] for a, b in zip(first.rows, first.image_rows, strict=True))


def test_optimizer_layout_rejects_same_shape_parameter_swap(tmp_path):
    trainer = object.__new__(TorchCheckpointTrainer)
    trainer.model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    parameters = list(trainer.model.parameters())
    trainer.optimizer = torch.optim.AdamW(parameters)
    (tmp_path / "optimizer-layout.json").write_text(json.dumps(trainer.optimizer_layout()))
    trainer.optimizer = torch.optim.AdamW(parameters[2:] + parameters[:2])
    with pytest.raises(RuntimeError, match="parameter order"):
        trainer._load_optimizer_and_scheduler(str(tmp_path))
