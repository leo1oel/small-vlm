from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config

from vlm.models.vision_distill_student import VisionDistillStudent
from vlm.train.vision_distill_trainer import VisionDistillTrainer


def student(**kwargs):
    torch.manual_seed(42)
    cfg = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=28,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=16,
    )
    cfg._attn_implementation = "sdpa"
    return VisionDistillStudent(
        cfg,
        teacher_dim=8,
        num_source_layers=28,
        arm="E",
        layerwise_weight=0.2,
        amplitude_weight=0.1,
        direction_weight=0.9,
        **kwargs,
    )


def batch():
    torch.manual_seed(13)
    return dict(
        pixel_patches=torch.randn(1, 3, 768),
        mrope_coords=torch.tensor([[[0, 0], [1, 0], [0, 0]]]),
        pixel_attention_mask=torch.tensor([[True, True, False]]),
        teacher_targets=torch.randn(1, 3, 8),
        teacher_block_targets=tuple(torch.randn(1, 3, 8) for _ in range(27)),
    )


def trainer_loss(model, inputs):
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(unwrap_model=lambda m: m),
        state=SimpleNamespace(global_step=0),
        args=SimpleNamespace(world_size=1),
        _maybe_capture_feature_snapshot=lambda *_: None,
        _global_images_in_accumulation=None,
        _local_samples=0,
        _cumulative_local_samples=0,
        _component_accumulator={},
    )
    return VisionDistillTrainer.compute_loss(trainer, model, inputs)


def feature_loss(pred, target, mask):
    a, b = pred[mask].float(), target[mask].float()
    return (
        0.1 * F.smooth_l1_loss(a, b, beta=0.001)
        + 0.9 * (1 - F.cosine_similarity(a, b, dim=-1, eps=1e-3)).mean()
    )


@pytest.mark.parametrize(
    "final_weight,target", [(1.0, "matched_blocks"), (0.0, "matched_blocks"), (1.0, "final")]
)
def test_exact_layer_target_objective_and_ddp_reconstruction(final_weight, target):
    torch.set_num_threads(1)
    model = student(final_loss_weight=final_weight, layerwise_target=target)
    inputs = batch()
    mask = inputs["pixel_attention_mask"]
    hidden, blocks = model._encode(
        inputs["pixel_patches"], inputs["mrope_coords"], mask, None, return_intermediates=True
    )
    final = feature_loss(model.distill_projection(hidden), inputs["teacher_targets"], mask)
    intermediate = torch.stack(
        [
            feature_loss(
                model.layerwise_projection(block),
                inputs["teacher_targets"]
                if target == "final"
                else inputs["teacher_block_targets"][i],
                mask,
            )
            for i, block in enumerate(blocks[:27])
        ]
    ).mean()
    expected = final_weight * final + 0.2 * intermediate
    torch.testing.assert_close(model(**inputs).loss, expected)
    actual = trainer_loss(model, inputs)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert model.model.layers[0].self_attn.v_proj.proj_visual.weight.grad is not None
    if final_weight == 0:
        assert not any(p.requires_grad for p in model.model.layers[27].parameters())
        assert model.distill_projection.weight.grad is None
        # Changing only final supervision cannot affect the optimized loss.
        changed = {**inputs, "teacher_targets": -3 * inputs["teacher_targets"]}
        torch.testing.assert_close(trainer_loss(model, changed), actual)
    if target == "final":
        # Wrong implementation still using teacher blocks fails this check.
        changed = {
            **inputs,
            "teacher_block_targets": tuple(-9 * x for x in inputs["teacher_block_targets"]),
        }
        torch.testing.assert_close(trainer_loss(model, changed), actual)


def test_disabled_objective_and_incompatible_mapping_are_rejected():
    with pytest.raises(ValueError, match="intermediate-only"):
        student(final_loss_weight=0, layerwise_alignment="monotone_latent")
    with pytest.raises(ValueError, match="positive fixed"):
        student(layerwise_target="final", layerwise_alignment="monotone_latent")
