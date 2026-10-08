from itertools import islice

import torch
from test_vision_lora import _tiny_vlm_config_kwargs

from vlm.data.joint_caption_distill import ResumableImageSampler, image_only_batch
from vlm.models import get_dynamic_vlm
from vlm.models.visual_distill import siglip2_distill_loss_sums


def test_image_sampler_resume_crosses_epoch_without_prefetch_drift():
    for rank in range(4):
        full = list(islice(ResumableImageSampler(17, rank, 4, 42), 24))
        resumed = list(islice(ResumableImageSampler(17, rank, 4, 42, 7), 17))
        assert full[7:] == resumed


def test_image_only_batch_has_no_caption_and_keeps_grid():
    row = dict(
        pixel_patches=torch.rand(4, 768),
        pixel_attention_mask=torch.tensor([1, 1, 0, 0]),
        image_position_ids=torch.tensor([[0, 0], [1, 0], [0, 0], [0, 0]]),
    )
    batch = image_only_batch([row, row])
    assert batch["input_ids"].tolist() == [[-200], [-200]]
    assert (batch["labels"] == -100).all()
    assert batch["images"][0].shape == (2, 768)
    assert batch["image_position_ids"][1].tolist() == [[0, 0], [1, 0]]


def test_native_layerwise_matches_fixed_stage1_formula(tmp_path):
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(
        num_hidden_layers=28,
        layer_types=["full_attention"] * 28,
        visual_distill=True,
        visual_distill_method="siglip2_final",
        visual_distill_teacher_dim=3,
        visual_distill_native_stage1_recipe=True,
        visual_distill_native_layerwise_weight=0.2,
    )
    model = cls(config_cls(**kwargs))
    raw = torch.rand(2, 768)
    target = (raw * 2 - 1)[None, :, :3]

    class Teacher:
        def align_to(self, *args):
            pass

        def encode_naflex_with_blocks(self, *args):
            return target, tuple(target * (i + 1) / 27 for i in range(27))

    model._distill_teacher = [Teacher()]
    hidden = torch.randn(1, 3, 32, requires_grad=True)
    captured = {i: torch.randn_like(hidden, requires_grad=True) for i in range(1, 28)}
    loss, comps = model.compute_distill_loss(
        captured, hidden, torch.tensor([[0, 0, -1]]), [raw], [torch.tensor([[0, 0], [1, 0]])]
    )

    def objective(prediction, reference):
        s = siglip2_distill_loss_sums(prediction, reference, beta=0.001, amplitude_loss="smooth_l1")
        return (
            0.1 * s["amplitude_sum"] / s["amplitude_count"]
            + 0.9 * s["direction_sum"] / s["direction_count"]
        )

    expected = objective(model.visual_distill_head.proj(hidden[:, :2]), target)
    expected += (
        0.2
        * sum(
            objective(
                model.visual_distill_head.layerwise_projection(captured[i][:, :2]), target * i / 27
            )
            for i in range(1, 28)
        )
        / 27
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(
        h.grad[:, :2].abs().sum() > 0 and h.grad[:, 2:].abs().sum() == 0 for h in captured.values()
    )
    empty, empty_comps = model.compute_distill_loss({}, hidden, None, None, None)
    assert empty == 0 and comps.keys() == empty_comps.keys()
    model.save_pretrained(tmp_path)
    loaded = cls.from_pretrained(tmp_path)
    assert loaded.visual_distill_head.layers == list(range(1, 28))
    torch.testing.assert_close(
        loaded.visual_distill_head.layerwise_projection[1].weight,
        model.visual_distill_head.layerwise_projection[1].weight,
    )
