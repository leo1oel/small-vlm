from types import SimpleNamespace

import torch
from PIL import Image
from torch import nn
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from vlm.data.energon_dataset import prepare_vision_distill_image
from vlm.models.vision_distill_student import VisionDistillStudent, native_trunk_state_dict
from vlm.train.vision_distill_trainer import (
    VISION_DISTILL_MANIFEST,
    VisionDistillTrainer,
    ddp_counted_loss,
    render_feature_visualizations,
    validate_vision_distill_manifest,
    vision_distill_optimizer_groups,
)


def test_reference_loss_sums() -> None:
    student = torch.tensor([[[0.0, 2.0], [1.0, 0.0]]])
    teacher = torch.tensor([[[1.0, 2.0], [0.0, 1.0]]])
    got = VisionDistillStudent.loss_sums(student, teacher, beta=0.001)
    expected = torch.nn.functional.smooth_l1_loss(student, teacher, beta=0.001, reduction="sum")
    assert torch.equal(got["amplitude_sum"], expected)
    assert got["amplitude_count"].item() == 4
    assert got["direction_count"].item() == 2


def test_shared_vision_distill_preprocessing_is_deterministic_and_aligned() -> None:
    image = Image.new("RGB", (320, 240), color=(255, 128, 0))
    first = prepare_vision_distill_image(image)
    second = prepare_vision_distill_image(image)
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert first["pixel_patches"].shape == (196, 768)
    assert first["teacher_images"].shape == (3, 224, 224)
    assert first["image_position_ids"].shape == (196, 2)
    reconstructed = (
        first["pixel_patches"]
        .reshape(14, 14, 16, 16, 3)
        .permute(0, 2, 1, 3, 4)
        .reshape(224, 224, 3)
        .permute(2, 0, 1)
    )
    assert torch.equal(reconstructed, first["teacher_images"])


def test_direction_loss_has_bounded_gradient_at_zero_student() -> None:
    student = torch.zeros(2, 196, 768, requires_grad=True)
    teacher = torch.randn_like(student)
    sums = VisionDistillStudent.loss_sums(student, teacher)
    loss = sums["direction_sum"] / sums["direction_count"]
    loss.backward()
    assert torch.isfinite(student.grad).all()
    assert student.grad.abs().max() < 1.0


def test_fixed_teacher_normalization_is_applied_before_loss(monkeypatch) -> None:
    mean = torch.tensor([1.0, -2.0])
    std = torch.tensor([2.0, 4.0])
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=2,
        num_source_layers=1,
        teacher_mean=mean,
        teacher_std=std,
    )
    monkeypatch.setattr(model, "_encode", lambda patches, positions: torch.zeros(1, 196, 1024))
    with torch.no_grad():
        model.distill_projection.weight.zero_()
        model.distill_projection.bias.zero_()
    raw = torch.empty(1, 196, 2)
    raw[..., 0] = 3.0
    raw[..., 1] = 2.0
    output = model(torch.zeros(1, 196, 768), teacher_targets=raw)
    assert torch.equal(output.teacher_hidden_states, torch.ones_like(raw))


def test_teacher_normalization_requires_valid_paired_statistics() -> None:
    config = _qwen_config(1)
    try:
        VisionDistillStudent(
            config, teacher_dim=2, num_source_layers=1, teacher_mean=torch.zeros(2)
        )
    except ValueError as error:
        assert "provided together" in str(error)
    else:
        raise AssertionError("unpaired teacher statistics were accepted")
    try:
        VisionDistillStudent(
            config,
            teacher_dim=2,
            num_source_layers=1,
            teacher_mean=torch.zeros(2),
            teacher_std=torch.tensor([1.0, 0.0]),
        )
    except ValueError as error:
        assert "strictly positive" in str(error)
    else:
        raise AssertionError("zero teacher standard deviation was accepted")


def test_feature_visualization_uses_shared_student_teacher_frame() -> None:
    torch.manual_seed(3)
    teacher = torch.randn(2, 196, 8)
    images = torch.rand(2, 3, 224, 224)
    center = teacher.flatten(0, 1).mean(0)
    basis = torch.linalg.svd(teacher.flatten(0, 1) - center, full_matrices=False)[2][:3].T
    scale = ((teacher.flatten(0, 1) - center) @ basis).std(0)
    rendered = render_feature_visualizations(teacher.clone(), teacher, images, center, basis, scale)
    assert rendered["student_rgb"].shape == (2, 224, 224, 3)
    assert rendered["student_rgb"].dtype == torch.uint8
    assert rendered["patch_cosine"].shape == (2, 224, 224, 3)
    assert rendered["norm_log_ratio"].shape == (2, 224, 224, 3)
    assert rendered["relative_error"].shape == (2, 224, 224, 3)
    assert torch.equal(rendered["student_rgb"], rendered["teacher_rgb"])
    assert torch.equal(rendered["relative_error"], torch.zeros_like(rendered["relative_error"]))
    assert torch.allclose(rendered["cosine_values"], torch.ones(2, 196), atol=1.0e-6)


def test_unequal_count_ddp_correction() -> None:
    # Rank sums 2 and 12 over counts 1 and 3: after DDP's gradient average,
    # world*local/global_count gives the global derivative (2+12)/4.
    count = torch.tensor(4.0)
    rank_losses = [ddp_counted_loss(torch.tensor(x), count, 2) for x in (2.0, 12.0)]
    assert torch.stack(rank_losses).mean().item() == 3.5


def test_unequal_gradient_accumulation_uses_one_window_denominator() -> None:
    # Two microbatches contribute sums 2 and 12 over counts 1 and 3. Trainer
    # sums these window-normalized losses without another grad-accum division.
    count = torch.tensor(4.0)
    losses = [ddp_counted_loss(torch.tensor(x), count, 1) for x in (2.0, 12.0)]
    assert torch.stack(losses).sum().item() == 3.5


def test_accumulation_window_counts_flattened_images() -> None:
    batches = [
        {"pixel_patches": torch.empty(2, 196, 768)},
        {"pixel_patches": torch.empty(3, 196, 768)},
    ]
    count = VisionDistillTrainer._get_num_items_in_batch(object(), batches, torch.device("cpu"))
    assert count.item() == 5


def test_resume_manifest_rejects_changed_objective(tmp_path) -> None:
    expected = {"source": "qwen", "direction_weight": 1.0}
    path = tmp_path / VISION_DISTILL_MANIFEST
    path.write_text('{"direction_weight": 1.0, "source": "qwen"}')
    validate_vision_distill_manifest(str(tmp_path), expected)
    path.write_text('{"direction_weight": 0.5, "source": "qwen"}')
    try:
        validate_vision_distill_manifest(str(tmp_path), expected)
    except ValueError as error:
        assert "direction_weight" in str(error)
    else:
        raise AssertionError("changed resume objective was accepted")


class _TinyStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(2, 2), nn.LayerNorm(2))
        self.patch_projection = nn.Linear(2, 2)
        self.distill_projection = nn.Linear(2, 2)


def test_optimizer_groups_complete_and_nonoverlapping() -> None:
    model = _TinyStudent()
    args = SimpleNamespace(
        language_model_lr=1e-4,
        language_model_wd=0.1,
        connector_lr=2e-4,
        connector_wd=0.2,
    )
    groups = vision_distill_optimizer_groups(model, args)
    grouped = [parameter for group in groups for parameter in group["params"]]
    assert len(grouped) == len({id(parameter) for parameter in grouped})
    assert {id(parameter) for parameter in grouped} == {id(p) for p in model.parameters()}
    connector_ids = {
        id(parameter)
        for name, parameter in model.named_parameters()
        if name.startswith(("patch_projection.", "distill_projection."))
    }
    for group in groups:
        if any(id(parameter) in connector_ids for parameter in group["params"]):
            assert group["lr"] == 2e-4


def _qwen_config(num_layers: int) -> Qwen3Config:
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=1024,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=512,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    return config


def test_student_contract_is_twelve_layers_without_vocabulary_parameters() -> None:
    model = VisionDistillStudent(_qwen_config(12), teacher_dim=16)
    keys = set(model.state_dict())
    assert len(model.model.layers) == 12
    assert not any("embed_tokens" in key or "lm_head" in key for key in keys)
    assert "model.layers.11.self_attn.q_proj.weight" in keys
    assert "model.norm.weight" in keys
    assert model.patch_projection.weight.shape == (1024, 768)
    assert torch.count_nonzero(model.patch_projection.bias) == 1024
    exported = native_trunk_state_dict(model)
    assert exported
    assert all(key.startswith("model.layers.") for key in exported)
    assert "model.norm.weight" not in exported


def test_random_qwen_trunk_initialization_matches_qwen_scale(monkeypatch) -> None:
    config = _qwen_config(1)
    config.initializer_range = 0.02
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=16,
        num_source_layers=1,
        attn_implementation="eager",
        random_init=True,
    )
    q_proj = model.model.layers[0].self_attn.q_proj
    assert abs(float(q_proj.weight.detach().std()) - 0.02) < 0.001
    assert q_proj.bias is None or torch.count_nonzero(q_proj.bias) == 0
    assert torch.equal(model.model.norm.weight, torch.ones_like(model.model.norm.weight))
    assert model.config.vision_distill_random_init is True


def test_student_is_bidirectional_uses_explicit_mrope_and_backpropagates() -> None:
    torch.manual_seed(7)
    model = VisionDistillStudent(_qwen_config(1), teacher_dim=16, num_source_layers=1).eval()
    assert model.model.layers[0].self_attn.is_causal is False

    captured = []
    original_forward = model.model.rotary_emb.forward

    def capture_mrope(hidden, position_ids):
        captured.append(model.model.rotary_emb._mrope_positions.clone())
        return original_forward(hidden, position_ids)

    model.model.rotary_emb.forward = capture_mrope
    patches = torch.randn(1, 196, 768)
    xy = torch.stack((torch.arange(196) % 14, torch.arange(196) // 14), dim=-1)[None]
    with torch.no_grad():
        before = model._encode(patches, xy)
        changed = patches.clone()
        changed[:, -1] += 1.0
        after = model._encode(changed, xy)
    # A causal decoder cannot propagate a change at token 195 to token 0.
    assert not torch.equal(before[:, 0], after[:, 0])
    positions = captured[0]
    assert torch.equal(positions[0], torch.zeros_like(positions[0]))
    assert torch.equal(positions[1], xy[..., 1])
    assert torch.equal(positions[2], xy[..., 0])
    assert model.model.rotary_emb._mrope_positions is None

    model.train()
    output = model(patches, xy, teacher_targets=torch.randn(1, 196, 16))
    assert output.hidden_states.shape == (1, 196, 16)
    assert output.teacher_hidden_states.shape == (1, 196, 16)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert torch.isfinite(model.patch_projection.weight.grad).all()


def test_teacher_is_chunked_before_student_autograd_graph(monkeypatch) -> None:
    events = []

    class FakeTeacher:
        def align_to(self, device, dtype) -> None:
            events.append(("align", device, dtype))

        def encode(self, images):
            events.append(("teacher", len(images)))
            return {"grid": torch.zeros(len(images), 14, 14, 16)}

    model = VisionDistillStudent(
        _qwen_config(1), teacher=FakeTeacher(), teacher_dim=16, num_source_layers=1
    ).eval()
    original_encode = model._encode

    def record_student(*args, **kwargs):
        events.append(("student", len(args[0])))
        return original_encode(*args, **kwargs)

    monkeypatch.setattr("vlm.models.vision_distill_student.TEACHER_MICROBATCH_SIZE", 2)
    monkeypatch.setattr(model, "_encode", record_student)
    output = model(
        torch.randn(3, 196, 768),
        teacher_images=torch.randn(3, 3, 224, 224),
    )
    assert output.hidden_states.shape == (3, 196, 16)
    assert [event[0] for event in events] == ["align", "teacher", "teacher", "student"]
    assert [event[1] for event in events[1:3]] == [2, 1]
