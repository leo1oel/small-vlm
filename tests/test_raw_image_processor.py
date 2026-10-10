"""Tests for the encoder-free RawImageProcessor (gemma4_unified-style).

The three budget examples are the canonical fixtures from the pipeline
walkthrough (exp/gemma4_image_pipeline.html): they pin the resize math to
gemma4_unified's reference behavior.
"""

import importlib.util
import json
import pathlib

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
PIL_Image = pytest.importorskip("PIL.Image")


def _load_module():
    """Import the processor module, tolerating partial environments.

    The normal package import (`vlm.models.image_processing_raw`) runs
    `vlm/__init__.py`, which pulls in hydra/deepspeed-era dependencies. The
    processor itself only needs torch/numpy/PIL/transformers, so in slim test
    environments we load it directly by file path instead.
    """
    try:
        from vlm.models import image_processing_raw

        return image_processing_raw
    except ModuleNotFoundError:
        path = (
            pathlib.Path(__file__).resolve().parent.parent
            / "src/vlm/models/image_processing_raw.py"
        )
        spec = importlib.util.spec_from_file_location("image_processing_raw", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


_m = _load_module()
RawImageProcessor = _m.RawImageProcessor
convert_image_to_patches = _m.convert_image_to_patches
get_aspect_ratio_preserving_size = _m.get_aspect_ratio_preserving_size
prepare_siglip2_naflex_image = _m.prepare_siglip2_naflex_image


# (width, height, budget) -> (target_w, target_h, expected_tokens)
BUDGET_EXAMPLES = [
    (800, 600, 280, 912, 672, 266),  # 4:3 — upscaled to fill budget
    (200, 150, 280, 912, 672, 266),  # same aspect, tiny image -> same output
    (1600, 100, 280, 3168, 192, 264),  # 16:1 extreme strip
]


@pytest.mark.parametrize("width,height,budget,exp_w,exp_h,exp_tokens", BUDGET_EXAMPLES)
def test_budget_examples(
    width: int, height: int, budget: int, exp_w: int, exp_h: int, exp_tokens: int
):
    proc = RawImageProcessor(patch_size=16, pooling_kernel_size=3, max_soft_tokens=budget)
    target_h, target_w = proc.get_target_size(height, width)
    assert (target_w, target_h) == (exp_w, exp_h)
    assert proc.get_num_patches(height, width) == exp_tokens
    assert exp_tokens <= budget


def test_end_to_end_shapes_and_positions():
    proc = RawImageProcessor(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280)
    image = PIL_Image.new("RGB", (800, 600), color=(255, 0, 0))
    out = proc.preprocess(image)

    patches = out["pixel_values"][0]
    positions = out["image_position_ids"][0]
    assert patches.shape == (266, 48 * 48 * 3)
    assert positions.shape == (266, 2)
    assert out["num_patches_per_image"][0] == 266

    # Row-major (x, y): grid is 19 wide x 14 tall
    assert positions[0].tolist() == [0, 0]
    assert positions[1].tolist() == [1, 0]  # x advances first
    assert positions[19].tolist() == [0, 1]  # new row
    assert positions[:, 0].max().item() == 18
    assert positions[:, 1].max().item() == 13

    # Rescale-only by default: red pixels -> R channel 1.0, G/B 0.0
    assert torch.isclose(patches.max(), torch.tensor(1.0))
    assert patches.min().item() >= 0.0


def test_patch_content_matches_manual_slice():
    """First patch must equal the top-left 48x48 block flattened (rows, cols, C)."""
    proc = RawImageProcessor(max_soft_tokens=280)
    rng = np.random.default_rng(0)
    array = rng.integers(0, 256, size=(672, 912, 3), dtype=np.uint8)
    image = PIL_Image.fromarray(array)  # already budget-shaped: no resize change
    out = proc.preprocess(image)

    expected = torch.from_numpy(array[:48, :48, :].astype(np.float32) / 255.0).reshape(-1)
    assert torch.allclose(out["pixel_values"][0][0], expected)


def test_direct_cut_equals_teacher_merge_layout():
    """Deviation-3 guarantee: cutting model patches directly == gemma4's
    teacher-patchify + k×k merge, for the flattened element order."""
    k, ps = 3, 16
    side = k * ps
    tensor = torch.arange(3 * side * side, dtype=torch.float32).reshape(3, side, side)

    direct = convert_image_to_patches(tensor, side)  # (1, 6912)

    teacher = convert_image_to_patches(tensor, ps)  # (9, 768)
    # gemma4 merge layout: (y_k, ps_h, x_k, ps_w, c) flatten (see patches_merge L188-194)
    merged = teacher.reshape(k, k, ps, ps, 3).permute(0, 2, 1, 3, 4).reshape(1, -1)
    assert torch.equal(direct, merged)


def test_variable_aspect_batch():
    proc = RawImageProcessor(max_soft_tokens=280)
    images = [PIL_Image.new("RGB", (800, 600)), PIL_Image.new("RGB", (1600, 100))]
    out = proc.preprocess(images)
    assert out["num_patches_per_image"] == [266, 264]
    assert out["pixel_values"][0].shape[0] != out["pixel_values"][1].shape[0]


@pytest.mark.parametrize(
    "size,expected_shape", [((1200, 800), [13, 19]), ((300, 400), [18, 14])]
)
def test_patch16_dynamic_raw_processor_matches_siglip2_naflex_geometry_and_order(
    size, expected_shape
):
    image = PIL_Image.new("RGB", size, color=(12, 34, 56))
    shared = prepare_siglip2_naflex_image(image, 256)
    proc = RawImageProcessor(patch_size=16, pooling_kernel_size=1, max_soft_tokens=256)
    output = proc.preprocess(image)
    valid = shared["pixel_attention_mask"]
    assert shared["spatial_shapes"].tolist() == expected_shape
    assert proc.get_target_size(size[1], size[0]) == (
        expected_shape[0] * 16,
        expected_shape[1] * 16,
    )
    assert proc.get_num_patches(size[1], size[0]) == int(valid.sum())
    assert torch.equal(output["pixel_values"][0], shared["pixel_patches"][valid])
    assert torch.equal(output["image_position_ids"][0], shared["image_position_ids"][valid])


@pytest.mark.parametrize("size", [(100, 100), (160, 80), (80, 160)])
def test_explicit_resize_protocols_have_pinned_dynamic_geometry(size):
    naflex = RawImageProcessor(
        patch_size=16, pooling_kernel_size=1, max_soft_tokens=196
    )
    legacy = RawImageProcessor(
        patch_size=16,
        pooling_kernel_size=1,
        max_soft_tokens=196,
        resize_protocol=RawImageProcessor.LEGACY_RESIZE,
    )
    h, w = size[1], size[0]
    if size == (100, 100):
        assert legacy.get_num_patches(h, w) == 169
        assert naflex.get_num_patches(h, w) == 196
    else:
        assert naflex.get_target_size(h, w) != legacy.get_target_size(h, w)
        assert naflex.get_num_patches(h, w) <= 196
        assert legacy.get_num_patches(h, w) <= 196


def test_resize_protocol_is_saved_and_reloaded(tmp_path):
    proc = RawImageProcessor(
        patch_size=16,
        pooling_kernel_size=1,
        max_soft_tokens=196,
        resize_protocol=RawImageProcessor.LEGACY_RESIZE,
    )
    proc.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "preprocessor_config.json").read_text())
    assert saved["resize_protocol"] == RawImageProcessor.LEGACY_RESIZE
    loaded = RawImageProcessor.from_pretrained(tmp_path)
    assert loaded.resize_protocol == RawImageProcessor.LEGACY_RESIZE
    assert loaded.get_num_patches(100, 100) == 169


def _saved_checkpoint(root, processor_fields, model_config):
    root.mkdir(parents=True, exist_ok=True)
    fields = {
        "image_processor_type": "RawImageProcessor",
        "patch_size": 16,
        "pooling_kernel_size": 1,
        "max_soft_tokens": 196,
        **processor_fields,
    }
    (root / "preprocessor_config.json").write_text(json.dumps(fields))
    if model_config is not None:
        (root / "config.json").write_text(json.dumps(model_config))
    return root


@pytest.mark.parametrize(
    "processor_fields,model_config,expected",
    [
        # Pre-NaFlex native checkpoint: no protocol and no transplant config field.
        ({}, {"model_type": "qwen3"}, RawImageProcessor.LEGACY_RESIZE),
        # NaFlex-era checkpoint saved before the protocol field existed.
        ({}, {"vision_distill_transplant": False}, RawImageProcessor.SIGLIP2_NAFLEX_RESIZE),
        ({}, {"vision_distill_transplant": True}, RawImageProcessor.SIGLIP2_NAFLEX_RESIZE),
        # Processor-only directory: nothing to go on, keep the current default.
        ({}, None, RawImageProcessor.SIGLIP2_NAFLEX_RESIZE),
        # Earlier field spelling names the protocol directly.
        (
            {"resize_mode": "gemma4"},
            {"vision_distill_transplant": True},
            "legacy_bicubic_floor_grid",
        ),
        ({"resize_mode": "siglip2_naflex"}, {}, RawImageProcessor.SIGLIP2_NAFLEX_RESIZE),
        # An explicit protocol always wins.
        (
            {"resize_protocol": RawImageProcessor.SIGLIP2_NAFLEX_RESIZE},
            {"model_type": "qwen3"},
            RawImageProcessor.SIGLIP2_NAFLEX_RESIZE,
        ),
    ],
)
def test_saved_processor_without_protocol_keeps_its_trained_geometry(
    tmp_path, processor_fields, model_config, expected
):
    root = _saved_checkpoint(tmp_path / "ckpt", processor_fields, model_config)
    loaded = RawImageProcessor.from_pretrained(root)
    assert loaded.resize_protocol == expected
    assert not hasattr(loaded, "resize_mode")
    patches = 169 if expected == RawImageProcessor.LEGACY_RESIZE else 196
    assert loaded.get_num_patches(100, 100) == patches


def test_vlm_processor_load_keeps_legacy_geometry_end_to_end(tmp_path):
    try:
        from transformers import AutoTokenizer

        from vlm.models.processing_vlm import VLMProcessor

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as error:  # pragma: no cover - slim envs / no HF cache
        pytest.skip(f"VLMProcessor or Qwen3 tokenizer unavailable: {error}")
    root = _saved_checkpoint(tmp_path / "ckpt", {}, {"model_type": "qwen3"})
    tokenizer.save_pretrained(root)
    processor = VLMProcessor.from_pretrained(root)
    image = PIL_Image.new("RGB", (100, 100), (1, 2, 3))
    assert processor.image_processor.resize_protocol == RawImageProcessor.LEGACY_RESIZE
    assert processor.image_processor.preprocess(image)["num_patches_per_image"] == [169]


def test_naflex_override_rejects_incompatible_geometry():
    with pytest.raises(ValueError, match="requires dynamic"):
        RawImageProcessor(
            patch_size=16,
            pooling_kernel_size=2,
            resize_protocol=RawImageProcessor.SIGLIP2_NAFLEX_RESIZE,
        )


def test_square_padding_gives_fixed_grid_and_preserves_mean_colored_bars():
    mean = [0.48145466, 0.4578275, 0.40821073]
    proc = RawImageProcessor(
        patch_size=16,
        pooling_kernel_size=1,
        max_soft_tokens=196,
        pad_to_square=True,
        square_pad_value=mean,
    )
    out = proc.preprocess(PIL_Image.new("RGB", (320, 160), color=(255, 0, 0)))
    patches = out["pixel_values"][0]
    positions = out["image_position_ids"][0]

    assert patches.shape == (196, 16 * 16 * 3)
    assert positions[-1].tolist() == [13, 13]
    # Top-left lies wholly in the square-padding bar (allow uint8 rounding).
    pixel = patches[0].reshape(16, 16, 3)[0, 0]
    assert torch.allclose(pixel, torch.tensor(mean), atol=1 / 255)


def test_square_crop_gives_fixed_grid_and_removes_outer_content():
    proc = RawImageProcessor(
        patch_size=16, pooling_kernel_size=1, max_soft_tokens=196, crop_to_square=True
    )
    image = PIL_Image.new("RGB", (320, 160), color=(0, 255, 0))
    # Outer quarters are red and should be excluded by the centered 160x160 crop.
    array = np.asarray(image).copy()
    array[:, :80] = [255, 0, 0]
    array[:, 240:] = [255, 0, 0]
    out = proc.preprocess(PIL_Image.fromarray(array))
    patches = out["pixel_values"][0]

    assert patches.shape == (196, 16 * 16 * 3)
    assert patches[:, 0::3].max().item() < 0.01
    assert patches[:, 1::3].min().item() > 0.99


def test_explicit_fixed_grid_avoids_budget_rounding_to_13():
    proc = RawImageProcessor(
        patch_size=16,
        pooling_kernel_size=1,
        max_soft_tokens=196,
        fixed_grid_size=14,
        crop_to_square=True,
    )
    # This size historically rounded the nominal sqrt(196) budget to 208px.
    out = proc.preprocess(PIL_Image.new("RGB", (300, 200), color=(1, 2, 3)))
    assert out["pixel_values"][0].shape == (196, 16 * 16 * 3)
    positions = out["image_position_ids"][0]
    assert positions.shape == (196, 2)
    assert positions[0].tolist() == [0, 0]
    assert positions[-1].tolist() == [13, 13]


def test_arbitrary_budget_allowed():
    """No {70,140,280,560,1120} whitelist: any positive int budget works."""
    proc = RawImageProcessor(max_soft_tokens=100)
    n = proc.get_num_patches(600, 800)
    assert 0 < n <= 100


def test_degenerate_sizes():
    proc = RawImageProcessor(max_soft_tokens=280)
    # Extreme thin strip: one side clamps to one patch row, other capped
    n = proc.get_num_patches(10, 10000)
    assert 0 < n <= 280
    # Both dims rounding to zero raises (port of gemma4 L79-83)
    with pytest.raises(ValueError):
        get_aspect_ratio_preserving_size(1, 1, patch_size=16, max_patches=4, pooling_kernel_size=3)


def test_dummy_inputs_contract():
    proc = RawImageProcessor()
    patches, positions = proc.get_dummy_inputs()
    assert patches.shape == (1, proc.patch_dim)
    assert positions.shape == (1, 2)
    assert positions.dtype == torch.long


def test_normalization_dial():
    proc = RawImageProcessor(image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
    image = PIL_Image.new("RGB", (912, 672), color=(255, 255, 255))
    out = proc.preprocess(image)
    # (1.0 - 0.5) / 0.5 = 1.0 for white; black corners would be -1.0
    assert torch.isclose(out["pixel_values"][0].max(), torch.tensor(1.0))
