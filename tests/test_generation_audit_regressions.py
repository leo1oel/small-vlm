"""Focused regressions for audited generation and native-RoPE routing fixes."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src/vlm/models/modeling_vlm.py"


def _function_source(name: str, containing: str | None = None) -> str:
    source = MODEL.read_text()
    tree = ast.parse(source)
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == name
        and (containing is None or containing in (ast.get_source_segment(source, node) or ""))
    ]
    assert len(matches) == 1
    return ast.get_source_segment(source, matches[0]) or ""


@pytest.mark.parametrize("flag", ["native_image_rope", "vision_distill_transplant"])
def test_forward_requests_image_block_ids_for_each_native_rope_flag(flag: str) -> None:
    forward = _function_source("forward", "counterfactual_gradient_on")
    assert _isolated_block_id_request(forward, flag)


@pytest.mark.parametrize("flag", ["native_image_rope", "vision_distill_transplant"])
def test_generate_requests_image_block_ids_for_each_native_rope_flag(flag: str) -> None:
    generate = _function_source("generate")
    assert _isolated_block_id_request(generate, flag)


def _isolated_block_id_request(source, flag):
    requests = [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.keyword) and node.arg == "with_image_block_ids"
    ]
    assert len(requests) == 1
    expression = requests[0]
    env = {node.id: False for node in ast.walk(expression) if isinstance(node, ast.Name)}
    env.update(
        self=SimpleNamespace(config=SimpleNamespace(**{flag: True})),
        xmodal_mode="none",
        bool=bool,
        str=str,
        getattr=getattr,
    )
    return eval(compile(ast.Expression(expression), "<block-id-guard>", "eval"), env)


@pytest.mark.parametrize("steps", [1, 20, 100])
@pytest.mark.parametrize("guidance", [1.0, 2.0])
def test_actual_sampler_returns_oracle_clean_prediction_without_extra_calls(steps, guidance):
    from vlm.models.gen_diffusion import euler_step, to_velocity
    from vlm.models.gen_image import grid_shape_from_position_ids, make_position_ids

    def assemble(text, mask, time, image):
        return torch.cat((text, time, image), 1), mask, mask, None

    calls = []

    def backbone(**kwargs):
        calls.append(1)
        target = 0.8 if kwargs["attention_mask"].any() else -0.2
        return SimpleNamespace(last_hidden_state=torch.full_like(kwargs["inputs_embeds"], target))

    namespace = dict(
        torch=torch,
        Tensor=torch.Tensor,
        Any=object,
        assemble_generation_inputs=assemble,
        grid_shape_from_position_ids=grid_shape_from_position_ids,
        to_velocity=to_velocity,
        euler_step=euler_step,
        _xmodal_mask=SimpleNamespace(build_generation_mask=lambda mask, _: mask),
    )
    exec(_function_source("sample_images"), namespace)
    fake = SimpleNamespace(
        config=SimpleNamespace(generation_noise_scale=2.0, generation_rope_2d=False),
        device=torch.device("cpu"),
        dtype=torch.float32,
        _gen_patch_dim=lambda: 3,
        get_input_embeddings=lambda: (lambda ids: torch.ones(*ids.shape, 3)),
        _gen_embed=lambda patches, _: patches,
        gen_t_embed=lambda t: torch.zeros(len(t), 3),
        _set_visual_mask=lambda _: None,
        _set_mrope_positions=lambda _: None,
        model=backbone,
        gen_x_head=lambda hidden: hidden,
    )
    result = namespace["sample_images"](
        fake,
        torch.ones(1, 2, dtype=torch.long),
        None,
        make_position_ids(2, 2).unsqueeze(0),
        4,
        steps=steps,
        cfg_scale=guidance,
    )
    expected = 0.8 if guidance == 1.0 else 1.8
    torch.testing.assert_close(result, torch.full((1, 4, 3), expected))
    assert len(calls) == steps * (1 if guidance == 1 else 2)


def test_visual_expert_generation_rejects_checkpoint_replay_actionably() -> None:
    generation = _function_source("forward_generation")
    assert 'getattr(cfg, "visual_expert", False)' in generation
    assert 'getattr(self.model, "gradient_checkpointing", False)' in generation
    assert "disable gradient checkpointing" in generation


def test_visual_lora_generation_rejects_checkpoint_replay_actionably() -> None:
    """Visual LoRA routes image tokens like the visual expert, so checkpoint replay
    raised torch's CheckpointError instead of the guard (audit 3, section 3.13)."""
    from vlm.models.gen_image import make_position_ids

    model = _tiny_generation_model(visual_expert_lora=True).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    with pytest.raises(ValueError, match="disable gradient checkpointing"):
        model.forward_generation(
            torch.tensor([[11, 12]]),
            None,
            torch.zeros(1, 4, model._gen_patch_dim()),
            make_position_ids(2, 2).unsqueeze(0),
        )


def _tiny_generation_model(**overrides):
    from test_model_bugfixes_t3 import _build_tiny_model

    return _build_tiny_model(
        **overrides,
        generation=True,
        generation_rope_2d=True,
        generation_noise_scale=1.0,
        generation_t_mu=0.0,
        generation_t_sigma=1.0,
    )


@pytest.mark.parametrize("grid", [(2, 3), (3, 3)])
def test_generation_rope_follows_rectangular_patch_grid(grid):
    from vlm.models.gen_image import make_position_ids
    from vlm.models.gen_rope import build_mrope_position_ids

    model = _tiny_generation_model().train()
    stashed = []
    set_positions = model._set_mrope_positions
    model._set_mrope_positions = lambda pos: (
        stashed.append(pos) if pos is not None else None,
        set_positions(pos),
    )
    grid_h, grid_w = grid
    n_patch = grid_h * grid_w
    ids = torch.tensor([[11, 12, 13]])
    positions = make_position_ids(grid_h, grid_w).unsqueeze(0)
    patch_dim = model._gen_patch_dim()
    out = model.forward_generation(ids, None, torch.zeros(1, n_patch, patch_dim), positions)
    assert torch.isfinite(out.loss)
    prefix = ids.shape[1] + 1
    assert torch.equal(stashed[0], build_mrope_position_ids(prefix, grid_h, grid_w, 1, ids.device))

    stashed.clear()
    model.eval()
    patches = model.sample_images(ids, None, positions, n_patch, steps=2)
    assert patches.shape == (1, n_patch, patch_dim)
    assert all(torch.equal(pos, stashed[0]) for pos in stashed)
    assert torch.equal(stashed[0], build_mrope_position_ids(prefix, grid_h, grid_w, 1, ids.device))


def test_generation_rejects_positions_that_are_not_a_row_major_grid():
    from vlm.models.gen_image import grid_shape_from_position_ids, make_position_ids

    assert grid_shape_from_position_ids(make_position_ids(2, 5)) == (2, 5)
    shuffled = make_position_ids(2, 3)[[1, 0, 2, 3, 4, 5]]
    with pytest.raises(ValueError, match="row-major grid"):
        grid_shape_from_position_ids(shuffled)
    model = _tiny_generation_model()
    with pytest.raises(ValueError, match="row-major grid"):
        model.forward_generation(
            torch.tensor([[11]]),
            None,
            torch.zeros(1, 6, model._gen_patch_dim()),
            shuffled.unsqueeze(0),
        )
