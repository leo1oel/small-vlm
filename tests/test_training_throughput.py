"""Training-throughput levers must keep the optimized objective intact."""

import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_vision_lora import _tiny_vlm_config_kwargs

from vlm.models import get_dynamic_vlm
from vlm.models.gen_rope import Gen2DRotaryEmbedding
from vlm.train.throughput import (
    autocast_rms_norm_forward,
    configure_training_throughput,
    install_autocast_rms_norms,
)


@pytest.fixture
def single_thread():
    """Bit-identity comparisons: multithreaded CPU GEMM reductions can vary by run."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def control_arm_model(**overrides):
    """Tiny image_encoder ARM-E control arm: routed visual attention, 2D MRoPE."""
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(vocab_size=64, eos_token_id=63, pad_token_id=0, bos_token_id=1)
    kwargs.update(
        cross_modal_mask_mode="image_encoder",
        cross_modal_mask_window=[1, 2],
        vision_distill_transplant_num_layers=2,
        visual_expert=True,
        visual_expert_attention=True,
        visual_expert_ffn=False,
        visual_expert_norm=False,
        visual_expert_gate=False,
        visual_expert_layers=None,
    )
    kwargs.update(overrides)
    torch.manual_seed(11)
    model = cls(config_cls(**kwargs))
    model.model.rotary_emb = Gen2DRotaryEmbedding(model.model.rotary_emb)
    model.config.vision_distill_transplant = True
    model.config.vision_distill_transplant_mrope_section = model.model.rotary_emb.mrope_section
    with torch.no_grad():
        # Distinct visual siblings so routing errors cannot cancel out.
        for name, parameter in model.named_parameters():
            if ".proj_visual." in name or "norm_visual" in name:
                parameter.add_(torch.randn_like(parameter) * 0.05)
    model.config.loss_chunk_size = 4096
    return model.float().train()


def batch():
    torch.manual_seed(5)
    ids = torch.tensor(
        [[0, 0, -200, 10, 11, 4, 20, 21, 63], [-200, 12, 13, 14, 15, 16, 17, 18, 63]]
    )
    attention = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]])
    coords = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    return dict(
        input_ids=ids,
        labels=ids.masked_fill(ids.le(0), -100),
        attention_mask=attention,
        images=[torch.rand(4, 48), torch.rand(4, 48)],
        image_position_ids=[coords, coords.clone()],
        use_cache=False,
    )


def loss_and_grads(model, inputs, autocast=True):
    model.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        loss = model(**inputs).loss
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads


def run_in_clean_interpreter(function_name):
    """Run a torch.compile-dependent check of this module in a fresh interpreter.

    pyproject's python_files = ["*.py"] makes pytest assertion-rewrite every
    module imported mid-session, including the torch._dynamo internals that
    torch.compile loads lazily; with CUDA present the rewritten tracer recurses.
    """
    subprocess.run(
        [sys.executable, "-c", f"import test_training_throughput as t; t.{function_name}()"],
        check=True,
        cwd=Path(__file__).parent,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )


def throughput_args(**flags):
    return SimpleNamespace(**({"bf16": True, "fp16": False} | flags))


def layer_input_dtype(model, inputs):
    seen = []
    handle = model.model.layers[0].register_forward_pre_hook(
        lambda _module, args, kwargs: seen.append(
            (args[0] if args else kwargs["hidden_states"]).dtype
        ),
        with_kwargs=True,
    )
    try:
        loss_and_grads(model, inputs)
    finally:
        handle.remove()
    return seen[0]


def test_autocast_activations_reproduce_bf16_storage_compute_with_fp32_masters(single_thread):
    master = control_arm_model()
    legacy = copy.deepcopy(master)
    # Historical bf16 storage: every LM parameter is bf16; the connector was
    # attached after the cast and stays fp32.
    with torch.no_grad():
        for name, parameter in legacy.named_parameters():
            if ".connector." not in name:
                parameter.data = parameter.data.bfloat16()
    configure_training_throughput(master, throughput_args(autocast_activations=True))
    inputs = batch()
    master_loss, master_grads = loss_and_grads(master, inputs)
    legacy_loss, legacy_grads = loss_and_grads(legacy, inputs)
    assert layer_input_dtype(master, inputs) == torch.bfloat16
    torch.testing.assert_close(master_loss, legacy_loss, rtol=0, atol=0)
    assert master_grads.keys() == legacy_grads.keys()
    for name, grad in master_grads.items():
        assert grad.dtype == torch.float32, name
        torch.testing.assert_close(
            grad.to(legacy_grads[name].dtype), legacy_grads[name], rtol=0, atol=0, msg=name
        )


def test_flag_off_keeps_historical_fp32_residual_stream():
    model = control_arm_model()
    configure_training_throughput(model, throughput_args())
    assert model.config.autocast_activations is False
    assert layer_input_dtype(model, batch()) == torch.float32
    # A resumed config.json cannot leave the dial on once the flag is off.
    model.config.autocast_activations = True
    configure_training_throughput(model, throughput_args(autocast_activations=False))
    assert model.config.autocast_activations is False


def test_levers_without_their_preconditions_are_skipped():
    model = control_arm_model()
    model.config._attn_implementation = "sdpa"
    record = configure_training_throughput(
        model,
        SimpleNamespace(
            bf16=False,
            fp16=False,
            autocast_activations=True,
            flex_attention=True,
            fused_linear_ce_chunk_size=8,
            loss_chunk_size=0,
        ),
    )
    assert record["applied"] == {} and len(record["skipped"]) == 3
    assert model.config.autocast_activations is False
    assert model.config.flex_attention_training is False
    assert model.config.fused_linear_ce_chunk_size == 0


@pytest.mark.parametrize("autocast_activations", [False, True])
def test_routed_expert_select_is_exact(autocast_activations, single_thread):
    blend = control_arm_model()
    select = copy.deepcopy(blend)
    flags = {"autocast_activations": autocast_activations}
    configure_training_throughput(blend, throughput_args(**flags))
    applied = configure_training_throughput(
        select, throughput_args(routed_expert_select=True, **flags)
    )["applied"]
    assert applied["routed_expert_select"] == 8  # q/k/v/o on both layers
    inputs = batch()
    blend_loss, blend_grads = loss_and_grads(blend, inputs)
    select_loss, select_grads = loss_and_grads(select, inputs)
    torch.testing.assert_close(select_loss, blend_loss, rtol=0, atol=0)
    for name, grad in blend_grads.items():
        torch.testing.assert_close(select_grads[name], grad, rtol=0, atol=0, msg=name)


def text_only_batch():
    ids = torch.tensor([[0, 0, 10, 11, 4, 20, 21, 63], [12, 13, 14, 15, 16, 17, 18, 63]])
    return dict(
        input_ids=ids,
        labels=ids.masked_fill(ids.le(0), -100),
        attention_mask=ids.ne(0).long(),
        use_cache=False,
    )


def max_scaled_diff(actual, expected):
    return ((actual - expected).abs().max() / expected.abs().max().clamp_min(1e-6)).item()


@pytest.mark.parametrize("autocast_activations", [False, True])
def test_routed_expert_rows_match_select(autocast_activations, single_thread):
    select = control_arm_model()
    rows = copy.deepcopy(select)
    flags = {"autocast_activations": autocast_activations, "routed_expert_select": True}
    configure_training_throughput(select, throughput_args(**flags))
    applied = configure_training_throughput(
        rows, throughput_args(routed_expert_rows=True, **flags)
    )["applied"]
    assert applied["routed_expert_rows"] == 8  # q/k/v/o on both layers
    # Per row the values match up to GEMM blocking; bf16 autocast rounds the
    # differently ordered weight-gradient sums to bf16.
    tolerance = 2e-2 if autocast_activations else 1e-5
    for inputs in (batch(), text_only_batch()):
        select_loss, select_grads = loss_and_grads(select, inputs, autocast_activations)
        rows_loss, rows_grads = loss_and_grads(rows, inputs, autocast_activations)
        q_proj = rows.model.layers[0].self_attn.q_proj
        assert q_proj._visual_row_route[0] is q_proj._visual_mask  # the row route ran
        torch.testing.assert_close(rows_loss, select_loss, rtol=tolerance, atol=tolerance)
        # Text-only batches still give the visual siblings a (zero) gradient.
        assert rows_grads.keys() == select_grads.keys()
        for name, grad in select_grads.items():
            assert max_scaled_diff(rows_grads[name], grad) <= tolerance, name


def test_routed_expert_rows_off_leaves_the_select_path_untouched(single_thread):
    reference = control_arm_model()
    default = copy.deepcopy(reference)
    flags = {"autocast_activations": True, "routed_expert_select": True}
    configure_training_throughput(reference, throughput_args(**flags))
    record = configure_training_throughput(
        default, throughput_args(routed_expert_rows=False, **flags)
    )
    assert "routed_expert_rows" not in record["applied"]
    for inputs in (batch(), text_only_batch()):
        reference_loss, reference_grads = loss_and_grads(reference, inputs)
        default_loss, default_grads = loss_and_grads(default, inputs)
        torch.testing.assert_close(default_loss, reference_loss, rtol=0, atol=0)
        for name, grad in reference_grads.items():
            torch.testing.assert_close(default_grads[name], grad, rtol=0, atol=0, msg=name)
    for module in default.modules():
        assert not getattr(module, "_route_by_rows", False)
        assert getattr(module, "_visual_row_route", None) is None


def routed_linear(gate):
    from vlm.models.modeling_vlm import _install_routed_sibling

    torch.manual_seed(3)
    linear = torch.nn.Linear(6, 5).double()
    config = SimpleNamespace(visual_expert_gate=gate, hidden_size=6)
    _install_routed_sibling(linear, "proj_visual", copy.deepcopy(linear), config)
    with torch.no_grad():
        for name, parameter in linear.named_parameters():
            if "visual" in name or "gate" in name:
                parameter.copy_(torch.randn_like(parameter))
    return linear.double()


ROUTING_MASKS = {
    "mixed": [[0, 0, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0]],
    "left_padding": [[0, 0, 0, 1, 1, 0, 0], [0, 1, 1, 0, 1, 0, 1]],
    "no_image_rows": [[0] * 7, [0] * 7],
    "all_image_rows": [[1] * 7, [1] * 7],
}


def routed_mask(rows):
    return torch.tensor(rows, dtype=torch.float64)[..., None]


@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("rows", list(ROUTING_MASKS))
def test_row_routed_projection_matches_select_per_row(rows, gate):
    from vlm.models.modeling_vlm import visual_row_route

    mask = routed_mask(ROUTING_MASKS[rows])
    select = routed_linear(gate)
    select._route_by_select = True
    routed = copy.deepcopy(select)
    select._visual_mask = routed._visual_mask = mask
    routed._visual_row_route = visual_row_route(mask)
    torch.manual_seed(4)
    x = torch.randn(2, 7, 6, dtype=torch.float64)
    weights = torch.randn(2, 7, 5, dtype=torch.float64)
    results = []
    for module in (select, routed):
        inputs = x.clone().requires_grad_()
        out = module(inputs)
        (out * weights).sum().backward()
        grads = {n: p.grad for n, p in module.named_parameters()}
        results.append((out.detach(), inputs.grad, grads))
    (select_out, select_dx, select_grads), (rows_out, rows_dx, rows_grads) = results
    assert rows_out.dtype == select_out.dtype and rows_out.shape == select_out.shape
    torch.testing.assert_close(rows_out, select_out, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rows_dx, select_dx, rtol=1e-12, atol=1e-12)
    for name, grad in select_grads.items():
        # Every parameter of both experts takes part, even with no rows of its own.
        assert rows_grads[name] is not None, name
        torch.testing.assert_close(rows_grads[name], grad, rtol=1e-12, atol=1e-12, msg=name)
    if rows in ("no_image_rows", "all_image_rows"):
        idle = "visual" if rows == "no_image_rows" else "text"
        for name, grad in rows_grads.items():
            if ("visual" in name) == (idle == "visual"):
                assert not grad.any(), name


def test_row_route_falls_back_for_a_mask_it_was_not_built_for():
    from vlm.models.modeling_vlm import visual_row_route

    module = routed_linear(False)
    module._route_by_select = True
    stale = routed_mask(ROUTING_MASKS["mixed"])
    module._visual_row_route = visual_row_route(stale)
    module._visual_mask = routed_mask(ROUTING_MASKS["left_padding"])
    reference = copy.deepcopy(module)
    reference._visual_row_route = None
    x = torch.randn(2, 7, 6, dtype=torch.float64)
    assert torch.equal(module(x), reference(x))


def test_row_routed_experts_keep_every_parameter_in_the_ddp_graph(tmp_path):
    """find_unused_parameters=False fails on the next step once any parameter
    misses its gradient; text-only and image-only microbatches must not."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from vlm.models.modeling_vlm import visual_row_route

    assert not dist.is_initialized()
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    try:
        x = torch.randn(2, 7, 6, dtype=torch.float64)

        def steps(module, masks):
            ddp = DistributedDataParallel(module, find_unused_parameters=False)
            for rows in masks:
                mask = None if rows is None else routed_mask(ROUTING_MASKS[rows])
                module._visual_mask = mask
                module._visual_row_route = None if mask is None else visual_row_route(mask)
                ddp(x).sum().backward()

        module = routed_linear(True)
        module._route_by_rows = True
        steps(module, ["no_image_rows", "all_image_rows", "mixed", "no_image_rows"])
        # Control: the text-only path (no mask) leaves the visual sibling unused,
        # which this DDP setup rejects.
        with pytest.raises(RuntimeError, match="reduction"):
            steps(routed_linear(True), [None, None])
    finally:
        dist.destroy_process_group()


def test_autocast_rms_norm_matches_stock_for_matching_dtypes_and_covers_routed_norms():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    norm = Qwen3RMSNorm(8)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(3, 8, dtype=dtype)
        reference = copy.deepcopy(norm).to(dtype)
        torch.testing.assert_close(
            autocast_rms_norm_forward(reference, x), reference(x), rtol=0, atol=0
        )
    # fp32 gain, bf16 activation: the stock forward promotes, the override does not.
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    assert norm(x).dtype == torch.float32
    assert autocast_rms_norm_forward(norm, x).dtype == torch.bfloat16

    model = control_arm_model(visual_expert_norm=True)
    installed = install_autocast_rms_norms(model)
    layer = model.model.layers[0]
    assert layer.input_layernorm._text_cls_forward is autocast_rms_norm_forward
    assert layer.input_layernorm.norm_visual.forward.__func__ is autocast_rms_norm_forward
    assert layer.self_attn.q_norm.forward.__func__ is autocast_rms_norm_forward
    # 2 layers x (2 routed norms + 2 visual siblings + q_norm + k_norm) + final norm.
    assert installed == 2 * 6 + 1


def test_trainer_config_defaults_on_validated_levers_and_reach_training_arguments(tmp_path):
    from vlm.config.config_schema import TrainerConfig
    from vlm.train.training_arguments import TrainingArguments, get_training_args

    config = TrainerConfig(name="t", output_dir=str(tmp_path))
    validated = (
        "autocast_activations",
        "routed_expert_select",
        "flex_attention",
        "fused_elementwise_kernels",
    )
    assert config.throughput_levers
    assert all(getattr(config, flag) for flag in validated)
    assert config.fused_linear_ce_chunk_size == 4096
    assert not config.compile_decoder_layers
    # Opt-in: default runs keep their numerics; the fast campaign profile turns it on.
    assert not config.routed_expert_rows
    args = get_training_args(config)
    assert args.throughput_levers and all(getattr(args, flag) for flag in validated)
    assert args.fused_linear_ce_chunk_size == 4096 and not args.compile_decoder_layers
    config.throughput_levers = False
    assert not get_training_args(config).throughput_levers
    # Arguments built directly (tests, probes) keep every lever off.
    direct = TrainingArguments(output_dir=str(tmp_path), report_to=[])
    assert not any(getattr(direct, flag) for flag in validated)
    assert direct.fused_linear_ce_chunk_size == 0


def test_master_switch_off_leaves_the_model_untouched_and_bit_identical(single_thread):
    reference = control_arm_model()
    legacy = copy.deepcopy(reference)
    every_lever = dict(
        autocast_activations=True,
        routed_expert_select=True,
        routed_expert_rows=True,
        flex_attention=True,
        fused_linear_ce_chunk_size=8,
        fused_elementwise_kernels=True,
        compile_decoder_layers=True,
        loss_chunk_size=4,
    )
    record = configure_training_throughput(
        legacy, throughput_args(throughput_levers=False, **every_lever)
    )
    assert record == {"throughput_levers": False, "applied": {}, "skipped": []}
    assert legacy.config.training_throughput_levers == record
    assert not legacy.config.autocast_activations
    assert not legacy.config.flex_attention_training
    assert legacy.config.fused_linear_ce_chunk_size == 0
    for module in legacy.modules():
        assert "forward" not in vars(module) or getattr(module, "_visual_expert_installed", False)
        assert not getattr(module, "_route_by_select", False)
        assert not getattr(module, "_route_by_rows", False)
    inputs = batch()
    reference_loss, reference_grads = loss_and_grads(reference, inputs)
    legacy_loss, legacy_grads = loss_and_grads(legacy, inputs)
    torch.testing.assert_close(legacy_loss, reference_loss, rtol=0, atol=0)
    for name, grad in reference_grads.items():
        torch.testing.assert_close(legacy_grads[name], grad, rtol=0, atol=0, msg=name)


def test_provenance_record_and_resume_warning(tmp_path, caplog):
    import json
    import logging

    from vlm.train.throughput import warn_if_levers_change_a_resumed_run

    model = control_arm_model()
    record = configure_training_throughput(model, throughput_args(routed_expert_select=True))
    assert record["applied"] == {"routed_expert_select": 8}
    model.save_pretrained(tmp_path / "checkpoint-same")
    saved = json.loads((tmp_path / "checkpoint-same" / "config.json").read_text())
    assert saved["training_throughput_levers"] == record

    old = tmp_path / "checkpoint-old"
    old.mkdir()
    (old / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    with caplog.at_level(logging.WARNING, logger="vlm.train.throughput"):
        warn_if_levers_change_a_resumed_run(str(tmp_path / "checkpoint-same"), record)
        assert not caplog.records
        warn_if_levers_change_a_resumed_run(str(old), record)
    assert "throughput_levers=false" in caplog.text


@pytest.mark.parametrize("text_reads_image", [True, False])
def test_flex_mask_mod_reproduces_dense_image_encoder_mask(text_reads_image):
    from torch.nn.attention.flex_attention import create_mask

    from vlm.models.xmodal_mask import build_image_encoder_mask, image_encoder_mask_mod

    attn2d = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]])
    blocks = torch.tensor([[-1, -1, 0, 0, 0, -1, -1, -1, -1], [-1, 1, 1, -1, -1, 2, 2, 2, -1]])
    dense = build_image_encoder_mask(attn2d, blocks, text_reads_image=text_reads_image)
    mask_mod = image_encoder_mask_mod(attn2d, blocks, text_reads_image=text_reads_image)
    flex = create_mask(mask_mod, 2, 1, 9, 9, device="cpu")
    assert torch.equal(flex, dense)


def test_flex_flag_sets_the_training_dial():
    model = control_arm_model()
    model.config._attn_implementation = "sdpa_xmodal"
    configure_training_throughput(model, throughput_args(flex_attention=True))
    assert model.config.flex_attention_training is True
    configure_training_throughput(model, throughput_args())
    assert model.config.flex_attention_training is False


def test_source_routed_readers_keep_sdpa():
    """The conditional reader's widened values overflow the flex backward kernel's
    shared memory on an H200, so the lever skips every source-routed reader."""
    model = control_arm_model()
    model.config._attn_implementation = "sdpa_xmodal"
    model.config.source_routed_attention_mode = "conditional_image_reader"
    applied = configure_training_throughput(model, throughput_args(flex_attention=True))
    assert model.config.flex_attention_training is False
    assert "flex_attention" not in applied["applied"]


def flex_attention_training_matches_sdpa_on_cuda():
    sdpa = control_arm_model(head_dim=16).cuda()
    sdpa.config._attn_implementation = "sdpa_xmodal"
    flex = copy.deepcopy(sdpa)
    configure_training_throughput(sdpa, throughput_args(autocast_activations=True))
    configure_training_throughput(
        flex, throughput_args(autocast_activations=True, flex_attention=True)
    )
    inputs = {
        key: [v.cuda() for v in value] if isinstance(value, list) else value
        for key, value in batch().items()
    }
    inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    def run(model):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inputs).loss
        loss.backward()
        return loss.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    # Training launchers disable cuDNN SDPA (pytorch#196678); match them.
    cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        sdpa_loss, sdpa_grads = run(sdpa)
        flex_loss, flex_grads = run(flex)
    finally:
        torch.backends.cuda.enable_cudnn_sdp(cudnn)
    assert flex.model.layers[0].self_attn._xmodal_block_mask is not None
    torch.testing.assert_close(flex_loss, sdpa_loss, rtol=2e-2, atol=2e-2)
    for name, grad in sdpa_grads.items():
        scale = grad.abs().max().clamp_min(1e-6)
        assert (flex_grads[name] - grad).abs().max() / scale < 5e-2, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention kernels need CUDA")
def test_flex_attention_training_matches_sdpa_on_cuda():
    run_in_clean_interpreter("flex_attention_training_matches_sdpa_on_cuda")


@pytest.mark.parametrize("autocast", [False, True])
def test_fused_linear_ce_matches_chunked_reference(autocast):
    from vlm.models.modeling_vlm import chunked_linear_cross_entropy_sum

    torch.manual_seed(3)
    hidden = torch.randn(37, 16, requires_grad=True)
    weight = torch.randn(50, 16, requires_grad=True)
    targets = torch.randint(0, 50, (37,))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        fused = chunked_linear_cross_entropy_sum(hidden, weight, targets, 8) * 0.37
        reference = (
            sum(
                torch.nn.functional.cross_entropy(
                    torch.nn.functional.linear(h, weight).float(), t, reduction="sum"
                )
                for h, t in zip(hidden.split(8), targets.split(8), strict=True)
            )
            * 0.37
        )
    fused_grads = torch.autograd.grad(fused, (hidden, weight))
    reference_grads = torch.autograd.grad(reference, (hidden, weight))
    tolerance = dict(rtol=2e-2, atol=2e-3) if autocast else dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(fused, reference, **tolerance)
    for got, want in zip(fused_grads, reference_grads, strict=True):
        assert got.dtype == want.dtype
        torch.testing.assert_close(got, want, **tolerance)


def test_fused_linear_ce_flag_reaches_the_model_loss():
    reference = control_arm_model()
    fused = copy.deepcopy(reference)
    configure_training_throughput(reference, throughput_args(loss_chunk_size=4))
    configure_training_throughput(
        fused, throughput_args(loss_chunk_size=4, fused_linear_ce_chunk_size=3)
    )
    assert fused.config.fused_linear_ce_chunk_size == 3
    reference.config.loss_chunk_size = fused.config.loss_chunk_size = 4
    inputs = batch()
    reference_loss, reference_grads = loss_and_grads(reference, inputs, autocast=False)
    fused_loss, fused_grads = loss_and_grads(fused, inputs, autocast=False)
    torch.testing.assert_close(fused_loss, reference_loss, rtol=1e-5, atol=1e-6)
    for name, grad in reference_grads.items():
        torch.testing.assert_close(fused_grads[name], grad, rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("text_reads_image", [True, False])
def test_block_mask_from_dense_matches_create_block_mask(text_reads_image):
    from torch.nn.attention.flex_attention import create_block_mask

    from vlm.models.xmodal_mask import (
        build_image_encoder_block_mask,
        build_image_encoder_mask,
        image_encoder_mask_mod,
    )

    torch.manual_seed(0)
    seq_len = 300
    blocks = torch.full((3, seq_len), -1)
    attn2d = torch.zeros(3, seq_len, dtype=torch.long)
    for row, (start, image) in enumerate([(0, 40), (37, 130), (150, 129)]):
        attn2d[row, start:] = 1
        blocks[row, start : start + image] = row
    dense = build_image_encoder_mask(attn2d, blocks, text_reads_image=text_reads_image)
    flex = build_image_encoder_block_mask(dense, attn2d, blocks, text_reads_image=text_reads_image)
    assert flex.dense is dense
    ours = flex.block_mask
    reference = create_block_mask(
        image_encoder_mask_mod(attn2d, blocks, text_reads_image=text_reads_image),
        3,
        None,
        seq_len,
        seq_len,
        device="cpu",
    )
    for field in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices"):
        assert torch.equal(getattr(ours, field), getattr(reference, field)), field
    assert ours.seq_lengths == reference.seq_lengths
    traced = flex.traced_block_mask(seq_len, seq_len)
    for field in ("kv_num_blocks", "kv_indices", "q_num_blocks", "q_indices", "full_q_indices"):
        assert torch.equal(getattr(traced, field), getattr(reference, field)), field


def test_fused_elementwise_kernels_match_eager_formulas():
    run_in_clean_interpreter("fused_elementwise_kernels_match_eager_formulas")


def fused_elementwise_kernels_match_eager_formulas():
    from transformers.models.qwen3 import modeling_qwen3

    from vlm.train import throughput

    original_rope = modeling_qwen3.apply_rotary_pos_emb
    eager = control_arm_model()
    fused = copy.deepcopy(eager)
    configure_training_throughput(eager, throughput_args(autocast_activations=True))
    try:
        applied = configure_training_throughput(
            fused, throughput_args(autocast_activations=True, fused_elementwise_kernels=True)
        )["applied"]
        assert applied["fused_rms_norms"] == 2 * 4 + 1
        assert applied["fused_gated_mlps"] == 2 and applied["fused_rotary"] == 1
        assert "autocast_rms_norms" not in applied
        assert modeling_qwen3.apply_rotary_pos_emb is throughput.fused_apply_rotary_pos_emb
        inputs = batch()
        fused_loss, fused_grads = loss_and_grads(fused, inputs)
        modeling_qwen3.apply_rotary_pos_emb = original_rope
        eager_loss, eager_grads = loss_and_grads(eager, inputs)
    finally:
        modeling_qwen3.apply_rotary_pos_emb = original_rope
    # Fused kernels may skip intermediate bf16 roundings; stay within bf16 noise.
    torch.testing.assert_close(fused_loss, eager_loss, rtol=1e-2, atol=1e-2)
    for name, grad in eager_grads.items():
        scale = grad.abs().max().clamp_min(1e-6)
        assert (fused_grads[name] - grad).abs().max() / scale < 5e-2, name


def shared_ffn_tower_model(monkeypatch):
    """Tiny X-dist arm: a separate ARM-E tower running the reader's own FFN."""
    from transformers import Qwen3Config

    from vlm.models.vision_distill_student import ArmCVisionEncoder, VisionDistillStudent

    dims = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=64,
        layer_types=["full_attention"] * 3,
    )
    monkeypatch.setattr(
        ArmCVisionEncoder,
        "from_stage1_checkpoint",
        lambda *a, **k: ArmCVisionEncoder(
            VisionDistillStudent(Qwen3Config(**dims), teacher_dim=16, num_source_layers=3, arm="E")
        ),
    )
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(dims, eos_token_id=63, pad_token_id=0, bos_token_id=1, arm_e_shared_ffn=True)
    kwargs["vision_config"].update(
        hf_name="test-arm-e", armc_checkpoint="fake", hidden_size=16, output_layer=-1
    )
    kwargs["connector_config"] = dict(name="mlp_2_gelu", type="mlp")
    torch.manual_seed(7)
    model = cls(config_cls(**kwargs))
    tower = model.model.vision_model
    with torch.no_grad():
        # Text and visual siblings differ, so a padding row routed either way differs.
        for name, parameter in tower.named_parameters():
            if ".proj_visual." in name:
                parameter.add_(torch.randn_like(parameter) * 0.05)
    model.requires_grad_(True)
    tower.freeze_unused_text_parameters()
    return model.float().train()


def tower_batch():
    torch.manual_seed(3)
    ids = torch.tensor([[-200, 7, 8, 9, 63], [-200, 11, 12, 13, 63]])
    return dict(
        input_ids=ids,
        labels=ids.masked_fill(ids.lt(0), -100),
        attention_mask=torch.ones_like(ids),
        images=torch.rand(2, 6, 768) * 2 - 1,
        # The second image has four padding rows.
        pixel_attention_mask=torch.tensor([[1] * 6, [1, 1, 0, 0, 0, 0]]),
        spatial_shapes=torch.tensor([[2, 3], [1, 2]]),
        use_cache=False,
    )


@pytest.mark.parametrize("routed_expert_select", [False, True])
def test_tower_visual_rows_only_is_bit_identical(monkeypatch, single_thread, routed_expert_select):
    routed = shared_ffn_tower_model(monkeypatch)
    visual_only = copy.deepcopy(routed)
    flags = dict(autocast_activations=True, routed_expert_select=routed_expert_select)
    assert (
        "tower_visual_rows_only"
        not in configure_training_throughput(routed, throughput_args(**flags))["applied"]
    )
    record = configure_training_throughput(
        visual_only, throughput_args(**flags, tower_visual_rows_only=True)
    )
    assert record["applied"]["tower_visual_rows_only"] == 1
    calls = []
    for layer in visual_only.model.vision_model.student.model.layers:
        layer.self_attn.q_proj.register_forward_pre_hook(lambda *_: calls.append(1))
    text_calls = []
    tower_q = visual_only.model.vision_model.student.model.layers[0].self_attn.q_proj
    text_forward = tower_q._text_cls_forward
    tower_q._text_cls_forward = lambda *a: text_calls.append(1) or text_forward(*a)
    inputs = tower_batch()
    loss, grads = loss_and_grads(routed, inputs)
    fast_loss, fast_grads = loss_and_grads(visual_only, inputs)
    assert calls and not text_calls
    assert torch.equal(loss, fast_loss)
    assert grads.keys() == fast_grads.keys()
    for name, grad in grads.items():
        assert torch.equal(grad, fast_grads[name]), name
    # The routing state is cleared after the tower call, so the reader is untouched.
    assert not any(getattr(module, "_visual_rows_only", False) for module in visual_only.modules())


def test_tower_visual_rows_only_rejects_mixed_routing():
    from transformers import Qwen3Config

    from vlm.models.vision_distill_student import VisionDistillStudent

    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=64,
        layer_types=["full_attention"],
    )
    student = VisionDistillStudent(config, teacher_dim=16, num_source_layers=1, arm="E")
    valid = torch.ones(1, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="visual_rows_only"):
        student._encode(torch.rand(1, 4, 768), None, valid, valid.clone(), visual_rows_only=True)


def test_dense_mask_block_mask_matches_create_block_mask():
    from torch.nn.attention.flex_attention import create_block_mask

    from vlm.models.xmodal_mask import dense_mask_block_mask

    seq_len = 300
    attn2d = torch.zeros(3, seq_len, dtype=torch.bool)
    for row, start in enumerate([0, 37, 150]):
        attn2d[row, start:] = True
    position = torch.arange(seq_len)
    causal = position[None, :] <= position[:, None]
    dense = (causal[None] & attn2d[:, None, :]).unsqueeze(1)
    ours = dense_mask_block_mask(dense)
    assert dense_mask_block_mask(dense) is ours
    reference = create_block_mask(
        lambda b, h, q, kv: (kv <= q) & attn2d[b, kv], 3, None, seq_len, seq_len, device="cpu"
    )
    for field in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices"):
        assert torch.equal(getattr(ours, field), getattr(reference, field)), field
    assert ours.seq_lengths == reference.seq_lengths


def test_flex_causal_attention_applies_only_to_plain_sdpa_language_models(monkeypatch):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from vlm.models.xmodal_mask import sdpa_flex_dense_mask_forward

    monkeypatch.setattr(
        ALL_ATTENTION_FUNCTIONS, "_local_mapping", dict(ALL_ATTENTION_FUNCTIONS._local_mapping)
    )
    xmodal = control_arm_model()
    xmodal.config._attn_implementation = "sdpa_xmodal"
    record = configure_training_throughput(xmodal, throughput_args(flex_causal_attention=True))
    assert "flex_causal_attention" not in record["applied"]
    assert any(reason.startswith("flex_causal_attention") for reason in record["skipped"])
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa_attention_forward
    plain = control_arm_model(cross_modal_mask_mode="none")
    plain.config._attn_implementation = "sdpa"
    record = configure_training_throughput(plain, throughput_args(flex_causal_attention=True))
    assert record["applied"]["flex_causal_attention"] == len(plain.model.layers)
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa_flex_dense_mask_forward
    assert all(layer.self_attn._flex_dense_mask_training for layer in plain.model.layers)
    # An unflagged module (a tower, a teacher) or an eval call keeps stock SDPA.
    attention = plain.model.layers[0].self_attn
    unflagged = copy.deepcopy(attention).train()
    unflagged._flex_dense_mask_training = False
    query = torch.randn(1, plain.config.num_attention_heads, 5, 8)
    key = torch.randn(1, plain.config.num_key_value_heads, 5, 8)
    mask = torch.ones(1, 1, 5, 5, dtype=torch.bool).tril()
    for module in (unflagged, attention.eval()):
        expected, _ = sdpa_attention_forward(module, query, key, key, mask)
        actual, _ = sdpa_flex_dense_mask_forward(module, query, key, key, mask)
        assert torch.equal(actual, expected)


def flex_causal_attention_matches_sdpa_on_cuda():
    import vlm.models.xmodal_mask as xmodal_mask

    sdpa = control_arm_model(head_dim=16, cross_modal_mask_mode="none").cuda()
    sdpa.config._attn_implementation = "sdpa"
    flex = copy.deepcopy(sdpa)
    configure_training_throughput(sdpa, throughput_args(autocast_activations=True))
    configure_training_throughput(
        flex, throughput_args(autocast_activations=True, flex_causal_attention=True)
    )
    calls = []
    flex_attention = xmodal_mask._flex_xmodal_attention
    xmodal_mask._flex_xmodal_attention = lambda *a, **k: calls.append(1) or flex_attention(*a, **k)
    inputs = {
        key: [v.cuda() for v in value] if isinstance(value, list) else value
        for key, value in batch().items()
    }
    inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    def run(model):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inputs).loss
        loss.backward()
        return loss.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        sdpa_loss, sdpa_grads = run(sdpa)
        # The registry route is process-wide; unflagged layers still run stock SDPA.
        assert not calls
        flex_loss, flex_grads = run(flex)
    finally:
        torch.backends.cuda.enable_cudnn_sdp(cudnn)
    assert len(calls) == len(flex.model.layers)
    torch.testing.assert_close(flex_loss, sdpa_loss, rtol=2e-2, atol=2e-2)
    for name, grad in sdpa_grads.items():
        scale = grad.abs().max().clamp_min(1e-6)
        assert (flex_grads[name] - grad).abs().max() / scale < 5e-2, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention kernels need CUDA")
def test_flex_causal_attention_matches_sdpa_on_cuda():
    run_in_clean_interpreter("flex_causal_attention_matches_sdpa_on_cuda")


def compiled_tower_layers_match_eager_on_cuda():
    eager = shared_ffn_tower_model(pytest.MonkeyPatch()).cuda()
    compiled = copy.deepcopy(eager)
    flags = dict(autocast_activations=True, routed_expert_select=True, tower_visual_rows_only=True)
    configure_training_throughput(eager, throughput_args(**flags))
    record = configure_training_throughput(
        compiled, throughput_args(**flags, compile_tower_layers=True)
    )
    assert record["applied"]["compiled_tower_layers"] == 3
    inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in tower_batch().items()}

    def run(model):
        # fp32: compiled kernels must reproduce the eager computation; under bf16
        # autocast this toy width only shows their different rounding.
        model.zero_grad(set_to_none=True)
        loss = model(**inputs).loss
        loss.backward()
        return loss.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        eager_loss, eager_grads = run(eager)
        # The first compiled call traces; the second runs the compiled graphs.
        run(compiled)
        compiled_loss, compiled_grads = run(compiled)
    finally:
        torch.backends.cuda.enable_cudnn_sdp(cudnn)
    torch.testing.assert_close(compiled_loss, eager_loss, rtol=1e-5, atol=1e-5)
    assert compiled_grads.keys() == eager_grads.keys()
    for name, grad in eager_grads.items():
        scale = grad.abs().max().clamp_min(1e-6)
        assert (compiled_grads[name] - grad).abs().max() / scale < 1e-4, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled kernels need CUDA")
def test_compiled_tower_layers_match_eager_on_cuda():
    run_in_clean_interpreter("compiled_tower_layers_match_eager_on_cuda")


def compiled_routed_expert_rows_match_eager_on_cuda():
    eager = control_arm_model(head_dim=16).cuda()
    compiled = copy.deepcopy(eager)
    flags = dict(routed_expert_select=True, routed_expert_rows=True)
    configure_training_throughput(eager, throughput_args(**flags))
    record = configure_training_throughput(
        compiled, throughput_args(**flags, compile_decoder_layers=True)
    )
    assert record["applied"]["routed_expert_rows"] == 8

    def on_cuda(inputs):
        return {
            k: [v.cuda() for v in value]
            if isinstance(value, list)
            else value.cuda()
            if isinstance(value, torch.Tensor)
            else value
            for k, value in inputs.items()
        }

    def run(model, inputs):
        # fp32, as in compiled_tower_layers_match_eager_on_cuda.
        model.zero_grad(set_to_none=True)
        loss = model(**inputs).loss
        loss.backward()
        return loss.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        # Mixed, then text-only (no visual rows), then mixed again: the row
        # counts change between calls and the compiled layers follow them.
        for inputs in (batch(), text_only_batch(), batch()):
            inputs = on_cuda(inputs)
            eager_loss, eager_grads = run(eager, inputs)
            compiled_loss, compiled_grads = run(compiled, inputs)
            torch.testing.assert_close(compiled_loss, eager_loss, rtol=1e-5, atol=1e-5)
            assert compiled_grads.keys() == eager_grads.keys()
            for name, grad in eager_grads.items():
                assert max_scaled_diff(compiled_grads[name], grad) < 1e-4, name
    finally:
        torch.backends.cuda.enable_cudnn_sdp(cudnn)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled kernels need CUDA")
def test_compiled_routed_expert_rows_match_eager_on_cuda():
    run_in_clean_interpreter("compiled_routed_expert_rows_match_eager_on_cuda")


@pytest.mark.parametrize("suffix_padded", [True, False])
def test_unpad_image_rows_by_slice_matches_boolean_index(suffix_padded):
    from vlm.models.modeling_vlm import unpad_image_rows

    torch.manual_seed(0)
    masks = torch.tensor([[1] * 6, [1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    if not suffix_padded:
        masks[1] = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.bool)
    features = torch.randn(3, 6, 4, requires_grad=True)
    weights = torch.randn(3, 6, 4)
    grads = []
    rows = []
    for by_slice in (False, True):
        features.grad = None
        out = unpad_image_rows(features, masks, by_slice=by_slice)
        sum((row * weights[index, : len(row)]).sum() for index, row in enumerate(out)).backward()
        rows.append([row.detach() for row in out])
        grads.append(features.grad.clone())
    for reference, sliced in zip(*rows, strict=True):
        assert torch.equal(reference, sliced)
    assert torch.equal(grads[0], grads[1])


def test_slice_image_padding_flag_sets_the_model_dial():
    model = control_arm_model()
    configure_training_throughput(model, throughput_args(slice_image_padding=True))
    assert model.config.slice_image_padding is True
    configure_training_throughput(model, throughput_args())
    assert model.config.slice_image_padding is False
