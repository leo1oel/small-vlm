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
