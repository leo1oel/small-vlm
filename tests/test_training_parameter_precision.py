from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vlm.train.train import prepare_trainable_parameter_precision


def _args(**overrides):
    return SimpleNamespace(
        **({"bf16": True, "fp16": False, "deepspeed": None, "fsdp": []} | overrides)
    )


def test_promotion_preserves_values_parameter_identity_and_frozen_storage():
    model = nn.Module()
    model.weight = nn.Parameter(torch.tensor([0.02, -0.001, 1.0], dtype=torch.bfloat16))
    model.alias = model.weight
    model.frozen = nn.Parameter(torch.tensor([3.0], dtype=torch.bfloat16), requires_grad=False)
    before = model.weight.detach().float().clone()
    identity = id(model.weight)
    assert prepare_trainable_parameter_precision(model, _args()) == 3
    assert id(model.weight) == identity and model.alias is model.weight
    assert model.weight.dtype == torch.float32
    assert model.frozen.dtype == torch.bfloat16
    torch.testing.assert_close(model.weight, before, rtol=0, atol=0)
    assert prepare_trainable_parameter_precision(model, _args()) == 0


@pytest.mark.parametrize(
    "overrides",
    [{"deepspeed": {"zero_optimization": {"stage": 2}}}, {"fsdp": ["full_shard"]}, {"bf16": False}],
)
def test_backend_owned_or_non_amp_precision_is_not_changed(overrides):
    model = nn.Linear(2, 1).bfloat16()
    assert prepare_trainable_parameter_precision(model, _args(**overrides)) == 0
    assert model.weight.dtype == torch.bfloat16


def test_fp16_storage_is_promoted_and_late_promotion_is_rejected():
    model = nn.Linear(1, 1).half()
    assert prepare_trainable_parameter_precision(model, _args(bf16=False, fp16=True)) == 2
    model.bfloat16()
    model.weight.grad = torch.ones_like(model.weight)
    with pytest.raises(RuntimeError, match="before computing gradients"):
        prepare_trainable_parameter_precision(model, _args())


def test_small_updates_accumulate_and_optimizer_resume_is_exact(tmp_path):
    model = nn.Linear(1, 1, bias=False).bfloat16()
    model.weight.data.fill_(0.02)
    legacy = nn.Parameter(model.weight.detach().clone())
    start = model.weight.detach().float().clone()
    prepare_trainable_parameter_precision(model, _args())
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0, fused=True)
    old_optimizer = torch.optim.AdamW([legacy], lr=2e-5, weight_decay=0, fused=True)

    def update(parameter, opt):
        parameter.grad = torch.ones_like(parameter)
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(50):
        update(model.weight, optimizer)
        update(legacy, old_optimizer)
    path = tmp_path / "resume.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    restored = nn.Linear(1, 1, bias=False).bfloat16()
    prepare_trainable_parameter_precision(restored, _args())
    state = torch.load(path, weights_only=True)
    restored.load_state_dict(state["model"])
    resumed_opt = torch.optim.AdamW(restored.parameters(), lr=2e-5, weight_decay=0, fused=True)
    resumed_opt.load_state_dict(state["optimizer"])
    for _ in range(50):
        update(model.weight, optimizer)
        update(restored.weight, resumed_opt)
        update(legacy, old_optimizer)
    torch.testing.assert_close(legacy.float(), start, atol=0, rtol=0)
    torch.testing.assert_close(model.weight, start - 0.002, atol=2e-7, rtol=0)
    torch.testing.assert_close(restored.weight, model.weight, atol=0, rtol=0)
    assert resumed_opt.state[restored.weight]["exp_avg"].dtype == torch.float32
    assert resumed_opt.state[restored.weight]["exp_avg_sq"].dtype == torch.float32


def test_aux_ce_logs_average_microbatches_not_accumulation_sum():
    from vlm.train.vlm_trainer import reduce_counted_components

    # Different component counts exercise conditional auxiliary logging.
    result = reduce_counted_components(
        {
            "ce_final": torch.tensor(10.0),
            "ce_final_microbatches": torch.tensor(4.0),
            "ce_aux": torch.tensor(9.0),
            "ce_aux_microbatches": torch.tensor(3.0),
            "caption_ce_sum": torch.tensor(21.0),
            "caption_valid_tokens": torch.tensor(7.0),
        },
        world_size=1,
    )
    assert result["ce_final"].item() == 2.5
    assert result["ce_aux"].item() == 3.0
    assert result["caption_ce"].item() == 3.0
    assert "ce_final_microbatches" not in result


def test_weight_decay_reaches_only_matrices_and_keeps_legacy_resume(tmp_path):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    from vlm.train.optimizer import configure_optimizers
    from vlm.train.training_arguments import TrainingArguments

    model = nn.Module()
    model.norm = Qwen3RMSNorm(3)
    model.native_norm = nn.RMSNorm(3)
    model.embedding = nn.Embedding(5, 3)
    model.projection = nn.Linear(3, 2)
    model.bare_gain = nn.Parameter(torch.ones(3))
    args = TrainingArguments(
        output_dir=str(tmp_path), language_model_lr=1e-4, language_model_wd=0.01, report_to=[]
    )
    groups = configure_optimizers(model, args)
    decay = {id(p): group["weight_decay"] for group in groups for p in group["params"]}
    assert decay[id(model.norm.weight)] == 0
    assert decay[id(model.native_norm.weight)] == 0
    assert decay[id(model.projection.bias)] == 0
    assert decay[id(model.embedding.weight)] == 0
    assert decay[id(model.bare_gain)] == 0
    assert decay[id(model.projection.weight)] == 0.01
    assert len(decay) == sum(len(g["params"]) for g in groups)
    assert len(decay) == len(list(model.parameters()))

    args.weight_decay_matrices_only = False
    legacy = configure_optimizers(model, args)
    legacy_decay = {id(p): g["weight_decay"] for g in legacy for p in g["params"]}
    assert legacy_decay[id(model.norm.weight)] == 0.01
    assert legacy_decay[id(model.embedding.weight)] == 0.01
    assert legacy_decay[id(model.bare_gain)] == 0.01
    # Historical zero-WD runs must retain exact group membership/order, so
    # optimizer resume is compatible without a new flag or moment remapping.
    args.language_model_wd = 0.0
    zero_legacy = configure_optimizers(model, args)
    args.weight_decay_matrices_only = True
    zero_fixed = configure_optimizers(model, args)
    assert [[id(p) for p in g["params"]] for g in zero_fixed] == [
        [id(p) for p in g["params"]] for g in zero_legacy
    ]


def test_vlm_weight_decay_spares_norms_embeddings_and_bare_parameters(tmp_path):
    from test_model_bugfixes_t3 import _build_tiny_model

    from vlm.train.optimizer import configure_optimizers
    from vlm.train.training_arguments import TrainingArguments

    model = _build_tiny_model(
        learnable_query=True,
        query_token="<query>",
        query_token_index=-202,
        learnable_query_num_query=4,
    ).train()
    args = TrainingArguments(
        output_dir=str(tmp_path),
        language_model_lr=1e-4,
        language_model_wd=0.1,
        connector_lr=1e-3,
        connector_wd=0.1,
        report_to=[],
    )
    groups = configure_optimizers(model, args)
    decay = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    named = dict(model.named_parameters())
    decayed = sorted(name for name, p in named.items() if decay.get(id(p)))
    assert decayed and all(name.endswith(".weight") for name in decayed)
    for name in (
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.connector.projection_layer.pos_embedding",
        "learnable_query",
    ):
        assert decay[id(named[name])] == 0, name
    assert decay[id(named["model.layers.0.self_attn.q_proj.weight"])] == 0.1
    assert decay[id(named["model.layers.0.mlp.down_proj.weight"])] == 0.1


def test_optimizer_guard_rejects_half_precision_master(monkeypatch):
    from vlm.train.vlm_trainer import (
        ALLOW_LOW_PRECISION_MASTER_ENV,
        check_optimizer_parameter_precision,
    )

    monkeypatch.delenv(ALLOW_LOW_PRECISION_MASTER_ENV, raising=False)
    model = nn.Linear(2, 1).bfloat16()
    groups = [{"params": list(model.parameters())}]
    with pytest.raises(RuntimeError, match="half precision"):
        check_optimizer_parameter_precision(groups, _args())
    check_optimizer_parameter_precision(groups, _args(deepspeed={"zero_optimization": {}}))
    check_optimizer_parameter_precision(groups, _args(fsdp=["full_shard"]))
    monkeypatch.setenv(ALLOW_LOW_PRECISION_MASTER_ENV, "1")
    check_optimizer_parameter_precision(groups, _args())
    monkeypatch.delenv(ALLOW_LOW_PRECISION_MASTER_ENV)
    prepare_trainable_parameter_precision(model, _args())
    check_optimizer_parameter_precision([{"params": list(model.parameters())}], _args())


def test_reader_scalars_resume_exactly_because_promotion_precedes_checkpoint_load():
    """Paper-reader resumes used to round FP32 gains/biases to BF16: the wrapper
    promoted them only in create_optimizer, after HF loaded the checkpoint into
    BF16 storage. train() now promotes every trainable tensor before the trainer
    exists, so the checkpoint load lands in FP32 storage."""
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "src/vlm/train/train.py"
    train_fn = next(
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "train"
    )
    calls = {
        ast.unparse(node.func): node.lineno
        for node in ast.walk(train_fn)
        if isinstance(node, ast.Call)
    }
    assert calls["prepare_trainable_parameter_precision"] < calls["trainer.train"]

    attention = nn.Module()
    attention.source_balance = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    attention.image_reader_head_gain = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    saved = {
        "source_balance": torch.tensor([3.0007, -2.9993, 0.0101, 1.2345]),
        "image_reader_head_gain": torch.tensor([1.0003, 0.9991, 1.0101, 0.5555]),
    }
    prepare_trainable_parameter_precision(attention, _args())
    attention.load_state_dict(saved)
    for name, value in saved.items():
        assert getattr(attention, name).dtype == torch.float32
        assert torch.equal(getattr(attention, name), value)


def test_multihead_attention_projection_matrices_take_weight_decay():
    """nn.MultiheadAttention.in_proj_weight is a bare Parameter, so the DUNE
    projector's Q/K/V got no weight decay while its out_proj decayed (audit 3, 3.13)."""
    from vlm.train.optimizer import no_weight_decay_parameter_ids

    for kwargs in ({}, {"kdim": 6, "vdim": 4}):  # packed and separate Q/K/V weights
        attention = torch.nn.MultiheadAttention(8, 2, batch_first=True, **kwargs)
        exempt = no_weight_decay_parameter_ids(attention)
        named = dict(attention.named_parameters())
        decayed = sorted(name for name, p in named.items() if id(p) not in exempt)
        projections = (
            ["in_proj_weight"]
            if not kwargs
            else ["k_proj_weight", "q_proj_weight", "v_proj_weight"]
        )
        assert decayed == sorted([*projections, "out_proj.weight"])
