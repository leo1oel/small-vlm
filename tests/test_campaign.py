"""The campaign launcher (devtools/campaign.py): every arm composes at every size it
names, the 64k-token slice contract holds, comparisons refuse mismatched slices, and
the WSD ladder branches from the right steps."""

import argparse
import json
import subprocess
from pathlib import Path

import campaign
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from vlm.vlm import CONFIG_PATH

DEVTOOLS = Path(__file__).resolve().parents[1] / "devtools"


@pytest.fixture(autouse=True)
def profile(monkeypatch, tmp_path):
    monkeypatch.setenv("VLM_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("VLM_CHECKPOINTS", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("VLM_EXPERIMENT", "2026-10-14-test")
    monkeypatch.setenv("VLM_CLUSTER", "testcluster")
    monkeypatch.delenv("VLM_RECAP558K_WDS", raising=False)


def _args(arm, size="0.6b", **kwargs):
    values = dict(
        arm=arm,
        size=size,
        seed=42,
        schedule="cosine",
        mode="full",
        root=None,
        stage1=None,
        teacher=None,
        init_state=None,
        steps=None,
        max_steps=None,
        overrides=[],
    )
    values.update(kwargs)
    return argparse.Namespace(**values)


def _inputs(arm, size):
    extra = {}
    if campaign.ARMS[arm].teacher_keys:
        extra["teacher"] = "/ckpt/x-sig/checkpoint-22667"
    if campaign.ARMS[arm].init_state:
        extra["init_state"] = "/init/state.safetensors"
    if campaign.ARMS[arm].stage1 and size in ("4b", "8b"):
        extra["stage1"] = f"/ckpt/s1-{size}/checkpoint-12520"
    return extra


def _compose(plan):
    overrides = [o for o in plan.overrides if not o.startswith("hydra.")]
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        return compose(config_name=plan.config, overrides=overrides)


CASES = [(arm.name, size) for arm in campaign.ARMS.values() for size in arm.sizes]


@pytest.mark.parametrize("arm,size", CASES)
def test_every_arm_composes_at_every_size(arm, size):
    spec = campaign.ARMS[arm]
    gpus = campaign.SIZES[size].stage1_gpus if spec.kind == "stage1" else campaign.SIZES[size].gpus
    plan = campaign.make_plan(_args(arm, size, **_inputs(arm, size)), gpus, min(gpus, 8))
    cfg = _compose(plan)
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    hf_name = campaign.SIZES[size].hf_name
    assert cfg.model.language_model.hf_name == hf_name
    assert cfg.trainer.output_dir == plan.out and cfg.trainer.seed == 42
    if spec.kind == "stage1":
        # s1-arm-e-mix repeats the bf16-autocast teacher of the ImageNet Stage-1 it is
        # compared with, so only the image source differs between the two priors.
        assert cfg.trainer.teacher_compute == ("autocast" if arm == "s1-arm-e-mix" else "fp32")
        assert plan.hub_online == (cfg.dataset.type == "hf_stream_mix")
        global_batch = (
            gpus * cfg.trainer.per_device_train_batch_size * cfg.trainer.gradient_accumulation_steps
        )
        assert global_batch == 1024
        assert cfg.model.visual_distill.num_source_layers == campaign.SIZES[size].layers
        return
    # Section 5.1: 64k tokens per step, fp32 teacher compute, no read token, EOS terminal,
    # LR 2e-5 everywhere unless the arm varies it, AdamW 0.9/0.999, WD 0, clip 1.0.
    tokens = gpus * cfg.trainer.gradient_accumulation_steps * cfg.dataset.batch_token_budget
    assert tokens == campaign.TOKENS_PER_STEP
    assert cfg.trainer.deepspeed == campaign.SIZES[size].deepspeed
    assert cfg.trainer.teacher_compute == "fp32" and cfg.trainer.bf16
    assert not cfg.model.language_model.plain_caption_read_token
    assert cfg.model.language_model.plain_caption_terminal == "eos"
    assert cfg.trainer.adam_beta1 == 0.9 and cfg.trainer.max_grad_norm == 1.0
    assert cfg.trainer.adam_beta2 == (0.95 if arm == "n5-beta2" else 0.999)
    assert set(cfg.trainer.weight_decay.values()) == {0.0}
    if not arm.startswith(("d27-", "n2")):
        assert set(cfg.trainer.learning_rate.values()) - {None} == {2e-5}
    assert cfg.dataset.stream_seed_offset == 0
    assert cfg.trainer.max_steps == plan.max_steps
    # Every native front end: 16-px NaFlex patches, at most 256 per image, no LayerNorm stem.
    if cfg.model.visual_encoder.hf_name is None:
        assert cfg.model.connector.type == "vision_distill_patch"
        assert cfg.model.visual_encoder.patch_size == 16
        assert cfg.model.visual_encoder.max_soft_tokens == 256
        assert cfg.model.visual_encoder.pooling_kernel_size == 1
        if not arm.startswith("n9-causal"):
            assert cfg.model.cross_modal_mask.mode == "image_encoder"
            assert list(cfg.model.cross_modal_mask.window) == [1, campaign.SIZES[size].layers]
        if cfg.model.vision_distill_transplant.enabled:
            assert cfg.model.vision_distill_transplant.num_layers == campaign.SIZES[size].layers
    else:
        assert cfg.model.visual_encoder.hf_name == "google/siglip2-so400m-patch16-naflex"
        assert cfg.trainer.attn_implementation == "sdpa"


@pytest.mark.parametrize(
    "arm,shared",
    [
        ("x-none", True),
        ("x-dist", True),
        ("pt1-x-dist", True),
        ("x-sig", False),
        ("n-none", False),
        ("n-dist", False),
        # N-dist's caption-trained backbone as a tower keeps the FFN it was trained with.
        ("n2b-ndist-tower-sig-lm", False),
    ],
)
@pytest.mark.parametrize("size", ["0.6b", "1.7b"])
def test_external_arm_e_towers_share_the_readers_ffn(arm, shared, size):
    # E1.1: the native arms add only visual Q/K/V/O and a stem to the language model,
    # so the ARM-E tower arms run the reader's FFN instead of a private 28-layer copy,
    # at 0.6B (Phase 1a) and at 1.7B (Phase 1b), whose tower is a Qwen3-1.7B stack.
    gpus = campaign.SIZES[size].gpus
    plan = campaign.make_plan(_args(arm, size, **_inputs(arm, size)), gpus, gpus)
    assert _compose(plan).model.arm_e_shared_ffn is shared


def test_slices_carry_64k_tokens_and_zero2_from_4b():
    for size in campaign.SIZES.values():
        assert size.gpus * size.grad_accum * size.token_budget == 64_000
        assert (size.deepspeed == "zero2.json") == (size.name in {"4b", "8b"})
    assert [campaign.SIZES[s].gpus for s in ("0.6b", "1.7b", "4b", "8b")] == [4, 8, 16, 16]


def test_full_runs_refuse_another_slice_but_smoke_takes_any():
    with pytest.raises(SystemExit, match="needs the 4-GPU slice"):
        campaign.make_plan(_args("n-none"), 8, 8)
    plan = campaign.make_plan(_args("n-none", mode="smoke"), 1, 1)
    assert plan.segment_steps == 4 and plan.out.endswith("cosine-smoke")
    assert "trainer.milestone_save_steps=[]" in plan.overrides
    assert sum(o.startswith("trainer.milestone_save_steps=") for o in plan.overrides) == 1


def test_a_campaign_root_holds_one_slice_per_size(tmp_path):
    plan = campaign.make_plan(_args("n-none"), 4, 4)
    root = campaign.campaign_root(plan)
    campaign.check_slice(root, plan, "tillicum")
    campaign.check_slice(root, campaign.make_plan(_args("x-sig", seed=43), 4, 4), "tillicum")
    with pytest.raises(SystemExit, match="slice differs"):
        campaign.check_slice(root, plan, "seed")  # another cluster
    record = json.loads((root / "slices/0.6b.json").read_text())
    assert record["gpus"] == 4 and record["grad_accum"] == 2 and record["token_budget"] == 8000


def test_fast_throughput_profile_compiles_and_doubles_accumulated_microbatches():
    plan = campaign.make_plan(_args("n-dist", throughput="fast"), 4, 4)
    assert (plan.grad_accum, plan.token_budget, plan.throughput) == (1, 16000, "fast")
    assert "dataset.batch_token_budget=16000" in plan.overrides
    assert "trainer.gradient_accumulation_steps=1" in plan.overrides
    assert set(campaign.THROUGHPUT_FAST) <= set(plan.overrides)
    assert plan.out.endswith("/cosine") and plan.run.endswith("-cosine-fast")
    composed = _compose(plan)
    assert composed.trainer.compile_decoder_layers and composed.trainer.compile_tower_layers
    assert composed.trainer.routed_expert_rows
    assert not _compose(campaign.make_plan(_args("n-dist"), 4, 4)).trainer.routed_expert_rows
    assert composed.dataset.batch_token_budget == 16000
    # Without accumulation to halve (1.7B: 8 x GA 1 x 8k) only the compiled layers change.
    wide = campaign.make_plan(_args("n-dist", "1.7b", throughput="fast"), 8, 8)
    assert (wide.grad_accum, wide.token_budget) == (1, 8000)
    assert set(campaign.THROUGHPUT_FAST) <= set(wide.overrides)
    # A bench of the profile does not share the default bench's directory.
    bench = campaign.make_plan(_args("n-dist", mode="bench", throughput="fast"), 1, 1)
    assert bench.out.endswith("cosine-bench-fast")
    default = campaign.make_plan(_args("n-dist"), 4, 4)
    assert not set(campaign.THROUGHPUT_FAST) & set(default.overrides)
    with pytest.raises(SystemExit, match="caption arms"):
        campaign.make_plan(_args("s1-arm-e", throughput="fast"), 4, 4)


@pytest.mark.parametrize("size,gpus", [("0.6b", 4), ("1.7b", 8)])
def test_a_campaign_root_never_mixes_throughput_profiles(size, gpus):
    default = campaign.make_plan(_args("n-dist", size), gpus, gpus)
    fast = campaign.make_plan(_args("n-dist", size, throughput="fast"), gpus, gpus)
    root = campaign.campaign_root(default)
    campaign.check_slice(root, default, "tillicum")
    # Records predating the profiles carry no throughput key and stay default.
    assert "throughput" not in json.loads((root / f"slices/{size}.json").read_text())
    with pytest.raises(SystemExit, match="slice differs"):
        campaign.check_slice(root, fast, "tillicum")
    (root / f"slices/{size}.json").unlink()
    campaign.check_slice(root, fast, "tillicum")
    campaign.check_slice(root, fast, "tillicum")
    with pytest.raises(SystemExit, match="slice differs"):
        campaign.check_slice(root, default, "tillicum")


def test_seeds_change_the_sample_order_and_seed_42_keeps_it():
    assert "dataset.stream_seed_offset=0" in campaign.make_plan(_args("n-none"), 4, 4).overrides
    assert (
        "dataset.stream_seed_offset=1"
        in campaign.make_plan(_args("n-none", seed=43), 4, 4).overrides
    )


def test_inputs_are_required_where_the_arm_reads_them():
    with pytest.raises(SystemExit, match="needs --stage1"):
        campaign.make_plan(_args("n-dist", "4b"), 16, 8)
    with pytest.raises(SystemExit, match="needs --teacher"):
        campaign.make_plan(_args("d26-logit-kd"), 4, 4)
    with pytest.raises(SystemExit, match="needs --init-state"):
        campaign.make_plan(_args("pt1-x-sig"), 4, 4)
    with pytest.raises(SystemExit, match="reads no Stage-1"):
        campaign.make_plan(_args("x-sig", stage1="/x"), 4, 4)
    with pytest.raises(SystemExit, match="defined for sizes"):
        campaign.make_plan(_args("d28-avr", "1.7b"), 8, 8)
    plan = campaign.make_plan(_args("n-dist"), 4, 4)
    assert any(o.endswith("arm-e-attn-copy/checkpoint-12520") for o in plan.overrides)


def test_wsd_ladder_branches_from_the_main_runs_stable_phase():
    main = campaign.make_plan(_args("x-sig", schedule="wsd"), 4, 4)
    assert main.max_steps == 90668
    milestones = next(o for o in main.overrides if o.startswith("trainer.milestone_save_steps="))
    for rung, total in campaign.LADDER.items():
        if rung != "5.3m":
            branch = campaign.make_plan(_args("x-sig", schedule=f"wsd-{rung}"), 4, 4)
            start = total - round(0.2 * total)
            assert branch.max_steps == total
            assert (
                f"trainer.branch_from_checkpoint={Path(main.out)}/checkpoint-{start}"
                in branch.overrides
            )
            assert f",{start}," in milestones or milestones.endswith(f",{start}]")
            cfg = _compose(branch)
            assert cfg.trainer.lr_scheduler_type == "warmup_stable_decay"
            assert cfg.trainer.lr_scheduler_kwargs.num_decay_steps == total - start
            assert cfg.trainer.warmup_steps == 680
    assert campaign.branch_step(850) == 680  # the 0.05M branch starts as warmup ends


def test_wsd_schedule_holds_then_decays_linearly():
    import torch
    from transformers.optimization import get_scheduler

    for total in (850, 5667):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=2e-5)
        scheduler = get_scheduler(
            "warmup_stable_decay",
            optimizer,
            num_warmup_steps=680,
            num_training_steps=total,
            scheduler_specific_kwargs={
                "num_decay_steps": round(0.2 * total),
                "decay_type": "linear",
            },
        )
        lrs = []
        for _ in range(total):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        start = total - round(0.2 * total)
        assert lrs[start] == pytest.approx(2e-5)
        assert lrs[-1] < 2e-5 * (2 / round(0.2 * total) + 1e-9)


def test_plan_shell_round_trips_through_bash(tmp_path):
    plan = campaign.make_plan(_args("d27-n-dist-vlr3", overrides=["trainer.logging_steps=5"]), 4, 4)
    script = plan.shell() + 'printf "%s\\n" "$CAMPAIGN_CONFIG" "${CAMPAIGN_OVERRIDES[@]}"'
    lines = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert lines[0] == "exp-campaign-n-dist" and lines[1:] == plan.overrides
    assert "trainer.logging_steps=5" in lines


def test_bench_summary_reports_median_step_time_and_projections(tmp_path):
    run = tmp_path / "bench"
    checkpoint = run / "checkpoint-150"
    checkpoint.mkdir(parents=True)
    history = [
        {
            "step": step,
            "loss": 2.0,
            "step_time_s": 0.5 if step > 20 else 9.0,
            "num_input_tokens_seen": 34_000 * step,
            "samples_seen": 58 * step,
            "peak_memory_allocated_gib": 40.0,
        }
        for step in range(1, 151)
    ]
    (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": history}))
    (run / "campaign-plan-1.json").write_text(
        json.dumps({"arm": "n-none", "size": "0.6b", "world": 4})
    )
    summary = campaign.bench_summary(run)
    assert summary["median_step_time_s"] == 0.5
    assert summary["tokens_per_step"] == 34_000 and summary["samples_per_step"] == 58
    assert summary["gpu_hours_per_22667_steps"] == round(22667 * 0.5 / 3600 * 4, 1)
    assert json.loads((run / "bench.json").read_text()) == summary


def test_submit_hands_the_slice_to_submit_sh(capsys):
    assert campaign.main(["submit", "x-sig", "--size", "4b", "--seed", "43", "--dry-run"]) == 0
    line = capsys.readouterr().out
    assert "devtools/submit.sh slice --nodes=2 --ntasks-per-node=1 --gpus-per-node=" in line
    assert "devtools/train_campaign.slurm x-sig --size 4b --seed 43" in line
    assert (
        campaign.main(
            [
                "submit",
                "n-none",
                "--size",
                "0.6b",
                "--mode",
                "smoke",
                "--gpus",
                "1",
                "--sbatch=--qos=debug",
                "--dry-run",
                "--",
                "trainer.logging_steps=2",
            ]
        )
        == 0
    )
    line = capsys.readouterr().out
    assert (
        "--nodes=1" in line
        and "--qos=debug" in line
        and line.strip().endswith("-- trainer.logging_steps=2")
    )


def test_submit_sh_slice_shape_keeps_only_the_account_partition_and_qos(tmp_path):
    (tmp_path / "sbatch").write_text('#!/bin/sh\necho "$@"\n')
    (tmp_path / "sbatch").chmod(0o755)
    result = subprocess.run(
        ["bash", str(DEVTOOLS / "submit.sh"), "slice", "--nodes=2", "x.slurm"],
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "VLM_RUNS_ROOT": str(tmp_path),
            "VLM_SBATCH_TRAIN": "--account=a --qos=q --partition=p --gpus=h200:4 --cpus-per-task=32 --mem=500G",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split()[:4] == [
        "--account=a",
        "--qos=q",
        "--partition=p",
        f"--output={tmp_path}/logs/%x-%j.out",
    ]
    assert "--gpus=h200:4" not in result.stdout and "--mem=500G" not in result.stdout


def test_a_full_run_chains_tier_a_evaluation_after_training(capsys):
    assert (
        campaign.main(["submit", "n-dist", "--size", "0.6b", "--eval-milestones", "--dry-run"]) == 0
    )
    lines = capsys.readouterr().out.splitlines()
    run = "n-dist-0p6b-s42-cosine"
    final = [line for line in lines if "eval_tier_a.sh" in line and "--milestone" not in line]
    assert len(final) == 1 and f"/{run}" not in final[0].split()[1]
    assert final[0].split()[1].endswith("n-dist/0.6b/s42/cosine/checkpoint-22667")
    assert f"eval/{run} --name 2026-10-14-test-{run} --after" in final[0]
    milestones = [line for line in lines if "--milestone" in line]
    assert [line.split()[1].rsplit("-", 1)[1] for line in milestones] == [
        "1000",
        "2500",
        "5000",
        "10000",
    ]
    assert campaign.main(["submit", "n-dist", "--size", "0.6b", "--no-eval", "--dry-run"]) == 0
    assert "eval_tier_a.sh" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "arm,path",
    [
        ("n-twopass", "two_pass"),
        ("n-twopass-sep", "two_pass"),
        ("n-loop", "two_pass"),
        ("n-twopass-rsep", "two_pass"),
        ("n-none-twopass", "two_pass"),
        ("n-twopass-cut14", "two_pass"),
        ("n-twopass-insert14", "two_pass"),
        ("n-midswitch", "single"),
        ("n-selfdistill", "single"),
        ("n-selfdistill-own", "single"),
        ("n-dist", "single"),
        ("x-sig", "single"),
    ],
)
def test_tier_a_scores_two_pass_arms_on_their_two_pass_path(arm, path, capsys):
    # An arm trained on the two-pass CE alone (single_pass_ce false) never trains its
    # single-pass read-out, so the chained tier A reads its two-pass path; Arm S and
    # every single-pass arm keep the unchanged single-pass command.
    assert campaign.main(["submit", arm, "--size", "0.6b", "--eval-milestones", "--dry-run"]) == 0
    evals = [line for line in capsys.readouterr().out.splitlines() if "eval_tier_a.sh" in line]
    assert len(evals) == 5
    if path == "two_pass":
        assert all(line.startswith("SELF_DISTILL_PATH=two_pass ") for line in evals)
    else:
        assert not any("SELF_DISTILL_PATH" in line for line in evals)


def test_tier_a_path_follows_a_cli_objective_override():
    args = _args("n-selfdistill-own", overrides=["model.self_distill.single_pass_ce=false"])
    assert campaign.eval_path(campaign.make_plan(args, 4, 4)) == "two_pass"
    assert campaign.eval_path(campaign.make_plan(_args("n-selfdistill-own"), 4, 4)) == "single"


def test_recap_558k_arms_stream_the_staged_copy_by_default(monkeypatch):
    plan = campaign.make_plan(_args("pt3-x-sig", max_steps=954), 4, 4)
    assert "dataset.wds_path=yiming/llava-recap-558k" in plan.overrides and plan.max_steps == 954
    monkeypatch.setenv("VLM_RECAP558K_WDS", "/data/llava-recap-558k")
    assert (
        "dataset.wds_path=/data/llava-recap-558k"
        in campaign.make_plan(_args("pt3-x-sig"), 4, 4).overrides
    )


# SMA-60's reader family and the only Hydra keys each arm changes from n-dist.
SMA60_READERS = {
    "n-reader": {"source_routed_attention.mode": "conditional_image_reader"},
    "n-reader-avr": {
        "source_routed_attention.mode": "conditional_image_reader",
        "source_routed_attention.conditional_query_gate": True,
    },
    "n-reader-sep": {
        "source_routed_attention.mode": "conditional_image_reader",
        "source_routed_attention.conditional_separate_sources": True,
    },
    "n-reader-text-kv": {
        "source_routed_attention.mode": "conditional_image_reader",
        "source_routed_attention.conditional_separate_sources": True,
        "source_routed_attention.conditional_text_kv_image_read": True,
    },
    "n-reader-kv-copy": {"separate_image_reader.enabled": True},
    "n-reader-gains": {
        "separate_image_reader.enabled": True,
        "separate_image_reader.reuse_native_projections": True,
        "separate_image_reader.reader_lr_multiplier": 10.0,
    },
}


def _flat(tree, prefix=""):
    if not isinstance(tree, dict):
        return {prefix: tree}
    flat = {}
    for key, value in tree.items():
        flat.update(_flat(value, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def _recipe(arm, size):
    gpus = campaign.SIZES[size].gpus
    container = OmegaConf.to_container(
        _compose(campaign.make_plan(_args(arm, size), gpus, gpus)), resolve=True
    )
    # The run's name and directory and the model file's name follow the arm.
    container["model"].pop("name")
    container["trainer"].pop("run_name")
    container["trainer"].pop("output_dir")
    return _flat(container)


@pytest.mark.parametrize("size", ["0.6b", "1.7b"])
@pytest.mark.parametrize("arm", SMA60_READERS)
def test_sma60_readers_differ_from_n_dist_by_the_reader_alone(arm, size):
    # SMA-60 reuses SMA-58's n-dist run as every reader's comparator, so a reader arm is
    # n-dist's CE-only recipe (no retention, no teacher, the same Stage-1 transplant, data
    # order and slice) with only the reader's keys changed.
    assert campaign.ARMS[arm].experiment == "SMA-60"
    base, reader = _recipe("n-dist", size), _recipe(arm, size)
    assert set(reader) == set(base)
    changed = {key: value for key, value in reader.items() if value != base[key]}
    assert changed == {f"model.{key}": value for key, value in SMA60_READERS[arm].items()}
    assert not reader["model.vision_distill_transplant.continue_distillation"]


# SMA-65's two arms and the only Hydra keys each changes from the arm it is compared with.
SMA65_ARMS = {
    "n-twopass": (
        "n-selfdistill-own",
        {"self_distill.single_pass_ce": False, "self_distill.kl_weight": 0.0},
    ),
    "n-twopass-sep": ("n-twopass", {"self_distill.second_pass_image_reader": True}),
}


@pytest.mark.parametrize("arm", SMA65_ARMS)
def test_sma65_arms_differ_by_the_objective_and_the_reader_alone(arm):
    # P is S-own's recipe (data order, slice, init, teacher norms and connector) with the
    # objective changed to the two-pass CE alone; P+R is P with the second-pass reader.
    assert campaign.ARMS[arm].experiment == "SMA-65"
    reference, keys = SMA65_ARMS[arm]
    base, recipe = _recipe(reference, "0.6b"), _recipe(arm, "0.6b")
    assert set(recipe) == set(base)
    changed = {key: value for key, value in recipe.items() if value != base[key]}
    assert changed == {f"model.{key}": value for key, value in keys.items()}
    assert recipe["model.self_distill.enabled"] and recipe["model.self_distill.teacher_norms"]


# The P early-read arms and the only Hydra keys each changes from the arm it is compared with.
EARLY_READ_ARMS = {
    "n-twopass-cut14": ("n-twopass", {"self_distill.second_pass_text_image_cut_layers": 14}),
    "n-twopass-insert14": (
        "n-twopass-cut14",
        {"self_distill.second_pass_image_insert_layer": 14},
    ),
}


@pytest.mark.parametrize("arm", EARLY_READ_ARMS)
def test_early_read_arms_differ_from_p_by_the_split_alone(arm):
    # A is P's recipe (objective, teacher norms and connector, init, data order, slice,
    # schedule, seed) with the second pass's text->image cut in layers 1-14; M is A with
    # the second pass's image rows inserted at layer 15 instead.
    assert campaign.ARMS[arm].experiment == "P-early"
    reference, keys = EARLY_READ_ARMS[arm]
    base, recipe = _recipe(reference, "0.6b"), _recipe(arm, "0.6b")
    assert set(recipe) == set(base)
    changed = {key: value for key, value in recipe.items() if value != base[key]}
    assert changed == {f"model.{key}": value for key, value in keys.items()}
    assert not recipe["model.self_distill.single_pass_ce"]
    assert recipe["model.self_distill.kl_weight"] == 0.0
    assert not recipe["model.self_distill.second_pass_image_reader"]


def test_midswitch_differs_from_n_dist_by_the_visual_attention_layers_alone():
    # The section 6 2x2's mid-switch arm is N-dist's recipe (Stage-1 transplant, data
    # order, slice, schedule, CE only) with ARM-E's visual Q/K/V/O kept in layers 1-14
    # only, so image rows run the text projections from layer 15 on.
    assert campaign.ARMS["n-midswitch"].experiment == "midswitch"
    base, recipe = _recipe("n-dist", "0.6b"), _recipe("n-midswitch", "0.6b")
    assert set(recipe) == set(base)
    changed = {key: value for key, value in recipe.items() if value != base[key]}
    assert changed == {"model.visual_expert.layers": list(range(14))}
    assert base["model.visual_expert.layers"] is None
    assert recipe["model.visual_expert.attention"] and not recipe["model.visual_expert.norm"]
    assert recipe["model.cross_modal_mask.mode"] == "image_encoder"
    assert not recipe["model.vision_distill_transplant.continue_distillation"]


# SMA-66's two reader controls and the only Hydra key each changes from its comparator.
SMA66_READERS = {
    "n-twopass-rsep": ("n-twopass-sep", {"self_distill.second_pass_separate_sources": True}),
    "n-reader-joint": ("n-reader-sep", {"source_routed_attention.conditional_joint_mass": True}),
}


def _changed(arm, reference):
    base, recipe = _recipe(reference, "0.6b"), _recipe(arm, "0.6b")
    assert set(recipe) == set(base)
    return {key: value for key, value in recipe.items() if value != base[key]}


@pytest.mark.parametrize("arm", SMA66_READERS)
def test_sma66_readers_differ_from_their_comparators_by_one_key(arm):
    # P+SEP is SMA-65's P+R with the mixed read removed from the second pass (and so
    # P with R-SEP proper there); R-JOINT is SMA-60's R-SEP with the joint softmax mass.
    assert campaign.ARMS[arm].experiment == "SMA-66"
    reference, keys = SMA66_READERS[arm]
    assert _changed(arm, reference) == {f"model.{key}": value for key, value in keys.items()}


def test_sma66_p_none_is_n_none_trained_as_p():
    # P-none differs from E1.1's N-none by exactly the keys SMA-65's P differs from N-dist
    # by: the two-pass objective, S-own's second-pass norms and connector, nothing else.
    assert campaign.ARMS["n-none-twopass"].experiment == "SMA-66"
    assert campaign.ARMS["n-none-twopass"].stage1 is None
    assert _changed("n-none-twopass", "n-none") == _changed("n-twopass", "n-dist")
    assert _changed("n-twopass", "n-dist") == {
        "model.self_distill.enabled": True,
        "model.self_distill.teacher_norms": True,
        "model.self_distill.teacher_connector": True,
        "model.self_distill.single_pass_ce": False,
        "model.self_distill.kl_weight": 0.0,
    }
    # And P-none differs from P exactly as N-none differs from N-dist: the visual prior.
    assert _changed("n-none-twopass", "n-twopass") == _changed("n-none", "n-dist")
