"""Launcher defaults that comparisons depend on.

The external ARM-E launcher defaulted to 2 GPUs x GA 2 x 12k tokens, so its
baseline saw 25% fewer images than the native 4 x 2 x 8k arms it is compared to.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "devtools/arm_e_encoder_caption.slurm"


def _defaults(env):
    source = LAUNCHER.read_text()
    block = source[source.index("TOKEN_BUDGET=") : source.index("EXTRA_OVERRIDES=")]
    script = block + 'echo "$TOKEN_BUDGET $GPUS_PER_NODE $GRAD_ACCUM"\n'
    result = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    return result.returncode, result.stdout.split(), result.stderr


def test_external_arm_e_launcher_defaults_to_native_contract():
    assert re.search(r"^#SBATCH --gpus=h200:4$", LAUNCHER.read_text(), re.MULTILINE)
    assert _defaults({})[:2] == (0, ["8000", "4", "2"])
    assert _defaults({"SLURM_GPUS_ON_NODE": "4"})[1] == ["8000", "4", "2"]


@pytest.mark.parametrize("gpus,grad_accum", [("1", "8"), ("2", "4"), ("8", "1")])
def test_other_gpu_counts_keep_eight_microbatches_per_step(gpus, grad_accum):
    code, values, _ = _defaults({"ARME_ENCODER_GPUS_PER_NODE": gpus})
    assert code == 0 and values == ["8000", gpus, grad_accum]
    assert _defaults({"ARME_ENCODER_GPUS_PER_NODE": "3"})[0] == 2


DEVTOOLS = LAUNCHER.parent
GUARD = DEVTOOLS / "run_dir_guard.sh"


def _guard(run_dir, max_steps, **env):
    script = f'source "{GUARD}"; guard_run_dir "{run_dir}" {max_steps}; echo ok'
    clean = {key: value for key, value in env.items() if value is not None}
    return subprocess.run(
        ["bash", "-c", script], env=clean, capture_output=True, text=True, check=False
    )


def test_run_dir_guard_accepts_fresh_and_refuses_finished_or_reused_dirs(tmp_path):
    assert _guard(tmp_path / "missing", 100).returncode == 0
    assert _guard(tmp_path, 100).returncode == 0  # exists, but holds no checkpoint
    (tmp_path / "checkpoint-0").mkdir()
    (tmp_path / "checkpoint-40").mkdir()
    reused = _guard(tmp_path, 100)
    assert reused.returncode == 4 and "RESUME=1" in reused.stderr
    assert _guard(tmp_path, 100, RESUME="1").returncode == 0
    assert _guard(tmp_path, 100, SLURM_RESTART_COUNT="1").returncode == 0  # Slurm requeue
    (tmp_path / "checkpoint-100").mkdir()
    for env in ({}, {"RESUME": "1"}, {"SLURM_RESTART_COUNT": "2"}):
        finished = _guard(tmp_path, 100, **env)
        assert finished.returncode == 3 and "checkpoint-100" in finished.stderr


def _external_run_identity(env):
    source = LAUNCHER.read_text()
    run_dir = re.search(r"^RUN_DIR=.*$", source, re.MULTILINE).group(0)
    wandb_id = re.search(r"^export WANDB_RUN_ID=.*$", source, re.MULTILINE).group(0)
    script = f'{run_dir}\n{wandb_id}\necho "$RUN_DIR"; echo "$WANDB_RUN_ID"\n'
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


def test_external_launcher_defaults_to_a_fresh_run_and_wandb_id():
    """The default RUN_DIR and W&B id pointed at the finished 2026-08-30 run, so a
    default submission auto-resumed its checkpoint-22667 on a different topology."""
    run_dir, wandb_id = _external_run_identity({"SLURM_JOB_ID": "987654321"})
    assert "20260830" not in run_dir and "20260830" not in wandb_id
    assert run_dir.endswith("/job-987654321")
    assert not Path(run_dir).exists()
    # A requeue keeps the job id, so it resumes the same directory and W&B run.
    assert _external_run_identity({"SLURM_JOB_ID": "987654321"}) == [run_dir, wandb_id]
    other_dir, other_id = _external_run_identity({"SLURM_JOB_ID": "987654322"})
    assert other_dir != run_dir and other_id != wandb_id
    assert 'guard_run_dir "$RUN_DIR" "$MAX_STEPS"' in LAUNCHER.read_text()


@pytest.mark.parametrize(
    "name,variable",
    [
        ("train_direct_caption_fp32.slurm", "DIRECT_CAPTION_ROOT"),
        ("train_read_shock_control.slurm", "READ_SHOCK_ROOT"),
        ("train_precision_control.slurm", "PRECISION_CONTROL_ROOT"),
    ],
)
def test_campaign_launchers_require_an_explicit_root(name, variable):
    """These launchers hard-coded the root of finished campaigns, so a relaunch
    resumed (and overwrote) a finished run instead of starting afresh."""
    source = (DEVTOOLS / name).read_text()
    root = re.search(r"^ROOT=.*$", source, re.MULTILINE).group(0)
    missing = subprocess.run(["bash", "-c", root], env={}, capture_output=True, text=True)
    assert missing.returncode != 0 and variable in missing.stderr
    given = subprocess.run(
        ["bash", "-c", f'{root}; echo "$ROOT"'],
        env={variable: "/new/campaign"},
        capture_output=True,
        text=True,
    )
    assert given.stdout.strip() == "/new/campaign"
    assert "source devtools/run_dir_guard.sh" in source and "guard_run_dir" in source


def test_eval_launcher_hashes_external_encoder_checkpoints(tmp_path):
    """External-encoder checkpoints have processor_config.json but no
    preprocessor_config.json; hashing the latter aborted the eval under set -e."""
    source = (DEVTOOLS / "eval_precision_control.slurm").read_text()
    line = re.search(r"^sha256sum .*$", source, re.MULTILINE).group(0)
    checkpoint, output = tmp_path / "checkpoint-22667", tmp_path / "eval"
    checkpoint.mkdir()
    output.mkdir()
    for name in ("model.safetensors", "config.json", "processor_config.json"):
        (checkpoint / name).write_text(name)
    result = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{line}"],
        env={"CHECKPOINT": str(checkpoint), "OUTPUT_DIR": str(output), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    hashed = (output / "checkpoint-sha256.txt").read_text()
    for name in ("model.safetensors", "config.json", "processor_config.json"):
        assert f"/{name}\n" in hashed


def test_external_yaml_matches_the_native_contract():
    """A direct -cn launch of the external config trained 12k tokens x GA 1."""
    from hydra import compose, initialize_config_dir

    from vlm.vlm import CONFIG_PATH

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name="exp-qwen3-arm-e-encoder-recap-caption")
    assert cfg.dataset.batch_token_budget == 8000
    assert cfg.trainer.gradient_accumulation_steps == 2
    assert not Path(cfg.trainer.output_dir).exists()


def test_launchers_record_commit_dirty_state_and_environment(tmp_path):
    """The direct, external and Stage-1 launchers recorded no commit, dirty state
    or environment, and the precision launcher no dirty state."""
    for name in (
        "arm_e_encoder_caption.slurm",
        "train_direct_caption_fp32.slurm",
        "train_read_shock_control.slurm",
        "train_precision_control.slurm",
        "eval_precision_control.slurm",
        "stage1_imagenet_visual_copy.slurm",
    ):
        assert "write_provenance" in (DEVTOOLS / name).read_text(), name
    script = f'REPO="{DEVTOOLS.parent}"; source "{DEVTOOLS}/launcher_provenance.sh"; write_provenance "{tmp_path}"'
    result = subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "SLURM_JOB_ID": "7"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    lines = (tmp_path / "env-torch-7.txt").read_text().splitlines()
    assert re.fullmatch(r"commit=[0-9a-f]{40} dirty=\d+ python=/.+", lines[0])
    assert re.fullmatch(r"cluster=\S+ host=\S+ gpus=.+", lines[2])
    assert "torch==" in (tmp_path / "env-freeze-7.txt").read_text()


CLUSTER_ENV = DEVTOOLS / "cluster_env.sh"


def _cluster_env(**env):
    script = (
        f'set -euo pipefail; REPO="{DEVTOOLS.parent}"; source "{CLUSTER_ENV}"; '
        'echo "$VLM_CLUSTER $VLM_HF_HOME $VLM_VENV $VLM_MODULES"'
    )
    return subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
    )


def test_cluster_profile_defaults_to_tillicum_and_yields_to_the_environment():
    """Launchers read cluster paths from devtools/clusters/<name>.sh; Tillicum's values
    must stay what the launchers hard-coded before, and any can be overridden per job."""
    default = _cluster_env()
    assert default.returncode == 0, default.stderr
    assert default.stdout.split() == [
        "tillicum",
        "/gpfs/scrubbed/jiawei/hf",
        "/gpfs/scrubbed/jiawei/venvs/small-vlm-t214",
        "gcc/13.4.0",
        "cuda/13.0.0",
    ]
    assert _cluster_env(VLM_HF_HOME="/elsewhere/hf").stdout.split()[1] == "/elsewhere/hf"
    missing = _cluster_env(VLM_CLUSTER="nowhere")
    assert missing.returncode == 2 and "clusters/nowhere.sh" in missing.stderr


def test_launchers_that_load_the_profile_take_cache_and_modules_from_it():
    for launcher in sorted(DEVTOOLS.glob("*.slurm")):
        text = launcher.read_text()
        if "cluster_env.sh" not in text:
            continue
        assert "HF_HOME=/gpfs/" not in text, launcher.name
        assert "module load gcc/13.4.0 cuda/13.0.0" not in text, launcher.name
        repo = re.search(r"^REPO=.*$", text, re.MULTILINE)
        assert repo is not None and repo.start() < text.index("cluster_env.sh"), launcher.name


@pytest.mark.parametrize("name", ["eval_capeval_judge.slurm", "eval_capeval_judge_all.slurm"])
def test_judge_launchers_run_from_the_profile_venv_without_a_gpu(name):
    """The judge activated ./.venv, which a fresh launch checkout lacks, sent stderr to a
    Tillicum-only path, and held a full H200 (rejected: 16 CPUs on one GPU) for API calls."""
    text = (DEVTOOLS / name).read_text()
    assert 'source "$VLM_VENV/bin/activate"' in text and "source .venv" not in text
    sbatch = re.findall(r"^#SBATCH (--[a-z-]+)", text, re.MULTILINE)
    assert "--error" not in sbatch
    assert not {"--gpus", "--gres", "--partition"} & set(sbatch)
    assert "/gpfs/" not in text.split("BENCHMARK_ROOT=", 1)[1].splitlines()[0]


def test_the_template_profile_defines_what_tillicum_defines():
    """The template is what a new cluster copies, so it must name every profile value,
    including the per-shape sbatch options devtools/submit.sh launches with."""
    template = (DEVTOOLS.parent / "docs/clusters/TEMPLATE.md").read_text()
    block = template.split("```bash\n", 1)[1].split("```", 1)[0]
    defined = re.compile(r'^: "\$\{(VLM_[A-Z0-9_]+):=', re.MULTILINE)
    tillicum = set(defined.findall((DEVTOOLS / "clusters/tillicum.sh").read_text()))
    assert set(defined.findall(block)) == tillicum
    assert {"VLM_SBATCH_TRAIN", "VLM_SBATCH_EVAL", "VLM_SBATCH_API"} <= tillicum
    submit = (DEVTOOLS / "submit.sh").read_text()
    for shape in ("TRAIN", "EVAL", "API"):
        assert f"VLM_SBATCH_{shape}" in submit, shape


# Launchers converted to run on any cluster with a profile: every launcher a spec names
# (found below), the ones docs/clusters/data.md once listed as Tillicum-only, and the
# distillation launchers of its Distillation section.
PORTABLE = {
    "e1234_caption_completion.slurm",
    "train_caption_distill.slurm",
    "train_conditional_kv_interface.slurm",
    "train_final_token_kd.slurm",
    "train_joint_read_aware.slurm",
    "train_read_aware_q_reallocation.slurm",
    "stage1_layer_target_ablations.slurm",
    *(
        p.name
        for p in (Path(__file__).resolve().parents[1] / "devtools").glob("stage1_imagenet_*.slurm")
    ),
    "benchmark_data_loader.slurm",
    "benchmark_streaming_sources.slurm",
    "replay_validation.slurm",
    "caption_direction_validation.slurm",
    "caption_fact_attentive.slurm",
    "caption_fact_path.slurm",
    "caption_same_fact_diagnostic.slurm",
    "check_egress.slurm",
    "check_gpu.slurm",
    "eval_capeval_judge_all.slurm",
    "paper_heldout_eval.slurm",
    "s2_bench_eval.slurm",
    # The campaign evaluation suite (docs/evaluation-harnesses.md).
    "build_eval_venv.slurm",
    "eval_imagenet_attentive_probe.slurm",
    "eval_tier_a.slurm",
    "train_sft_probe.slurm",
}
# Slurm options only a cluster profile can know; a launcher's own #SBATCH line for one of
# them is rejected or wrong on every other cluster, and the profile cannot remove it.
CLUSTER_OPTIONS = {"--account", "--partition", "--qos", "--output", "--error", "--gres"}


def _spec_launchers():
    """Every devtools/*.slurm that an experiment spec names."""
    names = set()
    for spec in (DEVTOOLS.parent / "experiments").glob("*/README.md"):
        names |= set(re.findall(r"devtools/([A-Za-z0-9_.-]+\.slurm)", spec.read_text()))
    return names


def test_every_launcher_a_spec_names_is_in_the_repository():
    named = _spec_launchers()
    assert {"train_precision_control.slurm", "train_read_shock_control.slurm"} <= named
    assert sorted(name for name in named if not (DEVTOOLS / name).is_file()) == []


@pytest.mark.parametrize("name", sorted(_spec_launchers() | PORTABLE))
def test_portable_launchers_take_everything_cluster_specific_from_the_profile(name):
    text = (DEVTOOLS / name).read_text()
    for path in ("/gpfs/", "/mmfs", "gscratch", "/scratch/"):
        assert path not in text, (name, path)
    sbatch = dict(re.findall(r"^#SBATCH (--[a-z-]+)(?:[= ](\S+))?", text, re.MULTILINE))
    assert not CLUSTER_OPTIONS & set(sbatch), name
    assert re.fullmatch(r"\d+", sbatch.get("--gpus", "0")), (name, sbatch["--gpus"])
    repo = re.search(r"^REPO=.*$", text, re.MULTILINE)
    assert repo is not None and "SLURM_SUBMIT_DIR" in repo.group(0), name
    assert 'source "$REPO/devtools/cluster_env.sh"' in text, name
    assert ".venv/" not in text, name


SUBMIT = DEVTOOLS / "submit.sh"


def _submit(tmp_path, *args, **env):
    """Run devtools/submit.sh with a fake sbatch that prints its argv, MSC_CACHE_DIR and OUTPUT."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "sbatch"
    fake.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@"; echo "MSC_CACHE_DIR=${MSC_CACHE_DIR:-}"; echo "OUTPUT=${OUTPUT:-}"\n'
    )
    fake.chmod(0o755)
    full = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "VLM_RUNS_ROOT": str(tmp_path / "runs"),
        **env,
    }
    return subprocess.run(
        ["bash", str(SUBMIT), *args], env=full, capture_output=True, text=True, check=False
    )


def test_submit_adds_the_profile_shape_and_a_log_directory_before_the_callers_options(tmp_path):
    result = _submit(
        tmp_path, "eval", "--qos=debug", "devtools/eval_precision_control.slurm", "a", "b"
    )
    assert result.returncode == 0, result.stderr
    argv = result.stdout.splitlines()
    profile = "--account=video --qos=normal --partition=gpu-h200-mig --gpus=1".split()
    assert argv[: len(profile)] == profile
    log = f"--output={tmp_path}/runs/logs/%x-%j.out"
    assert (
        argv.index(log)
        < argv.index("--qos=debug")
        < argv.index("devtools/eval_precision_control.slurm")
    )
    assert argv[-4:] == ["a", "b", "MSC_CACHE_DIR=", "OUTPUT="]
    assert (tmp_path / "runs/logs").is_dir()
    assert f"REPO={DEVTOOLS.parent}" in result.stderr


def test_submit_keeps_a_callers_log_and_rejects_unknown_shapes(tmp_path):
    own = _submit(tmp_path, "train", "--output=/x/%j.out", "devtools/train_precision_control.slurm")
    assert own.returncode == 0, own.stderr
    assert not any(
        a.startswith("--output=") and a != "--output=/x/%j.out" for a in own.stdout.split()
    )
    # Options after the launcher are its own arguments, not sbatch's.
    late = _submit(tmp_path, "api", "devtools/eval_capeval_judge.slurm", "-o", "x")
    assert f"--output={tmp_path}/runs/logs/%x-%j.out" in late.stdout.split()
    chosen = _submit(tmp_path, "api", "devtools/check_egress.slurm", MSC_CACHE_DIR="/fast/cache")
    assert "MSC_CACHE_DIR=/fast/cache" in chosen.stdout.splitlines()
    bad = _submit(tmp_path, "gpu", "devtools/check_egress.slurm")
    assert bad.returncode == 2 and "usage" in bad.stderr


def test_submit_passes_a_launchers_output_variable_through(tmp_path):
    # paper_heldout_eval.slurm reads OUTPUT from the environment it is submitted with.
    result = _submit(
        tmp_path, "eval", "devtools/paper_heldout_eval.slurm", OUTPUT="/runs/x/coco1000.json"
    )
    assert result.returncode == 0, result.stderr
    assert "OUTPUT=/runs/x/coco1000.json" in result.stdout.splitlines()


def test_the_stage2_data_streams_when_the_profile_names_the_azure_copy(monkeypatch):
    """VLM_RECAP_WDS switches every encoder-recap config from the local copy under
    VLM_DATASETS to the Azure stream, so a launcher that takes no Hydra overrides can
    stream on a cluster whose profile says so."""
    from hydra import compose, initialize_config_dir

    from vlm.vlm import CONFIG_PATH

    config = "exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full"
    monkeypatch.setenv("VLM_DATASETS", "/local/datasets")
    monkeypatch.delenv("VLM_RECAP_WDS", raising=False)
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name=config)
        assert cfg.dataset.wds_path == "/local/datasets/encoder-recap-clean-v1"
        monkeypatch.setenv("VLM_RECAP_WDS", "yiming/encoder-recap-clean-v1")
        assert compose(config_name=config).dataset.wds_path == "yiming/encoder-recap-clean-v1"


def test_streaming_profiles_get_the_small_cache_lines_and_a_scratch_cache():
    script = (
        f'set -euo pipefail; REPO="{DEVTOOLS.parent}"; source "{CLUSTER_ENV}"; '
        'echo "${MSC_CONFIG:-none} $MSC_CACHE_DIR"'
    )

    def run(**env):
        result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return result.stdout.split()

    assert run(SLURM_JOB_ID="5") == ["none", "/gpfs/scrubbed/jiawei/msc-cache/job-5"]
    streaming = run(VLM_RECAP_WDS="yiming/encoder-recap-clean-v1")
    assert streaming[0] == f"{DEVTOOLS.parent}/src/vlm/data/msc_config_wds.yaml"
    assert run(VLM_RECAP_WDS="/local/copy")[0] == "none"


@pytest.mark.parametrize(
    "name,smoke,full",
    [
        (
            "train_precision_control.slurm",
            ["control", "fp32", "smoke"],
            ["control", "fp32", "full"],
        ),
        ("train_direct_caption_fp32.slurm", ["ce", "smoke"], ["ce", "full"]),
        ("train_read_shock_control.slurm", ["baseline"], ["baseline"]),
        ("train_sft_probe.slurm", ["cfg", "/ckpt", "smoke"], ["cfg", "/ckpt", "full"]),
    ],
)
def test_only_a_smoke_may_train_on_fewer_than_four_ranks(tmp_path, name, smoke, full):
    """A short QoS may allow one GPU, so a smoke can run one rank, but the effective batch
    is part of the experiment, so a full run refuses any other rank count."""
    text = (DEVTOOLS / name).read_text()
    assert '--nproc_per_node="$NPROC"' in text and "--nproc_per_node=4" not in text
    # Run the launcher up to its rank check, with everything after it stubbed out.
    head = text[: text.index('cd "$REPO"')]
    head = head.replace('source "$REPO/devtools/cluster_env.sh"', "")
    env = {
        "PATH": "/usr/bin:/bin",
        "PRECISION_CONTROL_ROOT": str(tmp_path),
        "DIRECT_CAPTION_ROOT": str(tmp_path),
        "READ_SHOCK_ROOT": str(tmp_path),
        "SFT_ROOT": str(tmp_path),
        "SFT_MAX_STEPS": "10",
    }

    def run(args, **extra):
        script = head + 'echo "nproc=$NPROC"\n'
        return subprocess.run(
            ["bash", "-c", script, name, *args],
            env={**env, **extra},
            capture_output=True,
            text=True,
            check=False,
        )

    smoke_env = {"SMOKE": "1"} if name.startswith("train_read_shock") else {}
    assert run(smoke, NPROC="1", **smoke_env).stdout.strip() == "nproc=1"
    refused = run(full, NPROC="1")
    assert refused.returncode == 2 and "needs 4 ranks" in refused.stderr
    assert run(full).stdout.strip() == "nproc=4"


def test_tier_a_driver_wires_scores_captions_judge_and_summary(tmp_path):
    """devtools/eval_tier_a.sh submits two GPU jobs, the judge after the captions with the
    captions' path, and the summary after everything, passing sbatch options through."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    fake = bin_dir / "sbatch"
    fake.write_text(
        '#!/bin/bash\nn=$(( $(cat "$CALLS" 2>/dev/null | grep -c "^call") + 101 ))\n'
        'echo "call $n CAPTIONS=${CAPTIONS:-} $*" >> "$CALLS"\necho "$n"\n'
    )
    fake.chmod(0o755)
    checkpoint = tmp_path / "run" / "checkpoint-7"
    checkpoint.mkdir(parents=True)
    result = subprocess.run(
        [
            "bash",
            str(DEVTOOLS / "eval_tier_a.sh"),
            str(checkpoint),
            str(tmp_path / "eval"),
            "--name",
            "x-arm",
            "--qos=debug",
        ],
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "CALLS": str(calls),
            "VLM_RUNS_ROOT": str(tmp_path / "runs"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = calls.read_text().splitlines()
    scores, captions, judge, summary = lines
    assert "--qos=debug" in scores and scores.endswith(f"{checkpoint} {tmp_path / 'eval'} scores")
    assert captions.endswith("captions")
    assert "--dependency=afterok:102" in judge and "eval_capeval_judge.slurm" in judge
    assert f"CAPTIONS={tmp_path / 'eval'}/capeval-captions.json" in judge
    assert "--qos=debug" not in judge
    assert "--dependency=afterany:101:102:103" in summary and "eval_stats.py summarize" in summary
    assert [line.split()[2] for line in result.stdout.splitlines()] == [
        "101,",
        "102,",
        "103,",
        "104,",
    ]
