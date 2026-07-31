"""Static fail-closed contract tests for the visual-next Slurm launch modes."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from devtools.validate_visual_next_checkpoint import validate_checkpoint
from vlm.train.grad_probe import GradProbeCallback

ROOT = Path(__file__).parents[1]
CAMPAIGN = (ROOT / "devtools/visual_next_campaign.slurm").read_text()
PROBE = (ROOT / "devtools/visual_next_grad_probe.slurm").read_text()
FORMAL_CONFIG = (ROOT / "src/vlm/config/exp-visual-next-s1-4m.yaml").read_text()


def test_campaign_pins_reviewed_h200_topology_and_runtime():
    for text in (
        "#SBATCH --partition=gpu-h200",
        "#SBATCH --account=video",
        "#SBATCH --qos=normal",
        "#SBATCH --ntasks=1",
        "#SBATCH --gpus=h200:2",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=400G",
        "#SBATCH --time=16:00:00",
        "module load gcc/13.4.0 cuda/13.0.0",
        "DS_SKIP_CUDA_CHECK=1",
        "srun --kill-on-bad-exit=1",
    ):
        assert text in CAMPAIGN


def test_campaign_modes_are_isolated_and_formal_is_data_sealed():
    for mode in ("smoke)", "resume-create)", "resume-continue)", "formal)"):
        assert mode in CAMPAIGN
    assert "trainer.max_steps=20 trainer.save_strategy=no" in CAMPAIGN
    assert "trainer.max_steps=10 trainer.save_strategy=steps trainer.save_steps=10" in CAMPAIGN
    assert 'resume_checkpoint="${RUN_DIR}/checkpoint-10"' in CAMPAIGN
    assert "trainer.max_steps=20 trainer.save_strategy=steps trainer.save_steps=10" in CAMPAIGN
    assert 'RUN_DIR="${VISUAL_NEXT_OUTPUT_ROOT}/formal/${CONFIG_NAME}"' in CAMPAIGN
    assert "validate_formal_data" in CAMPAIGN
    assert "cd296adb0329920a77513406e98c67c8bc73365f36574a1c72decdd8e7a7518c" in CAMPAIGN
    assert "8a632cbc1b5d53e1d08430f9919ffcdb6b9d442a49fec460376fd6516b165a88" in CAMPAIGN
    assert "set(counts.values()) != {1000}" in CAMPAIGN
    assert "sum(counts.values()) != 4_000_000" in CAMPAIGN
    assert 'trainer.resume_from_checkpoint="${resume_checkpoint}"' in CAMPAIGN
    assert 'mkdir "${RUN_DIR}"' in CAMPAIGN
    assert 'mkdir "${ATTEMPT_DIR}"' in CAMPAIGN
    assert 'mkdir -p "${ATTEMPT_DIR}"' not in CAMPAIGN


def test_formal_config_freezes_measured_one_pass_budget_and_full_saves():
    for text in (
        "max_steps: 11676",
        "warmup_steps: 117",
        "gradient_accumulation_steps: 3",
        "milestone_save_steps: [0, 100, 250, 11676]",
        "save_steps: 500",
        "save_total_limit: null",
        "save_only_model: false",
        "report_to: none",
    ):
        assert text in FORMAL_CONFIG
    assert not (ROOT / "src/vlm/config/exp-visual-next-s1-presmoke.yaml").exists()


def test_resume_validation_rejects_checkpoint_zero_and_requires_complete_world2_state():
    assert "validate_visual_next_checkpoint.py" in CAMPAIGN
    assert "--world-size 2" in CAMPAIGN
    assert "resume-continue requeue/restart is blocked" in CAMPAIGN
    assert ".claim-checkpoint-10-to-20" in CAMPAIGN
    assert "checkpoint-20 already exists or is partial" in CAMPAIGN
    assert 'printf \'%s\\n\' "${SLURM_JOB_ID}" > "${transition_claim}/job-id.txt"' in CAMPAIGN


def _synthetic_checkpoint(root: Path, step: int = 10) -> Path:
    checkpoint = root / f"checkpoint-{step}"
    ds_state = checkpoint / f"global_step{step}"
    ds_state.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "trainer_state.json").write_text(f'{{"global_step": {step}}}')
    (checkpoint / "training_args.bin").write_bytes(b"training-args")
    (checkpoint / "model.safetensors").write_bytes(b"model-weights")
    (checkpoint / "latest").write_text(f"global_step{step}")
    torch.save(
        {
            "module": {},
            "global_steps": step,
            "dp_world_size": 4,
            "mp_world_size": 1,
            "lr_scheduler": {"last_epoch": step},
        },
        ds_state / "mp_rank_00_model_states.pt",
    )
    for rank in range(4):
        (ds_state / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_bytes(
            b"optimizer"
        )
        torch.save(
            {"python": (3, (), None), "numpy": ("MT19937",), "cpu": torch.zeros(1)},
            checkpoint / f"rng_state_{rank}.pth",
        )
        torch.save(
            {
                "loader_state": {"rank": rank},
                "world_size": 4,
                "num_workers": 8,
                "cumulative_local_samples": 12,
            },
            checkpoint / f"energon_state_rank{rank}.pt",
        )
    return checkpoint


def test_complete_zero2_checkpoint_validation(tmp_path):
    validate_checkpoint(_synthetic_checkpoint(tmp_path), expected_step=10)


def test_external_scheduler_checkpoint_validation(tmp_path):
    checkpoint = _synthetic_checkpoint(tmp_path)
    state_path = checkpoint / "global_step10/mp_rank_00_model_states.pt"
    state = torch.load(state_path, weights_only=True)
    state["lr_scheduler"] = None
    torch.save(state, state_path)
    torch.save({"last_epoch": 10}, checkpoint / "scheduler.pt")
    validate_checkpoint(checkpoint, expected_step=10)


@pytest.mark.parametrize(
    "missing",
    [
        "config.json",
        "trainer_state.json",
        "training_args.bin",
        "latest",
        "model.safetensors",
        "global_step10/mp_rank_00_model_states.pt",
        "global_step10/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt",
        "rng_state_3.pth",
        "energon_state_rank2.pt",
    ],
)
def test_incomplete_zero2_checkpoint_rejected(tmp_path, missing):
    checkpoint = _synthetic_checkpoint(tmp_path)
    (checkpoint / missing).unlink()
    with pytest.raises(ValueError, match="incomplete"):
        validate_checkpoint(checkpoint, expected_step=10)


def test_checkpoint_zero_rejected(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        validate_checkpoint(tmp_path / "checkpoint-0", expected_step=0)


@pytest.mark.parametrize(
    "artifact",
    [
        "config.json",
        "trainer_state.json",
        "training_args.bin",
        "latest",
        "model.safetensors",
        "global_step10/mp_rank_00_model_states.pt",
        "global_step10/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt",
        "rng_state_0.pth",
        "energon_state_rank0.pt",
    ],
)
def test_zero_byte_or_truncated_checkpoint_artifact_rejected(tmp_path, artifact):
    checkpoint = _synthetic_checkpoint(tmp_path)
    (checkpoint / artifact).write_bytes(b"")
    with pytest.raises(ValueError, match="incomplete"):
        validate_checkpoint(checkpoint, expected_step=10)


def test_unreadable_small_payload_and_wrong_energon_topology_rejected(tmp_path):
    checkpoint = _synthetic_checkpoint(tmp_path)
    (checkpoint / "rng_state_2.pth").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="unreadable rank-2 RNG"):
        validate_checkpoint(checkpoint, expected_step=10)

    checkpoint = _synthetic_checkpoint(tmp_path / "other")
    torch.save(
        {
            "loader_state": {},
            "world_size": 2,
            "num_workers": 8,
            "cumulative_local_samples": 0,
        },
        checkpoint / "energon_state_rank1.pt",
    )
    with pytest.raises(ValueError, match="topology mismatch"):
        validate_checkpoint(checkpoint, expected_step=10)


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("global_steps", 9, "global_steps"),
        ("dp_world_size", 2, "dp_world_size"),
        ("mp_world_size", 2, "mp_world_size"),
    ],
)
def test_model_state_metadata_must_match_step_world_and_scheduler(tmp_path, key, value, match):
    checkpoint = _synthetic_checkpoint(tmp_path)
    state_path = checkpoint / "global_step10/mp_rank_00_model_states.pt"
    state = torch.load(state_path, weights_only=True)
    state[key] = value
    torch.save(state, state_path)
    with pytest.raises(ValueError, match=match):
        validate_checkpoint(checkpoint, expected_step=10)


@pytest.mark.parametrize("scheduler", [None, {}, {"last_epoch": 9}])
def test_missing_or_invalid_external_scheduler_rejected(tmp_path, scheduler):
    checkpoint = _synthetic_checkpoint(tmp_path)
    state_path = checkpoint / "global_step10/mp_rank_00_model_states.pt"
    state = torch.load(state_path, weights_only=True)
    state["lr_scheduler"] = None
    torch.save(state, state_path)
    if scheduler is not None:
        torch.save(scheduler, checkpoint / "scheduler.pt")
    with pytest.raises(ValueError, match="scheduler"):
        validate_checkpoint(checkpoint, expected_step=10)


def test_model_index_requires_every_nonempty_referenced_shard(tmp_path):
    checkpoint = _synthetic_checkpoint(tmp_path)
    (checkpoint / "model.safetensors").unlink()
    index = checkpoint / "model.safetensors.index.json"
    index.write_text(
        '{"weight_map":{"a":"model-00001-of-00002.safetensors",'
        '"b":"model-00002-of-00002.safetensors"}}'
    )
    (checkpoint / "model-00001-of-00002.safetensors").write_bytes(b"shard-one")
    with pytest.raises(ValueError, match="model shard referenced"):
        validate_checkpoint(checkpoint, expected_step=10)
    (checkpoint / "model-00002-of-00002.safetensors").write_bytes(b"shard-two")
    validate_checkpoint(checkpoint, expected_step=10)


def test_probe_is_one_gpu_no_zero_gradient_only():
    for text in (
        "#SBATCH --partition=gpu-h200",
        "#SBATCH --ntasks=1",
        "#SBATCH --gpus-per-task=1",
        "module load gcc/13.4.0 cuda/13.0.0",
        "GRAD_PROBE_REQUIRE_VISUAL_AUX=1",
        "trainer.deepspeed=null",
        "trainer.save_strategy=no",
        "srun --kill-on-bad-exit=1",
    ):
        assert text in PROBE
    assert "checkpoint-save" not in PROBE
    assert "checkpoint-resume" not in PROBE
    assert 'mkdir "${RUN_DIR}"' in PROBE


def test_campaign_audits_unique_gpus_and_dataset_identity():
    assert CAMPAIGN.count("--gpus=h200:2") >= 3
    assert "--standalone --nproc_per_node=2" in CAMPAIGN
    assert 'rank = int(os.environ["LOCAL_RANK"])' in CAMPAIGN
    assert "torch.cuda.set_device(rank)" in CAMPAIGN
    assert "os.sched_setaffinity(0, target_cpus)" in CAMPAIGN
    assert "os.sched_setaffinity(os.getppid(), target_cpus)" in CAMPAIGN
    assert "set -euo pipefail" in CAMPAIGN
    assert "HF_HOME must be an absolute cache outside HOME" in CAMPAIGN
    assert 'XDG_CACHE_HOME="${HF_HOME}/xdg"' in CAMPAIGN
    assert 'TORCH_HOME="${HF_HOME}/torch"' in CAMPAIGN
    assert 'TRITON_CACHE_DIR="${HF_HOME}/triton/' in CAMPAIGN
    assert 'WANDB_CACHE_DIR="${HF_HOME}/wandb"' in CAMPAIGN
    assert "export ATTEMPT_DIR RUN_DIR" in CAMPAIGN
    assert "uuid-rank{rank}.txt" in CAMPAIGN
    assert "len(set(uuids)) == 2" in CAMPAIGN
    assert "tar-shards.tsv" in CAMPAIGN and "tar-shards.sha256" in CAMPAIGN
    assert "tar-shard-count.txt" in CAMPAIGN
    assert "-printf '%P\\t%s\\t%T@\\n'" in CAMPAIGN
    assert '"${VLM_STAGE1_WDS}/.nv-meta"' in CAMPAIGN
    assert "nv-meta-stat.tsv" in CAMPAIGN and "nv-meta-sha256.txt" in CAMPAIGN


def test_semantic_grad_probe_requires_objective_connector_and_language(monkeypatch):
    model = torch.nn.Module()
    model.visual_aux_head = torch.nn.Linear(2, 2)
    model.connector = torch.nn.Linear(2, 2)
    model.language = torch.nn.Linear(2, 2)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    monkeypatch.setenv("GRAD_PROBE_REQUIRE_VISUAL_AUX", "1")
    callback = GradProbeCallback(model, every=1)
    callback.on_pre_optimizer_step(None, SimpleNamespace(global_step=0), None)

    model.visual_aux_head.weight.grad.zero_()
    model.visual_aux_head.bias.grad.zero_()
    with pytest.raises(RuntimeError, match="visual_aux gradient"):
        callback.on_pre_optimizer_step(None, SimpleNamespace(global_step=1), None)
