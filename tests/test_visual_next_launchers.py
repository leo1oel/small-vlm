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


def test_campaign_pins_reviewed_h200_topology_and_runtime():
    for text in (
        "#SBATCH --partition=gpu-h200",
        "#SBATCH --account=video",
        "#SBATCH --qos=normal",
        "#SBATCH --ntasks=4",
        "#SBATCH --gpus-per-task=1",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --mem=700G",
        "#SBATCH --time=12:00:00",
        "module load gcc/13.4.0 cuda/13.0.0",
        "DS_SKIP_CUDA_CHECK=1",
        "srun --kill-on-bad-exit=1",
    ):
        assert text in CAMPAIGN


def test_campaign_modes_are_isolated_and_formal_is_fail_closed():
    for mode in ("smoke)", "resume-create)", "resume-continue)", "formal)"):
        assert mode in CAMPAIGN
    assert "trainer.max_steps=20 trainer.save_strategy=no" in CAMPAIGN
    assert "trainer.max_steps=10 trainer.save_strategy=steps trainer.save_steps=10" in CAMPAIGN
    assert 'resume_checkpoint="${RUN_DIR}/checkpoint-10"' in CAMPAIGN
    assert "trainer.max_steps=20 trainer.save_strategy=steps trainer.save_steps=10" in CAMPAIGN
    assert "visual_next_formal.sha256" in CAMPAIGN
    assert "formal launch blocked: sealed config/signature does not exist" in CAMPAIGN
    assert 'mkdir "${RUN_DIR}"' in CAMPAIGN
    assert 'mkdir "${ATTEMPT_DIR}"' in CAMPAIGN
    assert 'mkdir -p "${ATTEMPT_DIR}"' not in CAMPAIGN


def test_resume_validation_rejects_checkpoint_zero_and_requires_complete_world4_state():
    assert "validate_visual_next_checkpoint.py" in CAMPAIGN
    assert "--world-size 4" in CAMPAIGN
    assert "formal automatic requeue is blocked" in CAMPAIGN


def _synthetic_checkpoint(root: Path, step: int = 10) -> Path:
    checkpoint = root / f"checkpoint-{step}"
    ds_state = checkpoint / f"global_step{step}"
    ds_state.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "trainer_state.json").write_text(f'{{"global_step": {step}}}')
    for name in ("training_args.bin", "model.safetensors"):
        (checkpoint / name).touch()
    (checkpoint / "latest").write_text(f"global_step{step}")
    (ds_state / "mp_rank_00_model_states.pt").touch()
    for rank in range(4):
        (ds_state / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").touch()
        (checkpoint / f"rng_state_{rank}.pth").touch()
        (checkpoint / f"energon_state_rank{rank}.pt").touch()
    return checkpoint


def test_complete_zero2_checkpoint_validation(tmp_path):
    validate_checkpoint(_synthetic_checkpoint(tmp_path), expected_step=10)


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
    assert "uuid-rank{rank}.txt" in CAMPAIGN
    assert "len(set(uuids)) == 4" in CAMPAIGN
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
