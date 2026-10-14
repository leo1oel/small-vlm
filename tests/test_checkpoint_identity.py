"""Distillation recipes accept their approved checkpoints by content, from any path.

The visual-effect, visual-credit and reverse-native recipes used to compare their
checkpoint paths with fixed Tillicum paths, so a byte-identical copy fetched on another
cluster was refused. They now compare the sha256 of model.safetensors.
"""

import hashlib
from pathlib import Path, PurePosixPath

import pytest
from hydra import compose, initialize_config_dir

import vlm.vlm as vlm_module
from vlm.utils import checkpoint_identity
from vlm.utils.checkpoint_identity import (
    ApprovedCheckpoint,
    checkpoint_identity_error,
    relocate_recorded_checkpoint,
    weights_sha256,
)
from vlm.vlm import CONFIG_PATH, load_model

EFFECT = "exp-native-qwen3-siglip2-naflex-arm-c-copy-visual-effect-distill-caption-full"
CREDIT = "exp-native-qwen3-siglip2-naflex-arm-c-copy-visual-credit-ce-caption-full"
REVERSE = "exp-native-qwen3-siglip2-naflex-arm-c-copy-reverse-native-alternating-caption-full"


def _checkpoint(root: Path, name: str, weights: bytes) -> tuple[Path, ApprovedCheckpoint]:
    path = root / name
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(weights)
    return path, ApprovedCheckpoint(name, hashlib.sha256(weights).hexdigest())


def test_identity_accepts_a_copy_anywhere_and_rejects_other_weights(tmp_path: Path) -> None:
    approved_path, approved = _checkpoint(tmp_path / "tillicum", "stage1", b"approved")
    copy, _ = _checkpoint(tmp_path / "elsewhere", "renamed", b"approved")
    other, _ = _checkpoint(tmp_path / "elsewhere", "other-step", b"different")

    assert checkpoint_identity_error(str(approved_path), [approved], "student") is None
    assert checkpoint_identity_error(str(copy), [approved], "student") is None
    error = checkpoint_identity_error(str(other), [approved], "student")
    assert error is not None and approved.weights_sha256 in error and "stage1" in error
    assert "no model.safetensors" in str(
        checkpoint_identity_error(str(tmp_path / "missing"), [approved], "student")
    )
    assert "is required" in str(checkpoint_identity_error(None, [approved], "student"))


def test_weights_hash_follows_a_rewritten_file(tmp_path: Path) -> None:
    path, approved = _checkpoint(tmp_path, "ckpt", b"first")
    assert weights_sha256(path) == approved.weights_sha256
    (path / "model.safetensors").write_bytes(b"second, longer")
    assert weights_sha256(path) == hashlib.sha256(b"second, longer").hexdigest()


def test_relocation_maps_a_recorded_tillicum_path_under_vlm_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "campaign-x/checkpoint-12520"
    recorded = str(checkpoint_identity.TILLICUM_CHECKPOINTS / name)
    monkeypatch.setenv("VLM_CHECKPOINTS", str(tmp_path))
    # No local copy yet: the recorded path is kept, so the error names it.
    assert relocate_recorded_checkpoint(recorded) == recorded
    (tmp_path / name).mkdir(parents=True)
    assert relocate_recorded_checkpoint(recorded) == str(tmp_path / name)
    assert relocate_recorded_checkpoint("/elsewhere/checkpoint-1") == "/elsewhere/checkpoint-1"
    # The profile's copy wins even where the recorded Tillicum path also exists.
    monkeypatch.setattr(checkpoint_identity, "TILLICUM_CHECKPOINTS", PurePosixPath(tmp_path / "t"))
    (tmp_path / "t" / name).mkdir(parents=True)
    assert relocate_recorded_checkpoint(str(tmp_path / "t" / name)) == str(tmp_path / name)
    monkeypatch.delenv("VLM_CHECKPOINTS")
    assert relocate_recorded_checkpoint(recorded) == recorded


def _load_until_validated(monkeypatch: pytest.MonkeyPatch, config: str, overrides: list[str]):
    """Run load_model through its config validation and stop before it reads weights."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name=config, overrides=overrides)
    sentinel = RuntimeError("validation passed")

    def stop(*_args, **_kwargs):
        raise sentinel

    monkeypatch.setattr("vlm.vlm.VLMProcessor.from_pretrained", stop, raising=False)
    monkeypatch.setattr("vlm.vlm.AutoConfig.from_pretrained", stop, raising=False)
    with pytest.raises(Exception) as excinfo:
        load_model(cfg.model, cfg.trainer)
    return None if excinfo.value is sentinel else excinfo.value


@pytest.fixture
def approved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Approved checkpoints at non-Tillicum paths, with load_model's identities pinned."""
    paths = {}
    for key, weights in (
        ("ARM_C_COPY_LAYERWISE", b"arm-c-copy"),
        ("ARM_E_ATTN_COPY", b"arm-e"),
        ("SIGLIP2_CAPTION_TEACHER", b"siglip2-teacher"),
        ("ARM_C_ENCODER_CAPTION_TEACHER", b"arm-c-teacher"),
    ):
        paths[key], identity = _checkpoint(tmp_path / "approved", key, weights)
        monkeypatch.setattr(vlm_module, key, identity)
    paths["OTHER"], _ = _checkpoint(tmp_path, "other", b"another step")
    return paths


def test_visual_effect_accepts_approved_copies_and_rejects_another_student(
    approved: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    teacher = (
        f"model.visual_effect_distill.teacher_checkpoint={approved['SIGLIP2_CAPTION_TEACHER']}"
    )
    student = "model.vision_distill_transplant.checkpoint="
    assert (
        _load_until_validated(
            monkeypatch, EFFECT, [student + str(approved["ARM_C_COPY_LAYERWISE"]), teacher]
        )
        is None
    )
    error = _load_until_validated(monkeypatch, EFFECT, [student + str(approved["OTHER"]), teacher])
    assert isinstance(error, ValueError)
    assert "invalid visual-effect distillation config" in str(error)
    assert "student transplant" in str(error) and "teacher_checkpoint" not in str(error)


def test_visual_credit_accepts_either_student_and_rejects_another_teacher(
    approved: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    teacher = "model.visual_credit_ce.teacher_checkpoint="
    student = "model.vision_distill_transplant.checkpoint="
    for key in ("ARM_C_COPY_LAYERWISE", "ARM_E_ATTN_COPY"):
        overrides = [
            student + str(approved[key]),
            teacher + str(approved["ARM_C_ENCODER_CAPTION_TEACHER"]),
        ]
        # Past validation, continued distillation reads the fake student's manifest.
        error = _load_until_validated(monkeypatch, CREDIT, overrides)
        assert isinstance(error, FileNotFoundError)
        assert "continued distillation requires the original Stage-1 manifest" in str(error)
    overrides = [
        student + str(approved["ARM_E_ATTN_COPY"]),
        teacher + str(approved["SIGLIP2_CAPTION_TEACHER"]),
    ]
    error = _load_until_validated(monkeypatch, CREDIT, overrides)
    assert isinstance(error, ValueError)
    assert "invalid visual-credit CE config" in str(error) and "teacher_checkpoint" in str(error)


def test_reverse_native_checks_its_teacher_by_content(
    approved: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    student = "model.vision_distill_transplant.checkpoint="
    assert (
        _load_until_validated(
            monkeypatch, REVERSE, [student + str(approved["ARM_C_COPY_LAYERWISE"])]
        )
        is None
    )
    error = _load_until_validated(monkeypatch, REVERSE, [student + str(approved["OTHER"])])
    assert isinstance(error, ValueError)
    assert "invalid reverse-native alignment config" in str(error)
