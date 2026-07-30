"""Small end-to-end runner boundary without claiming a real checkpoint test."""

import json
from pathlib import Path

import pytest
import torch

import devtools.visual_next_probe as probe
from devtools.visual_next_eval import CONDITIONS, sha256_json


class FakeBackend:
    processor_fingerprint = {
        "class": "Fake",
        "state": {},
        "sha256": sha256_json({"class": "Fake", "state": {}}),
    }

    def __init__(self, objective="next_nce", observation="native"):
        checkpoint_manifest = [{"path": "fake", "size_bytes": 1, "sha256": "a" * 64}]
        self.metadata = {
            "campaign": "visual-next-4m",
            "arm": "fake",
            "objective": objective,
            "observation": observation,
            "stage": "s1",
            "step": 1,
            "seed": 7,
            "run_metadata_sha256": "c" * 64,
            "checkpoint": "fake",
            "checkpoint_sha256": sha256_json(checkpoint_manifest),
            "checkpoint_manifest": checkpoint_manifest,
        }

    def preprocess(self, image: str):
        value = float(image.rsplit("-", 1)[-1])
        return torch.arange(36).reshape(9, 4).float() + value, torch.arange(18).reshape(9, 2)

    def evaluate(self, example, conditions):
        assert set(conditions) == set(CONDITIONS)
        index = int(example["id"])
        nll = {name: (10.0 + offset, 5) for offset, name in enumerate(CONDITIONS)}
        qa = {name: [name == "true", True] for name in CONDITIONS}
        rows = torch.eye(4)[:3] + index / 1000
        representation = {
            "prediction": rows,
            "target": rows,
            "pre": rows,
            "post": rows,
        }
        representations = {
            name: representation for name in ("true", "content_shuffle", "position_shuffle")
        }
        nce = {
            "n_pairs": 2.0 + index % 2,
            "candidate_count": 4.0,
            "random_top1_baseline": 0.25,
            "next_nll": 0.1,
            "identity_nll": 1.0,
            "reverse_nll": 1.1,
            "next_top1": 1.0,
            "identity_top1": 0.0,
            "reverse_top1": 0.0,
            "next_margin": 0.5,
        }
        rollout = {
            str(depth): {
                "rollout": [0.5, 0.6],
                "identity": [1.0, 1.0],
                "targets": [[float(index), 1.0], [float(index + 1), 1.0]],
            }
            for depth in (1, 2, 4, 8)
        }
        value = nce if self.metadata["objective"] == "next_nce" else rollout
        objective = {name: value for name in ("true", "content_shuffle", "position_shuffle")}
        return {
            "nll": nll,
            "qa": qa,
            "representations": representations,
            "objective": objective,
            "caption": f"caption {index}",
        }


@pytest.mark.parametrize(
    ("objective", "observation"), (("next_nce", "native"), ("nextlat", "clip"))
)
def test_runner_derives_exact_ids_counts_controls_and_atomic_output(
    tmp_path: Path, monkeypatch, objective: str, observation: str
):
    examples = []
    for index in range(256):
        examples.append(
            {
                "id": str(index),
                "image": f"image-{index}",
                "donor_id": str((index + 1) % 64 if index < 64 else 64 + (index - 63) % 192),
                "control_seeds": {"content_shuffle": index, "position_shuffle": index + 1},
                "splits": ["quick-64", "full-256"] if index < 64 else ["full-256"],
                "caption": "caption",
                "qa": [
                    {"question": "q", "choices": ["a", "b", "c", "d"], "answer_index": 0},
                    {"question": "q2", "choices": ["a", "b", "c", "d"], "answer_index": 1},
                ],
            }
        )
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"campaign": "visual-next-4m", "examples": examples}))
    monkeypatch.setattr(probe, "validate_panel", lambda panel, verify_images: None)
    output = tmp_path / f"result-{objective}.json"
    result = probe.run_probe(
        panel,
        tmp_path / "fake-checkpoint",
        "quick-64",
        output,
        "none",
        backend=FakeBackend(objective, observation),
    )
    assert result["counts"] == {
        "requested": 64,
        "succeeded": 64,
        "skipped": 0,
        "failures": [],
    }
    assert result["successful_ids"] == [str(index) for index in range(64)]
    assert set(result["metrics"]["caption_nll_gaps"]) == set(CONDITIONS[1:])
    if objective == "next_nce":
        assert result["metrics"]["objective"]["conditions"]["true"]["n_pairs"] == 160
    else:
        assert set(result["metrics"]["objective"]["conditions"]["true"]) == {
            "1",
            "2",
            "4",
            "8",
        }
    assert set(result["metrics"]["representations"]["conditions"]) == {
        "true",
        "content_shuffle",
        "position_shuffle",
    }
    assert output.is_file()


def test_real_interface_final_layer_selection_and_offtree_teacher_contract():
    final = torch.randn(1, 3, 4)
    assert probe._select_auxiliary_hidden(final, None, None, torch.nn.Identity()) is final
    captured = torch.ones_like(final)
    norm = torch.nn.Sequential(torch.nn.Identity())
    assert torch.equal(probe._select_auxiliary_hidden(final, captured, 2, norm), captured)
    with pytest.raises(ValueError, match="captured nothing"):
        probe._select_auxiliary_hidden(final, None, 2, norm)

    model = torch.nn.Module()
    teacher = torch.nn.Linear(2, 2)
    teacher.requires_grad_(False)
    model._distill_teacher = [teacher]
    probe._verify_offtree_teacher(model)
    model.register_module("registered_teacher", teacher)
    with pytest.raises(ValueError, match="frozen and off-tree"):
        probe._verify_offtree_teacher(model)


def test_checkpoint_manifest_binds_all_inference_artifacts_and_run_metadata(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint-7"
    checkpoint.mkdir()
    run_metadata = {"campaign": "visual-next-4m", "arm": "n-nce", "stage": "s1", "seed": 7}
    artifacts = {
        "config.json": {"seed": 7},
        "trainer_state.json": {"global_step": 7},
        "tokenizer_config.json": {},
        "generation_config.json": {},
        "preprocessor_config.json": {},
        "tokenizer.json": {"vocab": {"a": 0}},
        "visual_next_run_metadata.json": run_metadata,
        "model.safetensors.index.json": {
            "weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors"}
        },
    }
    for name, value in artifacts.items():
        (checkpoint / name).write_text(json.dumps(value))
    (checkpoint / "model-00001.safetensors").write_bytes(b"one")
    (checkpoint / "model-00002.safetensors").write_bytes(b"two")
    external = tmp_path / "run.json"
    external.write_text(json.dumps(run_metadata))
    # Exact bytes are sealed into the checkpoint; use the same canonical file.
    (checkpoint / "visual_next_run_metadata.json").write_bytes(external.read_bytes())

    digest, manifest = probe._checkpoint_hash(checkpoint)
    assert digest == sha256_json(manifest)
    assert [row["path"] for row in manifest] == sorted(row["path"] for row in manifest)
    assert {"model-00001.safetensors", "model-00002.safetensors", "tokenizer.json"} <= {
        row["path"] for row in manifest
    }
    assert probe._run_metadata(external, checkpoint)["arm"] == "n-nce"
    external.write_text(json.dumps({**run_metadata, "arm": "wrong"}))
    with pytest.raises(ValueError, match="differs from checkpoint-sealed"):
        probe._run_metadata(external, checkpoint)
