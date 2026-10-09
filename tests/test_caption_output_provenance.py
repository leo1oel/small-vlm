import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "provenance", Path(__file__).parents[1] / "devtools/caption_output_provenance.py"
)
provenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provenance)


def _checkpoint(root: Path, name: str) -> Path:
    path = root / name
    path.mkdir()
    (path / "model.safetensors").write_bytes(name.encode())
    (path / "config.json").write_text("{}")
    return path


def test_resume_requires_same_checkpoint_and_settings(tmp_path):
    old = _checkpoint(tmp_path, "checkpoint-1000")
    new = _checkpoint(tmp_path, "checkpoint-2000")
    output = tmp_path / "captions.json"
    provenance.bind_caption_output(output, old, {"max_new_tokens": 8})
    output.write_text(json.dumps({"a.jpg": "a caption"}))
    provenance.bind_caption_output(output, old, {"max_new_tokens": 8})
    with pytest.raises(ValueError, match="different checkpoint"):
        provenance.bind_caption_output(output, new, {"max_new_tokens": 8})
    with pytest.raises(ValueError, match="different checkpoint"):
        provenance.bind_caption_output(output, old, {"max_new_tokens": 16})
    (old / "model.safetensors").write_bytes(b"retrained in place")
    with pytest.raises(ValueError, match="different checkpoint"):
        provenance.bind_caption_output(output, old, {"max_new_tokens": 8})


def test_unattributed_existing_output_is_refused(tmp_path):
    checkpoint = _checkpoint(tmp_path, "checkpoint-1000")
    output = tmp_path / "captions.json"
    output.write_text(json.dumps({"a.jpg": "a caption"}))
    with pytest.raises(ValueError, match="without provenance"):
        provenance.bind_caption_output(output, checkpoint, {})
