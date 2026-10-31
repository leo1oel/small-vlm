"""Tier-A scripts give the same outputs with one process or several (devtools/eval_workers.py).

A tiny plain-caption checkpoint is saved and reloaded through load_model, as the scripts
do; every item runs alone in whichever process takes it, so the captions and scores must
not depend on the worker count.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from test_inference import _TOKENIZER, BASE_LM, VISION_DIALS, _tiny_vlm_config_kwargs

from vlm.models.image_processing_raw import RawImageProcessor
from vlm.models.modeling_vlm import get_dynamic_vlm
from vlm.models.processing_vlm import VLMProcessor


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(conversation_version="plain", plain_caption_terminal="eos")
    torch.manual_seed(0)
    model = VLMForCausalLM(VLMConfig(**kwargs)).eval()
    path = tmp_path_factory.mktemp("tier-a") / "checkpoint"
    model.save_pretrained(path)
    VLMProcessor(
        image_processor=RawImageProcessor(**VISION_DIALS), tokenizer=_TOKENIZER
    ).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    root = tmp_path_factory.mktemp("images")
    paths = []
    for index, size in enumerate([(20, 10), (16, 16), (12, 24), (30, 14), (8, 8)]):
        rng = np.random.default_rng(index)
        path = root / f"img{index}.png"
        Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(path)
        paths.append(path)
    return paths


def run_captions(
    checkpoint: Path, images: list[Path], output: Path, workers: int, monkeypatch: Any
) -> dict[str, str]:
    import eval_capeval_caption

    checklist = output.parent / "checklist.jsonl"
    checklist.write_text("".join(json.dumps({"img_path": p.name}) + "\n" for p in images))
    argv = [
        "eval_capeval_caption.py",
        "--checkpoint",
        str(checkpoint),
        "--images-dir",
        str(images[0].parent),
        "--checklist-jsonl",
        str(checklist),
        "--output",
        str(output),
        "--max-new-tokens",
        "6",
        "--workers",
        str(workers),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    eval_capeval_caption.main()
    return json.loads(output.read_text())


def test_captions_do_not_depend_on_the_worker_count(
    checkpoint: Path, images: list[Path], tmp_path: Path, monkeypatch: Any, require_deepspeed: None
) -> None:
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    one = run_captions(checkpoint, images, tmp_path / "one" / "captions.json", 1, monkeypatch)
    two = run_captions(checkpoint, images, tmp_path / "two" / "captions.json", 2, monkeypatch)
    assert list(one) == [p.name for p in images]
    assert list(two) == list(one)
    assert two == one
    metadata = json.loads((tmp_path / "two" / "captions.metadata.json").read_text())
    assert metadata["num_images"] == len(images)


def test_likelihood_scores_do_not_depend_on_the_worker_count(
    checkpoint: Path, images: list[Path], require_deepspeed: None
) -> None:
    from likelihood_suite import ScorerPool, load_image, score_image, score_image_and_gray

    work = [(path, ["A red ball.", "Two dogs play in the snow."]) for path in images]
    results = {}
    for workers in (1, 2):
        with ScorerPool(checkpoint, False, workers) as pool:
            scored = [r for _, r in pool.scored(pool.map(score_image_and_gray, work, load_image))]
            ((_, prior),) = pool.scored(pool.map(score_image, [(None, work[0][1])], load_image))
            results[workers] = (scored, prior, pool.validation, pool.provenance())
    (
        (scored_1, prior_1, validation_1, provenance_1),
        (scored_2, prior_2, validation_2, provenance_2),
    ) = (
        results[1],
        results[2],
    )
    for a, b in zip(scored_1, scored_2, strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
    for x, y in zip(prior_1, prior_2, strict=True):
        np.testing.assert_array_equal(x, y)
    # The validation is the first item's, as a single process checks it.
    assert validation_1 is not None and validation_2 == validation_1
    assert provenance_2 == provenance_1
