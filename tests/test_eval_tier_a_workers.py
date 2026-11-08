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
    from likelihood_suite import (
        ScorerPool,
        load_image,
        score_conditions,
        score_image,
        score_text_only,
    )

    work = [(path, ["A red ball.", "Two dogs play in the snow."]) for path in images]
    results = {}
    for workers in (1, 2):
        with ScorerPool(checkpoint, False, workers) as pool:
            scored = [r for _, r in pool.scored(pool.map(score_conditions, work, load_image))]
            ((_, prior),) = pool.scored(pool.map(score_image, [(None, work[0][1])], load_image))
            ((_, text_prior),) = pool.scored(
                pool.map(score_text_only, [(None, work[0][1])], load_image)
            )
            results[workers] = (scored, prior, text_prior, pool.validation, pool.provenance())
    (
        (scored_1, prior_1, text_prior_1, validation_1, provenance_1),
        (scored_2, prior_2, text_prior_2, validation_2, provenance_2),
    ) = (
        results[1],
        results[2],
    )
    for (a,), (b,) in zip(scored_1, scored_2, strict=True):
        assert set(a) == set(b) == {"image", "tokens", "image_first", "gray", "text", "text_tokens"}
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
    for x, y in zip(prior_1 + text_prior_1, prior_2 + text_prior_2, strict=True):
        np.testing.assert_array_equal(x, y)
    # The text-only score does not depend on the image, and is the one the prior has.
    for (a,) in scored_1:
        np.testing.assert_allclose(a["text"], text_prior_1[0], rtol=1e-5)
        np.testing.assert_array_equal(a["text_tokens"], a["tokens"] - 1)
    # The validation is the first item's, as a single process checks it.
    assert validation_1 is not None and validation_2 == validation_1
    assert provenance_2 == provenance_1


def test_text_only_first_and_last_token_scores_match_unbatched_forwards(
    checkpoint: Path, images: list[Path], require_deepspeed: None
) -> None:
    import torch.nn.functional as F
    from likelihood_suite import CaptionScorer, open_rgb

    from vlm.inference.eval import prepare_media_inputs

    scorer = CaptionScorer(checkpoint, bf16=False)
    texts = ["A red ball.", "Two dogs play in the snow.", "A photo of an apple."]
    image = open_rgb(images[0])
    logp, tokens, first, last = scorer.score(image, texts)
    text, text_tokens = scorer.score_text(texts)
    media = prepare_media_inputs(scorer.model, scorer.processor, [image], [], scorer.data_args)
    device = scorer.device
    for i, caption in enumerate(texts):
        ids, labels = scorer.text_inputs(caption)
        scored = [j for j, label in enumerate(labels) if label != scorer.ignore_index]
        with torch.inference_mode():
            spliced = scorer.model(
                input_ids=torch.tensor([ids], device=device),
                use_cache=False,
                return_dict=True,
                **media,
            ).logits[0]
            alone = scorer.model(
                input_ids=torch.tensor([ids[1:]], device=device), use_cache=False, return_dict=True
            ).logits[0]
        # The caption's text occupies the last len(ids) - 1 positions of the spliced row.
        shift = spliced.shape[0] - len(ids)
        steps = [F.log_softmax(spliced[shift + j - 1].float(), -1)[ids[j]].item() for j in scored]
        assert tokens[i] == len(scored)
        assert logp[i] == pytest.approx(sum(steps), abs=1e-3)
        assert first[i] == pytest.approx(steps[0], abs=1e-4)
        assert last[i] == pytest.approx(steps[-1], abs=1e-4)
        # No image: the same tokens after the first, from the image-free sequence.
        rest = [F.log_softmax(alone[j - 2].float(), -1)[ids[j]].item() for j in scored[1:]]
        assert text_tokens[i] == len(scored) - 1
        assert text[i] == pytest.approx(sum(rest), abs=1e-3)


def test_pope_and_sugarcrepe_rows_carry_every_reference(
    checkpoint: Path, images: list[Path], tmp_path: Path, require_deepspeed: None
) -> None:
    from likelihood_suite import ScorerPool, run_pope, run_sugarcrepe

    pope_dir, crepe_dir, out = tmp_path / "pope", tmp_path / "crepe", tmp_path / "out"
    pope_dir.mkdir()
    crepe_dir.mkdir()
    for directory in (pope_dir, crepe_dir):
        for path in images:
            (directory / path.name).symlink_to(path)
    samples = [
        {
            "key": f"{split}-{p.stem}-{o}",
            "image_key": p.stem,
            "image": p.name,
            "split": split,
            "object": o,
            "label": int(o == "dog") ^ (i % 2),
        }
        for i, p in enumerate(images)
        for split in ("adversarial", "random")
        for o in ("dog", "apple")
    ]
    (pope_dir / "manifest.json").write_text(json.dumps({"samples": samples}))
    pairs = [
        {
            "key": f"pair{i}",
            "subset": "replace_obj",
            "image": p.name,
            "positive": "A red ball.",
            "negative": "Two dogs play.",
        }
        for i, p in enumerate(images)
    ]
    (crepe_dir / "manifest.json").write_text(json.dumps({"samples": pairs}))
    # A row written before the text-only reference existed is scored again.
    out.mkdir()
    stale = {**samples[0], "logp_image": 0.0, "logp_gray": 0.0, "llr": 0.0, "tokens": 1}
    (out / "pope.jsonl").write_text(json.dumps(stale) + "\n")
    with ScorerPool(checkpoint, False, 1) as pool:
        pope = run_pope(pool, pope_dir, out, 0)
        crepe = run_sugarcrepe(pool, crepe_dir, out, 0)
    assert pope["n_items"] == len(samples)
    for split in ("adversarial", "random", "all"):
        assert set(pope["summary"][split]) == {"auroc_llr", "auroc_logp_image", "auroc_llr_text"}
    rows = [json.loads(line) for line in (out / "pope.jsonl").read_text().splitlines()]
    assert len(rows) == len(samples) + 1 and rows[1]["key"] == samples[0]["key"]
    for row in rows[1:]:
        assert row["llr"] == pytest.approx(row["logp_image"] - row["logp_gray"])
        assert row["llr_text"] == pytest.approx(row["logp_image_tail"] - row["logp_text"])
        assert row["tokens_text"] == row["tokens"] - 1
    assert set(crepe["summary"]["all"]) == {
        "accuracy",
        "accuracy_debiased",
        "accuracy_text_debiased",
    }
    rows = [json.loads(line) for line in (out / "sugarcrepe.jsonl").read_text().splitlines()]
    for row in rows:
        margin = (row["tail_positive"] - row["text_positive"]) - (
            row["tail_negative"] - row["text_negative"]
        )
        assert row["correct_text_debiased"] == int(margin > 0)


def test_likelihood_batches_never_pad_a_text(
    checkpoint: Path, images: list[Path], require_deepspeed: None, monkeypatch: Any
) -> None:
    """Each batch holds texts of one token length and the scores come back in order.

    The splice left-pads, which moves a padded row's RoPE positions and key set; in bf16
    a routed checkpoint's near-step gates turned that into flipped keep decisions and
    failed SMA-61's parity check, so no text may be scored padded."""
    from likelihood_suite import CaptionScorer, open_rgb

    scorer = CaptionScorer(checkpoint, bf16=False, max_batch_tokens=64)
    texts = [
        "A red ball.",
        "Two dogs play in the snow.",
        "A blue ball.",
        "A photo of an apple.",
        "Two cats sleep on the warm sofa.",
        "A green ball.",
    ]
    image = open_rgb(images[0])
    alone = [scorer.score(image, [text]) for text in texts]
    batches: list[list[str]] = []
    score_batch = scorer._score_batch

    def spy(features: Any, positions: Any, batch: list[str]) -> Any:
        batches.append(list(batch))
        return score_batch(features, positions, batch)

    monkeypatch.setattr(scorer, "_score_batch", spy)
    logp, tokens, first, last = scorer.score(image, texts)
    lengths = [{len(scorer.text_inputs(text)[0]) for text in batch} for batch in batches]
    assert all(len(group) == 1 for group in lengths), lengths
    assert sorted(text for batch in batches for text in batch) == sorted(texts)
    assert any(len(batch) > 1 for batch in batches)
    for i, (a_logp, a_tokens, a_first, a_last) in enumerate(alone):
        assert tokens[i] == a_tokens[0]
        assert logp[i] == pytest.approx(a_logp[0], abs=1e-5)
        assert first[i] == pytest.approx(a_first[0], abs=1e-5)
        assert last[i] == pytest.approx(a_last[0], abs=1e-5)


def test_parity_failure_writes_both_compared_losses(
    checkpoint: Path, images: list[Path], tmp_path: Path, require_deepspeed: None
) -> None:
    from likelihood_suite import PARITY_FAILURE, CaptionScorer, open_rgb, parity_tolerance

    scorer = CaptionScorer(checkpoint, bf16=False, failure_dir=tmp_path)
    image, text = open_rgb(images[0]), "Two dogs play in the snow."
    logp, tokens, _, _ = scorer.score(image, [text])
    assert scorer.validation is not None and not (tmp_path / PARITY_FAILURE).exists()
    model_loss = scorer.validation["model_loss"]
    assert scorer.validation["scorer_mean_nll"] == pytest.approx(model_loss, abs=1e-4)
    wrong = -(model_loss + 1.0) * int(tokens[0])
    with pytest.raises(RuntimeError, match="batched scorer disagrees"):
        scorer._validate(image, text, wrong, int(tokens[0]))
    record = json.loads((tmp_path / PARITY_FAILURE).read_text())
    assert record["text"] == text and record["scored_tokens"] == int(tokens[0])
    assert record["model_loss"] == pytest.approx(model_loss)
    assert record["scorer_mean_nll"] == pytest.approx(model_loss + 1.0)
    assert record["abs_difference"] == pytest.approx(1.0)
    assert record["tolerance"] == pytest.approx(parity_tolerance(model_loss))
    assert record["dtype"] == "fp32" and logp.shape == (1,)


def test_imagenet_zeroshot_keeps_its_scores_and_adds_the_period_free_top1(
    checkpoint: Path, images: list[Path], tmp_path: Path, require_deepspeed: None
) -> None:
    """The committed fields come out as the formulas over the scorer's own scores give
    them, and the period-free prediction is the argmax over the prompts scored without
    their closing period."""
    from likelihood_suite import (
        ScorerPool,
        article,
        imagenet100_classes,
        imagenet100_val,
        load_image,
        period_tails,
        run_imagenet_zeroshot,
        score_image,
        score_text_only,
    )

    # 100 distinct class names (every tenth synset is a class), so no two prompts tie.
    adjectives = [
        "red",
        "blue",
        "green",
        "small",
        "big",
        "old",
        "wooden",
        "striped",
        "white",
        "dark",
    ]
    nouns = ["dog", "ball", "cat", "truck", "sofa", "apple", "hose", "bird", "chair", "boat"]
    names = [f"{adjective} {noun}" for adjective in adjectives for noun in nouns]
    root = tmp_path / "imagenet"
    (root / "ILSVRC/Data/CLS-LOC/val").mkdir(parents=True)
    synsets = [f"n{index:08d}" for index in range(1000)]
    (root / "LOC_synset_mapping.txt").write_text(
        "".join(f"{wnid} {names[i // 10]}, other name\n" for i, wnid in enumerate(synsets))
    )
    solution = ["ImageId,PredictionString"]
    for index, wnid in enumerate(synsets[::10]):
        image_id = f"ILSVRC2012_val_{index:08d}"
        solution.append(f"{image_id},{wnid} 1 2 3 4")
        (root / f"ILSVRC/Data/CLS-LOC/val/{image_id}.JPEG").symlink_to(images[index % len(images)])
    (root / "LOC_val_solution.csv").write_text("\n".join(solution) + "\n")
    classes = imagenet100_classes(root)
    texts = [f"A photo of {article(c['name'])} {c['name']}." for c in classes]
    samples = imagenet100_val(root, classes, 1)[::25][:4]
    out = tmp_path / "out"
    with ScorerPool(checkpoint, False, 1) as pool:
        result = run_imagenet_zeroshot(pool, root, out, 1, 4)
        work = [(root / s["image"], texts) for s in samples]
        scored = [r for _, r in pool.scored(pool.map(score_image, work, load_image))]
        bare = [(root / s["image"], [t[:-1] for t in texts]) for s in samples]
        unpunctuated = [r for _, r in pool.scored(pool.map(score_image, bare, load_image))]
        ((_, (prior, _, _, _)),) = pool.scored(pool.map(score_image, [(None, texts)], load_image))
        ((_, (text_prior, _)),) = pool.scored(
            pool.map(score_text_only, [(None, texts)], load_image)
        )
        ((_, (tails,)),) = pool.scored(
            pool.map(period_tails, [(None, ["A red ball.", "A red ball"])], load_image)
        )
    assert tails == [True, False]
    rows = [
        json.loads(line) for line in (out / "imagenet100_zeroshot.jsonl").read_text().splitlines()
    ]
    assert [r["key"] for r in rows] == [s["key"] for s in samples]
    for row, sample, (logp, _, first, last), (bare_logp, *_) in zip(
        rows, samples, scored, unpunctuated, strict=True
    ):
        label = sample["label"]
        assert row["label"] == label
        assert row["prediction"] == int(np.argmax(logp))
        assert row["correct"] == int(np.argmax(logp) == label)
        assert row["prediction_debiased"] == int(np.argmax(logp - prior))
        assert row["rank_of_true"] == int((logp > logp[label]).sum())
        assert row["prediction_text_debiased"] == int(np.argmax(logp - first - text_prior))
        # Without the period is the score of the prompt that has none.
        np.testing.assert_allclose(logp - last, bare_logp, atol=1e-4)
        assert row["prediction_no_period"] == int(np.argmax(bare_logp))
        assert row["correct_no_period"] == int(np.argmax(bare_logp) == label)
    summary = result["summary"]
    assert set(summary) == {
        "top1",
        "top1_debiased",
        "top1_text_debiased",
        "top1_no_period",
        "top5",
        "chance",
    }
    assert summary["top1"]["value"] == pytest.approx(np.mean([r["correct"] for r in rows]))
    assert summary["top1_no_period"]["value"] == pytest.approx(
        np.mean([r["correct_no_period"] for r in rows])
    )
