"""Statistics of the campaign evaluation suite (report section 5.5), and its summaries.

Every arm difference is a paired bootstrap over images (10,000 draws): both arms are
resampled with the same image indices, so image difficulty cancels.
CAPEval adds a second level: after resampling images, each sampled image takes the
verdicts of one judge pass drawn at random (independently per arm), so judge noise
enters the interval as well as image sampling.

  summarize <eval dir>            write <eval dir>/tier_a.json from the files the tier-A
                                  launcher wrote (see docs/evaluation-harnesses.md)
  compare <eval dir A> <eval dir B> [--output file]
                                  paired differences B - A on every shared measurement
  interaction <A> <B> <C> <D> [--output file]
                                  the paired 2x2 interaction (D - C) - (B - A) on every
                                  measurement all four hold: is B's change over A the
                                  same change in the other row of the factorial
  caption-stats <captions.json> --checkpoint <ckpt> --max-new-tokens N --output <file>
                                  captions at the generation cap and looping captions
  decide --a <dir seed 1> <dir seed 2> --b <dir seed 1> <dir seed 2> [--output file]
                                  the section 5.5 rule on every headline metric: a
                                  difference counts when every seed pair's paired CI
                                  excludes zero and it exceeds twice the seed spread

Library functions are pure numpy, so the summaries run on a login node in seconds.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DRAWS = 10_000
SEED = 20261014
# A caption is "at the cap" when it used at least this fraction of max_new_tokens;
# re-tokenizing a stripped caption can lose a token or two against the generated count.
CAP_FRACTION = 0.995
# A caption is "looping" when one 12-word sequence occurs at least 5 times in it: on fp32
# captions at a 2048 cap a degenerate loop repeats one 12-gram hundreds of times, while a
# long description repeats a 12-word phrase at most about 4 times.
LOOP_NGRAM, LOOP_REPEATS = 12, 5


# ---------------------------------------------------------------------------
# Generic bootstrap helpers
# ---------------------------------------------------------------------------


def _indices(n: int, draws: int, seed: int) -> np.ndarray:
    if n < 1:
        raise ValueError("bootstrap needs at least one image")
    return np.random.default_rng(seed).integers(n, size=(draws, n))


def ratio_bootstrap(
    numerators: np.ndarray, denominators: np.ndarray, draws: int = DRAWS, seed: int = SEED
) -> dict[str, Any]:
    """Pooled ratio sum(num)/sum(den) over images with an image-bootstrap 95% CI.

    `numerators` may be 2-D (images x conditions); the denominator is per image.
    """
    num = np.asarray(numerators, dtype=np.float64)
    den = np.asarray(denominators, dtype=np.float64)
    idx = _indices(len(den), draws, seed)
    point = num.sum(axis=0) / den.sum()
    sampled = num[idx].sum(axis=1) / den[idx].sum(axis=1).reshape(draws, *([1] * (num.ndim - 1)))
    low, high = np.quantile(sampled, [0.025, 0.975], axis=0)
    return {"value": point.tolist(), "ci95": [low.tolist(), high.tolist()]}


def mean_bootstrap(values: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    idx = _indices(len(values), draws, seed)
    sampled = values[idx].mean(axis=1)
    return {
        "value": float(values.mean()),
        "ci95": [float(x) for x in np.quantile(sampled, [0.025, 0.975])],
        "n": len(values),
    }


def paired_difference(
    statistic: Callable[[np.ndarray], float],
    n: int,
    arm_a: Callable[[np.ndarray], Any],
    arm_b: Callable[[np.ndarray], Any],
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Generic paired bootstrap: `arm_x(indices)` returns that arm's data for the
    resampled images and `statistic` reduces it to one number; reports B - A."""
    full = np.arange(n)
    point = statistic(arm_b(full)) - statistic(arm_a(full))
    sampled = np.empty(draws)
    for draw, idx in enumerate(_indices(n, draws, seed)):
        sampled[draw] = statistic(arm_b(idx)) - statistic(arm_a(idx))
    low, high = np.quantile(sampled, [0.025, 0.975])
    return {
        "difference": float(point),
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "n": n,
        "draws": draws,
    }


def paired_mean_difference(
    a: np.ndarray, b: np.ndarray, draws: int = DRAWS, seed: int = SEED
) -> dict[str, Any]:
    """Paired image-level bootstrap of mean(b) - mean(a) (aligned per-image values)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired arrays must align image by image")
    diff = b - a
    idx = _indices(len(diff), draws, seed)
    sampled = diff[idx].mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return {
        "difference": float(diff.mean()),
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "n": len(diff),
        "draws": draws,
    }


def paired_ratio_difference(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Paired bootstrap of sum(num_b)/sum(den_b) - sum(num_a)/sum(den_a)."""
    arrays = [np.asarray(x, dtype=np.float64) for x in (num_a, den_a, num_b, den_b)]
    if len({len(x) for x in arrays}) != 1:
        raise ValueError("paired arrays must align image by image")
    na, da, nb, db = arrays
    idx = _indices(len(na), draws, seed)
    sampled = nb[idx].sum(1) / db[idx].sum(1) - na[idx].sum(1) / da[idx].sum(1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return {
        "difference": float(nb.sum() / db.sum() - na.sum() / da.sum()),
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "n": len(na),
        "draws": draws,
    }


# ---------------------------------------------------------------------------
# AUROC
# ---------------------------------------------------------------------------


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC with ties counted as one half; labels are 0/1."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    # Average ranks over ties.
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts = np.concatenate([[0], boundaries])
    stops = np.concatenate([boundaries, [len(scores)]])
    for start, stop in zip(starts, stops, strict=True):
        ranks[order[start:stop]] = (start + stop + 1) / 2.0
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def clustered_auroc(
    scores: np.ndarray,
    labels: np.ndarray,
    clusters: Sequence[str],
    draws: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """AUROC with a 95% CI from resampling clusters (images), not items: POPE asks
    several questions of each image, so items of one image are not independent."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    names, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(names))]
    sampled = []
    for idx in _indices(len(names), draws, seed):
        rows = np.concatenate([members[k] for k in idx])
        sampled.append(auroc(scores[rows], labels[rows]))
    low, high = np.nanquantile(np.asarray(sampled), [0.025, 0.975])
    return {
        "value": auroc(scores, labels),
        "ci95": [float(low), float(high)],
        "n_items": len(scores),
        "n_images": len(names),
    }


# ---------------------------------------------------------------------------
# CAPEval: judge passes, two-level bootstrap, caption caps and loops
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _find(directory: Path, name: str) -> Path | None:
    """`name` or its gzipped copy (experiments.py collect gzips large files)."""
    for candidate in (directory / name, directory / f"{name}.gz"):
        if candidate.is_file():
            return candidate
    return None


def _judge_file(directory: Path) -> Path | None:
    """A pass's compact verdicts.jsonl, else its full evaluate.jsonl (older passes)."""
    return _find(directory, "verdicts.jsonl") or _find(directory, "evaluate.jsonl")


def load_judge_passes(judge_dir: Path) -> dict[str, np.ndarray]:
    """Per-image (yes, no, total) counts of every judge pass under `judge_dir`.

    Passes are `judge_dir/pass-<k>/`; a single-pass layout (`judge_dir/evaluate.jsonl`,
    as evaluations before the three-pass default wrote) counts as one pass.
    Returns {"images": names, "counts": array[passes, images, 3]}.
    """
    passes = sorted(
        (p for p in judge_dir.glob("pass-*") if _judge_file(p)),
        key=lambda p: int(p.name.split("-", 1)[1]),
    )
    files = [_judge_file(p) for p in passes] or [_judge_file(judge_dir)]
    files = [f for f in files if f is not None]
    if not files:
        raise FileNotFoundError(f"no judge pass under {judge_dir}")
    images: list[str] | None = None
    counts = []
    for file in files:
        rows = {row["image_id"]: row for row in read_jsonl(file) if row.get("status") == "ok"}
        names = sorted(rows)
        if images is None:
            images = names
        elif names != images:
            raise ValueError(f"judge pass {file} covers different images")
        counts.append(
            [[int(rows[n]["yes1"]), int(rows[n]["no1"]), int(rows[n]["total1"])] for n in names]
        )
    return {"images": np.asarray(images), "counts": np.asarray(counts, dtype=np.float64)}


def _capeval_metrics(counts: np.ndarray) -> np.ndarray:
    """(C, P, yes-rate) in percent from summed (yes, no, total) counts over images."""
    yes, no, total = counts[..., 0].sum(-1), counts[..., 1].sum(-1), counts[..., 2].sum(-1)
    mentioned = yes + no
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack(
            [100 * mentioned / total, 100 * yes / mentioned, 100 * yes / total], axis=-1
        )


CAPEVAL_FIELDS = ("C", "P", "yes_rate")


def capeval_summary(passes: dict[str, np.ndarray], draws: int = DRAWS, seed: int = SEED) -> dict:
    counts = passes["counts"]  # passes x images x 3
    n_passes, n_images, _ = counts.shape
    per_pass = _capeval_metrics(counts)  # passes x 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(n_images, size=(draws, n_images))
    pick = rng.integers(n_passes, size=(draws, n_images))
    sampled = _capeval_metrics(counts[pick, idx])  # draws x 3
    low, high = np.quantile(sampled, [0.025, 0.975], axis=0)
    out: dict[str, Any] = {"n_images": n_images, "n_passes": n_passes, "draws": draws}
    for k, field in enumerate(CAPEVAL_FIELDS):
        out[field] = {
            "mean_over_passes": float(per_pass[:, k].mean()),
            "per_pass": per_pass[:, k].round(4).tolist(),
            "pass_spread": float(per_pass[:, k].max() - per_pass[:, k].min()),
            "ci95_two_level": [float(low[k]), float(high[k])],
        }
    return out


def capeval_paired_difference(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray], draws: int = DRAWS, seed: int = SEED
) -> dict[str, Any]:
    """Two-level paired bootstrap of B - A: resample images (shared by both arms), then
    draw one judge pass per sampled image independently for each arm."""
    if not np.array_equal(a["images"], b["images"]):
        raise ValueError("CAPEval arms were judged on different images")
    ca, cb = a["counts"], b["counts"]
    n_images = ca.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(n_images, size=(draws, n_images))
    pick_a = rng.integers(ca.shape[0], size=(draws, n_images))
    pick_b = rng.integers(cb.shape[0], size=(draws, n_images))
    sampled = _capeval_metrics(cb[pick_b, idx]) - _capeval_metrics(ca[pick_a, idx])
    point = _capeval_metrics(cb).mean(0) - _capeval_metrics(ca).mean(0)
    low, high = np.quantile(sampled, [0.025, 0.975], axis=0)
    return {
        field: {
            "difference": float(point[k]),
            "ci95": [float(low[k]), float(high[k])],
            "excludes_zero": bool(low[k] > 0 or high[k] < 0),
        }
        for k, field in enumerate(CAPEVAL_FIELDS)
    } | {"n_images": n_images, "passes": [int(ca.shape[0]), int(cb.shape[0])], "draws": draws}


def is_looping(caption: str, n: int = LOOP_NGRAM, repeats: int = LOOP_REPEATS) -> bool:
    words = re.findall(r"\w+", caption.lower())
    seen: dict[tuple[str, ...], int] = {}
    for start in range(len(words) - n + 1):
        gram = tuple(words[start : start + n])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] >= repeats:
            return True
    return False


def caption_stats(captions: dict[str, str], token_counts: dict[str, int] | None, cap: int) -> dict:
    """Counts of captions at the generation cap and of looping captions."""
    out: dict[str, Any] = {
        "n_captions": len(captions),
        "max_new_tokens": cap,
        "looping": sum(is_looping(c) for c in captions.values()),
        "looping_rule": f"a word {LOOP_NGRAM}-gram occurs >= {LOOP_REPEATS} times",
        "mean_words": float(np.mean([len(c.split()) for c in captions.values()])),
    }
    if token_counts is not None:
        threshold = math.floor(CAP_FRACTION * cap)
        out["at_cap"] = sum(token_counts[k] >= threshold for k in captions)
        out["at_cap_rule"] = f"re-tokenized caption has >= {threshold} tokens"
        out["mean_tokens"] = float(np.mean([token_counts[k] for k in captions]))
    return out


# ---------------------------------------------------------------------------
# Per-file loaders: per-image arrays the summaries and comparisons share
# ---------------------------------------------------------------------------


def coco1000_rows(path: Path) -> dict[str, np.ndarray]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    rows = sorted(data["rows"], key=lambda r: r["key"])
    conds = ("correct", "shuffled", "blank")
    out = {
        "keys": np.asarray([r["key"] for r in rows]),
        "tokens": np.asarray([r["target_tokens"] for r in rows], dtype=np.float64),
        "nll": np.asarray([[r[f"{c}_nll_sum"] for c in conds] for r in rows], dtype=np.float64),
    }
    if all(f"{c}_eos_nll" in r for r in rows for c in conds):
        eos = np.asarray([[r[f"{c}_eos_nll"] for c in conds] for r in rows], dtype=np.float64)
        out["caption_nll"] = out["nll"] - eos
        out["caption_tokens"] = out["tokens"] - 1
    # Content tokens: every non-EOS target except the last (paper_heldout_eval.scored_row).
    if all(f"{c}_content_nll_sum" in r for r in rows for c in conds):
        out["content_nll"] = np.asarray(
            [[r[f"{c}_content_nll_sum"] for c in conds] for r in rows], dtype=np.float64
        )
        out["content_tokens"] = np.asarray([r["content_tokens"] for r in rows], dtype=np.float64)
    return out


def coco1000_summary(path: Path) -> dict[str, Any]:
    rows = coco1000_rows(path)
    out: dict[str, Any] = {"n_images": len(rows["keys"])}
    for prefix, nll, tokens in (
        ("caption_token", rows.get("caption_nll"), rows.get("caption_tokens")),
        ("content_token", rows.get("content_nll"), rows.get("content_tokens")),
        ("with_eos", rows["nll"], rows["tokens"]),
    ):
        if nll is None or tokens is None:
            continue
        gaps = nll[:, 1:] - nll[:, :1]
        nll_ci = ratio_bootstrap(nll, tokens)
        gap_ci = ratio_bootstrap(gaps, tokens)
        out[prefix] = {
            "nll_correct": nll_ci["value"][0],
            "nll_shuffled": nll_ci["value"][1],
            "nll_blank": nll_ci["value"][2],
            "nll_correct_ci95": [nll_ci["ci95"][0][0], nll_ci["ci95"][1][0]],
            "gap_shuffled": gap_ci["value"][0],
            "gap_shuffled_ci95": [gap_ci["ci95"][0][0], gap_ci["ci95"][1][0]],
            "gap_blank": gap_ci["value"][1],
            "gap_blank_ci95": [gap_ci["ci95"][0][1], gap_ci["ci95"][1][1]],
        }
    out["primary"] = "caption_token" if "caption_token" in out else "with_eos"
    return out


RECAP_GAPS = ("shuffled", "text_only", "gray", "text_blocked")


def recap_rows(path: Path) -> dict[str, np.ndarray]:
    rows = sorted(read_jsonl(path), key=lambda r: r["key"])
    out: dict[str, np.ndarray] = {
        "keys": np.asarray([r["key"] for r in rows]),
        "tokens": np.asarray([r["target_tokens"] for r in rows], dtype=np.float64),
        "image": np.asarray([r["image"] for r in rows], dtype=np.float64),
    }
    for condition in RECAP_GAPS:
        if all(condition in r for r in rows):
            out[condition] = np.asarray([r[condition] for r in rows], dtype=np.float64)
    return out


def recap_summary(path: Path) -> dict[str, Any]:
    rows = recap_rows(path)
    out: dict[str, Any] = {"n_images": len(rows["keys"])}
    out["nll_image"] = ratio_bootstrap(rows["image"], rows["tokens"])
    for condition in RECAP_GAPS:
        if condition in rows:
            out[f"gap_{condition}"] = ratio_bootstrap(
                rows[condition] - rows["image"], rows["tokens"]
            )
    return out


def likelihood_rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def _summary_file(directory: Path, name: str) -> dict | None:
    path = _find(directory, name)
    if path is None:
        return None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# summarize / compare
# ---------------------------------------------------------------------------


def summarize(eval_dir: Path) -> dict[str, Any]:
    """Collect every tier-A measurement present under `eval_dir` into one dictionary."""
    out: dict[str, Any] = {"eval_dir": str(eval_dir.resolve()), "measurements": []}
    coco = _find(eval_dir, "coco1000.json")
    if coco:
        out["coco1000"] = coco1000_summary(coco)
        out["measurements"].append("coco1000")
    recap = _find(eval_dir, "recap256.jsonl")
    if recap:
        out["recap256"] = recap_summary(recap)
        out["measurements"].append("recap256")
    judge = eval_dir / "judge"
    if judge.is_dir():
        try:
            out["capeval"] = capeval_summary(load_judge_passes(judge))
            out["measurements"].append("capeval")
        except FileNotFoundError:
            pass
    stats = _summary_file(eval_dir, "capeval-caption-stats.json")
    if stats:
        out.setdefault("capeval", {})["captions"] = stats
    for name in ("pope", "sugarcrepe", "imagenet100_zeroshot"):
        summary = _summary_file(eval_dir / "likelihood", f"{name}.json")
        if summary:
            out[name] = summary.get("summary", summary)
            out["measurements"].append(name)
    for name in ("geometry", "centroid_probe"):
        summary = _summary_file(eval_dir, f"{name}.json")
        if summary:
            out[name] = summary.get("summary", summary)
            out["measurements"].append(name)
    attentive = _summary_file(eval_dir / "imagenet-attentive-probe", "results.json")
    if attentive:
        out["attentive_probe"] = attentive
        out["measurements"].append("attentive_probe")
    return out


def _align(keys_a: np.ndarray, keys_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the shared keys in two key-sorted arrays."""
    common = np.intersect1d(keys_a, keys_b)
    if len(common) == 0:
        raise ValueError("no shared images")
    return np.searchsorted(keys_a, common), np.searchsorted(keys_b, common)


def compare(dir_a: Path, dir_b: Path, draws: int = DRAWS) -> dict[str, Any]:
    """Paired differences B - A on every measurement both evaluation dirs hold."""
    out: dict[str, Any] = {"a": str(dir_a.resolve()), "b": str(dir_b.resolve())}
    coco_a, coco_b = _find(dir_a, "coco1000.json"), _find(dir_b, "coco1000.json")
    if coco_a and coco_b:
        ra, rb = coco1000_rows(coco_a), coco1000_rows(coco_b)
        ia, ib = _align(ra["keys"], rb["keys"])
        result: dict[str, Any] = {}
        for prefix, nll_key, tok_key in (
            ("caption_token", "caption_nll", "caption_tokens"),
            ("content_token", "content_nll", "content_tokens"),
            ("with_eos", "nll", "tokens"),
        ):
            if nll_key not in ra or nll_key not in rb:
                continue
            na, nb = ra[nll_key][ia], rb[nll_key][ib]
            ta, tb = ra[tok_key][ia], rb[tok_key][ib]
            result[prefix] = {
                "nll_correct": paired_ratio_difference(na[:, 0], ta, nb[:, 0], tb, draws),
                "gap_shuffled": paired_ratio_difference(
                    na[:, 1] - na[:, 0], ta, nb[:, 1] - nb[:, 0], tb, draws
                ),
                "gap_blank": paired_ratio_difference(
                    na[:, 2] - na[:, 0], ta, nb[:, 2] - nb[:, 0], tb, draws
                ),
            }
        out["coco1000"] = result
    rec_a, rec_b = _find(dir_a, "recap256.jsonl"), _find(dir_b, "recap256.jsonl")
    if rec_a and rec_b:
        ra, rb = recap_rows(rec_a), recap_rows(rec_b)
        ia, ib = _align(ra["keys"], rb["keys"])
        result = {
            "nll_image": paired_ratio_difference(
                ra["image"][ia], ra["tokens"][ia], rb["image"][ib], rb["tokens"][ib], draws
            )
        }
        for condition in RECAP_GAPS:
            if condition in ra and condition in rb:
                result[f"gap_{condition}"] = paired_ratio_difference(
                    ra[condition][ia] - ra["image"][ia],
                    ra["tokens"][ia],
                    rb[condition][ib] - rb["image"][ib],
                    rb["tokens"][ib],
                    draws,
                )
        out["recap256"] = result
    if (dir_a / "judge").is_dir() and (dir_b / "judge").is_dir():
        try:
            out["capeval"] = capeval_paired_difference(
                load_judge_passes(dir_a / "judge"), load_judge_passes(dir_b / "judge"), draws
            )
        except FileNotFoundError:
            pass
    for name, field, out_name in ITEM_ACCURACIES:
        pa = _find(dir_a / "likelihood", f"{name}.jsonl")
        pb = _find(dir_b / "likelihood", f"{name}.jsonl")
        if pa and pb:
            rows_a, rows_b = read_jsonl(pa), read_jsonl(pb)
            if not all(field in r for r in rows_a + rows_b):
                continue
            out[out_name] = _paired_rows(rows_a, rows_b, field, draws)
    pa = _find(dir_a / "likelihood", "pope.jsonl")
    pb = _find(dir_b / "likelihood", "pope.jsonl")
    if pa and pb:
        rows_a, rows_b = read_jsonl(pa), read_jsonl(pb)
        out["pope"] = pope_paired_auroc(rows_a, rows_b, min(draws, 2000))
        # The scores without the gray reference (llr_text only in newer pope.jsonl), and
        # every score without the closing period (likelihood_suite.py --period-free).
        for field in (
            "logp_image",
            "llr_text",
            "llr_no_period",
            "logp_image_no_period",
            "llr_text_no_period",
        ):
            if all(field in r for r in rows_a + rows_b):
                out[f"pope_{field}"] = pope_paired_auroc(
                    rows_a, rows_b, min(draws, 2000), score=field
                )
    return out


# Per-item 0/1 accuracies of the likelihood suite: (file, field, output name). The
# period-free fields (the likelihood without the sentence-ending period; SugarCrepe's only
# under likelihood_suite.py --period-free) are compared only where the scorer wrote them.
ITEM_ACCURACIES = (
    ("sugarcrepe", "correct", "sugarcrepe"),
    ("sugarcrepe", "correct_no_period", "sugarcrepe_no_period"),
    ("imagenet100_zeroshot", "correct", "imagenet100_zeroshot"),
    ("imagenet100_zeroshot", "correct_no_period", "imagenet100_zeroshot_no_period"),
)


def _contrast_entry(point: float, sampled: np.ndarray, n: int, draws: int) -> dict[str, Any]:
    low, high = np.nanquantile(sampled, [0.025, 0.975])
    return {
        "difference": float(point),
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "n": n,
        "draws": draws,
    }


def _shared_keys(key_arrays: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Positions, in each key-sorted array, of the keys every array holds."""
    common = key_arrays[0]
    for keys in key_arrays[1:]:
        common = np.intersect1d(common, keys)
    if len(common) == 0:
        raise ValueError("no shared images")
    return [np.searchsorted(keys, common) for keys in key_arrays]


def contrast(
    dirs: Sequence[Path], weights: Sequence[float], draws: int = DRAWS, seed: int = SEED
) -> dict[str, Any]:
    """A paired linear contrast sum_k w_k * metric_k over several evaluation dirs.

    Every arm is resampled with the same image indices (CAPEval: the same images, then
    one judge pass per sampled image drawn independently for each arm; POPE: the same
    image clusters), as `compare` does for two arms; with weights (-1, +1) the point
    values are `compare`'s. Only measurements every dir holds are reported, under the
    same keys as `compare`'s output, each as {difference, ci95, excludes_zero, n, draws}.
    """
    if len(dirs) != len(weights) or len(dirs) < 2:
        raise ValueError("give one weight per evaluation dir, at least two dirs")
    w = np.asarray(weights, dtype=np.float64)
    out: dict[str, Any] = {"dirs": [str(Path(d).resolve()) for d in dirs], "weights": w.tolist()}
    cocos = [_find(Path(d), "coco1000.json") for d in dirs]
    if all(cocos):
        rows = [coco1000_rows(path) for path in cocos if path is not None]
        positions = _shared_keys([r["keys"] for r in rows])
        idx = _indices(len(positions[0]), draws, seed)
        result: dict[str, Any] = {}
        for prefix, nll_key, tok_key in (
            ("caption_token", "caption_nll", "caption_tokens"),
            ("content_token", "content_nll", "content_tokens"),
            ("with_eos", "nll", "tokens"),
        ):
            if not all(nll_key in r for r in rows):
                continue
            nll = [r[nll_key][p] for r, p in zip(rows, positions, strict=True)]
            tok = [r[tok_key][p] for r, p in zip(rows, positions, strict=True)]
            entries = {}
            for name, column in (
                ("nll_correct", lambda x: x[:, 0]),
                ("gap_shuffled", lambda x: x[:, 1] - x[:, 0]),
                ("gap_blank", lambda x: x[:, 2] - x[:, 0]),
            ):
                values = [column(x) for x in nll]
                point = sum(wk * v.sum() / t.sum() for wk, v, t in zip(w, values, tok, strict=True))
                sampled = sum(
                    wk * v[idx].sum(1) / t[idx].sum(1)
                    for wk, v, t in zip(w, values, tok, strict=True)
                )
                entries[name] = _contrast_entry(point, sampled, len(positions[0]), draws)
            result[prefix] = entries
        out["coco1000"] = result
    recaps = [_find(Path(d), "recap256.jsonl") for d in dirs]
    if all(recaps):
        rows = [recap_rows(path) for path in recaps if path is not None]
        positions = _shared_keys([r["keys"] for r in rows])
        idx = _indices(len(positions[0]), draws, seed)
        tok = [r["tokens"][p] for r, p in zip(rows, positions, strict=True)]
        image = [r["image"][p] for r, p in zip(rows, positions, strict=True)]
        series = {"nll_image": image}
        for condition in RECAP_GAPS:
            if all(condition in r for r in rows):
                series[f"gap_{condition}"] = [
                    r[condition][p] - x for r, p, x in zip(rows, positions, image, strict=True)
                ]
        result = {}
        for name, values in series.items():
            point = sum(wk * v.sum() / t.sum() for wk, v, t in zip(w, values, tok, strict=True))
            sampled = sum(
                wk * v[idx].sum(1) / t[idx].sum(1) for wk, v, t in zip(w, values, tok, strict=True)
            )
            result[name] = _contrast_entry(point, sampled, len(positions[0]), draws)
        out["recap256"] = result
    if all((Path(d) / "judge").is_dir() for d in dirs):
        try:
            passes = [load_judge_passes(Path(d) / "judge") for d in dirs]
        except FileNotFoundError:
            passes = []
        if passes:
            out["capeval"] = _capeval_contrast(passes, w, draws, seed)
    for name, field, out_name in ITEM_ACCURACIES:
        paths = [_find(Path(d) / "likelihood", f"{name}.jsonl") for d in dirs]
        if not all(paths):
            continue
        rows = [read_jsonl(path) for path in paths if path is not None]
        if not all(field in r for arm in rows for r in arm):
            continue
        by_key = [{r["key"]: float(r[field]) for r in arm} for arm in rows]
        keys = sorted(set.intersection(*(set(v) for v in by_key)))
        values = np.stack([np.asarray([v[k] for k in keys]) for v in by_key])
        combined = (w[:, None] * values).sum(0)
        sampled = combined[_indices(len(keys), draws, seed)].mean(axis=1)
        out[out_name] = _contrast_entry(float(combined.mean()), sampled, len(keys), draws)
    popes = [_find(Path(d) / "likelihood", "pope.jsonl") for d in dirs]
    if all(popes):
        rows = [read_jsonl(path) for path in popes if path is not None]
        for score, out_name in (
            ("llr", "pope"),
            ("logp_image", "pope_logp_image"),
            ("llr_text", "pope_llr_text"),
        ):
            if all(score in r for arm in rows for r in arm):
                out[out_name] = _pope_contrast(rows, w, min(draws, 2000), seed, score)
    return out


def _capeval_contrast(
    passes: Sequence[dict[str, np.ndarray]], w: np.ndarray, draws: int, seed: int
) -> dict[str, Any]:
    images = passes[0]["images"]
    if not all(np.array_equal(p["images"], images) for p in passes[1:]):
        raise ValueError("CAPEval arms were judged on different images")
    n_images = len(images)
    rng = np.random.default_rng(seed)
    idx = rng.integers(n_images, size=(draws, n_images))
    picks = [rng.integers(p["counts"].shape[0], size=(draws, n_images)) for p in passes]
    sampled = sum(
        wk * _capeval_metrics(p["counts"][pick, idx])
        for wk, p, pick in zip(w, passes, picks, strict=True)
    )
    point = sum(wk * _capeval_metrics(p["counts"]).mean(0) for wk, p in zip(w, passes, strict=True))
    out: dict[str, Any] = {
        field: _contrast_entry(float(point[k]), sampled[:, k], n_images, draws)
        for k, field in enumerate(CAPEVAL_FIELDS)
    }
    return out | {"n_images": n_images, "passes": [int(p["counts"].shape[0]) for p in passes]}


def _pope_contrast(
    rows: Sequence[list[dict]], w: np.ndarray, draws: int, seed: int, score: str
) -> dict[str, Any]:
    by_key = [{r["key"]: r for r in arm} for arm in rows]
    keys = sorted(set.intersection(*(set(v) for v in by_key)))
    labels = np.asarray([by_key[0][k]["label"] for k in keys])
    scores = [np.asarray([v[k][score] for k in keys]) for v in by_key]
    images = np.asarray([by_key[0][k]["image_key"] for k in keys])
    names, inverse = np.unique(images, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(names))]
    point = sum(wk * auroc(s, labels) for wk, s in zip(w, scores, strict=True))
    sampled = np.empty(draws)
    for draw, idx in enumerate(_indices(len(names), draws, seed)):
        chosen = np.concatenate([members[k] for k in idx])
        sampled[draw] = sum(
            wk * auroc(s[chosen], labels[chosen]) for wk, s in zip(w, scores, strict=True)
        )
    entry = _contrast_entry(point, sampled, len(keys), draws)
    return entry | {"n_items": len(keys), "n_images": len(names)}


def interaction(
    dir_a: Path, dir_b: Path, dir_c: Path, dir_d: Path, draws: int = DRAWS
) -> dict[str, Any]:
    """The paired 2x2 interaction (D - C) - (B - A): with A, B one row of a factorial and
    C, D the other, how much B's change over A differs in the other row. Zero means the
    two factors add."""
    out = contrast([dir_a, dir_b, dir_c, dir_d], [1.0, -1.0, -1.0, 1.0], draws)
    out["contrast"] = "(D - C) - (B - A)"
    return out


def _paired_rows(
    rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], field: str, draws: int
) -> dict[str, Any]:
    """Paired bootstrap of mean(B) - mean(A) of one per-item field over the shared keys."""
    va = {r["key"]: float(r[field]) for r in rows_a}
    vb = {r["key"]: float(r[field]) for r in rows_b}
    keys = sorted(set(va) & set(vb))
    return paired_mean_difference(
        np.asarray([va[k] for k in keys]), np.asarray([vb[k] for k in keys]), draws
    )


def pope_paired_auroc(
    rows_a: list[dict],
    rows_b: list[dict],
    draws: int = 2000,
    seed: int = SEED,
    score: str = "llr",
) -> dict[str, Any]:
    """Paired image-cluster bootstrap of AUROC(B) - AUROC(A) on one score (the LLR by
    default)."""
    by_key_a = {r["key"]: r for r in rows_a}
    by_key_b = {r["key"]: r for r in rows_b}
    keys = sorted(set(by_key_a) & set(by_key_b))
    labels = np.asarray([by_key_a[k]["label"] for k in keys])
    sa = np.asarray([by_key_a[k][score] for k in keys])
    sb = np.asarray([by_key_b[k][score] for k in keys])
    images = np.asarray([by_key_a[k]["image_key"] for k in keys])
    names, inverse = np.unique(images, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(names))]

    def stat(scores: np.ndarray) -> Callable[[np.ndarray], float]:
        def inner(idx: np.ndarray) -> float:
            rows = np.concatenate([members[k] for k in idx])
            return auroc(scores[rows], labels[rows])

        return inner

    point = auroc(sb, labels) - auroc(sa, labels)
    sampled = np.asarray(
        [stat(sb)(idx) - stat(sa)(idx) for idx in _indices(len(names), draws, seed)]
    )
    low, high = np.nanquantile(sampled, [0.025, 0.975])
    return {
        "difference": float(point),
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "n_items": len(keys),
        "n_images": len(names),
        "draws": draws,
    }


# Headline scalars of a tier_a summary: (name, path into summarize()'s output).
HEADLINE = (
    ("coco1000.caption_token.gap_shuffled", ("coco1000", "caption_token", "gap_shuffled")),
    ("coco1000.caption_token.gap_blank", ("coco1000", "caption_token", "gap_blank")),
    ("coco1000.caption_token.nll_correct", ("coco1000", "caption_token", "nll_correct")),
    # COCO-1000 without the sentence-ending target either, which a stronger image reader
    # pays for by predicting more description; read it beside ReCap-256 NLL.
    ("coco1000.content_token.gap_shuffled", ("coco1000", "content_token", "gap_shuffled")),
    ("coco1000.content_token.gap_blank", ("coco1000", "content_token", "gap_blank")),
    ("coco1000.content_token.nll_correct", ("coco1000", "content_token", "nll_correct")),
    ("recap256.nll_image", ("recap256", "nll_image", "value")),
    ("recap256.gap_shuffled", ("recap256", "gap_shuffled", "value")),
    ("recap256.gap_text_only", ("recap256", "gap_text_only", "value")),
    ("capeval.C", ("capeval", "C", "mean_over_passes")),
    ("capeval.P", ("capeval", "P", "mean_over_passes")),
    ("pope.adversarial.auroc_llr", ("pope", "adversarial", "auroc_llr", "value")),
    ("pope.all.auroc_llr", ("pope", "all", "auroc_llr", "value")),
    # Co-primary: no gray reference, which is not neutral for every checkpoint.
    ("pope.adversarial.auroc_logp_image", ("pope", "adversarial", "auroc_logp_image", "value")),
    ("pope.all.auroc_logp_image", ("pope", "all", "auroc_logp_image", "value")),
    ("pope.adversarial.auroc_llr_text", ("pope", "adversarial", "auroc_llr_text", "value")),
    ("pope.all.auroc_llr_text", ("pope", "all", "auroc_llr_text", "value")),
    ("sugarcrepe.all.accuracy", ("sugarcrepe", "all", "accuracy", "value")),
    ("imagenet100_zeroshot.top1", ("imagenet100_zeroshot", "top1", "value")),
    ("centroid_probe.best_layer", ("centroid_probe", "accuracy_best_layer")),
)
# Where compare() puts the paired difference of the same headline metrics.
HEADLINE_COMPARE = {
    "coco1000.caption_token.gap_shuffled": ("coco1000", "caption_token", "gap_shuffled"),
    "coco1000.caption_token.gap_blank": ("coco1000", "caption_token", "gap_blank"),
    "coco1000.caption_token.nll_correct": ("coco1000", "caption_token", "nll_correct"),
    "coco1000.content_token.gap_shuffled": ("coco1000", "content_token", "gap_shuffled"),
    "coco1000.content_token.gap_blank": ("coco1000", "content_token", "gap_blank"),
    "coco1000.content_token.nll_correct": ("coco1000", "content_token", "nll_correct"),
    "recap256.nll_image": ("recap256", "nll_image"),
    "recap256.gap_shuffled": ("recap256", "gap_shuffled"),
    "recap256.gap_text_only": ("recap256", "gap_text_only"),
    "capeval.C": ("capeval", "C"),
    "capeval.P": ("capeval", "P"),
    "sugarcrepe.all.accuracy": ("sugarcrepe",),
    "imagenet100_zeroshot.top1": ("imagenet100_zeroshot",),
    "pope.all.auroc_llr": ("pope",),
    "pope.all.auroc_logp_image": ("pope_logp_image",),
    "pope.all.auroc_llr_text": ("pope_llr_text",),
}


def _dig(value: Any, path: Sequence[str]) -> Any:
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if isinstance(value, list):  # ratio_bootstrap values of one condition
        return value[0] if len(value) == 1 else None
    return value


def decide(dirs_a: Sequence[Path], dirs_b: Sequence[Path], draws: int = DRAWS) -> dict[str, Any]:
    """Section 5.5's rule for arm B vs arm A, each evaluated at matched seeds (dirs in the
    same seed order): `counts` when every seed pair's paired 95% CI excludes zero on the
    same side and |mean difference| > 2 x the seed spread (the largest within-arm range
    over seeds); `add a seed` when it lies between one and two seed spreads; else `noise`."""
    if len(dirs_a) != len(dirs_b) or not dirs_a:
        raise ValueError("give both arms the same seeds, in the same order")
    summaries_a = [summarize(d) for d in dirs_a]
    summaries_b = [summarize(d) for d in dirs_b]
    pairs = [compare(a, b, draws) for a, b in zip(dirs_a, dirs_b, strict=True)]
    out: dict[str, Any] = {
        "a": [str(d) for d in dirs_a],
        "b": [str(d) for d in dirs_b],
        "metrics": {},
    }
    for name, path in HEADLINE:
        va = [_dig(s, path) for s in summaries_a]
        vb = [_dig(s, path) for s in summaries_b]
        if any(v is None for v in va + vb):
            continue
        difference = float(np.mean(vb) - np.mean(va))
        spread = float(max(np.ptp(va), np.ptp(vb))) if len(va) > 1 else float("nan")
        entry: dict[str, Any] = {"a": va, "b": vb, "difference": difference, "seed_spread": spread}
        cis = [_dig(p, HEADLINE_COMPARE[name]) for p in pairs] if name in HEADLINE_COMPARE else []
        cis = [c for c in cis if isinstance(c, dict) and "ci95" in c]
        if cis:
            entry["seed_pair_ci95"] = [c["ci95"] for c in cis]
            sides = {np.sign(c["difference"]) for c in cis}
            entry["cis_exclude_zero"] = all(c["excludes_zero"] for c in cis) and len(sides) == 1
        if math.isnan(spread):
            entry["verdict"] = "needs two seeds"
        elif entry.get("cis_exclude_zero", True) and abs(difference) > 2 * spread:
            entry["verdict"] = "counts"
        elif abs(difference) > spread:
            entry["verdict"] = "add a seed"
        else:
            entry["verdict"] = "noise"
        out["metrics"][name] = entry
    return out


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("summarize", help="write <eval dir>/tier_a.json")
    p.add_argument("eval_dir", type=Path)
    p.add_argument("--output", type=Path)
    p = sub.add_parser("compare", help="paired differences B - A")
    p.add_argument("eval_dir_a", type=Path)
    p.add_argument("eval_dir_b", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--draws", type=int, default=DRAWS)
    p = sub.add_parser("interaction", help="the paired 2x2 interaction (D - C) - (B - A)")
    for name in ("a", "b", "c", "d"):
        p.add_argument(f"eval_dir_{name}", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--draws", type=int, default=DRAWS)
    p = sub.add_parser("decide", help="the section 5.5 decision rule over seeds")
    p.add_argument(
        "--a", type=Path, nargs="+", required=True, help="arm A's eval dirs, one per seed"
    )
    p.add_argument("--b", type=Path, nargs="+", required=True, help="arm B's, same seed order")
    p.add_argument("--output", type=Path)
    p.add_argument("--draws", type=int, default=DRAWS)
    p = sub.add_parser("caption-stats", help="captions at the cap and looping captions")
    p.add_argument("captions", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True, help="for its tokenizer")
    p.add_argument("--max-new-tokens", type=int, required=True)
    p.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "caption-stats":
        from transformers import AutoTokenizer

        captions = json.loads(args.captions.read_text())
        tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint))
        counts = {
            key: len(tokenizer(text, add_special_tokens=False)["input_ids"])
            for key, text in captions.items()
        }
        result = caption_stats(captions, counts, args.max_new_tokens)
        output = args.output
    elif args.command == "decide":
        result = decide(args.a, args.b, args.draws)
        output = args.output
    elif args.command == "interaction":
        result = interaction(
            args.eval_dir_a, args.eval_dir_b, args.eval_dir_c, args.eval_dir_d, args.draws
        )
        output = args.output
    elif args.command == "summarize":
        result = summarize(args.eval_dir)
        output = args.output or args.eval_dir / "tier_a.json"
    else:
        result = compare(args.eval_dir_a, args.eval_dir_b, args.draws)
        output = args.output
    if output is None:
        print(json.dumps(result, indent=2, default=_json_default))
    else:
        write_json(output, result)
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
