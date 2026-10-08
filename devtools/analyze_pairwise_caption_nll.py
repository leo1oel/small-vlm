"""Paired image-level summaries of saved correct/shuffled gold-token scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from caption_visual_credit_map import STOPWORDS, WORD_RE


def analyze(root: Path, dataset: str) -> dict:
    scores = [
        json.loads((root / f"{dataset}-{name}.json").read_text())
        for name in ("baseline", "pairwise")
    ]
    assert scores[0]["manifest_sha256"] == scores[1]["manifest_sha256"]
    manifest = json.loads(Path(scores[0]["manifest"]).read_text())
    references = {str(s["key"]): s["reference"] for s in manifest["samples"]}
    eos = [
        json.loads((Path(s["checkpoint"]) / "config.json").read_text())["eos_token_id"]
        for s in scores
    ]
    assert eos[0] == eos[1]
    assert all(s["alignment_failures"] == 0 for s in scores)
    groups = {k: [] for k in ("all", "function_word", "other_word", "punctuation", "eos")}
    windows = {
        "no_eos": (0, 100000),
        "tokens_0_15": (0, 16),
        "tokens_16_63": (16, 64),
        "tokens_64_255": (64, 256),
        "tokens_256_plus": (256, 100000),
    }
    groups.update({k: [] for k in windows})
    wins = []
    for a, b in zip(scores[0]["rows"], scores[1]["rows"], strict=True):
        assert (a["key"], a["donor_key"]) == (b["key"], b["donor_key"])
        assert [t["target_id"] for t in a["tokens"]] == [t["target_id"] for t in b["tokens"]]
        assert sum(t["target_id"] == eos[0] for t in a["tokens"]) == 1
        spans = list(WORD_RE.finditer(references[a["key"]]))
        values = np.asarray(
            [
                [x["correct_nll"], x["shuffled_nll"], y["correct_nll"], y["shuffled_nll"]]
                for x, y in zip(a["tokens"], b["tokens"], strict=True)
            ]
        )
        assert np.isfinite(values).all()
        categories = []
        for t in a["tokens"]:
            words = [
                w.group().casefold()
                for w in spans
                if w.end() > t["offset"][0] and w.start() < t["offset"][1]
            ]
            category = (
                "eos"
                if t["target_id"] == eos[0]
                else "punctuation"
                if not words
                else "function_word"
                if all(w in STOPWORDS for w in words)
                else "other_word"
            )
            categories.append(category)
        groups["all"].append(values.mean(axis=0))
        for category in groups:
            indexes = [i for i, c in enumerate(categories) if c == category]
            if indexes:
                groups[category].append(values[indexes].mean(axis=0))
        for name, (lo, hi) in windows.items():
            indexes = [
                i for i, t in enumerate(a["tokens"]) if lo <= i < hi and t["target_id"] != eos[0]
            ]
            if indexes:
                groups[name].append(values[indexes].mean(axis=0))
        wins.append([a["mean_visual_credit"] > 0, b["mean_visual_credit"] > 0])
    result = {
        "selection_kind": manifest["selection_kind"],
        "n_images": len(wins),
        "manifest_sha256": scores[0]["manifest_sha256"],
        "positive_gap_fraction_baseline_pairwise": np.mean(wins, axis=0).tolist(),
        "max_cuda_memory_gb": [s["max_cuda_memory_gb"] for s in scores],
        "groups": {},
    }
    for category, rows in groups.items():
        v = np.asarray(rows)
        if not len(v):
            continue
        delta = v[:, 2:] - v[:, :2]
        rng = np.random.default_rng(20260912)
        draws = delta[rng.integers(len(v), size=(4000, len(v)))].mean(axis=1)
        result["groups"][category] = {
            "n_images": len(v),
            "means_baseline_correct_shuffled_pairwise_correct_shuffled": v.mean(axis=0).tolist(),
            "delta_correct_shuffled": delta.mean(axis=0).tolist(),
            "delta_95ci_lower_upper": np.quantile(draws, [0.025, 0.975], axis=0).tolist(),
            "fraction_correct_nll_worse": float((delta[:, 0] > 0).mean()),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results = {
        "units": "nats/token; token means within each image, then equal-weight image means",
        "uncertainty": "4000 paired image bootstrap draws, seed20260912; no seed-to-seed training uncertainty",
        "categories": "offset-based function-word heuristic, not visual factuality annotation; other_word is not synonymous with visual word",
        "datasets": {d: analyze(args.root, d) for d in ("recap", "coco-test")},
    }
    (args.root / "analysis.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
