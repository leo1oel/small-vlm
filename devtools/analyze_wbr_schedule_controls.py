"""Audit matched write-before-read caption controls and paired grounding effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = {
    "correct_nll": ("all", "correct", -1.0),
    "shuffle_gap": ("all", "gap", 1.0),
    "blank_gap": ("all", "blank_gap", 1.0),
    "first8_correct_nll": ("first_8", "correct", -1.0),
    "first8_shuffle_gap": ("first_8", "gap", 1.0),
}


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def nll_values(results: dict, window: str, field: str) -> dict[str, float]:
    rows = [
        row
        for row in results["nll_rows"]
        if row.get("variant", "baseline") == "baseline"
    ]
    correct = {
        row["key"]: float(row["nll"][window])
        for row in rows
        if row["condition"] == "correct"
    }
    if field == "correct":
        return correct
    condition = "shuffled" if field == "gap" else "blank"
    other = {
        row["key"]: float(row["nll"][window])
        for row in rows
        if row["condition"] == condition
    }
    if correct.keys() != other.keys():
        raise ValueError(f"condition {condition!r} does not cover the same sample keys")
    return {key: other[key] - value for key, value in correct.items()}


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    draws = values[
        rng.integers(0, len(values), size=(20_000, len(values)), endpoint=False)
    ].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
    }


def summarize_results(results: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    summary = {}
    for name, (window, field, _) in METRICS.items():
        values = np.asarray(list(nll_values(results, window, field).values()))
        summary[name] = bootstrap_mean(values, rng)
    generation = results["metrics"]["baseline"]
    summary["generation"] = {
        "empty_fraction": float(generation["empty_fraction"]),
        "unique_fraction": float(generation["unique_fraction"]),
        "correct_shuffled_changed_fraction": float(
            generation["correct_shuffled_changed_fraction"]
        ),
        "correct_blank_changed_fraction": float(generation["correct_blank_changed_fraction"]),
    }
    summary["checkpoint"] = results["checkpoint"]
    summary["sample_count"] = len(results["rows"])
    return summary


def paired_contrast(base: dict, variant: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    contrast = {}
    for name, (window, field, benefit_sign) in METRICS.items():
        base_values = nll_values(base, window, field)
        variant_values = nll_values(variant, window, field)
        keys = sorted(base_values.keys() & variant_values.keys())
        if len(keys) != len(base_values) or len(keys) != len(variant_values):
            raise ValueError(f"{name} contrast does not use identical sample keys")
        delta = np.asarray(
            [variant_values[key] - base_values[key] for key in keys], dtype=np.float64
        )
        stat = bootstrap_mean(delta, rng)
        stat["benefit_sign"] = int(benefit_sign)
        stat["improved_fraction"] = float((benefit_sign * delta > 0).mean())
        stat["sample_count"] = len(keys)
        contrast[name] = stat
    return contrast


def trainer_audit(path: Path) -> dict:
    state = load_json(path)
    history = {
        int(row["step"]): row
        for row in state["log_history"]
        if "step" in row and "learning_rate" in row
    }
    selected = {}
    for step in (1, 10, 30, 100, 300, 500, 681, 682, 735, 1000):
        if step not in history:
            continue
        row = history[step]
        selected[str(step)] = {
            key: row.get(key)
            for key in (
                "learning_rate",
                "loss",
                "grad_norm",
                "samples_seen",
                "num_input_tokens_seen",
            )
        }
    last = history[int(state["global_step"])]
    return {
        "path": str(path),
        "global_step": int(state["global_step"]),
        "max_steps": int(state["max_steps"]),
        "final_samples_seen": float(last["samples_seen"]),
        "final_input_tokens_seen": int(last["num_input_tokens_seen"]),
        "selected_steps": selected,
    }


def captions(results: dict, keys: list[str]) -> dict[str, dict[str, str]]:
    rows = {row["key"]: row for row in results["rows"]}
    return {
        key: {
            "reference": rows[key]["reference"],
            "correct": rows[key]["baseline_correct"],
            "shuffled": rows[key]["baseline_shuffled"],
            "blank": rows[key]["baseline_blank"],
            "image": rows[key]["image"],
        }
        for key in keys
    }


def render(args: argparse.Namespace) -> None:
    result_paths = {
        "native_ordinary_proper": args.native_ordinary_results,
        "native_wbr_compressed": args.native_wbr_compressed_results,
        "native_wbr_proper": args.native_wbr_proper_results,
        "external_ordinary_proper": args.external_ordinary_results,
        "external_wbr_compressed": args.external_wbr_compressed_results,
        "external_wbr_proper": args.external_wbr_proper_results,
    }
    state_paths = {
        "native_ordinary_proper": args.native_ordinary_state,
        "native_wbr_compressed": args.native_wbr_compressed_state,
        "native_wbr_proper": args.native_wbr_proper_state,
        "external_ordinary_proper": args.external_ordinary_state,
        "external_wbr_compressed": args.external_wbr_compressed_state,
        "external_wbr_proper": args.external_wbr_proper_state,
    }
    if args.native_wbr_frozen_attention_results is not None:
        if args.native_wbr_frozen_attention_state is None:
            raise ValueError(
                "--native-wbr-frozen-attention-state is required when its results are set"
            )
        result_paths["native_wbr_frozen_attention"] = (
            args.native_wbr_frozen_attention_results
        )
        state_paths["native_wbr_frozen_attention"] = args.native_wbr_frozen_attention_state
    results = {name: load_json(path) for name, path in result_paths.items()}
    sample_keys = [row["key"] for row in results["native_ordinary_proper"]["rows"]]
    for name, data in results.items():
        keys = [row["key"] for row in data["rows"]]
        if keys != sample_keys:
            raise ValueError(f"{name} does not preserve the canonical sample-key order")

    contrast_specs = {
        "native_schedule_proper_minus_compressed": (
            "native_wbr_compressed",
            "native_wbr_proper",
        ),
        "external_schedule_proper_minus_compressed": (
            "external_wbr_compressed",
            "external_wbr_proper",
        ),
        "native_wbr_minus_ordinary_at_proper_schedule": (
            "native_ordinary_proper",
            "native_wbr_proper",
        ),
        "wbr_native_minus_external_at_proper_schedule": (
            "external_wbr_proper",
            "native_wbr_proper",
        ),
    }
    if "native_wbr_frozen_attention" in results:
        contrast_specs["native_frozen_attention_minus_trainable_attention"] = (
            "native_wbr_proper",
            "native_wbr_frozen_attention",
        )
    output = {
        "schema": 1,
        "metric_convention": {
            "correct_nll": "lower is better",
            "shuffle_gap": "shuffled NLL minus correct NLL; higher is better",
            "blank_gap": "blank NLL minus correct NLL; higher is better",
            "first8_correct_nll": "lower is better",
            "first8_shuffle_gap": "higher is better",
            "contrast": "variant minus base",
            "uncertainty": "paired or unpaired sample bootstrap, 20,000 draws, 95% percentile CI",
        },
        "results": {
            name: summarize_results(data, 20260821 + index)
            for index, (name, data) in enumerate(results.items())
        },
        "trainer_audit": {name: trainer_audit(path) for name, path in state_paths.items()},
        "contrasts": {
            name: {
                "base": base,
                "variant": variant,
                "metrics": paired_contrast(
                    results[base], results[variant], 20260831 + index
                ),
            }
            for index, (name, (base, variant)) in enumerate(contrast_specs.items())
        },
        "captions": {
            name: captions(data, sample_keys[:12]) for name, data in results.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for branch in (
        "native-ordinary",
        "native-wbr-compressed",
        "native-wbr-proper",
        "external-ordinary",
        "external-wbr-compressed",
        "external-wbr-proper",
    ):
        parser.add_argument(f"--{branch}-results", type=Path, required=True)
        parser.add_argument(f"--{branch}-state", type=Path, required=True)
    parser.add_argument("--native-wbr-frozen-attention-results", type=Path)
    parser.add_argument("--native-wbr-frozen-attention-state", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    render(parse_args())
