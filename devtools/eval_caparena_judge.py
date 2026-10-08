"""Run reproducible CapArena-Auto pair construction, judging, and scoring."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import requests

BASELINES = ("GPT-4o-0806", "CogVLM2-llama3-chat-19B", "MiniCPM-V2.6-8B")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument(
        "--judge-provider",
        choices=("auto", "openai", "azure"),
        default=os.environ.get("CAPARENA_JUDGE_PROVIDER", "auto"),
    )
    parser.add_argument("--judge-model", default=os.environ.get("CAPARENA_JUDGE_MODEL"))
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def build_pairs(
    benchmark: dict[str, Any], captions: dict[str, str], model_name: str, seed: int
) -> list[dict[str, Any]]:
    if set(captions) != set(benchmark):
        missing = sorted(set(benchmark).difference(captions))
        extra = sorted(set(captions).difference(benchmark))
        raise ValueError(f"caption key mismatch: missing={missing[:3]}, extra={extra[:3]}")
    rng = random.Random(seed)
    pairs = []
    for filename, item in benchmark.items():
        baseline = item["ref_model"]
        baseline_caption = item["captions"][baseline]
        model_caption = captions[filename]
        if rng.randint(0, 1) == 0:
            source1, source2 = baseline, model_name
            caption1, caption2 = baseline_caption, model_caption
        else:
            source1, source2 = model_name, baseline
            caption1, caption2 = model_caption, baseline_caption
        pairs.append(
            {
                "img": filename,
                "source1": source1,
                "source2": source2,
                "caption1": caption1,
                "caption2": caption2,
                "ref": item["captions"]["human"],
                "ref_model": baseline,
            }
        )
    return pairs


def judgment_outcome(item: dict[str, Any], model_name: str) -> int:
    judgment = str(item.get("judge", "")).strip().removesuffix(".")
    if judgment == "Tie":
        return 0
    if judgment == "Caption 1 is better":
        winner = item["source1"]
    elif judgment == "Caption 2 is better":
        winner = item["source2"]
    else:
        raise ValueError(f"unrecognized or missing judgment: {item.get('judge')!r}")
    return 1 if winner == model_name else -1


def resolve_judge(provider: str, model: str | None) -> tuple[str, str, str | None]:
    if provider == "auto":
        if os.environ.get("AZURE_OPENAI_ENDPOINT") and os.environ.get("AZURE_OPENAI_API_KEY"):
            provider = "azure"
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        else:
            raise RuntimeError(
                "no judge credentials found: configure either Azure OpenAI or OpenAI"
            )

    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for the OpenAI judge")
        return provider, model or "gpt-4o-2024-08-06", None

    required = (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_DEPLOYMENT",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"missing Azure OpenAI settings: {', '.join(missing)}")
    deployment = os.environ["AZURE_OPENAI_DEPLOYMENT"]
    return provider, model or deployment, deployment


def azure_chat_url() -> str:
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
    if "/openai/deployments/" in endpoint:
        deployment = quote(os.environ["AZURE_OPENAI_DEPLOYMENT"], safe="")
        if f"/deployments/{deployment}/" not in endpoint:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT deployment does not match AZURE_OPENAI_DEPLOYMENT"
            )
        if "api-version=" not in endpoint:
            separator = "&" if "?" in endpoint else "?"
            endpoint += f"{separator}api-version={os.environ['AZURE_OPENAI_API_VERSION']}"
        return endpoint
    deployment = quote(os.environ["AZURE_OPENAI_DEPLOYMENT"], safe="")
    api_version = quote(os.environ["AZURE_OPENAI_API_VERSION"], safe="")
    return f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"


def make_call_llm(provider: str, judge_model: str):
    if provider == "azure":
        url = azure_chat_url()
        headers = {
            "Content-Type": "application/json",
            "api-key": os.environ["AZURE_OPENAI_API_KEY"],
        }
    else:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        }
    max_retries = int(os.environ.get("CAPARENA_API_MAX_RETRIES", "20"))
    if max_retries < 1:
        raise ValueError("CAPARENA_API_MAX_RETRIES must be positive")
    content_policy_handling = os.environ.get("CAPARENA_CONTENT_POLICY_HANDLING", "error")
    if content_policy_handling not in {"error", "neutral_tie"}:
        raise ValueError("CAPARENA_CONTENT_POLICY_HANDLING must be error or neutral_tie")

    def call_llm(_model_name: str, payload: dict[str, Any]) -> str:
        request_payload = dict(payload)
        if provider == "azure":
            request_payload.pop("model", None)
        else:
            request_payload["model"] = judge_model
        if judge_model.startswith("gpt-5"):
            if "max_tokens" in request_payload:
                request_payload["max_completion_tokens"] = request_payload.pop("max_tokens")
            request_payload.pop("temperature", None)
            request_payload.pop("top_p", None)

        for attempt in range(1, max_retries + 1):
            try:
                response = requests.post(url, headers=headers, json=request_payload, timeout=180)
            except requests.RequestException as error:
                if attempt == max_retries:
                    raise RuntimeError(
                        f"judge request failed after {max_retries} attempts"
                    ) from error
                delay = min(2 ** (attempt - 1), 30)
                print(
                    f"Judge transport error; retrying in {delay}s ({attempt}/{max_retries})",
                    flush=True,
                )
                time.sleep(delay)
                continue

            if response.ok:
                return response.json()["choices"][0]["message"]["content"]

            error_code = None
            try:
                error = response.json().get("error", {})
                error_code = error.get("code")
                detail = f"{error.get('code')}: {error.get('message')}"
            except (ValueError, AttributeError):
                detail = response.text[:500]
            if (
                response.status_code == 400
                and error_code == "content_policy_violation"
                and content_policy_handling == "neutral_tie"
            ):
                print(
                    "Azure content policy blocked this benchmark image; "
                    "applying the configured neutral tie",
                    flush=True,
                )
                return (
                    "Reason: Azure content safety blocked this benchmark image; "
                    "a deterministic neutral tie was applied identically across models.\n"
                    "Judgment: Tie"
                )
            if response.status_code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(f"judge request failed ({response.status_code}): {detail}")
            if attempt == max_retries:
                raise RuntimeError(
                    f"judge request failed after {max_retries} attempts "
                    f"({response.status_code}): {detail}"
                )

            delay = min(2 ** (attempt - 1), 30)
            try:
                delay = max(delay, float(response.headers.get("retry-after", 0)))
                delay = max(
                    delay,
                    float(response.headers.get("retry-after-ms", 0)) / 1000,
                )
            except ValueError:
                pass
            delay = min(delay, 60)
            print(
                f"Judge API returned {response.status_code}; retrying in {delay:g}s "
                f"({attempt}/{max_retries})",
                flush=True,
            )
            time.sleep(delay)

        raise AssertionError("unreachable")

    return call_llm


def score_pairs(
    pairs: list[dict[str, Any]],
    model_name: str,
    resamples: int,
    seed: int,
    judge_provider: str = "openai",
    judge_model: str = "gpt-4o-2024-08-06",
    judge_deployment: str | None = None,
) -> dict[str, Any]:
    by_baseline: dict[str, list[int]] = defaultdict(list)
    for item in pairs:
        by_baseline[item["ref_model"]].append(judgment_outcome(item, model_name))
    if set(by_baseline) != set(BASELINES) or any(
        len(by_baseline[name]) != 200 for name in BASELINES
    ):
        raise ValueError(
            f"expected 200 judged pairs per baseline, got {dict(map(lambda x: (x[0], len(x[1])), by_baseline.items()))}"
        )

    per_baseline = {}
    for baseline in BASELINES:
        values = np.asarray(by_baseline[baseline], dtype=np.int8)
        per_baseline[baseline] = {
            "count": int(values.size),
            "wins": int((values == 1).sum()),
            "losses": int((values == -1).sum()),
            "ties": int((values == 0).sum()),
            "official_score": float(values.sum() / 2),
        }
    official_score = sum(value["official_score"] for value in per_baseline.values()) / 3

    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(resamples, dtype=np.float64)
    for baseline in BASELINES:
        values = np.asarray(by_baseline[baseline], dtype=np.float64)
        indices = rng.integers(0, len(values), size=(resamples, len(values)))
        bootstrap += values[indices].sum(axis=1) / 2 / 3
    return {
        "model_name": model_name,
        "num_pairs": len(pairs),
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "judge_deployment": judge_deployment,
        "official_judge_protocol": judge_model == "gpt-4o-2024-08-06",
        "official_score_avg": official_score,
        "official_scores": per_baseline,
        "paired_image_bootstrap_ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "bootstrap_resamples": resamples,
        "pair_order_seed": seed,
    }


def main() -> None:
    args = parse_args()
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap-resamples must be positive")
    judge_provider, judge_model, judge_deployment = resolve_judge(
        args.judge_provider, args.judge_model
    )
    metadata_path = args.benchmark_root / "data/caparena_auto/caparena_auto_600.json"
    images_dir = args.benchmark_root / "caparena_auto_docci_600"
    benchmark = json.loads(metadata_path.read_text())
    captions = json.loads(args.captions.read_text())
    expected_pairs = build_pairs(benchmark, captions, args.model_name, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file():
        pairs = json.loads(args.output.read_text())
        if len(pairs) != len(expected_pairs):
            raise ValueError("existing judge output has the wrong number of pairs")
        for existing, expected in zip(pairs, expected_pairs, strict=True):
            for key, value in expected.items():
                if existing.get(key) != value:
                    raise ValueError(
                        f"existing judge output changed at {existing.get('img')}:{key}"
                    )
    else:
        pairs = expected_pairs
        write_json(args.output, pairs)

    sys.path.insert(0, str(args.benchmark_root))
    import vlm_as_a_judge

    vlm_as_a_judge.call_llm = make_call_llm(judge_provider, judge_model)
    vlm_as_a_judge.mllm_judge_pairs(
        caption_eval_cand_dir=str(args.output),
        imgs_dir=str(images_dir),
        with_ref=True,
        cal_agree=False,
        eval_model_name=args.model_name,
    )
    judged = json.loads(args.output.read_text())
    summary = score_pairs(
        judged,
        args.model_name,
        args.bootstrap_resamples,
        args.seed,
        judge_provider,
        judge_model,
        judge_deployment,
    )
    summary["content_policy_handling"] = os.environ.get("CAPARENA_CONTENT_POLICY_HANDLING", "error")
    summary["content_policy_imputed_ties"] = sum(
        "deterministic neutral tie" in str(item.get("judge_reason", "")) for item in judged
    )
    write_json(args.output.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
