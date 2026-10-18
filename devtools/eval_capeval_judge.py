"""Run CAPEval scoring with an Azure OpenAI text judge.

Each judged image is appended to evaluate.jsonl as it finishes, so a rerun judges only
the missing images: it checks every kept record against the prepared captions (a changed
caption refuses to mix), drops a last line a killed job left unfinished, and leaves a
finished pass's outputs untouched. Failures go to the log in full and to
judge_errors.json as public receipts: image, category, HTTP status and error class, never
the API's text, the caption or a key (devtools/api_errors.py).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from api_errors import RETRYABLE_STATUSES, ApiError, public_error, summarize, write_receipt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--judge-model", default=os.environ.get("CAPARENA_JUDGE_MODEL"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument("--output-retries", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def azure_chat_url() -> str:
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
    deployment = quote(os.environ["AZURE_OPENAI_DEPLOYMENT"], safe="")
    if "/openai/deployments/" in endpoint:
        if f"/deployments/{deployment}/" not in endpoint:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT deployment does not match AZURE_OPENAI_DEPLOYMENT"
            )
        if "api-version=" not in endpoint:
            separator = "&" if "?" in endpoint else "?"
            endpoint += f"{separator}api-version={os.environ['AZURE_OPENAI_API_VERSION']}"
        return endpoint
    api_version = quote(os.environ["AZURE_OPENAI_API_VERSION"], safe="")
    return f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"


def request_judgment(
    url: str,
    headers: dict[str, str],
    system_prompt: str,
    user_prompt: str,
    max_completion_tokens: int,
) -> tuple[str, str]:
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_completion_tokens": max_completion_tokens,
        "response_format": {"type": "json_object"},
    }
    max_retries = int(os.environ.get("CAPEVAL_API_MAX_RETRIES", "20"))
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=240)
        except requests.RequestException as error:
            if attempt == max_retries:
                raise ApiError(
                    "judge transport retries exhausted", "transport_retries_exhausted"
                ) from error
            delay = min(2 ** (attempt - 1), 30)
            time.sleep(delay)
            continue
        if response.ok:
            body = response.json()
            return body["choices"][0]["message"]["content"], str(body.get("model") or "")

        try:
            error = response.json().get("error", {})
            detail = f"{error.get('code')}: {error.get('message')}"
        except (ValueError, AttributeError):
            detail = response.text[:500]
        # 408 is Azure's per-request timeout: transient like 429 and 5xx, so retry it too.
        if response.status_code not in RETRYABLE_STATUSES:
            raise ApiError(
                f"judge request failed ({response.status_code}): {detail}",
                "http_nonretryable",
                response.status_code,
            )
        if attempt == max_retries:
            raise ApiError(
                f"judge request retries exhausted ({response.status_code}): {detail}",
                "http_retries_exhausted",
                response.status_code,
            )
        delay = min(2 ** (attempt - 1), 30)
        try:
            delay = max(delay, float(response.headers.get("retry-after", 0)))
            delay = max(delay, float(response.headers.get("retry-after-ms", 0)) / 1000)
        except ValueError:
            pass
        time.sleep(min(delay, 60))
    raise AssertionError("unreachable")


def validate_exact_response(raw: str, n_items: int) -> None:
    match = re.search(r"\{[\s\S]*\}", raw)
    if match is None:
        raise ValueError("response contains no JSON object")
    data = json.loads(match.group(0))
    verdicts = data.get("gt_verdicts") if isinstance(data, dict) else None
    if not isinstance(verdicts, list) or len(verdicts) != n_items:
        raise ValueError(f"expected {n_items} gt_verdicts")
    indices = []
    for verdict in verdicts:
        if not isinstance(verdict, dict):
            raise ValueError("gt_verdicts entry is not an object")
        indices.append(int(verdict.get("item_index")))
        if verdict.get("verdict") not in {"yes", "no", "not_mentioned"}:
            raise ValueError("invalid verdict")
        if not str(verdict.get("reasoning") or "").strip():
            raise ValueError("empty reasoning")
    if sorted(indices) != list(range(n_items)) or len(indices) != len(set(indices)):
        raise ValueError("item_index values are not exact and unique")


def drop_torn_tail(path: Path) -> int:
    """Cut an unfinished last line (a job killed mid-write) off evaluate.jsonl.

    Every record is written with its newline in one flushed write, so a last line without
    one never finished; its image is judged again. Returns the bytes dropped.
    """
    if not path.is_file():
        return 0
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1
    if keep == len(data):
        return 0
    with path.open("r+b") as handle:
        handle.truncate(keep)
    return len(data) - keep


def pass_complete(output_dir: Path, done: int, expected: int) -> bool:
    """Whether an earlier run already judged every image and wrote the metrics."""
    return done == expected and all(
        (output_dir / name).is_file() for name in ("judge_metadata.json", "verdicts.jsonl")
    )


def main() -> None:
    args = parse_args()
    if (
        args.workers < 1
        or args.max_completion_tokens < 1
        or args.output_retries < 1
        or args.limit < 0
    ):
        raise ValueError(
            "workers, max-completion-tokens, and output-retries must be positive; "
            "limit must be non-negative"
        )
    required = (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_DEPLOYMENT",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"missing Azure OpenAI settings: {', '.join(missing)}")
    judge_model = args.judge_model or os.environ["AZURE_OPENAI_DEPLOYMENT"]

    benchmark_root = args.benchmark_root.resolve()
    sys.path.insert(0, str(benchmark_root))
    from capeval.metrics.aggregate import cmd_metrics
    from capeval.metrics.report import cmd_report
    from capeval.score.evaluate import (
        build_single_pass_user_prompt,
        normalize_verdict_list,
        parse_single_pass_json,
    )
    from capeval.score.io import SINGLE_PASS_SYSTEM, iter_jsonl
    from capeval.score.prepare import cmd_prepare

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepare_args = argparse.Namespace(
        output_dir=str(args.output_dir),
        image_root=str(benchmark_root / "data/image"),
        gt_jsonl=str(benchmark_root / "data/gt_caption.jsonl"),
        checklist_jsonl=str(benchmark_root / "data/checklist.jsonl"),
        caption_paths=[str(args.captions.resolve())],
        model_name=args.model_name,
    )
    cmd_prepare(prepare_args)
    prepared_path = args.output_dir / "prepared.jsonl"
    units = list(iter_jsonl(str(prepared_path)))
    if args.limit:
        # A smoke judges the first n captions of a full or a smoke captions file.
        units = units[: args.limit]
    expected_images = args.limit or 300
    if len(units) != expected_images:
        raise ValueError(f"expected {expected_images} prepared CAPEval images, found {len(units)}")
    expected_items = sum(len(unit["checklist_items"]) for unit in units)
    if not args.limit and expected_items != 14_965:
        raise ValueError(f"expected 14965 checklist items, found {expected_items}")

    evaluate_path = args.output_dir / "evaluate.jsonl"
    if torn := drop_torn_tail(evaluate_path):
        print(f"[evaluate] dropped an unfinished last record ({torn} bytes)", flush=True)
    expected_by_id = {unit["image_id"]: unit for unit in units}
    done: set[str] = set()
    if evaluate_path.is_file():
        for row in iter_jsonl(str(evaluate_path)):
            image_id = row.get("image_id")
            if row.get("status") != "ok" or image_id not in expected_by_id:
                raise ValueError("existing evaluate.jsonl contains an invalid record")
            if image_id in done:
                raise ValueError(f"existing evaluate.jsonl duplicates {image_id}")
            expected = expected_by_id[image_id]
            if row.get("model_id") != args.model_name or row.get("caption") != expected["caption"]:
                raise ValueError(f"existing evaluation changed for {image_id}")
            if int(row.get("total1", 0)) != len(expected["checklist_items"]):
                raise ValueError(f"existing checklist size changed for {image_id}")
            done.add(image_id)
    todo = [unit for unit in units if unit["image_id"] not in done]
    print(
        f"[evaluate] model={args.model_name} total={len(units)} done={len(done)} "
        f"todo={len(todo)} items={expected_items}",
        flush=True,
    )
    if not todo and pass_complete(args.output_dir, len(done), expected_images):
        print("[evaluate] pass already complete; outputs left untouched", flush=True)
        return

    url = azure_chat_url()
    headers = {
        "Content-Type": "application/json",
        "api-key": os.environ["AZURE_OPENAI_API_KEY"],
    }
    response_models: set[str] = set()
    response_models_lock = threading.Lock()

    def evaluate_unit(unit: dict[str, Any]) -> dict[str, Any]:
        n_items = len(unit["checklist_items"])
        prompt = build_single_pass_user_prompt(unit["caption"], unit["checklist_items"])
        last_error: Exception | None = None
        for _ in range(args.output_retries):
            raw, response_model = request_judgment(
                url, headers, SINGLE_PASS_SYSTEM, prompt, args.max_completion_tokens
            )
            if response_model:
                with response_models_lock:
                    response_models.add(response_model)
            try:
                validate_exact_response(raw, n_items)
                parsed, parse_error = parse_single_pass_json(raw, n_items)
                if parsed is None:
                    raise ValueError(str(parse_error))
                yes, no, not_mentioned = normalize_verdict_list(parsed["verdicts"])
                reasons = parsed["reasonings"]
                return {
                    "model_id": unit["model_id"],
                    "image_id": unit["image_id"],
                    "image_path": unit["image_path"],
                    "absolute_image_path": unit["absolute_image_path"],
                    "domain": unit["domain"],
                    "caption": unit["caption"],
                    "checklist_items": unit["checklist_items"],
                    "raw_response": raw,
                    "status": "ok",
                    "yes1": yes,
                    "no1": no,
                    "not_mentioned1": not_mentioned,
                    "total1": n_items,
                    "gt_verdicts": [
                        {
                            "item_index": index,
                            "verdict": parsed["verdicts"][index],
                            "reasoning": reasons[index],
                        }
                        for index in range(n_items)
                    ],
                }
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                last_error = error
        raise ApiError(
            f"judge returned invalid output {args.output_retries} times for {unit['image_id']}",
            "invalid_output_retries_exhausted",
        ) from last_error

    failures = []
    if todo:
        with evaluate_path.open("a", encoding="utf-8") as sink:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {executor.submit(evaluate_unit, unit): unit for unit in todo}
                for completed, future in enumerate(as_completed(futures), start=1):
                    unit = futures[future]
                    try:
                        record = future.result()
                    except Exception as error:  # Keep successful work resumable.
                        failures.append({"image_id": unit["image_id"], **public_error(error)})
                        print(
                            f"[{completed}/{len(todo)}] ERROR {unit['image_id']}: {error}",
                            flush=True,
                        )
                        continue
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                    sink.flush()
                    print(f"[{completed}/{len(todo)}] {unit['image_id']} ok", flush=True)
    if todo:
        failures.sort(key=lambda event: event["image_id"])
        write_receipt(
            args.output_dir / "judge_errors.json",
            {
                "model_name": args.model_name,
                "images": len(units),
                "kept_before_run": len(done),
                "attempted": len(todo),
                "failed": len(failures),
                "counts": summarize(failures),
                "failures": failures,
            },
        )
    if failures:
        raise RuntimeError(
            f"{len(failures)} image(s) failed ({summarize(failures)}); rerun to judge only "
            f"the missing ones; receipts in {args.output_dir / 'judge_errors.json'}"
        )

    rows = list(iter_jsonl(str(evaluate_path)))
    if len(rows) != expected_images or sum(int(row["total1"]) for row in rows) != expected_items:
        raise RuntimeError("final CAPEval output is incomplete")

    eval_model_label = f"Azure OpenAI {judge_model} (CAPEval-style)"
    metric_args = argparse.Namespace(
        output_dir=str(args.output_dir),
        eval_model=eval_model_label,
    )
    cmd_metrics(metric_args)
    cmd_report(metric_args)
    metadata = {
        "benchmark": "CAPEval-style",
        "official_capeval_commit": "4097b9c8f246609b426f14791caf9f74e7e44657",
        "protocol_change": "Official Qwen2.5-72B-Instruct text judge replaced by Azure OpenAI GPT",
        "official_prompt_parser_and_aggregation_reused": True,
        "judge_provider": "azure",
        "requested_judge_model": judge_model,
        "response_models": sorted(response_models),
        "judge_deployment": os.environ["AZURE_OPENAI_DEPLOYMENT"],
        "num_images": len(rows),
        "num_checklist_items": expected_items,
        "workers": args.workers,
        "max_completion_tokens": args.max_completion_tokens,
        "captions": str(args.captions.resolve()),
    }
    write_json(args.output_dir / "judge_metadata.json", metadata)
    write_verdicts(args.output_dir / "verdicts.jsonl", rows)


VERDICT_CODES = {"yes": "y", "no": "n", "not_mentioned": "m"}


def write_verdicts(path: Path, rows: list[dict[str, Any]]) -> None:
    """Every verdict without the judge's reasoning, one line per image (about 40 KB for
    CAPEval): what the statistics and a later re-check need, small enough to commit
    for every pass of every arm, while evaluate.jsonl (about 8 MB) stays on the cluster."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as sink:
        for row in sorted(rows, key=lambda r: r["image_id"]):
            by_index = {v["item_index"]: v["verdict"] for v in row["gt_verdicts"]}
            sink.write(
                json.dumps(
                    {
                        "image_id": row["image_id"],
                        "domain": row["domain"],
                        "status": row["status"],
                        "yes1": row["yes1"],
                        "no1": row["no1"],
                        "not_mentioned1": row["not_mentioned1"],
                        "total1": row["total1"],
                        "verdicts": "".join(
                            VERDICT_CODES[by_index[i]] for i in range(int(row["total1"]))
                        ),
                    }
                )
                + "\n"
            )
    temporary.replace(path)


if __name__ == "__main__":
    main()
