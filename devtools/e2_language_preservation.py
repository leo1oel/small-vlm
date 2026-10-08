"""E2 pure-text evaluation for Stage-1 visual-distillation checkpoints.

The Stage-1 files contain a Qwen trunk but intentionally omit token embeddings
and the LM head.  This tool starts from the manifest-pinned base causal LM and
overlays only the checkpoint's *text-route* trunk tensors.  Visual siblings,
patch projection, and distillation heads are never loaded or called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import zipfile
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

VISUAL_MARKERS = (".proj_visual.", ".mlp_visual.", ".norm_visual.", ".lora_A.", ".lora_B.")
BASE_SOURCE = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DATASET_REVISIONS = {
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "Rowan/hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
}
PIQA_URL = "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip"
PIQA_SHA256 = "54d32a04f59a7e354396f321723c8d7ec35cc6b08506563d8d1ffcc15ce98ddd"


def text_route_keys(keys: list[str]) -> list[str]:
    """Return exactly the Stage-1 tensors that replace a causal-LM trunk."""
    return sorted(
        key
        for key in keys
        if (key.startswith("model.layers.") or key == "model.norm.weight")
        and not any(marker in key for marker in VISUAL_MARKERS)
    )


def checkpoint_manifest(checkpoint: Path) -> dict[str, Any]:
    manifest = json.loads((checkpoint / "vision_distill_config.json").read_text())
    if (
        manifest.get("source") != BASE_SOURCE
        or manifest.get("source_revision") != BASE_REVISION
        or manifest.get("num_source_layers") != 28
    ):
        raise ValueError("E2 requires the manifest-pinned full 28-layer Qwen3-0.6B source")
    return manifest


def inspect_checkpoint(checkpoint: Path) -> dict[str, Any]:
    weights = checkpoint / "model.safetensors"
    manifest = checkpoint_manifest(checkpoint)
    with safe_open(weights, framework="pt", device="cpu") as reader:
        all_keys = list(reader.keys())
        route = text_route_keys(all_keys)
        digest = hashlib.sha256()
        for key in route:
            tensor = reader.get_tensor(key).contiguous()
            digest.update(key.encode())
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return {
        "path": str(checkpoint.resolve()),
        "weights_bytes": weights.stat().st_size,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "manifest": manifest,
        "all_tensor_count": len(all_keys),
        "text_route_tensor_count": len(route),
        "text_route_sha256": digest.hexdigest(),
    }


def identity_against_base(checkpoint: Path) -> dict[str, Any]:
    """Compare every effective text-route tensor with the pinned base revision."""
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        BASE_SOURCE, revision=BASE_REVISION, local_files_only=True
    )
    base_state = base.state_dict()
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as reader:
        keys = text_route_keys(list(reader.keys()))
        mismatches = []
        max_abs_diff = 0.0
        for key in keys:
            delta = (reader.get_tensor(key).float() - base_state[key].float()).abs().max().item()
            max_abs_diff = max(max_abs_diff, delta)
            if delta != 0:
                mismatches.append({"key": key, "max_abs_diff": delta})
    return {
        "base_revision": BASE_REVISION,
        "compared_tensors": len(keys),
        "bitwise_identical": not mismatches,
        "mismatch_count": len(mismatches),
        "max_abs_diff": max_abs_diff,
        "mismatches": mismatches,
    }


def load_effective_lm(checkpoint: Path | None, device: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_SOURCE, revision=BASE_REVISION, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_SOURCE, revision=BASE_REVISION, dtype=dtype, local_files_only=True
    )
    loaded: list[str] = []
    if checkpoint is not None:
        checkpoint_manifest(checkpoint)
        with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as reader:
            loaded = text_route_keys(list(reader.keys()))
            expected = {
                key
                for key in model.state_dict()
                if key.startswith("model.layers.") or key == "model.norm.weight"
            }
            if set(loaded) != expected:
                raise RuntimeError(
                    f"non-exact trunk: missing={sorted(expected - set(loaded))}, extra={sorted(set(loaded) - expected)}"
                )
            result = model.load_state_dict(
                {key: reader.get_tensor(key) for key in loaded}, strict=False
            )
            if (
                result.unexpected_keys
                or set(result.missing_keys) != set(model.state_dict()) - expected
            ):
                raise RuntimeError("unexpected effective-trunk overlay result")
    return model.to(device).eval(), tokenizer, loaded


@torch.inference_mode()
def sequence_nll(model, ids: torch.Tensor) -> tuple[float, int]:
    logits = model(input_ids=ids[:, :-1]).logits.float()
    target = ids[:, 1:]
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target.flatten(), reduction="sum"
    )
    return float(loss), target.numel()


def load_public_data(
    max_ppl_tokens: int, task_limit: int
) -> tuple[list[int], dict[str, list[dict[str, Any]]], dict[str, str]]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        BASE_SOURCE, revision=BASE_REVISION, local_files_only=True
    )
    provenance: dict[str, str] = {}
    wiki = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
        revision=DATASET_REVISIONS["Salesforce/wikitext"],
    )
    text = "\n\n".join(row["text"] for row in wiki if row["text"].strip())
    ppl_ids = tok(text, add_special_tokens=False).input_ids[:max_ppl_tokens]
    provenance["ppl"] = (
        "Salesforce/wikitext:wikitext-2-raw-v1:test@"
        + DATASET_REVISIONS["Salesforce/wikitext"]
    )

    tasks: dict[str, list[dict[str, Any]]] = {}
    specs = {
        "hellaswag": ("Rowan/hellaswag", None, "validation"),
        "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test"),
    }
    for name, (dataset, config, split) in specs.items():
        revision = DATASET_REVISIONS[dataset]
        ds = load_dataset(dataset, config, split=split, revision=revision)
        rows: list[dict[str, Any]] = []
        for row in ds.select(range(min(task_limit, len(ds)))):
            if name == "hellaswag":
                rows.append(
                    {"context": row["ctx"], "choices": row["endings"], "label": int(row["label"])}
                )
            else:
                labels = row["choices"]["label"]
                answer = labels.index(row["answerKey"])
                rows.append(
                    {"context": row["question"], "choices": row["choices"]["text"], "label": answer}
                )
        tasks[name] = rows
        provenance[name] = (
            f"{dataset}:{config or 'default'}:{split}@{revision};first-{len(rows)}"
        )

    # datasets>=4 no longer executes the upstream ybisk/piqa dataset script.
    # Read the official pinned archive directly instead of silently substituting a mirror.
    archive = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    archive /= "e2_language_preservation/piqa/physicaliqa-train-dev.zip"
    if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != PIQA_SHA256:
        raise RuntimeError(
            f"missing or invalid pinned PIQA archive: {archive}; download {PIQA_URL} "
            f"and verify sha256={PIQA_SHA256}"
        )
    with zipfile.ZipFile(archive) as zf:
        examples = zf.read("physicaliqa-train-dev/dev.jsonl").decode().splitlines()
        labels = zf.read("physicaliqa-train-dev/dev-labels.lst").decode().splitlines()
    tasks["piqa"] = [
        {
            "context": row["goal"],
            "choices": [row["sol1"], row["sol2"]],
            "label": int(label),
        }
        for raw, label in zip(examples[:task_limit], labels[:task_limit], strict=True)
        for row in [json.loads(raw)]
    ]
    provenance["piqa"] = (
        f"{PIQA_URL}@sha256:{PIQA_SHA256};validation;first-{len(tasks['piqa'])}"
    )
    return ppl_ids, tasks, provenance


@torch.inference_mode()
def evaluate(
    model,
    tokenizer,
    ppl_ids: list[int],
    tasks: dict[str, list[dict[str, Any]]],
    device: str,
    window: int,
) -> dict[str, Any]:
    total_loss = 0.0
    total_tokens = 0
    # Non-overlapping, exact shared token stream. Each window scores tokens 2..N.
    for start in range(0, len(ppl_ids) - 1, window):
        chunk = ppl_ids[start : start + window]
        if len(chunk) > 1:
            loss, count = sequence_nll(model, torch.tensor([chunk], device=device))
            total_loss += loss
            total_tokens += count
    result: dict[str, Any] = {
        "wikitext2": {
            "nll": total_loss / total_tokens,
            "ppl": math.exp(total_loss / total_tokens),
            "scored_tokens": total_tokens,
        }
    }
    for name, rows in tasks.items():
        correct = 0
        for row in rows:
            scores = []
            for choice in row["choices"]:
                prefix = tokenizer(row["context"], add_special_tokens=False).input_ids
                full = tokenizer(row["context"] + " " + choice, add_special_tokens=False).input_ids
                ids = torch.tensor([full], device=device)
                logits = model(input_ids=ids[:, :-1]).logits.float().log_softmax(-1)
                begin = max(1, len(prefix))
                target = ids[0, begin:]
                positions = torch.arange(begin - 1, len(full) - 1, device=device)
                scores.append(float(logits[0, positions, target].mean()))
            correct += int(max(range(len(scores)), key=scores.__getitem__) == row["label"])
        result[name] = {
            "accuracy": correct / len(rows),
            "correct": correct,
            "samples": len(rows),
            "scoring": "mean_choice_token_loglikelihood",
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-ppl-tokens", type=int, default=32768)
    parser.add_argument("--task-limit", type=int, default=200)
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--verify-base-identity", action="store_true")
    args = parser.parse_args()
    record: dict[str, Any] = {
        "tag": args.tag,
        "checkpoint": None if args.checkpoint is None else inspect_checkpoint(args.checkpoint),
    }
    if args.verify_base_identity:
        if args.checkpoint is None:
            parser.error("--verify-base-identity requires --checkpoint")
        record["base_identity"] = identity_against_base(args.checkpoint)
    if not args.inspect_only:
        ppl_ids, tasks, provenance = load_public_data(args.max_ppl_tokens, args.task_limit)
        model, tokenizer, loaded = load_effective_lm(args.checkpoint, args.device, torch.bfloat16)
        record.update(
            {
                "route": "base embeddings + exact Stage-1 text-route trunk + tied base LM head",
                "overlaid_tensors": len(loaded),
                "datasets": provenance,
                "results": evaluate(model, tokenizer, ppl_ids, tasks, args.device, args.window),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
