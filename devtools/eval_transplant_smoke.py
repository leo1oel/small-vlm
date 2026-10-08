"""Evaluate whether the transplanted visual pathway changes VLM predictions.

The primary metric is balanced 10-way ImageNet classification from the first
answer-token logits. All class names have distinct first Qwen tokens. The exact
same prompts are evaluated with correct, deterministically shuffled, and blank
images; this makes language-prior-only success visible instead of reporting a
single potentially misleading accuracy number.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from vlm.data.dataset import tokenizer_multimodal_token
from vlm.inference.eval import (
    _data_args_from_config,
    build_prompt,
    generate_response,
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/gpfs/scrubbed/jiawei/vision-transplant-smoke/data/val.jsonl"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/gpfs/scrubbed/jiawei/vision-transplant-smoke/data/manifest.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--wandb-project", default="huggingface")
    parser.add_argument("--wandb-group", default="vision-distill-transplant-functionality")
    parser.add_argument("--wandb-name")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def shuffled_donors(rows: list[dict[str, Any]], labels: list[str]) -> list[dict[str, Any]]:
    """Map every row to a same-occurrence image from the next class."""
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    donors: list[dict[str, Any]] = []
    offsets = dict.fromkeys(labels, 0)
    next_label = {label: labels[(index + 1) % len(labels)] for index, label in enumerate(labels)}
    for row in rows:
        donor_label = next_label[row["label"]]
        candidates = by_label[donor_label]
        index = offsets[donor_label] % len(candidates)
        donors.append(candidates[index])
        offsets[donor_label] += 1
    assert all(row["label"] != donor["label"] for row, donor in zip(rows, donors, strict=True))
    return donors


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    image_root = Path(manifest["image_root"])
    labels = list(manifest["classes"].values())
    rows = load_jsonl(args.data)
    donors = shuffled_donors(rows, labels)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
        donors = donors[: args.max_samples]

    model, processor, _ = load_model(
        str(args.checkpoint), bf16=True, attn_implementation="sdpa_xmodal"
    )
    data_args = _data_args_from_config(model.config)
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    question = rows[0]["conversations"][0]["value"]
    prompt = build_prompt(conv_mode, f"{data_args.image_token}\n{question}", data_args)
    prompt_ids = tokenizer_multimodal_token(
        prompt, processor.tokenizer, data_args, return_tensors="pt"
    )
    assert int((prompt_ids == data_args.image_token_index).sum()) == 1

    candidate_ids = [
        processor.tokenizer.encode(label, add_special_tokens=False)[0] for label in labels
    ]
    if len(set(candidate_ids)) != len(labels):
        raise ValueError("class names must have distinct first tokens for closed-set evaluation")
    label_to_index = {label: index for index, label in enumerate(labels)}
    blank = Image.new("RGB", (224, 224), color=(127, 127, 127))

    wandb_run = None
    if args.wandb_project:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=args.wandb_name or f"eval-{args.checkpoint.name}",
            job_type="eval",
            config={
                "checkpoint": str(args.checkpoint),
                "num_samples": len(rows),
                "labels": labels,
                "controls": ["correct", "shuffled", "blank"],
            },
        )

    condition_rows = {
        "correct": rows,
        "shuffled": donors,
        "blank": [None] * len(rows),
    }
    predictions: dict[str, list[int]] = {}
    gold_logprobs: dict[str, list[float]] = {}
    top_token_ids: dict[str, list[int]] = {}
    global_step = 0
    for condition, media_rows in condition_rows.items():
        condition_predictions: list[int] = []
        condition_logprobs: list[float] = []
        condition_top_tokens: list[int] = []
        for start in range(0, len(rows), args.batch_size):
            stop = min(start + args.batch_size, len(rows))
            batch_rows = rows[start:stop]
            batch_media = media_rows[start:stop]
            if condition == "blank":
                pil_images = [blank] * len(batch_rows)
            else:
                pil_images = [
                    Image.open(image_root / media_row["image"]).convert("RGB")
                    for media_row in batch_media
                ]
            media_inputs = prepare_media_inputs(
                model, processor, pil_images, [], data_args, image_aspect_ratio="square"
            )
            input_ids = prompt_ids.unsqueeze(0).repeat(len(batch_rows), 1).to(model.device)
            with torch.inference_mode():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    use_cache=False,
                    **media_inputs,
                )
                next_logits = outputs.logits[:, -1]
                candidate_logits = next_logits[:, candidate_ids]
                batch_predictions = candidate_logits.argmax(dim=-1)
                gold_indices = torch.tensor(
                    [label_to_index[row["label"]] for row in batch_rows],
                    device=model.device,
                )
                batch_logprobs = next_logits.float().log_softmax(dim=-1)[
                    torch.arange(len(batch_rows), device=model.device),
                    torch.tensor(candidate_ids, device=model.device)[gold_indices],
                ]
            condition_predictions.extend(batch_predictions.cpu().tolist())
            condition_logprobs.extend(batch_logprobs.cpu().tolist())
            condition_top_tokens.extend(next_logits.argmax(dim=-1).cpu().tolist())
            seen = len(condition_predictions)
            running_correct = sum(
                pred == label_to_index[row["label"]]
                for pred, row in zip(condition_predictions, rows[:seen], strict=True)
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        f"eval/{condition}/running_accuracy": running_correct / seen,
                        f"eval/{condition}/examples_seen": seen,
                    },
                    step=global_step,
                )
            global_step += 1
            del outputs, next_logits, candidate_logits
        predictions[condition] = condition_predictions
        gold_logprobs[condition] = condition_logprobs
        top_token_ids[condition] = condition_top_tokens

    gold = [label_to_index[row["label"]] for row in rows]
    metrics: dict[str, float] = {}
    for condition in condition_rows:
        metrics[f"accuracy/{condition}"] = sum(
            pred == target
            for pred, target in zip(predictions[condition], gold, strict=True)
        ) / len(rows)
        metrics[f"gold_logprob/{condition}"] = sum(gold_logprobs[condition]) / len(rows)
    for control in ("shuffled", "blank"):
        metrics[f"accuracy_advantage/correct_minus_{control}"] = (
            metrics["accuracy/correct"] - metrics[f"accuracy/{control}"]
        )
        metrics[f"gold_logprob_advantage/correct_minus_{control}"] = sum(
            correct - controlled
            for correct, controlled in zip(
                gold_logprobs["correct"], gold_logprobs[control], strict=True
            )
        ) / len(rows)
        metrics[f"prediction_change/correct_vs_{control}"] = sum(
            correct != controlled
            for correct, controlled in zip(
                predictions["correct"], predictions[control], strict=True
            )
        ) / len(rows)

    qualitative = []
    for index in range(min(2, len(rows))):
        for condition, media_rows in condition_rows.items():
            media = blank if condition == "blank" else image_root / media_rows[index]["image"]
            response = generate_response(
                model,
                processor,
                query=question,
                images=media,
                conv_mode=conv_mode,
                max_new_tokens=8,
                temperature=0.0,
            )
            qualitative.append(
                {
                    "id": rows[index]["id"],
                    "condition": condition,
                    "gold": rows[index]["label"],
                    "closed_set_prediction": labels[predictions[condition][index]],
                    "generated": response,
                }
            )

    per_example = []
    for index, row in enumerate(rows):
        per_example.append(
            {
                "id": row["id"],
                "gold": row["label"],
                **{
                    f"prediction_{condition}": labels[predictions[condition][index]]
                    for condition in condition_rows
                },
                **{
                    f"gold_logprob_{condition}": gold_logprobs[condition][index]
                    for condition in condition_rows
                },
                **{
                    f"top_token_{condition}": processor.tokenizer.convert_ids_to_tokens(
                        top_token_ids[condition][index]
                    )
                    for condition in condition_rows
                },
            }
        )

    result = {
        "checkpoint": str(args.checkpoint),
        "num_samples": len(rows),
        "labels": labels,
        "metrics": metrics,
        "qualitative": qualitative,
        "examples": per_example,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    result_path = args.output_dir / "results.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"metrics": metrics, "qualitative": qualitative}, indent=2))

    if wandb_run is not None:
        import wandb

        wandb_run.log({f"eval/final/{key}": value for key, value in metrics.items()})
        wandb_run.log(
            {
                "eval/qualitative": wandb.Table(
                    columns=list(qualitative[0]),
                    data=[[row[key] for key in qualitative[0]] for row in qualitative],
                )
            }
        )
        for key, value in metrics.items():
            wandb_run.summary[f"eval/{key}"] = value
        wandb_run.summary["eval/results_path"] = str(result_path)
        wandb_run.finish()


if __name__ == "__main__":
    main()
