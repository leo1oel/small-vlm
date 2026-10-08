"""Aggregate checkpoint probe JSON files into one W&B curve per training arm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = {
    "imagenet-20ep": "pretrained",
    "imagenet-random-20ep": "random-all",
    "imagenet-random-ffn-20ep": "random-ffn",
    "imagenet-random-mse-20ep": "random-mse",
}


def rows(root: Path, suite: str, arm: str):
    if suite == "imagenet-native":
        paths = root.glob(f"imagenet-attentive-{arm}/step-*/native_hidden_results.json")
        for path in paths:
            payload = json.loads(path.read_text())
            step = int(path.parent.name.removeprefix("step-"))
            metrics = payload["representations"]["native_hidden"]
            yield step, {
                "imagenet_native/top1": metrics["top1"],
                "imagenet_native/top5": metrics["top5"],
            }
    else:
        paths = root.glob(f"ade20k-native/{arm}/step-*/results.json")
        for path in paths:
            payload = json.loads(path.read_text())
            step = int(path.parent.name.removeprefix("step-"))
            metrics = payload["metrics"]
            yield step, {
                "ade20k/miou": metrics["miou"],
                "ade20k/pixel_accuracy": metrics["pixel_accuracy"],
                "ade20k/classes_present": metrics["classes_present"],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("imagenet-native", "ade20k-native"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project", default="small-vlm")
    parser.add_argument("--entity", default="leonardo666-tsinghua-university")
    args = parser.parse_args()

    import wandb

    api = wandb.Api()
    metric_prefix = "imagenet_native" if args.suite == "imagenet-native" else "ade20k"
    group = (
        "vd-imagenet-attentive-native"
        if args.suite == "imagenet-native"
        else "vd-ade20k-linear-native"
    )
    for arm, short_name in ARMS.items():
        values = sorted(rows(args.root, args.suite, arm))
        if not values:
            print(f"No {args.suite} results for {arm}; skipping")
            continue
        run_id = f"{'in-native' if args.suite == 'imagenet-native' else 'ade-native'}-{short_name}"
        try:
            remote = api.run(f"{args.entity}/{args.project}/{run_id}")
            existing = {
                int(row["distillation/checkpoint_step"])
                for row in remote.scan_history(keys=["distillation/checkpoint_step"])
                if row.get("distillation/checkpoint_step") is not None
            }
        except wandb.errors.CommError:
            existing = set()
        run = wandb.init(
            entity=args.entity,
            project=args.project,
            id=run_id,
            resume="allow",
            group=group,
            name=f"{short_name}/native-hidden",
            job_type=short_name,
            tags=["vision-distill", args.suite, "native-hidden", short_name],
            config={"suite": args.suite, "arm": arm, "representation": "native_hidden"},
        )
        wandb.define_metric("distillation/checkpoint_step")
        wandb.define_metric(f"{metric_prefix}/*", step_metric="distillation/checkpoint_step")
        for step, metrics in values:
            if step not in existing:
                wandb.log({"distillation/checkpoint_step": step, **metrics})
        run.finish()


if __name__ == "__main__":
    main()
