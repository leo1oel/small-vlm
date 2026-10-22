"""ImageNet-100 nearest-centroid probe of the mixed image states text layers read (SMA-56).

In a read-depth checkpoint, text layer l reads image keys and values from the
softmax-weighted mix of the RMS-normalized image-stream depths
(`ReadDepthMixer.mixed`), not from the image rows entering layer l. This probes
those mixed K and V source states with the same protocol as the milestone
centroid probe (`devtools/geometry_eval.py` `centroid`): each image's mean row,
centroids from 50 training images per class, accuracy on the 50 validation
images per class of ImageNet-100. The image rows themselves are the image stream
in these checkpoints, so the ordinary probe's L01-L28 already cover the depths.

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/<id>/mixed_state_probe.py \
      --checkpoint <ckpt> --output <eval dir>/mixed_state_probe.json [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imagenet", type=Path, default=Path(os.environ.get("VLM_IMAGENET", ".")))
    parser.add_argument("--train-per-class", type=int, default=50)
    parser.add_argument("--val-per-class", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
    from geometry_eval import write_json
    from likelihood_suite import (
        CaptionScorer,
        imagenet100_classes,
        imagenet100_train,
        imagenet100_val,
        open_rgb,
    )

    from vlm.inference.eval import prepare_media_inputs

    start = time.time()
    scorer = CaptionScorer(args.checkpoint)
    model, processor = scorer.model, scorer.processor
    mixer = getattr(model.model, "read_depth_mixer", None)
    if mixer is None:
        raise SystemExit(f"{args.checkpoint} has no read-depth mixer")
    classes = imagenet100_classes(args.imagenet)
    train = imagenet100_train(args.imagenet, classes, args.train_per_class)
    val = imagenet100_val(args.imagenet, classes, args.val_per_class)
    if args.limit:
        keep = max(1, args.limit // 100)
        train = [s for i, s in enumerate(train) if i % args.train_per_class < keep]
        val = [s for i, s in enumerate(val) if i % args.val_per_class < keep]
    image_token = scorer.data_args.image_token_index

    def features(samples: list[dict]) -> dict[str, np.ndarray]:
        pooled: dict[str, list[np.ndarray]] = {}
        for begin in range(0, len(samples), args.batch_size):
            chunk = samples[begin : begin + args.batch_size]
            images = [open_rgb(args.imagenet / s["image"]) for s in chunk]
            media = prepare_media_inputs(model, processor, images, [], scorer.data_args)
            ids = torch.full((len(chunk), 1), image_token, device=model.device)
            mixer.capture = []
            try:
                with torch.inference_mode():
                    batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
                    run_prepared_backbone(model, batch)
                captured = mixer.capture
            finally:
                mixer.capture = None
            counts = batch.image_mask.sum(1).tolist()
            if sorted(index for index, _, _ in captured) != list(range(mixer.num_layers)):
                raise RuntimeError("expected one mixed K/V capture per text layer")
            for index, key, value in captured:
                for kind, state in (("K", key), ("V", value)):
                    parts = torch.split(state.float(), counts)
                    mean = torch.stack([part.mean(0) for part in parts])
                    pooled.setdefault(f"{kind}{index + 1:02d}", []).append(mean.cpu().numpy())
            done = begin + len(chunk)
            if done % (args.batch_size * 20) == 0 or done == len(samples):
                print(f"[mixed] {done}/{len(samples)} ({time.time() - start:.0f}s)", flush=True)
        return {name: np.concatenate(parts) for name, parts in pooled.items()}

    train_features, val_features = features(train), features(val)
    train_labels = np.asarray([s["label"] for s in train])
    val_labels = np.asarray([s["label"] for s in val])
    accuracy = {}
    for name, xs in train_features.items():
        center = xs.mean(0, keepdims=True)
        tr, va = (a - center for a in (xs, val_features[name]))
        tr = tr / np.linalg.norm(tr, axis=1, keepdims=True).clip(1e-12)
        va = va / np.linalg.norm(va, axis=1, keepdims=True).clip(1e-12)
        centroids = np.stack([tr[train_labels == c].mean(0) for c in range(len(classes))])
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True).clip(1e-12)
        accuracy[name] = float(((va @ centroids.T).argmax(1) == val_labels).mean())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "task": "imagenet100_nearest_centroid_mixed_read_states",
            "checkpoint": str(args.checkpoint.resolve()),
            "accuracy": dict(sorted(accuracy.items())),
            "read_depth": mixer.table(),
            "n_val": len(val),
            "limit": args.limit,
            "seconds": round(time.time() - start, 1),
        },
    )
    print(json.dumps({k: round(v, 3) for k, v in sorted(accuracy.items())}), flush=True)


if __name__ == "__main__":
    main()
