"""How word-like the image rows are at each layer, with ImageNet-100 class names as the words.

A descriptive measure, no training: per layer l, how well the mean image row of one image
predicts the language model's representation of its class name, on the same footing for
single-pass, two-pass and tower models.

  collect  one checkpoint: per ImageNet-100 image, the mean image row of every backbone call
           at every depth, and per class the word targets (a .npz)
  analyze  every collected run: per stream and layer, held-out retrieval of the class name
           through a ridge map, CIs over images, and the layers where each stream reaches
           90% of its own peak and of the tower model's tower-output level (JSON + Markdown)

Images and split are C1's map fit (devtools/two_pass_split_fit.py): the first 30 training
images of each class, 24 to fit (2,400) and 6 to choose the ridge penalty (600), plus the
first 10 validation images per class (1,000) as the held-out set no choice touched, each
read with the reference "A photo" by the committed backbone route (run_prepared_backbone).

Image rows.  Per backbone call, the mean over the image's rows except sequence position 0
(the attention sink of the tower and two-pass readers, left out everywhere) of the call's
input rows (l = 0) and of each layer's output (l = 1..D). A single-pass model has one call
("single"); a two-pass model on its two-pass path has "pass1" (the native single pass, the
encoder) and "pass2" (the reading pass, whose l = 0 rows are the committed splice of pass 1's
final rows). For a separate-tower model, l = 0 of "single" is the tower's connector output.

Word targets, per class (the name is the first WordNet name, as the zero-shot task uses):
  emb   the mean over the class name's tokens of the input embedding, the name tokenized as
        it ends "A photo of a <name>" (tokens after those of "A photo of a")
  text  the mean over the same token positions of the text residual at layer l, from a
        text-only forward of "A photo of a <name>" on the path the model reads text with
        (the plain causal path; for a two-pass model the reading pass, its teacher norms
        included); l = 0 is the input embedding, so text equals emb there

Readouts per stream, layer and target (analyze), on the 1,000 validation images:
  seen    an affine ridge from the z-scored mean image row (fit-set moments) to the target
          of the image's class, fitted on the 2,400 fit images, penalty chosen on the 600
          selection images by their mean centred cosine; top-1 retrieval among the 100
          class targets and the centred cosine to the true one, both after subtracting the
          mean of the 100 targets. Because the target is constant within a class, this map
          is a linear class probe whose output is read in the word geometry
  unseen  the same map fitted on 80 classes and read on the other 20 (5 folds, classes by
          label mod 5), retrieval among the 20 held-out names: only a map that carries the
          image rows into word geometry, not one that memorises 100 class codes, transfers
  nomap   no map: the centred mean image row (val-image mean subtracted) against the
          centred targets, by cosine, among all 100 (meaningful for text, same space)

Chance is 0.01 for seen and nomap, 0.05 for unseen. Intervals are 95% percentile intervals
over 2,000 bootstrap draws of validation images (seed 20261111), the same draws for every
stream, layer and threshold layer.

  PYTHONPATH=$PWD/src:$PWD/devtools python devtools/image_word_level.py collect \\
      <checkpoint> <out.npz> [--self-distill-path two_pass] [--limit N]
  PYTHONPATH=$PWD/src:$PWD/devtools python devtools/image_word_level.py analyze \\
      <out dir> --run n-dist=<npz> --run p=<npz> ... --tower x-dist
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

PARTS = ("fit", "select", "val")
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4)  # times the fit-row count
FOLDS = 5
THRESHOLD = 0.9
REFERENCE = "A photo"
PREFIX = "A photo of a"


# ---------------------------------------------------------------------------
# Readouts (pure numpy)
# ---------------------------------------------------------------------------


def zscore_moments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(0)
    std = x.std(0)
    return mean, np.where(std > 1e-8 * max(float(std.max()), 1e-30), std, 1.0)


def ridge_maps(x: np.ndarray, y: np.ndarray, alphas: tuple[float, ...]) -> list[np.ndarray]:
    """Affine ridge maps [x, 1] -> y for every penalty alpha * n (intercept unpenalized),
    ``x`` already standardized. One eigendecomposition serves every alpha."""
    n = x.shape[0]
    x_mean, y_mean = x.mean(0), y.mean(0)
    xc, yc = x - x_mean, y - y_mean
    values, vectors = np.linalg.eigh(xc.T @ xc)
    projected = vectors.T @ (xc.T @ yc)
    maps = []
    for alpha in alphas:
        weight = vectors @ (projected / (values + alpha * n)[:, None])
        maps.append(np.vstack([weight, (y_mean - x_mean @ weight)[None]]))
    return maps


def apply_map(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return x @ weight[:-1] + weight[-1]


def centred_scores(pred: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Cosine of every prediction (n, H) to every target (C, H), both centred on the
    targets' mean."""
    centre = targets.mean(0)
    p = pred - centre
    t = targets - centre
    p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return p @ t.T


def per_image(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per image: top-1 hit (bool) and cosine to its own class target."""
    own = scores[np.arange(len(labels)), labels]
    return scores.argmax(1) == labels, own


def seen_readout(
    feats: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    targets: np.ndarray,
) -> dict[str, Any]:
    """Ridge on all 100 classes; penalty by the selection images' mean centred cosine."""
    mean, std = zscore_moments(feats["fit"])
    z = {part: (feats[part] - mean) / std for part in PARTS}
    maps = ridge_maps(z["fit"], targets[labels["fit"]], ALPHAS)
    select = [
        per_image(centred_scores(apply_map(z["select"], w), targets), labels["select"])[1].mean()
        for w in maps
    ]
    best = int(np.argmax(select))
    hit, cos = per_image(centred_scores(apply_map(z["val"], maps[best]), targets), labels["val"])
    return {"alpha": ALPHAS[best], "hit": hit, "cos": cos}


def unseen_readout(
    feats: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    targets: np.ndarray,
) -> dict[str, Any]:
    """Per fold: ridge on 80 classes (penalty on their selection images), read on the
    held-out 20 classes' validation images among the 20 held-out targets."""
    n_val = len(labels["val"])
    hit = np.zeros(n_val, dtype=bool)
    cos = np.zeros(n_val)
    alphas = []
    for fold in range(FOLDS):
        held = np.arange(targets.shape[0]) % FOLDS == fold
        keep = {part: ~held[labels[part]] for part in ("fit", "select")}
        mean, std = zscore_moments(feats["fit"][keep["fit"]])
        z = {part: (feats[part] - mean) / std for part in PARTS}
        seen_targets = targets[~held]
        remap = np.cumsum(~held) - 1
        maps = ridge_maps(z["fit"][keep["fit"]], targets[labels["fit"][keep["fit"]]], ALPHAS)
        select_labels = remap[labels["select"][keep["select"]]]
        select = [
            per_image(
                centred_scores(apply_map(z["select"][keep["select"]], w), seen_targets),
                select_labels,
            )[1].mean()
            for w in maps
        ]
        best = int(np.argmax(select))
        alphas.append(ALPHAS[best])
        rows = held[labels["val"]]
        held_index = np.cumsum(held) - 1
        h, c = per_image(
            centred_scores(apply_map(z["val"][rows], maps[best]), targets[held]),
            held_index[labels["val"][rows]],
        )
        hit[rows], cos[rows] = h, c
    return {"alpha": alphas, "hit": hit, "cos": cos}


def nomap_readout(val: np.ndarray, labels: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    centred = val - val.mean(0) + targets.mean(0)
    hit, cos = per_image(centred_scores(centred, targets), labels)
    return {"hit": hit, "cos": cos}


def first_layer_at(curve: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Per bootstrap draw (rows), the first layer whose value reaches ``level`` (-1: none)."""
    reached = curve >= level[:, None]
    first = reached.argmax(1)
    return np.where(reached.any(1), first, -1)


def interval(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def layer_interval(values: np.ndarray) -> list[float | None]:
    """Percentile interval of threshold layers; draws that never reach count as D + 1."""
    finite = values.astype(float)
    finite[values < 0] = np.inf
    lo, hi = np.percentile(finite, 2.5), np.percentile(finite, 97.5)
    return [None if not np.isfinite(lo) else float(lo), None if not np.isfinite(hi) else float(hi)]


# ---------------------------------------------------------------------------
# Collect (GPU)
# ---------------------------------------------------------------------------


class CallCapture:
    """Per backbone call: the call's input rows and every layer's output, means over
    ``rows`` (fp32), for every call made while ``rows`` is set."""

    def __init__(self, model: Any) -> None:
        import torch

        self.rows: Any = None
        self.calls: list[list[Any]] = []
        backbone = model.model
        self.handles = [
            backbone.register_forward_pre_hook(self._begin, with_kwargs=True),
            *(layer.register_forward_hook(self._layer) for layer in backbone.layers),
        ]
        self._torch = torch

    def _mean(self, hidden: Any) -> Any:
        return hidden[0, self.rows].float().mean(0)

    def _begin(self, _module: Any, args: tuple, kwargs: dict) -> None:
        if self.rows is None:
            return
        embeds = kwargs.get("inputs_embeds")
        if embeds is None:
            raise RuntimeError("the backbone must be called with inputs_embeds by keyword")
        self.calls.append([self._mean(embeds)])

    def _layer(self, _module: Any, _args: Any, output: Any) -> None:
        if self.rows is None:
            return
        hidden = output[0] if isinstance(output, tuple) else output
        self.calls[-1].append(self._mean(hidden))

    def take(self) -> list[Any]:
        calls, self.calls = self.calls, []
        return [self._torch.stack(call) for call in calls]

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def name_positions(tokenizer: Any, name: str) -> tuple[list[int], list[int]]:
    """Token ids of "A photo of a <name>" and the positions of the name's tokens."""
    from likelihood_suite import article

    prefix = tokenizer(f"A photo of {article(name)}", add_special_tokens=False)["input_ids"]
    full = tokenizer(f"A photo of {article(name)} {name}", add_special_tokens=False)["input_ids"]
    if full[: len(prefix)] != prefix or len(full) == len(prefix):
        raise ValueError(f"class name {name!r} does not tokenize after its prefix")
    return full, list(range(len(prefix), len(full)))


def word_targets(model: Any, tokenizer: Any, classes: list[dict]) -> tuple[Any, Any]:
    """Per class (C, H) input-embedding targets and (C, D + 1, H) text-residual targets."""
    import torch

    from vlm.models.modeling_vlm import plain_reader_pass

    embed = model.model.embed_tokens
    device = next(model.parameters()).device
    emb, text = [], []
    for c in classes:
        ids, positions = name_positions(tokenizer, c["name"])
        tokens = torch.tensor([ids], device=device)
        embeds = embed(tokens)
        states = [embeds[0, positions].float().mean(0)]
        kept: list[Any] = []

        def keep(_module: Any, _args: Any, output: Any, kept: list[Any] = kept) -> None:
            kept.append(output[0] if isinstance(output, tuple) else output)

        handles = [layer.register_forward_hook(keep) for layer in model.model.layers]
        try:
            # The plain causal text path: no cross-modal masks, no visual routing, 1D
            # RoPE, and a two-pass teacher's reading-pass norms (plain_reader_pass).
            with plain_reader_pass(model, None):
                model.model(inputs_embeds=embeds, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if len(kept) != len(model.model.layers):
            raise RuntimeError("the text-only forward did not run every layer once")
        states += [h[0, positions].float().mean(0) for h in kept]
        emb.append(states[0])
        text.append(torch.stack(states))
    return torch.stack(emb), torch.stack(text)


def collect(args: argparse.Namespace) -> None:
    import torch
    from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
    from caption_gradient_geometry import reference_inputs
    from likelihood_suite import imagenet100_classes, imagenet100_train, imagenet100_val
    from PIL import Image

    from vlm.inference.eval import (
        load_model,
        prepare_media_inputs,
        resolve_conv_mode,
        set_self_distill_eval_path,
    )
    from vlm.utils import conversation as conversation_lib

    root = Path(os.environ.get("VLM_IMAGENET", "/gpfs/datasets/imagenet"))
    torch.backends.cuda.matmul.allow_tf32 = False
    model, processor, info = load_model(str(args.checkpoint), bf16=True)
    model.eval()
    if resolve_conv_mode(model.config, pretrained=str(args.checkpoint)) != "plain":
        raise ValueError("expected the plain caption layout")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    two_pass = args.self_distill_path == "two_pass"
    if getattr(model.config, "self_distill", False):
        set_self_distill_eval_path(model, args.self_distill_path)
    elif two_pass:
        raise ValueError("--self-distill-path two_pass needs a self-distilled checkpoint")
    streams = ("pass1", "pass2") if two_pass else ("single",)
    classes = imagenet100_classes(root)
    train = imagenet100_train(root, classes, args.train_per_class)
    keep = args.train_per_class - args.select_per_class
    work = [
        (s, "fit" if index % args.train_per_class < keep else "select")
        for index, s in enumerate(train)
    ]
    work += [(s, "val") for s in imagenet100_val(root, classes, args.val_per_class)]
    if args.limit:
        work = [w for part in PARTS for w in [x for x in work if x[1] == part][: args.limit]]
    with torch.inference_mode():
        emb, text = word_targets(model, processor.tokenizer, classes)
    capture = CallCapture(model)
    input_ids, labels, data_args = reference_inputs(model, processor, REFERENCE)
    feats: dict[str, list[Any]] = {s: [] for s in streams}
    image_rows = []
    start = time.time()
    try:
        for index, (sample, _part) in enumerate(work):
            with Image.open(root / sample["image"]) as handle:
                image = handle.convert("RGB")
            with (
                torch.inference_mode(),
                torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
            ):
                media = prepare_media_inputs(model, processor, [image], [], data_args)
                batch = prepare_backbone_batch(
                    model, input_ids, torch.ones_like(input_ids), labels, media
                )
                rows = batch.image_block_ids[0].ge(0).clone()
                if not bool(rows[0]):
                    raise RuntimeError("expected the image rows first (plain layout)")
                image_rows.append(int(rows.sum()))
                rows[0] = False
                capture.rows = rows
                try:
                    run_prepared_backbone(model, batch)
                finally:
                    capture.rows = None
                calls = capture.take()
            if len(calls) != len(streams):
                raise RuntimeError(f"expected {len(streams)} backbone calls, saw {len(calls)}")
            for stream, call in zip(streams, calls, strict=True):
                feats[stream].append(call.cpu().numpy())
            if (index + 1) % 200 == 0 or index + 1 == len(work):
                print(f"[collect] {index + 1}/{len(work)} ({time.time() - start:.0f}s)", flush=True)
    finally:
        capture.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "checkpoint": str(args.checkpoint.resolve()),
        "self_distill_path": args.self_distill_path,
        "streams": list(streams),
        "reference": REFERENCE,
        "model_info": info,
        "image_rows": sorted(set(image_rows)),
        "sink_excluded": True,
        "class_names": [c["name"] for c in classes],
    }
    np.savez(
        args.output,
        meta=np.asarray(json.dumps(meta, default=str)),
        part=np.asarray([p for _, p in work]),
        label=np.asarray([s["label"] for s, _ in work]),
        key=np.asarray([s["key"] for s, _ in work]),
        emb=emb.cpu().numpy(),
        text=text.cpu().numpy(),
        **{f"rows_{s}": np.stack(v).astype(np.float32) for s, v in feats.items()},
    )
    print(f"[collect] wrote {args.output} ({time.time() - start:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Analyze (CPU)
# ---------------------------------------------------------------------------


def stream_curves(data: Any, stream: str, n_draws: int, draws: np.ndarray) -> dict[str, Any]:
    parts = data["part"]
    labels_all = data["label"]
    rows = data[f"rows_{stream}"]  # (N, D + 1, H)
    depth = rows.shape[1]
    labels = {p: labels_all[parts == p] for p in PARTS}
    emb, text = data["emb"].astype(np.float64), data["text"].astype(np.float64)
    out: dict[str, Any] = {}
    for target in ("emb", "text"):
        for readout in ("seen", "unseen", "nomap"):
            out[f"{target}/{readout}"] = {"hit": [], "cos": [], "alpha": []}
    for layer in range(depth):
        feats = {p: rows[parts == p, layer].astype(np.float64) for p in PARTS}
        for target, targets in (("emb", emb), ("text", text[:, layer])):
            for readout, run in (
                ("seen", lambda: seen_readout(feats, labels, targets)),
                ("unseen", lambda: unseen_readout(feats, labels, targets)),
                ("nomap", lambda: nomap_readout(feats["val"], labels["val"], targets)),
            ):
                result = run()
                slot = out[f"{target}/{readout}"]
                slot["hit"].append(result["hit"])
                slot["cos"].append(result["cos"])
                slot["alpha"].append(result.get("alpha"))
    curves = {}
    for key, slot in out.items():
        hit = np.stack(slot["hit"], 1).astype(np.float64)  # (n_val, D + 1)
        cos = np.stack(slot["cos"], 1)
        curves[key] = {
            "top1": hit.mean(0),
            "cos": cos.mean(0),
            "top1_draws": np.stack([hit[d].mean(0) for d in draws]) if n_draws else None,
            "cos_draws": np.stack([cos[d].mean(0) for d in draws]) if n_draws else None,
            "alpha": slot["alpha"],
        }
    return curves


def analyze(args: argparse.Namespace) -> None:
    runs = dict(item.split("=", 1) for item in args.run)
    rng = np.random.default_rng(args.seed)
    loaded = {name: np.load(path) for name, path in runs.items()}
    reference = next(iter(loaded.values()))
    for name, data in loaded.items():
        for field in ("part", "label", "key"):
            if not np.array_equal(data[field], reference[field]):
                raise ValueError(f"{name}: {field} differs from the first run's")
    n_val = int((reference["part"] == "val").sum())
    draws = rng.integers(0, n_val, size=(args.draws, n_val))
    curves: dict[str, dict[str, Any]] = {}
    meta = {}
    for name, data in loaded.items():
        info = json.loads(str(data["meta"]))
        meta[name] = {k: info[k] for k in ("checkpoint", "self_distill_path", "image_rows")}
        for stream in info["streams"]:
            label = name if stream == "single" else f"{name}/{stream}"
            print(f"[analyze] {label}", flush=True)
            curves[label] = stream_curves(data, stream, args.draws, draws)
    tower_label = args.tower
    report: dict[str, Any] = {
        "runs": meta,
        "draws": args.draws,
        "seed": args.seed,
        "threshold": THRESHOLD,
        "alphas": list(ALPHAS),
        "tower": tower_label,
        "streams": {},
    }
    for label, by_key in curves.items():
        entry: dict[str, Any] = {}
        for key, curve in by_key.items():
            row: dict[str, Any] = {"alpha": curve["alpha"]}
            for metric in ("top1", "cos"):
                values, boot = curve[metric], curve[f"{metric}_draws"]
                row[metric] = [float(v) for v in values]
                row[f"{metric}_ci"] = [interval(boot[:, layer]) for layer in range(len(values))]
                peak_layer = int(np.argmax(values))
                peak_boot = boot.max(1)
                row[f"{metric}_peak"] = {
                    "layer": peak_layer,
                    "value": float(values[peak_layer]),
                    "ci": interval(peak_boot),
                }
                own = first_layer_at(boot, THRESHOLD * peak_boot)
                row[f"{metric}_own90"] = {
                    "layer": int(
                        first_layer_at(values[None], THRESHOLD * values.max(keepdims=True))[0]
                    ),
                    "ci": layer_interval(own),
                }
                if tower_label is not None and tower_label in curves:
                    tower = curves[tower_label][key]
                    level, level_boot = tower[metric][0], tower[f"{metric}_draws"][:, 0]
                    row[f"{metric}_tower90"] = {
                        "tower_level": float(level),
                        "layer": int(
                            first_layer_at(values[None], np.asarray([THRESHOLD * level]))[0]
                        ),
                        "ci": layer_interval(first_layer_at(boot, THRESHOLD * level_boot)),
                    }
            entry[key] = row
        report["streams"][label] = entry
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "word-level.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.output_dir / "word-level.md").write_text(markdown(report))
    print(f"[analyze] wrote {args.output_dir}", flush=True)


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Word level of the image rows (ImageNet-100, 1,000 validation images)",
        "",
        f"Threshold {report['threshold']}; {report['draws']} image bootstrap draws; "
        f"tower reference: {report['tower']} (its layer-0 rows).",
        "",
    ]
    for key in ("emb/seen", "emb/unseen", "text/seen", "text/unseen", "text/nomap"):
        lines += [
            f"## {key}",
            "",
            "| Stream | Layer 0 top-1 | Peak top-1 (layer) | 90% of own peak at layer | "
            "90% of tower level at layer | Peak centred cosine (layer) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for label, entry in report["streams"].items():
            row = entry[key]
            peak, own = row["top1_peak"], row["top1_own90"]
            tower = row.get("top1_tower90")
            ci = own["ci"]
            tower_text = "-"
            if tower is not None:
                tower_text = f"{tower['layer']} [{tower['ci'][0]}, {tower['ci'][1]}]"
            lines.append(
                f"| {label} | {row['top1'][0]:.3f} | {peak['value']:.3f} "
                f"[{peak['ci'][0]:.3f}, {peak['ci'][1]:.3f}] ({peak['layer']}) | "
                f"{own['layer']} [{ci[0]}, {ci[1]}] | {tower_text} | "
                f"{row['cos_peak']['value']:.3f} ({row['cos_peak']['layer']}) |"
            )
        lines += ["", "Per layer top-1:", ""]
        labels = list(report["streams"])
        lines.append("| Layer | " + " | ".join(labels) + " |")
        lines.append("| --- |" + " --- |" * len(labels))
        depth = max(len(report["streams"][label][key]["top1"]) for label in labels)
        for layer in range(depth):
            cells = []
            for label in labels:
                values = report["streams"][label][key]["top1"]
                cells.append(f"{values[layer]:.3f}" if layer < len(values) else "")
            lines.append(f"| {layer} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--self-distill-path", choices=("single", "two_pass"), default="single")
    c.add_argument("--train-per-class", type=int, default=30)
    c.add_argument("--select-per-class", type=int, default=6)
    c.add_argument("--val-per-class", type=int, default=10)
    c.add_argument("--limit", type=int, default=0, help="images per partition (smoke)")
    a = sub.add_parser("analyze")
    a.add_argument("output_dir", type=Path)
    a.add_argument("--run", action="append", required=True, help="NAME=collected .npz")
    a.add_argument("--tower", default=None, help="stream whose layer-0 level is the reference")
    a.add_argument("--draws", type=int, default=2000)
    a.add_argument("--seed", type=int, default=20261111)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
