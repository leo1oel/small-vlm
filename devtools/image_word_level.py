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
  nomap   no map: the val mean image rows and the targets z-scored with the fit images'
          per-dimension moments (one transform for both, as they share the residual
          space), each centred on its own mean, then cosine among all 100

Every readout z-scores the features per dimension with the fit images' moments first.

Baselines.  Shuffled names: the same pipeline with the target table's rows permuted across
classes (5 permutations without fixed points, shared by every stream and layer), so class
c is paired with another class's name; "excess" is real minus the shuffled mean, per image.
A layer counts as word level only when the excess's 95% interval lies above 0. Because the
seen map is a class probe, it scores about as well on shuffled names as on real ones; the
unseen and nomap readouts are the ones that can separate word geometry from class identity.
Random network (collect --random-init SEED): the trained model's word targets, image rows
from the same architecture with every weight drawn afresh.

Chance is 0.01 for seen and nomap, 0.05 for unseen. Intervals are 95% percentile intervals
over 2,000 bootstrap draws of validation images (seed 20261111), the same draws for every
stream, layer and threshold layer; threshold layers are computed on the excess.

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


class ClassRidge:
    """The ridge maps of ``ridge_maps`` from z-scored features to a class-constant target,
    y_i = T[label_i], for any target table T, through the class-score form: with the
    centred one-hot O of the fit labels, W(alpha) = V diag(1 / (s + alpha n)) V' Xc' O T,
    so a prediction is (coef(alpha) + class frequencies) T, and every table (the real
    names and each shuffled one) reuses the same eigendecomposition."""

    def __init__(self, x: np.ndarray, labels: np.ndarray, classes: int) -> None:
        self.n = x.shape[0]
        self.mean = x.mean(0)
        xc = x - self.mean
        self.values, self.vectors = np.linalg.eigh(xc.T @ xc)
        onehot = np.zeros((self.n, classes))
        onehot[np.arange(self.n), labels] = 1.0
        self.freq = onehot.mean(0)
        self.m = self.vectors.T @ (xc.T @ (onehot - self.freq))

    def coefficients(self, x: np.ndarray) -> list[np.ndarray]:
        """Per alpha, the (n, classes) weights whose product with T is the prediction."""
        a = (x - self.mean) @ self.vectors
        return [(a / (self.values + alpha * self.n)) @ self.m + self.freq for alpha in ALPHAS]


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


def _zscored(feats: dict[str, np.ndarray], rows: dict[str, np.ndarray] | None = None):
    rows = rows or {part: np.ones(len(v), dtype=bool) for part, v in feats.items()}
    mean, std = zscore_moments(feats["fit"][rows["fit"]])
    return {part: (feats[part][rows[part]] - mean) / std for part in PARTS}


def seen_readout(
    feats: dict[str, np.ndarray], labels: dict[str, np.ndarray], tables: list[np.ndarray]
) -> list[dict[str, Any]]:
    """Per target table: the ridge on all 100 classes, penalty by the selection images'
    mean centred cosine; val top-1 among the table's 100 rows and cosine to the true row."""
    z = _zscored(feats)
    ridge = ClassRidge(z["fit"], labels["fit"], tables[0].shape[0])
    select, val = ridge.coefficients(z["select"]), ridge.coefficients(z["val"])
    out = []
    for table in tables:
        scores = [
            per_image(centred_scores(c @ table, table), labels["select"])[1].mean() for c in select
        ]
        best = int(np.argmax(scores))
        hit, cos = per_image(centred_scores(val[best] @ table, table), labels["val"])
        out.append({"alpha": ALPHAS[best], "hit": hit, "cos": cos})
    return out


def unseen_readout(
    feats: dict[str, np.ndarray], labels: dict[str, np.ndarray], tables: list[np.ndarray]
) -> list[dict[str, Any]]:
    """Per table and fold: the ridge on 80 classes (penalty on their selection images),
    read on the held-out 20 classes' validation images among their 20 table rows."""
    classes = tables[0].shape[0]
    n_val = len(labels["val"])
    out = [
        {"alpha": [], "hit": np.zeros(n_val, dtype=bool), "cos": np.zeros(n_val)} for _ in tables
    ]
    for fold in range(FOLDS):
        held = np.arange(classes) % FOLDS == fold
        rows = {part: ~held[labels[part]] for part in ("fit", "select")}
        rows["val"] = held[labels["val"]]
        z = _zscored(feats, rows)
        seen_index = np.cumsum(~held) - 1
        held_index = np.cumsum(held) - 1
        ridge = ClassRidge(z["fit"], seen_index[labels["fit"][rows["fit"]]], int((~held).sum()))
        select = ridge.coefficients(z["select"])
        val = ridge.coefficients(z["val"])
        select_labels = seen_index[labels["select"][rows["select"]]]
        val_labels = held_index[labels["val"][rows["val"]]]
        for slot, table in zip(out, tables, strict=True):
            seen, unseen = table[~held], table[held]
            scores = [
                per_image(centred_scores(c @ seen, seen), select_labels)[1].mean() for c in select
            ]
            best = int(np.argmax(scores))
            hit, cos = per_image(centred_scores(val[best] @ seen, unseen), val_labels)
            slot["alpha"].append(ALPHAS[best])
            slot["hit"][rows["val"]], slot["cos"][rows["val"]] = hit, cos
    return out


def nomap_readout(
    feats: dict[str, np.ndarray], labels: np.ndarray, tables: list[np.ndarray]
) -> list[dict[str, Any]]:
    """No map: the val image rows and the table rows z-scored with the fit images' moments
    (the same transform for both, as they share the residual space), the image rows
    centred on their own val mean and the table on its own, then cosine among 100."""
    mean, std = zscore_moments(feats["fit"])
    val = (feats["val"] - mean) / std
    out = []
    for table in tables:
        z = (table - mean) / std
        hit, cos = per_image(centred_scores(val - val.mean(0) + z.mean(0), z), labels)
        out.append({"hit": hit, "cos": cos})
    return out


def shuffled_tables(table: np.ndarray, permutations: np.ndarray) -> list[np.ndarray]:
    """The real table, then one table per permutation: class c gets row perm[c]."""
    return [table, *(table[p] for p in permutations)]


def class_permutations(classes: int, count: int, seed: int) -> np.ndarray:
    """``count`` permutations of the classes with no fixed point (each class gets another
    class's name), shared by every stream and layer."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        p = rng.permutation(classes)
        if not np.any(p == np.arange(classes)):
            out.append(p)
    return np.stack(out)


def first_layer_at(curve: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Per bootstrap draw (rows), the first layer whose value reaches ``level`` (-1: none)."""
    reached = curve >= level[:, None]
    first = reached.argmax(1)
    return np.where(reached.any(1), first, -1)


def interval(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def layer_interval(values: np.ndarray) -> list[int | None]:
    """Percentile interval of threshold layers (nearest draw, so whole layers); None marks
    an end beyond the stack, from draws that never reach the level."""
    ordered = np.sort(np.where(values < 0, np.iinfo(np.int64).max, values))
    lo, hi = (ordered[int(round(q * (len(ordered) - 1)))] for q in (0.025, 0.975))
    unreached = np.iinfo(np.int64).max
    return [None if lo == unreached else int(lo), None if hi == unreached else int(hi)]


def layer_text(layer: int, ci: list[int | None]) -> str:
    def one(value: int | None) -> str:
        return "never" if value is None or value < 0 else str(value)

    return f"{one(layer)} [{one(ci[0])}, {one(ci[1])}]"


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


def stream_calls(calls: list[Any], streams: tuple[str, ...], encoding_iterations: int) -> list[Any]:
    """The captured backbone calls that are ``streams``, in order, after checking the count.

    A single-pass forward makes one call and a two-pass forward two (pass 1, then the
    reading pass). A looped encoder (Arm L) runs its encoding pass ``encoding_iterations``
    times before the reading pass, so its two-pass forward makes exactly that many calls
    plus one, and pass 1 is the LAST encoding iteration's call, the one the splice reads.
    Any other count still fails, so a stray or missing call never shifts the streams.
    """
    if encoding_iterations < 1:
        raise ValueError(f"encoding iterations must be >= 1, got {encoding_iterations}")
    if encoding_iterations > 1 and len(streams) != 2:
        raise ValueError("only a two-pass forward loops its encoding pass")
    expected = len(streams) + encoding_iterations - 1
    if len(calls) != expected:
        raise RuntimeError(f"expected {expected} backbone calls, saw {len(calls)}")
    return calls[len(calls) - len(streams) :]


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


def randomize_weights(model: Any, seed: int) -> dict[str, Any]:
    """Every parameter drawn afresh: matrices and convolutions N(0, initializer_range),
    biases 0, other vectors (norm gains, scales) 1."""
    import torch

    torch.manual_seed(seed)
    std = float(getattr(model.config, "initializer_range", 0.02))
    counts = {"normal": 0, "zeros": 0, "ones": 0}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() >= 2:
                param.normal_(0.0, std)
                counts["normal"] += 1
            elif name.endswith("bias"):
                param.zero_()
                counts["zeros"] += 1
            else:
                param.fill_(1.0)
                counts["ones"] += 1
    return {"std": std, "tensors": counts}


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
        set_recursive_encode_iterations,
        set_self_distill_eval_path,
    )
    from vlm.models.modeling_vlm import recursive_encode_eval_depth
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
    if args.recursive_iterations:
        # Arm L: pass1 becomes the K-th encoding iteration's final image rows, so
        # running K = 1, 2, 3 measures what each iteration added to the encoding.
        set_recursive_encode_iterations(model, args.recursive_iterations)
        info = {**info, "recursive_iterations": args.recursive_iterations}
    streams = ("pass1", "pass2") if two_pass else ("single",)
    # Only the two-pass path loops (the native single pass runs once), at the depth the
    # model itself will run: the swept K, else the trained one.
    looped = two_pass and getattr(model.model, "recursive_encoder", None) is not None
    encoding_iterations = recursive_encode_eval_depth(model) if looped else 1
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
    reinitialized = None
    if args.random_init is not None:
        # The random-network baseline: the trained model's word targets (computed above),
        # image rows from the same architecture with every weight drawn afresh.
        reinitialized = randomize_weights(model, args.random_init)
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
                calls = stream_calls(capture.take(), streams, encoding_iterations)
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
        "random_init": None
        if args.random_init is None
        else {"seed": args.random_init, **(reinitialized or {})},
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

KEYS = ("emb/seen", "emb/unseen", "emb/nomap", "text/seen", "text/unseen", "text/nomap")


def stream_curves(data: Any, stream: str, draws: np.ndarray, permutations: np.ndarray) -> dict:
    """Per readout key: (n_val, D + 1) real and shuffled-mean hits and cosines, alphas."""
    parts = data["part"]
    labels_all = data["label"]
    rows = data[f"rows_{stream}"]  # (N, D + 1, H)
    labels = {p: labels_all[parts == p] for p in PARTS}
    emb, text = data["emb"].astype(np.float64), data["text"].astype(np.float64)
    slots: dict[str, dict[str, list]] = {
        k: {"hit": [], "cos": [], "hit_shuf": [], "cos_shuf": [], "alpha": []} for k in KEYS
    }
    for layer in range(rows.shape[1]):
        feats = {p: rows[parts == p, layer].astype(np.float64) for p in PARTS}
        for target, table in (("emb", emb), ("text", text[:, layer])):
            tables = shuffled_tables(table, permutations)
            for readout, results in (
                ("seen", seen_readout(feats, labels, tables)),
                ("unseen", unseen_readout(feats, labels, tables)),
                ("nomap", nomap_readout(feats, labels["val"], tables)),
            ):
                slot = slots[f"{target}/{readout}"]
                real, shuffled = results[0], results[1:]
                slot["hit"].append(real["hit"].astype(np.float64))
                slot["cos"].append(real["cos"])
                slot["hit_shuf"].append(np.mean([r["hit"] for r in shuffled], 0))
                slot["cos_shuf"].append(np.mean([r["cos"] for r in shuffled], 0))
                slot["alpha"].append(real.get("alpha"))
    curves = {}
    for key, slot in slots.items():
        arrays = {name: np.stack(slot[name], 1) for name in ("hit", "cos", "hit_shuf", "cos_shuf")}
        arrays["excess"] = arrays["hit"] - arrays["hit_shuf"]
        curve: dict[str, Any] = {"alpha": slot["alpha"]}
        for name, per_image_values in arrays.items():
            curve[name] = per_image_values.mean(0)
            curve[f"{name}_draws"] = np.stack([per_image_values[d].mean(0) for d in draws])
        curves[key] = curve
    return curves


def summarize_curve(curve: dict[str, Any], tower: dict[str, Any] | None) -> dict[str, Any]:
    row: dict[str, Any] = {"alpha": curve["alpha"]}
    for metric in ("hit", "cos", "hit_shuf", "excess"):
        values, boot = curve[metric], curve[f"{metric}_draws"]
        row[metric] = [float(v) for v in values]
        row[f"{metric}_ci"] = [interval(boot[:, layer]) for layer in range(len(values))]
    excess_boot = curve["excess_draws"]
    lower = np.percentile(excess_boot, 2.5, axis=0)
    clears = np.flatnonzero(lower > 0)
    # Word level, conservatively: the excess over shuffled names has a 95% interval above 0.
    row["above_shuffled_layers"] = [int(v) for v in clears]
    row["first_above_shuffled"] = int(clears[0]) if len(clears) else -1
    for metric in ("hit", "excess"):
        values, boot = curve[metric], curve[f"{metric}_draws"]
        peak_layer = int(np.argmax(values))
        peak_boot = boot.max(1)
        row[f"{metric}_peak"] = {
            "layer": peak_layer,
            "value": float(values[peak_layer]),
            "ci": interval(peak_boot),
        }
        row[f"{metric}_own90"] = {
            "layer": int(first_layer_at(values[None], THRESHOLD * values.max(keepdims=True))[0]),
            "ci": layer_interval(first_layer_at(boot, THRESHOLD * peak_boot)),
        }
        if tower is not None:
            level, level_boot = tower[metric][0], tower[f"{metric}_draws"][:, 0]
            row[f"{metric}_tower90"] = {
                "tower_level": float(level),
                "layer": int(first_layer_at(values[None], np.asarray([THRESHOLD * level]))[0]),
                "ci": layer_interval(first_layer_at(boot, THRESHOLD * level_boot)),
            }
    return row


def analyze(args: argparse.Namespace) -> None:
    runs = dict(item.split("=", 1) for item in args.run)
    loaded = {name: np.load(path) for name, path in runs.items()}
    reference = next(iter(loaded.values()))
    for name, data in loaded.items():
        for field in ("part", "label", "key"):
            if not np.array_equal(data[field], reference[field]):
                raise ValueError(f"{name}: {field} differs from the first run's")
    n_val = int((reference["part"] == "val").sum())
    draws = np.random.default_rng(args.seed).integers(0, n_val, size=(args.draws, n_val))
    classes = int(reference["emb"].shape[0])
    permutations = class_permutations(classes, args.shuffles, args.seed + 1)
    curves: dict[str, dict[str, Any]] = {}
    meta = {}
    for name, data in loaded.items():
        info = json.loads(str(data["meta"]))
        meta[name] = {
            k: info.get(k) for k in ("checkpoint", "self_distill_path", "image_rows", "random_init")
        }
        for stream in info["streams"]:
            label = name if stream == "single" else f"{name}/{stream}"
            print(f"[analyze] {label}", flush=True)
            curves[label] = stream_curves(data, stream, draws, permutations)
    report: dict[str, Any] = {
        "runs": meta,
        "draws": args.draws,
        "seed": args.seed,
        "shuffles": args.shuffles,
        "threshold": THRESHOLD,
        "alphas": list(ALPHAS),
        "tower": args.tower,
        "streams": {
            label: {
                key: summarize_curve(
                    curve, curves[args.tower][key] if args.tower in curves else None
                )
                for key, curve in by_key.items()
            }
            for label, by_key in curves.items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "word-level.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.output_dir / "word-level.md").write_text(markdown(report))
    print(f"[analyze] wrote {args.output_dir}", flush=True)


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Word level of the image rows (ImageNet-100, 1,000 validation images)",
        "",
        f"Threshold {report['threshold']}; {report['draws']} image bootstrap draws; "
        f"{report['shuffles']} shuffled-name tables; tower reference: {report['tower']} "
        "(its layer-0 rows). Top-1 is the real names' retrieval, shuffled the mean over "
        "shuffled names, excess the difference; a layer is above shuffled when the excess's "
        "95% interval lies above 0.",
        "",
    ]
    for key in KEYS:
        lines += [
            f"## {key}",
            "",
            "| Stream | Layer 0 top-1 (shuffled) | Peak top-1 (layer) | Peak excess (layer) | "
            "First layer above shuffled | Excess: 90% of own peak at layer | "
            "Excess: 90% of tower level at layer |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for label, entry in report["streams"].items():
            row = entry[key]
            peak, excess = row["hit_peak"], row["excess_peak"]
            tower = row.get("excess_tower90")
            tower_text = "-" if tower is None else layer_text(tower["layer"], tower["ci"])
            first = row["first_above_shuffled"]
            lines.append(
                f"| {label} | {row['hit'][0]:.3f} ({row['hit_shuf'][0]:.3f}) | "
                f"{peak['value']:.3f} [{peak['ci'][0]:.3f}, {peak['ci'][1]:.3f}] ({peak['layer']}) | "
                f"{excess['value']:+.3f} [{excess['ci'][0]:+.3f}, {excess['ci'][1]:+.3f}] "
                f"({excess['layer']}) | {'never' if first < 0 else first} | "
                f"{layer_text(row['excess_own90']['layer'], row['excess_own90']['ci'])} | "
                f"{tower_text} |"
            )
        lines += ["", "Per layer, top-1 / shuffled:", ""]
        labels = list(report["streams"])
        lines.append("| Layer | " + " | ".join(labels) + " |")
        lines.append("| --- |" + " --- |" * len(labels))
        depth = max(len(report["streams"][label][key]["hit"]) for label in labels)
        for layer in range(depth):
            cells = []
            for label in labels:
                row = report["streams"][label][key]
                cells.append(
                    f"{row['hit'][layer]:.3f} / {row['hit_shuf'][layer]:.3f}"
                    if layer < len(row["hit"])
                    else ""
                )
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
    c.add_argument(
        "--recursive-iterations",
        type=int,
        default=0,
        help="read a looped-encoder (Arm L) checkpoint's image rows at this encoding "
        "depth; 0 keeps its trained depth",
    )
    c.add_argument("--train-per-class", type=int, default=30)
    c.add_argument("--select-per-class", type=int, default=6)
    c.add_argument("--val-per-class", type=int, default=10)
    c.add_argument("--limit", type=int, default=0, help="images per partition (smoke)")
    c.add_argument(
        "--random-init",
        type=int,
        default=None,
        metavar="SEED",
        help="baseline: the trained model's word targets, image rows from re-drawn weights",
    )
    a = sub.add_parser("analyze")
    a.add_argument("output_dir", type=Path)
    a.add_argument("--run", action="append", required=True, help="NAME=collected .npz")
    a.add_argument("--tower", default=None, help="stream whose layer-0 level is the reference")
    a.add_argument("--draws", type=int, default=2000)
    a.add_argument("--shuffles", type=int, default=5, help="shuffled-name tables")
    a.add_argument("--seed", type=int, default=20261111)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
