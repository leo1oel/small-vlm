"""Image-disjoint checklist color readouts along the actual native reader path.

This is a frozen-model diagnostic, not caption training or a CAPEval score.
Only conservative single-color checklist sentences are converted to prefixes.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

COLORS = (
    "black",
    "white",
    "red",
    "blue",
    "green",
    "yellow",
    "pink",
    "purple",
    "orange",
    "brown",
    "gray",
)
COLOR = r"(black|white|red|blue|green|yellow|pink|purple|orange|brown|gray|grey)"
SHADE = r"(?:(?:light|dark|bright|deep|plain|solid|pale) )?"
PATTERNS = [
    rf"(?:Is|Are) (.+?) (?:described|identified|specified|mentioned|noted) as (?:being )?{SHADE}{COLOR}(?: in (?:the )?caption)?\?",
    rf"Does the caption (?:state|specify|mention|indicate) (?:that )?(.+?) (?:is|are) {SHADE}{COLOR}\?",
    rf"Does the caption describe (.+?) as {SHADE}{COLOR}\?",
]
LAYERS = (7, 14, 21, 24, 27, 28)
SITES = ("image_mean", "pre_o", "post_o", "text_in", "text_out")


def parse_fact(question):
    for pattern in PATTERNS:
        match = re.fullmatch(pattern, question)
        if match:
            subject, color = match.groups()
            subject = re.sub(r" (?:mentioned )?in the caption$", "", subject)
            subject = re.sub(r"^the color of ", "", subject)
            subject = re.sub(r"(?:'s color| color)$", "", subject)
            if re.search(rf"\b{COLOR}\b", subject, re.I):
                return None  # Do not put the answer, or another color cue, in the prefix.
            if re.search(r"\b(?:one|some|another|other)\b", subject, re.I) or re.match(
                r"(?:a|an) ", subject
            ):
                return None  # Underspecified referents.
            return subject, "gray" if color == "grey" else color
    return None


def split_image(image):
    bucket = int(hashlib.sha256(("fact-path-v1:" + image).encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 6 else "validation" if bucket < 8 else "test"


def build_manifest(checklist, image_root):
    rows = []
    for line in checklist.read_text().splitlines():
        entry = json.loads(line)
        candidates = []
        for fact in entry["attribute_checklist"]:
            parsed = parse_fact(fact["Question"]) if fact["Tags"] == "color" else None
            if parsed:
                subject, color = parsed
                candidates.append(
                    dict(
                        image=entry["img_path"],
                        subject=subject,
                        color=color,
                        question=fact["Question"],
                        split=split_image(entry["img_path"]),
                        prefix=f"The color of {subject} is",
                    )
                )
        # Fixed label-independent limit so one dense diagram does not dominate.
        candidates.sort(key=lambda r: hashlib.sha256(r["question"].encode()).hexdigest())
        rows.extend(candidates[:3])
    counts = {
        s: Counter(r["color"] for r in rows if r["split"] == s)
        for s in ("train", "validation", "test")
    }
    colors = [
        c
        for c in COLORS
        if counts["train"][c] >= 8 and counts["validation"][c] >= 3 and counts["test"][c] >= 3
    ]
    rows = [r for r in rows if r["color"] in colors]
    return dict(
        image_root=str(image_root),
        source=str(checklist),
        source_sha256=hashlib.sha256(checklist.read_bytes()).hexdigest(),
        colors=colors,
        layers=LAYERS,
        rows=rows,
        protocol="v1: image-hash 60/20/20; max3 facts/image; no model-based selection; "
        "mean image pooling does not test object binding; labels inherit checklist noise",
    )


@contextmanager
def capture_path(model, image_mask, layers):
    """Hook real tensors, not a reconstructed attention computation."""
    import torch

    bank, handles = {}, []
    for index in layers:
        layer = model.model.layers[index - 1]
        attn = layer.self_attn
        if not attn._source_conditional_separate_sources:
            raise ValueError("requires source-separated checkpoint")
        if hasattr(attn, "conditional_image_output_scale"):
            raise ValueError("post-O scaling is not covered")
        bank[index] = {}

        def before(module, args, kwargs, index=index):
            hidden = args[0] if args else kwargs["hidden_states"]
            bank[index]["image_mean"] = hidden[image_mask].float().mean(0).cpu()
            bank[index]["text_in"] = hidden[0, -1].float().cpu()

        def after(module, args, output, index=index):
            hidden = output[0] if isinstance(output, tuple) else output
            bank[index]["text_out"] = hidden[0, -1].float().cpu()

        def reader(module, args, output, index=index):
            if "pre_o" in bank[index]:
                raise RuntimeError("expected one reader call at uncached prefill")
            bank[index]["pre_o"] = args[0][0, -1].float().cpu()
            bank[index]["post_o"] = output[0, -1].float().cpu()
            torch.testing.assert_close(
                output[0, -1], module.weight @ args[0][0, -1], atol=0.04, rtol=0.02
            )

        handles.extend(
            [
                layer.register_forward_pre_hook(before, with_kwargs=True),
                layer.register_forward_hook(after),
                attn.conditional_image_o_proj.register_forward_hook(reader),
            ]
        )
    try:
        yield bank
        if any(set(bank[i]) != set(SITES) for i in layers):
            raise RuntimeError("missing path state")
        if any(not torch.isfinite(v).all() for r in bank.values() for v in r.values()):
            raise RuntimeError("nonfinite path state")
    finally:
        for handle in handles:
            handle.remove()


def extract(args):
    import torch
    from attention_bridge_common import prepare_backbone_batch
    from caption_same_fact_diagnostic import continuation, explicit_prefix_ids
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from vlm.inference.eval import load_model, prepare_media_inputs
    from vlm.utils import conversation as conversation_lib

    manifest = json.loads(args.manifest.read_text())
    lm_only = bool(getattr(args, "lm_only", False))
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    if model.config.conversation_version != "plain":
        raise ValueError("requires plain caption checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    color_ids = [
        processor.tokenizer(" " + c, add_special_tokens=False)["input_ids"]
        for c in manifest["colors"]
    ]
    if any(len(c) != 1 for c in color_ids):
        raise ValueError("color candidates must be single tokens")
    color_ids = [c[0] for c in color_ids]
    metadata = dict(
        checkpoint=args.checkpoint,
        manifest=manifest,
        complete=False,
        rows=[],
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        convention="image_mean/text_in before layer; pre/post actual reader O; "
        "text_out raw decoder layer output, before final model norm",
        lm_only=lm_only,
    )
    features = {
        f"{mode}/{site}/{layer}": []
        for mode in ("real", "gray")
        for site in SITES
        for layer in manifest["layers"]
    }
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for index, row in enumerate(manifest["rows"]):
            if lm_only and row["split"] != "test":
                continue
            with Image.open(Path(manifest["image_root"]) / row["image"]) as raw:
                image = raw.convert("RGB")
            result = dict(row)
            for mode, im in [
                ("real", image),
                ("gray", Image.new("RGB", image.size, (128, 128, 128))),
            ]:
                ids, data_args = explicit_prefix_ids(model, processor, row["prefix"])
                media = prepare_media_inputs(model, processor, [im], [], data_args)
                batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
                context = (
                    nullcontext({})
                    if lm_only
                    else capture_path(model, batch.image_mask, manifest["layers"])
                )
                with context as bank:
                    scores = (
                        model(
                            input_ids=ids,
                            attention_mask=torch.ones_like(ids),
                            use_cache=False,
                            **media,
                        )
                        .logits[0, -1]
                        .float()
                    )
                result[mode] = dict(
                    color_logp=scores.log_softmax(-1)[color_ids].cpu().tolist(),
                    generation=continuation(
                        model, processor, im, row["prefix"], int(scores.argmax()), 12
                    ),
                )
                for layer in [] if lm_only else manifest["layers"]:
                    for site in SITES:
                        features[f"{mode}/{site}/{layer}"].append(bank[layer][site].numpy())
            metadata["rows"].append(result)
            (args.output / "progress.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(index + 1, len(manifest["rows"]), row["image"], flush=True)
    if not lm_only:
        np.savez_compressed(
            args.output / "features.npz", **{k: np.stack(v) for k, v in features.items()}
        )
    metadata["complete"] = True
    (args.output / "progress.json").write_text(json.dumps(metadata, indent=2) + "\n")


def balanced_accuracy(y, pred, classes):
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(classes) if np.any(y == c)]))


def ridge_predictions(x, y, train, validation, classes):
    """Train-only standardization; validation-only regularization selection."""
    mean, scale = x[train].mean(0), x[train].std(0).clip(1e-5)
    x = (x - mean) / scale
    target = np.eye(classes)[y[train]]
    weight = 1 / np.bincount(y[train], minlength=classes)[y[train]]
    weight *= len(weight) / weight.sum()
    # Weighted centering gives an unpenalized intercept in primal and dual solves.
    x = x - np.average(x[train], axis=0, weights=weight)
    intercept = np.average(target, axis=0, weights=weight)
    design = x[train] * np.sqrt(weight[:, None])
    target = (target - intercept) * np.sqrt(weight[:, None])
    dual = x.shape[1] > int(train.sum())
    gram = design @ design.T if dual else design.T @ design
    rhs = target if dual else design.T @ target
    best = None
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        coef = np.linalg.solve(gram + np.eye(len(gram)) * alpha, rhs)
        if dual:
            coef = design.T @ coef
        pred = (x @ coef + intercept).argmax(1)
        score = balanced_accuracy(y[validation], pred[validation], classes)
        if best is None or score > best[0]:
            best = score, alpha, pred
    return best


def probe(directory):
    data = json.loads((directory / "progress.json").read_text())
    if not data["complete"]:
        raise ValueError("extraction incomplete")
    rows, colors = data["rows"], data["manifest"]["colors"]
    y = np.array([colors.index(r["color"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    train, val, test = (split == s for s in ("train", "validation", "test"))
    for a, b in [("train", "test"), ("train", "validation"), ("validation", "test")]:
        assert not {r["image"] for r in rows if r["split"] == a} & {
            r["image"] for r in rows if r["split"] == b
        }
    output = dict(
        manifest_sha256=data["manifest_sha256"],
        dimension=64,
        warning="Random-projection linear readout, not absence-of-information test. "
        "Same image may have multiple facts; image mean cannot resolve their binding.",
        colors=colors,
        results={},
        lm={},
    )
    for mode in ("real", "gray"):
        pred = np.array([np.argmax(r[mode]["color_logp"]) for r in rows])
        output["lm"][mode] = dict(
            test_balanced_accuracy=balanced_accuracy(y[test], pred[test], len(colors)),
            test_predictions=pred[test].tolist(),
        )
    with np.load(directory / "features.npz") as arrays:
        for key in arrays.files:
            x = arrays[key].astype(np.float64)
            results = []
            for seed in (17, 29, 43, None):
                # Full-dimensional reference checks whether random compression hid information.
                projected = x
                if seed is not None:
                    projection = np.random.default_rng(seed).normal(
                        size=(x.shape[1], 64)
                    ) / np.sqrt(x.shape[1])
                    projected = x @ projection
                score, alpha, pred = ridge_predictions(projected, y, train, val, len(colors))
                results.append(
                    dict(
                        seed=seed,
                        dimension=projected.shape[1],
                        alpha=alpha,
                        validation_balanced_accuracy=score,
                        test_balanced_accuracy=balanced_accuracy(y[test], pred[test], len(colors)),
                        test_predictions=pred[test].tolist(),
                    )
                )
            output["results"][key] = results
    output["test_rows"] = [
        dict(image=r["image"], subject=r["subject"], color=r["color"])
        for r in rows
        if r["split"] == "test"
    ]
    (directory / "probe.json").write_text(json.dumps(output, indent=2) + "\n")


def report(directory, review_path):
    """Paired image-cluster bootstrap; never select layers using test scores."""
    data = json.loads((directory / "progress.json").read_text())
    probes = json.loads((directory / "probe.json").read_text())
    review = json.loads(review_path.read_text())
    if probes["manifest_sha256"] != data["manifest_sha256"]:
        raise ValueError("probe/extraction manifest mismatch")
    if hashlib.sha256(Path(review["manifest"]).read_bytes()).hexdigest() != data["manifest_sha256"]:
        raise ValueError("review/extraction manifest mismatch")
    excluded = {int(i) for i in (*review["uncertain"], *review["contradicted"])}
    test = [(i, r) for i, r in enumerate(data["rows"]) if r["split"] == "test"]
    colors = data["manifest"]["colors"]
    y = np.array([colors.index(r["color"]) for _, r in test])
    image_ids = np.array([r["image"] for _, r in test])
    verified = np.array([i not in excluded for i, _ in test])
    output = dict(
        review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),
        manifest_sha256=data["manifest_sha256"],
        subsets={},
    )
    for subset, keep in [("all_test", np.ones(len(test), dtype=bool)), ("confirmed", verified)]:
        labels, images = y[keep], image_ids[keep]
        classes = len(colors)
        counts = np.bincount(labels, minlength=classes)
        if not np.all(counts):
            raise ValueError("reviewed subset is missing a color class")
        macro = 1 / (classes * counts[labels])
        unique = sorted(set(images))
        rng = np.random.default_rng(20260921)
        weights, skipped = [], 0
        # Reject resamples lacking a class rather than silently changing the macro metric.
        while len(weights) < 2000:
            multiplicity = Counter(rng.choice(unique, size=len(unique), replace=True))
            w = np.array([multiplicity[i] for i in images], dtype=float)
            totals = np.bincount(labels, weights=w, minlength=classes)
            if not np.all(totals):
                skipped += 1
                continue
            weights.append(w / (classes * totals[labels]))
        weights = np.stack(weights)

        def measure(a, b):
            ca = np.atleast_2d(a)[:, keep] == labels
            cb = np.atleast_2d(b)[:, keep] == labels
            real_only = float((ca & ~cb).sum(1).mean())
            gray_only = float((~ca & cb).sum(1).mean())
            ca, cb = ca.mean(0), cb.mean(0)
            interval = np.quantile(weights @ (ca - cb), [0.025, 0.975]).tolist()
            return dict(
                real_balanced_accuracy=float(ca @ macro),
                gray_balanced_accuracy=float(cb @ macro),
                paired_delta_95ci=interval,
                real_correct_gray_wrong=real_only,
                real_wrong_gray_correct=gray_only,
            )

        result = dict(
            facts=int(keep.sum()),
            images=len(unique),
            class_counts=dict(zip(colors, counts.tolist())),
            bootstrap_missing_class_rejections=skipped,
            paths={},
        )
        result["lm_color_choice"] = measure(
            probes["lm"]["real"]["test_predictions"], probes["lm"]["gray"]["test_predictions"]
        )
        for site in SITES:
            for layer in data["manifest"]["layers"]:
                for capacity in ("matched64", "full_reference"):
                    real = [
                        r
                        for r in probes["results"][f"real/{site}/{layer}"]
                        if (r["seed"] is not None) == (capacity == "matched64")
                    ]
                    gray = [
                        r
                        for r in probes["results"][f"gray/{site}/{layer}"]
                        if (r["seed"] is not None) == (capacity == "matched64")
                    ]
                    result["paths"][f"{site}/{layer}/{capacity}"] = measure(
                        [r["test_predictions"] for r in real], [r["test_predictions"] for r in gray]
                    )
        # Pick one layer per site on validation only, then cross-tab the same held-out facts.
        result["validation_selected_vs_lm"] = {}
        lm_correct = np.array(probes["lm"]["real"]["test_predictions"])[keep] == labels
        for site in SITES:
            layer = max(
                data["manifest"]["layers"],
                key=lambda layer: np.mean(
                    [
                        r["validation_balanced_accuracy"]
                        for r in probes["results"][f"real/{site}/{layer}"]
                        if r["seed"] is not None
                    ]
                ),
            )
            predictions = [
                r["test_predictions"]
                for r in probes["results"][f"real/{site}/{layer}"]
                if r["seed"] is not None
            ]
            by_seed = []
            for pred in predictions:
                pc = np.array(pred)[keep] == labels
                by_seed.append(
                    dict(
                        both_correct=int(np.sum(pc & lm_correct)),
                        probe_only=int(np.sum(pc & ~lm_correct)),
                        lm_only=int(np.sum(~pc & lm_correct)),
                        neither=int(np.sum(~pc & ~lm_correct)),
                    )
                )
            result["validation_selected_vs_lm"][site] = dict(layer=layer, by_seed=by_seed)
        output["subsets"][subset] = result
    (directory / "report.json").write_text(json.dumps(output, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["manifest", "extract", "probe", "report"])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checklist", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--lm-only",
        action="store_true",
        help="Test-only LM scores/continuations, including external checkpoints; no path probes",
    )
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "manifest":
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(
            json.dumps(build_manifest(args.checklist, args.image_root), indent=2) + "\n"
        )
    elif args.mode == "extract":
        extract(args)
    elif args.mode == "report":
        report(args.output, args.review)
    else:
        probe(args.output)


if __name__ == "__main__":
    main()
