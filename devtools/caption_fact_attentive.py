"""Frozen native patch states + text-conditioned attentive color diagnostics.

Reuse the fixed image-disjoint fact-path manifest. No VLM weights are updated.
The probe has no direct text-to-classifier shortcut: text only chooses patches.
"""

import argparse
import copy
import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from caption_fact_path import balanced_accuracy
from torch import nn
from torch.nn import functional as F


@contextmanager
def layer_inputs(model, layers, mask=None):
    bank, handles = {}, []
    try:
        for index in layers:

            def hook(module, args, kwargs, index=index):
                if index in bank:
                    raise RuntimeError("multiple prefill calls")
                h = args[0] if args else kwargs["hidden_states"]
                bank[index] = (h[0, -1] if mask is None else h[mask]).detach().cpu()

            handles.append(
                model.model.layers[index - 1].register_forward_pre_hook(hook, with_kwargs=True)
            )
        yield bank
        if set(bank) != set(layers) or any(not torch.isfinite(x).all() for x in bank.values()):
            raise RuntimeError("missing or nonfinite layer inputs")
    finally:
        for handle in handles:
            handle.remove()


def extract(args):
    from attention_bridge_common import prepare_backbone_batch
    from caption_same_fact_diagnostic import explicit_prefix_ids
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from vlm.inference.eval import load_model, prepare_media_inputs
    from vlm.utils import conversation as conversation_lib

    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest = json.loads(args.manifest.read_text())
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    if model.config.conversation_version != "plain":
        raise ValueError("requires plain caption model")
    for layer in model.model.layers:
        if not layer.self_attn._source_conditional_separate_sources:
            raise ValueError("requires source-separated native model")
    layers = manifest["layers"]
    images, queries, audit = {}, {}, {}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for index, row in enumerate(manifest["rows"]):
            if row["image"] not in images:
                with Image.open(Path(manifest["image_root"]) / row["image"]) as raw:
                    image = raw.convert("RGB")
                images[row["image"]] = {}
                for mode, im in [
                    ("real", image),
                    ("gray", Image.new("RGB", image.size, (128, 128, 128))),
                ]:
                    ids, data_args = explicit_prefix_ids(model, processor, "In this image,")
                    media = prepare_media_inputs(model, processor, [im], [], data_args)
                    batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
                    with layer_inputs(model, layers, batch.image_mask) as bank:
                        model(
                            input_ids=ids,
                            attention_mask=torch.ones_like(ids),
                            use_cache=False,
                            **media,
                        )
                    images[row["image"]][mode] = bank
                # Check that image rows do not depend on the following object prompt.
                if not audit:
                    ids, data_args = explicit_prefix_ids(model, processor, row["prefix"])
                    media = prepare_media_inputs(model, processor, [image], [], data_args)
                    batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
                    with layer_inputs(model, layers, batch.image_mask) as bank:
                        model(
                            input_ids=ids,
                            attention_mask=torch.ones_like(ids),
                            use_cache=False,
                            **media,
                        )
                    for layer in layers:
                        ref = images[row["image"]]["real"][layer]
                        torch.testing.assert_close(bank[layer], ref, rtol=0, atol=0)
                        audit[layer] = dict(shape=list(ref.shape), prefix_invariant=True)
            if row["prefix"] not in queries:
                ids = processor.tokenizer(
                    row["prefix"], add_special_tokens=False, return_tensors="pt"
                )["input_ids"].to(model.device)
                with layer_inputs(model, layers) as bank:
                    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                queries[row["prefix"]] = bank
            print(index + 1, len(manifest["rows"]), row["image"], flush=True)
    # A query must remain unchanged after intervening multimodal calls.
    first = manifest["rows"][0]["prefix"]
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        ids = processor.tokenizer(first, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].to(model.device)
        with layer_inputs(model, layers) as bank:
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        for layer in layers:
            torch.testing.assert_close(bank[layer], queries[first][layer], atol=0, rtol=0)
    torch.save(dict(images=images, queries=queries), args.output / "states.pt")
    meta = dict(
        complete=True,
        checkpoint=args.checkpoint,
        manifest=manifest,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        image_prefix_audit=audit,
        text_only_repetition_exact=True,
    )
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def extract_external(args):
    """Use mature external encoder+connector rows with identical cached native queries."""
    from attention_bridge_common import prepare_backbone_batch
    from caption_same_fact_diagnostic import explicit_prefix_ids
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from vlm.inference.eval import load_model, prepare_media_inputs
    from vlm.utils import conversation as conversation_lib

    native = json.loads((args.query_cache / "metadata.json").read_text())
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if not native["complete"] or native["manifest_sha256"] != digest:
        raise ValueError("query cache manifest mismatch")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    cached = torch.load(args.query_cache / "states.pt", map_location="cpu", weights_only=True)
    queries = cached["queries"]
    del cached
    manifest = json.loads(args.manifest.read_text())
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    if model.model.vision_model is None or model.config.conversation_version != "plain":
        raise ValueError("requires external encoder-backed plain caption checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    images = {}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        ids, data_args = explicit_prefix_ids(model, processor, "In this image,")
        for row in manifest["rows"]:
            if row["image"] in images:
                continue
            with Image.open(Path(manifest["image_root"]) / row["image"]) as raw:
                image = raw.convert("RGB")
            images[row["image"]] = {}
            for mode, im in [
                ("real", image),
                ("gray", Image.new("RGB", image.size, (128, 128, 128))),
            ]:
                media = prepare_media_inputs(model, processor, [im], [], data_args)
                batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
                patches = batch.inputs_embeds[batch.image_mask].detach().cpu()
                if (
                    patches.ndim != 2
                    or patches.shape[-1] != 1024
                    or not torch.isfinite(patches).all()
                ):
                    raise ValueError("invalid external connector rows")
                # The same mature visual rows at every query depth: not external intermediate layers.
                images[row["image"]][mode] = {layer: patches for layer in manifest["layers"]}
            print(len(images), row["image"], patches.shape, flush=True)
    torch.save(dict(images=images, queries=queries), args.output / "states.pt")
    meta = dict(
        complete=True,
        checkpoint=args.checkpoint,
        manifest=manifest,
        manifest_sha256=digest,
        representation="external encoder plus trained connector, before text decoder",
        query_cache=str(args.query_cache),
        query_checkpoint=native["checkpoint"],
        layers_mean="native text-query depth; external visual rows identical at every depth",
    )
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


class FactProbe(nn.Module):
    def __init__(self, dim, classes, mode="attention", width=64):
        super().__init__()
        self.mode, self.width = mode, width
        self.q = nn.Linear(dim, width, bias=False)
        self.k = nn.Linear(dim, width, bias=False)
        self.v = nn.Linear(dim, width, bias=False)
        self.head = nn.Linear(width, classes)

    def forward(self, query, patches, mask):
        if self.mode == "text":
            return self.head(self.v(query))
        values = self.v(patches)
        if self.mode == "mean":
            weights = mask / mask.sum(-1, keepdim=True)
        else:
            scores = torch.einsum("bd,bnd->bn", self.q(query), self.k(patches)) / self.width**0.5
            weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        return self.head(torch.einsum("bn,bnd->bd", weights, values))


def same_image_other_object(rows):
    """All eligible facts; choose another color on the SAME image, no model filtering."""
    recipients, donors = [], []
    for i, a in enumerate(rows):
        options = [
            j for j, b in enumerate(rows) if a["image"] == b["image"] and a["color"] != b["color"]
        ]
        if options:
            recipients.append(i)
            donors.append(options[0])
    return recipients, donors


def pack(states, rows, layer, mode, device):
    queries = torch.stack([states["queries"][r["prefix"]][layer] for r in rows]).to(device).float()
    tokens = [states["images"][r["image"]][mode][layer] for r in rows]
    length = max(len(x) for x in tokens)
    patches = torch.zeros(len(rows), length, queries.shape[-1], device=device)
    mask = torch.zeros(len(rows), length, device=device, dtype=torch.bool)
    for i, value in enumerate(tokens):
        patches[i, : len(value)] = value.to(device).float()
        mask[i, : len(value)] = True
    # Fixed per-token normalization, no statistics or parameters learned from test.
    return (
        F.layer_norm(queries, (queries.shape[-1],)),
        F.layer_norm(patches, (patches.shape[-1],)),
        mask,
    )


def train_probe(query, patches, mask, labels, splits, mode, seed, classes):
    torch.manual_seed(seed)
    probe = FactProbe(query.shape[-1], classes, mode).to(query.device)
    train, validation = (
        torch.tensor(splits == s, device=query.device) for s in ("train", "validation")
    )
    weights = 1 / torch.bincount(labels[train], minlength=classes).float()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-3)
    best, state, history = None, None, []
    for epoch in range(1, 201):
        probe.train()
        optimizer.zero_grad(set_to_none=True)
        scores = probe(query[train], patches[train], mask[train])
        loss = F.cross_entropy(scores, labels[train], weight=weights)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite probe loss")
        loss.backward()
        optimizer.step()
        if epoch % 5:
            continue
        probe.eval()
        with torch.no_grad():
            val_scores = probe(query[validation], patches[validation], mask[validation])
            val_loss = float(F.cross_entropy(val_scores, labels[validation], weight=weights))
            accuracy = balanced_accuracy(
                labels[validation].cpu().numpy(), val_scores.argmax(-1).cpu().numpy(), classes
            )
        history.append(
            dict(
                epoch=epoch,
                train_loss=float(loss.detach()),
                val_loss=val_loss,
                val_balanced_accuracy=accuracy,
            )
        )
        criterion = (accuracy, -val_loss)
        if best is None or criterion > best["criterion"]:
            best = dict(epoch=epoch, criterion=criterion)
            state = copy.deepcopy(probe.state_dict())
        if epoch - best["epoch"] >= 40:
            break
    probe.load_state_dict(state)
    probe.eval()
    with torch.no_grad():
        train_pred = probe(query[train], patches[train], mask[train]).argmax(-1)
        train_accuracy = balanced_accuracy(
            labels[train].cpu().numpy(), train_pred.cpu().numpy(), classes
        )
    return probe, dict(
        seed=seed,
        best_epoch=best["epoch"],
        history=history,
        train_balanced_accuracy=train_accuracy,
        validation_balanced_accuracy=best["criterion"][0],
        allocated_parameters=sum(p.numel() for p in probe.parameters()),
    )


def fit(args):
    meta = json.loads((args.output / "metadata.json").read_text())
    if not meta["complete"]:
        raise ValueError("incomplete extraction")
    result_path = args.output / f"fit-{args.shard}.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    states = torch.load(args.output / "states.pt", map_location="cpu", weights_only=True)
    rows, colors = meta["manifest"]["rows"], meta["manifest"]["colors"]
    splits = np.array([r["split"] for r in rows])
    test_indices = np.flatnonzero(splits == "test")
    review = json.loads(args.review.read_text())
    if hashlib.sha256(Path(review["manifest"]).read_bytes()).hexdigest() != meta["manifest_sha256"]:
        raise ValueError("review manifest mismatch")
    excluded = {int(i) for i in (*review["uncertain"], *review["contradicted"])}
    confirmed = [i for i in test_indices.tolist() if i not in excluded]
    paired, donors = same_image_other_object([rows[i] for i in confirmed])
    paired = [confirmed[i] for i in paired]
    donors = [confirmed[i] for i in donors]
    image_rows = {rows[i]["image"]: int(i) for i in test_indices}
    image_order = sorted(image_rows)
    np.random.default_rng(92103).shuffle(image_order)
    next_image = dict(zip(image_order, image_order[1:] + image_order[:1], strict=True))
    permuted = [image_rows[next_image[rows[i]["image"]]] for i in test_indices]
    labels = torch.tensor([colors.index(r["color"]) for r in rows], device="cuda")
    result = dict(
        complete=False,
        manifest_sha256=meta["manifest_sha256"],
        test_indices=test_indices.tolist(),
        confirmed_indices=confirmed,
        paired_indices=paired,
        donor_indices=donors,
        permuted_image_indices=permuted,
        fits=[],
    )
    for layer in meta["manifest"]["layers"][args.shard :: 2]:
        for arm, image_mode, mode in [
            ("real_attention", "real", "attention"),
            ("gray_attention", "gray", "attention"),
            ("real_mean", "real", "mean"),
            ("text_only", "gray", "text"),
        ]:
            query, patches, mask = pack(states, rows, layer, image_mode, "cuda")
            for seed in (17, 29, 43):
                model, record = train_probe(
                    query, patches, mask, labels, splits, mode, seed, len(colors)
                )
                with torch.no_grad():
                    pred = model(
                        query[test_indices], patches[test_indices], mask[test_indices]
                    ).argmax(-1)
                    swapped = model(query[donors], patches[paired], mask[paired]).argmax(-1)
                    shuffled = model(query[test_indices], patches[permuted], mask[permuted]).argmax(
                        -1
                    )
                    zero_query = model(
                        torch.zeros_like(query[test_indices]),
                        patches[test_indices],
                        mask[test_indices],
                    ).argmax(-1)
                record.update(
                    layer=layer,
                    arm=arm,
                    test_predictions=pred.cpu().tolist(),
                    swap_query_predictions=swapped.cpu().tolist(),
                    permuted_image_predictions=shuffled.cpu().tolist(),
                    zero_query_predictions=zero_query.cpu().tolist(),
                )
                result["fits"].append(record)
                result_path.write_text(json.dumps(result, indent=2) + "\n")
                print(layer, arm, seed, "complete", flush=True)
                del model
            del query, patches, mask
    result["complete"] = True
    result_path.write_text(json.dumps(result, indent=2) + "\n")


def report(directory):
    meta = json.loads((directory / "metadata.json").read_text())
    shards = [json.loads((directory / f"fit-{i}.json").read_text()) for i in range(2)]
    for shard in shards:
        if not shard["complete"] or shard["manifest_sha256"] != meta["manifest_sha256"]:
            raise ValueError("incomplete or mismatched shard")
    for field in ("test_indices", "confirmed_indices", "paired_indices", "donor_indices"):
        if shards[0][field] != shards[1][field]:
            raise ValueError(f"shard mismatch: {field}")
    rows, colors = meta["manifest"]["rows"], meta["manifest"]["colors"]
    labels = np.array([colors.index(r["color"]) for r in rows])
    test = shards[0]["test_indices"]
    fits = [r for shard in shards for r in shard["fits"]]
    groups = {}
    for r in fits:
        groups.setdefault((r["arm"], r["layer"]), []).append(r)
    layers = meta["manifest"]["layers"]
    arms = ["real_attention", "gray_attention", "real_mean", "text_only"]
    if len(fits) != len(layers) * len(arms) * 3:
        raise ValueError("missing fits")
    for group in groups.values():
        group.sort(key=lambda r: r["seed"])
        if [r["seed"] for r in group] != [17, 29, 43]:
            raise ValueError("missing/duplicate seeds")
    selected = {
        arm: max(
            layers,
            key=lambda layer: np.mean(
                [r["validation_balanced_accuracy"] for r in groups[arm, layer]]
            ),
        )
        for arm in arms
    }
    output = dict(
        manifest_sha256=meta["manifest_sha256"],
        validation_selected_layers=selected,
        subsets={},
        binding={},
    )
    for name, indices in [("all_test", test), ("confirmed", shards[0]["confirmed_indices"])]:
        pos = [test.index(i) for i in indices]
        y = labels[indices]
        images = np.array([rows[i]["image"] for i in indices])
        unique = sorted(set(images))
        counts = np.bincount(y, minlength=len(colors))
        if not np.all(counts):
            raise ValueError("subset missing class")
        macro = 1 / (len(colors) * counts[y])
        rng = np.random.default_rng(20260921)
        weights, rejected = [], 0
        while len(weights) < 2000:
            multiplicity = Counter(rng.choice(unique, len(unique), replace=True))
            w = np.array([multiplicity[im] for im in images], dtype=float)
            totals = np.bincount(y, weights=w, minlength=len(colors))
            if not np.all(totals):
                rejected += 1
                continue
            weights.append(w / (len(colors) * totals[y]))
        weights = np.stack(weights)

        def correctness(arm, layer, key="test_predictions"):
            return (np.array([r[key] for r in groups[arm, layer]])[:, pos] == y).mean(0)

        result = dict(
            facts=len(indices),
            images=len(unique),
            bootstrap_rejections=rejected,
            layers={},
            selected_comparisons={},
        )
        for layer in layers:
            result["layers"][layer] = {}
            for arm in arms:
                group = groups[arm, layer]
                result["layers"][layer][arm] = dict(
                    test_balanced_accuracy=float(correctness(arm, layer) @ macro),
                    zero_query_balanced_accuracy=float(
                        correctness(arm, layer, "zero_query_predictions") @ macro
                    ),
                    train_balanced_accuracy=float(
                        np.mean([r["train_balanced_accuracy"] for r in group])
                    ),
                    validation_balanced_accuracy=float(
                        np.mean([r["validation_balanced_accuracy"] for r in group])
                    ),
                )
                if "permuted_image_predictions" in group[0]:
                    result["layers"][layer][arm]["permuted_image_balanced_accuracy"] = float(
                        correctness(arm, layer, "permuted_image_predictions") @ macro
                    )
        a = correctness("real_attention", selected["real_attention"])
        for arm in arms[1:]:
            b = correctness(arm, selected[arm])
            result["selected_comparisons"][arm] = dict(
                real=float(a @ macro),
                control=float(b @ macro),
                delta_95ci=np.quantile(weights @ (a - b), [0.025, 0.975]).tolist(),
            )
        output["subsets"][name] = result
    paired, donors = (shards[0][key] for key in ("paired_indices", "donor_indices"))
    for arm in arms:
        group = groups[arm, selected[arm]]
        original = np.array([r["test_predictions"] for r in group])[
            :, [test.index(i) for i in paired]
        ]
        swapped = np.array([r["swap_query_predictions"] for r in group])
        a, b = original == labels[paired], swapped == labels[donors]
        output["binding"][arm] = dict(
            directions=len(paired),
            images=len({rows[i]["image"] for i in paired}),
            original_accuracy=float(a.mean()),
            swapped_query_accuracy=float(b.mean()),
            both_correct=float((a & b).mean()),
            prediction_change_rate=float((original != swapped).mean()),
        )
    (directory / "report.json").write_text(json.dumps(output, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["extract", "external", "fit", "report"])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--query-cache", type=Path)
    parser.add_argument("--shard", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    if args.mode == "report":
        report(args.output)
    elif args.mode == "external":
        extract_external(args)
    else:
        extract(args) if args.mode == "extract" else fit(args)


if __name__ == "__main__":
    main()
