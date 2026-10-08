"""Measure and plot where a long caption receives image-specific lexical credit.

``score`` runs ordinary teacher-forced captioning with the correct image and a
deterministic cyclically shuffled image.  For every target token, visual credit
is the exact gold-token log-probability gain

    log p(token | correct image, prefix) - log p(token | shuffled image, prefix).

The command stores image-level summaries rather than millions of raw logits, so
the uncertainty unit remains the image-caption pair.  ``plot`` combines score
shards into one PNG comparing checkpoints.  Neither command updates a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be been being by for from has have in into is it its of on or "
    "that the their there these this those to was were with".split()
)
COLORS = {"corrected-native": "#D8584C", "external": "#1597A5"}


def translucent(color: str, alpha: float) -> str:
    red, green, blue = (int(color[index : index + 2], 16) for index in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split on paragraph breaks and sentence-final punctuation plus whitespace."""
    spans: list[tuple[int, int]] = []
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        boundary = char == "\n"
        if char in ".!?" and index + 1 < len(text) and text[index + 1].isspace():
            boundary = True
        if boundary:
            end = index + 1
            if text[start:end].strip():
                spans.append((start, end))
            index = end
            while index < len(text) and text[index].isspace():
                index += 1
            start = index
            continue
        index += 1
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def span_index(midpoint: float, spans: list[tuple[int, int]]) -> int:
    for index, (start, end) in enumerate(spans):
        if start <= midpoint < end:
            return index
    return len(spans) - 1


def binned_mean(values: np.ndarray, coordinates: np.ndarray, bins: int) -> list[float | None]:
    bucket = np.minimum((coordinates * bins).astype(np.int64), bins - 1)
    result: list[float | None] = []
    for index in range(bins):
        selected = values[bucket == index]
        result.append(float(selected.mean()) if selected.size else None)
    return result


def token_metadata(
    tokenizer: Any,
    reference: str,
    targets: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    encoded = tokenizer(reference, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = [int(value) for value in encoded["input_ids"]]
    offsets = [tuple(int(part) for part in value) for value in encoded["offset_mapping"]]
    # The plain caption template appends a newline. Depending on the final
    # character, that newline either merges into the final reference token or
    # becomes one additional target. Offsets are trustworthy when all targets
    # backed by reference text align; the template-only terminal is anchored at
    # the end of the reference below.
    if len(targets) == len(token_ids):
        comparable = max(0, len(targets) - 1)
    elif len(targets) == len(token_ids) + 1:
        comparable = len(token_ids)
    else:
        comparable = -1
    aligned = comparable >= 0 and token_ids[:comparable] == targets[:comparable]
    terminal_match = bool(
        targets and len(token_ids) >= len(targets) and token_ids[len(targets) - 1] == targets[-1]
    )
    if len(offsets) < len(targets):
        terminal = (len(reference), len(reference))
        offsets.extend([terminal] * (len(targets) - len(offsets)))
    spans = sentence_spans(reference)
    sentence_tokens: dict[int, list[int]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    denominator = max(1, len(targets) - 1)
    for index, target in enumerate(targets):
        start, end = offsets[index]
        midpoint = (start + end) / 2
        sentence = span_index(midpoint, spans)
        sentence_tokens[sentence].append(index)
        rows.append(
            {
                "target_id": target,
                "text": tokenizer.decode([target]),
                "offset": [start, end],
                "caption_position": index / denominator,
                "sentence": sentence,
            }
        )
    for indexes in sentence_tokens.values():
        local_denominator = max(1, len(indexes) - 1)
        for local_index, token_index in enumerate(indexes):
            rows[token_index]["sentence_position"] = local_index / local_denominator
    return rows, {
        "exact_reference_token_alignment": aligned,
        "terminal_token_match": terminal_match,
        "reference_tokens": len(token_ids),
        "scored_tokens": len(targets),
        "sentences": len(spans),
    }


def word_rows(
    reference: str,
    metadata: list[dict[str, Any]],
    gains: np.ndarray,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result = []
    sentence_first_content: set[int] = set()
    for match in WORD_RE.finditer(reference):
        normalized = match.group().casefold()
        if normalized in STOPWORDS:
            continue
        indexes = [
            index
            for index, row in enumerate(metadata)
            if row["offset"][1] > match.start() and row["offset"][0] < match.end()
        ]
        if not indexes:
            continue
        sentence = int(metadata[indexes[0]]["sentence"])
        if sentence not in sentence_first_content:
            category = "sentence opener"
            sentence_first_content.add(sentence)
        elif normalized not in seen:
            category = "first mention"
        else:
            category = "repeated mention"
        result.append(
            {
                "word": match.group(),
                "category": category,
                "gain": float(gains[indexes].sum()),
            }
        )
        seen.add(normalized)
    return result


def score_condition(
    model: Any,
    processor: Any,
    image: Any,
    input_ids: Any,
    labels: Any,
    data_args: Any,
    logit_chunk_size: int,
) -> tuple[list[int], np.ndarray]:
    import torch
    import torch.nn.functional as torch_functional
    from attention_bridge_common import prepare_backbone_batch
    from caption_gradient_geometry import run_backbone

    from vlm.inference.eval import prepare_media_inputs

    media = prepare_media_inputs(model, processor, [image], [], data_args)
    batch = prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        labels,
        media,
    )
    if batch.labels is None:
        raise RuntimeError("multimodal splice dropped caption labels")
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    shifted = torch_functional.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted[0].ne(ignore_index) & batch.valid_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    targets = shifted[0, positions]
    with torch.inference_mode():
        hidden = run_backbone(model, batch)[0, positions]
        losses = []
        for start in range(0, hidden.shape[0], logit_chunk_size):
            stop = min(hidden.shape[0], start + logit_chunk_size)
            logits = model.lm_head(hidden[start:stop]).float()
            losses.append(
                torch_functional.cross_entropy(logits, targets[start:stop], reduction="none")
            )
    return targets.cpu().tolist(), torch.cat(losses).float().cpu().numpy()


def score(args: argparse.Namespace) -> None:
    import torch
    from caption_gradient_geometry import reference_inputs
    from PIL import Image

    from vlm.inference.eval import load_model, resolve_conv_mode
    from vlm.utils import conversation as conversation_lib

    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"]
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require 0 <= shard-index < num-shards")
    selected_indexes = list(range(args.shard_index, len(samples), args.num_shards))
    if not selected_indexes:
        raise ValueError("score shard selected no samples")

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if conv_mode != "plain":
        raise ValueError(f"expected a plain caption checkpoint, got {conv_mode!r}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[conv_mode]
    model.eval()
    model.config.loss_chunk_size = 0
    rows = []
    alignment_failures = 0
    for completed, sample_index in enumerate(selected_indexes, 1):
        sample = samples[sample_index]
        donor = samples[(sample_index + 1) % len(samples)]
        with Image.open(args.eval_set_dir / sample["image"]) as handle:
            correct = handle.convert("RGB")
        with Image.open(args.eval_set_dir / donor["image"]) as handle:
            shuffled = handle.convert("RGB").resize(correct.size, Image.Resampling.BICUBIC)
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        targets, correct_nll = score_condition(
            model,
            processor,
            correct,
            input_ids,
            labels,
            data_args,
            args.logit_chunk_size,
        )
        shuffled_targets, shuffled_nll = score_condition(
            model,
            processor,
            shuffled,
            input_ids,
            labels,
            data_args,
            args.logit_chunk_size,
        )
        if targets != shuffled_targets:
            raise RuntimeError(f"{sample['key']}: targets changed under image shuffle")
        gains = shuffled_nll - correct_nll
        metadata, alignment = token_metadata(processor.tokenizer, sample["reference"], targets)
        alignment_failures += int(not alignment["exact_reference_token_alignment"])
        position = np.asarray([row["caption_position"] for row in metadata])
        sentence_position = np.asarray([row["sentence_position"] for row in metadata])
        words = word_rows(sample["reference"], metadata, gains)
        categories = {}
        for category in ("sentence opener", "first mention", "repeated mention"):
            values = [row["gain"] for row in words if row["category"] == category]
            categories[category] = {
                "count": len(values),
                "mean": float(np.mean(values)) if values else None,
            }
        row = {
            "sample_index": sample_index,
            "key": str(sample["key"]),
            "donor_key": str(donor["key"]),
            "target_tokens": len(targets),
            "mean_correct_nll": float(correct_nll.mean()),
            "mean_shuffled_nll": float(shuffled_nll.mean()),
            "mean_visual_credit": float(gains.mean()),
            "positive_token_fraction": float((gains > 0).mean()),
            "position_bins": binned_mean(gains, position, args.position_bins),
            "sentence_position_bins": binned_mean(
                gains, sentence_position, args.sentence_position_bins
            ),
            "word_categories": categories,
            "alignment": alignment,
        }
        if sample_index == args.exemplar_index:
            row["exemplar_tokens"] = [
                {**token, "visual_credit": float(gain)}
                for token, gain in zip(metadata, gains, strict=True)
            ]
        if args.save_token_scores:
            if not alignment["exact_reference_token_alignment"]:
                raise ValueError(f"{sample['key']}: cannot annotate unaligned target tokens")
            row["tokens"] = [
                {**token, "correct_nll": float(real), "shuffled_nll": float(negative)}
                for token, real, negative in zip(metadata, correct_nll, shuffled_nll, strict=True)
            ]
        rows.append(row)
        if completed == 1 or completed % 25 == 0 or completed == len(selected_indexes):
            print(
                f"[{completed}/{len(selected_indexes)}] {args.label} key={sample['key']} "
                f"tokens={len(targets)} gain={gains.mean():+.5f}",
                flush=True,
            )
        del input_ids, labels

    config_path = args.checkpoint / "config.json"
    result = {
        "schema_version": 1,
        "metric": "gold-token log p(correct image) - log p(cyclic shuffled image)",
        "label": args.label,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_config_sha256": sha256(config_path),
        "manifest": str((args.eval_set_dir / "manifest.json").resolve()),
        "manifest_sha256": sha256(args.eval_set_dir / "manifest.json"),
        "selection": {
            "total_samples": len(samples),
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "selected_samples": len(rows),
            "sample_indexes": selected_indexes,
            "cyclic_shuffle": "next sample in complete manifest order, resized to target RGB geometry",
        },
        "aggregation": {
            "position_bins": args.position_bins,
            "sentence_position_bins": args.sentence_position_bins,
            "image_pair_is_uncertainty_unit": True,
            "word_gain": "sum of subtoken gains",
        },
        "alignment_failures": alignment_failures,
        "model_info": model_info,
        "rows": rows,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"output={args.output}", flush=True)


def bootstrap_curve(
    values: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    means, lows, highs = [], [], []
    for column in range(values.shape[1]):
        finite = values[:, column][np.isfinite(values[:, column])]
        means.append(float(finite.mean()) if finite.size else np.nan)
        if not finite.size:
            lows.append(np.nan)
            highs.append(np.nan)
            continue
        sampled = rng.choice(finite, size=(draws, finite.size), replace=True).mean(axis=1)
        low, high = np.quantile(sampled, [0.025, 0.975])
        lows.append(float(low))
        highs.append(float(high))
    return np.asarray(means), np.asarray(lows), np.asarray(highs)


def load_score_shards(spec: str) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    label, pattern = spec.split("=", 1)
    paths = (
        sorted(Path().glob(pattern))
        if not Path(pattern).is_absolute()
        else sorted(Path(pattern).parent.glob(Path(pattern).name))
    )
    if not paths:
        raise FileNotFoundError(f"no score shards match {pattern}")
    payloads = [json.loads(path.read_text()) for path in paths]
    if any(payload["label"] != label for payload in payloads):
        raise ValueError(f"score label mismatch for {label}")
    manifests = {payload["manifest_sha256"] for payload in payloads}
    checkpoints = {payload["checkpoint"] for payload in payloads}
    if len(manifests) != 1 or len(checkpoints) != 1:
        raise ValueError(f"inconsistent score shards for {label}")
    rows = sorted(
        (row for payload in payloads for row in payload["rows"]),
        key=lambda row: row["sample_index"],
    )
    expected = int(payloads[0]["selection"]["total_samples"])
    if [row["sample_index"] for row in rows] != list(range(expected)):
        raise ValueError(f"{label}: score shards do not cover every manifest sample exactly once")
    return label, rows, payloads[0]


def plot(args: argparse.Namespace) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    models = dict(
        (label, (rows, provenance))
        for label, rows, provenance in map(load_score_shards, args.input)
    )
    if len(models) != 2:
        raise ValueError("plot expects exactly two model inputs")
    keys = [row["key"] for row in next(iter(models.values()))[0]]
    if any([row["key"] for row in rows] != keys for rows, _ in models.values()):
        raise ValueError("models do not contain the same ordered image-caption pairs")

    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"colspan": 2}, None], [{}, {}]],
        vertical_spacing=0.20,
        horizontal_spacing=0.12,
        subplot_titles=(
            "Where does the correct image improve the next-token prediction?",
            "Does visual credit reset at each sentence?",
            "Which words receive visual credit?",
        ),
    )
    combined: dict[str, Any] = {
        "schema_version": 1,
        "metric": "gold-token log p(correct image) - log p(cyclic shuffled image)",
        "models": {},
    }
    for model_index, (label, (rows, provenance)) in enumerate(models.items()):
        color = COLORS.get(label, ("#D8584C", "#1597A5")[model_index])
        position = np.asarray(
            [[np.nan if value is None else value for value in row["position_bins"]] for row in rows]
        )
        sentence = np.asarray(
            [
                [np.nan if value is None else value for value in row["sentence_position_bins"]]
                for row in rows
            ]
        )
        position_summary = bootstrap_curve(
            position, draws=args.bootstrap_draws, seed=args.bootstrap_seed + model_index
        )
        sentence_summary = bootstrap_curve(
            sentence, draws=args.bootstrap_draws, seed=args.bootstrap_seed + 10 + model_index
        )
        for column, (summary, title) in enumerate(
            ((position_summary, "caption"), (sentence_summary, "sentence")), start=1
        ):
            means, lows, highs = summary
            x = (np.arange(means.size) + 0.5) / means.size * 100
            row_index, col_index = (1, 1) if column == 1 else (2, 1)
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate((x, x[::-1])),
                    y=np.concatenate((highs, lows[::-1])),
                    fill="toself",
                    fillcolor=translucent(color, 0.15),
                    line={"width": 0},
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=label,
                ),
                row=row_index,
                col=col_index,
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=means,
                    mode="lines",
                    name=label,
                    legendgroup=label,
                    showlegend=column == 1,
                    line={"color": color, "width": 4},
                    hovertemplate=f"{label}<br>{title} position=%{{x:.0f}}%<br>gain=%{{y:+.3f}} nats<extra></extra>",
                ),
                row=row_index,
                col=col_index,
            )

        categories = ("sentence opener", "first mention", "repeated mention")
        category_values = []
        category_low = []
        category_high = []
        rng = np.random.default_rng(args.bootstrap_seed + 20 + model_index)
        for category in categories:
            values = np.asarray(
                [
                    row["word_categories"][category]["mean"]
                    for row in rows
                    if row["word_categories"][category]["mean"] is not None
                ],
                dtype=np.float64,
            )
            sampled = rng.choice(
                values, size=(args.bootstrap_draws, values.size), replace=True
            ).mean(1)
            low, high = np.quantile(sampled, [0.025, 0.975])
            category_values.append(float(values.mean()))
            category_low.append(float(low))
            category_high.append(float(high))
        means = np.asarray(category_values)
        fig.add_trace(
            go.Scatter(
                x=list(categories),
                y=means,
                mode="markers+lines",
                name=label,
                legendgroup=label,
                showlegend=False,
                marker={"color": color, "size": 13, "line": {"color": "white", "width": 1}},
                line={"color": color, "width": 2},
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": np.asarray(category_high) - means,
                    "arrayminus": means - np.asarray(category_low),
                    "thickness": 2,
                    "width": 7,
                },
                hovertemplate=f"{label}<br>%{{x}}<br>word gain=%{{y:+.3f}} nats<extra></extra>",
            ),
            row=2,
            col=2,
        )
        combined["models"][label] = {
            "checkpoint": provenance["checkpoint"],
            "checkpoint_config_sha256": provenance["checkpoint_config_sha256"],
            "manifest_sha256": provenance["manifest_sha256"],
            "samples": len(rows),
            "alignment_failures": sum(
                int(not row["alignment"]["exact_reference_token_alignment"]) for row in rows
            ),
            "mean_caption_tokens": float(np.mean([row["target_tokens"] for row in rows])),
            "mean_visual_credit": float(np.mean([row["mean_visual_credit"] for row in rows])),
            "positive_token_fraction": float(
                np.mean([row["positive_token_fraction"] for row in rows])
            ),
            "position": {
                "mean": position_summary[0].tolist(),
                "ci95_low": position_summary[1].tolist(),
                "ci95_high": position_summary[2].tolist(),
            },
            "sentence_position": {
                "mean": sentence_summary[0].tolist(),
                "ci95_low": sentence_summary[1].tolist(),
                "ci95_high": sentence_summary[2].tolist(),
            },
            "word_categories": {
                category: {
                    "mean": category_values[index],
                    "ci95_low": category_low[index],
                    "ci95_high": category_high[index],
                }
                for index, category in enumerate(categories)
            },
        }

    fig.add_hline(y=0, line={"color": "#777", "width": 1.5, "dash": "dot"}, row=1, col=1)
    fig.add_hline(y=0, line={"color": "#777", "width": 1.5, "dash": "dot"}, row=2, col=1)
    fig.add_hline(y=0, line={"color": "#777", "width": 1.5, "dash": "dot"}, row=2, col=2)
    fig.update_xaxes(title_text="Position in complete caption (%)", ticksuffix="%", row=1, col=1)
    fig.update_xaxes(title_text="Position within each sentence (%)", ticksuffix="%", row=2, col=1)
    fig.update_xaxes(title_text="Word role in the original caption", row=2, col=2)
    fig.update_yaxes(title_text="Correct-image log-prob gain (nats/token)", row=1, col=1)
    fig.update_yaxes(title_text="Gain (nats/token)", row=2, col=1)
    fig.update_yaxes(title_text="Gain (nats/word)", row=2, col=2)
    fig.update_layout(
        template="none",
        width=2400,
        height=1500,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 150, "r": 80, "t": 180, "b": 130},
        title={
            "text": (
                "Visual credit across long captions"
                "<br><sup>Positive means the correct image raises the ground-truth token probability; "
                "ribbons/error bars are paired-image bootstrap 95% CIs</sup>"
            ),
            "x": 0.03,
            "font": {"size": 34},
        },
        font={"family": "Arial, Helvetica, sans-serif", "size": 19, "color": "#17212B"},
        legend={
            "orientation": "h",
            "x": 0.03,
            "y": 1.04,
            "font": {"size": 21},
            "bgcolor": "rgba(255,255,255,0.85)",
        },
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor="#17212B",
        linewidth=2,
        ticks="outside",
        ticklen=7,
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E5E9EC",
        showline=True,
        linecolor="#17212B",
        linewidth=2,
        ticks="outside",
        ticklen=7,
        zeroline=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(args.output, width=2400, height=1500, scale=1)
    args.data_output.write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n")
    print(f"figure={args.output}\ndata={args.data_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("--checkpoint", type=Path, required=True)
    score_parser.add_argument("--label", required=True)
    score_parser.add_argument("--eval-set-dir", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True)
    score_parser.add_argument("--num-shards", type=int, default=1)
    score_parser.add_argument("--shard-index", type=int, default=0)
    score_parser.add_argument("--position-bins", type=int, default=40)
    score_parser.add_argument("--sentence-position-bins", type=int, default=20)
    score_parser.add_argument("--logit-chunk-size", type=int, default=64)
    score_parser.add_argument("--exemplar-index", type=int, default=0)
    score_parser.add_argument("--save-token-scores", action="store_true")
    score_parser.set_defaults(function=score)

    plot_parser = subparsers.add_parser("plot")
    plot_parser.add_argument("--input", action="append", required=True, metavar="LABEL=GLOB")
    plot_parser.add_argument("--output", type=Path, required=True)
    plot_parser.add_argument("--data-output", type=Path, required=True)
    plot_parser.add_argument("--bootstrap-draws", type=int, default=2000)
    plot_parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    plot_parser.set_defaults(function=plot)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
