"""Test whether ARM-C caption failure is caused by free-running prefix drift.

The integrated visual-FFN model and the successful ARM-C-encoder VLM receive
the same image and exactly the same caption prefix.  We compare their next-token
distributions and all-layer attention-input states under three trajectories:

* the dataset reference (the ordinary teacher-forced training trajectory),
* the integrated student's greedy caption, and
* the encoder teacher's greedy caption.

One causal full-sequence pass is equivalent to evaluating every prefix
separately, so the diagnostic does not need a slow token-by-token no-cache
loop.  No weights are changed.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import (
    PreparedBackboneBatch,
    prepare_backbone_batch,
    run_prepared_backbone,
)
from PIL import Image
from torch import Tensor

from vlm.data.dataset import preprocess, tokenizer_multimodal_token
from vlm.inference.eval import (
    _data_args_from_config,
    build_prompt,
    load_model,
    prepare_media_inputs,
)
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--integrated-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-prefix-tokens", type=int, default=32)
    return parser.parse_args()


class AttentionInputCapture:
    """Capture the normalized vector that directly enters each self-attention."""

    def __init__(self, model: Any) -> None:
        self.layers: list[Tensor | None] = [None] * len(model.model.layers)
        self.handles = [
            layer.self_attn.register_forward_pre_hook(self._hook(index), with_kwargs=True)
            for index, layer in enumerate(model.model.layers)
        ]

    def _hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("self-attention did not receive hidden_states")
            self.layers[index] = hidden.detach()

        return hook

    def begin(self, _batch: PreparedBackboneBatch) -> None:
        self.layers = [None] * len(self.layers)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def exact_reference_tokens(
    model: Any,
    processor: Any,
    reference: str,
    max_tokens: int,
) -> tuple[Tensor, Tensor]:
    data_args = _data_args_from_config(model.config)
    encoded = preprocess(
        [
            [
                {"from": "human", "value": data_args.image_token},
                {"from": "gpt", "value": reference},
            ]
        ],
        processor.tokenizer,
        data_args,
        has_image=True,
    )
    input_ids = encoded["input_ids"][0]
    labels = encoded["labels"][0]
    target_positions = labels.ne(data_args.ignore_index).nonzero(as_tuple=True)[0]
    if target_positions.numel() == 0:
        raise ValueError("reference caption produced no supervised tokens")
    stop = int(target_positions[min(max_tokens, target_positions.numel()) - 1]) + 1
    return input_ids[:stop].unsqueeze(0), labels[:stop].unsqueeze(0)


def plain_prompt_ids(model: Any, processor: Any) -> Tensor:
    data_args = _data_args_from_config(model.config)
    prompt = build_prompt("plain", data_args.image_token, data_args)
    return tokenizer_multimodal_token(
        prompt,
        processor.tokenizer,
        data_args,
        return_tensors="pt",
    ).unsqueeze(0)


def greedy_tokens(
    model: Any,
    processor: Any,
    image: Image.Image,
    max_tokens: int,
) -> Tensor:
    input_ids = plain_prompt_ids(model, processor).to(model.device)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    media = prepare_media_inputs(
        model,
        processor,
        [image],
        [],
        _data_args_from_config(model.config),
    )
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,
            max_new_tokens=max_tokens,
            use_cache=True,
            stop_strings=["\n"],
            tokenizer=tokenizer,
            **media,
        )
    if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] == 0:
        raise RuntimeError(f"generation returned unexpected shape {tuple(output.shape)}")
    # This VLM generates from spliced inputs_embeds, so HF returns new IDs only.
    if bool(output.lt(0).any()):
        raise RuntimeError("generated IDs unexpectedly contain a multimodal sentinel")
    return output.cpu()


def generated_prefix_inputs(
    model: Any,
    processor: Any,
    token_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    prompt = plain_prompt_ids(model, processor)
    input_ids = torch.cat((prompt, token_ids.cpu()), dim=1)
    labels = input_ids.clone()
    labels[:, : prompt.shape[1]] = int(getattr(model.config, "ignore_index", -100))
    return input_ids, labels


def prepare_batch(
    model: Any,
    processor: Any,
    image: Image.Image,
    input_ids: Tensor,
    labels: Tensor,
) -> PreparedBackboneBatch:
    input_ids = input_ids.to(model.device)
    labels = labels.to(model.device)
    media = prepare_media_inputs(
        model,
        processor,
        [image],
        [],
        _data_args_from_config(model.config),
    )
    return prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        labels,
        media,
    )


def run_model(
    model: Any,
    batch: PreparedBackboneBatch,
    capture: AttentionInputCapture,
) -> tuple[Tensor, list[Tensor]]:
    with torch.inference_mode():
        output = run_prepared_backbone(model, batch, capture)
    layers = []
    for index, hidden in enumerate(capture.layers, start=1):
        if hidden is None:
            raise RuntimeError(f"did not capture attention input at layer {index}")
        layers.append(hidden)
    return output.last_hidden_state.detach(), layers


def prediction_positions(batch: PreparedBackboneBatch, ignore_index: int) -> tuple[Tensor, Tensor]:
    if batch.labels is None:
        raise ValueError("trajectory analysis requires labels")
    shifted = F.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted[0].ne(ignore_index) & batch.valid_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    return positions, shifted[0, positions]


def validate_geometry(
    encoder: PreparedBackboneBatch,
    integrated: PreparedBackboneBatch,
) -> None:
    for name in ("attention_mask", "labels", "image_block_ids"):
        left = getattr(encoder, name)
        right = getattr(integrated, name)
        if left is None or right is None:
            if left is not right:
                raise ValueError(f"{name} exists in only one model")
            continue
        if left.shape != right.shape or not torch.equal(left.cpu(), right.cpu()):
            raise ValueError(f"encoder/integrated {name} geometry differs")


def token_text(tokenizer: Any, token_id: int) -> str:
    return tokenizer.decode([token_id], skip_special_tokens=False).replace("\n", "\\n")


def compare_trajectory(
    *,
    key: str,
    regime: str,
    encoder_model: Any,
    integrated_model: Any,
    tokenizer: Any,
    encoder_batch: PreparedBackboneBatch,
    integrated_batch: PreparedBackboneBatch,
    encoder_capture: AttentionInputCapture,
    integrated_capture: AttentionInputCapture,
) -> list[dict[str, Any]]:
    validate_geometry(encoder_batch, integrated_batch)
    encoder_final, encoder_layers = run_model(encoder_model, encoder_batch, encoder_capture)
    integrated_final, integrated_layers = run_model(
        integrated_model, integrated_batch, integrated_capture
    )
    ignore_index = int(getattr(integrated_model.config, "ignore_index", -100))
    positions, targets = prediction_positions(integrated_batch, ignore_index)
    encoder_positions, encoder_targets = prediction_positions(encoder_batch, ignore_index)
    if not torch.equal(positions.cpu(), encoder_positions.cpu()) or not torch.equal(
        targets.cpu(), encoder_targets.cpu()
    ):
        raise ValueError("encoder/integrated prediction positions differ")

    with torch.inference_mode():
        encoder_logits = encoder_model.lm_head(encoder_final[0, positions]).float()
        integrated_logits = integrated_model.lm_head(integrated_final[0, positions]).float()
        encoder_logp = F.log_softmax(encoder_logits, dim=-1)
        integrated_logp = F.log_softmax(integrated_logits, dim=-1)
        encoder_p = encoder_logp.exp()
        kl = (encoder_p * (encoder_logp - integrated_logp)).sum(dim=-1)
        encoder_top = encoder_logits.argmax(dim=-1)
        integrated_top = integrated_logits.argmax(dim=-1)
        target_index = targets[:, None]
        encoder_target_nll = -encoder_logp.gather(1, target_index).squeeze(1)
        integrated_target_nll = -integrated_logp.gather(1, target_index).squeeze(1)

    layer_cosines = []
    layer_integrated_rms = []
    layer_encoder_rms = []
    for encoder_hidden, integrated_hidden in zip(encoder_layers, integrated_layers, strict=True):
        encoder_rows = encoder_hidden[0, positions].float()
        integrated_rows = integrated_hidden[0, positions].float()
        layer_cosines.append(F.cosine_similarity(encoder_rows, integrated_rows, dim=-1))
        layer_encoder_rms.append(
            torch.linalg.vector_norm(encoder_rows, dim=-1) / encoder_rows.shape[-1] ** 0.5
        )
        layer_integrated_rms.append(
            torch.linalg.vector_norm(integrated_rows, dim=-1) / integrated_rows.shape[-1] ** 0.5
        )
    cosine_by_token = torch.stack(layer_cosines, dim=1)
    encoder_rms_by_token = torch.stack(layer_encoder_rms, dim=1)
    integrated_rms_by_token = torch.stack(layer_integrated_rms, dim=1)

    rows = []
    for index in range(positions.numel()):
        target = int(targets[index])
        teacher_top = int(encoder_top[index])
        student_top = int(integrated_top[index])
        rows.append(
            {
                "key": key,
                "regime": regime,
                "token_index": index,
                "target_id": target,
                "target_text": token_text(tokenizer, target),
                "teacher_top_id": teacher_top,
                "teacher_top_text": token_text(tokenizer, teacher_top),
                "student_top_id": student_top,
                "student_top_text": token_text(tokenizer, student_top),
                "teacher_student_kl": float(kl[index]),
                "teacher_target_nll": float(encoder_target_nll[index]),
                "student_target_nll": float(integrated_target_nll[index]),
                "top1_agreement": float(teacher_top == student_top),
                "attention_input_cosine_by_layer": cosine_by_token[index].cpu().tolist(),
                "attention_input_rms_teacher_by_layer": encoder_rms_by_token[index].cpu().tolist(),
                "attention_input_rms_student_by_layer": integrated_rms_by_token[index]
                .cpu()
                .tolist(),
            }
        )
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(token_rows: list[dict[str, Any]], depth: int) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for regime in ("ground_truth", "student_greedy", "teacher_greedy"):
        selected = [row for row in token_rows if row["regime"] == regime]
        if not selected:
            continue
        first_8 = [row for row in selected if row["token_index"] < 8]
        after_8 = [row for row in selected if row["token_index"] >= 8]

        def aggregate(rows: list[dict[str, Any]]) -> dict[str, float | int]:
            if not rows:
                return {"num_tokens": 0}
            return {
                "num_tokens": len(rows),
                "teacher_student_kl": mean([row["teacher_student_kl"] for row in rows]),
                "top1_agreement": mean([row["top1_agreement"] for row in rows]),
                "teacher_target_nll": mean([row["teacher_target_nll"] for row in rows]),
                "student_target_nll": mean([row["student_target_nll"] for row in rows]),
            }

        summary[regime] = {
            "all": aggregate(selected),
            "first_8": aggregate(first_8),
            "after_8": aggregate(after_8),
            "attention_input_cosine_by_layer": [
                mean([row["attention_input_cosine_by_layer"][layer] for row in selected])
                for layer in range(depth)
            ],
            "attention_input_cosine_first_8_by_layer": [
                mean([row["attention_input_cosine_by_layer"][layer] for row in first_8])
                for layer in range(depth)
            ],
        }
    if "ground_truth" in summary and "student_greedy" in summary:
        summary["student_prefix_minus_ground_truth"] = {
            "teacher_student_kl": summary["student_greedy"]["all"]["teacher_student_kl"]
            - summary["ground_truth"]["all"]["teacher_student_kl"],
            "top1_agreement": summary["student_greedy"]["all"]["top1_agreement"]
            - summary["ground_truth"]["all"]["top1_agreement"],
            "attention_input_cosine_by_layer": [
                student - ground_truth
                for student, ground_truth in zip(
                    summary["student_greedy"]["attention_input_cosine_by_layer"],
                    summary["ground_truth"]["attention_input_cosine_by_layer"],
                    strict=True,
                )
            ],
        }
    return summary


def write_html(
    sample_rows: list[dict[str, Any]],
    token_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    path: Path,
) -> None:
    metric_rows = []
    for regime in ("ground_truth", "student_greedy", "teacher_greedy"):
        metrics = summary[regime]["all"]
        metric_rows.append(
            "<tr>"
            f"<td>{html.escape(regime)}</td>"
            f"<td>{metrics['num_tokens']}</td>"
            f"<td>{metrics['teacher_student_kl']:.4f}</td>"
            f"<td>{metrics['top1_agreement']:.3f}</td>"
            f"<td>{metrics['teacher_target_nll']:.4f}</td>"
            f"<td>{metrics['student_target_nll']:.4f}</td>"
            "</tr>"
        )
    cards = []
    for sample in sample_rows:
        preview = [
            row
            for row in token_rows
            if row["key"] == sample["key"] and row["regime"] == "student_greedy"
        ][:16]
        token_table = "".join(
            "<tr>"
            f"<td>{row['token_index']}</td>"
            f"<td>{html.escape(row['target_text'])}</td>"
            f"<td>{html.escape(row['teacher_top_text'])}</td>"
            f"<td>{html.escape(row['student_top_text'])}</td>"
            f"<td>{row['teacher_student_kl']:.3f}</td>"
            f"<td>{row['top1_agreement']:.0f}</td>"
            "</tr>"
            for row in preview
        )
        cards.append(
            f"""
<article>
  <h2>{html.escape(sample["key"])}</h2>
  <img src="images/{html.escape(sample["image"])}" loading="lazy">
  <p><b>Reference:</b> {html.escape(sample["reference"])}</p>
  <p><b>Integrated student:</b> {html.escape(sample["student_caption"] or "<EMPTY>")}</p>
  <p><b>Encoder teacher:</b> {html.escape(sample["teacher_caption"] or "<EMPTY>")}</p>
  <table><thead><tr><th>Step</th><th>Student-prefix token</th><th>Teacher top</th>
  <th>Student top</th><th>KL(T∥S)</th><th>Top-1 same</th></tr></thead>
  <tbody>{token_table}</tbody></table>
</article>"""
        )
    path.write_text(
        """<!doctype html><meta charset="utf-8"><title>ARM-C prefix trajectory diagnostic</title>
<style>body{font:15px system-ui;max-width:1200px;margin:auto;padding:24px}article{border-top:1px solid #aaa;padding:20px 0}img{max-width:520px;max-height:380px}p{white-space:pre-wrap;line-height:1.45}table{border-collapse:collapse;margin:14px 0}th,td{border:1px solid #bbb;padding:6px 9px;text-align:right}th:first-child,td:first-child{text-align:left}pre{background:#eee;padding:12px;overflow:auto}</style>
<h1>ARM-C caption prefix-trajectory diagnostic</h1>
<p>Both models receive the same image and same prefix. KL is encoder-teacher ∥ integrated-student.</p>
<table><thead><tr><th>Prefix trajectory</th><th>Tokens</th><th>KL(T∥S)</th><th>Top-1 agreement</th><th>Teacher target NLL</th><th>Student target NLL</th></tr></thead><tbody>"""
        + "".join(metric_rows)
        + "</tbody></table><pre>"
        + html.escape(json.dumps(summary.get("student_prefix_minus_ground_truth", {}), indent=2))
        + "</pre>"
        + "".join(cards),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.max_samples < 1 or args.max_prefix_tokens < 8:
        raise ValueError("max-samples must be positive and max-prefix-tokens at least 8")
    for checkpoint in (args.encoder_checkpoint, args.integrated_checkpoint):
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = args.output_dir / "images"
    image_dir.mkdir(exist_ok=True)

    encoder, encoder_processor, encoder_info = load_model(str(args.encoder_checkpoint), bf16=True)
    integrated, integrated_processor, integrated_info = load_model(
        str(args.integrated_checkpoint), bf16=True
    )
    for name, model in (("encoder", encoder), ("integrated", integrated)):
        if str(getattr(model.config, "conversation_version", "")) != "plain":
            raise ValueError(f"{name} checkpoint is not a plain-caption model")
        # Compare identical geometry even though the older external-encoder
        # checkpoint predates serialization of the masked caption-read row.
        model.config.plain_caption_read_token = True
        model.config.loss_chunk_size = 0
    if len(encoder.model.layers) != len(integrated.model.layers):
        raise ValueError("trajectory comparison requires equal decoder depth")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    encoder_capture = AttentionInputCapture(encoder)
    integrated_capture = AttentionInputCapture(integrated)

    sample_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    try:
        for sample_index, sample in enumerate(samples, start=1):
            source = args.eval_set_dir / sample["image"]
            shutil.copy2(source, image_dir / Path(sample["image"]).name)
            with Image.open(source) as opened:
                image = opened.convert("RGB")

            student_tokens = greedy_tokens(
                integrated, integrated_processor, image, args.max_prefix_tokens
            )
            teacher_tokens = greedy_tokens(
                encoder, encoder_processor, image, args.max_prefix_tokens
            )
            student_caption = (
                integrated_processor.tokenizer.decode(student_tokens[0], skip_special_tokens=True)
                .split("\n")[0]
                .strip()
            )
            teacher_caption = (
                encoder_processor.tokenizer.decode(teacher_tokens[0], skip_special_tokens=True)
                .split("\n")[0]
                .strip()
            )

            regimes: dict[str, tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]] = {}
            encoder_reference = exact_reference_tokens(
                encoder,
                encoder_processor,
                sample["reference"],
                args.max_prefix_tokens,
            )
            integrated_reference = exact_reference_tokens(
                integrated,
                integrated_processor,
                sample["reference"],
                args.max_prefix_tokens,
            )
            regimes["ground_truth"] = (encoder_reference, integrated_reference)
            regimes["student_greedy"] = (
                generated_prefix_inputs(encoder, encoder_processor, student_tokens),
                generated_prefix_inputs(integrated, integrated_processor, student_tokens),
            )
            regimes["teacher_greedy"] = (
                generated_prefix_inputs(encoder, encoder_processor, teacher_tokens),
                generated_prefix_inputs(integrated, integrated_processor, teacher_tokens),
            )

            for regime, (encoder_inputs, integrated_inputs) in regimes.items():
                if not torch.equal(encoder_inputs[0], integrated_inputs[0]) or not torch.equal(
                    encoder_inputs[1], integrated_inputs[1]
                ):
                    raise ValueError(f"tokenization differs between models for {regime}")
                encoder_batch = prepare_batch(encoder, encoder_processor, image, *encoder_inputs)
                integrated_batch = prepare_batch(
                    integrated, integrated_processor, image, *integrated_inputs
                )
                token_rows.extend(
                    compare_trajectory(
                        key=sample["key"],
                        regime=regime,
                        encoder_model=encoder,
                        integrated_model=integrated,
                        tokenizer=integrated_processor.tokenizer,
                        encoder_batch=encoder_batch,
                        integrated_batch=integrated_batch,
                        encoder_capture=encoder_capture,
                        integrated_capture=integrated_capture,
                    )
                )

            sample_rows.append(
                {
                    "key": sample["key"],
                    "image": Path(sample["image"]).name,
                    "reference": sample["reference"],
                    "student_caption": student_caption,
                    "teacher_caption": teacher_caption,
                }
            )
            print(
                f"[{sample_index:02d}/{len(samples)}] {sample['key']} "
                f"student={student_caption[:100]!r} teacher={teacher_caption[:100]!r}",
                flush=True,
            )
    finally:
        encoder_capture.close()
        integrated_capture.close()

    summary = summarize(token_rows, len(integrated.model.layers))
    result = {
        "encoder_checkpoint": str(args.encoder_checkpoint),
        "integrated_checkpoint": str(args.integrated_checkpoint),
        "encoder_model_info": encoder_info,
        "integrated_model_info": integrated_info,
        "max_prefix_tokens": args.max_prefix_tokens,
        "summary": summary,
        "samples": sample_rows,
        "token_rows": token_rows,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    result_path = args.output_dir / "results.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    write_html(sample_rows, token_rows, summary, args.output_dir / "report.html")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"results={result_path}", flush=True)


if __name__ == "__main__":
    main()
