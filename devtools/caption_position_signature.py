"""Position signature of the image read: how fast the image message decays along a caption.

This is the committed form of the measurement the appendix quotes as "the image message
decays 7.9x across caption position for the native single pass but only 1.5x for the
separate-softmax reader" (it was taken with a scratch script before it landed here).

For every text position that predicts a caption target (every target after the first,
which the last image row predicts), each layer's attention is rebuilt in fp32 from the
checkpoint's own Q/K/V, q/k norms, RoPE and the live mask of that layer, and the
attention output is split into what the image keys write and what the text keys write.
Per query and layer it records:

  mass      softmax mass the text query puts on image keys (mean over heads); for a model
            whose text softmax has no image key, the mass its image keys WOULD get in a
            joint softmax with the same logits (the competition its separate read removes)
  mass_ns   the same without the first key, the attention sink (an image row in every
            model scored here)
  sink      the mass on that first key
  margin    logsumexp(image logits) - logsumexp(text logits), mean over heads
  msg       ||image message|| / ||residual entering the layer||, where the image message is
            the image part of the attention output taken AFTER the layer's own output
            projection and BEFORE the residual add (see `read_kind` for the four ways a
            checkpoint writes it)
  msg_ns    the same without the first key's value, where the sink is in the same softmax
            as the rest of the image read; for a separate image softmax, whose sink is not
            there, msg_ns is msg
  undil     the same for the image-only normalized read through the same output map: what
            the image read would deliver at full weight
  txt       ||text part of the attention output|| / ||residual entering the layer||

`summarize` averages each query's record over the layers and then takes, within each bin
of caption position, the ratio of sums over all queries and images (not a mean of
per-caption means), the aggregation the appendix's numbers use. The decay ratio of a model
is its first bin over its last.

Both halves run from the repository root, `score` on a GPU (a MIG slice is enough for a
0.6B checkpoint) and `summarize` anywhere:

  PYTHONPATH=$PWD/src:$PWD/devtools python devtools/caption_position_signature.py score \\
      <checkpoint> <out.npz> [--eval-dir $VLM_BENCHMARKS/evalset-recap256] \\
      [--stride 4] [--limit 64] [--self-distill-path auto|single|two_pass]
  PYTHONPATH=$PWD/src:$PWD/devtools python devtools/caption_position_signature.py summarize \\
      --run N-dist=<npz> --run R-SEP=<npz> ... [--out summary.json] [--reference <json>]

`devtools/position_signature_reference/recap256-shard0.json` is the committed table for
the eight models the paper compares, on ReCap-256 shard 0 (every fourth manifest entry,
64 captions); `summarize --reference` reports how far a rerun moves from it, which is the
check to run before trusting a new row.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

# Per query and layer, in this order (``fields`` in the .npz).
FIELDS = ("mass", "mass_ns", "sink", "margin", "msg", "msg_ns", "undil", "txt")
# Caption position of a query: its index among the caption's scored targets.
BINS = ((0, 16), (16, 64), (64, 256), (256, 1 << 30))
# The fields the appendix reads: the message norm ratio, and the attention-share form.
REPORTED = ("msg_ns", "mass_ns")
RECONSTRUCTION_LIMIT = 0.05
REFERENCE = Path(__file__).resolve().parent / "position_signature_reference"


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def read_kind(module: Any) -> str:
    """How a text query's image read reaches the residual stream.

    ``shared``: one joint softmax over text and image keys through the layer's own
    (text-routed) output projection, the native single pass and the plain second pass.
    ``separate``: R-SEP's single-pass reader, an image-only softmax through its own
    ``conditional_image_o_proj``, with the image keys gone from the text softmax.
    ``reader``: the second pass's image reader (P+R), that same image-only softmax
    through the teacher's per-layer ``reader_o``, added on top of a joint softmax that
    still contains the image keys.
    ``reader_separate``: the same reader with ``second_pass_separate_sources`` (P+SEP),
    where the text softmax drops the image keys, so the reader carries the whole read.
    """
    if getattr(module, "_self_distill_reader_armed", False):
        separate = bool(getattr(module, "_self_distill_reader_separate", False))
        return "reader_separate" if separate else "reader"
    if hasattr(module, "image_reader_o_proj"):
        raise NotImplementedError("separate_image_reader is not decomposed")
    mode = str(getattr(module, "_source_routed_attention_mode", "none") or "none")
    if mode == "none":
        return "shared"
    if mode != "conditional_image_reader" or not getattr(
        module, "_source_conditional_separate_sources", False
    ):
        raise NotImplementedError(f"source-routed mode {mode!r} is not decomposed")
    unsupported = [
        name
        for name in (
            "_source_conditional_query_gate",
            "_source_conditional_content_only_image_read",
            "_source_conditional_reuse_visual_o",
            "_source_conditional_reuse_text_o",
            "_source_conditional_reuse_visual_q",
            "_source_conditional_text_kv_image_read",
            "_source_cross_layer_read",
        )
        if getattr(module, name, False)
    ]
    if getattr(module, "_source_shared_reader_o", None) is not None:
        unsupported.append("_source_shared_reader_o")
    if str(getattr(module, "_source_precomputed_mode", "none") or "none") != "none":
        unsupported.append("_source_precomputed_mode")
    for name in ("conditional_image_log_temperature", "image_q_proj", "image_q_down"):
        if hasattr(module, name):
            unsupported.append(name)
    if unsupported:
        raise NotImplementedError(f"conditional reader options not decomposed: {unsupported}")
    return "separate"


class PositionSignatureCapture:
    """Hooks that measure each layer's image read at selected text queries.

    A two-pass checkpoint runs the backbone twice per sample and the text reads on the
    second pass, so ``record_pass`` selects which forward of the pass to keep (2 for a
    two-pass path, 1 otherwise); the other pass costs no reconstruction.
    """

    def __init__(self, model: Any):
        self.model = model
        self.layers = model.model.layers
        self.active = False
        self.record_pass = 1
        self.image_mask = None
        self.queries = None
        self.records: dict[int, Any] = {}
        self.kinds: dict[int, str] = {}
        self.errors: dict[int, float] = {}
        self._pending: dict[int, Any] = {}
        self._pass = 0
        self._handles = []
        for index, layer in enumerate(self.layers):
            attention = layer.self_attn
            self._handles += [
                attention.register_forward_pre_hook(self._pre(index), with_kwargs=True),
                attention.register_forward_hook(self._post(index)),
            ]

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def begin(self, image_mask: Any, queries: Any, record_pass: int = 1) -> None:
        """``image_mask`` (T,) bool over the batch-of-one sequence, ``queries`` (Q,) the
        text positions to measure, ``record_pass`` the forward of the pass to keep."""
        self.image_mask = image_mask
        self.queries = queries
        self.record_pass = int(record_pass)
        self.records, self.kinds, self.errors, self._pending = {}, {}, {}, {}
        self._pass = 0

    def _recording(self, index: int) -> bool:
        if not self.active:
            return False
        if index == 0:
            self._pass += 1
        return self._pass == self.record_pass

    def _mask(self, module: Any, passed: Any, length: int, device: Any) -> Any:
        """The (query, key) edges this layer's attention actually allows, as (T, T) bool."""
        import torch

        override = getattr(module, "_xmodal_mask", None)
        if override is not None and override.shape[-2:] == (length, length):
            mask = override
        elif passed is None or isinstance(passed, dict) or passed.ndim == 2:
            # No 4D mask: the attention runs plain causal over the whole sequence.
            mask = torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None]
        else:
            mask = passed
        if mask.dtype != torch.bool:
            mask = mask.float() > -1.0e4
        return mask[0, 0]

    def _pre(self, index: int):
        def hook(module: Any, args: tuple, kwargs: dict) -> None:
            if not self._recording(index):
                return
            import torch
            from attention_bridge_common import text_route
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

            kind = read_kind(module)
            self.kinds[index] = kind
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if hidden is None or hidden.shape[0] != 1:
                raise ValueError("the capture takes a batch of one sample")
            cos, sin = kwargs["position_embeddings"]
            length = int(hidden.shape[1])
            head_dim = int(module.head_dim)
            queries = self.queries
            with torch.no_grad():
                shape = (1, length, -1, head_dim)
                q = module.q_norm(module.q_proj(hidden).view(shape)).transpose(1, 2)
                k = module.k_norm(module.k_proj(hidden).view(shape)).transpose(1, 2)
                v = module.v_proj(hidden).view(shape).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k = repeat_kv(k, module.num_key_value_groups)[0].float()
                v = repeat_kv(v, module.num_key_value_groups)[0].float()
                logits = (q[0][:, queries].float() @ k.transpose(1, 2)) * float(module.scaling)
                allowed = self._mask(module, kwargs.get("attention_mask"), length, hidden.device)
                allowed = allowed[queries][None]  # (1, Q, T)
                image = self.image_mask[None, None, :]
                image_allowed = allowed & image
                text_allowed = allowed & ~image
                neg = torch.finfo(torch.float32).min
                joint = torch.softmax(logits.masked_fill(~allowed, neg), -1)
                mass = (joint * image).sum(-1)  # (H, Q)
                first = int(allowed[0, 0].nonzero()[0])  # the first valid key (the sink)
                sink = joint[..., first]
                mass_ns = mass - sink * bool(self.image_mask[first])
                margin = logits.masked_fill(~image_allowed, neg).logsumexp(-1) - logits.masked_fill(
                    ~text_allowed, neg
                ).logsumexp(-1)
                image_only = torch.softmax(logits.masked_fill(~image_allowed, neg), -1)
                rest = image.clone()
                rest[..., first] = False

                def write(heads: Any, writer: Any) -> Any:
                    flat = heads.transpose(0, 1).reshape(len(queries), -1).to(hidden.dtype)
                    if writer is None:
                        return text_route(module.o_proj, flat).float()
                    out = writer(flat).float()
                    scale = getattr(module, "conditional_image_output_scale", None)
                    return out if scale is None else out * scale.float()

                if kind == "separate":
                    writer = module.conditional_image_o_proj
                elif kind in ("reader", "reader_separate"):
                    writer = module._self_distill_reader_o[0]
                else:
                    writer = None
                if kind in ("separate", "reader_separate"):
                    # The text softmax holds no image key, so the separate read is the
                    # whole message and the sink it would hold is not in that softmax.
                    text_only = torch.softmax(logits.masked_fill(~text_allowed, neg), -1)
                    text = write(text_only @ v, None)
                    message = message_ns = undiluted = write(image_only @ v, writer)
                else:
                    # The joint softmax writes both parts through the layer's own O; the
                    # second-pass reader (P+R) adds its image-only read on top of it.
                    text = write((joint * ~image) @ v, None)
                    message = write((joint * image) @ v, None)
                    message_ns = write((joint * rest) @ v, None)
                    undiluted = write(image_only @ v, None)
                    if writer is not None:
                        added = write(image_only @ v, writer)
                        message = message + added
                        message_ns = message_ns + added
                        undiluted = undiluted + added
                residual = hidden[0, queries].float().norm(dim=-1).clamp_min(1e-6)
                self.records[index] = np.stack(
                    [
                        mass.mean(0).cpu().numpy(),
                        mass_ns.mean(0).cpu().numpy(),
                        sink.mean(0).cpu().numpy(),
                        margin.mean(0).cpu().numpy(),
                        (message.norm(dim=-1) / residual).cpu().numpy(),
                        (message_ns.norm(dim=-1) / residual).cpu().numpy(),
                        (undiluted.norm(dim=-1) / residual).cpu().numpy(),
                        (text.norm(dim=-1) / residual).cpu().numpy(),
                    ]
                ).astype(np.float32)
                self._pending[index] = message + text

        return hook

    def _post(self, index: int):
        def hook(_module: Any, _args: tuple, output: Any) -> None:
            if index not in self._pending:
                return
            actual = (output[0] if isinstance(output, tuple) else output)[0, self.queries].float()
            reconstructed = self._pending.pop(index)
            error = (actual - reconstructed).norm(dim=-1) / actual.norm(dim=-1).clamp_min(1e-6)
            self.errors[index] = float(error.max())

        return hook

    def finish(self) -> np.ndarray:
        """(L, F, Q) records of the pass that was kept."""
        depth = len(self.layers)
        if len(self.records) != depth:
            raise RuntimeError("the capture did not see every layer of the pass")
        worst = max(self.errors.values())
        if worst > RECONSTRUCTION_LIMIT:
            raise RuntimeError(f"attention reconstruction error {worst:.3g} at some layer")
        return np.stack([self.records[i] for i in range(depth)])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def recap_items(eval_dir: Path, stride: int, limit: int) -> list[dict[str, Any]]:
    """ReCap-256 entries of one interleaved shard: every ``stride``-th manifest entry."""
    samples = json.loads((eval_dir / "manifest.json").read_text())["samples"]
    chosen = list(range(0, len(samples), stride))[:limit]
    return [
        {
            "key": samples[i]["key"],
            "reference": samples[i]["reference"],
            "image": eval_dir / samples[i]["image"],
        }
        for i in chosen
    ]


def two_pass_path(config: Any, requested: str) -> str:
    """The pass the text reads: a self-distilled checkpoint's is its two-pass path."""
    if requested != "auto":
        return requested
    return "two_pass" if bool(getattr(config, "self_distill", False)) else "single"


def score(args: argparse.Namespace) -> None:
    import torch
    from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
    from caption_gradient_geometry import reference_inputs
    from caption_image_message_dla import caption_queries
    from caption_visual_credit_map import sha256
    from PIL import Image

    from vlm.inference.eval import (
        load_model,
        prepare_media_inputs,
        resolve_conv_mode,
        set_self_distill_eval_path,
    )
    from vlm.utils import conversation as conversation_lib

    start = time.time()
    # sdpa_xmodal honours the per-layer mask overrides this capture reads back.
    model, processor, _ = load_model(
        str(args.checkpoint), bf16=True, attn_implementation="sdpa_xmodal"
    )
    mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if mode != "plain":
        raise ValueError(f"expected the plain caption layout, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    model.eval()
    path = two_pass_path(model.config, args.self_distill_path)
    set_self_distill_eval_path(model, path)
    ignore = int(getattr(model.config, "ignore_index", -100))
    capture = PositionSignatureCapture(model)
    items = recap_items(args.eval_dir, args.stride, args.limit)
    records, keys, nlls = [], [], []
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for row, item in enumerate(items):
            with Image.open(item["image"]) as handle:
                image = handle.convert("RGB")
            input_ids, labels, data_args = reference_inputs(model, processor, item["reference"])
            media = prepare_media_inputs(model, processor, [image], [], data_args)
            batch = prepare_backbone_batch(
                model, input_ids, torch.ones_like(input_ids), labels, media
            )
            queries, targets, _ = caption_queries(batch, ignore)
            capture.begin(batch.image_mask[0], queries, 2 if path == "two_pass" else 1)
            capture.active = True
            try:
                hidden = run_prepared_backbone(model, batch).last_hidden_state[0]
            finally:
                capture.active = False
            record = capture.finish()
            if record.shape[-1] != len(queries):
                raise RuntimeError("the capture measured a different query set")
            nll = torch.nn.functional.cross_entropy(
                model.lm_head(hidden[queries]).float(), targets, reduction="none"
            )
            records.append(record)
            nlls.append(nll.float().cpu().numpy().astype(np.float32))
            keys.append(item["key"])
            if (row + 1) % 10 == 0 or row + 1 == len(items):
                print(
                    f"[signature] {row + 1}/{len(items)} ({time.time() - start:.0f}s)", flush=True
                )
    capture.close()
    offsets = np.cumsum([0] + [record.shape[-1] for record in records])
    every = np.concatenate(records, -1)  # (L, F, Q) over every caption
    meta = {
        "checkpoint": str(args.checkpoint.resolve()),
        "model_safetensors_sha256": sha256(args.checkpoint / "model.safetensors"),
        "self_distill_path": path,
        "read_kind": capture.kinds[0],
        "eval_dir": str(args.eval_dir),
        "manifest_sha256": sha256(args.eval_dir / "manifest.json"),
        "stride": args.stride,
        "limit": args.limit,
        "depth": len(model.model.layers),
        "fields": list(FIELDS),
        "seconds": round(time.time() - start, 1),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        keys=np.asarray(keys),
        # The aggregation averages over layers first, so the file keeps that per-query
        # mean (F, Q) and, beside it, the per-layer profile (L, F) over all queries.
        records=every.mean(0),
        by_layer=every.mean(-1),
        offsets=offsets,
        nll=np.concatenate(nlls),
        fields=np.asarray(FIELDS),
        meta=np.asarray(json.dumps(meta)),
    )
    print(f"wrote {args.output} ({meta['seconds']}s, {int(offsets[-1])} queries)")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def per_image_bins(
    values: np.ndarray, offsets: np.ndarray, bins: tuple[tuple[int, int], ...]
) -> tuple[np.ndarray, np.ndarray]:
    """(n_images, n_bins) sums and counts of ``values`` by the query's caption position."""
    count = len(offsets) - 1
    sums = np.zeros((count, len(bins)))
    counts = np.zeros((count, len(bins)))
    for i in range(count):
        window = values[offsets[i] : offsets[i + 1]]
        position = np.arange(len(window))
        for b, (low, high) in enumerate(bins):
            selected = (position >= low) & (position < high)
            sums[i, b] = window[selected].sum()
            counts[i, b] = selected.sum()
    return sums, counts


def binned(
    values: np.ndarray, offsets: np.ndarray, bins: tuple[tuple[int, int], ...]
) -> np.ndarray:
    """The sum-ratio of ``values`` within each caption-position bin, over all queries."""
    sums, counts = per_image_bins(values, offsets, bins)
    return sums.sum(0) / np.maximum(counts.sum(0), 1)


def summarize_run(path: Path, bins: tuple[tuple[int, int], ...]) -> dict[str, Any]:
    """One scored checkpoint's binned signature and its first-bin-over-last-bin decay."""
    data = np.load(path, allow_pickle=False)
    fields = [str(name) for name in data["fields"]]
    records, offsets = data["records"], data["offsets"]
    meta = json.loads(str(data["meta"]))
    out: dict[str, Any] = {
        "n_images": int(len(offsets) - 1),
        "n_queries": int(offsets[-1]),
        "read_kind": meta.get("read_kind"),
        "self_distill_path": meta.get("self_distill_path"),
        "model_safetensors_sha256": meta.get("model_safetensors_sha256"),
        "nll": float(data["nll"].mean()),
    }
    for name in fields:
        point = binned(records[fields.index(name)], offsets, bins)
        out[name] = {
            "by_pos": [float(x) for x in point],
            "decay": float(point[0] / point[-1]) if point[-1] > 0 else float("inf"),
        }
    out["by_layer"] = {
        name: [float(x) for x in data["by_layer"][:, fields.index(name)]] for name in fields
    }
    return out


def table(summary: dict[str, Any]) -> str:
    """The eight-model table as markdown: both reported fields, bins and decay."""
    bins = summary["bins"]
    header = " | ".join(f"{low}-{high - 1}" if high < 1 << 30 else f"{low}+" for low, high in bins)
    lines = [
        f"| model | field | {header} | decay |",
        "| --- | --- | " + " | ".join(["---"] * (len(bins) + 1)) + " |",
    ]
    for name, row in summary["models"].items():
        for field in REPORTED:
            cells = " | ".join(f"{x:.4f}" for x in row[field]["by_pos"])
            lines.append(f"| {name} | {field} | {cells} | {row[field]['decay']:.2f}x |")
    return "\n".join(lines)


def compare(summary: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Largest move of each shared model's reported bins against a committed table."""
    out: dict[str, Any] = {}
    for name, row in summary["models"].items():
        old = reference["models"].get(name)
        if old is None:
            continue
        worst = 0.0
        for field in REPORTED:
            a = np.asarray(row[field]["by_pos"])
            b = np.asarray(old[field]["by_pos"])
            worst = max(worst, float(np.abs(a - b).max()))
        out[name] = {
            "max_abs_difference": worst,
            "decay": {f: [row[f]["decay"], old[f]["decay"]] for f in REPORTED},
        }
    return out


def summarize(args: argparse.Namespace) -> None:
    summary: dict[str, Any] = {"bins": [list(b) for b in BINS], "models": {}}
    for entry in args.run:
        name, _, path = entry.partition("=")
        if not path:
            raise ValueError(f"--run takes NAME=path, got {entry!r}")
        summary["models"][name] = summarize_run(Path(path), BINS)
    print(table(summary))
    if args.reference is not None:
        reference = json.loads(args.reference.read_text())
        differences = compare(summary, reference)
        summary["vs_reference"] = {"path": str(args.reference), "models": differences}
        print()
        for name, row in differences.items():
            moved = row["max_abs_difference"]
            print(f"{name}: max |new - committed| = {moved:.2e} over {', '.join(REPORTED)}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"\nwrote {args.out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score", help="measure one checkpoint's position signature")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path, help="where to write the per-query records (.npz)")
    p.add_argument(
        "--eval-dir",
        type=Path,
        default=Path(os.environ.get("VLM_BENCHMARKS", "benchmarks"), "evalset-recap256"),
        help="the ReCap-256 eval set; default $VLM_BENCHMARKS/evalset-recap256",
    )
    p.add_argument("--stride", type=int, default=4, help="shard: every stride-th entry")
    p.add_argument("--limit", type=int, default=64, help="captions to score")
    p.add_argument(
        "--self-distill-path",
        default="auto",
        choices=("auto", "single", "two_pass"),
        help="the pass the text reads; auto is two_pass for a self-distilled checkpoint",
    )
    p.set_defaults(handler=score)
    p = sub.add_parser("summarize", help="bin scored runs by caption position")
    p.add_argument("--run", action="append", default=[], required=True, help="NAME=<npz>")
    p.add_argument("--out", type=Path, help="write the summary JSON here")
    p.add_argument(
        "--reference",
        type=Path,
        help=f"compare with a committed table, e.g. {REFERENCE}/recap256-shard0.json",
    )
    p.set_defaults(handler=summarize)
    args = parser.parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
