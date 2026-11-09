"""Direct logit attribution of the image message: how usable the image read is to text.

For every caption target predicted by a text position (all targets after the first, which
the last image row predicts), each layer's attention output at that text query is split,
in fp32 from the checkpoint's own Q/K/V, norms, RoPE and live mask, into the part written
from image keys other than the first sequence position (the image message), the part
written from the first position (an image row in every model scored here, and the
attention sink of the tower and two-pass readers), and the part written from text keys.
The parts go through the layer's own output projection (text-route O; for a separate image
softmax, its own reader O), so they sum to the layer's actual attention output, which the
capture checks at every layer.

The direct logit attribution (DLA) of a residual-stream write ``c`` to target ``t`` is its
contribution to the correct-minus-mean logit with the final RMSNorm linearized at the
actual final residual ``x`` of that position (the norm's own gain, eps and scale):

    dla(c) = (W_U[t] - mean_v W_U[v]) . (g * c) / rms(x),

which is additive over writes and sums to the actual logit gap for ``c = x``. The
``logp`` variant replaces the vocabulary mean by the model's own predicted expectation
``p . W_U``, the first-order change of log p(t). The message size is ``||c|| / ||x||``,
so ``dla / size`` is the usable signal per unit written, comparable across models whose
messages differ in size. Scoring the same caption under a mismatched (donor) image gives
the control: correct-minus-shuffled DLA is the image-specific part. --two-pass-split NAME
scores one of C1's second-pass conditions of the two-pass path (devtools/two_pass_split.py);
the capture reads the cut mask and the inserted rows the attention itself runs on.

  score      one checkpoint on COCO-1000 (correct and donor image), per-query arrays (.npz)
  summarize  per-layer and windowed means, paired image bootstrap CIs, model differences

Run on a GPU (score) or CPU (summarize) Slurm job, from the repository root:

  PYTHONPATH=$PWD/src:$PWD/devtools python devtools/caption_image_message_dla.py score \\
      <checkpoint> <out.npz> [--self-distill-path two_pass] [--limit N] \\
      [--two-pass-split NAME [--two-pass-split-maps maps.pt]]
  PYTHONPATH=$PWD/src:$PWD/devtools python devtools/caption_image_message_dla.py summarize \\
      <out_dir> --run n-dist=<npz> --run x-dist=<npz> ... [--anchor n-dist=<coco1000.json.gz>]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

# Per query and layer, in this order (``fields`` in the .npz).
FIELDS = (
    "dla_img",  # image message (image keys other than position 0), correct-minus-mean
    "dla_img_lp",  # the same, correct minus the model's predicted expectation (d log p)
    "dla_sink",  # position 0's write
    "dla_sink_lp",
    "dla_attn",  # the whole attention output of the layer
    "dla_attn_lp",
    "size_img",  # ||image message|| / ||final residual||
    "size_sink",
    "size_attn",
    "size_img_res",  # ||image message|| / ||residual entering the layer||
    "mass_img",  # joint-softmax mass on image keys other than position 0 (mean over heads)
    "mass_sink",  # joint-softmax mass on position 0
    "cos_img",  # cosine(g * image message, W_U[t] - mean W_U)
)
SIMILARITY_LAYERS = (7, 14, 21)
WINDOWS = {"all": (1, 28), "L1-14": (1, 14), "L15-28": (15, 28), "L17-21": (17, 21)}
# Targets whose kind is content (every caption token before the last non-EOS target),
# the last non-EOS target (a period in 72% of COCO-1000 references), and EOS.
KIND_CONTENT, KIND_LAST, KIND_EOS = 0, 1, 2
RECONSTRUCTION_LIMIT = 0.05


# ---------------------------------------------------------------------------
# Readout (pure tensor functions)
# ---------------------------------------------------------------------------


def readout_directions(unembed: Any, targets: Any, logits: Any) -> tuple[Any, Any]:
    """Per query, the correct-minus-mean and correct-minus-expected unembedding rows."""
    import torch

    weight = unembed.float()
    mean_direction = weight.mean(0)
    probs = torch.softmax(logits.float(), dim=-1)
    correct = weight[targets]
    return correct - mean_direction, correct - probs @ weight


def linearized_dla(
    components: Any, final_residual: Any, gain: Any, eps: float, direction: Any
) -> Any:
    """DLA of residual writes ``components`` (..., Q, D) along ``direction`` (Q, D), with
    the final RMSNorm linearized at ``final_residual`` (Q, D)."""
    x = final_residual.float()
    rms = (x.square().mean(-1) + eps).sqrt()
    return (components.float() * gain.float()).mul(direction.float()).sum(-1) / rms


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def _read_kind(module: Any) -> str:
    """How a text query's image read is written: one joint softmax through text O
    ("shared"), or an image-only softmax through its own reader O ("separate")."""
    mode = str(getattr(module, "_source_routed_attention_mode", "none") or "none")
    if hasattr(module, "image_reader_o_proj") or getattr(
        module, "_self_distill_reader_armed", False
    ):
        raise NotImplementedError("separate_image_reader and two-pass readers are not decomposed")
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


class ImageMessageCapture:
    """Hooks that split each layer's attention output at selected text queries.

    Every forward of the backbone overwrites the records, so on a two-pass path the
    records are the second pass's (the pass the text reads), with whatever norm gains
    that pass swaps in.
    """

    def __init__(self, model: Any, similarity_layers: tuple[int, ...] = SIMILARITY_LAYERS):
        self.model = model
        self.layers = model.model.layers
        self.similarity_layers = tuple(i for i in similarity_layers if i <= len(self.layers))
        self.active = False
        self.image_mask = None
        self.queries = None
        self.parts: dict[int, Any] = {}
        self.masses: dict[int, Any] = {}
        self.residual_in: dict[int, Any] = {}
        self.errors: dict[int, float] = {}
        self.layer_outputs: dict[int, Any] = {}
        self.final_residual = None
        self.final_gain = None
        self.final_eps = None
        self._pending: dict[int, Any] = {}
        self._unembed = None
        self._handles = []
        last = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            attention = layer.self_attn
            self._handles += [
                layer.register_forward_pre_hook(self._layer_pre(index), with_kwargs=True),
                attention.register_forward_pre_hook(self._attention_pre(index), with_kwargs=True),
                attention.register_forward_hook(self._attention_post(index)),
            ]
            if index == last or index + 1 in self.similarity_layers:
                self._handles.append(layer.register_forward_hook(self._layer_post(index)))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def unembed(self) -> Any:
        """The output embedding in fp32, cached (the readout's W_U)."""
        if self._unembed is None:
            self._unembed = self.model.lm_head.weight.detach().float()
        return self._unembed

    def begin(self, image_mask: Any, queries: Any) -> None:
        """``image_mask`` (T,) bool over the batch-of-one sequence; ``queries`` (Q,) text
        positions to decompose."""
        self.image_mask = image_mask
        self.queries = queries
        self.parts, self.masses, self.residual_in, self.errors = {}, {}, {}, {}
        self.layer_outputs, self._pending = {}, {}
        self.final_residual = self.final_gain = self.final_eps = None

    @staticmethod
    def _hidden(args: tuple, kwargs: dict) -> Any:
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        if hidden is None:
            raise RuntimeError("hook did not receive hidden_states")
        if hidden.shape[0] != 1:
            raise ValueError("the capture takes a batch of one sample")
        return hidden

    def _layer_pre(self, index: int):
        def hook(_module: Any, args: tuple, kwargs: dict) -> None:
            if self.active:
                hidden = self._hidden(args, kwargs)
                self.residual_in[index] = hidden[0, self.queries].float()

        return hook

    def _layer_post(self, index: int):
        def hook(_module: Any, _args: tuple, output: Any) -> None:
            if not self.active:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            if index + 1 in self.similarity_layers:
                self.layer_outputs[index + 1] = hidden[0].float()
            if index == len(self.layers) - 1:
                norm = self.model.model.norm
                self.final_residual = hidden[0, self.queries].float()
                # Read inside the pass: a two-pass teacher swaps its own final gain in.
                self.final_gain = norm.weight.detach().float().clone()
                self.final_eps = float(norm.variance_epsilon)

        return hook

    def _mask(self, module: Any, passed: Any, length: int, device: Any) -> Any:
        import torch

        override = getattr(module, "_xmodal_mask", None)
        if override is not None and override.shape[-2:] == (length, length):
            mask = override
        elif passed is not None and not isinstance(passed, dict):
            mask = passed
        else:
            mask = torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None]
        if mask.dtype != torch.bool:
            mask = mask.float() > -1.0e4
        if mask.ndim == 2:
            mask = mask[None, None]
        return mask[0, 0]

    def _attention_pre(self, index: int):
        def hook(module: Any, args: tuple, kwargs: dict) -> None:
            if not self.active:
                return
            import torch
            from attention_bridge_common import text_route
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

            kind = _read_kind(module)
            hidden = self._hidden(args, kwargs)
            cos, sin = kwargs["position_embeddings"]
            _, length, _ = hidden.shape
            head_dim = int(module.head_dim)
            with torch.no_grad():
                shape = (1, length, -1, head_dim)
                q = module.q_norm(module.q_proj(hidden).view(shape)).transpose(1, 2)
                k = module.k_norm(module.k_proj(hidden).view(shape)).transpose(1, 2)
                v = module.v_proj(hidden).view(shape).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k = repeat_kv(k, module.num_key_value_groups)[0].float()
                v = repeat_kv(v, module.num_key_value_groups)[0].float()
                logits = (q[0][:, self.queries].float() @ k.transpose(1, 2)) * float(module.scaling)
                allowed = self._mask(module, kwargs.get("attention_mask"), length, hidden.device)
                allowed = allowed[self.queries][None]  # (1, Q, T)
                image = self.image_mask[None, None, :]
                sink = torch.zeros_like(image)
                sink[..., 0] = bool(self.image_mask[0])
                rest = image & ~sink
                neg = torch.finfo(torch.float32).min
                joint = torch.softmax(logits.masked_fill(~allowed, neg), -1)
                mass_img = (joint * rest).sum(-1).mean(0)
                mass_sink = (joint * sink).sum(-1).mean(0)
                if kind == "separate":
                    text_weights = torch.softmax(logits.masked_fill(~(allowed & ~image), neg), -1)
                    image_weights = torch.softmax(logits.masked_fill(~(allowed & image), neg), -1)
                    writer = module.conditional_image_o_proj
                    scale = getattr(module, "conditional_image_output_scale", None)
                else:
                    text_weights = joint * ~image
                    image_weights = joint
                    writer = scale = None

                def write(heads: Any, image_writer: bool) -> Any:
                    flat = heads.transpose(0, 1).reshape(len(self.queries), -1).to(hidden.dtype)
                    if image_writer and writer is not None:
                        out = writer(flat).float()
                        return out if scale is None else out * scale.float()
                    return text_route(module.o_proj, flat).float()

                image_part = write((image_weights * rest) @ v, True)
                sink_part = write((image_weights * sink) @ v, True)
                text_part = write(text_weights @ v, False)
                self.parts[index] = torch.stack([image_part, sink_part, text_part])
                self.masses[index] = torch.stack([mass_img, mass_sink])
                self._pending[index] = image_part + sink_part + text_part

        return hook

    def _attention_post(self, index: int):
        def hook(_module: Any, _args: tuple, output: Any) -> None:
            if not self.active or index not in self._pending:
                return
            actual = (output[0] if isinstance(output, tuple) else output)[0, self.queries].float()
            reconstructed = self._pending.pop(index)
            error = (actual - reconstructed).norm(dim=-1) / actual.norm(dim=-1).clamp_min(1e-6)
            self.errors[index] = float(error.max())
            # Keep the actual output as the layer's total write.
            self.parts[index][2] = actual - self.parts[index][0] - self.parts[index][1]

        return hook

    def finish(self, last_hidden: Any, unembed: Any, targets: Any) -> dict[str, Any]:
        """Per-query (Q, L, F) records along the correct targets, from the pass's final
        hidden states ``last_hidden`` (T, D, final-normed) and unembedding (V, D)."""
        import torch

        depth = len(self.layers)
        if len(self.parts) != depth or self.final_residual is None:
            raise RuntimeError("capture did not see every layer of the pass")
        worst = max(self.errors.values())
        if worst > RECONSTRUCTION_LIMIT:
            raise RuntimeError(f"attention reconstruction error {worst:.3g} at some layer")
        x = self.final_residual
        gain, eps = self.final_gain, self.final_eps
        normed = last_hidden[self.queries].float()
        rms = (x.square().mean(-1) + eps).sqrt()
        norm_error = float(
            ((gain * x / rms[:, None]) - normed).norm(dim=-1).div(normed.norm(dim=-1)).max()
        )
        logits = normed @ unembed.T  # fp32 readout, so the identity check is exact
        d_mean, d_logp = readout_directions(unembed, targets, logits)
        gap = logits.gather(1, targets[:, None])[:, 0] - logits.mean(-1)
        identity_error = float((linearized_dla(x, x, gain, eps, d_mean) - gap).abs().max())

        parts = torch.stack([self.parts[i] for i in range(depth)])  # (L, 3, Q, D)
        image, sink = parts[:, 0], parts[:, 1]
        total = parts.sum(1)
        x_norm = x.norm(dim=-1)
        residual = torch.stack([self.residual_in[i] for i in range(depth)]).norm(dim=-1)
        masses = torch.stack([self.masses[i] for i in range(depth)])  # (L, 2, Q)
        cos_img = torch.nn.functional.cosine_similarity(image * gain, d_mean[None], dim=-1)
        columns = [
            linearized_dla(image, x, gain, eps, d_mean),
            linearized_dla(image, x, gain, eps, d_logp),
            linearized_dla(sink, x, gain, eps, d_mean),
            linearized_dla(sink, x, gain, eps, d_logp),
            linearized_dla(total, x, gain, eps, d_mean),
            linearized_dla(total, x, gain, eps, d_logp),
            image.norm(dim=-1) / x_norm,
            sink.norm(dim=-1) / x_norm,
            total.norm(dim=-1) / x_norm,
            image.norm(dim=-1) / residual,
            masses[:, 0],
            masses[:, 1],
            cos_img,
        ]
        records = torch.stack(columns, -1).transpose(0, 1)  # (Q, L, F)
        similarity = self._similarity()
        return {
            "records": records.cpu().numpy().astype(np.float32),
            "nll": torch.nn.functional.cross_entropy(logits, targets, reduction="none")
            .cpu()
            .numpy()
            .astype(np.float32),
            "logit_gap": gap.cpu().numpy().astype(np.float32),
            "reconstruction_error": np.asarray(
                [self.errors[i] for i in range(depth)], dtype=np.float32
            ),
            "identity_error": identity_error,
            "norm_error": norm_error,
            "similarity": similarity,
        }

    def _similarity(self) -> np.ndarray:
        """(layers, 2): mean cosine between image rows (position 0 excluded) and the text
        query rows of each similarity layer's output, raw and with every dimension
        z-scored over the sample's positions (which removes the massive-activation
        dimensions that dominate raw residual cosines)."""
        import torch

        rows = []
        image = self.image_mask.clone()
        image[0] = False
        for layer in self.similarity_layers:
            hidden = self.layer_outputs[layer]
            z = (hidden - hidden.mean(0)) / hidden.std(0).clamp_min(1e-6)
            values = []
            for state in (hidden, z):
                a = torch.nn.functional.normalize(state[image], dim=-1)
                b = torch.nn.functional.normalize(state[self.queries], dim=-1)
                values.append(float((a @ b.T).mean()))
            rows.append(values)
        return np.asarray(rows, dtype=np.float32).reshape(len(self.similarity_layers), 2)


# ---------------------------------------------------------------------------
# Scoring one checkpoint
# ---------------------------------------------------------------------------


def caption_queries(batch: Any, ignore_index: int) -> tuple[Any, Any, Any]:
    """Text positions predicting a supervised target (every target after the first, which
    the last image row predicts), their targets, and each target's kind."""
    import torch
    import torch.nn.functional as F

    shifted = F.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted[0].ne(ignore_index) & batch.valid_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    image = batch.image_mask[0]
    if not bool(image[positions[0]]) or bool(image[positions[1:]].any()):
        raise ValueError("expected the first target predicted by an image row, the rest by text")
    targets = shifted[0, positions]
    count = len(targets)
    kinds = torch.full((count,), KIND_CONTENT, dtype=torch.int8)
    kinds[-2] = KIND_LAST
    kinds[-1] = KIND_EOS
    return positions[1:], targets[1:], kinds[1:]


def score_image(model: Any, processor: Any, capture: ImageMessageCapture, image: Any, ids: Any):
    import torch
    from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone

    from vlm.inference.eval import prepare_media_inputs

    input_ids, labels, data_args = ids
    ignore = int(getattr(model.config, "ignore_index", -100))
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    with torch.inference_mode():
        batch = prepare_backbone_batch(model, input_ids, torch.ones_like(input_ids), labels, media)
        queries, targets, kinds = caption_queries(batch, ignore)
        capture.begin(batch.image_mask[0], queries)
        capture.active = True
        try:
            hidden = run_prepared_backbone(model, batch).last_hidden_state[0]
        finally:
            capture.active = False
        # The committed scorer's targets: every supervised position, the first included.
        shifted = torch.nn.functional.pad(batch.labels, (0, 1), value=ignore)[..., 1:]
        positions = (shifted[0].ne(ignore) & batch.valid_mask[0]).nonzero(as_tuple=True)[0]
        all_logits = model.lm_head(hidden[positions]).float()
        nll_all = torch.nn.functional.cross_entropy(
            all_logits, shifted[0, positions], reduction="none"
        )
        out = capture.finish(hidden, capture.unembed(), targets)
    out["targets"] = targets.cpu().numpy().astype(np.int64)
    out["kinds"] = kinds.numpy()
    out["nll_all"] = nll_all.cpu().numpy().astype(np.float32)
    return out


def coco_items(eval_dir: Path) -> list[dict[str, Any]]:
    samples = json.loads((eval_dir / "manifest.json").read_text())["samples"]
    return [
        {
            "key": s["key"],
            "donor_key": samples[s["donor_index"]]["key"],
            "reference": s["reference"],
            "image": eval_dir / s["image"],
            "donor_image": eval_dir / samples[s["donor_index"]]["image"],
        }
        for s in samples
    ]


def score(args: argparse.Namespace) -> None:
    import torch
    from caption_gradient_geometry import reference_inputs
    from caption_visual_credit_map import sha256
    from paper_heldout_score import load_sample
    from two_pass_split import install_from_args as install_split

    from vlm.inference.eval import load_model, resolve_conv_mode, set_self_distill_eval_path
    from vlm.utils import conversation as conversation_lib

    start = time.time()
    model, processor, _ = load_model(str(args.checkpoint), bf16=True)
    mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if mode != "plain":
        raise ValueError(f"expected the plain caption layout, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    model.eval()
    set_self_distill_eval_path(model, args.self_distill_path)
    capture = ImageMessageCapture(model)
    probe = install_split(
        model, args.two_pass_split, args.two_pass_split_boundary, args.two_pass_split_maps
    )
    items = coco_items(args.eval_dir)[: args.limit]
    per: dict[str, list[Any]] = {}
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for row, item in enumerate(items):
            sample = load_sample(item)
            image, shuffled, _ = sample["images"]
            ids = reference_inputs(model, processor, item["reference"])
            correct = score_image(model, processor, capture, image, ids)
            control = score_image(model, processor, capture, shuffled, ids)
            if not np.array_equal(correct["targets"], control["targets"]):
                raise RuntimeError("targets changed across image conditions")
            for prefix, out in (("c", correct), ("s", control)):
                for name, value in out.items():
                    per.setdefault(f"{prefix}_{name}", []).append(value)
            per.setdefault("keys", []).append(item["key"])
            per.setdefault("donor_keys", []).append(item["donor_key"])
            if (row + 1) % 50 == 0 or row + 1 == len(items):
                print(f"[dla] {row + 1}/{len(items)} ({time.time() - start:.0f}s)", flush=True)
    capture.close()
    if probe is not None:
        probe.remove()

    def flat(name: str) -> tuple[np.ndarray, np.ndarray]:
        values = per[name]
        return np.concatenate(values), np.cumsum([0] + [len(v) for v in values])

    arrays: dict[str, Any] = {}
    for prefix in ("c", "s"):
        for name in ("records", "nll", "logit_gap", "nll_all"):
            arrays[f"{prefix}_{name}"], offsets = flat(f"{prefix}_{name}")
            arrays[f"{name}_offsets"] = offsets
        for name in ("reconstruction_error", "similarity"):
            arrays[f"{prefix}_{name}"] = np.stack(per[f"{prefix}_{name}"])
        for name in ("identity_error", "norm_error"):
            arrays[f"{prefix}_{name}"] = np.asarray(per[f"{prefix}_{name}"], dtype=np.float32)
    arrays["targets"], _ = flat("c_targets")
    arrays["kinds"], _ = flat("c_kinds")
    meta = {
        "checkpoint": str(args.checkpoint.resolve()),
        "model_safetensors_sha256": sha256(args.checkpoint / "model.safetensors"),
        "self_distill_path": args.self_distill_path,
        "eval_dir": str(args.eval_dir),
        "manifest_sha256": sha256(args.eval_dir / "manifest.json"),
        "fields": FIELDS,
        "similarity_layers": SIMILARITY_LAYERS,
        "depth": len(model.model.layers),
        "seconds": round(time.time() - start, 1),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    if probe is not None:
        meta["two_pass_split"] = probe.describe()
        if args.two_pass_split_maps is not None:
            meta["two_pass_split"]["maps"] = str(args.two_pass_split_maps.resolve())
            meta["two_pass_split"]["maps_sha256"] = sha256(args.two_pass_split_maps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        keys=np.asarray(per["keys"]),
        donor_keys=np.asarray(per["donor_keys"]),
        meta=np.asarray(json.dumps(meta)),
        **arrays,
    )
    print(
        "[dla] max reconstruction error "
        f"{max(arrays['c_reconstruction_error'].max(), arrays['s_reconstruction_error'].max()):.2e}, "
        f"identity {max(arrays['c_identity_error'].max(), arrays['s_identity_error'].max()):.2e}, "
        f"norm {max(arrays['c_norm_error'].max(), arrays['s_norm_error'].max()):.2e}; "
        f"wrote {args.output} in {time.time() - start:.0f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def bootstrap_weights(images: int, draws: int, seed: int) -> np.ndarray:
    """(draws, images) resampling counts, shared by every statistic and model."""
    rng = np.random.default_rng(seed)
    return np.stack(
        [np.bincount(rng.integers(0, images, images), minlength=images) for _ in range(draws)]
    ).astype(np.float64)


def ratio_interval(
    numerator: np.ndarray, denominator: np.ndarray, weights: np.ndarray
) -> list[float]:
    """Point estimate sum(num)/sum(den) and its percentile 95% interval over images."""
    point = float(numerator.sum() / denominator.sum())
    draws = (weights @ numerator) / (weights @ denominator)
    low, high = np.percentile(draws, [2.5, 97.5])
    return [point, float(low), float(high)]


def difference_interval(
    a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], weights: np.ndarray
) -> list[float]:
    """Paired difference of two ratio estimates on the same image draws."""
    point = float(a[0].sum() / a[1].sum() - b[0].sum() / b[1].sum())
    draws = (weights @ a[0]) / (weights @ a[1]) - (weights @ b[0]) / (weights @ b[1])
    low, high = np.percentile(draws, [2.5, 97.5])
    return [point, float(low), float(high)]


def per_image(values: np.ndarray, offsets: np.ndarray, select: np.ndarray) -> np.ndarray:
    """Sum of per-query ``values`` over each image's selected queries."""
    out = np.zeros(len(offsets) - 1)
    image = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    np.add.at(out, image[select], values[select])
    return out


def load_run(path: Path) -> dict[str, Any]:
    with np.load(path) as data:
        run = {name: data[name] for name in data.files}
    run["meta"] = json.loads(str(run["meta"]))
    return run


def anchor_check(run: dict[str, Any], committed: Path) -> dict[str, Any]:
    """Per-caption NLL sums of this run against the committed COCO-1000 rows."""
    with gzip.open(committed, "rt") as handle:
        rows = {row["key"]: row for row in json.load(handle)["rows"]}
    offsets = run["nll_all_offsets"]
    worst = {"content": 0.0, "last": 0.0, "eos": 0.0, "total": 0.0}
    for prefix, condition in (("c", "correct"), ("s", "shuffled")):
        for i, key in enumerate(run["keys"]):
            losses = run[f"{prefix}_nll_all"][offsets[i] : offsets[i + 1]].astype(np.float64)
            row = rows[str(key)]
            for name, mine, theirs in (
                ("content", losses[:-2].sum(), row[f"{condition}_content_nll_sum"]),
                ("last", losses[-2], row[f"{condition}_last_nll"]),
                ("eos", losses[-1], row[f"{condition}_eos_nll"]),
                ("total", losses.sum(), row[f"{condition}_nll_sum"]),
            ):
                worst[name] = max(worst[name], abs(float(mine) - float(theirs)))
    return {"committed": str(committed), "images": len(run["keys"]), "max_abs_diff": worst}


def summarize(args: argparse.Namespace) -> None:
    runs = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        runs[name] = load_run(Path(path))
    names = list(runs)
    keys = runs[names[0]]["keys"]
    for name in names[1:]:
        if not np.array_equal(runs[name]["keys"], keys) or not np.array_equal(
            runs[name]["targets"], runs[names[0]]["targets"]
        ):
            raise ValueError(f"{name} scored different images or targets")
    fields = {f: i for i, f in enumerate(runs[names[0]]["meta"]["fields"])}
    depth = int(runs[names[0]]["meta"]["depth"])
    weights = bootstrap_weights(len(keys), args.draws, args.seed)
    kinds = runs[names[0]]["kinds"]
    offsets = runs[names[0]]["records_offsets"]
    sets = {
        "content": kinds == KIND_CONTENT,
        "caption": kinds != KIND_EOS,
    }
    out: dict[str, Any] = {
        "runs": {name: run["meta"] for name, run in runs.items()},
        "images": len(keys),
        "draws": args.draws,
        "seed": args.seed,
        "windows": WINDOWS,
        "checks": {},
        "token_sets": {},
    }
    for name, run in runs.items():
        out["checks"][name] = {
            "max_reconstruction_error": float(
                max(run["c_reconstruction_error"].max(), run["s_reconstruction_error"].max())
            ),
            "max_identity_error": float(
                max(run["c_identity_error"].max(), run["s_identity_error"].max())
            ),
            "max_norm_error": float(max(run["c_norm_error"].max(), run["s_norm_error"].max())),
        }
    for spec in args.anchor or []:
        name, path = spec.split("=", 1)
        out["checks"][name]["anchor"] = anchor_check(runs[name], Path(path))

    def window_sum(
        run: dict[str, Any], prefix: str, field: str, window: tuple[int, int]
    ) -> np.ndarray:
        lo, hi = window
        return run[f"{prefix}_records"][:, lo - 1 : hi, fields[field]].astype(np.float64).sum(1)

    for set_name, select in sets.items():
        tokens = {name: per_image(np.ones(len(kinds)), offsets, select) for name in names}
        stats: dict[str, Any] = {"tokens": int(select.sum()), "models": {}, "differences": {}}
        cache: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
        for name, run in runs.items():
            model_stats: dict[str, Any] = {"windows": {}, "layers": {}}
            nll_c = per_image(run["c_nll"].astype(np.float64), offsets, select)
            nll_s = per_image(run["s_nll"].astype(np.float64), offsets, select)
            model_stats["nll_correct"] = ratio_interval(nll_c, tokens[name], weights)
            model_stats["nll_gap_shuffled_minus_correct"] = ratio_interval(
                nll_s - nll_c, tokens[name], weights
            )
            for window_name, window in WINDOWS.items():
                if window[1] > depth:
                    continue
                w: dict[str, Any] = {}
                for variant, field in (("mean", "dla_img"), ("logp", "dla_img_lp")):
                    c = per_image(window_sum(run, "c", field, window), offsets, select)
                    s = per_image(window_sum(run, "s", field, window), offsets, select)
                    size = per_image(window_sum(run, "c", "size_img", window), offsets, select)
                    cache[(name, window_name, f"{variant}:c")] = (c, tokens[name])
                    cache[(name, window_name, f"{variant}:spec")] = (c - s, tokens[name])
                    cache[(name, window_name, f"{variant}:eff")] = (c, size)
                    cache[(name, window_name, f"{variant}:eff_spec")] = (c - s, size)
                    w[f"dla_{variant}_correct"] = ratio_interval(c, tokens[name], weights)
                    w[f"dla_{variant}_shuffled"] = ratio_interval(s, tokens[name], weights)
                    w[f"dla_{variant}_image_specific"] = ratio_interval(
                        c - s, tokens[name], weights
                    )
                    w[f"per_unit_{variant}_correct"] = ratio_interval(c, size, weights)
                    w[f"per_unit_{variant}_image_specific"] = ratio_interval(c - s, size, weights)
                    sink_c = per_image(
                        window_sum(run, "c", field.replace("img", "sink"), window), offsets, select
                    )
                    sink_s = per_image(
                        window_sum(run, "s", field.replace("img", "sink"), window), offsets, select
                    )
                    w[f"sink_dla_{variant}_correct"] = ratio_interval(sink_c, tokens[name], weights)
                    w[f"sink_dla_{variant}_image_specific"] = ratio_interval(
                        sink_c - sink_s, tokens[name], weights
                    )
                    attn_field = field.replace("img", "attn")
                    attn_c = per_image(window_sum(run, "c", attn_field, window), offsets, select)
                    attn_s = per_image(window_sum(run, "s", attn_field, window), offsets, select)
                    w[f"attn_dla_{variant}_image_specific"] = ratio_interval(
                        attn_c - attn_s, tokens[name], weights
                    )
                w["size_img_correct"] = ratio_interval(size, tokens[name], weights)
                cache[(name, window_name, "size")] = (size, tokens[name])
                model_stats["windows"][window_name] = w
            for layer in range(1, depth + 1):
                row = {}
                for field in (
                    "dla_img",
                    "dla_img_lp",
                    "dla_sink",
                    "size_img",
                    "size_img_res",
                    "mass_img",
                    "mass_sink",
                    "cos_img",
                ):
                    c = per_image(
                        run["c_records"][:, layer - 1, fields[field]].astype(np.float64),
                        offsets,
                        select,
                    )
                    row[field] = float(c.sum() / tokens[name].sum())
                    if field in ("dla_img", "dla_img_lp", "dla_sink"):
                        s = per_image(
                            run["s_records"][:, layer - 1, fields[field]].astype(np.float64),
                            offsets,
                            select,
                        )
                        row[f"{field}_specific"] = float((c - s).sum() / tokens[name].sum())
                model_stats["layers"][layer] = row
            similarity = run["c_similarity"].astype(np.float64)  # (images, layers, 2)
            model_stats["similarity"] = {
                f"L{layer}": {
                    variant: ratio_interval(similarity[:, i, j], np.ones(len(keys)), weights)
                    for j, variant in enumerate(("raw", "zscored"))
                }
                for i, layer in enumerate(run["meta"]["similarity_layers"])
            }
            stats["models"][name] = model_stats
        reference = names[0]
        for name in names[1:]:
            for window_name in WINDOWS:
                if (name, window_name, "size") not in cache:
                    continue
                stats["differences"].setdefault(f"{name} - {reference}", {})[window_name] = {
                    key: difference_interval(
                        cache[(name, window_name, key)],
                        cache[(reference, window_name, key)],
                        weights,
                    )
                    for key in (
                        "mean:c",
                        "mean:spec",
                        "mean:eff",
                        "mean:eff_spec",
                        "logp:spec",
                        "logp:eff_spec",
                        "size",
                    )
                }
        for a, b in args.pair or []:
            for window_name in WINDOWS:
                stats["differences"].setdefault(f"{a} - {b}", {})[window_name] = {
                    key: difference_interval(
                        cache[(a, window_name, key)], cache[(b, window_name, key)], weights
                    )
                    for key in (
                        "mean:c",
                        "mean:spec",
                        "mean:eff",
                        "mean:eff_spec",
                        "logp:spec",
                        "logp:eff_spec",
                        "size",
                    )
                }
        out["token_sets"][set_name] = stats
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    (args.output_dir / "summary.md").write_text(markdown(out))
    print(f"wrote {args.output_dir}/summary.json and summary.md", flush=True)


def _ci(value: list[float], digits: int = 3) -> str:
    return f"{value[0]:+.{digits}f} [{value[1]:+.{digits}f}, {value[2]:+.{digits}f}]"


def markdown(out: dict[str, Any]) -> str:
    lines = [f"# Image-message DLA summary ({out['images']} images, {out['draws']} draws)", ""]
    for set_name, stats in out["token_sets"].items():
        lines += [f"## {set_name} targets ({stats['tokens']} tokens)", ""]
        for window in WINDOWS:
            lines += [
                f"### Window {window}",
                "",
                "| Model | DLA correct (nats/token) | DLA shuffled | Image-specific | Size (‖m‖ / ‖x‖) | Per unit, correct | Per unit, image-specific | Image-specific, d log p | Sink image-specific |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for name, model in stats["models"].items():
                w = model["windows"].get(window)
                if w is None:
                    continue
                lines.append(
                    f"| {name} | {_ci(w['dla_mean_correct'])} | {_ci(w['dla_mean_shuffled'])} | "
                    f"{_ci(w['dla_mean_image_specific'])} | {_ci(w['size_img_correct'])} | "
                    f"{_ci(w['per_unit_mean_correct'], 2)} | {_ci(w['per_unit_mean_image_specific'], 2)} | "
                    f"{_ci(w['dla_logp_image_specific'])} | {_ci(w['sink_dla_mean_image_specific'])} |"
                )
            lines.append("")
            lines += [
                "| Difference | DLA correct | Image-specific | Per unit | Per unit, image-specific | Size |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            for diff, windows in stats["differences"].items():
                d = windows.get(window)
                if d is None:
                    continue
                lines.append(
                    f"| {diff} | {_ci(d['mean:c'])} | {_ci(d['mean:spec'])} | {_ci(d['mean:eff'], 2)} | "
                    f"{_ci(d['mean:eff_spec'], 2)} | {_ci(d['size'])} |"
                )
            lines.append("")
        lines += [
            "### Per layer, image message (correct image; image-specific = correct - shuffled)",
            "",
        ]
        names = list(stats["models"])
        lines.append("| Layer | " + " | ".join(f"{n} DLA / spec / size" for n in names) + " |")
        lines.append("| --- |" + " --- |" * len(names))
        depth = len(stats["models"][names[0]]["layers"])
        for layer in range(1, depth + 1):
            cells = []
            for n in names:
                r = stats["models"][n]["layers"][layer]
                cells.append(
                    f"{r['dla_img']:+.3f} / {r['dla_img_specific']:+.3f} / {r['size_img']:.3f}"
                )
            lines.append(f"| {layer} | " + " | ".join(cells) + " |")
        lines.append("")
        lines += ["### Image-row to text-row cosine (correct image)", ""]
        lines.append("| Model | " + " | ".join(f"L{l} raw / z" for l in SIMILARITY_LAYERS) + " |")
        lines.append("| --- |" + " --- |" * len(SIMILARITY_LAYERS))
        for n in names:
            sim = stats["models"][n]["similarity"]
            lines.append(
                f"| {n} | "
                + " | ".join(
                    f"{sim[f'L{l}']['raw'][0]:.3f} / {sim[f'L{l}']['zscored'][0]:.3f}"
                    for l in SIMILARITY_LAYERS
                )
                + " |"
            )
        lines.append("")
    lines += ["## Checks", "", "```json", json.dumps(out["checks"], indent=1), "```", ""]
    return "\n".join(lines)


def main() -> None:
    from two_pass_split import add_arguments as add_split_arguments

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="score one checkpoint on COCO-1000")
    s.add_argument("checkpoint", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument(
        "--eval-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "VLM_COCO1000",
                "/gpfs/projects/krishna/jiaweigu/small-vlm/artifacts/paper-heldout-20261002-coco-val1000",
            )
        ),
    )
    s.add_argument("--self-distill-path", choices=("single", "two_pass"), default="single")
    s.add_argument("--limit", type=int)
    add_split_arguments(s)
    s.set_defaults(func=score)
    m = sub.add_parser("summarize", help="per-layer, windowed and paired-bootstrap summary")
    m.add_argument("output_dir", type=Path)
    m.add_argument(
        "--run", action="append", required=True, help="NAME=scores.npz; the first is the reference"
    )
    m.add_argument("--anchor", action="append", help="NAME=committed coco1000.json.gz")
    m.add_argument(
        "--pair", nargs=2, action="append", metavar=("A", "B"), help="an extra difference A - B"
    )
    m.add_argument("--draws", type=int, default=10000)
    m.add_argument("--seed", type=int, default=20261109)
    m.set_defaults(func=summarize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
