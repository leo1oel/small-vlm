"""Frozen caption O geometry and equal-norm interventions on fixed fact prefixes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from caption_same_fact_diagnostic import explicit_prefix_ids
from PIL import Image
from reader_handoff_audit import DEFAULT_CAPTURE_LAYERS, ReaderCapture

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib


def subspaces(weight, seed):
    u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    k = len(s) // 2
    generator = torch.Generator(device=weight.device).manual_seed(seed)
    random = torch.randn(u.shape[0], k, generator=generator, device=weight.device)
    random = torch.linalg.qr(random, mode="reduced").Q
    return dict(top=u[:, :k], weak=u[:, -k:], random=random, singular=s, vh=vh)


def change_message(message, mode, spaces):
    if mode == "identity":
        return message
    if mode == "zero":
        return torch.zeros_like(message)
    if mode == "gain2":
        return 2 * message
    basis = spaces[mode]
    projected = (message.float() @ basis) @ basis.T
    norm = projected.norm(dim=-1, keepdim=True)
    if ((norm < 1e-12) & (message.norm(dim=-1, keepdim=True) > 1e-8)).any():
        raise RuntimeError("cannot norm-match a zero projection")
    return (projected * message.float().norm(dim=-1, keepdim=True) / norm.clamp_min(1e-12)).to(
        message.dtype
    )


def geometry(z, weight, spaces):
    z = z.reshape(-1).float()
    coefficients = z @ spaces["vh"].T
    energy = coefficients.square()
    k = len(energy) // 2
    output_energy = energy * spaces["singular"].square()
    return dict(
        pre_norm=float(z.norm()),
        post_norm=float((z @ weight.float().T).norm()),
        pre_weak_fraction=float(energy[-k:].sum() / z.square().sum().clamp_min(1e-20)),
        pre_null_fraction=float((1 - energy.sum() / z.square().sum().clamp_min(1e-20)).clamp(0, 1)),
        post_weak_fraction=float(output_energy[-k:].sum() / output_energy.sum().clamp_min(1e-20)),
    )


class SubspaceCapture(ReaderCapture):
    def __init__(self, model, layers):
        self.mode, self.branch, self.patch_layers = "identity", "base", set()
        self.pre_reader = {}
        self.spaces = {}
        # Keep the historical 15..28 capture window on full-depth models; the
        # parent now rejects layers beyond the model, so shallow models capture
        # exactly the audited layers.
        depth = len(model.model.layers)
        window = {layer for layer in DEFAULT_CAPTURE_LAYERS if layer <= depth}
        super().__init__(model, query_mode="last_text", capture_layers=window or set(layers))
        self.feature_layers = set(layers)
        for index in layers:
            attention = model.model.layers[index - 1].self_attn
            self.spaces[index - 1, "base"] = subspaces(attention.o_proj.weight, 701 + index)
            if hasattr(attention, "conditional_image_o_proj"):
                self.spaces[index - 1, "reader"] = subspaces(
                    attention.conditional_image_o_proj.weight, 701 + index
                )

    def begin(self, batch):
        super().begin(batch)
        self.pre_reader = {}

    def _extra_hook(self, index):
        original = super()._extra_hook(index)

        def hook(module, args, output):
            original(module, args, output)
            self.pre_reader[index] = self._selected_hidden(args[0]).detach()

        return hook

    def _attention_post_hook(self, index):
        original = super()._attention_post_hook(index)

        def hook(module, args, output):
            output = original(module, args, output)
            if self.mode == "identity" or index + 1 not in self.patch_layers:
                return output
            actual = output[0] if isinstance(output, tuple) else output
            message = (
                self.image_outputs[index][:, 0] if self.branch == "base" else self.extra[index]
            )
            replacement = change_message(message, self.mode, self.spaces[index, self.branch])
            modified = actual.clone()
            rows = torch.arange(actual.shape[0], device=actual.device)
            modified[rows, self.query_indices] += (replacement - message).to(actual.dtype)
            return (modified, *output[1:]) if isinstance(output, tuple) else modified

        return hook


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="engineering smoke only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    model, processor, _ = load_model(args.checkpoint, bf16=False)
    model.eval().requires_grad_(False)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    layers = (7, 14, 21, 28)
    capture = None
    manifest = json.loads(args.manifest.read_text())
    result = dict(
        checkpoint=args.checkpoint,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        complete=False,
        layers=layers,
        rows=[],
        skipped=[],
        protocol="Fixed validation facts, caption prefixes, first-token logp/margin only; no training, no caption-quality claim. Top/weak/random retain equal dimensions and match original message norm; base and additive reader branches patched separately; all4 means joint fixed layers. Weight SVD is not activation PCA or an intrinsic-rank estimate.",
        spectra={},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    for sample in manifest["samples"]:
        if sample["split"] != "validation":
            continue
        with Image.open(sample["image"]) as image:
            image = image.convert("RGB")
        for fact in sample["facts"]:
            if args.limit and count >= args.limit:
                break
            prefix = fact["caption_prefix"]
            prefix_tokens = processor.tokenizer.encode(prefix, add_special_tokens=False)
            candidates = [
                processor.tokenizer.encode(prefix + " " + fact[k], add_special_tokens=False)
                for k in ("correct", "wrong")
            ]
            if any(
                x[: len(prefix_tokens)] != prefix_tokens or len(x) <= len(prefix_tokens)
                for x in candidates
            ):
                raise ValueError("candidate changed prefix tokenization")
            target, foil = [x[len(prefix_tokens)] for x in candidates]
            if target == foil:
                result["skipped"].append(
                    dict(image=sample["image_id"], fact=fact, reason="same first token")
                )
                continue
            ids, data_args = explicit_prefix_ids(model, processor, prefix)
            media = prepare_media_inputs(model, processor, [image], [], data_args)
            batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
            bare = None
            if capture is None:
                bare = run_prepared_backbone(model, batch).last_hidden_state[:, -1]
                capture = SubspaceCapture(model, layers)
                result["spectra"] = {
                    f"{i + 1}:{branch}": s["singular"].cpu().tolist()
                    for (i, branch), s in capture.spaces.items()
                }
            capture.mode = "identity"
            hidden = run_prepared_backbone(model, batch, capture).last_hidden_state[:, -1]
            if bare is not None:
                torch.testing.assert_close(hidden, bare, atol=1e-5, rtol=1e-5)
            row = dict(
                image=sample["image_id"],
                fact=fact,
                prefix=prefix,
                target=target,
                foil=foil,
                geometry={},
                scores={},
                closure=dict(capture.closure),
            )
            for index in layers:
                i = index - 1
                attention = model.model.layers[i].self_attn
                row["geometry"][f"{index}:base"] = geometry(
                    capture.image_head_outputs[i],
                    attention.o_proj.weight,
                    capture.spaces[i, "base"],
                )
                if i in capture.pre_reader:
                    z = capture.pre_reader[i]
                    row["geometry"][f"{index}:reader"] = geometry(
                        z, attention.conditional_image_o_proj.weight, capture.spaces[i, "reader"]
                    )
                    row["geometry"][f"{index}:same_reader_input_through_text_o"] = geometry(
                        z, attention.o_proj.weight, capture.spaces[i, "base"]
                    )

            def score(states):
                logits = model.lm_head(states).float()[0]
                return dict(
                    gold_logp=float(logits.log_softmax(-1)[target]),
                    margin=float(logits[target] - logits[foil]),
                    argmax=int(logits.argmax()),
                    gold_rank=int((logits > logits[target]).sum()) + 1,
                )

            row["scores"]["baseline"] = score(hidden)
            for branch in ("base", "reader"):
                if (layers[0] - 1, branch) not in capture.spaces:
                    continue
                capture.branch = branch
                for scope in (*layers, "all4"):
                    capture.patch_layers = set(layers) if scope == "all4" else {scope}
                    for mode in ("zero", "gain2", "top", "weak", "random"):
                        capture.mode = mode
                        h = run_prepared_backbone(model, batch, capture).last_hidden_state[:, -1]
                        row["scores"][f"{branch}:{scope}:{mode}"] = score(h)
            result["rows"].append(row)
            count += 1
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(f"facts={count} image={sample['image_id']}", flush=True)
    if capture is not None:
        capture.close()
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
