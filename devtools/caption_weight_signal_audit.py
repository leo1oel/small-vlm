"""Compare teacher-free token-weight proxies with existing teacher credit; no training."""

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image
from transformers import AutoModelForCausalLM

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib


def token_nll(head, states, targets):
    return torch.cat(
        [
            F.cross_entropy(head(h).float(), y, reduction="none").cpu()
            for h, y in zip(states.split(64), targets.split(64), strict=True)
        ]
    )


def allocation_stats(proxy, credit):
    """Top20% enrichment and soft-weight concentration; ties are stable, not random."""
    proxy, credit = proxy.double(), credit.double().clamp_min(0)
    n = len(proxy)
    assert n and torch.isfinite(proxy).all() and torch.isfinite(credit).all()
    order = torch.argsort(proxy, descending=True, stable=True)
    k = max(1, (n + 4) // 5)
    top_mass = float(credit[order[:k]].sum() / credit.sum()) if credit.sum() > 0 else None
    weight = proxy.clamp_min(0)
    return dict(
        top_fraction=k / n,
        teacher_credit_mass_in_top=top_mass,
        effective_token_fraction=float(weight.sum().square() / weight.square().sum() / n)
        if weight.square().sum() > 0
        else 0.0,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    root = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1")
    checkpoints = {
        "native": root
        / "caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full/checkpoint-22667",
        "teacher": root / "caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667",
    }
    data_root = Path("/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set")
    samples = json.loads((data_root / "manifest.json").read_text())["samples"]
    rows = [
        dict(key=s["key"], donor=samples[(i + 1) % len(samples)]["key"])
        for i, s in enumerate(samples)
    ]
    canonical = []
    for label, checkpoint in checkpoints.items():
        model, processor, _ = load_model(str(checkpoint), bf16=True, device="cuda")
        model.eval()
        conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
        for i, sample in enumerate(samples):
            if label == "native":
                ids, labels, data = reference_inputs(model, processor, sample["reference"])
                canonical.append((ids.cpu(), labels.cpu(), data))
                targets = labels[labels.ne(-100)].cpu()
                rows[i]["targets"] = targets.tolist()
                rows[i]["token_text"] = [processor.tokenizer.decode([t]) for t in targets.tolist()]
                rows[i]["special"] = [
                    t in processor.tokenizer.all_special_ids for t in targets.tolist()
                ]
            ids, labels, data = canonical[i]
            ids, labels = ids.cuda(), labels.cuda()
            with Image.open(data_root / sample["image"]) as src:
                real = src.convert("RGB")
            with Image.open(data_root / samples[(i + 1) % len(samples)]["image"]) as src:
                donor = src.convert("RGB").resize(real.size)
            for condition, image in (("real", real), ("other", donor)):
                media = prepare_media_inputs(model, processor, [image], [], data)
                prepared = prepare_backbone_batch(model, ids, torch.ones_like(ids), labels, media)
                hidden = run_backbone(model, prepared)
                valid = prepared.labels[:, 1:].ne(-100)
                target = prepared.labels[:, 1:][valid]
                assert target.tolist() == rows[i]["targets"]
                nll = token_nll(model.lm_head, hidden[:, :-1][valid], target)
                if i == 0:
                    full = model(
                        input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **media
                    )
                    reference = F.cross_entropy(
                        full.logits[:, :-1][valid].float(), target, reduction="none"
                    ).cpu()
                    torch.testing.assert_close(nll, reference, atol=0.015, rtol=0.002)
                    rows[i][f"{label}_{condition}_forward_max_error"] = float(
                        (nll - reference).abs().max()
                    )
                    del full
                rows[i][f"{label}_{condition}"] = nll.tolist()
                del prepared, hidden, media
            print(label, sample["key"], flush=True)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
    lm = (
        AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B",
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    assert lm.config.bos_token_id is not None
    for row, (ids, labels, _) in zip(rows, canonical, strict=True):
        # Preserve all caption tokens/labels; substitute BOS for the single image sentinel.
        assert int(ids.eq(-200).sum()) == 1 and int(ids[0, 0]) == -200
        ids = ids.cuda().clone()
        ids[ids == -200] = lm.config.bos_token_id
        labels = labels.cuda()
        hidden = lm.model(input_ids=ids, use_cache=False).last_hidden_state
        valid = labels[:, 1:].ne(-100)
        row["base_text_nll"] = token_nll(
            lm.lm_head, hidden[:, :-1][valid], labels[:, 1:][valid]
        ).tolist()
        teacher = (
            torch.tensor(row["teacher_other"]) - torch.tensor(row["teacher_real"])
        ).clamp_min(0)
        proxies = {
            "base_text_surprisal": torch.tensor(row["base_text_nll"]),
            "native_ce": torch.tensor(row["native_real"]),
            "native_detached_credit": (
                torch.tensor(row["native_other"]) - torch.tensor(row["native_real"])
            ).clamp_min(0),
        }
        # Exclude terminal specials; retain raw positions for early/late analysis.
        mask = ~torch.tensor(row["special"])
        row["allocation"] = {
            k: allocation_stats(v[mask], teacher[mask]) for k, v in proxies.items()
        }
        row["teacher_positive_fraction"] = float(teacher[mask].gt(0).float().mean())
    result = dict(
        protocol="12 fixed ReCap examples, not held-out. Same native EOS token targets for all models. Resized cyclic donor. Proxy agreement is NOT factual correctness or training efficacy.",
        checkpoints={k: str(v) for k, v in checkpoints.items()},
        samples=rows,
        base_lm="Qwen/Qwen3-0.6B; image sentinel replaced with BOS; no external VLM training required by this proxy",
        complete=True,
        peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
