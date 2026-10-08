"""Untie visual V only for gradient attribution; test updates on the tied model."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from caption_gradient_geometry import reference_inputs
from PIL import Image
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib
from vlm.vlm import attach_continued_distill_teacher


class ValueRoles:
    """Same forward, independent direct image-value weights for text queries.

    Hidden states and Q/K remain attached. Thus construction gradients include
    all downstream consequences of image-state changes, not just retention.
    Both mixed-base and additive-reader text messages use the read copy.
    This audit supports the original, ungated, normalized Conditional only.
    """

    def __init__(self, model):
        self.layers = list(model.model.layers)
        for layer in self.layers:
            a = layer.self_attn
            assert a.config._attn_implementation == "sdpa_xmodal"
            assert a._source_routed_attention_mode == "conditional_image_reader"
            assert not a._source_conditional_separate_sources
            assert not a._source_conditional_preserve_image_mass
            assert not a._source_conditional_query_gate
            assert a.v_proj.proj_visual.bias is None
            assert a.attention_dropout == 0
        self.build = [a.self_attn.v_proj.proj_visual.weight for a in self.layers]
        self.read = [p.detach().clone().requires_grad_() for p in self.build]
        self.cache = {}
        self.handles = []
        self.original = None

    def __enter__(self):
        self.original = ALL_ATTENTION_FUNCTIONS["sdpa_xmodal"]
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.self_attn.v_proj.register_forward_hook(self._hook(i)))
        ALL_ATTENTION_FUNCTIONS["sdpa_xmodal"] = self._attention
        return self

    def _hook(self, i):
        attention = self.layers[i].self_attn

        def hook(module, args, output):
            mask = attention._cross_modal_value_image_mask.squeeze(-1).bool()
            hidden = args[0]
            read_values = output.clone()
            read_values[mask] = F.linear(hidden[mask], self.read[i])
            values = read_values.view(*hidden.shape[:2], -1, attention.head_dim).transpose(1, 2)
            self.cache[id(attention)] = (values, mask)

        return hook

    def _attention(self, module, query, key, value, attention_mask, **kwargs):
        if id(module) not in self.cache:
            return self.original(module, query, key, value, attention_mask, **kwargs)
        read_values, mask = self.cache.pop(id(module))
        assert query.shape[-2] == key.shape[-2] == mask.shape[-1], "prefill only"
        d = module.head_dim
        assert value.shape[-1] >= 2 * d + 1, "expected augmented normalized values"
        indicator = mask[:, None, :, None].to(value.dtype)
        alternate = torch.cat((read_values, read_values * indicator, value[..., 2 * d :]), dim=-1)
        built, _ = self.original(module, query, key, value, attention_mask, **kwargs)
        read, _ = self.original(module, query, key, alternate, attention_mask, **kwargs)
        return torch.where(mask[:, :, None, None], built, read), None

    def __exit__(self, *exc):
        ALL_ATTENTION_FUNCTIONS["sdpa_xmodal"] = self.original
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.cache.clear()


def norm(values):
    return math.sqrt(sum(float(v.double().square().sum()) for v in values))


def compare(a, b):
    na, nb = norm(a), norm(b)
    dot = sum(float((x.double() * y.double()).sum()) for x, y in zip(a, b, strict=True))
    return dict(norm_a=na, norm_b=nb, dot=dot, cosine=dot / (na * nb) if na * nb else None)


def gradients(loss, parameters, retain_graph=False):
    values = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    return [torch.zeros_like(p) if v is None else v.detach() for p, v in zip(parameters, values)]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument(
        "--offset", type=int, default=0, help="rotate the fixed manifest before splitting"
    )
    args = parser.parse_args()
    assert args.samples >= 2 and args.samples % 2 == 0
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.use_deterministic_algorithms(True)
    model, processor, _ = load_model(str(args.checkpoint), bf16=False)
    assert model.config.vision_distill_continue
    attach_continued_distill_teacher(model)
    model.train()
    model.requires_grad_(False)
    roles = ValueRoles(model)
    for p in roles.build:
        p.requires_grad_(True)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    root = Path("/gpfs/scrubbed/jiawei/vision-transplant-caption/eval/functionality-set")
    all_samples = json.loads((root / "manifest.json").read_text())["samples"]
    assert 0 <= args.offset < len(all_samples)
    samples = (all_samples[args.offset :] + all_samples[: args.offset])[: args.samples]
    assert len(samples) == args.samples
    batches, tokens, patches = [], [], []
    for sample in samples:
        ids, labels, data = reference_inputs(model, processor, sample["reference"])
        with Image.open(root / sample["image"]) as source:
            media = prepare_media_inputs(model, processor, [source.convert("RGB")], [], data)
        batches.append(
            dict(
                input_ids=ids,
                labels=labels,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                **media,
            )
        )
        tokens.append(int(labels.ne(model.config.ignore_index).sum()))
        patches.append(len(media["images"][0]))
    captured = {}
    original = model.compute_continued_distill_loss

    def capture(*a, **kw):
        result = original(*a, **kw)
        captured["retention"] = result[0]
        return result

    model.compute_continued_distill_loss = capture
    retention_weight = float(model.config.vision_distill_continue_weight)

    def losses(batch):
        captured.clear()
        output = model(**batch)
        retention = captured.pop("retention")
        ce = output.loss - retention_weight * retention
        assert torch.isfinite(ce) and torch.isfinite(retention)
        return ce, retention

    def measure():
        with torch.no_grad():
            return [[float(x) for x in losses(b)] for b in batches]

    before = measure()
    # Exact-forward and gradient-sum check against the unmodified tied model.
    ce, ret = losses(batches[0])
    tied_ce = gradients(ce, roles.build)
    del ce, ret
    keys = ("ce_read", "ce_build", "retention")
    pooled = {k: [torch.zeros_like(p) for p in roles.build] for k in keys}
    fit = args.samples // 2
    report = dict(
        checkpoint=str(args.checkpoint),
        manifest_sha256=hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        offset=args.offset,
        before=before,
        tokens=tokens,
        patches=patches,
        sample_keys=[s["key"] for s in samples],
        retention_weight=retention_weight,
        protocol="FP32 math SDPA; first half fit, second half transfer (not guaranteed unseen); "
        "visual V only; read copy includes base+reader text edges, construction retains "
        "hidden/QK paths; normalized SGD probes, not Adam training or caption evaluation",
        per_sample=[],
        interventions=[],
        complete=False,
    )
    with roles:
        for i, batch in enumerate(batches[:fit]):
            ce, ret = losses(batch)
            torch.testing.assert_close(
                torch.tensor([float(ce), float(ret)]), torch.tensor(before[i]), atol=2e-6, rtol=2e-6
            )
            g = gradients(ce, roles.build + roles.read, retain_graph=True)
            n = len(roles.build)
            build, read = g[:n], g[n:]
            rg = gradients(ret, roles.build + roles.read)
            assert norm(rg[n:]) == 0, "retention must not depend on direct text-read V"
            if i == 0:
                for expected, a, b in zip(tied_ce, build, read, strict=True):
                    torch.testing.assert_close(a + b, expected, atol=2e-6, rtol=2e-4)
                report["gradient_sum_verified"] = True
            current = dict(ce_read=read, ce_build=build, retention=rg[:n])
            for k, values in current.items():
                counts = patches if k == "retention" else tokens
                weight = counts[i] / sum(counts[:fit])
                for dest, v in zip(pooled[k], values, strict=True):
                    dest.add_(v, alpha=weight)
            report["per_sample"].append(
                dict(
                    key=samples[i]["key"],
                    read_build=compare(read, build),
                    read_retention=compare(read, rg[:n]),
                    build_retention=compare(build, rg[:n]),
                )
            )
            print("gradient", i, report["per_sample"][-1], flush=True)
            del ce, ret, g, rg, build, read, current
    pooled["ce_total"] = [a + b for a, b in zip(pooled["ce_read"], pooled["ce_build"])]
    report["geometry"] = {}
    for a, b in (
        ("ce_read", "ce_build"),
        ("ce_read", "retention"),
        ("ce_build", "retention"),
        ("ce_total", "retention"),
    ):
        report["geometry"][f"{a}:{b}"] = dict(
            total=compare(pooled[a], pooled[b]),
            layers=[compare([x], [y]) for x, y in zip(pooled[a], pooled[b])],
        )
    base = [p.detach().clone() for p in roles.build]
    try:
        for fraction in (1e-5, 1e-4, 1e-3):
            for name, direction in pooled.items():
                dn = norm(direction)
                if dn == 0:
                    continue
                step = fraction * norm(base) / dn
                with torch.no_grad():
                    for p, initial, d in zip(roles.build, base, direction, strict=True):
                        p.copy_(initial - step * d)
                row = dict(direction=name, relative_step=fraction, step=step, after=measure())
                report["interventions"].append(row)
                print("intervention", name, fraction, row["after"], flush=True)
    finally:
        with torch.no_grad():
            for p, initial in zip(roles.build, base, strict=True):
                p.copy_(initial)
    torch.testing.assert_close(torch.tensor(measure()), torch.tensor(before), atol=1e-6, rtol=1e-6)
    with (args.checkpoint / "model.safetensors").open("rb") as f:
        report["checkpoint_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    report.update(
        complete=True, restored=True, peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
