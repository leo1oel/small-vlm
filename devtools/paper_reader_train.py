"""Job-local training instrumentation; checkpoint semantics live in modeling_vlm.

Measure first-sample, first-32 eligible text queries of the first microbatch at
fixed optimizer steps. Bias calibration uses only the very first TRAIN batch;
each layer is calibrated after previous layers, with a DDP-global mean target.
"""

import json
from pathlib import Path

import torch
import torch.distributed as dist
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from vlm.models.modeling_vlm import _source_routed_allowed_mask


def global_mean(x):
    sums = x.sum(-1)
    count = torch.full_like(sums, x.shape[-1])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(sums)
        dist.all_reduce(count)
    return sums / count.clamp_min(1)


def calibrated_bias(log_odds, target=0.45):
    lo = torch.full_like(log_odds[:, 0], -80.0)
    hi = -lo
    for _ in range(24):
        mid = (lo + hi) / 2
        mass = global_mean(torch.sigmoid(log_odds + mid[:, None]))
        lo = torch.where(mass < target, mid, lo)
        hi = torch.where(mass >= target, mid, hi)
    return (lo + hi) / 2


def install_training_audit():
    from vlm.train.vlm_trainer import VLMTrainer

    original = VLMTrainer.compute_loss
    original_create_optimizer = VLMTrainer.create_optimizer

    def create_optimizer(self, model=None):
        # Keep scalar updates representable (especially a calibrated bias near
        # 3, whose BF16 ULP exceeds a 2e-3 Adam update). train() already promotes
        # every trainable tensor before the trainer loads a resume checkpoint;
        # promoting only here, after that load, rounded resumed scalars to BF16.
        # This remains a no-op safety net that keeps Parameter identities.
        target = self.model if model is None else model
        for name, parameter in target.named_parameters():
            if name.endswith(("image_reader_head_gain", "source_balance")):
                parameter.data = parameter.data.float()
        return original_create_optimizer(self, model)

    VLMTrainer.create_optimizer = create_optimizer

    def compute_loss(self, model, inputs, *args, **kwargs):
        step = int(self.state.global_step)
        selected = step in {0, 1, 100, 500, 1000, 5000, 10000, 15000, 20000, 22666}
        if not selected or getattr(self, "_paper_last_audit", -1) == step:
            return original(self, model, inputs, *args, **kwargs)
        # Joint Stage1 alternates image-only and caption microbatches. Calibrate
        # on the first caption batch of step zero, not on an all-image sequence.
        base = self.accelerator.unwrap_model(model)
        if not inputs["labels"].ne(base.config.ignore_index).any():
            return original(self, model, inputs, *args, **kwargs)
        self._paper_last_audit = step
        rows = []

        def make_hook(index):
            @torch.no_grad()
            def hook(module, positional, named):
                hidden = named.get("hidden_states", positional[0] if positional else None)
                image = module._cross_modal_value_image_mask
                if image is None:
                    raise RuntimeError("training audit requires installed image masks")
                image = image[..., 0].bool()
                n, length, _ = hidden.shape
                allowed, additive = _source_routed_allowed_mask(
                    module,
                    named.get("attention_mask"),
                    batch_size=n,
                    query_length=length,
                    key_length=length,
                    device=hidden.device,
                )
                eligible = (~image[0]) & allowed[0, 0].any(-1)
                locations = eligible.nonzero().flatten()[:32]
                if not len(locations):
                    raise RuntimeError("training audit has no text queries")
                d = module.head_dim
                q = module.q_norm(module.q_proj(hidden).view(n, length, -1, d)).transpose(1, 2)
                k = module.k_norm(module.k_proj(hidden).view(n, length, -1, d)).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, *named["position_embeddings"])
                k = repeat_kv(k, module.num_key_value_groups)
                logits = q[:1, :, locations].float() @ k[:1].float().transpose(-1, -2)
                logits = logits * module.scaling + additive[:1, :, locations]
                keys = image[:1, None, None, :]
                image_lse = logits.masked_fill(~keys, -torch.inf).logsumexp(-1)[0]
                text_lse = logits.masked_fill(keys, -torch.inf).logsumexp(-1)[0]
                odds = image_lse - text_lse
                if not torch.isfinite(odds).all():
                    raise RuntimeError("calibration requires both allowed source groups")
                mode = getattr(module, "_source_routed_attention_mode", "none")
                # The installed forward records its mode under this attribute.
                mode = getattr(base.config, "source_routed_attention_mode", mode)
                if mode == "image_bias":
                    if step == 0:
                        module.source_balance.copy_(calibrated_bias(odds))
                    effective = odds + module.source_balance.float()[:, None]
                else:
                    effective = odds
                row = {
                    "layer": index + 1,
                    "unbiased_image_mass_by_head": global_mean(odds.sigmoid()).cpu().tolist(),
                    "image_mass_by_head": global_mean(effective.sigmoid()).cpu().tolist(),
                }
                if mode == "image_bias":
                    row["bias"] = module.source_balance.float().cpu().tolist()
                    if step == 0 and not all(0.3 <= v <= 0.6 for v in row["image_mass_by_head"]):
                        raise RuntimeError("initial bias did not meet calibrated mass range")
                if hasattr(module, "image_reader_head_gain"):
                    from vlm.models.modeling_vlm import _image_reader_gain

                    row["gain"] = _image_reader_gain(module).float().cpu().tolist()
                    row["stored_gain_parameter"] = (
                        module.image_reader_head_gain.float().cpu().tolist()
                    )
                    row["gain_parameter_dtype"] = str(module.image_reader_head_gain.dtype)
                rows.append(row)

            return hook

        handles = [
            layer.self_attn.register_forward_pre_hook(make_hook(i), with_kwargs=True)
            for i, layer in enumerate(base.model.layers)
        ]
        try:
            result = original(self, model, inputs, *args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        if self.is_world_process_zero():
            path = Path(self.args.output_dir) / "reader-training-audit.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "optimizer_step_before_update": step,
                            "scope": "first sample/rank, first32 text queries, first microbatch; DDP head means",
                            "layers": rows,
                        }
                    )
                    + "\n"
                )
        return result

    VLMTrainer.compute_loss = compute_loss


if __name__ == "__main__":
    from run_vlm_with_sdpa_backend import configure_sdpa_backends

    configure_sdpa_backends()
    install_training_audit()
    from vlm.vlm import main_cli

    main_cli()
