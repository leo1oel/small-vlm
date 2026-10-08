"""GPU audit of fresh matched initialization, final loss and native inference."""

import gc
import hashlib
import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from transformers import set_seed

from vlm.config import register_configs
from vlm.vlm import load_model

ROOT = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-direct-matched-20260906")
REPO = Path(__file__).resolve().parents[1]


def main():
    register_configs()
    results = {}
    baseline = None
    for arm in ("ce", "distill"):
        with initialize_config_dir(config_dir=str(REPO / "src/vlm/config"), version_base=None):
            cfg = compose(
                config_name="exp-native-direct-caption-full",
                overrides=[
                    f"model.visual_distill.enabled={str(arm == 'distill').lower()}",
                ],
            )
        set_seed(cfg.trainer.seed)
        model, processor = load_model(cfg.model, cfg.trainer)
        # vlm() installs these runtime fields before train(); match that path.
        model.config.cross_modal_mask_mode = "image_encoder"
        model.config.cross_modal_mask_window = [1, 28]
        model.config.cross_modal_text_fusion_start_layer = 1
        model.config.visual_distill_weight = float(cfg.trainer.visual_distill_weight)
        model.config.loss_chunk_size = int(cfg.trainer.loss_chunk_size)
        shared = {
            k: hashlib.sha256(
                v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            for k, v in model.state_dict().items()
            if not k.startswith("visual_distill_head.")
        }
        if baseline is None:
            baseline = shared
        else:
            assert shared == baseline, [k for k in shared if shared[k] != baseline[k]]
        assert not model.config.vision_distill_transplant
        assert not model.config.visual_expert and model.config.native_image_rope
        assert model.model.vision_model is None
        assert not any("reader" in k or "visual_o_proj" in k for k in shared)
        model.cuda().train()
        ids = torch.tensor(
            [
                [-200]
                + processor.tokenizer.encode("\nA photograph of a dog.", add_special_tokens=False)
                + [processor.tokenizer.eos_token_id]
            ],
            device="cuda",
        )
        raw = torch.linspace(0, 1, 256 * 768, device="cuda", dtype=torch.bfloat16).reshape(256, 768)
        coords = torch.tensor([[x, y] for y in range(16) for x in range(16)], device="cuda")
        batch = dict(
            input_ids=ids,
            labels=ids.masked_fill(ids < 0, -100),
            attention_mask=torch.ones_like(ids),
            images=[raw],
            image_position_ids=[coords],
            use_cache=False,
        )
        output = model(**batch)
        assert torch.isfinite(output.loss) and output.loss > 0
        output.loss.backward()
        assert model.model.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
        if arm == "distill":
            assert model.visual_distill_head.layers == []
            assert model.visual_distill_head.proj.weight.grad.abs().sum() > 0
            assert not any(p.requires_grad for p in model._distill_teacher[0].model.parameters())
        results[arm] = dict(
            loss=float(output.loss),
            shared_tensor_count=len(shared),
            parameters=sum(p.numel() for p in model.parameters()),
        )
        # Generation must never call a training-only teacher or projection.
        model.eval()
        if arm == "distill":

            def forbidden(*args, **kwargs):
                raise AssertionError("teacher/head executed during generation")

            model._distill_teacher[0].encode_naflex = forbidden
            model.visual_distill_head.forward = forbidden
        with torch.no_grad():
            generated = model.generate(
                inputs=ids[:, :2],
                attention_mask=torch.ones_like(ids[:, :2]),
                images=[raw],
                image_position_ids=[coords],
                max_new_tokens=4,
                do_sample=False,
                bos_token_id=processor.tokenizer.eos_token_id,
            )
        results[arm]["generated_length"] = int(generated.shape[-1])
        del model, processor, output, batch
        gc.collect()
        torch.cuda.empty_cache()
    results["matched_initialization"] = True
    (ROOT / "initial-audit.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
