"""Real CC12M CE-path, copied initialization, freeze, and checkpoint audit."""

import argparse
import gc
import hashlib
import io
import json
import tarfile
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from PIL import Image
from safetensors import safe_open
from transformers import set_seed

from vlm.config import register_configs
from vlm.data import get_data_args
from vlm.data.energon_wds import WDSChatTaskEncoder, cook_mm_chat_wds
from vlm.models.modeling_vlm import is_visual_expert_param
from vlm.train.set_trainable import set_trainable_params
from vlm.utils import conversation as conversation_lib
from vlm.vlm import load_model

ROOT = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1/cc12m-ce-20260916")
REPO = Path(__file__).resolve().parents[1]
CONFIGS = {
    "dense": "exp-native-cc12m-ce-full",
    "visual-expert": "exp-native-cc12m-visual-expert-ce-full",
}


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def samples():
    """Distinct real images and original captions, before any model sees them."""
    result = []
    with tarfile.open("/gpfs/scrubbed/jiawei/datasets/cc12m-wds/cc12m-train-0000.tar") as tar:
        current = {}
        for member in tar:
            key, suffix = member.name.rsplit(".", 1)
            if current and current["__key__"] != key:
                result.append(current)
                if len(result) == 2:
                    return result
                current = {}
            current.update(__key__=key, __restore_key__=(), __subflavors__={})
            current[suffix] = tar.extractfile(member).read()
    raise RuntimeError("Insufficient complete CC12M samples")


def initial_audit():
    register_configs()
    reports = {}
    shared_hashes = None
    for arm, config in CONFIGS.items():
        with initialize_config_dir(config_dir=str(REPO / "src/vlm/config"), version_base=None):
            cfg = compose(config_name=config)
        set_seed(cfg.trainer.seed)
        model, processor = load_model(cfg.model, cfg.trainer)
        model.config.cross_modal_mask_mode = "image_encoder"
        model.config.cross_modal_mask_window = [1, 28]
        model.config.cross_modal_text_fusion_start_layer = 1
        model.config.loss_chunk_size = 256
        assert not model.config.visual_distill and not model.config.vision_distill_transplant
        assert model.model.vision_model is None and model.config.native_image_rope
        assert not any("reader" in name for name, _ in model.named_parameters())
        set_trainable_params(model, cfg.trainer.unfreeze)
        hashes = {name: digest(p) for name, p in model.named_parameters()}
        shared = {name: value for name, value in hashes.items() if not is_visual_expert_param(name)}
        if shared_hashes is None:
            shared_hashes = shared
        else:
            assert shared == shared_hashes, "Initial shared LM/stem differ between arms"
        if arm == "visual-expert":
            for module in model.model._visual_routed_modules:
                sibling = getattr(module, module._visual_sibling_attr)
                original = dict(module.named_parameters(recurse=False))
                # FFN has nested gate/up/down projections; discard its sibling subtree.
                if module._visual_sibling_attr == "mlp_visual":
                    original = {
                        k: v
                        for k, v in module.named_parameters()
                        if not k.startswith("mlp_visual.")
                    }
                for name, value in sibling.named_parameters():
                    assert torch.equal(value, original[name]), name
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        assert trainable
        if arm == "visual-expert":
            assert all(is_visual_expert_param(name) or "connector" in name for name in trainable)
        conversation_lib.default_conversation = conversation_lib.conv_templates[cfg.trainer.version]
        encoder = WDSChatTaskEncoder(processor, get_data_args(cfg.dataset, cfg.model))
        encoded = [encoder.encode_sample(cook_mm_chat_wds(sample)) for sample in samples()]
        batch = encoder.batch(encoded)
        target_ids = [sample["labels"][sample["labels"] != -100] for sample in encoded]
        for target in target_ids:
            assert (
                target.numel() > 5 and int((target == processor.tokenizer.eos_token_id).sum()) == 1
            )

        def cuda(value):
            if isinstance(value, torch.Tensor):
                return value.cuda()
            if isinstance(value, list):
                return [cuda(item) for item in value]
            return value

        model.cuda().train()
        batch = {key: cuda(value) for key, value in batch.items()}
        output = model(**batch, use_cache=False)
        assert torch.isfinite(output.loss) and output.loss > 0
        output.loss.backward()
        gradients = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                assert parameter.grad is None, name
            elif parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all(), name
                if name.startswith("model.layers.0.") or "connector" in name:
                    gradients[name] = float(parameter.grad.float().norm())
        if arm == "visual-expert":
            for marker in (
                "q_proj.proj_visual",
                "k_proj.proj_visual",
                "v_proj.proj_visual",
                "o_proj.proj_visual",
                "mlp_visual.down_proj",
                "input_layernorm.norm_visual",
            ):
                assert any(marker in name and value > 0 for name, value in gradients.items()), (
                    marker
                )
        assert any("connector" in name and value > 0 for name, value in gradients.items())
        reports[arm] = dict(
            initial_hashes=hashes,
            trainable_names=trainable,
            parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            supervised_tokens=[len(ids) for ids in target_ids],
            loss=float(output.loss),
            first_layer_gradient_norms=gradients,
        )
        del model, processor, encoder, batch, output
        gc.collect()
        torch.cuda.empty_cache()
    (ROOT / "initial-audit.json").write_text(json.dumps(reports, indent=2))
    print(
        "CC12M_INITIAL_AUDIT_VERIFIED",
        {
            arm: {
                k: r[k] for k in ("parameters", "trainable_parameters", "loss", "supervised_tokens")
            }
            for arm, r in reports.items()
        },
        flush=True,
    )


def checkpoint_audit(arm, *, fresh_run_only=False):
    from audit_qwen3_1_7b_arm_e_caption import checkpoint_comparison

    from vlm.inference.eval import generate_response, resolve_conv_mode
    from vlm.inference.eval import load_model as load_inference

    checkpoint = ROOT / arm / "smoke/checkpoint-4"
    resumed = ROOT / arm / "resume-smoke/checkpoint-4"
    reference = json.loads((ROOT / "initial-audit.json").read_text())[arm]
    trainable = set(reference["trainable_names"])
    changed = []
    for shard in checkpoint.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                value = handle.get_tensor(name)
                assert torch.isfinite(value).all(), name
                if name in reference["initial_hashes"]:
                    different = digest(value) != reference["initial_hashes"][name]
                    if name not in trainable:
                        assert not different, f"Frozen parameter changed: {name}"
                    elif different:
                        changed.append(name)
    assert any("connector" in name for name in changed)
    if arm == "visual-expert":
        for marker in ("proj_visual", "mlp_visual", "norm_visual"):
            assert any(marker in name for name in changed), marker
    else:
        assert any("self_attn.q_proj" in name for name in changed)
    # Fresh full training is independent of resume bitwise parity. Keep that
    # unresolved issue explicit rather than claiming a relaxed equality pass.
    comparison = (
        {"status": "unresolved; not a fresh-run release requirement"}
        if fresh_run_only
        else checkpoint_comparison(checkpoint, resumed, max_abs_tolerance=0.0)
    )
    states = [json.loads((p / "trainer_state.json").read_text()) for p in (checkpoint, resumed)]
    assert all(state["global_step"] == 4 for state in states)
    assert states[0]["num_input_tokens_seen"] == states[1]["num_input_tokens_seen"]
    counts = [
        next(row["samples_seen"] for row in reversed(s["log_history"]) if "samples_seen" in row)
        for s in states
    ]
    assert counts == [2048, 2048], counts
    torch.cuda.reset_peak_memory_stats()
    model, processor, _ = load_inference(str(checkpoint), bf16=True)
    assert model.config.plain_caption_terminal == "eos"
    assert model.config.plain_caption_read_token
    assert model.model.vision_model is None and not model.config.visual_distill
    image = Image.open(io.BytesIO(samples()[0]["jpg"])).convert("RGB")
    caption = generate_response(
        model,
        processor,
        "",
        images=image,
        conv_mode=resolve_conv_mode(model.config, pretrained=str(checkpoint)),
        temperature=0.0,
        max_new_tokens=64,
    )
    # This is execution/capacity verification, never a caption-quality screen.
    peak_gib = torch.cuda.max_memory_reserved() / 2**30
    assert peak_gib < 16, f"Not yet qualified for 18GB MIG: {peak_gib}"
    report = dict(
        release_scope="fresh_training_only" if fresh_run_only else "training_and_exact_resume",
        resume=comparison,
        samples_seen=counts,
        changed_tensors=len(changed),
        inference_peak_reserved_gib=peak_gib,
        smoke_caption=caption,
    )
    (ROOT / arm / "smoke-audit.json").write_text(json.dumps(report, indent=2))
    print("CC12M_SMOKE_VERIFIED", arm, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-arm", choices=list(CONFIGS))
    parser.add_argument("--fresh-run-only", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    if args.checkpoint_arm:
        checkpoint_audit(args.checkpoint_arm, fresh_run_only=args.fresh_run_only)
    else:
        initial_audit()
