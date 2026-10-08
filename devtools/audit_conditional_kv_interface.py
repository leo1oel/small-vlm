"""Gate the full K/V run on real resume, teacher-prefix parity and teacher-free inference."""

import json
from pathlib import Path

import torch
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import reference_inputs
from PIL import Image
from safetensors import safe_open

from vlm.inference.eval import generate_response, load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib


@torch.inference_mode()
def main():
    root = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1/conditional-kv-interface-20260914")
    checkpoint = root / "smoke/checkpoint-3"
    resume = root / "resume-smoke/checkpoint-3"
    rows = []
    for path in (checkpoint, resume):
        state = json.loads((path / "trainer_state.json").read_text())
        assert state["global_step"] == 3
        logs = [r for r in state["log_history"] if "loss" in r]
        assert all(r["kv_interface_finite"] == 1 and r["kv_interface_rows"] > 0 for r in logs)
        assert not any(k.startswith("retention_") for r in logs for k in r)
        assert all(torch.isfinite(torch.tensor(r["loss"])) for r in logs)
        rows.append(logs[-1])
    for key in ("loss", "num_input_tokens_seen", "samples_seen", "kv_interface_loss"):
        assert abs(rows[0][key] - rows[1][key]) < 1e-4, key
    maximum = (0.0, "")
    with (
        safe_open(checkpoint / "model.safetensors", framework="pt") as a,
        safe_open(resume / "model.safetensors", framework="pt") as b,
    ):
        assert set(a.keys()) == set(b.keys())
        assert not any("teacher" in k or "continued_distill" in k for k in a.keys())
        for key in a.keys():
            error = (a.get_tensor(key).float() - b.get_tensor(key).float()).abs().max().item()
            maximum = max(maximum, (error, key))
        assert maximum[0] < 1e-4, maximum
    torch.backends.cuda.enable_cudnn_sdp(False)
    student, processor, _ = load_model(str(checkpoint), bf16=False, device="cuda")
    assert student.config.kv_interface_distill and not student.config.vision_distill_continue
    assert student.config.kv_interface_layers == list(range(1, 29))
    assert not hasattr(student, "_kv_interface_teacher")
    assert getattr(student.model, "vision_model", None) is None
    image = Image.open("/gpfs/scrubbed/jiawei/benchmarks/CAPEval/data/image/DK001.jpg").convert(
        "RGB"
    )
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    generation = dict(query="", images=image, conv_mode="plain", temperature=0.0, max_new_tokens=16)
    text = generate_response(student, processor, **generation)
    student.config.kv_interface_distill = False
    assert text == generate_response(student, processor, **generation)
    teacher, teacher_processor, _ = load_model(
        student.config.kv_interface_teacher_checkpoint, bf16=False, device="cuda"
    )
    teacher.requires_grad_(False)
    for key in ("hidden_size", "head_dim", "num_key_value_heads", "num_attention_heads"):
        assert getattr(student.config, key) == getattr(teacher.config, key), key
    assert getattr(teacher.config, "cross_modal_mask_mode", "none") == "none"
    ids, labels, data = reference_inputs(
        teacher, teacher_processor, "A red cup sits on a wooden table beside a window."
    )
    media = prepare_media_inputs(teacher, teacher_processor, [image], [], data)
    batch = prepare_backbone_batch(teacher, ids, torch.ones_like(ids), labels, media)
    mask = batch.image_block_ids >= 0
    end = int(mask.nonzero()[:, 1].max()) + 1
    captures = {}
    handles = []

    def capture(key):
        return lambda _m, _a, out: captures.__setitem__(key, out.detach().clone())

    for i, layer in enumerate(teacher.model.layers):
        handles += [
            layer.self_attn.k_norm.register_forward_hook(capture((i, "k"))),
            layer.self_attn.v_proj.register_forward_hook(capture((i, "v"))),
        ]
    positions = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
    teacher.model(
        inputs_embeds=batch.inputs_embeds,
        attention_mask=batch.attention_mask,
        position_ids=positions,
        use_cache=False,
    )
    full = {k: v[mask].clone() for k, v in captures.items()}
    teacher.model(
        inputs_embeds=batch.inputs_embeds[:, :end],
        attention_mask=batch.attention_mask[:, :end],
        position_ids=positions[:, :end],
        use_cache=False,
    )
    errors = {}
    for key, expected in full.items():
        actual = captures[key][mask[:, :end]]
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        errors[str(key)] = (actual - expected).abs().max().item()
    for h in handles:
        h.remove()
    report = dict(
        resume_max_parameter_error=maximum,
        final_smoke_metrics=rows[0],
        teacher_prefix_max_error=max(errors.values()),
        teacher_prefix_errors=errors,
        full_teacher_tokens=batch.inputs_embeds.shape[1],
        prefix_teacher_tokens=end,
        student_parameters=sum(p.numel() for p in student.parameters()),
        teacher_free_inference_identical=True,
        complete=True,
    )
    (root / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
