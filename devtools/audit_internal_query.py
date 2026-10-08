"""Real recap splice/gradient and generation audit for persistent-query smokes."""

import argparse
import io
import json
import tarfile
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from PIL import Image

from vlm.config import register_configs
from vlm.data import get_data_args
from vlm.data.energon_wds import WDSChatTaskEncoder, cook_mm_chat_wds
from vlm.inference.eval import generate_response, load_model
from vlm.utils import conversation as conversation_lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = json.loads((args.checkpoint / "trainer_state.json").read_text())
    assert state["global_step"] == 3
    assert all(float(r["loss"]) > 0 for r in state["log_history"] if "loss" in r)
    register_configs()
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "src/vlm/config"), version_base=None
    ):
        cfg = compose(config_name="exp-native-internal-query-full")
    model, processor, _ = load_model(str(args.checkpoint), bf16=True)
    assert model.config.cross_modal_mask_mode == "internal_query"
    assert model.config._attn_implementation == "sdpa_xmodal"
    assert model.model.vision_model is None
    assert model.config.plain_caption_terminal == "eos"
    assert model.config.plain_caption_read_token
    assert tuple(model.learnable_query.shape) == (64, 1024)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    encoder = WDSChatTaskEncoder(processor, get_data_args(cfg.dataset, cfg.model))
    sample = {}
    shard = Path(cfg.dataset.wds_path) / "shards/encoder-recap-clean-v1-000000.tar"
    with tarfile.open(shard) as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, suffix = member.name.rsplit(".", 1)
            if sample and sample["__key__"] != key:
                break
            sample.update(__key__=key, __restore_key__=(), __subflavors__={})
            sample[suffix] = tar.extractfile(member).read()
    encoded = encoder.encode_sample(cook_mm_chat_wds(sample))
    batch = encoder.batch([encoded])

    def cuda(value):
        if isinstance(value, torch.Tensor):
            return value.cuda()
        if isinstance(value, list):
            return [cuda(x) for x in value]
        return value

    batch = {k: cuda(v) for k, v in batch.items()}
    snapshots = []
    original_splice = model.prepare_inputs_labels_for_multimodal

    def splice(*a, **kw):
        result = original_splice(*a, **kw)
        if result[4] is not None:
            snapshots.append(
                tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in result)
            )
        return result

    model.prepare_inputs_labels_for_multimodal = splice
    # Gradient audit is CE-only in eval mode: no teacher is loaded, and only
    # query embeddings require grads to fit on MIG. Production trains all LM parameters.
    model.requires_grad_(False)
    model.learnable_query.requires_grad_(True)
    model.config.loss_chunk_size = 256
    loss = model(**batch, use_cache=False).loss
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    gradient = float(model.learnable_query.grad.float().norm())
    assert gradient > 0
    model.zero_grad(set_to_none=True)
    train = snapshots[-1]
    labels, image_ids, query_ids = train[5:8]
    assert int(query_ids.ge(0).sum()) == 64
    assert labels[query_ids.ge(0)].eq(-100).all()
    assert labels[image_ids.ge(0)].eq(-100).all()
    assert int(labels.eq(processor.tokenizer.eos_token_id).sum()) == 1
    predictor = int(labels[0].ne(-100).nonzero()[0]) - 1
    assert predictor > int(query_ids[0].ge(0).nonzero()[-1])
    route = model.model.layers[0].self_attn.q_proj._visual_mask.squeeze(-1).bool()
    assert torch.equal(route, image_ids.ge(0)), "queries incorrectly use visual projections"
    with torch.inference_mode():
        inference_batch = {k: v for k, v in batch.items() if k != "labels"}
        expected = model(**inference_batch, use_cache=False).logits[:, predictor].float().clone()

    generated_logits = []

    def capture(_module, _args, output):
        if not generated_logits:
            generated_logits.append(output.logits[:, -1].float().detach().clone())

    handle = model.register_forward_hook(capture)
    reader_calls = [0] * len(model.model.layers)
    handles = []
    for index, layer in enumerate(model.model.layers):
        projection = getattr(layer.self_attn, "conditional_image_o_proj", None)
        if projection is not None:

            def count(_m, _a, _o, index=index):
                reader_calls[index] += 1

            handles.append(projection.register_forward_hook(count))
    image_bytes = next(sample[x] for x in ("jpg", "png", "webp", "jpeg") if x in sample)
    with Image.open(io.BytesIO(image_bytes)) as image:
        caption = generate_response(
            model, processor, "", images=image.convert("RGB"), conv_mode="plain", max_new_tokens=16
        )
    handle.remove()
    for h in handles:
        h.remove()
    model.prepare_inputs_labels_for_multimodal = original_splice
    generation = snapshots[-1]
    assert int(generation[7].ge(0).sum()) == 64
    torch.testing.assert_close(generation[4], train[4][:, : predictor + 1], rtol=0, atol=0)
    error = float((generated_logits[0] - expected).abs().max())
    torch.testing.assert_close(generated_logits[0], expected, atol=0.125, rtol=0.01)
    assert reader_calls == ([0] * 28 if model.config.source_conditional_reuse_text_o else [1] * 28)
    assert all(layer.self_attn._xmodal_blocked_image_keys is None for layer in model.model.layers)
    report = dict(
        checkpoint=str(args.checkpoint),
        complete=True,
        sample_key=sample["__key__"],
        parameters=sum(p.numel() for p in model.parameters()),
        supervised_tokens=int(labels.ne(-100).sum()),
        image_rows=int(image_ids.ge(0).sum()),
        query_rows=64,
        ce_loss=float(loss),
        query_ce_gradient_norm=gradient,
        train_generation_prefix_exact=True,
        prefill_logit_max_error=error,
        reader_calls_across_16_token_generation=reader_calls,
        smoke_caption=caption,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        limitation="Engineering check only; not caption quality or exact-resume parity",
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
