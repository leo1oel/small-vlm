"""Forward+backward step time at the 0.6B shape (random weights, synthetic 256-patch
images), under the default training-throughput levers, on whatever single GPU the job
holds: SMA-66's R-JOINT and P+SEP beside the arms with measured merlin step times
(N-dist, R-SEP, S-own) and SMA-65's P and P+R. Ratios, not absolute times, carry over.
P-none has P's architecture and step. Adapted from SMA-65's setup/bench_step.py."""

import gc
import json
import statistics
import sys
import time
import types

import torch
from test_caption_structure import tiny_model
from test_inference import _BASE_CONFIG

from vlm.models.modeling_vlm import init_self_distill_teacher
from vlm.train.throughput import configure_training_throughput

out_path = sys.argv[1]
samples = int(sys.argv[2]) if len(sys.argv) > 2 else 6
caption = int(sys.argv[3]) if len(sys.argv) > 3 else 84
full = _BASE_CONFIG.to_dict()
LAYERS = int(full["num_hidden_layers"])
SHAPE = {
    key: full[key]
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "tie_word_embeddings",
    )
}
BASE = dict(
    SHAPE,
    num_hidden_layers=LAYERS,
    layer_types=["full_attention"] * LAYERS,
    max_position_embeddings=4096,
    source_routed_attention_mode="none",
    attn_implementation="sdpa_xmodal",
    vision_distill_transplant_num_layers=LAYERS,
    cross_modal_mask_window=[1, LAYERS],
    vision_config={
        "patch_size": 16,
        "pooling_kernel_size": 1,
        "max_soft_tokens": 256,
        "hf_name": None,
        "hidden_size": 768,
    },
    connector_config={
        "name": "raw_patch",
        "type": "raw_patch",
        "mm_embed_dim": 32,
        "mm_posemb_size": 256,
    },
    loss_chunk_size=256,
    eos_token_id=151645,
    pad_token_id=151643,
)
SD = dict(self_distill=True, self_distill_two_pass_ce_weight=1.0, self_distill_kl_weight=1.0)
OWN = dict(SD, self_distill_teacher_norms=True, self_distill_teacher_connector=True)
P = dict(OWN, self_distill_single_pass_ce=False, self_distill_kl_weight=0.0)
PR = dict(P, self_distill_second_pass_image_reader=True)
PSEP = dict(PR, self_distill_second_pass_separate_sources=True)
RSEP = dict(source_routed_attention_mode="conditional_image_reader", source_conditional_separate_sources=True)
RJOINT = dict(RSEP, source_conditional_joint_mass=True)
ARMS = {
    "n-dist": {},
    "r-sep": RSEP,
    "r-joint": RJOINT,
    "s-own": OWN,
    "p": P,
    "p+r": PR,
    "p+sep": PSEP,
}


def batch(device):
    torch.manual_seed(0)
    ids = torch.randint(10, 150000, (samples, caption + 2))
    ids[:, 0] = -200
    ids[:, -1] = 151645
    grid = torch.stack(torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij"), -1)
    return dict(
        input_ids=ids.to(device),
        labels=ids.masked_fill(ids.lt(0), -100).to(device),
        attention_mask=torch.ones_like(ids).to(device),
        images=[torch.randn(256, 768, device=device) for _ in range(samples)],
        image_position_ids=[grid.reshape(-1, 2).flip(-1).to(device) for _ in range(samples)],
        use_cache=False,
    )


levers = types.SimpleNamespace(
    bf16=True,
    fp16=False,
    throughput_levers=True,
    autocast_activations=True,
    routed_expert_select=True,
    routed_expert_rows=False,
    flex_attention=True,
    flex_causal_attention=True,
    fused_linear_ce_chunk_size=4096,
    fused_elementwise_kernels=True,
    compile_decoder_layers=False,
    tower_visual_rows_only=True,
    compile_tower_layers=False,
    slice_image_padding=False,
    loss_chunk_size=256,
)
results = {"samples": samples, "caption_tokens": caption, "gpu": torch.cuda.get_device_name()}
for name, flags in ARMS.items():
    model = tiny_model(**{**BASE, **flags})
    if getattr(model.model, "self_distill_teacher", None) is not None:
        init_self_distill_teacher(model.model)
    model = model.cuda().train()
    record = configure_training_throughput(model, levers)
    data = batch("cuda")
    times = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(12):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**data).loss
        loss.backward()
        torch.cuda.synchronize()
        if step >= 3:
            times.append(time.perf_counter() - start)
    results[name] = {
        "median_s": statistics.median(times),
        "times_s": times,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "parameters": sum(p.numel() for p in model.parameters()),
        "loss": float(loss),
        "levers": record,
    }
    print(name, json.dumps({k: v for k, v in results[name].items() if k != "levers"}), flush=True)
    del model, loss, data
    gc.collect()
    torch.cuda.empty_cache()
for name in ARMS:
    results[name]["ratio_to_s_own"] = results[name]["median_s"] / results["s-own"]["median_s"]
    results[name]["ratio_to_r_sep"] = results[name]["median_s"] / results["r-sep"]["median_s"]
    results[name]["ratio_to_n_dist"] = results[name]["median_s"] / results["n-dist"]["median_s"]
json.dump(results, open(out_path, "w"), indent=1)
print(json.dumps({n: round(results[n]["ratio_to_s_own"], 4) for n in ARMS}))
print(json.dumps({n: round(results[n]["ratio_to_r_sep"], 4) for n in ARMS}))
