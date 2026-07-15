"""Audio Δ_swap grounding gate — the audio analog of the S1 vision grounding
panel (devtools/grounding_smoke.py) and the vision swap-robustness probe
(devtools/swap_robustness.py).

Question it answers: is the audio LLM actually LISTENING, or is it just riding
the language prior? Cheap early kill-gate for the log-Mel front-end.

Method (teacher-forced, no generation — one forward per condition):
  For each real (audio, prompt, target) sample, measure the mean cross-entropy of
  the gold target tokens under
    * intact  — the sample's own audio,
    * swap    — a DIFFERENT clip's audio (K donor offsets), same prompt+target,
    * fixed   — the same audio again (identity control; must ~= intact).
  Δ_swap = NLL_swap - NLL_intact. A grounded model has Δ_swap > 0 (swapping the
  audio HURTS the gold target's likelihood — the target depends on what was
  heard); a model using only the language prior has Δ_swap ~= 0. The `fixed`
  control ~= 0 confirms the machinery is symmetric (no spurious asymmetry).

Reports mean intact NLL, per-offset mean Δ_swap and the fraction of samples with
Δ_swap > 0, plus the fixed-control Δ. Track Δ_swap across S1 checkpoints: it
should climb off ~0 as the connector learns to condition on the audio; a run
that stays near 0 is not listening and should be killed early.

Usage (real Azure audio corpus — needs the SAS token in the env; see the task
data-access note):
  python devtools/audio_swap_grounding.py --config pretrain-audio \
      --ckpt <checkpoint_dir_or_empty_for_fresh> --n 64 --k 3 [--cpu] \
      [-- hydra.overrides model=qwen3-0.6b-audio dataset.num_workers=1 ...]

Dry run without the blob (mechanics only, synthetic clips):
  python devtools/audio_swap_grounding.py --synthetic --n 8 --k 3 --cpu

--cpu automatically forces the SDPA attention backend (flash-attn is CUDA-only),
so both examples above run out of the box — no manual attn_implementation override.
"""

import argparse
import io
import statistics as st
import sys
from pathlib import Path

import torch

# Deterministic donor offsets (co-prime-ish), mirroring swap_robustness.py.
OFFSETS = [37, 113, 251, 499, 661]


def _strip_pad(row_ids: torch.Tensor, row_mask: torch.Tensor) -> torch.Tensor:
    return row_ids[row_mask.bool()]


@torch.no_grad()
def _target_nll(model, input_ids, labels, audio) -> float:
    """Mean CE over the gold-target positions for one sample under `audio`."""
    device = model.device
    out = model(
        input_ids=input_ids.unsqueeze(0).to(device),
        attention_mask=torch.ones_like(input_ids).unsqueeze(0).to(device),
        labels=labels.unsqueeze(0).to(device),
        audios=[audio.to(device)],
    )
    return float(out.loss.detach())


def _collect_samples(loader, n, audio_token_index, ignore_index):
    """Pull n audio-bearing samples: (input_ids, labels, audio) with padding
    stripped. Audio-only batches carry one audio tensor per row in `audios`."""
    samples = []
    for batch in loader:
        audios = batch.get("audios")
        if not audios:
            continue
        input_ids, labels, attn = batch["input_ids"], batch["labels"], batch["attention_mask"]
        for b in range(input_ids.shape[0]):
            ids = _strip_pad(input_ids[b], attn[b])
            if int((ids == audio_token_index).sum()) != 1:
                continue  # want exactly one clip per sample for a clean swap
            # Mask-strip labels exactly like ids: the collator LEFT-pads
            # (energon_dataset.py padding_side="left"), so a positional slice
            # would land on the pad prefix → n_supervised=0 → NaN cross-entropy.
            labs = _strip_pad(labels[b], attn[b])
            if int((labs != ignore_index).sum()) == 0:
                continue  # no supervised target tokens → CE would be 0/0 = NaN
            samples.append((ids, labs, audios[b]))
            if len(samples) >= n:
                return samples
    return samples


def _synthetic_samples(n, data_args, audio_token_index, ignore_index):
    """Distinct random clips + an identical prompt/target — a mechanics dry run
    (Δ_swap is meaningless on noise, but the pipeline exercises end to end)."""
    import numpy as np
    import soundfile as sf

    from vlm.data.dataset import load_audio_frames

    sr = int(data_args.audio_sampling_rate)
    prompt, target = [40, 41, 42], [100, 101]
    ids = torch.tensor([audio_token_index] + prompt + target)
    labs = torch.tensor([ignore_index] * (1 + len(prompt)) + target)
    out = []
    for i in range(n):
        wav = (0.1 * np.random.default_rng(i).standard_normal(int((0.6 + 0.1 * i) * sr))).astype(
            "float32"
        )
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="FLAC")
        buf.seek(0)
        out.append((ids.clone(), labs.clone(), load_audio_frames(buf, data_args)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain-audio", help="hydra config name")
    ap.add_argument("--ckpt", default=None, help="checkpoint dir (from_pretrained); default fresh")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--k", type=int, default=3, help="number of donor offsets")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="no blob; random clips (dry run)")
    ap.add_argument("--out", default=None, help="optional json to append results to")
    ap.add_argument("overrides", nargs="*", help="extra hydra overrides")
    args = ap.parse_args()

    from hydra import compose, initialize_config_dir

    from vlm.config import register_configs
    from vlm.data import get_data_args
    from vlm.vlm import CONFIG_PATH, load_model

    register_configs()  # populate the ConfigStore before compose
    overrides = list(args.overrides)
    if args.ckpt:
        overrides.append(f"trainer.from_pretrained={args.ckpt}")
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name=args.config, overrides=overrides)

    # The audio encode path requires the global conversation template to be set;
    # without it every real sample drops (NotImplementedError, version='Unknown').
    # Mirror train.py:289 so the devtool matches the training preprocessing.
    from vlm.utils import conversation as conversation_lib

    conversation_lib.default_conversation = conversation_lib.conv_templates[cfg.trainer.version]

    device = "cpu" if args.cpu else "cuda"
    if args.cpu:
        # flash-attn kernels are CUDA-only, so a CPU run must not build FA2.
        cfg.trainer.attn_implementation = "sdpa"
    model, processor = load_model(cfg.model, cfg.trainer)
    model = model.to(device=device, dtype=torch.float32 if args.cpu else torch.bfloat16)
    model.eval()
    data_args = get_data_args(cfg.dataset, cfg.model)
    aud_tok = model.config.audio_token_index
    ign = model.config.ignore_index

    if args.synthetic:
        samples = _synthetic_samples(args.n, data_args, aud_tok, ign)
    else:
        from vlm.data.energon_dataset import build_energon_train_loader

        loader = build_energon_train_loader(cfg.dataset, processor, data_args, batch_size=8)
        samples = _collect_samples(loader, args.n, aud_tok, ign)
    n = len(samples)
    if n < 2:
        print(f"[swap-audio] only {n} usable samples — need >=2", flush=True)
        sys.exit(1)
    offs = OFFSETS[: args.k]
    print(f"[swap-audio] config={args.config} ckpt={args.ckpt} n={n} offsets={offs}", flush=True)

    intact, fixed, swaps = [], [], {o: [] for o in offs}
    for i, (ids, labs, audio) in enumerate(samples):
        ni = _target_nll(model, ids, labs, audio)
        intact.append(ni)
        fixed.append(_target_nll(model, ids, labs, audio))  # identity control
        for o in offs:
            donor_audio = samples[(i + o) % n][2]
            swaps[o].append(_target_nll(model, ids, labs, donor_audio))
        if (i + 1) % 16 == 0:
            print(f"[swap-audio] {i + 1}/{n}", flush=True)

    mean_intact = st.mean(intact)
    fixed_delta = st.mean(f - i for f, i in zip(fixed, intact, strict=True))
    print(f"\n[swap-audio] mean intact target NLL = {mean_intact:.4f}", flush=True)
    print(f"[swap-audio] fixed-control Δ (should ~=0) = {fixed_delta:+.4f}", flush=True)
    per_off = {}
    for o in offs:
        deltas = [s - i for s, i in zip(swaps[o], intact, strict=True)]
        mean_d = st.mean(deltas)
        frac_pos = sum(d > 0 for d in deltas) / len(deltas)
        per_off[o] = (mean_d, frac_pos)
        print(
            f"[swap-audio]   donor +{o:>3}: mean Δ_swap={mean_d:+.4f}  frac(Δ>0)={frac_pos:.2f}",
            flush=True,
        )
    all_delta = st.mean(m for m, _ in per_off.values())
    print(
        f"\n[swap-audio] mean Δ_swap across offsets = {all_delta:+.4f}  "
        f"(>0 = conditions on audio; ~0 = language prior only — kill-gate)",
        flush=True,
    )

    if args.out:
        import json

        p = Path(args.out)
        blob = json.loads(p.read_text()) if p.exists() else {}
        key = (args.ckpt or "fresh") + "@" + args.config
        blob[key] = dict(
            n=n,
            mean_intact_nll=mean_intact,
            fixed_delta=fixed_delta,
            mean_delta_swap=all_delta,
            per_offset={str(o): dict(mean_delta=m, frac_pos=f) for o, (m, f) in per_off.items()},
        )
        p.write_text(json.dumps(blob, indent=1))
        print(f"[swap-audio] saved -> {p}", flush=True)


if __name__ == "__main__":
    main()
