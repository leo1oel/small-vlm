"""Launch the training arms of the "How native are native VLMs" campaign, one command per arm.

Every arm of the design report's Phases 1a, 1b and 2 (docs/campaign-training.md lists
them with their commands) is a named entry of ARMS: a Hydra config, a model file per
Qwen3 size, the inputs it reads and the factor it varies. One launcher runs all of
them, with the arm, the model size and the seed as its arguments:

  devtools/campaign.py list                           # every arm, its experiment and sizes
  devtools/campaign.py show  <arm> --size 0.6b         # the slice, overrides and run directory
  devtools/campaign.py submit <arm> --size 0.6b --seed 42 [--schedule wsd|wsd-0.33m] [--mode smoke|bench]
                                                      [--throughput fast]
  devtools/campaign.py preflight                      # the cluster check before Phase 1a
  devtools/campaign.py bench-summary <run dir>        # throughput of a 150-step bench run

`submit` hands devtools/train_campaign.slurm to devtools/submit.sh with the slice of the
size (GPUs, nodes, CPUs and memory from the cluster profile); inside the job, `plan`
turns the same arguments into the Hydra overrides and the run directory.

The 64k-token step contract: every size trains 64,000 tokens per optimizer step,
0.6B as 4 GPUs x GA 2 x 8k tokens, 1.7B as 8 x 1 x 8k, 4B and 8B as 16 x 1 x 4k (with
DeepSpeed ZeRO-2, whose fp32 master partitions replace DDP's fp32 parameters). A full
run refuses any other slice, and the first full run of a size under a campaign root
records its slice and cluster in <root>/slices/<size>.json, after which every run of
that size under the root must match it, so slicing never becomes a confound and a
comparison never spans two clusters.

`--throughput fast` is the faster profile for a new campaign line only: compiled decoder
(and ARM-E tower) layers, row-routed visual experts, and a size whose slice accumulates
gradients runs half as many microbatches of twice the tokens (0.6B: 4 x GA 1 x 16k). It
changes rounding and how the loss weights microbatches, so the slice record holds it and a
root never mixes profiles
(docs/training-throughput.md, "Row-routed experts and the fast profile").
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from worker_preflight import DirLock

REPO = Path(__file__).resolve().parents[1]
TOKENS_PER_STEP = 64_000
SEED_ORIGIN = 42  # seed 42 keeps the energon sample order of every earlier run


@dataclass(frozen=True)
class Size:
    name: str
    hf_name: str
    layers: int
    gpus: int
    grad_accum: int
    token_budget: int
    deepspeed: str | None
    # Stage-1 (ImageNet distillation) slice: global batch 1024 images.
    stage1_gpus: int
    stage1_per_device: int

    @property
    def slug(self) -> str:
        return self.name.replace(".", "p")

    def stage1_grad_accum(self, gpus: int) -> int:
        per_step = gpus * self.stage1_per_device
        if 1024 % per_step:
            raise ValueError(f"{gpus} GPUs x {self.stage1_per_device} images do not divide 1024")
        return 1024 // per_step


SIZES = {
    size.name: size
    for size in (
        Size("0.6b", "Qwen/Qwen3-0.6B", 28, 4, 2, 8000, None, 4, 128),
        Size("1.7b", "Qwen/Qwen3-1.7B", 28, 8, 1, 8000, None, 8, 16),
        Size("4b", "Qwen/Qwen3-4B", 36, 16, 1, 4000, "zero2.json", 16, 8),
        Size("8b", "Qwen/Qwen3-8B", 36, 16, 1, 4000, "zero2.json", 16, 4),
    )
}
for _size in SIZES.values():
    assert _size.gpus * _size.grad_accum * _size.token_budget == TOKENS_PER_STEP, _size

# Stage-1 checkpoints that exist (under VLM_CHECKPOINTS; docs/clusters/data.md). 4B and 8B
# have none until the campaign's own Stage-1 run of that size, passed with --stage1.
STAGE1_DEFAULTS = {
    "0.6b": "campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520",
    "1.7b": "campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b/checkpoint-12520",
}

# Other caption datasets an arm can read, by the profile variable that overrides them:
# LLaVA-ReCap-558K as staged on Azure (fetch_azure_assets.py --only llava-recap-558k).
DATA_DEFAULTS = {"VLM_RECAP558K_WDS": "yiming/llava-recap-558k"}

# Caption-sample ladder of E1.2 in optimizer steps of 64k tokens: 1.33M samples are the
# 22,667 steps of Phase 1, the other rungs scale with it (0.33M and 5.3M nested by 4x).
LADDER = {"0.05m": 850, "0.1m": 1700, "0.33m": 5667, "1.33m": 22667, "5.3m": 90668}
COOLDOWN_FRACTION = 0.2
WSD_WARMUP_STEPS = 680  # Phase 1's 3% of 22,667, absolute so every branch shares it
PHASE1_STEPS = 22667
MILESTONES = (1000, 2500, 5000, 10000, 22667)
# --throughput fast: the opt-in levers it turns on (the microbatch change is in make_plan).
THROUGHPUT_FAST = (
    "trainer.compile_decoder_layers=true",
    "trainer.compile_tower_layers=true",
    "trainer.routed_expert_rows=true",
)


def cooldown_steps(total: int) -> int:
    return round(COOLDOWN_FRACTION * total)


def branch_step(total: int) -> int:
    """The main WSD run's step a cooldown branch of `total` steps starts from."""
    return total - cooldown_steps(total)


@dataclass(frozen=True)
class Arm:
    name: str
    config: str
    experiment: str
    phase: str
    summary: str
    # Model file per size: "qwen3-{size}-<model>"; None keeps the config's model.
    model: str | None = None
    sizes: tuple[str, ...] = ("0.6b", "1.7b", "4b", "8b")
    # Where --stage1 goes: the native transplant or the external tower.
    stage1: str | None = None
    stage1_defaults: dict[str, str] = field(default_factory=dict)
    # A Stage-1 arm whose final checkpoint under the same campaign root and seed is the
    # default --stage1, for a Stage-2 arm that reads a Stage-1 trained in its experiment.
    stage1_from: str | None = None
    # Reads its training images from the Hugging Face Hub, so the job keeps the Hub online.
    hub_online: bool = False
    # Hydra keys that receive --teacher (an external VLM checkpoint, usually X-sig's).
    teacher_keys: tuple[str, ...] = ()
    # Needs --init-state (a safetensors of initial weights, devtools/campaign_init_state.py).
    init_state: bool = False
    # Reads another caption dataset (its wds_path from this environment variable).
    data_env: str | None = None
    overrides: tuple[str, ...] = ()
    max_steps: int = PHASE1_STEPS
    kind: str = "caption"  # caption | stage1
    # A second pass over the same samples: the stream restarts at each pass boundary.
    passes: int = 1
    design_call: str | None = None

    def model_file(self, size: str) -> str | None:
        return None if self.model is None else f"qwen3-{size}-{self.model}"


NATIVE = "native-arm-e-text-init"
NATIVE_DIST = "siglip2-naflex-arm-e-attn-copy-transplant"
TOWER_DIST = "arm-e-encoder"
TOWER_NONE = "arm-e-encoder-text-init"
SIGLIP2 = "siglip2-naflex"
CONDITIONAL = "siglip2-naflex-arm-e-conditional-image-reader"
SMALL = ("0.6b", "1.7b")
RETENTION = (
    "model.vision_distill_transplant.continue_distillation=true",
    "model.vision_distill_transplant.distillation_weight=1.0",
)
D24 = {
    "layerwise": "campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise/checkpoint-12520",
    "intermediate-only": "stage1-layer-target-20260916/intermediate-only/full/checkpoint-12520",
    "final-target": "stage1-layer-target-20260916/final-target/full/checkpoint-12520",
}
N2_CONNECTOR = (
    "trainer.unfreeze.train_language_model=false",
    "trainer.unfreeze.train_vision_model=false",
    "trainer.unfreeze.train_connector=true",
    "trainer.learning_rate.connector_learning_rate=1e-3",
    "trainer.milestone_save_steps=[0,500,1000,2000]",
)


def _arms() -> list[Arm]:
    arms = [
        # E1.1: interface x visual prior, CE only (Phase 1a at 0.6B, 1b at 1.7B, 2 ladder).
        Arm(
            "n-none",
            "exp-campaign-n-none",
            "E1.1",
            "1a",
            "native ARM-E, language-copy visual Q/K/V/O, fresh stem, no Stage-1",
            NATIVE,
        ),
        Arm(
            "n-dist",
            "exp-campaign-n-dist",
            "E1.1",
            "1a",
            "native ARM-E transplanted from the ImageNet-distilled Stage-1, CE only",
            NATIVE_DIST,
            stage1="transplant",
        ),
        Arm(
            "x-none",
            "exp-campaign-x-none",
            "E1.1",
            "1a",
            "external untrained ARM-E tower (language-copy init, the LM's own FFN) + MLP connector",
            TOWER_NONE,
        ),
        Arm(
            "x-dist",
            "exp-campaign-x-dist",
            "E1.1",
            "1a",
            "external ARM-E Stage-1 tower (the LM's own FFN) + MLP connector",
            TOWER_DIST,
            stage1="tower",
        ),
        Arm(
            "x-sig",
            "exp-campaign-x-sig",
            "E1.1",
            "1a",
            "external SigLIP2-so400m NaFlex tower + MLP connector",
            SIGLIP2,
        ),
        # D2.1: the retention twin of N-dist on the factorial's slice shape.
        Arm(
            "n-dist-ret",
            "exp-campaign-n-dist-ret",
            "D2.1",
            "1a",
            "N-dist plus final-layer retention distillation (w = 1)",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
        ),
        # N2 cross-wiring: a fresh connector between one arm's frozen LM and another's frozen tower.
        Arm(
            "n2a-sig-tower-ndist-lm",
            "exp-campaign-n2-cross-wiring",
            "N2",
            "1a",
            "X-sig's trained tower read by N-dist's frozen language model through a fresh connector",
            SIGLIP2,
            SMALL,
            init_state=True,
            overrides=N2_CONNECTOR,
            max_steps=2000,
        ),
        Arm(
            "n2b-ndist-tower-sig-lm",
            "exp-campaign-n2-cross-wiring",
            "N2",
            "1a",
            "N-dist's caption-trained backbone as a frozen tower read by X-sig's frozen LM",
            TOWER_NONE,
            SMALL,
            init_state=True,
            overrides=N2_CONNECTOR,
            max_steps=2000,
        ),
        # D2.2: retention weight and schedule.
        Arm(
            "d22-ret-w03",
            "exp-campaign-n-dist-ret",
            "D2.2",
            "1b",
            "retention weight 0.3",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            overrides=("model.vision_distill_transplant.distillation_weight=0.3",),
        ),
        Arm(
            "d22-ret-w3",
            "exp-campaign-n-dist-ret",
            "D2.2",
            "1b",
            "retention weight 3",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            overrides=("model.vision_distill_transplant.distillation_weight=3.0",),
        ),
        Arm(
            "d22-ret-cosine",
            "exp-campaign-n-dist-ret",
            "D2.2",
            "1b",
            "retention weight cosine-decayed from 1 to 0",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            overrides=("model.vision_distill_transplant.distillation_weight_schedule=cosine",),
        ),
        Arm(
            "d22-ret-first-half",
            "exp-campaign-n-dist-ret",
            "D2.2",
            "1b",
            "retention weight 1 for the first half, 0 after",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            overrides=(
                "model.vision_distill_transplant.distillation_weight_schedule=first_fraction",
                "model.vision_distill_transplant.distillation_weight_fraction=0.5",
            ),
        ),
        # D2.3: distillation teacher; the SigLIP2 Stage-1 with an fp32 teacher is s1-arm-e.
        Arm(
            "s1-arm-e",
            "exp-campaign-s1-arm-e",
            "D2.3/E1.2",
            "1b",
            "Stage-1 ARM-E ImageNet distillation, final-only, fp32 SigLIP2 teacher, 10 epochs",
            "native16",
            kind="stage1",
            max_steps=12520,
        ),
        # SMA Stage-1 data: the same Stage-1 on a streamed Hugging Face mixture, and the two
        # E1.1 interfaces read from it; n-dist and x-dist give the ImageNet prior's pair.
        Arm(
            "s1-arm-e-mix",
            "exp-campaign-s1-arm-e-mix",
            "S1-data",
            "1b",
            "the ImageNet Stage-1 N-dist reads (bf16-autocast teacher), images streamed from ImageNet + CC12M + Places365 + Docmatix + WebSight",
            "native16",
            ("0.6b",),
            kind="stage1",
            max_steps=12520,
            hub_online=True,
        ),
        *(
            Arm(
                f"{base}-mix",
                f"exp-campaign-{base}",
                "S1-data",
                "1b",
                f"{label} from the mixed-data Stage-1 (s1-arm-e-mix) instead of the ImageNet one",
                model,
                ("0.6b",),
                stage1=stage1,
                stage1_from="s1-arm-e-mix",
            )
            for base, label, model, stage1 in (
                ("n-dist", "N-dist", NATIVE_DIST, "transplant"),
                ("x-dist", "X-dist", TOWER_DIST, "tower"),
            )
        ),
        # D2.4: supervision depth, CE-only Stage-2 from existing fp32-trained Stage-1 checkpoints.
        *(
            Arm(
                f"d24-{name}",
                "exp-campaign-n-dist",
                "D2.4",
                "1b",
                f"N-dist from the {name} Stage-1 checkpoint",
                NATIVE_DIST,
                ("0.6b",),
                stage1="transplant",
                stage1_defaults={"0.6b": path},
            )
            for name, path in D24.items()
        ),
        # D2.5: direct distillation from step 0, no Stage-1.
        Arm(
            "d25-direct",
            "exp-campaign-d25-direct",
            "D2.5",
            "1b",
            "N-none plus final-layer SigLIP2 distillation from step 0",
            NATIVE,
            SMALL,
            design_call="equal-compute step count vs two-stage (pass --max-steps)",
        ),
        # D2.6: behaviour distillation from X-sig.
        Arm(
            "d26-logit-kd",
            "exp-campaign-d26-logit-kd",
            "D2.6",
            "1b",
            "N-dist plus caption-token logit KD from X-sig",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            teacher_keys=("model.final_token_distill.teacher_checkpoint",),
        ),
        Arm(
            "d26-attn-kd",
            "exp-campaign-d26-attn-kd",
            "D2.6",
            "1b",
            "N-dist plus text-to-image attention-map KD from X-sig at matched layers",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            teacher_keys=("model.attention_routing_distill.teacher_checkpoint",),
        ),
        Arm(
            "d26-both-kd",
            "exp-campaign-d26-both-kd",
            "D2.6",
            "1b",
            "logit and attention-map KD from X-sig",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            teacher_keys=(
                "model.final_token_distill.teacher_checkpoint",
                "model.attention_routing_distill.teacher_checkpoint",
            ),
        ),
        # D2.7: visual-path learning rate (visual Q/K/V/O and the patch stem).
        *(
            Arm(
                f"d27-{base}-vlr{k}",
                f"exp-campaign-{base}",
                "D2.7",
                "1b",
                f"{label} with the visual Q/K/V/O and patch stem at {k}x the LR",
                model,
                SMALL,
                stage1=stage1,
                overrides=(
                    f"model.separate_image_reader.visual_lr_multiplier={k}",
                    f"trainer.learning_rate.connector_learning_rate={2e-5 * k:.0e}",
                ),
            )
            for base, label, model, stage1 in (
                ("n-dist", "N-dist", NATIVE_DIST, "transplant"),
                ("n-none", "N-none", NATIVE, None),
            )
            for k in (3, 10)
        ),
        # D2.8: readers in fp32, all with retention.
        Arm(
            "d28-control",
            "exp-campaign-n-dist-ret",
            "D2.8",
            "1b",
            "reader control: N-dist with retention (= n-dist-ret)",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
        ),
        Arm(
            "d28-conditional",
            "exp-campaign-d28-conditional",
            "D2.8",
            "1b",
            "conditional image reader (separate zero-init W_O)",
            CONDITIONAL,
            SMALL,
            stage1="transplant",
        ),
        Arm(
            "d28-avr",
            "exp-campaign-d28-avr",
            "D2.8",
            "1b",
            "query-gated conditional reader (AVR)",
            None,
            ("0.6b",),
            stage1="transplant",
        ),
        Arm(
            "d28-kv-copy",
            "exp-campaign-d28-kv-copy",
            "D2.8",
            "1b",
            "separate image-only reader with K/V copied from text, zero-init O",
            None,
            ("0.6b",),
            stage1="transplant",
        ),
        # PORTAL (arXiv 2610.18598): closed-form initializations from devtools/portal_init.py.
        Arm(
            "pt1-x-sig",
            "exp-campaign-x-sig",
            "PT1",
            "1b",
            "X-sig with a PORTAL-initialized connector",
            SIGLIP2,
            init_state=True,
        ),
        Arm(
            "pt1-x-dist",
            "exp-campaign-x-dist",
            "PT1",
            "1b",
            "X-dist with a PORTAL-initialized connector",
            TOWER_DIST,
            stage1="tower",
            init_state=True,
        ),
        Arm(
            "pt2-n-dist",
            "exp-campaign-n-dist",
            "PT2",
            "1b",
            "N-dist with per-layer per-KV-head K/V moment matching",
            NATIVE_DIST,
            stage1="transplant",
            init_state=True,
        ),
        Arm(
            "pt2-n-none",
            "exp-campaign-n-none",
            "PT2",
            "1b",
            "N-none with K/V moment matching and a PORTAL patch stem",
            NATIVE,
            init_state=True,
        ),
        Arm(
            "pt3-x-sig",
            "exp-campaign-x-sig",
            "PT3",
            "1b",
            "X-sig on a LLaVA-ReCap-558K fraction (pass --max-steps)",
            SIGLIP2,
            ("0.6b",),
            data_env="VLM_RECAP558K_WDS",
            design_call="steps per fraction (558,128 x f / measured samples per step)",
        ),
        Arm(
            "pt3-n-dist",
            "exp-campaign-n-dist",
            "PT3",
            "1b",
            "N-dist on a LLaVA-ReCap-558K fraction (pass --max-steps)",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
            data_env="VLM_RECAP558K_WDS",
            design_call="steps per fraction (558,128 x f / measured samples per step)",
        ),
        Arm(
            "pt6-conditional-portal",
            "exp-campaign-d28-conditional",
            "PT6",
            "1b",
            "conditional reader with a moment-matched W_O",
            CONDITIONAL,
            ("0.6b",),
            stage1="transplant",
            init_state=True,
        ),
        Arm(
            "pt7-n-dist-pt2",
            "exp-campaign-n-dist",
            "PT7",
            "1b",
            "N-dist + PT2 on 10k/100k/558k ReCap pairs (pass --max-steps)",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
            init_state=True,
            data_env="VLM_RECAP558K_WDS",
        ),
        Arm(
            "pt7-x-sig-pt1",
            "exp-campaign-x-sig",
            "PT7",
            "1b",
            "X-sig + PT1 on 10k/100k/558k ReCap pairs (pass --max-steps)",
            SIGLIP2,
            ("0.6b",),
            init_state=True,
            data_env="VLM_RECAP558K_WDS",
        ),
        # Direction 3.
        Arm(
            "n4-final-read",
            "exp-campaign-n4-final-read",
            "N4",
            "1b",
            "text at every layer reads the final image rows (two-pass)",
            None,
            ("0.6b",),
            stage1="transplant",
        ),
        # SMA-56: learned image read depth x image self-retention on N-dist.
        Arm(
            "n-readdepth",
            "exp-campaign-n-readdepth",
            "SMA-56",
            "1b",
            "N-dist where each text layer learns which image depth it reads (K and V)",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
        ),
        Arm(
            "n-selfret",
            "exp-campaign-n-selfret",
            "SMA-56",
            "1b",
            "N-dist plus final image rows held to the frozen step-0 model's rows",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
        ),
        Arm(
            "n-readdepth-selfret",
            "exp-campaign-n-readdepth-selfret",
            "SMA-56",
            "1b",
            "learned image read depth plus image self-retention",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
        ),
        # SMA-58: routed X-dist (Arm R) and shared-weight self-distillation (Arm S).
        Arm(
            "x-route",
            "exp-campaign-x-route",
            "SMA-58",
            "1b",
            "X-dist with a learned per-layer keep router on image rows in the LM pass",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "x-route-soft",
            "exp-campaign-x-route-soft",
            "SMA-58",
            "1b",
            "x-route with soft training gates and the hard keep rule only at inference",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "n-selfdistill",
            "exp-campaign-n-selfdistill",
            "SMA-58",
            "1b",
            "N-dist trained with its own weight-shared two-pass path as KL teacher",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        # SMA-61: Arm R's soft router at full length, one arm per routing variant.
        Arm(
            "x-route-anneal",
            "exp-campaign-x-route-anneal",
            "SMA-61",
            "1b",
            "x-route-soft annealed to T 0.05 from step 680 to 3,000, then held (Q)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "x-route-floor",
            "exp-campaign-x-route-floor",
            "SMA-61",
            "1b",
            "x-route-anneal with the capped grad floor 0.05 (F)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "x-route-straight",
            "exp-campaign-x-route-straight",
            "SMA-61",
            "1b",
            "x-route-anneal trained on the inference forward, with the grad floor (T)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "x-route-straight-keys",
            "exp-campaign-x-route-straight-keys",
            "SMA-61",
            "1b",
            "x-route-straight whose skipped rows keep their soft key bias in training (H)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "x-route-priced",
            "exp-campaign-x-route-priced",
            "SMA-61",
            "1b",
            "x-route-anneal with each layer's penalty priced by its measured skip cost (P)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        # SMA-62: the priced router P with a stronger penalty, aiming at keep <= 0.5.
        Arm(
            "x-route-priced-l009",
            "exp-campaign-x-route-priced-l009",
            "SMA-62",
            "1b",
            "x-route-priced at lambda 0.09, three times P's penalty (P3)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "x-route-priced-l015",
            "exp-campaign-x-route-priced-l015",
            "SMA-62",
            "1b",
            "x-route-priced at lambda 0.15, five times P's penalty (P5)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "x-route-priced-l024",
            "exp-campaign-x-route-priced-l024",
            "SMA-62",
            "1b",
            "x-route-priced at lambda 0.24, eight times P's penalty (P8)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        Arm(
            "x-route-priced-l015-held",
            "exp-campaign-x-route-priced-l015-held",
            "SMA-62",
            "1b",
            "x-route-priced at lambda 0.15 with the priced layers at twice P's price (P5h)",
            TOWER_DIST,
            ("0.6b",),
            stage1="tower",
        ),
        # SMA-58 follow-up: Arm S whose second pass has its own norms and connector.
        Arm(
            "n-selfdistill-own",
            "exp-campaign-n-selfdistill-own",
            "SMA-58",
            "1b",
            "n-selfdistill whose two-pass teacher has its own norm gains and image connector",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        # SMA-65: the native two-pass model trained on its two-pass CE alone (P), and
        # P with R-SEP's separate image softmax in the second pass (P+R).
        Arm(
            "n-twopass",
            "exp-campaign-n-twopass",
            "SMA-65",
            "1b",
            "n-selfdistill-own trained on the two-pass CE alone, no single-pass CE or KL",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        Arm(
            "n-twopass-sep",
            "exp-campaign-n-twopass-sep",
            "SMA-65",
            "1b",
            "n-twopass whose second-pass text also reads the image in R-SEP's separate softmax",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        # Arm L (experiments/2026-11-11-recursive-encoder): n-twopass whose encoding
        # pass is a weight-shared loop. A firstmate direct-PR arm, so no Linear issue.
        Arm(
            "n-loop",
            "exp-campaign-n-loop",
            "2026-11-11-recursive-encoder",
            "1b",
            "n-twopass whose encoding pass loops three times on the same weights, "
            "carrying a zero-init multi-layer connector residual between iterations",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        # P early-read split: P whose second-pass text cannot read the image in layers
        # 1-14 (A), and A whose second-pass image rows also skip those layers (M).
        Arm(
            "n-twopass-cut14",
            "exp-campaign-n-twopass-cut14",
            "P-early",
            "1b",
            "n-twopass whose second-pass text reads no image row but the sink in layers 1-14",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        Arm(
            "n-twopass-insert14",
            "exp-campaign-n-twopass-insert14",
            "P-early",
            "1b",
            "n-twopass-cut14 whose second-pass image rows skip layers 1-14, inserted at 15",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        # The section 6 2x2's missing cell: one pass, image rows on the language weights
        # after layer 14 (visual Q/K/V/O only in layers 1-14), otherwise N-dist.
        Arm(
            "n-midswitch",
            "exp-campaign-n-midswitch",
            "midswitch",
            "1b",
            "n-dist whose image rows use the text Q/K/V/O from layer 15 on (visual siblings in 1-14 only)",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        # SMA-66: the thesis controls. P+SEP is the two-pass cell of the {one pass, two
        # passes} x {shared, separate softmax} factorial (R-SEP proper in the second
        # pass), R-JOINT is R-SEP with the joint softmax mass, and P-none is P without
        # the visual prior.
        Arm(
            "n-twopass-rsep",
            "exp-campaign-n-twopass-rsep",
            "SMA-66",
            "1b",
            "n-twopass with R-SEP proper in the second pass: text over text keys, the image "
            "in its own softmax through a zero-init W_O, no mixed read",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
        ),
        Arm(
            "n-reader-joint",
            "exp-campaign-n-reader-joint",
            "SMA-66",
            "1b",
            "n-reader-sep's two paths under the joint softmax: text part through the native O, "
            "image part through the reader W_O",
            CONDITIONAL,
            ("0.6b",),
            stage1="transplant",
        ),
        Arm(
            "n-none-twopass",
            "exp-campaign-n-none-twopass",
            "SMA-66",
            "1b",
            "n-twopass on N-none's init (language-copy visual Q/K/V/O, fresh stem, no Stage-1)",
            NATIVE,
            ("0.6b",),
        ),
        # SMA-60: the reader family on N-dist's CE-only recipe; each arm differs from
        # n-dist by how text reads the image rows alone.
        *(
            Arm(
                name,
                f"exp-campaign-{name}",
                "SMA-60",
                "1b",
                summary,
                model,
                SMALL,
                stage1="transplant",
            )
            for name, model, summary in (
                (
                    "n-reader",
                    CONDITIONAL,
                    "N-dist plus the conditional image reader (zero-init W_O), CE only",
                ),
                (
                    "n-reader-avr",
                    CONDITIONAL,
                    "n-reader with a per-query, per-head gate on the image message (AVR)",
                ),
                (
                    "n-reader-sep",
                    CONDITIONAL,
                    "text reads text and image in separate softmaxes, image through the reader W_O",
                ),
                (
                    "n-reader-text-kv",
                    CONDITIONAL,
                    "n-reader-sep reading image rows through the text K/V projections",
                ),
                (
                    "n-reader-kv-copy",
                    NATIVE_DIST,
                    "N-dist plus an image-only reader with its own text-copied K/V and zero-init O",
                ),
                (
                    "n-reader-gains",
                    NATIVE_DIST,
                    "N-dist plus an image-only read through the text O, one zero-init gain per head",
                ),
            )
        ),
        Arm(
            "n5-beta2",
            "exp-campaign-n-dist",
            "N5",
            "1b",
            "N-dist with Adam beta2 0.95",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            overrides=("trainer.adam_beta2=0.95",),
        ),
        Arm(
            "n5-second-pass",
            "exp-campaign-n-dist",
            "N5",
            "1b",
            "N-dist, a second pass over the same 1.33M samples",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
            max_steps=2 * PHASE1_STEPS,
            passes=2,
        ),
        Arm(
            "n5-full-mot",
            "exp-campaign-n5-full-mot",
            "N5",
            "1b",
            "N-none with a visual FFN and norms on top of ARM-E attention",
            NATIVE,
            SMALL,
            design_call="on top of N-dist needs a Stage-1 with attention + FFN experts",
        ),
        Arm(
            "n6-weighted-ce",
            "exp-campaign-n6-weighted-ce",
            "N6",
            "1b",
            "N-dist with retention, caption CE weighted by X-sig's per-token image gain",
            NATIVE_DIST,
            ("0.6b",),
            stage1="transplant",
            teacher_keys=("model.visual_credit_ce.teacher_checkpoint",),
        ),
        Arm(
            "n8-pairwise",
            "exp-campaign-n8-pairwise",
            "N8",
            "1b",
            "N-dist plus the pairwise grounding loss (shuffled-image softplus)",
            NATIVE_DIST,
            SMALL,
            stage1="transplant",
        ),
        Arm(
            "n9-causal-image",
            "exp-campaign-n-none",
            "N9",
            "1b",
            "N-none with causal image rows",
            NATIVE,
            ("0.6b",),
            overrides=("model.cross_modal_mask.mode=none", "trainer.attn_implementation=sdpa"),
        ),
        Arm(
            "n9-causal-1d-rope",
            "exp-campaign-n-none",
            "N9",
            "1b",
            "N-none with causal image rows and 1D RoPE (the 1.7B pilot's front end)",
            NATIVE,
            ("0.6b",),
            overrides=(
                "model.cross_modal_mask.mode=none",
                "trainer.attn_implementation=sdpa",
                "model.native_image_rope=false",
            ),
            design_call="1D RoPE under the bidirectional image mask is not implemented",
        ),
    ]
    return arms


ARMS = {arm.name: arm for arm in _arms()}
assert len(ARMS) == len(_arms()), "arm names must be unique"


@dataclass
class Plan:
    arm: str
    size: str
    seed: int
    schedule: str
    mode: str
    config: str
    out: str
    run: str
    max_steps: int
    world: int
    nproc: int
    grad_accum: int
    token_budget: int | None
    deepspeed: str | None
    overrides: list[str]
    segment_steps: int | None = None
    passes: int = 1
    pass_steps: int | None = None
    hub_online: bool = False
    throughput: str = "default"

    def shell(self) -> str:
        values = {
            "CAMPAIGN_CONFIG": self.config,
            "CAMPAIGN_OUT": self.out,
            "CAMPAIGN_RUN": self.run,
            "CAMPAIGN_MODE": self.mode,
            "CAMPAIGN_MAX_STEPS": str(self.max_steps),
            "CAMPAIGN_NPROC": str(self.nproc),
            "CAMPAIGN_SEGMENT_STEPS": "" if self.segment_steps is None else str(self.segment_steps),
            "CAMPAIGN_PASSES": str(self.passes),
            "CAMPAIGN_PASS_STEPS": "" if self.pass_steps is None else str(self.pass_steps),
            "CAMPAIGN_HUB_ONLINE": "1" if self.hub_online else "0",
        }
        lines = [f"{key}={shlex.quote(value)}" for key, value in values.items()]
        lines.append(
            "CAMPAIGN_OVERRIDES=(" + " ".join(shlex.quote(o) for o in self.overrides) + ")"
        )
        return "\n".join(lines) + "\n"


PROFILE_VARIABLES = (
    "VLM_CLUSTER",
    "VLM_SCRATCH",
    "VLM_RUNS_ROOT",
    "VLM_CHECKPOINTS",
    "VLM_DATASETS",
    "VLM_IMAGENET",
    "VLM_HF_HOME",
    "VLM_GPUS_PER_NODE",
    "VLM_GPU_TYPE",
    "VLM_CPUS_PER_GPU",
    "VLM_MEM_PER_GPU",
    "VLM_RECAP_WDS",
    "VLM_RECAP558K_WDS",
)


def load_profile() -> None:
    """Fill unset VLM_* variables from the cluster profile, as devtools/cluster_env.sh does,
    since a profile sourced into the login shell sets them without exporting them."""
    if all(os.environ.get(name) for name in ("VLM_CLUSTER", "VLM_RUNS_ROOT", "VLM_CHECKPOINTS")):
        return
    script = (
        'source "$REPO/devtools/cluster_env.sh" >/dev/null; '
        'for v in "$@"; do printf "%s=%s\\0" "$v" "${!v-}"; done'
    )
    result = subprocess.run(
        ["bash", "-c", script, "profile", *PROFILE_VARIABLES],
        env={**os.environ, "REPO": str(REPO)},
        capture_output=True,
        text=True,
        check=True,
    )
    for item in result.stdout.split("\0"):
        name, _, value = item.partition("=")
        if name and value and not os.environ.get(name):
            os.environ[name] = value


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if not value:
        raise SystemExit(f"{name} is not set; source devtools/cluster_env.sh (the cluster profile)")
    return value


def schedule_settings(
    schedule: str, max_steps: int, out_root: Path
) -> tuple[int, list[str], str | None]:
    """(max_steps, overrides, branch source) of a schedule name."""
    if schedule == "cosine":
        milestones = sorted({0, *[m for m in MILESTONES if m < max_steps], max_steps})
        return max_steps, [f"trainer.milestone_save_steps=[{','.join(map(str, milestones))}]"], None
    if schedule == "wsd":
        total = LADDER["5.3m"]
        points = sorted({branch_step(steps) for key, steps in LADDER.items() if key != "5.3m"})
        milestones = sorted({0, *MILESTONES, *points, total})
        return (
            total,
            [
                "trainer.lr_scheduler_type=warmup_stable_decay",
                f"trainer.warmup_steps={WSD_WARMUP_STEPS}",
                f"++trainer.lr_scheduler_kwargs={{num_decay_steps:{cooldown_steps(total)},decay_type:linear}}",
                f"trainer.milestone_save_steps=[{','.join(map(str, milestones))}]",
            ],
            None,
        )
    match = re.fullmatch(r"wsd-(.+)", schedule)
    if match and match.group(1) in LADDER and match.group(1) != "5.3m":
        total = LADDER[match.group(1)]
        source = out_root / "wsd" / f"checkpoint-{branch_step(total)}"
        return (
            total,
            [
                "trainer.lr_scheduler_type=warmup_stable_decay",
                f"trainer.warmup_steps={WSD_WARMUP_STEPS}",
                f"++trainer.lr_scheduler_kwargs={{num_decay_steps:{cooldown_steps(total)},decay_type:linear}}",
                f"trainer.milestone_save_steps=[{total}]",
            ],
            str(source),
        )
    rungs = ", ".join(f"wsd-{key}" for key in LADDER if key != "5.3m")
    raise SystemExit(f"--schedule must be cosine, wsd (the 5.3M main run) or one of {rungs}")


def make_plan(args: argparse.Namespace, world: int, nproc: int, pin_teacher: bool = False) -> Plan:
    arm = ARMS.get(args.arm)
    if arm is None:
        raise SystemExit(f"unknown arm {args.arm!r}; `devtools/campaign.py list` names them")
    if args.size not in SIZES:
        raise SystemExit(f"--size must be one of {', '.join(SIZES)}")
    if args.size not in arm.sizes:
        raise SystemExit(f"arm {arm.name} is defined for sizes {', '.join(arm.sizes)}")
    size = SIZES[args.size]
    root = Path(
        args.root or os.path.join(_env("VLM_RUNS_ROOT"), _env("VLM_EXPERIMENT", "campaign"))
    )
    run_root = root / arm.name / size.name / f"s{args.seed}"
    overrides: list[str] = []
    model_file = arm.model_file(size.name)
    if model_file is not None:
        overrides.append(f"model={model_file}")
    checkpoints = _env("VLM_CHECKPOINTS")
    stage1 = args.stage1
    if arm.stage1 is not None and stage1 is None and arm.stage1_from is not None:
        source = ARMS[arm.stage1_from]
        stage1 = str(
            root
            / source.name
            / size.name
            / f"s{args.seed}"
            / "cosine"
            / f"checkpoint-{source.max_steps}"
        )
    if arm.stage1 is not None and stage1 is None:
        default = arm.stage1_defaults.get(size.name) or STAGE1_DEFAULTS.get(size.name)
        if default is None:
            raise SystemExit(
                f"{arm.name} at {size.name} needs --stage1 <the Stage-1 checkpoint of that size>"
            )
        stage1 = os.path.join(checkpoints, default)
    if arm.stage1 == "transplant":
        overrides.append(f"model.vision_distill_transplant.checkpoint={stage1}")
    elif arm.stage1 == "tower":
        overrides.append(f"model.visual_encoder.armc_checkpoint={stage1}")
    elif stage1 is not None:
        raise SystemExit(f"{arm.name} reads no Stage-1 checkpoint")
    if arm.teacher_keys:
        if not args.teacher:
            raise SystemExit(f"{arm.name} needs --teacher <the X-sig checkpoint of this size>")
        overrides += [f"{key}={args.teacher}" for key in arm.teacher_keys]
        if pin_teacher and "model.visual_credit_ce.teacher_checkpoint" in arm.teacher_keys:
            # Visual-credit CE accepts a teacher outside its audited allow-list only when
            # pinned by content; the pin is recorded in the run's plan and config.
            from vlm.utils.checkpoint_identity import weights_sha256

            digest = weights_sha256(args.teacher)
            if digest is None:
                raise SystemExit(f"--teacher {args.teacher} has no model.safetensors")
            overrides.append(f"model.visual_credit_ce.teacher_sha256={digest}")
    elif args.teacher:
        raise SystemExit(f"{arm.name} reads no teacher")
    if arm.init_state:
        if not args.init_state:
            raise SystemExit(
                f"{arm.name} needs --init-state (devtools/campaign_init_state.py, portal_init.py)"
            )
        overrides.append(f"model.init_state={args.init_state}")
    elif args.init_state:
        raise SystemExit(f"{arm.name} takes no --init-state")
    if arm.data_env:
        # Streamed from Azure unless the profile names a local copy (docs/clusters/data.md).
        overrides.append(f"dataset.wds_path={_env(arm.data_env, DATA_DEFAULTS[arm.data_env])}")
    throughput = getattr(args, "throughput", "default")
    if arm.kind == "stage1":
        if throughput != "default":
            raise SystemExit("--throughput applies to caption arms; Stage-1 keeps its own slice")
        return _stage1_plan(args, arm, size, run_root, overrides, world, nproc)

    max_steps = int(args.max_steps or arm.max_steps)
    if args.schedule != "cosine" and arm.passes != 1:
        raise SystemExit("a multi-pass arm runs the cosine schedule")
    max_steps, schedule_overrides, branch = schedule_settings(args.schedule, max_steps, run_root)
    overrides += schedule_overrides
    if branch is not None:
        overrides.append(f"trainer.branch_from_checkpoint={branch}")
    grad_accum, token_budget = size.grad_accum, size.token_budget
    if throughput == "fast" and grad_accum % 2 == 0:
        # Same 64k tokens per step in half as many, twice as large microbatches.
        grad_accum, token_budget = grad_accum // 2, token_budget * 2
    if world != size.gpus and args.mode == "full":
        raise SystemExit(
            f"a full {size.name} run needs the {size.gpus}-GPU slice ({size.gpus} x GA {grad_accum} x "
            f"{token_budget} tokens), got {world} GPUs; comparisons never mix slice shapes"
        )
    overrides += [
        f"dataset.batch_token_budget={token_budget}",
        f"trainer.gradient_accumulation_steps={grad_accum}",
        f"trainer.deepspeed={size.deepspeed or 'null'}",
        f"trainer.max_steps={max_steps}",
        f"trainer.seed={args.seed}",
        f"dataset.stream_seed_offset={args.seed - SEED_ORIGIN}",
    ]
    overrides += list(arm.overrides)
    if throughput == "fast":
        overrides += list(THROUGHPUT_FAST)
    return _finish(
        args,
        arm,
        size,
        run_root,
        overrides,
        world,
        nproc,
        max_steps,
        grad_accum,
        token_budget,
        size.deepspeed,
    )


def _stage1_plan(
    args, arm: Arm, size: Size, run_root: Path, overrides, world: int, nproc: int
) -> Plan:
    if args.schedule != "cosine":
        raise SystemExit("Stage-1 runs its own schedule; --schedule applies to caption arms")
    if world != size.stage1_gpus and args.mode == "full":
        raise SystemExit(
            f"a full {size.name} Stage-1 run needs {size.stage1_gpus} GPUs, got {world}"
        )
    grad_accum = (
        size.stage1_grad_accum(world) if 1024 % (world * size.stage1_per_device) == 0 else 1
    )
    overrides += [
        f"model.visual_distill.num_source_layers={size.layers}",
        f"trainer.per_device_train_batch_size={size.stage1_per_device}",
        f"trainer.gradient_accumulation_steps={grad_accum}",
        f"trainer.max_steps={args.max_steps or arm.max_steps}",
        f"trainer.seed={args.seed}",
    ]
    overrides += list(arm.overrides)
    return _finish(
        args,
        arm,
        size,
        run_root,
        overrides,
        world,
        nproc,
        int(args.max_steps or arm.max_steps),
        grad_accum,
        None,
        None,
    )


def _finish(
    args, arm, size, run_root, overrides, world, nproc, max_steps, grad_accum, budget, deepspeed
) -> Plan:
    schedule = args.schedule
    throughput = getattr(args, "throughput", "default")
    fast = "" if throughput == "default" else f"-{throughput}"
    # A full run of the fast profile lives under its own campaign root (check_slice), so
    # only smoke and bench directories, which share a root, carry the profile.
    out = run_root / (schedule if args.mode == "full" else f"{schedule}-{args.mode}{fast}")
    run = f"{arm.name}-{size.slug}-s{args.seed}-{schedule.replace('.', 'p')}{fast}" + (
        "" if args.mode == "full" else f"-{args.mode}"
    )
    segment = None
    if args.mode == "smoke":
        segment = int(args.steps or 4)
    elif args.mode == "bench":
        segment = int(args.steps or 150)
    if args.mode != "full":
        # A smoke or bench run keeps the full schedule horizon and saves only its stop.
        overrides = [o for o in overrides if not o.startswith("trainer.milestone_save_steps=")]
        overrides += ["trainer.milestone_save_steps=[]", "trainer.save_steps=1000000"]
    overrides += [
        f"trainer.output_dir={out}",
        f"trainer.run_name={run}",
        f"hydra.run.dir={out}/hydra",
    ]
    overrides += list(args.overrides or [])
    return Plan(
        arm=arm.name,
        size=size.name,
        seed=args.seed,
        schedule=schedule,
        mode=args.mode,
        config=arm.config,
        out=str(out),
        run=run,
        max_steps=max_steps,
        world=world,
        nproc=nproc,
        grad_accum=grad_accum,
        token_budget=budget,
        deepspeed=deepspeed,
        overrides=overrides,
        segment_steps=segment,
        passes=arm.passes,
        pass_steps=max_steps // arm.passes if arm.passes > 1 else None,
        hub_online=arm.hub_online,
        throughput=throughput,
    )


def slice_record(plan: Plan, cluster: str) -> dict[str, Any]:
    record = {
        "gpus": plan.world,
        "grad_accum": plan.grad_accum,
        "token_budget": plan.token_budget,
        "deepspeed": plan.deepspeed,
        "cluster": cluster,
    }
    if plan.throughput != "default":
        # Records written before the profiles existed are default ones.
        record["throughput"] = plan.throughput
    return record


def check_slice(root: Path, plan: Plan, cluster: str) -> None:
    """Record the first full run's slice for its size under the campaign root, then
    refuse any later full run of that size whose slice or cluster differs."""
    record = slice_record(plan, cluster)
    path = root / "slices" / f"{plan.size}{'-stage1' if plan.token_budget is None else ''}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Slices of one size start together; the lock keeps a second job from reading the
    # first's record half-written, and needs no flock, which some worker NAS lacks.
    with DirLock(path.with_name(f".{path.name}.lock")):
        if not path.exists():
            path.write_text(json.dumps({**record, "first_run": plan.out}, indent=2, sort_keys=True))
            return
        saved = json.loads(path.read_text())
    keys = sorted((record.keys() | saved.keys()) - {"first_run"})
    differ = {
        key: (saved.get(key), record.get(key)) for key in keys if saved.get(key) != record.get(key)
    }
    if differ:
        raise SystemExit(
            f"refusing a {plan.size} run whose slice differs from this campaign's ({path}): {differ}; "
            "one comparison runs on one slice shape on one cluster"
        )


def eval_path(plan: Plan) -> str:
    """The path tier A scores a run's checkpoints on: the one the arm trains for inference.

    A self-distilled arm without the single pass's own caption CE (P, P+R, P+SEP, P-none,
    Arm L: ``model.self_distill.single_pass_ce=false``) trains only its two-pass read-out,
    so its single pass is just the encoder and scoring it measures nothing the arm asks.
    Every other arm, Arm S included, is read on the native single pass. The answer comes
    from the run's composed Hydra config, so CLI overrides count. Only the schema module
    is loaded (by path, not through the torch-importing ``vlm`` package).
    """
    import importlib.util

    from hydra import compose, initialize_config_dir

    schema_file = REPO / "src/vlm/config/config_schema.py"
    spec = importlib.util.spec_from_file_location("_campaign_config_schema", schema_file)
    assert spec is not None and spec.loader is not None
    schema = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schema)
    schema.register_configs()
    overrides = [o for o in plan.overrides if not o.startswith("hydra.")]
    with initialize_config_dir(version_base=None, config_dir=str(schema_file.parent)):
        cfg = compose(config_name=plan.config, overrides=overrides)
    distill = cfg.model.self_distill
    return "two_pass" if distill.enabled and not distill.single_pass_ce else "single"


def campaign_root(plan: Plan) -> Path:
    # <root>/<arm>/<size>/s<seed>/<schedule>
    return Path(plan.out).parents[3]


def _job_world() -> tuple[int, int]:
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES") or os.environ.get("SLURM_NNODES") or 1)
    per_node = os.environ.get("SLURM_GPUS_ON_NODE") or os.environ.get("SLURM_GPUS_PER_NODE") or ""
    per_node = per_node.split(":")[-1].split("(")[0]
    if not per_node.isdigit():
        import torch

        per_node = str(torch.cuda.device_count())
    return nodes * int(per_node), int(per_node)


def slice_sbatch(size: Size, gpus: int, stage1: bool = False) -> list[str]:
    """sbatch options of a slice from the cluster profile (nodes, GPUs per node, CPUs, memory)."""
    per_node_max = int(os.environ.get("VLM_GPUS_PER_NODE", "8"))
    per_node = min(gpus, per_node_max)
    if gpus % per_node:
        raise SystemExit(f"{gpus} GPUs do not fill whole nodes of {per_node_max}")
    nodes = gpus // per_node
    gpu_type = os.environ.get("VLM_GPU_TYPE", "")
    cpus = int(os.environ.get("VLM_CPUS_PER_GPU", "8")) * per_node
    mem = os.environ.get("VLM_MEM_PER_GPU", "125G")
    number, unit = re.fullmatch(r"(\d+)([A-Za-z]*)", mem).groups()
    return [
        f"--nodes={nodes}",
        "--ntasks-per-node=1",
        f"--gpus-per-node={gpu_type + ':' if gpu_type else ''}{per_node}",
        f"--cpus-per-task={cpus}",
        f"--mem={int(number) * per_node}{unit}",
        f"--job-name=campaign-{'s1' if stage1 else 'train'}",
    ]


def cmd_list(_: argparse.Namespace) -> int:
    width = max(len(name) for name in ARMS)
    for arm in ARMS.values():
        flags = [f"stage1={arm.stage1}"] if arm.stage1 else []
        flags += ["--teacher"] if arm.teacher_keys else []
        flags += ["--init-state"] if arm.init_state else []
        flags += [f"data=${arm.data_env}"] if arm.data_env else []
        flags += [f"DESIGN CALL: {arm.design_call}"] if arm.design_call else []
        print(
            f"{arm.name:<{width}}  {arm.experiment:<9} phase {arm.phase:<3} sizes {','.join(arm.sizes):<15} "
            f"{arm.summary}{'  [' + '; '.join(flags) + ']' if flags else ''}"
        )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    size = SIZES[args.size]
    arm = ARMS.get(args.arm)
    gpus = args.gpus or (size.stage1_gpus if arm and arm.kind == "stage1" else size.gpus)
    plan = make_plan(args, gpus, min(gpus, int(os.environ.get("VLM_GPUS_PER_NODE", "8"))))
    print(json.dumps(plan.__dict__, indent=2))
    print(
        "sbatch slice:",
        " ".join(slice_sbatch(size, gpus, arm is not None and arm.kind == "stage1")),
    )
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Inside the job: print the run's shell variables, and check its slice."""
    world, nproc = _job_world()
    plan = make_plan(args, world, nproc, pin_teacher=True)
    if plan.mode == "full":
        check_slice(campaign_root(plan), plan, _env("VLM_CLUSTER", "tillicum"))
    Path(plan.out).mkdir(parents=True, exist_ok=True)
    (Path(plan.out) / f"campaign-plan-{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(
        json.dumps({**plan.__dict__, "argv": sys.argv[2:]}, indent=2) + "\n"
    )
    sys.stdout.write(plan.shell())
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    arm = ARMS.get(args.arm)
    if arm is None:
        raise SystemExit(f"unknown arm {args.arm!r}")
    size = SIZES[args.size]
    preset = size.stage1_gpus if arm.kind == "stage1" else size.gpus
    gpus = args.gpus or preset
    if gpus != preset and args.mode == "full":
        raise SystemExit(f"a full run uses the preset {preset}-GPU slice of {size.name}")
    # Validate here too, so a mistake fails before it queues.
    plan = make_plan(args, gpus, min(gpus, int(os.environ.get("VLM_GPUS_PER_NODE", "8"))))
    job_args = [
        args.arm,
        "--size",
        args.size,
        "--seed",
        str(args.seed),
        "--schedule",
        args.schedule,
        "--mode",
        args.mode,
    ]
    for flag, value in (
        ("--root", args.root),
        ("--stage1", args.stage1),
        ("--teacher", args.teacher),
        ("--init-state", args.init_state),
        ("--steps", args.steps),
        ("--max-steps", args.max_steps),
        ("--throughput", None if args.throughput == "default" else args.throughput),
    ):
        if value is not None:
            job_args += [flag, str(value)]
    if args.overrides:
        job_args += ["--", *args.overrides]
    command = [
        str(REPO / "devtools/submit.sh"),
        "slice",
        *slice_sbatch(size, gpus, arm.kind == "stage1"),
        *args.sbatch,
        str(REPO / "devtools/train_campaign.slurm"),
        *job_args,
    ]
    evaluate = args.mode == "full" and arm.kind == "caption" and not args.no_eval
    eval_commands = []
    path = eval_path(plan) if evaluate else "single"
    if evaluate:
        # Tier A of the final checkpoint (devtools/eval_tier_a.sh), and with
        # --eval-milestones the cheap milestone subset of each milestone, after training.
        final = Path(plan.out) / f"checkpoint-{plan.max_steps}"
        eval_root = campaign_root(plan) / "eval" / plan.run
        name = f"{os.environ.get('VLM_EXPERIMENT', 'campaign')}-{plan.run}"
        eval_commands.append(
            [str(REPO / "devtools/eval_tier_a.sh"), str(final), str(eval_root), "--name", name]
        )
        if args.eval_milestones:
            steps = next(
                (o for o in plan.overrides if o.startswith("trainer.milestone_save_steps=")), "=[]"
            )
            for step in re.findall(r"\d+", steps.split("=", 1)[1]):
                if 0 < int(step) < plan.max_steps:
                    eval_commands.append(
                        [
                            str(REPO / "devtools/eval_tier_a.sh"),
                            str(Path(plan.out) / f"checkpoint-{step}"),
                            str(eval_root / f"step-{step}"),
                            "--milestone",
                        ]
                    )
    # eval_tier_a.sh reads SELF_DISTILL_PATH (and its jobs inherit it): a two-pass arm is
    # scored on the two-pass path, every other arm explicitly on the single pass.
    prefix = [f"SELF_DISTILL_PATH={path}"] if path != "single" else []
    if args.dry_run:
        print(shlex.join(command))
        for eval_command in eval_commands:
            print(shlex.join([*prefix, *eval_command, "--after", "<train job>"]))
        return 0
    if not evaluate:
        return subprocess.call(command)
    result = subprocess.run(
        [*command[:2], "--parsable", *command[2:]], stdout=subprocess.PIPE, text=True, check=False
    )
    if result.returncode:
        return result.returncode
    job = result.stdout.strip().split(";")[0]
    print(f"  - {{id: {job}, arm: {plan.run}, kind: train}}", flush=True)
    status = 0
    for eval_command in eval_commands:
        status |= subprocess.call(
            [*eval_command, "--after", job], env={**os.environ, "SELF_DISTILL_PATH": path}
        )
    return status


def cmd_preflight(args: argparse.Namespace) -> int:
    command = [
        str(REPO / "devtools/submit.sh"),
        "slice",
        *slice_sbatch(SIZES["4b"], args.gpus),
        "--job-name=campaign-preflight",
        *args.sbatch,
        str(REPO / "devtools/campaign_preflight.slurm"),
    ]
    if args.dry_run:
        print(shlex.join(command))
        return 0
    return subprocess.call(command)


def cmd_portal(args: argparse.Namespace) -> int:
    """Submit devtools/portal_init.slurm for an arm: PORTAL initial weights on one GPU."""
    if args.mode != "full":
        raise SystemExit("portal takes no --mode")
    os.environ.update(
        PORTAL_TARGET=args.target,
        PORTAL_OUT=str(Path(args.out).resolve()),
        PORTAL_IMAGES=str(args.images),
        PORTAL_RANK=str(args.rank),
        PORTAL_KV_RANK=str(args.kv_rank),
    )
    if args.base_init_state:
        os.environ["PORTAL_BASE"] = str(Path(args.base_init_state).resolve())
    make_plan(argparse.Namespace(**{**vars(args), "mode": "smoke"}), 1, 1)  # fail before queueing
    job_args = [args.arm, "--size", args.size, "--seed", str(args.seed)]
    for flag, value in (
        ("--root", args.root),
        ("--stage1", args.stage1),
        ("--teacher", args.teacher),
        ("--init-state", args.init_state),
    ):
        if value is not None:
            job_args += [flag, str(value)]
    command = [
        str(REPO / "devtools/submit.sh"),
        "eval",
        *args.sbatch,
        str(REPO / "devtools/portal_init.slurm"),
        *job_args,
    ]
    if args.overrides:
        command += ["--", *args.overrides]
    if args.dry_run:
        print(shlex.join(command))
        return 0
    return subprocess.call(command)


def bench_summary(run_dir: Path, warmup: int = 20) -> dict[str, Any]:
    """Median step time and throughput of a bench run, from its saved trainer state."""
    states = sorted(
        run_dir.glob("checkpoint-*/trainer_state.json"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    if not states:
        raise SystemExit(f"{run_dir} holds no checkpoint-*/trainer_state.json")
    state = json.loads(states[-1].read_text())
    rows = [row for row in state["log_history"] if "loss" in row and "step" in row]
    timed = [row for row in rows if row["step"] > warmup and "step_time_s" in row]
    if not timed:
        raise SystemExit(f"no timed steps after step {warmup} in {states[-1]}")
    step_time = statistics.median(row["step_time_s"] for row in timed)

    def per_step(key: str) -> float | None:
        points = [(row["step"], row[key]) for row in rows if key in row]
        if len(points) < 2:
            return None
        (s0, v0), (s1, v1) = points[0], points[-1]
        return (v1 - v0) / (s1 - s0) if s1 > s0 else None

    plan_files = sorted(run_dir.glob("campaign-plan-*.json"))
    plan = json.loads(plan_files[-1].read_text()) if plan_files else {}
    gpus = int(plan.get("world") or 0)
    tokens = per_step("num_input_tokens_seen")
    samples = per_step("samples_seen")
    summary = {
        "run": str(run_dir),
        "arm": plan.get("arm"),
        "size": plan.get("size"),
        "gpus": gpus,
        "steps_timed": len(timed),
        "median_step_time_s": round(step_time, 4),
        "tokens_per_step": tokens,
        "samples_per_step": samples,
        "tokens_per_s": round(tokens / step_time, 1) if tokens else None,
        "peak_memory_allocated_gib": max(
            (row.get("peak_memory_allocated_gib", 0) for row in timed), default=None
        ),
        "hours_per_22667_steps": round(PHASE1_STEPS * step_time / 3600, 2),
        "gpu_hours_per_22667_steps": round(PHASE1_STEPS * step_time / 3600 * gpus, 1)
        if gpus
        else None,
        "hours_per_5.3m_ladder_run": round(LADDER["5.3m"] * step_time / 3600, 1),
    }
    (run_dir / "bench.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def cmd_bench_summary(args: argparse.Namespace) -> int:
    summary = bench_summary(Path(args.run_dir), args.warmup)
    print(json.dumps(summary, indent=2))
    if args.drop_weights:
        for checkpoint in Path(args.run_dir).glob("checkpoint-*"):
            for path in checkpoint.iterdir():
                if path.name != "trainer_state.json":
                    shutil.rmtree(path) if path.is_dir() else path.unlink()
    return 0


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("arm")
    parser.add_argument("--size", required=True, choices=sorted(SIZES))
    parser.add_argument("--seed", type=int, default=SEED_ORIGIN)
    parser.add_argument(
        "--schedule", default="cosine", help="cosine, wsd, or wsd-<0.05m|0.1m|0.33m|1.33m>"
    )
    parser.add_argument("--mode", default="full", choices=("full", "smoke", "bench"))
    parser.add_argument("--root", help="campaign root (default $VLM_RUNS_ROOT/$VLM_EXPERIMENT)")
    parser.add_argument("--stage1", help="Stage-1 checkpoint (transplant or tower)")
    parser.add_argument("--teacher", help="external teacher VLM checkpoint (D2.6, N6)")
    parser.add_argument("--init-state", help="initial-weights safetensors (N2, PORTAL)")
    parser.add_argument(
        "--steps", type=int, help="optimizer steps of a smoke (4) or bench (150) run"
    )
    parser.add_argument("--max-steps", type=int, help="the schedule horizon, for arms that vary it")
    parser.add_argument(
        "--throughput",
        default="default",
        choices=("default", "fast"),
        help="fast: compiled layers and half as many, twice as large microbatches (new lines only)",
    )
    parser.add_argument("overrides", nargs="*", help="extra Hydra overrides after --")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="every arm").set_defaults(func=cmd_list)
    p = sub.add_parser("show", help="the resolved plan of one run")
    _common(p)
    p.add_argument("--gpus", type=int)
    p.set_defaults(func=cmd_show)
    p = sub.add_parser("plan", help="(inside the job) shell variables of the run")
    _common(p)
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("submit", help="submit one run on its slice")
    _common(p)
    p.add_argument(
        "--gpus", type=int, help="smoke or bench on fewer GPUs (e.g. 1 under a debug QoS)"
    )
    p.add_argument(
        "--sbatch",
        action="append",
        default=[],
        help="extra sbatch option, e.g. --sbatch=--qos=debug",
    )
    p.add_argument(
        "--no-eval", action="store_true", help="submit no tier-A evaluation after a full run"
    )
    p.add_argument(
        "--eval-milestones",
        action="store_true",
        help="also evaluate each milestone (tier-A subset)",
    )
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_submit)
    p = sub.add_parser("preflight", help="submit the cluster check on a 16-GPU slice")
    p.add_argument("--gpus", type=int, default=16)
    p.add_argument("--sbatch", action="append", default=[])
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_preflight)
    p = sub.add_parser("portal", help="submit PORTAL closed-form initial weights for an arm")
    _common(p)
    p.add_argument("--target", required=True, choices=("connector", "kv", "stem-kv", "reader-o"))
    p.add_argument("--out", required=True, help="the init_state safetensors to write")
    p.add_argument("--images", type=int, default=1024)
    p.add_argument("--rank", type=int, default=512)
    p.add_argument("--kv-rank", type=int, default=128)
    p.add_argument("--base-init-state", help="merge over this init_state (e.g. an N2 model)")
    p.add_argument("--sbatch", action="append", default=[])
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_portal)
    p = sub.add_parser("bench-summary", help="throughput of a bench run")
    p.add_argument("run_dir")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument(
        "--drop-weights", action="store_true", help="delete the bench checkpoint's weights"
    )
    p.set_defaults(func=cmd_bench_summary)
    if argv is None:
        argv = sys.argv[1:]
    # Hydra overrides follow `--`.
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    else:
        extra = []
    args = parser.parse_args(argv)
    if args.command in {"show", "submit", "preflight", "portal"}:
        load_profile()
    if hasattr(args, "overrides"):
        args.overrides = list(args.overrides or []) + extra
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
