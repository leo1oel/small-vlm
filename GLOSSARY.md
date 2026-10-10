# Glossary

Domain terms used in configs, specs, PRs and reports.
[docs/architecture.md](docs/architecture.md) explains how the pieces fit together.

## Model and stages

- **Native (encoder-free) VLM**: raw 16×16 image patches enter the Qwen3 decoder layers directly; there is no separate vision encoder.
- **External encoder**: the legacy path where a CLIP or SigLIP tower and a connector feed the LM; kept for baselines.
- **Stage-1 (vision distillation)**: a Qwen3 student reads image patches and regresses frozen SigLIP2 so400m patch features (`dataset.task: vision_distill`); config names end in `-s1` or `-imagenet-s1`.
- **Stage-2 (captioning)**: the Stage-1 layers are transplanted into a full VLM that trains caption cross-entropy; config names end in `-caption-full`.
- **Transplant**: copying Stage-1 weights into the Stage-2 model (`vision_distill_transplant`).
- **NaFlex**: SigLIP2's variable-resolution patching, at most 256 patches per image here.
- **Arm (`visual_distill.arm`)**: which Stage-1 parameters image tokens use.
    A trains the pretrained trunk, B a randomly initialized one, C freezes the shared trunk and trains visual FFN and norms, `C_COPY` initializes those from the text weights, and E gives image tokens their own copies of each layer's attention projections, initialized from the frozen text attention.
- **Reader / conditional image reader**: the Stage-2 mechanism by which text rows read image keys and values; the conditional-reader arm is the `...-conditional-image-reader-caption-full` config.
- **Continued distillation**: keeping a distillation loss toward the Stage-1 readout during Stage-2 captioning.
- **Caption-direct**: Stage-2 captioning from the text LM with no Stage-1 (`exp-native-direct-caption-full`).
- **Read shock**: the worse-than-blind start of ARM-E transplant runs, where reading the image makes the initial caption loss higher than text-only.

## Training

- **fp32 master weights / `bf16_legacy`**: trainable weights stored in fp32 with bf16 autocast, versus the older behavior that applied AdamW updates directly to bf16 weights.
- **Milestone checkpoint**: a checkpoint at a step in `trainer.milestone_save_steps`, exempt from `save_total_limit` rotation.
- **Smoke / resume-check**: launcher modes that run a few optimizer steps with the full schedule horizon to prove a launch and a resume work.

## Evaluation

- **CAPEval**: 300 images with per-image checklists; a GPT judge marks each item yes, no, or not mentioned.
- **C (coverage)**: 100 × (yes + no) / all checklist items.
- **P (precision)**: 100 × yes / (yes + no).
- **Judge noise**: one judge pass moves C and P by about 1-2 points on identical captions.
- **COCO-1000**: a held-out 1,000-image COCO caption set scored by `devtools/paper_heldout_score.py`.

## Workflow

- **Experiment spec**: `experiments/<id>/README.md`, the proposal and record of one experiment.
- **Registry**: the table in `experiments/README.md` and the output of `devtools/experiments.py list`.
- **Captain**: the human who approves experiments and merges PRs.
