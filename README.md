# small-vlm

![Architecture](assets/architecture.png)

A research codebase for native vision-language models built on Qwen3, configured with [Hydra](https://hydra.cc/) and managed with [uv](https://github.com/astral-sh/uv).
Raw image patches enter the language model's own decoder layers instead of a separate vision encoder.
Stage-1 distills SigLIP2 patch features into those layers, and Stage-2 transplants them into a full VLM that trains on image captions.
The legacy encoder + connector path (CLIP/SigLIP tower, MLP connector) is still supported for baselines.

Start with [docs/architecture.md](docs/architecture.md) for the layout and the flow of a run, and [devtools/README.md](devtools/README.md) for the launchers and evaluation scripts.
Files removed in the 2026-10-10 cleanup (older experiments, configs and scripts) are in tag `pre-cleanup-20261010`.

## Setup

1. Install `uv` and Python as described in [docs/installation.md](docs/installation.md).

1. Install the dependencies from the committed lock:

    ```bash
    make install
    ```

On Tillicum the shared environment is `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214` (torch 2.14.1, transformers 5.19.0).
Its editable `vlm` install points at the main checkout, so set `PYTHONPATH=<checkout>/src:<checkout>/devtools` when running code from another worktree.
See [docs/development.md](docs/development.md) for the lint and test commands.

### Environment variables

| Variable                    | Meaning                                                                  |
| --------------------------- | ------------------------------------------------------------------------ |
| `VISION_DISTILL_CHECKPOINT` | Stage-1 checkpoint for the transplant model configs that read it         |
| `ARME_ENCODER_CHECKPOINT`   | Stage-1 checkpoint for the ARM-E encoder-baseline model configs          |
| `VLM_DATA_ROOT`             | Root of the LLaVA-Pretrain data named by the base `config.yaml` defaults |
| `VLM_SEGMENT_STEPS`         | Stop after this many optimizer steps (smoke and resume checks)           |

DeepSpeed configs in trainer yamls are bare filenames (e.g. `zero3.json`) resolved against `src/vlm/config/deepspeed/` automatically; the current experiments set `trainer.deepspeed: null` and run plain DDP.
Training auto-resumes from the last checkpoint in `trainer.output_dir` that carries optimizer/scheduler state.
Model-only `save_only_model` snapshots have none, so auto-resume skips them and falls back to the newest older full checkpoint to avoid a corrupt optimizer restart.
If no full checkpoint exists, the action is backend-aware: plain DDP/single-process runs resume weights-only from the snapshot (optimizer/scheduler/RNG reset, loud warning), while DeepSpeed/FSDP runs skip auto-resume and train from the loaded base.
Pass `trainer.resume_from_checkpoint` explicitly to override.

## Training

Every experiment is one Hydra config in `src/vlm/config/`, launched through the `vlm` entry point:

```bash
torchrun --standalone --nproc_per_node=4 -m vlm \
  -cn exp-native-direct-caption-full model.visual_distill.enabled=true \
  trainer.output_dir=/path/to/run hydra.run.dir=/path/to/run/hydra
```

Most experiment configs hard-code `trainer.output_dir` and `hydra.run.dir` under `/gpfs/scrubbed/jiawei/`, so override both.
The Slurm launchers for the key experiments are listed in [devtools/README.md](devtools/README.md):

- Stage-1 ARM-E vision distillation: `STAGE1_ARM=E sbatch devtools/stage1_imagenet_visual_copy.slurm`.
- Stage-2 precision control: `sbatch devtools/train_precision_control.slurm <control|conditional> <fp32|bf16_legacy> <smoke|resume-check|full>`.
- Stage-2 caption-direct: `sbatch devtools/train_direct_caption.slurm <ce|distill> <smoke|resume-smoke|full>`.
- CAPEval and COCO-1000 evaluation of one checkpoint: `sbatch devtools/eval_precision_control.slurm <checkpoint> <out_dir>`.

### Customization

The main override points are:

- **Model components**: `model.language_model.hf_name`, `model.visual_encoder.*` (patch size, token budget, or an `hf_name` for the encoder path), and `model.connector.type`.
- **Trainable parts**: `trainer.unfreeze` booleans `train_vision_model`, `train_language_model`, `train_connector` control the base transformer trunk; the per-layer visual experts, learnable queries, and visual distill head are always trained when present — see `src/vlm/config/trainer/unfreeze/*.yaml`.
- **Per-component optimization**: `trainer.learning_rate.*` and `trainer.weight_decay.*` set separate rates for the language model, vision path, and connector.

Every key is declared, with its default, in `src/vlm/config/config_schema.py`; Hydra rejects keys the schema does not know.

## Inference

Both model families (encoder-free unified and legacy encoder checkpoints) are served by
`vlm.inference`. One-shot:

```python
from vlm.inference import eval_model

eval_model(
    "outputs/qwen3-1.7b-unified/finetune/.../checkpoint-20000",
    query="What is in the image?",
    image_path="cat.jpg",  # also accepts a list of paths/PIL images
    audio_path="speech.wav",  # optional (unified models with audio enabled)
)
```

Keeping the model loaded across calls:

```python
from vlm.inference import generate_response, load_model

model, processor, _ = load_model("outputs/.../checkpoint-20000")
print(generate_response(model, processor, "Describe the image.", images="cat.jpg"))
```

Notes:

- The conversation template is read from `conversation_version` in the checkpoint's
    `config.json` (recorded at training time from `trainer.version`). For older checkpoints
    pass `conv_mode=` explicitly: `"plain"` for stage-1 pretrain, `"qwen_2_5"` for SFT.
- Stage-1 (`plain`) models are caption/transcript models: the query text is ignored and the
    model continues from the media placeholders directly.
- Interleaved/multi-image prompts: put one `<image>`/`<audio>` placeholder per item in the
    query; without placeholders they are prepended automatically (images first).
- Input preprocessing mirrors training exactly (RawImageProcessor raw patches +
    `image_position_ids` for encoder-free checkpoints, square-pad pixel batches for legacy
    ones, 16 kHz waveform frames for audio); `tests/test_inference.py` pins the parity.

## LLaVA Reproduction Results (Using [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval))

These results come from the original LLaVA pretrain/finetune recipe, whose configs are in tag `pre-cleanup-20261010`.

| Task           | Metric               | [Reproduced LLaVA](https://huggingface.co/Leonardo6/llava-7b) (Value ± Stderr) | [Original LLaVA](liuhaotian/llava-v1.5-7b) (Value ± Stderr) |
| -------------- | -------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------- |
| gqa            | exact_match          | 0.6201 ± 0.0043                                                                | 0.6192 ± 0.0043                                             |
| mmbench_cn_cc  | gpt_eval_score       | 25.2941 ± N/A                                                                  | 23.5294 ± N/A                                               |
| mmbench_cn_dev | gpt_eval_score       | 54.8969 ± N/A                                                                  | 55.6701 ± N/A                                               |
| mmbench_en_dev | gpt_eval_score       | 66.0653 ± N/A                                                                  | 64.0893 ± N/A                                               |
| mmbench_ru_dev | gpt_eval_score       | 54.9282 ± N/A                                                                  | 53.0144 ± N/A                                               |
| mme            | mme_cognition_score  | 321.4286 ± N/A                                                                 | 355.7143 ± N/A                                              |
| mme            | mme_perception_score | 1505.4650 ± N/A                                                                | 1509.1289 ± N/A                                             |
| scienceqa      | exact_match          | 0.6977 ± 0.0071                                                                | 0.6572 ± 0.0073                                             |
| seedbench      | seed_image           | 0.6593 ± N/A                                                                   | 0.6616 ± N/A                                                |
| textvqa_val    | exact_match          | 0.4902 ± 0.0068                                                                | 0.4600 ± 0.0068                                             |
| mmmu_val       | mmmu_acc             | 0.3789 ± N/A                                                                   | 0.3611 ± N/A                                                |
| ai2d           | exact_match          | 0.5379 ± 0.009                                                                 | 0.5518 ± 0.009                                              |

## Pushing Models to Hugging Face Hub

This project provides a script to easily upload your trained models and processors to the Hugging Face Hub.

1. **Run the push script**:
    Execute the `push-to-hub` command (which calls the `push_vlm_to_hub` function):

    ```bash
    push-to-hub
    ```

    The script will interactively ask for:

    - Path to your pretrained/finetuned model checkpoint directory.
    - The desired repository name on the Hub (e.g., `your-username/your-model-name`).
    - Whether to force push if the repository already exists.

1. **Loading from Hub**:
    Once pushed, your model can be loaded by anyone using the standard `transformers` library:

    ```python
    from transformers import AutoModel, AutoProcessor

    repo_id = "your-username/your-model-name"
    model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)

    # ... proceed with inference
    ```

    The `push-to-hub` script automatically prepares the necessary remote-code files — the rendered `modeling_vlm.py` and `configuration_vlm.py`, the `processing_vlm.py`/`connectors.py`/`image_processing_raw.py` processors, and the sibling modules `modeling_vlm.py` imports (`xmodal_mask.py`, `gen_diffusion.py`, `gen_image.py`, `gen_rope.py`, `visual_distill.py`, `gen_perceptual.py`) — and updates `config.json`, `processor_config.json` (plus `preprocessor_config.json` for encoder-free checkpoints) to enable this seamless loading. `modeling_vlm.py` is generated from the live model by `vlm.utils.export_template`; see [AGENTS.md](AGENTS.md) for the regenerate workflow.

______________________________________________________________________

_This project was built from
[simple-modern-uv](https://github.com/jlevy/simple-modern-uv), [LLaVA](https://github.com/haotian-liu/LLaVA), [LLaVA-NEXT](https://github.com/LLaVA-VL/LLaVA-NeXT)_
