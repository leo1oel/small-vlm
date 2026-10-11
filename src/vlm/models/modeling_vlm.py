import copy
import json
import logging
from pathlib import Path
from typing import Any, override

import torch
import torch.nn as nn
from torch import FloatTensor, LongTensor, Tensor
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING,
    MODEL_MAPPING,
)

from . import xmodal_mask as _xmodal_mask  # noqa: F401  (registers sdpa_xmodal)
from .configuration_vlm import create_dynamic_vlm_config_class
from .connectors import Connector, VisualPrefix, _RawPatchEmbedder, connector_map
from .gen_diffusion import (
    GenTimestepEmbedder,
    add_noise,
    euler_step,
    flow_matching_loss,
    sample_timesteps,
    to_velocity,
)
from .gen_image import assemble_generation_inputs, patches_to_pixels
from .gen_rope import Gen2DRotaryEmbedding, build_mrope_position_ids

log: logging.Logger = logging.getLogger(name=__name__)


def _rms_norm(hidden: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Functional replica of Qwen3RMSNorm.forward (transformers 5.10.2,
    models/qwen3/modeling_qwen3.py): fp32 upcast -> x * rsqrt(mean-square +
    eps) -> downcast to the input dtype -> THEN scale by weight (the order
    matters for bit-parity). Exists so the aux-exit detach path can decode
    through `weight.detach()` without touching the shared module; pinned to
    the real module by devtools/test_aux_exit.py."""
    input_dtype = hidden.dtype
    h = hidden.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(input_dtype)


def build_visual_aux_pairs(
    image_block_ids: Tensor, num_target_rows: list[int]
) -> tuple[Tensor, list[tuple[int, int]]]:
    """Shift-by-one prediction pairs for the visual-aux loss, strictly within
    image blocks (spec: docs/superpowers/specs/2026-06-06-visual-aux-loss-design.md).

    image_block_ids: (B, L) long; -1 on text/audio/padding; the spliced patch
    positions of image k (flat batch-cursor index into the per-image lists)
    carry k. Splice truncation only ever removes a block's TAIL, so the
    surviving positions of block k are its first m patches and position i of
    the block predicts target row i+1 — valid while i+1 <= N_k - 1.

    Returns (flat_positions, segments): flat_positions indexes rows of the
    (B*L, D) flattened hidden states whose hidden state predicts the NEXT
    patch; segments is [(k, n_pairs)] in the same order — the matching
    targets are rows 1..n_pairs of image k (see prepare_visual_aux_targets).
    Blocks with < 2 patches (incl. zero-width dummy images, which never
    receive a block id) contribute nothing.
    """
    _, seq_len = image_block_ids.shape
    flat_positions: list[Tensor] = []
    segments: list[tuple[int, int]] = []
    for batch_idx in range(image_block_ids.shape[0]):
        row = image_block_ids[batch_idx]
        for k_t in torch.unique(row[row >= 0]).tolist():
            k = int(k_t)
            pos = (row == k).nonzero(as_tuple=True)[0]
            n_pairs = min(int(pos.numel()), num_target_rows[k] - 1)
            if n_pairs <= 0:
                continue
            flat_positions.append(batch_idx * seq_len + pos[:n_pairs])
            segments.append((k, n_pairs))
    if not flat_positions:
        return image_block_ids.new_zeros((0,)), []
    return torch.cat(flat_positions), segments


def prepare_visual_aux_targets(
    objective: str, targets_src: list[Tensor], segments: list[tuple[int, int]]
) -> Tensor:
    """Assemble the (n_pairs_total, dim) fp32 target matrix for the visual-aux
    loss. Per segment (k, n): rows 1..n of targets_src[k] (the shift-by-one
    "next patch" — row 0 is target-only, nothing predicts it).

    Precondition: `segments` is non-empty — callers gate on it (the no-pairs
    microbatch takes the zero-loss anchor path in chunked_ce_forward instead).

    aim_pixel: targets are REAL pixels (external ground truth — no stop-grad
    needed, no degenerate zero-loss solution exists); per-patch z-score with
    the MAE formula (mean/unbiased-var over the patch dim, eps 1e-6).
    nepa: targets are the connector outputs; detach() is the SimSiam-style
    stop-grad that prevents representational collapse (NEPA ablation: without
    it the cosine slides to 1 and training collapses), then L2-normalize.
    """
    rows = torch.cat([targets_src[k][1 : 1 + n] for k, n in segments])
    if objective == "aim_pixel":
        rows = rows.float()
        mean = rows.mean(dim=-1, keepdim=True)
        var = rows.var(dim=-1, keepdim=True)
        return (rows - mean) / (var + 1.0e-6).sqrt()
    if objective == "nepa":
        return nn.functional.normalize(rows.detach().float(), dim=-1)
    raise ValueError(f"unknown visual_aux objective: {objective!r}")


def build_visual_next_blocks(
    image_block_ids: Tensor, num_observation_rows: list[int]
) -> list[tuple[int, Tensor]]:
    """Return strict within-image blocks for next-observation objectives.

    Each tensor indexes all valid surviving positions for image ``k``. A
    tail-truncated image may retain a strict prefix of its observations, but a
    sequence block may never outgrow or lack its observation source. Blocks
    shorter than two rows are omitted.
    """
    _, seq_len = image_block_ids.shape
    blocks: list[tuple[int, Tensor]] = []
    for batch_idx in range(image_block_ids.shape[0]):
        row = image_block_ids[batch_idx]
        for k_t in torch.unique(row[row >= 0]).tolist():
            k = int(k_t)
            if k >= len(num_observation_rows):
                raise ValueError(
                    f"image block id {k} has no observation source "
                    f"(num images={len(num_observation_rows)})"
                )
            pos = (row == k).nonzero(as_tuple=True)[0]
            n = int(pos.numel())
            if n > int(num_observation_rows[k]):
                raise ValueError(
                    f"image block {k} has {n} surviving rows but only "
                    f"{num_observation_rows[k]} observation rows"
                )
            if n >= 2:
                blocks.append((k, batch_idx * seq_len + pos[:n]))
    return blocks


def distributed_counted_mean(local_sum: Tensor, local_count: int) -> tuple[Tensor, Tensor]:
    """DDP-correct global mean from a graph-connected local differentiable sum.

    DDP averages gradients across ranks, so each rank scales its local sum by
    ``world_size / global_count``. Counts are detached before all-reduce. With
    no valid rows, the caller's graph-connected zero sum remains an anchor.
    """
    count = torch.tensor(float(local_count), dtype=torch.float64, device=local_sum.device)
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
        world_size = torch.distributed.get_world_size()
    if count.item() == 0.0:
        return local_sum * 0.0, count
    return local_sum * (world_size / count.to(local_sum.dtype)), count


def visual_next_pair_metadata(blocks: list[tuple[int, Tensor]]) -> list[dict[str, Any]]:
    """Expose causal pair/candidate metadata for evaluator controls and rollout."""
    return [
        {
            "image_index": k,
            "candidate_positions": pos,
            "current_positions": pos[:-1],
            "target_positions": pos[1:],
            "candidate_labels": torch.arange(1, pos.numel(), device=pos.device),
        }
        for k, pos in blocks
    ]


def cross_image_observation_derangement(
    observations: list[Tensor], blocks: list[tuple[int, Tensor]]
) -> dict[int, int]:
    """Deterministic cyclic image shuffle within shape-compatible groups."""
    shape_groups: dict[tuple[int, ...], list[int]] = {}
    for k, flat_pos in blocks:
        shape = tuple(observations[k][: flat_pos.numel()].shape)
        shape_groups.setdefault(shape, []).append(k)
    return {
        k: group[(index + 1) % len(group)]
        for group in shape_groups.values()
        if len(group) >= 2
        for index, k in enumerate(group)
    }


class NextLatTransition(nn.Module):
    """Weak train-only d=1 residual state transition."""

    def __init__(self, hidden_dim: int, observation_dim: int, mlp_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim + observation_dim),
            nn.Linear(hidden_dim + observation_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, hidden_dim),
        )

    def forward(self, current_hidden: Tensor, next_observation: Tensor) -> Tensor:
        return current_hidden + self.raw_delta(current_hidden, next_observation)

    def raw_delta(self, current_hidden: Tensor, next_observation: Tensor) -> Tensor:
        """Predict the transition delta without the legacy residual addition."""
        return self.mlp(torch.cat((current_hidden, next_observation), dim=-1))

    def transition(self, current_hidden: Tensor, next_observation: Tensor) -> Tensor:
        """Reusable evaluator entrypoint; identical to the train-time call."""
        return self(current_hidden, next_observation)


def visual_next_representations(
    head: nn.Module, objective: str, current_hidden: Tensor, next_observation: Tensor
) -> tuple[Tensor, Tensor]:
    """Return evaluator-facing pre-head and post-head representations.

    This helper performs no detach, sampling, control, or loss construction, so
    sealed evaluators can choose their own hooks without changing train semantics.
    """
    if objective == "next_nce":
        return current_hidden, head(current_hidden)
    if objective == "nextlat":
        transition = getattr(head, "transition", head)
        return torch.cat((current_hidden, next_observation), dim=-1), transition(
            current_hidden, next_observation
        )
    raise ValueError(f"unknown visual next objective: {objective!r}")


def compute_visual_next_loss(
    head: nn.Module,
    objective: str,
    flat_hidden: Tensor,
    observations: list[Tensor],
    blocks: list[tuple[int, Tensor]],
    temperature: float = 0.07,
    nextlat_delta: bool = False,
    nextlat_stop_current: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute same-image InfoNCE or d=1 NextLat over strict causal blocks.

    NCE is a plain global valid-pair mean (not divided by log candidate count);
    this reduction is fixed across all four campaign arms.
    """
    if nextlat_stop_current and (objective != "nextlat" or not nextlat_delta):
        raise ValueError("nextlat_stop_current requires objective=nextlat and nextlat_delta=true")
    device = flat_hidden.device
    totals: dict[str, Tensor] = {
        key: torch.zeros((), dtype=torch.float32, device=device)
        for key in (
            "loss",
            "top1",
            "top5",
            "entropy",
            "margin",
            "state_delta",
            "prediction_error",
            "pred_target_cosine",
            "pred_delta",
            "delta_ratio",
            "true_relative_delta",
            "pred_relative_delta",
            "target_norm",
            "target_std",
            "pred_norm",
            "pred_std",
            "normalized_target_rms",
            "negative_cosine",
            "cosine_margin",
            "regression_loss",
        )
    }
    n_pairs = 0
    margin_pairs = 0
    shuffled: dict[int, int] = {}
    if objective == "nextlat" and nextlat_delta:
        if not isinstance(head, NextLatTransition):
            raise TypeError("nextlat_delta requires a NextLatTransition head")
        # Cyclically derange only blocks whose observations have identical shape.
        # The already-deterministic block order introduces no RNG or sample-stream
        # changes, and groups of one simply have no margin term.
        shuffled = cross_image_observation_derangement(observations, blocks)
    for k, flat_pos in blocks:
        hidden = flat_hidden[flat_pos]
        observation = observations[k][: flat_pos.numel()].to(device)
        current = hidden[:-1]
        count = int(current.shape[0])
        if objective == "next_nce":
            # Both positive targets and the same-image candidate vocabulary are
            # targets: stop gradient into native/CLIP observations.
            candidates = observation.detach().float()
            target_obs = candidates[1:]
            _, pred = visual_next_representations(head, objective, current, target_obs)
            pred = pred.float()
            logits = (
                nn.functional.normalize(pred, dim=-1)
                @ nn.functional.normalize(candidates, dim=-1).t()
            )
            logits = logits / temperature
            labels = torch.arange(1, candidates.shape[0], device=device)
            totals["loss"] += nn.functional.cross_entropy(logits, labels, reduction="sum")
            probs = logits.softmax(dim=-1)
            totals["top1"] += (logits.argmax(-1) == labels).float().sum()
            totals["top5"] += (
                (logits.topk(min(5, logits.shape[-1]), dim=-1).indices == labels[:, None])
                .any(-1)
                .float()
                .sum()
            )
            totals["entropy"] += (-(probs * probs.clamp_min(1e-12).log()).sum(-1)).sum()
            positive = logits.gather(1, labels[:, None]).squeeze(1)
            negative = (
                logits.masked_fill(
                    nn.functional.one_hot(labels, logits.shape[-1]).bool(), float("-inf")
                )
                .max(-1)
                .values
            )
            totals["margin"] += (positive - negative).sum()
            target_metric = target_obs
        elif objective == "nextlat":
            # z_{i+1} is a realized transition INPUT, not a regression target.
            # Native observations therefore remain graph-connected to the connector;
            # frozen CLIP observations arrive detached from the no-grad teacher.
            target_obs = observation[1:]
            next_hidden = hidden[1:]
            target_hidden = next_hidden.detach().float()
            raw_target_delta = target_hidden - current.detach().float()
            if nextlat_delta:
                target_rms = raw_target_delta.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
                target_hidden = raw_target_delta / target_rms
                positive_current = current.detach() if nextlat_stop_current else current
                pred = head.raw_delta(positive_current, target_obs.to(current.dtype)).float()
                totals["normalized_target_rms"] += target_hidden.square().mean(-1).sqrt().sum()
            else:
                _, pred = visual_next_representations(
                    head, objective, current, target_obs.to(current.dtype)
                )
                pred = pred.float()
            regression = (
                nn.functional.smooth_l1_loss(pred, target_hidden, reduction="none").mean(-1).sum()
            )
            totals["loss"] += regression
            totals["regression_loss"] += regression
            if nextlat_delta and k in shuffled:
                negative_obs = (
                    observations[shuffled[k]][1 : 1 + count].to(device).detach().to(current.dtype)
                )
                negative = head.raw_delta(current.detach(), negative_obs).float()
                pos_cos = nn.functional.cosine_similarity(pred, target_hidden, dim=-1)
                neg_cos = nn.functional.cosine_similarity(negative, target_hidden, dim=-1)
                margin = torch.relu(0.10 - pos_cos + neg_cos)
                totals["loss"] += margin.sum()
                totals["negative_cosine"] += neg_cos.sum()
                totals["cosine_margin"] += margin.sum()
                margin_pairs += count
            true_delta = raw_target_delta.norm(dim=-1)
            pred_delta = (
                pred.norm(dim=-1)
                if nextlat_delta
                else (pred - current.detach().float()).norm(dim=-1)
            )
            totals["state_delta"] += true_delta.sum()
            totals["pred_delta"] += pred_delta.sum()
            totals["delta_ratio"] += (pred_delta / true_delta.clamp_min(1e-12)).sum()
            current_norm = current.detach().float().norm(dim=-1).clamp_min(1e-12)
            totals["true_relative_delta"] += (true_delta / current_norm).sum()
            totals["pred_relative_delta"] += (pred_delta / current_norm).sum()
            totals["prediction_error"] += (pred - target_hidden).norm(dim=-1).sum()
            totals["pred_target_cosine"] += nn.functional.cosine_similarity(
                pred, target_hidden, dim=-1
            ).sum()
            target_metric = target_hidden
        else:
            raise ValueError(f"unknown visual next objective: {objective!r}")
        totals["target_norm"] += target_metric.norm(dim=-1).sum()
        totals["target_std"] += target_metric.std(dim=-1, unbiased=False).sum()
        totals["pred_norm"] += pred.norm(dim=-1).sum()
        totals["pred_std"] += pred.std(dim=-1, unbiased=False).sum()
        n_pairs += count
    local_loss_sum = totals.pop("loss")
    if n_pairs == 0:
        local_loss_sum = sum((p.float().sum() for p in head.parameters()), local_loss_sum) * 0.0
    loss, _ = distributed_counted_mean(local_loss_sum, n_pairs)
    metrics = {k: (v / n_pairs).detach() if n_pairs else v.detach() for k, v in totals.items()}
    metrics.update({f"{k}_sum": v.detach() for k, v in totals.items()})
    metrics["loss_sum"] = local_loss_sum.detach()
    metrics["valid_pairs"] = torch.tensor(float(n_pairs), device=device)
    metrics["margin_pairs"] = torch.tensor(float(margin_pairs), device=device)
    metrics["finite"] = torch.isfinite(loss.detach()).float()
    return loss, metrics


def prepare_visual_aux_observations(
    model: Any,
    kind: str,
    image_features: list[Tensor] | None,
    images: list[Tensor] | None,
    positions: list[Tensor] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> list[Tensor]:
    """Build native or frozen-CLIP observations in native patch-row order."""
    if kind == "native":
        return list(image_features or [])
    if kind != "clip":
        raise ValueError(f"unknown visual_aux observation {kind!r}")
    teacher_box = getattr(model, "_distill_teacher", None)
    if not teacher_box or images is None or positions is None:
        return []
    from .visual_distill import reconstruct_image_from_patches

    teacher = teacher_box[0]
    teacher.to(device=device, dtype=dtype)
    vc = model.config.vision_config
    vc_get = (
        vc.get if isinstance(vc, dict) else (lambda key, default=None: getattr(vc, key, default))
    )
    patch_px = int(vc_get("patch_size")) * int(vc_get("pooling_kernel_size"))
    imgs01 = torch.stack(
        [
            reconstruct_image_from_patches(
                patch.to(device),
                pos.to(device),
                patch_px,
                teacher.out_size,
                vc_get("image_mean", None),
                vc_get("image_std", None),
            )
            for patch, pos in zip(images, positions, strict=True)
        ]
    ).to(dtype)
    grids = teacher.encode(imgs01)["grid"]
    observations: list[Tensor] = []
    for grid, pos in zip(grids, positions, strict=True):
        pos = pos.to(device)
        gh = int(pos[:, 1].max().item()) + 1
        gw = int(pos[:, 0].max().item()) + 1
        resized = nn.functional.interpolate(
            grid.permute(2, 0, 1).unsqueeze(0).float(),
            size=(gh, gw),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        observations.append(resized[:, pos[:, 1], pos[:, 0]].t().detach())
    return observations


def get_dynamic_vlm_class(
    base_language_model_name_or_path: str,  # e.g., "google/gemma-3-4b-it"
):
    # Determine the base LLM's actual config class and model class
    try:
        base_language_model_actual_config = AutoConfig.from_pretrained(
            base_language_model_name_or_path, trust_remote_code=True
        )
        base_language_model_config_class = base_language_model_actual_config.__class__
    except Exception as _:
        config_file = Path(base_language_model_name_or_path) / "config.json"
        try:
            data = json.loads(config_file.read_text())
            base_language_model_name_or_path = data["hf_name"]
            base_language_model_actual_config = AutoConfig.from_pretrained(
                base_language_model_name_or_path, trust_remote_code=True
            )
            base_language_model_config_class = base_language_model_actual_config.__class__
        except Exception as e:
            raise e

    if base_language_model_config_class not in MODEL_FOR_CAUSAL_LM_MAPPING:
        raise ValueError(
            f"Config class {base_language_model_config_class.__name__} for LLM {base_language_model_name_or_path} "
            f"not in MODEL_FOR_CAUSAL_LM_MAPPING. Cannot determine parent CausalLM class."
        )
    ParentLLMClass = MODEL_MAPPING[base_language_model_config_class]
    ParentCausalLLMClass = MODEL_FOR_CAUSAL_LM_MAPPING[base_language_model_config_class]
    log.info(
        f"Determined ParentLLMClass and ParentCausalLLMClass for VLM: {ParentLLMClass.__name__} and {ParentCausalLLMClass.__name__} (from {base_language_model_name_or_path})"
    )
    return ParentLLMClass, ParentCausalLLMClass, base_language_model_name_or_path


def create_dynamic_vlm_class(
    base_language_model_name_or_path: str,  # e.g., "google/gemma-3-4b-it"
    config_class: Any,
    ParentLLMClass: Any,
):
    @override
    def __init__(self: Any, config):  # pyright: ignore
        super(self.__class__, self).__init__(config)
        # Visual FFN experts (spec 2026-06-14): attach the per-layer
        # modality-routed expert structure on BOTH paths (no-op unless
        # config.visual_expert), so checkpoint shards have a module to load
        # into; the text->visual weight copy is fresh-build-only (vlm.py).
        install_visual_experts(self, config)
        # nepacap F1: vision-pathway LoRA sibling (parameter-efficient alternative to
        # the MoT untie), same routing point, no-op unless config.visual_expert_lora.
        install_visual_lora(self, config)
        # Audio port of nepacap F1: the same routed LoRA on the AUDIO soft tokens,
        # no-op unless config.audio_expert_lora. Appends onto the shared
        # _visual_routed_modules list so the mask setter / init cover it too.
        install_audio_lora(self, config)
        if not config.lazy_load:
            self.vision_model = self._build_vision_model(config)
            self.connector = self._build_connector(config)
            self.audio_connector = self._build_audio_connector(config)
            self.visual_prefix = self._build_visual_prefix(config)
        log.info(f"DynamicVLM class {self.__class__.__name__} initialized.")

    def init_other_components(self: Any) -> None:
        self.vision_model = self._build_vision_model(self.config)
        self.connector = self._build_connector(self.config)
        self.audio_connector = self._build_audio_connector(self.config)
        self.visual_prefix = self._build_visual_prefix(self.config)

    def _build_vision_model(self: Any, config: Any) -> PreTrainedModel | None:
        vision_config = config.vision_config
        if getattr(vision_config, "hf_name", None) is None:
            # Encoder-free path (gemma4_unified-style, connector type "raw_patch"):
            # there is no vision tower at all — raw patches from RawImageProcessor
            # go straight to the connector. Returning None here covers both the
            # fresh-build path (init_other_components) and the checkpoint-reload
            # path (__init__ under meta device), since both funnel through this
            # builder. Downstream, encode dispatch checks `vision_model is None`.
            return None
        # transformers v5 instantiates the model under a `torch.device("meta")`
        # context during `from_pretrained` (modeling_utils: `with torch.device("meta")`).
        # A nested `from_pretrained` inside that context is explicitly forbidden
        # (integrations/accelerate.check_and_set_device_map raises). This branch is
        # hit when RELOADING a saved VLM checkpoint (lazy_load=False -> vision tower
        # built in __init__): there the vision weights already live in the VLM
        # checkpoint, so we only need the module *structure* and let the outer
        # from_pretrained populate the weights. Build with `from_config` (no weight
        # download) under a meta context; use `from_pretrained` only on the
        # fresh-build path (init_other_components, run outside any meta context).
        under_meta = torch.tensor([]).device.type == "meta"
        if under_meta:
            hf_vision_config = AutoConfig.from_pretrained(
                vision_config.hf_name, trust_remote_code=True
            )
            if getattr(hf_vision_config, "vision_config", None) is not None:
                hf_vision_config = hf_vision_config.vision_config
            hf_vision_config._attn_implementation = "sdpa"  # pyright: ignore
            visual_encoder: PreTrainedModel = AutoModel.from_config(
                hf_vision_config, trust_remote_code=True
            )
        else:
            visual_encoder = AutoModel.from_pretrained(
                vision_config.hf_name,
                trust_remote_code=True,
                # Pin the vision tower to sdpa explicitly (matches the current
                # transformers default for these encoders; guards against future
                # library default changes). Note: a VisionConfig field would NOT
                # work here — PretrainedConfig.__init__ pops 'attn_implementation'
                # into the private _attn_implementation, so a schema knob would be
                # silently dead.
                attn_implementation="sdpa",
            )
        if getattr(visual_encoder, "vision_model", None):
            visual_encoder = visual_encoder.vision_model  # pyright: ignore
        return visual_encoder

    def _build_connector(self: Any, config: Any) -> Connector | None:
        connector_config = config.connector_config
        # Vision pathway master switch (audio-only / text-only models): when the
        # connector is disabled, build NO image connector at all — the model then
        # carries zero vision params, so DeepSpeed/DDP never stall on unused
        # vision parameters. Paired with visual_encoder.hf_name: null (no tower)
        # this fully removes the vision pathway; get_data_args forces
        # is_multimodal False so no dummy image entries reach the absent connector.
        if not getattr(connector_config, "enabled", True):
            return None
        connector_class = connector_map.get(connector_config.type)
        if not connector_class:
            raise ValueError(f"Unsupported connector type: {connector_config.type}")
        return connector_class(
            connector_config,
            self.config.vision_config.hidden_size,
            config.hidden_size,
        )

    def _build_audio_connector(self: Any, config: Any) -> Connector | None:
        """Audio pathway (encoder-free, gemma4_unified-style): a connector that
        projects raw waveform frames into LM space. None when the config has no
        audio_config or it is disabled — vision-only models stay audio-free."""
        audio_config = getattr(config, "audio_config", None)
        if audio_config is None or not getattr(audio_config, "enabled", True):
            return None
        connector_class = connector_map.get(audio_config.type)
        if not connector_class:
            raise ValueError(f"Unsupported audio connector type: {audio_config.type}")
        # The "image_hidden_size" slot carries the connector's input feature dim,
        # derived from the audio config (never hand-set): the raw frame size
        # (samples_per_token) for raw_waveform, or the log-Mel band count
        # (n_mels) for mel_patch.
        if audio_config.type == "mel_patch":
            feature_dim = int(getattr(audio_config, "n_mels", 80))
        else:
            feature_dim = int(getattr(audio_config, "samples_per_token", 640))
        return connector_class(
            audio_config,
            feature_dim,
            config.hidden_size,
        )

    def _build_visual_prefix(self: Any, config: Any) -> VisualPrefix | None:
        """Dedicated internal visual-prefix stack (spec 2026-06-14): K
        bidirectional layers over each image's connector tokens before they
        enter the shared LLM. None unless config.visual_prefix — baseline models
        carry no extra module (audio-connector / visual_aux_head pattern), and
        old checkpoints (no visual_prefix_* keys) load unchanged."""
        if not getattr(config, "visual_prefix", False):
            return None
        depth = int(getattr(config, "visual_prefix_depth", 6) or 6)
        n_heads = int(getattr(config, "visual_prefix_heads", 0) or config.num_attention_heads)
        intermediate = int(
            getattr(config, "visual_prefix_intermediate", 0) or config.intermediate_size
        )
        return VisualPrefix(
            dim=config.hidden_size, depth=depth, n_heads=n_heads, intermediate=intermediate
        )

    DynamicVLMClass = type(
        "VLM",
        (ParentLLMClass,),  # Inherit from the specific LLM class
        {
            "config_class": config_class,
            "__init__": __init__,
            "init_other_components": init_other_components,
            "_build_connector": _build_connector,
            "_build_audio_connector": _build_audio_connector,
            "_build_vision_model": _build_vision_model,
            "_build_visual_prefix": _build_visual_prefix,
        },
    )
    return DynamicVLMClass


def install_xmodal_masks(
    self: Any,
    attn2d: Tensor,
    image_block_ids: Tensor | None,
    labels: Tensor | None,
    query_block_ids: Tensor | None = None,
) -> Tensor:
    """Build the cross-modal-arm 4D mask(s) (plan 2026-06-10). Returns the
    tensor to pass downstream as attention_mask; for img2q_window additionally
    stashes the windowed mask on the in-window layers' attention modules
    (consumed by sdpa_xmodal_forward; decode steps shape-guard it away) and
    clears the stash on out-of-window layers. Module-level (like forward) so
    tests can call it unbound with a SimpleNamespace self; attached to the
    dynamic class in the assembly dict below."""
    mode = str(getattr(self.config, "cross_modal_mask_mode", "none") or "none")
    ignore_index = int(getattr(self.config, "ignore_index", -100))
    # Chat-delimiter ids the conversation preprocessor unmasks into the labels
    # (Qwen ChatML im_start/im_end/newline). Excluded from the prefix-boundary
    # search so a leading delimiter at position 0 cannot collapse the prefix to
    # empty (xmodal_mask._prefix). Set at load time in vlm.py.
    skip_ids = getattr(self.config, "cross_modal_prefix_skip_ids", None)
    if mode == "prefix_lm":
        return _xmodal_mask.build_cross_modal_mask(
            attn2d, None, labels, mode, ignore_index=ignore_index, prefix_skip_ids=skip_ids
        )
    if mode == "bidir_image":
        # Global (all-layer) mask, like prefix_lm: causal everywhere plus
        # bidirectional edges INSIDE each image block (NEO-style). A no-image
        # microbatch has no block ids -> plain causal base.
        if image_block_ids is None:
            return _xmodal_mask.build_base_mask(attn2d)
        return _xmodal_mask.build_cross_modal_mask(
            attn2d,
            image_block_ids,
            labels,
            mode,
            ignore_index=ignore_index,
            prefix_skip_ids=skip_ids,
        )
    win = _xmodal_mask.build_cross_modal_mask(
        attn2d,
        image_block_ids,
        labels,
        mode,
        ignore_index=ignore_index,
        query_block_ids=query_block_ids,
        prefix_skip_ids=skip_ids,
    )
    base = _xmodal_mask.build_base_mask(attn2d)
    lo, hi = (int(x) for x in getattr(self.config, "cross_modal_mask_window", [1, 9]))
    for idx, layer in enumerate(self.model.layers):
        layer.self_attn._xmodal_mask = win if (lo - 1) <= idx <= (hi - 1) else None
    return base


def is_visual_expert_param(name: str) -> bool:
    """True iff a parameter name belongs to a visual-expert sibling or its gate
    (FFN `mlp_visual` / norm `norm_visual` / attention `proj_visual`, plus the
    per-expert sigmoid gates `expert_gate_*`). Single source of truth shared by
    train/set_trainable.py + train/grad_probe.py so the three experts get
    identical trainability / probe treatment. The sibling markers carry
    surrounding dots so they match the `<dotted-parent>.<sibling>.<weight>`
    parameter path and never a prefix like `visual_aux`/`visual_distill`;
    `expert_gate` matches the gate Linears. (Markers are inlined, not a module
    constant, so the static hub-export mirror copies this helper self-contained.)"""
    markers = (
        ".mlp_visual.",
        ".norm_visual.",
        ".proj_visual.",
        "expert_gate",
        # nepacap F1: vision-pathway LoRA adapters (routed like the MoT untie).
        ".lora_A.",
        ".lora_B.",
    )
    return any(m in name for m in markers)


def _routed_expert_forward(self: Any, hidden_states: Tensor) -> Tensor:
    """Instance-level forward for a sublayer carrying a vision-specific sibling
    (EVEv2 / Mono-InternVL arXiv:2410.08202 / BREEN). Routes each token through
    the shared (text) computation (`_text_cls_forward`, the original unbound class
    forward) or its visual sibling (`_visual_sibling_attr`), blended by the
    per-token image mask stashed on the module by the causal forward, with an
    optional BREEN per-expert sigmoid gate (F.sigmoid(gate(x)) * out) on each
    path. Used identically by all three experts — FFN (`mlp`), norm
    (`input_layernorm`/`post_attention_layernorm`) and attention (`{q,k,v,o}_proj`)
    — because each is token-wise, so the (B, N, 1) mask broadcasts over every
    output dim. Training always runs BOTH paths (the mask is all-zero for
    text-only batches) so the visual sibling keeps a gradient every step —
    required so DeepSpeed ZeRO does not assert on uneven param participation
    across ranks; with no mask set (cached decode / eval text-only) only the
    shared path runs (bit-identical to baseline when ungated). The mask is a
    non-grad (B, N, 1) tensor that persists on the module across the
    forward+backward of a step, so gradient-checkpoint recompute reproduces the
    same routing."""
    text_out = self._text_cls_forward(self, hidden_states)
    gated = self._expert_gate
    if gated:
        # BREEN per-expert sigmoid gate on the shared (text) path; the visual
        # path is gated below with its own gate.
        text_out = torch.sigmoid(self.expert_gate_text(hidden_states)) * text_out
    mask = self._visual_mask
    if mask is None:
        return text_out
    visual_out = getattr(self, self._visual_sibling_attr)(hidden_states)
    if gated:
        visual_out = torch.sigmoid(self.expert_gate_visual(hidden_states)) * visual_out
    return text_out * (1.0 - mask) + visual_out * mask


def _install_routed_sibling(
    module: nn.Module, sibling_attr: str, sibling: nn.Module, config: Any
) -> None:
    """Attach `sibling` (a same-class, same-shape vision copy supplied by the
    caller) under `module.<sibling_attr>`, build the optional BREEN sigmoid gate
    pair, and override `module.forward` to route per token (see
    _routed_expert_forward). The shared (text) weights keep their original
    parameter names so the HF backbone and any checkpoint still load unchanged;
    the sibling (and gates) are new keys that the checkpoint carries on reload and
    `_init_weights` materializes on a fresh build (visual_aux pattern). Caller
    guards idempotency via `_visual_expert_installed`."""
    setattr(module, sibling_attr, sibling)
    module._visual_mask = None
    module._visual_sibling_attr = sibling_attr
    # Per-expert sigmoid gate (BREEN, optional). Built on BOTH paths so checkpoint
    # shards have a module to load into; near-identity init is a fresh-build-only
    # step (init_visual_expert_gates). The gate consumes the module's INPUT, whose
    # width is `in_features` for a projection (o_proj differs from hidden_size) and
    # hidden_size for the FFN / norm.
    if bool(getattr(config, "visual_expert_gate", False)):
        gate_in = module.in_features if isinstance(module, nn.Linear) else int(config.hidden_size)
        module.expert_gate_text = nn.Linear(gate_in, 1)
        module.expert_gate_visual = nn.Linear(gate_in, 1)
        module._expert_gate = True
    else:
        module._expert_gate = False
    # The ORIGINAL (text) computation as the unbound class forward: calling it on
    # `self` runs only the shared weights and never recurses into the sibling or
    # this override.
    module._text_cls_forward = type(module).forward
    module.forward = _routed_expert_forward.__get__(module, type(module))
    module._visual_expert_installed = True


def _visual_expert_layer_idxs(model: Any, config: Any) -> list[int]:
    """0-based decoder-layer indices the experts attach to: `visual_expert_layers`
    if set (clamped to range), else every layer."""
    layers_cfg = getattr(config, "visual_expert_layers", None)
    n = len(model.layers)
    return list(range(n)) if not layers_cfg else [int(i) for i in layers_cfg if 0 <= int(i) < n]


def install_visual_experts(model: Any, config: Any) -> None:
    """Attach the per-decoder-layer modality-routed visual experts (spec
    2026-06-14) to a built LM backbone: any combination of the FFN expert
    (Mono-InternVL `mlp.mlp_visual`), the norm expert (EVEv2 modality-specific
    `input_layernorm`/`post_attention_layernorm`) and the attention expert (EVEv2
    modality-specific `{q,k,v,o}_proj`), each routed per token by the image+query
    mask, with the optional shared BREEN sigmoid gate. Independently toggled by
    config.visual_expert_{ffn,norm,attention} under the master config.visual_expert;
    `visual_expert_layers` selects the layers. The original sublayers keep their
    parameter names (HF backbone / checkpoint still load unchanged); the visual
    copies are siblings. Called from __init__ on BOTH the fresh-build and
    checkpoint-reload paths so the structure exists when weights land; the
    text->visual weight copy is a separate fresh-build-only step
    (init_visual_experts_from_text). Idempotent."""
    if not getattr(config, "visual_expert", False):
        return
    # Back-compat: checkpoints predating the ffn/norm/attention split carry only
    # `visual_expert` (= the old FFN toggle); default ffn True there so they
    # rebuild exactly the FFN expert. norm/attention default off (baseline).
    want_ffn = bool(getattr(config, "visual_expert_ffn", True))
    want_norm = bool(getattr(config, "visual_expert_norm", False))
    want_attn = bool(getattr(config, "visual_expert_attention", False))
    idxs = _visual_expert_layer_idxs(model, config)
    n = len(model.layers)
    ffn_mlps: list[nn.Module] = []
    routed: list[nn.Module] = []
    n_norm = n_attn = 0
    for i in idxs:
        layer = model.layers[i]
        # (module, sibling_attr, fresh same-class sibling). Fresh siblings are
        # built under meta during from_pretrained and materialized by
        # _init_weights on a fresh build or by the checkpoint shards on reload
        # (exactly like visual_aux_head). deepcopy gives a same-class, same-shape,
        # meta-safe clone for norm/projection modules whose __init__ signature is
        # not `(config)`.
        targets: list[tuple[nn.Module, str, nn.Module]] = []
        if want_ffn:
            mlp = layer.mlp
            targets.append((mlp, "mlp_visual", type(mlp)(config)))
            ffn_mlps.append(mlp)
        if want_norm:
            # EVEv2 modality-specific norms.
            for norm_attr in ("input_layernorm", "post_attention_layernorm"):
                norm = getattr(layer, norm_attr, None)
                if norm is not None:
                    targets.append((norm, "norm_visual", copy.deepcopy(norm)))
                    n_norm += 1
        if want_attn:
            # EVEv2 modality-specific attention: split ONLY the q/k/v/o projection
            # weights per token. RoPE, q_norm/k_norm, the causal/cross-modal mask
            # and the KV-cache are untouched, so the attention pattern is unchanged
            # — vision tokens just use the vision projection weights.
            attn = layer.self_attn
            for proj_attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(attn, proj_attr, None)
                if proj is not None:
                    targets.append((proj, "proj_visual", copy.deepcopy(proj)))
                    n_attn += 1
        for module, sibling_attr, sibling in targets:
            if not getattr(module, "_visual_expert_installed", False):
                _install_routed_sibling(module, sibling_attr, sibling, config)
            routed.append(module)
    # Keep the FFN-expert list under its historical name (any external reference /
    # FFN-specific logic still works); the mask setter / init use the unified list.
    model._visual_expert_mlps = ffn_mlps
    model._visual_routed_modules = routed
    log.info(
        f"Installed visual experts on up to {len(idxs)}/{n} decoder layers "
        f"(ffn={len(ffn_mlps) if want_ffn else 0}, norm={n_norm}, attn_proj={n_attn}, "
        f"gate={bool(getattr(config, 'visual_expert_gate', False))})."
    )


def init_visual_experts_from_text(model: Any) -> None:
    """Fresh-build only: copy each routed sublayer's shared (text) weights into
    its visual sibling so the sibling starts identical and diverges from there
    (Mono-InternVL init-from-LLM / EVEv2 modality-specific init). Makes enabling
    an expert a step-0 no-op (modulo the optional gate). No-op when no experts
    installed."""
    count = 0
    for module in getattr(model, "_visual_routed_modules", []):
        sibling_attr = getattr(module, "_visual_sibling_attr", None)
        if sibling_attr is None:
            # nepacap F1: a LoRA-routed module shares _visual_routed_modules but
            # carries no MoT sibling (its adapter is init'd by init_visual_lora).
            continue
        # Only the shared (text) sublayer weights — exclude the visual sibling
        # itself AND the per-expert sigmoid gates (expert_gate_*), which the plain
        # sibling does not have.
        text_sd = {
            k: v
            for k, v in module.state_dict().items()
            if not k.startswith(f"{sibling_attr}.") and not k.startswith("expert_gate")
        }
        getattr(module, sibling_attr).load_state_dict(text_sd)
        count += 1
    if count:
        log.info(f"Initialized {count} visual-expert siblings from their text weights.")


def _resolve_target_submodule(layer: nn.Module, attr: str) -> nn.Module | None:
    """Locate a LoRA target leaf (e.g. 'q_proj' under self_attn, 'gate_proj' under
    mlp) inside a decoder layer. Returns None if not found."""
    for parent_attr in ("self_attn", "mlp"):
        parent = getattr(layer, parent_attr, None)
        if parent is not None and hasattr(parent, attr):
            return getattr(parent, attr)
    return None


def _routed_lora_forward(self: Any, hidden_states: Tensor) -> Tensor:
    """Instance-level forward for a Linear carrying a vision-pathway LoRA adapter
    (nepacap F1). The SHARED (frozen) base projection runs for EVERY token via the
    original unbound class forward (`_lora_base_forward`); IMAGE tokens ALSO get the
    low-rank delta (alpha/rank)*B(A(x)) added, blended by the per-token image mask
    stashed on the module by the causal forward (`_visual_mask`, the SAME mask the
    MoT untie uses). Text tokens (mask 0) are bit-identical to the frozen base; with
    no mask set (eval / cached text-only decode) only the base runs. `lora_B` is
    zero-initialized so at step 0 the delta is 0 and the forward == frozen base. The
    mask persists on the module across forward+backward so gradient-checkpoint
    recompute reproduces the routing (identical guarantee to _routed_expert_forward)."""
    base_out = self._lora_base_forward(self, hidden_states)
    mask = self._visual_mask
    if mask is None:
        return base_out
    delta = self.lora_B(self.lora_A(hidden_states)) * self.lora_scaling
    return base_out + delta * mask


def _install_routed_lora(module: nn.Module, rank: int, alpha: int) -> None:
    """Attach a routed LoRA adapter (lora_A / lora_B, no bias) to a Linear `module`
    and override its forward to add the image-routed low-rank delta (see
    _routed_lora_forward). The base weight keeps its original parameter name so the
    HF backbone / checkpoint load unchanged; lora_A/lora_B are new keys the
    checkpoint carries on reload and init_visual_lora materializes on a fresh build.
    Idempotent via `_visual_lora_installed`."""
    in_f = int(module.in_features)
    out_f = int(module.out_features)
    module.lora_A = nn.Linear(in_f, rank, bias=False)
    module.lora_B = nn.Linear(rank, out_f, bias=False)
    module.lora_scaling = float(alpha) / float(rank)
    module._visual_mask = None
    module._lora_base_forward = type(module).forward
    module.forward = _routed_lora_forward.__get__(module, type(module))
    module._visual_lora_installed = True


def install_visual_lora(model: Any, config: Any) -> None:
    """Attach vision-pathway LoRA adapters (nepacap F1) to the selected Linear
    sublayers of every decoder layer, routed per token by the image mask — the same
    routing point as install_visual_experts, but a low-rank W+(a/r)BA delta on the
    SHARED weight instead of a full-untie sibling. Targets config.visual_lora_targets
    (default q/k/v/o + gate/up/down, mirroring the MoT untie). Called from the
    backbone __init__ on BOTH fresh-build and reload paths so the structure exists
    when weights land; the A/B init is fresh-build-only (init_visual_lora). No-op
    unless config.visual_expert_lora. Idempotent."""
    if not bool(getattr(config, "visual_expert_lora", False)):
        return
    rank = int(getattr(config, "visual_lora_rank", 32) or 32)
    alpha = int(getattr(config, "visual_lora_alpha", 64) or 64)
    targets = list(
        getattr(config, "visual_lora_targets", None)
        or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    idxs = _visual_expert_layer_idxs(model, config)
    routed: list[nn.Module] = []
    for i in idxs:
        layer = model.layers[i]
        for attr in targets:
            module = _resolve_target_submodule(layer, attr)
            if module is None or not isinstance(module, nn.Linear):
                continue
            ffn_expert_owns_module = (
                getattr(layer.mlp, "_visual_expert_installed", False)
                and getattr(layer.mlp, attr, None) is module
            )
            if getattr(module, "_visual_expert_installed", False) or ffn_expert_owns_module:
                raise ValueError(
                    f"visual_expert_lora target {attr!r} on decoder layer {i} overlaps "
                    "a MoT visual-expert route; installing the LoRA adapter would either "
                    "replace that routed forward or put the adapter on a branch discarded "
                    "for image tokens (no useful gradient, uneven ZeRO participation). "
                    "The full-untie MoT expert and the vision-pathway LoRA are mutually "
                    "exclusive on a projection — enable only one, or drop the overlapping "
                    "leaf from visual_lora.targets."
                )
            if not getattr(module, "_visual_lora_installed", False):
                _install_routed_lora(module, rank, alpha)
            routed.append(module)
    # Share the routed-modules list with the mask setter (_set_visual_mask reads
    # model._visual_routed_modules) so each LoRA leaf receives the per-token image
    # mask. Dedup by id (defensive; LoRA and MoT are mutually exclusive per arm).
    existing = getattr(model, "_visual_routed_modules", [])
    seen = {id(m) for m in existing}
    model._visual_routed_modules = list(existing) + [m for m in routed if id(m) not in seen]
    log.info(
        f"Installed vision-pathway LoRA (rank={rank}, alpha={alpha}) on {len(routed)} "
        f"Linear sublayers across {len(idxs)}/{len(model.layers)} decoder layers "
        f"(targets={targets})."
    )


def install_audio_lora(model: Any, config: Any) -> None:
    """Attach audio-pathway routed LoRA adapters (audio port of nepacap F1) to the
    selected Linear sublayers of every decoder layer, routed per token by the AUDIO
    mask — the audio analog of install_visual_lora. Structurally identical: it reuses
    the SAME low-rank W+(a/r)BA delta and the SAME instance-level _routed_lora_forward
    (which reads module._visual_mask), so the mask setter (_set_visual_mask) and the
    fresh-build init (init_visual_lora) both cover these adapters via the shared
    model._visual_routed_modules list — the only difference from the vision LoRA is
    the source of the routing mask (audio_block_ids >= 0, wired in the causal forward
    / generate). Targets config.audio_lora_targets; layers config.audio_lora_layers
    (None = all). Called from the backbone __init__ on BOTH fresh-build and reload
    paths so the structure exists when weights land. No-op unless config.audio_expert_
    lora. Idempotent.

    In the audio-only model the vision pathway is disabled, so there is no MoT visual
    expert to overlap; the guard below is kept only for symmetry (it fires solely if
    a module already carries a full-untie sibling, which never happens here)."""
    if not bool(getattr(config, "audio_expert_lora", False)):
        return
    rank = int(getattr(config, "audio_lora_rank", 32) or 32)
    alpha = int(getattr(config, "audio_lora_alpha", 64) or 64)
    targets = list(
        getattr(config, "audio_lora_targets", None)
        or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    layers_cfg = getattr(config, "audio_lora_layers", None)
    n = len(model.layers)
    idxs = list(range(n)) if not layers_cfg else [int(i) for i in layers_cfg if 0 <= int(i) < n]
    routed: list[nn.Module] = []
    for i in idxs:
        layer = model.layers[i]
        for attr in targets:
            module = _resolve_target_submodule(layer, attr)
            if module is None or not isinstance(module, nn.Linear):
                continue
            ffn_expert_owns_module = (
                getattr(layer.mlp, "_visual_expert_installed", False)
                and getattr(layer.mlp, attr, None) is module
            )
            if getattr(module, "_visual_expert_installed", False) or ffn_expert_owns_module:
                raise ValueError(
                    f"audio_expert_lora target {attr!r} on decoder layer {i} overlaps a "
                    "full-untie MoT visual-expert route; the routed LoRA and the MoT "
                    "expert are mutually exclusive on a projection. Enable only one, or "
                    "drop the overlapping leaf from audio_lora.targets."
                )
            if not getattr(module, "_visual_lora_installed", False):
                _install_routed_lora(module, rank, alpha)
            routed.append(module)
    # Share the routed-modules list with the mask setter (_set_visual_mask reads
    # model._visual_routed_modules) so each audio-LoRA leaf receives the per-token
    # audio mask, exactly like the vision LoRA. Dedup by id.
    existing = getattr(model, "_visual_routed_modules", [])
    seen = {id(m) for m in existing}
    model._visual_routed_modules = list(existing) + [m for m in routed if id(m) not in seen]
    log.info(
        f"Installed audio-pathway LoRA (rank={rank}, alpha={alpha}) on {len(routed)} "
        f"Linear sublayers across {len(idxs)}/{len(model.layers)} decoder layers "
        f"(targets={targets})."
    )


def init_visual_lora(model: Any) -> None:
    """Fresh-build only: Kaiming-uniform init lora_A, ZERO init lora_B (standard
    LoRA init) so at step 0 the delta B(A(x)) == 0 and the routed forward equals the
    frozen base (near-identity). Materializes the adapters on a real device (they are
    MISSING KEYS in the base-LM checkpoint -> to_empty garbage otherwise, same trap
    as init_learnable_query). Reloads carry trained A/B and skip this."""
    import math

    count = 0
    for module in getattr(model, "_visual_routed_modules", []):
        if not getattr(module, "_visual_lora_installed", False):
            continue
        dev = next(
            (p.device for p in module.parameters() if p.device.type != "meta"),
            torch.device("cpu"),
        )
        a, b = module.lora_A, module.lora_B
        a.weight = nn.Parameter(
            torch.empty(tuple(a.weight.shape), dtype=a.weight.dtype, device=dev)
        )
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        b.weight = nn.Parameter(
            torch.zeros(tuple(b.weight.shape), dtype=b.weight.dtype, device=dev)
        )
        count += 1
    if count:
        log.info(f"Initialized {count} vision-pathway LoRA adapters (Kaiming-A, zero-B).")


def init_cappa_mask_token(model: Any) -> None:
    """Fresh-build only: initialize the CapPa [MASK] token embedding (nepacap F3) to
    the MEAN of the input embedding matrix. A bare Parameter on the ForCausalLM is a
    MISSING KEY in the base-LM checkpoint and post_init's _init_weights never touches
    a top-level Parameter (same trap as init_learnable_query), so materialize it on a
    real device here. Reloads carry the trained token. No-op when CapPa is off."""
    tok = getattr(model, "cappa_mask_token", None)
    if tok is None:
        return
    emb = model.get_input_embeddings().weight
    dev = next(
        (p.device for p in model.parameters() if p.device.type != "meta"),
        torch.device("cpu"),
    )
    mean_emb = emb.detach().to(dev).float().mean(dim=0).to(tok.dtype)
    model.cappa_mask_token = nn.Parameter(mean_emb)
    log.info(f"Initialized CapPa [MASK] token {tuple(mean_emb.shape)} (mean input embedding).")


def init_learnable_query(model: Any) -> None:
    """Fresh-build only: initialize the learnable query Parameter (BREEN port).

    A bare nn.Parameter added to a `from_pretrained` model is a MISSING KEY in
    the base-LM checkpoint, and the backbone's `_init_weights` only initializes
    recognized module types (Linear/Embedding/RMSNorm) — it never touches a
    top-level Parameter. So the query is left as `to_empty` (uninitialized)
    memory → garbage/NaN → a NaN forward from step 0. Materialize it on a real
    device and randn-init at the LM's init scale. Reloads carry the trained
    queries (this is fresh-build only). No-op when absent."""
    q = getattr(model, "learnable_query", None)
    if q is None:
        return
    std = float(getattr(model.config, "initializer_range", 0.02) or 0.02)
    dev = next(
        (p.device for p in model.parameters() if p.device.type != "meta"),
        torch.device("cpu"),
    )
    new = torch.empty(tuple(q.shape), dtype=q.dtype, device=dev).normal_(mean=0.0, std=std)
    model.learnable_query = nn.Parameter(new)
    log.info(f"Initialized learnable_query {tuple(new.shape)} (randn x {std:.3g}).")


def init_visual_distill_buffers(model: Any) -> None:
    """Fresh-build only: re-materialize the visual-distill head's anti-collapse
    EMA / step buffers (debias_mean, debias_var, debias_inited, _ac_step).

    SAME trap as init_learnable_query, for BUFFERS: a `from_pretrained` build
    leaves these as `to_empty` garbage — they are MISSING KEYS in the base-LM
    checkpoint, and the backbone `_init_weights` only initializes recognized
    module TYPES (Linear/Embedding/RMSNorm), never a registered buffer. A
    garbage-truthy `debias_inited` makes the EMA skip its lazy init and subtract
    an uninitialized (often Inf) running mean from the target -> NaN per-patch
    cosine -> the microbatch is skipped EVERY step. It is NON-DETERMINISTIC per
    run: it fires only when the uninitialized `debias_inited` byte happens to be
    truthy (which is why sibling arms with identical loss code die or survive at
    random). Reset the buffers to their definitions (mean 0, var 1, inited False,
    step 0); the EMA re-warms within a step. Reloads carry the trained buffers
    (persistent) and skip this fresh-build path. No-op when the head is absent."""
    head = getattr(model, "visual_distill_head", None)
    if head is None:
        return
    dev = next(
        (p.device for p in model.parameters() if p.device.type != "meta"),
        torch.device("cpu"),
    )
    reset = []
    for name, fill, dtype in (
        ("debias_mean", 0.0, None),
        ("debias_var", 1.0, None),
        ("debias_inited", 0.0, torch.bool),
        ("_ac_step", 0.0, torch.long),
    ):
        b = getattr(head, name, None)
        if b is None:
            continue
        dt = b.dtype if dtype is None else dtype
        head.register_buffer(
            name, torch.full(tuple(b.shape), fill, dtype=dt, device=dev), persistent=True
        )
        reset.append(name)
    if reset:
        log.info(f"Re-initialized visual-distill anti-collapse buffers: {reset}.")


def init_visual_expert_gates(model: Any) -> None:
    """Fresh-build only: initialize each per-expert sigmoid gate (on EVERY routed
    sublayer — FFN/norm/attention) to near-identity (zero weight, bias 4.0 ->
    sigmoid(4)≈0.982) so training starts from a nearly ungated routed sublayer,
    then learns to attenuate. Near-identity, NOT a literal t=0 no-op: it scales
    each sublayer by ~0.982 (≈1.8% attenuation) from step 0 (raise the bias toward
    6-8 for a closer-to-identity start). Reloads skip this — the checkpoint carries
    trained gates. No-op when gates are off (no expert_gate_* modules)."""
    count = 0
    for module in getattr(model, "_visual_routed_modules", []):
        for name in ("expert_gate_text", "expert_gate_visual"):
            g = getattr(module, name, None)
            if g is None:
                continue
            nn.init.zeros_(g.weight)
            nn.init.constant_(g.bias, 4.0)
            count += 1
    if count:
        log.info(f"Initialized {count} visual-expert sigmoid gates to near-identity.")


def caption_token_dropout_rate(step: int, max_steps: int, p_start: float, p_end: float) -> float:
    """Linear ramp p_start -> p_end over the optimizer-step budget (exp10 S1
    caption-token dropout). ``step`` is the rank-identical HF Trainer
    ``state.global_step`` (mirrored into the model buffer by
    ``VLMTrainer._sync_caption_dropout_step``), NOT a per-microbatch forward
    counter — a microbatch counter advances at grad_accum x the rate and
    diverges across DDP ranks whose per-step batch counts differ. The fraction
    is clamped to [0, 1]; max_steps <= 0 -> full ramp (frac = 1)."""
    frac = min(1.0, max(0.0, step / max_steps)) if max_steps > 0 else 1.0
    return p_start + (p_end - p_start) * frac


def caption_token_dropout_prob(config: Any, step: int) -> float:
    """Resolve the current drop probability from the (flattened) model config +
    the mirrored optimizer step. Returns 0.0 when disabled, so
    ``apply_caption_token_dropout`` no-ops and the forward is bit-identical to
    the baseline."""
    if not bool(getattr(config, "caption_token_dropout_enabled", False)):
        return 0.0
    return caption_token_dropout_rate(
        int(step),
        int(getattr(config, "caption_token_dropout_max_steps", 0) or 0),
        float(getattr(config, "caption_token_dropout_p_start", 0.0)),
        float(getattr(config, "caption_token_dropout_p_end", 0.0)),
    )


def apply_caption_token_dropout(
    inputs_embeds: Tensor,
    labels: Tensor,
    *,
    p: float,
    ignore_index: int,
    generator: "torch.Generator | None" = None,
) -> Tensor:
    """Blank (zero) a Bernoulli(p) fraction of the INPUT caption-content
    embeddings — the supervised positions where ``labels != ignore_index`` —
    leaving ``labels`` untouched, so every position stays supervised while the
    model is blinded to a fraction of its own preceding caption words (exp10).

    INPUT side only and out-of-place: kept positions retain their autograd
    graph, dropped positions become zero constants (zero gradient) — the repo's
    "blank" idiom, identical to the grounding ``corruption="blank"`` ablation,
    so there are no new parameters and no tokenizer dependency. Image / audio /
    query / BOS / prompt tokens carry ``ignore_index`` labels, so they are never
    eligible to drop. p <= 0 -> returns ``inputs_embeds`` unchanged."""
    if p <= 0.0:
        return inputs_embeds
    supervised = labels != ignore_index
    rand = torch.rand(labels.shape, device=inputs_embeds.device, generator=generator)
    drop = supervised & (rand < p)
    return inputs_embeds.masked_fill(drop.unsqueeze(-1), 0.0)


def create_dynamic_causal_vlm_class(
    base_language_model_name_or_path: str,  # e.g., "google/gemma-3-4b-it"
    pretrain_class: Any,
    config_class: Any,
    ParentCausalLLMClass: Any,
):
    @override
    def __init__(self: Any, config):  # pyright: ignore
        super(self.__class__, self).__init__(config)
        self.model = pretrain_class(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Visual-aux head (spec 2026-06-06): None unless the config carries an
        # objective — fresh HF-backbone loads leave it randomly initialized
        # ("newly initialized" warning is expected; the head is always fresh).
        self.visual_aux_head = self._build_visual_aux_head(config)
        # Visual-distill head (spec 2026-06-21): None unless the config carries
        # visual_distill — fresh builds leave it randomly initialized (it is the
        # module the distill loss trains). The frozen teacher is attached
        # separately by vlm.attach_distill_teacher (off the module tree).
        self.visual_distill_head = self._build_visual_distill_head(config)
        # Learnable CLIP-distillation queries (BREEN port, spec 2026-06-24): a
        # trainable Parameter spliced in at "<query>" placeholders (the distill
        # site). None unless config.learnable_query — baseline models carry no
        # extra param, and old checkpoints (no learnable_query_* keys) load
        # unchanged. A bare Parameter on the top module is NOT touched by
        # post_init's _init_weights (which only re-inits known nn.Module types),
        # so this randn init survives; reloads overwrite it from the checkpoint.
        self.learnable_query = self._build_learnable_query(config)
        # CapPa [MASK] parallel decoding (nepacap F3): a learned mask-token embedding
        # spliced over the caption INPUT positions for the parallel fraction. None
        # unless config.cappa_parallel_fraction > 0 — baseline carries no extra param,
        # old checkpoints (no cappa_mask_token key) load unchanged. A bare Parameter is
        # not touched by post_init's _init_weights, so init_cappa_mask_token (mean
        # embedding) materializes it on the fresh-build path; reloads overwrite it.
        self.cappa_mask_token = self._build_cappa_mask_token(config)
        self._build_generation_modules(config)
        # S1 caption-token dropout (exp10): rank-identical optimizer-step mirror
        # for the input-word-dropout ramp, re-synced every step by
        # VLMTrainer._sync_caption_dropout_step. Registered UNCONDITIONALLY: it is
        # a NON-PERSISTENT transient mirror of state.global_step (never trained
        # state), so it stays out of the state_dict / checkpoints and the
        # disabled-arm baseline is bit-identical regardless. The forward gates on
        # caption_token_dropout_prob(), which returns 0.0 when disabled, so the
        # buffer is inert unless an arm opts in. Gating registration on the
        # enabled flag would be unsound: vlm.vlm() flattens that flag onto
        # model.config AFTER load_model() has already run __init__, so on a fresh
        # build the gate would never fire and the mirrored step would be stuck at 0
        # (the ramp pinned at p_start) while a resume — which reads the flag from
        # checkpoint config.json at construction — would register it and diverge.
        self.register_buffer(
            "_caption_dropout_step", torch.zeros((), dtype=torch.long), persistent=False
        )
        self.post_init()
        log.info(f"DynamicCausalVLM class {self.__class__.__name__} initialized.")

    def _build_visual_distill_head(self: Any, config: Any) -> nn.Module | None:
        """Projection head for visual-encoder distillation (spec 2026-06-21).
        None when disabled — baseline models carry no extra module (audio /
        visual_aux pattern), and old checkpoints (no visual_distill_* keys) load
        unchanged. The frozen teacher is NOT built here."""
        if not bool(getattr(config, "visual_distill", False)):
            return None
        from .visual_distill import (
            DISTILL_METHODS,
            VisualDistillHead,
            resolve_distill_layers,
        )

        method = str(getattr(config, "visual_distill_method", "repa"))
        if method not in DISTILL_METHODS:
            raise ValueError(f"visual_distill_method {method!r} not in {DISTILL_METHODS}")
        teacher_dim = int(getattr(config, "visual_distill_teacher_dim", 0) or 0)
        if teacher_dim <= 0:
            raise ValueError(
                "visual_distill_teacher_dim is unset/zero on the config — it must "
                "be resolved (vlm.load_model) before the head is built"
            )
        num_layers = int(config.num_hidden_layers)
        layers = resolve_distill_layers(
            method, getattr(config, "visual_distill_layers", None), num_layers
        )
        teacher_kind = str(getattr(config, "visual_distill_teacher_kind", "clip"))
        loss_type = str(getattr(config, "visual_distill_loss", "") or "")
        if not loss_type:
            loss_type = "smoothl1" if teacher_kind == "vae" else "cosine"
        return VisualDistillHead(
            method=method,
            llm_dim=int(config.hidden_size),
            teacher_dim=teacher_dim,
            layers=layers,
            head_hidden=int(getattr(config, "visual_distill_head_hidden", 0) or 0),
            loss_type=loss_type,
            num_query=int(getattr(config, "learnable_query_num_query", 64)),
            debias_target=bool(getattr(config, "visual_distill_debias_target", False)),
            debias_momentum=float(getattr(config, "visual_distill_debias_momentum", 0.9)),
            debias_std=bool(getattr(config, "visual_distill_debias_std", False)),
            rkd_dist_weight=float(getattr(config, "visual_distill_rkd_dist_weight", 0.0)),
            rkd_angle_weight=float(getattr(config, "visual_distill_rkd_angle_weight", 0.0)),
            rkd_angle_triplets=int(getattr(config, "visual_distill_rkd_angle_triplets", 512)),
            vicreg_var_weight=float(getattr(config, "visual_distill_vicreg_var_weight", 0.0)),
            vicreg_cov_weight=float(getattr(config, "visual_distill_vicreg_cov_weight", 0.0)),
            vicreg_gamma=float(getattr(config, "visual_distill_vicreg_gamma", 1.0)),
            ac_warmup_steps=int(getattr(config, "visual_distill_ac_warmup_steps", 0)),
            mgd_weight=float(getattr(config, "visual_distill_mgd_weight", 0.0)),
            mgd_beta=float(getattr(config, "visual_distill_mgd_beta", 0.5)),
            sigreg_weight=float(getattr(config, "visual_distill_sigreg_weight", 0.0)),
            sigreg_dirs=int(getattr(config, "visual_distill_sigreg_dirs", 256)),
            sigreg_knots=int(getattr(config, "visual_distill_sigreg_knots", 17)),
            sigreg_warmup_steps=int(getattr(config, "visual_distill_sigreg_warmup_steps", 0)),
        )

    def _build_learnable_query(self: Any, config: Any) -> "nn.Parameter | None":
        """Learnable query Parameter for BREEN distillation (spec 2026-06-24;
        single-pool ST-3). randn(num_query, hidden); None when disabled. It is the
        distillation SITE: spliced in at "<query>" placeholders, routed to the
        visual FFN expert, label-masked (no CE), and aligned to the single
        adaptive-pooled CLIP grid by the simplified breen distill method."""
        if not bool(getattr(config, "learnable_query", False)):
            return None
        n = int(getattr(config, "learnable_query_num_query", 64))
        # randn at the LM's init scale, NOT unit randn. BREEN's raw
        # randn(0,1) queries have magnitude ~sqrt(hidden) (≈32 at 1024) — ~30x
        # the token-embedding scale a PRETRAINED backbone expects; fed into the
        # residual stream they overflow bf16 to NaN over the decoder stack
        # (BREEN trains a less-stable-input-tolerant from-scratch setup). Scaling
        # by initializer_range keeps the queries random + in-distribution.
        std = float(getattr(config, "initializer_range", 0.02) or 0.02)
        return nn.Parameter(torch.randn(n, int(config.hidden_size)) * std)

    def _build_visual_aux_head(self: Any, config: Any) -> nn.Module | None:
        """Visual-aux prediction head (spec 2026-06-06): a small MLP on trunk
        hidden states at image positions, predicting the NEXT patch's pixels
        (aim_pixel; out = vision_config.hidden_size = patch_dim) or connector
        embedding (nepa; out = hidden_size). None when the objective is off —
        baseline models carry no extra module (audio-connector pattern), and
        old checkpoints (no visual_aux_* keys in config.json) load unchanged."""
        objective = str(getattr(config, "visual_aux_objective", "none") or "none")
        if objective == "none":
            return None
        if objective == "aim_pixel":
            # Encoder-free single source of truth: (model patch px)^2 * 3,
            # set by load_model. train.py rejects encoder-present configs.
            out_dim = int(config.vision_config.hidden_size)
        elif objective == "nepa":
            out_dim = int(config.hidden_size)
        elif objective in ("next_nce", "nextlat"):
            out_dim = int(getattr(config, "visual_aux_observation_dim", config.hidden_size))
        else:
            raise ValueError(
                f"unknown visual_aux_objective {objective!r} (none|aim_pixel|nepa|next_nce|nextlat)"
            )
        depth = int(getattr(config, "visual_aux_head_depth", 2) or 2)
        hidden = int(getattr(config, "visual_aux_head_hidden", 0) or config.hidden_size)
        if objective == "nextlat":
            return NextLatTransition(int(config.hidden_size), out_dim, hidden)
        layers: list[nn.Module] = []
        in_dim = int(config.hidden_size)
        for _ in range(depth - 1):
            layers.extend([nn.Linear(in_dim, hidden), nn.GELU()])
            in_dim = hidden
        layers.append(nn.Linear(in_dim, out_dim))
        return nn.Sequential(*layers)

    def _apply_caption_token_dropout(
        self: Any, inputs_embeds: Tensor | None, labels: Tensor | None
    ) -> Tensor | None:
        """Stage-1 caption-token (input word) dropout (exp10). Applies only on
        the training-loss path (``self.training`` and ``labels`` present), after
        the multimodal splice, so it sees the FINAL teacher-forcing inputs +
        labels. Blanks a Bernoulli(p) fraction of the supervised caption INPUT
        embeddings (labels != ignore_index) at the rate ramped from the
        rank-identical mirrored optimizer step; labels are untouched. Disabled /
        non-training / p<=0 -> returns ``inputs_embeds`` unchanged (bit-identical
        baseline). The enabled gate is checked BEFORE reading the step buffer so
        disabled arms short-circuit on a cheap CPU config read and never incur the
        ``int(self._caption_dropout_step)`` GPU->CPU device sync."""
        if not (self.training and inputs_embeds is not None and labels is not None):
            return inputs_embeds
        if not bool(getattr(self.config, "caption_token_dropout_enabled", False)):
            return inputs_embeds
        step = int(self._caption_dropout_step)
        p = caption_token_dropout_prob(self.config, step)
        return apply_caption_token_dropout(
            inputs_embeds,
            labels,
            p=p,
            ignore_index=int(getattr(self.config, "ignore_index", -100)),
        )

    def _build_cappa_mask_token(self: Any, config: Any) -> "nn.Parameter | None":
        """CapPa [MASK] token embedding (nepacap F3). None unless
        cappa_parallel_fraction > 0 (baseline carries no extra param; old checkpoints
        load unchanged). Built as a zero Parameter here; init_cappa_mask_token sets it
        to the mean input embedding on the fresh-build path (reloads overwrite it)."""
        if float(getattr(config, "cappa_parallel_fraction", 0.0) or 0.0) <= 0.0:
            return None
        return nn.Parameter(torch.zeros(int(config.hidden_size)))

    def _apply_cappa_parallel(
        self: Any,
        inputs_embeds: Tensor | None,
        labels: Tensor | None,
        attention_mask: Tensor | None,
    ) -> "tuple[Tensor | None, Tensor | None]":
        """CapPa parallel decoding (nepacap F3, arXiv:2306.07915). TRAIN-ONLY. For a
        per-example random `cappa_parallel_fraction` of samples each step: (a) replace
        the supervised caption INPUT embeddings (labels != ignore_index) with the
        learned [MASK] token, and (b) install a 4D mask making the caption region
        NON-causal (each caption token attends image+prompt context + itself, NOT other
        caption tokens) so ALL caption tokens are predicted in parallel from the image.
        The remaining (1-fraction) samples keep normal AR causal. Returns possibly
        modified (inputs_embeds, attention_mask). Bit-identical no-op when disabled /
        not training / no 2D padding mask to compose with. On a training step whose
        random draw selects NO example the [MASK] token still enters the graph
        (torch.where keeps it, contributing zero gradient) and the 4D mask reduces to
        the plain causal+padding mask, so the token participates every step — the
        DeepSpeed ZeRO uneven-participation guard the visual-expert routing also keeps.

        Reproducible under gradient-checkpoint recompute WITHOUT stashing: the choice
        is applied to inputs_embeds/attention_mask HERE (in the outer forward, before
        the checkpointed backbone), so recompute reuses the same tensors — the RNG is
        never re-drawn inside the checkpointed region."""
        if not (self.training and inputs_embeds is not None and labels is not None):
            return inputs_embeds, attention_mask
        frac = float(getattr(self.config, "cappa_parallel_fraction", 0.0) or 0.0)
        if frac <= 0.0 or getattr(self, "cappa_mask_token", None) is None:
            return inputs_embeds, attention_mask
        # Only compose with the standard 2D padding-mask path (baseline is causal/FA2);
        # a pre-installed 4D mask (other cross-modal arms) is out of scope for CapPa.
        if attention_mask is None or attention_mask.dim() != 2:
            return inputs_embeds, attention_mask
        ignore_index = int(getattr(self.config, "ignore_index", -100))
        bsz = inputs_embeds.shape[0]
        parallel_ex = torch.rand(bsz, device=inputs_embeds.device) < frac  # (B,)
        supervised = labels.ne(ignore_index)  # (B, L)
        replace = supervised & parallel_ex.unsqueeze(1)  # (B, L)
        mask_emb = self.cappa_mask_token.to(inputs_embeds.dtype)
        inputs_embeds = torch.where(replace.unsqueeze(-1), mask_emb, inputs_embeds)
        mask4d = _xmodal_mask.build_cappa_parallel_mask(
            attention_mask, labels, parallel_ex, ignore_index=ignore_index
        )
        return inputs_embeds, mask4d

    @override
    def forward(
        self: Any,
        input_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: LongTensor | None = None,
        past_key_values: list[FloatTensor] | None = None,
        labels: LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        images: FloatTensor | None = None,
        image_sizes: list[list[int]] | None = None,
        image_position_ids: list[Tensor] | None = None,
        audios: list[Tensor] | None = None,
        target_patches: Tensor | None = None,
        return_dict: bool | None = None,
    ) -> CausalLMOutputWithPast:
        # Text->image generation path (spec 2026-06-20): a generation batch
        # carries clean target image patches. Route to the flow-matching
        # forward (no text CE, no autoregressive image->text splice).
        if target_patches is not None:
            return self.forward_generation(
                input_ids, attention_mask, target_patches, image_position_ids
            )
        # Early modality encoding - encode all image/audio inputs at the beginning
        image_features = None
        audio_features = None
        if images is not None:
            if self.model.vision_model is None:
                # Encoder-free path: images are per-image raw patch tensors.
                image_features = self.encode_raw_patches(images, image_position_ids)
            else:
                image_features, _ = self.encode_images(images)
        if audios is not None:
            audio_features = self.encode_raw_audio(audios)
        # Visual-aux gating (spec 2026-06-06): block ids are built only when
        # the head exists, λ > 0, and we are on the training-loss path.
        visual_aux_on = (
            self.training
            and labels is not None
            and getattr(self, "visual_aux_head", None) is not None
            and float(getattr(self.config, "visual_aux_weight", 0.0) or 0.0) > 0.0
        )
        xmodal_mode = str(getattr(self.config, "cross_modal_mask_mode", "none") or "none")
        # Image-grounding margin loss (spec 2026-06-18): needs image_block_ids to
        # locate the image span (zero it for the blank null) and to restrict the
        # margin to answer tokens of image-bearing samples. Training-loss only.
        grounding_on = (
            self.training
            and labels is not None
            and float(getattr(self.config, "grounding_weight", 0.0) or 0.0) > 0.0
        )
        # Visual-distill loss (spec 2026-06-21): needs image_block_ids to locate
        # each image's patch positions (to gather the LLM hidden states there and
        # match them to the teacher's per-patch features). Training-loss only.
        distill_on = (
            self.training
            and labels is not None
            and getattr(self, "visual_distill_head", None) is not None
            and float(getattr(self.config, "visual_distill_weight", 0.0) or 0.0) > 0.0
        )
        # Visual FFN experts (spec 2026-06-14) need the per-token image mask, so
        # request image_block_ids whenever they are enabled (same source the
        # visual-aux / img2q_window paths use). Learnable queries (BREEN port)
        # need the parallel query_block_ids built in the same splice pass.
        # nepacap F1: the LoRA sibling routes on the SAME per-token image mask, so it
        # needs image_block_ids + the visual-mask stash exactly like the MoT untie.
        has_ve = bool(getattr(self.config, "visual_expert", False)) or bool(
            getattr(self.config, "visual_expert_lora", False)
        )
        # Audio port of nepacap F1: the routed audio LoRA needs the per-token AUDIO
        # mask, so request audio_block_ids (built in the same splice pass) whenever it
        # is on and stash the mask exactly like the vision LoRA (below).
        has_ae = bool(getattr(self.config, "audio_expert_lora", False))
        has_lq = getattr(self, "learnable_query", None) is not None
        image_block_ids = None
        query_block_ids = None
        audio_block_ids = None
        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
                image_block_ids,
                query_block_ids,
                audio_block_ids,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                image_features,
                audio_features,
                with_image_block_ids=visual_aux_on
                or xmodal_mode in ("img2q_window", "bidir_image")
                or has_ve
                or has_ae
                or has_lq
                or grounding_on
                or distill_on,
            )
        # Cross-modal mask arms (plan 2026-06-10): swap the 2D padding mask
        # for the arm's 4D mask on the loss path; generation prefill installs
        # its mask via the one-shot _xmodal_gen_mask stash set in generate().
        if (
            xmodal_mode != "none"
            and labels is not None
            and attention_mask is not None
            and attention_mask.dim() == 2
        ):
            attention_mask = self.install_xmodal_masks(
                attention_mask, image_block_ids, labels, query_block_ids
            )
        gen_mask = getattr(self, "_xmodal_gen_mask", None)
        if (
            gen_mask is not None
            and inputs_embeds is not None
            and inputs_embeds.shape[1] == gen_mask.shape[-2]
        ):
            attention_mask = gen_mask
            self._xmodal_gen_mask = None
        # Routed-modality expert / LoRA routing (spec 2026-06-14; audio port
        # 2026-07-15): stash the per-token routing mask on each routed sublayer
        # before the backbone runs. Training always provides a mask (all-zero for
        # modality-absent batches) so the routed capacity gets a gradient every step
        # (DeepSpeed ZeRO uneven-participation guard); eval / cached-decode with no
        # modality token leaves it None -> shared (text) path only. The vision arms
        # route on image_block_ids (+ learnable-query positions); the audio LoRA
        # routes on audio_block_ids. With only one of has_ve / has_ae on (the audio
        # model has vision disabled), this reduces to that modality alone — the
        # vision path stays bit-identical to before the audio port.
        if has_ve or has_ae:
            ve_gen = getattr(self, "_ve_gen_mask", None)
            if (
                ve_gen is not None
                and inputs_embeds is not None
                and inputs_embeds.shape[1] == ve_gen.shape[1]
            ):
                # Generation prefill: consume the one-shot mask stashed by
                # generate() (block_ids are unavailable here because inputs_embeds is
                # already spliced). Decode steps don't match the prefill length ->
                # fall through to text-only (mask=None).
                vmask = ve_gen.to(inputs_embeds.dtype)
                self._ve_gen_mask = None
            elif image_block_ids is not None or audio_block_ids is not None:
                # Route the active modality's positions: image patches (+ learnable-
                # query positions; query_block_ids is None unless learnable_query is
                # on) for the vision arms, and/or audio soft tokens for the audio LoRA.
                ref = image_block_ids if image_block_ids is not None else audio_block_ids
                routed = torch.zeros_like(ref, dtype=torch.bool)
                if has_ve and image_block_ids is not None:
                    routed = routed | (image_block_ids >= 0)
                    if query_block_ids is not None:
                        routed = routed | (query_block_ids >= 0)
                if has_ae and audio_block_ids is not None:
                    routed = routed | (audio_block_ids >= 0)
                vmask = routed.unsqueeze(-1).to(
                    inputs_embeds.dtype if inputs_embeds is not None else self.dtype
                )
            elif self.training and inputs_embeds is not None:
                vmask = inputs_embeds.new_zeros((inputs_embeds.shape[0], inputs_embeds.shape[1], 1))
            elif self.training and input_ids is not None:
                vmask = torch.zeros(
                    (input_ids.shape[0], input_ids.shape[1], 1),
                    dtype=self.dtype,
                    device=input_ids.device,
                )
            else:
                vmask = None
            self._set_visual_mask(vmask)
        # S1 caption-token (input word) dropout (exp10): blank a ramped fraction
        # of the model's own supervised caption INPUT embeddings (labels intact)
        # so it must read the image. Applied at the single chokepoint AFTER the
        # splice / mask / expert-routing setup and BEFORE both loss-path
        # dispatches (chunked-CE and the parent forward), and a no-op outside
        # training / when disabled (bit-identical baseline).
        inputs_embeds = self._apply_caption_token_dropout(inputs_embeds, labels)
        # CapPa [MASK] parallel decoding (nepacap F3): for the parallel fraction,
        # replace caption input embeds with [MASK] and swap in the 4D non-causal
        # caption mask. Applied at the same chokepoint as caption-token dropout —
        # AFTER splice/mask/expert-routing setup, BEFORE both loss dispatches — so
        # inputs_embeds + attention_mask carry the change into chunked_ce_forward and
        # the parent forward alike. No-op / bit-identical when disabled.
        inputs_embeds, attention_mask = self._apply_cappa_parallel(
            inputs_embeds, labels, attention_mask
        )
        loss_chunk_size = getattr(self.config, "loss_chunk_size", 0) or 0
        if (
            loss_chunk_size > 0
            and labels is not None
            and self.training
            and not output_attentions
            and not output_hidden_states
        ):
            va_objective = str(getattr(self.config, "visual_aux_objective", "none") or "none")
            return self.chunked_ce_forward(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                use_cache=use_cache,
                chunk_size=loss_chunk_size,
                images=images
                if (
                    visual_aux_on
                    and (
                        va_objective == "aim_pixel"
                        or str(getattr(self.config, "visual_aux_observation", "native")) == "clip"
                    )
                )
                else None,
                image_features=image_features
                if (
                    visual_aux_on
                    and (
                        va_objective == "nepa"
                        or str(getattr(self.config, "visual_aux_observation", "native")) == "native"
                    )
                )
                else None,
                visual_aux_positions=image_position_ids if visual_aux_on else None,
                image_block_ids=image_block_ids,
                distill_images=images if distill_on else None,
                distill_positions=image_position_ids if distill_on else None,
                query_block_ids=query_block_ids if distill_on else None,
            )
        return super(self.__class__, self).forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            # Honor the configurable ignore_index in the HF loss too: the parent
            # forward threads this kwarg into ForCausalLMLoss (TransformersKwargs)
            # so both loss paths drop the same ignored/media positions the splice
            # fills. At the -100 default this is a no-op; the backbone's permissive
            # **kwargs absorbs the extra arg.
            ignore_index=int(getattr(self.config, "ignore_index", -100)),
        )

    def chunked_ce_forward(
        self: Any,
        input_ids: Tensor | None,
        inputs_embeds: Tensor | None,
        attention_mask: Tensor | None,
        position_ids: LongTensor | None,
        past_key_values: list[FloatTensor] | None,
        labels: LongTensor,
        use_cache: bool | None,
        chunk_size: int,
        # consumed by the visual-aux loss (wired in the loss body below)
        images: list[Tensor] | None = None,
        image_features: list[Tensor] | None = None,
        visual_aux_positions: list[Tensor] | None = None,
        image_block_ids: LongTensor | None = None,
        # consumed by the visual-distill loss (raw patches + grid coords to
        # reconstruct the teacher's view and locate per-image patch positions)
        distill_images: list[Tensor] | None = None,
        distill_positions: list[Tensor] | None = None,
        # consumed by the breen distill loss (locates the learnable-query rows)
        query_block_ids: LongTensor | None = None,
    ) -> CausalLMOutputWithPast:
        """Training-only loss path that never materializes the full
        (batch*seq, vocab) fp32 logits: ignore_index positions are dropped
        BEFORE the lm_head matmul (the image splice and user turns are
        ignore_index — often most of the row), and the survivors go through
        lm_head + fp32 CE in `chunk_size`-token chunks.

        Numerically replicates transformers 5.x ForCausalLMLoss with
        num_items_in_batch=None (loss/loss_utils.py): identical shift (the
        hidden state at i predicts labels[i+1]; the last position's target is
        padded to ignore_index), identical matmul-in-model-dtype -> fp32
        upcast order, and sum/count over valid targets — which equals
        cross_entropy's reduction="mean" with ignore_index. Pinned by
        tests in devtools/test_chunked_ce.py.

        Returns logits=None; the HF Trainer never reads logits while
        training, and the eval/generation paths keep the full-logits
        super().forward (this method is gated on self.training).
        """
        # Aux-exit deep supervision (early-fusion ablation; spec:
        # docs/superpowers/specs/2026-06-05-aux-exit-loss-design.md). Layer-k
        # outputs are captured with scoped forward hooks rather than
        # output_hidden_states: the 5.x capture machinery resolves
        # _CAN_RECORD_REGISTRY by str(self.__class__), which is not guaranteed
        # for this dynamically generated backbone class, and a scoped hook
        # also only keeps the layers we need.
        aux_layers = sorted({int(k) for k in (getattr(self.config, "aux_exit_layers", None) or [])})
        aux_weight = float(getattr(self.config, "aux_exit_weight", 0.0) or 0.0)
        aux_active = bool(aux_layers) and aux_weight > 0.0
        # Visual-aux loss (spec 2026-06-06): forward only passes
        # image_block_ids when the head exists, λ > 0 and we're training,
        # so its presence is the single activation signal here.
        va_objective = str(getattr(self.config, "visual_aux_objective", "none") or "none")
        va_weight = float(getattr(self.config, "visual_aux_weight", 0.0) or 0.0)
        va_layer = getattr(self.config, "visual_aux_layer", None)
        # Config-gated rather than image-gated: image-free microbatches still
        # anchor the train-only head and emit the same metric key set on every rank.
        va_active = (
            getattr(self, "visual_aux_head", None) is not None
            and va_objective != "none"
            and va_weight > 0.0
        )
        # Visual-distill loss (spec 2026-06-21): align LLM hidden at image
        # positions to a frozen vision encoder. Active when the head exists, λ>0,
        # and the raw patches were threaded in. Its layers need capture hooks too
        # (eve uses the final post-norm hidden, so its layer list is empty).
        distill_weight = float(getattr(self.config, "visual_distill_weight", 0.0) or 0.0)
        distill_head = getattr(self, "visual_distill_head", None)
        # Gate on config ONLY (head + weight), NOT on whether this microbatch
        # carries images: compute_distill_loss anchors when there are no images,
        # so the "distill" component is stashed on EVERY step regardless. This is
        # what keeps the trainer's cross-rank sorted(components) all-reduce
        # deadlock-free when one rank's microbatch is image-free (same reason the
        # grounding loss is gated on its weight, not on image presence).
        distill_active = distill_head is not None and distill_weight > 0.0
        distill_layers = list(distill_head.layers) if distill_active else []
        captured: dict[int, Tensor] = {}
        handles = []
        if aux_active:
            num_layers = len(self.model.layers)
            bad = [k for k in aux_layers if not 1 <= k <= num_layers - 1]
            if bad:
                raise ValueError(
                    f"aux_exit_layers {bad} out of range [1, {num_layers - 1}]: k is "
                    f"the 1-based decoder layer whose output feeds the exit, and "
                    f"k == {num_layers} would duplicate the main loss"
                )

        def _make_capture(k: int):
            def _capture(_mod: Any, _args: Any, out: Any) -> None:
                captured[k] = out[0] if isinstance(out, tuple) else out

            return _capture

        capture_layers = sorted(
            set(aux_layers if aux_active else [])
            | ({int(va_layer)} if (va_active and va_layer) else set())
            | set(distill_layers)
        )
        for k in capture_layers:
            handles.append(self.model.layers[k - 1].register_forward_hook(_make_capture(k)))
        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
            )
        finally:
            # Removed before backward ever runs, so gradient-checkpointing
            # recomputation (which re-executes layer __call__ during backward)
            # can never re-fire these hooks.
            for h in handles:
                h.remove()
        hidden_states = outputs.last_hidden_state
        # ForCausalLMLoss's shift: pad labels right with ignore_index, drop
        # the first -> target[i] = labels[i+1], last target ignored. Honor the
        # configurable ignore_index (the splice fills ignored/media labels with
        # self.config.ignore_index, so the loss MUST drop the same value or a
        # non-default ignore_index silently trains on padded/media positions).
        ignore_index = int(getattr(self.config, "ignore_index", -100))
        shift_targets = nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_targets = shift_targets.reshape(-1).to(flat_hidden.device)
        valid = flat_targets != ignore_index
        n_valid = int(valid.sum())
        components: dict[str, Tensor] = {}
        zero = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
        total = zero
        aux_sum = zero
        if n_valid == 0:
            # Degenerate batch with every target ignored (the reference path
            # would produce NaN): emit an exact-zero loss that still touches
            # lm_head so all trainable params keep grads under deepspeed.
            loss = self.lm_head(flat_hidden[:1]).float().sum() * 0.0
            if va_active:
                components["caption_ce_sum"] = zero
                components["caption_valid_tokens"] = zero
                components["caption_finite"] = zero + 1.0
            if aux_active:
                # Keep the log-time component stash rank-symmetric even on
                # all-ignored batches (VLMTrainer.log all-reduces it).
                components["ce_final"] = zero
                components["ce_aux"] = zero
        else:
            hidden_valid = flat_hidden[valid]
            targets_valid = flat_targets[valid]
            total = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
            for hidden_chunk, target_chunk in zip(
                hidden_valid.split(chunk_size), targets_valid.split(chunk_size), strict=True
            ):
                chunk_logits = self.lm_head(hidden_chunk).float()
                total = total + nn.functional.cross_entropy(
                    chunk_logits, target_chunk, reduction="sum"
                )
            loss = total / n_valid
            if va_active:
                components["caption_ce_sum"] = total.detach()
                components["caption_valid_tokens"] = torch.tensor(
                    float(n_valid), device=flat_hidden.device
                )
            if aux_active:
                detach = bool(getattr(self.config, "aux_exit_detach", False))
                final_norm = self.model.norm
                if detach and not hasattr(final_norm, "variance_epsilon"):
                    raise ValueError(
                        "aux_exit_detach=True needs an RMSNorm-style final norm "
                        f"with .variance_epsilon (got {type(final_norm).__name__})"
                    )
                head_weight = self.lm_head.weight.detach() if detach else self.lm_head.weight
                aux_sum = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                for k in aux_layers:
                    h_k = captured.get(k)
                    if h_k is None:
                        raise RuntimeError(f"aux exit layer {k}: forward hook captured nothing")
                    if torch.is_grad_enabled() and not h_k.requires_grad:
                        raise RuntimeError(
                            f"aux exit layer {k}: captured hidden states are not "
                            "graph-connected (reentrant gradient checkpointing?) — "
                            "the aux loss would silently train nothing"
                        )
                    h_k_valid = h_k.reshape(-1, h_k.shape[-1])[valid]
                    # Same recipe as LayerSkip's forward_early: shared final
                    # norm, then the shared lm_head (h_final is already normed
                    # inside the backbone; raw layer outputs are not).
                    if detach:
                        normed = _rms_norm(
                            h_k_valid, final_norm.weight.detach(), final_norm.variance_epsilon
                        )
                    else:
                        normed = final_norm(h_k_valid)
                    total_k = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                    for hidden_chunk, target_chunk in zip(
                        normed.split(chunk_size), targets_valid.split(chunk_size), strict=True
                    ):
                        chunk_logits = nn.functional.linear(hidden_chunk, head_weight).float()
                        total_k = total_k + nn.functional.cross_entropy(
                            chunk_logits, target_chunk, reduction="sum"
                        )
                    aux_sum = aux_sum + total_k / n_valid
                # ce_aux = unweighted sum of per-exit mean CEs (λ-independent);
                # VLMTrainer.log all-reduces and emits both components.
                components["ce_final"] = loss.detach()
                components["ce_aux"] = aux_sum.detach()
                loss = loss + aux_weight * aux_sum

        if va_active:
            # Replace the rank-local caption mean with a true DDP-global valid-
            # token mean. DDP later averages gradients, hence world/global_count.
            local_ce_sum = loss if n_valid == 0 else total
            loss, _ = distributed_counted_mean(local_ce_sum, n_valid)
            components["caption_finite"] = torch.isfinite(loss.detach()).float()
            if aux_active and n_valid > 0:
                loss = loss + aux_weight * aux_sum

        if va_active:
            # Visual-aux loss (spec 2026-06-06 §2): predict the NEXT patch of
            # each image block from the hidden state at the current patch.
            # aim_pixel: z-scored pixel MSE (mean over patch dims — sum would
            # silently re-weight CE:visual whenever patch geometry changes).
            # nepa: bidirectional L2-norm negative cosine vs the DETACHED
            # connector embedding (SimSiam stop-grad collapse guard).
            h_for_va = hidden_states
            if va_layer:
                h_k = captured.get(int(va_layer))
                if h_k is None:
                    raise RuntimeError(
                        f"visual_aux_layer {va_layer}: forward hook captured nothing"
                    )
                if torch.is_grad_enabled() and not h_k.requires_grad:
                    raise RuntimeError(
                        f"visual_aux_layer {va_layer}: captured hidden states are "
                        "not graph-connected — the visual aux loss would silently "
                        "train nothing"
                    )
                # Raw layer outputs are unnormed; decode through the shared
                # final norm exactly like the aux-exit branch above.
                h_for_va = self.model.norm(h_k)
            observation_kind = str(getattr(self.config, "visual_aux_observation", "native"))
            if va_objective in ("next_nce", "nextlat"):
                targets_src = prepare_visual_aux_observations(
                    self,
                    observation_kind,
                    image_features,
                    images,
                    visual_aux_positions,
                    flat_hidden.device,
                    hidden_states.dtype,
                )
            else:
                targets_src = images if va_objective == "aim_pixel" else image_features
            num_rows = [int(t.shape[0]) for t in (targets_src or [])]
            flat_pos = flat_hidden.new_zeros((0,), dtype=torch.long)
            segments: list[tuple[int, int]] = []
            if va_objective in ("next_nce", "nextlat"):
                blocks = (
                    build_visual_next_blocks(image_block_ids.to(flat_hidden.device), num_rows)
                    if image_block_ids is not None
                    else []
                )
                va_loss, va_comps = compute_visual_next_loss(
                    self.visual_aux_head,
                    va_objective,
                    h_for_va.reshape(-1, h_for_va.shape[-1]),
                    targets_src or [],
                    blocks,
                    float(getattr(self.config, "visual_aux_temperature", 0.07)),
                    bool(getattr(self.config, "visual_aux_nextlat_delta", False)),
                    bool(getattr(self.config, "visual_aux_nextlat_stop_current", False)),
                )
                loss = loss + va_weight * va_loss
                components["visual_loss_sum"] = va_comps["loss_sum"]
                components["visual_loss_weighted_sum"] = va_weight * va_comps["loss_sum"]
                components["visual_valid_pairs"] = va_comps["valid_pairs"]
                components["visual_finite"] = va_comps["finite"]
                prefix = "nce" if va_objective == "next_nce" else "nextlat"
                wanted = (
                    ("top1", "top5", "entropy", "margin")
                    if va_objective == "next_nce"
                    else (
                        "state_delta",
                        "prediction_error",
                        "pred_target_cosine",
                        "pred_delta",
                        "delta_ratio",
                        "true_relative_delta",
                        "pred_relative_delta",
                        "normalized_target_rms",
                        "negative_cosine",
                        "cosine_margin",
                    )
                )
                for key in wanted:
                    components[f"{prefix}_{key}_sum"] = va_comps[f"{key}_sum"]
                if va_objective == "nextlat":
                    components["nextlat_smoothl1_sum"] = va_comps["regression_loss_sum"]
                    components["nextlat_margin_pairs"] = va_comps["margin_pairs"]
                for key in ("target_norm", "target_std", "pred_norm", "pred_std"):
                    components[f"visual_{key}_sum"] = va_comps[f"{key}_sum"]
                # The new family is complete here; do not also run legacy NEPA/AIM.
                targets_src = None
            if va_objective not in ("next_nce", "nextlat"):
                if image_block_ids is None:
                    pass
                else:
                    flat_pos, segments = build_visual_aux_pairs(
                        image_block_ids.to(flat_hidden.device), num_rows
                    )
            if va_objective not in ("next_nce", "nextlat") and not segments:
                # No prediction pairs in this microbatch (text-only / 1-patch
                # images): exact-zero anchor keeps the head's params in the
                # graph every step (deepspeed pattern, same as the n_valid==0
                # lm_head anchor above).
                loss = loss + self.visual_aux_head(flat_hidden[:1]).float().sum() * 0.0
                components["visual_aux"] = zero
                if va_objective == "nepa":
                    components["visual_aux_cos"] = zero
                    components["visual_aux_tgt_std"] = zero
            elif va_objective not in ("next_nce", "nextlat"):
                flat_va_hidden = h_for_va.reshape(-1, h_for_va.shape[-1])
                preds_in = flat_va_hidden[flat_pos]
                targets = prepare_visual_aux_targets(va_objective, targets_src, segments).to(
                    preds_in.device
                )
                n_pairs = preds_in.shape[0]
                va_total = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                cos_total = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                for pred_chunk, target_chunk in zip(
                    preds_in.split(chunk_size), targets.split(chunk_size), strict=True
                ):
                    pred = self.visual_aux_head(pred_chunk).float()
                    if va_objective == "aim_pixel":
                        va_total = va_total + (pred - target_chunk).pow(2).mean(dim=-1).sum()
                    else:
                        pred = nn.functional.normalize(pred, dim=-1)
                        cos = (pred * target_chunk).sum(dim=-1)
                        cos_total = cos_total + cos.sum()
                        va_total = va_total - cos.sum()
                va_loss = va_total / n_pairs
                loss = loss + va_weight * va_loss
                # Unweighted (λ-independent) component + nepa collapse alarms:
                # cos → 1 with tgt_std → 0 is the collapse signature.
                components["visual_aux"] = va_loss.detach()
                if va_objective == "nepa":
                    components["visual_aux_cos"] = (cos_total / n_pairs).detach()
                    components["visual_aux_tgt_std"] = targets.std(dim=0).mean().detach()

        # Image-grounding margin loss (spec 2026-06-18): the gold answer must be
        # more likely WITH the real image than with a blanked image. Re-run the
        # backbone once with the image-position embeddings zeroed (no_grad null),
        # then a per-answer-token hinge relu(margin + logp_blank - logp_real)
        # pulls logp_real up — directly optimizing the R0 (intact - swap) signal
        # the FDI probe measures, pushing the model out of the language-prior
        # basin. Only the negative pass is detached, so no gradient teaches the
        # blank path to be worse; we only reward USING the image. Fires only when
        # the microbatch carries image tokens (text-only -> graph-symmetric zero).
        g_weight = float(getattr(self.config, "grounding_weight", 0.0) or 0.0)
        if g_weight > 0.0:
            # image_block_ids is None when the microbatch carried NO image at all
            # (prepare_inputs_labels early return, independent of
            # with_image_block_ids). The "grounding" component MUST be stashed on
            # every training step regardless: vlm_trainer.log all-reduces
            # sorted(components), and a key missing on one rank (e.g. an all-text
            # microbatch) while present on another deadlocks the collective.
            img_pos = (
                (image_block_ids.to(flat_hidden.device) >= 0)
                if image_block_ids is not None
                else None
            )
            g_valid = None
            if img_pos is not None and inputs_embeds is not None:
                B, T = img_pos.shape
                has_img_row = img_pos.any(dim=1)  # [B]
                row_of_pos = torch.arange(B * T, device=flat_hidden.device) // T
                g_valid = valid & has_img_row[row_of_pos]  # answer tokens of image rows
            if g_valid is None or n_valid == 0 or not bool(g_valid.any()):
                # No image-bearing answer token (no-image microbatch, all targets
                # ignored, or no image rows): anchor on lm_head so the path is
                # graph-symmetric across ranks (deepspeed uneven-participation)
                # and the component key is present every step.
                loss = loss + self.lm_head(flat_hidden[:1]).float().sum() * 0.0
                components["grounding"] = zero
            else:
                margin = float(getattr(self.config, "grounding_margin", 1.0) or 1.0)
                tgt_g = flat_targets[g_valid]
                # Blank null: zero the image-position embeddings, re-run the
                # backbone under no_grad, and read the gold-token logp without
                # the image. Fully detached (no_grad + lm_head under no_grad).
                blank_embeds = inputs_embeds.detach().clone()
                blank_embeds[img_pos] = 0.0
                with torch.no_grad():
                    blank_out = self.model(
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        inputs_embeds=blank_embeds,
                        use_cache=False,
                    )
                    flat_blank = blank_out.last_hidden_state.reshape(-1, hidden_states.shape[-1])[
                        g_valid
                    ]
                    lp_blank = torch.cat(
                        [
                            self.lm_head(hb)
                            .float()
                            .log_softmax(-1)
                            .gather(1, tc[:, None])
                            .squeeze(1)
                            for hb, tc in zip(
                                flat_blank.split(chunk_size), tgt_g.split(chunk_size), strict=True
                            )
                        ]
                    )
                # Real (graph-connected) gold-token logp at the same positions.
                hidden_g = flat_hidden[g_valid]
                n_g = int(g_valid.sum())
                g_total = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                for hr, tc, lpb in zip(
                    hidden_g.split(chunk_size),
                    tgt_g.split(chunk_size),
                    lp_blank.split(chunk_size),
                    strict=True,
                ):
                    lp_real = (
                        self.lm_head(hr).float().log_softmax(-1).gather(1, tc[:, None]).squeeze(1)
                    )
                    g_total = g_total + torch.clamp(margin + lpb - lp_real, min=0.0).sum()
                g_loss = g_total / n_g
                loss = loss + g_weight * g_loss
                components["grounding"] = g_loss.detach()

        # Visual-distill loss (spec 2026-06-21): align LLM hidden at image
        # positions to the frozen teacher's per-patch features. Returns a
        # rank-symmetric component set every step (anchor on no-image batches).
        if distill_active:
            if distill_head.method == "breen":
                d_loss, d_comps = self.compute_breen_distill_loss(
                    final_hidden=hidden_states,
                    query_block_ids=query_block_ids,
                    distill_images=distill_images,
                    distill_positions=distill_positions,
                    image_block_ids=image_block_ids,
                )
            else:
                d_loss, d_comps = self.compute_distill_loss(
                    captured=captured,
                    final_hidden=hidden_states,
                    image_block_ids=image_block_ids,
                    distill_images=distill_images,
                    distill_positions=distill_positions,
                )
            loss = loss + distill_weight * d_loss
            components.update(d_comps)

        if components:
            self._last_ce_components = components
        return CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values,
        )

    def compute_distill_loss(
        self: Any,
        captured: dict[int, Tensor],
        final_hidden: Tensor,
        image_block_ids: LongTensor | None,
        distill_images: list[Tensor] | None,
        distill_positions: list[Tensor] | None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Visual-encoder distillation (spec 2026-06-21).

        For each image block: reconstruct its RGB from the raw patches (lossless
        inverse of RawImageProcessor), run the frozen teacher to get a per-patch
        feature grid, bilinearly resize that grid to this image's native patch
        grid, and gather the LLM hidden states at the image's surviving patch
        positions. The head (REPA/EVE/VoRA/softdepth/relational/VAE) aligns the
        two. Truncation-safe: the surviving sequence positions are an image's
        FIRST m patches, so their (x, y) coords are positions[:m].

        Always returns the same component keys (zeros via an anchor that still
        touches the head params on no-image microbatches) so the trainer's
        cross-rank all-reduce of sorted(components) never deadlocks.
        """
        from .visual_distill import reconstruct_image_from_patches

        head = self.visual_distill_head
        device = final_hidden.device
        keys = ["distill", "distill_cos"]
        if head.method == "softdepth":
            keys += ["distill_sel_depth", "distill_sel_max"]
        # Mirror the EXACT weight-gated key set _compute_anticollapse emits on an
        # image-bearing microbatch (same dispatch condition as head.compute), so an
        # image-free anchor and an image-bearing forward produce identical keys —
        # the trainer reduces _last_ce_components cross-rank via
        # all_reduce(stack(sorted(comps))), which size-mismatches if ranks differ.
        if head._anticollapse_on() and head.method in ("eve", "repa", "softdepth", "vae"):
            keys += head.anticollapse_keys()

        def _anchor() -> tuple[Tensor, dict[str, Tensor]]:
            z = torch.zeros((), dtype=torch.float32, device=device)
            anchor = z
            for prm in head.parameters():
                anchor = anchor + prm.float().sum()
            return anchor * 0.0, {k: z for k in keys}

        teacher_box = getattr(self, "_distill_teacher", None)
        if image_block_ids is None or not teacher_box or distill_images is None:
            return _anchor()
        teacher = teacher_box[0]
        mdtype = final_hidden.dtype
        teacher.to(device=device, dtype=mdtype)

        vc = self.config.vision_config
        vc_get = vc.get if isinstance(vc, dict) else (lambda k_, d=None: getattr(vc, k_, d))
        patch_px = int(vc_get("patch_size")) * int(vc_get("pooling_kernel_size"))
        src_mean = vc_get("image_mean", None)
        src_std = vc_get("image_std", None)
        num_layers = int(self.config.num_hidden_layers)

        ibid = image_block_ids.to(device)
        bsz, seqlen = ibid.shape
        # (k, batch_idx, flat_positions, surviving_coords, full_grid_h, full_grid_w)
        # per real image block. grid_h/grid_w are the FULL native grid (from all
        # of image k's positions); the teacher grid is resized to THAT and then
        # gathered at the surviving patch coords, so a tail-truncated block keeps
        # correct spatial correspondence (teacher saw the full image).
        blocks: list[tuple[int, int, Tensor, Tensor, int, int]] = []
        for b in range(bsz):
            row = ibid[b]
            for k_t in torch.unique(row[row >= 0]).tolist():
                k = int(k_t)
                pos = (row == k).nonzero(as_tuple=True)[0]
                m = int(pos.numel())
                coords_full = distill_positions[k].to(device)
                grid_h = int(coords_full[:, 1].max().item()) + 1
                grid_w = int(coords_full[:, 0].max().item()) + 1
                if grid_h * grid_w < 2 or m < 1:  # dummy (1x1 black) / empty
                    continue
                blocks.append((k, b, b * seqlen + pos, coords_full[:m], grid_h, grid_w))
        if not blocks:
            return _anchor()

        # One teacher pass over the unique images present this microbatch.
        uniq_k = sorted({blk[0] for blk in blocks})
        k_to_j = {k: j for j, k in enumerate(uniq_k)}
        imgs01 = torch.stack(
            [
                reconstruct_image_from_patches(
                    distill_images[k].to(device),
                    distill_positions[k].to(device),
                    patch_px,
                    teacher.out_size,
                    src_mean,
                    src_std,
                )
                for k in uniq_k
            ]
        ).to(mdtype)
        want_blocks = head.method == "vora"
        tout = teacher.encode(imgs01, want_blocks=want_blocks)

        def _resize_to(grid_thwc: Tensor, gh: int, gw: int, coords: Tensor) -> Tensor:
            # grid (Ht, Wt, C) -> (C, gh, gw) -> gather at (y, x) -> (m, C)
            g = nn.functional.interpolate(
                grid_thwc.permute(2, 0, 1).unsqueeze(0).float(),
                size=(gh, gw),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            return g[:, coords[:, 1], coords[:, 0]].t()

        samples: list[dict[str, Any]] = []
        for k, _b, flat_pos, coords, gh, gw in blocks:
            j = k_to_j[k]
            target = _resize_to(tout["grid"][j], gh, gw, coords).to(mdtype)
            native: dict[int, Tensor] = {}
            if head.method == "eve":
                native[0] = final_hidden.reshape(-1, final_hidden.shape[-1])[flat_pos]
            else:
                for lyr in head.layers:
                    hk = captured[lyr]
                    if torch.is_grad_enabled() and not hk.requires_grad:
                        raise RuntimeError(
                            f"visual_distill layer {lyr}: captured hidden states are "
                            "not graph-connected (reentrant gradient checkpointing?) — "
                            "the distill loss would silently train nothing"
                        )
                    native[lyr] = hk.reshape(-1, hk.shape[-1])[flat_pos]
            s: dict[str, Any] = {"native": native, "target": target}
            if head.method == "vora":
                blk_list = tout["blocks"]
                nb = len(blk_list)
                tb: dict[int, Tensor] = {}
                for lyr in head.layers:
                    ci = min(nb - 1, max(0, round(lyr / num_layers * nb) - 1))
                    tb[lyr] = _resize_to(blk_list[ci][j], gh, gw, coords).to(mdtype)
                s["target_blocks"] = tb
            samples.append(s)

        return head.compute(samples)

    def compute_breen_distill_loss(
        self: Any,
        final_hidden: Tensor,
        query_block_ids: LongTensor | None,
        distill_images: list[Tensor] | None,
        distill_positions: list[Tensor] | None,
        image_block_ids: LongTensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """BREEN query distillation (spec 2026-06-24; SINGLE-POOL, ST-3 audit §5).

        Gather the LLM final post-norm hidden at each image's learnable-query
        positions (in row order, tagged by query_block_ids), and align ALL
        num_query rows to ONE adaptive avg-pool of the frozen CLIP grid down to a
        √num_query × √num_query grid (no fine/coarse two-pool split; the head's
        norm_layer projects the CLIP target up to LLM-hidden and 1-cos is taken
        there, with anti-collapse A — EMA per-channel debias — applied to the
        target inside compute_breen when enabled). Each query block is paired with
        its image by nearest-preceding image block in
        the SAME row (via image_block_ids) — robust to multi-image rows where a
        query block's id need not equal the image's index into distill_images;
        a query block with no preceding image in its row is skipped. When
        image_block_ids is absent we fall back to the cursor-lockstep identity
        (query block id == image index), which holds for single-image rows.
        Always returns the same component keys via an anchor that still touches
        the head + query params on no-query microbatches, so the trainer's
        cross-rank all-reduce of sorted(components) never deadlocks.
        """
        from .visual_distill import reconstruct_image_from_patches

        head = self.visual_distill_head
        device = final_hidden.device

        def _anchor() -> tuple[Tensor, dict[str, Tensor]]:
            z = torch.zeros((), dtype=torch.float32, device=device)
            anchor = z
            for prm in head.parameters():
                anchor = anchor + prm.float().sum()
            if self.learnable_query is not None:
                anchor = anchor + self.learnable_query.float().sum()
            return anchor * 0.0, {"distill": z, "distill_cos": z}

        teacher_box = getattr(self, "_distill_teacher", None)
        if query_block_ids is None or not teacher_box or distill_images is None:
            return _anchor()
        teacher = teacher_box[0]
        mdtype = final_hidden.dtype
        # Run the (frozen, detached) teacher in fp32. CLIP-L/14-336 — the BREEN
        # teacher — is numerically unstable in bf16 (its ViT attention overflows
        # to inf/NaN), which would poison the distill target. The teacher is off
        # the module tree and its output is detached, so fp32 here is free of
        # any effect on the trained graph (only the target features change dtype).
        teacher.to(device=device, dtype=torch.float32)

        vc = self.config.vision_config
        vc_get = vc.get if isinstance(vc, dict) else (lambda k_, d=None: getattr(vc, k_, d))
        patch_px = int(vc_get("patch_size")) * int(vc_get("pooling_kernel_size"))
        src_mean = vc_get("image_mean", None)
        src_std = vc_get("image_std", None)

        nq = head.num_query
        qbid = query_block_ids.to(device)
        bsz, seqlen = qbid.shape
        ibid = image_block_ids.to(device) if image_block_ids is not None else None
        ar = torch.arange(seqlen, device=device)
        n_imgs = len(distill_positions) if distill_positions is not None else 0
        blocks: list[tuple[int, Tensor]] = []  # (image index, flat query positions)
        for b in range(bsz):
            row = qbid[b]
            for k_t in torch.unique(row[row >= 0]).tolist():
                k = int(k_t)
                pos = (row == k).nonzero(as_tuple=True)[0]
                # Skip a query block whose rows were tail-truncated (< nq present)
                # or whose paired image is the 1x1 dummy — can't align cleanly.
                if int(pos.numel()) != nq:
                    continue
                # Pair this query block with its image by nearest-preceding
                # image block in the SAME row b: among image positions p < the
                # query block's first position, take the largest p and use
                # image_block_ids[b, p] as the index into distill_images /
                # distill_positions (NOT the query block id k — those differ on
                # multi-image rows). No preceding image in the row -> skip.
                if ibid is not None:
                    first = int(pos[0].item())
                    cand = ((ibid[b] >= 0) & (ar < first)).nonzero(as_tuple=True)[0]
                    if int(cand.numel()) == 0:
                        continue
                    img_idx = int(ibid[b, int(cand.max().item())].item())
                else:
                    img_idx = k  # cursor-lockstep fallback (single-image rows)
                if img_idx < 0 or img_idx >= n_imgs:
                    continue
                coords_full = distill_positions[img_idx].to(device)
                grid_h = int(coords_full[:, 1].max().item()) + 1
                grid_w = int(coords_full[:, 0].max().item()) + 1
                if grid_h * grid_w < 2:
                    continue
                blocks.append((img_idx, b * seqlen + pos))
        if not blocks:
            return _anchor()

        uniq_k = sorted({k for k, _ in blocks})
        k_to_j = {k: j for j, k in enumerate(uniq_k)}
        imgs01 = torch.stack(
            [
                reconstruct_image_from_patches(
                    distill_images[k].to(device),
                    distill_positions[k].to(device),
                    patch_px,
                    teacher.out_size,
                    src_mean,
                    src_std,
                )
                for k in uniq_k
            ]
        ).to(mdtype)
        grids = teacher.encode(imgs01)["grid"]  # (J, side, side, C)
        # SINGLE-POOL (ST-3 audit §5): one adaptive avg-pool of the CLIP grid down
        # to a √num_query × √num_query grid = num_query target rows. num_query must
        # be a perfect square (the queries align to a square pooled grid). Unlike
        # the old (side//3)/(side//4) two-pool assertion, adaptive_avg_pool2d
        # handles ANY teacher grid side (e.g. CLIP-B/16-224 -> 14x14 -> 8x8), so
        # the arm-9 CLIP-base teacher no longer needs CLIP-L/14-336's 24x24 grid.
        side = int(grids.shape[1])
        side_q = int(round(head.num_query**0.5))
        if side_q * side_q != head.num_query:
            raise ValueError(
                f"breen single-pool distill expects a perfect-square num_query, "
                f"got learnable_query.num_query={head.num_query}; set it to k*k "
                "(e.g. 64 = 8x8) so the queries align to a square pooled CLIP grid."
            )
        if side_q > side:
            # Guard against UPSAMPLING: adaptive_avg_pool2d to a grid LARGER than the
            # teacher's silently replicates cells, so distinct query rows would get
            # identical (degenerate) targets. Single-pool only ever DOWN-pools (8x8
            # from 14x14, 10x10 from 24x24); a larger num_query is a misconfig.
            raise ValueError(
                f"breen single-pool distill would UPSAMPLE: num_query={head.num_query} "
                f"-> {side_q}x{side_q} target grid exceeds the {side}x{side} teacher "
                f"grid ({side * side} cells). Lower num_query to <= {side * side} (a "
                "perfect square) or use a higher-resolution teacher_out_size."
            )

        flat_hidden = final_hidden.reshape(-1, final_hidden.shape[-1])
        samples: list[dict[str, Any]] = []
        for k, flat_pos in blocks:
            g = grids[k_to_j[k]].permute(2, 0, 1).unsqueeze(0).float()  # (1, C, side, side)
            c = g.shape[1]
            pooled = nn.functional.adaptive_avg_pool2d(g, (side_q, side_q))  # (1, C, sq, sq)
            samples.append(
                {
                    "query_hidden": flat_hidden[flat_pos],
                    "target": pooled.reshape(c, -1).t().to(mdtype),  # (num_query, C)
                }
            )
        return head.compute_breen(samples)

    @override
    def generate(
        self: Any,
        inputs: Tensor | None = None,
        images: FloatTensor | None = None,
        image_sizes: list[list[int]] | None = None,
        image_position_ids: list[Tensor] | None = None,
        audios: list[Tensor] | None = None,
        **kwargs: Any,
    ) -> Any:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")
        # A direct `model.generate(inputs, images=...)` caller may omit
        # attention_mask. The multimodal splice restores it to None at the end,
        # so the xmodal generation-mask install below (gated on
        # `attention_mask is not None`) would be silently skipped and an
        # img2q_window / prefix_lm / bidir_image checkpoint would generate
        # WITHOUT its cross-modal mask. Materialize a default all-ones mask
        # (no padding) so the splice keeps a real 2D mask and the install runs.
        if attention_mask is None and inputs is not None:
            attention_mask = torch.ones_like(inputs, dtype=torch.long)

        if images is not None or audios is not None:
            image_features = None
            audio_features = None
            if images is not None:
                if self.model.vision_model is None:
                    image_features = self.encode_raw_patches(images, image_position_ids)
                else:
                    image_features, _ = self.encode_images(images)
            if audios is not None:
                audio_features = self.encode_raw_audio(audios)
            xmodal_mode = str(getattr(self.config, "cross_modal_mask_mode", "none") or "none")
            (
                _,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
                image_block_ids,
                query_block_ids,
                audio_block_ids,
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                image_features,
                audio_features,
                with_image_block_ids=xmodal_mode in ("img2q_window", "bidir_image")
                or bool(getattr(self.config, "visual_expert", False))
                or bool(getattr(self.config, "visual_expert_lora", False))
                or bool(getattr(self.config, "audio_expert_lora", False))
                or getattr(self, "learnable_query", None) is not None,
            )
            if xmodal_mode != "none" and attention_mask is not None:
                # Prefill-only custom mask; whole prompt = prefix (labels=None).
                # forward() swaps it in via the shape-matched one-shot stash;
                # decode steps are plain causal text rows in both arms. v1
                # installs the custom mask only on the IMAGE path (this branch):
                # the experiment is about image arms, lmms-eval vision tasks
                # always carry an image, and text-only prompts keep stock causal.
                self._xmodal_gen_mask = self.install_xmodal_masks(
                    attention_mask, image_block_ids, None, query_block_ids
                )
            # Routed expert / LoRA (spec 2026-06-14; audio port 2026-07-15): stash a
            # one-shot prefill routing mask so generation routes the modality tokens
            # through the routed capacity (forward consumes it by shape-match, like
            # _xmodal_gen_mask). Decode steps emit text tokens -> shared path, correct
            # by construction.
            route_img = bool(getattr(self.config, "visual_expert", False)) or bool(
                getattr(self.config, "visual_expert_lora", False)
            )
            route_aud = bool(getattr(self.config, "audio_expert_lora", False))
            if (route_img and image_block_ids is not None) or (
                route_aud and audio_block_ids is not None
            ):
                # Route the active modality's positions at prefill: image patches (+
                # learnable-query positions; query_block_ids is None unless
                # learnable_query is on) and/or audio soft tokens. NOTE: applying the
                # routed LoRA at generation is load-bearing — without this mask the
                # routed forward sees _visual_mask=None and runs the FROZEN BASE LM, so
                # captions look degenerate (the nepacap 2026-07-13 vision fix; the audio
                # LoRA is wired here from the start so it never hits that trap).
                ref = image_block_ids if image_block_ids is not None else audio_block_ids
                routed = torch.zeros_like(ref, dtype=torch.bool)
                if route_img and image_block_ids is not None:
                    routed = routed | (image_block_ids >= 0)
                    if query_block_ids is not None:
                        routed = routed | (query_block_ids >= 0)
                if route_aud and audio_block_ids is not None:
                    routed = routed | (audio_block_ids >= 0)
                self._ve_gen_mask = routed.unsqueeze(-1).to(inputs_embeds.dtype)
        else:
            inputs_embeds = self.get_input_embeddings()(inputs)

        try:
            return super(self.__class__, self).generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **kwargs,
            )
        finally:
            # img2q_window stashes a per-layer 4D mask on each in-window
            # attention module (install_xmodal_masks). It persists on the module
            # after generate() returns; a later generation whose prompt matches
            # the stale length could re-trigger sdpa_xmodal_forward's shape guard
            # and reuse it. Clear all per-layer + one-shot xmodal / visual-expert
            # state so nothing leaks across generations.
            for layer in self.model.layers:
                if getattr(layer.self_attn, "_xmodal_mask", None) is not None:
                    layer.self_attn._xmodal_mask = None
            self._xmodal_gen_mask = None
            self._ve_gen_mask = None

    @override
    def prepare_inputs_for_generation(
        self: Any,
        input_ids: Tensor,
        past_key_values: list[FloatTensor] | None = None,
        inputs_embeds: Tensor | None = None,
        **kwargs: Any,
    ):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        image_position_ids = kwargs.pop("image_position_ids", None)
        audios = kwargs.pop("audios", None)
        inputs = super(self.__class__, self).prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        # v5: the base prepare_inputs_for_generation only injects `cache_position`
        # for remote-code models, so it may be absent here. Pop with a default to
        # avoid KeyError; the VLM forward generates from inputs_embeds and does not
        # consume cache_position. Audit point #5.
        inputs.pop("cache_position", None)
        # v5: generate(..., stop_strings=..., tokenizer=...) leaks the tokenizer
        # into model_kwargs (generation/utils._sample has no explicit tokenizer
        # param, so it rides **model_kwargs into forward). Stock models absorb
        # it via forward(**kwargs); our explicit-signature forward must drop it.
        inputs.pop("tokenizer", None)
        inputs.pop("assistant_tokenizer", None)
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        if image_position_ids is not None:
            inputs["image_position_ids"] = image_position_ids
        if audios is not None:
            inputs["audios"] = audios
        return inputs

    def encode_raw_patches(
        self: Any,
        images: list[Tensor] | Tensor,
        image_position_ids: list[Tensor] | Tensor | None,
    ) -> list[Tensor]:
        """Encoder-free image path (gemma4_unified-style; vision_model is None).

        `images` are per-image raw patch tensors (N_i, patch_dim) produced by
        RawImageProcessor — N_i varies with aspect ratio — with matching
        (N_i, 2) integer XY coordinates in `image_position_ids` (the spatial
        information lives ONLY in these coordinates; the LM uses plain 1D RoPE).
        All images are packed into one connector call and split back, so the
        cost is a single matmul regardless of batch composition.

        Returns a list of per-image features (N_i, text_hidden) — the same
        per-image layout that prepare_inputs_labels_for_multimodal consumes.
        """
        if isinstance(images, Tensor):
            images = [images]
        if isinstance(image_position_ids, Tensor):
            image_position_ids = [image_position_ids]
        if image_position_ids is None or len(image_position_ids) != len(images):
            raise ValueError(
                "encode_raw_patches: the encoder-free path requires one image_position_ids "
                f"tensor per image, got {0 if image_position_ids is None else len(image_position_ids)} "
                f"for {len(images)} image(s). RawImageProcessor produces them together; make sure "
                "the dataset/collator forwards both lists."
            )
        split_sizes = [patches.shape[0] for patches in images]
        packed = torch.cat([patches.to(self.device) for patches in images], dim=0)
        positions = torch.cat([pos.to(self.device) for pos in image_position_ids], dim=0)
        features = self.model.connector(packed, positions)
        features_list = list(torch.split(features, split_sizes, dim=0))
        # Visual-prefix stack (spec 2026-06-14): grow features with K dedicated
        # bidirectional layers per image before they enter the shared LLM.
        prefix = getattr(self.model, "visual_prefix", None)
        if prefix is not None:
            features_list = prefix(features_list)
        return features_list

    def encode_raw_audio(
        self: Any,
        audios: list[Tensor] | Tensor,
    ) -> list[Tensor]:
        """Encoder-free audio path (gemma4_unified-style).

        `audios` are per-audio raw waveform-frame tensors (T_i, samples_per_token)
        from Gemma4UnifiedAudioFeatureExtractor — T_i varies with duration
        (1 frame = 40ms @ 16kHz for the default 640). No position ids: audio is
        a 1D sequence, frame order in the text sequence is all the position
        information there is (gemma4_unified gives audio no positional embedding
        either). Packed into one connector call and split back, symmetric with
        encode_raw_patches.

        Returns a list of per-audio features (T_i, text_hidden).
        """
        if self.model.audio_connector is None:
            raise ValueError(
                "encode_raw_audio: audios were provided but this model has no audio "
                "pathway. Enable it via the model yaml audio section (audio.enabled: true) "
                "so load_model builds the audio connector."
            )
        if isinstance(audios, Tensor):
            audios = [audios]
        # mel_patch declares per_audio: the conv time-reduction must see one
        # clip's frames at a time (a conv window must never straddle two clips),
        # and each clip's reduced token count is ceil(T/r), so packing +
        # splitting by pre-reduction sizes would not line up. Call the connector
        # once per clip. Every clip — including the zero-frame dummy — flows
        # through the connector, so its params stay in the autograd graph each
        # step (the dummy's output is later spliced zero-width -> exact-zero
        # gradient, the DeepSpeed/DDP unused-parameter guard).
        if getattr(self.model.audio_connector, "per_audio", False):
            return [self.model.audio_connector(frames.to(self.device)) for frames in audios]
        # raw_waveform: pure per-frame linear, so pack all clips into one matmul
        # and split back (one output row per input frame).
        split_sizes = [frames.shape[0] for frames in audios]
        packed = torch.cat([frames.to(self.device) for frames in audios], dim=0)
        features = self.model.audio_connector(packed)
        return list(torch.split(features, split_sizes, dim=0))

    def encode_images_raw(self: Any, images: Tensor) -> tuple[list[Tensor] | Tensor, Any]:
        """Encode images using vision model only, without connector."""
        outputs = self.model.vision_model(
            images,
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states[self.config.vision_config.output_layer].to(
            images.dtype
        )
        if self.config.vision_config.use_all_tokens:
            image_features = hidden_states
        elif self.config.vision_config.use_cls_token:
            if "siglip" in self.config.vision_config.hf_name:
                image_features = outputs.pooler_output.unsqueeze(1)
            else:
                image_features = hidden_states[:, 0:1]
        else:
            image_features = hidden_states[:, 1:]
        image_features = self.model.connector(image_features)
        return image_features, outputs

    def encode_images(
        self: Any,
        images: list[Tensor] | Tensor,
    ):
        if images is None:  # pyright: ignore[reportUnnecessaryComparison]
            image_features = None
            outputs = None
            print("Images are None in this batch, training on text only.")
        elif isinstance(images, list) or images.ndim == 5:
            if isinstance(images, list):
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]  # pyright: ignore
            concat_images = torch.cat([image for image in images], dim=0)  # pyright: ignore
            image_features, outputs = self.encode_images_raw(concat_images)
            split_sizes = [image.shape[0] for image in images]  # pyright: ignore
            image_features: tuple[Tensor, ...] = torch.split(image_features, split_sizes, dim=0)  # pyright: ignore
            image_features = [x.flatten(0, 1) for x in image_features]  # pyright: ignore
        else:
            image_features, outputs = self.encode_images_raw(images)

        return image_features, outputs

    def unpad_image(self: Any, tensor: Tensor, original_size: tuple[int, int]) -> Tensor:
        """
        Unpads a PyTorch tensor of a padded and resized image.

        Args:
        tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
        original_size (tuple): The original size of PIL image (width, height).

        Returns:
        torch.Tensor: The unpadded image tensor.
        """
        original_width, original_height = original_size
        current_height, current_width = tensor.shape[1:]

        original_aspect_ratio = original_width / original_height
        current_aspect_ratio = current_width / current_height

        if original_aspect_ratio > current_aspect_ratio:
            scale_factor = current_width / original_width
            new_height = int(original_height * scale_factor)
            padding = (current_height - new_height) // 2
            unpadded_tensor = tensor[:, padding : current_height - padding, :]
        else:
            scale_factor = current_height / original_height
            new_width = int(original_width * scale_factor)
            padding = (current_width - new_width) // 2
            unpadded_tensor = tensor[:, :, padding : current_width - padding]

        return unpadded_tensor

    def prepare_inputs_labels_for_multimodal(
        self: Any,
        input_ids: Tensor | None = None,
        position_ids: LongTensor | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: list[FloatTensor] | None = None,
        labels: LongTensor | None = None,
        image_features: Tensor | None = None,
        audio_features: list[Tensor] | None = None,
        with_image_block_ids: bool = False,
    ) -> tuple[
        Tensor | None,
        LongTensor | None,
        Tensor | None,
        list[FloatTensor] | None,
        Tensor | None,
        LongTensor | None,
        LongTensor | None,
        LongTensor | None,
        LongTensor | None,
    ]:
        # The `past_key_values is not None` guard is load-bearing: a bare-<image>
        # prefill is [[-200]] (shape[1]==1) with past_key_values None, so without
        # the guard this branch fires at prefill too and drops the image, making
        # generate() run blind. Only genuine cached decode steps (shape[1]==1 AND
        # past_key_values present) should skip the re-splice — do NOT simplify
        # back to `or input_ids.shape[1] == 1`. The 9th return value is
        # audio_block_ids (audio analog of image_block_ids; None here / when not
        # requested), routing the audio LoRA to the spliced audio soft tokens.
        if (image_features is None and audio_features is None) or (
            input_ids.shape[1] == 1 and past_key_values is not None
        ):  # pyright: ignore
            return (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                None,
                labels,
                None,
                None,
                None,
            )

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(
                0,
                input_ids.shape[1],  # pyright: ignore
                dtype=torch.long,
                device=input_ids.device,  # pyright: ignore
            )
        if labels is None:
            labels = torch.full_like(input_ids, self.config.ignore_index)  # pyright: ignore

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [
            cur_input_ids[cur_attention_mask]
            for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask, strict=False)
        ]  # pyright: ignore
        labels = [
            cur_labels[cur_attention_mask]
            for cur_labels, cur_attention_mask in zip(labels, attention_mask, strict=False)
        ]  # pyright: ignore

        # Modality registry: placeholder token id -> (feature list, cursor).
        # Cursors are shared across the batch loop: features are ordered exactly
        # as their placeholders appear across the batch, plus one dummy entry per
        # sample that lacks the modality (consumed zero-width below — the LLaVA
        # deepspeed trick: the connector already ran on the dummy during the
        # encode phase, so its parameters stay in the graph every step).
        modality_features: dict[int, tuple[Any, list[int]]] = {}
        if image_features is not None:
            modality_features[self.config.image_token_index] = (image_features, [0])
        if audio_features is not None:
            modality_features[getattr(self.config, "audio_token_index", -201)] = (
                audio_features,
                [0],
            )
        # Learnable queries (BREEN port, spec 2026-06-24): register the query
        # Parameter as a modality so the existing splice inserts one query block
        # per "<query>" placeholder, tags it (query_block_ids below), and
        # label-masks it (excluded from CE) for free. The SAME Parameter is reused
        # for every block (broadcast); the list only needs enough references to
        # cover one per placeholder plus one zero-width dummy per query-free row.
        # The query cursor walks in lockstep with the image cursor (one query per
        # image, query-free rows consume an image dummy too), so a query block's
        # feature_index equals its image's index into distill_images.
        query_token_index = int(getattr(self.config, "query_token_index", -202))
        learnable_query = getattr(self, "learnable_query", None)
        if learnable_query is not None:
            n_q = sum(int((row == query_token_index).sum()) for row in input_ids)
            modality_features[query_token_index] = (
                [learnable_query] * (n_q + len(input_ids)),
                [0],
            )

        new_input_embeds = []
        new_labels = []
        # Visual-aux block-id tracking (spec 2026-06-06 §3.2): which spliced
        # positions belong to which image (flat batch-cursor index). Built only
        # on request so the baseline assembly loop stays byte-identical.
        new_image_block_ids: list[Tensor] | None = [] if with_image_block_ids else None
        # Query block-id tracking (BREEN port): which spliced positions are query
        # rows of which block (the query cursor index, == its image index). Same
        # request gate; -1 everywhere that is not a query. Routed to the visual
        # expert and gathered by the breen distill loss.
        new_query_block_ids: list[Tensor] | None = [] if with_image_block_ids else None
        # Audio block-id tracking (audio port of nepacap F1): which spliced positions
        # are AUDIO soft tokens (feature-cursor index; -1 elsewhere), the audio analog
        # of new_image_block_ids. Same request gate; routes the audio LoRA in the
        # causal forward / generate (audio_block_ids >= 0). All -1 for vision-only rows.
        new_audio_block_ids: list[Tensor] | None = [] if with_image_block_ids else None
        for batch_idx, cur_input_ids in enumerate(input_ids):
            is_mm_token = torch.zeros_like(cur_input_ids, dtype=torch.bool)
            for token_index in modality_features:
                is_mm_token |= cur_input_ids == token_index
            mm_positions: list[int] = torch.where(is_mm_token)[0].tolist()

            # Zero-width dummy consumption for modalities absent from this row.
            absent_dummies = []
            for token_index, (features, cursor) in modality_features.items():
                if not bool((cur_input_ids == token_index).any()):
                    absent_dummies.append(features[cursor[0]][0:0])
                    cursor[0] += 1

            if len(mm_positions) == 0:
                cur_input_embeds_1 = self.get_input_embeddings()(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, *absent_dummies], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])  # pyright: ignore
                if new_image_block_ids is not None:
                    new_image_block_ids.append(
                        torch.full_like(labels[batch_idx], -1)  # pyright: ignore
                    )
                if new_query_block_ids is not None:
                    new_query_block_ids.append(
                        torch.full_like(labels[batch_idx], -1)  # pyright: ignore
                    )
                if new_audio_block_ids is not None:
                    new_audio_block_ids.append(
                        torch.full_like(labels[batch_idx], -1)  # pyright: ignore
                    )
                continue

            # Split the row into text segments around the (interleaved) modality
            # placeholders, embed all text in one lookup, then re-assemble with
            # each placeholder replaced by its modality's next feature block.
            boundaries = [-1] + mm_positions + [cur_input_ids.shape[0]]
            cur_input_ids_segments = []
            cur_labels = labels[batch_idx]  # pyright: ignore
            cur_labels_segments = []
            for i in range(len(boundaries) - 1):
                cur_input_ids_segments.append(cur_input_ids[boundaries[i] + 1 : boundaries[i + 1]])
                cur_labels_segments.append(cur_labels[boundaries[i] + 1 : boundaries[i + 1]])
            split_sizes = [x.shape[0] for x in cur_labels_segments]
            cur_input_embeds = self.get_input_embeddings()(torch.cat(cur_input_ids_segments))
            text_segment_embeds = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []
            cur_new_block_ids: list[Tensor] = []
            cur_new_query_ids: list[Tensor] = []
            cur_new_audio_ids: list[Tensor] = []

            for i in range(len(mm_positions) + 1):
                cur_new_input_embeds.append(text_segment_embeds[i])
                cur_new_labels.append(cur_labels_segments[i])
                if new_image_block_ids is not None:
                    cur_new_block_ids.append(torch.full_like(cur_labels_segments[i], -1))
                if new_query_block_ids is not None:
                    cur_new_query_ids.append(torch.full_like(cur_labels_segments[i], -1))
                if new_audio_block_ids is not None:
                    cur_new_audio_ids.append(torch.full_like(cur_labels_segments[i], -1))
                if i < len(mm_positions):
                    token_index = int(cur_input_ids[mm_positions[i]].item())
                    features, cursor = modality_features[token_index]
                    feature_index = cursor[0]
                    cur_features = features[feature_index]
                    cursor[0] += 1
                    cur_new_input_embeds.append(cur_features)
                    cur_new_labels.append(
                        torch.full(
                            (cur_features.shape[0],),
                            self.config.ignore_index,
                            device=cur_labels.device,
                            dtype=cur_labels.dtype,
                        )
                    )
                    if new_image_block_ids is not None:
                        cur_new_block_ids.append(
                            torch.full(
                                (cur_features.shape[0],),
                                feature_index
                                if token_index == self.config.image_token_index
                                else -1,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )
                    if new_query_block_ids is not None:
                        cur_new_query_ids.append(
                            torch.full(
                                (cur_features.shape[0],),
                                feature_index if token_index == query_token_index else -1,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )
                    if new_audio_block_ids is not None:
                        audio_token_index = int(getattr(self.config, "audio_token_index", -201))
                        cur_new_audio_ids.append(
                            torch.full(
                                (cur_features.shape[0],),
                                feature_index if token_index == audio_token_index else -1,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]
            cur_new_input_embeds.extend(absent_dummies)

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)
            if new_image_block_ids is not None:
                new_image_block_ids.append(torch.cat(cur_new_block_ids))
            if new_query_block_ids is not None:
                new_query_block_ids.append(torch.cat(cur_new_query_ids))
            if new_audio_block_ids is not None:
                new_audio_block_ids.append(torch.cat(cur_new_audio_ids))

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = self.config.max_seq_length
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]
            if new_image_block_ids is not None:
                new_image_block_ids = [x[:tokenizer_model_max_length] for x in new_image_block_ids]
            if new_query_block_ids is not None:
                new_query_block_ids = [x[:tokenizer_model_max_length] for x in new_query_block_ids]
            if new_audio_block_ids is not None:
                new_audio_block_ids = [x[:tokenizer_model_max_length] for x in new_audio_block_ids]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full(
            (batch_size, max_len),
            self.config.ignore_index,
            dtype=new_labels[0].dtype,
            device=new_labels[0].device,
        )
        image_block_ids_padded = (
            torch.full(
                (batch_size, max_len),
                -1,
                dtype=new_labels[0].dtype,
                device=new_labels[0].device,
            )
            if new_image_block_ids is not None
            else None
        )
        query_block_ids_padded = (
            torch.full(
                (batch_size, max_len),
                -1,
                dtype=new_labels[0].dtype,
                device=new_labels[0].device,
            )
            if new_query_block_ids is not None
            else None
        )
        audio_block_ids_padded = (
            torch.full(
                (batch_size, max_len),
                -1,
                dtype=new_labels[0].dtype,
                device=new_labels[0].device,
            )
            if new_audio_block_ids is not None
            else None
        )
        attention_mask = torch.zeros(
            (batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device
        )
        position_ids = torch.zeros(
            (batch_size, max_len),
            dtype=position_ids.dtype,  # pyright: ignore
            device=position_ids.device,  # pyright: ignore
        )  # pyright: ignore

        for i, (cur_new_embed, cur_new_labels) in enumerate(
            zip(new_input_embeds, new_labels, strict=False)
        ):
            cur_len = cur_new_embed.shape[0]
            if self.config.padding_side == "left":
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                            cur_new_embed,
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    if image_block_ids_padded is not None:
                        image_block_ids_padded[i, -cur_len:] = new_image_block_ids[i]
                    if query_block_ids_padded is not None:
                        query_block_ids_padded[i, -cur_len:] = new_query_block_ids[i]
                    if audio_block_ids_padded is not None:
                        audio_block_ids_padded[i, -cur_len:] = new_audio_block_ids[i]
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(  # pyright: ignore
                        0,
                        cur_len,
                        dtype=position_ids.dtype,  # pyright: ignore
                        device=position_ids.device,  # pyright: ignore
                    )
            else:
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            cur_new_embed,
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    if image_block_ids_padded is not None:
                        image_block_ids_padded[i, :cur_len] = new_image_block_ids[i]
                    if query_block_ids_padded is not None:
                        query_block_ids_padded[i, :cur_len] = new_query_block_ids[i]
                    if audio_block_ids_padded is not None:
                        audio_block_ids_padded[i, :cur_len] = new_audio_block_ids[i]
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(  # pyright: ignore
                        0,
                        cur_len,
                        dtype=position_ids.dtype,  # pyright: ignore
                        device=position_ids.device,  # pyright: ignore
                    )

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        return (  # pyright: ignore
            None,
            position_ids,
            attention_mask,
            past_key_values,
            new_input_embeds,
            new_labels,
            image_block_ids_padded,
            query_block_ids_padded,
            audio_block_ids_padded,
        )

    def _set_visual_mask(self: Any, mask: Tensor | None) -> None:
        """Stash the per-token image mask (B, N, 1) on every routed visual-expert
        sublayer (FFN mlp + norm + attention projections) so _routed_expert_forward
        can blend text/visual outputs. No-op unless experts are installed
        (install_visual_experts populated the list)."""
        modules = getattr(self.model, "_visual_routed_modules", None)
        if modules:
            for module in modules:
                module._visual_mask = mask

    def _build_generation_modules(self: Any, config: Any) -> None:
        """Text->image generation modules (spec 2026-06-20): an x-prediction
        head (hidden_size -> patch_dim) and an in-context timestep embedder.
        None unless config.generation (understanding-only carries no extra
        module; old checkpoints load unchanged). patch_dim reuses the connector
        patch space (vision_config.hidden_size). The x-head is zero-initialized
        on the fresh-build path by init_generation_modules (DiT zero final
        layer) — post_init/from_pretrained would otherwise random-init it."""
        if not getattr(config, "generation", False):
            self.gen_x_head = None
            self.gen_t_embed = None
            self.gen_patch_embed = None
            return
        hidden = int(config.hidden_size)
        self.gen_t_embed = GenTimestepEmbedder(hidden)
        if bool(getattr(config, "generation_independent_embed", False)):
            # Generation owns its embedder + head at embed_patch_size (e.g. 16px:
            # 768-dim target, finer grid). Decoupled from the 48px understanding
            # connector — they share only the LLM backbone + visual-FFN expert.
            psz = int(getattr(config, "generation_embed_patch_size", 16))
            patch_dim = psz * psz * 3
            posemb = int(getattr(config, "generation_embed_posemb_size", 64))
            bottleneck = int(getattr(config, "generation_embed_bottleneck_dim", 0) or 0)
            self.gen_patch_embed = _RawPatchEmbedder(
                patch_dim=patch_dim,
                mm_embed_dim=hidden,
                posemb_size=posemb,
                text_hidden_size=hidden,
                bottleneck_dim=bottleneck if bottleneck > 0 else None,
            )
        else:
            # Legacy: reuse the connector's 48px patch space (vision hidden_size).
            patch_dim = int(config.vision_config.hidden_size)
            self.gen_patch_embed = None
        self.gen_x_head = nn.Linear(hidden, patch_dim)
        # Monotonic training-forward counter (persistent so resume keeps it past
        # the perceptual warmup). Counts micro-batch forwards == optimizer steps
        # at grad_accum=1.
        self.register_buffer("_gen_fwd_count", torch.zeros((), dtype=torch.long), persistent=True)
        # 2D (axial MRoPE) rotary for image tokens — replace the stock 1D RoPE.
        # Bit-identical for text/understanding (equal-axis MRoPE == 1D); image
        # tokens get true 2D positions via the stash in forward_generation.
        if bool(getattr(config, "generation_rope_2d", True)):
            base_rotary = getattr(getattr(self, "model", None), "rotary_emb", None)
            if base_rotary is not None and not isinstance(base_rotary, Gen2DRotaryEmbedding):
                self.model.rotary_emb = Gen2DRotaryEmbedding(base_rotary)

    def init_generation_modules(self: Any) -> None:
        """Fresh-build only: zero the x-prediction head (DiT zero final layer)
        so the model starts predicting a constant image and the early velocity
        field is well-behaved. No-op when generation is off."""
        head = getattr(self, "gen_x_head", None)
        if head is not None:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _set_mrope_positions(self: Any, pos: Tensor | None) -> None:
        """Stash (3,B,L) MRoPE positions on the 2D rotary so the next model
        forward rotates image tokens by their (h,w) grid coords. No-op unless
        the 2D rotary is installed (rope_2d). Cleared after the forward."""
        rot = getattr(getattr(self, "model", None), "rotary_emb", None)
        if isinstance(rot, Gen2DRotaryEmbedding):
            rot._mrope_positions = pos

    def _gen_patch_dim(self: Any) -> int:
        """Per-patch target dimension of the generation pathway: the independent
        embedder's embed_patch_size^2*3 when decoupled, else the connector's
        48px patch space (vision_config.hidden_size)."""
        cfg = self.config
        if bool(getattr(cfg, "generation_independent_embed", False)):
            psz = int(getattr(cfg, "generation_embed_patch_size", 16))
            return psz * psz * 3
        return int(cfg.vision_config.hidden_size)

    def _gen_embed(self: Any, flat_patches: Tensor, flat_pos: Tensor) -> Tensor:
        """Embed (noised) raw patches -> LM hidden via the generation embedder
        (independent 16px) or, legacy, the understanding connector (48px)."""
        embedder = getattr(self, "gen_patch_embed", None)
        if embedder is not None:
            return embedder(flat_patches, flat_pos)
        return self.model.connector(flat_patches, flat_pos)

    def forward_generation(
        self: Any,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        target_patches: Tensor,
        image_position_ids: Tensor,
    ) -> CausalLMOutputWithPast:
        """Flow-matching (x-prediction + v-loss) forward for text->image
        generation. Sequence = [text | timestep token | noised image patches];
        bidirectional prefix-LM mask; image tokens route through the visual FFN
        expert; loss is v-space MSE at the image positions (the trailing N
        tokens). No text CE, no autoregressive splice."""
        cfg = self.config
        device = self.device
        model_dtype = self.dtype
        bsz, n_patch, patch_dim = target_patches.shape
        # 1. timestep + noise + interpolation (math in fp32)
        t = sample_timesteps(bsz, float(cfg.generation_t_mu), float(cfg.generation_t_sigma), device)
        x1 = target_patches.to(device=device, dtype=torch.float32)
        x_t, _ = add_noise(x1, t, float(cfg.generation_noise_scale))
        # 2. text condition embeddings
        text_embeds = self.get_input_embeddings()(input_ids.to(device))
        # 3. noised patches -> generation embedder -> image token embeddings
        flat_patches = x_t.reshape(bsz * n_patch, patch_dim).to(model_dtype)
        flat_pos = image_position_ids.reshape(bsz * n_patch, 2).to(device)
        img_embeds = self._gen_embed(flat_patches, flat_pos).reshape(bsz, n_patch, -1)
        # 4. in-context timestep token
        t_token = self.gen_t_embed(t).to(model_dtype).unsqueeze(1)
        # 5. assemble [text | t | image]
        if attention_mask is None:
            attention_mask = torch.ones(bsz, input_ids.shape[1], device=device)
        attention_mask = attention_mask.to(device)
        # CFG training: drop the WHOLE text condition for a fraction of samples
        # (the timestep token is kept) so the model also learns the
        # unconditional velocity field that the sampler's guidance extrapolates
        # from. Mirrors minit2i's null-mask dropout (diffusion.py:24-26).
        drop_p = float(getattr(cfg, "generation_label_drop", 0.0) or 0.0)
        if self.training and drop_p > 0.0:
            drop = torch.rand(bsz, device=device) < drop_p
            if bool(drop.any()):
                attention_mask = attention_mask.clone()
                attention_mask[drop] = 0
        inputs_embeds, prefix_mask, image_mask, position_ids = assemble_generation_inputs(
            text_embeds, attention_mask, t_token, img_embeds
        )
        # 6. bidirectional generation mask + route image tokens -> visual FFN +
        # 2D MRoPE positions for the image block (h,w grid; prefix stays 1D).
        attn4d = _xmodal_mask.build_generation_mask(prefix_mask, image_mask)
        mrope_pos = None
        if bool(getattr(cfg, "generation_rope_2d", True)):
            grid = int(round(n_patch**0.5))
            prefix_len = inputs_embeds.shape[1] - n_patch
            mrope_pos = build_mrope_position_ids(prefix_len, grid, grid, bsz, device)
        self._set_visual_mask(image_mask.unsqueeze(-1).to(model_dtype))
        self._set_mrope_positions(mrope_pos)
        try:
            outputs = self.model(
                input_ids=None,
                attention_mask=attn4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=inputs_embeds,
                use_cache=False,
            )
        finally:
            self._set_visual_mask(None)
            self._set_mrope_positions(None)
        # 7. x-prediction at the image positions, v-space loss
        img_hidden = outputs.last_hidden_state[:, -n_patch:, :]
        pred_x0 = self.gen_x_head(img_hidden).float()
        loss = flow_matching_loss(pred_x0, x_t, x1, t)
        comps = {"flow_v": loss.detach()}
        # advance the persistent training-forward counter (for perceptual warmup)
        if self.training and hasattr(self, "_gen_fwd_count"):
            self._gen_fwd_count += 1
        # 8. perceptual supervision on the unpatchified x0 (PRX / HiDream-O1 /
        # PixelGen pixel-space recipe): unpatchify pred_x0 + clean target to
        # images and add LPIPS + P-DINO — the sharpness lever (pure flow MSE is
        # low-frequency-biased). Gated by: (a) warmup (skip until the zero-init
        # x-head produces a non-constant x0, else the LPIPS/DINO gradient is
        # singular and overflows bf16), and (b) per-sample noise gating (t>gate).
        warmup = int(getattr(cfg, "generation_perceptual_warmup_steps", 0) or 0)
        past_warmup = (not self.training) or int(getattr(self, "_gen_fwd_count", 0)) > warmup
        if bool(getattr(cfg, "generation_perceptual_enabled", False)) and past_warmup:
            from .gen_perceptual import perceptual_loss

            grid = int(round(n_patch**0.5))
            psz = int(round((patch_dim // 3) ** 0.5))
            pred_img = patches_to_pixels(pred_x0, grid, grid, psz)
            gt_img = patches_to_pixels(x1, grid, grid, psz)
            pcomp = perceptual_loss(
                pred_img,
                gt_img,
                lpips_weight=float(getattr(cfg, "generation_perceptual_lpips_weight", 0.0)),
                dino_weight=float(getattr(cfg, "generation_perceptual_dino_weight", 0.0)),
                lpips_net=str(getattr(cfg, "generation_perceptual_lpips_net", "vgg")),
                dino_model=str(
                    getattr(cfg, "generation_perceptual_dino_model", "dinov2_vitb14_reg")
                ),
                resize=int(getattr(cfg, "generation_perceptual_resize", 256)),
                t=t,
                t_gate=float(getattr(cfg, "generation_perceptual_t_gate", 0.0)),
            )
            # Finite guard: a single non-finite perceptual term must never poison
            # the optimizer (DeepSpeed bf16 loss-scaler collapse). Drop it for
            # that step; flow MSE still trains. Logged values are sanitized too.
            weighted = pcomp["weighted"]
            if torch.isfinite(weighted):
                loss = loss + weighted
            comps["lpips"] = torch.nan_to_num(pcomp["lpips"])
            comps["dino"] = torch.nan_to_num(pcomp["dino"])
        self._last_ce_components = comps
        return CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=None)

    @torch.no_grad()
    def sample_images(
        self: Any,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        image_position_ids: Tensor,
        num_patches: int,
        steps: int = 100,
        cfg_scale: float = 1.0,
    ) -> Tensor:
        """Euler flow-matching sampler. Returns clean patches
        (B, num_patches, patch_dim) ~[-1, 1]; the caller unpatchifies. CFG: the
        unconditional branch drops the text prefix (zeroed text mask), matching
        minit2i's null-mask CFG (x-prediction + velocity Euler step)."""
        cfg = self.config
        device = self.device
        model_dtype = self.dtype
        bsz = input_ids.shape[0]
        patch_dim = self._gen_patch_dim()
        noise_scale = float(cfg.generation_noise_scale)
        x = torch.randn(bsz, num_patches, patch_dim, device=device) * noise_scale
        text_embeds = self.get_input_embeddings()(input_ids.to(device))
        if attention_mask is None:
            attention_mask = torch.ones(bsz, input_ids.shape[1], device=device)
        text_mask = attention_mask.to(device)
        null_mask = torch.zeros_like(text_mask)
        flat_pos = image_position_ids.reshape(bsz * num_patches, 2).to(device)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=device)

        def predict(t_vec: Tensor, tmask: Tensor) -> Tensor:
            img_embeds = self._gen_embed(
                x.reshape(bsz * num_patches, patch_dim).to(model_dtype), flat_pos
            ).reshape(bsz, num_patches, -1)
            t_token = self.gen_t_embed(t_vec).to(model_dtype).unsqueeze(1)
            embeds, prefix_mask, image_mask, position_ids = assemble_generation_inputs(
                text_embeds, tmask, t_token, img_embeds
            )
            attn4d = _xmodal_mask.build_generation_mask(prefix_mask, image_mask)
            mrope_pos = None
            if bool(getattr(cfg, "generation_rope_2d", True)):
                grid = int(round(num_patches**0.5))
                prefix_len = embeds.shape[1] - num_patches
                mrope_pos = build_mrope_position_ids(prefix_len, grid, grid, bsz, device)
            self._set_visual_mask(image_mask.unsqueeze(-1).to(model_dtype))
            self._set_mrope_positions(mrope_pos)
            try:
                out = self.model(
                    input_ids=None,
                    attention_mask=attn4d,
                    position_ids=position_ids,
                    past_key_values=None,
                    inputs_embeds=embeds,
                    use_cache=False,
                )
            finally:
                self._set_visual_mask(None)
                self._set_mrope_positions(None)
            return self.gen_x_head(out.last_hidden_state[:, -num_patches:, :]).float()

        for i in range(steps):
            t_vec = torch.full((bsz,), float(ts[i]), device=device)
            if cfg_scale != 1.0:
                pred_cond = predict(t_vec, text_mask)
                pred_uncond = predict(t_vec, null_mask)
                pred_x0 = pred_uncond + (pred_cond - pred_uncond) * cfg_scale
            else:
                pred_x0 = predict(t_vec, text_mask)
            v = to_velocity(pred_x0, x, t_vec)
            x = euler_step(x, v, float(ts[i + 1] - ts[i]))
        return x

    def floating_point_ops(
        self: Any, input_dict: dict[str, Any], exclude_embeddings: bool = True
    ) -> int:
        """Trainer-side FLOPs estimate (6 * params * tokens), accumulated into
        trainer_state.total_flos. Overridden because the default counts
        input_ids tokens, where each image is a single sentinel — the spliced
        sequence the model actually runs has up to max_soft_tokens (280) per
        image. Swap every media sentinel for its true expansion: soft-token
        counts come from image_position_ids lengths / audio frame counts."""
        input_ids = input_dict.get("input_ids")
        if input_ids is None:
            return 0
        mask = input_dict.get("attention_mask")
        tokens = int(mask.sum().item()) if mask is not None else input_ids.numel()
        image_position_ids = input_dict.get("image_position_ids")
        # `image_position_ids` is a LIST of (N_i, 2) tensors on the understanding
        # splice path, but generation batching stacks it into a single (B, N, 2)
        # tensor — `if tensor:` raises ("ambiguous truth value"), so test for
        # None/emptiness explicitly. Iterating either form yields per-image
        # position tensors, so the patch-row sum below works for both.
        if image_position_ids is not None and len(image_position_ids) > 0:
            tokens += sum(int(p.shape[0]) for p in image_position_ids)
            if input_dict.get("target_patches") is None:
                # Understanding path: each image replaces one <image> sentinel in
                # input_ids; rows missing the modality carry a 1-row dummy that
                # splices in zero-width and has no sentinel — don't count those.
                image_token_index = getattr(self.config, "image_token_index", -200)
                n_sentinels = int((input_ids == image_token_index).sum().item())
                tokens -= n_sentinels  # each sentinel is replaced by its expansion
                tokens -= max(0, len(image_position_ids) - n_sentinels)
            # Generation path (target_patches present): image patches are appended
            # to the text prompt rather than replacing a sentinel, so the added
            # patch rows above are the whole contribution.
        elif input_dict.get("images") is not None:
            # Classic encoder path (CLIP/SigLIP/DINO): no per-image position
            # ids; every real image (one sentinel each) splices a fixed
            # soft-token count derived from the tower config — keep total_flos
            # comparable with the encoder-free arm.
            image_token_index = getattr(self.config, "image_token_index", -200)
            n_sentinels = int((input_ids == image_token_index).sum().item())
            vision_config = getattr(self.config, "vision_config", None)
            if n_sentinels and vision_config is not None:
                get = (
                    vision_config.get
                    if isinstance(vision_config, dict)
                    else lambda k: getattr(vision_config, k, None)
                )
                image_size, patch_size = get("image_size"), get("patch_size")
                if image_size and patch_size:
                    soft = (image_size // patch_size) ** 2
                    if getattr(self.config, "use_cls_token", False):
                        soft += 1
                    tokens += n_sentinels * (soft - 1)  # sentinel itself already counted
        audios = input_dict.get("audios")
        if audios:
            # mel_patch splices ceil(T/r) reduced tokens per clip, not T raw
            # frames — mirror the connector's time-reduction so total_flos
            # reflects the real spliced length (raw_waveform: r=1, unchanged).
            audio_config = getattr(self.config, "audio_config", None)
            r = 1
            if audio_config is not None and getattr(audio_config, "type", None) == "mel_patch":
                r = int(getattr(audio_config, "time_reduction", 1) or 1)
            tokens += sum((int(a.shape[0]) + r - 1) // r for a in audios)
            audio_token_index = getattr(self.config, "audio_token_index", -201)
            n_sentinels = int((input_ids == audio_token_index).sum().item())
            tokens -= n_sentinels
            tokens -= max(0, len(audios) - n_sentinels)  # zero-width dummies
        # BREEN learnable queries: each "<query>" sentinel expands at splice time
        # into num_query learnable-query rows. The sentinel itself is already
        # counted in `tokens`; add the remaining rows so total_flos reflects the
        # real spliced length.
        if bool(getattr(self.config, "learnable_query", False)):
            query_token_index = getattr(self.config, "query_token_index", -202)
            n_q = int((input_ids == query_token_index).sum().item())
            if n_q:
                rows = int(getattr(self.config, "learnable_query_num_query", 64))
                tokens += n_q * (rows - 1)  # sentinel itself already counted
        return 6 * tokens * self.num_parameters(exclude_embeddings=exclude_embeddings)

    DynamicCausalVLMClass = type(
        "VLMForCausalLM",
        (ParentCausalLLMClass,),  # Inherit from the specific LLM class
        {
            "config_class": config_class,
            "__init__": __init__,
            "_build_visual_aux_head": _build_visual_aux_head,
            "_build_visual_distill_head": _build_visual_distill_head,
            "_build_learnable_query": _build_learnable_query,
            "compute_distill_loss": compute_distill_loss,
            "compute_breen_distill_loss": compute_breen_distill_loss,
            "_build_generation_modules": _build_generation_modules,
            "init_generation_modules": init_generation_modules,
            "_set_mrope_positions": _set_mrope_positions,
            "_gen_patch_dim": _gen_patch_dim,
            "_gen_embed": _gen_embed,
            "forward_generation": forward_generation,
            "sample_images": sample_images,
            "_set_visual_mask": _set_visual_mask,
            "_apply_caption_token_dropout": _apply_caption_token_dropout,
            "_build_cappa_mask_token": _build_cappa_mask_token,
            "_apply_cappa_parallel": _apply_cappa_parallel,
            "forward": forward,
            "install_xmodal_masks": install_xmodal_masks,
            "chunked_ce_forward": chunked_ce_forward,
            "floating_point_ops": floating_point_ops,
            "generate": generate,
            "prepare_inputs_for_generation": prepare_inputs_for_generation,
            "encode_raw_patches": encode_raw_patches,
            "encode_raw_audio": encode_raw_audio,
            "encode_images_raw": encode_images_raw,
            "encode_images": encode_images,
            "unpad_image": unpad_image,
            "prepare_inputs_labels_for_multimodal": prepare_inputs_labels_for_multimodal,
        },
    )

    return DynamicCausalVLMClass


def get_dynamic_vlm(
    base_language_model_name_or_path: str,
):
    ParentLLMClass, ParentCausalLLMClass, base_language_model_name_or_path = get_dynamic_vlm_class(
        base_language_model_name_or_path
    )
    VLMConfig = create_dynamic_vlm_config_class(base_language_model_name_or_path)
    VLM = create_dynamic_vlm_class(base_language_model_name_or_path, VLMConfig, ParentLLMClass)
    VLMForCausalLM = create_dynamic_causal_vlm_class(
        base_language_model_name_or_path,
        VLM,
        VLMConfig,
        ParentCausalLLMClass,
    )
    return VLMForCausalLM, VLMConfig
