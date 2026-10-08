"""Training-only final-output KL from a frozen SigLIP2 caption VLM."""

from typing import Any

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def final_token_kl_sum(
    student: Tensor, teacher: Tensor, student_head: Any, teacher_head: Any, chunk_size: int
) -> Tensor:
    from .modeling_vlm import chunked_teacher_student_kl

    if chunk_size <= 0:
        raise ValueError("KL chunk size must be positive")
    total = student.reshape(-1)[:1].float().sum() * 0

    def chunk(s: Tensor, t: Tensor) -> Tensor:
        return chunked_teacher_student_kl(s, t, student_head, teacher_head, chunk_size=chunk_size)

    for start in range(0, student.shape[0], chunk_size):
        # Recompute vocabulary logits during backward rather than retaining
        # O(caption_tokens * vocabulary) activations across all chunks.
        total = total + checkpoint(
            chunk,
            student[start : start + chunk_size],
            teacher[start : start + chunk_size].detach(),
            use_reentrant=False,
        )
    return total


def compute_final_token_distill(
    model: Any, hidden: Tensor, labels: Tensor, image_blocks: Tensor, inputs: dict[str, Any]
) -> tuple[Tensor, dict[str, Tensor]]:
    from .modeling_vlm import align_caption_credit_states, distributed_counted_mean

    teacher = model._final_token_teacher[0]
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise RuntimeError("final-token teacher must remain frozen and in eval mode")
    teacher.to(device=hidden.device, dtype=hidden.dtype)
    images, positions = inputs["images"], inputs["image_position_ids"]
    if images is None or positions is None or image_blocks is None:
        raise ValueError("final-token KD requires raw patches and image geometry")
    if isinstance(images, Tensor):
        images = list(images) if images.ndim == 3 else [images]
    if isinstance(positions, Tensor):
        positions = list(positions) if positions.ndim == 3 else [positions]
    if not images or len(images) != len(positions):
        raise ValueError("final-token KD image/position counts differ")
    max_rows = max(image.shape[0] for image in images)
    packed = hidden.new_zeros((len(images), max_rows, images[0].shape[-1]))
    mask = torch.zeros(packed.shape[:2], dtype=torch.bool, device=hidden.device)
    shapes = torch.zeros((len(images), 2), dtype=torch.long, device=hidden.device)
    for i, (image, xy) in enumerate(zip(images, positions, strict=True)):
        rows = image.shape[0]
        if rows == 0 or xy.shape != (rows, 2):
            raise ValueError("final-token KD requires nonempty XY patch grids")
        h, w = int(xy[:, 1].max()) + 1, int(xy[:, 0].max()) + 1
        if h * w != rows:
            raise ValueError("final-token KD requires dense NaFlex grids")
        packed[i, :rows] = image.to(packed).mul(2).sub(1)
        mask[i, :rows] = True
        shapes[i, 0], shapes[i, 1] = h, w
    with torch.no_grad():
        features, _ = teacher.encode_images(packed, mask, shapes)
        _, pos, attn, _, embeds, teacher_labels, blocks, _, _ = (
            teacher.prepare_inputs_labels_for_multimodal(
                inputs["input_ids"],
                inputs["position_ids"],
                inputs["attention_mask"],
                None,
                inputs["labels"],
                features,
                None,
                with_image_block_ids=True,
            )
        )
        if embeds is None or teacher_labels is None or attn is None:
            raise RuntimeError("final-token teacher splice incomplete")
        if getattr(teacher.config, "cross_modal_mask_mode", "none") != "none":
            attn = teacher.install_xmodal_masks(attn, blocks, teacher_labels, None)
        teacher_hidden = teacher.model(
            inputs_embeds=embeds,
            attention_mask=attn,
            position_ids=pos,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
    # Reuse the ordinal/next-token alignment checks, with one real teacher
    # state supplied twice. There is no shuffled or null forward in this loss.
    s, t, _, targets = align_caption_credit_states(
        hidden,
        labels,
        teacher_hidden,
        teacher_hidden,
        teacher_labels,
        image_blocks.ge(0).any(dim=1),
        ignore_index=model.config.ignore_index,
    )
    count = targets.numel()
    expected = labels[:, 1:].ne(model.config.ignore_index).sum().item()
    if count != expected or count == 0:
        raise ValueError("final-token KD requires aligned, supervised image-caption tokens")
    # The historical SigLIP2 teacher used newline termination; the native
    # student uses EOS. Distill content only, leaving EOS supervision to CE.
    content = targets.ne(model.config.eos_token_id)
    s, t = s[content], t[content]
    count = int(content.sum())
    loss_sum = final_token_kl_sum(
        s, t, model.lm_head, teacher.lm_head, model.config.final_token_loss_chunk_size
    )
    loss, _ = distributed_counted_mean(loss_sum, count)
    return loss, {
        "final_token_kl_sum": loss_sum.detach(),
        "final_token_valid_tokens": loss_sum.new_tensor(float(count)),
        "final_token_finite": torch.isfinite(loss.detach()).float(),
    }
