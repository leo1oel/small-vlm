"""Fixed ImageNet/caption alternation with consumed-row exact resume."""

import math

import torch
from torch.utils.data import DataLoader, Sampler

from .imagenet_distill import ImageNetVisionDistillDataset
from .vision_distill_mixture import _distributed_rank_world


class ResumableImageSampler(Sampler):
    def __init__(self, size, rank, world, seed, consumed=0):
        self.size, self.rank, self.world = size, rank, world
        self.seed, self.consumed = seed, consumed

    def __iter__(self):
        per_rank = math.ceil(self.size / self.world)
        epoch, offset = divmod(self.consumed, per_rank)
        while True:
            generator = torch.Generator().manual_seed(self.seed + epoch)
            indices = torch.randperm(self.size, generator=generator).tolist()
            indices += indices[: per_rank * self.world - self.size]
            yield from indices[self.rank : per_rank * self.world : self.world][offset:]
            epoch, offset = epoch + 1, 0


def image_only_batch(rows, image_token_index=-200):
    images, positions = [], []
    for row in rows:
        mask = row["pixel_attention_mask"].bool()
        images.append(row["pixel_patches"][mask])
        positions.append(row["image_position_ids"][mask])
    ids = torch.full((len(rows), 1), image_token_index, dtype=torch.long)
    return {
        "input_ids": ids,
        "labels": torch.full_like(ids, -100),
        "attention_mask": torch.ones_like(ids),
        "images": images,
        "image_position_ids": positions,
    }


class JointCaptionDistillLoader:
    """One image-only then one caption microbatch per GA2 optimizer step.

    Save only consumed sample counts, never worker-prefetch sampler progress.
    Rebuilding the deterministic sampler on resume avoids replaying decoded rows.
    """

    def __init__(self, captions, root, image_batch_size, workers, seed, image_token_index):
        self.captions = captions
        self.dataset = ImageNetVisionDistillDataset(root)
        self.batch_size = int(image_batch_size)
        self.workers, self.seed = workers, seed
        self.image_token_index = image_token_index
        self.rank, self.world = _distributed_rank_world()
        self.micro_batches = self.image_rows = self.caption_rows = 0

    def __iter__(self):
        from functools import partial

        sampler = ResumableImageSampler(
            len(self.dataset), self.rank, self.world, self.seed, self.image_rows
        )
        images = iter(
            DataLoader(
                self.dataset,
                sampler=sampler,
                batch_size=self.batch_size,
                num_workers=self.workers,
                pin_memory=True,
                generator=torch.Generator().manual_seed(self.seed),
                collate_fn=partial(image_only_batch, image_token_index=self.image_token_index),
            )
        )
        captions = iter(self.captions)
        while True:
            if self.micro_batches % 2 == 0:
                batch = next(images)
                self.image_rows += int(batch["input_ids"].shape[0])
            else:
                batch = next(captions)
                self.caption_rows += int(batch["input_ids"].shape[0])
            self.micro_batches += 1
            yield batch

    def save_state_rank(self):
        return {
            "caption_state": self.captions.save_state_rank(),
            "micro_batches": self.micro_batches,
            "image_rows": self.image_rows,
            "caption_rows": self.caption_rows,
            "contract": (self.batch_size, self.seed, len(self.dataset), self.rank, self.world),
        }

    def restore_state_rank(self, state):
        expected = (self.batch_size, self.seed, len(self.dataset), self.rank, self.world)
        if state["contract"] != expected:
            raise ValueError("joint-loader resume contract changed")
        self.captions.restore_state_rank(state["caption_state"])
        self.micro_batches = state["micro_batches"]
        self.image_rows, self.caption_rows = state["image_rows"], state["caption_rows"]
