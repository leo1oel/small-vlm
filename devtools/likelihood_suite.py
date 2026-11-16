"""Likelihood-scored benchmarks for caption-only checkpoints (tier A of the campaign).

A caption-trained checkpoint cannot answer questions, so each benchmark is turned into
caption likelihoods under the checkpoint's own plain template (the image, the read
token when the checkpoint has one, then the text), scored on every text token and
never on the caption terminal, because a statement is the start of a caption, not a
whole one:

  pope                 POPE's 3,000 object questions per split as statements
                       ("The image shows a dog."); the score of a statement is the
                       image-conditional log-likelihood ratio, log p(s | image) -
                       log p(s | gray image of the same size), and the metric is the
                       AUROC of that ratio for present vs absent objects, per split
                       and pooled (CI from resampling images); co-primary, without the
                       gray reference: the AUROC of log p(s | image) alone and of the
                       ratio to the text-only likelihood (below)
  sugarcrepe           the 7,511 SugarCrepe positive / hard-negative caption pairs; a
                       pair is correct when the positive caption has the higher total
                       log-likelihood given the image (also reported: the same with
                       the gray-image prior, and with the text-only prior, subtracted)
  imagenet100_zeroshot 100 ImageNet classes (every tenth synset) by caption
                       likelihood: "A photo of a <class>." for all 100 classes, top-1
                       of the total log-likelihood and of the gray-prior-corrected and
                       text-prior-corrected ones; also top-1 without the closing
                       period (`top1_no_period`), whose likelihood works against the
                       true class in a model that reads the image strongly, since it
                       goes on describing the object instead of ending the sentence

--period-free also scores POPE and SugarCrepe without the sentence end, for the same
reason: every score of a text that ends in a period drops its last scored token, the one
that carries the period (`*_no_period` row fields, `*_no_period` summary metrics). It is
off by default, which leaves both tasks' rows and summaries as they were.

The gray reference is not neutral for every checkpoint (a tower arm can assign ordinary
captions a very low likelihood given a flat gray image), so each gray-referenced score
has a text-only twin: log p(s | image) - log p(s | no image), the text-only input being
the template without the image (ReCap-256's text_only condition). With no image nothing
predicts a text's first token, so both terms of a text-referenced score cover the
tokens after the first.

Each task writes <output dir>/<task>.jsonl (one row per item; a rerun resumes after
the rows already written) and <task>.json (summary and provenance).
POPE and SugarCrepe read sets built by devtools/materialize_eval_sets.py under
$VLM_BENCHMARKS; ImageNet-100 is selected from $VLM_IMAGENET at run time.

  python devtools/likelihood_suite.py --checkpoint <ckpt> --output-dir <eval>/likelihood \
      --tasks pope,sugarcrepe,imagenet100_zeroshot [--limit N] [--workers N] \
      [--self-distill-path two_pass] [--period-free]

--self-distill-path two_pass scores a self-distilled (Arm S) checkpoint's two-pass path
(vlm.inference.eval.set_self_distill_eval_path): every image score, the gray reference
included, reads the single pass's final image rows with a second pass, and the
text-only twin runs the second pass alone.

--read-cut prefix:<d> or suffix:<d> (E1, devtools/read_cut.py) removes text-query ->
image-key attention edges over layers [0,d) or [d,D) while every image score runs, so a
task's accuracy can be read against the depth at which text reads the image. On the
two-pass path the cut lands in the reading pass alone. The committed parity check still
runs against the model's own uncut forward. Unset, the scores are the committed ones.

--workers runs that many scorer processes on the GPU (eval_workers.ItemPool); each item is
still scored alone, with the same batches of texts as a single process uses.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from eval_workers import ItemPool, default_workers
from PIL import Image
from read_cut import add_arguments as add_read_cut_arguments

GRAY = (128, 128, 128)  # the COCO-1000 blank image
POPE_TEMPLATE = "The image shows {article} {object}."
ZEROSHOT_TEMPLATE = "A photo of {article} {name}."
TASKS = ("pope", "sugarcrepe", "imagenet100_zeroshot")
# Written to the output dir when the parity gate fails, with both losses it compared.
PARITY_FAILURE = "parity-failure.json"
MAX_BATCH_TOKENS = 16384


def parity_tolerance(model_loss: float) -> float:
    """How far the batched score may sit from the model's own loss (nats per token)."""
    return 0.02 + 0.01 * abs(model_loss)


def article(noun: str) -> str:
    return "an" if noun[:1].lower() in "aeiou" else "a"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# The scorer
# ---------------------------------------------------------------------------


class CaptionScorer:
    """Teacher-forced text log-likelihoods given an image, through the checkpoint's own
    preprocessing, splice, attention masks and image RoPE (attention_bridge_common).

    `score(image, texts)` encodes the image once and scores all texts in batches; the
    first call checks the batched path against the model's own training loss. When that
    check fails, the compared values are written to `<failure_dir>/parity-failure.json`
    before it raises, since a worker's exception reaches the caller only as text.
    """

    def __init__(
        self,
        checkpoint: Path,
        bf16: bool = True,
        max_batch_tokens: int = MAX_BATCH_TOKENS,
        failure_dir: Path | None = None,
        self_distill_path: str = "single",
        read_cut: str | None = None,
    ):
        from read_cut import install_from_args as install_read_cut

        from vlm.inference.eval import (
            _data_args_from_config,
            load_model,
            resolve_conv_mode,
            set_self_distill_eval_path,
        )
        from vlm.utils import conversation as conversation_lib

        self.checkpoint = checkpoint
        self.model, self.processor, self.info = load_model(str(checkpoint), bf16=bf16)
        self.model.eval()
        set_self_distill_eval_path(self.model, self_distill_path)
        self.self_distill_path = self_distill_path
        # E1 (devtools/read_cut.py): removes text-query -> image-key edges over a
        # prefix or suffix of layers, in the single pass or, on the two-pass path,
        # in the reading pass alone. None leaves every forward committed.
        self.read_cut = install_read_cut(self.model, read_cut)
        mode = resolve_conv_mode(self.model.config, pretrained=str(checkpoint))
        if mode != "plain":
            raise ValueError(f"likelihood scoring expects a plain caption checkpoint, got {mode}")
        conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
        self.data_args = _data_args_from_config(self.model.config)
        # Tokenize with an EOS terminal and drop it: with a newline terminal the
        # separator could merge into the caption's last token.
        self._tokenize_args = dataclasses.replace(self.data_args, plain_caption_terminal="eos")
        self.ignore_index = int(getattr(self.model.config, "ignore_index", -100))
        self.pad_id = int(
            self.processor.tokenizer.pad_token_id
            if self.processor.tokenizer.pad_token_id is not None
            else self.processor.tokenizer.eos_token_id
        )
        self.max_batch_tokens = max_batch_tokens
        # The text-only forward returns logits for every position, so it batches fewer.
        self.max_text_batch_tokens = 2048
        self.dtype = "bf16" if bf16 else "fp32"
        self._ids: dict[str, tuple[list[int], list[int]]] = {}
        self._text_ids: dict[str, tuple[list[int], list[int]]] = {}
        self.validation: dict[str, Any] | None = None
        self.failure_dir = failure_dir

    @property
    def device(self) -> torch.device:
        return self.model.device

    def text_inputs(self, text: str) -> tuple[list[int], list[int]]:
        """(input ids without the terminal, labels) of `text` under the plain template."""
        if text not in self._ids:
            from vlm.data.dataset import preprocess

            sources = [
                [
                    {"from": "human", "value": self.data_args.image_token},
                    {"from": "gpt", "value": text},
                ]
            ]
            encoded = preprocess(sources, self.processor.tokenizer, self._tokenize_args, True)
            ids = encoded["input_ids"][0].tolist()
            labels = encoded["labels"][0].tolist()
            if ids[0] != self.data_args.image_token_index:
                raise ValueError(f"plain layout must start with the image token, got {ids[:3]}")
            if ids[-1] != self.processor.tokenizer.eos_token_id:
                raise ValueError("expected the EOS terminal the tokenizer arguments asked for")
            ids, labels = ids[:-1], labels[:-1]
            if not any(label != self.ignore_index for label in labels):
                raise ValueError(f"text {text!r} has no scored tokens")
            self._ids[text] = (ids, labels)
        return self._ids[text]

    def text_only_inputs(self, text: str) -> tuple[list[int], list[int]]:
        """(input ids, labels) of `text` with no image: the plain template without its
        image token, the first text token unscored (nothing before it to predict it)."""
        if text not in self._text_ids:
            ids, labels = self.text_inputs(text)
            ids, labels = ids[1:], list(labels[1:])
            first = next(i for i, label in enumerate(labels) if label != self.ignore_index)
            labels[first] = self.ignore_index
            self._text_ids[text] = (ids, labels)
        return self._text_ids[text]

    def encode(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor | None]:
        """One image's spliceable features (and its 2D positions on the native path)."""
        from vlm.inference.eval import prepare_media_inputs

        media = prepare_media_inputs(self.model, self.processor, [image], [], self.data_args)
        with torch.inference_mode():
            if self.model.model.vision_model is None:
                features = self.model.encode_raw_patches(
                    media["images"], media["image_position_ids"]
                )
                return features[0], media["image_position_ids"][0]
            features, _ = self.model.encode_images(
                media["images"], media.get("pixel_attention_mask"), media.get("spatial_shapes")
            )
        return features[0], None

    def _batch(self, features: torch.Tensor, positions: torch.Tensor | None, texts: Sequence[str]):
        from attention_bridge_common import PreparedBackboneBatch

        rows = [self.text_inputs(text) for text in texts]
        length = max(len(ids) for ids, _ in rows)
        input_ids = torch.full((len(rows), length), self.pad_id, dtype=torch.long)
        labels = torch.full_like(input_ids, self.ignore_index)
        attention = torch.zeros_like(input_ids, dtype=torch.bool)
        for row, (ids, row_labels) in enumerate(rows):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            labels[row, : len(ids)] = torch.tensor(row_labels)
            attention[row, : len(ids)] = True
        input_ids, labels, attention = (x.to(self.device) for x in (input_ids, labels, attention))
        (
            _,
            _,
            spliced_attention,
            _,
            inputs_embeds,
            spliced_labels,
            image_block_ids,
            _,
            _,
        ) = self.model.prepare_inputs_labels_for_multimodal(
            input_ids,
            None,
            attention,
            None,
            labels,
            [features] * len(rows),
            None,
            with_image_block_ids=True,
        )
        return PreparedBackboneBatch(
            inputs_embeds=inputs_embeds,
            attention_mask=spliced_attention,
            labels=spliced_labels,
            image_block_ids=image_block_ids,
            image_position_ids=None if positions is None else [positions] * len(rows),
        )

    @torch.inference_mode()
    def _score_batch(
        self, features: torch.Tensor, positions: torch.Tensor | None, texts: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        from attention_bridge_common import run_prepared_backbone

        batch = self._batch(features, positions, texts)
        hidden = run_prepared_backbone(self.model, batch).last_hidden_state
        assert batch.labels is not None
        shifted = F.pad(batch.labels, (0, 1), value=self.ignore_index)[..., 1:]
        valid = shifted.ne(self.ignore_index) & batch.valid_mask
        rows, cols = valid.nonzero(as_tuple=True)
        targets = shifted[rows, cols]
        logprobs = torch.empty(len(targets), device=self.device, dtype=torch.float32)
        for start in range(0, len(targets), 1024):
            stop = min(start + 1024, len(targets))
            logits = self.model.lm_head(hidden[rows[start:stop], cols[start:stop]]).float()
            logprobs[start:stop] = (
                logits.log_softmax(-1).gather(-1, targets[start:stop, None]).squeeze(-1)
            )
        sums = torch.zeros(len(texts), device=self.device).index_add_(0, rows, logprobs)
        counts = torch.zeros(len(texts), device=self.device).index_add_(
            0, rows, torch.ones_like(logprobs)
        )
        # nonzero() is row-major, so each row's first target is its first scored token
        # and the one just before the next row's first target is its last.
        index = torch.arange(len(texts), device=self.device)
        first = logprobs[torch.searchsorted(rows, index)]
        last = logprobs[torch.searchsorted(rows, index, right=True) - 1]
        return (
            sums.cpu().numpy().astype(np.float64),
            counts.cpu().numpy().astype(np.int64),
            first.cpu().numpy().astype(np.float64),
            last.cpu().numpy().astype(np.float64),
        )

    def score(
        self, image: Image.Image, texts: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(sum log-prob, scored token count, log-prob of the first scored token, log-prob
        of the last scored token) of every text given the image.

        A batch holds only texts of one token length, so no row is padded and each text
        scores exactly as it does alone. The splice left-pads, which moves a padded
        row's RoPE positions and SDPA's key set; in bf16 that is noise of about 1e-3 on
        the hidden states, but a routed checkpoint's annealed gates (temperature 0.05)
        turn it into flipped keep decisions, which moved SMA-61's routed scores by
        0.02-0.05 nats per token and failed the parity check below."""
        features, positions = self.encode(image)
        by_length: dict[int, list[int]] = {}
        for index, text in enumerate(texts):
            by_length.setdefault(len(self.text_inputs(text)[0]), []).append(index)
        sums = np.zeros(len(texts), dtype=np.float64)
        counts = np.zeros(len(texts), dtype=np.int64)
        firsts = np.zeros(len(texts), dtype=np.float64)
        lasts = np.zeros(len(texts), dtype=np.float64)
        for length, indices in by_length.items():
            chunk = max(1, self.max_batch_tokens // (int(features.shape[0]) + length))
            for start in range(0, len(indices), chunk):
                rows = indices[start : start + chunk]
                s, c, f, z = self._score_batch(features, positions, [texts[i] for i in rows])
                sums[rows], counts[rows], firsts[rows], lasts[rows] = s, c, f, z
        result = sums, counts, firsts, lasts
        if self.validation is None:
            if self.read_cut is None:
                self._validate(image, texts[-1], result[0][-1], int(result[1][-1]))
            else:
                # A read cut reaches the two sides of the check unevenly: a
                # single-pass cut lives in the prepared-batch helper, a reading-pass
                # cut inside the model's own forward. Both sides therefore run with
                # the cut disarmed, on the committed path.
                with self.read_cut.disarmed():
                    plain, count, _, _ = self._score_batch(features, positions, [texts[-1]])
                    self._validate(image, texts[-1], float(plain[-1]), int(count[-1]))
        return result

    @torch.inference_mode()
    def score_text(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(sum log-prob, scored token count, log-prob of the last scored token) of every
        text after its first token, given no image, through the model's own text-only
        forward."""
        rows = [self.text_only_inputs(text) for text in texts]
        chunk = max(1, self.max_text_batch_tokens // max(len(ids) for ids, _ in rows))
        sums = np.zeros(len(rows), dtype=np.float64)
        counts = np.zeros(len(rows), dtype=np.int64)
        lasts = np.zeros(len(rows), dtype=np.float64)
        for start in range(0, len(rows), chunk):
            batch = rows[start : start + chunk]
            length = max(len(ids) for ids, _ in batch)
            input_ids = torch.full((len(batch), length), self.pad_id, dtype=torch.long)
            labels = torch.full_like(input_ids, self.ignore_index)
            attention = torch.zeros_like(input_ids)
            for row, (ids, row_labels) in enumerate(batch):
                input_ids[row, : len(ids)] = torch.tensor(ids)
                labels[row, : len(ids)] = torch.tensor(row_labels)
                attention[row, : len(ids)] = 1
            input_ids, labels, attention = (
                x.to(self.device) for x in (input_ids, labels, attention)
            )
            logits = self.model(
                input_ids=input_ids, attention_mask=attention, use_cache=False, return_dict=True
            ).logits
            shifted = F.pad(labels, (0, 1), value=self.ignore_index)[..., 1:]
            valid = shifted.ne(self.ignore_index)
            picked, cols = valid.nonzero(as_tuple=True)
            logprobs = (
                logits[picked, cols]
                .float()
                .log_softmax(-1)
                .gather(-1, shifted[picked, cols, None])
                .squeeze(-1)
            )
            sums[start : start + len(batch)] = (
                torch.zeros(len(batch), device=self.device)
                .index_add_(0, picked, logprobs)
                .cpu()
                .numpy()
            )
            counts[start : start + len(batch)] = valid.sum(-1).cpu().numpy()
            # nonzero() is row-major: each row's last target sits just before the next row's.
            index = torch.arange(len(batch), device=self.device)
            last = logprobs[torch.searchsorted(picked, index, right=True) - 1]
            lasts[start : start + len(batch)] = last.cpu().numpy()
        return sums, counts, lasts

    @torch.inference_mode()
    def _validate(self, image: Image.Image, text: str, batched: float, count: int) -> None:
        """The batched score of one text must equal the model's own loss on it alone."""
        from vlm.inference.eval import prepare_media_inputs

        ids, labels = self.text_inputs(text)
        media = prepare_media_inputs(self.model, self.processor, [image], [], self.data_args)
        input_ids = torch.tensor([ids], device=self.device)
        loss = self.model(
            input_ids=input_ids,
            labels=torch.tensor([labels], device=self.device),
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            return_dict=True,
            **media,
        ).loss.item()
        mine = float(-batched / count)
        self.validation = {"text": text, "model_loss": loss, "scorer_mean_nll": mine}
        print(f"validation: model loss {loss:.5f} batched scorer {mine:.5f}", flush=True)
        tolerance = parity_tolerance(loss)
        if abs(loss - mine) > tolerance:
            if self.failure_dir is not None:
                write_summary(
                    self.failure_dir / PARITY_FAILURE,
                    {
                        **self.validation,
                        "scored_tokens": count,
                        "abs_difference": abs(loss - mine),
                        "tolerance": tolerance,
                        "check": "abs(model_loss - scorer_mean_nll) <= 0.02 + 0.01 * abs(model_loss)",
                        "checkpoint": str(self.checkpoint.resolve()),
                        "dtype": self.dtype,
                    },
                )
            raise RuntimeError(f"batched scorer disagrees with the model loss: {self.validation}")

    def provenance(self) -> dict[str, Any]:
        return {
            "checkpoint": str(self.checkpoint.resolve()),
            "config_sha256": sha256_file(self.checkpoint / "config.json"),
            "dtype": self.dtype,
            "plain_caption_terminal": str(self.data_args.plain_caption_terminal),
            "plain_caption_read_token": bool(self.data_args.plain_caption_read_token),
            "self_distill_path": self.self_distill_path,
            "read_cut": None if self.read_cut is None else self.read_cut.describe(),
            "validation": self.validation,
        }


# ---------------------------------------------------------------------------
# Resumable per-item output
# ---------------------------------------------------------------------------


class RowSink:
    """Rows already written, by key; a row without `required` (written before that field
    existed) is not done, so a rerun scores it again and appends the full row."""

    def __init__(self, path: Path, required: str = "key"):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if required in row:
                        self.done[row["key"]] = row
        self._handle = path.open("a")

    def write(self, row: dict[str, Any]) -> None:
        self._handle.write(json.dumps(row) + "\n")
        self._handle.flush()
        self.done[row["key"]] = row

    def close(self) -> None:
        self._handle.close()


def write_summary(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as handle:
        return handle.convert("RGB")


def gray_like(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, GRAY)


def load_image(item: tuple[Path | None, Sequence[str]]) -> tuple[Image.Image | None, Sequence[str]]:
    """An item's image (None for none) and texts, read ahead of scoring."""
    path, texts = item
    return (None if path is None else open_rgb(path)), texts


def score_image(
    scorer: CaptionScorer, item: tuple[Image.Image | None, Sequence[str]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
    """(log-probs, token counts, first-token log-probs, last-token log-probs, the
    scorer's validation) of the texts given the image, or given the 224-pixel gray image
    (the class prior) when there is none."""
    image, texts = item
    if image is None:
        image = Image.new("RGB", (224, 224), GRAY)
    logp, tokens, first, last = scorer.score(image, texts)
    return logp, tokens, first, last, scorer.validation


def score_text_only(
    scorer: CaptionScorer, item: tuple[None, Sequence[str]]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
    """(log-probs after the first token, their token counts, the scorer's validation)
    of the texts given no image."""
    _, texts = item
    logp, tokens, _ = scorer.score_text(texts)
    return logp, tokens, scorer.validation


def period_tails(
    scorer: CaptionScorer, item: tuple[None, Sequence[str]]
) -> tuple[list[bool], dict[str, Any] | None]:
    """Whether each text ends in a period that is its own last scored token, i.e. the
    text without it tokenizes to the same ids minus that token (and the scorer's
    validation)."""
    _, texts = item
    tails = []
    for text in texts:
        ids, labels = scorer.text_inputs(text)
        cut = scorer.text_inputs(text[:-1])[0] if text.endswith(".") else None
        tails.append(cut == ids[:-1] and labels[-1] != scorer.ignore_index)
    return tails, scorer.validation


def score_conditions(
    scorer: CaptionScorer, item: tuple[Image.Image | None, Sequence[str]]
) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    """The texts' log-probs given the image (`image`, with `tokens`, the first token's
    `image_first` and the last token's `image_last`), given a gray image of its size
    (`gray`, `gray_last`), and given no image after the first token (`text`,
    `text_tokens`, `text_last`); and the scorer's validation."""
    image, texts = item
    assert image is not None
    with_image, tokens, first, last = scorer.score(image, texts)
    with_gray, _, _, gray_last = scorer.score(gray_like(image), texts)
    with_text, text_tokens, text_last = scorer.score_text(texts)
    scores = {
        "image": with_image,
        "tokens": tokens,
        "image_first": first,
        "image_last": last,
        "gray": with_gray,
        "gray_last": gray_last,
        "text": with_text,
        "text_tokens": text_tokens,
        "text_last": text_last,
    }
    return scores, scorer.validation


def without_period(logp: np.ndarray, last: np.ndarray, texts: Sequence[str]) -> np.ndarray:
    """The log-probs of `texts` without their sentence end: a text that ends in a period
    loses its last scored token, which carries the period (on its own in most texts,
    merged as `..`, ` .` or `".` in a few), and any other text keeps its score."""
    ends = np.asarray([text.endswith(".") for text in texts])
    return np.asarray(logp) - np.where(ends, np.asarray(last), 0.0)


def scorer_provenance(scorer: CaptionScorer, _item: None) -> dict[str, Any]:
    return scorer.provenance()


class ScorerPool(ItemPool):
    """CaptionScorer processes, keeping the validation of the first scored item: the one
    a single process checks on its first `score` call."""

    def __init__(
        self,
        checkpoint: Path,
        bf16: bool,
        workers: int,
        failure_dir: Path | None = None,
        self_distill_path: str = "single",
        read_cut: str | None = None,
    ):
        super().__init__(
            CaptionScorer,
            (checkpoint, bf16, MAX_BATCH_TOKENS, failure_dir, self_distill_path, read_cut),
            workers,
        )
        self.validation: dict[str, Any] | None = None

    def scored(self, results: Any) -> Any:
        for item, result in results:
            if self.validation is None:
                self.validation = result[-1]
            yield item, result[:-1]

    def provenance(self) -> dict[str, Any]:
        ((_, provenance),) = self.map(scorer_provenance, [None])
        return {**provenance, "validation": self.validation}


def _progress(task: str, done: int, total: int, start: float) -> None:
    if done % 50 == 0 or done == total:
        print(f"[{task}] {done}/{total} ({time.time() - start:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# POPE statements
# ---------------------------------------------------------------------------


# Each image-, gray- and text-referenced score again without the sentence end (--period-free).
POPE_NO_PERIOD = ("llr_no_period", "logp_image_no_period", "llr_text_no_period")


def run_pope(
    scorer: ScorerPool, set_dir: Path, output_dir: Path, limit: int, period_free: bool = False
) -> dict:
    from eval_stats import clustered_auroc

    manifest = json.loads((set_dir / "manifest.json").read_text())
    samples = manifest["samples"]
    by_image: dict[str, list[dict]] = {}
    for sample in samples:
        by_image.setdefault(sample["image_key"], []).append(sample)
    images = sorted(by_image)[: limit or None]
    sink = RowSink(
        output_dir / "pope.jsonl", required="llr_text_no_period" if period_free else "llr_text"
    )
    start = time.time()
    pending = {key: [s for s in by_image[key] if s["key"] not in sink.done] for key in images}
    statements = {key: sorted({s["object"] for s in pending[key]}) for key in images}
    work = [
        (
            set_dir / pending[key][0]["image"],
            [POPE_TEMPLATE.format(article=article(o), object=o) for o in statements[key]],
        )
        for key in images
        if pending[key]
    ]
    results = iter(scorer.scored(scorer.map(score_conditions, work, load_image)))
    for count, image_key in enumerate(images, 1):
        items = pending[image_key]
        if items:
            _, (scores,) = next(results)
            texts = [
                POPE_TEMPLATE.format(article=article(o), object=o) for o in statements[image_key]
            ]
            bare = {
                name: without_period(scores[name], scores[f"{name}_last"], texts)
                for name in ("image", "gray", "text")
            }
            for item in items:
                i = statements[image_key].index(item["object"])
                a, b = float(scores["image"][i]), float(scores["gray"][i])
                # The image term over the tokens the text-only term covers.
                tail = a - float(scores["image_first"][i])
                text = float(scores["text"][i])
                row = {
                    "key": item["key"],
                    "image_key": image_key,
                    "split": item["split"],
                    "object": item["object"],
                    "label": int(item["label"]),
                    "logp_image": a,
                    "logp_gray": b,
                    "llr": a - b,
                    "tokens": int(scores["tokens"][i]),
                    "logp_image_tail": tail,
                    "logp_text": text,
                    "llr_text": tail - text,
                    "tokens_text": int(scores["text_tokens"][i]),
                }
                if period_free:
                    bare_image = float(bare["image"][i])
                    row["logp_image_no_period"] = bare_image
                    row["llr_no_period"] = bare_image - float(bare["gray"][i])
                    row["llr_text_no_period"] = (
                        bare_image - float(scores["image_first"][i]) - float(bare["text"][i])
                    )
                sink.write(row)
        _progress("pope", count, len(images), start)
    sink.close()
    rows = [sink.done[s["key"]] for s in samples if s["key"] in sink.done]
    summary: dict[str, Any] = {}
    for split in sorted({r["split"] for r in rows}) + ["all"]:
        chosen = [r for r in rows if split in ("all", r["split"])]
        labels = np.asarray([r["label"] for r in chosen])
        clusters = [r["image_key"] for r in chosen]
        summary[split] = {
            "auroc_llr": clustered_auroc(np.asarray([r["llr"] for r in chosen]), labels, clusters),
            "auroc_logp_image": clustered_auroc(
                np.asarray([r["logp_image"] for r in chosen]), labels, clusters
            ),
            "auroc_llr_text": clustered_auroc(
                np.asarray([r["llr_text"] for r in chosen]), labels, clusters
            ),
        }
        if period_free:
            for field in POPE_NO_PERIOD:
                summary[split][f"auroc_{field}"] = clustered_auroc(
                    np.asarray([r[field] for r in chosen]), labels, clusters
                )
    return {
        "task": "pope",
        "template": POPE_TEMPLATE,
        "primary": "auroc_llr per split (adversarial is the hardest)",
        "co_primary": "auroc_logp_image and auroc_llr_text (no gray reference) per split",
        "set": {
            "dir": str(set_dir.resolve()),
            "manifest_sha256": sha256_file(set_dir / "manifest.json"),
        },
        "n_items": len(rows),
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# SugarCrepe
# ---------------------------------------------------------------------------


def run_sugarcrepe(
    scorer: ScorerPool, set_dir: Path, output_dir: Path, limit: int, period_free: bool = False
) -> dict:
    from eval_stats import mean_bootstrap

    manifest = json.loads((set_dir / "manifest.json").read_text())
    samples = manifest["samples"]
    if limit:
        # Keep every subset represented in a smoke run.
        per_subset = max(1, limit // 7)
        seen: dict[str, int] = {}
        chosen = []
        for sample in samples:
            if seen.get(sample["subset"], 0) < per_subset:
                seen[sample["subset"]] = seen.get(sample["subset"], 0) + 1
                chosen.append(sample)
        samples = chosen
    sink = RowSink(
        output_dir / "sugarcrepe.jsonl",
        required="correct_no_period" if period_free else "correct_text_debiased",
    )
    start = time.time()
    work = [
        (set_dir / s["image"], [s["positive"], s["negative"]])
        for s in samples
        if s["key"] not in sink.done
    ]
    results = iter(scorer.scored(scorer.map(score_conditions, work, load_image)))
    for count, sample in enumerate(samples, 1):
        if sample["key"] not in sink.done:
            _, (scores,) = next(results)
            logp, tokens, prior, text = (
                scores["image"],
                scores["tokens"],
                scores["gray"],
                scores["text"],
            )
            tail = logp - scores["image_first"]
            row = {
                "key": sample["key"],
                "subset": sample["subset"],
                "logp_positive": float(logp[0]),
                "logp_negative": float(logp[1]),
                "prior_positive": float(prior[0]),
                "prior_negative": float(prior[1]),
                "tokens": tokens.tolist(),
                "correct": int(logp[0] > logp[1]),
                "correct_debiased": int(logp[0] - prior[0] > logp[1] - prior[1]),
                "tail_positive": float(tail[0]),
                "tail_negative": float(tail[1]),
                "text_positive": float(text[0]),
                "text_negative": float(text[1]),
                "tokens_text": scores["text_tokens"].tolist(),
                "correct_text_debiased": int(tail[0] - text[0] > tail[1] - text[1]),
            }
            if period_free:
                pair = [sample["positive"], sample["negative"]]
                bare, bare_prior, bare_text = (
                    without_period(scores[name], scores[f"{name}_last"], pair)
                    for name in ("image", "gray", "text")
                )
                bare_tail = bare - scores["image_first"]
                row["logp_positive_no_period"] = float(bare[0])
                row["logp_negative_no_period"] = float(bare[1])
                row["correct_no_period"] = int(bare[0] > bare[1])
                row["correct_debiased_no_period"] = int(
                    bare[0] - bare_prior[0] > bare[1] - bare_prior[1]
                )
                row["correct_text_debiased_no_period"] = int(
                    bare_tail[0] - bare_text[0] > bare_tail[1] - bare_text[1]
                )
            sink.write(row)
        _progress("sugarcrepe", count, len(samples), start)
    sink.close()
    rows = [sink.done[s["key"]] for s in samples]
    summary: dict[str, Any] = {}
    for subset in sorted({r["subset"] for r in rows}) + ["all"]:
        chosen = [r for r in rows if subset in ("all", r["subset"])]
        summary[subset] = {
            "accuracy": mean_bootstrap(np.asarray([r["correct"] for r in chosen])),
            "accuracy_debiased": mean_bootstrap(
                np.asarray([r["correct_debiased"] for r in chosen])
            ),
            "accuracy_text_debiased": mean_bootstrap(
                np.asarray([r["correct_text_debiased"] for r in chosen])
            ),
        }
        if period_free:
            for name in ("", "_debiased", "_text_debiased"):
                summary[subset][f"accuracy{name}_no_period"] = mean_bootstrap(
                    np.asarray([r[f"correct{name}_no_period"] for r in chosen])
                )
    # SugarCrepe reports the mean of its seven subsets as well as the pooled accuracy.
    subsets = [k for k in summary if k != "all"]
    summary["mean_of_subsets"] = float(np.mean([summary[k]["accuracy"]["value"] for k in subsets]))
    if period_free:
        summary["mean_of_subsets_no_period"] = float(
            np.mean([summary[k]["accuracy_no_period"]["value"] for k in subsets])
        )
    return {
        "task": "sugarcrepe",
        "primary": "accuracy (positive caption has the higher log-likelihood), per subset",
        "set": {
            "dir": str(set_dir.resolve()),
            "manifest_sha256": sha256_file(set_dir / "manifest.json"),
        },
        "n_items": len(rows),
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# ImageNet-100 (zero-shot here, nearest-centroid in geometry_eval.py)
# ---------------------------------------------------------------------------


def imagenet100_classes(root: Path) -> list[dict[str, Any]]:
    """Every tenth synset of the 1,000 sorted ImageNet-1k synsets, with its first name."""
    names = {}
    for line in (root / "LOC_synset_mapping.txt").read_text().splitlines():
        wnid, _, rest = line.partition(" ")
        names[wnid] = rest.split(",")[0].strip()
    wnids = sorted(names)
    if len(wnids) != 1000:
        raise ValueError(f"expected 1000 synsets in LOC_synset_mapping.txt, found {len(wnids)}")
    return [
        {"wnid": wnid, "name": names[wnid], "label": index}
        for index, wnid in enumerate(wnids[::10])
    ]


def imagenet100_val(root: Path, classes: list[dict], per_class: int) -> list[dict[str, Any]]:
    """The first `per_class` validation images (by file name) of each chosen class."""
    import csv

    wanted = {c["wnid"]: c["label"] for c in classes}
    by_class: dict[str, list[str]] = {}
    with (root / "LOC_val_solution.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            wnid = row["PredictionString"].split()[0]
            if wnid in wanted:
                by_class.setdefault(wnid, []).append(row["ImageId"])
    samples = []
    for wnid in sorted(by_class):
        for image_id in sorted(by_class[wnid])[:per_class]:
            samples.append(
                {
                    "key": image_id,
                    "image": f"ILSVRC/Data/CLS-LOC/val/{image_id}.JPEG",
                    "label": wanted[wnid],
                }
            )
    if len({s["label"] for s in samples}) != len(classes):
        raise ValueError("some ImageNet-100 classes have no validation images")
    return samples


def imagenet100_train(root: Path, classes: list[dict], per_class: int) -> list[dict[str, Any]]:
    """The first `per_class` training images (by file name) of each chosen class."""
    samples = []
    for c in classes:
        directory = root / "ILSVRC/Data/CLS-LOC/train" / c["wnid"]
        paths = sorted(directory.glob("*.JPEG"))
        if len(paths) < per_class:
            # Every class has at least 732; fewer means a subset (stage_imagenet100.py).
            raise ValueError(f"{directory} holds {len(paths)} images, fewer than {per_class}")
        for path in paths[:per_class]:
            samples.append(
                {
                    "key": path.stem,
                    "image": f"ILSVRC/Data/CLS-LOC/train/{c['wnid']}/{path.name}",
                    "label": c["label"],
                }
            )
    return samples


def run_imagenet_zeroshot(
    scorer: ScorerPool, root: Path, output_dir: Path, per_class: int, limit: int
) -> dict:
    from eval_stats import mean_bootstrap

    classes = imagenet100_classes(root)
    texts = [ZEROSHOT_TEMPLATE.format(article=article(c["name"]), name=c["name"]) for c in classes]
    samples = imagenet100_val(root, classes, per_class)
    if limit:
        samples = samples[:: max(1, len(samples) // limit)][:limit]
    # Without the period means the total minus the last scored token's log-prob.
    ((_, (tails,)),) = scorer.scored(scorer.map(period_tails, [(None, texts)], load_image))
    if not all(tails):
        bad = [text for text, tail in zip(texts, tails, strict=True) if not tail]
        raise ValueError(f"prompts whose closing period is not a token of its own: {bad}")
    # The class prior: every prompt given one gray image (224 px, the probe size).
    ((_, (prior, _, _, _)),) = scorer.scored(scorer.map(score_image, [(None, texts)], load_image))
    # And every prompt after its first token given no image.
    ((_, (text_prior, _)),) = scorer.scored(
        scorer.map(score_text_only, [(None, texts)], load_image)
    )
    sink = RowSink(output_dir / "imagenet100_zeroshot.jsonl", required="correct_no_period")
    start = time.time()
    work = [(root / s["image"], texts) for s in samples if s["key"] not in sink.done]
    results = iter(scorer.scored(scorer.map(score_image, work, load_image)))
    for count, sample in enumerate(samples, 1):
        if sample["key"] not in sink.done:
            _, (logp, _, first, last) = next(results)
            debiased = logp - prior
            text_debiased = logp - first - text_prior
            no_period = logp - last
            sink.write(
                {
                    "key": sample["key"],
                    "label": sample["label"],
                    "prediction": int(np.argmax(logp)),
                    "prediction_debiased": int(np.argmax(debiased)),
                    "correct": int(np.argmax(logp) == sample["label"]),
                    "correct_debiased": int(np.argmax(debiased) == sample["label"]),
                    "rank_of_true": int((logp > logp[sample["label"]]).sum()),
                    "prediction_text_debiased": int(np.argmax(text_debiased)),
                    "correct_text_debiased": int(np.argmax(text_debiased) == sample["label"]),
                    "prediction_no_period": int(np.argmax(no_period)),
                    "correct_no_period": int(np.argmax(no_period) == sample["label"]),
                }
            )
        _progress("imagenet100_zeroshot", count, len(samples), start)
    sink.close()
    rows = [sink.done[s["key"]] for s in samples]
    selection = json.dumps([c["wnid"] for c in classes] + [s["key"] for s in samples])
    return {
        "task": "imagenet100_zeroshot",
        "template": ZEROSHOT_TEMPLATE,
        "primary": "top-1 accuracy of the total caption log-likelihood over 100 class prompts",
        "classes": "every tenth of the sorted 1000 ImageNet-1k synsets",
        "selection_sha256": sha256_bytes(selection.encode()),
        "n_items": len(rows),
        "summary": {
            "top1": mean_bootstrap(np.asarray([r["correct"] for r in rows])),
            "top1_debiased": mean_bootstrap(np.asarray([r["correct_debiased"] for r in rows])),
            "top1_text_debiased": mean_bootstrap(
                np.asarray([r["correct_text_debiased"] for r in rows])
            ),
            "top1_no_period": mean_bootstrap(np.asarray([r["correct_no_period"] for r in rows])),
            "top5": float(np.mean([r["rank_of_true"] < 5 for r in rows])),
            "chance": 0.01,
        },
    }


# ---------------------------------------------------------------------------


def parse_tasks(value: str) -> list[str]:
    tasks = [t for t in value.split(",") if t]
    unknown = sorted(set(tasks) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks {unknown}; choose from {TASKS}")
    return tasks


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument(
        "--benchmarks", type=Path, default=Path(os.environ.get("VLM_BENCHMARKS", "."))
    )
    parser.add_argument("--imagenet", type=Path, default=Path(os.environ.get("VLM_IMAGENET", ".")))
    parser.add_argument("--zeroshot-per-class", type=int, default=10)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="a smoke run: POPE images, SugarCrepe pairs (spread over the subsets), ImageNet images",
    )
    parser.add_argument("--fp32", action="store_true", help="score in fp32 instead of bf16")
    parser.add_argument(
        "--self-distill-path",
        choices=("single", "two_pass"),
        default="single",
        help="score a self-distilled model's single pass (inference) or two-pass path",
    )
    add_read_cut_arguments(parser)
    parser.add_argument(
        "--period-free",
        action="store_true",
        help="also score POPE and SugarCrepe without each text's closing period "
        "(the *_no_period fields; ImageNet-100 always has them)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="scorer processes sharing the GPU (default $VLM_EVAL_WORKERS or 1)",
    )
    args = parser.parse_args(argv)
    tasks = parse_tasks(args.tasks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ScorerPool(
        args.checkpoint,
        not args.fp32,
        args.workers,
        args.output_dir,
        args.self_distill_path,
        args.read_cut,
    ) as scorer:
        run_tasks(scorer, tasks, args)


def run_tasks(scorer: ScorerPool, tasks: list[str], args: argparse.Namespace) -> None:
    for task in tasks:
        start = time.time()
        if task == "pope":
            result = run_pope(
                scorer,
                args.benchmarks / "pope-statements",
                args.output_dir,
                args.limit,
                args.period_free,
            )
        elif task == "sugarcrepe":
            result = run_sugarcrepe(
                scorer,
                args.benchmarks / "sugarcrepe",
                args.output_dir,
                args.limit,
                args.period_free,
            )
        else:
            result = run_imagenet_zeroshot(
                scorer, args.imagenet, args.output_dir, args.zeroshot_per_class, args.limit
            )
        result["scorer"] = scorer.provenance()
        result["limit"] = args.limit
        result["seconds"] = round(time.time() - start, 1)
        write_summary(args.output_dir / f"{task}.json", result)
        print(
            f"[{task}] done in {result['seconds']}s: {json.dumps(result['summary'])[:400]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
