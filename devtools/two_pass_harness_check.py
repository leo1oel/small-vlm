"""Check that every tier-A harness scores the same path as a committed COCO-1000 file.

For the first --limit COCO-1000 pairs, each harness that can score a reference caption
given its image is run on the checkpoint at --self-distill-path, and its per-image NLL
is compared with the committed paper_heldout_score.py rows of that path:

  coco1000     paper_heldout_score.score_sample (correct, shuffled and blank conditions)
  recap256     read_shock_score.score (image and gray conditions, caption[1:] + EOS plus
               the first token)
  likelihood   likelihood_suite.CaptionScorer.score (the image and the gray image; text
               tokens without the EOS terminal)
  generation   model.generate forced to the reference tokens, the NLL read from the raw
               logits of each decode step (CAPEval's generation route, KV cache included)

  python devtools/two_pass_harness_check.py <checkpoint> <committed coco1000.json[.gz]> \
      <output.json> [--self-distill-path two_pass] [--limit 50]

The report gives, per harness and condition, the token-weighted NLL of the pairs against
the committed one and the largest per-image difference in mean NLL. Run it on a GPU with
the SDPA math backend, as the COCO-1000 scorer runs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from caption_gradient_geometry import reference_inputs
from likelihood_suite import CaptionScorer
from paper_heldout_score import load_sample, score_sample
from read_shock_score import score as recap_score
from transformers import LogitsProcessor, LogitsProcessorList

from vlm.inference.eval import SELF_DISTILL_PATHS, prepare_media_inputs


class ForceTokens(LogitsProcessor):
    """Greedy decoding that emits the given tokens in order (scores only, logits kept)."""

    def __init__(self, tokens: list[int]):
        self.tokens = tokens
        self.step = 0

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        forced = torch.full_like(scores, float("-inf"))
        forced[:, self.tokens[self.step]] = 0.0
        self.step += 1
        return forced


def load_reference(path: Path) -> dict[str, dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    return {row["key"]: row for row in data["rows"]} | {"__meta__": data}


@torch.inference_mode()
def generation_nll(model: Any, processor: Any, image: Any, reference: str) -> np.ndarray:
    """Per-target NLL of the reference through model.generate's cached decoding."""
    input_ids, labels, data_args = reference_inputs(model, processor, reference)
    first = int(labels[0].ne(-100).nonzero()[0])
    targets = input_ids[0, first:].tolist()
    prompt = input_ids[:, :first]
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    out = model.generate(
        inputs=prompt,
        attention_mask=torch.ones_like(prompt),
        **media,
        max_new_tokens=len(targets),
        do_sample=False,
        logits_processor=LogitsProcessorList([ForceTokens(targets)]),
        return_dict_in_generate=True,
        output_logits=True,
        use_cache=True,
    )
    if out.sequences[0, -len(targets) :].tolist() != targets:
        raise RuntimeError("forced decoding did not emit the reference tokens")
    logits = torch.stack(out.logits, dim=1)[0].float()
    target = torch.tensor(targets, device=logits.device)
    return F.cross_entropy(logits, target, reduction="none").cpu().numpy()


def compare(mine: np.ndarray, theirs: np.ndarray, tokens: np.ndarray) -> dict[str, Any]:
    per_image = np.abs(mine / tokens - theirs / tokens)
    return {
        "nll": float(mine.sum() / tokens.sum()),
        "committed_nll": float(theirs.sum() / tokens.sum()),
        "difference": float((mine.sum() - theirs.sum()) / tokens.sum()),
        "max_abs_per_image": float(per_image.max()),
        "mean_abs_per_image": float(per_image.mean()),
        "n": len(tokens),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("committed", type=Path, help="paper_heldout_score.py output")
    parser.add_argument("output", type=Path)
    parser.add_argument("--self-distill-path", choices=SELF_DISTILL_PATHS, default="two_pass")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--coco1000", type=Path, default=None, help="default: $VLM_COCO1000")
    args = parser.parse_args()
    eval_dir = args.coco1000 or Path(os.environ["VLM_COCO1000"])
    committed = load_reference(args.committed)
    meta = committed.pop("__meta__")
    if meta.get("self_distill_path", "single") != args.self_distill_path:
        raise ValueError(
            f"{args.committed} scored the {meta.get('self_distill_path')} path, "
            f"not {args.self_distill_path}"
        )
    manifest = json.loads((eval_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.limit]

    scorer = CaptionScorer(args.checkpoint, bf16=True, self_distill_path=args.self_distill_path)
    model, processor = scorer.model, scorer.processor
    state = {"model": model, "processor": processor, "router": None}
    eos = processor.tokenizer.eos_token_id
    columns: dict[str, list[float]] = {}

    def add(name: str, value: float) -> None:
        columns.setdefault(name, []).append(float(value))

    start = time.time()
    for index, sample in enumerate(samples):
        item = load_sample(
            {
                "key": sample["key"],
                "reference": sample["reference"],
                "image": eval_dir / sample["image"],
                "donor_image": eval_dir / manifest["samples"][sample["donor_index"]]["image"],
                "validate": index == 0,
            }
        )
        row = committed[sample["key"]]
        image, _, blank = item["images"]
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            scored = score_sample(state, item)["scored"]
            targets = scored[0][0]
            if len(targets) != row["target_tokens"] or targets[-1] != eos:
                raise RuntimeError(f"{sample['key']}: targets differ from the committed row")
            for condition, (_, losses) in zip(
                ("correct", "shuffled", "blank"), scored, strict=True
            ):
                add(f"coco1000/{condition}", np.sum(losses))
                add(f"committed/{condition}", row[f"{condition}_nll_sum"])
                add(
                    f"committed/{condition}_caption",
                    row[f"{condition}_nll_sum"] - row[f"{condition}_eos_nll"],
                )
            add("tokens", len(targets))
            # ReCap-256's scorer: caption[1:] + EOS, plus the first caption token apart.
            ids = targets
            for condition, picture in (("correct", image), ("blank", blank)):
                media = prepare_media_inputs(model, processor, [picture], [], scorer.data_args)
                nll, first = recap_score(model, ids, media, scorer.data_args.image_token_index)
                add(f"recap256/{condition}", nll + first)
            # The likelihood suite: text tokens, no terminal.
            for condition, picture in (("correct", image), ("blank", blank)):
                logp, count, _, _ = scorer.score(picture, [sample["reference"]])
                if int(count[0]) != len(targets) - 1:
                    raise RuntimeError(f"{sample['key']}: likelihood scored {count[0]} tokens")
                add(f"likelihood/{condition}_caption", -logp[0])
            losses = generation_nll(model, processor, image, sample["reference"])
            add("generation/correct", float(losses.sum()))
        print(
            f"[{index + 1}/{len(samples)}] {sample['key']} ({time.time() - start:.0f}s)", flush=True
        )

    data = {name: np.asarray(values) for name, values in columns.items()}
    tokens = data["tokens"]
    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "committed": str(args.committed.resolve()),
        "self_distill_path": args.self_distill_path,
        "limit": args.limit,
        "parity_validation": scorer.validation,
        "harnesses": {},
    }
    for name in sorted(data):
        if name in ("tokens",) or name.startswith("committed/"):
            continue
        harness, condition = name.split("/")
        caption_only = condition.endswith("_caption")
        reference = data[f"committed/{condition}"]
        report["harnesses"][name] = compare(
            data[name], reference, tokens - 1 if caption_only else tokens
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["harnesses"], indent=2), flush=True)


if __name__ == "__main__":
    main()
