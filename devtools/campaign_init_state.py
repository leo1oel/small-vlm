"""Assemble a ``model.init_state`` for the N2 cross-wiring arms from two trained runs.

N2 asks which side of the native model is the bottleneck: (a) does N-dist's
caption-trained language model read X-sig's tower well, and (b) does X-sig's language
model read N-dist's caption-trained image rows well? Each arm is an external-tower model
whose language model and tower come from different finished Phase-1a runs, joined by a
fresh connector (optionally PORTAL-initialized afterwards by devtools/portal_init.py):

  n2a  architecture of X-sig (SigLIP2 tower + MLP connector + Qwen3):
         tower           <- the X-sig checkpoint's model.vision_model.*
         language model  <- the N-dist checkpoint's text weights (embeddings, every
                            layer's text attention, FFN and norms, final norm, lm_head);
                            its visual Q/K/V/O siblings and patch stem are dropped
  n2b  architecture of X-none (an ARM-E tower + MLP connector + Qwen3):
         tower           <- N-dist's native backbone: its patch stem as the tower stem,
                            every decoder layer (text and visual siblings) and its
                            final norm; the 1152-wide readout from N-dist's Stage-1
                            checkpoint (Stage-2 never trains it)
         language model  <- the X-sig checkpoint's language model

The connector is left out, so it keeps its fresh initialization. Run it where a few GB of
memory are free (two checkpoints are read), e.g. on a CPU job:

  devtools/campaign_init_state.py n2a --lm <n-dist ckpt> --tower <x-sig ckpt> --out <file>
  devtools/campaign_init_state.py n2b --native <n-dist ckpt> --stage1 <its Stage-1 ckpt> \\
      --lm <x-sig ckpt> --out <file>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

TOWER = "model.vision_model."
CONNECTOR = "model.connector."
STUDENT = "model.vision_model.student."


def weights(checkpoint: str | Path) -> dict:
    path = Path(checkpoint) / "model.safetensors"
    if not path.is_file():
        raise SystemExit(f"{checkpoint} has no model.safetensors")
    return load_file(str(path))


def language_model(state: dict) -> dict:
    """The plain language model: everything outside the tower and the connector, minus
    the native-only visual siblings and readout heads."""
    return {
        name: tensor
        for name, tensor in state.items()
        if not name.startswith((TOWER, CONNECTOR))
        and ".proj_visual." not in name
        and ".mlp_visual." not in name
        and ".norm_visual." not in name
        and not name.startswith(("continued_distill_", "visual_distill_head"))
    }


def n2a(native_lm: dict, sig: dict) -> dict:
    lm = language_model(native_lm)
    expected = language_model(sig)
    missing = sorted(set(expected) - set(lm))
    if missing:
        raise SystemExit(
            f"the native checkpoint lacks {len(missing)} language-model tensors, e.g. {missing[:5]}"
        )
    tower = {name: tensor for name, tensor in sig.items() if name.startswith(TOWER)}
    if not tower:
        raise SystemExit("the X-sig checkpoint has no model.vision_model.* tower")
    return {**tower, **{name: lm[name] for name in expected}}


def n2b(native: dict, stage1: dict, sig: dict) -> dict:
    tower = {}
    for name, tensor in native.items():
        if name.startswith("model.connector.projection_layer."):
            tower[
                STUDENT
                + "patch_projection."
                + name.removeprefix("model.connector.projection_layer.")
            ] = tensor
        elif name.startswith(("model.layers.", "model.norm.")):
            tower[STUDENT + name] = tensor
    if not any(".proj_visual." in name for name in tower):
        raise SystemExit(
            "the native checkpoint has no visual Q/K/V/O: is it an ARM-E (N-dist) run?"
        )
    readout = {
        f"{STUDENT}{name}": tensor
        for name, tensor in stage1.items()
        if name.startswith("distill_projection.")
    }
    if len(readout) != 2:
        raise SystemExit("the Stage-1 checkpoint lacks distill_projection.weight/bias")
    lm = language_model(sig)
    return {**tower, **readout, **lm}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="arm", required=True)
    p = sub.add_parser("n2a", help="X-sig's tower, N-dist's language model")
    p.add_argument("--lm", required=True, help="the N-dist checkpoint")
    p.add_argument("--tower", required=True, help="the X-sig checkpoint")
    p.add_argument("--out", required=True)
    p = sub.add_parser("n2b", help="N-dist's backbone as the tower, X-sig's language model")
    p.add_argument("--native", required=True, help="the N-dist checkpoint")
    p.add_argument(
        "--stage1", required=True, help="the Stage-1 checkpoint N-dist was transplanted from"
    )
    p.add_argument("--lm", required=True, help="the X-sig checkpoint")
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.arm == "n2a":
        state = n2a(weights(args.lm), weights(args.tower))
        sources = {"language_model": args.lm, "tower": args.tower}
    else:
        state = n2b(weights(args.native), weights(args.stage1), weights(args.lm))
        sources = {"tower": args.native, "readout": args.stage1, "language_model": args.lm}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.contiguous() for name, tensor in state.items()}, str(out))
    out.with_suffix(".json").write_text(
        json.dumps({"arm": args.arm, "sources": sources, "tensors": len(state)}, indent=2) + "\n"
    )
    print(f"{args.arm}: {len(state)} tensors -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
