"""C1: split the self-distilled two-pass path's three changes, in its second pass only.

The two-pass path (Arm S, ``self_distill_two_pass_embeds`` and ``plain_reader_pass``)
changes three things against the single pass at once: the image is fully encoded before
text reads it, the encoded image rows are processed again by the language layers below
any boundary, and those rows run on the text weights. Each split below changes only the
second pass; the first pass, the splice and the scorers stay as committed.

Conditions (``SPLITS``; zero-based layers, boundary b = 14 by default, depth D = 28):

  full            the committed two-pass path (the probe is installed and does nothing)
  a               text-query -> image-key edges removed in layers [0, b), so text reads
                  the image only in layers b+1..D; image rows unchanged; the attention
                  sink at sequence position 0 (an image row) stays attendable
  a-sink-cut      a, with the sink column cut too
  b0              a's text side; before layer b+1 every image row except the sink is
                  replaced by its pass-1 final row (final-norm space), rescaled to the
                  RMS of the row it replaces, so no image row passed layers 1..b
  b0.5            b0 with a per-channel affine standardization instead of the RMS
                  rescale: each dimension's mean and std moved to those of the second
                  pass's layer-b image rows (fitted, two_pass_split_fit.py)
  b1              b0 with an affine ridge map into the second pass's layer-b image-row
                  space instead (fitted, two_pass_split_fit.py)
  c               second-pass image rows on the image-specific Q/K/V/O (the visual
                  experts), attending to every row of their image, at the first pass's
                  positions (its 2D image RoPE); text side unchanged
  c-1d-rope       c with the second pass's 1D positions for the image rows
  cut-all         text-query -> image-key edges removed in every layer, sink kept
  cut-all-sink-cut  cut-all with the sink column cut too (no image dependence left
                  except through the first target, which the last image row predicts)

``SecondPassSplit(model, name, ...).install()`` sets ``model._second_pass_intervention``,
which ``plain_reader_pass`` enters once per second pass with image rows; text-only passes
and decode steps (no image rows) are left plain. The first pass's final-norm rows (and
its MRoPE positions, for c) are captured by a forward hook on the backbone's final norm
outside the second pass. Masks are replaced per attention call by a forward pre-hook, so
the cut holds whether the caller passes a 4D mask (run_prepared_backbone) or lets SDPA
run causal (the model forward); the mask hook runs first among the attention's pre-hooks,
so a probe hooked there earlier (the image-message DLA's capture) reads the cut mask. The
B insertion is a forward pre-hook on layer b.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

SINK = 0  # sequence position of the second pass's attention sink (the first image row)
DEFAULT_BOUNDARY = 14


@dataclass(frozen=True)
class Split:
    """One C1 condition: a text->image cut ("none", "prefix" = layers [0, b), "all"),
    whether the sink column stays attendable, the image-row insertion at layer b, and
    whether image rows get the single pass's handling (visual experts, bidirectional
    image attention, and with ``image_rope`` the first pass's positions)."""

    cut: str = "none"
    keep_sink: bool = True
    insert: str | None = None  # "scaled" (b0), "standardized" (b0.5), "ridge" (b1)
    image_handling: bool = False
    image_rope: bool = True


SPLITS: dict[str, Split] = {
    "full": Split(),
    "a": Split(cut="prefix"),
    "a-sink-cut": Split(cut="prefix", keep_sink=False),
    "b0": Split(cut="prefix", insert="scaled"),
    "b0.5": Split(cut="prefix", insert="standardized"),
    "b1": Split(cut="prefix", insert="ridge"),
    "c": Split(image_handling=True),
    "c-1d-rope": Split(image_handling=True, image_rope=False),
    "cut-all": Split(cut="all"),
    "cut-all-sink-cut": Split(cut="all", keep_sink=False),
}


def rms(rows: Tensor) -> Tensor:
    return rows.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def insert_rows(kind: str, source: Tensor, target: Tensor, maps: dict[str, Any] | None) -> Tensor:
    """The rows b0 / b0.5 / b1 put in place of ``target`` (fp32, (n, H) each)."""
    if kind == "scaled":
        return source * (rms(target) / rms(source))
    if maps is None:
        raise ValueError(f"insertion {kind!r} needs fitted maps (two_pass_split_fit.py)")
    if kind == "standardized":
        s = maps["standardize"]
        return (source - s["source_mean"]) / s["source_std"] * s["target_std"] + s["target_mean"]
    if kind == "ridge":
        weight = maps["ridge"]
        return source @ weight[:-1] + weight[-1]
    raise ValueError(f"unknown insertion {kind!r}")


def load_maps(path: Path | None, device: torch.device) -> dict[str, Any] | None:
    if path is None:
        return None
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "boundary": int(raw["boundary"]),
        "standardize": {
            k: v.to(device=device, dtype=torch.float32) for k, v in raw["standardize"].items()
        },
        "ridge": raw["ridge"].to(device=device, dtype=torch.float32),
    }


def mask_hook(layer: Any, edit: Callable[[Tensor], Tensor]) -> Any:
    """Edit one attention call's allowed (query, key) edges, whatever carries them.

    Registered prepended on ``layer.self_attn``, so a probe hooked there earlier
    reads the edited mask. The call's mask (a 4D mask, or None where SDPA runs
    causal) becomes a 4D bool mask with ``edit`` applied. Shared with E1's
    reading-pass cut (devtools/read_cut.py).
    """

    def hook(_module: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        if hidden is None:
            raise RuntimeError("attention call without hidden states")
        batch, length = int(hidden.shape[0]), int(hidden.shape[1])
        if "attention_mask" in kwargs or len(args) < 3:
            mask = kwargs.get("attention_mask")
            kwargs["attention_mask"] = edit(_bool_mask(mask, batch, length, hidden.device))
        else:
            args = (
                *args[:2],
                edit(_bool_mask(args[2], batch, length, hidden.device)),
                *args[3:],
            )
        return args, kwargs

    return layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True, prepend=True)


def _bool_mask(mask: Tensor | None, batch: int, length: int, device: torch.device) -> Tensor:
    """The allowed (query, key) edges of one attention call as a [B or 1, 1, L, L] bool."""
    if mask is None:
        causal = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        return causal[None, None]
    if mask.dim() != 4:
        raise ValueError(f"expected a 4D attention mask, got {tuple(mask.shape)}")
    mask = mask[..., :length]
    if mask.dtype != torch.bool:
        mask = mask > torch.finfo(mask.dtype).min / 2
    return mask


class SecondPassSplit:
    """Installs one C1 condition on a self-distilled model (see the module docstring).

    ``recorder(source, target)``, if given, sees the non-sink image rows at layer b of
    every second pass: the first pass's final-norm rows and the second pass's own rows
    entering layer b (before any insertion), both fp32 (n, H); the map fit uses it.
    """

    def __init__(
        self,
        model: Any,
        name: str,
        *,
        boundary: int = DEFAULT_BOUNDARY,
        maps: dict[str, Any] | None = None,
        recorder: Callable[[Tensor, Tensor], None] | None = None,
    ) -> None:
        if name not in SPLITS:
            raise ValueError(f"unknown two-pass split {name!r}; one of {sorted(SPLITS)}")
        if not getattr(model.config, "self_distill", False):
            raise ValueError("two-pass splits need a self-distilled (two-pass) checkpoint")
        if any(
            getattr(layer.self_attn, "_self_distill_reader_o", None) is not None
            for layer in model.model.layers
        ):
            raise ValueError("second-pass image readers are not supported by the splits")
        if any(
            int(getattr(model.config, field, 0) or 0)
            for field in (
                "self_distill_second_pass_text_image_cut_layers",
                "self_distill_second_pass_image_insert_layer",
            )
        ):
            raise ValueError("the model already runs an early-read split in its second pass")
        self.depth = len(model.model.layers)
        if not 0 < boundary < self.depth:
            raise ValueError(f"boundary {boundary} must lie inside the {self.depth}-layer stack")
        self.model = model
        self.name = name
        self.split = SPLITS[name]
        self.boundary = boundary
        if self.split.insert in ("standardized", "ridge"):
            if maps is None:
                raise ValueError(f"{name} needs --two-pass-split-maps")
            if maps["boundary"] != boundary:
                raise ValueError(f"maps fitted at layer {maps['boundary']}, not {boundary}")
        self.maps = maps
        self.recorder = recorder
        self.active = False
        self.pass1: Tensor | None = None
        self.pass1_mrope: Tensor | None = None
        self._capture = None

    @property
    def cut_layers(self) -> range:
        return {
            "none": range(0),
            "prefix": range(self.boundary),
            "all": range(self.depth),
        }[self.split.cut]

    def describe(self) -> dict[str, Any]:
        split = self.split
        return {
            "name": self.name,
            "boundary": self.boundary,
            "cut_layers": [self.cut_layers.start, self.cut_layers.stop],
            "keep_sink": split.keep_sink,
            "insert": split.insert,
            "image_handling": split.image_handling,
            "image_rope": split.image_rope if split.image_handling else None,
        }

    def install(self) -> SecondPassSplit:
        if getattr(self.model, "_second_pass_intervention", None) is not None:
            raise RuntimeError("a second-pass intervention is already installed")
        self._capture = self.model.model.norm.register_forward_hook(self._record_pass1)
        self.model._second_pass_intervention = self.scope
        return self

    def remove(self) -> None:
        if self._capture is not None:
            self._capture.remove()
            self._capture = None
        if getattr(self.model, "_second_pass_intervention", None) == self.scope:
            self.model._second_pass_intervention = None
        self.pass1 = self.pass1_mrope = None

    def _record_pass1(self, _module: Any, _args: Any, output: Tensor) -> None:
        # The final norm closes every backbone forward; outside the second pass the
        # latest one is the first pass whose rows the coming second pass splices in.
        if not self.active:
            self.pass1 = output.detach()
            rotary = getattr(self.model.model, "rotary_emb", None)
            self.pass1_mrope = getattr(rotary, "_mrope_positions", None)

    @contextlib.contextmanager
    def scope(self, model: Any, image_block_ids: Tensor | None) -> Iterator[None]:
        if image_block_ids is None or not bool(image_block_ids.ge(0).any()):
            yield
            return
        pass1, mrope = self.pass1, self.pass1_mrope
        self.pass1 = self.pass1_mrope = None
        if pass1 is None or tuple(pass1.shape[:2]) != tuple(image_block_ids.shape):
            raise RuntimeError("second pass without the matching first-pass rows")
        image = image_block_ids.ge(0).to(pass1.device)
        split = self.split
        if split.cut != "none" and split.keep_sink and not bool(image[:, SINK].all()):
            raise RuntimeError("keep_sink expects an image row at sequence position 0")
        handles = []
        self.active = True
        try:
            layers = model.model.layers
            if split.cut != "none":
                edges = (~image)[:, None, :, None] & image[:, None, None, :]
                if split.keep_sink:
                    edges[..., SINK] = False
                for index in self.cut_layers:
                    handles.append(mask_hook(layers[index], lambda m, e=edges: m & ~e))
            if split.image_handling:
                same = image_block_ids[:, :, None].eq(image_block_ids[:, None, :])
                block = (image[:, :, None] & image[:, None, :] & same)[:, None]
                for layer in layers:
                    handles.append(mask_hook(layer, lambda m, b=block: m | b))
                dtype = next(model.parameters()).dtype
                model._set_visual_mask(image.unsqueeze(-1).to(dtype))
                if split.image_rope:
                    model._set_mrope_positions(mrope)
            if split.insert is not None or self.recorder is not None:
                replace = image.clone()
                replace[:, SINK] = False
                handles.append(
                    layers[self.boundary].register_forward_pre_hook(
                        self._insert_hook(pass1, replace), with_kwargs=True
                    )
                )
            yield
        finally:
            for handle in handles:
                handle.remove()
            if split.image_handling:
                model._set_visual_mask(None)
                model._set_mrope_positions(None)
            self.active = False

    def _insert_hook(self, pass1: Tensor, replace: Tensor) -> Any:
        def hook(_module: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
            hidden = args[0] if args else kwargs["hidden_states"]
            source = pass1[replace].float()
            target = hidden[replace].float()
            if self.recorder is not None:
                self.recorder(source, target)
            if self.split.insert is None:
                return args, kwargs
            hidden = hidden.clone()
            hidden[replace] = insert_rows(self.split.insert, source, target, self.maps).to(
                hidden.dtype
            )
            if args:
                return (hidden, *args[1:]), kwargs
            kwargs["hidden_states"] = hidden
            return args, kwargs

        return hook


def install_from_args(
    model: Any, name: str | None, boundary: int, maps_path: Path | None
) -> SecondPassSplit | None:
    """The scorers' entry point: None leaves the model untouched."""
    if name is None:
        return None
    if str(getattr(model.config, "self_distill_eval_path", "single")) != "two_pass":
        raise ValueError("--two-pass-split needs --self-distill-path two_pass")
    device = next(model.parameters()).device
    return SecondPassSplit(
        model, name, boundary=boundary, maps=load_maps(maps_path, device)
    ).install()


def add_arguments(parser: Any) -> None:
    parser.add_argument(
        "--two-pass-split",
        choices=sorted(SPLITS),
        default=None,
        help="C1: change the two-pass path's second pass (devtools/two_pass_split.py); "
        "unset scores the committed path",
    )
    parser.add_argument("--two-pass-split-boundary", type=int, default=DEFAULT_BOUNDARY)
    parser.add_argument(
        "--two-pass-split-maps", type=Path, default=None, help="maps.pt for b0.5 and b1"
    )
