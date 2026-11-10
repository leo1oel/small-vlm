"""Extra passes before the two-pass path's reading pass (the three-pass eval; off by default).

The two-pass path (Arm S, ``self_distill_two_pass_embeds`` and ``plain_reader_pass``) runs
the native single pass (pass 1), splices its final-norm image rows back in, rescaled to
the stem RMS (plus a teacher connector, if the checkpoint has one), and reads them with a
second pass on the text weights. ``ExtraPasses`` runs more passes on the image rows
between the two, then hands the last one's final-norm image rows to the committed splice
and reading pass in place of pass 1's. A schedule is a string of steps, one per extra pass:

  e   encode again: pass 1's machinery (image-specific Q/K/V/O, the image_encoder mask, so
      image rows see only their own image, and the 2D image RoPE), its image rows the
      previous step's final rows, each rescaled to the RMS of its own stem row
  t   read again, as an encoder: the reading pass's machinery (``plain_reader_pass``: the
      text weights and any teacher norms, causal, 1D RoPE), its image rows the committed
      splice of the previous step's final rows (stem RMS, plus any teacher connector);
      image rows come first and attend causally, so they never see text, and one t step's
      image rows are exactly the committed reading pass's own final image rows

"e" and "t" are the three-pass conditions E2 and T3, "ee" and "tt" their four-pass
versions. With ``maps`` (fitted for the same schedule by devtools/extra_passes_fit.py)
the last step's rows go through an affine ridge map into pass 1's final-row space,
``[x, 1] W``, before the splice.

``ExtraPasses(model, schedule, ...).install()`` puts a forward hook on the backbone
(``model.model``) that fires on pass 1, the backbone call made with image rows routed to
the visual experts outside the reading pass, and replaces that call's image rows in its
output; pass 1's image rows are the rows its visual mask routes. Each step reruns the
backbone with pass 1's own arguments (attention mask, positions) and live state (the
cross-modal masks, the 2D RoPE positions), so an e step is pass 1 with new image-row
inputs and a t step is the reading pass with new image-row inputs, both over the whole
sequence; text rows of these extra calls are discarded. The reading pass is marked through
``model._second_pass_intervention``, which also checks that it reads the rows replaced.

``recorder(source, target)``, if given, sees every image's last-step rows before any map
(``source``) and pass 1's rows (``target``), both fp32 (n, H); the map fit uses it.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from vlm.models.modeling_vlm import plain_reader_pass, self_distill_two_pass_embeds

SCHEDULE = re.compile(r"[et]+")
MAPS = ("raw", "ridge")


def rms(rows: Tensor) -> Tensor:
    return rows.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def parse_condition(name: str) -> tuple[str, str]:
    """``<schedule>[-ridge]`` (e, t, ee, e-ridge, ...) as (schedule, map)."""
    schedule, _, mapped = name.partition("-")
    if not SCHEDULE.fullmatch(schedule) or mapped not in ("", "ridge"):
        raise ValueError(f"extra passes {name!r}: expected <e|t>...[-ridge], e.g. e, t-ridge, ee")
    return schedule, mapped or "raw"


def load_maps(path: Path | None, device: torch.device) -> dict[str, Any] | None:
    if path is None:
        return None
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "schedule": str(raw["schedule"]),
        "ridge": raw["ridge"].to(device=device, dtype=torch.float32),
    }


class ExtraPasses:
    """Installs one extra-pass schedule on a self-distilled model (module docstring)."""

    def __init__(
        self,
        model: Any,
        schedule: str,
        *,
        maps: dict[str, Any] | None = None,
        recorder: Callable[[Tensor, Tensor], None] | None = None,
    ) -> None:
        if not SCHEDULE.fullmatch(schedule):
            raise ValueError(f"schedule {schedule!r} must be a string of e and t steps")
        if not getattr(model.config, "self_distill", False):
            raise ValueError("extra passes need a self-distilled (two-pass) checkpoint")
        if any(
            getattr(layer.self_attn, "_self_distill_reader_o", None) is not None
            for layer in model.model.layers
        ):
            raise ValueError("second-pass image readers are not supported by the extra passes")
        if getattr(model.model, "image_depth_router", None) is not None:
            raise ValueError("an image-row router is not supported by the extra passes")
        if not getattr(model.model, "_visual_routed_modules", None):
            raise ValueError("extra passes find pass 1's image rows by the visual-expert mask")
        if maps is not None and maps["schedule"] != schedule:
            raise ValueError(f"maps fitted for schedule {maps['schedule']!r}, not {schedule!r}")
        self.model = model
        self.schedule = schedule
        self.maps = maps
        self.recorder = recorder
        self.passes_run = 0  # extra backbone calls so far, for the cost check
        self.readings = 0  # reading passes that read replaced rows
        self._inner = False
        self._reading = False
        self._pending: Tensor | None = None
        self._hook = None

    def describe(self) -> dict[str, Any]:
        return {
            "schedule": self.schedule,
            "passes": len(self.schedule) + 2,
            "map": "raw" if self.maps is None else "ridge",
        }

    def install(self) -> ExtraPasses:
        if getattr(self.model, "_second_pass_intervention", None) is not None:
            raise RuntimeError("a second-pass intervention is already installed")
        self._hook = self.model.model.register_forward_hook(self._after_backbone, with_kwargs=True)
        self.model._second_pass_intervention = self.scope
        return self

    def remove(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        if getattr(self.model, "_second_pass_intervention", None) == self.scope:
            self.model._second_pass_intervention = None
        self._pending = None

    def _visual_mask(self) -> Tensor | None:
        return self.model.model._visual_routed_modules[0]._visual_mask

    def _after_backbone(self, module: Any, args: tuple, kwargs: dict, output: Any) -> Any:
        if self._inner or self._reading:
            return None
        mask = self._visual_mask()
        if mask is None or not bool(mask.gt(0).any()):
            return None  # no image rows routed: not a pass 1
        if args or "inputs_embeds" not in kwargs:
            raise RuntimeError("pass 1 must call the backbone with inputs_embeds by keyword")
        rows = mask[..., 0].gt(0)
        stem = kwargs["inputs_embeds"]
        first = output.last_hidden_state
        current = first
        self._inner = True
        try:
            for step in self.schedule:
                current = self._step(module, kwargs, step, stem, current, rows, mask)
        finally:
            self._inner = False
        source = current[rows]
        if self.recorder is not None:
            self.recorder(source.float(), first[rows].float())
        if self.maps is not None:
            weight = self.maps["ridge"]
            source = (source.float() @ weight[:-1] + weight[-1]).to(first.dtype)
        hidden = first.clone()
        hidden[rows] = source
        output.last_hidden_state = hidden
        self._pending = rows
        return output

    def _step(
        self,
        module: Any,
        kwargs: dict,
        step: str,
        stem: Tensor,
        previous: Tensor,
        rows: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """One extra backbone call over the whole sequence; its last_hidden_state."""
        self.passes_run += 1
        if step == "e":
            stem_rows = stem[rows].float()
            mature = previous[rows].float()
            scaled = (mature * (rms(stem_rows) / rms(mature))).to(stem.dtype)
            embeds = stem.masked_scatter(rows.unsqueeze(-1), scaled)
            return module(**{**kwargs, "inputs_embeds": embeds}).last_hidden_state
        model = self.model
        image_block_ids = torch.where(rows, 0, -1)
        embeds = self_distill_two_pass_embeds(
            stem, previous, image_block_ids, getattr(model.model, "self_distill_teacher", None)
        )
        try:
            with plain_reader_pass(model, image_block_ids):
                return module(**{**kwargs, "inputs_embeds": embeds}).last_hidden_state
        finally:
            # plain_reader_pass restores the visual mask but not a row-routed sublayer's
            # route; reset both so a later e step runs exactly as pass 1 did.
            model._set_visual_mask(mask)

    @contextlib.contextmanager
    def scope(self, _model: Any, image_block_ids: Tensor | None) -> Iterator[None]:
        if self._inner or image_block_ids is None or not bool(image_block_ids.ge(0).any()):
            yield  # a t step's own pass, or text-only rows and decode steps
            return
        rows, self._pending = self._pending, None
        if rows is None or not torch.equal(rows, image_block_ids.ge(0).to(rows.device)):
            raise RuntimeError("reading pass without the matching extra-pass image rows")
        self.readings += 1
        self._reading = True
        try:
            yield
        finally:
            self._reading = False


def install_from_args(model: Any, name: str | None, maps_path: Path | None) -> ExtraPasses | None:
    """The scorers' entry point: None leaves the model untouched."""
    if name is None:
        return None
    if str(getattr(model.config, "self_distill_eval_path", "single")) != "two_pass":
        raise ValueError("--extra-passes needs --self-distill-path two_pass")
    schedule, mapped = parse_condition(name)
    if (mapped == "ridge") != (maps_path is not None):
        raise ValueError(f"--extra-passes {name}: pass --extra-passes-maps exactly for -ridge")
    device = next(model.parameters()).device
    return ExtraPasses(model, schedule, maps=load_maps(maps_path, device)).install()


def add_arguments(parser: Any) -> None:
    parser.add_argument(
        "--extra-passes",
        default=None,
        metavar="SCHEDULE[-ridge]",
        help="three-pass eval: extra e (encode) / t (read-as-encoder) passes before the "
        "two-pass path's reading pass (devtools/extra_passes.py); unset scores the "
        "committed path",
    )
    parser.add_argument(
        "--extra-passes-maps", type=Path, default=None, help="maps.pt for a -ridge condition"
    )
