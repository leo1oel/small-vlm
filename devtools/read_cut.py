"""E1: remove text-query -> image-key attention edges over a prefix or suffix of layers.

The cut is the one E6 already defines (devtools/e6_caption_cuts.py with
``--cut-mask edges``): only text-query -> image-key edges go, on top of the masks the
checkpoint installs, so image rows keep the attention the checkpoint gives them (an
``image_encoder`` checkpoint's bidirectional image block stays bidirectional), text ->
text attention is untouched, and nothing about the sequence, the splice or the visual
branches changes. Nothing here invents a cut: the single pass calls E6's
``install_text_image_cut_layers`` and the reading pass reuses C1's mask hook
(devtools/two_pass_split.py).

Cuts, as zero-based layer sets of a depth-D model:

  prefix:d   layers [0, d)    (``prefix:0`` is no cut, ``prefix:D`` the full cut)
  suffix:d   layers [d, D)    (``suffix:D`` is no cut, ``suffix:0`` the full cut)

Where the cut lands depends on the checkpoint, and the two are not the same edge set:

* a single-pass checkpoint (N-dist, X-dist) is cut in its one pass;
* a self-distilled two-pass checkpoint scored with ``--self-distill-path two_pass``
  (P) is cut in its **reading** (second) pass only. Its encoding pass runs exactly as
  committed, so the cut asks where the *text* reads an image that is already encoded,
  not where the image is built.

``ReadCut(model, "prefix:14").install()`` arms the cut; ``run_prepared_backbone``
(devtools/attention_bridge_common.py) applies it, so every scorer built on that helper
-- devtools/paper_heldout_score.py for COCO-1000 and devtools/likelihood_suite.py for
POPE and SugarCrepe -- takes it with no other change. Unset, those scorers run the
committed path bit for bit.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from e6_caption_cuts import cut_layer_indices, install_text_image_cut_layers
from torch import Tensor
from two_pass_split import mask_hook


def parse_cut(spec: str, depth: int) -> tuple[int, ...]:
    """Zero-based layers cut by ``prefix:d`` or ``suffix:d``; ``none`` cuts nothing."""
    if spec == "none":
        return ()
    kind, _, value = spec.partition(":")
    if kind not in {"prefix", "suffix"} or not value:
        raise ValueError(f"read cut must be none, prefix:<d> or suffix:<d>, got {spec!r}")
    try:
        boundary = int(value)
    except ValueError as error:
        raise ValueError(f"read cut boundary {value!r} is not an integer") from error
    return cut_layer_indices(kind, boundary, depth)


class ReadCut:
    """One prefix/suffix text-query -> image-key cut, armed on a loaded model.

    ``layers`` is the zero-based layer set; an empty set is a no-op the scorers may
    still install, which keeps the "no cut" arm on the same code path as the others.
    """

    def __init__(self, model: Any, spec: str) -> None:
        self.model = model
        self.spec = spec
        self.depth = len(model.model.layers)
        self.layers = frozenset(parse_cut(spec, self.depth))
        self.two_pass = str(getattr(model.config, "self_distill_eval_path", "single")) == "two_pass"
        if self.two_pass and not bool(getattr(model.config, "self_distill", False)):
            raise ValueError("the two-pass reading cut needs a self-distilled checkpoint")
        self.installed = False

    def describe(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "depth": self.depth,
            "cut_layers": sorted(self.layers),
            "pass": "reading" if self.two_pass else "single",
            "edge": "text-query -> image-key only; image rows unchanged",
            "sink": "cut (no image key is exempt), as E6",
        }

    def install(self) -> ReadCut:
        """Arm the cut. ``run_prepared_backbone`` reads it off the model."""
        if getattr(self.model, "_read_cut", None) is not None:
            raise RuntimeError("a read cut is already installed")
        if self.two_pass and getattr(self.model, "_second_pass_intervention", None) is not None:
            raise RuntimeError("a second-pass intervention is already installed")
        self.model._read_cut = self
        if self.two_pass and self.layers:
            self.model._second_pass_intervention = self._reading_pass_scope
        self.installed = True
        return self

    @contextlib.contextmanager
    def disarmed(self) -> Iterator[None]:
        """Run the committed path inside an armed cut (the scorers' parity check)."""
        intervention = getattr(self.model, "_second_pass_intervention", None)
        mine = intervention == self._reading_pass_scope
        self.model._read_cut = None
        if mine:
            self.model._second_pass_intervention = None
        try:
            yield
        finally:
            self.model._read_cut = self
            if mine:
                self.model._second_pass_intervention = intervention

    def remove(self) -> None:
        if getattr(self.model, "_read_cut", None) is self:
            self.model._read_cut = None
        if getattr(self.model, "_second_pass_intervention", None) == self._reading_pass_scope:
            self.model._second_pass_intervention = None
        self.installed = False

    @contextlib.contextmanager
    def single_pass(self, batch: Any) -> Iterator[Tensor]:
        """Install the cut on the one pass and yield the mask to run it with.

        Which mechanism carries the cut follows the checkpoint, so that neither
        changes how it loads:

        * a checkpoint with per-layer cross-modal masks (``image_encoder``, which
          ``load_model`` already runs on ``sdpa_xmodal``) goes through E6's own
          installer, which rebuilds those masks and intersects only the cut layers
          with the text -> image edge complement. Starting from the checkpoint's
          masks is what keeps its image block bidirectional in a cut layer.
        * an external-tower checkpoint (``none``) has no per-layer mask to preserve
          and loads on plain ``sdpa``, which never reads the override, so the cut
          edits the attention call's own mask through C1's hook. Asking for
          ``sdpa_xmodal`` instead would be a second change: on SMA-65's X-dist it
          moved batched SugarCrepe caption likelihoods by up to 0.6 nats.
        """
        mode = str(getattr(self.model.config, "cross_modal_mask_mode", "none") or "none")
        if mode != "none" or not self.layers:
            yield install_text_image_cut_layers(self.model, batch, set(self.layers), True)
            return
        image = batch.image_mask
        edges = (~image)[:, None, :, None] & image[:, None, None, :]
        handles = [
            mask_hook(
                self.model.model.layers[index], lambda mask, e=edges: mask & ~e.to(mask.device)
            )
            for index in sorted(self.layers)
        ]
        try:
            yield batch.attention_mask
        finally:
            for handle in handles:
                handle.remove()

    @contextlib.contextmanager
    def _reading_pass_scope(self, model: Any, image_block_ids: Tensor | None) -> Iterator[None]:
        """C1's mask hook on the cut layers of the reading pass alone.

        ``plain_reader_pass`` has already cleared the per-layer overrides, so the
        pass carries its mask as the attention call's ``attention_mask`` and the
        hook edits that, exactly as devtools/two_pass_split.py does. A pass without
        image rows (text-only rows, cached decode steps) is left alone.
        """
        if image_block_ids is None or not bool(image_block_ids.ge(0).any()):
            yield
            return
        image = image_block_ids.ge(0)
        edges = (~image)[:, None, :, None] & image[:, None, None, :]
        handles = []
        try:
            for index in sorted(self.layers):
                handles.append(
                    mask_hook(
                        model.model.layers[index], lambda mask, e=edges: mask & ~e.to(mask.device)
                    )
                )
            yield
        finally:
            for handle in handles:
                handle.remove()


def add_arguments(parser: Any) -> None:
    parser.add_argument(
        "--read-cut",
        default="none",
        help="E1 (devtools/read_cut.py): remove text-query -> image-key attention edges "
        "over prefix:<d> (layers [0,d)) or suffix:<d> (layers [d,D)); none scores the "
        "committed path",
    )


def install_from_args(model: Any, spec: str | None) -> ReadCut | None:
    """The scorers' entry point: None or "none" leaves the model untouched."""
    if spec is None or spec == "none":
        return None
    return ReadCut(model, spec).install()
