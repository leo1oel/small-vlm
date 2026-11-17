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

``with ReadCut(model, "prefix:14").install().model_forward():`` arms the same cut on
the **model's own forward and on generate** instead, for the callers that do not go
through the prepared-batch helper: devtools/eval_capeval_caption.py, which generates
captions, and devtools/read_shock_score.py, which scores ReCap-256 through
``model(...)``. Generation is the hard half and is why this exists: a cut installed on
the prefill's masks is gone by the first decode step, whose text query reads the
image keys straight out of the KV cache. See ``ReadCut.model_forward``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
from e6_caption_cuts import cut_layer_indices, install_text_image_cut_layers
from torch import Tensor
from two_pass_split import mask_hook

from vlm.models.modeling_vlm import _batch_expand, _self_distill_reader_allowed
from vlm.models.xmodal_mask import build_base_mask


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
        # The cut pass's image rows ([B, L] bool), kept for its cached decode steps,
        # which no longer carry them. Set at each prefill, cleared at each generate.
        self.image_keys: Tensor | None = None
        self._forward_scope: Any = None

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
        self.disarm_model_forward()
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

    # ---- the model's own forward and generate -------------------------------------

    @contextlib.contextmanager
    def model_forward(self) -> Iterator[None]:
        """Arm the same cut on ``model(...)`` and ``model.generate(...)``.

        E1's scorers run one teacher-forced forward per item through
        ``run_prepared_backbone``, which is where ``install`` alone puts the cut.
        Caption generation and the ReCap-256 scorer call the model itself, and
        generation adds the half that the prepared-batch route never has: a prefill
        followed by cached decode steps whose text query reads the prompt's image
        keys out of the KV cache, long after the prefill's mask is gone. A cut armed
        only on the prefill would leave every generated token reading the image at
        every layer, so the captions would not be the cut model's captions.

        Both halves below are the shapes the model already uses for exactly this:

        * **Prefill**, on a checkpoint with per-layer cross-modal masks: the layer's
          ``_xmodal_mask`` override, intersected with the text-query -> image-key
          edge complement, as E6's installer does and as the checkpoint's own
          delayed-fusion schedule (``cross_modal_text_fusion_start_layer``) builds it
          with ``build_image_encoder_mask(text_reads_image=False)``. Only text
          queries lose edges, so the image block stays bidirectional. The override is
          what ``sdpa_xmodal_forward`` attends with at a prefill, so editing the
          call's ``attention_mask`` there would be silently overwritten.
        * **Cached decode**: a per-layer attention pre-hook of the shape
          ``modeling_vlm._second_pass_cut_hook`` has, which the trained early-read
          split uses to carry its cut across a two-pass model's decode steps. It
          reads the cache length off ``past_key_values``, pads this cut pass's image
          rows out to it with False for every newly decoded text row, and rebuilds
          the implicit causal mask when SDPA elided it to None
          (``_self_distill_reader_allowed``). Every decode query is text, so removing
          the image key columns there is the prefill's edge set exactly.

        The two differ from the committed early-read split in one way the sweep's
        semantics require and ``describe`` records: **no image key is exempt**, so
        the attention sink at the first image row is cut too, as E6 and E1 cut it,
        where the trained split deliberately keeps it.

        On a two-pass checkpoint the cut stays in the reading pass: the hooks are
        registered inside ``plain_reader_pass``'s scope, which the decode steps enter
        as well, and the encoding pass never sees one.

        An external-tower checkpoint (``cross_modal_mask_mode: none``) is refused:
        it loads on plain ``sdpa`` with no per-layer override, so its generation cut
        would be carried by a mechanism neither E1 nor this has measured. Score it
        with ``install()`` and the prepared-batch route instead.
        """
        if not self.installed:
            raise RuntimeError("install() the cut before arming it on the model's forward")
        if not self.layers:
            yield
            return
        mode = str(getattr(self.model.config, "cross_modal_mask_mode", "none") or "none")
        if not self.two_pass and mode == "none":
            raise NotImplementedError(
                "a generation read cut needs a checkpoint with per-layer cross-modal masks; "
                f"cross_modal_mask_mode is {mode!r} (an external tower). Its prefill mask is "
                "the attention call's own, which this cut does not carry."
            )
        with contextlib.ExitStack() as stack:
            stack.enter_context(self._clear_record_each_generate())
            if self.two_pass:
                # plain_reader_pass enters the intervention on the reading pass and on
                # every decode step, so one scope covers both halves.
                stack.enter_context(self._swap_second_pass_intervention())
            else:
                stack.enter_context(self._cut_installed_masks())
                stack.enter_context(self._cut_hooks(image=None))
            try:
                yield
            finally:
                self.image_keys = None

    @property
    def armed_on_forward(self) -> bool:
        """Whether ``model_forward`` is currently arming this cut."""
        return self._forward_scope is not None

    def arm_model_forward(self) -> ReadCut:
        """Arm ``model_forward`` for the rest of the process. The scripts' entry point.

        ``eval_capeval_caption.py`` and ``read_shock_score.py`` load one model per
        worker process, run one condition on it and exit, so there is nothing to
        unwind and no natural ``with`` block to hold.

        This exists because the obvious way to write that is a trap, and it cost this
        experiment a full run: ``contextlib.ExitStack().enter_context(cut.model_forward())``
        reads as "arm it and leave it armed", but the stack is a temporary with no
        reference, so it is collected on the spot, the generator is finalised, its
        ``finally`` runs, and the cut is silently disarmed. The captions come out
        uncut while the metadata still records the cut, which is the worst possible
        failure for a measurement. Holding the scope on the instance removes the
        footgun; ``armed_on_forward`` lets a caller assert it.
        """
        if self.armed_on_forward:
            raise RuntimeError("the cut is already armed on the model's forward")
        scope = self.model_forward()
        scope.__enter__()
        self._forward_scope = scope
        return self

    def disarm_model_forward(self) -> None:
        scope, self._forward_scope = self._forward_scope, None
        if scope is not None:
            scope.__exit__(None, None, None)

    @contextlib.contextmanager
    def _clear_record_each_generate(self) -> Iterator[None]:
        """Drop the previous prompt's image rows at the start of every generate.

        The record is what the decode hook cuts; a stale one would cut the wrong key
        columns of a later prompt (a text-only generate sets none at all).
        """
        original = self.model.generate

        def generate(*args: Any, **kwargs: Any) -> Any:
            self.image_keys = None
            return original(*args, **kwargs)

        self.model.generate = generate
        try:
            yield
        finally:
            del self.model.generate

    @contextlib.contextmanager
    def _cut_installed_masks(self) -> Iterator[None]:
        """Cut the per-layer masks the model installs, each time it installs them.

        ``install_xmodal_masks`` is the single place the checkpoint builds its
        per-layer overrides, in ``forward`` for a scored batch and in ``generate``
        for a prefill, so wrapping it cuts both without touching either caller.
        """
        original = self.model.install_xmodal_masks

        def install(
            attn2d: Tensor,
            image_block_ids: Tensor | None,
            labels: Tensor | None,
            query_block_ids: Tensor | None = None,
        ) -> Tensor:
            backbone = original(attn2d, image_block_ids, labels, query_block_ids)
            if image_block_ids is not None:
                self._cut_overrides(image_block_ids.ge(0))
            return backbone

        self.model.install_xmodal_masks = install
        try:
            yield
        finally:
            del self.model.install_xmodal_masks

    def _cut_overrides(self, image: Tensor) -> None:
        """Remove the text-query -> image-key edges from each cut layer's override."""
        self.image_keys = image.detach()
        edges = (~image)[:, None, :, None] & image[:, None, None, :]
        for index in sorted(self.layers):
            attention = self.model.model.layers[index].self_attn
            if getattr(attention, "_xmodal_text_image_bias", None) is not None:
                # A scheduled text->image gate rebuilds these same edges as an additive
                # log(g) bias from the mask it is handed, which would undo the cut.
                raise RuntimeError(
                    f"layer {index + 1} carries a cross_modal_text_image_gate bias; "
                    "the gate and the read cut act on the same edges"
                )
            override = getattr(attention, "_xmodal_mask", None)
            if override is None:
                # A layer outside the checkpoint's cross-modal window attends plain
                # causal; give it the same explicit carrier E6's installer gives it.
                override = build_base_mask(
                    torch.ones(image.shape, dtype=torch.long, device=image.device)
                )
            attention._xmodal_mask = override & ~edges.to(override.device)
            attention._xmodal_block_mask = None

    @contextlib.contextmanager
    def _swap_second_pass_intervention(self) -> Iterator[None]:
        """Point the reading-pass scope at the cache-aware hooks for the run."""
        previous = getattr(self.model, "_second_pass_intervention", None)
        self.model._second_pass_intervention = self._reading_pass_generation_scope
        try:
            yield
        finally:
            self.model._second_pass_intervention = previous

    @contextlib.contextmanager
    def _reading_pass_generation_scope(
        self, model: Any, image_block_ids: Tensor | None
    ) -> Iterator[None]:
        """The reading pass's cut, on its prefill and on its cached decode steps.

        ``plain_reader_pass`` enters this on the second pass and on every two-pass
        decode step (there with no image rows, because the step reads the image out
        of the second pass's cache), and it saves and restores the per-layer state
        around the pass, so nothing here reaches the encoding pass.
        """
        image = None
        if image_block_ids is not None and bool(image_block_ids.ge(0).any()):
            image = image_block_ids.ge(0)
            self.image_keys = image.detach()
        if image is None and self.image_keys is None:
            yield
            return
        with self._cut_hooks(image=image):
            yield

    @contextlib.contextmanager
    def _cut_hooks(self, image: Tensor | None) -> Iterator[None]:
        handles = [
            self.model.model.layers[index].self_attn.register_forward_pre_hook(
                _cut_hook(self, image), with_kwargs=True, prepend=True
            )
            for index in sorted(self.layers)
        ]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


def _cut_hook(cut: ReadCut, image: Tensor | None) -> Any:
    """Attention pre-hook of one cut layer: remove text-query -> image-key edges.

    The shape of ``modeling_vlm._second_pass_cut_hook``, which carries the trained
    early-read split's cut across a two-pass model's cached decode steps, with the one
    difference E1's semantics require: no image key is exempt, so the attention sink at
    the first image row is cut too, where the trained split keeps it.

    ``image`` is the pass's image rows when the call carries them. A call with a filled
    cache has text queries only and cuts ``cut.image_keys``, the prefill's image rows
    padded with False for every token decoded since. A call with neither is left alone:
    a prefill without images has nothing to cut, and a stale record must not reach it.
    """

    def hook(module: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        if hidden is None:
            raise RuntimeError("read-cut hook saw an attention call without hidden states")
        batch, query_length = int(hidden.shape[0]), int(hidden.shape[1])
        cache = kwargs.get("past_key_values")
        past = 0 if cache is None else int(cache.get_seq_length(module.layer_idx))
        key_length = past + query_length
        record = cut.image_keys
        if image is not None:
            if past:
                raise RuntimeError("read cut saw image rows on a call with a filled KV cache")
            rows = _batch_expand(image, batch, "read cut image rows")
            text_queries, cut_keys = ~rows, rows
        elif past and record is not None:
            if record.shape[1] > key_length:
                raise ValueError("read cut image-key record is longer than the KV cache")
            text_queries = torch.ones(batch, query_length, dtype=torch.bool, device=hidden.device)
            cut_keys = torch.nn.functional.pad(
                _batch_expand(record, batch, "read cut image-key record"),
                (0, key_length - record.shape[1]),
            )
        else:
            return None
        carried = "attention_mask" in kwargs or len(args) < 3
        mask = kwargs.get("attention_mask") if carried else args[2]
        allowed = _self_distill_reader_allowed(
            mask, query_length=query_length, key_length=key_length, device=hidden.device
        )
        edges = (
            text_queries.to(hidden.device)[:, None, :, None]
            & cut_keys.to(hidden.device)[:, None, None, :]
        )
        cut_mask = allowed & ~edges
        if carried:
            kwargs["attention_mask"] = cut_mask
        else:
            args = (*args[:2], cut_mask, *args[3:])
        return args, kwargs

    return hook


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
