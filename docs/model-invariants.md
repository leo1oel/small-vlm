# Model and training invariants

This note holds the model- and trainer-side invariants that used to live in `AGENTS.md`, which now links here.
Each section states a rule that the code relies on, why breaking it fails (usually silently), and the test that pins it when one exists.
Configs and scripts that earlier versions of these notes described were removed in the 2026-10-10 cleanup; they are listed in the appendix of [architecture.md](architecture.md) and recoverable from tag `pre-cleanup-20261010`.

## Hub export template is generated

`templates/modeling_vlm.py.j2` is the static `trust_remote_code` mirror of the classes that `src/vlm/models/modeling_vlm.py` builds at runtime, and `utils/push_to_hub.py` ships it.
It is produced by an AST transform in `src/vlm/utils/export_template.py`, never edited by hand.
The transform emits the inner methods of the two `create_dynamic_*_class` factories as class bodies, copies every other module-level helper verbatim, and leaves `{{ parent_class }}` / `{{ causal_parent_class }}` placeholders for `push_to_hub` to fill.
The only hand-maintained piece is the import block `export_template._HEADER`.
`build_modeling_template` asserts that every global name the emitted bodies reference is bound, so a new top-level import in `modeling_vlm.py` that `_HEADER` lacks fails generation instead of shipping a `NameError`; add the import to `_HEADER` when this fires.

After any change to `modeling_vlm.py`, regenerate with `uv run python -m vlm.utils.export_template` and commit the template.
`tests/test_inference.py::test_export_template_in_sync_with_live_model` pins the committed template to a fresh generation, and `test_exported_template_state_dict_parity` / `test_exported_template_numerical_parity` check each arm.
`push_to_hub._copy_from_models` must ship every sibling module the rendered file imports; when the model grows a new import, add it to the `sources` dict there.

## Media sentinels must match queued features

The splice (`prepare_inputs_labels_for_multimodal` in `modeling_vlm.py`) consumes media features from a global, per-modality cursor that advances one step per sentinel across the whole batch.
A row with no sentinel of a modality consumes one zero-width dummy.
So per sample, the number of `<image>` / `<audio>` / `<query>` sentinels in the tokenized text must equal the number of features that sample queued for that modality.
A mismatch does not just drop one image: it desyncs the cursor and leaks features into the next sample.

The local-JSON path, the energon path and inference all keep this contract:

- `preprocess_multimodal` hoists a lone `<image>` to the front of its turn but preserves every placeholder of an interleaved multi-image turn.
- `apply_image_position` (the `sandwich` / `random` layouts repeat the question text) takes `protected_tokens` and reinserts each non-image media placeholder exactly once, so `<audio>` and `<query>` are never duplicated; all three call sites (`data/dataset.py`, `data/energon_dataset.py`, `inference/eval.py`) pass it.
- `DataCollatorForSupervisedDataset` takes `media_token_ids` and `media_feature_token_ids`, and when `model_max_length` truncation would drop a sentinel whose feature is still queued, it realigns that sample's feature lists to the surviving sentinels with a warning instead of raising, because a raise inside energon's savable pipeline crash-loops on resume.
- `eval.py::generate_response` mirrors training: `ensure_placeholders`, then `apply_image_position(..., protected_tokens=...)`, then `<query>` injection, then an assertion that the surviving `<image>` count equals the number of images passed.
- `build_prompt`'s legacy conversation-template branch keeps the same `n_image == 1` hoist rule as `preprocess_multimodal`, so an interleaved prompt is never collapsed to one placeholder.

Pinned by `tests/test_media_position_parity.py`, `tests/test_dataset_multimodal.py` and `tests/test_image_position.py`.

The single-token decode short-circuit in the splice is gated on the cache: it fires only when `input_ids.shape[1] == 1` and `past_key_values is not None`.
A bare-`<image>` caption prompt is `[[-200]]` at prefill with no cache, so an ungated `shape[1] == 1` test skipped the splice at prefill and `generate()` captioned blind from the LM prior.
Do not simplify the guard; it is pinned by `tests/test_inference.py::test_single_token_image_prefill_splices_then_decode_short_circuits` and mirrored in the template.

## Audio

Two encoder-free audio front-ends are selected by the model yaml `audio.type`, mirrored on the data side by `data_args.audio_type`.
Both keep the one-`<audio>`-sentinel-per-clip splice contract; the sentinel expands to however many rows the connector emits.

- `raw_waveform` chunks the 16 kHz waveform into `(T, samples_per_token)` frames, and the connector is a per-frame `RMSNorm -> Linear`, so `encode_raw_audio` packs all clips into one matmul.
- `mel_patch` (Mel-LLM) computes fixed log-Mel frames with per-utterance mean/variance normalization, and `MelPatchConnector` learns only a strided `Conv1d(kernel=stride=r)` plus a `Linear`, giving `ceil(T/r)` tokens per clip.

`MelPatchConnector.per_audio = True` makes `encode_raw_audio` call the connector once per clip, because a strided window must never straddle two clips.
The connector zero-pads its own time tail, so any `T` including the one-frame dummy works, and the dummy keeps the connector in the autograd graph every step.
The reduced token count must be `ceil(T/r)` in both places that count audio tokens: `energon_dataset.effective_sample_length` (length bucketing) and the model's `floating_point_ops` (which applies `audio_config.time_reduction` for `mel_patch`).
Pinned by `tests/test_audio_mel.py`.

An audio-only model sets `connector.enabled: false`, so `_build_connector` returns `None` and no vision parameters exist, together with `visual_encoder.hf_name: null`.
`get_data_args` derives `is_multimodal = data.is_multimodal and connector.enabled`, so never set `is_multimodal` by hand on such a config; otherwise dummy image entries flow to an absent connector.
Audio instruction mixes use `version: qwen_2_5`, because the two-turn `plain` caption template drops the instruction.
No audio run config remains in the tree; the old ones are in the tag.

The audio pathway reuses the vision routing infrastructure.
`install_audio_lora` installs routed LoRA adapters through the same `_install_routed_lora` / `_routed_lora_forward` path as the vision LoRA; the only difference is that the routing mask comes from `audio_block_ids >= 0` (the splice's ninth output).
That mask is threaded into both the training `forward` and `generate()`; without the `generate()` wiring the routed forward runs the frozen base at inference.
CapPa `[MASK]` needs no audio-specific code, because it masks answer tokens and the audio soft tokens are label-masked context.
The routing names (`_visual_mask`, `_visual_routed_modules`) are vision-flavored but carry audio routing in an audio-only model.
Besides the routed LoRAs there is `model.global_lora` (`GlobalLoraConfig`, `install_global_lora`), a hand-rolled LoRA active on every token that can be folded into the base weights; `peft` itself is not wired in.
Pinned by `tests/test_audio_lora.py` (including `test_generate_applies_audio_lora` and `test_cappa_mask_composes_with_audio_splice`).

## Learnable queries (BREEN port)

All BREEN behavior is behind flags that default off, so encoder-based and native paths are bit-identical when unused.

- `model.learnable_query.{enabled,num_query,placement}` adds an `nn.Parameter(num_query, hidden)` on the causal LM, built in `_build_learnable_query`; `num_query` must be a perfect square, and it is serialized in the checkpoint.
- The data path injects `<query>` sentinels (`query_token_index = -202`) with `inject_query_placeholders`: `after_image` puts one query block after every image, and `after_text` puts one block after the question of the first image-bearing turn; `preprocess_qwen` deduplicates extra query tokens to the first.
- The splice registers the query parameter as a modality, so the queries are inserted and label-masked for free, and it emits `query_block_ids` alongside `image_block_ids`.
- `compute_breen_distill_loss` pairs each query block with the nearest preceding image block in the same row through `image_block_ids`, and falls back to cursor lockstep only when that is unavailable.
- The loss aligns all `num_query` rows to one `adaptive_avg_pool2d` of the teacher grid to `(sqrt(num_query), sqrt(num_query))`, so any teacher grid works as long as `num_query` does not upsample it (that raises).
- It runs only on the chunked-CE path, so `loss_chunk_size > 0` is required (`train.py` checks this).
- The teacher is training-only, attached by `attach_distill_teacher`, and absent from the module tree and state dict.

The single-pool form replaced an older fine/coarse two-pool design (`num_fine` / `num_coarse` survive only in a schema comment).
The breen method bypasses `_compute_anticollapse`, but `compute_breen` applies the shared `_apply_debias` EMA to the teacher target before `norm_layer`, because aligning every image's queries to a near-constant pool can re-collapse.
Partly pinned by `tests/test_effective_sample_length_breen.py`; the loss pairing and the upsample guard have no dedicated test.

## Visual experts

`model.visual_expert` installs per-layer modality-routed experts under one `enabled` switch (`VisualExpertConfig`, installed by `install_visual_experts`).
The original three are an FFN sibling `mlp.mlp_visual`, norm siblings `norm_visual`, and attention projection siblings `self_attn.{q,k,v,o}_proj.proj_visual`; the schema has since grown more variants (dual FFN, shared text attention projections, role-separated attention, shared down projection).
Only the projection weights split per token, so RoPE, `q_norm` / `k_norm`, masks and the KV cache are unchanged.

All experts share one mechanism: `_install_routed_sibling` attaches the sibling and overrides the sublayer's `forward` with `_routed_expert_forward` (`text * (1 - mask) + visual * mask`), and `_set_visual_mask` stashes the image-plus-query mask on every routed sublayer.
With `trainer.routed_expert_select` the blend becomes `torch.where(mask, visual, text)`, exact only because every routing mask is {0, 1}; a fractional mask would need the arithmetic blend back.
With `trainer.routed_expert_rows` the language model's routed projections and FFNs run each expert only on its own rows, using the row permutation `_set_visual_mask` stores beside the mask (`_visual_row_route`); it applies only while the stashed mask is the very tensor the route was built from, so code that stashes a mask directly (as several schedules do with `_visual_mask = ...`) silently gets the select path, and a new mask path that should be fast must go through `_set_visual_mask`.
`init_visual_experts_from_text` copies the text weights into each sibling on a fresh build.
The optional per-expert sigmoid gate (`visual_expert.gate`) is initialized near identity by `init_visual_expert_gates` (zero weight, bias 4, so about 1.8% attenuation from step 0, not an exact no-op).
`init_visual_experts_from_text` must exclude `expert_gate*` keys, since the gateless sibling has no such keys and `load_state_dict` would raise.
The structural fields serialize into `config.json`, so reload, inference and the hub template rebuild the same experts.
Pinned by `tests/test_visual_experts.py`.

## Vision LoRA and CapPa

`model.visual_lora` is a parameter-efficient alternative to the full expert untie: image tokens see `W + (alpha/rank) * B(A(x))` on the shared base weight and text tokens see `W`.
`install_visual_lora` joins the same `_visual_routed_modules` list, `init_visual_lora` uses zero-initialized `B` so step 0 equals the base model, and the adapters are force-trained like expert siblings.
It also takes `use_rslora` and `layers`, and it is mutually exclusive with the expert untie.

`model.cappa.parallel_fraction > 0` enables CapPa parallel decoding during training only: for a random fraction of samples the supervised caption input embeddings are replaced by a learned `cappa_mask_token`, and `build_cappa_parallel_mask` (in `xmodal_mask.py`) installs a non-causal 4D caption mask.
It is applied in `_apply_cappa_parallel` after the splice and before both loss paths.
The 4D mask bypasses FlashAttention-2, so `train.py` requires `attn_implementation: sdpa`.
Inference stays plain autoregressive, and the mask token is `None` when the fraction is 0, so old checkpoints load unchanged.
Pinned by the `test_build_cappa_parallel_mask_*` tests and `tests/test_cappa_paper.py`.

`generate()` must build `image_block_ids` and stash the prefill routing mask `_ve_gen_mask` for every routed feature (`visual_expert`, `visual_expert_lora`, and the audio LoRA).
When the LoRA condition was missing, `_routed_lora_forward` saw no mask and ran the frozen base at inference while training looked fine.
A forward-path smoke does not catch this; `tests/test_vision_lora.py::test_generate_applies_vision_lora` checks that a perturbed LoRA changes `generate()` output.

## Parameter grouping and the unfreeze flags

The `trainer.unfreeze` flags (`train_vision_model`, `train_language_model`, `train_connector`) govern only the base trunk.
Learnable queries, the visual distill head, every visual-expert sibling and gate, and the vision LoRA adapters are force-trained whenever present, even with a frozen LM; otherwise a frozen-LM stage would freeze the modules it exists to train.
Three coupled pieces in `train/set_trainable.py` and `train/optimizer.py` make this work:

1. `set_trainable_params` force-enables those parameters, and `apply_delta_tuning`'s keep-list includes them.
1. `group_params_by_prefix` puts every `is_visual_expert_param` match into its own `visual_expert` group before the prefix table, so the trainable-parameter log does not count experts as `language_model`; the set of matched names is the `markers` tuple inside `is_visual_expert_param` in `modeling_vlm.py`, which has grown well beyond the original sibling names.
1. `configure_optimizers` silently drops any group missing from `component_to_config`, so every group must be mapped: `learnable_query`, `visual_distill_head` and `cappa_mask_token` map to `connector`, and `visual_expert` maps to `model`.

Under `visual_distill_native_stage1_recipe` (without `visual_distill_freeze_head`), `visual_expert` and `visual_distill_head` map to `vision_model` instead, and `conditional_image_o_proj` parameters move into `language_model`.
A trainable parameter that no group maps is never stepped, with no error.
Pinned by `tests/test_set_trainable_unfreeze.py` (`test_optimizer_assignment_unchanged_by_regrouping`, `test_pretrain_breakdown_labels_visual_expert_not_language_model`, and others).

`use_start_end_tokens` unfreezes the embedding modules directly, because `group_params_by_prefix` never creates an `embeddings` group and the new start/end rows must train even with a frozen trunk.

## Fresh parameters and buffers need explicit initialization

A bare `nn.Parameter` created in `__init__` is a missing key in the base-LM checkpoint, and `_init_weights` only initializes recognized module types, so it is left as `to_empty` garbage and produced NaN logits from step 0.
`init_learnable_query` materializes and initializes the query parameter after `from_pretrained`, on fresh builds only; any new bare parameter on the causal LM needs the same post-load initialization.
Registered buffers have the same problem, which is the next section.

The CLIP-L/14-336 teacher overflows to NaN in bf16 attention, so `compute_breen_distill_loss` runs the frozen teacher in fp32; the smaller CLIP-B teacher is bf16-stable and the shared `compute_distill_loss` path stays bf16.

## Anti-collapse distillation

Plain feature distillation lets every image's target collapse toward a shared mean-image constant, after which the LM ignores the visual pathway.
`VisualDistillConfig` carries 16 anti-collapse dials, all off by default, so `eve` / `repa` / `softdepth` / `vae` stay identical to plain cosine until one is set.

- `debias_target` (with `debias_momentum`, `debias_std`) subtracts a running EMA per-channel mean of the teacher target before the cosine; this is the lever that breaks collapse.
- `rkd_dist_weight` adds a bounded Gram relational term over per-image pooled features.
- The VICReg terms are shipped but hurt in practice and stay at 0; SIGReg, PHI-S and MGD are optional extras, also 0.

`compute()` dispatches to `_compute_anticollapse` only when `_anticollapse_on()` and the method is one of `eve`, `repa`, `softdepth`, `vae`.

The debias buffers (`debias_mean`, `debias_var`, `debias_inited`) are missing keys in the base-LM checkpoint, so a fresh build leaves them as garbage and a truthy `debias_inited` subtracts an uninitialized mean, giving NaN cosines and non-deterministically skipped microbatches.
`init_visual_distill_buffers()` resets them, called from the fresh-build branch of `load_model` only, so a Stage-2 reload carries the trained EMA (the buffers are persistent).
In-loss `isfinite` re-initialization, eps-inside-sqrt normalization, `nan_to_num` and Gram clamping are defense in depth; port them together.

A new dial touches six places: `_compute_anticollapse` and its helpers, the schema field, `_build_visual_distill_head` reading it with `getattr`, the fresh-build init call in `vlm.py`, the flattening onto `VLMConfig` in `vlm.py` (miss it and the `getattr` silently reads the default), and the no-image anchor in `compute_distill_loss`.
That anchor must emit the same component keys as `_compute_anticollapse` (single source: `head.anticollapse_keys()`), or an image-free microbatch produces fewer keys than an image-bearing one and the trainer's cross-rank `all_reduce` size-mismatches and hangs NCCL.
Step-dependent warmups read the trainer's `global_step`, mirrored once per optimizer step by `VLMTrainer._sync_distill_warmup_step` into `_ac_step`, never a per-forward counter, so they stay rank-identical under gradient accumulation.
Pinned by `tests/test_visual_distill_anticollapse.py`.

## Caption-token dropout

`model.caption_token_dropout` (`CaptionTokenDropoutConfig`: `enabled`, `p_start`, `p_end`, defaults 0.10 to 0.30) zeroes a random fraction of the supervised caption input embeddings so the model cannot predict the caption from its own preceding words.
It is applied at one point in the causal-LM `forward`, after the splice materializes `inputs_embeds` and before both loss paths, so it only fires when media is present.
Only positions with `labels != ignore_index` are eligible, labels are never changed, and the drop uses out-of-place `masked_fill`, so dropped positions get zero gradient.

The rate ramps linearly from `p_start` to `p_end` over `trainer.max_steps`, using the trainer's `global_step` mirrored once per optimizer step into the non-persistent `_caption_dropout_step` buffer by `VLMTrainer._sync_caption_dropout_step`.
When `max_steps <= 0` the rate is held at `p_end` and `vlm.py` logs a warning, so a run that wants the ramp must set `trainer.max_steps`.
The buffer is registered unconditionally, because `vlm.py` flattens the enabled flag onto `model.config` after `__init__` has run.
No current run config enables this feature.
Pinned by `tests/test_caption_token_dropout.py`.

## Cross-modal 4D masks

The `prefix_lm` and `img2q_window` modes in `xmodal_mask.py` derive a per-row prefix from the labels: the non-pad positions before the first supervised label.
`preprocess_qwen` unmasks the ChatML delimiters into the labels, including the one at position 0, and the llama3 template does the same with its header tokens, so a naive boundary lands at position 0, the prefix is empty, and the arm silently becomes plain causal attention.
`_prefix` and `build_cross_modal_mask` therefore take `prefix_skip_ids`, which `vlm.py` computes in `_cross_modal_prefix_skip_ids` for the active template and stores as `config.cross_modal_prefix_skip_ids`.
A new conversation template that unmasks structural tokens must extend this skip set.
`img2q_window`'s question-text key set must exclude learnable-query rows, so `build_cross_modal_mask` takes the splice's `query_block_ids`.
`install_xmodal_masks` writes per-layer `_xmodal_mask` plus one-shot `_xmodal_gen_mask` / `_ve_gen_mask`, and `generate()` clears all three in a `finally`; `generate()` also builds a default all-ones attention mask so the install runs when a caller omits one.
With `trainer.flex_attention`, the `image_encoder` install also stashes `_xmodal_block_mask`, a block-sparse form of the same dense mask; `sdpa_xmodal_forward` uses it only in training and only while its `dense` field is the layer's live `_xmodal_mask`, so any code that swaps the override falls back to SDPA instead of attending with a stale mask.
Pinned by `tests/test_xmodal_mask.py`.

## Learned image read depth and image self-retention (SMA-56)

`model.read_depth_mix` runs an image-only pass first (`run_image_only_backbone`, shared with `shared_image_preparation` and N4's precomputed sources), and each text layer then reads image K/V made by its own input norm and visual K/V from a softmax mix of the per-depth RMS-normalized rows.
The caption pass still carries the image rows; their attention reads the mixed K/V, so a forward hook on every decoder layer overwrites their outputs with the image-only pass's next depth, and everything downstream (final rows, retention, probes) sees the image stream.
The image-only pass equals native's image rows only when the caption pass applies the `image_encoder` mask, which needs `sdpa_xmodal`: under plain `sdpa` the `_xmodal_mask` override is ignored, image rows attend causally, and one-hot native weights no longer reproduce native reading.
`load_model` therefore rejects read depth without `sdpa_xmodal`, the `image_encoder` mask, the shared input norm, or with gradient checkpointing.
The depth logits are their own optimizer group (`read_depth_mixer`, own LR from `model.read_depth_mix.lr`, no decay), and `VLMTrainer` writes the weights to `read_depth_weights.json` in every checkpoint.
`model.image_self_retention` snapshots the image path's parameters in `train.py` after the model is built and before the trainer loads resumed weights, as a plain attribute that is absent from the state dict and the optimizer; the snapshot moves to the live parameters' device on first use, because the trainer moves only registered parameters.
Pinned by `tests/test_read_depth_self_retention.py`.

## Routed X-dist and shared-weight self-distillation (Arm R and Arm S)

`model.image_depth_router` (Arm R) hooks every decoder layer of a plain causal reader (X-dist's LM: no visual experts, `cross_modal_mask.mode=none`, plain `sdpa`).
`forward` names the image rows (`ImageDepthRouter.begin`), the pre-hook scores them and ANDs the routed-out image keys out of that layer's attention mask (rebuilding the causal mask when SDPA elided it, and keeping each skipped row's own diagonal so no query row is empty), and the output hook gives kept rows `input + gate * update` and skipped rows their input.
With `gating: hard` (SMA-58's router, the default) the keep decision is `gate > 0.5` in training and at inference alike; only kept rows get a caption gradient on their gate, and the penalty `penalty_weight * mean(gate)` reads the gates the forward kept.
That router collapsed to no kept row at any layer: a skipped row has no caption gradient, so the penalty is the only force on it (diagnosis in the SMA-58 thread).
With `gating: soft` (`exp-campaign-x-route-soft`), training processes every image row: its update is scaled by its gate and `log(gate)` (a `logsigmoid` of the logit, so it stays finite) is added to its key's logits, which turns the mask into a float bias with a gradient; the FlexAttention lever then falls back to SDPA for these layers.
At inference (`router.training` false) the 0.5 rule drops rows, and a kept row takes the same scale and key bias as in training; cached decode keeps both the key mask and the key bias.
The sigmoid temperature is a saved buffer that only training forwards set (`image_router_temperature`: 1 until `anneal_start`, log-linear to `temperature_end` at `anneal_end`, held after it), so a checkpoint scores with the temperature it trained at; the 0.5 threshold is temperature-invariant.
Three soft-gating options change only training, and training forwards copy them onto the router from the run config, so inference never sees them.
`straight_through` trains on the inference forward (only rows above 0.5 are processed or visible as keys): the output hook's scale is the inference scale in the forward, and its backward gives every row's gate `d loss / d scale`, the value of the layer update the layer computed for it anyway; a skipped row's key gets no gradient.
`soft_keys` (with `straight_through`, SMA-61 arm H) keeps every image row visible as a key in training with its `log(gate)` bias, the soft forward's key path, while updates keep the inference rule; a skipped row's key then gets the caption gradient through its bias, and the training forward differs from inference only in the closed rows' keys, whose bias falls toward minus infinity as the anneal closes their gates.
`grad_floor` floors `d gate / d logit` (pre-temperature) in the backward (`_FlooredGate`), so a gate the anneal saturated still moves; on a floored row the key-bias path takes `max(1 - g, min(floor / g, 1))` as `d log g / d logit`, the floored factor through `d log g = d g / g` capped at 1, because uncapped `floor / g` blows up as a closed gate goes to 0 (run F's grad-norm spikes, up to 7.5e9, in svlm-route-value-gate).
`penalty_layer_weights` (SMA-61 arm P; empty by default, which prices every layer 1) multiplies each layer's gates in the penalty, `penalty_weight * mean(weight[l] * gate)`, with the mean still over every image row and layer, so a layer with weight 0 keeps its rows for free; `load_model` requires one non-negative weight per routed layer, and the logged `route_gate` and `route_keep_lXX` stay unweighted.
`VLMTrainer` stops a routed run (`RouteBlindError`) after `blind_alarm_logs` consecutive logged steps with keep 0 at every layer from `penalty_start` on, and logs the streak as `route_blind_logs`.
Generation stashes the prompt's image rows (`_image_router_gen_rows`), the prefill keeps each layer's key mask, and cached decode steps extend it with visible text keys, so the KV cache never exposes a routed-out row; `generate` clears the router at the end.
Training masks rows rather than gathering them, so it saves no compute or memory; the prefill FLOPs and image KV come from the recorded keep fractions (`ImageDepthRouter.summary`, written by `paper_heldout_score.py`).
`run_prepared_backbone` names the rows too, so every scorer built on it routes like `forward`.

`model.self_distill` (Arm S) adds a second pass to the chunked training loss of an N-dist model and no parameters.
Under the `image_encoder` mask the single pass's image rows never see the text, so its final-norm image rows are the image-only pass; `self_distill_two_pass_embeds` rescales them to their stem RMS and splices them in, and `plain_reader_pass` clears the per-layer cross-modal masks, the visual-expert routing mask and the mixed MRoPE positions, so the second pass is a plain causal pass on the text weights over the base mask.
Both passes train on caption CE; the KL teacher is the second pass detached, so the KL reaches only the single pass, while the second pass's CE reaches the image stream through the spliced rows.
Inference and generation run the single pass; `model.config.self_distill_eval_path = "two_pass"` (an eval-time attribute, never saved) makes `forward` and `run_prepared_backbone` score the two-pass path instead (`paper_heldout_score.py --self-distill-path two_pass`).
Pinned by `tests/test_route_selfdistill.py`.

Two options serve a model meant to run its two-pass path at inference (SMA-65).
`self_distill.single_pass_ce: false` (which requires `kl_weight: 0`) drops the single pass's caption CE before any vocabulary projection, so the loss is the two-pass CE alone and the single pass trains only through the image rows it hands to the second pass; the logged components then carry no `caption_single_ce` or KL.
`self_distill.second_pass_image_reader` adds a per-layer W_O to `SelfDistillTeacher` (`reader_o`, zero at a fresh build) and wraps each attention forward: unarmed it is the class forward, and `plain_reader_pass(model, image_block_ids)` arms it, so the single pass never runs it.
Armed, the forward recomputes the class forward's plain read with the same operations (the rotary resolved as a module global, so the fused-rotary lever applies) and adds, on text queries only, a softmax over the call's image keys alone with the same Q, K and V, through the layer's W_O; a zero W_O is exactly the plain two-pass path.
Every second-pass call site passes the pass's image rows; text-only calls pass none, and cached decode steps read the prompt's image keys from a per-layer boolean record kept from the prefill, which `generate` clears.
Pinned by `tests/test_twopass_reader.py`.

`self_distill.second_pass_separate_sources` (SMA-66, requires the reader) makes it R-SEP proper: the plain read of text queries also drops the image keys, so second-pass text reads text keys in one softmax and image keys only through the separate softmax and W_O; image rows and text before the first image key keep the plain read.
A fresh reader then leaves the second pass's text rows independent of the image, but the loss is not: on the image-first caption template the last image row predicts the first caption token, and it still reads the image rows as in P.
It is structural and serialized (`self_distill_second_pass_separate_sources`), checked against the run config on load like the other teacher options.
Pinned by `tests/test_thesis_controls.py`.

Two more options split the second pass at a layer n, behavior only, saved in `config.json` so scoring and generation run what training ran (the P early-read arms, `experiments/2026-11-10-p-early-read-arms`).
`self_distill.second_pass_text_image_cut_layers: n` (Arm A) gives layers 1..n an attention pre-hook, installed by `second_pass_early_read` inside `plain_reader_pass`, that removes every text-query edge to an image key except each sample's first image row, the attention sink; it edits the mask the call carries, or builds the causal one where SDPA would run causal.
The prefill keeps the cut keys on the model (`_self_distill_cut_record`), cached decode steps cut the same prompt keys, and `generate` clears the record.
`self_distill.second_pass_image_insert_layer: n` (Arm M, which requires the cut at the same n) keeps layer 1's input rows for the image rows but the sink and puts them in place of those rows entering layer n + 1, each rescaled to the RMS of the row it replaces (detached), so nothing reads what layers 1..n made of them.
Both are refused with the second-pass image reader, and C1's evaluation splits (`devtools/two_pass_split.py`) refuse a model that runs either.
Pinned by `tests/test_twopass_early_read.py`.

## Self-describing checkpoint fields

Inference rebuilds prompts and masks from the saved `config.json`, so any field that records how the model was trained must be correct on both the fresh-build and reload paths of `load_model`.
`vlm()` refreshes these from the composed config after load: `image_position`, `learnable_query_placement` (a Stage-2 SFT may flip `after_image` to `after_text` while loading a Stage-1 checkpoint), the `cross_modal_mask_*` dials, and `cross_modal_prefix_skip_ids`.
Add any new self-describing field to that refresh, and do not rename model config keys without a load-time compatibility shim.

## Load-time guards

- `require_generation_modules` (`vlm.py`) fails at load when generation training is enabled on a reloaded understanding-only checkpoint, instead of crashing on `None` generation modules mid-run.
- `load_model` rejects `visual_distill` on a model with a `vision_model`, because encoder-backed models carry no per-patch `image_position_ids`.

## Other correctness rules

- Both loss paths (chunked CE and the Hugging Face loss) must drop `self.config.ignore_index`, never a hard-coded value.
- `floating_point_ops` sees `image_position_ids` either as a list of `(N_i, 2)` tensors or as one stacked `(B, N, 2)` tensor, so test `is not None`, never truthiness; each `<query>` counts as `num_query` rows.
- Auto-resume prefers a checkpoint with optimizer state: `_checkpoint_is_resumable` (`train.py`) treats model-only snapshots as non-resumable, `_resolve_auto_resume_checkpoint` falls back to the newest older full checkpoint, and with none, DDP resumes weights only with a warning while DeepSpeed/FSDP skip auto-resume; pinned by `tests/test_milestone_checkpoints.py` and `tests/test_model_bugfixes_t3.py`.
- `preprocess_qwen` reads the first turn's role as `source[0].get("from") or source[0].get("role")`, and re-reads `source[0]` after stripping a leading system turn.
- Qwen3-backbone native checkpoints serialize `bos_token_id=None`, which Hugging Face `generate()` can reject; `load_model` in `inference/eval.py` pins bos to `pad_token_id` (else `eos_token_id`) for bookkeeping only.
    This is latent under the pinned transformers but one version bump away from firing; pinned by `tests/test_inference.py::test_load_model_pins_bos_for_none_bos_qwen3`.

## Token budgets and config checks

Comparable arms hold effective tokens constant: `max_steps = effective_tokens / (batch_token_budget * world_size)`.
The energon budgets `24000` (caption pretraining, the `energon-bee-stage2-wds.yaml` default) and `14000` (SFT) were checked not to run out of memory on A100-80GB, where `32000` / `20000` did; re-verify when the GPU or model changes.
Check a new or edited config with `uv run python -m vlm -cn <config> --cfg job` before launching: the structured schema rejects a misspelled key at compose time rather than at train launch.
