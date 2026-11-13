# SMA-66 training diagnostics

Prepared from the three accepted, complete public full-precision training curves.
Each Azure-verified archive and every member were matched to their previously
accepted SHA256 identities, and all 22,667 optimizer steps were checked in order.
The original step-880 gradient-guard values are recomputed exactly before plotting.

`training-loss.png` shows every reported Trainer loss and a labelled trailing
100-step mean. It does not substitute pooled `caption_two_pass_ce` for Trainer loss.
`post-warmup-gradient-check.png` shows the original, already-passed check.
`training-resources.png` plots reported cumulative training runtime and the cumulative
maximum of reported per-step CUDA allocation peaks. Runtime is not the complete
platform allocation or staging time.

These are training diagnostics, not held-out comparisons or scientific acceptance.
They are prepared for the final results report; no new job, seed or arm was run.
Raw curves remain on NAS, Azure and in the final trainer states; the verified local archives
remain unchanged. The rendering environment is separate from the frozen training runtime.
