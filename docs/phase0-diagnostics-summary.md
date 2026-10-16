# Phase-0 diagnostics: what the five finished experiments change in the draft

Cross-experiment summary of the five Phase-0 diagnostics that have reached `results`, written for the draft revision and for the Gate-A funding decisions.
All five are analysis-only runs on existing checkpoints: no new training, one seed per arm, and no claim here is a statement about a matched fp32 comparison (E1.1 / SMA-10 provides those).

| Experiment                                                                                                                       | Question                                                                         | PR                                                    | Status  |
| -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ----------------------------------------------------- | ------- |
| [2026-10-14-p0-coco1000-caption-token-rederive](../experiments/2026-10-14-p0-coco1000-caption-token-rederive/README.md) (SMA-11) | Do the COCO-1000 claims keep their sign on caption tokens only?                  | [PR 46](https://github.com/leo1oel/small-vlm/pull/46) | results |
| [2026-10-14-p0-message-norms-layer-cuts-fp32](../experiments/2026-10-14-p0-message-norms-layer-cuts-fp32/README.md) (SMA-13)     | Do the Section-5 message-norm and layer-cut tables hold on fp32 checkpoints?     | [PR 57](https://github.com/leo1oel/small-vlm/pull/57) | results |
| [2026-10-14-p0-n3-readability-geometry](../experiments/2026-10-14-p0-n3-readability-geometry/README.md) (SMA-14)                 | Does cross-modal CKA predict image use better than the ImageNet probe?           | [PR 55](https://github.com/leo1oel/small-vlm/pull/55) | results |
| [2026-10-14-p0-pt5-dispersion-geometry](../experiments/2026-10-14-p0-pt5-dispersion-geometry/README.md) (SMA-15)                 | Do native image rows and visual messages sit far from the text rows' dispersion? | [PR 54](https://github.com/leo1oel/small-vlm/pull/54) | results |
| [2026-10-14-p0-portal-step0-tests](../experiments/2026-10-14-p0-portal-step0-tests/README.md) (SMA-16)                           | Does a training-free PORTAL init remove the worse-than-blind step-0 penalty?     | [PR 59](https://github.com/leo1oel/small-vlm/pull/59) | results |

Metrics, as the specs use them: the **shuffle gap** is the shuffled-image minus correct-image caption NLL (the image-specific term), the **blank gap** the no-image minus correct-image NLL, and **write** the visual message's RMS over the residual; larger shuffle gap means more image use.
Two recorded bugs drive most of the changes: **B4**, the EOS target counted in every published COCO-1000 number (18-23% of the tokens), and **B1**, bf16 AdamW updates in the pre-fp32 checkpoints.

## Headline

- **No Phase-0 result contradicts H\*** (most of the native-vs-encoder gap is the visual prior; the in-backbone connection costs little once training is numerically sound), and three of them support it: the fp32 numerics rewrite, the geometry match between the native control and the external ARM-E arm, and the step-0 penalties turning out to be initialization effects. The interface term itself is still unmeasured; E1.1 (SMA-10) is the test.
- **Section 5's "native visual messages are too weak" mechanism has to be rewritten.** With bf16 masters it reproduces exactly as published; with fp32 masters the native message is no longer small at the probe position. What is left is a *partial handoff* plus message *unevenness*, not message size.
- **Six published claims change** (three COCO-1000 reversals on caption tokens, two fp32 reversals in Tables 8 and 11, one "no effect" row that is now detectable), and two mechanisms lose their explanation (read shock as a K/V moment mismatch; readability geometry as a cause).
- **PT2 is dead, PT1 is funded for X-dist.** A closed-form connector removes the external arms' step-0 penalty almost exactly; the native K/V moment match removes a quarter of the transplant's and makes the prior-free arm worse.
- **Metric hygiene is now part of every claim**: caption-token NLL (not with-EOS), the shuffle gap (not the blank gap) for reader claims, trimmed kappa (not raw) for norm spread, and image use (not CKA) as the dependent variable.

## What must change in the draft

### Reversed claims

| Claim                                                                      | Where              | As published            | Phase-0 value                        | Source |
| -------------------------------------------------------------------------- | ------------------ | ----------------------- | ------------------------------------ | ------ |
| T3.6 gated reader - external ARM-E, shuffle gap                            | Table 3 context    | +0.040 [-0.001, +0.079] | **-0.142 [-0.182, -0.102]**          | SMA-11 |
| PC.1 fp32 conditional - fp32 control, blank gap                            | precision controls | +0.089 [+0.067, +0.110] | **-0.052 [-0.076, -0.029]**          | SMA-11 |
| PC.3 fp32 control - bf16_legacy control, correct NLL                       | precision controls | -0.109 [-0.152, -0.069] | **+0.072 [+0.028, +0.115]**          | SMA-11 |
| T8.1 native messages are small: L28 write, external ARM-E - native control | Table 8            | +0.025 [+0.025, +0.026] | **-0.035 [-0.037, -0.034]**          | SMA-13 |
| T11.1c conditional reader writes more than the control at L28              | Table 11           | +0.116 [+0.115, +0.116] | **-0.016 [-0.017, -0.015]**          | SMA-13 |
| T3.1 learned gains - no reader, shuffle gap ("no difference")              | Table 3            | +0.005 [-0.001, +0.011] | +0.007 [+0.000, +0.014] (detectable) | SMA-11 |

Per claim, what to write instead:

- **T3.6.** The with-EOS +0.040 was the EOS target's work. On caption tokens the external ARM-E arm reads the image *more* than the gated reader (shuffle gap 0.829 vs 0.687), so "the gated reader catches up with the external encoder" cannot be claimed in any form.
- **PC.1.** The conditional reader's advantage over the control survives on the shuffle gap (+0.179 [+0.158, +0.201], PC.2) and reverses on the blank gap. Cite the shuffle gap and drop the blank-gap sentence.
- **PC.3.** fp32 still reads the image far more (shuffle +0.605, blank +0.691), but `bf16_legacy` has the *lower* correct-image caption-token NLL. Its edge is a stronger caption prior, not better image use; the draft's fp32-wins-everywhere wording needs this split.
- **T8.1.** Re-scope it to caption positions. At the probe's last token the fp32 native L28 message is 7.6% of the residual against the external arm's 4.0% (bf16 masters: 1.5%), so "native messages are small" is false there; at the reading layers L13-L20 of COCO-1000 and ReCap-256 the external messages are still larger (**T8.4a +0.073 [+0.072, +0.073]**, **T8.4b +0.059 [+0.059, +0.060]**, both new measurements). The claim holds while reading captions and not at the probe.
- **T11.1c.** The conditional reader's write advantage moved to the middle layers: +0.026 at L14 and +0.087 at L21 (T11.1a/b hold), -0.016 at L28. Its text state is still the most class-readable of the arms (70.6%, +18.4 over the control).
- **T3.1.** Gains alone raise the shuffle gap by +0.007, statistically detectable but negligible; "no effect" stays fair in magnitude if the wording becomes "detectable but negligible".

Also an artifact to remove rather than a claim to reverse: the **external ARM-E arm's near-zero blank gap** (+0.026 with EOS) is +0.776 on caption tokens, close to its shuffle gap. Any sentence built on "the external arm barely needs the image" goes.

### Mechanism rewrites

- **Section 5, "messages are too weak" (SMA-13, SMA-15).** The bf16-era picture was numerics: the same control config with bf16 masters reproduces it (write 1.5% at L28, text state 31.6% class accuracy), and fp32 masters raise the write fivefold, the text state by 20.6 points and the COCO no-cut shuffle gap from 0.153 to 0.817 (+0.664 [+0.620, +0.708]). What remains in fp32 is two things: a **partial handoff** — the L28 message is 12.8 points more class-readable than the text state it enters (T8.2) and a gain of 64 recovers +12.8 points (T8.3), while for the external ARM-E arm the text state already sits at the message's level (53.2% vs 49.8%) — and **uneven messages**: trimmed message kappa 0.71 (control), 0.71 (direct-ce), 0.96 (direct-distill) against 0.22 and 0.21 in the external arms, with write 1.8-4.6% native against 11.9-14.6% external. Write the mechanism as spread plus handoff, not size.
- **Direction is not the problem (SMA-15).** Native image rows are *not* farther from the text rows in cosine dispersion than the external arms' - on the primary pair they are closer (omega -0.006 [-0.009, -0.004]), and the external arms' image rows are the farther ones (omega 0.07-0.09 against the caption rows' 0.10). Any claim that native image rows are geometrically unreadable in direction goes; the anomaly is the messages' norm spread (+0.494 [+0.477, +0.510] in trimmed kappa).
- **Read shock is not a moment mismatch (SMA-16).** A per-layer K/V moment match removes only 2.2 of N-dist's 8.328 nats/token (to +6.126), and for the prior-free native arm the PORTAL stem plus the match makes the start *worse* (+3.138 to +4.101, paired +0.963 [+0.681, +1.247]). Most of the transplant's penalty comes from what the transplanted K/V carry, not from their first two moments.
- **Step-0 penalties are initialization effects, not evidence about the trained gap (SMA-16).** PORTAL takes X-sig from +1.975 to +0.016, X-dist from +3.225 to +0.006 and X-none from +4.502 to +0.538 - and under PORTAL the image-specific term is zero everywhere (-0.005 to -0.001): the penalty disappears because the image tokens stop disturbing the language model, not because they inform it. The draft must not read a step-0 penalty as a statement about final image use.
- **Readability geometry explains nothing (SMA-14).** Reading-layer debiased CKA correlates with image use at Spearman 0.20 [-0.03, 0.26] against the best centroid probe's 0.66 [0.54, 0.71], and beats the probe in 0% of 2,000 draws (difference -0.46 [-0.69, -0.29]), failing the pre-registered rule (CKA rho >= 0.8, probe < 0.5). N3 is descriptive only. Two details worth keeping in the text: CKA fails outright on the direct pair (`direct-distill` has nearly the highest CKA, 0.307, and the smallest image use, 0.065 nats/token), and the conditional reader raises image use by +0.072 [+0.065, +0.079] at unchanged CKA (-0.005 [-0.017, +0.007]), so the reader's gain is a reading effect, not a representation effect. The unpaired FOSCTTM stays at 0.37-0.64 against a chance 0.5 and is dropped.

### Scope and wording fixes

- **Attribute the bf16-era numbers to numerics, not to the native design.** Wherever the draft explains a small write or a small shuffle gap by the encoder-free architecture, the matched `control-bf16` row shows the same config does that under bf16 masters (bug B1).
- **Norm-spread claims must say "trimmed".** Untrimmed kappa is dominated by massive-activation rows, and the sink sits in different places per arm: caption rows in every native arm (kappa 2.7-3.0, 0.09-0.13 trimmed), image rows in both external arms (4.0-4.6, 0.06 trimmed). The native models moved the sink out of the first sequence position into the text.
- **Table 2's rows need no re-derivation**: their checkpoints use the newline terminal contract, whose terminal newline merges into the final punctuation token, so their published numbers already cover all tokens.
- **Design report section 4** holds on caption tokens, but note that R4.1 changes sign with the metric: the external ARM-E arm reads more than the fp32 native control by +0.095 [+0.064, +0.124] on caption tokens, against -0.063 with EOS. The SigLIP2-over-ARM-E gap halves (+0.497 to +0.241) and stays large.

## What holds

| Claim                                                             | Where              | Published               | Phase-0                          |
| ----------------------------------------------------------------- | ------------------ | ----------------------- | -------------------------------- |
| T2.1 frozen external - native FFN, shuffle gap                    | Table 2            | +0.557 [+0.521, +0.592] | unchanged (no EOS target)        |
| T2.2 trained external - native FFN, shuffle gap                   | Table 2            | +0.410 [+0.376, +0.443] | unchanged (no EOS target)        |
| T3.3 separate W_O - no reader                                     | Table 3            | +0.430 [+0.392, +0.467] | +0.479 [+0.438, +0.518]          |
| T3.5 gated - ungated reader                                       | Table 3            | +0.078 [+0.058, +0.101] | +0.081 [+0.060, +0.106]          |
| PC.2 fp32 conditional - fp32 control, shuffle gap                 | precision controls | +0.162 [+0.142, +0.182] | +0.179 [+0.158, +0.201]          |
| PC.4 fp32 - bf16_legacy control, shuffle gap                      | precision controls | +0.531 [+0.494, +0.567] | +0.605 [+0.565, +0.644]          |
| DP.1 direct CE + distill - CE                                     | direct pair        | +0.053 [+0.040, +0.066] | +0.060 [+0.046, +0.075]          |
| T8.2 the L28 message is more class-readable than the text state   | Table 8            | +0.236                  | +0.128 [+0.082, +0.176]          |
| T8.3 gain 64 raises text-state class accuracy                     | Table 8            | +0.124                  | +0.128 [+0.078, +0.178]          |
| T11.1a/b the reader writes more at L14 / L21                      | Table 11           | +0.093 / +0.138         | +0.026 / +0.087                  |
| T11.2a/b the reader's L21 / L28 text state is more class-readable | Table 11           | +0.178 / +0.344         | +0.042 / +0.184                  |
| T11.3 the reader puts less attention mass on the image at L14     | Table 11           | -0.030                  | -0.033 [-0.033, -0.032]          |
| T12.1a/b the reader reads the image more, no cut                  | Table 12           | +0.377 (published)      | +0.201 COCO / +0.083 ReCap       |
| T12.2 both depth halves read                                      | Table 12           | -                       | holds in every arm and both sets |
| T12.3 the full cut leaves no gap                                  | Table 12           | -                       | +-0.000 everywhere (sanity)      |

Two structural findings survive the move to fp32 and are worth keeping as they are:

- **Reading is spread over the depth and concentrated in the middle third.** Cutting \[0, 14) removes 70-84% of the COCO shuffle gap in the transplanted and external arms; cutting \[0, 21) leaves nearly nothing for the native control (0.002) but 0.109 for the external arm, whose reading extends further into the late layers.
- **Provenance is clean.** SMA-13's anchor rerun reproduced all 206 of the bf16-era E5 metrics exactly; SMA-11's ten new scorings reproduce the stored with-EOS sums bit for bit (largest per-sample difference 0.0); SMA-16's baselines reproduce the read-shock scout's step-0 values (+1.98, +3.22, +8.32) to the second decimal.

## What it means for the campaign

- **E1.1 (SMA-10) is now the hinge.** Three Phase-0 results point at H\*, but all of them are either about numerics, about geometry or about step 0; the interface term X-dist - N-dist is unmeasured. Gate A's funding of PT3/PT7, D2.2, D2.3, D2.5, D2.7 and N6 still waits on it.
- **PT1: fund X-dist with a PORTAL connector.** X-sig misses the pre-registered rule by 0.010 nats/token (interval [+0.010, +0.022], 0.8% of its baseline penalty); SMA-16 recommends including it anyway, since every Phase-2 external arm would use the same init - a captain's call against the rule as written.
- **PT2: dropped for N-dist and N-none, and PT7 loses its PT2 component.** Note the order of evidence: SMA-15 recommended funding PT2 on the strength of the message norm spread, and SMA-16 then measured the moment match and it failed. The norm-spread anomaly is real but needs a different lever.
- **D2.8's readers and PT6 stay secondary**, to be judged on E1.1's interface term - and, when they are judged, on message kappa *and* write: the existing conditional reader already brings message kappa to the external level (-0.003 [-0.019, +0.012]) while leaving write small (4.0%), so a reader that also raises write is the open question.
- **D2.3 (teacher choice) has no geometry argument left.** SigLIP2's alignment with the LM is already high - the frozen teacher's features reach CKA 0.465 with the base Qwen3-0.6B's L23 caption states, about what the caption-trained SigLIP2 tower reaches with its own LM - so caption training adds little cross-modal alignment, and the SigLIP2-vs-DINOv3 ranking stays open because DINOv3's weights are gated. Fund it only if E1.1's prior term is large and the weights are obtained.
- **PT1/PT2-style work is judged on image use, not CKA**: a moment match that moves CKA without moving image use does not count as success.
- **The running diagnostics inherit two handles**: SMA-17 measures where reading sits relative to encoding depth, which now has a controlled fp32 counterpart in SMA-13's cut structure; SMA-18's primary metric became the share of the *positive* per-token deficit after its smoke found the native control ahead of the SigLIP2 reference on most tokens.

## Caveats

- **One seed per arm** in all five experiments; intervals cover image sampling only.
- **Bug B1**: the Table 2/3 rows, the external ARM-E arm's LM and the external SigLIP2 checkpoint are bf16-era, so the external rows are not matched fp32 references. SMA-11's findings are claims about the draft's evidence, not about fp32 behaviour.
- **Bug B4** is the reason the COCO-1000 numbers moved at all; caption-token NLL is the primary metric from now on (design report section 14, decision 3).
- **Bug B3**: the 0.6B Stage-1 checkpoint that N-dist and X-dist transplant was distilled from a bf16-computed teacher (label-noise note).
- **bf16 inference** in SMA-13's handoff audit and layer cuts and in SMA-15's geometry, as the bf16-era protocols ran them.
- SMA-13's **T12 references are on a different set and metric** (E5 ImageNet, E6 twelve fixed images with EOS) than its fp32 values, so the published 0.377 and the fp32 0.201/0.083 are not a like-for-like pair.
- SMA-13's **ReCap-256 cuts ran without the per-image runtime checks** (a float32 repeat check that its own long captions trip); every COCO-1000 cut kept them.
- SMA-14 and SMA-15 rest on **six and six arms** respectively, so their correlations and orderings are descriptive; SMA-14's CKA is debiased linear CKA on pooled states.
- SMA-16 is **step 0 only**, with PORTAL statistics from 1,024 images of each arm's own stream.
- **ReCap-256 overlaps the training stream**, as everywhere in tier A.
