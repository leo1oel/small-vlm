# CPU closeout of the 32 completed probes

This directory records the 2026-10-21 collection and analysis only. It submits no jobs and invokes no probe, training, step-0 or historical release controller. The approved head remains `aec74eead28ebb702aad60e6750a55fc8facfd64`.

- `plan.json`: exact approved 32 inputs, original public worker locations and available archived receipt pins.
- `collect_and_analyze.py`: verifies all original outputs and checkpoint receipts, creates a separate results checkout, then runs the unchanged approved `geometry_stats.py` once with 2,000 shared draws and 20 milestone-versus-step-0 pairs. Its invocation marker is consumed. The CPU child has a 2 GiB address-space limit and one BLAS thread.
- `finish_collection.py`: the collection-only continuation after the first script encountered a missing sibling-module import (`wandb_runs`). Adding the approved `devtools` directory to `sys.path` matches the normal CLI. The original script and bootstrap bytes are preserved; no statistics or GPU work was repeated. Its invocation marker is consumed too.
- `transfer.py`: transfers the collected public files with SSH stdin/base64 and verifies both stored SHA256 and every original decompressed byte stream against `collected.json`. Does not overwrite existing transfers.
- `report.py`: reads the collected bootstrap output to render the two specified figures and export all per-layer accuracies, paired decisions and seed spreads. It performs no new fitting or bootstrap.

The immutable launch checkout and NAS originals are unchanged. The results checkout is `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-results-pr72-closeout-20261021-a01`. The original analysis output is `<output_root>/stats.json`; its byte-identical collect source is `<output_root>/statistics-closeout-20261021-a01/stats.json` so collection cannot recurse into model/checkpoint directories. The bootstrap output's generic `n_images: 0` counts optional COCO geometry features, which this centroid-only experiment does not request; all 32 centroid inputs contain the same ordered 5,000 validation images.

Execution and transfer evidence is in [the closeout evidence directory](../evidence/closeout-20261021-a01/). Do not reinvoke the consumed collection/analysis controllers. Original worker and native-job records are terminal historical evidence, not monitoring targets.
