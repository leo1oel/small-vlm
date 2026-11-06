---
id: 2026-11-03-reader-variants
title: Conditional image reader and five reader variants on the CE-only N-dist recipe at 0.6B
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-reader-rce)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: On SMA-58's CE-only N-dist recipe at 0.6B, does a text-to-image reader (the conditional image reader or one of five variants) lower COCO-1000 caption NLL by a counting amount through image use, and which reader mechanism carries it?
pr: https://github.com/leo1oel/small-vlm/pull/93
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-60
# Becomes exp/sma-12-2026-11-03-reader-variants when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-60-2026-11-03-reader-variants
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 970547bc7aa9cfbf8fbd30ad11456fc47d336790
config: exp-campaign-n-reader, -n-reader-avr, -n-reader-sep, -n-reader-text-kv, -n-reader-kv-copy, -n-reader-gains (the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed 42 --no-eval [--mode smoke|full], then devtools/eval_tier_a.sh per checkpoint
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-11-03-reader-variants
gpu_budget: 6 jobs x 4 GPUs x about 3.7-4.8 h, about 102 GPU-h for training (one seed per arm), plus smoke (about 2 GPU-h), tier-A evaluation (about 12 GPU-h) and 18 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {"id": "174921233813cae8", "arm": "n-reader-avr", "kind": "eval", "state": "COMPLETED"}
  - {"id": "b348d1ebe6b7dc7a", "arm": "n-reader-gains", "kind": "eval", "state": "COMPLETED"}
  - {"id": "a47c8ab3105f9e01", "arm": "n-reader-kv-copy", "kind": "eval", "state": "COMPLETED"}
  - {"id": "461d30925190441b", "arm": "n-reader-sep", "kind": "eval", "state": "COMPLETED"}
  - {"id": "e3cafbbdb6f18037", "arm": "n-reader-text-kv", "kind": "eval", "state": "COMPLETED"}
  - {"id": "269e66f426693cb0", "arm": "n-reader", "kind": "eval", "state": "COMPLETED"}
  - {"id": "deb36f4db1a54e79", "arm": "n-reader-sep", "kind": "train", "state": "COMPLETED"}
  - {"id": "e677fba279057a25", "arm": "n-reader-text-kv", "kind": "train", "state": "COMPLETED"}
  - {"id": "616f4ff0a23eb9ae", "arm": "n-reader-avr", "kind": "train", "state": "COMPLETED", "attempt": "warmup-r03", "final_step": 22667}
  - {"id": "f20072fe8918cb94", "arm": "n-reader-gains", "kind": "train", "state": "COMPLETED", "attempt": "warmup-r03", "final_step": 22667}
  - {"id": "7a2218135ba19c34", "arm": "n-reader-kv-copy", "kind": "train", "state": "COMPLETED", "attempt": "warmup-r03", "final_step": 22667}
  - {"id": "69f4547aeb946473", "arm": "n-reader", "kind": "train", "state": "COMPLETED", "attempt": "warmup-r03", "final_step": 22667}
  - {"id": "f74680a64e114b7d", "arm": "n-reader-sep", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED"}
  - {"id": "361f9eefedf20f59", "arm": "n-reader-text-kv", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED"}
  - {"id": "5d232aa8eeceb561", "arm": "n-reader-sep", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED"}
  - {"id": "c639d3aa76464083", "arm": "n-reader-text-kv", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED"}
  - {"id": "9fa62e4d4d9c8715", "arm": "n-reader-sep", "kind": "eval", "part": "likelihood", "step": 22667, "state": "COMPLETED", "attempt": "score-tail-a02"}
  - {"id": "5b6c383399022868", "arm": "n-reader-text-kv", "kind": "eval", "part": "likelihood", "step": 22667, "state": "COMPLETED", "attempt": "score-tail-a02"}
  - {"id": "a19badb5e67bbbd4", "arm": "n-reader-sep", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "judge-input-a02"}
  - {"id": "ac09b3d2ba515067", "arm": "n-reader-text-kv", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "judge-input-a02"}
  - {"id": "d17cee8ccbc56033", "arm": "n-reader-sep", "kind": "eval", "part": "centroid", "step": 1000, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "391cb434c78600a0", "arm": "n-reader-sep", "kind": "eval", "part": "centroid", "step": 2500, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "8ddcdcec6d29a48b", "arm": "n-reader-sep", "kind": "eval", "part": "centroid", "step": 5000, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "16fdc8bd69685ca5", "arm": "n-reader-sep", "kind": "eval", "part": "centroid", "step": 10000, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "495a77280e27708e", "arm": "n-reader-text-kv", "kind": "eval", "part": "centroid", "step": 1000, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "2294ecdbe6ce8e39", "arm": "n-reader-text-kv", "kind": "eval", "part": "centroid", "step": 2500, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "ab813ad275700824", "arm": "n-reader-text-kv", "kind": "eval", "part": "centroid", "step": 5000, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "f965e7e654052913", "arm": "n-reader-text-kv", "kind": "eval", "part": "centroid", "step": 10000, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "ec4b77c3c0c231c5", "arm": "n-reader-sep", "kind": "eval", "part": "centroid", "step": 22667, "state": "COMPLETED", "attempt": "centroid-a04"}
  - {"id": "e385b67e7f9e457f", "arm": "n-reader-text-kv", "kind": "eval", "part": "centroid", "step": 22667, "state": "COMPLETED", "attempt": "centroid-a04"}

  - {"id": "9ec715d45349035e", "arm": "n-reader-sep", "kind": "eval", "part": "geometry", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "bcde2d106f73fa70", "arm": "n-reader-sep", "kind": "eval", "part": "geometry", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "41c1c608e431b5d5", "arm": "n-reader-sep", "kind": "eval", "part": "geometry", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "75e848df442f11bb", "arm": "n-reader-sep", "kind": "eval", "part": "geometry", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "dba5d7fac36a255f", "arm": "n-reader-sep", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "3ededdce525aa6fc", "arm": "n-reader-text-kv", "kind": "eval", "part": "geometry", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "6244d414d8f9c2b9", "arm": "n-reader-text-kv", "kind": "eval", "part": "geometry", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "a50c080ced3b046c", "arm": "n-reader-text-kv", "kind": "eval", "part": "geometry", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "77f5d939785db65f", "arm": "n-reader-text-kv", "kind": "eval", "part": "geometry", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "216f44734eac32f6", "arm": "n-reader-text-kv", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "dd33f0e26bc19dee", "arm": "n-reader", "kind": "eval", "part": "geometry", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "a575b36f78c21c45", "arm": "n-reader", "kind": "eval", "part": "geometry", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "a6f216268cbd2f49", "arm": "n-reader", "kind": "eval", "part": "geometry", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "bcc00d54c5ff1cd4", "arm": "n-reader", "kind": "eval", "part": "geometry", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "8c6370995f481a42", "arm": "n-reader", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "681226182a07b43f", "arm": "n-reader", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "85c8d101bbe6cac6", "arm": "n-reader", "kind": "eval", "part": "nongeo-scores", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "14f1d23046f08470", "arm": "n-reader", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "9841d494122a11e2", "arm": "n-reader", "kind": "eval", "part": "nongeo-milestone", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "1dc834eca1666fca", "arm": "n-reader", "kind": "eval", "part": "nongeo-milestone", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "6844f1099e2873c4", "arm": "n-reader", "kind": "eval", "part": "nongeo-milestone", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "691be365e8341a7d", "arm": "n-reader", "kind": "eval", "part": "nongeo-milestone", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "7d61352cd8599fed", "arm": "n-reader-avr", "kind": "eval", "part": "geometry", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "d208d114ed8f5797", "arm": "n-reader-avr", "kind": "eval", "part": "geometry", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "07ce36d7670090a5", "arm": "n-reader-avr", "kind": "eval", "part": "geometry", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "990f85334121323d", "arm": "n-reader-avr", "kind": "eval", "part": "geometry", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "c9954c82713be9d0", "arm": "n-reader-avr", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "9184b092ac469acc", "arm": "n-reader-avr", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "28557e03b7a2cf9e", "arm": "n-reader-avr", "kind": "eval", "part": "nongeo-scores", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "ff69a305815e23a9", "arm": "n-reader-avr", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "8a867a441c239048", "arm": "n-reader-avr", "kind": "eval", "part": "nongeo-milestone", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "b78ad2133f9cc30c", "arm": "n-reader-avr", "kind": "eval", "part": "nongeo-milestone", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "bac01ed0d1e16b78", "arm": "n-reader-avr", "kind": "eval", "part": "nongeo-milestone", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "8be9b37f93574883", "arm": "n-reader-avr", "kind": "eval", "part": "nongeo-milestone", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "0ebf89aaadcb5fb6", "arm": "n-reader-gains", "kind": "eval", "part": "geometry", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "8a7f1cc14dd24bb6", "arm": "n-reader-gains", "kind": "eval", "part": "geometry", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "00565b91a96a4fc0", "arm": "n-reader-gains", "kind": "eval", "part": "geometry", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "42fe4dca768e4d19", "arm": "n-reader-gains", "kind": "eval", "part": "geometry", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "6c560ddda43b74be", "arm": "n-reader-gains", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "603d04f46576de25", "arm": "n-reader-gains", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "40d1d50d55249096", "arm": "n-reader-gains", "kind": "eval", "part": "nongeo-scores", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "0e82c170d63c7d4c", "arm": "n-reader-gains", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "3a8d80034aac71e9", "arm": "n-reader-gains", "kind": "eval", "part": "nongeo-milestone", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "53e2435a2bdeee60", "arm": "n-reader-gains", "kind": "eval", "part": "nongeo-milestone", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "0aa710521acff70b", "arm": "n-reader-gains", "kind": "eval", "part": "nongeo-milestone", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "c56f5c252ad618d8", "arm": "n-reader-gains", "kind": "eval", "part": "nongeo-milestone", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "29e7bdbc35d2e200", "arm": "n-reader-kv-copy", "kind": "eval", "part": "geometry", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "2d470023c4053d96", "arm": "n-reader-kv-copy", "kind": "eval", "part": "geometry", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "622a07b891a268e3", "arm": "n-reader-kv-copy", "kind": "eval", "part": "geometry", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "bdd5f6a38e4b9ecb", "arm": "n-reader-kv-copy", "kind": "eval", "part": "geometry", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "c55d165b21f622d6", "arm": "n-reader-kv-copy", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "fd49369469390a40", "arm": "n-reader-kv-copy", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "0167fc21d99744a6", "arm": "n-reader-kv-copy", "kind": "eval", "part": "nongeo-scores", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "79312a6302127e60", "arm": "n-reader-kv-copy", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "e5c516ec59e104ed", "arm": "n-reader-kv-copy", "kind": "eval", "part": "nongeo-milestone", "step": 1000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "04065fdacbd85736", "arm": "n-reader-kv-copy", "kind": "eval", "part": "nongeo-milestone", "step": 2500, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "e0e41ee242a54c56", "arm": "n-reader-kv-copy", "kind": "eval", "part": "nongeo-milestone", "step": 5000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "dba2b70734d39cdd", "arm": "n-reader-kv-copy", "kind": "eval", "part": "nongeo-milestone", "step": 10000, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}

#  - {id: 123456, arm: baseline, kind: train}
  - {"id": "1b9078efa0369a4a", "arm": "n-reader", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-judge-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "0070cd334509f764", "arm": "n-reader-avr", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-judge-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "36dcccfa20e238ea", "arm": "n-reader-gains", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-judge-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}
  - {"id": "7d8b9a86bc1d3bbf", "arm": "n-reader-kv-copy", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-judge-a01", "evaluation_commit": "bd1aefa3609435708d065dc467f148833095b523"}



result: "Separate text/image softmaxes lower COCO caption NLL: difference vs native -0.05219 [-0.07004, -0.03481] nats (paired 95% CI), closing 17.6% of the native-to-separate-tower gap; the text-K/V version gives -0.04784 [-0.06511, -0.03059] (16.1%). Both pass the image-use rule; the other four readers do not qualify. The fixed rule carries the separate-softmax reader."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Can a better way for text to read the image rows inside one native pass close part of the 0.297-nat caption gap between the native model and the separate-tower model, and which kind of reader does it?
  answer: "Separate text/image softmaxes lower COCO caption NLL: difference vs native -0.05219 [-0.07004, -0.03481] nats (paired 95% CI), closing 17.6% of the native-to-separate-tower gap; the text-K/V version gives -0.04784 [-0.06511, -0.03059] (16.1%). Both pass the image-use rule; the other four readers do not qualify. The fixed rule carries the separate-softmax reader."
  meaning: "Removing the mixed read is a secondary lever. Switching its image read to text K/V adds no counting gain, and neither candidate beats shared self-distillation by a counting amount. Most of the native gap remains. This is one training seed per arm; new scaling or stacking is not authorized."
  needs_decision: "Captain: confirm the separate-softmax reader as the secondary lever carried by the fixed rule and the proposed SMA-31/SMA-36 disposition. Any stacked run needs a composition check and separate owner approval; no follow-on was launched."
  progress: "All six formal arms, 30 checkpoint evaluations, 18 CAPEval judge passes, all 30 checkpoint returns and all six W&B histories are verified. No job remains for the authorized SMA-60 scope."
  eta: "Technical closeout complete; awaiting captain review."
  # Training: arms and what differs, model, data, steps x batch, LR schedule, precision, seeds, compute. Analysis: checkpoints, eval sets, sample counts, compute.
  setup:
    Arms: six native readers trained in parallel, each the native baseline with only how text reads the image rows changed (the conditional image reader, its query-gated form, separate text and image softmaxes, that read through the text keys and values, a second read with its own text-initialized keys and values, and per-head gains on the existing output); compared with SMA-58's native baseline, separate-tower baseline and self-distilled native from the same cluster
    Model: Qwen3-0.6B, fully trainable, ImageNet-distilled ARM-E Stage-1 prior; the readers add between 448 and 117M parameters
    Data: encoder-recap-clean-v1, the same sample order as SMA-58
    Steps x batch: 22,667 steps x 64k tokens (about 1.28M captions)
    LR schedule: 2e-5 for every group (the 448 per-head gains 2e-4), 3% warmup, cosine to 0
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one run per arm)
    Compute: seed cluster (merlin), 4 H100 per run, about 102 GPU-h training plus about 14 GPU-h smoke and evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {"n-reader-sep": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/rqpj9gim", "n-reader-text-kv": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/4utb2tp8", "n-reader": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/qcauc0jv", "n-reader-avr": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/n87q1blf", "n-reader-gains": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/2l0mkaag", "n-reader-kv-copy": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/n8vv9dtl"}
  report:
---

# Conditional image reader and five reader variants on the CE-only N-dist recipe at 0.6B

Runs on the external cluster (runner `seed`, cluster `merlin`), as SMA-58 and SMA-59 did; the Linear issue carries `runner:seed`.
The captain's instruction (2026-11-03), answering the R-CE option of the reader investigation (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-modality-gap-reader/report.md`): "我 merge 了, 然后我们 seed 上有很多 gpu, 可以并行跑很多实验, reader 这条线本身也有很多变体, 我们可以并行跑很多实验".
So the reader line runs as six arms in parallel instead of the report's single R-CE arm.

**The first GPU run of every arm happens on seed.**
The Tillicum MIG partition was fully allocated when this was proposed, and the owner said (2026-11-03) "如果 mig 排队很紧张, 很难用 gpu 进行短训练, 那么你检查一下, 没啥问题我们先交给 seed 去跑, 不用跑短训练测试了".
This PR was therefore verified by code review and CPU-only tests (see [Verification before approval](#verification-before-approval)), not by a GPU smoke.
The seed runner runs each arm's 4-step smoke first and stops and reports on the PR if any arm fails it, misses its step-1 anchor, or shows non-finite losses or grad-norm spikes early in the formal run (no arm routes rows, so there is no keep fraction to collapse).

## Question and hypothesis

SMA-58 ([SMA-58](https://linear.app/leonardo6/issue/SMA-58), `experiments/2026-10-24-route-selfdistill`) reran the E1.1 0.6B pair on merlin (step 22,667, seed 42, COCO-1000 caption-token NLL, EOS excluded):

| Model          | COCO NLL | Contrast, 95% CI                                  |
| -------------- | -------: | ------------------------------------------------- |
| N-dist         |  4.86274 |                                                   |
| X-dist         |  4.56560 | X - N = -0.29714 [-0.32731, -0.26646], the gap G  |
| S, single pass |  4.82302 | S - N = -0.03972 [-0.05473, -0.02467], 13.4% of G |

The reader investigation found that all of G is image-specific and that most of it follows the missing second pass: X-dist's LM re-encodes the finished image rows with its own text weights, so text at layer l reads keys and values in its own layer-l format, while native text reads a parallel visual stream through the visual K/V.
Reading-side fixes inside one pass recovered single-digit shares of G on the campaign recipe (SMA-56: learned read depth -0.0118 [-0.0249, +0.0010], 4% of G).
The one reader with a larger record is the conditional image reader: on the pre-campaign fp32 recipe with retention on, it lowered COCO caption NLL from 4.839 to 4.780 (-0.059, 20% of today's G) and raised CAPEval P by 5.15 [2.34, 7.96] (`experiments/2026-10-14-p0-coco1000-caption-token-rederive/results/claims/claims.md:36-37`, `experiments/2026-10-14-p0-capeval-rejudge-2048/README.md:55`).
It has never run on the CE-only campaign contract, and its D2.8 campaign arm (`d28-conditional`, SMA-31) carries retention and a SigLIP2 teacher whose control was canceled.

The six arms ask three things at once:

1. **Does the conditional reader's gain survive the CE-only campaign recipe (R-CE)?**
    Expected: D = NLL(R-CE) - NLL(N-dist) between -0.03 and -0.06, 10-20% of G.
1. **Which part of the reader carries a gain**: the separate write basis (R-GAIN against R-CE), a per-token gate on the image message (R-AVR against R-CE), removing the native mixed read (R-SEP against R-CE), or an own text-initialized K/V read (R-KVC against R-CE)?
1. **Does reading image rows in the text's own K/V format help inside one pass (R-TKV against R-SEP)?**
    This is the read-format half of the second-pass mechanism; R-TKV does not re-encode the image rows, so it cannot test the other half.
    Expected: at most an R-CE-sized gain.

## Design

### Settings shared by every arm

Everything is SMA-58's N-dist on the E1.1 0.6B recipe (`experiments/2026-10-24-route-selfdistill/README.md`, `experiments/2026-10-14-p1a-e11-factorial-0p6b/README.md`):

| Setting                | Value                                                                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model         | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                  |
| Steps and tokens       | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples                                                 |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group, 3% warmup (680 steps), cosine to 0; only R-GAIN's 448 gains train at 2e-4 (below) |
| Precision              | fp32 master weights, bf16 autocast; default throughput profile (not `--throughput fast`), `compile_decoder_layers` off                                        |
| Data and order         | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), the sample order of every SMA-58 arm                                                                |
| Vision input           | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image                                                                                    |
| Visual prior           | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, transplanted into the LM                       |
| Loss                   | caption CE only: no retention, no teacher, no auxiliary loss                                                                                                  |
| Prompt contract        | plain caption template, EOS terminal, no read token                                                                                                           |
| Checkpoints            | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure                                                                                       |
| Environment            | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run                               |

### Arms

Each arm is N-dist with only how text reads the image rows changed; image rows are built exactly as in N-dist (same visual Q/K/V/O, same `image_encoder` mask), and `tests/test_campaign.py::test_sma60_readers_differ_from_n_dist_by_the_reader_alone` checks that each composed config differs from `n-dist`'s by the reader keys alone.

| Arm    | How text reads the image rows                                                                                                                                                                 | Added parameters (0.6B) | Step 0                              | Launcher arm / config                                |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------: | ----------------------------------- | ---------------------------------------------------- |
| R-CE   | the native mixed softmax, plus its image-only normalized message (same Q and visual K/V) written into text rows through a zero-initialized W_O per layer                                      |           58.7M (+7.6%) | N-dist                              | `n-reader` / `exp-campaign-n-reader`                 |
| R-AVR  | R-CE with a per-query, per-head gate 2·sigmoid(Wh + b) on the image message (the draft's AVR); W and b start at zero                                                                          |           59.2M (+7.7%) | N-dist                              | `n-reader-avr` / `exp-campaign-n-reader-avr`         |
| R-SEP  | two softmaxes: text over text through the native O, and text over image (visual K/V) through the zero-initialized W_O; no mixed read                                                          |           58.7M (+7.6%) | N-dist with text blind to the image | `n-reader-sep` / `exp-campaign-n-reader-sep`         |
| R-TKV  | R-SEP whose image read takes the image rows' keys and values from the text K/V projections, the format X-dist's LM pass reads                                                                 |           58.7M (+7.6%) | equal to R-SEP                      | `n-reader-text-kv` / `exp-campaign-n-reader-text-kv` |
| R-KVC  | the native mixed read, plus a second, image-only softmax with its own RMSNorm and K/V copied from the text K/V at build, written through a zero-initialized O (the D2.8 K/V-copy reader)      |         117.5M (+15.2%) | N-dist                              | `n-reader-kv-copy` / `exp-campaign-n-reader-kv-copy` |
| R-GAIN | the native mixed read, plus an image-only softmax over the native Q and visual K/V added before the native text O with one zero-initialized gain per head and layer (the D2.8 "gains" reader) |                     448 | N-dist                              | `n-reader-gains` / `exp-campaign-n-reader-gains`     |

Comparators, reused from SMA-58 (below): N-dist (`n-dist`), X-dist (`x-dist`), and S (`n-selfdistill`, single pass).
One seed (42) per arm, six new training runs, no reruns.

R-GAIN's gains train at 10x the LR (2e-4, `separate_image_reader.reader_lr_multiplier`, these 448 scalars only).
They start at zero and their useful range is O(1), and Adam moves a parameter by at most about the LR per step, so at 2e-5 a gain could travel about 0.23 over the whole cosine run; 2e-4 lets it reach about 2, the same reasoning that gave SMA-56's read-depth logits their own LR.
Without it a null R-GAIN result would only say that the gains could not move.
Every other reader tensor trains at the LM's LR: the writers and R-KVC's K/V are matrices, R-AVR's gate is a linear map over the 1,024-wide hidden state, and R-KVC's norm gains start at their copied values.

### What each comparison isolates

All contrasts are paired on the same 1,000 COCO images.

| Contrast          | What differs                                                                                                  | Question                                                                           |
| ----------------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| each arm - N-dist | the reader                                                                                                    | does this reader lower caption NLL, and by how much of G                           |
| R-AVR - R-CE      | a per-token, per-head gate on the image message                                                               | does letting each text token scale its image message add to the reader             |
| R-GAIN - R-CE     | the write basis: the native text O with 448 gains against a new 58.7M-parameter W_O on the same image message | is the reader's gain the separately normalized image message or the new parameters |
| R-SEP - R-CE      | the native mixed read removed, the same image message and W_O kept                                            | does text also need the image inside its mixed softmax                             |
| R-TKV - R-SEP     | the image read's K/V basis: text projections against visual ones                                              | does reading image rows in the text's own K/V format help inside one pass          |
| R-KVC - R-CE      | an own, trainable, text-initialized K/V for the image read against the visual K/V                             | does the reader need its own key/value view of the image rows                      |

### Variants considered and not run

- **R-CE stacked with S-own (the self-distillation line).**
    Not run here: SMA-59 (S-own) has not reported, and nothing tests that a reader composes with the two-pass path, where the spliced image rows re-enter as plain causal tokens and the reader's image-key mask may be absent.
    Follow-up, gated on SMA-59's result, a counting reader here, and a composition test.
- **Mass-preserving conditional reader** (`conditional_preserve_image_mass`) and **PT6** (R-CE with a moment-matched W_O init, SMA-36): both ask how R-CE's reader should be normalized or initialized, which is worth asking only if R-CE counts.
- **Independent-K/V shared-O and shared-K/V independent-O readers** (the bf16-era factorized controls): R-CE is the shared-K/V independent-O reader in one softmax (`tests/test_source_routed_attention.py::test_conditional_reader_matches_second_image_only_softmax`), R-GAIN is the shared-K/V shared-O one, and R-KVC is independent K/V and O; the remaining cell (own K/V, text O) is a follow-up only if R-KVC - R-CE counts.
- **Where-to-read variants** (cross-layer and precomputed sources, N4's final-layer read, reused visual Q or O, a low-rank or full reader Q, a per-head temperature, a content-only read): they change which image rows or depth text reads, which SMA-56 measured on this recipe at 4-9% of G, and N4 is its own arm (`n4-final-read`).
- **Single-softmax routing modes** (`balanced`, `image_bias`, `query_router`, `multimodal_text_o`): they reweight or route the one mixed softmax rather than add a separately normalized image read, which is the family the reader investigation and D2.8 test.

### Reusing SMA-58's comparators

The fairness rule ([experiment-workflow.md](../../docs/experiment-workflow.md#results-and-figures)) puts runs into one comparison only on the same cluster and hardware, or through a matched anchor run, one arm rerun on the second cluster at the same commit and config.
This experiment reuses SMA-58's N-dist, X-dist and S without reruns, the argument SMA-59 made (`experiments/2026-10-31-selfdistill-own-teacher/README.md`, "Reusing SMA-58's comparators"):

- **Same cluster and hardware.** Every arm runs on merlin on 4 H100 80 GB under the same lock and launcher profile, as all of SMA-58's arms did.
- **Same code on the compared path.** SMA-58 ran at 0c06930c; this runs at this PR's approved head.
    Between them `uv.lock` is unchanged and so is every YAML file N-dist composes (`git diff --name-only 0c06930c HEAD -- src/vlm/config/` lists only new arms' configs and `config_schema.py`, whose new fields default off); `train_campaign.slurm` only gained a Hub-online switch for streamed Stage-1 arms; every model, trainer and throughput change since sits behind a flag that defaults off (the repository rule), including `trainer.routed_expert_rows`, added after SMA-58 as opt-in; and this PR adds configs, launcher entries and tests only.
- **A free anchor inside each run.** Step 1's logged `loss` is computed before any update, on the same init, data order and slice as SMA-58's runs, so it checks the cluster, data order, transplant and forward at the new commit at no extra cost.
    The reference is SMA-58 N-dist's step-1 `loss`: W&B run [9xpqa5mz](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/9xpqa5mz), the first `log_history` entry of its `checkpoint-1000/trainer_state.json` on merlin (also returned to Azure).
    The smoke's step 1 is the formal run's step 1 (same slice and sample order), so the check runs at smoke time, before any formal GPU-hour.

| Arm         | Step-1 `loss` must equal                  | Relative tolerance | Why that tolerance                                                                                                                                 |
| ----------- | ----------------------------------------- | -----------------: | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| R-KVC       | SMA-58 N-dist                             |               1e-4 | the native read runs N-dist's exact kernels (FlexAttention, the compiled rotary); the reader adds an exact zero                                    |
| R-CE, R-AVR | SMA-58 N-dist                             |               1e-3 | same function, but the one softmax runs on SDPA with widened values instead of FlexAttention, and the attention forward uses the uncompiled rotary |
| R-GAIN      | SMA-58 N-dist                             |               1e-3 | FlexAttention kept, but the replaced attention forward uses the uncompiled rotary                                                                  |
| R-TKV       | R-SEP's step 1 in this launch             |               1e-4 | the same function at step 0 (text blind to the image until the W_O moves), on the same kernels                                                     |
| R-SEP       | no SMA-58 counterpart (text starts blind) |                    | covered by the four arms above, which run the same checkout, data and cluster                                                                      |

Only `loss` is compared: `grad_norm` differs by design, because each zero-initialized writer gets gradient at step 1.
If R-KVC misses, the environment changed: stop every arm, record the values in the Log, and ask firstmate; the comparator reruns (N-dist, about 12.8 GPU-h, and X-dist, about 17 GPU-h, at this commit) are not in this budget.
If an SDPA-path arm misses while R-KVC passes, stop that arm and report; its kernel path differs more than expected.

### Confounds

- **Parameters.** R-CE, R-SEP and R-TKV add 58.7M parameters (7.6% over N-dist's 773.0M), R-AVR 59.2M, R-KVC 117.5M (15.2%), R-GAIN 448; X-dist has 776.5M.
    A win of a large-reader arm is not parameter-matched; R-GAIN against R-CE is the parameter control.
- **Kernels.** The four source-routed arms (R-CE, R-AVR, R-SEP, R-TKV) run SDPA instead of FlexAttention, because the throughput levers skip Flex for source-routed readers (`src/vlm/train/throughput.py`); every reader forward but R-KVC's native read also uses the uncompiled rotary.
    Both are rounding-level, and the step-1 anchors bound them.
- **Start.** R-SEP and R-TKV start with text blind to the image, so they skip N-dist's step-0 read shock; removing that shock did not help before (`experiments/2026-10-10-read-shock-control/README.md:28`), so it is unlikely to favor them.
- **R-GAIN's own LR** on its 448 gains (above).
- **One seed per arm** against single-seed comparators: the paired intervals do not include training-seed variation, and with six arms one arm crossing the threshold by chance is possible near it.

### Cost

SMA-58's N-dist trained in 3.209 h on 4 H100 (12.835 GPU-h, mean step 0.505 s, peak 30.26 GiB).
The step-time factors below are estimates: losing FlexAttention costs 1.14x on this workload (0.541 vs 0.473 s/step, `docs/training-throughput.md`), and the reader's own work (wider values or a second softmax, the reader's projections) is unmeasured; the seed smoke and the first formal steps measure it, and a run more than 1.5x its estimate is reported on the PR.

| Arm                                                    | Factor over N-dist | Training GPU-h | Basis                                                                                      |
| ------------------------------------------------------ | -----------------: | -------------: | ------------------------------------------------------------------------------------------ |
| R-CE                                                   |         about 1.31 |     about 16.8 | no Flex (1.14) x values 2d+1 wide and one more 2048x1024 projection per layer (about 1.15) |
| R-AVR                                                  |         about 1.31 |     about 16.9 | as R-CE; the gate is 16 outputs per layer                                                  |
| R-SEP                                                  |         about 1.37 |     about 17.6 | no Flex (1.14) x a second full-width softmax and the W_O (about 1.2)                       |
| R-TKV                                                  |         about 1.48 |     about 19.0 | as R-SEP, plus text K/V on image rows and one host sync per layer (about 1.3)              |
| R-KVC                                                  |         about 1.35 |     about 17.3 | Flex kept; a second softmax with its own K/V and O (about a third more projection work)    |
| R-GAIN                                                 |         about 1.15 |     about 14.8 | Flex kept; a second softmax, no projections                                                |
| Training total                                         |                    |      about 102 | six 4-GPU jobs in parallel, about 4.8 h wall for the slowest                               |
| Smoke                                                  |                    |        about 2 | six 4-step smokes on 4 GPUs plus COCO-20 and 20 short captions per arm on one GPU          |
| Tier A (final checkpoint plus four milestones per arm) |                    |       about 12 | SMA-58's about 8 GPU-h for four arms, without S's two-pass scores                          |
| **Total**                                              |                    |  **about 116** | plus 18 judge passes (three per arm), on CPU and the API                                   |

Peak memory should stay well under 80 GB: N-dist peaks at 30.26 GiB, and the largest reader adds 117.5M fp32 parameters with gradients and Adam state (about 1.9 GB) plus its activations.

## Verification before approval

Done on Tillicum without a GPU (owner's instruction above); the seed smoke is the first GPU run.

- **CPU tests** (Slurm CPU-only jobs on `gpu-h200` with no GPU, at this branch):
    - 414721: `tests/test_campaign.py`, `tests/test_source_routed_attention.py`, `tests/test_paper_reader_controls.py`, `tests/test_source_routing_reload_contract.py`, `tests/test_training_throughput.py`: 264 passed, 4 skipped (FlexAttention and compiled kernels need CUDA).
    - 414727: the new `tests/test_sma60_readers.py` and `tests/test_campaign.py`: 182 passed.
- **`tests/test_sma60_readers.py`** builds each arm on a tiny ARM-E backbone whose visual Q/K/V/O differ from the text ones, in the production order (readers installed, base weights loaded, fresh-build reader init), and checks: R-CE, R-AVR, R-KVC and R-GAIN reproduce N-dist's forward; R-SEP and R-TKV reproduce N-dist with text blind to the image and equal each other exactly, and differ once the W_O moves; image rows equal N-dist's in every arm; each arm's writer gets gradient at step 0 and every reader tensor is in the graph (DDP); every tensor is in an optimizer group at 2e-5, except R-GAIN's gains at 2e-4.
- **Code review of the campaign-only paths** (none of these arms ever ran on the campaign contract):
    - Wrapped forwards: N-dist's attention runs its class forward (only the projections are routed per instance), so R-KVC's reader, which wraps the class forward, leaves N-dist's native read intact; the source-routed readers and R-GAIN replace the forward and reproduce it, as the CPU tests check.
    - Init order: the Stage-1 transplant loads before the fresh-build reader init (`src/vlm/vlm.py`, `transplant_vision_distill_checkpoint` before `init_separate_image_readers` / `init_source_routed_attention`), so R-KVC copies the pretrained text K/V and every writer starts at zero.
    - Trainability and optimizer: the conditional reader's W_O and gate are visual-expert tensors (force-trained, mapped to the LM's group); the separate readers' tensors have their own force-trained group mapped to the LM's, scaled only by `reader_lr_multiplier`.
    - Throughput levers: FlexAttention is skipped for the four source-routed arms and kept for R-KVC and R-GAIN, whose reader softmax runs SDPA on the same dense `image_encoder` mask the Flex BlockMask reproduces; `routed_expert_rows` is off by default.
    - Evaluation: every reader is rebuilt at load from the config fields it writes into `config.json`, and the reload contract is tested for source-routed readers (`tests/test_source_routing_reload_contract.py`, `test_reader_architecture_writer_cache_and_reload`), and the seed smoke's COCO-20 and caption jobs exercise the reload of every arm.
        Cached decoding, which CAPEval captions use, is tested for the conditional, separate-source and text-K/V readers (`test_source_routing_state_roundtrip_and_cached_decode`) and both separate image readers (`tests/test_vision_lora.py`); R-AVR's gate acts per query and adds no cache state.

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md)).
The inputs are SMA-58's (the 0.6B Stage-1 checkpoint, encoder-recap-clean-v1, COCO-1000, CAPEval), already on merlin; nothing new to fetch.
Merlin has no `sbatch`: submit each command through the native scheduler with the same arguments, as for SMA-58, and record the native ids in `jobs:`.

### Smoke (before any formal run)

```bash
ARMS="n-reader n-reader-avr n-reader-sep n-reader-text-kv n-reader-kv-copy n-reader-gains"
SMOKE=$VLM_RUNS_ROOT/2026-11-03-reader-variants-smoke; export VLM_EXPERIMENT=2026-11-03-reader-variants-smoke
for ARM in $ARMS; do
  VLM_ARM=$ARM-smoke uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --mode smoke --root $SMOKE
done
# pass, per arm: exit 0; finite losses over the 4 steps; peak memory under 80 GB; the "Training throughput levers
#   applied" line skips flex_attention ("source-routed attention readers keep SDPA") for n-reader, -avr, -sep, -text-kv
#   and applies it for -kv-copy and -gains; the parameter overview counts the reader tensors as trainable
#   (visual_expert for the first four, separate_image_reader for the last two);
#   and step 1's loss meets its anchor (Design, "Reusing SMA-58's comparators").
# COCO-20 scores (correct, shuffled, blank) and 20 CAPEval captions of at most 64 tokens per smoke checkpoint
for ARM in $ARMS; do
  LIMIT=20 MAX_NEW_TOKENS=64 devtools/submit.sh eval devtools/eval_precision_control.slurm \
    $SMOKE/$ARM/0.6b/s42/cosine-smoke/checkpoint-4 $SMOKE/eval/$ARM
done
# pass: every job exits 0 with finite COCO-20 scores and 20 non-empty captions per arm
#   (the checkpoint reload tier A uses, and cached decoding through each reader).
```

If any arm fails, record it in the Log and on the PR and launch none of the formal runs until firstmate answers.

### Formal runs

```bash
ROOT=$VLM_RUNS_ROOT/2026-11-03-reader-variants; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-11-03-reader-variants
for ARM in n-reader n-reader-avr n-reader-sep n-reader-text-kv n-reader-kv-copy n-reader-gains; do
  RUN=$ARM-s42; OUT=$ROOT/$ARM/0.6b/s42/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval --sbatch=--parsable)
  devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-11-03-reader-variants-$RUN --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
done
# early check of every formal run (first 200 steps): finite losses, no grad_norm spike above 10x its
#   step-20-to-200 median; stop the arm and report on the PR otherwise.
```

## Expected outputs

- Six training runs under `$VLM_RUNS_ROOT/2026-11-03-reader-variants/<arm>/0.6b/s42/cosine/`, with checkpoints at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state.
- Tier-A results per arm and checkpoint under `eval/<arm>-s42[-<step>]/` (COCO-1000 `coco1000.json` with shuffled and blank scores, ReCap-256, CAPEval at the final checkpoint with three judge passes, `tier_a.json`), collected into `results/<arm>-s42[-<step>]/`.
- Trainer logs with `loss`, `grad_norm`, `step_time_s` and `peak_memory_allocated_gib`; R-AVR's gate statistics where the trainer logs them.

## Evaluation plan

### Readouts

Fixed before launch.

| Readout                                                                                                | How                                                                                                                                                              |
| ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Primary:** COCO-1000 caption-token NLL (EOS excluded) at the final checkpoint, 22,667 steps, per arm | tier A; D = NLL(arm) - 4.86274, paired against SMA-58 N-dist's per-image scores (`experiments/2026-10-24-route-selfdistill/results/n-dist-s42/coco1000.json.gz`) |
| Fraction of G closed: -D / 0.29714                                                                     | from the primary metric; G = NLL(N-dist) - NLL(X-dist) from SMA-58                                                                                               |
| COCO-1000 shuffled and blank gaps (wrong-image NLL minus correct, blank-image NLL minus correct)       | tier A; paired change against N-dist (0.76262 and 1.33212)                                                                                                       |
| ReCap-256 gaps (shuffled, text-only, gray)                                                             | tier A; paired change against N-dist                                                                                                                             |
| CAPEval C, P and yes-rate, three judge passes, 2048-token cap                                          | tier A; two-level intervals (images, then judge passes) against N-dist (C 41.09, P 40.56)                                                                        |
| Learning curves at 1k, 2.5k, 5k, 10k (diagnostic, no checkpoint selection)                             | tier-A milestone subset, against SMA-58's milestone scores                                                                                                       |
| Step time, peak memory, training GPU-h                                                                 | trainer log (`step_time_s`, `peak_memory_allocated_gib`, `train_runtime`)                                                                                        |
| Diagnostics                                                                                            | tier A's geometry (CKA and FOSCTTM at L28) and ImageNet-100 centroid profile, as in SMA-58; each against S's single pass too (S - N = -0.03972)                  |

### Decision rule

Fixed before launch.
Noise yardstick, as in SMA-58 and SMA-59: the E1.1 0.6B within-arm seed spread of the primary metric, 0.0059 nats for the distilled pair (owner-confirmed, SMA-23).
A difference counts when its paired image-level 95% CI (10,000 draws, seed 20261014, identical 1,000 keys and token counts) excludes zero and it exceeds twice that spread (0.012 nats); between one and two spreads it is unresolved.
A gap "rises" when its paired change against N-dist is positive with a 95% CI that excludes zero.

**Each arm against N-dist**, with D = NLL(arm) - 4.86274:

| Outcome                                               | What it means                                                              |
| ----------------------------------------------------- | -------------------------------------------------------------------------- |
| D ≤ -G/2 (NLL at most 4.71417)                        | the reader is a primary native lever                                       |
| D counts, above -G/2, and the COCO shuffled gap rises | a real secondary lever; its size, with intervals, replaces D2.8's question |
| D counts but the COCO shuffled gap does not rise      | the gain is caption prior, not image use; this arm is not a candidate      |
| D does not count                                      | the reader does not transfer to the CE-only campaign recipe                |
| D counts the wrong way                                | the reader hurts; drop it                                                  |

**Across arms.**
A candidate is an arm in the first two rows.
The mechanism contrasts of the Design table are read with the same yardstick, and only when at least one of their two arms is a candidate.
The reader carried forward is the candidate with the lowest NLL; when the next candidate is not worse by a counting amount, the one with fewer added parameters is carried instead (R-GAIN, then R-CE, R-SEP and R-TKV, then R-AVR, then R-KVC), since it explains the same gain more cheaply.

| Across-arm outcome                                     | What it changes next                                                                                                                                                                                                   |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The carried reader reaches D ≤ -G/2                    | make it the native reading path: repeat it at 1.7B, and stack it with the self-distillation line once SMA-59 reports and a test shows the two compose                                                                  |
| The carried reader counts but stays above -G/2         | report the reader family's sizes with intervals; one stacked run with S or S-own once composition is verified; close D2.8 (SMA-31) and PT6 (SMA-36) as specified, since this table answers them on the campaign recipe |
| R-TKV - R-SEP counts in R-TKV's favor                  | reading image rows in the text's own K/V format helps inside one pass, direct evidence for the read-format half of the second-pass mechanism; the next native reader reads in that format                              |
| R-GAIN is a candidate and R-CE - R-GAIN does not count | the gain is the separately normalized image message, not the 58.7M new parameters; carry R-GAIN                                                                                                                        |
| No arm is a candidate                                  | reading-side fixes do not close G on the campaign recipe; close SMA-31 and SMA-36, keep the old fp32 reader result as a pre-campaign note, and spend the native line's GPU-hours on the second-pass mechanism          |

## Results

Separate text/image softmaxes lower COCO caption NLL: difference vs native -0.05219 [-0.07004, -0.03481] nats (paired 95% CI), closing 17.6% of the native-to-separate-tower gap; the text-K/V version gives -0.04784 [-0.06511, -0.03059] (16.1%). Both pass the image-use rule; the other four readers do not qualify. The fixed rule carries the separate-softmax reader.

| Reader                                            | COCO NLL | Difference vs N-dist [paired 95% CI] | Gap closed | CAPEval C % | CAPEval P % |
| ------------------------------------------------- | -------- | ------------------------------------ | ---------- | ----------- | ----------- |
| [R-CE](results/n-reader-s42/tier_a.json)          | 4.85771  | -0.00503 [-0.02106, +0.01109]        | 1.7%       | 44.45       | 42.77       |
| [R-AVR](results/n-reader-avr-s42/tier_a.json)     | 4.86880  | +0.00607 [-0.01005, +0.02248]        | -2.0%      | 44.59       | 43.64       |
| [R-SEP](results/n-reader-sep-s42/tier_a.json)     | 4.81054  | -0.05219 [-0.07004, -0.03481]        | 17.6%      | 43.13       | 44.30       |
| [R-TKV](results/n-reader-text-kv-s42/tier_a.json) | 4.81490  | -0.04784 [-0.06511, -0.03059]        | 16.1%      | 44.15       | 43.60       |
| [R-KVC](results/n-reader-kv-copy-s42/tier_a.json) | 4.88694  | +0.02421 [+0.01101, +0.03736]        | -8.1%      | 42.89       | 43.33       |
| [R-GAIN](results/n-reader-gains-s42/tier_a.json)  | 4.86843  | +0.00570 [-0.00017, +0.01141]        | -1.9%      | 41.42       | 39.50       |

All runs use seed 42 and final step 22,667 on Merlin, 4 H100 80 GB, fp32 master weights/bf16 autocast and the approved default throughput profile. N-dist, X-dist and shared S are the matched SMA-58 comparators. The baseline gap is 0.29714 nats. COCO is caption-token NLL with EOS excluded, using 10,000 paired image bootstrap draws, seed 20261014, identical 1,000 image keys and token counts. CAPEval uses three zero-error passes per arm on the same 300 images and 14,965 checklist items per pass, with the original 2,048-token generation cap. Its intervals resample images and judge passes. Intervals exclude training-seed variation and are not adjusted for multiple comparisons; the original 0.012-nat yardstick and decision rules are unchanged.

The judge response model is `gpt-5.4-2026-03-05` on the same Azure deployment as all SMA-58 comparators. This is the project's CAPEval-style protocol: official prompts, parser and aggregation, with Azure GPT replacing the official Qwen judge. It is not an official-judge leaderboard score.

R-SEP minus R-CE is -0.04717 [-0.06072, -0.03391] nats, a counting gain. This contrast keeps the image message and its writer, and removes the native mixed read, supporting separate normalization on this recipe. R-TKV minus R-SEP is +0.00436 [-0.00463, +0.01359]; it does not count, so this experiment provides no counting evidence that text K/V improves that single-pass reader. Neither tests re-encoding the image rows in a second pass. Against N-dist, the shuffled-gap changes are +0.09437 [+0.07202, +0.11671] for R-SEP and +0.07705 [+0.05525, +0.09866] for R-TKV, both positive with intervals excluding zero. Both are secondary levers, and neither reaches the half-gap threshold. R-SEP has the lowest candidate NLL; R-TKV is not worse by a counting amount and has the same added-parameter count, so the specified ordering retains R-SEP. R-KVC is significantly worse than N-dist and is dropped by the rule. R-CE, R-AVR and R-GAIN show no counting gain. The other mechanism contrasts are recorded but not interpreted, because neither member is a candidate under the preregistered gate.

CAPEval precision changes against N-dist are +3.738 [+0.935, +6.521] pp for R-SEP and +3.037 [+0.226, +5.850] pp for R-TKV. Other readers can improve individual CAPEval measures without passing the primary NLL rule. The candidates' blank-image gaps fall even though their shuffled-image gaps rise; the image-use designation follows the prespecified shuffled-gap criterion and is not a claim that every image intervention improves.

The paired differences against shared S are -0.01247 [-0.03172, +0.00681] for R-SEP and -0.00812 [-0.02688, +0.01068] for R-TKV; neither counts. The six readers differ in added parameters (448 to 117.5M), so raw performance is not an equal-capacity comparison.

![Held-out trajectories and final paired contrasts](figures/heldout-closeout.png)

All 30 geometry checkpoints pass the original 0.025 reader-closure tolerance at all 28 layers: final 1,000 pairs, milestone 256 pairs. R-SEP/R-TKV correctly report zero native image-attention mass and omit its undefined modality margin; this does not mean their separate reader ignores images. Geometry alone uses PR96 `e4355587`; accepted scores and all other first-time readouts retain the approved execution path `bd1aefa3`. Previously accepted raw results are unchanged.

[Complete metrics, paired intervals, five mechanism contrasts and diagnostic milestones](report.md) · [Machine-readable analysis](results/analysis.json) · [SHA-bound components and checkpoint returns](setup/evidence/pr96-closeout-20261107/closeout.json).

![Training loss and gradients](figures/training-curves.png)

All 30 required checkpoints have been returned to Azure without optimizer state, with full SHA verification and readback-bound `checkpoints.json` records. Six complete W&B histories are linked in the spec and in the [experiment group](https://wandb.ai/leonardo666-tsinghua-university/small-vlm?groups=2026-11-03-reader-variants). Original outputs, checkpoints and judgment files remain preserved.

Technical closeout is complete. Captain review is requested for the fixed-rule conclusion and the related SMA-31/SMA-36 disposition. Any stacking proposal needs a composition check and separate approval; no new experiment was launched.

## Log

- 2026-11-06: Deduplicated identical public input manifests in Git review storage only; each package now has SHA-bound references to one shared compressed copy. All original raw filenames/bytes/SHA256 and prior stored-file identities remain recorded, and restoration into a new local directory passed for every package. Frozen remote packages, submitted jobs, data identities and results are unchanged. See [storage evidence](setup/evidence/review-manifest-dedup-20261106.json) and [restoration instructions](setup/public-input-manifests/README.md).

- 2026-11-06: [pre-commit run 42187972852](https://github.com/leo1oel/small-vlm/actions/runs/42187972852) failed the all-files Markdown hooks on this status branch. Duplicate headings in `docs/training-throughput.md` are byte-identical to the approved scientific head; [PR #98](https://github.com/leo1oel/small-vlm/pull/98) already fixes the repository-wide CI baseline on main. No experiment or evaluation job failed because of this workflow. The runner leaves the frozen scientific/evaluation commits unchanged; [diagnostic receipt](setup/evidence/ci-precommit-42187972852.json).

- 2026-11-03: proposed by firstmate (svlm-reader-rce) as SMA-60 from the reader investigation's R-CE option, widened to six reader arms on the captain's instruction of 2026-11-03.
    A MIG debug smoke (414719) was queued and canceled unstarted: the MIG partition was fully allocated behind urgent-QoS jobs, and the owner's instruction of the same day moved the first GPU run to seed.
    Verification on Tillicum was CPU-only (see Verification before approval).

- 2026-11-04 (runner seed): owner requested all approved arms in parallel without an additional GPU concurrency cap. Launched the prescribed four-step smoke jobs from the unchanged approved scientific commit `970547bc7aa9cfbf8fbd30ad11456fc47d336790`, default throughput, seed 42, 4 H100 per job, 4 GPU x GA2 x 8000 tokens and the full 22,667-step schedule. SMA-61 X-dist is its prescribed smoke anchor, not an additional formal arm. The unsubmitted sequential a01 package was superseded before any native submission.

    - `n-reader`: native job `49ed104af94c8172`, submitted 2026-11-04T05:03:59.262635+00:00.
    - `n-reader-avr`: native job `86c9b1f25375ed3e`, submitted 2026-11-04T05:04:15.390006+00:00.
    - `n-reader-gains`: native job `9eb969323bf134c0`, submitted 2026-11-04T05:04:31.949702+00:00.
    - `n-reader-kv-copy`: native job `ef33eb59350eb5fb`, submitted 2026-11-04T05:04:48.738306+00:00.
    - `n-reader-sep`: native job `4ff97e9874238fca`, submitted 2026-11-04T05:05:05.252525+00:00.
    - `n-reader-text-kv`: native job `e74ea475043dcba7`, submitted 2026-11-04T05:05:20.097674+00:00.
    - [Frozen operational package](setup/merlin-a02-parallel/README.md), [submission receipts](setup/merlin-a02-parallel/evidence/submissions.json), and [deployment evidence](setup/merlin-a02-parallel/evidence/parallel-deployment.json). Runtime/model inputs stage locally under a single bounded worker lock; the corpus uses the previously fully SHA-verified shared copy with strict consumer identity checks. No corpus is copied on GPU allocations.
    - Individual failures stop and are reported; independent arms may continue under the owner instruction. A failed shared comparator blocks its dependent comparisons. Local smoke passes alone do not authorize formal training: cross-job anchors and the prescribed score/probe checks remain required. No formal run or scientific result is claimed.

### 2026-11-04: parallel smoke attempts stopped by the runner log reader

All 6 submitted smoke jobs reached their training phase after input and hardware validation, then exited with public `nonnumeric-training-record` receipts (wrapper exit 2). The full public files were copied with byte-count and SHA256 verification; [the summary](setup/evidence/smoke-observer-failure-20261104/summary.json) links their identities. No checkpoint-4 completion marker or trainer state is present, no full-precision step-1 values were captured, and no smoke evaluation/anchor is accepted. Formal submissions: **0**. These terminal jobs are excluded from further native polling; a platform allocation-release time is not inferred from the worker receipts.

| Arm              | Native smoke job   | Worker terminal time (UTC)       |
| ---------------- | ------------------ | -------------------------------- |
| n-reader         | `49ed104af94c8172` | 2026-11-04T05:20:09.187724+00:00 |
| n-reader-avr     | `86c9b1f25375ed3e` | 2026-11-04T05:20:09.555343+00:00 |
| n-reader-gains   | `9eb969323bf134c0` | 2026-11-04T05:20:31.667012+00:00 |
| n-reader-kv-copy | `ef33eb59350eb5fb` | 2026-11-04T05:19:09.164893+00:00 |
| n-reader-sep     | `4ff97e9874238fca` | 2026-11-04T05:21:02.901040+00:00 |
| n-reader-text-kv | `e74ea475043dcba7` | 2026-11-04T05:19:38.929470+00:00 |

The runner adapter is responsible for this technical failure. Its numeric-only parser rejected the pinned Transformers callbacks' four-significant-digit strings; the CPU fixtures missed that real callback representation. The [diagnosis](setup/evidence/smoke-observer-failure-20261104/numeric-log-format-diagnosis.json) binds the runtime source SHA and shows why converting the strings back to floats cannot establish the 1e-4 relative anchors. Historical baseline rounding examples are explicitly not measurements of these new arms. No model divergence, grad spike, router collapse, or anchor disagreement has been demonstrated.

The [review-only remedy](setup/public-metrics-proposal/README.md) includes an opt-in, rank-zero full-precision public export and a matching reader, with 12 passing CPU protocol fixtures and clean patch checks at all three approved commits. It is **not applied or deployed**. The hook would touch `devtools/train_campaign.py`, so under onboarding step 11 / AGENTS.md the runner requests approval of that code identity (or explicit approval of an observation-only adapter alternative) and fresh smoke attempts. All existing launch trees, configs, outputs, and checkpoints remain preserved; no core change, consumed-controller replay, new GPU retry, or formal submission was made.

### 2026-11-04: owner-approved full-precision observation recovery

[Firstmate's copy of the owner's approval](https://github.com/leo1oel/small-vlm/pull/93#issuecomment-6628407000) authorizes the exact proposed opt-in, rank-zero public-metric export and matching reader, and fresh prescribed smokes in parallel. Scientific base remains `970547bc7aa9cfbf8fbd30ad11456fc47d336790`; the executable code identity is **`bd1aefa3609435708d065dc467f148833095b523`**, adding only `devtools/train_campaign.py`'s approved hook and `devtools/public_training_metrics.py` (patch SHA256 `d41a1999517cff14afb27285e761fd69e7c6c60d2d544985aab02b3aa52f8476`). The frozen launch checkout is `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr93-metrics-a01`; [code identity and source pins](setup/merlin-metrics-a01/evidence/code-identity.json) and [verified deployment](setup/merlin-metrics-a01/evidence/code-deployment.json).

The fresh [metrics-a01 operational package](setup/merlin-metrics-a01/README.md) retains every original arm, seed 42, default throughput profile, batch, horizon, scientific parameter and anchor tolerance. Runtime/model caches and the full-SHA-verified shared corpus keep their original identities. Console width/color are operational presentation settings, to prevent Rich wrapping fixed startup facts across lines. The approved hook and reader were tested against the actual pinned Transformers callback and Rich 14.1.0 output, alongside existing safety, integrity and one-shot fixtures: **46 CPU tests passed**, no real scheduler calls in those tests.

The owner explicitly replaces the experiment-wide completion barrier with per-arm release: submit a formal arm when its own completed smoke, anchor and evaluation gates pass. Text-KV still requires SEP's immutable step-1 row; routed arms still require the prescribed five-arm step-1 comparison and the X-dist step-1 comparator. These comparisons wait for the required public rows, not all other arms' completed evaluations. Failed arms are reported and held individually; there are no extra arms/seeds or automatic retries. The prior failures remain in the preceding Log and their original outputs are retained.

Fresh one-shot smoke submissions (all seed 42 / 4 H100; previous failed job IDs are retained in the earlier Log):

| Arm              | Native job         | Submitted UTC                    |
| ---------------- | ------------------ | -------------------------------- |
| n-reader-avr     | `7185d9c3a1939442` | 2026-11-04T14:37:43.230823+00:00 |
| n-reader-gains   | `669f042b931a84f3` | 2026-11-04T14:37:48.589173+00:00 |
| n-reader-kv-copy | `8215f46b8ca9b362` | 2026-11-04T14:37:53.490305+00:00 |
| n-reader         | `d4795885fa599d21` | 2026-11-04T14:37:58.645570+00:00 |
| n-reader-sep     | `e5903f43433e9fec` | 2026-11-04T14:38:03.750933+00:00 |
| n-reader-text-kv | `86c784c908ed3078` | 2026-11-04T14:38:08.774830+00:00 |

No formal run was submitted by this smoke launch. The [native submission receipts](setup/merlin-metrics-a01/evidence/submissions.json) bind each config, manifest and code SHA.

### 2026-11-04: checkpoint-4 completed; live observation gate failed

The fresh metrics-a01 smoke workers are all terminal with wrapper exit 2 after their training children exited 0. Each saved a complete step-4/world-4 checkpoint, but the runner captured **zero** public full-precision metric rows and failed its `public metric stream incomplete` assertion. The prescribed smoke scores/captions/probes did not start. Formal submissions: **0**. [Full public evidence and post-hoc audit](setup/evidence/smoke-metrics-a01/summary.json). Terminal jobs are excluded from further native polling; allocation-release time is not inferred.

| Arm              | Native smoke       | Step-1 loss (checkpoint) |  Peak GiB | Worker terminal UTC              |
| ---------------- | ------------------ | -----------------------: | --------: | -------------------------------- |
| n-reader         | `d4795885fa599d21` |          11.716082572937 | 35.286431 | 2026-11-04T14:56:08.149778+00:00 |
| n-reader-avr     | `7185d9c3a1939442` |          11.716082572937 | 36.071616 | 2026-11-04T14:52:52.498328+00:00 |
| n-reader-gains   | `669f042b931a84f3` |          11.717031478882 | 33.229822 | 2026-11-04T14:54:18.224129+00:00 |
| n-reader-kv-copy | `8215f46b8ca9b362` |          11.713272094727 | 37.946405 | 2026-11-04T14:54:32.129252+00:00 |
| n-reader-sep     | `e5903f43433e9fec` |           3.469667911530 | 33.439366 | 2026-11-04T14:56:09.565278+00:00 |
| n-reader-text-kv | `86c784c908ed3078` |           3.469667911530 | 35.101006 | 2026-11-04T14:56:06.491372+00:00 |

All checkpoint metrics are finite, all peak-memory checks are under 80 GiB, and the original startup/config/precision checks pass in the separately labelled post-hoc audit. The N-dist anchors pass their original tolerances; KVC is exact. SEP and text-KV both have step-1 loss 3.469667911529541 (relative error 0). These saved values do not establish a working live guard or completed smoke evaluation, so no smoke/formal gate is accepted.

This is a runner observation defect. The initial CPU tests exercised PrinterCallback and Rich startup formatting but missed ProgressCallback with merged stdout/stderr and LF-only framing. [The pinned-callback CPU reproduction](setup/evidence/smoke-metrics-a01/diagnosis/progress-framing-reproduction.json) emits four full-precision records but the reader accepts zero; `TQDM_DISABLE=1` before Python starts gives [4/4 exact records through the unchanged reader](setup/evidence/smoke-metrics-a01/diagnosis/progress-framing-display-fix.json). The actual private stream remains unread, so its prefix is not asserted as directly observed. No divergence, non-finite loss, anchor mismatch or router collapse is evidenced by these four-step checkpoints.

Following the owner's explicit failed-gate stop instruction, all affected arms are held. [Concrete recovery choice](setup/metric-framing-recovery/README.md): prefer accepting the SHA-bound post-hoc four-step audit and running only missing smoke evaluations/probes, then per-arm formal release with the display-only fix; otherwise authorize fresh smokes. The [prepared formal source package](setup/merlin-metrics-formal-a01/README.md) has zero configs/submissions and is protected by STOP. Its source checks passed before the smoke outcome, which did not grant permission to submit. The existing failed attempts, frozen code and checkpoint-4 outputs remain preserved; no hot edit, controller replay or new GPU retry occurred after these terminal outcomes.

### 2026-11-05 SGT: owner accepts the retained smoke audit; missing-only evaluations

[Owner decision via firstmate](https://github.com/leo1oel/small-vlm/pull/93#issuecomment-6635535910) accepts the labelled post-hoc checkpoint-4 audit and authorizes only the missing prescribed evaluations/probes, followed by independent per-arm formal release. The approved executable head remains `bd1aefa3609435708d065dc467f148833095b523`; the scientific base and all settings remain unchanged. The old failed receipts and held packages remain intact. No smoke optimizer steps are rerun.

The [fresh recovery package](setup/merlin-recovery-a01/README.md) sets `TQDM_DISABLE=1` before Python starts and preserves the approved hook/reader. Checkpoint weights, tokenizer/chat template and configuration stage once to actual worker-local disk with source-stream and local SHA checks; optimizer state and the corpus are not copied. 33 CPU integrity, gate and one-shot fixtures passed. Each evaluation uses 1 H100 / 16 CPUs; each eligible formal arm uses its unchanged 4-H100 recipe. Runtime/input manifests and the global staging lock retain their original identity.

| Arm              | Native evaluation job | Submitted UTC                    |
| ---------------- | --------------------- | -------------------------------- |
| n-reader-avr     | `fda58a45def17928`    | 2026-11-04T16:27:15.644958+00:00 |
| n-reader-gains   | `367a7a6a4f576680`    | 2026-11-04T16:27:20.973702+00:00 |
| n-reader-kv-copy | `c91525563ca35eaa`    | 2026-11-04T16:27:26.219171+00:00 |
| n-reader         | `746b290b2b4e4987`    | 2026-11-04T16:27:31.280056+00:00 |
| n-reader-sep     | `e0fa9868e905698f`    | 2026-11-04T16:27:36.274028+00:00 |
| n-reader-text-kv | `5bae89f266d362fd`    | 2026-11-04T16:27:41.740042+00:00 |

[Submission and source evidence](setup/merlin-recovery-a01/evidence/evaluation-submissions.json). All listed recovery-a01 jobs subsequently reached native terminal failure before any worker receipt or evaluation output; the resource correction is documented below. The original failed smoke job IDs remain in the preceding Log. Observation-only runner fixes may proceed under the owner’s direct instruction, with scientific settings and tolerances unchanged.

### 2026-11-05 SGT: correct the single-GPU evaluation resource ratio

All recovery-a01 evaluation jobs are native-terminal failed; no worker directory, model evaluation or formal training started. A read-only view of PR89's Merlin run information identifies exit `-80002`: the CPU/memory request exceeds the machine limit for the GPU count. The common request was 1 H100 / 16 CPU / 128000 MiB. This exact exit code was inspected for PR89 only; the other jobs used the same shape and have independently recorded native failure and absent worker receipts. [Diagnosis and terminal evidence](setup/merlin-recovery-a01/evidence/resource-failure-diagnosis.json). No private logs were opened.

The fresh [recovery-a02 package](setup/merlin-recovery-a02/README.md) uses the previously successful 1 H100 / 8 CPU / 128000 MiB evaluation shape. Nine mocked one-shot submission tests pass, including rejection of the failed CPU shape; deployed bytes and all 13 configs passed verification. The evaluation worker, approved scientific code and metrics hook/reader are byte-identical to recovery-a01. Formal resources remain 4 H100 / 32 CPU. Old jobs and frozen launch packages are retained and never replayed.

Replacement native jobs (one-shot submissions, seed/settings unchanged):

| Arm              | Native evaluation/probe ID | Submitted UTC                    |
| ---------------- | -------------------------- | -------------------------------- |
| n-reader-avr     | `174921233813cae8`         | 2026-11-04T16:47:19.783549+00:00 |
| n-reader-gains   | `b348d1ebe6b7dc7a`         | 2026-11-04T16:47:31.410277+00:00 |
| n-reader-kv-copy | `a47c8ab3105f9e01`         | 2026-11-04T16:47:42.949434+00:00 |
| n-reader-sep     | `461d30925190441b`         | 2026-11-04T16:48:06.207068+00:00 |
| n-reader-text-kv | `e3cafbbdb6f18037`         | 2026-11-04T16:48:17.857545+00:00 |
| n-reader         | `269e66f426693cb0`         | 2026-11-04T16:47:55.040254+00:00 |

[Replacement receipts](setup/merlin-recovery-a02/evidence/evaluation-submissions.json). The first corrected allocation, SMA-59, produced its worker start receipt at 16:46:14 UTC, establishing that the corrected shape reaches the worker. Every formal release still requires its own completed prescribed evaluations and original anchor/probe gates.

### 2026-11-05 SGT: per-arm recovery gates passed; formal training released

<!-- seed-formal-release-pr93-count6 -->

The owner-approved labelled checkpoint-4 audit is accepted together with the completed missing-only evaluation receipts. The executable head remains `bd1aefa3609435708d065dc467f148833095b523`; original arms, seed 42, default throughput, 22,667-step horizon, 4 GPU x GA2 x 8,000-token batch, LR and tolerances are unchanged. `TQDM_DISABLE=1` and the approved hook/reader are enabled before the training child starts. The actual-worker synthetic callback/reader fixture must pass before any optimizer step; the original failed smoke receipts are preserved.

| Arm              | Native formal job  | Submitted UTC                    | Gate / public evaluation evidence                                                                                                                                       |
| ---------------- | ------------------ | -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| n-reader-avr     | `8bb096510ee0aa11` | 2026-11-04T17:12:54.038611+00:00 | [Release gate](setup/merlin-recovery-a02/gates/n-reader-avr-r02.json), [evaluation completion](setup/evidence/recovery-a02/n-reader-avr/worker/completion.json)         |
| n-reader-gains   | `bc5e93dda2692446` | 2026-11-04T17:13:14.557400+00:00 | [Release gate](setup/merlin-recovery-a02/gates/n-reader-gains-r02.json), [evaluation completion](setup/evidence/recovery-a02/n-reader-gains/worker/completion.json)     |
| n-reader-kv-copy | `da487f0a63c37587` | 2026-11-04T17:10:46.771393+00:00 | [Release gate](setup/merlin-recovery-a02/gates/n-reader-kv-copy-r02.json), [evaluation completion](setup/evidence/recovery-a02/n-reader-kv-copy/worker/completion.json) |
| n-reader-sep     | `deb36f4db1a54e79` | 2026-11-04T17:08:16.430707+00:00 | [Release gate](setup/merlin-recovery-a02/gates/n-reader-sep-r02.json), [evaluation completion](setup/evidence/recovery-a02/n-reader-sep/worker/completion.json)         |
| n-reader-text-kv | `e677fba279057a25` | 2026-11-04T17:15:17.782356+00:00 | [Release gate](setup/merlin-recovery-a02/gates/n-reader-text-kv-r02.json), [evaluation completion](setup/evidence/recovery-a02/n-reader-text-kv/worker/completion.json) |
| n-reader         | `a8552d7ff15ab99f` | 2026-11-04T17:14:56.668992+00:00 | [Release gate](setup/merlin-recovery-a02/gates/n-reader-r02.json), [evaluation completion](setup/evidence/recovery-a02/n-reader/worker/completion.json)                 |

[Formal native/config receipts](setup/merlin-recovery-a02/evidence/formal-submissions.json). Each arm was submitted only after its own gate passed, without waiting for unrelated arms. Submission does not establish training progress or scientific acceptance. The worker preserves the finite/gradient/router guards and stops the affected arm on a violation; no extra arm, seed or smoke-training replay is included.

### 2026-11-05: formal training completion and prescribed gradient stops

<!-- seed-formal-outcome-20261105-pr93 -->

All 6 formal workers are terminal. Their executable head remains `bd1aefa3609435708d065dc467f148833095b523`; arms, seed 42, settings and thresholds were not changed. [Full public receipts, metric streams and independent audits](setup/evidence/formal-outcomes-20261105/summary.json) were transferred with complete byte and SHA256 checks. Private logs were not opened; terminal jobs were removed from native polling. Worker completion does not independently prove the platform allocation-release time.

| Arm              | Native job         | Outcome / gate step                | Worker terminal UTC              |
| ---------------- | ------------------ | ---------------------------------- | -------------------------------- |
| n-reader         | `a8552d7ff15ab99f` | Stopped at 200 (reader-grad-spike) | 2026-11-04T17:34:10.333410+00:00 |
| n-reader-avr     | `8bb096510ee0aa11` | Stopped at 200 (reader-grad-spike) | 2026-11-04T17:34:19.071090+00:00 |
| n-reader-gains   | `bc5e93dda2692446` | Stopped at 200 (reader-grad-spike) | 2026-11-04T17:29:32.068804+00:00 |
| n-reader-kv-copy | `da487f0a63c37587` | Stopped at 200 (reader-grad-spike) | 2026-11-04T17:30:03.454550+00:00 |
| n-reader-sep     | `deb36f4db1a54e79` | Completed 22,667                   | 2026-11-04T22:00:24.316380+00:00 |
| n-reader-text-kv | `e677fba279057a25` | Completed 22,667                   | 2026-11-04T23:07:23.419640+00:00 |

Each of the 2 completed arms has 22,667 sequential finite public metric rows, a passed training-verification receipt, final trainer-state SHA agreement, and verified checkpoint-completion markers at 1k, 2.5k, 5k, 10k and 22,667 (world 4). Final weights and all outputs are retained. These checks establish technical training completion, not the held-out result.

The unchanged first-200-step rule checks the maximum grad norm against 10 times the step-20-to-200 median. It fired at the step-200 check for four arms (last accepted public metric: step 199):

| Arm              | Offending earlier step |     Grad norm | Median 20–200 |  Ratio |
| ---------------- | ---------------------: | ------------: | ------------: | -----: |
| n-reader         |                     20 |  253.95211792 | 3.35998296738 | 75.581 |
| n-reader-avr     |                      6 | 245.048858643 | 3.44279766083 | 71.177 |
| n-reader-gains   |                      6 |  228.75163269 | 3.76627278328 | 60.737 |
| n-reader-kv-copy |                      1 | 349.544189453 | 3.60017752647 | 97.091 |

The stated rule covers the first 200 steps, including early warmup; KVC’s maximum is at step 1. Step 200 is rejected before being appended to the public metric stream, so the audit bounds its median using steps 20–199 and verifies the violation even at the highest possible median. All published values remain finite and all step-1 loss anchors passed. These are recorded gradient-rule violations, not a new parser failure or a claim that the models cannot learn. Keep these four arms held for firstmate’s decision; no relaunch, threshold relaxation or added run was performed.

The canonical formal evaluation/probe directories contain no JSON results in the current inventory. Final evaluation and required checkpoint return remain outstanding. The experiment remains `running` for this unfinished work and is not marked results-ready or scientifically accepted.

### 2026-11-06: owner-authorized closeout and recovery

<!-- seed-closeout-launch-20261106-pr93 -->

The owner directly requested completion of all prescribed held-out evaluations, probes and checkpoint returns for the five completed arms across SMA-59/60/61. No extra seeds or arms are added. The executable code and the spec's scientific `commit` are unchanged. [Frozen native closeout adapter and source pins](setup/merlin-closeout-a01/README.md); [SHA-verified deployment](setup/merlin-closeout-a01/deployment.json); [one-shot native submissions](setup/merlin-closeout-a01/evidence/submissions.json).

The owner authorized fresh runs of `n-reader`, `n-reader-avr`, `n-reader-gains` and `n-reader-kv-copy`, unchanged seed 42 and settings, and moved the early 10x-median gradient check after warmup 680. The original 200-step observation window is translated by 680: maximum over **681–880**, median over **700–880**, checked at **880**. Non-finite-value and step-1-anchor stops remain active from step 1; gradient clipping remains 1.0. This is an observer-rule change only, not a trainer/optimizer change. The old stopped outputs are preserved, and their superseded IDs remain in the preceding Log. No smoke is rerun. [Authorization, exact contract and CPU fixtures](setup/merlin-warmup-r03/README.md).

| Arm              | Fresh native training job | Submitted UTC                    |
| ---------------- | ------------------------- | -------------------------------- |
| n-reader-avr     | `616f4ff0a23eb9ae`        | 2026-11-05T18:27:39.908403+00:00 |
| n-reader-gains   | `f20072fe8918cb94`        | 2026-11-05T18:27:55.924520+00:00 |
| n-reader-kv-copy | `7a2218135ba19c34`        | 2026-11-05T18:28:13.408808+00:00 |
| n-reader         | `69f4547aeb946473`        | 2026-11-05T18:28:28.837303+00:00 |

All four received active native allocations and passed public hardware preparation at the first snapshot. That snapshot did not yet contain optimizer-step metrics, so it does not claim training progress.

Final Tier A is split into the original `scores` and `captions` parts; each milestone uses the original full COCO-1000/ReCap-256/centroid measurements and 256-pair geometry. Tier-A item parallelism uses the approved implementation with eight workers on one H100. All caption decoding remains greedy/MATH with a 2048-token cap. CPU return jobs verify every required 1k/2.5k/5k/10k/final checkpoint without optimizer, including full SHA readback from Azure. CPU judge configs remain unsubmitted until their own 300-caption gate passes, then run the original three independent judge passes.

| Part      | Arm              |  Step | Native job         |
| --------- | ---------------- | ----: | ------------------ |
| scores    | n-reader-sep     | 22667 | `8557ceaf1886e137` |
| scores    | n-reader-text-kv | 22667 | `8b0e4e2fd6ab6098` |
| captions  | n-reader-sep     | 22667 | `f74680a64e114b7d` |
| captions  | n-reader-text-kv | 22667 | `361f9eefedf20f59` |
| return    | n-reader-sep     | 22667 | `5d232aa8eeceb561` |
| return    | n-reader-text-kv | 22667 | `c639d3aa76464083` |
| milestone | n-reader-sep     |  1000 | `567c7b60e9391215` |
| milestone | n-reader-sep     | 10000 | `8228b290d0f3827c` |
| milestone | n-reader-sep     |  2500 | `18d293cc2280a19d` |
| milestone | n-reader-sep     |  5000 | `cebca490feac6ec5` |
| milestone | n-reader-text-kv |  1000 | `c43c91e3dd84682c` |
| milestone | n-reader-text-kv | 10000 | `c908c03af3610edd` |
| milestone | n-reader-text-kv |  2500 | `6eccd7d59d2d6af3` |
| milestone | n-reader-text-kv |  5000 | `30dc1c002718b1d4` |

Checkpoints were inventoried read-only; their complete byte/SHA verification occurs on each actual worker before use. Runtime/model caches retain the existing lock, bounded readers, atomic publication and strict identity reuse. No GPU job copies the training corpus. Private logs remain unread; no old terminal job is polled or relaunched and no recurring monitor was installed. All results and original checkpoints remain retained pending captain confirmation.

### 2026-11-06: preserve completed scores and submit only missing tails

<!-- seed-score-tail-recovery-20261106 -->

The original final-score children exited 1 after completing COCO-1000 and ReCap-256. Public phase/timing receipts, input-manifest inspection and a CPU reproduction identify an input mapping defect: POPE and SugarCrepe are absent from the local model/eval cache, but are present in the SHA-verified shared corpus. The private exception text and private logs were not read. [Diagnosis and five-arm CPU audit](setup/score-prefix-audit-a01/README.md). The SHA-bound prefix gates accept only the completed COCO/ReCap outputs; the original failed completion receipts remain unchanged.

The fresh [missing-only package](setup/merlin-score-tail-a02/README.md) points likelihood to those same verified shared datasets and runs only the approved likelihood suite and geometry/centroid commands. Twelve CPU contract/sanitization fixtures per package and the shell check passed; the original launcher preamble, checkpoint, dataset identities, model code, sample counts, precision and eight-worker profile are unchanged. [Deployment](setup/merlin-score-tail-a02/deployment.json), [native submissions](setup/merlin-score-tail-a02/evidence/submissions.json), [launcher equivalence](setup/evidence/score-tail-recovery-20261106/launcher-equivalence.json). No completed score, smoke or training is repeated.

Every completed arm's 300-caption/2048-token gate passed before its three-pass CPU judge submission. Checkpoint-return jobs retain the originals and still require full Azure SHA readback. New native jobs:

| Part       | Arm              | Native job ID      |
| ---------- | ---------------- | ------------------ |
| judge      | n-reader-sep     | `63c99352b981785e` |
| judge      | n-reader-text-kv | `d565195e61e7818c` |
| likelihood | n-reader-sep     | `9fa62e4d4d9c8715` |
| geometry   | n-reader-sep     | `574f6fe61c8d8ac4` |
| likelihood | n-reader-text-kv | `5b6c383399022868` |
| geometry   | n-reader-text-kv | `4ca65cffd7734081` |

All four fresh formal arms passed their original 200-step gradient window shifted to 681–880 (median 700–880), with unchanged clipping and non-finite guards. They remain running.

### 2026-11-06: complete official CAPEval inputs and recover CPU judging

<!-- seed-judge-input-recovery-20261106 -->

The original judge children exited 1 without writing any result files. Public manifest inspection found that the local image-only cache omitted the 45 official CAPEval Python modules and `gt_caption.jsonl`; the complete official input remains available at the pinned benchmark source. This is an operational diagnosis from public receipts and source/manifest checks; private exception text and logs were not read. [Original terminal evidence](setup/evidence/judge-input-recovery-20261106/).

The [fresh CPU-only package](setup/merlin-judge-input-a02/README.md) stages all 347 files / 125,181,180 bytes with full SHA verification and strict local-cache reuse. The 45 Python files also match official commit `4097b9c8f246609b426f14791caf9f74e7e44657`. It checks the official imports/GT before loading credentials in memory or making API requests. Only value-free public stage/error receipts were added. The scientific executable commit, completed captions, three judge passes, eight API workers, 300 images / 14,965 items, token limits, retries and zero-error acceptance remain unchanged. No GPU/caption rerun and no original-output mutation. Twelve CPU fixtures passed without real API, credential or scheduler calls. [Source verification](setup/merlin-judge-input-a02/judge-source-validation.json), [deployment](setup/merlin-judge-input-a02/deployment.json), [submissions](setup/merlin-judge-input-a02/evidence/submissions.json).

| Arm                | New CPU judge ID   | Original terminal ID |
| ------------------ | ------------------ | -------------------- |
| `n-reader-sep`     | `a19badb5e67bbbd4` | `63c99352b981785e`   |
| `n-reader-text-kv` | `ac09b3d2ba515067` | `d565195e61e7818c`   |

All completion, error-free verdict coverage and Azure readback gates remain required before closeout. The published primary results and outstanding scientific decisions are unchanged.

### 2026-11-06: core evaluation blockers and independent closeout

<!-- seed-eval-core-blockers-20261106 -->

The approved `ReaderCapture` in `devtools/reader_handoff_audit.py:48` raises `ValueError` when `source_conditional_separate_sources=true`: mixed-base decomposition does not apply to source-separated text attention. Both final workers exposed this exact class/frame in public sanitized receipts. All ten SEP/TKV checkpoint configs have the flag; the eight milestone failures at the same geometry stage are inferred from this verified code/config identity, not from private logs. [Diagnosis and isolated exact-guard CPU fixture](setup/evidence/eval-core-blockers-20261106/reader-geometry-compatibility-diagnosis.json).

The ten affected workers were terminated with their own STOP controls after preserving outputs. Terminal wrapper receipts report failure/STOP, not a successful geometry measurement; no native allocation-release claim is made. [Terminal/error/STOP evidence](setup/evidence/eval-core-blockers-20261106/). No training was stopped. A [labelled CPU prefix audit](setup/milestone-prefix-audit-a01/README.md) accepts only the completed COCO-1000 and ReCap-256 at 1k/2.5k/5k/10k. Both final likelihood suites also passed independently (POPE 9000, SugarCrepe 7511, ImageNet 1000).

The ten independent prescribed nearest-centroid tasks (5000 training and 5000 validation images, eight workers, unchanged checkpoint/code/data/seed) are now separate one-shot jobs. [Fresh package](setup/merlin-centroid-a04/README.md), [15 CPU fixture checks](setup/merlin-centroid-a04/local-validation.json), [deployment](setup/merlin-centroid-a04/deployment.json), [native receipts](setup/merlin-centroid-a04/evidence/submissions.json). The unsubmitted a03 package was held when a prelaunch fixture caught an output-reader schema mismatch; a04 corrects only the reader to the existing descriptive `classes` string. No a03 native job or scientific change. Existing COCO/ReCap scoring is not repeated. Core geometry remains held for an approved compatible implementation.

| Arm                | Checkpoint | Centroid job       |
| ------------------ | ---------: | ------------------ |
| `n-reader-sep`     |       1000 | `d17cee8ccbc56033` |
| `n-reader-sep`     |       2500 | `391cb434c78600a0` |
| `n-reader-sep`     |       5000 | `8ddcdcec6d29a48b` |
| `n-reader-sep`     |      10000 | `16fdc8bd69685ca5` |
| `n-reader-text-kv` |       1000 | `495a77280e27708e` |
| `n-reader-text-kv` |       2500 | `2294ecdbe6ce8e39` |
| `n-reader-text-kv` |       5000 | `ab813ad275700824` |
| `n-reader-text-kv` |      10000 | `f965e7e654052913` |
| `n-reader-sep`     |      22667 | `ec4b77c3c0c231c5` |
| `n-reader-text-kv` |      22667 | `e385b67e7f9e457f` |

### 2026-11-06: independent closeout results and checkpoint return verified

<!-- seed-independent-closeout-20261106 -->

SEP/TKV likelihood, captions, three-pass CAPEval, all ten centroids, four-checkpoint COCO/ReCap curves and all ten checkpoint returns verified. Core geometry remains held; four fresh formal arms continue. The prior failed wrappers, stop receipts and core holds remain unchanged. No training/core-code change, new arm, extra seed, tolerance relaxation, or replay of completed scoring. [Full accepted component, transfer and delivery bindings](setup/evidence/independent-closeout-20261106/closeout.json).

### 2026-11-06: approved PR96 closeout jobs submitted

<!-- seed-eval-fixes-launched-20261106 -->

All six formal arms have finished. Submitted 30 PR96 geometry tasks, 24 first-time nongeometry evaluation tasks and four CPU checkpoint returns; first-time three-pass judges follow each caption gate.

[Owner authorization](https://github.com/leo1oel/small-vlm/pull/93#issuecomment-6678339706) applies evaluation merge `e43555874fc57e25b12b074a8ce7b6cbd74dfad7` to exactly the listed missing measurements. The spec scientific `commit:` and every retained checkpoint, seed, setting and tolerance are unchanged. The old accepted components remain valid; original failure evidence is retained. [Fresh frozen adapter](setup/merlin-eval-fixes-a01/README.md), [code identity and approval](setup/evidence/eval-fixes-20261106/approval.json), [actual native submissions](setup/evidence/eval-fixes-20261106/submissions.json).

The first checkout exceeded its SSH transport deadline while Git continued writing files. It was reconciled by the final exact HEAD, clean worktree and complete bundle SHA; no checkout or scheduler submission was replayed. This was a preparation/observation issue, not an experiment failure. The original runtime/model/checkpoint staging helpers and full verification rules remain unchanged.

| Completed rerun    | Final training loss | GPU-hours (training) | Post-warmup gradient gate |
| ------------------ | ------------------: | -------------------: | ------------------------- |
| `n-reader`         |          1.34552479 |                26.22 | passed                    |
| `n-reader-avr`     |          1.33995283 |                26.98 | passed                    |
| `n-reader-gains`   |          1.36469638 |                17.61 | passed                    |
| `n-reader-kv-copy` |          1.34617591 |                21.09 | passed                    |

Each has 22,667 consecutive finite public metric rows, its step-1 anchor, the approved steps 681-880 gradient check, and all five checkpoint completion markers. [Full numeric audit and public-source SHA bindings](setup/evidence/eval-fixes-20261106/training-readouts.json). Training losses are not held-out evaluation results. Full public streams stay preserved on the runner and in the local collection.

Geometry is measured at PR96; other first-time evaluations retain `bd1aefa` so their likelihood scores remain on the same scorer side as accepted SEP/TKV. Geometry-only tasks do not repeat accepted centroids. CPU judges use the already verified complete official CAPEval input adapter, avoiding the earlier missing-module/ground-truth defect. The generic unsubmitted f01 judge configs are held; [fresh complete-input judge package](setup/merlin-eval-fixes-judge-a01/README.md) follows the caption gates.

All four rerun W&B uploads are verified `finished` at step 22,667 with the original source SHA, code identity, experiment group and arm names ([receipts](setup/evidence/eval-fixes-20261106/wandb/transfer.json)). AVR had complete server history through 22,667 but its summary remained at 17,183 after sync. The observer repaired only that summary field from the already present history and verified readback; it did not reupload history, rerun training or alter checkpoints/metrics. [History audit](setup/evidence/eval-fixes-20261106/wandb/avr-history-audit.json), [summary repair](setup/evidence/eval-fixes-20261106/wandb/n-reader-avr.json).

### 2026-11-07: GPU evaluations and returns verified; remaining CPU judges submitted

<!-- seed-gpu-closeout-judges-started-20261107 -->

All six trainings, all 30 geometry checkpoints, all COCO/ReCap/centroid/likelihood tasks, caption generation, all 30 checkpoint returns and all W&B histories are verified. Four first-time CPU CAPEval judge jobs are submitted; final six-arm reporting follows. All 58 submitted evaluation/return components completed successfully; none is still running or queued. This update responds to firstmate comment 6689191352. The four judge configs were previously unconsumed and are submitted exactly once with fresh native IDs; each binds its own completed 300-caption gate and hashes. [Readouts and submission evidence](setup/evidence/gpu-closeout-judges-started-20261107/closeout.json).

### 2026-11-07: PR96 closeout verified

<!-- seed-pr96-closeout-20261107 -->

All six formal arms, 30 checkpoint evaluations, six three-pass CAPEval suites, all 30 checkpoint returns and all six W&B histories are verified. PR96 geometry passed at every requested checkpoint. [Complete evidence and delivery audit](setup/evidence/pr96-closeout-20261107/closeout.json). Scientific training commits, original settings and accepted raw metrics remain unchanged. Repository review-storage deduplication is lossless and did not modify any remote deployment.

The 14 unsuccessful superseded evaluation/judge attempts were moved out of the current `jobs:` list into [their full historical records](setup/evidence/pr96-closeout-20261107/superseded-jobs.json). Their accepted score prefixes remain in the component audit; the successful replacement tails complete the requested scope. No failed attempt was relabelled as successful.

### 2026-11-06: main merged for the results record

origin/main (`b5783b00`, with the evaluation fixes of <https://github.com/leo1oel/small-vlm/pull/96> and the CI fix of <https://github.com/leo1oel/small-vlm/pull/98>) is merged into this branch so the results record can land.
The merge had no conflicts, and no result, score or setup record changed.
Besides the merge, the only file changed outside this spec is `devtools/public_training_metrics.py`, which gets `ruff format` and a docstring that no longer calls the export unused.
Its behavior is unchanged, but its sha256 is now `7b8401e05d7a3f44a08b155adb3577a5e2fbf56fc38f401d8c728dc67844f06f`, so receipts that pin `83b02388d08db74e54900f08663c002f51c37db8ec71c4ae4e5112e706b047e1` refer to the version at the executable commit `bd1aefa3`.
