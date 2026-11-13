# SMA-66 period-free ImageNet rows from SMA-65

Prepared only; no configuration or native job. One H100, eight CPUs, 128 GB,
six hours. The approved 9acf895ea5568ef2976b2d59b98e28cb93f0d538 scorer runs
only imagenet100_zeroshot, all 1,000 original images, for P and P+R two_pass
and N-dist, X-dist and R-SEP single. Original SMA-65 evaluations and judges
must have actual passed receipts at 16c9545e before binding a configuration.

Fresh output directories copy every public scientific metric byte except the
four possible ImageNet json/jsonl or compressed variants. The ImageNet scorer
starts with empty files. A complete manifest pins original SHA and file identity;
copying checks full SHA, the original selection and 1,000 unique image keys,
unchanged other metrics, and original source identity before publication.
Private files, links, stale outputs, malformed or duplicate rows, corruption
and nonfinite scores fail closed. Partials and original evaluations survive.

The new committed top-1 is compared to its original with tolerance 0.002.
An anchor miss is labelled for PR reporting, while within-merlin rescored rows
remain valid as the spec says. No other harness, judge or training is rerun.
Worker-local model/data/checkpoint caches retain one lock, eight total source
readers, complete bytes/SHA, strict reuse and the original hardware guards.
Public sanitized receipts expose phases and validations; private logs stay unread.

Operational revision a17: use the exact accepted SMA-65 post-hoc comparator audits (original terminal failure receipts remain intact and bound), and the actual completed P/P+R evaluation plus archived three-pass judge receipts. All archived judge files and other measurements remain byte-identical in the ImageNet-only copies. The owner's existing pass 1 is primary in downstream comparison; no judge is called here and passes 2/3 remain archive only. Bind HF_HOME/HF_HUB_CACHE/HUGGINGFACE_HUB_CACHE/VLM_HF_HOME to the verified local model cache, remove TRANSFORMERS_CACHE, and validate all five model configurations offline before scoring. Fresh a17-imagenet65-cache-binding; prior never-submitted a12 is preserved. The unchanged approved scorer, 1000 original images, five paths and 0.002 anchor tolerance remain required. No configurations or jobs have been created.
