# GPU smoke preparation timeout

The original worker completed with failure at 2026-10-24 20:44:58 SGT in `cache-recap-inputs`: `TimeoutError`, wrapper exit 2. The frozen adapter's three-hour cache budget expired. The last transfer counter was 428,639,858,688 / 575,135,408,302 bytes at 20:44:56 SGT (74.5%). No smoke optimizer steps, COCO scores or formal training started. This is an operational preparation failure, not a model result.

The worker completion establishes the terminal outcome. Native status was last observed running before completion; no subsequent native state or platform allocation release is claimed. This job has been removed from native polling. No private logs were accessed.

The original public files here passed full SSH/base64 transfer SHA checks and the frozen approved checkout was still clean. `transfer-and-identity.json` records exact identities and the last progress row. Partial data, logs and the frozen source were not modified. Current worker-local partial availability and free disk are unverified. Copy counters are not full-file SHA validation.

[Earlier low-utilization warning](../alert-low-util-20261024T1210Z/README.md) is retained separately. The actual exit is the adapter timeout; no platform watchdog kill is asserted.

The four-GPU retry is held pending a preparation/placement plan that provides fully verified local inputs within the platform's low-utilization limit. Increasing the GPU-side deadline alone does not resolve that constraint. No new GPU request, rule bypass, subset, seed, scientific-code change or formal run was launched. PR80's separate CPU-only timeout recovery does not establish that PR82 has a warm local cache.
