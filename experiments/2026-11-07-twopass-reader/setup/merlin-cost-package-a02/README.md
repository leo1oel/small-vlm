# SMA-65 one-job inference cost

Prepared only, no configuration or job. Requires both completed final trainings.
One H100 measures exactly x-dist, S-own two-pass, P two-pass, P+R two-pass and R-SEP,
100 COCO images per path, using approved inference_cost.py defaults (five warmup
images, 32 decode tokens, bf16, MATH SDPA). Full source-stream/local SHA checkpoint
staging uses the existing strict cache protocol under one worker lock. No corpus
copy, extra path, extra seed or training. Scientific head remains
16c9545e2cf2d8aaddb06c108df1efe47bf97608. Six synthetic CPU fixtures passed.

Fresh unsubmitted a02 package: eight-reader runtime helper, original approved scientific code and protocol, actual formal controls a06 P / a07 P+R. Original deployed package remains unused and retained. New checkpoint returns are Azure without optimizer and outside the historical HF scope.
