# Shared public input manifests

This directory stores the two identical input manifests once within this experiment,
so completed evaluation evidence fits the experiment's 25 MiB review limit.
`references.json` records every package's original raw filename, bytes and SHA256,
the compressed artifact's identity, and the prior Git head and stored-file identity.
Each package's `*.reference.json` points here. No manifest entry, source revision,
configuration, remote file or running process changed.

To reconstruct exact manifest bytes for review, run `restore.py PACKAGE NEW_DIRECTORY`
from any directory. The destination must not already exist. The helper verifies the
compressed and raw SHA256 values before writing. It does not submit or run a package.
Consumed launch controllers remain consumed. The original compressed review files
also remain available at the recorded Git heads.

Other large evidence may retain its historical gzip/XZ representation; its existing
transfer receipt continues to bind the original uncompressed bytes.
