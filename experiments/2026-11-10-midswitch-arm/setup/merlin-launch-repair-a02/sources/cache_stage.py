"""Reuse the tested copy/cache library with a manifest-addressed local cache.

The parent holds the shared node-local staging lock. Runtime and each input cache
are staged sequentially, so there are at most eight simultaneous source readers.
"""
import json
from pathlib import Path
import sys
from input_cache import stage_models, sha

manifest, root, receipt = map(Path, sys.argv[1:])
assert root in [Path(parent) / sha(manifest) for parent in ('/tmp/small-vlm-inputs','/tmp/small-vlm-inputs-recovery-a02')]
result = stage_models(root, manifest)
with receipt.open('x') as f:
    json.dump(dict(result, local_root=str(root)), f, indent=2)
    f.write('\n')
print(json.dumps(dict(status='passed', local_root=str(root), files=result['file_count'], bytes=result['bytes'])), flush=True)
