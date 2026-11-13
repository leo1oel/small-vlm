"""Compare two bitident.py outputs tensor by tensor (exact equality)."""

import sys

import torch

before, after = (torch.load(path) for path in sys.argv[1:3])
assert set(before) == set(after), sorted(set(before) ^ set(after))
bad = [key for key in sorted(before) if not torch.equal(before[key], after[key])]
print(f"{len(before)} tensors compared, {len(bad)} differ")
for key in bad[:20]:
    print("DIFF", key, float((before[key].float() - after[key].float()).abs().max()))
sys.exit(1 if bad else 0)
