"""CPU-only byte-preserving validation against the approved original assembler."""
import gc
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from campaign_init_state import n2a, n2b, weights

arm, root, output, receipt = sys.argv[1:]
root=Path(root)
torch.set_num_threads(8)
native=weights(root/'n-dist'); sig=weights(root/'x-sig')
if arm=='n2a': expected=n2a(native,sig)
else:
    assert arm=='n2b'
    expected=n2b(native,weights(root/'stage1'),sig)
actual=load_file(output,device='cpu')
assert set(actual)==set(expected)
assert not any(k.startswith('model.connector.') for k in actual)
for name,tensor in actual.items():
    original=expected[name]
    assert tensor.dtype==original.dtype and tensor.shape==original.shape
    assert torch.equal(tensor,original) and bool(torch.isfinite(tensor).all())
with Path(receipt).open('x') as f:
    json.dump({'status':'passed','arm':arm,'tensors':len(actual),'all_tensor_values_shapes_dtypes_match_original_assembler':True,'finite':True,'connector_absent':True,'device':'cpu'},f,indent=2);f.write('\n')
