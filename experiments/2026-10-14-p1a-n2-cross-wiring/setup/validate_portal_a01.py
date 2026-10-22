"""Check the original PORTAL output without changing its estimator."""
import json,sys,torch
from pathlib import Path
from safetensors import safe_open
base,out,receipt=map(Path,sys.argv[1:])
meta=json.loads(out.with_suffix('.json').read_text())
assert meta['target']=='connector' and (meta['images'],meta['rank'],meta['kv_rank'])==(1024,512,128)
assert meta['base_init_state']==str(base)
new=set(meta['tensors']);assert new and all('.connector.' in x for x in new)
with safe_open(base,framework='pt',device='cpu') as a,safe_open(out,framework='pt',device='cpu') as b:
 assert set(b.keys())==set(a.keys())|new and not (set(a.keys())&new)
 for key in a.keys():
  x=a.get_tensor(key);y=b.get_tensor(key);assert x.dtype==y.dtype and x.shape==y.shape and torch.equal(x,y);assert torch.isfinite(y).all()
 for key in new:
  y=b.get_tensor(key);assert y.dtype==torch.float32 and torch.isfinite(y).all()
 record={'status':'passed','unchanged_parent_tensors':len(a.keys()),'connector_tensors':sorted(new),'all_finite':True,'metadata':meta}
with receipt.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
