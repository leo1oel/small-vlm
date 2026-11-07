"""Check the native five-path cost result without changing or interpreting it."""
import json,math
from pathlib import Path
from contract_eval import PATHS,sha

def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
def validate(path,checkpoints):
 d=json.loads(Path(path).read_text());finite(d)
 assert (d['images'],d['warmup'],d['decode_tokens'],d['sdpa_backend'],d['dtype'])==(100,5,32,'math','bf16')
 assert set(d['arms'])==set(checkpoints)=={n for n,_ in PATHS}
 for n,p in PATHS:
  a=d['arms'][n];assert a['checkpoint']==str(Path(checkpoints[n]).resolve()) and a['self_distill_path']==p and a['images_timed']==100
  assert set(a['median_ms'])=={'prefill','decode_step','score_forward'} and a['parameters']['inference']>0
 return dict(gpu=d['gpu'],images=100,paths=[n for n,_ in PATHS],output=str(path),sha256=sha(path),scientific_acceptance=False)
