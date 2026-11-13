"""Strict, value-safe acceptance of the single approved CAPEval judge pass."""
import hashlib,json,math
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def finite(x):
 if isinstance(x,float):assert math.isfinite(x),'non-finite result'
 elif isinstance(x,dict):
  for v in x.values():finite(v)
 elif isinstance(x,list):
  for v in x:finite(v)

def validate(eval_dir,model_name,captions_path):
 E=Path(eval_dir);captions=json.loads(Path(captions_path).read_text())
 assert len(captions)==300 and all(isinstance(v,str) and v.strip() for v in captions.values())
 assert {p.name for p in (E/"judge").glob("pass-*")}=={"pass-1"},"unexpected judge pass"
 names=[];summaries=[]
 for k in range(1,2):
  J=E/'judge'/('pass-'+str(k))
  meta=json.loads((J/'judge_metadata.json').read_text());rows=[json.loads(l) for l in (J/'verdicts.jsonl').read_text().splitlines() if l]
  assert meta['num_images']==300 and meta['captions']==captions_path
  assert len(rows)==300 and {r['image_id'] for r in rows}==set(captions) and all(r['status']=='ok' for r in rows)
  finite(rows)
  errors=json.loads((J/'judge_errors.json').read_text());assert errors['failed']==0
  metrics=json.loads((J/'metrics.json').read_text());summary=metrics['models'][model_name]['summary'];assert summary['n_images']==300
  assert all(math.isfinite(summary[v]) for v in ['C','P']);summaries.append(summary)
  names.extend(str((J/n).relative_to(E)) for n in ['judge_metadata.json','verdicts.jsonl','judge_errors.json','metrics.json'])
 tier=json.loads((E/'tier_a.json').read_text());finite(tier);assert tier['capeval']['n_passes']==1 and tier['capeval']['n_images']==300;names.append('tier_a.json')
 return dict(summaries=summaries,files=[dict(path=str(E/n),bytes=(E/n).stat().st_size,sha256=sha(E/n)) for n in names])
