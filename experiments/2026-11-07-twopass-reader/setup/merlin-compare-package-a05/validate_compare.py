"""Require complete paired sets and all pre-registered readout cells."""
import gzip,json,math,sys
from pathlib import Path
from contract import LABELS,sha
def load(p):
 p=Path(p)
 return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def lines(p):
 p=Path(p);b=gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes()
 return [json.loads(x) for x in b.splitlines() if x]
def find(d,n):return d/n if (d/n).exists() else d/(n+'.gz')
def check_inputs(root):
 from eval_stats import load_judge_passes
 reference=None
 for label in LABELS:
  d=Path(root)/label;co=load(find(d,'coco1000.json'))['rows'];rec=lines(find(d,'recap256.jsonl'))
  keys={'coco':{r['key'] for r in co},'recap':{r['key'] for r in rec}}
  assert len(co)==len(keys['coco'])==1000 and len(rec)==len(keys['recap'])==256
  assert all(r['content_tokens']>0 for r in co)
  for name,count in [('pope',9000),('sugarcrepe',7511),('imagenet100_zeroshot',1000)]:
   rows=lines(find(d/'likelihood',name+'.jsonl'));keys[name]={r['key'] for r in rows};assert len(rows)==len(keys[name])==count
   if name=='pope':assert len({r['image_key'] for r in rows})==500 and all('llr_text' in r and 'logp_image' in r for r in rows)
  judges=load_judge_passes(d/'judge');assert set(judges)=={'images','counts'}
  keys['judge']=set(judges['images'].tolist());assert len(judges['images'])==len(keys['judge'])==300
  assert judges['counts'].shape==(1,300,3)
  import numpy as np
  assert np.isfinite(judges['counts']).all() and (judges['counts']>=0).all()
  assert (judges['counts'][:,:,0]+judges['counts'][:,:,1]<=judges['counts'][:,:,2]).all()
  if reference is None:reference=keys
  else:assert reference==keys,'paired image/key sets differ'
 return {k:len(v) for k,v in reference.items()}
def check_outputs(output,repo):
 sys.path.insert(0,str(Path(repo)/'experiments/2026-11-07-twopass-reader'))
 from readout import BENCHMARKS,CONTRASTS,dig,classify,outcomes
 assert len(CONTRASTS)==7 and len(BENCHMARKS)==14
 expected={b+'-vs-'+a+'.json' for b,a in CONTRASTS.values()}|{'readout.json','readout.md'}
 assert {p.name for p in Path(output).iterdir() if p.is_file()}==expected
 for b,a in CONTRASTS.values():
  d=load(Path(output)/(b+'-vs-'+a+'.json'))
  for name,path,*_ in BENCHMARKS:
   entry=dig(d,path);assert entry is not None,name
   assert math.isfinite(entry['difference']) and len(entry['ci95'])==2 and all(math.isfinite(x) for x in entry['ci95'])
 table=classify(Path(output));d=load(Path(output)/'readout.json')
 assert d['contrasts']==table and d['outcomes']==outcomes(table)
 return dict(contrasts=len(CONTRASTS),benchmarks=len(BENCHMARKS),outcomes=d['outcomes'])
if __name__=='__main__':
 mode,root,repo=sys.argv[1:];sys.path.insert(0,str(Path(repo)/'devtools'))
 print(json.dumps(check_inputs(root) if mode=='inputs' else check_outputs(root,repo)))
