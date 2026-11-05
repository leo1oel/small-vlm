"""Public contracts for prescribed held-out evaluation and checkpoint delivery."""
import gzip, hashlib, json, math, os, subprocess
from pathlib import Path

HEADS={89:'e044761943e8bc92b081e09553004f950028c10f',93:'bd1aefa3609435708d065dc467f148833095b523',94:'1e20ab67c581d1ef1b8d8abe9deef7ed971559e1'}
ARMS={89:['n-selfdistill-own'],93:['n-reader-sep','n-reader-text-kv'],94:['x-route-anneal','x-route-priced','x-dist']}
STEPS=[1000,2500,5000,10000,22667]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def create(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def atomic(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
 with t.open('w') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def append(p,d):
 with Path(p).open('a') as f:f.write(json.dumps(d,allow_nan=False)+'\n');f.flush()
def finite(x):
 if isinstance(x,float):assert math.isfinite(x),'non-finite evaluation value'
 elif isinstance(x,dict):
  for v in x.values():finite(v)
 elif isinstance(x,list):
  for v in x:finite(v)
def validate(c,setup,fresh=False):
 setup=Path(setup);repo=Path(c['repo'])
 assert c['head']==HEADS[c['pr']] and c['arm'] in ARMS[c['pr']]
 assert c['kind'] in ['scores','captions','milestone','two-pass','probe','return','judge']
 assert c['seed']==42 and c['eval_workers']==8 and c['cpus']==8
 assert c['gpus']==(0 if c['kind'] in ['return','judge'] else 1)
 assert c['memory_mib']==(64000 if c['gpus']==0 else 128000)
 assert c['max_new_tokens']==2048 and c['judge_passes']==3 and c['judge_workers']==8
 assert c['step'] in STEPS and (c['step']==22667 or c['kind'] in ['milestone','two-pass'])
 assert c['arm']!='x-dist' or c['kind']=='probe'
 assert c['kind']!='two-pass' or c['pr']==89
 assert c['kind']!='probe' or c['pr']==94
 assert not any(p.exists() for p in [Path(c['root'])/'setup/STOP',setup/'STOP',Path(c['control'])/'STOP'])
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==c['head']
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 for n,h in c['sources'].items():assert sha(setup/n)==h,'adapter source changed'
 for n,h in c['code_sources'].items():assert sha(repo/n)==h,'approved source changed'
 if c['arm']!='x-dist':
  assert sha(c['training_completion'])==c['training_completion_sha256']
  d=read(c['training_completion']);assert d['status']=='passed' and d['exit_code']==0 and d['head']==c['head'] and c['arm'] in d['passed_arms']
 for n in c['checkpoint_manifests']:
  m=read(setup/n);assert m['files'] and all(len(f['identity'])==5 for f in m['files'])
  assert any(f['name']=='model.safetensors' for f in m['files'])
 if c['kind']=='return':assert sorted(read(setup/n)['step'] for n in c['checkpoint_manifests'])==STEPS
 else:assert len(c['checkpoint_manifests'])==1 and read(setup/c['checkpoint_manifests'][0])['step']==c['step']
 if fresh:assert not Path(c['control']).exists() and not Path(c['output']).exists(),'existing attempt/output: reconcile before any retry'
 return True
def caption_dependency(c):
 complete=read(c['caption_completion']);gate=read(c['caption_gate'])
 assert complete['status']=='passed' and complete['exit_code']==0 and complete['head']==c['head']
 assert gate['status']=='passed' and gate['head']==c['head'] and gate['kind']=='captions' and gate['arm']==c['arm']
 for x in gate['files']:assert Path(x['path']).stat().st_size==x['bytes'] and sha(x['path'])==x['sha256']
 assert gate['caption_count']==300 and gate['max_new_tokens']==2048
 return {p:sha(p) for p in [c['caption_completion'],c['caption_gate'],c['captions']]}
def score_gate(p,cp,repo,mode):
 d=read(p);finite(d)
 assert d['checkpoint']==str(Path(cp).resolve()) and d['sdpa_backend']=='math' and d['self_distill_path']==mode
 rows=d['rows'];assert len(rows)==len({r['key'] for r in rows})==1000
 reference=json.loads(gzip.decompress((Path(repo)/'experiments/2026-10-24-route-selfdistill/results/x-dist-s42/coco1000.json.gz').read_bytes()))
 assert {r['key'] for r in rows}=={r['key'] for r in reference['rows']}
 return {'images':1000,'self_distill_path':mode,'nll':d['aggregate']['caption_token_weighted_nll']}
def evaluation_gate(c,cp):
 out=Path(c['output']);kind=c['kind'];details={}
 if kind in ['scores','milestone','two-pass']:details['coco1000']=score_gate(out/'coco1000.json',cp,c['repo'],'two_pass' if kind=='two-pass' else 'single')
 if kind in ['scores','milestone']:
  rows=[json.loads(l) for l in (out/'recap256.jsonl').read_text().splitlines() if l.strip()];finite(rows)
  # One row per ReCap item, including all prescribed conditions and gates.
  assert len(rows)==256 and len({r['key'] for r in rows})==256
  g=read(out/'geometry.json');centroid=read(out/'centroid_probe.json');finite(g);finite(centroid)
  assert g['summary']['n_pairs']==(256 if kind=='milestone' else 1000)
  assert centroid['n_train']==5000 and centroid['n_val']==5000
  details.update(recap256=256,geometry_pairs=g['summary']['n_pairs'],centroid_val=5000)
  if kind=='scores':
   for name in ['pope','sugarcrepe','imagenet100_zeroshot']:
    s=read(out/'likelihood'/(name+'.json'));finite(s)
    rr=[json.loads(l) for l in (out/'likelihood'/(name+'.jsonl')).read_text().splitlines() if l.strip()];assert rr;finite(rr)
    details[name]={'rows':len(rr),'summary':s.get('summary')}
 if kind=='captions':
  caps=read(out/'capeval-captions.json');meta=read(out/'capeval-captions.metadata.json')
  assert len(caps)==300 and all(isinstance(v,str) and v.strip() for v in caps.values())
  assert meta['checkpoint']==str(Path(cp).resolve()) and meta['num_images']==300 and meta['decoding']['max_new_tokens']==2048
  assert (out/'capeval-caption-stats.json').is_file()
  details.update(caption_count=300,max_new_tokens=2048)
 if kind=='probe':
  d=read(out/'probe.json');finite(d);n=1000 if c['arm']=='x-dist' else 200
  assert d['checkpoint']==str(Path(cp).resolve()) and d['layers']==28 and len(d['skip'])==28 and len(d['per_image'])==n and d['sdpa_backend']=='math'
  assert len(d['keep_fraction_per_layer'])==28
  if c['arm']=='x-dist':assert d['pass_through_router'] is True and len(d['static_curve'])==28 and all(abs(k-1)<1e-6 for k in d['keep_fraction_per_layer'])
  details.update(probe_images=n,static_curve=c['arm']=='x-dist')
 files=[]
 for p in sorted(out.rglob('*')):
  if p.is_file() and p.suffix in ['.json','.jsonl','.tsv','.txt'] and not p.name.endswith('.private.log'):
   files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
 assert files
 return dict(status='passed',head=c['head'],arm=c['arm'],kind=kind,step=c['step'],files=files,**details)
