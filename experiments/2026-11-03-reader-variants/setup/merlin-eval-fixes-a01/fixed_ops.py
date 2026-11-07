"""Exact scope of owner-authorized PR96 evaluation and four completed reader returns."""
import json, subprocess
from pathlib import Path
from closeout_ops import read,sha,finite,score_gate,caption_dependency,STEPS
FIXED='e43555874fc57e25b12b074a8ce7b6cbd74dfad7'
TRAIN={93:'bd1aefa3609435708d065dc467f148833095b523',94:'1e20ab67c581d1ef1b8d8abe9deef7ed971559e1'}
NEW=['n-reader','n-reader-avr','n-reader-gains','n-reader-kv-copy']
def scope(c):
 assert c['pr'] in [93,94] and c['training_head']==TRAIN[c['pr']]
 assert c['seed']==42 and c['eval_workers']==8 and c['cpus']==8
 assert c['max_new_tokens']==2048 and c['judge_passes']==3 and c['judge_workers']==8
 kind=c['kind'];arm=c['arm'];step=c['step']
 if c['pr']==93:
  if kind=='geometry':assert arm in NEW+['n-reader-sep','n-reader-text-kv'] and c['head']==FIXED and step in STEPS
  else:
   assert arm in NEW and c['head']==TRAIN[93]
   assert kind in ['nongeo-scores','nongeo-milestone','captions','return','judge']
   assert step in STEPS[:-1] if kind=='nongeo-milestone' else step==22667
 else:
  assert c['head']==FIXED and step==22667
  assert (kind=='likelihood' and arm in ['x-route-anneal','x-route-priced']) or (kind=='probe' and arm=='x-dist')
 assert c['gpus']==(0 if kind in ['return','judge'] else 1)
 assert c['memory_mib']==(64000 if c['gpus']==0 else 128000)
 assert c['likelihood_benchmarks']==str(Path(c['shared_root'])/'benchmarks')
 assert c['timeout_seconds']>=c['science_timeout_seconds']+7100
 if kind=='probe':assert c['science_timeout_seconds']==14400
 return True
def validate(c,setup,fresh=False):
 scope(c);setup=Path(setup);repo=Path(c['repo'])
 assert not any(p.exists() for p in [Path(c['root'])/'setup/STOP',setup/'STOP',Path(c['control'])/'STOP'])
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==c['head']
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 for n,h in c['sources'].items():assert sha(setup/n)==h,'adapter source changed'
 for n,h in c['code_sources'].items():assert sha(repo/n)==h,'approved code changed'
 if c['arm']!='x-dist':
  assert sha(c['training_completion'])==c['training_completion_sha256']
  d=read(c['training_completion']);assert d['status']=='passed' and d['exit_code']==0 and d['head']==c['training_head'] and c['arm'] in d['passed_arms']
 for n in c['checkpoint_manifests']:
  m=read(setup/n);assert m['files'] and all(len(f['identity'])==5 for f in m['files'])
  assert any(f['name']=='model.safetensors' for f in m['files'])
 if c['kind']=='return':assert sorted(read(setup/n)['step'] for n in c['checkpoint_manifests'])==STEPS
 else:assert len(c['checkpoint_manifests'])==1 and read(setup/c['checkpoint_manifests'][0])['step']==c['step']
 if fresh:assert not Path(c['control']).exists() and not Path(c['output']).exists(),'existing attempt/output: reconcile'
 return True
def likelihood(c,cp):
 details={};out=Path(c['output'])
 for name,expected in [('pope',9000),('sugarcrepe',7511),('imagenet100_zeroshot',1000)]:
  s=read(out/'likelihood'/(name+'.json'));finite(s)
  rr=[json.loads(l) for l in (out/'likelihood'/(name+'.jsonl')).read_text().splitlines() if l.strip()];finite(rr)
  assert len(rr)==len({r['key'] for r in rr})==expected
  assert s['scorer']['checkpoint']==str(Path(cp).resolve()) and s['scorer']['dtype']=='bf16' and s['limit']==0
  if name in ['pope','sugarcrepe']:
   m=read(Path(c['likelihood_benchmarks'])/('pope-statements' if name=='pope' else name)/'manifest.json')
   assert {r['key'] for r in rr}=={r['key'] for r in m['samples']}
  details[name]={'rows':len(rr),'summary':s['summary']}
 return details
def probe_contract(d):
 finite(d);assert d['layers']==28 and len(d['skip'])==28 and d['sdpa_backend']=='math' and d['precision']=='bf16'
 assert d['pass_through_router'] is True and len(d['static_curve'])==28
 assert len(d['keep_fraction_per_layer'])==28 and all(abs(v-1)<1e-6 for v in d['keep_fraction_per_layer'])
 assert len(d['per_image'])==len(d['static_per_image'])==1000
 assert len({r['key'] for r in d['per_image']})==1000
 for a,b in zip(d['per_image'],d['static_per_image']):assert a['key']==b['key'] and len(b['static'])==28 and a['tokens']>0
def evaluation_gate(c,cp):
 out=Path(c['output']);kind=c['kind'];details={}
 if kind in ['nongeo-scores','nongeo-milestone']:
  details['coco1000']=score_gate(out/'coco1000.json',cp,c['repo'],'single')
  rr=[json.loads(l) for l in (out/'recap256.jsonl').read_text().splitlines() if l.strip()];finite(rr)
  assert len(rr)==len({r['key'] for r in rr})==256
  cent=read(out/'centroid_probe.json');finite(cent)
  assert cent['checkpoint']==str(Path(cp).resolve()) and cent['n_train']==cent['n_val']==5000
  details.update(recap256=256,centroid_val=5000,geometry_separate=True)
 if kind in ['likelihood','nongeo-scores']:details.update(likelihood(c,cp))
 if kind=='geometry':
  g=read(out/'geometry.json');finite(g)
  assert g['checkpoint']==str(Path(cp).resolve()) and g['limit']==(0 if c['step']==22667 else 256)
  assert g['summary']['n_pairs']==(1000 if c['step']==22667 else 256)
  details.update(geometry_pairs=g['summary']['n_pairs'],centroid_repeated=False)
 if kind=='captions':
  caps=read(out/'capeval-captions.json');m=read(out/'capeval-captions.metadata.json')
  assert len(caps)==300 and all(isinstance(v,str) and v.strip() for v in caps.values())
  assert m['checkpoint']==str(Path(cp).resolve()) and m['num_images']==300 and m['decoding']['max_new_tokens']==2048
  assert (out/'capeval-caption-stats.json').is_file();details.update(caption_count=300,max_new_tokens=2048)
 if kind=='probe':
  d=read(out/'probe.json');assert d['checkpoint']==str(Path(cp).resolve());probe_contract(d)
  details.update(probe_images=1000,static_curve=True,static_per_image=True)
 files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file() and p.suffix in ['.json','.jsonl','.tsv','.txt'] and '.private.' not in p.name]
 assert files
 return dict(status='passed',head=c['head'],training_head=c['training_head'],arm=c['arm'],kind=kind,step=c['step'],files=files,**details)
