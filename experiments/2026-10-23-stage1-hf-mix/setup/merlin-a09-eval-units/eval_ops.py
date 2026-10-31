"""Operational validation only; execute scientific launchers from frozen checkouts."""
import hashlib,json,math,subprocess
from pathlib import Path
HEADS={80:'ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce',82:'0c06930c2717cca10d9494822fbb57f97b1bcb8c'}
ARMS={80:['n-dist','x-dist','n-dist-mix','x-dist-mix'],82:['n-dist','x-dist','x-route','n-selfdistill']}
STEPS=[22667,1000,2500,5000,10000]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def checked(p,d):
 assert sha(p)==d,'changed public receipt'
 return read(p)
def stamp(p):
 s=Path(p).stat();return {k:getattr(s,'st_'+k) for k in ['ino','size','mtime_ns','ctime_ns','mode']}
def units(c):
 base=Path(c['campaign_root']);arm=c['arm'];result=[]
 for step in STEPS:
  out=base/'eval'/(arm+'-s42'+('' if step==22667 else '-'+str(step)))
  for part in (['scores','captions'] if step==22667 else ['milestone']):result.append(dict(step=step,part=part,output=str(out)))
  if arm=='n-selfdistill':result.append(dict(step=step,part='coco-two-pass',output=str(base/'eval'/(arm+'-s42-twopass')/('coco1000-'+str(step)+'.json'))))
 return result

def validate_checkpoint(c,step):
 e=c['checkpoints'][str(step)];p=Path(e['path'])
 assert p==Path(c['campaign_root'])/c['arm']/'0.6b/s42/cosine'/('checkpoint-'+str(step))
 m=checked(p/'checkpoint_complete.json',e['marker_sha256']);assert m['global_step']==step and m['world_size']==4
 assert sha(p/'config.json')==e['config_sha256']
 assert any(n.endswith('.safetensors') for n in e['files'])
 for n,s in e['files'].items():
  assert Path(n).name==n and stamp(p/n)==s,'checkpoint source identity changed'
 return p

def validate_evidence(c,setup,fresh=True):
 assert c['pr'] in HEADS and c['head']==HEADS[c['pr']] and c['arm'] in ARMS[c['pr']]
 assert c['kind']=='eval' and c['gpus']==1 and c['cpus']==8 and c['timeout_seconds']==43100
 assert c['units']==units(c),'evaluation contract changed'
 d=checked(c['training_completion'],c['training_completion_sha256'])
 v=checked(c['training_verification'],c['training_verification_sha256'])
 assert d['status']=='passed' and d['exit_code']==d['child_exit_code']==0 and d['head']==c['head']
 assert v['status']=='passed' and v['global_step']==22667 and v['world_size']==4
 assert v['checkpoint']==c['checkpoints']['22667']['path']
 for step in STEPS:validate_checkpoint(c,step)
 d=checked(c['stage_completion'],c['stage_completion_sha256']);assert d['status']=='passed' and d['head']==HEADS[82]
 d=checked(Path(c['shared_root'])/'completion.json',c['shared_receipt_sha256'])
 assert d['status']=='passed' and d['full_sha256_verified'] and d['manifest_sha256']==sha(setup/'all-inputs.json')
 assert d['files']==15765 and d['bytes']==585613985799
 if fresh:
  for u in c['units']:assert not Path(u['output']).exists(),'existing output; reconcile before recovery'

def validate_launch(c,setup):
 assert subprocess.check_output(['git','-C',c['repo'],'rev-parse','HEAD'],text=True).strip()==c['head']
 assert not subprocess.check_output(['git','-C',c['repo'],'status','--porcelain'],text=True).strip()
 assert sha(Path(c['repo'])/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for name,digest in c['sources'].items():assert sha(setup/name)==digest,'changed operational source'
 validate_evidence(c,setup)

def unique_keys(rows):
 keys=[x['key'] for x in rows];assert len(keys)==len(set(keys));return set(keys)
def verify_coco(p,c,step,path):
 d=read(p);cp=c['checkpoints'][str(step)];manifest=Path(c['shared_root'])/'benchmarks/paper-heldout-20261002-coco-val1000/manifest.json'
 assert len(d['rows'])==1000 and unique_keys(d['rows'])==unique_keys(read(manifest)['samples'])
 assert d['checkpoint']==cp['path'] and d['checkpoint_config_sha256']==cp['config_sha256']
 assert d['sdpa_backend']=='math' and d.get('self_distill_path','single')==path
 assert d['manifest_sha256']==sha(manifest)
 assert d['weight_files_sha256']==c['checkpoint_weight_hashes'][str(step)]
 for r in d['rows']:
  assert r['target_tokens']>0
  for cond in ['correct','shuffled','blank']:assert math.isfinite(r[cond+'_nll_sum'])
 if c['arm']=='x-route':
  k=d['image_depth_router']['keep_fraction_per_layer'];assert len(k)==28 and all(math.isfinite(x) and 0<=x<=1 for x in k)
 return d

def verify_unit(c,u):
 p=Path(u['output']);step=u['step'];cp=c['checkpoints'][str(step)];part=u['part'];shared=Path(c['shared_root'])
 files=[]
 if part=='coco-two-pass':verify_coco(p,c,step,'two_pass');files=[p]
 elif part=='captions':
  captions=read(p/'capeval-captions.json');names=[json.loads(l)['img_path'] for l in (shared/'benchmarks/CAPEval/data/checklist.jsonl').read_text().splitlines() if l.strip()]
  assert len(names)==len(set(names)) and set(captions)==set(names) and all(isinstance(v,str) and v.strip() for v in captions.values())
  meta=read(p/'capeval-captions.metadata.json');assert meta['checkpoint']==cp['path'] and meta['num_images']==len(names)
  assert meta['decoding']['do_sample'] is False and meta['decoding']['temperature']==0 and meta['decoding']['max_new_tokens']==2048
  stats=read(p/'capeval-caption-stats.json');assert stats['n_captions']==len(names) and stats['max_new_tokens']==2048
  files=[p/n for n in ['capeval-captions.json','capeval-captions.metadata.json','capeval-caption-stats.json']]
 else:
  verify_coco(p/'coco1000.json',c,step,'single')
  rows=[json.loads(l) for l in (p/'recap256.jsonl').read_text().splitlines() if l.strip()]
  assert len(rows)==256 and unique_keys(rows)==unique_keys(read(shared/'benchmarks/evalset-recap256/manifest.json')['samples'])
  assert all(math.isfinite(r[k]) for r in rows for k in ['image','shuffled','gray'])
  header=read(p/'recap256.header.json');assert header['checkpoint']==cp['path'] and header['dtype']=='fp32'
  g=read(p/'geometry.json');assert g['checkpoint']==cp['path'] and g['limit']==(256 if part=='milestone' else 0)
  d=read(p/'centroid_probe.json');assert d['checkpoint']==cp['path'] and d['limit']==0 and d['n_train']==d['n_val']==5000
  assert all(math.isfinite(x) and 0<=x<=1 for x in d['accuracy_by_layer'].values())
  if c['arm'].startswith('x-'):assert all('T%02d'%n in d['accuracy_by_layer'] for n in range(29))
  files=[p/n for n in ['coco1000.json','recap256.jsonl','recap256.header.json','geometry.json','centroid_probe.json','checkpoint-sha256.txt']]
  if part=='scores':
   for name in ['pope','sugarcrepe','imagenet100_zeroshot']:
    f=p/'likelihood'/(name+'.json');d=read(f);assert d['limit']==0 and d['n_items']>0 and d['scorer']['checkpoint']==cp['path'] and d['scorer']['config_sha256']==cp['config_sha256']
    row_file=p/'likelihood'/(name+'.jsonl');lr=[json.loads(l) for l in row_file.read_text().splitlines() if l.strip()]
    assert len(lr)==d['n_items'];unique_keys(lr)
    if name in ['pope','sugarcrepe']:
     input_name='pope-statements' if name=='pope' else 'sugarcrepe'
     assert unique_keys(lr)==unique_keys(read(shared/'benchmarks'/input_name/'manifest.json')['samples'])
    else:assert d['n_items']==1000
    files.extend([f,row_file])
 validate_checkpoint(c,step)
 return dict(status='passed',part=part,step=step,checkpoint=cp['path'],files=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in files],scientific_acceptance=False)
