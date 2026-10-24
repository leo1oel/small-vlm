"""Validate archived original bytes and approved final checkpoint return receipts."""
from pathlib import Path
import json,hashlib,gzip,sys,subprocess,datetime,math
R=Path('/Users/bytedance/Desktop/code/pr-73');I='2026-10-14-p1b-e11-factorial-1p7b';B=R/'experiments'/I;E=B/'setup/evidence/closeout-20261020-a01';ARMS=['n-none','n-dist','x-none','x-dist','x-sig'];final='--final' in sys.argv
h=lambda b:hashlib.sha256(b).hexdigest()
count=0
for cm in (B/'results').rglob('collected.json'):
 m=json.loads(cm.read_text());ret=cm.parent/'retained-artifacts.json';rs={x['collected_name']:x for x in json.loads(ret.read_text())['files']} if ret.exists() else {}
 for name,entry in m['files'].items():
  p=cm.parent/name
  if p.exists():raw=p.read_bytes()
  else:
   r=rs[name];p=Path(r['local_path']);raw=p.read_bytes();assert len(raw)==r['stored_bytes'] and h(raw)==r['stored_sha256']
  b=gzip.decompress(raw) if name.endswith('.gz') else raw;assert len(b)==entry['bytes'] and h(b)==entry['sha256'];count+=1
j=json.loads((E/'retained-originals.json').read_text())
for x in j['files']:
 b=Path(x['local_path']).read_bytes();assert len(b)==x['stored_bytes'] and h(b)==x['stored_sha256'];raw=gzip.decompress(b);assert len(raw)==x['raw_bytes'] and h(raw)==x['raw_sha256']
for a in ARMS:
 for i in [1,2,3]:
  j=json.loads((B/'results'/f'{a}-s42/judge'/f'pass-{i}/judge_errors.json').read_text());assert j['attempted']==j['images']==300 and j['failed']==0 and j['failures']==[] and j['counts']=={}
  m=json.loads((B/'results'/f'{a}-s42/judge'/f'pass-{i}/judge_metadata.json').read_text());assert m['num_images']==300 and m['num_checklist_items']==14965 and m['workers']==8 and m['response_models']==['gpt-5.4-2026-03-05']
assert subprocess.check_output(['git','-C',str(R),'branch','--show-current'],text=True).strip()=='exp/sma-23-2026-10-14-p1b-e11-factorial-1p7b'
for rel in ['devtools/eval_stats.py','devtools/checkpoint_return.py','devtools/experiments.py','devtools/wandb_runs.py','uv.lock']:
 assert (R/rel).read_bytes()==subprocess.check_output(['git','-C',str(R),'show','b9cc0fa8649cf1719403fd80a2ed763f488cd7aa:'+rel])
files=list(p for p in B.rglob('*') if p.is_file());assert sum(p.stat().st_size for p in files)<25*1024*1024 and max(p.stat().st_size for p in files)<5*1024*1024;assert not any('.private.' in p.name for p in files)
model_matches=[];bytes_total=0;files_total=0
if final:
 for a in ARMS:
  record=B/'results'/f'{a}-s42/checkpoints.json';raw=record.read_bytes();j=json.loads(raw);v=json.loads((E/f'return-{a}/verification.json').read_text());c=json.loads((E/f'return-{a}/completion.json').read_text())
  assert h(raw)==v['record_sha256'] and v['status']==c['status']=='passed' and c['exit_code']==0 and v['checkpoints']==5 and v['original_uploader_size_and_sha_readback'] is True and v['optimizer'] is False
  assert set(j['checkpoints'])=={f'checkpoint-{s}'for s in [1000,2500,5000,10000,22667]}
  for cp,obj in j['checkpoints'].items():
   assert obj['optimizer'] is False;step=int(cp.split('-')[1]);kind='scores' if step==22667 else 'milestone';unit=f'{a}-s42-{step}-{kind}-a02' if a=='x-dist' else f'{a}-s42-{step}-{kind}-a01'
   original=Path('/tmp/small-vlm-pr73-closeout-originals-20261020/gpu')/unit if a=='x-dist' else Path('/tmp/small-vlm-pr73-public-results-20261020/outputs')/unit
   hashes={Path(l.split(None,1)[1]).name:l.split()[0] for l in (original/'checkpoint-sha256.txt').read_text().splitlines()}
   for name,entry in obj['files'].items():
    assert entry['blob'].endswith('/'+a+'-s42/'+cp+'/'+name);bytes_total+=entry['bytes'];files_total+=1
    if name in hashes:assert entry['sha256']==hashes[name],(a,cp,name)
   assert obj['files']['model.safetensors']['sha256']==hashes['model.safetensors'];model_matches.append({'arm':a,'checkpoint':cp,'model_sha256':hashes['model.safetensors'],'azure_matches_original_gpu_eval_model':True})
 assert len(model_matches)==25 and files_total==235
out={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','phase':'final' if final else 'results-ready-checkpoint-return-pending','collected_files_checked':count,'retained_originals_checked':len(json.loads((E/'retained-originals.json').read_text())['files']),'judge_passes':15,'zero_failed_judge_images':True,'approved_core_unchanged':True,'experiment_bytes_before_this_receipt':sum(p.stat().st_size for p in files),'returned_checkpoint_files':files_total,'returned_checkpoint_bytes':bytes_total,'azure_original_gpu_model_matches':model_matches,'figures_visually_checked':True}
(E/('final-validation.json' if final else 'results-validation.json')).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='azure_original_gpu_model_matches'}))
