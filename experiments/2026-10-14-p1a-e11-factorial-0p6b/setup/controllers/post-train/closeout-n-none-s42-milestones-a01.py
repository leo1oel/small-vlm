"""Once-only original milestone summary/collect; archive existing scores without GPU reruns."""
import datetime, hashlib, importlib.util, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=B/'small-vlm-seed';ID='2026-10-14-p1a-e11-factorial-0p6b';C=ROOT/'setup'/ID/'a03'
SOURCE=B/'small-vlm-launch-pr50-tier-a-n-none-s42-a01';HEAD='63fe3afa935b706d3bdacb873bfb332014284167';CORE='0b42da3877cccc7e6d3770793d2fc101b8dbf217'
OUT=C/'closeout-n-none-s42-milestones-a01';DEST=B/'small-vlm-results-pr50-n-none-s42-milestones-a01'
PINS={2500: ('87bc359c8a2b87ad', 'a920973c785d1bcc088d5343768c980a4a128fa25947536b4f1f177023842b7e'), 22667: ('2a370fdf9d7c90de', 'fb82e26707a861da393f95931c9cb8a04c373814e06b86bc38235b6768d19960'), 1000: ('3ec49eda9e783ee1', '473411fd56414c678ff89e201de0bd48ac784919fb3836a8b46b02b7384d0bdd'), 5000: ('e13a0274f2401965', '031f8173b3ae7e9583dd50d00c20a2815ac4b4503397ea641e92052f48e1a99b'), 10000: ('c63b3236b690f57b', '290170e064f995ba6ca850442a81571bde13e7b5222c6090c3f0688bcd54bcaa')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def stop():assert not any(p.exists() for p in [ROOT/'setup/STOP',C.parent/'STOP',C/'STOP',OUT/'STOP',C/'tier-a-a01/STOP'])
def freeze():
 g=['git','-C',str(SOURCE)];assert subprocess.check_output(g+['rev-parse','HEAD'],text=True,timeout=60).strip()==HEAD
 assert not subprocess.check_output(g+['status','--porcelain','--untracked-files=all'],text=True,timeout=60).strip()
 subprocess.run(g+['diff','--exit-code','--quiet',CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md'],check=True,timeout=60)
def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
def validate():
 stop();freeze();assert not OUT.exists() and not DEST.exists()
 result={}
 for step,(jid,digest) in PINS.items():
  part='scores' if step==22667 else 'milestone';attempt=f'n-none-s42-{step}-{part}-a01';w=C/'tier-a-a01'/attempt/'worker'
  assert sha(w/'completion.json')==digest;c=read(w/'completion.json');assert c['job_id']==jid and c['step']==step and c['part']==part and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==c['child_exit_code']==0
  s=read(w.parent/'submission.json');assert s['job_id']==jid and s['launch_commit']==HEAD and s['approved_core']==CORE
  for name,h in c['artifact_sha256'].items():
   assert Path(name).name==name and not name.endswith('.private.log');assert sha(w/name)==h
  inp=read(w/'inputs.json');assert inp['status']=='verified' and inp['benchmark_files']==1259
  o=read(w/'outputs.json');assert o['status']=='passed';d=Path(o['output']);assert d==ROOT/'runs'/ID/'eval'/('n-none-s42' if step==22667 else f'n-none-s42-{step}')
  assert set(o['files'])=={'coco1000.json','recap256.jsonl','recap256.header.json'}
  for name,m in o['files'].items():assert sha(d/name)==m['sha256'] and (d/name).stat().st_size==m['bytes']
  coco=read(d/'coco1000.json');recap=[json.loads(l) for l in (d/'recap256.jsonl').read_text().splitlines() if l.strip()]
  assert len(coco['rows'])==1000 and len(recap)==256;finite(coco);finite(recap)
  if step!=22667:assert not (d/'tier_a.json').exists(),'summary already exists'
  result[str(step)]={'job_id':jid,'completion_sha256':digest,'worker_artifact_sha256':c['artifact_sha256'],'outputs':o,'coco_rows':1000,'recap_rows':256,'numeric_values_finite':True}
 return result

def main():
 os.umask(0o077);v=validate();OUT.mkdir();write(OUT/'invoked.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'controller_sha256':sha(Path(__file__)),'source':str(SOURCE),'head':HEAD,'no_gpu_or_judge_rerun':True});write(OUT/'verification.json',{'status':'passed','steps':v})
 phase='prepare';done=[]
 try:
  # Original collect with an independent result root, leaving every launch/return clone unchanged.
  (DEST/'experiments'/ID).mkdir(parents=True);shutil.copyfile(SOURCE/'experiments'/ID/'README.md',DEST/'experiments'/ID/'README.md')
  sys.path.insert(0,str(SOURCE/'devtools'));sys.dont_write_bytecode=True
  import experiments
  py='/tmp/small-vlm-seed-runtime/venvs/small-vlm/bin/python'
  for step in (1000,2500,5000,10000):
   stop();d=Path(v[str(step)]['outputs']['output']);phase=f'summary-{step}';beg=time.time()
   with (OUT/(phase+'.private.log')).open('x') as log:
    r=subprocess.run([py,str(SOURCE/'devtools/eval_stats.py'),'summarize',str(d)],cwd=SOURCE,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(SOURCE/'src')+':'+str(SOURCE/'devtools')},stdout=log,stderr=subprocess.STDOUT,timeout=600)
   assert r.returncode==0;summary=read(d/'tier_a.json');assert set(summary['measurements'])=={'coco1000','recap256'};finite(summary)
   write(OUT/(phase+'.completed.json'),{'exit_code':0,'seconds':time.time()-beg,'summary_sha256':sha(d/'tier_a.json')})
   phase=f'collect-{step}';assert all(not p.name.endswith('.private.log') for p in experiments.result_files(d))
   paths=experiments.collect(DEST,ID,f'n-none-s42-{step}',d)
   write(OUT/(phase+'.completed.json'),{'status':'passed','original_collect':str(SOURCE/'devtools/experiments.py'),'files':{p:{'sha256':sha(DEST/p),'bytes':(DEST/p).stat().st_size} for p in paths}});done.append(step)
  freeze();write(OUT/'completion.json',{'status':'passed','exit_code':0,'phase':'completed','steps':done,'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'verification_sha256':sha(OUT/'verification.json'),'gpu_reruns':0,'judge_calls':0})
 except BaseException as e:
  write(OUT/'completion.json',{'status':'failed','phase':phase,'error_class':type(e).__name__,'completed_steps':done});raise
if __name__=='__main__':
 if sys.argv[1:]==['--validate']:print(json.dumps({'status':'passed','validation':validate()}))
 else:main()
