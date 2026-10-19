"""Once-only original milestone summary/collect; archive existing scores without GPU reruns."""
import datetime, hashlib, importlib.util, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=B/'small-vlm-seed';ID='2026-10-14-p1a-e11-factorial-0p6b';C=ROOT/'setup'/ID/'a03'
SOURCE=B/'small-vlm-launch-pr50-tier-a-n-dist-s43-a01';HEAD='4fa6c3570e221ee5c1c827f0319f6635103f3dbe';CORE='0b42da3877cccc7e6d3770793d2fc101b8dbf217'
OUT=C/'closeout-n-dist-s43-milestones-a01';DEST=B/'small-vlm-results-pr50-n-dist-s43-milestones-a01'
PINS={22667: ('33cbfb03fbdb461a', '535fd0fe5e20894a7eaa7578fd5fc4fb500bd8447368041ed6debb3f8d5da31b'), 1000: ('97a11ef4cd13048e', 'e0dc2a84f0323a12de7ce5b7f78b772b9da9a193d82c63b302650cccd7ae77d3'), 2500: ('3d4db3ae6a5bb27e', '4ffd7875cf34583eb2b01cc01f9b141e4c9f24c4d8aeef38e0f2d345ee9558cd'), 5000: ('efddd147c78e701f', '429bc88e00fde2c4a6266a2368f89dd2557dd828fad4641820eb854e90b73d1c'), 10000: ('7e715bffcd4b68f0', '45f87dd4f519e60727b47eb15736413f33e66e415dc8265bf81ab40e0e13335e')}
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
  part='scores' if step==22667 else 'milestone';attempt=f'n-dist-s43-{step}-{part}-a01';w=C/'tier-a-a01'/attempt/'worker'
  assert sha(w/'completion.json')==digest;c=read(w/'completion.json');assert c['job_id']==jid and c['step']==step and c['part']==part and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==c['child_exit_code']==0
  s=read(w.parent/'submission.json');assert s['job_id']==jid and s['launch_commit']==HEAD and s['approved_core']==CORE
  for name,h in c['artifact_sha256'].items():
   assert Path(name).name==name and not name.endswith('.private.log');assert sha(w/name)==h
  inp=read(w/'inputs.json');assert inp['status']=='verified' and inp['benchmark_files']==1259
  o=read(w/'outputs.json');assert o['status']=='passed';d=Path(o['output']);assert d==ROOT/'runs'/ID/'eval'/('n-dist-s43' if step==22667 else f'n-dist-s43-{step}')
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
   paths=experiments.collect(DEST,ID,f'n-dist-s43-{step}',d)
   write(OUT/(phase+'.completed.json'),{'status':'passed','original_collect':str(SOURCE/'devtools/experiments.py'),'files':{p:{'sha256':sha(DEST/p),'bytes':(DEST/p).stat().st_size} for p in paths}});done.append(step)
  freeze();write(OUT/'completion.json',{'status':'passed','exit_code':0,'phase':'completed','steps':done,'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'verification_sha256':sha(OUT/'verification.json'),'gpu_reruns':0,'judge_calls':0})
 except BaseException as e:
  write(OUT/'completion.json',{'status':'failed','phase':phase,'error_class':type(e).__name__,'completed_steps':done});raise
if __name__=='__main__':
 if sys.argv[1:]==['--validate']:print(json.dumps({'status':'passed','validation':validate()}))
 else:main()
