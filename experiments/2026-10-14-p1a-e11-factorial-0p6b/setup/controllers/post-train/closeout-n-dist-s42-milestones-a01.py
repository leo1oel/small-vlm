"""Once-only original milestone summary/collect; archive existing scores without GPU reruns."""
import datetime, hashlib, importlib.util, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=B/'small-vlm-seed';ID='2026-10-14-p1a-e11-factorial-0p6b';C=ROOT/'setup'/ID/'a03'
SOURCE=B/'small-vlm-launch-pr50-tier-a-n-dist-s42-a01';HEAD='61e55bc11b5cec9928b2a84e896ac2fb8d5457d2';CORE='0b42da3877cccc7e6d3770793d2fc101b8dbf217'
OUT=C/'closeout-n-dist-s42-milestones-a01';DEST=B/'small-vlm-results-pr50-n-dist-s42-milestones-a01'
PINS={1000: ('982c7df6b7c823a9', 'ecd1c463c5cfba41b4f76a3c0acf3e23d42b94a0ab3b2f8f797c21814e840415'), 5000: ('d4b9bf3d22faa6e0', 'f1e8b514c185265f9655a060a8952d69edf799f03c6c237f949a28bf517d1f3b'), 22667: ('44e144e67afb4c8f', 'a5fd7c798dd2a6c23081b18f8ccb6ee65e5149a0c913ee0a7f672120be84851a'), 2500: ('6a07df160b577753', '2a9a37f886a7a2397943091c8ecc6bf321c122441d0c73ea4073d74284800e6d'), 10000: ('72b8c90edf7f8d1f', '987422adc926ee0b783225df1079fd7217e5263c82be2deb645eba6886a74e42')}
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
  part='scores' if step==22667 else 'milestone';attempt=f'n-dist-s42-{step}-{part}-a01';w=C/'tier-a-a01'/attempt/'worker'
  assert sha(w/'completion.json')==digest;c=read(w/'completion.json');assert c['job_id']==jid and c['step']==step and c['part']==part and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==c['child_exit_code']==0
  s=read(w.parent/'submission.json');assert s['job_id']==jid and s['launch_commit']==HEAD and s['approved_core']==CORE
  for name,h in c['artifact_sha256'].items():
   assert Path(name).name==name and not name.endswith('.private.log');assert sha(w/name)==h
  inp=read(w/'inputs.json');assert inp['status']=='verified' and inp['benchmark_files']==1259
  o=read(w/'outputs.json');assert o['status']=='passed';d=Path(o['output']);assert d==ROOT/'runs'/ID/'eval'/('n-dist-s42' if step==22667 else f'n-dist-s42-{step}')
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
   paths=experiments.collect(DEST,ID,f'n-dist-s42-{step}',d)
   write(OUT/(phase+'.completed.json'),{'status':'passed','original_collect':str(SOURCE/'devtools/experiments.py'),'files':{p:{'sha256':sha(DEST/p),'bytes':(DEST/p).stat().st_size} for p in paths}});done.append(step)
  freeze();write(OUT/'completion.json',{'status':'passed','exit_code':0,'phase':'completed','steps':done,'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'verification_sha256':sha(OUT/'verification.json'),'gpu_reruns':0,'judge_calls':0})
 except BaseException as e:
  write(OUT/'completion.json',{'status':'failed','phase':phase,'error_class':type(e).__name__,'completed_steps':done});raise
if __name__=='__main__':
 if sys.argv[1:]==['--validate']:print(json.dumps({'status':'passed','validation':validate()}))
 else:main()
