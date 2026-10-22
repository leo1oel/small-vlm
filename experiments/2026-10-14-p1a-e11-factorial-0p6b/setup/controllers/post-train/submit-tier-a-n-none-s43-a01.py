"""Once-only six native GPU submissions for the approved completed n-none/s43 run."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

BASE=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
ROOT=BASE/'small-vlm-seed'
ID='2026-10-14-p1a-e11-factorial-0p6b'
CORE='0b42da3877cccc7e6d3770793d2fc101b8dbf217'
REPO=BASE/'small-vlm-launch-pr50-tier-a-n-none-s43-a01'
SETUP=REPO/'experiments'/ID/'setup'
CONTROL=ROOT/'setup'/ID/'a03'
BATCH=CONTROL/'tier-a-submit-n-none-s43-a01'
ATTEMPTS=CONTROL/'tier-a-a01'
VERIFY=CONTROL/'closeout-n-none-s43-a01/training-verification.json'
TRAIN=CONTROL/'n-none-s43-a03/worker/completion.json'
TRAIN_SHA='92a8bfd595a58e74591507204f5789a50b11ce065f0ef5baf56cd88821db2858'
RUN=ROOT/'runs'/ID/'n-none/0.6b/s43/cosine'
PAIRS=[(22667,'scores'),(22667,'captions'),(1000,'milestone'),(2500,'milestone'),(5000,'milestone'),(10000,'milestone')]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def stopped():
 assert not any(p.exists() for p in (ROOT/'setup/STOP',CONTROL.parent/'STOP',CONTROL/'STOP',BATCH/'STOP',ATTEMPTS/'STOP'))
def git(*args):return subprocess.check_output(['git','-C',str(REPO),*args],text=True,timeout=60).strip()
def evidence(review):
 stopped()
 assert sha(TRAIN)==TRAIN_SHA and sha(VERIFY)==review['training_verification_sha256']
 v=read(VERIFY);assert v['status']=='passed' and v['global_step']==22667 and v['world_size']==4 and v['completion_sha256']==TRAIN_SHA
 for cp,files in v['checkpoint_inventory'].items():
  for n,f in files.items():
   p=RUN/cp/n;s=p.stat();assert p.is_file() and not p.is_symlink() and s.st_size==f['bytes'] and s.st_mtime_ns==f['mtime_ns']
 return v

def validate(head, claimed=False):
 stopped()
 if not claimed:assert not BATCH.exists(),'controller already consumed'
 assert git('rev-parse','HEAD')==head and not git('status','--porcelain','--untracked-files=all')
 assert not git('diff','--name-only',CORE,head,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md')
 review=read(SETUP/'tier-a-review-n-none-s43-a01.json')
 assert review['approved_core']==CORE and review['train_completion_sha256']==TRAIN_SHA
 assert review['pairs']==[list(x) for x in PAIRS] and review['max_new_tokens']==2048 and review['limit'] is None
 for n,h in review['source_sha256'].items():assert sha(REPO/n)==h
 for n,h in review['manifest_sha256'].items():assert sha(SETUP/'manifests-tier-a-n-none-s43-a01'/n)==h
 assert sha(SETUP/'eval-inputs-a01.json')==review['eval_inputs_sha256']
 if 'training_verification_sha256' in review:evidence(review)
 for step,part in PAIRS:
  a=f'n-none-s43-{step}-{part}-a01';assert not (ATTEMPTS/a).exists()
  output=ROOT/'runs'/ID/'eval'/('n-none-s43' if step==22667 else f'n-none-s43-{step}')
  names=['capeval-captions.json','capeval-caption-stats.json'] if part=='captions' else ['coco1000.json','recap256.jsonl']
  assert not any((output/n).exists() for n in names)
 return review

def main(head):
 os.umask(0o077);review=validate(head)
 BATCH.mkdir();ATTEMPTS.mkdir(exist_ok=True)
 write(BATCH/'invoked.json',{'launch_commit':head,'approved_core':CORE,'controller_sha256':sha(__file__),'train_completion_sha256':TRAIN_SHA,'invoked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'no_auto_retry':True,'initial_status':'waiting_for_original_training_verification_and_collect','wait_seconds':7200})
 print(json.dumps({'status':'waiting_for_training_verification_and_collect'}),flush=True)
 end=time.time()+7200
 ready=VERIFY.parent/'collect.completed.json'
 try:
  while not ready.exists():
   stopped()
   if (VERIFY.parent/'completion.json').exists():assert read(VERIFY.parent/'completion.json')['status']=='passed','CPU verification/collect failed'
   if time.time()>end:raise TimeoutError('training verification/collect wait expired')
   time.sleep(10)
  review=validate(head,claimed=True)
  assert sha(Path('/tmp/small-vlm-closeout-pr50-n-none-s43-a01.py'))=='51e99a2de8221d0399e9309db653be8a6b6af558b15b77ca543d410ef96f86b7'
  v=read(VERIFY)
  assert v['status']=='passed' and v['job_id']=='8b6da01c960ecc6c' and v['approved_core']==CORE
  assert v['launch_commit']=='f312b0d3cb4d1d304d0446a31b7d0443719c0906' and v['finite_loss_grad'] is True and v['steps_once_in_order'] is True and v['loss_rows']==22667
  assert set(v['checkpoint_inventory'])=={f'checkpoint-{s}' for s in (1000,2500,5000,10000,22667)}
  assert v['optimizer_returned'] is False
  review['training_verification_sha256']=sha(VERIFY)
  evidence(review)
  write(BATCH/'readiness.json',{'status':'passed','training_verification_sha256':review['training_verification_sha256'],'collect_receipt_sha256':sha(ready),'launch_commit':head,'ready_epoch':time.time()})
 except BaseException as e:
  write(BATCH/'completion.json',{'status':'failed_before_submission','submitted_count':0,'error_class':type(e).__name__,'ended_epoch':time.time()})
  raise SystemExit('evaluation release guard failed: '+type(e).__name__) from None
 receipts=[]
 for step,part in PAIRS:
  evidence(review);assert git('rev-parse','HEAD')==head and not git('status','--porcelain','--untracked-files=all')
  a=f'n-none-s43-{step}-{part}-a01';dest=ATTEMPTS/a;dest.mkdir()
  manifest=SETUP/'manifests-tier-a-n-none-s43-a01'/(a+'.yaml');assert sha(manifest)==review['manifest_sha256'][manifest.name]
  command=['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)]
  write(dest/'submission-attempt.json',{'attempt':a,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(manifest),'training_verification_sha256':review['training_verification_sha256'],'command':command,'started_epoch':time.time()})
  try:
   stopped()
   r=subprocess.run(command,capture_output=True,text=True,timeout=180)
   with (dest/'submission.private.log').open('x') as f:f.write(r.stdout+r.stderr)
   # Parse in memory; never print raw native metadata or potentially credential-bearing output.
   ids=list(dict.fromkeys(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',r.stdout+r.stderr)))
   rec={'attempt':a,'step':step,'part':part,'job_id':ids[0] if len(ids)==1 else None,'launch_commit':head,'approved_core':CORE,
        'manifest_sha256':sha(manifest),'training_verification_sha256':review['training_verification_sha256'],'status':'submitted' if r.returncode==0 and len(ids)==1 else 'failed_or_ambiguous','exit_code':r.returncode,'submitted_epoch':time.time()}
   write(dest/'submission.json',rec)
  except Exception as e:
   write(dest/'submission-error.json',{'error_class':type(e).__name__,'outcome':'unknown; inspect receipts; never rerun controller'})
   raise SystemExit('submission outcome unknown; batch stopped') from None
  print(json.dumps(rec),flush=True);assert rec['status']=='submitted';receipts.append(rec)
 write(BATCH/'completion.json',{'status':'submitted','count':len(receipts),'submissions':receipts,'launch_commit':head,'ended_epoch':time.time()})

if __name__=='__main__':
 assert len(sys.argv) in (2,3) and re.fullmatch(r'[0-9a-f]{40}',sys.argv[1])
 if len(sys.argv)==3:
  assert sys.argv[2]=='--validate';validate(sys.argv[1]);print(json.dumps({'status':'passed','mode':'read_only_source_and_manifest_validation','training_ready':(VERIFY.parent/'collect.completed.json').exists()}))
 else:main(sys.argv[1])
