"""Create-only native CPU judge submission for n2a-s42; operator request on 2026-10-17."""
from pathlib import Path
import hashlib,json,os,re,subprocess,sys,time
ID='2026-10-14-p1a-n2-cross-wiring';CORE='579e71c75ebfce3601e2cf2353458844e201b165'
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=B/'small-vlm-seed';REPO=B/'small-vlm-launch-pr51-formal-judge-20261018-a01';SETUP=REPO/'experiments'/ID/'setup'
C=ROOT/'setup'/ID/'a01';BATCH=C/'formal-judge-submit-n2a-s42-20261018-a01';ATTEMPT='n2a-s42-formal-judge-20261018-a01';DEST=C/'formal-judge-20261018-a01'/ATTEMPT
MANIFEST=SETUP/'manifests-formal-judge-a01'/(ATTEMPT+'.yaml')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def validate(head):
 assert not any(p.exists() for p in (ROOT/'setup/STOP',C.parent/'STOP',C/'STOP',C/'formal-judge-20261018-a01/STOP',BATCH,DEST,Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-p1a-n2-cross-wiring/eval/n2a-s42/judge')))
 g=['git','-C',str(REPO)];assert subprocess.check_output(g+['rev-parse','HEAD'],text=True,timeout=60).strip()==head
 assert not subprocess.check_output(g+['status','--porcelain','--untracked-files=all'],text=True,timeout=60).strip()
 subprocess.run(g+['diff','--quiet','--exit-code',CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md',':!devtools/eval_capeval_judge.py',':!tests/test_capeval_judge_retry.py'],check=True,timeout=60)
 v=read(SETUP/'formal-judge-n2a-s42-review-a01.json');assert v['approved_core']==CORE
 for n,h in v['judge_backport_sha256'].items():assert sha(REPO/n)==h
 for n,h in v['source_sha256'].items():assert sha(REPO/n)==h
 assert sha(MANIFEST)==v['manifest_sha256']
 p=read(SETUP/'formal-judge-n2a-s42-inputs-a01.json');w=Path(p['caption_worker']);assert sha(w/'completion.json')==p['completion_sha256'];t=read(w/'completion.json');assert t['status']=='passed' and t['phase']=='completed' and t['exit_code']==t['child_exit_code']==0
 assert sha(p['captions'])==p['captions_sha256'];a=read(p['captions']);assert isinstance(a,dict) and len(a)==300
 for n,m in p['files'].items():
  f=Path(p['benchmark_root'])/n;assert f.stat().st_size==m['bytes'] and sha(f)==m['sha256']
 assert (ROOT/'private/runners-token').stat().st_mode&0o777==0o600
 return v

def main(head):
 os.umask(0o077);v=validate(head);BATCH.mkdir(parents=True);write(BATCH/'invoked.json',{'launch_commit':head,'approved_core':CORE,'controller_sha256':sha(__file__),'invoked_epoch':time.time(),'no_auto_retry':True,'count':1,'shape':{'gpus':0,'cpus':2,'memory_mib':8192,'workers':1},'judge_passes':3,'api_workers':8,'limit':None});DEST.mkdir(parents=True)
 cmd=['/usr/local/bin/mlx','job','submitv2','--path',str(MANIFEST)];write(DEST/'submission-attempt.json',{'attempt':ATTEMPT,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(MANIFEST),'command':cmd,'started_epoch':time.time()})
 try:
  r=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
  with (DEST/'submission.private.log').open('x') as f:f.write(r.stdout+r.stderr)
  ids=list(dict.fromkeys(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',r.stdout+r.stderr)))
  rec={'attempt':ATTEMPT,'job_id':ids[0] if len(ids)==1 else None,'launch_commit':head,'approved_core':CORE,'manifest_sha256':sha(MANIFEST),'status':'submitted' if r.returncode==0 and len(ids)==1 else 'failed_or_ambiguous','exit_code':r.returncode,'submitted_epoch':time.time()};write(DEST/'submission.json',rec)
 except BaseException as e:
  write(DEST/'submission-error.json',{'error_class':type(e).__name__,'outcome':'unknown; inspect actual receipts; never retry controller'});raise SystemExit('submission outcome unknown') from None
 print(json.dumps(rec),flush=True);assert rec['status']=='submitted';write(BATCH/'completion.json',{'status':'submitted','count':1,'submissions':[rec],'ended_epoch':time.time()})
if __name__=='__main__':
 assert len(sys.argv) in (2,3) and re.fullmatch(r'[0-9a-f]{40}',sys.argv[1])
 if len(sys.argv)==3:
  assert sys.argv[2]=='--validate';validate(sys.argv[1]);print(json.dumps({'status':'passed','mode':'readonly'}))
 else:main(sys.argv[1])
