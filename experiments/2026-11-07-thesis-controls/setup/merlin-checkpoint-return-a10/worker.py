"""One zero-GPU job returns the five approved checkpoints without optimizer state."""
import datetime,json,os,resource,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
from contract import HEAD,ID,sha,validate
os.umask(0o077);sys.dont_write_bytecode=True;resource.setrlimit(resource.RLIMIT_CORE,(0,0))
C=Path(sys.argv[1]);c=json.loads(C.read_text());S=C.parent.parent;R=Path(c['root']);repo=Path(c['repo']);ctrl=Path(c['control']);W=ctrl/'worker';W.mkdir();RT=Path('/tmp/small-vlm-seed-runtime');PY=RT/'venvs/small-vlm/bin/python';active=None;phase='identity';child_exit=None;exit_code=2;started=time.monotonic()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,d):
 with Path(p).open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def append(p,d):
 with Path(p).open('a') as f:f.write(json.dumps(d)+'\n');f.flush()
def terminate():
 if active and active.poll() is None:
  os.killpg(active.pid,signal.SIGTERM)
  try:active.wait(20)
  except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait(10)
def interrupted(sig,_):terminate();raise SystemExit(128+sig)
def run(label,cmd,timeout,public=False):
 global active,phase,child_exit
 phase=label;child_exit=None;append(W/'phases.jsonl',dict(at=now(),phase=phase,event='start'))
 with (W/(label+('.log' if public else '.private.log'))).open('xb') as f:
  active=subprocess.Popen(cmd,cwd=repo,env=os.environ,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  try:child_exit=active.wait(timeout=timeout)
  finally:terminate()
 append(W/'phases.jsonl',dict(at=now(),phase=phase,event='exit',exit_code=child_exit));assert child_exit==0
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
try:
 validate(c,S)
 for _ in range(60):
  if (ctrl/'submission.json').exists():break
  time.sleep(2)
 sub=json.loads((ctrl/'submission.json').read_text());assert sub['config_sha256']==sha(C);job=sub['job_id'];write(W/'start.json',dict(at=now(),job_id=job,head=HEAD,arm=c['arm'],kind=c['kind'],host=socket.gethostname(),gpus=0))
 os.environ.update(REPO=str(repo),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_SCRATCH=str(R),VLM_RUNS_ROOT=str(R/'runs'),VLM_VENV=str(PY.parent.parent),VLM_RUNTIME_ROOT=str(RT),VLM_RUNTIME_ARCHIVE=str(R/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_OP=str(R/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(R/'private/runners-token'),VLM_SMOKE_DIR=str(W),VLM_WORKER_DIR=str(W),PYTHONPATH=str(repo/'src')+':'+str(repo/'devtools'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',TQDM_DISABLE='1')
 os.environ['PATH']=str(PY.parent)+':'+str(RT/'bin')+':'+os.environ['PATH'];sys.path.insert(0,str(repo/'devtools'));from worker_preflight import DirLock
 staged={}
 with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
  run('runtime',['/usr/bin/python3',str(S/'runtime_stage.py')],1800,True)
  from checkpoint_stage import stage
  for entry in c['checkpoints']:
   manifest=S/entry['manifest'];local=Path('/tmp/small-vlm-checkpoints')/sha(manifest);phase='checkpoint-'+str(entry['step']);append(W/'phases.jsonl',dict(at=now(),phase=phase,event='start'))
   staged[str(entry['step'])]=stage(manifest,local,lambda d:append(W/'checkpoint-progress.jsonl',dict(at=now(),step=entry['step'],**d)));append(W/'phases.jsonl',dict(at=now(),phase=phase,event='exit',exit_code=0))
 write(W/'staged-checkpoints.json',staged);upload_cfg=dict(c,job_id=job);write(W/'upload-config.json',upload_cfg)
 # The isolated, credential-free config adds only the reconciled native job id.
 os.environ.update(RETURN_DRIVER=str(S/'upload_from_cache.py'),RETURN_CONFIG=str(W/'upload-config.json'))
 run('azure-return',['bash','-c','set -euo pipefail; source "$REPO/devtools/cluster_env.sh"; vlm_load_secrets AZURE_SAS_TOKEN; exec "$VLM_VENV/bin/python" "$RETURN_DRIVER" "$RETURN_CONFIG"'],32400)
 validate(c,S);assert json.loads((W/'return-validation.json').read_text())['status']=='passed';phase='completed';exit_code=0
except BaseException as e:
 write(W/'error-public.json',dict(at=now(),phase=phase,error_class=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]))
finally:
 terminate();write(W/'completion.json',dict(at=now(),status='passed' if exit_code==0 else 'failed',exit_code=exit_code,phase=phase,child_exit_code=child_exit,head=HEAD,arm=c['arm'],kind=c['kind'],elapsed_seconds=time.monotonic()-started))
raise SystemExit(exit_code)
