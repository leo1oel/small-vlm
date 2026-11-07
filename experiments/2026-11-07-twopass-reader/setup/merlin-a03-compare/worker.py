"""CPU-only, finite SMA-65 compare.sh on verified completed evaluation files."""
import datetime,hashlib,json,os,resource,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
from contract import HEAD,ID,sha,validate
from ranged_copy import stamp
os.umask(0o077);sys.dont_write_bytecode=True;resource.setrlimit(resource.RLIMIT_CORE,(0,0))
C=Path(sys.argv[1]);c=json.loads(C.read_text());S=C.parent.parent;repo=Path(c['repo']);R=Path(c['root']);ctrl=Path(c['control']);W=ctrl/'worker';W.mkdir()
RT=Path('/tmp/small-vlm-seed-runtime');PY=RT/'venvs/small-vlm/bin/python';active=None;phase='identity';child_exit=None;exit_code=2;started=time.monotonic()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,d):
 with Path(p).open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def append(d):
 with (W/'phases.jsonl').open('a') as f:f.write(json.dumps(dict(at=now(),**d))+'\n');f.flush()
def terminate():
 if active and active.poll() is None:
  os.killpg(active.pid,signal.SIGTERM)
  try:active.wait(20)
  except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait(10)
def interrupted(sig,_):terminate();raise SystemExit(128+sig)
def run(label,cmd,timeout,public=False):
 global active,phase,child_exit
 assert not any(p.exists() for p in [R/'setup/STOP',S/'STOP',ctrl/'STOP'])
 phase=label;child_exit=None;append(dict(phase=phase,event='start'))
 with (W/(label+('.log' if public else '.private.log'))).open('xb') as f:
  active=subprocess.Popen(cmd,cwd=repo,env=os.environ,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  try:child_exit=active.wait(timeout=timeout)
  finally:terminate()
 append(dict(phase=phase,event='exit',exit_code=child_exit));assert child_exit==0
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
try:
 manifest=validate(c,S)
 for _ in range(60):
  if (ctrl/'submission.json').exists():break
  time.sleep(2)
 sub=json.loads((ctrl/'submission.json').read_text());assert sub['config_sha256']==sha(C);job=sub['job_id']
 write(W/'start.json',dict(at=now(),job_id=job,head=HEAD,kind=c['kind'],host=socket.gethostname(),gpus=0))
 os.environ.update(REPO=str(repo),VLM_RUNTIME_ROOT=str(RT),VLM_RUNTIME_ARCHIVE=str(R/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_SMOKE_DIR=str(W),VLM_WORKER_DIR=str(W),PYTHONPATH=str(repo/'src')+':'+str(repo/'devtools'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',TQDM_DISABLE='1',OMP_NUM_THREADS='8')
 os.environ['PATH']=str(PY.parent)+':'+str(RT/'bin')+':'+os.environ['PATH'];sys.path.insert(0,str(repo/'devtools'));from worker_preflight import DirLock
 with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):run('runtime',['/usr/bin/python3',str(S/'runtime_stage.py')],1800,True)
 local=Path('/tmp/small-vlm-jobs')/('compare-'+job);local.mkdir(parents=True,exist_ok=False)
 fs=json.loads(subprocess.check_output(['findmnt','--json','--target',str(local),'--output','TARGET,SOURCE,FSTYPE'],text=True))['filesystems'][0]
 assert fs['fstype'].lower() not in ['tmpfs','ramfs','nfs','nfs4','cifs','fuse','fuse.blobfuse','virtio_pfs_010309'] and ':' not in fs['source']
 import shutil
 assert shutil.disk_usage(local).free>sum(f['bytes'] for f in manifest['files'])+(8<<30)
 phase='evaluation-files';append(dict(phase=phase,event='start'));receipts=[]
 for item in manifest['files']:
  src=Path(item['source']);assert stamp(src)==item['source_stat'];dest=local/item['name'];dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_name(dest.name+'.partial');h=hashlib.sha256();count=0
  with src.open('rb') as inp,tmp.open('xb') as out:
   for b in iter(lambda:inp.read(8<<20),b''):out.write(b);h.update(b);count+=len(b)
   out.flush();os.fsync(out.fileno())
  assert count==item['bytes'] and h.hexdigest()==item['sha256']==sha(tmp) and stamp(src)==item['source_stat']
  tmp.rename(dest);receipts.append(dict(name=item['name'],bytes=count,sha256=h.hexdigest()))
 write(W/'inputs-verified.json',dict(status='passed',files=receipts,filesystem=fs));append(dict(phase=phase,event='exit',exit_code=0))
 run('paired-input-validation',[str(PY),str(S/'validate_compare.py'),'inputs',str(local),str(repo)],1800,True)
 assert not Path(c['output']).exists()
 run('compare',['bash',str(repo/'experiments'/ID/'compare.sh'),str(local),c['output']],21600)
 run('output-validation',[str(PY),str(S/'validate_compare.py'),'outputs',c['output'],str(repo)],1800,True)
 current=json.loads((local/'n-selfdistill-own-s42-twopass/tier_a.json').read_text());old=json.loads((S/'accepted-s-own-tier-a.json').read_text())
 delta={k:current['capeval'][k]['mean_over_passes']-old['capeval'][k]['mean_over_passes'] for k in ['C','P']}
 write(W/'s-own-judge-anchor.json',dict(status='passed' if all(abs(v)<=2 for v in delta.values()) else 'miss',tolerance_pp=2.0,differences_pp=delta,miss_policy='Report; within-merlin contrasts stand'))
 validate(c,S);outputs=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(Path(c['output']).iterdir()) if p.is_file()]
 assert len(outputs)==9
 write(W/'compare-validation.json',dict(status='passed',head=HEAD,comparisons=7,files=outputs,scientific_acceptance=False));phase='completed';exit_code=0
except BaseException as e:
 write(W/'error-public.json',dict(at=now(),phase=phase,error_class=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]))
finally:
 terminate();write(W/'completion.json',dict(at=now(),status='passed' if exit_code==0 else 'failed',phase=phase,exit_code=exit_code,child_exit_code=child_exit,head=HEAD,kind=c['kind'],elapsed_seconds=time.monotonic()-started))
raise SystemExit(exit_code)
