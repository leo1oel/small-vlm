"""SMA-68 prescribed new-arm checkpoint evaluations; no training or scheduler.

Fresh native job only. Local bounded, verified caches; immutable scientific code.
Every child log is private except value-free staging progress. Never reads logs.
"""
import datetime,hashlib,json,os,resource,shutil,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
os.umask(0o077);sys.dont_write_bytecode=True;resource.setrlimit(resource.RLIMIT_CORE,(0,0))
C=Path(sys.argv[1]);CFG=json.loads(C.read_text());S=C.parent.parent;R=Path(CFG['root']);REPO=Path(CFG['repo']);CTRL=Path(CFG['control']);W=CTRL/'worker'
RT=Path('/tmp/small-vlm-seed-runtime');PY=RT/'venvs/small-vlm/bin/python';active=None;phase='identity';child_exit=None;exit_code=2;start=time.monotonic();deadline=start+CFG['timeout_seconds']-100
HEAD='15b043a2c4a936b1ca3f25e2a4040485caf46239';W.mkdir()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,d):
 with Path(p).open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def append(p,d):
 with Path(p).open('a') as f:f.write(json.dumps(d,allow_nan=False)+'\n');f.flush()
def stop():
 assert not any(p.exists() for p in [R/'setup/STOP',S/'STOP',CTRL/'STOP']),'operator STOP'
 if time.monotonic()>deadline:raise TimeoutError('overall deadline')
def terminate():
 if active and active.poll() is None:
  os.killpg(active.pid,signal.SIGTERM)
  try:active.wait(20)
  except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait(10)
def interrupted(sig,_):terminate();raise SystemExit(128+sig)
def run(label,cmd,limit,public=False):
 global active,phase,child_exit
 stop();phase=label;child_exit=None;append(W/'phases.jsonl',dict(at=now(),phase=label,event='start'))
 with (W/(label+('.log' if public else '.private.log'))).open('xb') as out:
  active=subprocess.Popen(cmd,cwd=REPO,env=os.environ,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  until=min(deadline,time.monotonic()+limit)
  try:
   while True:
    stop()
    try:child_exit=active.wait(timeout=min(10,max(.1,until-time.monotonic())));break
    except subprocess.TimeoutExpired:
     if time.monotonic()>=until:raise TimeoutError(label)
  finally:terminate()
 append(W/'phases.jsonl',dict(at=now(),phase=label,event='exit',exit_code=child_exit));assert child_exit==0,'child nonzero'
def freeze():
 from contract_eval import validate_identity
 validate_identity(CFG,S)
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
try:
 freeze()
 for _ in range(60):
  if (CTRL/'submission.json').exists():break
  time.sleep(2)
 receipt=json.loads((CTRL/'submission.json').read_text());assert receipt['config_sha256']==sha(C);job=receipt['job_id']
 write(W/'start.json',dict(at=now(),job_id=job,head=HEAD,arm=CFG['arm'],host=socket.gethostname(),kind=CFG['kind'],gpus=1))
 for key in ['LIMIT','PASSES','SELF_DISTILL_PATH','WORLD_SIZE','RANK','LOCAL_RANK','VLM_SEGMENT_STEPS','VLM_SEGMENT_END_STEP','VLM_STOP_AT']:os.environ.pop(key,None)
 cuda=RT/'cuda13/usr/local/cuda-13.0'
 os.environ.update(REPO=str(REPO),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_SCRATCH=str(R),VLM_RUNS_ROOT=str(R/'runs'),VLM_EXPERIMENT='2026-11-10-midswitch-arm',VLM_ARM=CFG['arm'],VLM_RUNTIME_ROOT=str(RT),VLM_RUNTIME_ARCHIVE=str(R/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_VENV=str(PY.parent.parent),VLM_SMOKE_DIR=str(W),VLM_WORKER_DIR=str(W),VLM_JOB_ID=job,SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='8',SLURM_MEM_PER_NODE='128000',VLM_CUDA_HOME=str(cuda),VLM_CUDA_COMPAT_DIR=str(cuda/'compat'),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),VLM_LOCAL_CACHE='/tmp',PYTHONPATH=str(REPO/'src')+':'+str(REPO/'devtools'),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TQDM_DISABLE='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',VLM_WANDB_MODE='offline',VLM_EVAL_WORKERS='8',SELF_DISTILL_PATH=CFG['self_distill_path'])
 os.environ['PATH']=str(PY.parent)+':'+str(RT/'bin')+':'+str(cuda/'bin')+':'+os.environ['PATH'];os.environ['LD_LIBRARY_PATH']=str(cuda/'compat')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
 sys.path.insert(0,str(REPO/'devtools'));from worker_preflight import DirLock
 roots={}
 with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
  run('runtime',['/usr/bin/python3',str(S/'runtime_stage.py')],1800,True)
  names=['models-eval-inputs.json','scores-inputs.json']+(['centroid-train-inputs.json'] if CFG['self_distill_path']=='single' else [])
  for n in names:
   root=Path('/tmp/small-vlm-inputs')/sha(S/n);roots[n]=root
   run(n.removesuffix('.json'),['/usr/bin/python3',str(S/'cache_stage.py'),str(S/n),str(root),str(W/(n.removesuffix('.json')+'-cache.json'))],1800,True)
  from checkpoint_stage import stage
  cp_manifest=S/CFG['checkpoint_manifest'];cp=Path('/tmp/small-vlm-checkpoints')/sha(cp_manifest)
  phase='checkpoint-cache';append(W/'phases.jsonl',dict(at=now(),phase=phase,event='start'))
  cp_receipt=stage(cp_manifest,cp,lambda x:append(W/'checkpoint-progress.jsonl',dict(at=now(),**x)));write(W/'checkpoint-local.json',cp_receipt)
  append(W/'phases.jsonl',dict(at=now(),phase=phase,event='exit',exit_code=0))
  from processor_contract import validate as validate_processor
  write(W/'processor-validation.json',validate_processor(json.loads(cp_manifest.read_text()),cp))
 local=roots['models-eval-inputs.json'];scores=roots['scores-inputs.json'];joblocal=Path('/tmp/small-vlm-jobs')/('job-'+job);bench=joblocal/'benchmarks';bench.mkdir(parents=True,exist_ok=False)
 for parent in [local/'benchmarks',scores/'benchmarks']:
  for child in parent.iterdir():
   dest=bench/child.name
   if dest.exists():assert dest.resolve()==child.resolve()
   else:dest.symlink_to(child,target_is_directory=child.is_dir())
 imagenet=scores/'datasets/imagenet'
 if CFG['self_distill_path']=='single':
  imagenet=joblocal/'imagenet';cls=imagenet/'ILSVRC/Data/CLS-LOC';cls.mkdir(parents=True)
  for p in (scores/'datasets/imagenet').iterdir():
   if p.name!='ILSVRC':(imagenet/p.name).symlink_to(p,target_is_directory=p.is_dir())
  (cls/'val').symlink_to(scores/'datasets/imagenet/ILSVRC/Data/CLS-LOC/val',target_is_directory=True)
  (cls/'train').symlink_to(roots['centroid-train-inputs.json']/'datasets/imagenet/ILSVRC/Data/CLS-LOC/train',target_is_directory=True)
 os.environ.update(VLM_HF_HOME=str(local/'hf'),VLM_CHECKPOINTS=str(local/'checkpoints'),VLM_BENCHMARKS=str(bench),VLM_COCO1000=str(local/'benchmarks/paper-heldout-20261002-coco-val1000'),RECAP256=str(local/'benchmarks/evalset-recap256'),VLM_IMAGENET=str(imagenet),PREFLIGHT_OUT=str(W/'worker-preflight.json'))
 run('worker-preflight',['bash',str(REPO/'devtools/worker_preflight.slurm')],180,True);run('hardware',[str(PY),str(S/'hardware.py'),'1',str(W/'hardware.json')],180,True)
 E=Path(CFG['eval_dir']);assert E.is_dir()
 from resume_contract import validate_resume
 validate_resume(CFG,S)
 os.environ.update(BASH_ENV=str(S/'observe_python.sh'),VLM_OBSERVER_REAL_PYTHON=str(PY),VLM_OBSERVER_SCRIPT=str(S/'public_python_observer.py'),VLM_PUBLIC_EXCEPTION_FILE=str(W/'scoring-exceptions.jsonl'))
 if CFG['profile']=='single-diagnostic':
  os.environ.update(CHECKPOINT=str(cp),EVAL_DIR=os.environ['VLM_COCO1000'],OUTPUT=str(E/'coco1000.json'))
  os.environ.pop('ALLOW_UNVERIFIED_OVERLAP',None)
  run('single-coco1000',['bash',str(REPO/'devtools/paper_heldout_eval.slurm')],7200)
 else:
  for part in CFG['parts']:
   launcher=S/'resume_scores.slurm' if part=='scores' else REPO/'devtools/eval_tier_a.slurm'
   run('tier-a-'+part,['bash',str(launcher),str(cp),str(E),part],14400)
  validate_resume(CFG,S)
 run('summary',[str(PY),str(REPO/'devtools/eval_stats.py'),'summarize',str(E)],1800)
 run('validate',[str(PY),str(S/'validate_eval.py'),str(C),str(cp),str(W/'evaluation-validation.json')],1800,True)
 freeze();phase='completed';exit_code=0
except BaseException as e:
 write(W/'error-public.json',dict(at=now(),phase=phase,error_class=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]))
finally:
 terminate();write(W/'completion.json',dict(at=now(),status='passed' if exit_code==0 else 'failed',phase=phase,exit_code=exit_code,child_exit_code=child_exit,head=HEAD,arm=CFG['arm'],kind=CFG['kind'],elapsed_seconds=time.monotonic()-start,scientific_acceptance=False))
raise SystemExit(exit_code)
