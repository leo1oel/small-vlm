"""SMA-66 prescribed five-directory period-free ImageNet evaluation; no training or scheduler.

Fresh native job only. Local bounded, verified caches; immutable scientific code.
Every child log is private except value-free staging progress. Never reads logs.
"""
import datetime,hashlib,json,os,resource,shutil,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
os.umask(0o077);sys.dont_write_bytecode=True;resource.setrlimit(resource.RLIMIT_CORE,(0,0))
C=Path(sys.argv[1]);CFG=json.loads(C.read_text());S=C.parent.parent;R=Path(CFG['root']);REPO=Path(CFG['repo']);CTRL=Path(CFG['control']);W=CTRL/'worker'
RT=Path('/tmp/small-vlm-seed-runtime');PY=RT/'venvs/small-vlm/bin/python';active=None;phase='identity';child_exit=None;exit_code=2;start=time.monotonic();deadline=start+21500
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538';W.mkdir()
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
 os.environ.update(REPO=str(REPO),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_SCRATCH=str(R),VLM_RUNS_ROOT=str(R/'runs'),VLM_EXPERIMENT='2026-11-07-thesis-controls',VLM_ARM=CFG['arm'],VLM_RUNTIME_ROOT=str(RT),VLM_RUNTIME_ARCHIVE=str(R/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_VENV=str(PY.parent.parent),VLM_SMOKE_DIR=str(W),VLM_WORKER_DIR=str(W),VLM_JOB_ID=job,SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='8',SLURM_MEM_PER_NODE='128000',VLM_CUDA_HOME=str(cuda),VLM_CUDA_COMPAT_DIR=str(cuda/'compat'),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),VLM_LOCAL_CACHE='/tmp',PYTHONPATH=str(REPO/'src')+':'+str(REPO/'devtools'),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TQDM_DISABLE='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',VLM_WANDB_MODE='offline',VLM_EVAL_WORKERS='8')
 os.environ['PATH']=str(PY.parent)+':'+str(RT/'bin')+':'+str(cuda/'bin')+':'+os.environ['PATH'];os.environ['LD_LIBRARY_PATH']=str(cuda/'compat')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
 sys.path.insert(0,str(REPO/'devtools'));from worker_preflight import DirLock
 roots={}
 with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
  run('runtime',['/usr/bin/python3',str(S/'runtime_stage.py')],1800,True)
  names=['models-eval-inputs.json','scores-inputs.json']
  for n in names:
   root=Path('/tmp/small-vlm-inputs')/sha(S/n);roots[n]=root
   run(n.removesuffix('.json'),['/usr/bin/python3',str(S/'cache_stage.py'),str(S/n),str(root),str(W/(n.removesuffix('.json')+'-cache.json'))],1800,True)
  from checkpoint_stage import stage
  checkpoints={}
  for entry in CFG['paths']:
   cp_manifest=S/entry['manifest'];cp=Path('/tmp/small-vlm-checkpoints')/sha(cp_manifest)
   phase='checkpoint-cache-'+entry['label'];append(W/'phases.jsonl',dict(at=now(),phase=phase,event='start'))
   ready=stage(cp_manifest,cp,lambda x:append(W/'checkpoint-progress.jsonl',dict(at=now(),label=entry['label'],**x)))
   write(W/('checkpoint-'+entry['label']+'.json'),ready);checkpoints[entry['label']]=str(cp)
   if entry['label']!='x-dist-s42':
    from processor_contract import validate as validate_processor
    write(W/('processor-'+entry['label']+'.json'),validate_processor(json.loads(cp_manifest.read_text()),cp))
   append(W/'phases.jsonl',dict(at=now(),phase=phase,event='exit',exit_code=0))
 local=roots['models-eval-inputs.json'];os.environ.update(HF_HOME=str(local/'hf'),HF_HUB_CACHE=str(local/'hf/hub'),HUGGINGFACE_HUB_CACHE=str(local/'hf/hub'),VLM_HF_HOME=str(local/'hf'),VLM_CHECKPOINTS=str(local/'checkpoints'),VLM_BENCHMARKS=str(local/'benchmarks'),VLM_COCO1000=str(local/'benchmarks/paper-heldout-20261002-coco-val1000'),VLM_IMAGENET=str(roots['scores-inputs.json']/'datasets/imagenet'),PREFLIGHT_OUT=str(W/'worker-preflight.json'))
 run('worker-preflight',['bash',str(REPO/'devtools/worker_preflight.slurm')],180,True);run('hardware',[str(PY),str(S/'hardware.py'),'1',str(W/'hardware.json')],180,True)
 E=Path(CFG['eval_dir']);E.mkdir(parents=True,exist_ok=False)
 os.environ.pop('TRANSFORMERS_CACHE',None)
 os.environ['VLM_PUBLIC_EXCEPTION_FILE']=str(W/'scoring-exceptions.jsonl')
 run('offline-config-preflight',[str(PY),'-u',str(S/'public_python_observer.py'),str(S/'offline_config_preflight.py'),str(C),str(S),str(W/'offline-config-preflight.json')],180)
 from preserve_eval import copy_other_metrics,validate_result
 reports={}
 for entry in CFG['paths']:
  label=entry['label'];copy_manifest=json.loads((S/entry['copy_manifest']).read_text());partial=E/(label+'-incomplete');final=E/label
  assert not final.exists() and not partial.exists(),'preserve existing evaluation copies'
  copied=copy_other_metrics(copy_manifest,partial)
  append(W/'phases.jsonl',dict(at=now(),phase='copy-'+label,event='exit',exit_code=0,files=copied))
  command=[str(PY),'-u',str(S/'public_python_observer.py'),str(REPO/'devtools/likelihood_suite.py'),'--checkpoint',checkpoints[label],'--output-dir',str(partial/'likelihood'),'--tasks','imagenet100_zeroshot','--self-distill-path',entry['path']]
  run('imagenet-'+label,command,3600)
  report=validate_result(copy_manifest,partial,checkpoints[label],entry['path']);os.rename(partial,final);reports[label]=dict(**report,output=str(final))
  write(W/('imagenet-'+label+'-validation.json'),dict(at=now(),head=HEAD,**reports[label]))
 write(W/'evaluation-validation.json',dict(at=now(),status='passed',head=HEAD,paths=reports,needs_anchor_report=any(r['anchor_status']!='passed' for r in reports.values()),scientific_acceptance=False))
 freeze();phase='completed';exit_code=0
except BaseException as e:
 write(W/'error-public.json',dict(at=now(),phase=phase,error_class=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]))
finally:
 terminate();write(W/'completion.json',dict(at=now(),status='passed' if exit_code==0 else 'failed',phase=phase,exit_code=exit_code,child_exit_code=child_exit,head=HEAD,arm=CFG['arm'],kind=CFG['kind'],elapsed_seconds=time.monotonic()-start,scientific_acceptance=False))
raise SystemExit(exit_code)
