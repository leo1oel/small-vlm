"""One native allocation, one approved evaluation part or CPU return/judge."""
import datetime,json,os,resource,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
from closeout_ops import sha,read,create,append,caption_dependency
from fixed_ops import validate,evaluation_gate
resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.umask(0o077);sys.dont_write_bytecode=True
CONFIG=Path(sys.argv[1]);C=read(CONFIG);SETUP=CONFIG.parent.parent;REPO=Path(C['repo']);ROOT=Path(C['root']);CONTROL=Path(C['control']);WORK=CONTROL/'worker'
RUNTIME=Path('/tmp/small-vlm-seed-runtime');PYTHON=RUNTIME/'venvs/small-vlm/bin/python'
active=None;phase='identity';child_exit=None;started=time.monotonic();deadline=started+C['timeout_seconds']-120
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def stop():
 if time.monotonic()>deadline:raise TimeoutError('worker deadline')
 if any(p.exists() for p in [ROOT/'setup/STOP',SETUP/'STOP',CONTROL/'STOP']):raise RuntimeError('operator STOP')
def terminate():
 if active and active.poll() is None:
  os.killpg(active.pid,signal.SIGTERM)
  try:active.wait(20)
  except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait(10)
def interrupted(sig,_):terminate();raise SystemExit(128+sig)
def run(label,cmd,seconds,extra=None,public=False):
 global active,phase,child_exit
 stop();phase=label;child_exit=None;append(WORK/'phases.jsonl',dict(at=now(),phase=phase,event='start'))
 with (WORK/(label+('.log' if public else '.private.log'))).open('xb') as f:
  active=subprocess.Popen(cmd,cwd=REPO,env=dict(os.environ,**(extra or {})),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  until=min(deadline,time.monotonic()+seconds)
  try:
   while active.poll() is None:
    stop()
    if time.monotonic()>until:raise TimeoutError(label)
    time.sleep(1)
   child_exit=active.returncode
  finally:terminate()
 append(WORK/'phases.jsonl',dict(at=now(),phase=phase,event='exit',exit_code=child_exit))
 if child_exit!=0:raise RuntimeError('child exited nonzero')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
WORK.mkdir();exit_code=2;error_class=None;frames=[]
try:
 validate(C,SETUP)
 for _ in range(60):
  if (CONTROL/'submission.json').exists():break
  time.sleep(2)
 sub=read(CONTROL/'submission.json');assert sub['config_sha256']==sha(CONFIG);job=sub['job_id']
 create(WORK/'start.json',dict(at=now(),job_id=job,host=socket.gethostname(),head=C['head'],kind=C['kind'],arm=C['arm'],step=C['step'],config_sha256=sha(CONFIG)))
 for k in ['LIMIT','SELF_DISTILL_PATH','STATIC_CURVE','WORLD_SIZE','RANK','LOCAL_RANK','SLURM_GPUS_ON_NODE','SLURM_GPUS_PER_NODE','SLURM_JOB_NUM_NODES','SLURM_NNODES','CUDA_MPS_PIPE_DIRECTORY','CUDA_MPS_LOG_DIRECTORY']:
  os.environ.pop(k,None)
 cuda=RUNTIME/'cuda13/usr/local/cuda-13.0'
 os.environ.update(REPO=str(REPO),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_EXPERIMENT=C['experiment'],VLM_SCRATCH=str(ROOT),VLM_RUNS_ROOT=str(ROOT/'runs'),VLM_RUNTIME_ROOT=str(RUNTIME),VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_VENV=str(PYTHON.parent.parent),VLM_WORKER_DIR=str(WORK),VLM_SMOKE_DIR=str(WORK),VLM_JOB_ID=job,SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='8',SLURM_MEM_PER_NODE=str(C['memory_mib']),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(REPO/'src')+':'+str(REPO/'devtools'),VLM_CUDA_HOME=str(cuda),VLM_CUDA_COMPAT_DIR=str(cuda/'compat'),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),VLM_LOCAL_CACHE='/tmp',MSC_CACHE_DIR='/tmp/small-vlm-jobs/job-'+job+'/msc-cache',VLM_OP=str(ROOT/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(ROOT/'private/runners-token'),VLM_WANDB_MODE='offline',WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',AUTO_REQUEUE='0',RETURN_CHECKPOINTS='0',TQDM_DISABLE='1',VLM_EVAL_WORKERS='8',OMP_NUM_THREADS='8')
 os.environ['PATH']=str(PYTHON.parent)+':'+str(RUNTIME/'bin')+':'+str(cuda/'bin')+':'+os.environ['PATH']
 os.environ['LD_LIBRARY_PATH']=str(cuda/'compat')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
 sys.path.insert(0,str(REPO/'devtools'));from worker_preflight import DirLock
 with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
  run('runtime',['/usr/bin/python3',str(SETUP/'runtime_stage.py')],1800,public=True)
  if C['kind']!='return':
   local=Path('/tmp/small-vlm-inputs')/sha(SETUP/'models-eval-inputs.json')
   run('models-eval-cache',['/usr/bin/python3',str(SETUP/'cache_stage.py'),str(SETUP/'models-eval-inputs.json'),str(local),str(WORK/'models-cache.json')],1800,public=True)
 os.environ['PREFLIGHT_OUT']=str(WORK/'worker-preflight.json')
 run('worker-preflight',['bash',str(REPO/'devtools/worker_preflight.slurm')],180,public=True)
 if C['gpus']:run('hardware',[str(PYTHON),str(SETUP/'hardware.py'),'1',str(WORK/'hardware.json')],180,public=True)
 if C['kind']!='return':
  shared=Path(C['shared_root']);from shared_cache import verify as verify_shared
  receipt=verify_shared(SETUP/'all-inputs.json',shared,C['shared_receipt_sha256'],C['shared_mount']);create(WORK/'shared-input-verification.json',receipt)
  os.environ.update(VLM_HF_HOME=str(local/'hf'),HF_HOME=str(local/'hf'),VLM_CHECKPOINTS=str(local/'checkpoints'),VLM_BENCHMARKS=str(local/'benchmarks'),VLM_COCO1000=str(local/'benchmarks/paper-heldout-20261002-coco-val1000'),VLM_DATASETS=str(shared/'datasets'),VLM_RECAP_WDS=str(shared/'datasets/encoder-recap-clean-v1'),VLM_IMAGENET=str(shared/'datasets/imagenet'))
 if C['kind']=='return':
  run('checkpoint-return',[str(PYTHON),str(SETUP/'return_child.py'),str(CONFIG)],C['science_timeout_seconds'])
  assert read(WORK/'return-gate.json')['status']=='passed'
 elif C['kind']=='judge':
  binding=caption_dependency(C);assert binding==sub['caption_bindings'];create(WORK/'caption-bindings.json',binding)
  run('judge',['bash',str(REPO/'devtools/eval_capeval_judge.slurm')],C['science_timeout_seconds'],dict(CAPTIONS=C['captions'],MODEL_NAME=C['experiment']+'-'+C['arm']+'-s42',OUTPUT_DIR=C['output'],PASSES='3',WORKERS='8'))
  from judge_check import verify_pass
  checks=[verify_pass(Path(C['output'])/('pass-'+str(i)),C['experiment']+'-'+C['arm']+'-s42',C['captions']) for i in [1,2,3]]
  create(WORK/'judge-gate.json',dict(at=now(),status='passed',head=C['head'],arm=C['arm'],passes=checks))
 else:
  from checkpoint_stage import stage
  manifest=SETUP/C['checkpoint_manifests'][0];cp=Path('/tmp/small-vlm-checkpoints')/sha(manifest);phase='checkpoint-stage'
  with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
   receipt=stage(manifest,cp,lambda d:append(WORK/'checkpoint-progress.jsonl',dict(at=now(),**d)))
  create(WORK/'checkpoint-cache.json',receipt)
  marker=read(cp/'checkpoint_complete.json');assert marker['global_step']==C['step'] and marker['world_size']==4
  out=Path(C['output']);assert not out.exists();out.mkdir(parents=True)
  if C['kind'] in ['geometry','likelihood','nongeo-scores','nongeo-milestone']:
   extra=dict(VLM_LIKELIHOOD_BENCHMARKS=C['likelihood_benchmarks'],VLM_PUBLIC_ERROR_WRAPPER=str(SETUP/'public_eval_error.py'))
   if C['kind']=='geometry' and C['step']!=22667:extra['LIMIT']='256'
   run(C['kind'],['bash',str(SETUP/'fixed_eval.slurm'),str(cp),str(out),C['kind']],C['science_timeout_seconds'],extra)
  elif C['kind']=='captions':
   run('captions',['bash',str(REPO/'devtools/eval_tier_a.slurm'),str(cp),str(out),'captions'],C['science_timeout_seconds'],dict(MAX_NEW_TOKENS='2048'))
  elif C['kind']=='two-pass':
   run('two-pass',['bash',str(REPO/'devtools/paper_heldout_eval.slurm')],C['science_timeout_seconds'],dict(CHECKPOINT=str(cp),EVAL_DIR=os.environ['VLM_COCO1000'],OUTPUT=str(out/'coco1000.json'),SELF_DISTILL_PATH='two_pass',ALLOW_UNVERIFIED_OVERLAP='1'))
  elif C['kind']=='probe':
   extra=dict(CHECKPOINT=str(cp),EVAL_DIR=os.environ['VLM_COCO1000'],OUTPUT=str(out/'probe.json'),STATIC_CURVE='1' if C['arm']=='x-dist' else '0')
   if C['arm']!='x-dist':extra['LIMIT']='200'
   run('probe',['bash',str(REPO/'devtools/image_router_probe.slurm')],C['science_timeout_seconds'],extra)
   if C['arm']=='x-dist':run('probe-anchor',[str(PYTHON),str(SETUP/'probe_anchor.py'),str(out/'probe.json'),str(REPO/'experiments/2026-10-24-route-selfdistill/results/x-dist-s42/coco1000.json.gz'),str(WORK/'probe-anchor.json')],120,public=True)
  create(WORK/'evaluation-gate.json',dict(at=now(),**evaluation_gate(C,cp)))
 validate(C,SETUP);phase='completed';exit_code=0
except BaseException as e:
 error_class=type(e).__name__;frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]
finally:
 terminate();create(WORK/'completion.json',dict(at=now(),status='passed' if exit_code==0 else 'failed',exit_code=exit_code,head=C['head'],arm=C['arm'],kind=C['kind'],step=C['step'],phase=phase,child_exit_code=child_exit,error_class=error_class,frames=frames,elapsed_seconds=time.monotonic()-started))
sys.exit(exit_code)
