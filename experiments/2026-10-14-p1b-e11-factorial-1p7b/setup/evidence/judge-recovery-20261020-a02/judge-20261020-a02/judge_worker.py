"""Finite, one-shot native adapter. All scientific entrypoints come from exact approved HEAD."""
import os,sys,json,pathlib,subprocess,datetime,time,socket,hashlib,signal,math,traceback
os.umask(0o077)
sys.dont_write_bytecode=True
config_path=pathlib.Path(sys.argv[1]); cfg=json.loads(config_path.read_text()); setup=config_path.parent.parent
root=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed'); repo=pathlib.Path(cfg['repo']); control=pathlib.Path(cfg['control']); work=control/'worker'
def at():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 with p.open('x') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def freeze():
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==cfg['head']
 subprocess.run(['git','-C',str(repo),'diff','--exit-code','--quiet','HEAD'],check=True,timeout=30)
 assert not subprocess.check_output(['git','-C',str(repo),'ls-files','--others','--exclude-standard'],text=True).strip()
 assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for name,digest in cfg['sources'].items():assert sha(setup/name)==digest
active=None; phase='identity'; exit_code=2; child_exit=None; error_class=None
start=time.monotonic(); deadline=start+cfg['timeout_seconds']-90
work.mkdir()
def stopped():
 if any(p.exists() for p in [root/'setup/STOP',setup/'STOP',control/'STOP']):raise RuntimeError('STOP requested')
 if time.monotonic()>deadline:raise TimeoutError('worker deadline')
def terminate():
 global active
 if active and active.poll() is None:
  os.killpg(active.pid,signal.SIGTERM)
  try:active.wait(20)
  except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait(10)
def interrupted(sig,frame):terminate();raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
def run(label,cmd,timeout,public=False):
 global phase,active,child_exit
 stopped();phase=label;child_exit=None
 with (work/'phases.jsonl').open('a') as f:f.write(json.dumps({'at':at(),'phase':phase,'event':'start'})+'\n')
 log=work/(label+('.log' if public else '.private.log'))
 with log.open('x') as out:
  active=subprocess.Popen(cmd,cwd=repo,env=os.environ.copy(),stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  until=min(deadline,time.monotonic()+timeout)
  try:
   while active.poll() is None:
    stopped()
    if time.monotonic()>until:raise TimeoutError(label)
    time.sleep(2)
   child_exit=active.returncode
   if child_exit:raise RuntimeError(label+' nonzero')
  finally:terminate()
 active=None
 with (work/'phases.jsonl').open('a') as f:f.write(json.dumps({'at':at(),'phase':phase,'event':'completed','exit_code':child_exit})+'\n')
try:
 freeze()
 receipt=control/'submission.json'
 until=time.monotonic()+120
 while not receipt.exists() and time.monotonic()<until:time.sleep(1)
 sub=json.loads(receipt.read_text()); assert sub['config_sha256']==sha(config_path)
 job=sub['job_id']; host=socket.gethostname().split('.')[0]
 assert host not in ['n124-174-050','n124-173-212']
 write(work/'start.json',{'at':at(),'job_id':job,'host':host,'head':cfg['head'],'kind':cfg['kind'],'config_sha256':sha(config_path)})
 runtime=pathlib.Path('/tmp/small-vlm-seed-runtime');py=runtime/'venvs/small-vlm/bin/python';cuda=runtime/'cuda13/usr/local/cuda-13.0';local=pathlib.Path('/tmp/small-vlm-seed-jobs')/job
 local.mkdir(parents=True)
 for k in ('SLURM_JOB_NUM_NODES','SLURM_NNODES','SLURM_GPUS_ON_NODE','SLURM_GPUS_PER_NODE','WORLD_SIZE','RANK','LOCAL_RANK'):os.environ.pop(k,None)
 os.environ.update(REPO=str(repo),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_EXPERIMENT=cfg['experiment'],VLM_SCRATCH=str(root),VLM_RUNS_ROOT=str(root/'runs'),VLM_RUNTIME_ROOT=str(runtime),VLM_RUNTIME_ARCHIVE=str(root/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_VENV=str(runtime/'venvs/small-vlm'),VLM_SMOKE_DIR=str(work),VLM_WORKER_DIR=str(work),VLM_JOB_ID=job,SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK=str(cfg['cpus']),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(setup)+':'+str(repo/'src')+':'+str(repo/'devtools'),SMALL_VLM_PUBLIC_ERROR_DIR=str(work),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',VLM_CUDA_HOME=str(cuda),VLM_CUDA_COMPAT_DIR=str(cuda/'compat'),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),VLM_LOCAL_CACHE='/tmp',MSC_CACHE_DIR=str(local/'msc-cache'),VLM_OP=str(root/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(root/'private/runners-token'),VLM_WANDB_MODE='offline',WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',AUTO_REQUEUE='0',RESUME='0',RETURN_CHECKPOINTS='0')
 os.environ['PATH']=str(py.parent)+':'+str(runtime/'bin')+':'+str(cuda/'bin')+':'+os.environ['PATH']
 os.environ['LD_LIBRARY_PATH']=str(cuda/'compat')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
 # The upstream mkdir lock coordinates reuse only on this node. No old controller is invoked.
 sys.path.insert(0,str(repo/'devtools')); from worker_preflight import DirLock
 with DirLock('/tmp/small-vlm-seed-runtime-stage.lock.d',timeout=7200):
  run('runtime',['/usr/bin/python3',str(setup/'runtime_stage_a01.py')],1800,True)
 os.environ['PREFLIGHT_OUT']=str(work/'worker-preflight.json')
 run('worker-preflight',['bash',str(repo/'devtools/worker_preflight.slurm')],120,True)
 assert cfg['kind']=='judge' and cfg['gpus']==0
 os.environ.pop('LIMIT',None)
 parent=pathlib.Path(cfg['caption_worker'])
 assert sha(parent/'completion.json')==cfg['caption_completion_sha256']
 assert json.loads((parent/'completion.json').read_text())['status']=='passed'
 assert sha(parent/'outputs.json')==cfg['caption_outputs_sha256']
 caps=pathlib.Path(cfg['captions']);assert sha(caps)==cfg['captions_sha256']
 captions=json.loads(caps.read_text());assert len(captions)==300 and all(isinstance(v,str) and v.strip() for v in captions.values())
 output=pathlib.Path(cfg['output']);assert not output.exists()
 token=root/'private/runners-token';assert token.stat().st_mode&0o777==0o600
 from stage_cache import stage
 def progress(value):
  with (work/'staging-progress.jsonl').open('a') as f:f.write(json.dumps({'at':at(),**value})+'\n')
 with DirLock('/tmp/small-vlm-seed-runtime-stage.lock.d',timeout=7200):
  basic=stage(cfg['basic']['path'],cfg['basic']['sha256'],'/tmp/small-vlm-eval-cache-v1',progress,reserve_bytes=10<<30)
 with DirLock('/tmp/small-vlm-seed-runtime-stage.lock.d',timeout=7200):
  extra=stage(cfg['judge_dependencies']['path'],cfg['judge_dependencies']['sha256'],'/tmp/small-vlm-eval-cache-v1',progress,reserve_bytes=10<<30)
 from judge_dependencies import compose
 benchmark=compose(basic,extra,local/'benchmarks')
 run('judge-input-preflight',[str(py),str(setup/'judge_preflight.py'),str(benchmark/'CAPEval'),str(caps),str(work/'judge-preflight')],120,True)
 os.environ.update(VLM_BENCHMARKS=str(benchmark),CAPTIONS=str(caps),MODEL_NAME=cfg['experiment']+'-'+cfg['arm']+'-s42',OUTPUT_DIR=str(output),WORKERS='8',PASSES='3')
 write(work/'inputs.json',{'at':at(),'caption_count':300,'captions_sha256':sha(caps),'parent':cfg['caption_worker'],'gpu_count':0,'passes':3,'api_workers':8})
 run('judge-three-passes',['bash',str(repo/'devtools/eval_capeval_judge.slurm')],14400)
 phase='verify-judge';passes={}
 def finite(v):
  if isinstance(v,float):assert math.isfinite(v)
  elif isinstance(v,dict):
   for x in v.values():finite(x)
  elif isinstance(v,list):
   for x in v:finite(x)
 for i in (1,2,3):
  d=output/f'pass-{i}';m=json.loads((d/'judge_metadata.json').read_text());rows=[json.loads(l) for l in (d/'evaluate.jsonl').read_text().splitlines() if l.strip()]
  assert m['num_images']==300 and m['num_checklist_items']==14965 and m['workers']==8
  assert len(rows)==300 and {r['image_id'] for r in rows}==set(captions) and sum(r['total1'] for r in rows)==14965
  assert all(r['status']=='ok' and r['model_id']==os.environ['MODEL_NAME'] for r in rows)
  assert m['captions']==str(caps.resolve())
  for n in ['metrics.json','results_summary.json']:finite(json.loads((d/n).read_text()))
  passes[str(i)]={'images':300,'items':14965,'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl')}}
 assert sha(caps)==cfg['captions_sha256']
 write(work/'outputs.json',{'at':at(),'status':'passed','passes':passes,'output':str(output)})
 freeze();phase='completed';exit_code=0
except BaseException as e:
 error_class=type(e).__name__
 write(work/'error-public.json',{'at':at(),'phase':phase,'error_class':error_class,'errno':getattr(e,'errno',None),'frames':[{'file':pathlib.Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]})
finally:
 terminate();write(work/'completion.json',{'at':at(),'status':'passed' if exit_code==0 else 'failed','phase':phase,'exit_code':exit_code,'child_exit_code':child_exit,'error_class':error_class,'head':cfg['head'],'elapsed_seconds':time.monotonic()-start})
raise SystemExit(exit_code)
