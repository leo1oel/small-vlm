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
 os.environ.update(REPO=str(repo),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_EXPERIMENT=cfg['experiment'],VLM_SCRATCH=str(root),VLM_RUNS_ROOT=str(root/'runs'),VLM_RUNTIME_ROOT=str(runtime),VLM_RUNTIME_ARCHIVE=str(root/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_VENV=str(runtime/'venvs/small-vlm'),VLM_SMOKE_DIR=str(work),VLM_WORKER_DIR=str(work),VLM_JOB_ID=job,SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK=str(cfg['cpus']),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(setup)+':'+str(repo/'src')+':'+str(repo/'devtools'),SMALL_VLM_PUBLIC_ERROR_DIR=str(work),VLM_CUDA_HOME=str(cuda),VLM_CUDA_COMPAT_DIR=str(cuda/'compat'),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),VLM_LOCAL_CACHE='/tmp',MSC_CACHE_DIR=str(local/'msc-cache'),VLM_OP=str(root/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(root/'private/runners-token'),VLM_WANDB_MODE='offline',WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',AUTO_REQUEUE='0',RESUME='0',RETURN_CHECKPOINTS='0')
 os.environ['PATH']=str(py.parent)+':'+str(runtime/'bin')+':'+str(cuda/'bin')+':'+os.environ['PATH']
 os.environ['LD_LIBRARY_PATH']=str(cuda/'compat')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
 # The upstream mkdir lock coordinates reuse only on this node. No old controller is invoked.
 sys.path.insert(0,str(repo/'devtools')); from worker_preflight import DirLock
 with DirLock('/tmp/small-vlm-seed-runtime-stage.lock.d',timeout=7200):
  run('runtime',['/usr/bin/python3',str(setup/'runtime_stage_a01.py')],1800,True)
 os.environ['PREFLIGHT_OUT']=str(work/'worker-preflight.json')
 run('worker-preflight',['bash',str(repo/'devtools/worker_preflight.slurm')],120,True)
 run('hardware',[str(py),str(setup/'hardware_a01.py'),str(cfg['gpus']),str(work/'hardware.json')],180,True)
 assert cfg['gpus']==1 and cfg['kind'] in ['scores','captions','milestone']
 assert cfg['arm']=='x-dist' and cfg['seed']==42
 assert cfg['recovery_of']['status']=='failed'
 assert sha(pathlib.Path(cfg['recovery_of']['completion']))==cfg['recovery_of']['completion_sha256']
 assert cfg['step']==22667 if cfg['kind']!='milestone' else cfg['step'] in [1000,2500,5000,10000]
 assert not any(k in os.environ for k in ['LIMIT'])
 from stage_cache import stage
 phase='inputs'
 def progress(value):
  with (work/'staging-progress.jsonl').open('a') as f:f.write(json.dumps({'at':at(),**value})+'\n')
 staged={}
 with DirLock('/tmp/small-vlm-seed-runtime-stage.lock.d',timeout=7200):
  for name,record in cfg['manifests'].items():
   stopped()
   staged[name]=stage(record['path'],record['sha256'],'/tmp/small-vlm-eval-cache-v1',progress)
 with DirLock('/tmp/small-vlm-seed-runtime-stage.lock.d',timeout=7200):
  from stage1_dependency import install
  write(work/'stage1-dependency.json',{'at':at(),**install(staged['checkpoint'],staged['stage1'])})
 benchmarks=local/'benchmarks';benchmarks.mkdir()
 for name in ['CAPEval','paper-heldout-20261002-coco-val1000','evalset-recap256']:
  (benchmarks/name).symlink_to(staged['basic']/name,target_is_directory=True)
 if 'likelihood' in staged:
  for name in ['pope-statements','sugarcrepe']:(benchmarks/name).symlink_to(staged['likelihood']/name,target_is_directory=True)
 cp=staged['checkpoint'];out=pathlib.Path(cfg['output']);assert not out.exists()
 cpstate=json.loads((cp/'trainer_state.json').read_text());cpmark=json.loads((cp/'checkpoint_complete.json').read_text())
 assert cpstate['global_step']==cfg['step'] and cpmark['global_step']==cfg['step'] and cpmark['world_size']==8
 os.environ.update(VLM_BENCHMARKS=str(benchmarks),VLM_COCO1000=str(benchmarks/'paper-heldout-20261002-coco-val1000'),RECAP256=str(benchmarks/'evalset-recap256'),VLM_HF_HOME=str(staged['hf']/'hf'),HF_HOME=str(staged['hf']/'hf'),HF_HUB_CACHE=str(staged['hf']/'hf/hub'),MAX_NEW_TOKENS='2048')
 if 'imagenet' in staged:os.environ['VLM_IMAGENET']=str(staged['imagenet'])
 write(work/'input-mapping.json',{'at':at(),'source_checkpoint':cfg['checkpoint'],'worker_checkpoint':str(cp),'step':cfg['step'],'manifests':cfg['manifests'],'local_caches':{k:str(v) for k,v in staged.items()},'checkpoint_model_sha256':sha(cp/'model.safetensors')})
 run('stage1-meta-preflight',[str(py),str(setup/'meta_preflight.py'),str(work/'stage1-meta-preflight.json')],180)
 run('eval-'+cfg['kind'],['bash',str(repo/'devtools/eval_tier_a.slurm'),str(cp),str(out),cfg['kind']],28800)
 phase='verify-results'
 if cfg['kind']=='captions':
  caps=json.loads((out/'capeval-captions.json').read_text());meta=json.loads((out/'capeval-captions.metadata.json').read_text())
  assert isinstance(caps,dict) and len(caps)==300 and all(isinstance(v,str) and v.strip() for v in caps.values())
  assert meta['num_images']==300 and meta['checkpoint']==str(cp.resolve()) and meta['decoding']['do_sample'] is False and meta['decoding']['max_new_tokens']==2048
  assert (out/'capeval-caption-stats.json').is_file()
 else:
  coco=json.loads((out/'coco1000.json').read_text());assert len(coco['rows'])==1000
  recap=[json.loads(line) for line in (out/'recap256.jsonl').read_text().splitlines() if line.strip()];assert len(recap)==256
  for name in ['geometry.json','centroid_probe.json']:assert (out/name).is_file()
  if cfg['kind']=='scores':
   for name in ['pope','sugarcrepe','imagenet100_zeroshot']:assert (out/'likelihood'/(name+'.json')).is_file()
 outputs=[]
 for p in sorted(out.rglob('*')):
  if p.is_file():
   assert not p.name.endswith('.private.log')
   outputs.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
 write(work/'outputs.json',{'at':at(),'status':'passed','kind':cfg['kind'],'checkpoint':cfg['checkpoint'],'step':cfg['step'],'outputs':outputs})
 freeze();phase='completed';exit_code=0
except BaseException as e:
 error_class=type(e).__name__
 write(work/'error-public.json',{'at':at(),'phase':phase,'error_class':error_class,'errno':getattr(e,'errno',None),'frames':[{'file':pathlib.Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]})
finally:
 terminate();write(work/'completion.json',{'at':at(),'status':'passed' if exit_code==0 else 'failed','phase':phase,'exit_code':exit_code,'child_exit_code':child_exit,'error_class':error_class,'head':cfg['head'],'elapsed_seconds':time.monotonic()-start})
raise SystemExit(exit_code)
