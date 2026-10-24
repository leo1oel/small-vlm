"""Finite, one-shot native adapter. All scientific entrypoints come from exact approved HEAD."""
import os,sys,json,pathlib,subprocess,datetime,time,socket,hashlib,signal,math,traceback
os.umask(0o077)
sys.dont_write_bytecode=True
config_path=pathlib.Path(sys.argv[1]); cfg=json.loads(config_path.read_text()); setup=pathlib.Path(cfg['source_setup'])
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
 assert sha(__file__)==cfg['resident_worker_sha256']
active=None; phase='identity'; exit_code=2; child_exit=None; error_class=None
start=time.monotonic(); deadline=start+cfg['timeout_seconds']-90
work.mkdir()
def stopped():
 if any(p.exists() for p in [root/'setup/STOP',setup/'STOP',control/'STOP',pathlib.Path(cfg['batch_root'])/'STOP']):raise RuntimeError('STOP requested')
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
 assert sub['backend']=='small_vlm_resident' and sub['job_id'] is None
 assert sub['worker']==os.environ['SMALL_VLM_RESIDENT_WORKER']
 job=sub['logical_id']; host=socket.gethostname().split('.')[0]
 assert host not in ['n124-174-050','n124-173-212']
 write(work/'start.json',{'at':at(),'backend':'small_vlm_resident','job_id':None,'logical_id':job,'parent_job_id':sub['parent_job_id'],'worker':sub['worker'],'host':host,'head':cfg['head'],'kind':cfg['kind'],'config_sha256':sha(config_path),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'cpu_affinity':sorted(os.sched_getaffinity(0))})
 runtime=pathlib.Path('/tmp/small-vlm-seed-runtime');py=runtime/'venvs/small-vlm/bin/python';cuda=runtime/'cuda13/usr/local/cuda-13.0';local=pathlib.Path('/tmp/small-vlm-seed-jobs')/job
 local.mkdir(parents=True)
 for k in ('SLURM_JOB_NUM_NODES','SLURM_NNODES','SLURM_GPUS_ON_NODE','SLURM_GPUS_PER_NODE','WORLD_SIZE','RANK','LOCAL_RANK'):os.environ.pop(k,None)
 os.environ.update(REPO=str(repo),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_EXPERIMENT=cfg['experiment'],VLM_SCRATCH=str(root),VLM_RUNS_ROOT=str(root/'runs'),VLM_RUNTIME_ROOT=str(runtime),VLM_RUNTIME_ARCHIVE=str(root/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_VENV=str(runtime/'venvs/small-vlm'),VLM_SMOKE_DIR=str(work),VLM_WORKER_DIR=str(work),VLM_JOB_ID=job,SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK=str(cfg['cpus']),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(repo/'src')+':'+str(repo/'devtools'),VLM_CUDA_HOME=str(cuda),VLM_CUDA_COMPAT_DIR=str(cuda/'compat'),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),VLM_LOCAL_CACHE='/tmp',MSC_CACHE_DIR=str(local/'msc-cache'),VLM_OP=str(root/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(root/'private/runners-token'),VLM_WANDB_MODE='offline',WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',AUTO_REQUEUE='0',RESUME='0',RETURN_CHECKPOINTS='0')
 os.environ['PATH']=str(py.parent)+':'+str(runtime/'bin')+':'+str(cuda/'bin')+':'+os.environ['PATH']
 os.environ['LD_LIBRARY_PATH']=str(cuda/'compat')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
 # The upstream mkdir lock coordinates reuse only on this node. No old controller is invoked.
 sys.path.insert(0,str(repo/'devtools')); from worker_preflight import DirLock
 with DirLock('/tmp/small-vlm-seed-runtime-stage.lock.d',timeout=1800):
  run('runtime',['/usr/bin/python3',str(setup/'runtime_stage_a01.py')],1800,True)
 os.environ['PREFLIGHT_OUT']=str(work/'worker-preflight.json')
 run('worker-preflight',['bash',str(repo/'devtools/worker_preflight.slurm')],120,True)
 run('hardware',[str(py),str(setup/'hardware_a01.py'),str(cfg['gpus']),str(work/'hardware.json')],180,True)
 if cfg['kind'] in ['smoke','train']:
  assert cfg['pr']==73 and cfg['arm'] in ['n-none','n-dist','x-none','x-dist','x-sig'] and cfg['gpus']==8
  ready=json.loads((setup/'input-fetch/completion.json').read_text());assert ready['status']=='passed'
  os.environ.update(VLM_NAS_RECAP=str(root/'datasets/encoder-recap-clean-v1'),VLM_DATA_RECEIPT=str(root/'datasets/encoder-recap-clean-v1/download-completion.json'),VLM_RECAP_WDS='/tmp/small-vlm-seed-data/encoder-recap-clean-v1')
  with DirLock('/tmp/small-vlm-seed-dataset-stage.lock.d',timeout=7200):
   run('dataset-stage',['/usr/bin/python3',str(setup/'stage_local_dataset_a01.py'),'stage'],7200,True)
  args=[cfg['arm'],'--size','1.7b','--seed','42','--mode',cfg['kind'] if cfg['kind']=='smoke' else 'full','--root',cfg['campaign_root']]
  out=pathlib.Path(cfg['campaign_root'])/cfg['arm']/'1.7b/s42'/('cosine-smoke' if cfg['kind']=='smoke' else 'cosine')
  assert not out.exists(), 'fresh run directory required'
  run('train',['bash',str(repo/'devtools/train_campaign.slurm'),*args],cfg.get('compute_timeout',14400))
  step=4 if cfg['kind']=='smoke' else 22667;cp=out/f'checkpoint-{step}';state=json.loads((cp/'trainer_state.json').read_text());mark=json.loads((cp/'checkpoint_complete.json').read_text())
  assert state['global_step']==step and mark['global_step']==step and mark['world_size']==8
  losses=[r for r in state['log_history'] if 'loss' in r]
  if cfg['kind']=='smoke':assert [r['step'] for r in losses]==[1,2,3,4]
  for r in losses:
   for k in ['loss','grad_norm']:assert isinstance(r[k],(int,float)) and math.isfinite(r[k])
  write(work/'training-verification.json',{'at':at(),'status':'passed','checkpoint':str(cp),'global_step':step,'world_size':8,'loss_records':losses if step==4 else [losses[-1]]})
 elif cfg['kind']=='init':
  assert cfg['pr']==72 and cfg['arm'] in ['n-dist','x-dist'] and cfg['gpus']==1
  os.environ['VLM_RECAP_WDS']=str(root/'datasets/encoder-recap-clean-v1')
  out=pathlib.Path(cfg['output']);assert not out.exists()
  run('step0',['bash',str(repo/'devtools/campaign_step0.slurm'),cfg['arm'],'--size','0.6b','--seed','42','--','trainer.output_dir='+str(out)],3600)
  cp=out/'checkpoint-0';assert (cp/'model.safetensors').is_file()
  write(work/'step0-verification.json',{'at':at(),'status':'passed','checkpoint':str(cp),'model_sha256':sha(cp/'model.safetensors'),'bytes':(cp/'model.safetensors').stat().st_size,'config':json.loads((cp/'config.json').read_text())})
 elif cfg['kind']=='eval-centroid':
  assert cfg['pr']==72 and cfg['gpus']==1
  assert json.loads((setup/'input-fetch/completion.json').read_text())['status']=='passed'
  cp=pathlib.Path(cfg['checkpoint']);out=pathlib.Path(cfg['output']);assert not out.exists()
  phase='checkpoint-identity'
  if cfg.get('checkpoint_sha256'):
   assert sha(cp/'model.safetensors')==cfg['checkpoint_sha256']
   assert sha(cp/'config.json')==cfg['checkpoint_config_sha256']
  else:
   parent=setup/'jobs'/cfg['depends_on']/'worker'
   assert json.loads((parent/'completion.json').read_text())['status']=='passed'
   v=json.loads((parent/'step0-verification.json').read_text());assert v['checkpoint']==str(cp)
   assert sha(cp/'model.safetensors')==v['model_sha256']
  run('centroid',['bash',str(repo/'devtools/eval_tier_a.slurm'),str(cp),str(out),'centroid'],10800)
  phase='centroid-verification'
  probe=json.loads((out/'centroid_probe.json').read_text());correct=json.loads((out/'centroid_correct.json').read_text())
  expected={'L'+str(i).zfill(2) for i in range(29)}
  if cfg['arm'].startswith('x-'):expected|={'T'+str(i).zfill(2) for i in range(29)}|{'tower'}
  assert probe['n_train']==5000 and probe['n_val']==5000
  assert set(probe['accuracy_by_layer'])==expected and set(correct['hit_by_layer'])==expected
  assert len(correct['val_images'])==5000 and len(set(correct['val_images']))==5000 and len(correct['val_labels'])==5000 and len(set(correct['val_labels']))==100
  assert all(correct['val_labels'].count(i)==50 for i in set(correct['val_labels']))
  for name,hits in correct['hit_by_layer'].items():
   assert len(hits)==5000 and set(hits)<=set('01')
   accuracy=probe['accuracy_by_layer'][name];assert math.isfinite(accuracy) and abs(accuracy-hits.count('1')/5000)<1e-12
  write(work/'centroid-verification.json',{'at':at(),'status':'passed','n_train':5000,'n_val':5000,'layers':sorted(expected),'correct_sha256':sha(out/'centroid_correct.json'),'probe_sha256':sha(out/'centroid_probe.json')})
 else:raise ValueError('unapproved worker kind')
 freeze();phase='completed';exit_code=0
except BaseException as e:
 error_class=type(e).__name__
 write(work/'error-public.json',{'at':at(),'phase':phase,'error_class':error_class,'errno':getattr(e,'errno',None),'frames':[{'file':pathlib.Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]})
finally:
 terminate();write(work/'completion.json',{'at':at(),'status':'passed' if exit_code==0 else 'failed','phase':phase,'exit_code':exit_code,'child_exit_code':child_exit,'error_class':error_class,'head':cfg['head'],'elapsed_seconds':time.monotonic()-start})
raise SystemExit(exit_code)
