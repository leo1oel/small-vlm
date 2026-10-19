"""One approved batch inside the dedicated eight-GPU small-vlm allocation."""
import concurrent.futures,datetime,hashlib,json,os,pathlib,signal,socket,subprocess,sys,time,traceback
os.umask(0o077);sys.dont_write_bytecode=True
ROOT=pathlib.Path(__file__).resolve().parent
CVLA=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/context-for-vla')
POOL=CVLA/'logs/resident-pool-20261018'
active={};stopping=False

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def create(p,x):
 with pathlib.Path(p).open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def stopcheck():
 if stopping or (ROOT/'STOP').exists():raise RuntimeError('batch stop requested')
def progress(phase,**data):
 with (ROOT/'progress.jsonl').open('a') as f:f.write(json.dumps(dict(at=now(),phase=phase,**data))+'\n')
 print(json.dumps(dict(at=now(),phase=phase,**data)),flush=True)
def signal_handler(*_):
 global stopping
 stopping=True
 for p in list(active.values()):
  if p.poll() is None:
   try:p.send_signal(signal.SIGTERM)
   except ProcessLookupError:pass

def partitions(devices,cpus):
 assert len(devices)==len(set(devices))==8 and len(cpus)>=64
 return [(devices[i],cpus[i*8:(i+1)*8]) for i in range(8)]
def guard(devices):
 stopcheck();host=socket.gethostname().split('.')[0];physical=os.environ.get('ARNOLD_HOST','').split('.')[0]
 train=read(CVLA/'scripts/w1/train_exclude_hosts.json');ev=read(CVLA/'scripts/w1/w1_eval_plan.json')
 blocked=set(train['hosts'])|set(ev['launch'].get('exclude_hosts',[]))|{'n124-174-050','n124-173-212'}
 assert host not in blocked and physical not in blocked,'excluded host'
 bad=list(train.get('gpu_uuid_prefixes',{}))+['f20547d1-ef13-fcbb-6672-d8c0b52c3818','6ed5f78c-48c5-22ee-f058-5a66bc1ba898']
 assert not any(b.lower().removeprefix('gpu-') in d.lower().removeprefix('gpu-') for b in bad for d in devices),'excluded GPU'
 return {'at':now(),'host':host,'physical_host':physical,'train_exclusion_sha256':sha(CVLA/'scripts/w1/train_exclude_hosts.json'),'eval_exclusion_sha256':sha(CVLA/'scripts/w1/w1_eval_plan.json')}

def run_one(item,devices,cpus,parent,plan):
 guard(devices);config=ROOT/item['config'];cfg=read(config);control=pathlib.Path(cfg['control'])
 assert cfg['gpus']==len(devices) and cfg['cpus']==len(cpus)
 assert not (control/'submission.json').exists() and not (control/'worker').exists()
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(devices),CUDA_DEVICE_ORDER='PCI_BUS_ID')
 # The canonical launchers set their own science environment. No inherited CVLA flags enter it.
 for k in ['LIMIT','PASSES','MAX_NEW_TOKENS','CAPTIONS','OUTPUT_DIR','MODEL_NAME','RECAP256','VLM_IMAGENET','VLM_COCO1000','VLM_BENCHMARKS','VLM_HF_HOME']:
  env.pop(k,None)
 logical='one8-pr'+str(item['pr'])+'-'+item['name']
 create(control/'submission.json',dict(at=now(),backend='small_vlm_resident',job_id=None,logical_id=logical,parent_job_id=parent['job_id'],allocation=parent['allocation'],worker=parent['worker'],batch_task=plan['task_id'],config_sha256=sha(config)))
 progress('started',pr=item['pr'],name=item['name'],gpus=len(devices))
 with (control/'adapter.private.log').open('x') as out:
  p=subprocess.Popen(['taskset','-c',','.join(map(str,cpus)),'/usr/bin/python3',str(ROOT/item['worker']),str(config)],stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  active[logical]=p
  limit=time.monotonic()+cfg['timeout_seconds']+120
  try:
   while p.poll() is None:
    stopcheck()
    if time.monotonic()>limit:raise TimeoutError('logical worker deadline')
    time.sleep(2)
  finally:
   if p.poll() is None:
    p.terminate()
    try:p.wait(60)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(15)
   active.pop(logical,None)
  completion=read(control/'worker/completion.json')
  assert p.returncode==0 and completion['status']=='passed' and completion['phase']=='completed'
 proof={'eval-centroid':'centroid-verification.json','smoke':'full-smoke-verification.json','train':'training-verification.json'}[item['kind']]
 assert read(control/'worker'/proof)['status']=='passed'
 progress('completed',pr=item['pr'],name=item['name'],proof=proof)
 return {'pr':item['pr'],'name':item['name'],'completion_sha256':sha(control/'worker/completion.json'),'proof_sha256':sha(control/'worker'/proof)}

def execute():
 plan=read(ROOT/'plan.json');assert plan['gpu_cap']==8 and not plan['native_submit'] and plan['automatic_retries']==0
 assert len(plan['probes'])==28 and len(plan['smokes'])==len(plan['trains'])==5
 for rel,h in plan['pins'].items():assert sha(ROOT/rel)==h
 for path,h in plan['old_config_pins'].items():assert sha(path)==h
 handoff=read(ROOT/'handoff-passed.json');assert handoff['all_standalones_terminal'] and handoff['approved_heads']==plan['approved_heads']
 assert len(handoff['withdrawn'])==33 and len(handoff['drained'])==2
 assert read(ROOT/'loan-withdrawal.json')['phase']=='withdrawn'
 for item in handoff['reused']+handoff['drained']:
  w=pathlib.Path(item['control'])/'worker'
  assert sha(w/'completion.json')==item['completion_sha256']
  assert sha(w/'centroid-verification.json')==item['proof_sha256']
  assert read(w/'completion.json')['status']=='passed'
 wid=os.environ['SMALL_VLM_RESIDENT_WORKER']
 resident=read(ROOT/'resident-start.json');sub=read(ROOT/'submission.json')
 assert resident['worker']==wid and resident['job_id']==sub['job_id'] and resident['gpu_cap']==8
 parent={'worker':wid,'allocation':'small-vlm-dedicated-resident8-a01','job_id':sub['job_id']}
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader'],text=True)
 pairs=[l.split(',',1) for l in raw.strip().splitlines()];devices=[x[0].strip() for x in pairs]
 assert all('H100' in x[1] for x in pairs);cpus=sorted(os.sched_getaffinity(0))[:64];slots=partitions(devices,cpus)
 create(ROOT/'worker-start.json',dict(at=now(),parent=parent,devices=devices,cpus=cpus,guard=guard(devices),plan_sha256=sha(ROOT/'plan.json')))
 results=[]
 for i in range(0,len(plan['probes']),8):
  # A whole wave must pass before the next wave. On failure, drain the current wave,
  # retain every partial and stop without retries or any new wave/train.
  errors=[]
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
   futures=[ex.submit(run_one,item,[slots[j][0]],slots[j][1],parent,plan) for j,item in enumerate(plan['probes'][i:i+8])]
   for f in futures:
    try:results.append(f.result())
    except BaseException as e:errors.append(type(e).__name__)
  if errors:raise RuntimeError('probe wave failed: '+','.join(errors))
 progress('probes-ready',completed=32)
 for item in plan['smokes']:results.append(run_one(item,devices,cpus,parent,plan))
 # Re-read every original full smoke gate before allowing the first formal run.
 for item in plan['smokes']:
  w=pathlib.Path(item['control'])/'worker';v=read(w/'full-smoke-verification.json')
  assert read(w/'completion.json')['status']=='passed' and v['formal_allowed'] is True
 create(ROOT/'all-smokes-passed.json',dict(at=now(),count=5,formal_allowed=True,results=results[-5:]))
 for item in plan['trains']:results.append(run_one(item,devices,cpus,parent,plan))
 create(ROOT/'completion.json',dict(at=now(),status='passed',phase='training-and-probes-completed',results=results,eval_pending=True,automatic_eval=False))
 progress('batch-completed',formal_runs=5,probes=32,evaluation_pending=True)

if __name__=='__main__':
 signal.signal(signal.SIGTERM,signal_handler);signal.signal(signal.SIGINT,signal_handler)
 create(ROOT/'batch-invoked.json',{'at':now(),'pid':os.getpid()})
 try:execute()
 except BaseException as e:
  signal_handler()
  create(ROOT/'error-public.json',dict(at=now(),error_class=type(e).__name__,frames=[{'file':pathlib.Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]))
  create(ROOT/'completion.json',dict(at=now(),status='failed',phase='stopped-for-review',automatic_retries=0))
  raise SystemExit(2)
