#!/usr/bin/env python3
"""One explicit Smoke2 precheck submission, gated by actual Smoke1 and PR41 evidence."""
import ast,hashlib,importlib.util,json,os,re,subprocess,sys,time
from pathlib import Path
os.umask(0o077)
sys.dont_write_bytecode=True
FROZEN='43ba215e24a0c2847ee5b4760e489bac5b4c3f7f'
RECORDED='34e6c5f8f7aaa2f79a9f2893784aca7692b9f2ce'
CORE='96acd24f5f3a0c6f599b05359d83a2d842eb29e3'
RUNTIME_CORE='54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1'
RUNTIME='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180'
LOCK='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
MANIFEST_SHA='5d19dba45dfd8ab08d6f2f52d2ba88adee13615c6f61793c7b434a77af94a4b4'
HELPER_SHA='ee8357d642c7a4b357834de0ca145eb0a781c053474c9e6d5fa4123a8e8d8304'
ATTEMPT='smoke2-precheck-a01'
EXPERIMENT='2026-10-14-seed-smoke-numerics-parity'
BASE=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
SCRATCH=BASE/'small-vlm-seed'
REPO=BASE/'small-vlm-launch-smoke2-precheck-a01'
SETUP=REPO/'experiments'/EXPERIMENT/'setup'
MANIFEST=SETUP/'merlin-smoke2-precheck.yaml'
ROOT=SCRATCH/'setup'/ATTEMPT
GATE=ROOT/'prelaunch-gate.json'
SMOKE1=SCRATCH/'setup/smoke1-train-local-a02/worker/completion.json'
SMOKE1_REPO=BASE/'small-vlm-launch-smoke1-train-local-a02'
SMOKE1_FROZEN='1bc1637e464ea0a835fafa54a9d5ed2c86790cf8'
SMOKE1_JOB='4d8253a5de242374'
DATA=SCRATCH/'datasets/encoder-recap-clean-v1/download-completion.json'
observed={}

def require(condition,label):
 if not condition:raise ValueError(label)

def sha(path):
 path=Path(path);h=hashlib.sha256()
 with path.open('rb') as f:
  for part in iter(lambda:f.read(8<<20),b''):h.update(part)
 value=h.hexdigest()
 if path in observed:require(observed[path]==value,'evidence changed during validation')
 observed[path]=value
 return value

def read(path):
 sha(path)
 return json.loads(Path(path).read_text())

def git(repo,*args):
 return subprocess.check_output(['git','-C',str(repo),*args],text=True,stderr=subprocess.DEVNULL,timeout=30).strip()

def unspent():
 require(not (ROOT/'STOP').exists() and not (SCRATCH/'setup/STOP').exists(),'STOP requested')
 for name in ('submission-attempt.json','submission.json','submission.log','worker'):
  require(not (ROOT/name).exists(),'attempt already used')
 require(not (SCRATCH/'runs'/EXPERIMENT/ATTEMPT).exists(),'training output already exists')

def exact_worker_gate(helper):
 # Execute only the frozen main() prior_gate block; exclude identity waits, runtime,
 # hardware/model/data staging and training. Capture its receipt in memory.
 tree=ast.parse((SETUP/'native_smoke2.py').read_text())
 main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
 phase_try=next(n for n in main.body if isinstance(n,ast.Try))
 def phase(node,value):
  return (isinstance(node,ast.Assign) and len(node.targets)==1
   and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='phase'
   and isinstance(node.value,ast.Constant) and node.value.value==value)
 begin=next(i for i,n in enumerate(phase_try.body) if phase(n,'prior_gate'))
 end=next(i for i,n in enumerate(phase_try.body) if phase(n,'runtime'))
 require(begin<end,'frozen gate boundaries')
 captured={}
 def capture(path,value):
  require(Path(path)==ROOT/'worker/prelaunch-gate.json','unexpected gate output')
  captured.update(value)
 namespace=dict(vars(helper))
 namespace.update(repo=REPO,scratch=SCRATCH,setup=SETUP,root=ROOT,worker=ROOT/'worker',
                  mode='precheck',head=FROZEN,read=read,sha=sha,write=capture)
 block=ast.Module(body=phase_try.body[begin:end],type_ignores=[])
 exec(compile(block,str(SETUP/'native_smoke2.py')+':prior_gate','exec'),namespace)
 require(captured.get('status')=='passed' and captured.get('smoke1_job_id')==SMOKE1_JOB,
         'frozen worker gate did not pass')
 return captured

def validate():
 unspent()
 require(git(REPO,'rev-parse','HEAD')==FROZEN,'frozen PR41 HEAD')
 require(not git(REPO,'status','--porcelain','--untracked-files=all'),'PR41 checkout not clean')
 require(not git(REPO,'diff','--name-only',CORE,'HEAD','--','.',':!experiments',
                 ':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md'),'PR41 core changed')
 require(sha(MANIFEST)==MANIFEST_SHA and sha(SETUP/'native_smoke2.py')==HELPER_SHA,'frozen manifest/helper')
 require(sha(REPO/'uv.lock')==LOCK,'runtime lock')
 text=(REPO/'experiments'/EXPERIMENT/'README.md').read_text()
 require(re.search(r'^commit: *'+RECORDED+r' *$',text,re.M)
         and re.search(r'^runner: *seed *$',text,re.M),'PR41 recorded approval/runner')
 gate=read(GATE)  # Must already be published from actual evidence by root; never fabricated here.
 require(gate.get('smoke1_completion')==str(SMOKE1),'gate must use actual a02 full300 completion')
 require(git(SMOKE1_REPO,'rev-parse','HEAD')==SMOKE1_FROZEN
         and not git(SMOKE1_REPO,'status','--porcelain','--untracked-files=all'),'Smoke1 frozen source checkout')
 smoke=read(SMOKE1)
 require(smoke.get('job_id')==SMOKE1_JOB and smoke.get('attempt')=='smoke1-train-local-a02'
         and smoke.get('allocation_attempt')=='smoke1-local-allocation-a02'
         and smoke.get('paths',{}).get('REPO')==str(SMOKE1_REPO)
         and smoke.get('scheduler')=='merlin/arnold','Smoke1 a02 identity')
 expected={'launcher':'devtools/train_precision_control.slurm','arguments':['control','fp32','full'],
  'nproc':4,'gradient_accumulation_steps':2,'tokens_per_rank':8000,'schedule_horizon':22667,'stop_after_updates':300}
 require(smoke.get('training')==expected,'Smoke1 original full300 shape')
 require(smoke.get('source_sha256') and smoke.get('artifact_sha256'),'Smoke1 source/artifact hashes missing')
 for name,expected_hash in smoke['source_sha256'].items():
  relative=Path(name)
  require(not relative.is_absolute() and '..' not in relative.parts,'source path')
  require(sha(SMOKE1_REPO/relative)==expected_hash,'Smoke1 source changed')
 for name,expected_hash in smoke['artifact_sha256'].items():
  require(Path(name).name==name,'artifact path')
  require(sha(SMOKE1.parent/name)==expected_hash,'Smoke1 artifact changed')
 result=read(SMOKE1.parent/'training-result.json')
 checkpoint=SCRATCH/'runs/2026-10-14-seed-onboarding-smoke-a02/control/fp32/full/checkpoint-300'
 require(result.get('checkpoint')==str(checkpoint)
         and read(checkpoint/'trainer_state.json').get('global_step')==300
         and read(checkpoint/'checkpoint_complete.json').get('global_step')==300
         and read(checkpoint/'checkpoint_complete.json').get('world_size')==4,'Smoke1 checkpoint300')
 native=read(SCRATCH/'setup/smoke1-local-allocation-a02/submission.json')
 require(native.get('job_id')==SMOKE1_JOB and native.get('status')=='submitted' and native.get('exit_code')==0
         and native.get('attempt')=='smoke1-local-allocation-a02' and native.get('launch_commit')==SMOKE1_FROZEN
         and native.get('manifest_sha256')==sha(SMOKE1_REPO/'experiments/2026-10-14-seed-onboarding-smoke/setup/merlin-smoke1-local-allocation.yaml'),
         'Smoke1 actual native submission')
 dataset=read(DATA)
 require(dataset.get('status')=='verified' and len(dataset.get('files',[]))==2116,'actual full NAS dataset receipt')
 os.environ.update(REPO=str(REPO),VLM_SCRATCH=str(SCRATCH),VLM_SMOKE2_MODE='precheck',
                   VLM_RUNTIME_SHA256=RUNTIME,VLM_DATA_RECEIPT=str(DATA))
 spec=importlib.util.spec_from_file_location('frozen_smoke2',SETUP/'native_smoke2.py')
 helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
 require(helper.CORE==CORE and helper.RUNTIME_CORE==RUNTIME_CORE and helper.RUNTIME_SHA==RUNTIME
         and helper.LOCK==LOCK and helper.MODES['precheck']==(ATTEMPT,'replay-smoke',4,1,1800),'frozen helper contract')
 checked=exact_worker_gate(helper)
 for path in list(observed):sha(path)
 unspent()
 return {'gate_path':str(GATE),'gate_sha256':sha(GATE),'smoke1_job_id':SMOKE1_JOB,
  'smoke1_completion_sha256':sha(SMOKE1),'data_receipt_sha256':sha(DATA),
  'approval_sync':{'status':checked['approval_sync']['status'],
   'recorded_commit':checked['approval_sync']['recorded_commit'],
   'evidence':[{'path':item['path'],'sha256':item['sha256']} for item in checked['approval_sync']['evidence']]},
  'frozen_helper_sha256':HELPER_SHA}

try:
 upstream=validate()
except Exception as error:
 raise SystemExit('submission refused: missing/mismatched prerequisite ('+type(error).__name__+
                  '); require actual Smoke1 a02 full300 completion and root-authored PR41 prelaunch/approval evidence') from None
ROOT.mkdir(parents=True,exist_ok=True)
command=['/usr/local/bin/mlx','job','submitv2','--path',str(MANIFEST)]
with (ROOT/'submission-attempt.json').open('x') as f:
 json.dump({'attempt':ATTEMPT,'manifest_sha256':MANIFEST_SHA,'launch_commit':FROZEN,
  'started_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'command':command,'upstream_gate':upstream},f,indent=2)
 f.flush();os.fsync(f.fileno())
try:
 process=subprocess.run(command,capture_output=True,text=True,timeout=180)
except Exception as error:
 with (ROOT/'submission-error.json').open('x') as f:
  json.dump({'error_class':type(error).__name__,'outcome':'unknown; inspect platform before retry'},f)
 raise SystemExit('submission outcome unknown; inspect platform before retry') from None
raw=process.stdout+'\n'+process.stderr
with (ROOT/'submission.log').open('x') as f:f.write(raw)
ids=list(dict.fromkeys(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw)))
receipt={'attempt':ATTEMPT,'job_id':ids[0] if len(ids)==1 else None,'job_ids':ids,
 'manifest_sha256':MANIFEST_SHA,'launch_commit':FROZEN,'exit_code':process.returncode,
 'status':'submitted' if process.returncode==0 and len(ids)==1 else 'failed_or_ambiguous',
 'submitted_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'upstream_gate':upstream}
with (ROOT/'submission.json').open('x') as f:
 json.dump(receipt,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps(receipt,sort_keys=True),flush=True)
if receipt['status']!='submitted':raise SystemExit(2)
