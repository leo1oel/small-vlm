"""Native scheduler adapter for the unchanged approved tier-A GPU launcher."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

ID='2026-10-14-p1a-e11-factorial-0p6b'
CORE='0b42da3877cccc7e6d3770793d2fc101b8dbf217'
TRAIN_SHA='ca9f78e40cf292160a7d0b689be283327fd5c4b6d458b7d29e98d59bd784d1c2'
ROOT=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
SETUP=ROOT/'setup'/ID/'a03'
TRAIN=SETUP/'identity-smoke-x-dist-s42-a03/worker'
VERIFY=SETUP/'closeout-x-dist-s42-a01/training-verification.json'
RUN=ROOT/'runs'/ID/'x-dist/0.6b/s42/cosine'
RUNTIME_SHA='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180'


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def main():
 os.umask(0o077)
 repo=Path(os.environ['REPO']);setup=repo/'experiments'/ID/'setup'
 step=int(os.environ['VLM_EVAL_STEP']);part=os.environ['VLM_EVAL_PART']
 assert (step==22667 and part in ('scores','captions')) or (step in (1000,2500,5000,10000) and part=='milestone')
 attempt=f'x-dist-s42-{step}-{part}-a01'
 worker=SETUP/'tier-a-a01'/attempt/'worker';worker.mkdir()
 output=ROOT/'runs'/ID/'eval'/('x-dist-s42' if step==22667 else f'x-dist-s42-{step}')
 checkpoint=RUN/f'checkpoint-{step}'
 started=float(os.environ['VLM_NATIVE_STARTED_EPOCH']);deadline=started+36000
 child=None;job=None;phase='identity';exitcode=2;child_exit=None;error=None;expected_head=None
 def stopped():
  if any(p.exists() for p in (ROOT/'setup/STOP',SETUP.parent/'STOP',SETUP/'STOP',worker.parent/'STOP',worker.parents[1]/'STOP')):raise RuntimeError('STOP requested')
  if time.time()>deadline-60:raise TimeoutError('native deadline')
 def terminate():
  if child is not None and child.poll() is None:
   try:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
   except ProcessLookupError:pass
 def interrupt(sig,_):terminate();raise SystemExit(128+sig)
 signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
 def run(command,label,seconds):
  nonlocal child,child_exit,phase
  stopped();phase=label;end=min(deadline-60,time.time()+seconds)
  with (worker/(label+'.private.log')).open('x') as log:
   child=subprocess.Popen(command,cwd=repo,env=dict(os.environ),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:
    while child.poll() is None:
     stopped()
     if time.time()>end:raise TimeoutError(label)
     time.sleep(5)
    child_exit=child.returncode
    if child_exit:raise RuntimeError(label+' failed')
   finally:terminate()
  child=None
 def freeze():
  git=['git','-C',str(repo)]
  head=subprocess.check_output(git+['rev-parse','HEAD'],text=True,timeout=60).strip()
  if expected_head is not None:assert head==expected_head
  assert not subprocess.check_output(git+['status','--porcelain','--untracked-files=all'],text=True,timeout=60).strip()
  subprocess.run(git+['diff','--exit-code','--quiet',CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md'],check=True,timeout=60)
  return head
 try:
  stopped();head=freeze();expected_head=head
  receipt=worker.parent/'submission.json';end=time.time()+90
  while not receipt.exists() and time.time()<end:stopped();time.sleep(2)
  r=read(receipt);job=r['job_id']
  assert re.fullmatch(r'[0-9a-f]{16}',job) and r['attempt']==attempt and r['launch_commit']==head
  assert r['manifest_sha256']==sha(setup/'manifests-tier-a-a01'/(attempt+'.yaml'))
  assert sha(TRAIN/'completion.json')==TRAIN_SHA
  c=read(TRAIN/'completion.json');assert c['status']=='completed' and c['exit_code']==c['child_exit_code']==0
  assert sha(VERIFY)==r['training_verification_sha256']
  v=read(VERIFY);assert v['status']=='passed' and v['completion_sha256']==TRAIN_SHA and v['global_step']==22667
  host=socket.gethostname().split('.')[0]
  assert host not in ('n124-174-050','n124-173-212')
  assert os.environ.get('ARNOLD_WORKER_GPU')=='1' and os.environ.get('ARNOLD_WORKER_NUM')=='1'
  local=Path('/tmp/small-vlm-seed-jobs')/job/attempt
  caches={key:str(local/suffix) for key,suffix in [('TMPDIR','tmp'),('TORCH_EXTENSIONS_DIR','torch-extensions'),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','cache'),('HF_MODULES_CACHE','hf-modules'),('MSC_CACHE_DIR','msc')]}
  for path in caches.values():Path(path).mkdir(parents=True,exist_ok=True)
  os.environ.update(caches,TMP=caches['TMPDIR'],TEMP=caches['TMPDIR'],SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='8',
   VLM_SMOKE_DIR=str(worker),VLM_SMOKE_ATTEMPT=attempt,VLM_SMOKE_STARTED_AT=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(started)),
   VLM_APPROVED_COMMIT='54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1',VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256=RUNTIME_SHA)
  write(worker/'start.json',{'job_id':job,'attempt':attempt,'launch_commit':head,'approved_core':CORE,'train_completion_sha256':TRAIN_SHA,
   'training_verification_sha256':sha(VERIFY),'host':host,'started_epoch':started,'step':step,'part':part,'output':str(output),
   'shape':{'gpus':1,'cpus':8,'memory_mib':128000,'nodes':1},'local_caches':caches,'no_auto_retry':True,'max_new_tokens':2048,'limit':None})
  run(['/usr/bin/python3',str(setup/'runtime_stage.py'),'stage'],'runtime-stage',7200)
  py=str(Path(os.environ['VLM_VENV'])/'bin/python')
  hardware="import json,torch; from pathlib import Path; assert torch.cuda.device_count()==1; p=torch.cuda.get_device_properties(0); u=str(p.uuid); assert 'H100' in p.name and u not in ('GPU-f20547d1-ef13-fcbb-6672-d8c0b52c3818','GPU-6ed5f78c-48c5-22ee-f058-5a66bc1ba898'); Path("+repr(str(worker/'hardware.json'))+").write_text(json.dumps({'name':p.name,'uuid':u,'count':1,'torch':torch.__version__,'cuda':torch.version.cuda}))"
  run([py,'-c',hardware],'hardware',180)
  phase='inputs'
  for n,f in v['checkpoint_inventory'][checkpoint.name].items():
   p=checkpoint/n;assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
  assert read(checkpoint/'checkpoint_complete.json')=={'global_step':step,'world_size':4}
  manifest=setup/'eval-inputs-a01.json';assert sha(manifest)==os.environ['VLM_EVAL_INPUTS_SHA256']
  inputs=read(manifest);assert inputs['counts']=={'coco1000':1000,'recap256':256,'capeval':300}
  used={n:f for n,f in inputs['files'].items() if (n.startswith('CAPEval/'))==(part=='captions')}
  for n,f in used.items():
   stopped();p=ROOT/'benchmarks'/n;assert not Path(n).is_absolute() and '..' not in Path(n).parts
   assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
  write(worker/'inputs.json',{'status':'verified','manifest_sha256':sha(manifest),'benchmark_files':len(used),'checkpoint_inventory':v['checkpoint_inventory'][checkpoint.name]})
  names=['capeval-captions.json','capeval-captions.metadata.json','capeval-caption-stats.json'] if part=='captions' else ['coco1000.json','recap256.jsonl','recap256.header.json']
  assert not any((output/n).exists() for n in names),'existing evaluation output'
  run(['bash',str(repo/'devtools/eval_tier_a.slurm'),str(checkpoint),str(output),part],'evaluation',28800)
  if part=='captions':
   captions=read(output/'capeval-captions.json');assert isinstance(captions,dict) and len(captions)==300
   expected={json.loads(l)['img_path'] for l in (ROOT/'benchmarks/CAPEval/data/checklist.jsonl').read_text().splitlines() if l.strip()}
   assert set(captions)==expected
  else:
   assert len(read(output/'coco1000.json')['rows'])==1000
   rows=[json.loads(l) for l in (output/'recap256.jsonl').read_text().splitlines() if l.strip()]
   assert len(rows)==256
  write(worker/'outputs.json',{'status':'passed','files':{n:{'sha256':sha(output/n),'bytes':(output/n).stat().st_size} for n in names},'output':str(output)})
  freeze();phase='completed';exitcode=0
 except BaseException as e:error=type(e).__name__
 finally:
  terminate()
  write(worker/'completion.json',{'status':'passed' if exitcode==0 else 'failed','exit_code':exitcode,'child_exit_code':child_exit,'phase':phase,
   'error_class':error,'job_id':job,'step':step,'part':part,'ended_epoch':time.time(),
   'artifact_sha256':{p.name:sha(p) for p in worker.iterdir() if p.is_file() and not p.name.endswith('.private.log')}})
 sys.exit(exitcode)

if __name__=='__main__':main()
