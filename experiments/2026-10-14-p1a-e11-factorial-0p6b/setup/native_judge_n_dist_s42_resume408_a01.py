"""Targeted recovery of original CAPEval judge passes for n-dist-s42."""
import hashlib,json,math,os,re,signal,socket,subprocess,sys,time,threading
from pathlib import Path
from judge_resume_guard_a01 import stage,verify_preserved
ID='2026-10-14-p1a-e11-factorial-0p6b'
CORE='0b42da3877cccc7e6d3770793d2fc101b8dbf217'
ROOT=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
CONTROL=ROOT/'setup'/ID/'a03'
ATTEMPT='n-dist-s42-judge-resume408-a01'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
def main():
 os.umask(0o077);repo=Path(os.environ['REPO']);setup=repo/'experiments'/ID/'setup'
 work=CONTROL/'judge-resume408-a01'/ATTEMPT/'worker';work.mkdir();deadline=time.time()+16200
 child=None;phase='identity';code=2;child_exit=None;error=None;job=None;head=None
 def stop():
  if time.time()>deadline-60:raise TimeoutError('worker deadline')
  if any(p.exists() for p in (ROOT/'setup/STOP',CONTROL.parent/'STOP',CONTROL/'STOP',work.parent/'STOP',work.parents[1]/'STOP')):raise RuntimeError('STOP requested')
 def terminate():
  if child is not None and child.poll() is None:
   try:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
   except ProcessLookupError:pass
 def interrupt(sig,_):terminate();raise SystemExit(128+sig)
 signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
 def frozen():
  stop();g=['git','-C',str(repo)]
  assert subprocess.check_output(g+['rev-parse','HEAD'],text=True,timeout=60).strip()==head
  assert not subprocess.check_output(g+['status','--porcelain','--untracked-files=all'],text=True,timeout=60).strip()
  subprocess.run(g+['diff','--exit-code','--quiet',CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md',':!devtools/eval_capeval_judge.py',':!tests/test_capeval_judge_retry.py'],check=True,timeout=60)
  for n,h in review['source_sha256'].items():assert sha(repo/n)==h
 def run(args,label,seconds):
  nonlocal child,child_exit,phase
  stop();phase=label;end=min(deadline-60,time.time()+seconds)
  with (work/(label+'.private.log')).open('x') as log:
   child=subprocess.Popen(args,cwd=repo,env=dict(os.environ),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True,text=True)
   events=[]
   def consume():
    for line in child.stdout:
     log.write(line);log.flush()
     category=None
     if 'judge returned invalid output' in line:category='invalid_output_retries_exhausted'
     elif 'judge transport retries exhausted' in line:category='transport_retries_exhausted'
     elif 'judge request retries exhausted' in line:category='http_retries_exhausted'
     elif 'judge request failed (' in line:category='http_nonretryable'
     if category:
      h=re.search(r'judge request (?:failed|retries exhausted) \((\d{3})\)',line)
      events.append({'category':category,'http_status':int(h.group(1)) if h else None})
   reader=threading.Thread(target=consume,daemon=True);reader.start()
   try:
    while child.poll() is None:
     stop()
     if time.time()>end:raise TimeoutError(label)
     time.sleep(3)
    child_exit=child.returncode
    if child_exit:raise RuntimeError('child failed')
   finally:
    terminate();reader.join(timeout=10)
    assert not reader.is_alive()
    if events:write(work/(label+'.public-errors.json'),{'events':events,'raw_output_exported':False,'private_logs_read':False})
  child=None
 try:
  p=work.parent/'submission.json';end=time.time()+90
  while not p.exists() and time.time()<end:stop();time.sleep(2)
  r=read(p);job=r['job_id'];head=r['launch_commit'];review=read(setup/'judge-n-dist-s42-review-resume408-a01.json')
  assert re.fullmatch(r'[0-9a-f]{16}',job) and r['status']=='submitted' and r['attempt']==ATTEMPT and r['approved_core']==CORE
  assert r['manifest_sha256']==sha(setup/'manifests-judge-resume408-a01'/(ATTEMPT+'.yaml'));frozen()
  host=socket.gethostname().split('.')[0];assert host not in ('n124-174-050','n124-173-212')
  output=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-p1a-e11-factorial-0p6b/eval/n-dist-s42/judge-resume408-a01');assert not output.exists(),'judge output already exists'
  pins=read(setup/'judge-n-dist-s42-inputs-resume408-a01.json');assert pins['approved_core']==CORE
  capw=Path(pins['caption_worker']);assert sha(capw/'completion.json')==pins['completion_sha256'];c=read(capw/'completion.json')
  assert c['status']=='passed' and c['phase']=='completed' and c['exit_code']==c['child_exit_code']==0
  for n,h in c['artifact_sha256'].items():assert Path(n).name==n and '.private.' not in n and sha(capw/n)==h
  captions=Path(pins['captions']);assert sha(captions)==pins['captions_sha256'];a=read(captions);assert isinstance(a,dict) and len(a)==300 and all(isinstance(v,str) and v.strip() for v in a.values())
  benchmark=Path(pins['benchmark_root'])
  for n,v in pins['files'].items():assert (benchmark/n).stat().st_size==v['bytes'] and sha(benchmark/n)==v['sha256']
  token=ROOT/'private/runners-token';assert token.stat().st_mode&0o777==0o600
  local=Path('/tmp/small-vlm-seed-judge')/job;local.mkdir(parents=True)
  for k,n in [('TMPDIR','tmp'),('XDG_CACHE_HOME','cache'),('TORCH_EXTENSIONS_DIR','torch'),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor')]:
   d=local/n;d.mkdir();os.environ[k]=str(d)
  os.environ.update(TMP=os.environ['TMPDIR'],TEMP=os.environ['TMPDIR'],CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(repo/'src')+':'+str(repo/'devtools'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',VLM_RUNTIME_ROOT='/tmp/small-vlm-seed-runtime',VLM_VENV='/tmp/small-vlm-seed-runtime/venvs/small-vlm',VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256=review['runtime_sha256'],VLM_APPROVED_COMMIT='54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1',VLM_SMOKE_DIR=str(work),VLM_OP=str(ROOT/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(token),CAPTIONS=str(captions),MODEL_NAME=ID+'-n-dist-s42',OUTPUT_DIR=str(output),WORKERS='8',PASSES='3',SLURM_JOB_ID=job,WANDB_MODE='disabled')
  os.environ.pop('LIMIT',None);os.environ['START_PASS']='1'
  write(work/'start.json',{'attempt':ATTEMPT,'job_id':job,'launch_commit':head,'host':host,'at_epoch':time.time(),'shape':{'gpu':0,'cpu':2,'memory_mib':8192,'workers':1},'judge_passes':3,'api_workers':8,'limit':None})
  write(work/'inputs.json',{'status':'verified','caption_count':300,'captions_sha256':sha(captions),'caption_completion_sha256':sha(capw/'completion.json'),'benchmark_source_files':pins['files'],'no_gpu_rerun':True})
  run(['/usr/bin/python3',str(setup/'runtime_stage.py'),'stage'],'runtime',1200)
  frozen();assert not output.exists()
  resume=stage(setup,'n-dist-s42',a,output);write(work/'resume-inputs.json',resume)
  run(['bash',str(setup/'judge_resume408_a01.sh')],'judge-resume-passes',14400)
  write(work/'preservation.json',verify_preserved(setup,'n-dist-s42',a,output))
  phase='validate_outputs';passes={}
  for i in (1, 2, 3):
   d=output/f'pass-{i}';m=read(d/'judge_metadata.json');assert m['num_images']==300 and m['num_checklist_items']==14965 and m['workers']==8
   rows=[json.loads(l) for l in (d/'evaluate.jsonl').read_text().splitlines() if l.strip()]
   assert len(rows)==300 and len({r['image_id'] for r in rows})==300 and sum(r['total1'] for r in rows)==14965
   assert all(r['status']=='ok' and r['model_id']==ID+'-n-dist-s42' for r in rows)
   finite(read(d/'metrics.json'));finite(read(d/'results_summary.json'))
   passes[str(i)]={'images':300,'checklist_items':14965,'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl')}}
  assert all(set(r['image_id'] for r in [json.loads(l) for l in (output/f'pass-{i}'/'evaluate.jsonl').read_text().splitlines() if l.strip()])==set(a) for i in range(1,4))
  frozen();assert sha(captions)==pins['captions_sha256'];write(work/'outputs.json',{'status':'passed','output':str(output),'passes':passes});phase='completed';code=0
 except BaseException as e:
  error=type(e).__name__;code=e.code if isinstance(e,SystemExit) and isinstance(e.code,int) else 2
 finally:
  terminate();write(work/'completion.json',{'status':'passed' if code==0 else 'failed','phase':phase,'exit_code':code,'child_exit_code':child_exit,'error_class':error,'job_id':job,'attempt':ATTEMPT,'launch_commit':head,'ended_epoch':time.time(),'artifact_sha256':{p.name:sha(p) for p in work.iterdir() if p.is_file() and '.private.' not in p.name}})
  print(json.dumps({'attempt':ATTEMPT,'status':'passed' if code==0 else 'failed','phase':phase,'exit_code':code}),flush=True)
 return code
if __name__=='__main__':sys.exit(main())
