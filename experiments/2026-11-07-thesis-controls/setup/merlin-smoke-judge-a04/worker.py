"""Fresh zero-GPU smoke judge. No scheduler calls, training or checkpoint mutation."""
import datetime,hashlib,json,os,resource,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
os.umask(0o077);sys.dont_write_bytecode=True;resource.setrlimit(resource.RLIMIT_CORE,(0,0))
C=Path(sys.argv[1]);cfg=json.loads(C.read_text());S=C.parent.parent;R=Path(cfg['root']);REPO=Path(cfg['repo']);W=Path(cfg['control'])/'worker';W.mkdir();active=None;phase='identity';started=time.monotonic();exit_code=2;child_exit=None
RT=Path('/tmp/small-vlm-seed-runtime');PY=RT/'venvs/small-vlm/bin/python'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def terminate():
 if active and active.poll() is None:
  os.killpg(active.pid,signal.SIGTERM)
  try:active.wait(20)
  except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait(10)
def signal_stop(sig,_):terminate();raise SystemExit(128+sig)
def run(label,cmd,limit,public=False):
 global phase,active,child_exit
 phase=label;child_exit=None
 with (W/'phases.jsonl').open('a') as f:f.write(json.dumps(dict(at=now(),phase=phase,event='start'))+'\n')
 with (W/(label+('.log' if public else '.private.log'))).open('xb') as out:
  active=subprocess.Popen(cmd,cwd=REPO,env=os.environ,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  try:child_exit=active.wait(timeout=limit)
  finally:terminate()
 with (W/'phases.jsonl').open('a') as f:f.write(json.dumps(dict(at=now(),phase=phase,event='exit',exit_code=child_exit))+'\n')
 assert child_exit==0,'child exited nonzero'
signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)
try:
 assert cfg['head']=='9acf895ea5568ef2976b2d59b98e28cb93f0d538' and cfg['kind']=='smoke-judge'
 assert cfg['arm'] in ['n-twopass-rsep','n-reader-joint','n-none-twopass'] and cfg['gpus']==0
 assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==cfg['head']
 assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
 for p,h in cfg['sources'].items():assert sha(S/p)==h
 for p,h in cfg['code_sources'].items():assert sha(REPO/p)==h
 for p,h in cfg['dependencies'].items():assert sha(p)==h
 completion=json.loads(Path(cfg['gpu_completion']).read_text());assert completion['status']=='passed' and completion['exit_code']==0 and completion['head']==cfg['head']
 val=json.loads(Path(cfg['evaluation_validation']).read_text());assert val['status']=='passed' and val['self_distill_path']==('single' if cfg['arm']=='n-reader-joint' else 'two_pass') and val['caption_count']==20
 for item in val['files']:assert sha(item['path'])==item['sha256']
 submission_path=C.parent.parent/'jobs'/C.stem/'submission.json'
 for _ in range(60):
  if submission_path.exists():break
  time.sleep(2)
 receipt=json.loads(submission_path.read_text());assert receipt['config_sha256']==sha(C)
 job=receipt['job_id'];write(W/'start.json',dict(at=now(),host=socket.gethostname(),job_id=job,head=cfg['head'],kind=cfg['kind'],arm=cfg['arm']))
 os.environ.update(REPO=str(REPO),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_SCRATCH=str(R),VLM_RUNS_ROOT=str(R/'runs'),VLM_VENV=str(PY.parent.parent),VLM_RUNTIME_ROOT=str(RT),VLM_RUNTIME_ARCHIVE=str(R/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_SMOKE_DIR=str(W),VLM_WORKER_DIR=str(W),VLM_OP=str(R/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(R/'private/runners-token'),CUDA_VISIBLE_DEVICES='',SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='4',PYTHONPATH=str(REPO/'src')+':'+str(REPO/'devtools'),PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',TQDM_DISABLE='1')
 sys.path.insert(0,str(REPO/'devtools'));from worker_preflight import DirLock
 with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
  run('runtime',['/usr/bin/python3',str(S/'runtime_stage.py')],1800,True)
  cache=Path('/tmp/small-vlm-inputs')/sha(S/'judge-inputs.json')
  run('judge-inputs',['/usr/bin/python3',str(S/'cache_stage.py'),str(S/'judge-inputs.json'),str(cache),str(W/'judge-cache.json')],1800,True)
 E=Path(cfg['eval_dir']);captions=E/'capeval-captions.json';assert str(captions)==cfg['captions']
 os.environ.update(VLM_BENCHMARKS=str(cache/'benchmarks'),CAPTIONS=str(captions),MODEL_NAME='2026-11-07-thesis-controls-smoke-'+cfg['arm'],OUTPUT_DIR=str(E/'judge'),PASSES='1',LIMIT='20',WORKERS='8',PATH=str(PY.parent)+':'+str(RT/'bin')+':'+os.environ['PATH'])
 os.environ.update(BASH_ENV=str(S/'observe_python.sh'),VLM_OBSERVER_REAL_PYTHON=str(PY),VLM_OBSERVER_SCRIPT=str(S/'public_python_observer.py'),VLM_PUBLIC_EXCEPTION_FILE=str(W/'judge-exceptions.jsonl'))
 run('judge',['bash',str(REPO/'devtools/eval_capeval_judge.slurm')],14400)
 J=E/'judge/pass-1';meta=json.loads((J/'judge_metadata.json').read_text());rows=[json.loads(l) for l in (J/'verdicts.jsonl').read_text().splitlines() if l]
 assert meta['num_images']==20 and meta['captions']==str(captions) and len(rows)==20
 assert {r['image_id'] for r in rows}==set(json.loads(captions.read_text())) and all(r['status']=='ok' for r in rows)
 errors=json.loads((J/'judge_errors.json').read_text());assert errors['failed']==0
 run('summary',[str(PY),str(REPO/'devtools/eval_stats.py'),'summarize',str(E)],1200)
 metrics=json.loads((J/'metrics.json').read_text());summary=metrics['models'][os.environ['MODEL_NAME']]['summary'];assert summary['n_images']==20
 import math
 assert all(math.isfinite(summary[k]) for k in ['C','P'])
 names=['judge/pass-1/judge_metadata.json','judge/pass-1/verdicts.jsonl','judge/pass-1/judge_errors.json','judge/pass-1/metrics.json','tier_a.json']
 write(W/'judge-validation.json',dict(at=now(),status='passed',head=cfg['head'],arm=cfg['arm'],samples=20,passes=1,captions_sha256=sha(captions),summary=summary,files=[dict(path=str(E/n),sha256=sha(E/n)) for n in names]))
 phase='completed';exit_code=0
except BaseException as e:
 write(W/'error-public.json',dict(at=now(),phase=phase,error_class=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]))
finally:
 terminate();write(W/'completion.json',dict(at=now(),status='passed' if exit_code==0 else 'failed',phase=phase,exit_code=exit_code,child_exit_code=child_exit,head=cfg['head'],elapsed_seconds=time.monotonic()-started))
raise SystemExit(exit_code)
