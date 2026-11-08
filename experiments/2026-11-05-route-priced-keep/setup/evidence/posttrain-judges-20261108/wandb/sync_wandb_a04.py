"""Upload only four completed SMA-62 offline runs with the approved W&B helpers."""
import datetime,hashlib,importlib.metadata,json,os,resource,subprocess,sys,traceback
from pathlib import Path
os.umask(0o077);resource.setrlimit(resource.RLIMIT_CORE,(0,0));sys.dont_write_bytecode=True
S=Path(__file__).parent;ROOT=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed');REPO=ROOT.parent/'small-vlm-launch-pr95-approved-a01';ID='2026-11-05-route-priced-keep';HEAD='419d042f66a2e0538ebfd07ad592edc47855dee6'
jobs={'35abe040bba4c1a3':'x-route-priced-l009','4d1bb085bb5612f4':'x-route-priced-l015','a6621173c8b854ce':'x-route-priced-l024','e37996106f02e85e':'x-route-priced-l015-held'}
def write(name,x):
 with (S/name).open('x') as f:json.dump(x,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
phase='identity';completed=[]
prior=ROOT/'setup'/ID/'a03-wandb'
assert sha(prior/'error-public.json')=='a8e1b6c37b528cc0aebffd90b21f879f23d205f3b1368a508e80ff78a300416a'
assert not (prior/'completion.json').exists() and not list(prior.glob('*-invoked.json'))
assert json.loads((prior/'error-public.json').read_text())['phase']=='identity'
try:
 assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
 assert importlib.metadata.version('wandb')=='0.28.1' and importlib.metadata.version('protobuf')=='6.33.6'
 sys.path.insert(0,str(REPO/'devtools'));import op_secrets,wandb_runs
 for jid,arm in jobs.items():
  done=json.loads((ROOT/'setup'/ID/'a01/jobs'/('train-'+arm+'-a01')/'worker/completion.json').read_text());assert done['head']==HEAD and done['status']=='passed' and done['exit_code']==0
 runs=[wandb_runs.read_offline_run(p) for p in wandb_runs.find_offline_runs(ROOT/'runs'/ID)]
 assert len(runs)==4 and len({r.run_id for r in runs})==4 and {r.job_id for r in runs}==set(jobs)
 for run in runs:assert not run.active() and run.name==jobs[run.job_id]+'-0p6b-s42-cosine'
 phase='auth'
 os.environ.update(VLM_OP=str(ROOT/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(ROOT/'private/runners-token'),WANDB_SILENT='true',WANDB_CONSOLE='off')
 op_secrets.load_secrets(['WANDB_API_KEY']);assert os.environ.get('WANDB_API_KEY')
 uploader=wandb_runs.Uploader.from_env()
 # A successful project query establishes connectivity before missing-run decisions.
 list(uploader.api.runs(uploader.entity+'/'+uploader.project,filters={'group':ID}))
 for run in runs:
  arm=jobs[run.job_id]+'-s42';phase='sync-'+arm;data=run.path/('run-'+run.run_id+'.wandb');before=data.stat();source_sha=sha(data)
  try:
   api_run=uploader.api.run(uploader.entity+'/'+uploader.project+'/'+run.run_id);exists=True
  except Exception as e:
   if 'could not find run' not in str(e).lower():raise
   exists=False
  write(run.run_id+'-invoked.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),arm=arm,run_id=run.run_id,source=str(data),source_sha256=source_sha,source_bytes=before.st_size,already_exists=exists))
  if not exists:uploader.sync(run)
  assert sha(data)==source_sha and data.stat().st_size==before.st_size
  uploader.annotate(run.run_id,ID+'/'+arm,ID,[ID,'arm:'+arm,'runner:seed','cluster:merlin'],{'vlm/experiment':ID,'vlm/arm':arm,'vlm/cluster':'merlin','vlm/runner':'seed','vlm/git_commit':HEAD,'vlm/slurm_job_id':run.job_id,'vlm/offline_dir':str(run.path)})
  api_run=uploader.api.run(uploader.entity+'/'+uploader.project+'/'+run.run_id)
  assert api_run.name==ID+'/'+arm and api_run.group==ID and api_run.config.get('vlm/git_commit')==HEAD
  summary={k:api_run.summary.get(k) for k in ['train/global_step','global_step','_step','train/loss','train/grad_norm','train/epoch']}
  assert summary['train/global_step']==22667, 'Readback must include final training step'
  row=dict(status='passed',arm=arm,run_id=run.run_id,url=wandb_runs.run_url(run.run_id),native_training_job=run.job_id,source_sha256=source_sha,source_bytes=before.st_size,already_existed=exists,summary=summary,readback_verified=True)
  write(run.run_id+'-completed.json',row);completed.append(row);print(json.dumps(row),flush=True)
 write('completion.json',dict(status='passed',head=HEAD,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),runs=completed,packages={n:importlib.metadata.version(n) for n in ['wandb','protobuf','pyyaml']},code_sources={n:sha(REPO/'devtools'/n) for n in ['wandb_runs.py','op_secrets.py']}))
except BaseException as e:
 write('error-public.json',dict(status='failed',phase=phase,error_class=type(e).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)],completed_run_ids=[x['run_id'] for x in completed]));raise SystemExit(2)
