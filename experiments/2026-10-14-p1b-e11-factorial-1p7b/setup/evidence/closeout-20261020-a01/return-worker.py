"""One-shot CPU-only checkpoint return; calls the approved uploader unchanged."""
from pathlib import Path
import os,sys,json,hashlib,datetime,subprocess,traceback,resource
os.umask(0o077);sys.dont_write_bytecode=True
BASE=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=BASE/'small-vlm-seed';ID='2026-10-14-p1b-e11-factorial-1p7b';HEAD='b9cc0fa8649cf1719403fd80a2ed763f488cd7aa';FROZEN=BASE/'small-vlm-launch-pr73-approved-a01';DEST=BASE/'small-vlm-results-pr73-closeout-a01';CTL=ROOT/'setup'/ID/'closeout-20261020-a01'
arm=sys.argv[1];assert arm in ['n-none','n-dist','x-none','x-dist','x-sig'];OUT=CTL/('return-'+arm);OUT.mkdir()
def at():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def event(v):
 with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps({'at':at(),**v})+'\n')
def freeze():
 assert subprocess.check_output(['git','-C',str(FROZEN),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(FROZEN),'status','--porcelain'],text=True).strip()
 for n in ['checkpoint_return.py','fetch_azure_assets.py','op_secrets.py']:
  assert sha(FROZEN/'devtools'/n)==sha(DEST/'devtools'/n)
phase='preflight';rc=2
try:
 resource.setrlimit(resource.RLIMIT_AS,(2<<30,2<<30));freeze()
 write(OUT/'invoked.json',{'at':at(),'pid':os.getpid(),'arm':arm,'source_head':HEAD,'script_sha256':sha(Path(__file__)),'gpu_count':0})
 terminal=ROOT/'setup/dedicated-resident8-a02/jobs'/('pr73-full-train-'+arm+'-s42-a02')/'worker/completion.json';t=json.loads(terminal.read_text());assert t['status']=='passed' and t['exit_code']==0
 sys.path.insert(0,str(DEST/'devtools'));import checkpoint_return,op_secrets
 run=ROOT/'runs'/ID/arm/'1.7b/s42/cosine';steps=[1000,2500,5000,10000,22667];selected=checkpoint_return.select(run,steps[:-1]);assert [int(p.name.split('-')[-1]) for p in selected]==steps
 assert checkpoint_return.spec_request(DEST,ID)==(steps[:-1],False)
 inventory=[]
 for cp in selected:
  assert (cp/'checkpoint_complete.json').is_file();s=json.loads((cp/'trainer_state.json').read_text());assert s['global_step']==int(cp.name.split('-')[-1])
  for p in checkpoint_return.files_to_upload(cp,False):
   assert '.private.' not in p.name;inventory.append({'path':str(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns})
 write(OUT/'input-inventory.json',{'at':at(),'source':str(run),'files':inventory,'bytes':sum(v['bytes'] for v in inventory),'optimizer':False,'training_completion_sha256':sha(terminal)})
 os.environ.update(VLM_OP=str(ROOT/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(ROOT/'private/runners-token'),VLM_RUNNER='seed',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
 assert (ROOT/'private/runners-token').stat().st_mode&0o777==0o600
 phase='credentials';op_secrets.load_secrets(['AZURE_SAS_TOKEN']);assert os.environ.get('AZURE_SAS_TOKEN')
 container=checkpoint_return.container_from_env();original=checkpoint_return.upload_file
 def tracked(container,p,blob):
  before=p.stat();event({'phase':'file','event':'start','file':str(p.relative_to(run)),'bytes':before.st_size})
  result=original(container,p,blob)
  after=p.stat();assert (before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino)
  event({'phase':'file','event':'verified','file':str(p.relative_to(run)),**result});return result
 checkpoint_return.upload_file=tracked
 phase='upload-and-readback';record=checkpoint_return.upload(container,DEST,ID,arm+'-s42',run,'seed')
 j=json.loads(record.read_text());assert set(j['checkpoints'])=={'checkpoint-'+str(s) for s in steps};assert all(not v['optimizer'] for v in j['checkpoints'].values())
 entries=[v for cp in j['checkpoints'].values() for v in cp['files'].values()];assert sum(v['bytes'] for v in entries)==sum(v['bytes'] for v in inventory) and len(entries)==len(inventory)
 freeze();write(OUT/'verification.json',{'at':at(),'status':'passed','checkpoints':5,'files':len(entries),'bytes':sum(v['bytes'] for v in entries),'record':str(record),'record_sha256':sha(record),'optimizer':False,'original_uploader_size_and_sha_readback':True});phase='completed';rc=0
except BaseException as e:
 write(OUT/'error-public.json',{'at':at(),'phase':phase,'error_class':type(e).__name__,'errno':getattr(e,'errno',None),'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]})
finally:write(OUT/'completion.json',{'at':at(),'status':'passed' if rc==0 else 'failed','phase':phase,'exit_code':rc,'arm':arm,'gpu_count':0})
raise SystemExit(rc)
