"""One-shot posthoc W&B import of original trainer-state metrics; no training/API judge."""
import os,sys,json,hashlib,datetime,traceback,math,subprocess
from pathlib import Path
os.umask(0o077);sys.dont_write_bytecode=True
BASE=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=BASE/'small-vlm-seed';ID='2026-10-14-p1b-e11-factorial-1p7b';HEAD='b9cc0fa8649cf1719403fd80a2ed763f488cd7aa';FROZEN=BASE/'small-vlm-launch-pr73-approved-a01';CTL=ROOT/'setup'/ID/'closeout-20261020-a01';OUT=CTL/'wandb-backfill';ARMS=['n-none','n-dist','x-none','x-dist','x-sig'];ENTITY='leonardo666-tsinghua-university';PROJECT='small-vlm'
def at():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def event(v):
 with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps({'at':at(),**v})+'\n')
OUT.mkdir();phase='preflight';rc=2;run=None
try:
 write(OUT/'invoked.json',{'at':at(),'pid':os.getpid(),'source_head':HEAD,'script_sha256':sha(Path(__file__)),'import_mode':'posthoc_original_trainer_state','gpu_count':0})
 assert subprocess.check_output(['git','-C',str(FROZEN),'rev-parse','HEAD'],text=True).strip()==HEAD
 os.environ.update(VLM_OP=str(ROOT/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(ROOT/'private/runners-token'),CUDA_VISIBLE_DEVICES='',WANDB_MODE='online',WANDB_SILENT='true',WANDB_DISABLE_CODE='true',WANDB_CONSOLE='off',WANDB_DIR=str(OUT),WANDB_CACHE_DIR='/tmp/small-vlm-pr73-wandb-cache',WANDB_CONFIG_DIR='/tmp/small-vlm-pr73-wandb-config')
 assert (ROOT/'private/runners-token').stat().st_mode&0o777==0o600
 sys.path.insert(0,str(FROZEN/'devtools'));import op_secrets;op_secrets.load_secrets(['WANDB_API_KEY']);assert os.environ.get('WANDB_API_KEY')
 import wandb
 api=wandb.Api(timeout=60);existing=list(api.runs(ENTITY+'/'+PROJECT,filters={'group':ID}));assert len(existing)==0
 write(OUT/'preflight.json',{'at':at(),'group':ID,'existing_runs':0,'training_wandb_mode':'disabled','reason':'frozen worker launcher set WANDB_MODE=disabled; no offline files existed; complete original trainer histories are imported explicitly posthoc'})
 results=[]
 for arm in ARMS:
  phase='prepare-'+arm;p=ROOT/'runs'/ID/arm/'1.7b/s42/cosine/trainer_state.json';raw=p.read_bytes();h=hashlib.sha256(raw).hexdigest();s=json.loads(raw);rows=[x for x in s['log_history'] if 'loss' in x]
  assert s['global_step']==22667 and len(rows)==22667 and [x['step'] for x in rows]==list(range(1,22668))
  assert all(all(isinstance(v,(int,float)) and math.isfinite(v) for v in row.values()) for row in rows)
  rid=hashlib.sha256((ID+arm+h+'posthoc-a01').encode()).hexdigest()[:16]
  config={'vlm/source_head':HEAD,'vlm/experiment':ID,'vlm/arm':arm+'-s42','vlm/runner':'seed','vlm/cluster':'merlin','import_mode':'posthoc_original_trainer_state','original_training_wandb_mode':'disabled','trainer_state_source':str(p),'trainer_state_sha256':h,'trainer_state_bytes':len(raw),'original_optimizer_steps':22667,'seed':42,'original_training_gpus':8,'scientific_reruns':0}
  write(OUT/(arm+'-intent.json'),{'at':at(),'run_id':rid,'config':config})
  phase='import-'+arm;event({'arm':arm,'phase':phase,'run_id':rid})
  run=wandb.init(entity=ENTITY,project=PROJECT,group=ID,name=ID+'/'+arm+'-s42',id=rid,resume='never',mode='online',job_type='posthoc-metrics-import',tags=['runner:seed','cluster:merlin','posthoc-trainer-state'],config=config,notes='Imported after training from SHA-pinned original trainer_state.json. W&B runtime and creation time describe the import, not training. Original train/global_step and train/train_runtime are preserved.',settings=wandb.Settings(disable_git=True,disable_code=True,console='off'))
  run.define_metric('train/global_step');run.define_metric('train/*',step_metric='train/global_step')
  for i,row in enumerate(rows):
   metrics={'train/'+k:v for k,v in row.items() if k!='step'};metrics['train/global_step']=row['step'];run.log(metrics,step=i)
   if (i+1)%5000==0:event({'arm':arm,'phase':'history-enqueued','rows':i+1})
  for k,v in s['log_history'][-1].items():run.summary['original_final/'+k]=v
  run.summary['import/rows']=len(rows);run.summary['import/source_sha256']=h
  run.finish(exit_code=0);run=None
  assert sha(p)==h;phase='readback-'+arm
  api.flush();remote=api.run(ENTITY+'/'+PROJECT+'/'+rid);assert remote.state=='finished' and remote.config['trainer_state_sha256']==h and remote.group==ID
  read=list(remote.scan_history(keys=['train/global_step','train/loss'],page_size=1000));assert len(read)==len(rows)
  for a,b in zip(rows,read):assert a['step']==b['train/global_step'] and math.isclose(a['loss'],b['train/loss'],rel_tol=1e-12,abs_tol=1e-12)
  result={'at':at(),'arm':arm,'url':remote.url,'run_id':rid,'state':remote.state,'history_rows':len(read),'original_steps':22667,'source_sha256':h,'all_step_and_loss_readback_matches':True,'config':config}
  write(OUT/(arm+'-verified.json'),result);results.append(result);event({'arm':arm,'phase':'verified','run_id':rid,'rows':len(read)})
 write(OUT/'verification.json',{'at':at(),'status':'passed','runs':results,'import_mode':'posthoc_original_trainer_state','gpu_count':0});phase='completed';rc=0
except BaseException as e:
 write(OUT/'error-public.json',{'at':at(),'phase':phase,'error_class':type(e).__name__,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]})
finally:write(OUT/'completion.json',{'at':at(),'status':'passed' if rc==0 else 'failed','phase':phase,'exit_code':rc,'gpu_count':0})
raise SystemExit(rc)
