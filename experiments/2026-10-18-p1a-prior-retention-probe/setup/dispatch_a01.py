"""One-shot dependency release, with a fixed job whitelist and no retries."""
import pathlib,json,hashlib,subprocess,datetime,time,os,re,sys,traceback
os.umask(0o077);sys.dont_write_bytecode=True
setup=pathlib.Path(__file__).parent;plan=json.loads((setup/'dispatch-plan-a01.json').read_text());out=setup/'dispatch-a01';out.mkdir()
def at():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def stopcheck():
 if any(p.exists() for p in [setup/'STOP',setup.parent.parent/'STOP',out/'STOP']):raise RuntimeError('STOP requested')
 if time.monotonic()>deadline:raise TimeoutError('dependency wait expired')
def verify_files():
 for path,digest in plan['pins'].items():assert sha(setup/path)==digest
 for name in plan['names']:
  cfg=json.loads((setup/'configs'/(name+'.json')).read_text());assert cfg['head']==plan['head'] and cfg['pr']==plan['pr'] and cfg['kind']==plan['kind'] and cfg['gpus']==plan['gpus']
  assert subprocess.check_output(['git','-C',cfg['repo'],'rev-parse','HEAD'],text=True).strip()==plan['head']
  subprocess.run(['git','-C',cfg['repo'],'diff','--quiet','--exit-code','HEAD'],check=True,timeout=30)
  assert not subprocess.check_output(['git','-C',cfg['repo'],'ls-files','--others','--exclude-standard'],text=True).strip()
  for file,digest in cfg['sources'].items():assert sha(setup/file)==digest
  m=json.loads((setup/'manifests'/(name+'.yaml')).read_text());roles=m['jobDefVersion']['resource']['arnoldConfig']['roles'];assert len(roles)==1 and roles[0]['num']==1 and roles[0]['gpu']==plan['gpus']
def ready():
 pending=[];evidence={}
 fetch=setup/'input-fetch/completion.json'
 if not fetch.exists():pending.append('input-fetch')
 else:
  v=json.loads(fetch.read_text());assert v['status']=='passed' and v['exit_code']==0;evidence['input-fetch']=sha(fetch)
 for name in plan['parents']:
  p=setup/'jobs'/name/'worker';complete=p/'completion.json'
  if not complete.exists():pending.append(name);continue
  v=json.loads(complete.read_text());assert v['head']==plan['head'] and v['status']=='passed' and v['exit_code']==0 and v['child_exit_code']==0
  pre=json.loads((p/'worker-preflight.json').read_text());assert pre and all(r['ok'] for r in pre.values())
  hw=json.loads((p/'hardware.json').read_text());assert hw['status']=='passed'
  proof=p/plan['parent_proof'];v=json.loads(proof.read_text());assert v['status']=='passed'
  if plan['pr']==73:assert v['formal_allowed'] is True and v['training_steps']==4 and v['training_world_size']==8 and v['judge_passes']==1 and v['judge_images']==4 and v['coco_images']==4 and v['caption_images']==4
  evidence[name]={'completion':sha(complete),'proof':sha(proof),'preflight':sha(p/'worker-preflight.json')}
 return pending,evidence
phase='wait-dependencies';submitted=[];status='failed';deadline=time.monotonic()+plan['wait_seconds']
write(out/'invoked.json',{'at':at(),'plan_sha256':sha(setup/'dispatch-plan-a01.json'),'names':plan['names'],'parents':plan['parents'],'pid':os.getpid(),'new_jobs_only':True,'automatic_retries':0})
try:
 verify_files()
 while True:
  stopcheck();pending,evidence=ready()
  if not pending:break
  temporary=out/'progress.tmp';temporary.write_text(json.dumps({'at':at(),'phase':phase,'pending':pending}));os.replace(temporary,out/'progress.json');time.sleep(30)
 write(out/'gates-passed.json',{'at':at(),'evidence':evidence});verify_files();phase='submit'
 for name in plan['names']:
  stopcheck();cfgp=setup/'configs'/(name+'.json');cfg=json.loads(cfgp.read_text());man=setup/'manifests'/(name+'.yaml');control=pathlib.Path(cfg['control']);control.mkdir(parents=True,exist_ok=False)
  write(control/'submit-invoked.json',{'at':at(),'config_sha256':sha(cfgp),'manifest_sha256':sha(man)})
  try:r=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(man)],capture_output=True,text=True,timeout=180)
  except subprocess.TimeoutExpired:
   write(control/'submit-unknown.json',{'at':at(),'error_class':'TimeoutExpired','retry_allowed':False});raise
  ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',r.stdout+'\n'+r.stderr))
  if r.returncode!=0 or len(ids)!=1:
   write(control/'submit-unknown.json',{'at':at(),'exit_code':r.returncode,'distinct_job_ids':sorted(ids),'stdout_sha256':hashlib.sha256(r.stdout.encode()).hexdigest(),'stderr_sha256':hashlib.sha256(r.stderr.encode()).hexdigest(),'retry_allowed':False});raise RuntimeError('ambiguous submission')
  receipt={'at':at(),'name':name,'job_id':ids.pop(),'head':cfg['head'],'kind':cfg['kind'],'gpus':cfg['gpus'],'manifest_sha256':sha(man),'config_sha256':sha(cfgp),'exit_code':r.returncode}
  write(control/'submission.json',receipt);submitted.append(receipt)
  with (out/'submissions.jsonl').open('a') as f:f.write(json.dumps(receipt)+'\n')
 status='passed';phase='submitted'
except BaseException as e:
 write(out/'error-public.json',{'at':at(),'phase':phase,'error_class':type(e).__name__,'frames':[{'file':pathlib.Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]})
finally:write(out/'completion.json',{'at':at(),'status':status,'phase':phase,'submitted':submitted,'automatic_retries':0})
raise SystemExit(0 if status=='passed' else 2)
