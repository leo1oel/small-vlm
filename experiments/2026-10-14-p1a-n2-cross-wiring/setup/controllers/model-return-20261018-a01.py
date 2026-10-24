"""Once-only original PR51 train collection and checkpoint return; no GPU or judge calls."""
import datetime,gzip,hashlib,json,os,shlex,shutil,subprocess,sys,time
from pathlib import Path
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');ROOT=B/'small-vlm-seed';ID='2026-10-14-p1a-n2-cross-wiring';CORE='579e71c75ebfce3601e2cf2353458844e201b165';HEAD='0f1a09fc57515f754279a09b8583c5340467aa02';SOURCE=B/'small-vlm-launch-pr51-formal-judge-20261018-a01';S=SOURCE/'experiments'/ID/'setup';OUT=ROOT/'setup'/ID/'a01/model-return-20261018-a01';DEST=B/'small-vlm-results-pr51-model-return-20261018-a01';PY='/tmp/small-vlm-seed-runtime/venvs/small-vlm/bin/python'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def stop():assert not any(p.exists() for p in (ROOT/'setup/STOP',OUT.parent.parent/'STOP',OUT.parent/'STOP',OUT/'STOP'))
def freeze():
 g=['git','-C',str(SOURCE)];assert subprocess.check_output(g+['rev-parse','HEAD'],text=True).strip()==HEAD;assert not subprocess.check_output(g+['status','--porcelain','--untracked-files=all'],text=True).strip()
 subprocess.run(g+['diff','--quiet','--exit-code',CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md',':!devtools/eval_capeval_judge.py',':!tests/test_capeval_judge_retry.py'],check=True)
 for n,h in {'devtools/eval_capeval_judge.py':'072ec51291c08d4555734bbaba1ab82eea7fc9543cb10e758d479c123e6e56f7','tests/test_capeval_judge_retry.py':'aab90d3b46695659b83c003d976391caa9e2c034fbce55ce10874eeb6f5d20af'}.items():assert sha(SOURCE/n)==h
def validate():
 stop();freeze();assert not OUT.exists() and not DEST.exists();p=read(S/'formal-eval-inputs-a01.json');assert len(p['parents'])==4
 for name,r in p['parents'].items():
  assert sha(r['completion_path'])==r['completion_sha256'];c=read(r['completion_path']);assert c['status']=='passed' and c['phase']=='completed' and c['exit_code']==c['child_exit_code']==0
  assert set(r['checkpoints'])=={'500','1000','2000'}
  for step,v in r['checkpoints'].items():
   cp=Path(v['path']);st=(cp/'model.safetensors').stat();assert st.st_size==v['model_bytes'] and st.st_mtime_ns==v['model_mtime_ns']
   for n,f in v['small_files'].items():assert sha(cp/n)==f['sha256']
   assert read(cp/'checkpoint_complete.json')=={'global_step':int(step),'world_size':4}
 token=ROOT/'private/runners-token';assert token.is_file() and token.stat().st_mode&0o777==0o600
 sys.path.insert(0,str(SOURCE/'devtools'));from checkpoint_return import spec_request
 assert spec_request(SOURCE,ID)==([500,1000],False)
 return p['parents']
def main():
 os.umask(0o077);parents=validate();OUT.mkdir();DEST.mkdir();write(OUT/'invoked.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'controller_sha256':sha(__file__),'source':str(SOURCE),'head':HEAD,'names':list(parents),'checkpoints':[500,1000,2000],'optimizer_returned':False,'gpu_calls':0,'judge_calls':0});name=None;phase='prepare'
 from checkpoint_return import files_to_upload,blob_prefix
 from experiments import collect,result_files
 try:
  for name,r in parents.items():
   stop();phase='clone';repo=DEST/name;run=Path(r['checkpoints']['2000']['path']).parent;out=OUT/name;out.mkdir()
   with (out/'clone.private.log').open('x') as log:
    subprocess.run(['git','clone','--no-hardlinks','--no-checkout',str(SOURCE),str(repo)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(['git','-C',str(repo),'checkout','--detach',HEAD],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
   (repo/'.venv').symlink_to('/tmp/small-vlm-seed-runtime/venvs/small-vlm');inventory={};phase='inventory'
   for step,cpinfo in sorted(r['checkpoints'].items(),key=lambda x:int(x[0])):
    stop();cp=Path(cpinfo['path']);files={}
    for p in files_to_upload(cp,False):
     st=p.stat();h=sha(p);end=p.stat();assert (st.st_size,st.st_mtime_ns)==(end.st_size,end.st_mtime_ns)
     if p.name=='model.safetensors':assert h==cpinfo['model_sha256'] and st.st_size==cpinfo['model_bytes']
     files[p.name]={'sha256':h,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
    inventory[cp.name]=files;write(out/(cp.name+'-inventory.json'),files)
   write(out/'inventory.json',{'status':'passed','checkpoints':inventory,'full_state_presence_verified':True,'full_state_bytes_hashed':False,'optimizer_returned':False,'files':sum(len(f) for f in inventory.values()),'bytes':sum(x['bytes'] for f in inventory.values() for x in f.values())})
   phase='collect';assert all('.private.' not in str(p) for p in result_files(run));paths=collect(repo,ID,name,run,into='train');target=repo/'experiments'/ID/'results'/name
   write(out/'collect.json',{'status':'passed','files':{p:{'bytes':(repo/p).stat().st_size,'sha256':sha(repo/p)} for p in paths}})
   phase='return';args=[PY,'devtools/checkpoint_return.py','upload',ID,name,str(run)];env={**os.environ,'VLM_CLUSTER':'merlin','VLM_RUNNER':'seed','REPO':str(repo),'VLM_OP':str(ROOT/'runtime/op-2.41.0'),'VLM_OP_TOKEN_FILE':str(ROOT/'private/runners-token'),'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(repo/'src')+':'+str(repo/'devtools')}
   write(out/'return-started.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':args})
   with (out/'return.private.log').open('x') as log:
    ret=subprocess.run(['bash','-c','source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN && exec '+shlex.join(args)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=14400)
   assert ret.returncode==0;record=read(target/'checkpoints.json');assert record['runner']=='seed' and record['experiment']==ID and record['run']==name and set(record['checkpoints'])==set(inventory)
   for cp,fs in inventory.items():
    a=record['checkpoints'][cp];assert a['optimizer'] is False and set(a['files'])==set(fs)
    for n,f in fs.items():
     v=a['files'][n];st=(run/cp/n).stat();assert v['bytes']==f['bytes']==st.st_size and v['sha256']==f['sha256'] and st.st_mtime_ns==f['mtime_ns'] and v['blob']==blob_prefix('seed',ID,name)+'/'+cp+'/'+n
   freeze();write(out/'completion.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','exit_code':0,'record_path':str(target/'checkpoints.json'),'record_sha256':sha(target/'checkpoints.json'),'collect_manifest_sha256':sha(target/'train/collected.json'),'all_original_azure_readbacks_verified':True,'files':sum(len(f) for f in inventory.values()),'bytes':sum(x['bytes'] for f in inventory.values() for x in f.values())})
  write(OUT/'completion.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','exit_code':0,'runs':4,'gpu_calls':0,'judge_calls':0})
 except BaseException as e:
  tb=e.__traceback__
  while tb and tb.tb_next:tb=tb.tb_next
  write(OUT/'completion.json',{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'failed','phase':phase,'name':name,'error_class':type(e).__name__,'location':{'file':Path(tb.tb_frame.f_code.co_filename).name,'line':tb.tb_lineno} if tb else None});raise
if __name__=='__main__':
 if sys.argv[1:]==['--validate']:validate();print(json.dumps({'status':'passed','mode':'readonly_unconsumed'}))
 else:main()
