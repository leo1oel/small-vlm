"""One-shot public-input preparation, using only the approved checkout's fetcher."""
import os,sys,subprocess,json,pathlib,datetime,hashlib,shlex
os.umask(0o077)
pr=int(sys.argv[1]); root=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
repo=pathlib.Path(os.environ['REPO']); work=pathlib.Path(sys.argv[2]); work.mkdir(parents=True,exist_ok=True)
def write(name,data):
 with (work/name).open('x') as f: json.dump(data,f,indent=2);f.write('\n')
def at():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
write('invoked.json',{'at':at(),'pr':pr,'head':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()})
phase='azure-fetch'; result={'at':at(),'pr':pr}; code=1
try:
 env={**os.environ,'VLM_RUNNER':'seed','VLM_CLUSTER':'merlin','VLM_OP':str(root/'runtime/op-2.41.0'),'VLM_OP_TOKEN_FILE':str(root/'private/runners-token'),'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(repo/'src')+':'+str(repo/'devtools')}
 cmd='source "$REPO/devtools/cluster_env.sh"\nvlm_load_secrets AZURE_SAS_TOKEN >/dev/null 2>&1\nexec "$VLM_VENV/bin/python" "$REPO/devtools/fetch_azure_assets.py" --only '+('imagenet100' if pr==72 else 'checkpoint-1.7b')
 with (work/'azure.private.log').open('x') as log:
  r=subprocess.run(['bash','-eu','-c',cmd],env=env,cwd=repo,stdout=log,stderr=subprocess.STDOUT,timeout=14400)
 result['azure_exit']=r.returncode
 if r.returncode:raise RuntimeError('azure-fetch-exit')
 write('azure-completed.json',{'at':at(),'status':'passed','exit_code':0})
 if pr==73:
  phase='qwen-hf-fetch'
  from huggingface_hub import snapshot_download,HfApi
  model='Qwen/Qwen3-1.7B'; revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
  # Public pinned snapshot; no token is needed or read.
  snap=pathlib.Path(snapshot_download(model,revision=revision,cache_dir=str(root/'hf/hub'),token=False,max_workers=1))
  api=HfApi(token=False); info=api.model_info(model,revision=revision,files_metadata=True)
  assert info.sha==revision
  rows=[]
  for f in info.siblings:
   p=snap/f.rfilename
   if p.is_file():
    digest=sha(p)
    if f.lfs: assert digest==f.lfs.sha256
    rows.append({'path':str(p),'bytes':p.stat().st_size,'sha256':digest,'lfs_checked':bool(f.lfs)})
  refs=snap.parent.parent/'refs'; refs.mkdir(exist_ok=True); (refs/'main').write_text(revision)
  write('qwen-verified.json',{'at':at(),'model':model,'revision':revision,'files':rows})
 result.update(status='passed',phase='completed');code=0
except BaseException as e:result.update(status='failed',phase=phase,error_class=type(e).__name__)
result.update(at=at(),exit_code=code);write('completion.json',result)
raise SystemExit(code)
