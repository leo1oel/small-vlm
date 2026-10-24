import json,pathlib,hashlib,subprocess,datetime,re,os
os.umask(0o077)
setup=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-18-p1a-prior-retention-probe/a01')
def at():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
assert not (setup/'STOP').exists()
write(setup/'submit-init-a01.invoked.json',{'at':at(),'scope':['init-n-dist-s42-a01','init-x-dist-s42-a01']})
for name in ['init-n-dist-s42-a01','init-x-dist-s42-a01']:
 cfgp=setup/'configs'/(name+'.json');cfg=json.loads(cfgp.read_text());man=setup/'manifests'/(name+'.yaml')
 assert cfg['head']=='aec74eead28ebb702aad60e6750a55fc8facfd64' and cfg['kind']=='init' and cfg['gpus']==1
 for file,digest in cfg['sources'].items():assert sha(setup/file)==digest
 assert subprocess.check_output(['git','-C',cfg['repo'],'rev-parse','HEAD'],text=True).strip()==cfg['head']
 control=pathlib.Path(cfg['control']);control.mkdir(parents=True,exist_ok=False)
 write(control/'submit-invoked.json',{'at':at(),'manifest_sha256':sha(man),'config_sha256':sha(cfgp)})
 try:
  r=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(man)],capture_output=True,text=True,timeout=180)
  ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',r.stdout+'\n'+r.stderr))
  if r.returncode!=0 or len(ids)!=1:
   write(control/'submit-unknown.json',{'at':at(),'exit_code':r.returncode,'distinct_job_ids':sorted(ids),'stdout_sha256':hashlib.sha256(r.stdout.encode()).hexdigest(),'stderr_sha256':hashlib.sha256(r.stderr.encode()).hexdigest()})
   raise RuntimeError('ambiguous submission; no retry')
  receipt={'at':at(),'name':name,'job_id':ids.pop(),'head':cfg['head'],'kind':cfg['kind'],'gpus':cfg['gpus'],'manifest_sha256':sha(man),'config_sha256':sha(cfgp),'exit_code':r.returncode}
  write(control/'submission.json',receipt);print(json.dumps(receipt),flush=True)
 except subprocess.TimeoutExpired:
  write(control/'submit-unknown.json',{'at':at(),'error_class':'TimeoutExpired','retry_allowed':False});raise
write(setup/'submit-init-a01.completed.json',{'at':at(),'status':'passed','submitted':2})
