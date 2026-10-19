import pathlib,json,hashlib,datetime
B=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');C=B/'small-vlm-seed/setup/2026-10-14-p1a-e11-factorial-0p6b/a03'
rows=[]
for arm,seed,pid in [('n-none',42,818122),('n-none',43,818139),('x-sig',42,832447),('x-none',42,832467),('x-sig',43,850089),('x-dist',43,851529)]:
 name=f'{arm}-s{seed}';d={'name':name,'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cpu_pid':pid,'cpu_alive':(pathlib.Path('/proc')/str(pid)).exists()}
 for folder,names in [(C/f'closeout-{name}-a01',['training-verification.json','collect.completed.json','return-verified.json','completion.json']),(C/f'tier-a-submit-{name}-a01',['invoked.json','readiness.json','completion.json'])]:
  for n in names:
   p=folder/n;k=folder.name+'/'+n;d[k]={'exists':p.exists()}
   if p.exists():
    b=p.read_bytes();v=json.loads(b);d[k].update(sha256=hashlib.sha256(b).hexdigest(),data={x:v[x] for x in ['status','exit_code','error_class','files','bytes','count','submitted_count','submissions','training_verification_sha256','collect_receipt_sha256'] if x in v})
 d['eval_submission_receipts']=[]
 for step,part in [(22667,'scores'),(22667,'captions'),(1000,'milestone'),(2500,'milestone'),(5000,'milestone'),(10000,'milestone')]:
  p=C/'tier-a-a01'/f'{name}-{step}-{part}-a01/submission.json'
  if p.exists():
   b=p.read_bytes();v=json.loads(b);d['eval_submission_receipts'].append({'sha256':hashlib.sha256(b).hexdigest(),**{k:v[k] for k in ['attempt','job_id','status','step','part','exit_code'] if k in v}})
 rows.append(d)
print(json.dumps({'posttrain':rows}))
