"""One transaction for the fixed PR80/82 evaluation batch. No daemon or discovery."""
import datetime,fcntl,hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
TERMINAL={'finished','succeeded','success','failed','killed','cancelled','canceled','terminated'}
SUCCESS={'finished','succeeded','success'}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def atomic(p,v):
 p=Path(p);t=p.with_name(p.name+'.tmp-'+str(os.getpid()));write(t,v);os.replace(t,p)
def is_terminal(n):return str(n.get('arnold_trial_status','')).lower() in TERMINAL
def active_count(state,tasks,gpus):
 return sum(bool(state['tasks'].get(t['key'],{}).get('invoked')) and not state['tasks'][t['key']].get('terminal_established') for t in tasks if t['gpus']==gpus)
def verify_files(v):
 if isinstance(v,dict):
  if {'path','bytes','sha256'}<=v.keys():
   p=Path(v['path']);assert p.is_file() and p.stat().st_size==v['bytes'] and sha(p)==v['sha256'],'output identity mismatch'
  for x in v.values():verify_files(x)
 elif isinstance(v,list):
  for x in v:verify_files(x)
def native(job):
 r=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',job],capture_output=True,text=True,timeout=60)
 assert r.returncode==0,'native read failed'
 j=json.JSONDecoder().raw_decode(r.stdout.lstrip())[0]['job_run'];m=j.get('meta',{});m=json.loads(m) if isinstance(m,str) else m
 return {k:(j.get(k) if k=='status' else m.get(k,j.get(k))) for k in ['status','arnold_trial_status','arnold_trial_id']}
def terminal_gate(t,s):
 work=Path(t['control'])/'worker';p=work/'completion.json'
 if not p.exists():
  if str(s['native'].get('arnold_trial_status','')).lower() not in SUCCESS:s['attention']='native_failure_without_completion'
  elif (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(s['terminal_at'])).total_seconds()>300:s['attention']='native_terminal_without_completion'
  return
 done=read(p);s['completion']={'path':str(p),'sha256':sha(p),'data':done}
 if done.get('status')!='passed' or done.get('exit_code')!=0 or done.get('head')!=t['head']:s['attention']='worker_failure';return
 gpath=work/t['gate'];g=read(gpath)
 assert g['status']=='passed' and g['head']==t['head'] and g['arm']==t['arm']
 if t['kind']=='caption':assert g['caption_count']==300 and g['equivalence_passed'] and g['judge_inputs_ready']
 if t['kind']=='eval-unit':assert g['step']==t['step']
 if t['kind']=='judge':assert len(g['passes'])==3
 verify_files(g);s['gate']={'path':str(gpath),'sha256':sha(gpath),'data':g};s['passed']=True
def release(ledger,t,s):
 assert s['terminal_established'] and (s.get('worker_terminal') or (s.get('native_terminal') and is_terminal(s['native'])))
 p=Path(ledger)
 with p.with_suffix('.lock').open('a') as f:
  fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);v=read(p);r=v['reservations'][t['control']]
  assert v['gpu_cap']==8 and r['job_id']==s['submission']['job_id'] and r['config_sha256']==s['submission']['config_sha256']
  if r['state'] not in ['native-terminal','worker-terminal']:
   evidence=s['completion'] if s.get('worker_terminal') else s['native']
   r.update(state='worker-terminal' if s.get('worker_terminal') else 'native-terminal',terminal_at=s['terminal_at'],terminal_evidence=evidence,allocation_release_verified=False);atomic(p,v)
def summary(state,tasks):
 return {'at':now(),'gpu_active':active_count(state,tasks,1),'cpu_judge_active':active_count(state,tasks,0),'tasks':{k:{a:v.get(a) for a in ['invoked','submission','native','native_terminal','worker_terminal','terminal_established','completion','passed','attention']} for k,v in state['tasks'].items()}}
def run(planfile,action,key=None,attestation=None):
 plan=read(planfile);root=Path(plan['remote']);assert sha(Path(__file__))==plan['sources']['remote_queue.py']
 assert len(plan['tasks'])==39 and sum(t['kind']=='caption' for t in plan['tasks'])==0 and sum(t['kind']=='eval-unit' for t in plan['tasks'])==33 and sum(t['kind']=='judge' for t in plan['tasks'])==6
 assert not any(p.exists() for p in [root/'STOP',root.parents[1]/'STOP'])
 with (root/'transaction.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  sp=root/'state.json';state=read(sp) if sp.exists() else {'plan_sha256':sha(planfile),'tasks':{}}
  assert state['plan_sha256']==sha(planfile)
  if action=='observe':
   for t in plan['tasks']:
    s=state['tasks'].setdefault(t['key'],{});control=Path(t['control']);sub=control/'submission.json'
    if not sub.exists():
     if (control/'submit-invoked.json').exists():s.update(invoked=True,attention='submission_unknown')
     continue
    r=read(sub);assert r['head']==t['head'] and r['arm']==t['arm'] and r['gpus']==t['gpus']
    if t['kind']!='judge':assert r['config_sha256']==t['config_sha256'] and r['manifest_sha256']==t['manifest_sha256']
    s.update(invoked=True,submission=r)
    # Public completion is checked FIRST. Never query native after either terminal
    # source is established, including when an earlier observer already saw it.
    complete=control/'worker/completion.json'
    if complete.exists() and not s.get('worker_terminal'):
     done=read(complete);assert done['head']==t['head'] and done['status'] in ['passed','failed']
     s.update(worker_terminal=True,terminal_established=True,terminal_at=done['at'],completion={'path':str(complete),'sha256':sha(complete),'data':done})
     atomic(sp,state)
    if not s.get('terminal_established'):
     s['native']=native(r['job_id'])
     if is_terminal(s['native']):s.update(native_terminal=True,terminal_established=True,terminal_at=now())
     atomic(sp,state)
    if s.get('terminal_established'):
     if t['gpus']==1:release(plan['budget_ledger'],t,s)
     if not s.get('passed') and not s.get('attention'):terminal_gate(t,s)
    atomic(sp,state)
  elif action=='dispatch':
   assert attestation and attestation['status']=='unchanged-approved' and (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(attestation['at'])).total_seconds()<120
   assert not any(s.get('attention') for s in state['tasks'].values()),'previous failure requires diagnosis'
   t=next(t for t in plan['tasks'] if t['key']==key);assert t['kind']!='caption','initial jobs are already consumed'
   s=state['tasks'].setdefault(key,{});assert not s.get('invoked') and not Path(t['control']).exists(),'invocation is consumed'
   assert active_count(state,plan['tasks'],t['gpus'])<(8 if t['gpus']==1 else 2),'batch capacity exhausted'
   assert all(state['tasks'].get(dep,{}).get('passed') for dep in t.get('depends_on',[])),'dependency not passed'
   setup=Path(t['remote']);config=setup/'configs'/t['config'];manifest=setup/'manifests'/t['config'].replace('.json','.yaml')
   assert sha(manifest)==t['manifest_sha256']
   if t['kind']=='judge':
    template=setup/'templates'/t['template'];assert sha(template)==t['template_sha256'];c=read(template)
    c.update(caption_gate_sha256=sha(c['caption_gate']),caption_completion_sha256=sha(c['caption_completion']),captions_sha256=sha(c['captions']))
    assert not config.exists();write(config,c)
   else:assert sha(config)==t['config_sha256']
   write(root/'dispatch-evidence'/(key+'.json'),{'at':now(),'task':t,'github':attestation,'config_sha256':sha(config),'manifest_sha256':sha(manifest)})
   # Persist intent before crossing the scheduler boundary; any uncertainty stops.
   s.update(invoked=True,attention='submission_unknown');atomic(sp,state)
   r=subprocess.run(['/usr/bin/python3',str(setup/'submit.py'),str(config)],capture_output=True,text=True,timeout=240)
   if r.returncode!=0:raise RuntimeError('submission failed or unknown; reconcile without replay')
   sub=read(Path(t['control'])/'submission.json');assert sub['state']=='submitted' and sub['cli_exit_code']==0 and sub['config_sha256']==sha(config)
   s.update(submission=sub);s.pop('attention');atomic(sp,state)
  else:assert action=='status'
  result=summary(state,plan['tasks']);atomic(root/'latest.json',result);return result
if __name__=='__main__':
 os.umask(0o077)
 try:print(json.dumps(run(sys.argv[1],sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None,json.load(sys.stdin) if sys.argv[2]=='dispatch' else None)),flush=True)
 except BaseException as e:print(json.dumps({'status':'blocked','error_class':type(e).__name__,'errno':getattr(e,'errno',None),'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]}),flush=True);raise SystemExit(2)
