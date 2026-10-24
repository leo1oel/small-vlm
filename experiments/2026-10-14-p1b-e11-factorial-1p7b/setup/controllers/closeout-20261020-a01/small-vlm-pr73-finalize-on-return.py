"""Finite one-shot archival finalizer. No native jobs, GPU work, training or judge calls."""
from pathlib import Path
import sys,os,json,time,datetime,subprocess,traceback,importlib.util,hashlib
sys.dont_write_bytecode=True;os.umask(0o077)
R=Path('/Users/bytedance/Desktop/code/pr-73');I='2026-10-14-p1b-e11-factorial-1p7b';B=R/'experiments'/I;E=B/'setup/evidence/closeout-20261020-a01';S=B/'setup/controllers/closeout-20261020-a01';CONTROL=Path('/tmp/small-vlm-pr73-finalizer-20261020-a01');CONFIG=Path('/tmp/small-vlm-pr73-finalizer-config-20261020-a01.json');ARMS=['n-none','n-dist','x-none','x-dist','x-sig']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(name,obj):
 p=CONTROL/name;q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2)+'\n');q.replace(p)
def cmd(args):
 p=subprocess.run(args,cwd=R,env={**os.environ,'VLM_RUNNER':'seed','PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True)
 if p.returncode:raise RuntimeError('command failed: '+Path(args[0]).name)
 return p.stdout
def ready(states):
 if any(v.get('completion',{}).get('status')=='failed' for v in states.values()):return 'failed'
 if set(states)==set(ARMS) and all(v.get('completion',{}).get('status')=='passed' and v['completion'].get('exit_code')==0 for v in states.values()):return 'ready'
 return 'pending'
def remote():
 code="""from pathlib import Path
import json,datetime
p=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-14-p1b-e11-factorial-1p7b/closeout-20261020-a01');out={}
for a in ['n-none','n-dist','x-none','x-dist','x-sig']:
 d=p/('return-'+a);r={}
 if (d/'completion.json').exists():r['completion']=json.loads((d/'completion.json').read_text())
 if (d/'error-public.json').exists():r['error_public']=json.loads((d/'error-public.json').read_text())
 if (d/'progress.jsonl').exists():
  lines=(d/'progress.jsonl').read_text().splitlines();events=[json.loads(x) for x in lines];v=[x for x in events if x.get('event')=='verified'];r['verified_files']=len(v);r['verified_bytes']=sum(x['bytes'] for x in v);r['last_event']=events[-1]
 out[a]=r
print(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'states':out}))
"""
 p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','63662','python3','-'],input=code,text=True,capture_output=True,timeout=55)
 if p.returncode:raise RuntimeError('public receipt SSH read failed')
 return json.loads(p.stdout)
def load_publisher():
 spec=importlib.util.spec_from_file_location('publisher',S/'small-vlm-pr73-publish-closeout.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def guard(config,pub):
 assert cmd(['git','rev-parse','HEAD']).strip()==config['expected_head'],'checkout head changed'
 assert pub.snapshot()==config['expected_snapshot'],'new PR activity requires review'
 changed=cmd(['git','status','--porcelain','--untracked-files=all']).splitlines();assert all(line[3:].startswith(pub.EXCLUDE) for line in changed),'checkout changed'
 for file,sha in config['controller_sha256'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==sha,'controller changed'
def main():
 CONTROL.mkdir();phase='initial-guards';rc=2
 try:
  config=json.loads(CONFIG.read_text());pub=load_publisher();guard(config,pub);write('invoked.json',{'at':now(),'pid':os.getpid(),'expected_head':config['expected_head'],'scope':'five existing CPU checkpoint returns only, then verified PR73 closeout','max_seconds':43200,'automation_unchanged':True,'scientific_runs':0})
  start=time.monotonic();phase='await-public-return-receipts';errors=0
  while True:
   if (CONTROL/'STOP').exists():raise RuntimeError('explicit STOP')
   try:obs=remote();errors=0
   except Exception:
    errors+=1;write('read-errors.json',{'at':now(),'consecutive_errors':errors})
    if errors>=2:raise
    time.sleep(60);continue
   state=ready(obs['states']);write('latest.json',{**obs,'readiness':state})
   if state=='failed':raise RuntimeError('checkpoint return failed; inspect public receipt')
   if state=='ready':break
   if time.monotonic()-start>43200:raise TimeoutError('bounded archival wait expired')
   for _ in range(5):
    if (CONTROL/'STOP').exists():raise RuntimeError('explicit STOP')
    time.sleep(60)
  phase='final-guards';guard(config,pub)
  phase='archive-verified-returns';cmd([sys.executable,str(S/'small-vlm-pr73-fetch-closeout-public.py'),'returns'])
  (E/'finalizer-readiness.json').write_text(json.dumps({'at':now(),'status':'passed','source_observation':obs,'no_new_compute':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
  phase='validate-final-artifacts';cmd([sys.executable,str(S/'small-vlm-pr73-validate-closeout.py'),'--final'])
  phase='final-results-write';cmd(['uv','run','--no-project','--with','pyyaml','python',str(S/'small-vlm-pr73-write-results-a01.py'),'final'])
  cmd(['uv','run','--no-project','--with','pyyaml','python','devtools/experiments.py','render']);cmd(['uv','run','--no-project','--with','pyyaml','python','devtools/experiments.py','check'])
  phase='publish-final-closeout';receipt=pub.publish('final',config['expected_head'],config['expected_snapshot']);write('publication.json',receipt);phase='completed';rc=0
 except BaseException as e:
  write('error-public.json',{'at':now(),'phase':phase,'error_class':type(e).__name__,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name}for f in traceback.extract_tb(e.__traceback__)]})
 finally:write('completion.json',{'at':now(),'status':'passed' if rc==0 else 'failed','phase':phase,'exit_code':rc})
 return rc
if __name__=='__main__':
 if sys.argv[1:]==['--check-readiness']:
  assert ready({})=='pending';assert ready({a:{'completion':{'status':'passed','exit_code':0}}for a in ARMS})=='ready';x={a:{'completion':{'status':'passed','exit_code':0}}for a in ARMS};x[ARMS[0]]={'completion':{'status':'failed','exit_code':2}};assert ready(x)=='failed';obs=remote();print(json.dumps({'test':'passed','readiness':ready(obs['states']),'no_mutations':True}));raise SystemExit(0)
 raise SystemExit(main())
