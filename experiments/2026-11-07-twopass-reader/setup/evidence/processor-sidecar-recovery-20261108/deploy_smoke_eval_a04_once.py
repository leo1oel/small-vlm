import base64,hashlib,json,subprocess
from pathlib import Path
D=Path(__file__).parent;S=D/'smoke-eval-package-a04';remote='/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-11-07-twopass-reader/a04-smoke-eval'
files=[]
for p in sorted(S.rglob('*')):
 if p.is_file() and '__pycache__' not in p.parts:
  b=p.read_bytes();files.append(dict(path=str(p.relative_to(S)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode()))
(D/'deploy-smoke-eval-a04.invoked').open('x').close()
src='''import sys,base64,json,hashlib
from pathlib import Path
x=json.load(sys.stdin);root=Path(x['root']);root.mkdir(parents=True,exist_ok=False)
for r in x['files']:
 p=root/r['path'];assert p.is_relative_to(root);p.parent.mkdir(parents=True,exist_ok=True);b=base64.b64decode(r['base64']);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256'];p.write_bytes(b)
for r in x['files']:assert hashlib.sha256((root/r['path']).read_bytes()).hexdigest()==r['sha256']
sys.dont_write_bytecode=True;sys.path.insert(0,str(root));from submit import validate
for p in sorted((root/'configs').glob('*.json')):validate(p)
print(json.dumps(dict(status='passed',root=str(root),files=[{k:v for k,v in r.items() if k!='base64'} for r in x['files']],config_preflights=2,scheduler_calls=0)))
'''
c="python3 -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
r=subprocess.run(['ssh','-T','-o','BatchMode=yes','63662',c],input=json.dumps(dict(root=remote,files=files)),capture_output=True,text=True,timeout=180)
(D/'smoke-eval-a04-deployment-transport.json').write_text(json.dumps(dict(exit_code=r.returncode,stderr_sha256=hashlib.sha256(r.stderr.encode()).hexdigest()))+'\n')
assert r.returncode==0,'deployment incomplete; reconcile exact paths, do not replay'
x=json.loads(r.stdout);(D/'smoke-eval-a04-deployment.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(dict(status=x['status'],files=len(x['files']),config_preflights=x['config_preflights'])))
