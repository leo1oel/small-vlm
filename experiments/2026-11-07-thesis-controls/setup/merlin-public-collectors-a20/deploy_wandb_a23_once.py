"""Deploy and readback-validate the completed-formal W&B package, never submit it."""
import base64
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess

D = Path(__file__).resolve().parent
P = D/'wandb-a23'
preparation = json.loads((D/'wandb-a23-preparation.json').read_text())
files = []
for item in preparation['files']:
    data = (P/item['name']).read_bytes()
    assert len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256']
    files.append({**item, 'data': base64.b64encode(data).decode()})
source = r'''
import base64,datetime,hashlib,json,subprocess,sys
from pathlib import Path,PurePosixPath
x=json.loads(sys.stdin.read())
S=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-11-07-thesis-controls/a23-wandb')
R=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr102-approved-a01')
head='9acf895ea5568ef2976b2d59b98e28cb93f0d538'
assert x['target']==str(S) and x['head']==head
assert subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip()==head
assert not subprocess.check_output(['git','-C',str(R),'status','--porcelain'],text=True).strip()
assert not S.exists(),'deployment already exists; reconcile rather than replay'
S.mkdir(parents=True)
for item in x['files']:
    relative=PurePosixPath(item['name']);assert not relative.is_absolute() and '..' not in relative.parts
    data=base64.b64decode(item['data']);assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
    destination=S/relative;destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as handle:handle.write(data)
    assert destination.stat().st_size==item['bytes'] and hashlib.sha256(destination.read_bytes()).hexdigest()==item['sha256']
sys.dont_write_bytecode=True;sys.path.insert(0,str(S))
from submit import validate
config=S/'configs/upload-completed-formals-a23.json'
_,manifest=validate(config)
assert hashlib.sha256(config.read_bytes()).hexdigest()==x['config_sha256']
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==x['manifest_sha256']
assert not subprocess.check_output(['git','-C',str(R),'status','--porcelain'],text=True).strip()
receipt={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'deployed-validated-not-submitted',
         'head':head,'clean_scientific_checkout':True,'setup':str(S),'config_sha256':x['config_sha256'],
         'manifest_sha256':x['manifest_sha256'],'scheduler_calls':0,'upload_calls':0,'credential_reads':0,
         'files':[{k:v for k,v in item.items() if k!='data'} for item in x['files']]}
with (S/'deployment.json').open('x') as handle:json.dump(receipt,handle,indent=2);handle.write('\n')
print(json.dumps(receipt))
'''
with (D/'deploy-wandb-a23.invoked').open('x') as handle:
    handle.write(dt.datetime.now(dt.timezone.utc).isoformat()+'\n')
command = "python3 -u -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(source.encode()).decode()+"\"))'"
payload = {k: preparation[k] for k in ('head', 'config_sha256', 'manifest_sha256')}
payload.update(target=preparation['setup'], files=files)
result = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '63662', command],
                        input=json.dumps(payload), capture_output=True, text=True, timeout=240)
(D/'deploy-wandb-a23-transport.json').write_text(json.dumps({
    'exit_code': result.returncode, 'stderr_sha256': hashlib.sha256(result.stderr.encode()).hexdigest()})+'\n')
assert result.returncode == 0, 'Deployment outcome requires reconciliation; do not replay'
receipt = json.loads(result.stdout)
assert receipt['status'] == 'deployed-validated-not-submitted'
assert receipt['files'] == preparation['files']
assert receipt['config_sha256'] == preparation['config_sha256']
assert receipt['manifest_sha256'] == preparation['manifest_sha256']
with (D/'deployment-wandb-a23.json').open('x') as handle:
    json.dump(receipt, handle, indent=2); handle.write('\n')
print(json.dumps({k: v for k, v in receipt.items() if k != 'files'}))
