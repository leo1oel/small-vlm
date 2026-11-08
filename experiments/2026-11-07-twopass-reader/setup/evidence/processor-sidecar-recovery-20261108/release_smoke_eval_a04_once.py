import base64,datetime,hashlib,json,subprocess
from pathlib import Path
D=Path(__file__).parent;S=D/'smoke-eval-package-a04';remote='/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-11-07-twopass-reader/a04-smoke-eval'
def api(path,pages=False):
 r=subprocess.run(['gh','api']+(['--paginate','--slurp'] if pages else [])+['repos/leo1oel/small-vlm/'+path],capture_output=True,text=True,check=True,timeout=60);x=json.loads(r.stdout);return [r for p in x for r in p] if pages else x
f={'pr':api('pulls/101'),'comments':api('issues/101/comments',True),'reviews':api('pulls/101/reviews',True),'reviewcomments':api('pulls/101/comments',True)}
(D/'feedback-smoke-a04-release-pr101.json').write_text(json.dumps(f,indent=2)+'\n')
assert f['pr']['head']['sha']=='16c9545e2cf2d8aaddb06c108df1efe47bf97608' and f['comments'][-1]['id']==6718356688 and not f['reviews'] and not f['reviewcomments'],'read new feedback before action'
assert json.loads((D/'smoke-eval-a04-deployment.json').read_text())['status']=='passed'
rows=[]
for arm in ['n-twopass','n-twopass-sep']:
 stem='smoke-eval-'+arm+'-a04';c=S/'configs'/(stem+'.json');m=S/'manifests'/(stem+'.yaml')
 marker=D/(stem+'.invoked');marker.open('x').close()
 cmd='/usr/bin/python3 '+remote+'/submit.py '+remote+'/configs/'+c.name
 r=subprocess.run(['ssh','-T','-o','BatchMode=yes','63662',cmd],capture_output=True,text=True,timeout=240)
 (D/(stem+'-transport.json')).write_text(json.dumps(dict(exit_code=r.returncode,stderr_sha256=hashlib.sha256(r.stderr.encode()).hexdigest()))+'\n')
 assert r.returncode==0,'uncertain submit: reconcile; never replay'
 receipt=json.loads(r.stdout);assert receipt['config_sha256']==hashlib.sha256(c.read_bytes()).hexdigest() and receipt['manifest_sha256']==hashlib.sha256(m.read_bytes()).hexdigest()
 (D/(stem+'-submission.json')).write_text(json.dumps(receipt,indent=2)+'\n');rows.append(dict(status='submitted',stem=stem,arm=arm,receipt=receipt));(D/'smoke-eval-a04-submissions.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows[-1]),flush=True)
