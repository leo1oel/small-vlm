"""One-shot zero-GPU prescribed one-pass final judge; never replay a consumed config."""
import datetime,hashlib,json,re,subprocess,sys
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2);f.write('\n');f.flush()
def validate(path):
 path=Path(path);S=path.parent.parent;c=json.loads(path.read_text());R=Path(c['repo']);control=Path(c['control'])
 assert c['head']=='9acf895ea5568ef2976b2d59b98e28cb93f0d538' and c['kind']=='tier-a-judge' and c['owner_comment']==6759855593
 assert c['arm'] in ['n-twopass-rsep-s42-twopass','n-reader-joint-s42','n-none-twopass-s42-twopass'] and c['gpus']==0 and c['passes']==1 and c['limit']==0
 assert control==S/'jobs'/path.stem and not control.exists() and not (Path(c['eval_dir'])/'judge').exists()
 assert subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True,timeout=30).strip()==c['head']
 assert not subprocess.check_output(['git','-C',str(R),'status','--porcelain'],text=True,timeout=60).strip()
 for n,h in c['sources'].items():assert sha(S/n)==h
 for n,h in c['code_sources'].items():assert sha(R/n)==h
 for n,h in c['dependencies'].items():assert sha(n)==h
 d=json.loads(Path(c['gpu_completion']).read_text());assert d['status']=='passed' and d['exit_code']==0 and d['head']==c['head']
 d=json.loads(Path(c['evaluation_validation']).read_text());assert d['status']=='passed' and d.get('caption_count',d.get('captions'))==300 and d['self_distill_path']==('single' if c['arm']=='n-reader-joint-s42' else 'two_pass')
 for r in d['files']:assert sha(r['path'])==r['sha256']
 m=S/'manifests'/(path.stem+'.yaml');manifest=json.loads(m.read_text());roles=manifest['jobDefVersion']['resource']['arnoldConfig']['roles']
 assert len(roles)==1 and (roles[0]['num'],roles[0]['gpu'],roles[0]['cpu'],roles[0]['memory'])==(1,0,4,32000)
 expected='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 43200s /usr/bin/python3 '+str(S/'worker.py')+' '+str(path)+'\n'
 assert manifest['jobRunParams']['entrypointFullScript']==expected
 return c,m

def submit(path):
 c,m=validate(path);control=Path(c['control']);control.mkdir(parents=True,exist_ok=False)
 write(control/'submit-invoked.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),config_sha256=sha(path),manifest_sha256=sha(m)))
 try:r=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(m)],capture_output=True,text=True,timeout=180)
 except BaseException as e:
  write(control/'submission-unknown.json',dict(error_class=type(e).__name__));raise RuntimeError('reconcile; never replay') from None
 raw=r.stdout+r.stderr;ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw))
 if len(ids)!=1:
  write(control/'submission-unknown.json',dict(exit_code=r.returncode,candidate_ids=sorted(ids),output_sha256=hashlib.sha256(raw.encode()).hexdigest()));raise RuntimeError('reconcile; never replay')
 x=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=ids.pop(),cli_exit_code=r.returncode,config_sha256=sha(path),manifest_sha256=sha(m),head=c['head'],kind=c['kind'],arm=c['arm'],gpus=0,cpus=4)
 write(control/'submission.json',x);print(json.dumps(x),flush=True);return x
if __name__=='__main__':submit(sys.argv[1])
