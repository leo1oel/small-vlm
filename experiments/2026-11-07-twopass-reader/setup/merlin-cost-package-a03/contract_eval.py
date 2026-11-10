"""Fixed five-path cost protocol, after both completed SMA-65 formal arms."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='16c9545e2cf2d8aaddb06c108df1efe47bf97608';ID='2026-11-07-twopass-reader'
PATHS=[('x-dist','single'),('s-own-two-pass','two_pass'),('p-two-pass','two_pass'),('p+r-two-pass','two_pass'),('r-sep','single')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def shape(c):
 assert c['arm']=='inference-cost' and c['kind']=='inference-cost'
 assert [(r['label'],r['path']) for r in c['paths']]==PATHS
 assert (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'],c['images'])==(1,8,128000,21600,100)
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/ID/'cost-a03'
def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo']);shape(c)
 prior=json.loads((s/'prior-failure.json').read_text());previous=Path(prior['control'])/'worker';assert sha(previous/'completion.json')==prior['completion_sha256'] and sha(previous/'cost-exceptions.jsonl')==prior['exception_sha256'];failure=json.loads((previous/'completion.json').read_text());assert failure['status']=='failed' and failure['phase']=='inference-cost' and failure['child_exit_code']==1
 assert c['head']==HEAD and c['experiment']==ID and c['approval_id']==6709766084
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 for p,h in c['dependencies'].items():assert sha(p)==h
 assert set(c['training_completions'])=={'n-twopass','n-twopass-sep'}
 for arm,p in c['training_completions'].items():
  d=json.loads(Path(p).read_text());assert d['status']=='passed' and d['global_step']==22667 and d['arm']==arm and d['head']==HEAD
 for r in c['paths']:
  p=s/r['manifest'];assert sha(p)==r['manifest_sha256'];m=json.loads(p.read_text());assert m['checkpoint'].endswith('/checkpoint-22667')
