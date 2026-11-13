"""Fixed six-path cost protocol, after three SMA-66 arms and SMA-65 P+R."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538';ID='2026-11-07-thesis-controls'
PATHS=[('x-dist','single'),('p+r-two-pass','two_pass'),('p+sep-two-pass','two_pass'),('p-none-two-pass','two_pass'),('r-sep','single'),('r-joint','single')]
ARMS=['n-twopass-rsep','n-reader-joint','n-none-twopass']
HEAD65='16c9545e2cf2d8aaddb06c108df1efe47bf97608';ID65='2026-11-07-twopass-reader'
def checkpoint_targets(root):
 root=Path(root)/'runs'
 pairs={'x-dist':('2026-10-24-route-selfdistill','x-dist'),'p+r-two-pass':(ID65,'n-twopass-sep'),'p+sep-two-pass':(ID,'n-twopass-rsep'),'p-none-two-pass':(ID,'n-none-twopass'),'r-sep':('2026-11-03-reader-variants','n-reader-sep'),'r-joint':(ID,'n-reader-joint')}
 return {label:str(root/e/arm/'0.6b/s42/cosine/checkpoint-22667') for label,(e,arm) in pairs.items()}
def training_targets(root):
 root=Path(root);targets={arm:(root/'setup'/ID/'a05-formal/jobs'/('train-'+arm+'-a05')/'worker',HEAD) for arm in ARMS}
 targets['n-twopass-sep']=(root/'setup'/ID65/'a07-formal/jobs/train-n-twopass-sep-a07/worker',HEAD65)
 return targets
def validate_training(c):
 targets=training_targets(c['root']);assert set(c['training_completions'])==set(targets)
 expected=set()
 for arm,(worker,head) in targets.items():
  p=worker/'training-complete.json';assert c['training_completions'][arm]==str(p)
  expected|={str(worker/n) for n in ['completion.json','training-complete.json','checkpoint-inventory.json','train-'+arm+'-post-warmup-gate.json',arm+'-training-verification.json']}|{str(worker.parent/'submission.json')}
 assert set(c['dependencies'])==expected
 for p,h in c['dependencies'].items():assert sha(p)==h
 for arm,(worker,head) in targets.items():
  trained=json.loads((worker/'training-complete.json').read_text());done=json.loads((worker/'completion.json').read_text())
  assert trained['status']==done['status']=='passed' and done['exit_code']==0 and trained['head']==done['head']==head
  assert trained['global_step']==22667 and trained['train_gpus']==4 and trained['arm']==arm
  verified=json.loads((worker/(arm+'-training-verification.json')).read_text());assert verified['status']=='passed' and verified['metrics_rows']==22667
  guard=json.loads((worker/('train-'+arm+'-post-warmup-gate.json')).read_text());assert guard['status']=='passed' and guard['step']==880 and guard['window']==[681,880] and guard['median_window']==[700,880]
  inv=json.loads((worker/'checkpoint-inventory.json').read_text());assert inv['status']=='passed' and inv['optimizer_return'] is False and [x['step'] for x in inv['checkpoints']]==[1000,2500,5000,10000,22667]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def shape(c):
 assert c['arm']=='inference-cost' and c['kind']=='inference-cost'
 assert [(r['label'],r['path']) for r in c['paths']]==PATHS
 assert (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'],c['images'])==(1,8,128000,21600,100)
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/ID/'cost'
def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo']);shape(c)
 assert c['head']==HEAD and c['experiment']==ID and c['approval_id']==6718977979
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 validate_training(c)
 for r in c['paths']:
  p=s/r['manifest'];assert sha(p)==r['manifest_sha256'];m=json.loads(p.read_text());assert m['checkpoint']==checkpoint_targets(c['root'])[r['label']]
