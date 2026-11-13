"""The five and only five period-free SMA-65 directory copies in SMA-66."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538';HEAD65='16c9545e2cf2d8aaddb06c108df1efe47bf97608'
ID='2026-11-07-thesis-controls';ID65='2026-11-07-twopass-reader'
PATHS=[('n-twopass-s42-twopass','two_pass'),('n-twopass-sep-s42-twopass','two_pass'),('n-dist-s42','single'),('x-dist-s42','single'),('n-reader-sep-s42','single')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def checkpoints(root):
 root=Path(root)/'runs';specs={'n-twopass-s42-twopass':(ID65,'n-twopass'),'n-twopass-sep-s42-twopass':(ID65,'n-twopass-sep'),'n-dist-s42':('2026-10-24-route-selfdistill','n-dist'),'x-dist-s42':('2026-10-24-route-selfdistill','x-dist'),'n-reader-sep-s42':('2026-11-03-reader-variants','n-reader-sep')}
 return {label:str(root/e/arm/'0.6b/s42/cosine/checkpoint-22667') for label,(e,arm) in specs.items()}
def controls(root):
 from accepted65 import controls as accepted_controls
 return accepted_controls(root)
def dependency_paths(root):
 from accepted65 import dependency_paths as accepted_paths
 return accepted_paths(root)
def validate_dependencies(c):
 from accepted65 import validate_dependencies as accepted_dependencies
 reports=accepted_dependencies(c)
 assert set(reports)=={label for label,path in PATHS}
 for label,values in reports.items():
  for value in values:
   if 'likelihood_items' in value:
    assert value['likelihood_items']['imagenet100_zeroshot']==1000
    assert value['self_distill_path']==dict(PATHS)[label]
 return reports
def shape(c):
 assert c['arm']=='imagenet65' and c['kind']=='periodfree-imagenet65'
 assert [(r['label'],r['path']) for r in c['paths']]==PATHS
 assert (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'],c['images'])==(1,8,128000,21600,1000)
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/ID/'eval65'
 for r in c['paths']:
  assert r['source_eval']==str(Path(c['root'])/'runs'/ID65/'eval'/r['label'])
def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo']);shape(c)
 assert c['head']==HEAD and c['experiment']==ID and c['approval_id']==6718977979
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 validate_dependencies(c)
 from preserve_eval import validate_manifest
 for r in c['paths']:
  p=s/r['manifest'];assert sha(p)==r['manifest_sha256'];m=json.loads(p.read_text())
  assert m['checkpoint']==checkpoints(c['root'])[r['label']]
  cp=s/r['copy_manifest'];assert sha(cp)==r['copy_manifest_sha256'];copy=json.loads(cp.read_text());assert copy['source']==r['source_eval'];validate_manifest(copy)
