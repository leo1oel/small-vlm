"""Bounded recovery of missing evaluations only; never authorizes formal training."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='16c9545e2cf2d8aaddb06c108df1efe47bf97608';ID='2026-11-07-twopass-reader'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo']);assert c['head']==HEAD and c['kind']=='smoke-eval-recovery' and c['arm'] in ['n-twopass','n-twopass-sep']
 assert c['experiment']==ID and c['seed']==42 and c['approval_id']==6709766084
 assert (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'],c['limit'],c['passes'],c['eval_workers'])==(1,4,128000,14400,20,1,4)
 assert c['self_distill_path']=='two_pass' and c['parts']==['scores','captions'] and c['formal_allowed'] is False
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 for p,h in c['dependencies'].items():assert sha(p)==h
 done=json.loads(Path(c['prior_completion']).read_text());assert done['status']=='failed' and done['head']==HEAD and done['phase']=='tier-a-scores-'+c['arm']
 trained=json.loads(Path(c['training_validation']).read_text());assert trained['status']=='passed' and trained['metrics_rows']==4
 manifest=s/c['checkpoint_manifest'];assert sha(manifest)==c['checkpoint_manifest_sha256'];m=json.loads(manifest.read_text())
 cp=Path(c['root'])/'runs'/(ID+'-smoke-a02')/c['arm']/'0.6b/s42/cosine-smoke/checkpoint-4'
 assert m['checkpoint']==c['source_checkpoint']==str(cp) and all(len(f['sha256'])==64 for f in m['files'])
 final=json.loads((cp/'checkpoint_complete.json').read_text());assert final['global_step']==4 and final['world_size']==4
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/(ID+'-smoke-a04')/'eval'/c['arm']

 assert sha(c['recovery_completion'])==c['dependencies'][c['recovery_completion']]
 recovery=json.loads(Path(c['recovery_completion']).read_text());assert recovery['status']=='failed' and recovery['head']==HEAD and recovery['phase']=='tier-a-scores' and recovery['arm']==c['arm']
 errors=[json.loads(l) for l in Path(c['recovery_exceptions']).read_text().splitlines()]
 assert errors and errors[-1]['error_class']=='RuntimeError' and 'ValueError' in errors[-1]['nested_error_classes']
 assert errors[-1]['frames'][-1]['file']=='image_processing_auto.py'
 from processor_contract import validate
 validate(m,cp)
