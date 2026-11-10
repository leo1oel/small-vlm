"""Only the three retained SMA66 checkpoint4 complete prescribed evaluations."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538';ID='2026-11-07-thesis-controls'
ARMS=['n-twopass-rsep','n-reader-joint','n-none-twopass']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo']);assert c['head']==HEAD and c['kind']=='smoke-evaluation' and c['arm'] in ARMS
 assert c['experiment']==ID and c['seed']==42 and c['approval_id']==6718977979
 assert (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'],c['limit'],c['passes'],c['eval_workers'])==(1,4,128000,14400,20,1,4)
 path='single' if c['arm']=='n-reader-joint' else 'two_pass'
 assert c['self_distill_path']==path and c['parts']==['scores','captions'] and c['formal_allowed'] is False
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 expected=Path(c['root'])/'setup'/ID/'a02-training/jobs'/('smoke-'+c['arm']+'-a02')/'worker'
 assert c['training_completion']==str(expected/'completion.json') and c['training_validation']==str(expected/(c['arm']+'-training-verification.json')) and c['training_gate']==str(expected/'training-gate.json')
 assert set(c['dependencies'])=={c['training_completion'],c['training_validation'],c['training_gate']}
 for p,h in c['dependencies'].items():assert sha(p)==h
 done=json.loads(Path(c['training_completion']).read_text());assert done['status']=='passed' and done['head']==HEAD and done['exit_code']==0 and done['passed_arms']==[c['arm']]
 trained=json.loads(Path(c['training_validation']).read_text());assert trained['status']=='passed' and trained['metrics_rows']==4
 gate=json.loads(Path(c['training_gate']).read_text());assert gate['status']=='passed' and gate['head']==HEAD and gate['arm']==c['arm'] and gate['train_steps']==gate['train_gpus']==4
 manifest=s/c['checkpoint_manifest'];assert sha(manifest)==c['checkpoint_manifest_sha256'];m=json.loads(manifest.read_text())
 cp=Path(c['root'])/'runs'/(ID+'-smoke-a02')/c['arm']/'0.6b/s42/cosine-smoke/checkpoint-4'
 assert m['checkpoint']==c['source_checkpoint']==str(cp)==gate['training_checkpoint']
 assert all(f['bytes']>0 and len(f['identity'])==5 for f in m['files'])
 final=json.loads((cp/'checkpoint_complete.json').read_text());assert final['global_step']==4 and final['world_size']==4
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/(ID+'-smoke-a03')/'eval'/c['arm']
 from processor_contract import validate
 validate(m,cp)
