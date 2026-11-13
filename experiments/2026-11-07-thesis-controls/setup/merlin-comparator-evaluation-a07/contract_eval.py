"""Fixed scope for the three prescribed SMA-66 comparator rescoring jobs."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538'
ARMS={'n-reader-s42':'single','n-none-s42':'single','x-none-s42':'single'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def shape(c):
 assert c['head']==HEAD and c['kind']=='comparator' and c['arm'] in ARMS
 assert c['self_distill_path']=='single' and c['seed']==42 and c['parts']==['scores']
 assert (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'])==(1,8,128000,36000)
 assert c['approval_id']==6718977979 and c['experiment']=='2026-11-07-thesis-controls'
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/c['experiment']/'eval'/c['arm']
def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo'])
 shape(c)
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for n,h in c['sources'].items():assert sha(s/n)==h,'operational source changed'
 for n,h in c['code_sources'].items():assert sha(repo/n)==h,'approved source changed'
 manifest=s/c['checkpoint_manifest'];assert sha(manifest)==c['checkpoint_manifest_sha256']
 cp=json.loads(manifest.read_text());assert cp['checkpoint'].endswith('/checkpoint-22667')
 assert all(len(x['sha256'])==64 for x in cp['files'])
 accepted=json.loads((s/'accepted'/c['arm']/'checkpoints.json').read_text())
 assert cp['checkpoint']==str(Path(accepted['source'])/'checkpoint-22667')
 expected=accepted['checkpoints']['checkpoint-22667'];assert expected['optimizer'] is False
 assert {f['name'] for f in cp['files']}==set(expected['files'])
 for f in cp['files']:
  original=expected['files'][f['name']]
  assert (f['bytes'],f['sha256'])==(original['bytes'],original['sha256'])
