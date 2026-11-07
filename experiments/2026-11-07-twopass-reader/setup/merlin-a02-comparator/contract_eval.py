"""Fixed scope for the four prescribed SMA-65 comparator rescoring jobs."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='16c9545e2cf2d8aaddb06c108df1efe47bf97608'
ARMS={'n-dist-s42':'single','x-dist-s42':'single','n-reader-sep-s42':'single','n-selfdistill-own-s42-twopass':'two_pass'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo'])
 assert c['head']==HEAD and c['kind']=='comparator' and c['arm'] in ARMS
 assert c['self_distill_path']==ARMS[c['arm']] and c['seed']==42
 assert c['parts']==(['scores','captions'] if c['self_distill_path']=='two_pass' else ['scores'])
 assert (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'])==(1,8,128000,36000)
 assert c['approval_id']==6709766084 and c['experiment']=='2026-11-07-twopass-reader'
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for n,h in c['sources'].items():assert sha(s/n)==h,'operational source changed'
 for n,h in c['code_sources'].items():assert sha(repo/n)==h,'approved source changed'
 manifest=s/c['checkpoint_manifest'];assert sha(manifest)==c['checkpoint_manifest_sha256']
 cp=json.loads(manifest.read_text());assert cp['checkpoint'].endswith('/checkpoint-22667')
 assert all(len(x['sha256'])==64 for x in cp['files'])
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/c['experiment']/'eval'/c['arm']
