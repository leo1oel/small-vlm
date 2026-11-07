import hashlib,json,subprocess
from pathlib import Path,PurePosixPath
HEAD='16c9545e2cf2d8aaddb06c108df1efe47bf97608';ID='2026-11-07-twopass-reader'
LABELS=['n-twopass-s42-twopass','n-twopass-sep-s42-twopass','n-selfdistill-own-s42-twopass','n-dist-s42','x-dist-s42','n-reader-sep-s42']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def validate(c,s):
 s=Path(s);r=Path(c['repo'])
 assert c['head']==HEAD and c['experiment']==ID and c['approval_id']==6709766084 and c['kind']=='compare' and c['arm']=='compare'
 assert c['labels']==LABELS and (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'])==(0,8,64000,28800)
 assert Path(c['eval_root'])==Path(c['root'])/'runs'/ID/'eval' and Path(c['output'])==Path(c['root'])/'runs'/ID/'comparisons'
 assert subprocess.check_output(['git','-C',str(r),'rev-parse','HEAD'],text=True).strip()==HEAD and not subprocess.check_output(['git','-C',str(r),'status','--porcelain'],text=True).strip()
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(r/n)==h
 for p,h in c['dependencies'].items():assert sha(p)==h
 manifest=s/c['input_manifest'];assert sha(manifest)==c['input_manifest_sha256'];m=json.loads(manifest.read_text())
 assert m['labels']==LABELS and len({f['name'] for f in m['files']})==len(m['files'])
 for f in m['files']:
  n=PurePosixPath(f['name']);assert not n.is_absolute() and '..' not in n.parts and n.parts[0] in LABELS
  assert Path(f['source'])==Path(c['eval_root'])/n and f['bytes']<64*1024*1024
 return m
