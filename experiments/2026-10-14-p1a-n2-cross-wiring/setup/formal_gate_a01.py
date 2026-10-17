"""Read-only formal admission checks over pinned public smoke receipts."""
import hashlib,json
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def check(setup):
 a=json.loads((Path(setup)/'formal-authorization-20261018-a01.json').read_text())
 assert a['formal_count']==4 and len(a['gates'])==4
 for pair in a['gates'].values():
  assert set(pair)=={'gpu','judge'}
  for gate in pair.values():
   p=Path(gate['path']);assert '.private.' not in str(p) and sha(p)==gate['sha256']
   d=json.loads(p.read_text());assert d['job_id']==gate['job_id'] and d['status']=='passed' and d['phase']=='completed' and d['exit_code']==0 and d['child_exit_code']==0
 for p,h in a['gate_public_sha256'].items():
  assert '.private.' not in p and sha(p)==h
 return a
