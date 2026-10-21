"""Transfer only public closeout results over SSH stdin/base64 and verify original bytes."""
import base64
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

ID = '2026-10-18-p1a-prior-retention-probe'
ROOT = Path(__file__).resolve().parents[4]
EXP = ROOT / 'experiments' / ID
REMOTE = '/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-results-pr72-closeout-20261021-a01/experiments/' + ID
SHA = lambda b: hashlib.sha256(b).hexdigest()
code = '''import pathlib,base64,json,hashlib
root=pathlib.Path(REMOTE)
completion=json.loads((root/'setup/evidence/closeout-20261021-a01/completion.json').read_text())
assert completion['status']=='passed' and completion['probe_count']==32
for folder in ['results','setup/evidence/closeout-20261021-a01']:
 for p in sorted((root/folder).rglob('*')):
  if not p.is_file(): continue
  assert not p.is_symlink() and '.private.' not in p.name
  assert p.suffix in ['.json','.gz','.txt','.tsv']
  before=p.stat();b=p.read_bytes();after=p.stat()
  assert (before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
  print(json.dumps({'path':str(p.relative_to(root)),'source':str(p),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'base64':base64.b64encode(b).decode()}),flush=True)
'''.replace('REMOTE', repr(REMOTE))
r = subprocess.run(['ssh', '63662', 'python3', '-'], input=code.encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
files = []
for line in r.stdout.splitlines():
    x = json.loads(line)
    rel = Path(x['path'])
    assert not rel.is_absolute() and '..' not in rel.parts
    b = base64.b64decode(x.pop('base64'), validate=True)
    assert len(b) == x['bytes'] and SHA(b) == x['sha256']
    p = EXP / rel
    assert not p.exists(), 'do not overwrite prior transfers'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)
    assert SHA(p.read_bytes()) == x['sha256']
    files.append(x)
raw_count = raw_bytes = 0
for p in sorted((EXP / 'results').glob('*/collected.json')):
    manifest = json.loads(p.read_text())
    for filename, record in manifest['files'].items():
        b = (p.parent / filename).read_bytes()
        original = gzip.decompress(b) if filename.endswith('.gz') else b
        assert len(original) == record['bytes'] and SHA(original) == record['sha256']
        raw_count += 1
        raw_bytes += len(original)
assert len(list((EXP / 'results').glob('*/collected.json'))) == 33
assert raw_count == 193
receipt = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'status': 'passed', 'method': 'SSH stdin/base64; full stored and decompressed SHA256', 'files': files, 'transferred_files': len(files), 'stored_bytes': sum(x['bytes'] for x in files), 'original_result_files': raw_count, 'original_result_bytes': raw_bytes, 'NAS_originals_preserved': True}
(EXP / 'setup/evidence/closeout-20261021-a01/transfer-manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({k: v for k, v in receipt.items() if k != 'files'}, indent=2))
