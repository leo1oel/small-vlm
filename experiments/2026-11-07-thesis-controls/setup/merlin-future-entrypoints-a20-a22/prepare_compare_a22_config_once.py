"""Prepare only the single CPU comparison after all eleven complete final arm-paths."""
import base64
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

D = Path(__file__).parent; P = D / 'compare-a22'; Q = D / 'anchor-package-a01'
dep = json.loads((D / 'deployment-compare-a22.json').read_text()); S = Path(dep['setup'])
base = json.loads((Q / 'configs/anchor-n-twopass-a01.json').read_text())
labels66 = ['n-twopass-rsep-s42-twopass', 'n-reader-joint-s42', 'n-none-twopass-s42-twopass', 'n-reader-s42', 'n-none-s42', 'x-none-s42']
labels65 = ['n-twopass-s42-twopass', 'n-twopass-sep-s42-twopass', 'n-dist-s42', 'x-dist-s42', 'n-reader-sep-s42']
output = Path(base['root']) / 'runs' / base['experiment']; stem = 'compare-a22'
c = dict(head=base['head'], experiment=base['experiment'], approval_id=6718977979, kind='compare', arm='compare',
         labels=labels66 + labels65, gpus=0, cpus=8, memory_mib=64000, timeout_seconds=28800,
         root=base['root'], repo=base['repo'], control=str(S / 'jobs' / stem),
         eval_roots={name: str(output / name) for name in ('eval', 'eval65')}, output=str(output / 'comparisons'),
         judge_protocol={'passes':1,'selected_pass':1,'owner_comment':6759855593}, sources={f['name']: f['sha256'] for f in dep['files']}, code_sources=dict(base['code_sources']))
for name in ['devtools/eval_stats.py', 'experiments/' + c['experiment'] + '/compare.sh', 'experiments/' + c['experiment'] + '/readout.py']:
    c['code_sources'][name] = hashlib.sha256(subprocess.check_output(['git', 'show', c['head'] + ':' + name], cwd=D / 'pr-102')).hexdigest()
m = json.loads((Q / 'manifests/anchor-n-twopass-a01.yaml').read_text())
m['caption'] = m['jobDefVersion']['name'] = 's66_compare_a22'
role = m['jobDefVersion']['resource']['arnoldConfig']['roles'][0]
role.update(gpu=0, cpu=8, memory=64000); role.pop('gpuv', None)
m['jobRunParams']['entrypointFullScript'] = 'set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 28800s /usr/bin/python3 ' + str(S / 'bootstrap.py') + ' ' + str(S / 'configs' / (stem + '.json')) + '\n'

source = r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);c=x['config'];S=Path(x['setup']);sys.dont_write_bytecode=True;sys.path.insert(0,str(S))
from contract import LABELS66,LABELS65,controls,dependency_paths,sha,validate_dependencies,validate_manifest,shape
from ranged_copy import stamp
from submit import validate
shape(c);c['dependencies']={str(p):sha(p) for p in dependency_paths(c['root'])}
reports=validate_dependencies(c);inputs=[]
for label in LABELS66+LABELS65:
 group='eval' if label in LABELS66 else 'eval65';E=Path(c['eval_roots'][group])/label;entries={}
 if label in LABELS66:
  for index,v in enumerate(reports[label]):
   for row in v['files']:
    p=Path(row['path'])
    if index==0 and label in LABELS66[:3] and p==E/'tier_a.json':continue
    key=str(p)
    if key in entries:assert entries[key]==row['sha256']
    entries[key]=row['sha256']
 else:
  assert E.is_dir() and not E.is_symlink()
  for p in sorted(E.rglob('*')):
   assert not p.is_symlink()
   if not p.is_file():continue
   rel=p.relative_to(E);assert all(not n.startswith('.') and 'private' not in n.lower() for n in rel.parts)
   assert p.stat().st_size<=128*(1<<20)
   before=stamp(p);entries[str(p)]=sha(p);assert stamp(p)==before
 for path,digest in sorted(entries.items()):
  p=Path(path);rel=p.relative_to(E);assert all(not n.startswith('.') and 'private' not in n.lower() for n in rel.parts)
  if any(n.startswith('pass-') and n!='pass-1' for n in rel.parts):continue
  assert p.is_file() and not p.is_symlink();before=stamp(p);assert before[2]<=128*(1<<20)
  assert sha(p)==digest and stamp(p)==before
  inputs.append(dict(label=label,name=group+'/'+label+'/'+rel.as_posix(),source=str(p),bytes=before[2],sha256=digest,source_stat=before))
manifest=dict(labels=c['labels'],files=inputs);validate_manifest(c,manifest)
b=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode();c['input_manifest']='inputs/evaluations.json';c['input_manifest_sha256']=hashlib.sha256(b).hexdigest();files=[('inputs/evaluations.json',b)]
for name,value in [('configs/compare-a22.json',c),('manifests/compare-a22.yaml',x['manifest'])]:files.append((name,(json.dumps(value,indent=2,sort_keys=True)+'\n').encode()))
assert all(not (S/n).exists() for n,b in files)
for n,b in files:
 p=S/n;p.parent.mkdir(exist_ok=True)
 with p.open('xb') as f:f.write(b)
validate(S/'configs/compare-a22.json')
print(json.dumps(dict(status='fresh-validated-not-submitted',files=[dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()) for n,b in files])))
'''
with (D / 'prepare-compare-a22.invoked').open('x') as f:
    f.write(datetime.datetime.now(datetime.timezone.utc).isoformat() + '\n')
cmd = "python3 -c 'import base64;exec(base64.b64decode(\"" + base64.b64encode(source.encode()).decode() + "\"))'"
p = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '63662', cmd],
                   input=json.dumps(dict(config=c, manifest=m, setup=str(S))), capture_output=True, text=True, timeout=240)
assert p.returncode == 0, 'preparation incomplete; reconcile without replay'
x = json.loads(p.stdout)
for row in x['files']:
    b = base64.b64decode(row.pop('data')); assert len(b) == row['bytes'] and hashlib.sha256(b).hexdigest() == row['sha256']
    target = P / row['name']; target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as out: out.write(b)
(D / 'compare-a22-config.json').write_text(json.dumps(x, indent=2) + '\n')
print(json.dumps(dict(status=x['status'], files=len(x['files']))))
