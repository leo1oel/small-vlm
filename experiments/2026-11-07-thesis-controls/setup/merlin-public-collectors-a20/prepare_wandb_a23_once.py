"""Prepare the prescribed completed-formal W&B closeout, without uploading or submitting."""
from pathlib import Path
import datetime
import hashlib
import json
import re
import subprocess
import sys

D = Path(__file__).parent
OLD = Path('/tmp/small-vlm-sma65-20261108/a01/wandb-package-a01')
P = D / 'wandb-a23'
E = '2026-11-07-thesis-controls'
HEAD = '9acf895ea5568ef2976b2d59b98e28cb93f0d538'
R = '/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed'
REMOTE = R + '/setup/' + E + '/a23-wandb'
STEM = 'upload-completed-formals-a23'
inventory = json.loads((D / 'wandb-formal-public-inventory-20261111.json').read_text())
assert inventory['experiment'] == E and inventory['wandb_contents_read'] is False
assert not P.exists()
arms = ('n-twopass-rsep', 'n-reader-joint', 'n-none-twopass')
jobs = ('74962fe4d3b7caed', '009a9f2f9c26a93f', '0fc42bc741299b61')
assert tuple(r['arm'] for r in inventory['files']) == arms
sha = lambda raw: hashlib.sha256(raw).hexdigest()
accepted = D / 'current-closeout-observations/20261111T045947Z'
runs = {}
for arm, job, row in zip(arms, jobs, inventory['files']):
    v = json.loads((accepted / job / (arm + '-training-verification.json')).read_text())
    assert v['status'] == 'passed' and v['metrics_rows'] == 22667 and v['rows'][-1]['step'] == 22667
    runs[arm] = (row['files'][0]['run_id'], job, v['rows'][-1]['loss'])
P.mkdir(); (P / 'configs').mkdir(); (P / 'manifests').mkdir(); (P / 'inputs').mkdir()
for old in sorted(OLD.iterdir()):
    if not old.is_file() or old.name in ('validation.json', 'source-reuse.json'):
        continue
    raw = old.read_text()
    if old.suffix == '.py' or old.name == 'README.md':
        raw = raw.replace('SMA65', 'SMA66').replace('SMA-65', 'SMA-66').replace('sma65', 'sma66')
        raw = raw.replace('16c9545e2cf2d8aaddb06c108df1efe47bf97608', HEAD)
        raw = raw.replace('2026-11-07-twopass-reader', E).replace('pr101-approved', 'pr102-approved')
        raw = raw.replace('a10-wandb', 'a23-wandb').replace('upload-completed-formals-a01', STEM)
        raw = raw.replace('6709766084', '6718977979')
        raw = raw.replace('two accepted', 'three completed').replace('two original completed', 'three original completed')
        raw = raw.replace('two opaque', 'three opaque').replace('these two', 'these three')
        raw = raw.replace('two completed', 'three completed').replace('final two-pass CE', 'exact final loss')
    if old.name == 'wandb_sync_driver.py':
        raw = re.sub(r'RUNS = \{.*?\n\}', 'RUNS = ' + repr(runs), raw, count=1, flags=re.S)
        raw = raw.replace('expected_ce', 'expected_loss').replace('caption_two_pass_ce', 'loss')
    if old.name == 'test_wandb_sync_driver.py':
        raw = raw.replace('n-twopass', 'n-twopass-rsep').replace('7doy3ddl', runs[arms[0]][0])
        raw = raw.replace('caption_two_pass_ce', 'loss').replace('both_arms', 'all_three_arms')
    if old.name == 'test_package.py':
        raw = raw.replace('133707922', str(sum(r['files'][0]['bytes'] for r in inventory['files'])))
    if old.suffix == '.py':
        compile(raw, str(old.name), 'exec')
    (P / old.name).write_text(raw)
reused = {}
for name in ('cache_stage.py', 'checkpoint_stage.py', 'input_cache.py', 'ranged_copy.py', 'runtime_stage.py'):
    assert (P / name).read_bytes() == (OLD / name).read_bytes()
    reused[name] = dict(source=str(OLD / name), sha256=sha((P / name).read_bytes()))
(P / 'source-reuse.json').write_text(json.dumps(dict(status='passed', files=reused, changes='Closed SMA66 run identities and exact final train/loss readback only; original copy helpers and native uploader retained.'), indent=2) + '\n')
oldc = json.loads((OLD / 'configs/upload-completed-formals-a01.json').read_text())
c = dict(oldc, approval_id=6718977979, experiment=E, head=HEAD, repo=R.rsplit('/', 1)[0] + '/small-vlm-launch-pr102-approved-a01', control=REMOTE + '/jobs/' + STEM, records=[], dependencies={}, code_sources={})
for name in oldc['code_sources']:
    name = name.replace('experiments/2026-11-07-twopass-reader/', 'experiments/' + E + '/')
    raw = subprocess.check_output(['git', 'show', HEAD + ':' + name], cwd=D / 'pr-102')
    c['code_sources'][name] = sha(raw)
for arm, job, row in zip(arms, jobs, inventory['files']):
    file, = row['files']; path = Path(file['path'])
    item = dict(name=path.name, bytes=file['bytes'], identity=file['identity'][1:])
    manifest = dict(checkpoint=str(path.parent), files=[item])
    rel = 'inputs/' + arm + '.json'; (P / rel).write_text(json.dumps(manifest, indent=2) + '\n')
    base = R + '/setup/' + E + '/a05-formal/jobs/train-' + arm + '-a05/worker/'
    for name in ('completion.json', 'training-complete.json', 'checkpoint-inventory.json', arm + '-training-verification.json', 'train-' + arm + '-post-warmup-gate.json'):
        c['dependencies'][base + name] = sha((accepted / job / name).read_bytes())
    c['records'].append(dict(arm=arm, native_training_job=job, run_id=file['run_id'], manifest=rel,
                             manifest_sha256=sha((P / rel).read_bytes()), formal_completion=base + 'completion.json', training_complete=base + 'training-complete.json'))
c['sources'] = {p.name: sha(p.read_bytes()) for p in P.iterdir() if p.is_file()}
config_path = P / 'configs' / (STEM + '.json'); config_path.write_text(json.dumps(c, indent=2) + '\n')
manifest = json.loads((OLD / 'manifests/upload-completed-formals-a01.yaml').read_text())
raw = json.dumps(manifest).replace('2026-11-07-twopass-reader/a10-wandb', E + '/a23-wandb').replace('upload-completed-formals-a01', STEM)
manifest = json.loads(raw); manifest['jobDefVersion']['name'] = 'svlm66_wandb_a23'
(P / 'manifests' / (STEM + '.yaml')).write_text(json.dumps(manifest, indent=2) + '\n')
test = subprocess.run([sys.executable, '-m', 'unittest', 'test_package', 'test_wandb_sync_driver'], cwd=P, capture_output=True, timeout=60)
if test.returncode:
    (P / 'local-fixture-failure.txt').write_bytes(test.stdout + test.stderr)
    raise AssertionError('CPU fixture failed; no deployment or submission')
assert b'Ran 19 tests' in test.stderr
validation = dict(status='passed', tests=19, at=datetime.datetime.now(datetime.timezone.utc).isoformat(), output_sha256=sha(test.stdout + test.stderr), scheduler_calls=0, credential_reads=0, real_service_calls=0)
(P / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
c['sources'] = {p.name: sha(p.read_bytes()) for p in P.iterdir() if p.is_file()}
config_path.write_text(json.dumps(c, indent=2) + '\n')
files = [dict(name=str(p.relative_to(P)), bytes=p.stat().st_size, sha256=sha(p.read_bytes())) for p in sorted(P.rglob('*')) if p.is_file() and '__pycache__' not in p.parts]
prepared = dict(status='prepared-not-deployed', head=HEAD, setup=REMOTE, config_sha256=sha(config_path.read_bytes()), manifest_sha256=sha((P / 'manifests' / (STEM + '.yaml')).read_bytes()), files=files, tests=19, original_records_bytes=sum(r['files'][0]['bytes'] for r in inventory['files']), gpus=0, scheduler_calls=0, credential_reads=0, upload_calls=0)
(D / 'wandb-a23-preparation.json').open('x').write(json.dumps(prepared, indent=2) + '\n')
deploy = (OLD.parent / 'deploy_wandb_a01_once.py').read_text().replace('wandb-package-a01', 'wandb-a23').replace('wandb-a01', 'wandb-a23').replace('2026-11-07-twopass-reader', E).replace('a10-wandb', 'a23-wandb').replace('pr101-approved', 'pr102-approved').replace('16c9545e2cf2d8aaddb06c108df1efe47bf97608', HEAD).replace('upload-completed-formals-a01', STEM)
compile(deploy, 'deploy_wandb_a23_once.py', 'exec'); (D / 'deploy_wandb_a23_once.py').open('x').write(deploy)
print(json.dumps({k: v for k, v in prepared.items() if k != 'files'}))
