"""Read-only input and source checks for the first PR51 formal evaluations."""
import hashlib
import json
from pathlib import Path
import subprocess

ID = '2026-10-14-p1a-n2-cross-wiring'
CORE = '579e71c75ebfce3601e2cf2353458844e201b165'
ROOT = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
CONTROL = ROOT / 'setup' / ID / 'a01'
BATCH = CONTROL / 'formal-eval-20261018-a01'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def stopped():
    assert not any(p.exists() for p in (ROOT/'setup/STOP', CONTROL.parent/'STOP', CONTROL/'STOP', BATCH/'STOP'))


def frozen(repo, head):
    def git(*a):
        return subprocess.check_output(['git', '-C', str(repo), *a], text=True, timeout=60).strip()
    stopped()
    assert git('rev-parse', 'HEAD') == head
    assert not git('status', '--porcelain', '--untracked-files=all')
    assert not git('diff', '--name-only', CORE, head, '--', '.', ':!experiments', ':!devtools/clusters/merlin.sh', ':!docs/clusters/merlin.md', ':!devtools/eval_capeval_judge.py', ':!tests/test_capeval_judge_retry.py')
    setup = Path(repo)/'experiments'/ID/'setup'
    review = read(setup/'formal-eval-review-a01.json')
    assert review['approved_core'] == CORE
    for n, h in review['source_sha256'].items():
        assert sha(Path(repo)/n) == h
    return review


def parent(setup, name):
    stopped()
    inputs = read(Path(setup)/'formal-eval-inputs-a01.json')
    p = inputs['parents'][name]
    cp = Path(p['completion_path'])
    assert sha(cp) == p['completion_sha256']
    c = read(cp)
    assert c['job_id'] == p['job_id'] and c['launch_commit'] == inputs['training_launch_commit']
    assert c['approved_core'] == CORE and c['status'] == 'passed' and c['phase'] == 'completed'
    assert c['exit_code'] == c['child_exit_code'] == 0
    for n, h in c['artifact_sha256'].items():
        assert Path(n).name == n and '.private.' not in n and sha(cp.parent/n) == h
    for step, inv in p['checkpoints'].items():
        d = Path(inv['path'])
        model = d/'model.safetensors'; st = model.stat()
        assert model.is_file() and not model.is_symlink()
        assert st.st_size == inv['model_bytes'] and st.st_mtime_ns == inv['model_mtime_ns']
        assert c['outputs']['checkpoints'][step]['model_sha256'] == inv['model_sha256']
        for n, v in inv['small_files'].items():
            assert Path(n).name == n and '.private.' not in n
            assert (d/n).stat().st_size == v['bytes'] and sha(d/n) == v['sha256']
        assert read(d/'checkpoint_complete.json') == {'global_step': int(step), 'world_size': 4}
    return p
