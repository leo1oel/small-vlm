"""Collect completed PR41 replay and return its final checkpoint once."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
ROOT = BASE / 'small-vlm-seed'
ID = '2026-10-14-seed-smoke-numerics-parity'
FROZEN = '43ba215e24a0c2847ee5b4760e489bac5b4c3f7f'
SOURCE = BASE / 'small-vlm-launch-smoke2-local-a01'
REPO = BASE / 'small-vlm-results-pr41-a01'
WORKER = ROOT / 'setup/smoke2-local-a01/worker'
RUN = ROOT / 'runs' / ID / 'smoke2-local-a01/throughput-benchmarks/replay-48e6d7cea306f72f/out'
OUT = ROOT / 'setup/smoke2-closeout-a01'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def main():
    os.umask(0o077)
    assert not OUT.exists() and not REPO.exists(), 'closeout already started'
    assert not (ROOT / 'setup/STOP').exists()
    assert not (ROOT / 'setup/smoke2-local-a01/STOP').exists()
    c = json.loads((WORKER / 'completion.json').read_text())
    assert sha(WORKER / 'completion.json') == '747183cdef973b8c44be93c31076929e8a5d0c089d675340602e998de0459ac8'
    assert c['status'] == 'passed' and c['exit_code'] == 0 and c['job_id'] == '48e6d7cea306f72f'
    assert c['launch_commit'] == FROZEN
    for name, expected in c['artifact_sha256'].items():
        assert Path(name).name == name and sha(WORKER / name) == expected
    result = json.loads((WORKER / 'replay-result.json').read_text())
    assert result['global_step'] == 300 and result['world_size'] == 4
    cp = RUN / 'checkpoint-300'
    assert result['checkpoint'] == str(cp)
    assert sha(cp / 'trainer_state.json') == result['trainer_state_sha256']
    assert sha(cp / 'checkpoint_complete.json') == result['checkpoint_complete_sha256']
    band = json.loads((WORKER / 'band.json').read_text())
    assert band['pass'] is True
    git = ['git', '-C', str(SOURCE)]
    assert subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() == FROZEN
    assert not subprocess.check_output(git + ['status', '--porcelain', '--untracked-files=all'], text=True).strip()
    token = ROOT / 'private/runners-token'
    assert token.is_file() and token.stat().st_mode & 0o777 == 0o600
    native = subprocess.run(['/usr/local/bin/mlx', 'job', 'get', '--output', 'json', c['job_id']], capture_output=True, text=True, timeout=60)
    assert native.returncode == 0
    j = json.JSONDecoder().raw_decode(native.stdout.lstrip())[0]['job_run']
    meta = j.get('meta') or {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    native_safe = {'job_id': c['job_id'], 'status': j.get('status'),
                   'arnold_trial_status': meta.get('arnold_trial_status'),
                   'arnold_trial_id': meta.get('arnold_trial_id')}
    assert native_safe['status'] == 4
    OUT.mkdir()
    write(OUT / 'start.json', {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_checkout': str(SOURCE), 'results_checkout': str(REPO), 'launch_commit': FROZEN,
        'completion_sha256': sha(WORKER / 'completion.json'), 'native': native_safe})
    commands = []
    env = {**os.environ, 'VLM_CLUSTER': 'merlin', 'VLM_RUNNER': 'seed', 'REPO': str(REPO),
           'VLM_OP': str(ROOT / 'runtime/op-2.41.0'), 'VLM_OP_TOKEN_FILE': str(token),
           'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(REPO / 'src') + ':' + str(REPO / 'devtools')}

    def run(label, command, timeout):
        r = subprocess.run(command, cwd=REPO if REPO.exists() else BASE, env=env,
                           capture_output=True, text=True, timeout=timeout)
        # Original commands mask credential values. Logs remain private until inspected.
        (OUT / (label + '.log')).write_text(r.stdout + '\n' + r.stderr)
        commands.append({'label': label, 'command': command, 'exit_code': r.returncode})
        assert r.returncode == 0, label + ' failed'
        return r.stdout

    try:
        run('clone', ['git', 'clone', '--no-hardlinks', '--no-checkout', str(SOURCE), str(REPO)], 120)
        run('checkout', ['git', 'checkout', '--detach', FROZEN], 60)
        (REPO / '.venv').symlink_to('/tmp/small-vlm-seed-runtime/venvs/small-vlm')
        uv = ['/home/tiger/.local/bin/uv', 'run', '--no-sync', 'python']
        run('collect', uv + ['devtools/experiments.py', 'collect', ID, 'replay', str(RUN), '--into', 'train'], 300)
        dest = REPO / 'experiments' / ID / 'results/replay'
        # The unchanged original compare_band.py already ran in the completed worker.
        # Preserve those exact output bytes instead of rerunning the comparison.
        with (dest / 'band.json').open('xb') as f:
            f.write((WORKER / 'band.json').read_bytes())
        shell = 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN && exec /home/tiger/.local/bin/uv run --no-sync python devtools/checkpoint_return.py upload ' + ID + ' replay ' + str(RUN)
        run('checkpoint-return', ['bash', '-c', shell], 1800)
        probe = "import json,wandb; r=wandb.Api(timeout=60).run('leonardo666-tsinghua-university/small-vlm/e861b56a49a89276'); v={'id':r.id,'url':r.url,'state':r.state,'name':r.name,'group':r.group}; assert r.state=='finished'; assert r.group=='2026-10-14-seed-smoke-numerics-parity'; assert r.name=='2026-10-14-seed-smoke-numerics-parity/replay'; print(json.dumps(v,sort_keys=True))"
        import shlex
        shell = 'source devtools/cluster_env.sh && vlm_load_secrets WANDB_API_KEY && exec /home/tiger/.local/bin/uv run --no-sync python -c ' + shlex.quote(probe)
        wb = json.loads(run('wandb-verify', ['bash', '-c', shell], 120))
        write(OUT / 'wandb-verified.json', wb)
        record = json.loads((dest / 'checkpoints.json').read_text())
        assert set(record['checkpoints']) == {'checkpoint-300'}
        assert record['checkpoints']['checkpoint-300']['optimizer'] is False
        state = json.loads((cp / 'trainer_state.json').read_text())
        rows = [r for r in state['log_history'] if 'loss' in r]
        assert [r['step'] for r in rows] == list(range(1, 301))
        write(OUT / 'completion.json', {'status': 'passed', 'exit_code': 0, 'ended_epoch': time.time(),
              'commands': commands, 'band_sha256': sha(dest / 'band.json'),
              'collect_manifest_sha256': sha(dest / 'train/collected.json'),
              'checkpoint_return_sha256': sha(dest / 'checkpoints.json'), 'wandb': wb,
              'step1_loss': rows[0]['loss'], 'last50_mean_loss': sum(r['loss'] for r in rows[-50:]) / 50,
              'checkpoint_files': len(record['checkpoints']['checkpoint-300']['files']),
              'checkpoint_bytes': sum(v['bytes'] for v in record['checkpoints']['checkpoint-300']['files'].values())})
        print(json.dumps({'status': 'passed', 'completion_sha256': sha(OUT / 'completion.json')}), flush=True)
    except Exception as error:
        write(OUT / 'completion.json', {'status': 'failed', 'exit_code': 1, 'ended_epoch': time.time(),
              'commands': commands, 'error_class': type(error).__name__})
        raise SystemExit('closeout failed: ' + type(error).__name__) from None


if __name__ == '__main__':
    main()
