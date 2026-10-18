"""Once-only collection and original Azure returns for the completed Smoke4 a02."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

BASE = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
ROOT = BASE / 'small-vlm-seed'
ID = '2026-10-14-seed-smoke-resume'
FROZEN = '66f28f1b422a778b33faa98cfbe104203faf7d62'
CORE = '8adf5a5b585891cbe1b07426694882eeb29830a4'
SOURCE = BASE / 'small-vlm-launch-smoke4-a02'
REPO = BASE / 'small-vlm-results-pr43-a02b'
SETUP = ROOT / 'setup' / ID / 'a02'
WORKER = SETUP / 'smoke4-resumed-final-a02/worker'
RUN_ROOT = ROOT / 'runs' / (ID + '-a02')
OUT = SETUP / 'closeout-a02b'
COMPLETION_SHA = '19732c9e900e3696de96781fd497a7745aa83f92a0e7e0fef5a4505e5b704b20'
RESUME_SHA = '8c2d12b881e62791076716f35f61938ff91527e48078fbd4a1e764e73ccc4336'
PRIOR = {
    'straight': ('5bec68137d796aa6', '9ed3a3e5ff3041317d0ba83cf84e37b1463cbb5c9b1d84d40fdca5d50018eb5c', 'b2604fb3ff61f7888ef636ed16e8e343d3041280bfd3193d4b54f100a4d11005'),
    'resumed-first': ('eb16749b077d80bc', '0555cc620ffb8a2b2ec880ba9d6deddb3263c04437e436a23978611ff16736a1', 'c18c2342a0a99a9a22d89a51754c95486eb13723920201ae30a3d9c6c1f32abd'),
    'resumed-kill': ('5020fb286d926cd0', 'a9977f2496eb42f2fa2617f4e3f3d0aac113c1ddffee084aab3b60326265185d', '2e273f355ca0c16682522fabe53668fa1555f6110b620764ec5bdeb3044b607f'),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def stop_check():
    for p in (ROOT / 'setup/STOP', SETUP.parent / 'STOP', SETUP / 'STOP',
              WORKER.parent / 'STOP', OUT / 'STOP'):
        assert not p.exists(), 'STOP requested'


def validate():
    stop_check()
    prior_failure = SETUP / 'closeout-a02/completion.json'
    assert sha(prior_failure) == '33ed75b5d9a6babaa9e3e226d47b220aaf8aeb2edd27693363a11dd34e10e971'
    failure = read(prior_failure)
    assert failure['status'] == 'failed' and failure['error_class'] == 'TimeoutExpired'
    assert [x['label'] for x in failure['commands']] == ['clone']
    assert not Path('/proc/638260').exists()
    assert not (BASE / 'small-vlm-results-pr43-a02/experiments' / ID / 'results').exists()
    assert not OUT.exists() and not REPO.exists(), 'closeout already claimed'
    git = ['git', '-C', str(SOURCE)]
    assert subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() == FROZEN
    assert not subprocess.check_output(git + ['status', '--porcelain', '--untracked-files=all'], text=True).strip()
    assert sha(SETUP / 'prelaunch-gate.json') == 'ffeb3e97260a15e813e31aec79e850dfef227d4e3e4fb7b414e856d50f3a659a'
    assert sha(SETUP / 'approval-retry-a02.json') == 'e2b51d756f79ba9d97b566d71b08c70f61c612e3bf97bdf1c4358092750dd454'
    assert sha(WORKER.parent / 'submission.json') == 'dcfa406b0caee223e59bd05ea5247079e934be6041856d673cd43d7c28c747df'
    assert sha(WORKER / 'completion.json') == COMPLETION_SHA
    c = read(WORKER / 'completion.json')
    assert c['status'] == 'passed' and c['exit_code'] == c['child_exit_code'] == 0
    assert c['job_id'] == 'e9075da951da25a4' and c['launch_commit'] == FROZEN and c['approved_commit'] == CORE
    for n, expected in c['artifact_sha256'].items():
        assert not Path(n).is_absolute() and '..' not in Path(n).parts
        assert sha(WORKER / n) == expected
    assert sha(WORKER / 'resume.json') == RESUME_SHA
    check = read(WORKER / 'resume.json')
    assert check['pass'] is True and all(check['checks'].values())
    assert check['resume_step'] == 100 and check['last_step'] == 200
    assert check['limits'] == {'mean_rel_loss_pct': 0.105, 'max_rel_loss_pct': 0.605, 'grad_norm_pct': 3.158}
    result = read(WORKER / 'training-result.json')
    assert result['first_logged_step'] == 101 and result['global_step'] == 200 and result['world_size'] == 4
    priors = {}
    for mode, (job, complete_sha, result_sha) in PRIOR.items():
        w = SETUP / ('smoke4-' + mode + '-a02') / 'worker'
        assert sha(w / 'completion.json') == complete_sha and sha(w / 'training-result.json') == result_sha
        p = read(w / 'completion.json')
        assert p['job_id'] == job and p['launch_commit'] == FROZEN and p['exit_code'] == 0
        assert p['status'] == ('killed_as_requested' if mode == 'resumed-kill' else 'passed')
        priors[mode] = read(w / 'training-result.json')
    assert priors['resumed-kill']['checkpoint_files_sha256'] == priors['resumed-first']['checkpoint_files_sha256']
    inventories = {'straight': {200: priors['straight']}, 'resumed': {100: priors['resumed-first'], 200: result}}
    for arm, entries in inventories.items():
        run = RUN_ROOT / arm / 'control/fp32/full'
        assert not (run / '.skip_energon_restore_once').exists()
        assert max(int(p.name.split('-')[1]) for p in run.glob('checkpoint-*') if p.is_dir() and p.name.split('-')[1].isdigit()) == 200
        for step, value in entries.items():
            cp = run / ('checkpoint-' + str(step))
            assert value['checkpoint'] == str(cp)
            assert read(cp / 'checkpoint_complete.json') == {'global_step': step, 'world_size': 4}
            assert sha(cp / 'trainer_state.json') == value['checkpoint_files_sha256']['trainer_state.json']
    token = ROOT / 'private/runners-token'
    assert token.is_file() and token.stat().st_mode & 0o777 == 0o600
    return inventories


def main():
    os.umask(0o077)
    inventories = validate()
    OUT.mkdir()
    write(OUT / 'start.json', {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'source_checkout': str(SOURCE), 'results_checkout': str(REPO), 'launch_commit': FROZEN,
          'completion_sha256': COMPLETION_SHA, 'resume_sha256': RESUME_SHA,
          'native_final_observed': {'at': '2026-10-16T17:47:24.539202+00:00', 'job_id': 'e9075da951da25a4',
                                    'status': 4, 'arnold_trial_status': 'finished', 'arnold_trial_id': '303740532'}})
    commands = []
    env = {**os.environ, 'VLM_CLUSTER': 'merlin', 'VLM_RUNNER': 'seed', 'REPO': str(REPO),
           'VLM_OP': str(ROOT / 'runtime/op-2.41.0'), 'VLM_OP_TOKEN_FILE': str(ROOT / 'private/runners-token'),
           'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(REPO / 'src') + ':' + str(REPO / 'devtools')}

    def run(label, command, timeout):
        stop_check()
        began = time.time()
        print(json.dumps({'phase': label, 'status': 'started', 'at_epoch': began}), flush=True)
        # Credential-bearing command output is private; only safe summaries leave this process.
        with (OUT / (label + '.private.log')).open('x') as log:
            r = subprocess.run(command, cwd=REPO if REPO.exists() else BASE, env=env,
                               stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        commands.append({'label': label, 'command': command, 'exit_code': r.returncode, 'seconds': time.time() - began})
        assert r.returncode == 0, label + ' failed'
        write(OUT / (label + '.completed.json'), commands[-1])
        print(json.dumps({'phase': label, 'status': 'completed', 'seconds': commands[-1]['seconds']}), flush=True)

    try:
        run('clone', ['git', 'clone', '--no-hardlinks', '--no-checkout', str(SOURCE), str(REPO)], 120)
        run('checkout', ['git', 'checkout', '--detach', FROZEN], 600)
        (REPO / '.venv').symlink_to('/tmp/small-vlm-seed-runtime/venvs/small-vlm')
        uv = ['/home/tiger/.local/bin/uv', 'run', '--no-sync', 'python']
        for arm in ('straight', 'resumed'):
            run('collect-' + arm, uv + ['devtools/experiments.py', 'collect', ID, arm,
                str(RUN_ROOT / arm / 'control/fp32/full'), '--into', 'train'], 300)
        dest = REPO / 'experiments' / ID / 'results'
        with (dest / 'resumed/resume.json').open('xb') as f:
            f.write((WORKER / 'resume.json').read_bytes())
        for arm, steps in [('straight', [200]), ('resumed', [100, 200])]:
            target = dest / arm / 'checkpoint-metadata'
            target.mkdir()
            for step in steps:
                p = target / ('checkpoint-' + str(step)); p.mkdir()
                for name in ('checkpoint_complete.json', 'trainer_state.json'):
                    (p / name).write_bytes((RUN_ROOT / arm / 'control/fp32/full' / p.name / name).read_bytes())
        returned = {}
        for arm in ('straight', 'resumed'):
            args = uv + ['devtools/checkpoint_return.py', 'upload', ID, arm,
                         str(RUN_ROOT / arm / 'control/fp32/full')]
            if arm == 'resumed':
                args += ['--step', '100', '--optimizer']
            shell = 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN && exec ' + shlex.join(args)
            run('return-' + arm, ['bash', '-c', shell], 7200)
            record = read(dest / arm / 'checkpoints.json')
            assert record['runner'] == 'seed' and record['experiment'] == ID and record['run'] == arm
            assert set(record['checkpoints']) == {'checkpoint-' + str(s) for s in inventories[arm]}
            import sys
            sys.path.insert(0, str(REPO / 'devtools'))
            from checkpoint_return import is_state
            for step, result in inventories[arm].items():
                expected = {n: h for n, h in result['checkpoint_files_sha256'].items() if arm == 'resumed' or not is_state(n)}
                actual = record['checkpoints']['checkpoint-' + str(step)]
                assert actual['optimizer'] is (arm == 'resumed')
                assert {n: v['sha256'] for n, v in actual['files'].items()} == expected
                cp = RUN_ROOT / arm / 'control/fp32/full' / ('checkpoint-' + str(step))
                assert all(v['bytes'] == (cp / n).stat().st_size for n, v in actual['files'].items())
            returned[arm] = {'record_sha256': sha(dest / arm / 'checkpoints.json'),
                             'files': sum(len(v['files']) for v in record['checkpoints'].values()),
                             'bytes': sum(f['bytes'] for v in record['checkpoints'].values() for f in v['files'].values())}
            write(OUT / ('return-' + arm + '-verified.json'), returned[arm])
        write(OUT / 'completion.json', {'status': 'passed', 'exit_code': 0, 'ended_epoch': time.time(),
              'commands': commands, 'resume_sha256': sha(dest / 'resumed/resume.json'),
              'collect_manifest_sha256': {a: sha(dest / a / 'train/collected.json') for a in ('straight', 'resumed')},
              'returned': returned})
        print(json.dumps({'status': 'passed', 'completion_sha256': sha(OUT / 'completion.json')}), flush=True)
    except Exception as error:
        write(OUT / 'completion.json', {'status': 'failed', 'exit_code': 1, 'ended_epoch': time.time(),
              'commands': commands, 'error_class': type(error).__name__})
        raise SystemExit('closeout failed: ' + type(error).__name__) from None


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--validate']:
        validate()
        print(json.dumps({'status': 'passed', 'mode': 'read_only_validation'}))
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('unsupported arguments')
