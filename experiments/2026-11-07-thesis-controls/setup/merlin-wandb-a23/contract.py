"""Closed scope for the three completed SMA66 formal W&B uploads."""
import json
from pathlib import Path
import subprocess

from ranged_copy import sha, stamp
from wandb_sync_driver import EXPERIMENT, HEAD, RUNS

ROOT = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
REPO = ROOT.parent/'small-vlm-launch-pr102-approved-a01'
SETUP = ROOT/'setup'/EXPERIMENT/'a23-wandb'
STEM = 'upload-completed-formals-a23'


def validate_shape(config):
    assert config['experiment'] == EXPERIMENT and config['head'] == HEAD
    assert config['kind'] == 'wandb-upload' and config['arm'] == 'completed-formals'
    assert config['approval_id'] == 6718977979 and config['runner'] == 'seed'
    assert (config['gpus'], config['cpus'], config['memory_mib'], config['timeout_seconds']) == (0, 4, 64000, 21600)
    assert config['root'] == str(ROOT) and config['repo'] == str(REPO)
    assert config['control'] == str(SETUP/'jobs'/STEM)
    assert [r['arm'] for r in config['records']] == list(RUNS)
    for item in config['records']:
        run_id, native_job, _ = RUNS[item['arm']]
        assert item['run_id'] == run_id and item['native_training_job'] == native_job
        assert item['manifest'] == 'inputs/'+item['arm']+'.json'
        assert item['formal_completion'] in config['dependencies']
        assert item['training_complete'] in config['dependencies']


def validate(config, setup):
    validate_shape(config)
    setup = Path(setup)
    assert subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip() == HEAD
    assert not subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).strip()
    for name, expected in config['sources'].items():
        assert sha(setup/name) == expected
    for name, expected in config['code_sources'].items():
        assert sha(REPO/name) == expected
    for name, expected in config['dependencies'].items():
        assert sha(name) == expected
    for item in config['records']:
        done = json.loads(Path(item['formal_completion']).read_text())
        training = json.loads(Path(item['training_complete']).read_text())
        assert done['status'] == training['status'] == 'passed' and done['exit_code'] == 0
        assert done['head'] == training['head'] == HEAD and training['global_step'] == 22667
        assert training['arm'] == item['arm']
        manifest = setup/item['manifest']
        assert sha(manifest) == item['manifest_sha256']
        source = json.loads(manifest.read_text())
        expected_root = ROOT/'runs'/EXPERIMENT/item['arm']/'0.6b/s42/cosine/wandb'
        folder = Path(source['checkpoint'])
        assert folder.parent == expected_root and folder.name.startswith('offline-run-')
        assert folder.name.endswith('-'+item['run_id'])
        assert len(source['files']) == 1
        file = source['files'][0]
        assert file['name'] == 'run-'+item['run_id']+'.wandb' and file['bytes'] > 0
        assert stamp(folder/file['name'])[1:] == file['identity']
