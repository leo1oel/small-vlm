"""Validate public config identity without modifying frozen launch packages."""
from pathlib import PurePosixPath

SMA65 = '2026-11-07-twopass-reader'
HEAD65 = '16c9545e2cf2d8aaddb06c108df1efe47bf97608'
ROOT = '/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed'


def assert_identity(config, experiment, head):
    assert config['head'] == head, 'Scientific head mismatch'
    if 'experiment' in config:
        assert config['experiment'] == experiment, 'Experiment mismatch'
        return
    # The already frozen SMA65 final-judge schema identifies the experiment
    # through exact scoped paths rather than an `experiment` field.
    assert experiment == SMA65 and head == HEAD65
    assert config['kind'] == 'tier-a-judge'
    label = config['arm']
    assert label in ('n-twopass-s42-twopass', 'n-twopass-sep-s42-twopass')
    arm = label.removesuffix('-s42-twopass')
    root = PurePosixPath(ROOT)
    setup = root / 'setup' / SMA65
    evaluation = root / 'runs' / SMA65 / 'eval' / label
    gpu = setup / 'a08-eval' / 'jobs' / f'eval-{arm}-final-22667-a02'
    expected = {
        'root': str(root),
        'repo': '/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr101-approved-a01',
        'control': str(setup / 'a08-judge' / 'jobs' / f'judge-{label}-a02'),
        'eval_dir': str(evaluation),
        'captions': str(evaluation / 'capeval-captions.json'),
        'gpu_completion': str(gpu / 'worker' / 'completion.json'),
        'evaluation_validation': str(gpu / 'worker' / 'evaluation-validation.json'),
        'passes': 3, 'limit': 0, 'gpus': 0,
    }
    for key, value in expected.items():
        assert config[key] == value, f'Unscoped judge field: {key}'
    dependencies = {str(gpu / 'submission.json')}
    dependencies.update(str(gpu / 'worker' / name) for name in
                        ('completion.json', 'evaluation-validation.json', 'processor-validation.json'))
    assert set(config['dependencies']) == dependencies, 'Cross-arm judge dependencies'
