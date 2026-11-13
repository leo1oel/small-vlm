HEAD='15b043a2c4a936b1ca3f25e2a4040485caf46239'
ID='2026-11-10-midswitch-arm'
ARMS=['n-midswitch']
APPROVAL=6790814011
"""Exact approved final evaluation/return scope, bound to terminal native training."""
import hashlib
import json
from pathlib import Path
import subprocess

STEPS = [1000, 2500, 5000, 10000, 22667]
FILES = {'checkpoint_complete.json', 'config.json', 'generation_config.json', 'model.safetensors',
         'processor_config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',
         'trainer_state.json', 'chat_template.jinja'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def label(arm):
    assert arm in ARMS
    return arm if arm == 'n-midswitch' else arm + '-s42-twopass'


def eval_path(arm):
    assert arm in ARMS
    return 'single' if arm == 'n-midswitch' else 'two_pass'


def formal_worker(c):
    expected = Path(c['root']) / 'setup' / ID / 'a12-recover-anchor/jobs' / ('train-' + c['arm'] + '-a12')
    assert Path(c['formal_control']) == expected
    return expected / 'worker'


def dependencies(c):
    work = formal_worker(c)
    return {work / name for name in ['completion.json', 'training-complete.json',
            c['arm'] + '-checkpoint-inventory.json', c['arm'] + '-training-verification.json',
            'train-' + c['arm'] + '-step1.json']} | {work.parent / 'submission.json'}


def base(c, setup):
    setup, repo = Path(setup), Path(c['repo'])
    assert c['head'] == HEAD and c['experiment'] == ID and c['approval_id'] == APPROVAL
    assert c['arm'] in ARMS and c['seed'] == 42
    assert subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == HEAD
    assert not subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip()
    assert sha(repo / 'uv.lock') == '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for name, digest in c['sources'].items():
        assert sha(setup / name) == digest
    for name, digest in c['code_sources'].items():
        assert sha(repo / name) == digest
    assert set(c['dependencies']) == {str(p) for p in dependencies(c)}
    for name, digest in c['dependencies'].items():
        assert sha(name) == digest
    work = formal_worker(c)
    assert Path(c['formal_completion']) == work / 'completion.json'
    assert Path(c['training_complete']) == work / 'training-complete.json'
    assert Path(c['checkpoint_inventory']) == work / (c['arm'] + '-checkpoint-inventory.json')
    done = json.loads((work / 'completion.json').read_text())
    assert done['status'] == 'passed' and done['exit_code'] == 0 and done['head'] == HEAD
    trained = json.loads((work / 'training-complete.json').read_text())
    assert trained['status'] == 'passed' and trained['head'] == HEAD and trained['arm'] == c['arm']
    assert trained['global_step'] == 22667 and trained['train_gpus'] == 4
    verified = json.loads((work / (c['arm'] + '-training-verification.json')).read_text())
    assert verified['status'] == 'passed' and verified['metrics_rows'] == 22667
    step1 = json.loads((work / ('train-' + c['arm'] + '-step1.json')).read_text())
    assert trained['step1'] == verified['rows'][0]
    saved = verified['rows'][0]
    assert all(key in saved and abs(value-saved[key]) <= 1e-6*max(abs(saved[key]),1) for key,value in step1['row'].items())
    assert step1['anchor'] == verified['anchor']
    formal_config = work.parent.parent.parent / 'configs' / (work.parent.name + '.json')
    submission = json.loads((work.parent / 'submission.json').read_text())
    assert sha(formal_config) == submission['config_sha256']
    formal = json.loads(formal_config.read_text())
    assert formal['launch_authorization'] == 'owner-direct-formal-20261113'
    owner_file = formal_config.parent.parent / 'owner-direct-launch.json'
    assert sha(owner_file) == formal['launch_authorization_sha256']
    owner = json.loads(owner_file.read_text())
    assert formal['anchors'] == {a:v for a,v in owner['anchors'].items() if a==c['arm']}
    if ID == '2026-11-10-p-early-read-arms':
        assert not formal['anchors'] and step1['anchor'] is None
    else:
        assert ID == '2026-11-10-midswitch-arm'
        expected = formal['anchors'][c['arm']]
        assert expected['mode'] == step1['anchor']['mode'] == 'diagnostic'
        assert owner['recovery_policy_sha256'] == sha(formal_config.parent.parent / 'recovery-policy.json')
        assert all(saved[k] == v for k,v in expected['first_batch'].items())
        anchor = step1['anchor']['metrics']['loss']
        reference, actual = expected['row']['loss'], saved['loss']
        error = abs(actual-reference)/max(abs(reference),1e-30)
        assert anchor == dict(actual=actual,reference=reference,relative_error=error,tolerance=expected['tolerance'])
        assert step1['anchor']['within_previous_tolerance'] == (error <= expected['tolerance'])
    inventory = json.loads(Path(c['checkpoint_inventory']).read_text())
    assert inventory['status'] == 'passed' and inventory['optimizer_return'] is False
    assert [r['step'] for r in inventory['checkpoints']] == STEPS
    return inventory


def checkpoint(c, setup, name, digest, step, inventory):
    manifest = Path(setup) / name
    assert sha(manifest) == digest
    value = json.loads(manifest.read_text())
    source = Path(c['root']) / 'runs' / (ID + '-recovery-a12') / c['arm'] / '0.6b/s42/cosine' / ('checkpoint-' + str(step))
    assert value['checkpoint'] == str(source)
    assert len(value['files']) == len(FILES) and {f['name'] for f in value['files']} == FILES
    row = next(r for r in inventory['checkpoints'] if r['step'] == step)
    assert row['path'] == str(source) and row['completion_sha256'] == sha(source / 'checkpoint_complete.json')
    marker = json.loads((source / 'checkpoint_complete.json').read_text())
    assert marker['global_step'] == step and marker['world_size'] == 4
    from processor_contract import validate as validate_processor
    from formal_contract import validate_checkpoint_config
    validate_processor(value, source)
    validate_checkpoint_config(c['arm'], json.loads((source / 'config.json').read_text()))


def shape(c):
    assert c['arm'] in ARMS and c['profile'] == 'final' and c['step'] == 22667
    assert c['self_distill_path'] == eval_path(c['arm']) and c['parts'] == ['scores', 'captions']
    assert (c['gpus'], c['cpus'], c['memory_mib'], c['timeout_seconds']) == (1, 8, 128000, 36000)
    assert Path(c['eval_dir']) == Path(c['root']) / 'runs' / ID / 'eval' / label(c['arm'])
    return label(c['arm'])


def validate_identity(c, setup):
    assert c['kind'] == 'posttrain-eval'
    shape(c)
    inventory = base(c, setup)
    checkpoint(c, setup, c['checkpoint_manifest'], c['checkpoint_manifest_sha256'], 22667, inventory)
    from resume_contract import validate_resume
    validate_resume(c, setup)


def validate(c, setup):
    assert c['kind'] == 'checkpoint-return' and c['runner'] == 'seed'
    assert c['optimizer'] is False and c['run_name'] == c['arm'] and c['steps'] == STEPS
    assert (c['gpus'], c['cpus'], c['memory_mib'], c['timeout_seconds']) == (0, 4, 64000, 43200)
    inventory = base(c, setup)
    assert [r['step'] for r in c['checkpoints']] == STEPS
    for row in c['checkpoints']:
        checkpoint(c, setup, row['manifest'], row['manifest_sha256'], row['step'], inventory)
