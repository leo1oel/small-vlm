"""Invoke the approved W&B uploader on fully verified local opaque records only."""
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import traceback

from checkpoint_stage import stage
from contract import SETUP, STEM, validate
from wandb_sync_driver import ENTITY, PROJECT, ObservationUnknown, sync_one


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    config_path = Path(sys.argv[1]); setup = config_path.parent.parent
    config = json.loads(config_path.read_text()); validate(config, setup)
    work = Path(config['control'])/'worker'; repo = Path(config['repo'])
    staged = json.loads((work/'staged-records.json').read_text())
    help_result = subprocess.run([sys.executable, '-m', 'wandb', 'sync', '--help'],
                                 capture_output=True, text=True, timeout=60)
    assert help_result.returncode == 0
    for flag in ('--skip-console', '--no-mark-synced', '--no-sync-tensorboard'):
        assert flag in help_result.stdout, 'pinned native CLI lacks required isolation option'
    with (work/'native-uploader-compatibility.json').open('x') as handle:
        json.dump({'status': 'passed', 'wandb_version': importlib.metadata.version('wandb'),
                   'console_upload': False, 'tensorboard_sync': False,
                   'original_synced_markers_modified': False, 'native_readonly_adapter': True}, handle, indent=2)
        handle.write('\n')
    for item in config['records']:
        ready = staged[item['arm']]
        # Reuse requires the unchanged full identity of every original and local file.
        assert stage(setup/item['manifest'], Path(ready['local_root'])) == ready
    token_file = Path(config['root'])/'private/runners-token'
    assert token_file.stat().st_mode & 0o777 == 0o600
    os.environ.pop('WANDB_API_KEY', None)
    os.environ.pop('OP_SERVICE_ACCOUNT_TOKEN', None)
    os.environ.update(VLM_OP_TOKEN_FILE=str(token_file),
        VLM_OP=str(Path(config['root'])/'runtime/op-2.41.0'),
        VLM_OP_ENV_FILE=str(repo/'devtools/runner-secrets.env'),
        WANDB_BASE_URL='https://api.wandb.ai', WANDB_ENTITY=ENTITY, WANDB_PROJECT=PROJECT,
        WANDB_MODE='online', WANDB_SILENT='true', WANDB_CONSOLE='off', WANDB_DISABLE_CODE='true')
    loader = module('sma65_approved_op', repo/'devtools/op_secrets.py')
    assert loader.load_secrets(['WANDB_API_KEY']) == ['WANDB_API_KEY']
    assert os.environ.get('WANDB_API_KEY')
    uploader = module('sma65_approved_wandb', repo/'devtools/wandb_runs.py')
    import wandb
    api = wandb.Api(api_key=os.environ['WANDB_API_KEY'], timeout=60,
                    overrides={'base_url': 'https://api.wandb.ai', 'entity': ENTITY, 'project': PROJECT})
    results = []
    for item in config['records']:
        ready = staged[item['arm']]
        results.append(sync_one(item['arm'], ready['local_root'], work,
                                os.environ['WANDB_API_KEY'], uploader, api))
        assert stage(setup/item['manifest'], Path(ready['local_root'])) == ready
    validate(config, setup)
    with (work/'upload-validation.json').open('x') as handle:
        json.dump({'status': 'passed', 'records': results, 'private_logs_read': False,
                   'original_records_preserved': True, 'training_replayed': False}, handle, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        value = {'error_class': type(error).__name__, 'private_logs_read': False,
                 'frames': [{'file': Path(frame.filename).name, 'line': frame.lineno,
                             'function': frame.name}
                            for frame in traceback.extract_tb(error.__traceback__)]}
        safe_reasons = {'redirect', 'HTTP status', 'response size', 'GraphQL error',
                        'project access', 'run identity', 'readback transport or decoding',
                        'invalid run metadata', 'incomplete remote training record',
                        'final metric identity', 'conflicting remote provenance',
                        'missing remote provenance', 'missing remote label',
                        'upload result not visible', 'annotated result not visible'}
        if isinstance(error, ObservationUnknown) and str(error) in safe_reasons:
            value['observation_reason'] = str(error)
        with (SETUP/'jobs'/STEM/'worker/wandb-error-public.json').open('x') as handle:
            json.dump(value, handle, indent=2); handle.write('\n')
        raise SystemExit(2) from None
