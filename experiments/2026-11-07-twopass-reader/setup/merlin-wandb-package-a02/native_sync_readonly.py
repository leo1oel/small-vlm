"""Read one verified immutable W&B record with the original native sync command."""
from __future__ import annotations

import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import threading
import traceback

EXPECTED_SYNC_SHA256 = '626f1bb88eca5e7b87d838f1a132670272270309534f7c826892a529a626e905'


def identity(path):
    st = Path(path).stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_mode]


def safe_error(error, tb):
    return {'error_class': type(error).__name__,
            'frames': [{'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name}
                       for f in traceback.extract_tb(tb)]}


def readonly_open_for(allowed_record, counts):
    allowed_record = Path(allowed_record)

    def readonly_open(path, mode='r', *args, **kwargs):
        # Only the datastore's native scan of this exact immutable file is adapted.
        if Path(path) != allowed_record or mode != 'r+b' or allowed_record.is_symlink():
            raise ValueError('unapproved datastore open')
        counts.append(1)
        return open(path, 'rb', *args, **kwargs)

    return readonly_open


def run_native(directory, receipt, entity, project, run_ids):
    import wandb
    import wandb.cli.cli as cli
    import wandb.sync.sync as sync
    from wandb.sdk.internal import datastore

    assert wandb.__version__ == '0.28.1'
    assert hashlib.sha256(inspect.getsource(sync).encode()).hexdigest() == EXPECTED_SYNC_SHA256
    assert 'self._fp = open(fname, "r+b")' in inspect.getsource(datastore.DataStore.open_for_scan)
    directory, receipt = Path(directory), Path(receipt)
    assert directory.is_dir() and not directory.is_symlink() and not receipt.exists()
    records = list(directory.glob('run-*.wandb'))
    assert len(records) == 1
    record = records[0]
    assert record.name in {'run-' + rid + '.wandb' for rid in run_ids}
    ready = json.loads((directory / 'cache-complete.json').read_text())
    assert ready['status'] == 'passed' and ready['full_sha256_verified'] is True
    assert len(ready['files']) == 1 and ready['files'][0]['name'] == record.name
    before = identity(record)
    assert before == ready['files'][0]['local_stat'] and before[-1] & 0o777 == 0o444
    assert not (directory / 'logs').exists() and not (directory / 'files').exists()
    errors, scans = [], []
    old_hook = threading.excepthook
    assert 'open' not in datastore.__dict__, 'Unexpected runtime datastore override'
    datastore.open = readonly_open_for(record, scans)
    threading.excepthook = lambda value: errors.append(safe_error(value.exc_value, value.exc_traceback))
    code = 0
    try:
        cli.cli.main(args=['sync', '--entity', entity, '--project', project,
            '--no-sync-tensorboard', '--skip-console', '--no-mark-synced', str(directory)],
            prog_name='wandb', standalone_mode=False)
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 2
    except BaseException as error:
        errors.append(safe_error(error, error.__traceback__))
        code = 2
    finally:
        threading.excepthook = old_hook
        del datastore.open
    preserved = identity(record) == before
    passed = code == 0 and not errors and len(scans) == 1 and preserved
    result = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'passed' if passed else 'failed', 'native_exit_code': code,
        'thread_or_main_errors': errors, 'datastore_readonly_scans': len(scans),
        'strict_file_identity_preserved': preserved, 'input_sha256': ready['files'][0]['sha256'],
        'wandb_version': wandb.__version__, 'sync_source_sha256': EXPECTED_SYNC_SHA256,
        'worker_effective_uid': os.geteuid(), 'skip_console': True, 'sync_tensorboard': False,
        'original_synced_markers_modified': False, 'private_logs_read': False,
        'native_success_is_not_remote_acceptance': True}
    with receipt.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    return 0 if passed else 2


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    from wandb_sync_driver import ENTITY, PROJECT, RUNS
    raise SystemExit(run_native(sys.argv[1], sys.argv[2], ENTITY, PROJECT,
                                {value[0] for value in RUNS.values()}))
