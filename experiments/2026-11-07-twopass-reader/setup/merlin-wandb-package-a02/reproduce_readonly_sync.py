"""Local synthetic proof; no real records, authentication or network calls."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import threading
import socket
from types import SimpleNamespace
from unittest.mock import patch

from click.testing import CliRunner
import wandb
import wandb.cli.cli as cli
from wandb.sdk.internal import datastore
import wandb.sync.sync as sync


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert wandb.__version__ == '0.28.1'
assert hashlib.sha256(inspect.getsource(sync).encode()).hexdigest() == '626f1bb88eca5e7b87d838f1a132670272270309534f7c826892a529a626e905'
assert '"r+b"' in inspect.getsource(datastore.DataStore.open_for_scan)
assert os.geteuid() != 0, 'Permission fixture needs an unprivileged process'
errors = []
network_attempts = []


def deny_network(*args, **kwargs):
    network_attempts.append(True)
    raise AssertionError('Synthetic fixture forbids network access')


with tempfile.TemporaryDirectory(prefix='synthetic-readonly-wandb-') as tmp:
    root = Path(tmp) / 'n-twopass'
    root.mkdir()
    record = root / 'run-synthetic.wandb'
    ds = datastore.DataStore()
    ds.open_for_write(str(record))
    ds.close()
    record.chmod(0o444)
    identity = record.stat()
    before = sha(record)
    sender = SimpleNamespace(finish=lambda: None)
    with patch.object(cli, '_get_cling_api', return_value=SimpleNamespace(is_authenticated=True, app_url='https://fixture.invalid')), \
         patch.object(sync.sender.SendManager, 'setup', return_value=sender), \
         patch.object(socket.socket, 'connect', side_effect=deny_network), \
         patch.object(threading, 'excepthook', side_effect=lambda value: errors.append(value.exc_type.__name__)):
        result = CliRunner().invoke(cli.cli, ['sync', '--entity', 'synthetic', '--project', 'synthetic',
            '--no-sync-tensorboard', '--skip-console', '--no-mark-synced', str(root)])
    assert result.exit_code == 0
    assert errors == ['PermissionError'], errors
    assert not network_attempts
    assert sha(record) == before and record.stat().st_mode == identity.st_mode
    # A reader may inspect this unchanged synthetic binary without write access.
    real_open = open
    reads = []

    def readonly_open(path, mode='r', *args, **kwargs):
        assert Path(path) == record and mode == 'r+b'
        reads.append(str(path))
        return real_open(path, 'rb', *args, **kwargs)

    with patch.object(datastore, 'open', readonly_open, create=True):
        ds = datastore.DataStore()
        ds.open_for_scan(str(record))
        assert ds.scan_data() is None
        ds.close()
    assert len(reads) == 1 and sha(record) == before
    after = record.stat()
    assert (identity.st_ino, identity.st_dev, identity.st_size, identity.st_mtime_ns,
            identity.st_ctime_ns, identity.st_mode) == (
            after.st_ino, after.st_dev, after.st_size, after.st_mtime_ns,
            after.st_ctime_ns, after.st_mode)
report = {
    'status': 'passed', 'scope': 'local synthetic fixture, not a worker replay',
    'wandb_version': wandb.__version__,
    'original_cli_exit_code': result.exit_code, 'background_error_classes': errors,
    'staged_file_mode': '0444', 'native_scan_open_mode': 'r+b',
    'read_only_scan_passed': True, 'strict_file_identity_preserved': True,
    'directory_basename_is_not_cause': True,
    'real_opaque_records_read': False, 'private_logs_read': False,
    'authentication_reads': 0, 'network_calls': 0, 'scheduler_calls': 0,
    'worker_cause_boundary': 'Consistent with observed immutable staging and hidden native-thread error; original private traceback remains unread.',
}
output = Path(__file__).parent / 'reproduction.json'
with output.open('x') as stream:
    json.dump(report, stream, indent=2)
    stream.write('\n')
print(json.dumps(report))
