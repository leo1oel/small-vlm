import hashlib
import json
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import wandb.cli.cli as cli
import wandb.sync.sync as sync
from wandb.sdk.internal import datastore

import native_sync_readonly as adapter


@pytest.fixture
def record(tmp_path):
    root = tmp_path / 'n-twopass'
    root.mkdir()
    path = root / 'run-fixture.wandb'
    ds = datastore.DataStore()
    ds.open_for_write(str(path))
    ds.close()
    path.chmod(0o444)
    ready = {'status': 'passed', 'full_sha256_verified': True, 'files': [
        {'name': path.name, 'local_stat': adapter.identity(path),
         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]}
    (root / 'cache-complete.json').write_text(json.dumps(ready))
    return root, path, ready


def isolated_run(record, receipt, sender):
    with patch.object(cli, '_get_cling_api', return_value=SimpleNamespace(is_authenticated=True, app_url='https://fixture.invalid')), \
         patch.object(sync.sender.SendManager, 'setup', return_value=sender), \
         patch.object(socket.socket, 'connect', side_effect=AssertionError('No network in synthetic fixtures')):
        return adapter.run_native(record, receipt, 'fixture', 'fixture', {'fixture'})


def test_native_readonly_scan_preserves_full_bytes_and_strict_identity(record, tmp_path):
    root, path, ready = record
    code = isolated_run(root, tmp_path / 'result.json', SimpleNamespace(finish=lambda: None))
    result = json.loads((tmp_path / 'result.json').read_text())
    assert code == 0 and result['status'] == 'passed'
    assert result['datastore_readonly_scans'] == 1
    assert result['strict_file_identity_preserved'] is True
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ready['files'][0]['sha256']
    assert adapter.identity(path) == ready['files'][0]['local_stat']
    assert not (root / (path.name + '.synced')).exists()


def test_background_exception_becomes_failure_without_exception_message(record, tmp_path):
    def fail():
        raise RuntimeError('synthetic-private-message-not-to-publish')
    code = isolated_run(record[0], tmp_path / 'result.json', SimpleNamespace(finish=fail))
    raw = (tmp_path / 'result.json').read_text()
    result = json.loads(raw)
    assert code == 2 and result['status'] == 'failed'
    assert result['native_exit_code'] == 0
    assert result['thread_or_main_errors'][0]['error_class'] == 'RuntimeError'
    assert 'synthetic-private-message' not in raw


def test_unexpected_record_and_modes_rejected(record):
    _, path, _ = record
    guarded = adapter.readonly_open_for(path, [])
    for other, mode in [(path.with_name('other.wandb'), 'r+b'), (path, 'wb'), (path, 'a+b')]:
        with pytest.raises(ValueError):
            guarded(other, mode)


def test_unapproved_identity_and_replayed_receipt_rejected(record, tmp_path):
    root, path, _ = record
    with pytest.raises(AssertionError):
        adapter.run_native(root, tmp_path / 'one.json', 'fixture', 'fixture', {'different'})
    (tmp_path / 'old.json').write_text('{}')
    with pytest.raises(AssertionError):
        adapter.run_native(root, tmp_path / 'old.json', 'fixture', 'fixture', {'fixture'})
    path.chmod(0o600)
    with pytest.raises(AssertionError):
        adapter.run_native(root, tmp_path / 'new.json', 'fixture', 'fixture', {'fixture'})


def test_console_records_are_still_skipped():
    from wandb.proto import wandb_internal_pb2 as pb
    thread = sync.SyncThread([], skip_console=True)
    value = pb.Record(); value.output.line = 'synthetic console'
    _, _, skipped = thread._parse_pb(value.SerializeToString())
    assert skipped is True
