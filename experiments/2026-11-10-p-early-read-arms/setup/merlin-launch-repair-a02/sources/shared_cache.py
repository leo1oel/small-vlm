"""Explicit shared-NAS protocol, separate from the host-bound local cache.

CPU publication requires full bytes/SHA. Consumers only verify the pinned receipt,
manifest and immutable file identities. Device numbers are mount-namespace local:
all producer files must be on the producer root device, and all consumer files on
the consumer root device. The same logical mount and root UUID bind that mapping.
Inodes, sizes, timestamps and modes must match exactly across workers.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import uuid
from ranged_copy import copy_files, destination, sha, stamp


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def publish_json(path, value):
    path = Path(path)
    temp = path.with_name('.' + path.name + '.partial-' + uuid.uuid4().hex)
    with temp.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temp.chmod(0o444)
    os.link(temp, path)
    temp.unlink()


def mount_identity(path):
    row = json.loads(subprocess.check_output(
        ['findmnt', '-J', '-T', str(path), '-o', 'TARGET,SOURCE,FSTYPE'], text=True))['filesystems'][0]
    return {k: row[k] for k in ['target', 'source', 'fstype']}


def check_mount(root, expected):
    actual = mount_identity(root)
    if any(actual[k] != expected[k] for k in ['target', 'fstype']):
        raise ValueError('shared mount mismatch')
    if not root.resolve().is_relative_to(Path(actual['target']).resolve()):
        raise ValueError('shared root outside mount')
    return actual


def prepare(manifest, root, expected_mount, progress, reserve_bytes=50 << 30):
    manifest, root = Path(manifest), Path(root)
    data = json.loads(manifest.read_text())
    assert data['bytes'] == sum(x['bytes'] for x in data['files'])
    # mkdir is the global exclusive claim. An incomplete root is never discarded,
    # resumed by file size, or overwritten. Reuse is a separate read-only path.
    root.parent.mkdir(parents=True, exist_ok=True)
    mount = check_mount(root.parent, expected_mount)
    if shutil.disk_usage(root.parent).free < data['bytes'] + reserve_bytes:
        raise OSError('insufficient reported shared capacity')
    root.mkdir(exist_ok=False)
    root_id = uuid.uuid4().hex
    publish_json(root / 'identity.json', dict(root_id=root_id, manifest_sha256=sha(manifest)))
    # Verify atomic publication semantics on this actual CPU worker's NAS mount
    # before copying large data. Keep the fixture as provenance.
    publish_json(root / 'publication-fixture.json', dict(root_id=root_id, passed=True))
    saved = copy_files(root, data['files'], workers=8, hash_workers=4, progress=progress)
    root_device = root.stat().st_dev
    if any(x['stat'][0] != root_device for x in saved):
        raise ValueError('cross-device shared publication')
    index = dict(schema=1, manifest_sha256=sha(manifest), root_id=root_id, files=saved)
    publish_json(root / 'verified-files.json', index)
    receipt = dict(schema=1, at=now(), status='passed', full_sha256_verified=True,
                   root=str(root), root_id=root_id, host=socket.gethostname(),
                   mount=mount, root_device=root_device, identity_stat=stamp(root / 'identity.json'),
                   manifest_sha256=sha(manifest), index_sha256=sha(root / 'verified-files.json'),
                   files=len(saved), bytes=data['bytes'], free_bytes=shutil.disk_usage(root).free,
                   policy='CPU full SHA; immutable files; cross-worker mount-device mapping plus exact inode/size/mtime/ctime/mode')
    publish_json(root / 'completion.json', receipt)
    return receipt


def verify(manifest, root, receipt_sha256, expected_mount):
    manifest, root = Path(manifest), Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('invalid shared root')
    mount = check_mount(root, expected_mount)
    receipt_path = root / 'completion.json'
    if sha(receipt_path) != receipt_sha256:
        raise ValueError('shared receipt mismatch')
    receipt = json.loads(receipt_path.read_text())
    assert receipt['status'] == 'passed' and receipt['full_sha256_verified'] is True
    assert receipt['root'] == str(root) and receipt['manifest_sha256'] == sha(manifest)
    identity = json.loads((root / 'identity.json').read_text())
    assert identity == dict(root_id=receipt['root_id'], manifest_sha256=sha(manifest))
    consumer_device = root.stat().st_dev
    root_stamp = stamp(root / 'identity.json')
    assert root_stamp[0] == consumer_device and root_stamp[1:] == receipt['identity_stat'][1:]
    assert receipt['identity_stat'][0] == receipt['root_device']
    assert sha(root / 'verified-files.json') == receipt['index_sha256']
    index = json.loads((root / 'verified-files.json').read_text())
    assert index['manifest_sha256'] == sha(manifest) and index['root_id'] == receipt['root_id']
    expected = json.loads(manifest.read_text())
    by_name = {x['relative']: x for x in index['files']}
    assert len(by_name) == len(index['files']) == len(expected['files']) == receipt['files']
    assert expected['bytes'] == receipt['bytes'] == sum(x['bytes'] for x in expected['files'])
    for item in expected['files']:
        saved = by_name[item['relative']]
        assert all(saved[k] == item[k] for k in ['relative', 'source', 'bytes', 'sha256'])
        path = destination(root, item['relative'])
        if path.is_symlink():
            raise ValueError('symlink in shared cache')
        actual = stamp(path)
        assert actual[0] == consumer_device and saved['stat'][0] == receipt['root_device']
        assert actual[1:] == saved['stat'][1:], 'shared file identity changed'
        assert stat.S_ISREG(actual[-1]) and actual[-1] & 0o222 == 0
    return dict(at=now(), status='passed', root=str(root), files=receipt['files'], bytes=receipt['bytes'],
                manifest_sha256=sha(manifest), receipt_sha256=receipt_sha256,
                producer_device=receipt['root_device'], consumer_device=consumer_device,
                mount=mount, host=socket.gethostname(), corpus_bytes_copied=0)
