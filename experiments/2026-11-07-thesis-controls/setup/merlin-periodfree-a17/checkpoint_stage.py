"""Copy a retained checkpoint once; source-stream SHA plus local SHA, no optimizer.

Caller holds the existing worker staging lock. A single source stream keeps the
global eight-reader limit. Partial directories remain fail-closed and preserved.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

from ranged_copy import sha, stamp


def create(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def validate_source(path, item):
    assert path.is_file() and not path.is_symlink()
    actual = stamp(path)
    assert actual[1:] == item['identity'], 'retained checkpoint source identity changed'
    return actual


def stage(manifest_path, root, progress=None, check_filesystem=True):
    manifest_path, root = Path(manifest_path), Path(root)
    spec = json.loads(manifest_path.read_text())
    source = Path(spec['checkpoint'])
    digest = sha(manifest_path)
    files = spec['files']
    assert files and len({f['name'] for f in files}) == len(files)
    assert all(Path(f['name']).name == f['name'] and not f['name'].startswith(('optimizer', 'rng_state', 'scheduler', '.')) for f in files)
    for f in files:
        validate_source(source / f['name'], f)
    if (root / 'cache-complete.json').exists():
        ready = json.loads((root / 'cache-complete.json').read_text())
        assert ready['manifest_sha256'] == digest and ready['host'] == socket.gethostname()
        assert ready['full_sha256_verified'] and ready['status'] == 'passed'
        assert {f['name'] for f in ready['files']} == {f['name'] for f in files}
        for f in ready['files']:
            assert stamp(root / f['name']) == f['local_stat']
            assert stamp(source / f['name']) == f['source_stat']
        return ready
    assert not root.exists(), 'partial checkpoint cache retained; do not overwrite'
    root.parent.mkdir(parents=True, exist_ok=True)
    mount = None
    if check_filesystem:
        mount = json.loads(subprocess.check_output(['findmnt', '--json', '--target', str(root.parent), '--output', 'TARGET,SOURCE,FSTYPE'], text=True))['filesystems'][0]
        assert mount['fstype'].lower() not in ['tmpfs','ramfs','nfs','nfs4','cifs','smb3','fuse','fuse.blobfuse','virtio_pfs_010309'] and ':' not in mount['source']
    total = sum(f['bytes'] for f in files)
    assert shutil.disk_usage(root.parent).free > total + (32 << 30)
    root.mkdir(); started = time.monotonic(); copied = 0; saved = []
    for item in files:
        src = source / item['name']; initial = validate_source(src, item)
        temp = root / (item['name'] + '.partial')
        hasher = hashlib.sha256(); count = 0
        with src.open('rb') as inp, temp.open('xb') as out:
            while True:
                block = inp.read(8 << 20)
                if not block:
                    break
                assert out.write(block) == len(block)
                hasher.update(block); count += len(block); copied += len(block)
            out.flush(); os.fsync(out.fileno())
        value = hasher.hexdigest()
        assert count == item['bytes'] and stamp(src) == initial
        assert sha(temp) == value, 'local checkpoint SHA differs from full source stream'
        if item.get('sha256'):
            assert value == item['sha256'], 'checkpoint differs from accepted audit'
        saved.append(dict(name=item['name'], bytes=count, sha256=value, source_stat=initial))
        if progress:
            elapsed = max(.001, time.monotonic() - started)
            progress(dict(phase='checkpoint-copy', copied_bytes=copied, total_bytes=total, elapsed_s=elapsed, mib_s=copied / elapsed / (1 << 20), free_bytes=shutil.disk_usage(root).free, read_workers=1))
    for f in saved:
        assert stamp(source / f['name']) == f['source_stat']
    for f in saved:
        partial, final = root / (f['name'] + '.partial'), root / f['name']
        partial.chmod(0o444); os.link(partial, final); partial.unlink()
        f['local_stat'] = stamp(final)
    ready = dict(status='passed', full_sha256_verified=True, manifest_sha256=digest, host=socket.gethostname(), source=str(source), local_root=str(root), bytes=total, files=saved, filesystem=mount, seconds=time.monotonic()-started)
    create(root / 'cache-complete.json', ready)
    return stage(manifest_path, root, progress, check_filesystem)
