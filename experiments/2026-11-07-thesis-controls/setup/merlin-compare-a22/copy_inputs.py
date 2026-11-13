"""Copy a small, pinned public metric set once; never reuse unverified partials."""
import hashlib
import os
from pathlib import Path
from contract import sha, validate_manifest
from ranged_copy import stamp


def copy_inputs(c, manifest, local):
    validate_manifest(c, manifest); local = Path(local); receipts = []
    assert local.is_dir() and not any(local.iterdir())
    for row in manifest['files']:
        source = Path(row['source']); assert not source.is_symlink()
        before = stamp(source)
        # NAS mount device numbers may differ between hosts; the pinned inode,
        # times, mode and bytes remain fixed. Full content SHA is always checked.
        assert before[1:] == row['source_stat'][1:]
        target = local / row['name']; target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists(); partial = target.with_name(target.name + '.partial')
        h = hashlib.sha256(); count = 0
        with source.open('rb') as src, partial.open('xb') as dst:
            for block in iter(lambda: src.read(1 << 20), b''):
                dst.write(block); h.update(block); count += len(block)
            dst.flush(); os.fsync(dst.fileno())
        assert count == row['bytes'] and h.hexdigest() == row['sha256'] == sha(partial)
        assert stamp(source) == before, 'source changed during copying'
        partial.rename(target)
        receipts.append(dict(name=row['name'], bytes=count, sha256=h.hexdigest()))
    return receipts
