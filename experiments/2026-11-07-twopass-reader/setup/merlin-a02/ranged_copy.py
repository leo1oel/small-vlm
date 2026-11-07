"""Bounded NAS reads into verified, atomically published worker-local files.

This is input staging only. It neither launches work nor changes model/data bytes.
Keep the caller's disk-space, local-filesystem, manifest and cache-reuse gates.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import time

BUFFER = 8 << 20


def stamp(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(BUFFER), b''):
            h.update(b)
    return h.hexdigest()


def destination(root, relative):
    name = Path(relative)
    if not relative or name.is_absolute() or '..' in name.parts or name == Path('.'):
        raise ValueError('unsafe cache destination')
    dest = root / name
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError('cache destination escapes root')
    return dest


def _bounded(pool, fn, items, limit):
    """Do not queue one future per chunk of an arbitrarily large corpus."""
    items = iter(items)
    pending = set()
    exhausted = False
    while pending or not exhausted:
        while len(pending) < limit and not exhausted:
            try:
                item = next(items)
            except StopIteration:
                exhausted = True
            else:
                pending.add(pool.submit(fn, item))
        if not pending:
            return
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            yield future.result()


def _copy_range(task):
    record, offset, length = task
    with record['source'].open('rb') as src, record['temp'].open('r+b') as dst:
        src.seek(offset)
        dst.seek(offset)
        remaining = length
        while remaining:
            block = src.read(min(BUFFER, remaining))
            if not block:
                raise IOError('short source read: ' + str(record['source']))
            if dst.write(block) != len(block):
                raise IOError('short local write')
            remaining -= len(block)
    return length


def _verify(record):
    source, temp, item = record['source'], record['temp'], record['item']
    if stamp(source) != record['source_stat']:
        raise ValueError('source changed during copy: ' + item['relative'])
    with temp.open('rb') as f:
        os.fsync(f.fileno())
    if temp.stat().st_size != item['bytes'] or sha(temp) != item['sha256']:
        raise ValueError('copied file failed SHA256: ' + item['relative'])
    if stamp(source) != record['source_stat']:
        raise ValueError('source changed during verification: ' + item['relative'])
    return record


def copy_files(root, files, workers=8, chunk_bytes=128 << 20, hash_workers=2, progress=None):
    """Copy a pinned model manifest with one global pool, then verify all files.

    At most `workers` source reads across all files; no nested thread pools.
    Failed partial files are retained for diagnosis, never silently reused.
    All files pass SHA256 before any final filename becomes visible. The caller
    writes the whole-cache completion marker only after this function returns.
    """
    if not 1 <= workers <= 32 or not 1 <= hash_workers <= 4 or chunk_bytes <= 0:
        raise ValueError('invalid bounded copy settings')
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError('cache root must be an existing real directory')
    records, names, parent_names = [], set(), set()
    # Validate every input before creating even partial files.
    for item in files:
        dest = destination(root, item['relative'])
        if dest in names or dest in parent_names or any(p in names for p in dest.parents):
            raise ValueError('duplicate or overlapping destinations')
        names.add(dest)
        parent_names.update(dest.parents)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError('refusing to overwrite local cache: ' + str(dest))
        if type(item['bytes']) is not int or item['bytes'] < 0 or not re.fullmatch('[0-9a-f]{64}', item['sha256']):
            raise ValueError('invalid manifest identity')
        source = Path(item['source'])
        before = stamp(source)
        if not stat.S_ISREG(before[-1]) or before[2] != item['bytes']:
            raise ValueError('source size/type mismatch: ' + item['relative'])
        records.append(dict(item=dict(item), source=source, source_stat=before, dest=dest))
    for record in records:
        dest = record['dest']
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.' + dest.name + '.partial-', dir=dest.parent)
        record['temp'] = Path(name)
        with os.fdopen(fd, 'wb') as f:
            f.truncate(record['item']['bytes'])
    # Large files first: a final large model shard can still use the full pool.
    records.sort(key=lambda r: -r['item']['bytes'])
    tasks = ((r, off, min(chunk_bytes, r['item']['bytes'] - off))
             for r in records for off in range(0, r['item']['bytes'], chunk_bytes))
    total = sum(r['item']['bytes'] for r in records)
    started, copied = time.monotonic(), 0
    lock, stop = threading.Lock(), threading.Event()
    phase = ['copying']

    def emit(state):
        if progress:
            elapsed = max(.001, time.monotonic() - started)
            with lock:
                n = copied
            progress(dict(state=state, copied_bytes=n, total_bytes=total,
                          elapsed_s=round(elapsed, 1), mib_s=round(n / elapsed / (1 << 20), 1),
                          read_workers=workers, chunk_bytes=chunk_bytes))

    def ticker():
        while not stop.wait(30):
            emit(phase[0])

    monitor = threading.Thread(target=ticker, daemon=True)
    monitor.start()
    try:
        emit('copying')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for length in _bounded(pool, _copy_range, tasks, workers * 2):
                with lock:
                    copied += length
        if copied != total:
            raise ValueError('aggregate copy byte count mismatch')
        phase[0] = 'verifying'
        emit(phase[0])
        with ThreadPoolExecutor(max_workers=hash_workers) as pool:
            list(_bounded(pool, _verify, records, hash_workers * 2))
        # No overwrite, even if a competing process created a destination while
        # the copy was in progress. Hard links stay on this local filesystem.
        saved = []
        for record in records:
            temp, dest, item = record['temp'], record['dest'], record['item']
            if stamp(record['source']) != record['source_stat']:
                raise ValueError('source changed before publish: ' + item['relative'])
            temp.chmod(0o444)
            os.link(temp, dest)
            temp.unlink()
            saved.append(dict(relative=item['relative'], source=item['source'], bytes=item['bytes'],
                              sha256=item['sha256'], stat=stamp(dest)))
        emit('verified')
        return saved
    finally:
        stop.set()
        monitor.join()
