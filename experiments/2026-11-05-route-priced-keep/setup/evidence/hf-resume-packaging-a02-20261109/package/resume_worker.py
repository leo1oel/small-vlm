"""CPU-only, lossless packaging of existing resume state; no HF writes or training."""
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import traceback

CHUNK = 8 << 20
STREAMS = 4


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def identity(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode]


def check_source(expected, actual):
    # Device ids identify this host's mounts. All other pinned fields remain exact.
    assert expected[1:] == actual[1:], 'source metadata changed beyond mount-local device'
    assert stat.S_ISREG(actual[5]), 'not a regular source file'


def hash_file(path):
    h = hashlib.sha256()
    n = 0
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            n += len(block)
            h.update(block)
    return n, h.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def safe_relative(value):
    path = Path(value)
    assert not path.is_absolute() and '..' not in path.parts
    assert str(path) not in ('', '.') and '.private.' not in str(path)
    return path


def verify_gzip(path, expected_bytes, expected_sha):
    h = hashlib.sha256()
    n = 0
    with gzip.open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            n += len(block)
            h.update(block)
    assert n == expected_bytes and h.hexdigest() == expected_sha, 'restore byte/SHA mismatch'
    return {'restored_bytes': n, 'restored_sha256': h.hexdigest()}


def compress_one(entry, local, output, update):
    source = Path(entry['source'])
    relative = safe_relative(entry['relative'])
    assert not source.is_symlink(), 'symlink source refused'
    before = identity(source)
    check_source(entry['source_stat'], before)
    assert before[2] == entry['bytes']
    target = Path(output) / relative.with_name(relative.name + '.gz')
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.partial')
    record = target.with_name(target.name + '.json')
    assert not target.exists() and not partial.exists() and not record.exists(), 'existing output preserved'
    compressed = Path(local) / relative.with_name(relative.name + '.gz')
    compressed.parent.mkdir(parents=True, exist_ok=True)
    staging = compressed.with_name(compressed.name + '.partial')
    assert not compressed.exists() and not staging.exists(), 'existing local partial preserved'
    h = hashlib.sha256()
    raw_bytes = 0
    with source.open('rb') as reader, staging.open('xb') as destination:
        with gzip.GzipFile(filename='', mode='wb', fileobj=destination, compresslevel=6, mtime=0) as writer:
            while True:
                block = reader.read(CHUNK)
                if not block:
                    break
                writer.write(block)
                raw_bytes += len(block)
                h.update(block)
                update('source-read', len(block), 0)
        destination.flush()
        os.fsync(destination.fileno())
    assert raw_bytes == entry['bytes'] and identity(source) == before, 'source changed during compression'
    original_sha = h.hexdigest()
    restore = verify_gzip(staging, raw_bytes, original_sha)
    compressed_bytes, compressed_sha = hash_file(staging)
    os.replace(staging, compressed)
    local_identity = identity(compressed)
    out_hash = hashlib.sha256()
    copied = 0
    with compressed.open('rb') as reader, partial.open('xb') as writer:
        for block in iter(lambda: reader.read(CHUNK), b''):
            writer.write(block)
            out_hash.update(block)
            copied += len(block)
        writer.flush()
        os.fsync(writer.fileno())
    assert copied == compressed_bytes and out_hash.hexdigest() == compressed_sha
    assert identity(compressed) == local_identity and identity(source) == before
    # Read the actual persistent destination, then publish only complete bytes.
    assert hash_file(partial) == (compressed_bytes, compressed_sha)
    os.replace(partial, target)
    result = dict(source=str(source), relative=str(relative), source_bytes=raw_bytes,
                  source_sha256=original_sha, source_worker_stat=before,
                  archive=str(target), archive_bytes=compressed_bytes,
                  archive_sha256=compressed_sha, archive_worker_stat=identity(target),
                  compression='gzip-6', restore=restore, persistent_full_sha_verified=True)
    write_json(record, result)
    update('file-verified', 0, compressed_bytes)
    return result


def run_bounded(entries, local, output, update, worker=compress_one):
    with concurrent.futures.ThreadPoolExecutor(max_workers=STREAMS) as pool:
        futures = [pool.submit(worker, entry, local, output, update) for entry in entries]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def main(config_path, config_sha):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    assert hash_file(config_path)[1] == config_sha
    config = json.loads(Path(config_path).read_text())
    assert config['nas_read_streams'] == STREAMS == 4
    package = Path(__file__).resolve().parent
    for name, expected in config['sources'].items():
        assert hash_file(package / name)[1] == expected
    control = Path(config['control'])
    assert control.exists()
    with (control / 'start.json').open('x') as stream:
        json.dump(dict(at=now(), host=socket.gethostname(), gpus=0, cpus=8,
                       config_sha256=config_sha, kind='resume-lossless-packaging'), stream)
    plan = json.loads((package / 'PLAN.json').read_text())
    entries = plan['files']
    assert len(entries) == 715 and sum(x['bytes'] for x in entries) == 417236919014
    local = Path(config['local'])
    local.mkdir(parents=True, exist_ok=False)
    output = Path(config['output'])
    assert not output.exists(), 'existing persistent output preserved'
    output.parent.mkdir(parents=True, exist_ok=True)
    fs = subprocess.check_output(['findmnt', '-n', '-o', 'FSTYPE', '--target', str(local)], text=True).strip()
    assert fs in ('overlay', 'ext4', 'xfs', 'btrfs'), 'worker destination is not local disk'
    required = int(plan['source_bytes'] * 1.02) + 100_000_000_000
    assert shutil.disk_usage(local).free >= required
    assert shutil.disk_usage(output.parent).free >= required
    write_json(control / 'worker-disk.json', dict(at=now(), local=str(local), filesystem=fs,
               local_free_bytes=shutil.disk_usage(local).free,
               persistent_free_bytes=shutil.disk_usage(output.parent).free,
               required_free_bytes=required, mount_capacity_not_account_quota=True))
    rows = []
    for entry in entries:
        actual = identity(entry['source'])
        rows.append(dict(source=entry['source'], expected=entry['source_stat'], actual=actual,
                         differences=[i for i in range(6) if entry['source_stat'][i] != actual[i]]))
    write_json(control / 'source-preflight.json', dict(at=now(), fields=['device', 'inode', 'bytes', 'mtime_ns', 'ctime_ns', 'mode'], files=rows))
    for row in rows:
        check_source(row['expected'], row['actual'])
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    counters = dict(source_bytes_read=0, files_verified=0, archive_bytes_verified=0)
    lock = threading.Lock()
    stop = threading.Event()

    def snapshot():
        with lock:
            values = dict(counters)
        elapsed = time.monotonic() - started
        return dict(at=now(), phase='compress-verify-publish', **values,
                    source_bytes_total=plan['source_bytes'], files_total=len(entries),
                    elapsed_seconds=elapsed,
                    cumulative_source_mib_s=values['source_bytes_read'] / (1 << 20) / max(elapsed, .001),
                    local_free_bytes=shutil.disk_usage(local).free,
                    persistent_free_bytes=shutil.disk_usage(output).free,
                    nas_read_stream_limit=STREAMS, hf_uploads=0)

    def update(phase, raw, compressed):
        with lock:
            counters['source_bytes_read'] += raw
            counters['archive_bytes_verified'] += compressed
            counters['files_verified'] += int(phase == 'file-verified')

    def progress():
        write_json(control / 'progress.json', snapshot())

    def ticker():
        while not stop.wait(30):
            progress()

    progress()
    thread = threading.Thread(target=ticker, daemon=True)
    thread.start()
    try:
        results = run_bounded(entries, local, output, update)
    finally:
        stop.set()
        thread.join()
        progress()
    assert len(results) == 715 and sum(x['source_bytes'] for x in results) == 417236919014
    for result in results:
        assert identity(result['source']) == result['source_worker_stat'], 'source changed after publication'
        assert identity(result['archive']) == result['archive_worker_stat'], 'archive changed after verification'
    manifest = dict(at=now(), status='passed', source_bytes=plan['source_bytes'],
                    archive_bytes=sum(x['archive_bytes'] for x in results),
                    files=results, source_inventory_sha256=plan['source_inventory_sha256'],
                    training_changed=False, hf_uploaded=False, originals_preserved=True)
    write_json(output / 'MANIFEST.json', manifest)
    write_json(control / 'completion.json', dict(status='passed', at=now(), manifest=str(output / 'MANIFEST.json'),
               manifest_sha256=hash_file(output / 'MANIFEST.json')[1], source_files=715,
               source_bytes=plan['source_bytes'], archive_bytes=manifest['archive_bytes'],
               compression='gzip-6', full_restoration_verified=True, persistent_full_sha_verified=True,
               hf_uploaded=False, originals_preserved=True))


if __name__ == '__main__':
    try:
        main(sys.argv[1], sys.argv[2])
    except BaseException as error:
        result = dict(status='failed', at=now(), error_class=type(error).__name__,
                      frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name)
                              for f in traceback.extract_tb(error.__traceback__)],
                      partials_preserved=True, hf_uploaded=False)
        try:
            config = json.loads(Path(sys.argv[1]).read_text())
            write_json(Path(config['control']) / 'completion.json', result)
        except BaseException:
            pass
        print(json.dumps(result))
        sys.exit(2)
