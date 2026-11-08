"""Bounded LFS PUTs for verified worker-local files; no NAS copying or new protocol."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import stat
import threading
import time
from urllib.parse import parse_qs, urlsplit

import httpx

STREAMS = 8
ATTEMPTS = 3
BLOCK = 1 << 20
SDK_SHA = {
    'lfs.py': 'f3299834745782f81450cf70d040270bebe448e3aaff510524424da1ebe8784f',
    '_commit_api.py': '250ed0e5a5a39383974cab5baae08a964e60f3f40c394c0d13a52e119e1f5f39',
    'hf_api.py': '1e729584fb1ecfc1889e881e0a4e3cf3d8088b81cc7558ff53d2101cae0f1b11',
}
_INSTALL = threading.Lock()


class IntegrityFailure(RuntimeError):
    pass


class TransportFailure(RuntimeError):
    pass


class UploadAborted(RuntimeError):
    pass


def require(value, message):
    if not value:
        raise IntegrityFailure(message)


def identity(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode]


def fd_identity(fd):
    s = os.fstat(fd)
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode]


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b''):
            digest.update(chunk)
    return digest.hexdigest()


class Body:
    """One attempt, one independently opened descriptor, one exact byte interval."""
    def __init__(self, record, offset, length):
        self.record = record
        self.offset = offset
        self.length = length
        self.count = 0
        self.digest = hashlib.sha256()
        self.fd = None

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __iter__(self):
        require(self.count == 0, 'request body cannot be reused')
        path = self.record['local']
        require(identity(path) == self.record['stat'], 'cache identity changed before PUT')
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(path, flags)
        self.fd = fd
        try:
            require(fd_identity(fd) == self.record['stat'], 'descriptor identity differs')
            require(0 <= self.offset <= self.offset + self.length <= self.record['bytes'], 'invalid byte interval')
            os.lseek(fd, self.offset, os.SEEK_SET)
            while self.count < self.length:
                value = os.read(fd, min(BLOCK, self.length - self.count))
                require(bool(value), 'short local body')
                self.count += len(value)
                self.digest.update(value)
                yield value
            require(fd_identity(fd) == self.record['stat'], 'descriptor changed during PUT')
            require(identity(path) == self.record['stat'], 'cache identity changed during PUT')
        finally:
            self.close()


class BoundedLFS:
    """One create_commit context; every file shares the same eight PUT workers."""
    def __init__(self, staged, batch_files, rows, emit, *, expected_paths=None, fixture_origin=None, retry_wait=(1.0, 2.0)):
        self.staged = Path(staged).resolve()
        self.batch_files = batch_files
        self.rows = rows
        self.expected_paths = set(expected_paths if expected_paths is not None else [row['path'] for row in rows])
        require(bool(self.expected_paths), 'empty commit context')
        self.emit = emit
        self.fixture_origin = fixture_origin
        self.retry_wait = retry_wait
        require(len(retry_wait) == 2 and all(0 <= x <= 10 for x in retry_wait), 'invalid retry bound')
        self.aborted = threading.Event()
        self.lock = threading.Lock()
        self.accepted = set()
        self.accepted_bytes = 0
        self.active = 0
        self.max_active = 0
        self.started = time.monotonic()
        self.originals = []
        self.records = {}

    def _event(self, phase, **fields):
        with self.lock:
            elapsed = time.monotonic() - self.started
            state = dict(accepted_bytes=self.accepted_bytes, elapsed_s=round(elapsed, 4),
                         accepted_mib_s=round(self.accepted_bytes / (1 << 20) / max(elapsed, .001), 4),
                         active_puts=self.active, max_active_puts=self.max_active, put_limit=STREAMS)
        self.emit(phase, **state, **fields)

    def progress(self):
        self._event('lfs-upload-progress')

    def _cache_records(self):
        marker = json.loads((self.staged / 'complete.json').read_text())
        expected_key = hashlib.sha256(json.dumps(self.batch_files, sort_keys=True).encode()).hexdigest()
        require(marker['identity'] == expected_key, 'cache manifest identity differs')
        source = {row['relative']: row for row in self.batch_files}
        saved = {row['relative']: row for row in marker['files']}
        require(len(source) == len(self.batch_files) == len(saved) == len(marker['files']) == len(self.rows), 'cache cardinality differs')
        require(set(source) == set(saved), 'cache paths differ')
        rows = {str(Path(row['local']).resolve()): row for row in self.rows}
        require(len(rows) == len(self.rows), 'duplicate local path')
        for relative, want in source.items():
            rel = Path(relative)
            require(not rel.is_absolute() and '..' not in rel.parts, 'unsafe cache-relative path')
            local = self.staged / rel
            require(not local.is_symlink() and local.resolve().is_relative_to(self.staged), 'nonlocal or symlink cache')
            path = str(local.resolve())
            old = saved[relative]
            require(all(old[k] == want[k] for k in ('relative', 'source', 'bytes', 'sha256')), 'cache payload differs')
            require(path in rows and all(rows[path][k] == want[k] for k in ('bytes', 'sha256')), 'upload row differs')
            require(stat.S_ISREG(old['stat'][5]), 'cache is not a regular file')
            if want.get('source_stat') is not None:
                require(old['source_stat'][1:] == want['source_stat'][1:], 'original source identity differs')
            record = dict(local=path, stat=old['stat'], source=old['source'], source_stat=old['source_stat'],
                          bytes=want['bytes'], sha256=want['sha256'], path_in_repo=rows[path]['path'],
                          file_key=hashlib.sha256(rows[path]['path'].encode()).hexdigest()[:20])
            self.records[path] = record
        self._check_cache(full_sha=True)

    def _check_cache(self, full_sha=False):
        for record in self.records.values():
            require(identity(record['source']) == record['source_stat'], 'source identity changed')
            require(identity(record['local']) == record['stat'], 'cache identity changed')
            if full_sha:
                require(file_sha(record['local']) == record['sha256'], 'cache full SHA differs')
                require(identity(record['local']) == record['stat'], 'cache changed during full SHA')

    def _record(self, operation):
        require(isinstance(operation.path_or_fileobj, (str, Path)), 'non-path upload refused')
        path = str(Path(operation.path_or_fileobj).resolve())
        require(path in self.records, 'file is outside verified local cache')
        record = self.records[path]
        require(operation.path_in_repo == record['path_in_repo'], 'repository path differs')
        require(operation.upload_info.size == record['bytes'], 'SDK byte count differs')
        require(operation.upload_info.sha256.hex() == record['sha256'], 'SDK full SHA differs')
        require(identity(path) == record['stat'], 'cache identity changed before LFS')
        return record

    def _url(self, value, number=None):
        parsed = urlsplit(value)
        local_fixture = self.fixture_origin and value.startswith(self.fixture_origin + '/')
        require(parsed.scheme == 'https' or (local_fixture and parsed.hostname == '127.0.0.1'), 'non-HTTPS PUT refused')
        require(bool(parsed.netloc) and not parsed.username and not parsed.password and not parsed.fragment, 'invalid PUT endpoint')
        parts = parse_qs(parsed.query).get('partNumber')
        if parts is not None and number is not None:
            require(parts == [str(number)], 'signed part number differs')

    def _sorted_urls(self, header, upload_info, chunk_size):
        require(isinstance(chunk_size, int) and chunk_size > 0, 'invalid part size')
        numbered = [key for key in header if isinstance(key, str) and key.isdigit()]
        count = (upload_info.size + chunk_size - 1) // chunk_size
        numbers = [int(key, 10) for key in numbered]
        require(set(numbers) == set(range(1, count + 1)) and len(numbers) == count, 'missing or duplicate numeric part number')
        urls = self.saved_sorted(header=header, upload_info=upload_info, chunk_size=chunk_size)
        require(len(urls) == len(set(urls)) == count, 'duplicate part endpoint')
        for i, url in enumerate(urls, 1):
            self._url(url, i)
        return urls

    def _partition(self, record, chunk_size):
        require(chunk_size > 0 and record['bytes'] > 0, 'empty LFS body or invalid chunk')
        whole = hashlib.sha256()
        results = []
        require(identity(record['local']) == record['stat'], 'cache changed before partition check')
        with open(record['local'], 'rb') as stream:
            offset = 0
            while offset < record['bytes']:
                size = min(chunk_size, record['bytes'] - offset)
                digest = hashlib.sha256()
                count = 0
                while count < size:
                    block = stream.read(min(BLOCK, size - count))
                    require(bool(block), 'short partition')
                    count += len(block)
                    digest.update(block)
                    whole.update(block)
                results.append((offset, size, digest.hexdigest()))
                offset += size
            require(stream.read(1) == b'', 'long partition source')
        require(whole.hexdigest() == record['sha256'], 'partition full SHA differs')
        require(identity(record['local']) == record['stat'], 'cache changed during partition check')
        self._event('lfs-partition-verified', file_key=record['file_key'], parts=len(results), bytes=record['bytes'])
        return results

    def _put(self, record, number, url, interval, require_etag=True):
        offset, length, expected_sha = interval
        self._url(url, number)
        last_class = None
        for attempt in range(1, ATTEMPTS + 1):
            if self.aborted.is_set():
                raise UploadAborted('another part failed')
            body = Body(record, offset, length)
            status = None
            try:
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                    require(self.active <= STREAMS, 'global PUT concurrency exceeded')
                self._event('lfs-part-put-start', file_key=record['file_key'], part=number,
                            offset=offset, bytes=length, attempt=attempt, max_attempts=ATTEMPTS)
                try:
                    response = self.client.put(url, content=body, headers={'Content-Length': str(length)}, follow_redirects=False)
                    status = response.status_code
                finally:
                    body.close()
                    with self.lock:
                        self.active -= 1
                require(body.count == length and body.digest.hexdigest() == expected_sha, 'transmitted interval bytes/SHA differs')
                require(identity(record['local']) == record['stat'], 'cache identity changed after PUT')
                if status in (408, 429, 500, 502, 503, 504):
                    last_class = 'TransientHTTPStatus'
                elif not 200 <= status < 300:
                    raise TransportFailure('non-retryable PUT status')
                else:
                    etag = response.headers.get('etag')
                    if require_etag:
                        require(isinstance(etag, str) and bool(etag) and '\n' not in etag and '\r' not in etag, 'missing or invalid ETag')
                    key = (record['file_key'], number)
                    with self.lock:
                        require(key not in self.accepted, 'duplicate accepted part')
                        self.accepted.add(key)
                        self.accepted_bytes += length
                    self._event('lfs-part-put-accepted', file_key=record['file_key'], part=number,
                                offset=offset, bytes=length, attempt=attempt, status=status)
                    return {'etag': etag}
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as error:
                last_class = type(error).__name__
            except BaseException as error:
                self.aborted.set()
                self._event('lfs-part-put-failed', file_key=record['file_key'], part=number, offset=offset,
                            bytes=length, attempt=attempt, error_class=type(error).__name__, status=status)
                raise
            self._event('lfs-part-put-retryable', file_key=record['file_key'], part=number, offset=offset,
                        bytes=length, attempt=attempt, max_attempts=ATTEMPTS, error_class=last_class, status=status)
            if attempt == ATTEMPTS:
                self.aborted.set()
                raise TransportFailure('PUT retries exhausted') from None
            if self.aborted.wait(self.retry_wait[attempt - 1]):
                raise UploadAborted('another part failed')
        raise TransportFailure('unreachable PUT state')

    def _parts(self, operation, sorted_parts_urls, chunk_size):
        record = self._record(operation)
        intervals = self._partition(record, chunk_size)
        require(len(intervals) == len(sorted_parts_urls), 'part interval count differs')
        futures = {self.pool.submit(self._put, record, i + 1, url, interval): i
                   for i, (url, interval) in enumerate(zip(sorted_parts_urls, intervals))}
        headers = [None] * len(intervals)
        try:
            for future in concurrent.futures.as_completed(futures):
                headers[futures[future]] = future.result()
            require(not self.aborted.is_set() and all(header is not None for header in headers), 'incomplete parts')
            require(identity(record['local']) == record['stat'], 'cache changed before multipart completion')
            self._event('lfs-file-parts-accepted', file_key=record['file_key'], parts=len(headers), bytes=record['bytes'])
            return headers
        except BaseException:
            self.aborted.set()
            for future in futures:
                future.cancel()
            raise

    def _single(self, operation, upload_url):
        record = self._record(operation)
        interval = self._partition(record, record['bytes'])[0]
        self.pool.submit(self._put, record, 1, upload_url, interval, False).result()
        require(not self.aborted.is_set(), 'another file failed')

    def _commit(self, **kwargs):
        require(not self.aborted.is_set(), 'failed parts prohibit commit')
        operations = list(kwargs['operations'])
        require(len(operations) == len(self.expected_paths) and
                {operation.path_in_repo for operation in operations} == self.expected_paths, 'missing or unexpected commit operations')
        for operation in operations:
            self._record(operation)
            require(not operation._should_ignore, 'ignored payload prohibits commit')
        self._check_cache(full_sha=True)
        self._event('lfs-precommit-integrity-passed', files=len(operations))
        kwargs['operations'] = operations
        require(not kwargs.get('retry_on_error', False), 'Git commit retry refused')
        return self.saved_commit(**kwargs)

    def __enter__(self):
        require(_INSTALL.acquire(blocking=False), 'another upload context is installed')
        self.pool = None
        self.client = None
        try:
            import huggingface_hub
            import huggingface_hub._commit_api as commit_api
            import huggingface_hub.hf_api as hf_api
            import huggingface_hub.lfs as lfs
            from huggingface_hub.utils._runtime import is_xet_available
            require(huggingface_hub.__version__ == '1.30.0' and httpx.__version__ == '0.28.1', 'SDK identity differs')
            require(not is_xet_available(), 'Xet must remain disabled')
            for module in (lfs, commit_api, hf_api):
                path = Path(module.__file__)
                require(file_sha(path) == SDK_SHA[path.name], 'pinned SDK source differs')
            require(hf_api._send_commit is commit_api._send_commit, 'SDK commit path differs')
            self._cache_records()
            self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=STREAMS)
            self.client = httpx.Client(timeout=httpx.Timeout(600, connect=30),
                                       limits=httpx.Limits(max_connections=STREAMS, max_keepalive_connections=STREAMS),
                                       follow_redirects=False)
            self.saved_sorted = lfs._get_sorted_parts_urls
            self.saved_commit = commit_api._send_commit
            for module, name, value in [(lfs, '_get_sorted_parts_urls', self._sorted_urls),
                                        (lfs, '_upload_parts_iteratively', self._parts),
                                        (lfs, '_upload_single_part', self._single),
                                        (commit_api, '_send_commit', self._commit),
                                        (hf_api, '_send_commit', self._commit)]:
                self.originals.append((module, name, getattr(module, name)))
                setattr(module, name, value)
            self._event('lfs-bounded-context-start', files=len(self.records), sdk='1.30.0', max_attempts=ATTEMPTS)
            return self
        except BaseException:
            self.__exit__(*__import__('sys').exc_info())
            raise

    def __exit__(self, kind, error, tb):
        if error is not None:
            self.aborted.set()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=error is not None)
        for module, name, value in reversed(self.originals):
            setattr(module, name, value)
        if self.client is not None:
            self.client.close()
        try:
            self._event('lfs-bounded-context-end', status='failed' if error is not None else 'passed',
                        error_class=kind.__name__ if kind is not None else None)
        finally:
            _INSTALL.release()
