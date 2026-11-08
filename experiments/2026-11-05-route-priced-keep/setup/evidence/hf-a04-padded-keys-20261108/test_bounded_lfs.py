"""Real 1.30.0 create_commit path against loopback HTTP, without credentials or Hub writes."""
import concurrent.futures
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_VERBOSITY'] = 'error'
logging.disable(logging.CRITICAL)

from huggingface_hub import CommitOperationAdd, HfApi
import huggingface_hub.lfs as lfs
from bounded_lfs import BoundedLFS, Body, IntegrityFailure, identity

PROOFS = []


class FixtureServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        self.fixture_errors.append(type(sys.exc_info()[1]).__name__)


class State:
    chunk = 32768

    def __init__(self, data):
        self.data = {hashlib.sha256(body).hexdigest(): body for body in data.values()}
        self.paths = {path: hashlib.sha256(body).hexdigest() for path, body in data.items()}
        self.lock = threading.Lock()
        self.active = 0
        self.maximum = 0
        self.attempts = {}
        self.bodies = {}
        self.done_order = []
        self.completions = []
        self.commits = []
        self.authorizations = []
        self.fault = None
        self.single = set()
        self.headers_fault = None
        self.padded_keys = False
        self.hook = None
        self.ignore = False


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def reply(self, status, data=None, etag=None):
        body = json.dumps(data or {}).encode()
        self.send_response(status)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Content-Type', 'application/json')
        if etag is not None:
            self.send_header('ETag', etag)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        s = self.server.state
        path = urlsplit(self.path).path
        raw = self.rfile.read(int(self.headers['Content-Length']))
        if '/preupload/' in path:
            request = json.loads(raw)
            return self.reply(200, {'files': [dict(path=row['path'], uploadMode='lfs', shouldIgnore=s.ignore)
                                             for row in request['files']]})
        if path.endswith('/info/lfs/objects/batch'):
            request = json.loads(raw)
            objects = []
            for row in request['objects']:
                oid = row['oid']
                if oid in s.single:
                    action = {'href': s.origin + '/single/' + oid}
                else:
                    count = (row['size'] + s.chunk - 1) // s.chunk
                    headers = {str(i): s.origin + f'/put/{oid}/{i}?partNumber={i}&fixture_signature=NEVER_LOG'
                               for i in range(1, count + 1)}
                    if s.headers_fault == 'missing-number':
                        headers[str(count + 1)] = headers.pop('1')
                    if s.headers_fault == 'duplicate-url' and count > 1:
                        headers['2'] = headers['1']
                    if s.headers_fault == 'range-number':
                        headers['1'] = headers['1'].replace('partNumber=1&', 'partNumber=9&')
                    if s.padded_keys:
                        headers = {str(int(k)).zfill(5): v for k, v in headers.items()}
                    if s.headers_fault == 'numeric-alias':
                        headers['00001'] = headers['1']
                    headers['chunk_size'] = str(s.chunk)
                    action = {'href': s.origin + '/complete/' + oid, 'header': headers}
                objects.append(dict(oid=oid, size=row['size'], actions={'upload': action}))
            if s.hook:
                s.hook()
            return self.reply(200, {'objects': objects, 'transfer': 'basic'})
        if path.startswith('/complete/'):
            oid = path.split('/')[-1]
            request = json.loads(raw)
            count = (len(s.data[oid]) + s.chunk - 1) // s.chunk
            expected = [{'partNumber': i, 'etag': f'"{oid[:12]}-{i}"'} for i in range(1, count + 1)]
            with s.lock:
                s.completions.append(request)
                good = request == {'oid': oid, 'parts': expected}
                good = good and all((oid, i) in s.bodies for i in range(1, count + 1))
                if good:
                    restored = b''.join(s.bodies[oid, i][-1] for i in range(1, count + 1))
                    good = restored == s.data[oid]
            return self.reply(200 if good else 400)
        if '/commit/' in path:
            rows = [json.loads(line) for line in raw.splitlines()]
            with s.lock:
                s.commits.append(rows)
            return self.reply(200, {'commitUrl': s.origin + '/datasets/fixture/repo/commit/' + 'b' * 40,
                                    'commitOid': 'b' * 40})
        self.reply(404)

    def do_PUT(self):
        s = self.server.state
        path = urlsplit(self.path).path
        parts = path.split('/')
        oid = parts[2]
        number = 1 if parts[1] == 'single' else int(parts[3])
        key = (oid, number)
        with s.lock:
            s.active += 1
            s.maximum = max(s.maximum, s.active)
            attempt = s.attempts.get(key, 0) + 1
            s.attempts[key] = attempt
            s.authorizations.append(self.headers.get('Authorization'))
        try:
            size = int(self.headers['Content-Length'])
            mid_interrupt = s.fault == 'disconnect-mid-once' and number == 1 and attempt == 1
            body = self.rfile.read(min(128, size) if mid_interrupt else size)
            with s.lock:
                s.bodies.setdefault(key, []).append(body)
            if mid_interrupt or (s.fault in ('disconnect-once', 'disconnect-always') and number == 1 and (attempt == 1 or s.fault == 'disconnect-always')):
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            time.sleep(.07 if number == 1 else .02)
            with s.lock:
                s.done_order.append(key)
            if s.fault in ('503-once', '503-always') and number == 1 and (attempt == 1 or s.fault == '503-always'):
                return self.reply(503)
            expected = s.data[oid] if parts[1] == 'single' else s.data[oid][(number - 1) * s.chunk:number * s.chunk]
            if body != expected or self.headers.get('Transfer-Encoding'):
                return self.reply(400)
            if s.fault == 'missing-etag' and number == 1:
                return self.reply(200)
            if s.fault == '403' and number == 1:
                return self.reply(403)
            return self.reply(200, etag=f'"{oid[:12]}-{number}"')
        finally:
            with s.lock:
                s.active -= 1


class BoundedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = {f'resume-20261108-a01/cp-{i}/optimizer.pt.gz': bytes((j * 7 + i) % 251 for j in range(32768 * 12 + 117 + i)) for i in range(2)}
        self.make_cache()
        self.state = State(self.data)
        self.server = FixtureServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.server.fixture_errors = []
        self.server.state = self.state
        self.state.origin = f'http://127.0.0.1:{self.server.server_address[1]}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.events = []
        self.addCleanup(self.proof)

    def proof(self):
        PROOFS.append(dict(test=self._testMethodName, actual_sdk_path='HfApi.create_commit/preupload/LFS/commit',
                           max_actual_http_puts=self.state.maximum, git_commit_requests=len(self.state.commits),
                           multipart_completion_requests=len(self.state.completions),
                           request_bodies=[dict(file_oid=oid, part=part,
                                                attempts=[dict(bytes=len(body), sha256=hashlib.sha256(body).hexdigest()) for body in bodies])
                                           for (oid, part), bodies in sorted(self.state.bodies.items())],
                           events=self.events, fixture_server_errors=self.server.fixture_errors))

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def make_cache(self):
        self.staged = self.root / 'cache'
        self.staged.mkdir()
        original = self.root / 'original'
        original.mkdir()
        self.batch = []
        self.rows = []
        saved = []
        for i, (path, body) in enumerate(self.data.items()):
            source = original / f'{i}.gz'
            source.write_bytes(body)
            local = self.staged / f'{i}.gz'
            local.write_bytes(body)
            row = dict(relative=local.name, source=str(source), bytes=len(body), sha256=hashlib.sha256(body).hexdigest(), source_stat=identity(source))
            self.batch.append(row)
            saved.append(dict(row, stat=identity(local)))
            self.rows.append(dict(path=path, local=str(local), bytes=len(body), sha256=row['sha256']))
        self.marker = dict(identity=hashlib.sha256(json.dumps(self.batch, sort_keys=True).encode()).hexdigest(), files=saved)
        (self.staged / 'complete.json').write_text(json.dumps(self.marker))

    def context(self, fixture=True):
        return BoundedLFS(self.staged, self.batch, self.rows, lambda phase, **fields: self.events.append(dict(phase=phase, **fields)),
                          fixture_origin=self.state.origin if fixture else None, retry_wait=(.001, .002))

    def commit(self, threads=2, fixture=True):
        api = HfApi(endpoint=self.state.origin, token=False)
        operations = [CommitOperationAdd(path_in_repo=row['path'], path_or_fileobj=row['local']) for row in self.rows]
        with self.context(fixture) as adapter:
            adapter.progress()
            result = api.create_commit('fixture/repo', operations=operations, repo_type='dataset',
                                       commit_message='CPU fixture', parent_commit='a' * 40, num_threads=threads)
            self.assertLessEqual(adapter.max_active, 8)
        return result

    def test_real_sdk_commit_bytes_order_global_budget(self):
        self.assertEqual(self.commit().oid, 'b' * 40)
        self.assertEqual(len(self.state.commits), 1)
        self.assertEqual(len(self.state.completions), 2)
        self.assertEqual(self.state.maximum, 8)
        self.assertNotEqual(self.state.done_order[0][1], 1)
        self.assertEqual(self.events[-1]['accepted_bytes'], sum(map(len, self.data.values())))
        self.assertTrue(all(value is None for value in self.state.authorizations))
        self.assertNotIn('NEVER_LOG', json.dumps(self.events))
        self.assertNotIn('http://', json.dumps(self.events))
        self.assertEqual(self.state.commits[0][0]['value']['parentCommit'], 'a' * 40)

    def test_actual_server_zero_padded_keys_pass_real_sdk(self):
        self.state.padded_keys = True
        self.assertEqual(self.commit().oid, 'b' * 40)
        self.assertEqual(len(self.state.commits), 1)
        self.assertEqual(len(self.state.completions), 2)
        self.assertEqual(self.state.maximum, 8)
        self.assertEqual(self.events[-1]['accepted_bytes'], sum(map(len, self.data.values())))

    def test_duplicate_numeric_alias_rejected_before_put(self):
        self.state.headers_fault = 'numeric-alias'
        with self.assertRaises(Exception): self.commit()
        self.assertEqual(self.state.attempts, {})
        self.assertEqual(self.state.commits, [])

    def test_padded_missing_number_rejected_before_put(self):
        self.state.headers_fault = 'missing-number'
        self.state.padded_keys = True
        with self.assertRaises(Exception): self.commit()
        self.assertEqual(self.state.attempts, {})
        self.assertEqual(self.state.commits, [])

    def test_global_budget_includes_single_part_files(self):
        self.state.single.add(next(iter(self.state.data)))
        self.commit(threads=12)
        self.assertLessEqual(self.state.maximum, 8)
        self.assertEqual(self.events[-1]['accepted_bytes'], sum(map(len, self.data.values())))

    def test_transient_503_retries_identical_body_once(self):
        self.state.fault = '503-once'
        self.commit()
        for key, values in self.state.bodies.items():
            self.assertTrue(all(body == values[0] for body in values))
            self.assertEqual(len(values), 2 if key[1] == 1 else 1)
        self.assertEqual(self.events[-1]['accepted_bytes'], sum(map(len, self.data.values())))

    def test_disconnect_retries_same_range(self):
        self.state.fault = 'disconnect-once'
        self.commit()
        self.assertTrue(all(len(bodies) <= 2 for bodies in self.state.bodies.values()))
        self.assertTrue(all(all(body == bodies[0] for body in bodies) for bodies in self.state.bodies.values()))

    def test_midbody_disconnect_retries_from_original_offset(self):
        self.state.fault = 'disconnect-mid-once'
        self.commit()
        for key, bodies in self.state.bodies.items():
            if key[1] == 1:
                self.assertEqual(len(bodies[0]), 128)
                self.assertEqual(bodies[-1], self.state.data[key[0]][:self.state.chunk])
            self.assertLessEqual(len(bodies), 3)

    def test_short_http_body_never_commits(self):
        def short(body):
            yield b'partial'
        with patch.object(Body, '__iter__', short), self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.commits, [])

    def test_full_sha_detects_corruption_even_if_cache_stat_was_rewritten(self):
        path = Path(self.rows[0]['local'])
        path.write_bytes(b'x' * path.stat().st_size)
        self.marker['files'][0]['stat'] = identity(path)
        (self.staged / 'complete.json').write_text(json.dumps(self.marker))
        with self.assertRaises(IntegrityFailure):
            self.commit()
        self.assertEqual(self.state.attempts, {})

    def test_independent_descriptors_are_closed(self):
        active = set()
        maximum = 0
        calls = 0
        lock = threading.Lock()
        original_open, original_close = os.open, os.close
        def opened(*args, **kwargs):
            nonlocal maximum, calls
            fd = original_open(*args, **kwargs)
            with lock:
                self.assertNotIn(fd, active)
                active.add(fd)
                maximum = max(maximum, len(active))
                calls += 1
            return fd
        def closed(fd):
            with lock:
                self.assertIn(fd, active)
                active.remove(fd)
            return original_close(fd)
        self.state.fault = 'disconnect-mid-once'
        with patch('bounded_lfs.os.open', opened), patch('bounded_lfs.os.close', closed):
            self.commit()
        self.assertFalse(active)
        self.assertGreater(calls, 2)
        self.assertLessEqual(maximum, 8)

    def test_retry_exhaustion_prevents_commit(self):
        self.state.fault = '503-always'
        with self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.commits, [])
        self.assertLessEqual(max(self.state.attempts.values()), 3)
        self.assertEqual(max(self.state.attempts.values()), 3)

    def test_permanent_disconnect_prevents_commit(self):
        self.state.fault = 'disconnect-always'
        with self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.commits, [])
        self.assertEqual(max(self.state.attempts.values()), 3)

    def test_missing_etag_is_not_retried_or_committed(self):
        self.state.fault = 'missing-etag'
        with self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.commits, [])
        self.assertTrue(all(value == 1 for value in self.state.attempts.values()))

    def test_basic_lfs_does_not_require_multipart_etag(self):
        self.state.single.update(self.state.data)
        self.state.fault = 'missing-etag'
        self.commit()
        self.assertEqual(len(self.state.commits), 1)

    def test_ignored_payload_prevents_git_commit(self):
        self.state.ignore = True
        with self.assertRaises(IntegrityFailure):
            self.commit()
        self.assertEqual(self.state.commits, [])

    def test_nonretryable_status_is_not_retried(self):
        self.state.fault = '403'
        with self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.commits, [])
        self.assertTrue(all(value == 1 for value in self.state.attempts.values()))

    def test_missing_number_prevents_any_put(self):
        self.state.headers_fault = 'missing-number'
        with self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.attempts, {})
        self.assertEqual(self.state.commits, [])

    def test_duplicate_url_prevents_any_put(self):
        self.state.headers_fault = 'duplicate-url'
        with self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.attempts, {})
        self.assertEqual(self.state.commits, [])

    def test_signed_part_number_mismatch_prevents_put(self):
        self.state.headers_fault = 'range-number'
        with self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.attempts, {})
        self.assertEqual(self.state.commits, [])

    def test_unverified_or_corrupt_cache_refused(self):
        path = Path(self.rows[0]['local'])
        path.write_bytes(b'x' * path.stat().st_size)
        with self.assertRaises(IntegrityFailure):
            self.commit()
        self.assertEqual(self.state.attempts, {})

    def test_cache_change_after_registration_refused(self):
        path = Path(self.rows[0]['local'])
        self.state.hook = lambda: path.write_bytes(b'x' * path.stat().st_size)
        with self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.commits, [])

    def test_source_change_prevents_commit(self):
        path = Path(self.batch[0]['source'])
        self.state.hook = lambda: path.write_bytes(path.read_bytes())
        with self.assertRaises(IntegrityFailure):
            self.commit()
        self.assertEqual(self.state.commits, [])

    def test_production_rejects_plain_http(self):
        with self.assertRaises(Exception):
            self.commit(fixture=False)
        self.assertEqual(self.state.attempts, {})

    def test_sdk_hooks_restored_after_failure(self):
        original = lfs._upload_parts_iteratively
        self.state.fault = 'missing-etag'
        with self.assertRaises(Exception):
            self.commit()
        self.assertIs(lfs._upload_parts_iteratively, original)

    def test_wrong_bytes_from_http_body_prevent_commit(self):
        original = Body.__iter__
        def corrupt(body):
            for block in original(body):
                yield bytes([block[0] ^ 1]) + block[1:]
        with patch.object(Body, '__iter__', corrupt), self.assertRaises(Exception):
            self.commit()
        self.assertEqual(self.state.commits, [])


if __name__ == '__main__':
    unittest.main()
