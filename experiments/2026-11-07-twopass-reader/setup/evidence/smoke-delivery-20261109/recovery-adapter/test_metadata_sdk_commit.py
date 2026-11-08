"""Real pinned SDK plus localhost LFS; no credentials, Hub writes or GPU work."""
import base64
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.parse import urlsplit

os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
logging.disable(logging.CRITICAL)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'delivery-index-tools'))
from huggingface_hub import HfApi
import publish_metadata
import metadata_sdk_commit


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def reply(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        s = self.server.state
        raw = self.rfile.read(int(self.headers['Content-Length']))
        path = urlsplit(self.path).path
        if '/preupload/' in path:
            s['preupload'] += 1
            request = json.loads(raw)
            return self.reply(200, {'files': [dict(path=x['path'], shouldIgnore=False,
                    uploadMode='lfs' if x['path'].endswith('.gz') else 'regular') for x in request['files']]})
        if path.endswith('/info/lfs/objects/batch'):
            request = json.loads(raw)
            assert len(request['objects']) == 1
            obj = request['objects'][0]
            assert obj['oid'] == hashlib.sha256(s['archive']).hexdigest() and obj['size'] == len(s['archive'])
            return self.reply(200, {'transfer': 'basic', 'objects': [dict(**obj,
                actions={'upload': {'href': s['origin'] + '/upload/' + obj['oid']}})]})
        if '/commit/' in path:
            s['commits'] += 1
            rows = [json.loads(row) for row in raw.splitlines()]
            assert rows[0]['value']['parentCommit'] == 'a' * 40
            if s['commit_fault']:
                return self.reply(500, {'error': 'synthetic uncertain commit'})
            restored = {}
            for row in rows[1:]:
                value = row['value']
                if row['key'] == 'lfsFile':
                    assert value['algo'] == 'sha256' and value['oid'] == hashlib.sha256(s['archive']).hexdigest()
                    assert value['size'] == len(s['archive']) and s['uploaded'] == s['archive']
                    restored[value['path']] = s['uploaded']
                else:
                    assert row['key'] == 'file' and not value['path'].endswith('.gz')
                    restored[value['path']] = base64.b64decode(value['content'])
            assert restored == s['payloads']
            s['remote'].update(restored)
            return self.reply(200, {'commitOid': 'b' * 40,
                'commitUrl': s['origin'] + '/datasets/funnyhappy2/small-vlm-results/commit/' + 'b' * 40})
        self.reply(404, {})

    def do_PUT(self):
        s = self.server.state
        s['puts'] += 1
        raw = self.rfile.read(int(self.headers['Content-Length']))
        assert raw == s['archive']
        s['uploaded'] = raw
        self.reply(200, {})


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        prefix = metadata_sdk_commit.PREFIX
        payloads = {prefix + 'MANIFEST.json': b'{"files":64}\n',
                    prefix + 'AZURE_RETURN.json': b'{"status":"passed"}\n',
                    prefix + 'smoke-evidence.tar.gz': gzip.compress(bytes(range(256)) * 9, mtime=0)}
        self.s = dict(payloads=payloads, archive=payloads[prefix + 'smoke-evidence.tar.gz'],
                      remote={'delivery-20261108-a01/original.json': b'preserve-original'},
                      puts=0, commits=0, preupload=0, uploaded=None, commit_fault=False, corrupt=False)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.daemon_threads = True
        server.state = self.s
        self.s['origin'] = f'http://127.0.0.1:{server.server_address[1]}'
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close()))
        s = self.s
        sdk = HfApi(endpoint=s['origin'], token=False)

        class API:
            def info(self, repo, revision=None):
                return dict(private=True, id=repo, sha=revision or 'a' * 40,
                            siblings=[dict(rfilename=name) for name in s['remote']])

            def quota(self):
                return dict(private_limit_bytes=600_000_000_000, used_bytes=0)

            def read(self, repo, revision, path):
                data = s['remote'][path]
                return data[:-1] + bytes([data[-1] ^ 1]) if s['corrupt'] and path.endswith('.gz') else data

            def commit(self, repo, body):
                return metadata_sdk_commit.commit(sdk, repo, body)

        self.api = API()

    def publish(self):
        return publish_metadata.publish(self.api, 'funnyhappy2/small-vlm-results',
                                         self.s['payloads'], self.root / 'publication')

    def test_mixed_regular_and_small_lfs_commit_and_full_readback(self):
        result = self.publish()
        self.assertEqual(result['status'], 'passed')
        self.assertEqual((self.s['preupload'], self.s['puts'], self.s['commits']), (1, 1, 1))
        self.assertEqual(len(result['files']), 3)
        self.assertTrue(all(x['full_remote_readback'] for x in result['files']))
        self.assertEqual(self.s['remote']['delivery-20261108-a01/original.json'], b'preserve-original')

    def test_uncertain_commit_is_not_retried(self):
        self.s['commit_fault'] = True
        with self.assertRaises(Exception):
            self.publish()
        self.assertEqual(self.s['commits'], 1)
        self.assertTrue((self.root / 'publication/commit-attempt.json').exists())
        self.assertFalse((self.root / 'publication/completion.json').exists())

    def test_same_size_readback_corruption_fails_without_recommit(self):
        self.s['corrupt'] = True
        with self.assertRaises(AssertionError):
            self.publish()
        self.assertEqual(self.s['commits'], 1)
        self.assertFalse((self.root / 'publication/completion.json').exists())

    def test_existing_equal_files_reconcile_without_upload(self):
        self.s['remote'].update(self.s['payloads'])
        self.assertEqual(self.publish()['status'], 'passed')
        self.assertEqual((self.s['preupload'], self.s['puts'], self.s['commits']), (0, 0, 0))

    def test_consumed_control_cannot_recommit(self):
        self.publish()
        with self.assertRaises(FileExistsError):
            self.publish()
        self.assertEqual(self.s['commits'], 1)


if __name__ == '__main__':
    unittest.main()
