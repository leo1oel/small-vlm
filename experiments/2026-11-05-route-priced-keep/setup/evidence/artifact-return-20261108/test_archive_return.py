import copy
import io
import tarfile
import unittest
from archive_return import ID, sha, verify_archive


def archive(items):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode='w:gz') as tar:
        for name, body, kind in items:
            info = tarfile.TarInfo(name)
            info.size = len(body)
            info.type = kind
            tar.addfile(info, io.BytesIO(body))
    return out.getvalue()


class Integrity(unittest.TestCase):
    def setUp(self):
        self.path = 'experiments/' + ID + '/results/judge/verdicts.jsonl'
        self.body = b'{"status":"ok"}\n'
        self.item = (self.path, self.body, tarfile.REGTYPE)
        self.manifest = {'files': [{'path': self.path, 'bytes': len(self.body), 'sha256': sha(self.body)}]}

    def test_exact_bytes(self):
        self.assertTrue(verify_archive(archive([self.item]), self.manifest)['per_member_sha256_verified'])

    def test_corrupt_content(self):
        with self.assertRaises(AssertionError):
            verify_archive(archive([(self.path, b'x' * len(self.body), tarfile.REGTYPE)]), self.manifest)

    def test_bad_size(self):
        value = copy.deepcopy(self.manifest)
        value['files'][0]['bytes'] += 1
        with self.assertRaises(AssertionError):
            verify_archive(archive([self.item]), value)

    def test_missing(self):
        with self.assertRaises(AssertionError):
            verify_archive(archive([]), self.manifest)

    def test_duplicate(self):
        with self.assertRaises(AssertionError):
            verify_archive(archive([self.item, self.item]), self.manifest)

    def test_unlisted(self):
        with self.assertRaises(AssertionError):
            verify_archive(archive([self.item, ('extra', b'z', tarfile.REGTYPE)]), self.manifest)

    def test_symlink(self):
        with self.assertRaises(AssertionError):
            verify_archive(archive([(self.path, b'', tarfile.SYMTYPE)]), self.manifest)

    def test_traversal(self):
        value = {'files': [{'path': 'experiments/' + ID + '/../secret', 'bytes': 1, 'sha256': sha(b'x')}]}
        with self.assertRaises(AssertionError):
            verify_archive(archive([('experiments/' + ID + '/../secret', b'x', tarfile.REGTYPE)]), value)


if __name__ == '__main__':
    unittest.main()
