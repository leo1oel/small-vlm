import gzip
from pathlib import Path
import tempfile
import unittest
from record_storage import digest, preserve, read_record, verify


class RecordStorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.json'
        self.source.write_bytes(b'{"payload":"' + b'x' * 300000 + b'"}\n')
        self.target = self.root / 'mirror' / 'inputs.json'

    def test_large_public_json_roundtrip_and_original_preserved(self):
        raw = self.source.read_bytes(); receipt = preserve(self.source, self.target)
        self.assertEqual(verify(self.target, receipt), raw)
        self.assertEqual(self.source.read_bytes(), raw)
        self.assertFalse(self.target.exists())
        self.assertLess(receipt['stored_bytes'], receipt['bytes'])

    def test_exact_archive_reuse_has_no_rewrite(self):
        first = preserve(self.source, self.target); stored = self.target.with_suffix('.json.gz')
        old = stored.stat(); second = preserve(self.source, self.target)
        self.assertEqual(first, second)
        self.assertEqual((old.st_ino, old.st_mtime_ns, old.st_ctime_ns),
                         (stored.stat().st_ino, stored.stat().st_mtime_ns, stored.stat().st_ctime_ns))

    def test_corrupt_compressed_record_rejected(self):
        receipt = preserve(self.source, self.target)
        self.target.with_suffix('.json.gz').write_bytes(b'broken')
        with self.assertRaises((OSError, EOFError)): verify(self.target, receipt)

    def test_valid_but_changed_archive_rejected(self):
        receipt = preserve(self.source, self.target)
        self.target.with_suffix('.json.gz').write_bytes(gzip.compress(b'changed', mtime=0))
        with self.assertRaises(AssertionError): verify(self.target, receipt)
        with self.assertRaises(AssertionError): preserve(self.source, self.target)

    def test_legacy_raw_sha_identity_supported(self):
        preserve(self.source, self.target); raw = self.source.read_bytes()
        self.assertEqual(verify(self.target, {'bytes':len(raw),'sha256':digest(raw)}), raw)

    def test_existing_raw_not_rewritten_and_ambiguity_refused(self):
        self.target.parent.mkdir(); self.target.write_bytes(self.source.read_bytes())
        preserve(self.source, self.target)
        self.target.with_suffix('.json.gz').write_bytes(gzip.compress(self.source.read_bytes(), mtime=0))
        with self.assertRaises(AssertionError): read_record(self.target)

    def test_already_gzipped_payload_not_recompressed(self):
        source=self.root/'already.json.gz'; source.write_bytes(gzip.compress(self.source.read_bytes(),mtime=0))
        target=self.root/'second'/'already.json.gz'; receipt=preserve(source,target)
        self.assertEqual(verify(target,receipt),source.read_bytes())
        self.assertIsNone(receipt['compression'])

    def test_small_config_kept_readable_and_symlinks_rejected(self):
        self.source.write_bytes(b'{"x":1}\n'); receipt=preserve(self.source,self.target)
        self.assertTrue(self.target.exists());self.assertIsNone(receipt['compression'])
        other=self.root/'link.json';other.symlink_to(self.source)
        with self.assertRaises(AssertionError): preserve(other,self.root/'other.json')


if __name__ == '__main__': unittest.main()
