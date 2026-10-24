import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from stage_cache import stage
from ranged_copy import sha, stamp


class StagingTests(unittest.TestCase):
    def fixture(self, base):
        source = base / "source"
        source.mkdir()
        files = []
        for name, known in [("config.json", True), ("model.safetensors", False)]:
            p = source / name
            p.write_bytes((name.encode() + b"x") * 100000)
            files.append(dict(source=str(p), relative=name, bytes=p.stat().st_size,
                              source_stat=stamp(p), sha256=sha(p) if known else None))
        manifest = base / "manifest.json"
        manifest.write_text(json.dumps(dict(files=files, bytes=sum(i["bytes"] for i in files))))
        return manifest, files

    def test_bytes_atomic_receipt_and_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m, files = self.fixture(root)
            out = stage(m, sha(m), root / "cache", lambda x: None, 0, False)
            for f in files:
                self.assertEqual(sha(out / f["relative"]), sha(Path(f["source"])))
            self.assertTrue((out / "verified.json").exists())
            before = stamp(out / "model.safetensors")
            self.assertEqual(stage(m, sha(m), root / "cache", lambda x: None, 0, False), out)
            self.assertEqual(before, stamp(out / "model.safetensors"))

    def test_corrupted_cache_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m, _ = self.fixture(root)
            out = stage(m, sha(m), root / "cache", lambda x: None, 0, False)
            p = out / "model.safetensors"
            p.chmod(0o600)
            p.write_bytes(b"corrupt")
            with self.assertRaises(AssertionError):
                stage(m, sha(m), root / "cache", lambda x: None, 0, False)

    def test_incomplete_cache_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m, _ = self.fixture(root)
            (root / "cache" / sha(m)).mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                stage(m, sha(m), root / "cache", lambda x: None, 0, False)

    def test_source_change_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m, files = self.fixture(root)
            Path(files[0]["source"]).write_bytes(b"changed")
            with self.assertRaises(AssertionError):
                stage(m, sha(m), root / "cache", lambda x: None, 0, False)
            self.assertFalse((root / "cache" / sha(m)).exists())

    def test_wrong_sha_not_published(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m, files = self.fixture(root)
            data = json.loads(m.read_text())
            data["files"][0]["sha256"] = "0" * 64
            m.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                stage(m, sha(m), root / "cache", lambda x: None, 0, False)
            out = root / "cache" / sha(m)
            self.assertFalse((out / "verified.json").exists())
            self.assertFalse((out / files[0]["relative"]).exists())


if __name__ == "__main__":
    unittest.main()
