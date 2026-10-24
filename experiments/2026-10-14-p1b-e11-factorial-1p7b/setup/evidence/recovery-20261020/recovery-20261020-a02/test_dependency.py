import json
from pathlib import Path
import tempfile
import unittest
from stage1_dependency import install, RECORDED


class DependencyTests(unittest.TestCase):
    def fixture(self, root):
        cp, staged, target = root / "cp", root / "staged", root / "recorded"
        cp.mkdir()
        staged.mkdir()
        (cp / "config.json").write_text(json.dumps({"vision_config": {"armc_checkpoint": str(RECORDED)}}))
        (staged / "vision_distill_config.json").write_bytes(
            Path(__file__).with_name("stage1-original.json").read_bytes())
        return cp, staged, target

    def test_atomic_install_reuse_config_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            cp, staged, target = self.fixture(Path(d))
            before = (cp / "config.json").read_bytes()
            self.assertFalse(install(cp, staged, target)["already_present"])
            self.assertTrue((target / "vision_distill_config.json").is_symlink())
            self.assertTrue(install(cp, staged, target)["already_present"])
            self.assertEqual((cp / "config.json").read_bytes(), before)

    def test_corrupt_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            cp, staged, target = self.fixture(Path(d))
            (staged / "vision_distill_config.json").write_bytes(b"bad")
            with self.assertRaises(AssertionError):
                install(cp, staged, target)
            self.assertFalse(target.exists())

    def test_conflicting_destination_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            cp, staged, target = self.fixture(Path(d))
            target.mkdir()
            dest = target / "vision_distill_config.json"
            dest.write_bytes(b"other")
            with self.assertRaises(AssertionError):
                install(cp, staged, target)
            self.assertEqual(dest.read_bytes(), b"other")


if __name__ == "__main__":
    unittest.main()
