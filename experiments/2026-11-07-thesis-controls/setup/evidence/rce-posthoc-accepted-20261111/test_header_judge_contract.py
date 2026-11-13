import json
from pathlib import Path
import tempfile
import unittest
from header_judge_contract import judge_archive, recap_header


class ContractTest(unittest.TestCase):
    def test_native_default_single(self):
        recap_header({'checkpoint': '/cp', 'dtype': 'fp32'}, '/cp', 'single')

    def test_missing_path_does_not_accept_twopass(self):
        with self.assertRaises(AssertionError):
            recap_header({'checkpoint': '/cp', 'dtype': 'fp32'}, '/cp', 'two_pass')

    def test_wrong_precision_and_checkpoint_rejected(self):
        for h in ({'checkpoint': '/cp', 'dtype': 'bf16'}, {'checkpoint': '/other', 'dtype': 'fp32'}):
            with self.assertRaises(AssertionError):
                recap_header(h, '/cp', 'single')

    def test_explicit_path_mismatch_rejected(self):
        with self.assertRaises(AssertionError):
            recap_header({'checkpoint': '/cp', 'dtype': 'fp32', 'self_distill_path': 'two_pass'}, '/cp', 'single')

    def archive(self, root):
        for i in (1, 2, 3):
            p = root / ('pass-' + str(i)); p.mkdir()
            rows = [dict(image_id=str(j), status='ok', yes1=2, no1=1, total1=3) for j in range(300)]
            (p / 'verdicts.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_three_pass_native_shape(self):
        with tempfile.TemporaryDirectory() as d:
            self.archive(Path(d)); self.assertEqual(judge_archive(d)['count_shape'], [3, 300, 3])

    def test_missing_image_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            self.archive(Path(d)); p = Path(d) / 'pass-2/verdicts.jsonl'
            p.write_text('\n'.join(p.read_text().splitlines()[:-1]))
            with self.assertRaises(AssertionError): judge_archive(d)

    def test_unpaired_images_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            self.archive(Path(d)); p = Path(d) / 'pass-3/verdicts.jsonl'
            p.write_text(p.read_text().replace('"image_id": "0"', '"image_id": "other"'))
            with self.assertRaises(AssertionError): judge_archive(d)

    def test_duplicate_images_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            self.archive(Path(d)); p = Path(d) / 'pass-1/verdicts.jsonl'
            p.write_text(p.read_text().replace('"image_id": "0"', '"image_id": "1"'))
            with self.assertRaises(AssertionError): judge_archive(d)


if __name__ == '__main__': unittest.main()
