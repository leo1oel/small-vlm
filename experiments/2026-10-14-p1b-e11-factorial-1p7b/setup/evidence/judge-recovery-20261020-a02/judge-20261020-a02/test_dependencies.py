import tempfile
from pathlib import Path
import unittest
from judge_dependencies import compose


class Dependencies(unittest.TestCase):
    def inputs(self, root):
        basic, extra = root/'basic', root/'extra'
        for p in [basic/'CAPEval/data/image', extra/'capeval/metrics', extra/'data']:
            p.mkdir(parents=True)
        for p in [basic/'CAPEval/data/checklist.jsonl', extra/'capeval/metrics/aggregate.py', extra/'data/gt_caption.jsonl']:
            p.write_text('fixture')
        return basic, extra

    def test_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); b,e=self.inputs(root);t=compose(b,e,root/'view')
            self.assertEqual((t/'CAPEval/data/gt_caption.jsonl').read_bytes(),(e/'data/gt_caption.jsonl').read_bytes())
            self.assertEqual((t/'CAPEval/capeval').resolve(),(e/'capeval').resolve())
            self.assertFalse((b/'CAPEval/capeval').exists())
            with self.assertRaises(FileExistsError):compose(b,e,t)

    def test_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);b,e=self.inputs(root);(e/'data/gt_caption.jsonl').unlink()
            with self.assertRaises(AssertionError):compose(b,e,root/'view')
            self.assertFalse((root/'view').exists())

    def test_module_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);b,e=self.inputs(root);(e/'capeval/metrics/aggregate.py').unlink()
            with self.assertRaises(AssertionError):compose(b,e,root/'view')


if __name__=='__main__':unittest.main()
