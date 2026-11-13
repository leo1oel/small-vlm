import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import single_judge_summary as m
from contract import LABELS,LABELS66

class PrimarySummaryTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.root=Path(self.t.name);self.original={}
  for i,label in enumerate(LABELS):
   p=self.root/('eval' if label in LABELS66 else 'eval65')/label;(p/'judge/pass-1').mkdir(parents=True)
   (p/'judge/pass-1/verdicts.jsonl').write_text('{"fixture":true}\n')
   data=dict(capeval=dict(n_passes=1 if i<3 else 3,captions={'fixture':'preserve'}),coco={'fixture':i})
   (p/'tier_a.json').write_text(json.dumps(data));self.original[p/'tier_a.json']=(p/'tier_a.json').read_bytes()
 def run_primary(self):
  counts=dict(images=np.asarray([str(i) for i in range(300)]),counts=np.tile(np.asarray([1,1,3]),(1,300,1)))
  with patch.object(m,'load_judge_passes',return_value=counts):return m.primary(self.root)
 def test_both_groups_one_pass_originals_unchanged(self):
  summaries,provenance=self.run_primary();self.assertEqual(set(summaries),set(LABELS))
  for i,label in enumerate(LABELS):
   self.assertEqual(summaries[label]['capeval']['n_passes'],1);self.assertEqual(summaries[label]['coco'],{'fixture':i})
   self.assertEqual(provenance[label]['original_summary_passes'],1 if i<3 else 3)
  for p,b in self.original.items():self.assertEqual(p.read_bytes(),b)
 def test_second_pass_directory_rejected(self):
  (self.root/'eval'/LABELS66[0]/'judge/pass-2').mkdir()
  with self.assertRaises(AssertionError):self.run_primary()
 def test_incomplete_primary_counts_rejected(self):
  counts=dict(images=np.asarray([str(i) for i in range(299)]),counts=np.ones((1,299,3)))
  with patch.object(m,'load_judge_passes',return_value=counts):
   with self.assertRaises(AssertionError):m.primary(self.root)
if __name__=='__main__':unittest.main()
