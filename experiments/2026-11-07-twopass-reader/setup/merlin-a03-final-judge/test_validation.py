import json,tempfile,unittest
from pathlib import Path
from validate_judges import validate
class ValidationTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.E=Path(self.temp.name);self.c=self.E/'capeval-captions.json';self.c.write_text(json.dumps({str(i):'caption' for i in range(300)}));(self.E/'tier_a.json').write_text('{}')
  for k in range(1,4):
   J=self.E/'judge'/('pass-'+str(k));J.mkdir(parents=True)
   for n,v in [('judge_metadata.json',dict(num_images=300,captions=str(self.c))),('judge_errors.json',dict(failed=0)),('metrics.json',dict(models={'model':dict(summary=dict(n_images=300,C=42.,P=43.))}))]:(J/n).write_text(json.dumps(v))
   (J/'verdicts.jsonl').write_text(''.join(json.dumps(dict(image_id=str(i),status='ok'))+'\n' for i in range(300)))
 def test_three_complete_passes(self):self.assertEqual(len(validate(self.E,'model',str(self.c))['files']),13)
 def test_missing_image_rejected(self):
  p=self.E/'judge/pass-2/verdicts.jsonl';p.write_text('\n'.join(p.read_text().splitlines()[:-1])+'\n')
  with self.assertRaises(AssertionError):validate(self.E,'model',str(self.c))
 def test_duplicate_id_rejected(self):
  p=self.E/'judge/pass-2/verdicts.jsonl';p.write_text(p.read_text().replace('"299"','"298"'))
  with self.assertRaises(AssertionError):validate(self.E,'model',str(self.c))
 def test_api_failure_rejected(self):
  (self.E/'judge/pass-3/judge_errors.json').write_text('{"failed":1}')
  with self.assertRaises(AssertionError):validate(self.E,'model',str(self.c))
 def test_nonfinite_metric_rejected(self):
  p=self.E/'judge/pass-1/metrics.json';p.write_text(p.read_text().replace('42.0','NaN'))
  with self.assertRaises(AssertionError):validate(self.E,'model',str(self.c))
if __name__=='__main__':unittest.main()
