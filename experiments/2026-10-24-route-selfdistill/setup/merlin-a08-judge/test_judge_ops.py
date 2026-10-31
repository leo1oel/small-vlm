import json,tempfile,unittest
from pathlib import Path
from judge_ops import verify_pass
class T(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.p=Path(self.t.name)
  self.meta=dict(official_capeval_commit='4097b9c8f246609b426f14791caf9f74e7e44657',official_prompt_parser_and_aggregation_reused=True,num_images=300,num_checklist_items=14965,workers=8,max_completion_tokens=8192,judge_provider='azure',captions='/caption.json',response_models=['model'],requested_judge_model='original')
  (self.p/'judge_metadata.json').write_text(json.dumps(self.meta));(self.p/'judge_errors.json').write_text(json.dumps({'failed':0,'model_name':'arm'}))
  self.rows=[dict(image_id=str(i),status='ok',total1=50 if i<265 else 49,yes1=50 if i<265 else 49,no1=0,not_mentioned1=0,verdicts='y'*(50 if i<265 else 49)) for i in range(300)]
  self.save_rows();(self.p/'prepared.jsonl').write_text(''.join(json.dumps(dict(image_id=str(i),caption='original'))+'\n' for i in range(300)));(self.p/'evaluate.jsonl').write_text(''.join(json.dumps(dict(image_id=str(i),caption='original',model_id='arm',status='ok'))+'\n' for i in range(300)))
 def save_rows(self):(self.p/'verdicts.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in self.rows))
 def run_gate(self):return verify_pass(self.p,'arm','/caption.json')
 def test_full_pass(self):self.assertEqual(self.run_gate()['items'],14965)
 def test_missing_image(self):self.rows.pop();self.save_rows();self.assertRaises(AssertionError,self.run_gate)
 def test_duplicate_image(self):self.rows[1]['image_id']='0';self.save_rows();self.assertRaises(AssertionError,self.run_gate)
 def test_changed_count(self):self.rows[0]['yes1']=49;self.save_rows();self.assertRaises(AssertionError,self.run_gate)
 def test_failed_items(self):(self.p/'judge_errors.json').write_text(json.dumps({'failed':1,'model_name':'arm'}));self.assertRaises(AssertionError,self.run_gate)
 def test_wrong_protocol(self):self.meta['max_completion_tokens']=1000;(self.p/'judge_metadata.json').write_text(json.dumps(self.meta));self.assertRaises(AssertionError,self.run_gate)
 def test_changed_caption(self):p=self.p/'evaluate.jsonl';p.write_text(p.read_text().replace('original','changed',1));self.assertRaises(AssertionError,self.run_gate)
if __name__=='__main__':unittest.main()
