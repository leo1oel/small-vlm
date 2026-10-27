import unittest,os
from unittest.mock import patch
from unit_child import commands
class T(unittest.TestCase):
 def config(self,part='milestone',s=False):return dict(part=part,include_two_pass=s,checkpoint={'path':'/canonical/checkpoint-1000'},output='/new/eval',two_pass_output='/new/twopass.json')
 def test_original_milestone_arguments(self):
  with patch.dict(os.environ,{'VLM_COCO1000':'/local/coco','RECAP256':'/local/recap'}):
   c=self.config();self.assertEqual(commands(c,'coco'),[('paper_heldout_score',['/canonical/checkpoint-1000','/local/coco','/new/eval/coco1000.json','--allow-unverified-overlap'])]);self.assertEqual(commands(c,'recap'),[('read_shock_score',['--checkpoint','/canonical/checkpoint-1000','--eval-dir','/local/recap','--output','/new/eval/recap256.jsonl'])]);self.assertEqual(commands(c,'geometry')[0][1][-2:],['--limit','256']);self.assertNotIn('--limit',commands(c,'centroid')[0][1]);self.assertNotIn('--batch-size',commands(c,'centroid')[0][1])
 def test_s_two_pass_includes_both_paths(self):
  with patch.dict(os.environ,{'VLM_COCO1000':'/local/coco','RECAP256':'/local/recap'}):
   got=commands(self.config(s=True),'coco');self.assertEqual(len(got),2);self.assertEqual(got[1][1][-2:],['--self-distill-path','two_pass'])
 def test_final_s_does_not_redo_single(self):
  with patch.dict(os.environ,{'VLM_COCO1000':'/local/coco','RECAP256':'/local/recap'}):
   got=commands(self.config('coco-two-pass',True),'coco');self.assertEqual(len(got),1);self.assertEqual(got[0][1][-2:],['--self-distill-path','two_pass'])
 def test_unknown_component(self):
  with patch.dict(os.environ,{'VLM_COCO1000':'/local/coco','RECAP256':'/local/recap'}):
   with self.assertRaises(ValueError):commands(self.config(),'likelihood')
if __name__=='__main__':unittest.main()
