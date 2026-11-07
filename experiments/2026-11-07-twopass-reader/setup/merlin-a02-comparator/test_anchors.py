"""Exercise anchors using accepted 1000-image comparator data, no GPU/API calls."""
import copy,unittest
from pathlib import Path
from validate_eval import load,caption_anchor,headline_values
class Anchors(unittest.TestCase):
 def setUp(self):self.data=load(Path(__file__).parent/'accepted/n-dist-s42/coco1000.json.gz')
 def test_accepted_identity(self):self.assertEqual(caption_anchor(self.data,self.data)['status'],'passed')
 def test_small_tolerance(self):
  d=copy.deepcopy(self.data);d['rows'][0]['correct_nll_sum']+=5e-5*(d['rows'][0]['target_tokens']-1)
  self.assertEqual(caption_anchor(d,self.data)['status'],'passed')
 def test_per_item_miss_not_hidden_by_average(self):
  d=copy.deepcopy(self.data);d['rows'][0]['correct_nll_sum']+=2e-4*(d['rows'][0]['target_tokens']-1)
  self.assertEqual(caption_anchor(d,self.data)['status'],'miss')
 def test_changed_donor_rejected(self):
  d=copy.deepcopy(self.data);d['rows'][0]['donor_key']='different'
  with self.assertRaises(AssertionError):caption_anchor(d,self.data)
 def test_missing_image_rejected(self):
  d=copy.deepcopy(self.data);d['rows'].pop()
  with self.assertRaises(AssertionError):caption_anchor(d,self.data)
 def test_all_references_readable(self):
  for p in (Path(__file__).parent/'accepted').iterdir():
   self.assertEqual(caption_anchor(load(p/'coco1000.json.gz'),load(p/'coco1000.json.gz'))['status'],'passed')
   h=headline_values(load(p/'tier_a.json'));self.assertTrue(h)
   for k in ['recap256','pope','sugarcrepe','imagenet100_zeroshot']:self.assertTrue(any(n.startswith(k+'.') for n in h))
if __name__=='__main__':unittest.main()
