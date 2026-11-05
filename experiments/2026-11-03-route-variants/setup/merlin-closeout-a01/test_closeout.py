import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import closeout_ops as o
class Contracts(unittest.TestCase):
 def test_nonfinite(self):
  for v in [float('nan'),float('inf'),{'x':[float('-inf')]}]:
   with self.assertRaises(AssertionError):o.finite(v)
 def test_finite_nullable(self):o.finite({'x':[1,2.4,None,'a']})
 def test_atomic_preserves_json(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.json';o.atomic(p,{'a':1});o.atomic(p,{'a':2});self.assertEqual(o.read(p),{'a':2});self.assertFalse(p.with_name('x.json.tmp').exists())
 def test_create_is_one_shot(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.json';o.create(p,{'x':1})
   with self.assertRaises(FileExistsError):o.create(p,{'x':2})
 def test_caption_gate_requires_completed_worker(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'completion.json';o.create(p,dict(status='failed',exit_code=2,head='h'))
   g=Path(d)/'gate.json';o.create(g,{})
   with self.assertRaises(AssertionError):o.caption_dependency(dict(caption_completion=str(p),caption_gate=str(g),head='h'))
 def test_no_stopped_router_in_allowed_arms(self):
  self.assertEqual(o.ARMS[94],['x-route-anneal','x-route-priced','x-dist'])
if __name__=='__main__':unittest.main()
