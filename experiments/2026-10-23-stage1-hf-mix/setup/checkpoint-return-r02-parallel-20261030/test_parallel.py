import json,copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from return_ops import validate_partition,validate_parent,cache_location
from shard_ops import sha
class Partition(unittest.TestCase):
 def setUp(self):self.p={'required':['a/1','a/2','a/3','b/1'],'completed':['a/1'],'shards':[['a/2','b/1'],['a/3']]}
 def test_exact_cover(self):self.assertEqual(validate_partition(self.p),{'a/2','a/3','b/1'})
 def test_overlap_refused(self):self.p['shards'][1].append('a/2');self.assertRaises(AssertionError,validate_partition,self.p)
 def test_completed_refused(self):self.p['shards'][1].append('a/1');self.assertRaises(AssertionError,validate_partition,self.p)
 def test_missing_refused(self):self.p['shards'][0].remove('b/1');self.assertRaises(AssertionError,validate_partition,self.p)
 def test_unknown_refused(self):self.p['shards'][1].append('z/1');self.assertRaises(AssertionError,validate_partition,self.p)
 def test_empty_refused(self):self.p['shards']=[self.p['shards'][0]+self.p['shards'][1],[]];self.assertRaises(AssertionError,validate_partition,self.p)
class Cache(unittest.TestCase):
 def test_partial_is_preserved(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);legacy=p/'old'/'key';legacy.mkdir(parents=True);(legacy/'model.partial').write_bytes(b'old');new=cache_location('key',p/'id',p/'old',p/'new');self.assertEqual(new,p/'new/key');self.assertEqual((legacy/'model.partial').read_bytes(),b'old');self.assertFalse(new.exists())
 def test_verified_is_checked(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);q=p/'old/key';q.mkdir(parents=True);(q/'verified.json').write_text('{}')
   with patch('checkpoint_cache.verify') as verify:self.assertEqual(cache_location('key',p/'id',p/'old',p/'new'),q);verify.assert_called_once_with(q,p/'id')
 def test_bad_verified_not_bypassed(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);q=p/'old/key';q.mkdir(parents=True);(q/'verified.json').write_text('{}')
   with patch('checkpoint_cache.verify',side_effect=AssertionError):self.assertRaises(AssertionError,cache_location,'key',p/'id',p/'old',p/'new')
class Parent(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.p=Path(self.t.name)
  values={'completion':dict(status='failed',phase='return-checkpoints',error_class='RuntimeError',exit_code=2,head='head'),'stop':dict(reason='owner-requested-parallel-checkpoint-return',checkpoint_boundary_observed=True),'config':{},'wandb':dict(status='passed')}
  self.parent={}
  for k,v in values.items():q=self.p/(k+'.json');q.write_text(json.dumps(v));self.parent[k]={'path':str(q),'sha256':sha(q)}
  plan=dict(required=['a/1','a/2','a/3'],completed=['a/1'],shards=[['a/2'],['a/3']],head='head',experiment='exp',inherited_records=[]);q=self.p/'plan.json';q.write_text(json.dumps(plan));self.parent.update(plan='plan.json',plan_sha256=sha(q));self.c=dict(parent=self.parent,head='head',experiment='exp',shard_index=0,runs=[dict(run='a',steps=[2],checkpoints=[dict(step=2)])])
 def tearDown(self):self.t.cleanup()
 def test_valid_parent(self):validate_parent(self.c,self.p)
 def test_parent_not_terminal_refused(self):
  q=self.p/'completion.json';q.write_text('{}');self.assertRaises(AssertionError,validate_parent,self.c,self.p)
 def test_misassigned_shard_refused(self):self.c['shard_index']=1;self.assertRaises(AssertionError,validate_parent,self.c,self.p)
 def test_failure_before_stop_refused(self):
  (self.p/'return-error-public.json').write_text('{}');self.assertRaises(AssertionError,validate_parent,self.c,self.p)
 def test_wandb_change_refused(self):
  (self.p/'wandb.json').write_text('{}');self.assertRaises(AssertionError,validate_parent,self.c,self.p)
if __name__=='__main__':unittest.main()
