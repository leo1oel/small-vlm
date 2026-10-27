import copy,json,tempfile,unittest
from pathlib import Path
from unittest import mock
import shard_ops as op
from caption_child import local_loader,anchor_guard
class RecoveryTests(unittest.TestCase):
 def setUp(self):
  self.names=['i'+str(i) for i in range(19)];self.old={'i0':'anchor','i3':'saved'};self.parts=op.partition(self.names,self.old,4)
 def outputs(self):return [dict({'i0':'anchor'},**{n:'caption-'+n for n in p}) for p in self.parts]
 def test_exact_union_no_overlap_and_preserved_order(self):
  out=op.merge(self.names,self.old,self.outputs(),self.parts,'i0');self.assertEqual(list(out),self.names);self.assertEqual(out['i3'],'saved');self.assertEqual(len(out),19)
 def test_reject_overlapping_partitions(self):
  parts=copy.deepcopy(self.parts);parts[1].append(parts[0][0])
  with self.assertRaises(AssertionError):op.merge(self.names,self.old,self.outputs(),parts,'i0')
 def test_reject_missing_shard_rows(self):
  x=self.outputs();del x[0][self.parts[0][0]]
  with self.assertRaises(AssertionError):op.merge(self.names,self.old,x,self.parts,'i0')
 def test_reject_unknown_rows(self):
  x=self.outputs();x[0]['alien']='bad'
  with self.assertRaises(AssertionError):op.merge(self.names,self.old,x,self.parts,'i0')
 def test_reject_changed_anchor(self):
  x=self.outputs();x[0]['i0']='different'
  with self.assertRaises(AssertionError):op.merge(self.names,self.old,x,self.parts,'i0')
 def test_reject_empty_captions(self):
  x=self.outputs();x[0][self.parts[0][0]]=''
  with self.assertRaises(AssertionError):op.merge(self.names,self.old,x,self.parts,'i0')
 def test_reject_corrupt_retained(self):
  with self.assertRaises(AssertionError):op.partition(self.names,{'i0':None},4)
  with self.assertRaises(AssertionError):op.partition(self.names,{'alien':'text'},4)
 def test_loader_changes_only_physical_path(self):
  loader=mock.Mock(return_value=object());redirect=local_loader(loader,'/logical','/physical');redirect('/logical',bf16=True,attn_implementation='sdpa');loader.assert_called_once_with('/physical',bf16=True,attn_implementation='sdpa')
  with self.assertRaises(AssertionError):redirect('/other')
 def test_anchor_checked_before_missing_work(self):
  model=mock.Mock();model.config.plain_caption_terminal='eos';state={'passed':False};g=mock.Mock(return_value=' exact ');checked=anchor_guard(g,'exact',state);self.assertEqual(checked(model,conv_mode='plain'),' exact ');self.assertTrue(state['passed'])
  state={'passed':False};bad=anchor_guard(mock.Mock(return_value='wrong'),'exact',state)
  with self.assertRaises(AssertionError):bad(model,conv_mode='plain')
  self.assertFalse(state['passed'])
 def test_anchor_legacy_postprocessing_matches_frozen_evaluator(self):
  model=mock.Mock();model.config.plain_caption_terminal='newline';state={'passed':False};checked=anchor_guard(mock.Mock(return_value='one\n\ntwo\nextra'),'one\n\ntwo',state);checked(model,conv_mode='plain');self.assertTrue(state['passed'])
 def test_atomic_new_output_refuses_overwrite(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'record.json';op.write(p,{'a':1})
   with self.assertRaises(FileExistsError):op.write(p,{'a':2})
   self.assertEqual(op.read(p),{'a':1})
 def test_small_missing_set_has_no_loss(self):
  retained={n:'text' for n in self.names[:-1]};parts=op.partition(self.names,retained,4);self.assertEqual(sum(map(len,parts)),1)
if __name__=='__main__':unittest.main()
