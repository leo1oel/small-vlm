import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import centroid_recovery_ops as o
class Tests(unittest.TestCase):
 def check(self,mut=None,passes=False,kind='geometry'):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)
   def save(n,d):
    q=p/n;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(json.dumps(d));return o.sha(q)
   old={k:k for k in ['head','arm','scientific_base','code_sources','repo','shared_root','shared_receipt_sha256','checkpoint_manifests']}
   old.update(pr=93,kind=kind,step=22667 if kind=='geometry' else 1000,eval_workers=8,seed=42,gpus=1,cpus=8,memory_mib=128000,control=str(p/'old'),output=str(p/'out'))
   h=save('original.json',old);dh=save('old/worker/completion.json',dict(status='failed',head='head'));sh=save('old/STOP',dict(reason='observed error'))
   eh=save('old/worker/geometry-error-public.json',dict(exceptions=[dict(worker_error_class='ValueError',worker_frames=[dict(file='reader_handoff_audit.py',line=48)])]))
   gh=save('old/worker/score-prefix-gate.json',dict(status='passed',step=1000,accepted_scope='COCO-1000 and ReCap-256 only'))
   c=dict(old,kind='centroid',control=str(p/'new'),output=str(p/'newout'),original_config=str(p/'original.json'),original_config_sha256=h,original_completion_sha256=dh,original_stop_sha256=sh,geometry_error_sha256=eh,prefix_gate_sha256=gh)
   if mut:mut(c,p,save)
   with patch.object(o,'validate_base',return_value=True):
    if passes:self.assertTrue(o.validate(c,p))
    else:
     with self.assertRaises((AssertionError,KeyError)):o.validate(c,p)
 def test_final(self):self.check(passes=True)
 def test_milestone(self):self.check(passes=True,kind='milestone')
 def test_changed_kind(self):self.check(lambda c,p,s:c.update(kind='geometry'))
 def test_changed_step(self):self.check(lambda c,p,s:c.update(step=5000))
 def test_changed_seed(self):self.check(lambda c,p,s:c.update(seed=7))
 def test_changed_checkpoint(self):self.check(lambda c,p,s:c.update(checkpoint_manifests=['new']))
 def test_original_active(self):self.check(lambda c,p,s:c.update(original_completion_sha256=s('old/worker/completion.json',dict(status='running',head='head'))))
 def test_original_has_centroid(self):self.check(lambda c,p,s:s('out/centroid_probe.json',{}))
 def test_wrong_failure(self):self.check(lambda c,p,s:c.update(geometry_error_sha256=s('old/worker/geometry-error-public.json',dict(exceptions=[]))))
 def test_stop_hash(self):self.check(lambda c,p,s:c.update(original_stop_sha256='different'))
 def test_unchanged_task(self):
  text=(Path(__file__).parent/'centroid_eval.slurm').read_text().split('case "$PART" in')[1]
  self.assertIn('--tasks centroid',text);self.assertNotIn('--limit',text);self.assertNotIn('--save-features',text);self.assertNotIn('coco1000',text)
 def test_output_gate(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);c=dict(output=t,head='h',arm='a',step=1000);d=dict(n_train=5000,n_val=5000,checkpoint='/exact',limit=0,classes='every tenth of the sorted 1000 ImageNet-1k synsets',accuracy_by_layer=list(range(29)))
   (p/'centroid_probe.json').write_text(json.dumps(d));self.assertEqual(o.evaluation_gate(c,'/exact')['status'],'passed')
 def test_wrong_output_checkpoint(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);c=dict(output=t,head='h',arm='a',step=1000);d=dict(n_train=5000,n_val=5000,checkpoint='/wrong',limit=0,classes='every tenth of the sorted 1000 ImageNet-1k synsets',accuracy_by_layer=list(range(29)))
   (p/'centroid_probe.json').write_text(json.dumps(d))
   with self.assertRaises(AssertionError):o.evaluation_gate(c,'/exact')
 def test_truncated_output_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);(p/'centroid_probe.json').write_text(json.dumps(dict(n_train=100,n_val=100)))
   with self.assertRaises(AssertionError):o.evaluation_gate(dict(output=t),'/exact')
 def test_actual_approved_output_schema(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);raw=(Path(__file__).parent/'centroid-schema-fixture.json').read_bytes();d=json.loads(raw)
   # Preserve the approved output schema; adapt only the Linux checkpoint path
   # for this host's /tmp -> /private/tmp resolution in the local CPU fixture.
   cp=str((p/'checkpoint').resolve());d['checkpoint']=cp;(p/'centroid_probe.json').write_text(json.dumps(d))
   self.assertEqual(o.evaluation_gate(dict(output=t,head='fixture',arm='fixture',step=1000),cp)['status'],'passed')
if __name__=='__main__':unittest.main()
