import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import remote_queue as q
from batch import ready
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
 def test_capacity_counts_queued_and_unknown(self):
  tasks=[dict(key=str(i),gpus=1) for i in range(9)];state={'tasks':{str(i):{'invoked':True} for i in range(8)}}
  self.assertEqual(q.active_count(state,tasks,1),8)
  state['tasks']['1']['terminal_established']=True;self.assertEqual(q.active_count(state,tasks,1),7)
 def test_worker_success_does_not_release_capacity(self):
  self.assertEqual(q.active_count({'tasks':{'a':{'invoked':True,'passed':True}}},[{'key':'a','gpus':1}],1),1)
 def test_terminal_labels(self):
  self.assertTrue(q.is_terminal({'arnold_trial_status':'killed'}));self.assertFalse(q.is_terminal({'status':8,'arnold_trial_status':'running'}))
 def test_dependencies_and_consumed(self):
  p={'tasks':[{'key':'cap','kind':'caption'},{'key':'judge','kind':'judge','depends_on':['cap']},{'key':'unit','kind':'eval-unit'}]}
  s={'tasks':{'cap':{'invoked':True},'unit':{'invoked':True}}};self.assertEqual(ready(p,s),[])
  s['tasks']['cap']['passed']=True;self.assertEqual([x['key'] for x in ready(p,s)],['judge'])
 def test_any_failure_stops_dispatch(self):
  self.assertEqual(ready({'tasks':[{'key':'a','kind':'eval-unit'}]},{'tasks':{'b':{'attention':'unknown'}}}),[])
 def test_release_binds_job_config(self):
  p=self.p/'budget.json';q.write(p,{'gpu_cap':8,'reservations':{'c':{'state':'submitted','job_id':'abc','config_sha256':'x'}}})
  s={'terminal_established':True,'native_terminal':True,'native':{'arnold_trial_status':'finished'},'terminal_at':q.now(),'submission':{'job_id':'wrong','config_sha256':'x'}}
  with self.assertRaises(AssertionError):q.release(p,{'control':'c'},s)
  self.assertEqual(q.read(p)['reservations']['c']['state'],'submitted')
  s['submission']['job_id']='abc';q.release(p,{'control':'c'},s);self.assertEqual(q.read(p)['reservations']['c']['state'],'native-terminal')
 def test_nonterminal_cannot_release(self):
  with self.assertRaises(AssertionError):q.release(self.p/'b',{}, {'terminal_established':False,'native_terminal':False})
 def test_nas_release_uses_supported_nonblocking_lock(self):
  p=self.p/'budget.json';q.write(p,{'gpu_cap':8,'reservations':{'c':{'state':'submitted','job_id':'abc','config_sha256':'x'}}})
  s={'terminal_established':True,'native_terminal':True,'native':{'arnold_trial_status':'finished'},'terminal_at':q.now(),'submission':{'job_id':'abc','config_sha256':'x'}}
  def nas_lock(fd,flags):
   if not flags&q.fcntl.LOCK_NB:raise OSError(38,'blocking flock unsupported')
  with patch.object(q.fcntl,'flock',side_effect=nas_lock):q.release(p,{'control':'c'},s)
  self.assertEqual(q.read(p)['reservations']['c']['state'],'native-terminal')
 def test_public_hash_corruption_refused(self):
  p=self.p/'out';p.write_text('old');row={'path':str(p),'bytes':3,'sha256':q.sha(p)};q.verify_files({'nested':[row]});p.write_text('new')
  with self.assertRaises(AssertionError):q.verify_files({'nested':[row]})
 def test_native_finished_is_not_scientific_success(self):
  w=self.p/'worker';w.mkdir();q.write(w/'completion.json',{'status':'failed','exit_code':2,'head':'h'})
  s={'native':{'arnold_trial_status':'finished'}};q.terminal_gate({'control':str(self.p),'head':'h'},s);self.assertEqual(s['attention'],'worker_failure')
 def test_worker_terminal_releases_without_native_poll(self):
  p=self.p/'budget.json';q.write(p,{'gpu_cap':8,'reservations':{'c':{'state':'submitted','job_id':'abc','config_sha256':'x'}}})
  s={'terminal_established':True,'worker_terminal':True,'completion':{'sha256':'done'},'terminal_at':q.now(),'submission':{'job_id':'abc','config_sha256':'x'}}
  with patch.object(q,'native',side_effect=AssertionError('must not poll terminal job')):q.release(p,{'control':'c'},s)
  self.assertEqual(q.read(p)['reservations']['c']['state'],'worker-terminal')
  self.assertFalse(q.read(p)['reservations']['c']['allocation_release_verified'])
 def test_canaries_gate_remaining_jobs(self):
  p={'tasks':[{'key':'rest','kind':'eval-unit','depends_on':['p80','p82']}]}
  self.assertEqual(ready(p,{'tasks':{'p80':{'passed':True}}}),[])
  self.assertEqual(len(ready(p,{'tasks':{'p80':{'passed':True},'p82':{'passed':True}}})),1)
if __name__=='__main__':unittest.main()
