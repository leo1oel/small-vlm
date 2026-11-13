import gzip,json,tempfile,unittest
from pathlib import Path
import preserve_eval as m
from contract_eval import PATHS,ID,ID65,shape

class PreservationTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.source=self.root/'original';(self.source/'likelihood').mkdir(parents=True);self.dest=self.root/'copy';self.cp=str((self.root/'checkpoint').resolve())
  (self.source/'tier_a.json').write_text('{"existing":"summary"}\n');(self.source/'coco1000.json').write_text('{"existing":"per-item"}\n');(self.source/'judge').mkdir();(self.source/'judge/pass1.json').write_text('{"unchanged":true}\n')
  self.oldrows=[dict(key=str(i),label=i%100,correct=int(i<333)) for i in range(1000)]
  self.old=dict(n_items=1000,selection_sha256='a'*64,summary=dict(top1=dict(value=.333)),scorer=dict(config_sha256='c'*64,dtype='bfloat16',plain_caption_terminal='.',plain_caption_read_token=False))
  (self.source/(m.IMAGENET+'.json')).write_text(json.dumps(self.old));(self.source/(m.IMAGENET+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in self.oldrows))
 def prepare(self):
  self.manifest=m.make_manifest(self.source);m.copy_other_metrics(self.manifest,self.dest)
  self.rows=[dict(r,correct_no_period=int(i<400)) for i,r in enumerate(self.oldrows)]
  self.summary=dict(self.old,scorer=dict(self.old['scorer'],checkpoint=self.cp,self_distill_path='two_pass'),limit=0,summary=dict(top1=dict(value=.333),top1_no_period=dict(value=.4)))
 def validate(self):
  (self.dest/(m.IMAGENET+'.json')).write_text(json.dumps(self.summary));(self.dest/(m.IMAGENET+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
  return m.validate_result(self.manifest,self.dest,self.cp,'two_pass')
 def test_every_other_metric_and_original_preserved(self):
  self.prepare();before={r['name']:m.sha(self.source/r['name']) for r in self.manifest['files']};out=self.validate()
  self.assertEqual(out['top1_no_period'],.4);self.assertEqual(out['anchor_status'],'passed');self.assertEqual(out['other_metric_files_verified'],3)
  self.assertEqual(before,{r['name']:m.sha(self.source/r['name']) for r in self.manifest['files']})
 def test_image_rows_are_initially_absent(self):
  self.prepare();self.assertTrue(all(not (self.dest/n).exists() for n in m.REPLACED))
 def test_exact_two_image_tolerance_passes(self):
  self.prepare()
  for i in (333,334):self.rows[i]['correct']=1
  self.summary['summary']['top1']['value']=.335
  self.assertEqual(self.validate()['anchor_status'],'passed')
 def test_anchor_miss_is_reported_without_rejecting_scores(self):
  self.prepare()
  for i in (333,334,335):self.rows[i]['correct']=1
  self.summary['summary']['top1']['value']=.336
  result=self.validate();self.assertEqual(result['status'],'passed');self.assertEqual(result['anchor_status'],'miss-report-required')
 def test_duplicate_rows_rejected(self):
  self.prepare();self.rows[-1]=self.rows[0]
  with self.assertRaises(AssertionError):self.validate()
 def test_missing_period_field_rejected(self):
  self.prepare();del self.rows[0]['correct_no_period']
  with self.assertRaises(KeyError):self.validate()
 def test_changed_selection_rejected(self):
  self.prepare();self.summary['selection_sha256']='b'*64
  with self.assertRaises(AssertionError):self.validate()
 def test_changed_other_metric_rejected(self):
  self.prepare();(self.dest/'coco1000.json').write_text('changed')
  with self.assertRaises(AssertionError):self.validate()
 def test_changed_original_rejected(self):
  self.prepare();(self.source/'tier_a.json').write_text('changed')
  with self.assertRaises(AssertionError):self.validate()
 def test_existing_copy_is_not_overwritten(self):
  self.prepare();before=(self.dest/'tier_a.json').read_bytes()
  with self.assertRaises(FileExistsError):m.copy_other_metrics(self.manifest,self.dest)
  self.assertEqual((self.dest/'tier_a.json').read_bytes(),before)
 def test_symlink_rejected(self):
  (self.source/'link.json').symlink_to(self.source/'tier_a.json')
  with self.assertRaises(AssertionError):m.make_manifest(self.source)
 def test_private_file_rejected_before_manifest(self):
  (self.source/'fixture.private.log').write_text('synthetic placeholder only')
  with self.assertRaises(AssertionError):m.make_manifest(self.source)
 def test_compressed_original_rows_are_supported(self):
  for suffix in ('.json','.jsonl'):
   p=self.source/(m.IMAGENET+suffix);b=p.read_bytes();(self.source/(m.IMAGENET+suffix+'.gz')).write_bytes(gzip.compress(b,mtime=0));p.unlink()
  self.prepare();self.assertEqual(self.validate()['anchor_status'],'passed')
 def test_wrong_model_path_rejected(self):
  self.prepare();self.summary['scorer']['checkpoint']+='-wrong'
  with self.assertRaises(AssertionError):self.validate()
 def test_wrong_pass_rejected(self):
  self.prepare();self.summary['scorer']['self_distill_path']='single'
  with self.assertRaises(AssertionError):self.validate()
 def test_changed_scoring_precision_rejected(self):
  self.prepare();self.summary['scorer']['dtype']='float32'
  with self.assertRaises(AssertionError):self.validate()
 def test_nonfinite_rejected(self):
  self.prepare();self.summary['summary']['top1']['value']=float('nan')
  with self.assertRaises(AssertionError):self.validate()
 def test_incomplete_rows_rejected(self):
  self.prepare();self.rows.pop()
  with self.assertRaises(AssertionError):self.validate()
 def test_corrupt_copy_leaves_partial_and_original(self):
  manifest=m.make_manifest(self.source);before=(self.source/'coco1000.json').read_bytes();manifest['files'][0]['sha256']='0'*64
  with self.assertRaises(AssertionError):m.copy_other_metrics(manifest,self.dest)
  self.assertTrue(self.dest.exists());self.assertEqual((self.source/'coco1000.json').read_bytes(),before)
 def test_only_prescribed_five_paths(self):
  c=dict(arm='imagenet65',kind='periodfree-imagenet65',root='/fixture',eval_dir='/fixture/runs/'+ID+'/eval65',gpus=1,cpus=8,memory_mib=128000,timeout_seconds=21600,images=1000,paths=[dict(label=n,path=p,source_eval='/fixture/runs/'+ID65+'/eval/'+n) for n,p in PATHS]);shape(c)
  c['paths'].append(dict(c['paths'][0]))
  with self.assertRaises(AssertionError):shape(c)

if __name__=='__main__':unittest.main()
