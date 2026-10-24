import ast,base64,hashlib,importlib.util,json,pathlib,tempfile,unittest
D=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('batch',D/'batch.py');batch=importlib.util.module_from_spec(spec);spec.loader.exec_module(batch)
class Checks(unittest.TestCase):
 def test_slot_partition(self):
  parts=batch.partitions([f'GPU-{i}' for i in range(8)],list(range(64)))
  self.assertEqual(len(set(d for d,c in parts)),8);self.assertEqual(len(set(j for d,c in parts for j in c)),64)
 def test_duplicate_gpus_rejected(self):
  with self.assertRaises(AssertionError):batch.partitions(['x']*8,list(range(64)))
 def test_insufficient_cpu_rejected(self):
  with self.assertRaises(AssertionError):batch.partitions(list(map(str,range(8))),list(range(63)))
 def test_no_native_submit(self):
  s=(D/'batch.py').read_text()+(D/'handoff.py').read_text()
  for text in ['job submit','job create','sbatch','mlrunner']:self.assertNotIn(text,s)
 def test_recipe_unchanged(self):
  ids={72:'2026-10-18-p1a-prior-retention-probe',73:'2026-10-14-p1b-e11-factorial-1p7b'}
  for pr,id in ids.items():
   original=D/'fixtures'/f'worker-pr{pr}-original.py'
   def recipe(path):
    tree=ast.parse(path.read_text());node=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=="cfg['kind'] in ['smoke', 'train']")
    return ast.dump(node,include_attributes=False)
   self.assertEqual(recipe(original),recipe(D/f'worker-pr{pr}.py'))
 def test_protected_config_fields(self):
  p=json.loads((D/'plan.json').read_text())
  self.assertEqual([len(p[k]) for k in ['probes','smokes','trains']],[28,5,5]);self.assertEqual(len(p['completed_reuse']),2);self.assertEqual(len(p['draining']),2)
  for item in p['probes']+p['smokes']+p['trains']:
   c=json.loads((D/item['config']).read_text());original=D/'fixtures'/item['config']
   old=json.loads(original.read_text())
   for k,v in old.items():
    if k!='control':self.assertEqual(c[k],v)
 def test_smoke_gate_before_formal(self):
  s=(D/'batch.py').read_text();self.assertLess(s.index("for item in plan['smokes']:results"),s.index("all-smokes-passed.json"));self.assertLess(s.index("all-smokes-passed.json"),s.index("for item in plan['trains']:results"))
 def test_one_shot_and_receipts(self):
  b=(D/'batch.py').read_text();w=(D/'worker-pr73.py').read_text();h=(D/'handoff.py').read_text()
  self.assertIn("job_id=None",b);self.assertIn("sub['job_id'] is None",w);self.assertIn(".open('x')",b);self.assertIn("task['state']=='queued'",h);self.assertIn("entry[0]['hold'] is True",h)
 def test_reuse_hash_gate(self):
  tree=ast.parse((D/'handoff.py').read_text());keep=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['read','sha','verify_probe']]
  env={'pathlib':pathlib,'json':json,'hashlib':hashlib};exec(compile(ast.Module(body=keep,type_ignores=[]),'<gate>','exec'),env)
  with tempfile.TemporaryDirectory() as tmp:
   r=pathlib.Path(tmp);w=r/'control/worker';w.mkdir(parents=True);out=r/'out';out.mkdir();(out/'centroid_correct.json').write_text('{}');(out/'centroid_probe.json').write_text('{}')
   (w/'completion.json').write_text(json.dumps({'status':'passed','exit_code':0,'phase':'completed'}));(w/'centroid-verification.json').write_text(json.dumps({'status':'passed','n_train':5000,'n_val':5000,'correct_sha256':env['sha'](out/'centroid_correct.json'),'probe_sha256':env['sha'](out/'centroid_probe.json')}))
   item={'control':str(w.parent),'output':str(out)};env['verify_probe'](item)
   (out/'centroid_probe.json').write_text('{"changed":1}')
   with self.assertRaises(AssertionError):env['verify_probe'](item)
if __name__=='__main__':unittest.main()
