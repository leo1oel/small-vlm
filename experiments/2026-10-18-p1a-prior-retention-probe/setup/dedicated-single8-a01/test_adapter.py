import ast,copy,hashlib,importlib.util,json,pathlib,tempfile,unittest
D=pathlib.Path(__file__).resolve().parent
FIXTURES=D.parent/'resident-single8-a01/fixtures'
def module(name):
 s=importlib.util.spec_from_file_location(name,D/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
batch=module('batch');resident=module('resident')
class Checks(unittest.TestCase):
 def test_partition_exclusive(self):
  parts=batch.partitions([f'GPU-{i}' for i in range(8)],list(range(64)))
  self.assertEqual(len({d for d,c in parts}),8);self.assertEqual(len({j for d,c in parts for j in c}),64)
  for c in [list(range(63))]:
   with self.assertRaises(AssertionError):batch.partitions(list(map(str,range(8))),c)
  with self.assertRaises(AssertionError):batch.partitions(['same']*8,list(range(64)))
 def test_science_ast_unchanged(self):
  ids={72:'2026-10-18-p1a-prior-retention-probe',73:'2026-10-14-p1b-e11-factorial-1p7b'}
  def recipe(p):
   tree=ast.parse(p.read_text());return ast.dump(next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=="cfg['kind'] in ['smoke', 'train']"),include_attributes=False)
  for n,eid in ids.items():
   orig=FIXTURES/f'worker-pr{n}-original.py'
   self.assertEqual(recipe(orig),recipe(D/f'worker-pr{n}.py'))
 def test_protected_config(self):
  plan=json.loads((D/'plan.json').read_text());self.assertEqual([len(plan[k]) for k in ['probes','smokes','trains']],[28,5,5])
  for item in plan['probes']+plan['smokes']+plan['trains']:
   c=json.loads((D/item['config']).read_text());p=FIXTURES/item['config']
   for k,v in json.loads(p.read_text()).items():
    if k!='control':self.assertEqual(c[k],v)
 def test_one_native_eight_gpu(self):
  m=json.loads((D/'launch.yaml').read_text());r=m['jobDefVersion']['resource']['arnoldConfig']['roles'];self.assertEqual(len(r),1);self.assertEqual((r[0]['num'],r[0]['gpu'],r[0]['cpu']),(1,8,64))
 def test_no_nested_submit(self):
  for p in [D/'batch.py',D/'resident.py',D/'worker-pr72.py',D/'worker-pr73.py']:
   s=p.read_text()
   for token in ['submitv2','job create','sbatch','mlrunner']:self.assertNotIn(token,s)
 def test_queue_pins_and_duplicates(self):
  old=resident.ROOT;resident.ROOT=D
  try:
   q=json.loads((D/'queue.json').read_text());self.assertEqual(len(resident.validate_queue(q)),1)
   x=copy.deepcopy(q);x['entries'].append(x['entries'][0])
   with self.assertRaises(AssertionError):resident.validate_queue(x)
   x=copy.deepcopy(q);x['entries'][0]['script_sha256']='0'*64
   with self.assertRaises(AssertionError):resident.validate_queue(x)
   x=copy.deepcopy(q);x['entries'][0]['approval_recorded']=False
   with self.assertRaises(AssertionError):resident.validate_queue(x)
  finally:resident.ROOT=old
 def test_full_smoke_gate(self):
  s=(D/'batch.py').read_text();self.assertLess(s.index("for item in plan['smokes']:results"),s.index("all-smokes-passed.json"));self.assertLess(s.index("all-smokes-passed.json"),s.index("for item in plan['trains']:results"))
 def test_withdrawn_and_reuse_gate(self):
  h=json.loads((D/'handoff-passed.json').read_text());w=json.loads((D/'loan-withdrawal.json').read_text())
  self.assertTrue(h['all_standalones_terminal']);self.assertEqual(len(h['drained'])+len(h['reused']),4);self.assertEqual(w['phase'],'withdrawn');self.assertTrue(w['batch_never_invoked']);self.assertTrue(w['controller_cycle_after_hold'])
  s=(D/'batch.py').read_text();self.assertIn("item['completion_sha256']",s);self.assertIn("item['proof_sha256']",s)
 def test_fail_closed_one_shot(self):
  s=(D/'resident.py').read_text();self.assertIn("elif d.exists():raise RuntimeError",s);self.assertIn("assert rc==0",s);self.assertIn("d.mkdir()",s)
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'receipt.json';resident.create(p,{'ok':True})
   with self.assertRaises(FileExistsError):resident.create(p,{'ok':True})
if __name__=='__main__':unittest.main()
