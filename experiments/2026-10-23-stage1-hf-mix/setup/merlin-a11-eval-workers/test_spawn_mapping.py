"""CPU-only spawn fixture: every item worker loads verified local checkpoint bytes."""
import json,os,shutil,subprocess,sys,tempfile,unittest
from pathlib import Path

class SpawnMapping(unittest.TestCase):
 def test_spawn_mapping_and_component_backend_isolation(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);setup=p/'setup';setup.mkdir();source=Path(__file__).parent
   for name in ['unit_child.py','caption_child.py','shard_ops.py']:shutil.copy2(source/name,setup/name)
   src=p/'repo/src';(src/'vlm/inference').mkdir(parents=True)
   for path in [src/'vlm/__init__.py',src/'vlm/inference/__init__.py']:path.write_text('')
   (src/'vlm/inference/eval.py').write_text('import os\ndef load_model(path,*a,**kw):\n assert path==os.environ["UNIT_LOCAL_CHECKPOINT"],"logical checkpoint was opened"\n return path\n')
   (src/'torch.py').write_text('class C:\n def max_memory_allocated(self):return 0\n def max_memory_reserved(self):return 0\n def device_count(self):return 0\ncuda=C()\ndef set_num_threads(n):pass\ndef get_num_threads():return 8\n')
   modules=setup/'eval-approved-462646cc';modules.mkdir()
   stub='''import json,os,sys,multiprocessing
from pathlib import Path
from vlm.inference.eval import load_model
def sha256(p):return str(p)
def checkpoint_reader_scalars(p):return str(p)
def work(i):return (i,load_model(json.loads(Path(os.environ['UNIT_CONFIG']).read_text())['checkpoint']['path']))
def main():
 c=json.loads(Path(os.environ['UNIT_CONFIG']).read_text())
 if __name__=='read_shock_score':assert os.environ.get('VLM_DISABLE_CUDNN_SDPA')=='1'
 else:assert not os.environ.get('VLM_DISABLE_CUDNN_SDPA'),'backend leaked between components'
 with multiprocessing.get_context('spawn').Pool(2) as pool:rows=pool.map(work,range(7))
 assert [x[0] for x in rows]==list(range(7))
 assert all(x[1]==os.environ['UNIT_LOCAL_CHECKPOINT'] for x in rows)
'''
   for name in ['paper_heldout_score','read_shock_score','geometry_eval']:(modules/(name+'.py')).write_text(stub)
   control=p/'control';(control/'worker').mkdir(parents=True)
   c=dict(repo=str(p/'repo'),control=str(control),checkpoint={'path':str(p/'logical')},part='milestone',include_two_pass=True,output=str(p/'output'),two_pass_output=str(p/'two.json'),components=['coco','recap','geometry','centroid'],eval_commit='fixture')
   config=p/'config.json';config.write_text(json.dumps(c));env=dict(os.environ,UNIT_CONFIG=str(config),UNIT_LOCAL_CHECKPOINT=str(p/'verified-local'),VLM_COCO1000='/fixture/coco',RECAP256='/fixture/recap',VLM_EVAL_WORKERS='8',PYTHONDONTWRITEBYTECODE='1');env.pop('VLM_DISABLE_CUDNN_SDPA',None)
   for component in c['components']:
    r=subprocess.run([sys.executable,str(setup/'unit_child.py'),str(config),component],env=env,capture_output=True,text=True,timeout=30)
    self.assertEqual(r.returncode,0,r.stderr);self.assertEqual(json.loads((control/'worker'/(component+'-public.json')).read_text())['status'],'passed')
if __name__=='__main__':unittest.main()
