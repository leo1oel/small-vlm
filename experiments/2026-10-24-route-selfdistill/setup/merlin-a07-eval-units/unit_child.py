"""Run unmodified approved score modules, redirecting only file loading to verified local bytes."""
import json,os,sys,time,traceback
from pathlib import Path
from shard_ops import read,write
from caption_child import local_loader

def commands(c,component):
 cp=c['checkpoint']['path'];out=Path(c['output']);coco=os.environ['VLM_COCO1000'];recap=os.environ['RECAP256']
 if component=='coco':
  result=[]
  if c['part']=='milestone':result.append(('paper_heldout_score',[cp,coco,str(out/'coco1000.json'),'--allow-unverified-overlap']))
  if c['include_two_pass']:result.append(('paper_heldout_score',[cp,coco,c['two_pass_output'],'--allow-unverified-overlap','--self-distill-path','two_pass']))
  return result
 if component=='recap':return [('read_shock_score',['--checkpoint',cp,'--eval-dir',recap,'--output',str(out/'recap256.jsonl')])]
 if component in ['geometry','centroid']:
  args=['--checkpoint',cp,'--output-dir',str(out),'--tasks',component]
  if component=='geometry':args+=['--limit','256']
  return [('geometry_eval',args)]
 raise ValueError('unapproved component')

def main():
 c=read(sys.argv[1]);component=sys.argv[2];start=time.monotonic();status='failed';error=None;frames=[]
 sys.path[:0]=[str(Path(c['repo'])/'src'),str(Path(c['repo'])/'devtools')]
 import torch,importlib
 torch.set_num_threads(2 if c['part']=='milestone' else 8)
 logical=Path(c['checkpoint']['path']);physical=Path(os.environ['UNIT_LOCAL_CHECKPOINT'])
 try:
  import vlm.inference.eval as ie
  ie.load_model=local_loader(ie.load_model,logical,physical)
  for module,args in commands(c,component):
   if module=='read_shock_score':os.environ['VLM_DISABLE_CUDNN_SDPA']='1'
   original=importlib.import_module(module)
   if module=='paper_heldout_score':
    oldsha=original.sha256
    def mapped_sha(path):
     path=Path(path)
     return oldsha(physical/path.relative_to(logical) if path.is_relative_to(logical) else path)
    original.sha256=mapped_sha
    oldscalars=original.checkpoint_reader_scalars
    def mapped_scalars(path):
     assert Path(path)==logical
     return oldscalars(physical)
    original.checkpoint_reader_scalars=mapped_scalars
   sys.argv=[module+'.py',*args];original.main()
   if module=='paper_heldout_score':original.sha256=oldsha;original.checkpoint_reader_scalars=oldscalars
  status='passed'
 except BaseException as e:
  error=type(e).__name__;frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)];raise
 finally:
  write(Path(c['control'])/'worker'/(component+'-public.json'),dict(status=status,error_class=error,frames=frames,seconds=time.monotonic()-start,component=component,checkpoint=str(logical),loaded_from=str(physical),max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),max_memory_reserved_bytes=torch.cuda.max_memory_reserved(),threads=torch.get_num_threads(),cuda_devices=torch.cuda.device_count()))
if __name__=='__main__':main()
