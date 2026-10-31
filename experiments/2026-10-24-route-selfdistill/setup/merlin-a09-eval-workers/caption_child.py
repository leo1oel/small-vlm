"""Run the frozen caption evaluator; redirect only model-file loading to verified local bytes."""
import json,os,sys,time,traceback,re
from pathlib import Path
from shard_ops import read,write

def local_loader(loader,logical,physical):
 def wrapped(path,*a,**kw):
  assert Path(path).resolve()==Path(logical).resolve()
  return loader(str(physical),*a,**kw)
 return wrapped

def anchor_guard(generator,expected,state):
 def wrapped(model,*args,**kwargs):
  result=generator(model,*args,**kwargs)
  if not state['passed']:
   value=result.strip()
   if kwargs.get('conv_mode')=='plain' and str(getattr(model.config,'plain_caption_terminal','newline'))=='newline':
    value=re.split(r"(?<!\n)\n(?!\n)",value,maxsplit=1)[0].strip()
   assert value==expected,'anchor equivalence failed before missing images'
   state['passed']=True
  return result
 return wrapped

def main():
 cfg=read(sys.argv[1]);slot=int(sys.argv[2]);root=Path(cfg['output']);work=root/'shards'/str(slot)
 logical=cfg['checkpoint']['path'];physical=Path(os.environ['CAP_LOCAL_CHECKPOINT'])
 sys.path[:0]=[str(Path(cfg['repo'])/'src'),str(Path(cfg['repo'])/'devtools')]
 import torch
 torch.set_num_threads(2)
 torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
 import eval_capeval_caption as original
 original.load_model=local_loader(original.load_model,logical,physical)
 anchor={'passed':False}
 original.generate_response=anchor_guard(original.generate_response,read(cfg['retained_path'])[cfg['anchor']],anchor)
 sys.argv=['eval_capeval_caption.py','--checkpoint',logical,'--images-dir',os.environ['CAP_LOCAL_IMAGES'],'--checklist-jsonl',str(work/'checklist.jsonl'),'--output',str(work/'captions.json'),'--max-new-tokens','2048']
 started=time.monotonic();code=2;error=None
 try:
  with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
   original.main()
  code=0
  captions=read(work/'captions.json');old=read(cfg['retained_path'])
  assert captions[cfg['anchor']]==old[cfg['anchor']],'anchor caption mismatch'
 except BaseException as e:
  code=2;error=type(e).__name__;raise
 finally:
  write(work/'child-public.json',{'status':'passed' if code==0 else 'failed','exit_code':code,'error_class':error,'seconds':time.monotonic()-started,'checkpoint':logical,'loaded_from':str(physical),'sdpa_backend':'math','max_memory_allocated_bytes':torch.cuda.max_memory_allocated(),'max_memory_reserved_bytes':torch.cuda.max_memory_reserved(),'cuda_devices':torch.cuda.device_count(),'threads':torch.get_num_threads(),'anchor_equivalence_passed':anchor['passed']})
if __name__=='__main__':main()
