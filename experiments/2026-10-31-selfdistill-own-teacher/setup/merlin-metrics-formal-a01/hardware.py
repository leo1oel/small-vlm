import torch,json,sys,socket,math
from pathlib import Path
n=int(sys.argv[1]);host=socket.gethostname().split('.')[0]
assert host not in ['n124-174-050','n124-173-212']
assert torch.__version__=='2.14.1+cu130' and torch.version.cuda=='13.0'
assert torch.cuda.is_available() and torch.cuda.device_count()==n
devices=[]
for i in range(n):
 p=torch.cuda.get_device_properties(i);uid=str(p.uuid).lower().removeprefix('gpu-')
 assert uid not in ['f20547d1-ef13-fcbb-6672-d8c0b52c3818','6ed5f78c-48c5-22ee-f058-5a66bc1ba898']
 assert 'H100' in p.name and p.total_memory>75*(1<<30)
 with torch.cuda.device(i):
  a=torch.ones((64,64),device='cuda',dtype=torch.float32);v=(a@a).sum().item();assert math.isfinite(v) and v==262144
 devices.append({'index':i,'name':p.name,'uuid':uid,'total_memory':p.total_memory})
Path(sys.argv[2]).write_text(json.dumps({'status':'passed','host':host,'gpus':devices,'torch':torch.__version__,'cuda':torch.version.cuda},indent=2)+'\n')
print('hardware: passed')
