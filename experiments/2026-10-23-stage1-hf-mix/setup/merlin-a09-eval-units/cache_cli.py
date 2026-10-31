import json,shutil,sys
from pathlib import Path
from input_cache import stage_models,verify_models
from shard_ops import write
root=Path(sys.argv[1]);manifest=Path(sys.argv[2]);out=Path(sys.argv[3]);reused=(root/'models-verified.json').exists()
receipt=stage_models(root,manifest);verify_models(root,manifest)
write(out,{'status':'passed','reused':reused,'root':str(root),'receipt':receipt,'free_bytes':shutil.disk_usage(root).free})
print(json.dumps({'status':'passed','bytes':receipt['bytes'],'seconds':receipt['seconds'],'reused':reused,'free_bytes':shutil.disk_usage(root).free}),flush=True)
