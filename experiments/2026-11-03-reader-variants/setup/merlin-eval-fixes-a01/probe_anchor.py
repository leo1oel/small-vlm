import json,sys
from pathlib import Path
from image_router_probe import anchor
from eval_stats import coco1000_rows
p,reference,out=map(Path,sys.argv[1:])
result=anchor(json.loads(p.read_text()),coco1000_rows(reference))
assert result['images']==1000
result['absolute_weighted_difference']=abs(result['probe_nll']-result['reference_nll'])
result['tolerance']=1e-3
result['status']='passed' if result['absolute_weighted_difference']<=1e-3 else 'failed'
with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result))
raise SystemExit(0 if result['status']=='passed' else 2)
