from pathlib import Path
import json,sys,gzip,shutil
import numpy as np
sys.path.insert(0,'/Users/bytedance/Desktop/code/pr-80/devtools');import eval_stats as es
D=Path('/tmp/small-vlm-relaunch-20261028');C=D/'closeout-20261030'
for pr,e in [(80,'2026-10-23-stage1-hf-mix'),(82,'2026-10-24-route-selfdistill')]:
 p=C/f'final-analysis-{pr}.json';d=json.loads(p.read_text());pairs=[name.split(' minus ') for name in d['differences']];d['recap_paired_differences']={}
 for b,a in pairs:
  pa=D/'final-scores-20261029'/str(pr)/(a+'-s42')/'recap256.jsonl';pb=D/'final-scores-20261029'/str(pr)/(b+'-s42')/'recap256.jsonl';ra,rb=es.recap_rows(pa),es.recap_rows(pb)
  assert len(ra['keys'])==256 and np.array_equal(ra['keys'],rb['keys']) and np.array_equal(ra['tokens'],rb['tokens'])
  result={}
  for cond in es.RECAP_GAPS:
   if cond in ra and cond in rb:result[cond]=es.paired_ratio_difference(ra[cond]-ra['image'],ra['tokens'],rb[cond]-rb['image'],rb['tokens'])
  d['recap_paired_differences'][b+' minus '+a]=result
 p.write_text(json.dumps(d,indent=2)+'\n');exp=Path(f'/Users/bytedance/Desktop/code/pr-{pr}/experiments')/e;(exp/'final-analysis-20261030.json.gz').write_bytes(gzip.compress(p.read_bytes(),mtime=0))
 report=exp/'final-report-20261030.md';s=report.read_text();lines=['## Paired ReCap image-use contrasts','','Shuffled-image minus correct-image NLL; B minus A, nats/token, 256 paired examples and 10,000 bootstrap draws. All four original image-use ablations and intervals are retained in the JSON.','','| B minus A | Change in shuffled gap, 95% CI |','| --- | --- |']
 for name,r in d['recap_paired_differences'].items():
  v=r['shuffled'];lines.append(f"| {name} | {v['difference']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] |")
 s=s.replace('## Learning curves and retention','\n'.join(lines)+'\n\n## Learning curves and retention')
 cost=sum(x['training_gpu_hours'] for x in d['training'].values());additional=(f" With the separately measured Stage-1 command, the total is {cost+d['stage1_training']['training_command_gpu_hours']:.3f} GPU-h, above the original rough 72–80 GPU-h estimate; no extra arms or steps were run." if pr==80 else ' The original training estimate was about 87 GPU-h.')
 s=s.replace('GPU-h above are',f"Stage-2 training totals {cost:.3f} GPU-h.{additional}\n\nGPU-h above are")
 report.write_text(s);shutil.copyfile(Path(__file__),exp/'setup/evidence/closeout-20261030/secondary_contrasts.py');print(pr,{k:v['shuffled'] for k,v in d['recap_paired_differences'].items()})
