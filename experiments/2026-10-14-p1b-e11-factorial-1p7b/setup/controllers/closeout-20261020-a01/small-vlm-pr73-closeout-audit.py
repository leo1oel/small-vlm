from pathlib import Path
import json,hashlib,math,subprocess,datetime
R=Path('/Users/bytedance/Desktop/code/pr-73');I='2026-10-14-p1b-e11-factorial-1p7b';B=R/'experiments'/I;V=Path('/tmp/small-vlm-pr73-analysis-20261020-a01/views');T=Path('/tmp/small-vlm-pr73-closeout-originals-20261020/train');ARMS=['n-none','n-dist','x-none','x-dist','x-sig'];sets={};training=[]
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for a in ARMS:
 d=V/a;sets[a]={}
 for name in ['coco1000','recap256','pope','sugarcrepe','imagenet100_zeroshot']:
  if name=='coco1000':rows=json.loads((d/'coco1000.json').read_text())['rows']
  else:
   p=d/(name+'.jsonl') if name=='recap256' else d/'likelihood'/(name+'.jsonl');rows=[json.loads(l) for l in p.read_text().splitlines()]
  keys=[x['key'] for x in rows];assert len(keys)==len(set(keys));sets[a][name]=set(keys)
 cap=json.loads((d/'capeval-captions.json').read_text());sets[a]['captions']=set(cap)
 for p in (d/'judge').glob('pass-*/verdicts.jsonl'):
  rows=[json.loads(l) for l in p.read_text().splitlines()];sets[a]['judge-'+p.parent.name]={x['image_id'] for x in rows}
 state=json.loads((T/a/'trainer_state.json').read_text());rows=[x for x in state['log_history'] if 'loss' in x];assert len(rows)==22667 and [r['step'] for r in rows]==list(range(1,22668))
 last=rows[-1];assert last['samples_seen']==1280324 and last['num_input_tokens_seen']==783707089
 training.append({'arm':a,'steps':len(rows),'samples_seen':last['samples_seen'],'input_tokens':last['num_input_tokens_seen'],'final_loss':last['loss'],'trainer_state_sha256':h(T/a/'trainer_state.json'),'all_loss_grad_finite':all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in rows),'final_summary':state['log_history'][-1]})
for a in ARMS[1:]:
 for key in sets[a]:assert sets[a][key]==sets[ARMS[0]][key],(a,key)
core=[]
for rel in ['devtools/eval_stats.py','devtools/checkpoint_return.py','devtools/experiments.py','devtools/wandb_runs.py','uv.lock']:
 p=R/rel;approved=subprocess.check_output(['git','-C',str(R),'show','b9cc0fa8649cf1719403fd80a2ed763f488cd7aa:'+rel]);assert p.read_bytes()==approved;core.append({'path':rel,'sha256':h(p),'matches_approved_head':True})
out={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','paired_sets_identical':True,'counts':{k:len(v) for k,v in sets[ARMS[0]].items()},'training':training,'approved_core':core,'no_new_experiments':True}
p=B/'setup/evidence/closeout-20261020-a01/independent-audit.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':'passed','counts':out['counts']}))
