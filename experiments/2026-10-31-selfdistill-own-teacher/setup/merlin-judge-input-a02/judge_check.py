from pathlib import Path
import json
from closeout_ops import read,sha
def verify_pass(directory,model_name,captions_path):
 p=Path(directory);meta=read(p/'judge_metadata.json');errors=read(p/'judge_errors.json');rows=[json.loads(l) for l in (p/'verdicts.jsonl').read_text().splitlines() if l.strip()]
 assert meta['official_capeval_commit']=='4097b9c8f246609b426f14791caf9f74e7e44657' and meta['official_prompt_parser_and_aggregation_reused']
 assert meta['num_images']==300 and meta['num_checklist_items']==14965 and meta['workers']==8 and meta['max_completion_tokens']==8192 and meta['judge_provider']=='azure'
 assert meta['captions']==str(Path(captions_path).resolve()) and meta['response_models']
 assert errors['failed']==0 and errors['model_name']==model_name
 prepared={x['image_id']:x for x in [json.loads(l) for l in (p/'prepared.jsonl').read_text().splitlines() if l.strip()]}
 evaluated=[json.loads(l) for l in (p/'evaluate.jsonl').read_text().splitlines() if l.strip()]
 assert len(prepared)==len(evaluated)==300 and {x['image_id'] for x in evaluated}==set(prepared)
 for x in evaluated:assert x['status']=='ok' and x['model_id']==model_name and x['caption']==prepared[x['image_id']]['caption']
 assert len(rows)==300 and len({x['image_id'] for x in rows})==300 and sum(x['total1'] for x in rows)==14965
 for x in rows:
  assert x['status']=='ok' and x['total1']==len(x['verdicts'])==x['yes1']+x['no1']+x['not_mentioned1']
  assert set(x['verdicts'])<=set('ynm') and x['yes1']==x['verdicts'].count('y') and x['no1']==x['verdicts'].count('n')
 return dict(status='passed',images=300,items=14965,judge=meta['requested_judge_model'],response_models=meta['response_models'],files=[dict(path=str(p/n),bytes=(p/n).stat().st_size,sha256=sha(p/n)) for n in ['judge_metadata.json','judge_errors.json','verdicts.jsonl','evaluate.jsonl','prepared.jsonl']])
