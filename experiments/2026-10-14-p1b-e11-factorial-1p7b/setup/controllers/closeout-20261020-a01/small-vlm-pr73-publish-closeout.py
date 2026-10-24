"""Publish reviewed result artifacts once; protect concurrent PR and checkout changes."""
from pathlib import Path
import subprocess,json,hashlib,datetime,os,sys
R=Path('/Users/bytedance/Desktop/code/pr-73');I='2026-10-14-p1b-e11-factorial-1p7b';B=R/'experiments'/I;E=B/'setup/evidence/closeout-20261020-a01';BR='exp/sma-23-2026-10-14-p1b-e11-factorial-1p7b';REPO='leo1oel/small-vlm';URL='https://github.com/'+REPO+'/pull/73';PREFIX=f'experiments/{I}/';EXCLUDE=PREFIX+'setup/input-cache-ranged-v1/'
def run(args,**kw):return subprocess.run(args,cwd=R,check=True,capture_output=True,text=True,**kw).stdout
def gh(endpoint):return json.loads(run(['gh','api',endpoint]))
def snapshot():
 p=gh('repos/'+REPO+'/pulls/73');out={'head':p['head']['sha'],'state':p['state'],'labels':sorted(x['name'] for x in p['labels']),'body_sha256':hashlib.sha256((p['body'] or '').encode()).hexdigest(),'title':p['title'],'items':{}}
 for kind,endpoint in [('comments',f'issues/73/comments'),('reviews','pulls/73/reviews'),('reviewcomments','pulls/73/comments')]:
  raw=run(['gh','api','--paginate','--slurp','repos/'+REPO+'/'+endpoint+'?per_page=100']);pages=json.loads(raw);items=[x for page in pages for x in page];out['items'][kind]=[{'id':x['id'],'updated_at':x.get('updated_at',x.get('submitted_at')),'body_sha256':hashlib.sha256((x.get('body') or '').encode()).hexdigest()}for x in items]
 return out
def allowed(p):return p=='experiments/README.md' or (p.startswith(PREFIX) and not p.startswith(EXCLUDE))
def body(mode):
 spec=f'https://github.com/{REPO}/blob/{BR}/experiments/{I}/README.md#results';ev=f'https://github.com/{REPO}/tree/{BR}/experiments/{I}/setup/evidence/closeout-20261020-a01';final=mode=='final'
 return '\n'.join(['🤖 seed (runner seed)','', '## Summary','',
'The five-arm 1.7B factorial is complete: the distilled interface advantage is **−0.2806 nats/token**, paired 95% CI **[−0.3140, −0.2470]**, close to −0.2942 at 0.6B. All four primary contrasts clear both the approved numeric noise threshold and the corrected five-arm maximum-spread threshold.',
'',f'[Results, paired comparisons, training curves and limitations]({spec}). Single seed; the extra tower pre-pass and different Stage-1 recipes limit causal scaling claims. Gate B selection remains a captain decision.','',
'## Evidence','',
'| Check | Status |','| --- | --- |','| Formal training | 5/5 × 22,667 steps |','| GPU evaluation | 30/30 units; no GPU work remains |','| CAPEval judge | 15/15 passes; 300 images/pass, zero failed images |','| Statistics | 10,000 paired bootstrap draws; full per-arm and per-contrast artifacts |','| W&B | 5 finished posthoc imports; all original step/loss rows verified |',
'| Azure checkpoint returns | '+('25/25 checkpoints; 235 files; size/SHA readback passed |' if final else 'In progress; status stays running until all 25 verify |'),
'',f'[Original receipts, retention indexes and validation]({ev}). The spec incorrectly labels 0.0059 as the five-arm maximum baseline spread; the true maximum is 0.02036. Both thresholds give the same four primary verdicts. The frozen spec is preserved and the correction is disclosed.',
'', '## Merge Danger','',
'- Door: two-way; experiment artifacts and generated registry only. No core or scientific configuration changes.',
'- Blast Radius: PR73 experiment record. Large originals and full checkpoint/resume state remain on NAS; optimizer state was not requested for Azure.',
'- Review: choose N-best and whether X-dist enters Gate B; acknowledge the spread correction. '+('Technical closeout is complete; do not launch more experiments from this report.' if final else 'Archival closeout remains open while checkpoint transfers finish.'),''])
def comment(mode):
 spec=f'https://github.com/{REPO}/blob/{BR}/experiments/{I}/README.md#results'
 if mode=='final':return f'🤖 seed (runner seed)\n\n**Technical closeout complete.** All 25 prescribed checkpoints (235 files) passed Azure size/SHA readback; five W&B imports and all result/statistical checks are verified. [Final results and evidence]({spec}). Status is now **results**, awaiting captain review and the Gate B/spread-wording decisions in `tldr.needs_decision`. No new experiment was launched.\n'
 return f'🤖 seed (runner seed)\n\n**Results ready: 5/5 trainings, 30/30 GPU units and 15/15 judge passes complete.** The distilled interface term is **−0.2806** nats/token (paired 95% CI **[−0.3140, −0.2470]**), close to −0.2942 at 0.6B. [Full comparison, curves and limitations]({spec}).\n\nThe five-arm 0.6B spread is 0.02036, not the spec’s 0.0059; all four primary verdicts survive either threshold. W&B was disabled during training, so five explicitly posthoc histories were imported and every step/loss verified. **Checkpoint upload/readback is still running; status remains running.** Gate B and the wording correction are in `tldr.needs_decision`.\n'
def publish(mode,expected_head,expected_snapshot=None):
 assert mode in ['pending','final'];assert run(['git','branch','--show-current']).strip()==BR;assert run(['git','rev-parse','HEAD']).strip()==expected_head
 fresh=snapshot();assert fresh['head']==expected_head and fresh['state']=='open' and 'exp:approved' in fresh['labels']
 if expected_snapshot is not None:assert fresh==expected_snapshot,'external PR activity changed; stop for review'
 assert not run(['git','diff','--cached','--name-only']).strip(),'unexpected staged changes'
 modified=run(['git','diff','--name-only']).splitlines();untracked=run(['git','ls-files','--others','--exclude-standard']).splitlines();paths=sorted(set(modified+[p for p in untracked if not p.startswith(EXCLUDE)]));assert paths and all(allowed(p) for p in paths),paths
 expected={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in paths};run(['git','add','--',*paths]);assert sorted(run(['git','diff','--cached','--name-only']).splitlines())==paths
 run(['git','-c','core.whitespace=cr-at-eol,-blank-at-eof','diff','--cached','--check'])
 for p,h in expected.items():assert hashlib.sha256(subprocess.check_output(['git','show',':'+p],cwd=R)).hexdigest()==h
 receipt={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'mode':mode,'previous_head':expected_head,'files':expected,'snapshot_before':fresh}
 # No push if the PR changed while staging.
 assert snapshot()==fresh
 run(['git','commit','-m','Record SMA-23 '+('verified archival closeout' if mode=='final' else 'final factorial results and pending checkpoint returns')]);head=run(['git','rev-parse','HEAD']).strip();receipt['head']=head
 for p,h in expected.items():assert hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+p],cwd=R)).hexdigest()==h
 assert snapshot()==fresh
 run(['git','push','--no-thin','origin','HEAD:refs/heads/'+BR]);assert run(['git','ls-remote','origin','refs/heads/'+BR]).split()[0]==head;assert snapshot()['head']==head
 tmp=Path('/tmp')/('small-vlm-pr73-'+mode+'-body.md');tmp.write_text(body(mode));run(['gh','pr','edit','73','--repo',REPO,'--body-file',str(tmp)])
 if mode=='final':run(['gh','pr','edit','73','--repo',REPO,'--remove-label','exp:running','--add-label','exp:results'])
 text=comment(mode);payload=Path('/tmp')/('small-vlm-pr73-'+mode+'-comment.json');payload.write_text(json.dumps({'body':text}));res=json.loads(run(['gh','api','repos/'+REPO+'/issues/73/comments','--method','POST','--input',str(payload)]));read=gh('repos/'+REPO+'/issues/comments/'+str(res['id']));assert read['body']==text;receipt['comment_url']=read['html_url'];receipt['comment_id']=read['id'];receipt['comment_body_sha256']=hashlib.sha256(text.encode()).hexdigest();receipt['snapshot_after']=snapshot();assert gh('repos/'+REPO+'/pulls/73')['body']==body(mode);assert receipt['snapshot_after']['head']==head and 'exp:approved' in receipt['snapshot_after']['labels']
 Path('/tmp/small-vlm-pr73-'+mode+'-publication-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:receipt[k] for k in ['mode','head','comment_url']}),flush=True);return receipt
if __name__=='__main__':
 mode=sys.argv[1];expected=sys.argv[2];publish(mode,expected)
