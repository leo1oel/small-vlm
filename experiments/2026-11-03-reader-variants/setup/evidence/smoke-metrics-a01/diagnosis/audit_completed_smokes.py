import ast,datetime,hashlib,json,math,sys
from pathlib import Path
D=Path('/tmp/small-vlm-sma59-61-metrics-20261104');O=Path('/tmp/small-vlm-sma59-61-20261104')
sys.path.insert(0,str(D/'src'));from metric_guard import Guard,GateFailure,relative
ids={89:'2026-10-31-selfdistill-own-teacher',93:'2026-11-03-reader-variants',94:'2026-11-03-route-variants'}
base=json.loads((D/'src/anchors.json').read_text());allrows={};records=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for pr,ex in ids.items():
 root=O/f'pr-{pr}'/'experiments'/ex/'setup/evidence/smoke-metrics-a01'
 for a in sorted(root.iterdir()):
  if not a.is_dir():continue
  arm=a.name;training=a/'training';cp=training/'checkpoint-4';state=json.loads((cp/'trainer_state.json').read_text());done=json.loads((a/'worker/completion.json').read_text());complete=json.loads((cp/'checkpoint_complete.json').read_text());rows=[r for r in state['log_history'] if 'loss' in r]
  assert done['status']=='failed' and done['exit_code']==2 and done['child_exit_code']==0
  assert state['global_step']==complete['global_step']==4 and complete['world_size']==4 and [r['step'] for r in rows]==[1,2,3,4]
  allrows[arm]=rows[0]
  anchor=None
  if pr==89:anchor=dict(row=base['n-selfdistill']['step1'],tolerance=1e-4,keys=['loss','caption_single_ce','caption_two_pass_ce','caption_self_distill_kl'])
  if pr==93 and arm not in ['n-reader-sep','n-reader-text-kv']:anchor=dict(row=base['n-dist']['step1'],tolerance=1e-4 if arm=='n-reader-kv-copy' else 1e-3,keys=['loss'])
  if pr==94 and arm=='x-dist':anchor=dict(row=base['x-dist']['step1'],tolerance=1e-4,keys=['loss'])
  guard=Guard(pr,arm,True,anchor)
  checks=[]
  try:
   for row in rows:guard.update(row)
  except GateFailure as e:checks.append(dict(rule=e.rule,values=e.values))
  plan=json.loads(next(training.glob('campaign-plan-*.json')).read_text());assert (plan['world'],plan['nproc'],plan['grad_accum'],plan['token_budget'],plan['seed'],plan['max_steps'],plan['segment_steps'])==(4,4,2,8000,42,22667,4)
  assert plan['throughput']=='default' and plan['mode']=='smoke'
  pc=json.loads((training/'precision-contract.json').read_text());assert pc['master_weights']=='fp32 parameters' and pc['compute']=='bf16 autocast' and set(pc['trainable_elements_by_dtype'])=={'torch.float32'}
  assert not (a/f'worker/train-{arm}-metrics.jsonl').exists() and not (a/f'worker/train-{arm}-step1.json').exists()
  source=D/f'package-pr{pr}'/'worker.py';tree=ast.parse(source.read_text());tree.body=[n for n in tree.body if getattr(n,'name',None) in ['finite','verify_training']]
  scope=dict(json=json,math=math,CFG=dict(pr=pr),sha=sha)
  exec(compile(tree,str(source),'exec'),scope)
  failure=None
  try:scope['verify_training'](training,arm,Guard(pr,arm,True,anchor),[])
  except AssertionError as e:failure=str(e)
  assert failure=='public metric stream incomplete'
  facts=[json.loads(line) for line in (a/f'worker/train-{arm}-startup.jsonl').read_text().splitlines()]
  captured=[];scope.update(WORK=Path('/unused-posthoc'),write=lambda path,payload:captured.append(payload))
  scope['verify_training'](training,arm,guard,facts)
  assert len(captured)==1 and captured[0]['status']=='passed'
  record=dict(pr=pr,arm=arm,job_id=json.loads((a/'submission.json').read_text())['job_id'],head=done['head'],worker_status=done['status'],worker_finished_at=done['at'],child_exit_code=0,wrapper_exit_code=2,checkpoint_step=4,world_size=4,trainer_state_sha256=sha(cp/'trainer_state.json'),checkpoint_complete_sha256=sha(cp/'checkpoint_complete.json'),worker_source_sha256=sha(source),reproduced_first_unmet_assertion=failure,live_public_metric_records=0,checkpoint_rows=len(rows),all_checkpoint_metrics_finite=all(math.isfinite(v) for row in rows for v in row.values() if isinstance(v,(int,float))),step1=rows[0],peak_memory_allocated_gib=max(r['peak_memory_allocated_gib'] for r in rows),max_grad_norm=max(r['grad_norm'] for r in rows),posthoc_anchor=guard.anchor_result,posthoc_guard_failures=checks,posthoc_only=True,original_startup_config_checks_passed=True,live_guard_validated=False,smoke_evaluations_complete=False,formal_allowed=False,scientific_acceptance=False)
  (a/'posthoc-training-audit.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record)
cross=dict(text_kv_vs_sep=relative(allrows['n-reader-text-kv'],allrows['n-reader-sep'],1e-4))
route={a:r['loss'] for a,r in allrows.items() if a.startswith('x-route-')};span=(max(route.values())-min(route.values()))/abs(min(route.values()));cross['five_route_losses']=dict(values=route,relative_span=span,tolerance=1e-4,passed=span<=1e-4)
summary=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),arms=records,cross_anchors=cross,smokes_accepted=0,formal_submissions=0,private_log_reads=0,posthoc_only=True,decision='Hold failed arms per owner stop instruction; no replay or formal launch. Live observation and prescribed evaluations remain unvalidated.')
(D/'smoke-terminal-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
for pr,ex in ids.items():
 local={**summary,'arms':[r for r in records if r['pr']==pr],'cross_anchors':cross if pr in [93,94] else {}}
 (O/f'pr-{pr}'/'experiments'/ex/'setup/evidence/smoke-metrics-a01/summary.json').write_text(json.dumps(local,indent=2)+'\n')
print(json.dumps(dict(total=len(records),all_complete_four_steps=True,posthoc_guard_failures={r['arm']:r['posthoc_guard_failures'] for r in records if r['posthoc_guard_failures']},cross_anchors=cross,peak_min=min(r['peak_memory_allocated_gib'] for r in records),peak_max=max(r['peak_memory_allocated_gib'] for r in records),formal_submissions=0)))
