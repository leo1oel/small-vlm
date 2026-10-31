from pathlib import Path
import json,sys,hashlib,datetime,copy
import numpy as np
sys.path.insert(0,'/Users/bytedance/Desktop/code/pr-80/devtools');import eval_stats as es
D=Path('/tmp/small-vlm-relaunch-20261028');C=D/'closeout-20261030';R=C/'remote/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs'
steps=[1000,2500,5000,10000,22667]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pair(a,b):
 a=es.coco1000_rows(a);b=es.coco1000_rows(b);assert len(a['keys'])==1000 and np.array_equal(a['keys'],b['keys']);assert np.array_equal(a['caption_tokens'],b['caption_tokens'])
 return es.paired_ratio_difference(a['caption_nll'][:,0],a['caption_tokens'],b['caption_nll'][:,0],b['caption_tokens'])
for pr,e,tag in [(80,'2026-10-23-stage1-hf-mix','a11'),(82,'2026-10-24-route-selfdistill','a09')]:
 root=Path(f'/Users/bytedance/Desktop/code/pr-{pr}/experiments')/e
 report=json.loads((root/'preliminary-final-20261029.json').read_text());report.update(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='final-analysis-delivery-pending',scientific_acceptance=False,learning_curves={},training={},additional_paired_differences={})
 for arm,s in report['arms'].items():
  s['status']='complete';report['learning_curves'][arm]={}
  for step in steps:
   if step==22667:summary=s
   else:
    path=R/e/f'eval-recovery-{tag}'/f'{arm}-s42-{step}';summary=es.summarize(path)
    raw=json.loads((path/'coco1000.json').read_text());summary['image_depth_router']=raw.get('image_depth_router');summary['source_sha256']={p.name:sha(p) for p in path.iterdir() if p.is_file()}
   report['learning_curves'][arm][str(step)]=summary
   if step==22667:continue
  t=R/e/arm/'0.6b/s42/cosine/trainer_state.json';tr=json.loads(t.read_text());hist=tr['log_history'];assert tr['global_step']==22667
  samples=[x for x in hist if 'step_time_s' in x];assert samples and all(np.isfinite(x['step_time_s']) for x in samples)
  train=dict(global_step=tr['global_step'],source_sha256=sha(t),source=str(t.relative_to(C/'remote')),n_logged_steps=len(samples),runtime_seconds=hist[-1]['train_runtime'],training_gpu_hours=hist[-1]['train_runtime']*4/3600,mean_step_time_s=float(np.mean([x['step_time_s'] for x in samples])),median_step_time_s=float(np.median([x['step_time_s'] for x in samples])),peak_memory_allocated_gib=max(x['peak_memory_allocated_gib'] for x in samples),final_loss=next(x['loss'] for x in reversed(hist) if 'loss' in x),logged_metrics_last={k:v for k,v in samples[-1].items() if k.startswith(('route_','caption_'))})
  # Exact block means, <= 400 bins, rather than deceptively plotting only the final step.
  numeric=['loss','step_time_s','peak_memory_allocated_gib','caption_single_ce','caption_two_pass_ce','caption_self_distill_kl']+['route_keep_l%02d'%l for l in range(1,29)]
  train['curve_bins']=[]
  for b in np.array_split(np.arange(len(samples)),min(400,len(samples))):
   rows=[samples[int(i)] for i in b];values={'first_step':rows[0]['step'],'last_step':rows[-1]['step'],'logged_steps':len(rows)}
   for key in numeric:
    v=[x[key] for x in rows if key in x]
    if v:values[key]=float(np.mean(v))
   train['curve_bins'].append(values)
  report['training'][arm]=train
 if pr==80:
  t=R/e/'s1-arm-e-mix/0.6b/s42/cosine/checkpoint-12520/trainer_state.json';tr=json.loads(t.read_text())
  proof=root/'setup/evidence/formal-completions-20261026/s1-arm-e-mix';v=json.loads((proof/'stage1-verification.json').read_text());ph=[json.loads(x) for x in (proof/'phases.jsonl').read_text().splitlines()];ph=[x for x in ph if x['phase']=='train-s1-arm-e-mix'];seconds=(datetime.datetime.fromisoformat(ph[-1]['at'])-datetime.datetime.fromisoformat(ph[0]['at'])).total_seconds()
  report['stage1_training']={'global_step':tr['global_step'],'source_sha256':sha(t),'training_command_wall_seconds':seconds,'training_command_gpu_hours':seconds*4/3600,'step_time_and_peak_memory':'not logged in this Stage1 trainer_state; not inferred','dataset_mixture':v['dataset_mixture'],'stream_states':v['stream_states'],'final_distillation':tr['log_history'][-1]}
  # Difference of interface gaps, paired on the same 1000 images.
  ar={a:es.coco1000_rows(D/'final-scores-20261029'/str(pr)/(a+'-s42')/'coco1000.json') for a in report['arms']}
  vals=list(ar.values());assert all(np.array_equal(x['keys'],vals[0]['keys']) and np.array_equal(x['caption_tokens'],vals[0]['caption_tokens']) for x in vals)
  sums=ar['x-dist-mix']['caption_nll'][:,0]-ar['n-dist-mix']['caption_nll'][:,0]-ar['x-dist']['caption_nll'][:,0]+ar['n-dist']['caption_nll'][:,0]
  report['interface_gap_change']=es.ratio_bootstrap(sums,vals[0]['caption_tokens'])
  report['decision']='Neither mixed-prior arm improves the primary metric: retain ImageNet at this matched budget; any objective/compute follow-up requires captain approval.'
 else:
  report['two_pass']={}
  for step in steps:
   p=R/e/f'eval-recovery-{tag}'/f'n-selfdistill-s42-twopass/coco1000-{step}.json'
   single=(D/'final-scores-20261029'/str(pr)/'n-selfdistill-s42/coco1000.json') if step==22667 else R/e/f'eval-recovery-{tag}'/f'n-selfdistill-s42-{step}/coco1000.json'
   ref=(D/'final-scores-20261029'/str(pr)/'x-dist-s42/coco1000.json') if step==22667 else R/e/f'eval-recovery-{tag}'/f'x-dist-s42-{step}/coco1000.json'
   raw=json.loads(p.read_text());assert raw['self_distill_path']=='two_pass' and raw['sdpa_backend']=='math' and raw['checkpoint'].endswith('checkpoint-'+str(step))
   report['two_pass'][str(step)]={'summary':es.coco1000_summary(p),'minus_single':pair(single,p),'minus_x_dist':pair(ref,p),'source_sha256':sha(p)}
  report['decision']='R is more than 0.03 nats worse than X and drops every image row. S closes a counting amount but less than half of the N-X gap; its two-pass teacher is more than 0.03 worse than X, selecting the shared-weight teacher-quality branch. No follow-up is launched.'
 report['caveats']=['One training seed (42); image/bootstrap intervals do not include training-seed variation.','Caption-token NLL excludes EOS; all pairings require exactly the same 1000 image keys and token counts.','Caption-training membership audit remains UNPROVEN in the approved evaluator; no claim of web/ReCap decontamination. Stage1 exclusion hashes were separately verified.','R prefill image-pass and KV estimates are analytical from measured keep fractions; no inference-kernel speedup is measured.','Centroid validation is in-distribution for the ImageNet prior, which saw four times more ImageNet; a drop indicates retention rather than the primary outcome.','Technical completion and Azure delivery do not constitute captain scientific acceptance.']
 (C/f'final-analysis-{pr}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 print(pr,'training_gpu_hours',sum(x['training_gpu_hours'] for x in report['training'].values()),'two_pass_final',report.get('two_pass',{}).get('22667'))
