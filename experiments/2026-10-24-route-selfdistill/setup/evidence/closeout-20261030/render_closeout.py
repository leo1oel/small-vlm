from pathlib import Path
import json,gzip,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D=Path('/tmp/small-vlm-relaunch-20261028');C=D/'closeout-20261030';steps=[1000,2500,5000,10000,22667]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150})
def ci(x):return f"{x['difference']:+.5f} [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}]"
for pr,e in [(80,'2026-10-23-stage1-hf-mix'),(82,'2026-10-24-route-selfdistill')]:
 exp=Path(f'/Users/bytedance/Desktop/code/pr-{pr}/experiments')/e;report=json.loads((C/f'final-analysis-{pr}.json').read_text());arms=list(report['arms']);figs=exp/'figures';figs.mkdir(exist_ok=True)
 (exp/'final-analysis-20261030.json.gz').write_bytes(gzip.compress(json.dumps(report,indent=2).encode(),mtime=0))
 fig,ax=plt.subplots(figsize=(8.5,4.4),layout='constrained')
 for a in arms:ax.plot(steps,[report['learning_curves'][a][str(s)]['coco1000']['caption_token']['nll_correct'] for s in steps],marker='o',label=a)
 if pr==82:ax.plot(steps,[report['two_pass'][str(s)]['summary']['caption_token']['nll_correct'] for s in steps],'--o',label='n-selfdistill two-pass')
 ax.set(xlabel='Optimizer step',ylabel='COCO-1000 caption NLL (nats/token)',title=f'SMA-{57 if pr==80 else 58}: prescribed checkpoints, seed 42');ax.grid(alpha=.2);ax.legend(ncol=2);fig.savefig(figs/'coco-learning-curves.png');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for a in arms:
  raw=json.loads((D/'final-scores-20261029'/str(pr)/(a+'-s42')/'centroid_probe.json').read_text());layers=raw['accuracy_by_layer']
  axs[0].plot(range(29),[layers[f'L{l:02d}'] for l in range(29)],label=a)
  if 'T00' in layers:axs[1].plot(range(29),[layers[f'T{l:02d}'] for l in range(29)],label=a+' tower')
 for ax,title in zip(axs,['LM representation','Tower representation']):ax.set(xlabel='Layer',ylabel='Nearest-centroid accuracy',title=title,ylim=(0,.85));ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.suptitle('ImageNet-100 retention at final checkpoint (5,000 validation images)');fig.savefig(figs/'centroid-layers.png');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for a,t in report['training'].items():
  b=t['curve_bins'];axs[0].plot([x['last_step'] for x in b],[x['loss'] for x in b],label=a)
 axs[0].set(xlabel='Optimizer step',ylabel='Training loss',title='Logged loss: 400 block means');axs[0].legend(fontsize=8);axs[0].grid(alpha=.2)
 if pr==82:
  t=report['training']['x-route']['curve_bins'];axs[1].plot([x['last_step'] for x in t],[np.mean([x[f'route_keep_l{l:02d}'] for l in range(1,29)]) for x in t],label='R mean keep (training)')
  axs[1].plot(steps,[report['learning_curves']['x-route'][str(s)]['image_depth_router']['mean_keep_fraction'] for s in steps],'o',label='R mean keep (COCO)');axs[1].set(xlabel='Optimizer step',ylabel='Mean image-row keep fraction',title='Routing loses all image rows');axs[1].legend(fontsize=8)
 else:
  for a in arms:axs[1].plot(steps,[report['learning_curves'][a][str(s)]['recap256']['gap_shuffled']['value'] for s in steps],'o-',label=a)
  axs[1].set(xlabel='Optimizer step',ylabel='Shuffled minus correct NLL',title='ReCap-256 image dependence');axs[1].legend(fontsize=8)
 axs[1].grid(alpha=.2);fig.savefig(figs/'training-and-image-use.png');plt.close(fig)
 conclusion=("The category-balanced mixed Stage-1 does not improve the tower at the final checkpoint: X-mix minus X is -0.00011 nats/token (95% paired CI [-0.01110, +0.01089]). It worsens the native arm by +0.03572 [+0.02164, +0.04988]. At this budget the approved rule selects retaining ImageNet; image diversity is not supported as the limiting lever in these matched runs." if pr==80 else "Routing fails the approved quality/cost gate: R minus X is +0.65588 nats/token [0.61886, 0.69322], and all 28 held-out keep fractions are zero from step 2,500 onward. Self-distillation gives a counting single-pass gain of 0.03972 nats [0.02467, 0.05473], closing 13.4% [8.5%, 18.3%] of the N-X gap, below half. Its two-pass path is 4.65668 nats, worse than X by +0.09108 [0.07704, 0.10555]; the prespecified decision therefore selects the shared-weight teacher-quality branch. No follow-on run is launched.")
 lines=[f'# SMA-{57 if pr==80 else 58}: final analysis (2026-10-30)','',conclusion,'','All original training and evaluation requirements are complete. Azure checkpoint delivery and W&B synchronization are being verified separately; scientific acceptance remains with the captain.','', '## Final checkpoint results','', 'Seed 42, step 22,667; NLL excludes EOS. Higher ReCap shuffled gap means more dependence on the correct image.','', '| Arm | COCO NLL | ReCap shuffled gap | POPE LLR AUROC | SugarCrepe accuracy | IN100 zero-shot top-1 | Centroid LM last / best | CKA L28 | FOSCTTM L28 raw / aligned |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
 for a,s in report['arms'].items():
  g=s['geometry'];d=s['centroid_probe'];lines.append(f"| {a} | {s['coco1000']['caption_token']['nll_correct']:.5f} | {s['recap256']['gap_shuffled']['value']:.5f} | {s['pope']['all']['auroc_llr']['value']:.4f} | {s['sugarcrepe']['all']['accuracy']['value']:.4f} | {s['imagenet100_zeroshot']['top1']['value']:.4f} | {d['accuracy_last_layer']:.4f} / {d['accuracy_best_layer']:.4f} | {g['cka_matched_by_layer'][-1]:.4f} | {g['foscttm_unpaired']['L28']:.4f} / {g['foscttm_paired_procrustes']['L28']:.4f} |")
 lines+=['','## Paired primary contrasts','','10,000 paired image-bootstrap draws, seed 20261014, percentile 95% CI, identical 1,000 keys/token counts; differences are B minus A, nats/token.','']
 for name,d in report['differences'].items():lines.append(f'- {name}: **{ci(d)}**.')
 if pr==80:
  d=report['teacher_fidelity_gap_closed_fraction'];v=report['interface_gap_change'];lines+=['',f"Historical teacher-fidelity gap closed: {100*d['value']:.1f}% [{100*d['ci95'][0]:.1f}%, {100*d['ci95'][1]:.1f}%], using the fixed 0.0999-nat E1.1 denominator. Its uncertainty is not included. E1.1's largest within-arm training-seed spread was 0.0059 nats.",f"The interface contrast (X-mix minus N-mix) minus (X minus N) changes by {v['value']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]; the tower's advantage widens because the native mixture arm worsens.", '', 'The mixture effects on CAPEval C and P have intervals spanning zero; they do not establish a caption-quality improvement. X-mix POPE AUROC is 0.5199 versus X 0.6894; this secondary deterioration is retained in the report, without attributing a mechanism.']
 else:
  lines+=['','## Self-distillation and routing','','| Step | S single NLL | S two-pass NLL | Two-pass minus single, 95% CI | Two-pass minus X, 95% CI | R mean keep | Analytical R image passes |','| ---: | ---: | ---: | --- | --- | ---: | ---: |']
  for st in steps:
   t=report['two_pass'][str(st)];r=report['learning_curves']['x-route'][str(st)]['image_depth_router'];lines.append(f"| {st} | {report['learning_curves']['n-selfdistill'][str(st)]['coco1000']['caption_token']['nll_correct']:.5f} | {t['summary']['caption_token']['nll_correct']:.5f} | {ci(t['minus_single'])} | {ci(t['minus_x_dist'])} | {r['mean_keep_fraction']:.4f} | {r['image_prefill_passes']:.4f} |")
  lines+=['','The S gain exceeds the 0.012-nat threshold and its paired interval excludes zero, but closes less than half of the gap. The final two-pass deficit also remains above 0.03 throughout its paired interval. This supports the spec’s shared-weight teacher-quality diagnosis; changing norms/connectors is a proposed captain decision, not an approved new run.', '', 'At step 1,000 R keeps 79.39% on average; layers 21, 23–27 are already mostly removed. All 28 layers are zero at 2,500 and later. The final ReCap shuffled gap is zero, POPE AUROC is 0.5 and zero-shot top-1 is chance (0.01), consistent with lost image use. Measured keep fractions imply image-KV fractions of 0.7939 then 0, and analytical prefill of 1.7939 then 1 image passes. N and S single-pass are 1, X is 2; these are not measured kernel speedups.']
 lines+=['','## CAPEval: three complete judge passes','','All arms: 300 images, 14,965 checklist items per pass, zero failed images. C, P and yes-rate are percentages; intervals resample images and then judge passes.','', '| Arm | C (95% CI) | P (95% CI) | Yes-rate (95% CI) |','| --- | --- | --- | --- |']
 for a,s in report['arms'].items():
  cells=[]
  for k in ['C','P','yes_rate']:
   d=s['capeval'][k];cells.append(f"{d['mean_over_passes']:.2f} [{d['ci95_two_level'][0]:.2f}, {d['ci95_two_level'][1]:.2f}]")
  lines.append('| '+a+' | '+' | '.join(cells)+' |')
 lines+=['','Paired changes in percentage points:','','| B minus A | C, 95% CI | P, 95% CI | Yes-rate, 95% CI |','| --- | --- | --- | --- |']
 for name,d in report['capeval_differences'].items():lines.append('| '+name+' | '+' | '.join(ci(d[k]) for k in ['C','P','yes_rate'])+' |')
 lines+=['','## Learning curves and retention','','![COCO learning curves](figures/coco-learning-curves.png)','','Earlier prescribed checkpoints score better than the fixed final horizon on COCO. They are diagnostic curves; the primary comparison remains the predeclared final checkpoint, with no post-hoc checkpoint selection.','','![Centroid profiles](figures/centroid-layers.png)','','Centroid: 5,000 train and 5,000 validation images from 100 classes, chance 0.01. The LM and tower representations are shown separately. This probe is in-distribution for the ImageNet prior, which saw four times more ImageNet; retention changes do not override the primary COCO decision.','', '| Arm | LM last | LM best (layer) | Tower projected | Tower T28 | Tower best (layer) |','| --- | ---: | --- | ---: | ---: | --- |']
 for a in arms:
  d=json.loads((D/'final-scores-20261029'/str(pr)/(a+'-s42')/'centroid_probe.json').read_text())['summary'];lines.append(f"| {a} | {d['accuracy_last_layer']:.4f} | {d['accuracy_best_layer']:.4f} ({d['best_layer']}) | {d.get('accuracy_tower')} | {d.get('accuracy_tower_last_layer','—')} | {d.get('accuracy_tower_best_layer','—')} ({d.get('best_tower_layer','—')}) |")
 lines+=['','## Training cost','','| Arm | Train hours | Train GPU-h | Mean / median step seconds | Peak allocated GiB |','| --- | ---: | ---: | ---: | ---: |']
 for a,t in report['training'].items():lines.append(f"| {a} | {t['runtime_seconds']/3600:.3f} | {t['training_gpu_hours']:.3f} | {t['mean_step_time_s']:.4f} / {t['median_step_time_s']:.4f} | {t['peak_memory_allocated_gib']:.3f} |")
 lines+=['','GPU-h above are `4 × train_runtime / 3600`, excluding preparation, evaluations, retries and delivery. Step times and memory are the rank-0 trainer logs, not independent whole-node measurements. Training losses differ in objective across arms and should not be compared as a common quality metric.']
 if pr==80:
  st=report['stage1_training'];lines+=['',f"Stage-1 completed 12,520 steps; the training-command wall time was {st['training_command_wall_seconds']/3600:.3f} h ({st['training_command_gpu_hours']:.3f} GPU-h, includes training-command startup/checkpoint writes). Its trainer did not log step time or peak memory, so neither is inferred. The exact mixture delivered 3,205,120 images each from ImageNet/CC12M/Places365 and 1,602,560 each from Docmatix/WebSight (12,820,480 total). Stream state records one skipped Docmatix decode failure across all ranks; accepted image counts and fractions still match exactly. This is separate from the exclusion-hash build, whose decode-failure gate passed at zero."]
 lines+=['','![Training and image use](figures/training-and-image-use.png)','','## Evidence and limits','']+[f'- {x}' for x in report['caveats']]+['','[Complete machine-readable analysis](final-analysis-20261030.json.gz) · [Raw per-arm/milestone outputs](results/) · [Public terminal audit and transfer SHA records](setup/evidence/closeout-20261030/) · [Checkpoint-return package](setup/checkpoint-return-r01-20261030/README.md).','', 'Azure delivery status: **submitted, not yet verified complete**. Per-run `results/<arm>-s42/checkpoints.json` will be committed after the return gates pass. Original checkpoints remain on Merlin until captain confirmation.']
 (exp/'final-report-20261030.md').write_text('\n'.join(lines)+'\n')
 shutil.copyfile(Path(__file__),exp/'setup/evidence/closeout-20261030/render_closeout.py')
 print(pr,'report bytes',sum(p.stat().st_size for p in exp.rglob('*') if p.is_file()))
