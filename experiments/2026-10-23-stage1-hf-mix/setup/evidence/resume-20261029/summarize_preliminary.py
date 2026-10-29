from pathlib import Path
import json,sys,hashlib,datetime
import numpy as np
sys.path.insert(0,'/Users/bytedance/Desktop/code/pr-80/devtools');import eval_stats as es
root=Path('/tmp/small-vlm-relaunch-20261028');scores=root/'final-scores-20261029';transfer=json.loads((root/'final-scores-transfer-20261029.json').read_text())
for pr,arms,pairs in [(80,['n-dist','x-dist','n-dist-mix','x-dist-mix'],[('x-dist','x-dist-mix'),('n-dist','n-dist-mix'),('n-dist','x-dist'),('n-dist-mix','x-dist-mix')]),(82,['n-dist','x-dist','x-route','n-selfdistill'],[('n-dist','x-dist'),('x-dist','x-route'),('n-dist','n-selfdistill')])]:
 report={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'preliminary','scientific_acceptance':False,'step':22667,'training_seed':42,'bootstrap':{'draws':es.DRAWS,'seed':es.SEED,'unit':'paired images','interval':'percentile 95%','training_seed_uncertainty_included':False},'arms':{},'differences':{}}
 arrays={}
 for arm in arms:
  p=scores/str(pr)/(arm+'-s42');s=es.summarize(p);s['status']='preliminary';s['scientific_acceptance']=False;s['step']=22667;s['source_files']=[f for f in transfer['files'] if f['pr']==pr and f['rel'].startswith(arm+'-s42/')];s['statistics_source_sha256']=hashlib.sha256(Path(es.__file__).read_bytes()).hexdigest()
  (p/'tier_a.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n');arrays[arm]=es.coco1000_rows(p/'coco1000.json');report['arms'][arm]=s
  coco=json.loads((p/'coco1000.json').read_text())
  if 'image_depth_router' in coco:report['arms'][arm]['image_depth_router']=coco['image_depth_router']
 for a,b in pairs:
  ra,rb=arrays[a],arrays[b];assert np.array_equal(ra['keys'],rb['keys']) and len(ra['keys'])==1000
  d=es.paired_ratio_difference(ra['caption_nll'][:,0],ra['caption_tokens'],rb['caption_nll'][:,0],rb['caption_tokens']);report['differences'][b+' minus '+a]=d
 if pr==80:
  d=report['differences']['x-dist-mix minus x-dist'];report['teacher_fidelity_gap_closed_fraction']={'value':-d['difference']/0.0999,'ci95':[-d['ci95'][1]/0.0999,-d['ci95'][0]/0.0999],'historical_denominator':0.0999,'note':'Fixed historical E1.1 denominator; its uncertainty is not included.'}
  report['historical_within_arm_seed_spread_nats']=0.0059
 else:
  rn,rx,rs=[arrays[a] for a in ['n-dist','x-dist','n-selfdistill']];idx=es._indices(1000,es.DRAWS,es.SEED)
  def samples(r):return r['caption_nll'][:,0][idx].sum(1)/r['caption_tokens'][idx].sum(1)
  n,x,s=[samples(r) for r in [rn,rx,rs]];v=[r['caption_nll'][:,0].sum()/r['caption_tokens'].sum() for r in [rn,rx,rs]];report['native_tower_gap_closed_fraction']={'value':float((v[0]-v[2])/(v[0]-v[1])),'ci95':np.quantile((n-s)/(n-x),[.025,.975]).tolist(),'bootstrap_denominator_ci95':np.quantile(n-x,[.025,.975]).tolist()}
 (root/f'pr{pr}-preliminary-final-20261029.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 lines=['# Preliminary final-checkpoint numerical scores','', 'All values below are at step 22,667, training seed 42. This is a preliminary numerical report, not scientific closeout. Original frozen model source and checkpoint identities are unchanged.','', '| Arm | COCO caption NLL | ReCap shuffled gap | POPE AUROC | SugarCrepe accuracy | Centroid last / best | IN100 zero-shot top-1 | CKA L28 | FOSCTTM L28 raw / aligned |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
 for arm,s in report['arms'].items():
  c=s['coco1000']['caption_token'];g=s['geometry'];d=s['centroid_probe'];lines.append(f"| {arm} | {c['nll_correct']:.5f} | {s['recap256']['gap_shuffled']['value']:.5f} | {s['pope']['all']['auroc_llr']['value']:.4f} | {s['sugarcrepe']['all']['accuracy']['value']:.4f} | {d['accuracy_last_layer']:.4f} / {d['accuracy_best_layer']:.4f} | {s['imagenet100_zeroshot']['top1']['value']:.4f} | {g['cka_matched_by_layer'][-1]:.4f} | {g['foscttm_unpaired']['L28']:.4f} / {g['foscttm_paired_procrustes']['L28']:.4f} |")
 lines+=['','ReCap image use is shuffled-image minus correct-image NLL (nats/token); larger is more image dependence. POPE uses pooled LLR AUROC; SugarCrepe is pooled accuracy. Centroid uses 5,000 validation images; zero-shot ImageNet-100 uses 1,000. Geometry shows matched-layer CKA at L28 and raw / paired-Procrustes FOSCTTM at L28; the full layer summaries and all ReCap ablations are in the per-arm JSON.','', '## Paired COCO differences','', 'B minus A, caption tokens excluding EOS; 10,000 paired image-bootstrap draws, seed 20261014, 95% percentile intervals. These intervals capture image sampling, not training-seed variation.','']
 for name,d in report['differences'].items():lines.append(f"- {name}: **{d['difference']:+.5f}** [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] nats/token.")
 if pr==80:
  f=report['teacher_fidelity_gap_closed_fraction'];lines+=['',f"Fraction of the historical 0.0999-nat teacher-fidelity gap closed: {f['value']:.3f} [{f['ci95'][0]:.3f}, {f['ci95'][1]:.3f}]. The historical denominator is fixed; E1.1's largest within-arm seed spread was 0.0059 nats/token. No cross-cluster model comparison is substituted for the matched Merlin arms."]
 else:
  f=report['native_tower_gap_closed_fraction'];r=report['arms']['x-route'].get('image_depth_router',{});lines+=['',f"Native/tower NLL gap closed by single-pass self-distillation: {f['value']:.3f} [{f['ci95'][0]:.3f}, {f['ci95'][1]:.3f}].",'', 'Routed keep fractions (held-out COCO): '+json.dumps(r.get('keep_fraction_per_layer',[]))+'. The final two-pass comparison is still pending.']
 (root/f'pr{pr}-preliminary-final-20261029.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
