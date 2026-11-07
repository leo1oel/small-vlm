"""All six readers: the prescribed final/milestone comparisons, only after full coverage."""
import gzip,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
N=Path(__file__).parent;OLD=Path('/tmp/small-vlm-sma59-61-closeout-20261106/a01');repo=N/'approved';sys.path.insert(0,str(repo/'devtools'));import eval_stats as s
root=N/'assembled/93';base=repo/'experiments/2026-10-24-route-selfdistill/results';arms=['n-reader','n-reader-avr','n-reader-sep','n-reader-text-kv','n-reader-kv-copy','n-reader-gains'];steps=[1000,2500,5000,10000,22667]
def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def pair(a,b):
 a=s.coco1000_rows(a);b=s.coco1000_rows(b)
 assert len(a['keys'])==len(b['keys'])==1000 and np.array_equal(a['keys'],b['keys']) and np.array_equal(a['caption_tokens'],b['caption_tokens'])
 return s.paired_ratio_difference(a['caption_nll'][:,0],a['caption_tokens'],b['caption_nll'][:,0],b['caption_tokens'])
def counts(p):return abs(p['difference'])>.012 and p['excludes_zero']
def find(directory,name):
 p=directory/name
 return p if p.exists() else p.with_name(p.name+'.gz')
def diagnostics(directory):
 g=read(find(directory,'geometry.json'));c=read(find(directory,'centroid_probe.json'))
 return dict(cka_l28=g['per_layer']['L28']['cka_matched'],foscttm_l28_unpaired=g['summary']['foscttm_unpaired']['L28'],foscttm_l28_paired_procrustes=g['summary']['foscttm_paired_procrustes']['L28'],geometry_pairs=g['summary']['n_pairs'],centroid=c['summary'],centroid_accuracy_by_layer=c['accuracy_by_layer'])
def verify_paired_coverage(reference,arm):
 a=s.recap_rows(find(reference,'recap256.jsonl'));b=s.recap_rows(find(arm,'recap256.jsonl'))
 assert len(a['keys'])==len(b['keys'])==256 and np.array_equal(a['keys'],b['keys']) and np.array_equal(a['tokens'],b['tokens'])
 ja=s.load_judge_passes(reference/'judge');jb=s.load_judge_passes(arm/'judge')
 assert ja['counts'].shape==jb['counts'].shape==(3,300,3) and np.array_equal(ja['images'],jb['images'])
 assert np.array_equal(ja['counts'][:,:,2],jb['counts'][:,:,2]) and np.all(jb['counts'][:,:,2].sum(1)==14965)
 for directory in [reference,arm]:
  for i in [1,2,3]:
   meta=read(find(directory/'judge'/f'pass-{i}','judge_metadata.json'))
   assert meta['response_models']==['gpt-5.4-2026-03-05'] and meta['official_capeval_commit']=='4097b9c8f246609b426f14791caf9f74e7e44657' and meta['official_prompt_parser_and_aggregation_reused']
   assert meta['judge_provider']=='azure' and meta['judge_deployment']=='gpt-5.4' and meta['max_completion_tokens']==8192 and meta['workers']==8
 return dict(recap_images=256,recap_token_counts_identical=True,capeval_images=300,capeval_passes=[3,3],capeval_checklist_totals_identical=True,capeval_items_per_pass=14965,judge_response_model='gpt-5.4-2026-03-05',judge_protocol='CAPEval official prompt/parser/aggregation, with Azure GPT replacing the official Qwen judge.')
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()=='e43555874fc57e25b12b074a8ce7b6cbd74dfad7'
assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()
components=read(root/'accepted-components.json');manifest_files={f['path']:f for c in components.values() for f in c['files']}
required=[]
for arm in arms:
 for step in steps:
  run=arm+'-s42'+('' if step==22667 else '-'+str(step));required += [run+'/'+f for f in ['coco1000.json','recap256.jsonl','recap256.header.json','geometry.json','centroid_probe.json']]
 run=arm+'-s42';required += [run+'/'+f for f in ['capeval-captions.json','capeval-captions.metadata.json','capeval-caption-stats.json','checkpoints.json']]
 required += [run+'/likelihood/'+name+suffix for name in ['pope','sugarcrepe','imagenet100_zeroshot'] for suffix in ['.json','.jsonl']]
 required += [run+f'/judge/pass-{i}/'+name for i in [1,2,3] for name in ['verdicts.jsonl','judge_metadata.json','judge_errors.json','metrics.json','results_summary.json']]
missing=[p for p in required if p not in manifest_files];assert not missing,('missing accepted components',missing)
for path in required:
 b=(root/path).read_bytes();f=manifest_files[path];assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256']
# The new capture must pass for every requested checkpoint, with no relaxed closure.
geometry={}
for arm in arms:
 geometry[arm]={}
 for step in steps:
  run=arm+'-s42'+('' if step==22667 else '-'+str(step));g=read(root/run/'geometry.json');expected=1000 if step==22667 else 256
  assert g['summary']['n_pairs']==expected and g['limit']==(0 if step==22667 else 256)
  attention=[x['attention'] for x in g['per_layer'].values() if 'attention' in x];assert len(attention)==28
  closures=[x['reader_closure_max'] for x in attention];assert all(np.isfinite(x) and x<=.025 for x in closures)
  if arm in ['n-reader-sep','n-reader-text-kv']:
   assert all(x['attention_image_mass']==0 and 'attention_modality_margin' not in x for x in attention)
  geometry[arm][str(step)]={'cka_l28':g['per_layer']['L28']['cka_matched'],'foscttm_l28_unpaired':g['summary']['foscttm_unpaired']['L28'],'foscttm_l28_paired_procrustes':g['summary']['foscttm_paired_procrustes']['L28'],'reader_closure_max':max(closures),'pairs':expected}
training=read(OLD/'training-readouts.json')['93'];training.update(read(N/'training-readouts.json'))
report=dict(pr=93,bootstrap_draws=10000,bootstrap_seed=20261014,paired_images=1000,training_seeds_per_arm=1,interval_excludes_training_seed_variation=True,geometry_evaluation_commit='e43555874fc57e25b12b074a8ce7b6cbd74dfad7',nongeometry_evaluation_commit='bd1aefa3609435708d065dc467f148833095b523',arms={},geometry=geometry)
report['analysis_provenance']=dict(analysis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),approved_eval_stats_sha256=hashlib.sha256((repo/'devtools/eval_stats.py').read_bytes()).hexdigest(),accepted_components_sha256=hashlib.sha256((root/'accepted-components.json').read_bytes()).hexdigest(),multiple_comparisons='Prespecified contrasts; intervals are not multiplicity-adjusted.',counting_threshold_nats=.012,historical_within_arm_seed_spread_nats=.0059)
report['baseline_diagnostics']={ref:diagnostics(base/(ref+'-s42')) for ref in ['n-dist','x-dist','n-selfdistill']}
report['likelihood_comparison_limit']='Retained SMA-58 likelihood records contain summaries, not per-item rows. Report descriptive baseline comparisons only; do not invent paired likelihood intervals or rerun accepted baselines.'
# G is derived from the exact retained baseline scores. Thresholds remain the spec values.
gap=pair(base/'x-dist-s42/coco1000.json.gz',base/'n-dist-s42/coco1000.json.gz');report['baseline_gap_nats']=gap;G=gap['difference']
for arm in arms:
 run=arm+'-s42';dest=root/run;p=dest/'coco1000.json';own=s.coco1000_summary(p);summary=s.summarize(dest);assert all(x in summary['measurements'] for x in ['coco1000','recap256','capeval','pope','sugarcrepe','imagenet100_zeroshot','geometry','centroid_probe']);write(dest/'tier_a.json',summary)
 comparisons={}
 for ref in ['n-dist','x-dist','n-selfdistill']:
  source=base/(ref+'-s42');coverage=verify_paired_coverage(source,dest);primary=pair(source/'coco1000.json.gz',p);full=s.compare(source,dest);assert all(k in full for k in ['coco1000','recap256','capeval']);comparisons[ref]={'primary':primary,'counts':counts(primary),'coverage':coverage};full['coverage']=coverage;write(root/'comparisons'/(run+'-vs-'+ref+'.json'),full)
 nd=comparisons['n-dist']['primary'];full=read(root/'comparisons'/(run+'-vs-n-dist.json'));shuffle=full['coco1000']['caption_token']['gap_shuffled'];better=counts(nd) and nd['difference']<0
 if counts(nd) and nd['difference']>0:decision='Reader hurts; fixed rule says drop it.'
 elif nd['difference']<=-G/2:decision='Primary native lever by the half-gap threshold.'
 elif better and shuffle['ci95'][0]>0:decision='Secondary lever; shuffled image-use gap rises.'
 elif better:decision='Caption-prior gain without a significant image-use-gap rise; not a candidate.'
 else:decision='No counting gain on the CE-only recipe.'
 r=dict(training=training[arm],single=own['caption_token'],comparisons=comparisons,gap_fraction_closed=-nd['difference']/G,all_required_arm_components_present=True,missing_components=[],fixed_rule_readout=decision,candidate=nd['difference']<=-G/2 or (better and shuffle['ci95'][0]>0),milestones=[],diagnostics=diagnostics(dest))
 r['diagnostics']['deltas_vs_baselines']={ref:{k:r['diagnostics'][k]-dg[k] for k in ['cka_l28','foscttm_l28_unpaired','foscttm_l28_paired_procrustes']} for ref,dg in report['baseline_diagnostics'].items()}
 for step in steps[:-1]:
  folder=root/(run+'-'+str(step));q=folder/'coco1000.json';t=s.summarize(folder);write(folder/'tier_a.json',t)
  r['milestones'].append(dict(step=step,summary=s.coco1000_summary(q),vs_n_dist=pair(base/('n-dist-s42-'+str(step))/'coco1000.json.gz',q),vs_x_dist=pair(base/('x-dist-s42-'+str(step))/'coco1000.json.gz',q),vs_shared_single=pair(base/('n-selfdistill-s42-'+str(step))/'coco1000.json.gz',q),geometry=geometry[arm][str(step)]))
 report['arms'][arm]=r;print(json.dumps(dict(arm=arm,nll=r['single']['nll_correct'],vs_native=nd,decision=decision)),flush=True)
report['mechanism_contrasts']={}
for a,b in [('n-reader','n-reader-avr'),('n-reader','n-reader-gains'),('n-reader','n-reader-sep'),('n-reader-sep','n-reader-text-kv'),('n-reader','n-reader-kv-copy')]:
 p=pair(root/(a+'-s42')/'coco1000.json',root/(b+'-s42')/'coco1000.json');report['mechanism_contrasts'][b+'-minus-'+a]=dict(primary=p,counts=counts(p),interpretation_allowed=report['arms'][a]['candidate'] or report['arms'][b]['candidate'])
report['family_comparison_complete']=True;candidates=[a for a,r in report['arms'].items() if r['candidate']]
if not candidates:report['family_readout']='No arm is a candidate. The fixed rule calls for closing the reader line; owner decides related issue closeout.'
else:
 best=min(candidates,key=lambda a:report['arms'][a]['single']['nll_correct']);contrasts={a:pair(root/(best+'-s42')/'coco1000.json',root/(a+'-s42')/'coco1000.json') for a in candidates};eligible=[a for a in candidates if not counts(contrasts[a])];rank=['n-reader-gains','n-reader','n-reader-sep','n-reader-text-kv','n-reader-avr','n-reader-kv-copy'];selected=min(eligible,key=rank.index)
 report.update(lowest_nll_candidate=best,carried_reader_by_fixed_rule=selected,candidate_contrasts_against_lowest=contrasts,family_readout='Candidate '+selected+' follows the prespecified NLL/added-parameter rule; stacking/scaling needs a separate owner decision.')
# Accepted SEP/TKV primary values must remain numerically identical.
old=read(OLD/'assembled/93/analysis.json')
for arm in ['n-reader-sep','n-reader-text-kv']:
 for k,v in old['arms'][arm]['single'].items():
  if isinstance(v,(int,float)):assert abs(report['arms'][arm]['single'][k]-v)<1e-12
report['result_state']='All prescribed technical components verified; scientific acceptance and follow-on decisions remain with the captain.'
write(root/'analysis.json',report);print(json.dumps(dict(pr=93,complete=True,family_readout=report['family_readout'])))
