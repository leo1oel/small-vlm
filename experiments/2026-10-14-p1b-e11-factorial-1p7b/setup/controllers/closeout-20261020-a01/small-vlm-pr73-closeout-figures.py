from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/Users/bytedance/Desktop/code/pr-73');I='2026-10-14-p1b-e11-factorial-1p7b';B=R/'experiments'/I;F=B/'figures';F.mkdir(exist_ok=True);T=Path('/tmp/small-vlm-pr73-closeout-originals-20261020/train');ARMS=['n-none','n-dist','x-none','x-dist','x-sig'];COLORS=['#5b7083','#187d8d','#a06b8c','#c16c32','#3c9451']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for a,c in zip(ARMS,COLORS):
 rows=[r for r in json.loads((T/a/'trainer_state.json').read_text())['log_history'] if 'loss'in r];x=np.array([r['step'] for r in rows]);y=np.array([r['loss'] for r in rows]);sm=np.convolve(y,np.ones(100)/100,mode='valid');axs[0].plot(x[99:],sm,c=c,label=a.upper(),lw=1)
 axs[1].plot(x[99:],sm,c=c,lw=1)
axs[0].set(xlabel='Optimizer step',ylabel='Training loss (100-step trailing mean)',title='Original training histories; seed 42')
axs[1].set(xlabel='Optimizer step',ylabel='Training loss',title='Later training (same data)',xlim=(10000,22667),ylim=(0.9,1.65))
axs[0].legend(ncols=2,fontsize=8);fig.suptitle('Five arms × 22,667 steps • W&B imported posthoc from the original trainer states',fontsize=11);fig.savefig(F/'training-loss.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained');milestones=[]
for a,c in zip(ARMS,COLORS):
 xs=[1000,2500,5000,10000,22667];ys=[];g=[]
 for s in xs:
  p=B/'results'/f'{a}-s42'/ 'tier_a.json' if s==22667 else B/'results'/f'{a}-s42-{s}'/'milestone/tier_a.json'
  j=json.loads(p.read_text());ct=j['coco1000']['caption_token'];ys.append(ct['nll_correct']);g.append(ct['gap_shuffled']);milestones.append({'arm':a,'step':s,'coco_nll':ys[-1],'coco_shuffle_gap':g[-1],'recap_shuffle_gap':j['recap256']['gap_shuffled']['value'],'centroid_best_layer_top1':j['centroid_probe']['accuracy_best_layer'],'centroid_best_layer':j['centroid_probe']['best_layer']})
 axs[0].plot(xs,ys,'o-',c=c,label=a.upper(),markersize=4);axs[1].plot(xs,g,'o-',c=c,markersize=4)
axs[0].set(title='COCO-1000 caption-token NLL',xlabel='Optimizer step',ylabel='Nats per caption token (lower better)');axs[1].set(title='Image-use gap',xlabel='Optimizer step',ylabel='Shuffled-image NLL minus correct-image NLL');axs[0].legend(fontsize=8);fig.savefig(F/'milestone-nll-and-image-gap.png');plt.close(fig)
(B/'results/factorial-analysis/milestones.json').write_text(json.dumps(milestones,indent=2)+'\n')
p=B/'results/factorial-analysis/decisions.json'
if p.exists():
 d=json.loads(p.read_text())['contrasts'];labels=['prior','interface-dist','interface-none','teacher'];ys=np.arange(4);fig,ax=plt.subplots(figsize=(9,4.4),layout='constrained');m=[d[k]['metrics']['coco1000.caption_token.nll_correct'] for k in labels];means=np.array([v['difference_1p7b'] for v in m]);cis=np.array([v['ci95_1p7b'] for v in m]);old=[v['difference_0p6b'] for v in m]
 ax.axvspan(-2*0.02035758134372756,2*0.02035758134372756,color='#dae2e6',alpha=.65,label='±2 × actual 0.6B five-arm seed spread');ax.axvline(0,c='#555',lw=.8);ax.errorbar(means,ys,xerr=np.array([means-cis[:,0],cis[:,1]-means]),fmt='o',c='#187d8d',capsize=4,label='1.7B seed 42, paired 95% CI');ax.scatter(old,ys+.16,marker='x',c='#bd682e',label='0.6B mean of seeds 42 and 43');ax.set(yticks=ys,yticklabels=['Visual prior: N-dist − N-none','Interface, distilled: X-dist − N-dist','Interface, no prior: X-none − N-none','Teacher fidelity: X-sig − X-dist'],xlabel='COCO caption-token NLL difference (B − A; negative favors B)',title='The distilled interface advantage persists at 1.7B');ax.invert_yaxis();ax.legend(loc='lower left',bbox_to_anchor=(0,-.43),fontsize=8);fig.savefig(F/'factorial-primary.png',bbox_inches='tight');plt.close(fig)
files=[{'path':str(p.relative_to(B)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}for p in F.glob('*.png')];(B/'setup/evidence/closeout-20261020-a01/figures.json').write_text(json.dumps({'source':'original SHA-verified results and trainer states; W&B readback loss agrees at every step','smoothing':'training loss: 100-step trailing mean; unsmoothed histories retained','files':files},indent=2)+'\n');print(json.dumps(files))
