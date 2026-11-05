"""Diagnostic prescribed checkpoint curves; conclusions use the final checkpoint only."""
import gzip,hashlib,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).parent;R=Path('/tmp/small-vlm-sma59-61-20261104');sys.path.insert(0,str(R/'pr-94/devtools'));from eval_stats import coco1000_rows
B=R/'pr-94/experiments/2026-10-24-route-selfdistill/results';A=D/'assembled/89';steps=[1000,2500,5000,10000,22667];sources=[]
def nll(p):
 rows=coco1000_rows(p);assert len(rows['keys'])==1000
 sources.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 return rows['caption_nll'][:,0].sum()/rows['caption_tokens'].sum()
def path(root,arm,step,ext):return root/(arm+'-s42'+('' if step==22667 else '-'+str(step)))/('coco1000.json'+ext)
curves={
 'Own student':[nll(path(A,'n-selfdistill-own',s,'')) for s in steps],
 'Shared student (SMA-58)':[nll(path(B,'n-selfdistill',s,'.gz')) for s in steps],
 'N-dist (SMA-58)':[nll(path(B,'n-dist',s,'.gz')) for s in steps],
 'Own teacher':[nll(A/'n-selfdistill-own-s42-twopass'/f'coco1000-{s}.json') for s in steps],
 'Shared teacher (SMA-58)':[nll(B/'n-selfdistill-s42-twopass'/f'coco1000-{s}.json.gz') for s in steps],
 'X-dist (SMA-58)':[nll(path(B,'x-dist',s,'.gz')) for s in steps]}
plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),sharex=True,sharey=True)
for ax,title,names in zip(axes,['Single-pass student','Two-pass teacher'],[list(curves)[:3],list(curves)[3:]]):
 for name,color,style in zip(names,['#1565c0','#c06014','#63726a'],['-','--',':']):
  ax.plot(steps,curves[name],label=name,color=color,linestyle=style,marker='o',markersize=4,linewidth=1.8)
 ax.set_title(title);ax.set_xlabel('Training step');ax.set_xticks([1000,5000,10000,22667],['1k','5k','10k','22,667']);ax.grid(alpha=.18);ax.legend(fontsize=8,loc='lower right');ax.axvline(22667,color='#7e8791',linewidth=.8,alpha=.5)
axes[0].set_ylabel('COCO-1000 caption-token NLL (EOS excluded)')
fig.suptitle('SMA-59: prescribed learning curves',fontsize=13)
fig.text(.5,.015,'Seed 42 on Merlin. Diagnostic checkpoints; all decisions use step 22,667. Paired intervals are in the Results table.',ha='center',fontsize=8,color='#505860')
fig.tight_layout(rect=(0,.05,1,.95));out=D/'sma59-curves';out.mkdir(exist_ok=True);fig.savefig(out/'learning-curves.svg',metadata={'Date':None});fig.savefig(out/'learning-curves.png',dpi=180);plt.close(fig)
(out/'curve-data.json').write_text(json.dumps(dict(steps=steps,curves=curves,sources=sources,scope='diagnostic only; no checkpoint selection'),indent=2)+'\n')
print(json.dumps(dict(svg_bytes=(out/'learning-curves.svg').stat().st_size,png_bytes=(out/'learning-curves.png').stat().st_size)))
