"""Small report figure from the accepted public metric export, not private logs."""
import gzip, hashlib, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D=Path(__file__).parent
p=Path('/tmp/small-vlm-sma59-61-20261104/pr-89/experiments/2026-10-31-selfdistill-own-teacher/setup/evidence/formal-outcomes-20261105/n-selfdistill-own/worker/train-n-selfdistill-own-metrics.jsonl.gz')
raw=gzip.decompress(p.read_bytes()); rows=[json.loads(l) for l in raw.splitlines()]
assert len(rows)==22667 and [r['step'] for r in rows]==list(range(1,22668))
steps=np.array([r['step'] for r in rows]); out=D/'sma59-curves';out.mkdir(exist_ok=True)
plt.rcParams.update({'svg.fonttype':'none','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(12,3.4),constrained_layout=True)
labels=[('caption_single_ce','Single-pass CE','#1764c0'),('caption_two_pass_ce','Two-pass teacher CE','#be610c'),('caption_self_distill_kl','Distillation KL','#59766b')]
for ax,(key,title,color) in zip(axs,labels):
 values=np.array([r[key] for r in rows]);assert np.isfinite(values).all()
 ax.plot(steps,values,color=color,linewidth=.4,alpha=.17,label='Per-step value')
 window=200
 ax.plot(steps[window-1:],np.convolve(values,np.ones(window)/window,'valid'),color=color,linewidth=1.6,label='200-step trailing mean')
 ax.set_yscale('log');ax.set_title(title);ax.set_xlabel('Training step');ax.set_xticks([1,10000,22667],['1','10k','22,667']);ax.grid(alpha=.2)
axs[0].set_ylabel('Training objective (log scale)');axs[0].legend(fontsize=8)
fig.suptitle('SMA-59: full public training record, seed 42 on Merlin')
fig.savefig(out/'training-curves.svg');fig.savefig(out/'training-curves.png',dpi=160)
(out/'training-curve-provenance.json').write_text(json.dumps(dict(source=str(p),raw_sha256=hashlib.sha256(raw).hexdigest(),rows=len(rows),steps=[1,22667],smoothing='200-step trailing arithmetic mean; full per-step series also shown',not_held_out_evidence=True),indent=2)+'\n')
print(json.dumps({n:(out/n).stat().st_size for n in ['training-curves.svg','training-curves.png']}))
