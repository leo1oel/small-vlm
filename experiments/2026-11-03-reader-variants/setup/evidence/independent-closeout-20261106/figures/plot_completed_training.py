"""Review figures from accepted public training exports for completed arms only."""
import gzip,hashlib,json,lzma
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).parent;O=Path('/tmp/small-vlm-sma59-61-20261104')
sha=lambda b:hashlib.sha256(b).hexdigest()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
for pr,ident,arms in [(93,'2026-11-03-reader-variants',['n-reader-sep','n-reader-text-kv']),(94,'2026-11-03-route-variants',['x-route-anneal','x-route-priced'])]:
 root=O/f'pr-{pr}'/'experiments'/ident/'setup/evidence/formal-outcomes-20261105';out=D/f'curves-pr{pr}';out.mkdir(exist_ok=True)
 fig,axes=plt.subplots(1,2,figsize=(10,3.3),constrained_layout=True);sources=[]
 for arm,color in zip(arms,['#1764c0','#be610c']):
  base=root/arm/'worker'/f'train-{arm}-metrics.jsonl'
  if base.with_suffix('.jsonl.gz').exists():p=base.with_suffix('.jsonl.gz');raw=gzip.decompress(p.read_bytes());binding={'path':str(p),'stored_sha256':sha(p.read_bytes())}
  elif base.with_suffix('.jsonl.xz').exists():p=base.with_suffix('.jsonl.xz');raw=lzma.decompress(p.read_bytes());binding={'path':str(p),'stored_sha256':sha(p.read_bytes())}
  else:
   p=base.with_suffix('.jsonl.xz.parts.json');manifest=json.loads(p.read_text());parts=[]
   for part in manifest['parts']:
    b=(p.parent/part['name']).read_bytes();assert len(b)==part['bytes'] and sha(b)==part['sha256'];parts.append(b)
   b=b''.join(parts);assert len(b)==manifest['archive_bytes'] and sha(b)==manifest['archive_sha256'];raw=lzma.decompress(b)
   assert len(raw)==manifest['uncompressed_bytes'] and sha(raw)==manifest['uncompressed_sha256'];binding={'parts_manifest':str(p),'parts_manifest_sha256':sha(p.read_bytes())}
  rows=list(map(json.loads,raw.splitlines()));assert len(rows)==22667 and [r['step'] for r in rows]==list(range(1,22668))
  sources.append(dict(arm=arm,raw_sha256=sha(raw),rows=len(rows),**binding));steps=np.array([r['step'] for r in rows])
  for ax,key in zip(axes,['loss','grad_norm' if pr==93 else 'route_keep']):
   v=np.array([r[key] for r in rows]);assert np.isfinite(v).all();ax.plot(steps,v,color=color,alpha=.12,linewidth=.3)
   ax.plot(steps[199:],np.convolve(v,np.ones(200)/200,'valid'),color=color,linewidth=1.5,label=arm)
 axes[0].set_title('Training loss');axes[0].set_yscale('log');axes[0].legend(fontsize=8)
 axes[1].set_title('Gradient norm' if pr==93 else 'Training keep fraction (not inference keep)')
 if pr==93:axes[1].set_yscale('log')
 else:axes[1].set_ylim(-.02,1.02)
 for ax in axes:ax.grid(alpha=.2);ax.set_xlabel('Training step');ax.set_xticks([1,10000,22667],['1','10k','22,667'])
 fig.suptitle(f'SMA-{60 if pr==93 else 61}: completed arms, full public record; seed 42 on Merlin',fontsize=12)
 fig.savefig(out/'training-curves.png',dpi=160);plt.close(fig)
 (out/'training-curve-provenance.json').write_text(json.dumps(dict(sources=sources,smoothing='200-step trailing arithmetic mean, with every raw step shown faintly',scope='descriptive; guards use raw values, not smoothed curves'),indent=2)+'\n')
 print(json.dumps(dict(pr=pr,bytes=(out/'training-curves.png').stat().st_size)))
