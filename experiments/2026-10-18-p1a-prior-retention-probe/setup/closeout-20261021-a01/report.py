"""Render the approved plots and tables from the unchanged bootstrap output; no fitting."""
import csv
import gzip
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

EXP = Path(__file__).resolve().parents[2]
OUT = EXP / 'results'
FIG = EXP / 'figures'
FIG.mkdir(exist_ok=True)
STEPS = [1000, 2500, 5000, 10000, 22667]


def load(p):
    if p.exists():
        return json.loads(p.read_text())
    return json.loads(gzip.decompress(Path(str(p) + '.gz').read_bytes()))


stats = load(OUT / 'stats/stats.json')
arms = stats['arms']
rows = []
for name, arm in arms.items():
    for layer, item in arm['centroid_accuracy'].items():
        rows.append([name, layer, item['value'], *item['ci95']])
with (OUT / 'stats/accuracy-by-layer.csv').open('w', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); w.writerow(['checkpoint', 'layer', 'accuracy', 'ci95_low', 'ci95_high']); w.writerows(rows)
classification = {}
contrasts = []
spreads = []
for arm in ['n-dist', 'x-dist']:
    classification[arm] = {}
    for step in STEPS:
        d = {}
        for layer in arms[f'{arm}-step0']['centroid_accuracy']:
            both = [stats['pairs'][f'{arm}-s{seed}-{step} - {arm}-step0']['centroid_accuracy'][layer] for seed in [42, 43]]
            drops = [x['ci95'][1] < 0 for x in both]
            status = 'drop_both' if all(drops) else 'stays_both' if not any(drops) else 'mixed'
            d[layer] = status
            contrasts.append([arm, step, layer, status, *[v for x in both for v in [x['difference'], *x['ci95']]]])
            values = [arms[f'{arm}-s{seed}-{step}']['centroid_accuracy'][layer]['value'] for seed in [42, 43]]
            spreads.append([arm, step, layer, *values, min(values), max(values), max(values)-min(values)])
        classification[arm][str(step)] = d
for filename, header, values in [
    ('paired-layer-decisions.csv', ['arm', 'step', 'layer', 'spec_rule', 'seed42_delta', 'seed42_ci95_low', 'seed42_ci95_high', 'seed43_delta', 'seed43_ci95_low', 'seed43_ci95_high'], contrasts),
    ('seed-spread.csv', ['arm', 'step', 'layer', 'seed42_accuracy', 'seed43_accuracy', 'min', 'max', 'spread'], spreads),
]:
    with (OUT / 'stats' / filename).open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(header); w.writerows(values)
base_n = load(OUT / 'n-dist-step0/centroid_correct.json')['hit_by_layer']
base_x = load(OUT / 'x-dist-step0/centroid_correct.json')['hit_by_layer']
base_equal = all(base_n[f'L{i:02}'] == base_x[f'T{i:02}'] for i in range(29))
report = {'draws': stats['draws'], 'seed': stats['seed'], 'validation_images': 5000, 'paired_comparisons': len(stats['pairs']), 'decision_rule': 'drop_both: paired upper CI < 0 in both seeds; stays_both: each seed CI includes zero or is positive; mixed: exactly one seed drops', 'step0_N_L_vs_X_T_identical_hits_all29layers': base_equal, 'layer_decisions': classification}
(OUT / 'stats/spec-decisions.json').write_text(json.dumps(report, indent=2) + '\n')

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})
panels = [('n-dist', 'L', 'N-dist · native image rows'), ('n-none', 'L', 'N-none · no-prior reference'), ('x-dist', 'T', 'X-dist · tower layers'), ('x-none', 'T', 'X-none · no-prior tower'), ('x-dist', 'L', 'X-dist · language-model image rows'), ('x-none', 'L', 'X-none · language-model image rows')]
colors = ['#3476ac', '#439b7c', '#a3a126', '#d98124', '#bf4358']
fig, axs = plt.subplots(3, 2, figsize=(13, 11), sharex=True, sharey=True)
for ax, (arm, prefix, title) in zip(axs.flat, panels):
    layers = [f'{prefix}{i:02}' for i in range(29)]
    if arm.endswith('dist'):
        base = arms[f'{arm}-step0']['centroid_accuracy']
        ax.plot(range(29), [100*base[l]['value'] for l in layers], color='#222222', linewidth=2, label='step 0')
    for step, color in zip(STEPS, colors):
        for seed in ([42, 43] if arm.endswith('dist') else [42]):
            acc = arms[f'{arm}-s{seed}-{step}']['centroid_accuracy']
            ax.plot(range(29), [100*acc[l]['value'] for l in layers], color=color, linestyle='-' if seed == 42 else '--', linewidth=1.5)
    ax.set_title(title, loc='left', fontweight='bold'); ax.grid(alpha=.18); ax.set_ylim(0, 100); ax.set_xlim(0, 28)
    ax.set_xticks([0, 7, 14, 21, 28]); ax.set_xlabel(f'{prefix} layer depth'); ax.set_ylabel('Nearest-centroid accuracy (%)')
handles = [Line2D([0], [0], color='#222222', lw=2, label='step 0')] + [Line2D([0], [0], color=c, lw=2, label=f'{s:,} steps') for s, c in zip(STEPS, colors)] + [Line2D([0], [0], color='gray', lw=1.5, ls=ls, label=f'seed {s}') for s, ls in [(42, '-'), (43, '--')]]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False)
fig.suptitle('ImageNet-100 prior retention across depth', fontsize=17, fontweight='bold', y=.99)
fig.text(.5, .947, '32 approved checkpoints · 5,000 validation images each · no-prior arms: seed 42 only', ha='center', color='#555555')
fig.tight_layout(rect=[0, .08, 1, .93]); fig.savefig(FIG / 'accuracy-by-layer.png', dpi=150); plt.close(fig)

fig, axs = plt.subplots(3, 2, figsize=(13, 11), sharex=True, sharey=True)
depths = [(0, '#3476ac'), (14, '#439b7c'), (28, '#bf4358')]
for ax, (arm, prefix, title) in zip(axs.flat, panels):
    for depth, color in depths:
        layer = f'{prefix}{depth:02}'
        for seed in ([42, 43] if arm.endswith('dist') else [42]):
            steps = ([0] if arm.endswith('dist') else []) + STEPS
            acc = [arms[f'{arm}-step0' if step == 0 else f'{arm}-s{seed}-{step}']['centroid_accuracy'][layer] for step in steps]
            ax.plot(steps, [100*x['value'] for x in acc], color=color, linestyle='-' if seed == 42 else '--', marker='o', markersize=3)
            ax.fill_between(steps, [100*x['ci95'][0] for x in acc], [100*x['ci95'][1] for x in acc], color=color, alpha=.08)
    ax.set_title(title, loc='left', fontweight='bold'); ax.grid(alpha=.18); ax.set_ylim(0, 100)
    ax.set_xticks([0, 5000, 10000, 22667], ['0', '5k', '10k', '22,667']); ax.set_xlabel('Caption-training step'); ax.set_ylabel('Nearest-centroid accuracy (%)')
handles = [Line2D([0], [0], color=c, lw=2, label=f'depth {d:02}') for d, c in depths] + [Line2D([0], [0], color='gray', ls=ls, lw=1.5, label=f'seed {s}') for s, ls in [(42, '-'), (43, '--')]]
fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False)
fig.suptitle('Prior retention at early, middle and final depth', fontsize=17, fontweight='bold', y=.99)
fig.text(.5, .947, 'Shading: pointwise 95% image-bootstrap CI · 2,000 shared draws · seed lines kept separate', ha='center', color='#555555')
fig.tight_layout(rect=[0, .06, 1, .93]); fig.savefig(FIG / 'accuracy-by-step.png', dpi=150); plt.close(fig)

print('Step-0 N L / X T identical per-image hits:', base_equal)
for arm in ['n-dist', 'x-dist']:
    for step in STEPS:
        for prefix in (['L'] if arm == 'n-dist' else ['T', 'L']):
            d = classification[arm][str(step)]
            print(arm, step, prefix, {status: [l for l, v in d.items() if l.startswith(prefix) and v == status] for status in ['drop_both', 'stays_both', 'mixed']})
for name in ['n-dist-step0', 'x-dist-step0', 'n-dist-s42-1000', 'n-dist-s43-1000', 'n-dist-s42-22667', 'n-dist-s43-22667', 'x-dist-s42-22667', 'x-dist-s43-22667']:
    print(name, {l: x for l,x in arms[name]['centroid_accuracy'].items() if l in ['L00','L14','L28','T00','T14','T28','tower']})
