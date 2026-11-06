"""Render the six-arm closeout from accepted analysis; no cluster or GitHub actions."""
import gzip
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

N = Path(__file__).parent
E = Path('/tmp/small-vlm-sma59-61-20261104/pr-93/experiments/2026-11-03-reader-variants')
root = N / 'assembled/93'
baseline = N / 'approved/experiments/2026-10-24-route-selfdistill/results'
label = 'pr96-closeout-20261107'
read = lambda p: json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes())
a = read(root / 'analysis.json')
judge_validation = read(N / 'judge-closeout-validation.json')
assert judge_validation['status'] == 'passed' and len(judge_validation['arms']) == 4
assert a['family_comparison_complete'] and len(a['arms']) == 6
assert a['carried_reader_by_fixed_rule'] == 'n-reader-sep'
assert {k for k, v in a['arms'].items() if v['candidate']} == {'n-reader-sep', 'n-reader-text-kv'}
assert a['result_state'].startswith('All prescribed technical components verified')
arms = list(a['arms'])
names = dict(zip(arms, ['R-CE', 'R-AVR', 'R-SEP', 'R-TKV', 'R-KVC', 'R-GAIN']))
params = dict(zip(arms, ['58.7M', '59.2M', '58.7M', '58.7M', '117.5M', '448']))
tiers = {arm: read(root / (arm + '-s42') / 'tier_a.json') for arm in arms}
comparisons = {arm: {ref: read(root / 'comparisons' / (arm + '-s42-vs-' + ref + '.json')) for ref in ['n-dist', 'x-dist', 'n-selfdistill']} for arm in arms}

def ci(v, digits=5, scale=1):
    return f"{v['difference'] * scale:+.{digits}f} [{v['ci95'][0] * scale:+.{digits}f}, {v['ci95'][1] * scale:+.{digits}f}]"

def table(headers, rows):
    return '| ' + ' | '.join(headers) + ' |\n| ' + ' | '.join(['---'] * len(headers)) + ' |\n' + ''.join('| ' + ' | '.join(str(x) for x in row) + ' |\n' for row in rows) + '\n'

def linked_arm(arm):
    return f'[{names[arm]}](results/{arm}-s42/tier_a.json)'

sep = a['arms']['n-reader-sep']
tkv = a['arms']['n-reader-text-kv']
answer = (
    f"Separate text/image softmaxes lower COCO caption NLL: difference vs native {ci(sep['comparisons']['n-dist']['primary'])} nats (paired 95% CI), "
    f"closing {100 * sep['gap_fraction_closed']:.1f}% of the native-to-separate-tower gap; the text-K/V version gives "
    f"{ci(tkv['comparisons']['n-dist']['primary'])} ({100 * tkv['gap_fraction_closed']:.1f}%). "
    'Both pass the image-use rule; the other four readers do not qualify. The fixed rule carries the separate-softmax reader.'
)
meaning = (
    'Removing the mixed read is a secondary lever. Switching its image read to text K/V adds no counting gain, '
    'and neither candidate beats shared self-distillation by a counting amount. Most of the native gap remains. '
    'This is one training seed per arm; new scaling or stacking is not authorized.'
)
decision = (
    'Captain: confirm the separate-softmax reader as the secondary lever carried by the fixed rule and the proposed '
    'SMA-31/SMA-36 disposition. Any stacked run needs a composition check and separate owner approval; no follow-on was launched.'
)
progress = ('All six formal arms, 30 checkpoint evaluations, 18 CAPEval judge passes, all 30 checkpoint returns and '
            'all six W&B histories are verified. No job remains for the authorized SMA-60 scope.')

primary_rows = []
for arm in arms:
    r = a['arms'][arm]
    cap = tiers[arm]['capeval']
    assert cap['n_passes'] == 3 and cap['n_images'] == 300
    primary_rows.append([linked_arm(arm), f"{r['single']['nll_correct']:.5f}", ci(r['comparisons']['n-dist']['primary']),
                         f"{100 * r['gap_fraction_closed']:.1f}%", f"{cap['C']['mean_over_passes']:.2f}", f"{cap['P']['mean_over_passes']:.2f}"])
primary_table = table(['Reader', 'COCO NLL', 'Difference vs N-dist [paired 95% CI]', 'Gap closed', 'CAPEval C %', 'CAPEval P %'], primary_rows)

sh = comparisons['n-reader-sep']['n-dist']['coco1000']['caption_token']['gap_shuffled']
th = comparisons['n-reader-text-kv']['n-dist']['coco1000']['caption_token']['gap_shuffled']
mixed = a['mechanism_contrasts']['n-reader-sep-minus-n-reader']['primary']
format_contrast = a['mechanism_contrasts']['n-reader-text-kv-minus-n-reader-sep']['primary']
mechanism_text = (
    f"R-SEP minus R-CE is {ci(mixed)} nats, a counting gain. This contrast keeps the image message and its writer, and removes "
    'the native mixed read, supporting separate normalization on this recipe. '
    f"R-TKV minus R-SEP is {ci(format_contrast)}; it does not count, so this experiment provides no counting evidence "
    'that text K/V improves that single-pass reader. Neither tests re-encoding the image rows in a second pass. '
    f"Against N-dist, the shuffled-gap changes are {ci(sh)} for R-SEP and {ci(th)} for R-TKV, both positive with intervals excluding zero. "
    'Both are secondary levers, and neither reaches the half-gap threshold. '
    'R-SEP has the lowest candidate NLL; R-TKV is not worse by a counting amount and has the same added-parameter count, '
    'so the specified ordering retains R-SEP. R-KVC is significantly worse than N-dist and is dropped by the rule. '
    'R-CE, R-AVR and R-GAIN show no counting gain. The other mechanism contrasts are recorded but not interpreted, '
    'because neither member is a candidate under the preregistered gate.'
)

body = '## Results\n\n' + answer + '\n\n' + primary_table
body += ('All runs use seed 42 and final step 22,667 on Merlin, 4 H100 80 GB, fp32 master weights/bf16 autocast and '
         'the approved default throughput profile. N-dist, X-dist and shared S are the matched SMA-58 comparators. '
         'The baseline gap is %.5f nats. COCO is caption-token NLL with EOS excluded, using 10,000 paired image '
         'bootstrap draws, seed 20261014, identical 1,000 image keys and token counts. CAPEval uses three zero-error '
         'passes per arm on the same 300 images and 14,965 checklist items per pass, with the original 2,048-token generation cap. '
         'Its intervals resample images and judge passes. Intervals exclude training-seed variation and are not adjusted for '
         'multiple comparisons; the original 0.012-nat yardstick and decision rules are unchanged.\n\n' % a['baseline_gap_nats']['difference'])
body += ('The judge response model is `gpt-5.4-2026-03-05` on the same Azure deployment as all SMA-58 comparators. '
         'This is the project\'s CAPEval-style protocol: official prompts, parser and aggregation, with Azure GPT replacing '
         'the official Qwen judge. It is not an official-judge leaderboard score.\n\n')
body += mechanism_text + '\n\n'
body += (f"CAPEval precision changes against N-dist are {ci(comparisons['n-reader-sep']['n-dist']['capeval']['P'], 3)} pp for R-SEP "
         f"and {ci(comparisons['n-reader-text-kv']['n-dist']['capeval']['P'], 3)} pp for R-TKV. "
         'Other readers can improve individual CAPEval measures without passing the primary NLL rule. '
         'The candidates\' blank-image gaps fall even though their shuffled-image gaps rise; the image-use designation follows '
         'the prespecified shuffled-gap criterion and is not a claim that every image intervention improves.\n\n')
body += ('The paired differences against shared S are ' + ci(sep['comparisons']['n-selfdistill']['primary']) + ' for R-SEP and '
         + ci(tkv['comparisons']['n-selfdistill']['primary']) + ' for R-TKV; neither counts. The six readers differ in added parameters '
         '(448 to 117.5M), so raw performance is not an equal-capacity comparison.\n\n')
body += '![Held-out trajectories and final paired contrasts](figures/heldout-closeout.png)\n\n'
body += ('All 30 geometry checkpoints pass the original 0.025 reader-closure tolerance at all 28 layers: final 1,000 pairs, '
         'milestone 256 pairs. R-SEP/R-TKV correctly report zero native image-attention mass and omit its undefined modality margin; '
         'this does not mean their separate reader ignores images. Geometry alone uses PR96 `e4355587`; accepted scores and all '
         'other first-time readouts retain the approved execution path `bd1aefa3`. Previously accepted raw results are unchanged.\n\n')
body += ('[Complete metrics, paired intervals, five mechanism contrasts and diagnostic milestones](report.md) · '
         '[Machine-readable analysis](results/analysis.json) · '
         '[SHA-bound components and checkpoint returns](setup/evidence/' + label + '/closeout.json).\n\n')
body += '![Training loss and gradients](figures/training-curves.png)\n\n'
body += ('All 30 required checkpoints have been returned to Azure without optimizer state, with full SHA verification and readback-bound '
         '`checkpoints.json` records. Six complete W&B histories are linked in the spec and in the '
         '[experiment group](https://wandb.ai/leonardo666-tsinghua-university/small-vlm?groups=2026-11-03-reader-variants). '
         'Original outputs, checkpoints and judgment files remain preserved.\n\n'
         'Technical closeout is complete. Captain review is requested for the fixed-rule conclusion and the related SMA-31/SMA-36 '
         'disposition. Any stacking proposal needs a composition check and separate approval; no new experiment was launched.\n\n')

report = '# SMA-60 complete six-reader closeout\n\n' + answer + '\n\n' + primary_table + mechanism_text + '\n\n'
report += '## Paired image-use and caption-quality changes\n\n'
report += ('Every number below is reader minus N-dist. COCO uses 1,000 matched images/token counts; ReCap uses 256; '
           'CAPEval uses the same 300 images and checklist totals in all three passes. All intervals are the specified paired '
           '95% intervals, with two-level image/pass resampling for CAPEval. All arms and comparators resolve to Azure '
           '`gpt-5.4-2026-03-05`, using the project\'s CAPEval-style protocol (official prompt/parser/aggregation, GPT replacing '
           'the official Qwen judge).\n\n')
report += table(['Reader', 'COCO shuffled gap', 'COCO blank gap', 'ReCap shuffled gap', 'ReCap text-only gap', 'ReCap gray gap'], [
    [linked_arm(arm)] + [ci(comparisons[arm]['n-dist']['coco1000']['caption_token'][k]) for k in ['gap_shuffled', 'gap_blank']] +
    [ci(comparisons[arm]['n-dist']['recap256'][k]) for k in ['gap_shuffled', 'gap_text_only', 'gap_gray']]
    for arm in arms])
report += table(['Reader', 'CAPEval C change (pp)', 'CAPEval P change (pp)', 'Yes-rate change (pp)', 'Yes-rate %', 'At cap / looping (of 300)'], [
    [linked_arm(arm)] + [ci(comparisons[arm]['n-dist']['capeval'][k], 3) for k in ['C', 'P', 'yes_rate']] +
    [f"{tiers[arm]['capeval']['yes_rate']['mean_over_passes']:.3f}", f"{tiers[arm]['capeval']['captions']['at_cap']} / {tiers[arm]['capeval']['captions']['looping']}"]
    for arm in arms])
report += ('C is checklist coverage and P is precision over mentioned items; a higher C alone is not uniformly better caption quality. '
           'Generated caption repetition and cap hits are retained in the readout, not filtered away. '
           'R-CE/AVR improve coverage and R-KVC improves precision without qualifying under the primary NLL rule. '
           'Both candidates have lower blank-image gaps despite higher shuffled-image gaps; the fixed image-use rule uses '
           'the latter and does not imply uniform improvement across interventions.\n\n')
report += table(['Reader', 'vs X-dist: NLL difference [95% CI]', 'vs shared S: NLL difference [95% CI]', 'Fixed-rule disposition'], [
    [linked_arm(arm), ci(a['arms'][arm]['comparisons']['x-dist']['primary']), ci(a['arms'][arm]['comparisons']['n-selfdistill']['primary']), a['arms'][arm]['fixed_rule_readout']]
    for arm in arms])
report += '## Prespecified mechanism contrasts\n\n'
report += table(['Contrast', 'NLL difference [95% CI]', 'Counts at 0.012 nats', 'Candidate-gated interpretation allowed'], [
    [k, ci(v['primary']), str(v['counts']).lower(), str(v['interpretation_allowed']).lower()]
    for k, v in a['mechanism_contrasts'].items()])
report += '## Diagnostic learning curves\n\n'
report += 'No checkpoint is selected from these curves. All decisions use the final 22,667-step checkpoint.\n\n'
report += table(['Reader', '1,000', '2,500', '5,000', '10,000', '22,667'], [
    [linked_arm(arm)] + [f"{m['summary']['caption_token']['nll_correct']:.5f}" for m in a['arms'][arm]['milestones']] + [f"{a['arms'][arm]['single']['nll_correct']:.5f}"]
    for arm in arms])
report += '![Held-out trajectories and final contrasts](figures/heldout-closeout.png)\n\n'
report += '## Other Tier-A diagnostics\n\n'
report += ('POPE values are all-split gray-referenced AUROC; SugarCrepe is all-item raw accuracy; ImageNet-100 is raw zero-shot '
           'top-1. The per-arm `tier_a.json` records all subsets, debiased variants and available intervals. '
           'SMA-58 retains likelihood summaries but not per-item rows, so baseline likelihood comparisons are descriptive; '
           'paired likelihood intervals are not available. Accepted baselines were not rerun.\n\n')
report += table(['Reader', 'POPE AUROC', 'SugarCrepe accuracy %', 'ImageNet-100 top-1 %', 'L28 CKA', 'L28 FOSCTTM unpaired / Procrustes', 'Centroid last / best %'], [
    [linked_arm(arm), f"{tiers[arm]['pope']['all']['auroc_llr']['value']:.5f}", f"{100 * tiers[arm]['sugarcrepe']['all']['accuracy']['value']:.2f}",
     f"{100 * tiers[arm]['imagenet100_zeroshot']['top1']['value']:.2f}", f"{a['arms'][arm]['diagnostics']['cka_l28']:.5f}",
     f"{a['arms'][arm]['diagnostics']['foscttm_l28_unpaired']:.5f} / {a['arms'][arm]['diagnostics']['foscttm_l28_paired_procrustes']:.5f}",
     f"{100 * a['arms'][arm]['diagnostics']['centroid']['accuracy_last_layer']:.2f} / {100 * a['arms'][arm]['diagnostics']['centroid']['accuracy_best_layer']:.2f}"]
    for arm in arms])
report += ('Geometry uses 1,000 final pairs and 256 at milestones. Full 29-layer centroid profiles and diagnostic changes against '
           'N-dist, X-dist and shared S are retained in [analysis.json](results/analysis.json); geometry changes are descriptive, '
           'not paired image-level significance claims. The centroid best-layer value is descriptive, not a checkpoint-selection criterion.\n\n')
report += table(['Reference', 'L28 CKA', 'L28 FOSCTTM unpaired / Procrustes', 'Centroid last / best %'], [
    [ref, f"{d['cka_l28']:.5f}", f"{d['foscttm_l28_unpaired']:.5f} / {d['foscttm_l28_paired_procrustes']:.5f}",
     f"{100 * d['centroid']['accuracy_last_layer']:.2f} / {100 * d['centroid']['accuracy_best_layer']:.2f}"]
    for ref, d in a['baseline_diagnostics'].items()])
report += '## Training cost and returned artifacts\n\n'
report += table(['Reader', 'Added parameters', 'Mean step seconds', 'Peak GiB', 'Training GPU-hours'], [
    [linked_arm(arm), params[arm], f"{a['arms'][arm]['training']['step_time_s_mean']:.4f}",
     f"{a['arms'][arm]['training']['peak_memory_gib']:.2f}", f"{a['arms'][arm]['training']['training_gpu_hours']:.2f}"]
    for arm in arms])
report += ('GPU-hours above are four GPUs times trainer runtime for the accepted full run; they exclude preparation, evaluations '
           'and superseded early attempts. All 22,667 numeric metric rows per arm are finite. The four owner-authorized fresh '
           'runs passed the step-1 anchors and early post-warmup gradient check; the original training recipe and grad clipping '
           'remain unchanged. [Training curves](figures/training-curves.png) preserve those trajectories.\n\n'
           'All six arms have the final and 1k/2.5k/5k/10k checkpoints returned without optimizer state. '
           'Each [arm result directory](results/) contains a SHA-bound `checkpoints.json` consumable by `checkpoint_return.py fetch`. '
           '[Closeout component and delivery audit](setup/evidence/' + label + '/closeout.json).\n\n')
report += '## Decision submitted for captain review\n\n' + decision + '\n\n'
report += ('The experiment is at `results`, not scientifically accepted or merged. No arm or seed was added, no completed job was '
           'resubmitted, and SMA-61\'s three stopped arms remain stopped. The one-seed paired intervals measure evaluation-sample '
           'and judge-pass uncertainty, not training-seed variation. All original raw measurements and outputs stand.\n')

# A compact exportable research figure, built from exactly the reported statistics.
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={'width_ratios': [1.15, 1]})
colors = dict(zip(arms, ['#64748b', '#a855f7', '#047857', '#0284c7', '#dc2626', '#d97706']))
steps = [1000, 2500, 5000, 10000, 22667]
for arm in arms:
    r = a['arms'][arm]
    ys = [m['summary']['caption_token']['nll_correct'] for m in r['milestones']] + [r['single']['nll_correct']]
    axs[0].plot(steps, ys, 'o-', color=colors[arm], label=names[arm], markersize=3, linewidth=1.3)
for ref, title, color in [('n-dist', 'N-dist', '#111827'), ('x-dist', 'X-dist', '#9ca3af'), ('n-selfdistill', 'Shared S', '#475569')]:
    ys = []
    for step in steps:
        p = baseline / (ref + '-s42' + ('' if step == 22667 else '-' + str(step))) / 'coco1000.json.gz'
        raw = read(p)
        import sys
        sys.path.insert(0, str(N / 'approved/devtools'))
        import eval_stats
        rows = eval_stats.coco1000_rows(p)
        ys.append(float(rows['caption_nll'][:, 0].sum() / rows['caption_tokens'].sum()))
    axs[0].plot(steps, ys, '--', color=color, label=title, linewidth=1)
axs[0].set_xscale('log')
axs[0].set_xticks(steps, ['1k', '2.5k', '5k', '10k', '22.7k'])
axs[0].set_xlabel('Optimizer step (diagnostic milestones)')
axs[0].set_ylabel('COCO caption-token NLL')
axs[0].set_title('Held-out learning curves')
axs[0].legend(ncol=3, fontsize=7, loc='upper center', bbox_to_anchor=(.5, -.22), frameon=False)
for i, arm in enumerate(arms):
    p = a['arms'][arm]['comparisons']['n-dist']['primary']
    axs[1].errorbar(p['difference'], i, xerr=[[p['difference'] - p['ci95'][0]], [p['ci95'][1] - p['difference']]],
                   fmt='o', color=colors[arm], capsize=3, markersize=5)
axs[1].axvline(0, color='#111827', linewidth=1)
for bound in [-.012, .012]:
    axs[1].axvline(bound, color='#94a3b8', linestyle=':', linewidth=1)
axs[1].set_yticks(range(len(arms)), [names[x] for x in arms])
axs[1].invert_yaxis()
axs[1].set_xlabel('Final NLL minus N-dist; paired 95% CI')
axs[1].set_title('Final differences; dotted lines at ±0.012')
fig.suptitle('SMA-60 · one training seed (42) per arm · intervals exclude training-seed variation', fontsize=10)
fig.tight_layout()
figure = E / 'figures/heldout-closeout.png'
fig.savefig(figure, dpi=170)
plt.close(fig)
assert figure.stat().st_size < 1_000_000
(E / 'report.md').write_text(report)
spec = E / 'README.md'
text = spec.read_text()
# Keep unsuccessful superseded attempts in the Log/evidence, not the current jobs list.
end_header = text.index('\n---\n', 4)
header, rest = text[:end_header], text[end_header:]
kept, superseded, active = [], [], []
for line in header.splitlines():
    if line.startswith('  - {'):
        job = json.loads(line[4:])
        if job.get('state') == 'FAILED':
            superseded.append(job)
            continue
        active.append(job)
    kept.append(line)
assert active and all(j.get('state') == 'COMPLETED' for j in active)
assert len({j['id'] for j in active}) == len(active)
text = '\n'.join(kept) + rest
if superseded:
    history = E / 'setup/evidence' / label / 'superseded-jobs.json'
    history.write_text(json.dumps(dict(reason='Superseded failures retained verbatim; accepted prefixes reused and all missing tails passed. No failed attempt is relabelled as completed.', jobs=superseded), indent=2) + '\n')
    text += ('\nThe ' + str(len(superseded)) + ' unsuccessful superseded evaluation/judge attempts were moved out of the current `jobs:` '
             'list into [their full historical records](setup/evidence/' + label + '/superseded-jobs.json). '
             'Their accepted score prefixes remain in the component audit; the successful replacement tails complete the requested scope. '
             'No failed attempt was relabelled as successful.\n')
text, count = re.subn(r'## Results\n.*?(?=## Log\n)', lambda _: body, text, count=1, flags=re.S)
assert count == 1
for k, v in [('progress', progress), ('answer', answer), ('meaning', meaning), ('needs_decision', decision), ('eta', 'Technical closeout complete; awaiting captain review.')]:
    text, count = re.subn(r'^  ' + k + r':.*$', '  ' + k + ': ' + json.dumps(v), text, count=1, flags=re.M)
    assert count == 1
text, count = re.subn(r'^result:.*$', 'result: ' + json.dumps(answer), text, count=1, flags=re.M)
assert count == 1
spec.write_text(text)
comment = ('🤖 seed (runner seed)\n\n' + progress + ' The four remaining judges passed all three rounds: zero errors, '
           '300 images / 14,965 checklist items per pass.\n\n' + answer + '\n\n'
           f"R-TKV minus R-SEP: {ci(format_contrast)}, not counting. R-KVC is worse; R-CE/AVR/GAIN have no counting gain.\n\n"
           '[Final report, full metrics and limitations]({EVIDENCE_BASE}/report.md) · '
           '[Results and figures]({EVIDENCE_BASE}/README.md#results) · '
           '[Verified components and 30 checkpoint returns]({EVIDENCE_BASE}/setup/evidence/' + label + '/closeout.json).\n\n'
           '@Kuvvius — ' + decision + ' Technical closeout is complete; scientific acceptance remains pending.\n')
(N / 'final-closeout-pr93.md').write_text(comment)
sources = [N / 'assemble_results.py', N / 'analyze_sma60.py', N / 'verify_reader_judges.py', Path(__file__)]
analysis_dir = E / 'setup/evidence' / label / 'analysis'
analysis_dir.mkdir(parents=True, exist_ok=True)
for p in sources:
    (analysis_dir / p.name).write_bytes(p.read_bytes())
(analysis_dir / 'judge-validation.json').write_bytes((N / 'judge-closeout-validation.json').read_bytes())
provenance = {'analysis_sha256': hashlib.sha256((root / 'analysis.json').read_bytes()).hexdigest(),
              'approved_stats_sha256': a['analysis_provenance']['approved_eval_stats_sha256'],
              'figure_sha256': hashlib.sha256(figure.read_bytes()).hexdigest(),
              'scripts': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              'report': 'report.md', 'no_new_experiments_or_resubmissions': True}
(analysis_dir / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
print(json.dumps({'report': str(E / 'report.md'), 'figure_bytes': figure.stat().st_size,
                  'experiment_bytes': sum(p.stat().st_size for p in E.rglob('*') if p.is_file())}))
