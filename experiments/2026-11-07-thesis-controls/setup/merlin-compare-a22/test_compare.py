import copy
import hashlib
import json
import tempfile
import types
import numpy as np
import unittest
from pathlib import Path
from unittest.mock import patch
import contract
from contract import HEAD, ID, LABELS, LABELS66, LABELS65, controls, dependency_paths, sha, shape, validate_dependencies, validate_manifest
from copy_inputs import copy_inputs
from ranged_copy import stamp
from validate_compare import check_inputs, check_outputs, readout_module

REPO = Path(__file__).resolve().parent.parent / 'pr-102'


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.eval = self.root / 'runs' / ID
        self.c = dict(head=HEAD, experiment=ID, approval_id=6718977979, kind='compare', arm='compare', labels=LABELS, judge_protocol={'passes':1,'selected_pass':1,'owner_comment':6759855593},
                      root=str(self.root), gpus=0, cpus=8, memory_mib=64000, timeout_seconds=28800,
                      eval_roots={k: str(self.eval / k) for k in ('eval', 'eval65')}, output=str(self.eval / 'comparisons'))

    def dependencies(self):
        for label, entries in controls(self.root).items():
            for worker, name in entries:
                worker.mkdir(parents=True, exist_ok=True)
                done = dict(status='passed', exit_code=0, head=HEAD)
                v = dict(status='passed', head=HEAD)
                if label == 'eval65':
                    v['paths'] = {key: dict(status='passed', images=1000, originals_preserved=True,
                                           anchor_status='passed', output=str(self.eval / 'eval65' / key)) for key in LABELS65}
                elif name == 'judge-validation.json':
                    v.update(samples=300, passes=1)
                else:
                    v.update(self_distill_path='two_pass' if label.endswith('-twopass') else 'single', coco_images=1000,
                             recap_images=256, likelihood_items={'pope': 9000, 'sugarcrepe': 7511, 'imagenet100_zeroshot': 1000})
                    if label in LABELS66[3:]:
                        v.update(reused_judge_passes=3, pending_judge_passes=0)
                for p, value in [(worker / 'completion.json', done), (worker / name, v),
                                 (worker.parent / 'submission.json', dict(head=HEAD, job_id='0123456789abcdef'))]:
                    p.write_text(json.dumps(value))
        worker, name = controls(self.root)['n-reader-s42'][0]
        audit = self.root / 'setup' / ID / 'a22-compare-observer/rce-posthoc'
        audit.mkdir(parents=True)
        done = dict(status='failed', exit_code=2, child_exit_code=1, phase='validate', head=HEAD)
        (worker / 'completion.json').write_text(json.dumps(done))
        (worker.parent / 'submission.json').write_text(json.dumps(dict(head=HEAD, job_id='d7ba3e4c108e5523')))
        v = json.loads((worker / name).read_text())
        rows = [dict(name='fixture-' + str(i) + '.json', source=str(self.eval / 'eval/n-reader-s42' / ('fixture-' + str(i) + '.json')), bytes=2, sha256=hashlib.sha256(b'{}').hexdigest()) for i in range(27)]
        local = Path('/tmp/small-vlm-sma66-20261109/a01/rce-posthoc-audit-20261111/capture/outputs')
        v.update(arm='n-reader-s42', caption_anchor=dict(status='passed'), scoring_anchor=dict(status='passed'), needs_anchor_report=False,
                 files=[dict(path=str(local / r['name']), bytes=r['bytes'], sha256=r['sha256']) for r in rows])
        (audit / 'posthoc-validation.json').write_text(json.dumps(v))
        record = dict(status='passed', head=HEAD, arm='n-reader-s42', original_job='d7ba3e4c108e5523',
                      audit_type='labelled post-hoc observer audit', original_worker_status='failed', saved_judge_passes_preserved=3,
                      primary_judge_pass=1, new_inference=0, new_judge_calls=0, scheduler_calls=0,
                      original_completion_sha256=sha(worker / 'completion.json'), posthoc_validation_sha256=sha(audit / 'posthoc-validation.json'),
                      caption_anchor=v['caption_anchor'], scoring_anchor=v['scoring_anchor'], needs_anchor_report=False, files=rows)
        (audit / 'collection.json').write_text(json.dumps(record))
        self.c['dependencies'] = {str(p): sha(p) for p in dependency_paths(self.root)}

    def mutate_dependency(self, label, index, filename, mutate):
        worker = controls(self.root)[label][index][0]; p = worker / filename
        d = json.loads(p.read_text()); mutate(d); p.write_text(json.dumps(d)); self.c['dependencies'][str(p)] = sha(p)

    def manifest(self):
        files = []
        for label in LABELS:
            group = 'eval' if label in LABELS66 else 'eval65'; p = self.eval / group / label / 'tier_a.json'
            p.parent.mkdir(parents=True); p.write_text('{"value": 1}\n')
            files.append(dict(name=group + '/' + label + '/tier_a.json', label=label, source=str(p), bytes=p.stat().st_size,
                              sha256=sha(p), source_stat=stamp(p)))
        for label in LABELS:
            group='eval' if label in LABELS66 else 'eval65';p=self.eval/group/label/'judge/pass-1/verdicts.jsonl'
            p.parent.mkdir(parents=True);p.write_text('{"fixture":true}\n')
            files.append(dict(name=group+'/'+label+'/judge/pass-1/verdicts.jsonl',label=label,source=str(p),bytes=p.stat().st_size,sha256=sha(p),source_stat=stamp(p)))
        return dict(labels=LABELS, files=files)

    def outputs(self):
        out = self.root / 'out'; out.mkdir(); r = readout_module(REPO)
        names = [b + '-vs-' + a + '.json' for b, a in r.CONTRASTS.values()]
        names += ['interaction-' + n.replace(' ', '-') + '.json' for n in r.INTERACTIONS]
        for name in names:
            d = {}
            for _, path, *_ in r.BENCHMARKS:
                node = d
                for key in path[:-1]: node = node.setdefault(key, {})
                node[path[-1]] = dict(difference=0., ci95=[-.001, .001])
            (out / name).write_text(json.dumps(d))
        contrasts, interactions = r.classify(out); found = r.outcomes(contrasts, interactions)
        (out / 'readout.json').write_text(json.dumps(dict(contrasts=contrasts, interactions=interactions, outcomes=found)))
        (out / 'readout.md').write_text(r.markdown(contrasts, interactions, found) + '\n')
        return out

    def fake_inputs(self, changed=None):
        def judges(_):
            value={'images':np.asarray([str(i) for i in range(300)]),'counts':np.tile(np.asarray([1,1,3]),(1,300,1))}
            if changed=='judge-pass':value['counts']=np.tile(value['counts'],(2,1,1))
            if changed=='judge-duplicate':value['images'][0]=value['images'][1]
            if changed=='judge-negative':value['counts'][0,0,0]=-1
            return value
        module=types.SimpleNamespace(load_judge_passes=judges)
        def load(p):
            rows = [dict(key=str(i), donor_key=str((i + 1) % 1000), target_tokens=12, content_tokens=10) for i in range(1000)]
            if changed == 'donor' and LABELS[1] in str(p): rows[0]['donor_key'] = 'changed'
            return dict(rows=rows)
        def lines(p):
            p = str(p); n = 256 if 'recap' in p else 7511 if 'sugarcrepe' in p else 1000 if 'imagenet' in p else 9000
            rows = [dict(key=str(i), image_key=str(i % 500), llr_text=1., logp_image=1., correct_no_period=1, label=i % 100) for i in range(n)]
            if LABELS[1] in p:
                if changed == 'key': rows[0]['key'] = 'changed'
                if changed == 'duplicate': rows[0]['key'] = rows[1]['key']
                if changed == 'periodfree' and 'imagenet' in p: rows[0].pop('correct_no_period')
                if changed == 'label' and 'imagenet' in p: rows[0]['label'] = -1
                if changed == 'nonfinite': rows[0]['logp_image'] = float('nan')
            return rows
        with patch.dict('sys.modules', eval_stats=module), patch('validate_compare.load', load), patch('validate_compare.lines', lines), patch('validate_compare.find', lambda p, n: Path(p) / n):
            return check_inputs(self.root)

    def test_exact_resource_shape(self): shape(self.c)
    def test_extra_arm_rejected(self):
        self.c['labels'] = LABELS + ['extra']
        with self.assertRaises(AssertionError): shape(self.c)
    def test_gpu_rejected(self):
        self.c['gpus'] = 1
        with self.assertRaises(AssertionError): shape(self.c)
    def test_unchanged_head_required(self):
        self.c['head'] = '0' * 40
        with self.assertRaises(AssertionError): shape(self.c)
    def test_all_dependencies_pass(self):
        self.dependencies(); self.assertEqual(len(validate_dependencies(self.c)), 7)
    def test_missing_dependency_rejected(self):
        self.dependencies(); self.c['dependencies'].pop(next(iter(self.c['dependencies'])))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)
    def test_changed_dependency_rejected(self):
        self.dependencies(); Path(next(iter(self.c['dependencies']))).write_text('{}')
        with self.assertRaises(AssertionError): validate_dependencies(self.c)
    def test_failed_eval_rejected(self):
        self.dependencies(); self.mutate_dependency(LABELS66[0], 0, 'completion.json', lambda d: d.update(status='failed'))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)
    def test_two_judge_passes_rejected(self):
        self.dependencies(); self.mutate_dependency(LABELS66[0], 1, 'judge-validation.json', lambda d: d.update(passes=2))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)
    def test_incomplete_periodfree_copy_rejected(self):
        self.dependencies(); self.mutate_dependency('eval65', 0, 'evaluation-validation.json', lambda d: d['paths'].pop(LABELS65[0]))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)
    def test_reportable_anchor_miss_does_not_change_science(self):
        self.dependencies(); self.mutate_dependency('eval65', 0, 'evaluation-validation.json', lambda d: d['paths'][LABELS65[0]].update(anchor_status='miss-report-required'))
        validate_dependencies(self.c)
    def test_originals_must_be_preserved(self):
        self.dependencies(); self.mutate_dependency('eval65', 0, 'evaluation-validation.json', lambda d: d['paths'][LABELS65[0]].update(originals_preserved=False))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)
    def test_copy_full_sha_atomic(self):
        m = self.manifest(); local = self.root / 'local'; local.mkdir()
        rows = copy_inputs(self.c, m, local); self.assertEqual(len(rows), 22)
        self.assertFalse(list(local.rglob('*.partial')))
        self.assertTrue(all(sha(local / r['name']) == r['sha256'] for r in rows))
    def test_copy_corruption_preserves_partial(self):
        m = self.manifest(); m['files'][0]['sha256'] = '0' * 64; local = self.root / 'local'; local.mkdir()
        with self.assertRaises(AssertionError): copy_inputs(self.c, m, local)
        self.assertFalse((local / m['files'][0]['name']).exists()); self.assertTrue(list(local.rglob('*.partial')))
    def test_copy_changed_identity_rejected(self):
        m = self.manifest(); m['files'][0]['source_stat'][4] -= 1; local = self.root / 'local'; local.mkdir()
        with self.assertRaises(AssertionError): copy_inputs(self.c, m, local)
    def test_copy_existing_destination_rejected(self):
        m = self.manifest(); local = self.root / 'local'; local.mkdir(); (local / 'partial').write_text('keep')
        with self.assertRaises(AssertionError): copy_inputs(self.c, m, local)
        self.assertEqual((local / 'partial').read_text(), 'keep')
    def test_private_input_rejected_before_copy(self):
        m = self.manifest(); m['files'][0]['name'] += '.private.log'
        with self.assertRaises(AssertionError): validate_manifest(self.c, m)
    def test_all_paired_inputs(self): self.assertEqual(self.fake_inputs()['coco'], 1000)
    def test_more_than_primary_pass_rejected(self):
        with self.assertRaises(AssertionError):self.fake_inputs('judge-pass')
    def test_duplicate_judge_image_rejected(self):
        with self.assertRaises(AssertionError):self.fake_inputs('judge-duplicate')
    def test_negative_judge_count_rejected(self):
        with self.assertRaises(AssertionError):self.fake_inputs('judge-negative')
    def test_old_pass_in_manifest_rejected(self):
        m=self.manifest();m['files'][-1]['name']=m['files'][-1]['name'].replace('/pass-1/','/pass-2/')
        with self.assertRaises(AssertionError):validate_manifest(self.c,m)
    def test_missing_primary_verdict_manifest_rejected(self):
        m=self.manifest();m['files'].pop()
        with self.assertRaises(AssertionError):validate_manifest(self.c,m)

    def test_unpaired_keys_rejected(self):
        with self.assertRaises(AssertionError): self.fake_inputs('key')
    def test_duplicate_keys_rejected(self):
        with self.assertRaises(AssertionError): self.fake_inputs('duplicate')
    def test_unpaired_donors_rejected(self):
        with self.assertRaises(AssertionError): self.fake_inputs('donor')
    def test_missing_periodfree_rejected(self):
        with self.assertRaises(KeyError): self.fake_inputs('periodfree')
    def test_mismatched_labels_rejected(self):
        with self.assertRaises(AssertionError): self.fake_inputs('label')
    def test_nonfinite_inputs_rejected(self):
        with self.assertRaises(AssertionError): self.fake_inputs('nonfinite')
    def test_complete_output(self):
        v = check_outputs(self.outputs(), REPO); self.assertEqual((v['contrasts'], v['interactions'], v['benchmarks']), (13, 3, 15))
    def test_missing_interaction_rejected(self):
        out = self.outputs(); next(out.glob('interaction-*.json')).unlink()
        with self.assertRaises(AssertionError): check_outputs(out, REPO)
    def test_missing_periodfree_output_rejected(self):
        out = self.outputs(); p = next(out.glob('*-vs-*.json')); d = json.loads(p.read_text()); d.pop('imagenet100_zeroshot_no_period'); p.write_text(json.dumps(d))
        with self.assertRaises(AssertionError): check_outputs(out, REPO)
    def test_modified_decision_readout_rejected(self):
        out = self.outputs(); p = out / 'readout.json'; d = json.loads(p.read_text()); d['outcomes'] = ['invented']; p.write_text(json.dumps(d))
        with self.assertRaises(AssertionError): check_outputs(out, REPO)
    def test_modified_markdown_rejected(self):
        out = self.outputs(); (out / 'readout.md').write_text('invented')
        with self.assertRaises(AssertionError): check_outputs(out, REPO)
    def test_nonfinite_output_rejected(self):
        out = self.outputs(); p = next(out.glob('*-vs-*.json')); d = json.loads(p.read_text()); d['pope']['difference'] = float('nan'); p.write_text(json.dumps(d))
        with self.assertRaises(AssertionError): check_outputs(out, REPO)


if __name__ == '__main__': unittest.main()
