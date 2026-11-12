"""Exercise actual frozen eval_smoke staging functions on small CPU bytes."""
import ast
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

D = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as out:
        json.dump(value, out)


class SmokeProcessor(unittest.TestCase):
    def exercise(self, number, repaired, variation=None):
        package = D / number / ('package-a02' if repaired else 'package')
        sys.path.insert(0, str(package))
        self.addCleanup(sys.path.remove, str(package))
        for name in ('checkpoint_stage', 'ranged_copy', 'processor_contract', 'eval_gate', 'contract'):
            sys.modules.pop(name, None)
        stage_module = importlib.import_module('checkpoint_stage')
        original_stage = stage_module.stage
        # The production implementation still checks source identity, full SHA,
        # atomic publication and cache identity. Linux mount checking alone is
        # disabled for this macOS fixture.
        stage_module.stage = lambda path, root, progress=None, check_filesystem=True: original_stage(path, root, progress, False)
        self.addCleanup(setattr, stage_module, 'stage', original_stage)
        processor = importlib.import_module('processor_contract') if repaired else None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cp, work = root / 'source', root / 'worker'
            cp.mkdir(); work.mkdir()
            raw = dict(image_processor_type='RawImageProcessor', patch_size=14, max_patches=256)
            embedded = dict(processor_class='VLMProcessor', image_processor=dict(raw))
            names = ['checkpoint_complete.json', 'config.json', 'generation_config.json', 'model.safetensors',
                     'processor_config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',
                     'trainer_state.json', 'chat_template.jinja']
            for name in names:
                value = raw if name == 'preprocessor_config.json' else embedded if name == 'processor_config.json' else dict(fixture=name)
                write(cp / name, value)
            if variation == 'missing':
                (cp / 'preprocessor_config.json').unlink()
            elif variation == 'mismatch':
                raw['patch_size'] = 16
                (cp / 'preprocessor_config.json').write_text(json.dumps(raw))
            original = {p.name: sha(p) for p in cp.iterdir()}
            cache_paths = []

            def local_stage(path, unused_root, progress=None):
                cache = root / ('cache-' + sha(path))
                cache_paths.append(cache)
                return original_stage(path, cache, progress, False)

            # The worker computes the canonical cache path. Map that path only
            # for this fixture while retaining the original production copier.
            real_path = Path

            def fixture_path(value):
                return root / 'cache-parent' if value == '/tmp/small-vlm-checkpoints' else real_path(value)

            def verify_evaluation(passed, eval_path):
                cached = real_path(passed['checkpoint'])
                manifest = json.loads((work / 'n-midswitch-checkpoint-input.json').read_text())
                self.assertEqual({f['name'] for f in manifest['files']}, set(names))
                self.assertEqual({p.name for p in cached.iterdir()}, set(names) | {'cache-complete.json'})
                if processor:
                    processor.validate(manifest, cached)
                return dict(status='passed', samples=20, self_distill_path=eval_path)

            gate = types.ModuleType('eval_gate')
            gate.validate = verify_evaluation
            sys.modules['eval_gate'] = gate
            node = next(n for n in ast.parse((package / 'worker.py').read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'eval_smoke')
            namespace = dict(Path=fixture_path, CFG=dict(campaign_root=str(root / 'campaign')),
                             WORK=work, REPO=root / 'unused-code', os=os, json=json,
                             sha=sha, write=write, now=lambda:'fixture', append=lambda *a:None,
                             DirLock=lambda *a, **kw:contextlib.nullcontext(), run=lambda *a, **kw:None)
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual-eval-smoke>', 'exec'), namespace)
            result = namespace['eval_smoke']('n-midswitch', cp)
            self.assertEqual(result['status'], 'passed')
            self.assertEqual(original, {p.name: sha(p) for p in cp.iterdir()})
            ready = json.loads((work / 'n-midswitch-checkpoint-local.json').read_text())
            self.assertEqual(len(ready['files']), 10)
            self.assertTrue(ready['full_sha256_verified'])

    def test_old67_omission_is_reproduced(self):
        with self.assertRaises(AssertionError):
            self.exercise('67', False)

    def test_old68_omission_is_reproduced(self):
        with self.assertRaises(AssertionError):
            self.exercise('68', False)

    def test_repaired67_copies_original_ten_files(self):
        self.exercise('67', True)

    def test_repaired68_copies_original_ten_files(self):
        self.exercise('68', True)

    def test_missing_sidecar_fails_before_scoring(self):
        with self.assertRaises(AssertionError):
            self.exercise('67', True, 'missing')

    def test_mismatched_parameters_fail_before_scoring(self):
        with self.assertRaises(AssertionError):
            self.exercise('68', True, 'mismatch')


if __name__ == '__main__':
    unittest.main()
