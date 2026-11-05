"""CPU fixtures only: no credential reads, requests, or scheduler calls."""
import copy,hashlib,importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import judge_recovery_ops as j
class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.setup=self.root/'setup';self.setup.mkdir();self.old=self.root/'old';(self.old/'worker').mkdir(parents=True)
        self.c=dict(kind='judge',gpus=0,pr=94,head='frozen',arm='x-route-priced',step=22667,
            scientific_base='approved',repo='/repo',code_sources={'x':'sha'},captions='/caps',
            caption_gate='/gate',caption_completion='/completion',eval_workers=8,judge_workers=8,
            judge_passes=3,max_new_tokens=2048,checkpoint_manifests=['cp.json'],control=str(self.root/'new'),
            output=str(self.root/'newout'),caption_bindings={'caps':'sha'})
        old=dict(self.c,control=str(self.old),output=str(self.root/'oldout'))
        (self.root/'oldconfig.json').write_text(json.dumps(old));self.c.update(original_config=str(self.root/'oldconfig.json'),original_config_sha256=j.sha(self.root/'oldconfig.json'))
        done=dict(status='failed',exit_code=2,child_exit_code=1,phase='judge',head='frozen')
        (self.old/'worker/completion.json').write_text(json.dumps(done));self.c['original_completion_sha256']=j.sha(self.old/'worker/completion.json')
        rows=[dict(relative='benchmarks/CAPEval/'+n,bytes=1) for n in j.REQUIRED]
        rows += [dict(relative='padding/'+str(i),bytes=1) for i in range(347-len(rows))]
        rows[-1]['bytes']+=125181180-347
        (self.setup/'benchmark-manifest.json').write_text(json.dumps(dict(official_commit=j.OFFICIAL,files=rows,bytes=125181180)))
        self.c['benchmark_manifest_sha256']=j.sha(self.setup/'benchmark-manifest.json')
    def tearDown(self):self.tmp.cleanup()
    def check(self,mut=None,passes=False):
        c=copy.deepcopy(self.c)
        if mut:mut(c)
        with patch.object(j,'validate_base',return_value=True),patch.object(j,'caption_dependency',return_value={'caps':'sha'}):
            if passes:self.assertTrue(j.validate(c,self.setup))
            else:
                with self.assertRaises(AssertionError):j.validate(c,self.setup)
    def test_valid(self):self.check(passes=True)
    def test_gpu_rejected(self):self.check(lambda c:c.update(gpus=1))
    def test_changed_protocol(self):self.check(lambda c:c.update(judge_passes=2))
    def test_changed_caption(self):self.check(lambda c:c.update(captions='/different'))
    def test_changed_code(self):self.check(lambda c:c.update(head='changed'))
    def test_changed_binding(self):self.check(lambda c:c.update(caption_bindings={'caps':'bad'}))
    def test_completion_sha(self):self.check(lambda c:c.update(original_completion_sha256='bad'))
    def test_manifest_sha(self):self.check(lambda c:c.update(benchmark_manifest_sha256='bad'))
    def test_reused_output(self):self.check(lambda c:c.update(output=str(self.root/'oldout')))
    def test_partial_results_rejected(self):
        p=self.root/'oldout/pass-1';p.mkdir(parents=True);(p/'evaluate.jsonl').write_text('{}\n');self.check()
    def test_science_entry_unchanged(self):
        s=(Path(__file__).parent/'judge_recovery_child.py').read_text()
        self.assertIn("for i in [1,2,3]",s);self.assertIn("'--workers','8'",s)
        self.assertNotIn('requests.post',s);self.assertNotIn('--limit',s)
        self.assertIn("importlib.import_module(name)",s)
    def test_public_error_omits_values(self):
        from public_eval_error import sanitized
        try:raise RuntimeError('fake secret payload should never appear')
        except RuntimeError as e:out=json.dumps(sanitized(e))
        self.assertNotIn('fake secret',out);self.assertIn('RuntimeError',out)
if __name__=='__main__':unittest.main()
