import copy, hashlib, io, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from archive_return import HEAD, ID, return_snapshot, sha
from test_archive_return import archive
import tarfile

class Blob:
    def __init__(self, name, data=None): self.name=name;self.data=data;self.url='https://example.invalid/data/'+name+'?sig=must-not-appear'
    def exists(self): return self.data is not None
    def get_blob_properties(self): return SimpleNamespace(size=len(self.data))
    def download_blob(self,max_concurrency=1): return SimpleNamespace(readall=lambda:self.data)
class Container:
    def __init__(self): self.blobs={}
    def get_blob_client(self,name): return self.blobs.setdefault(name,Blob(name))
class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.container=Container();self.calls=[]
        name='experiments/'+ID+'/results/verdicts.jsonl';data=b'{}\n'
        manifest=dict(scientific_commit=HEAD,experiment=ID,source_commit='status-commit',scope='fixture',files=[dict(path=name,bytes=len(data),sha256=sha(data))])
        mb=json.dumps(manifest).encode();ab=archive([(name,data,tarfile.REGTYPE)])
        (self.root/'MANIFEST.json').write_bytes(mb);(self.root/'experiment-records.tar.gz').write_bytes(ab)
        self.cfg=dict(manifest_sha256=sha(mb),archive_sha256=sha(ab),azure_prefix='yiming/small-vlm/runs/seed/'+ID+'/artifact-returns/closeout-a05')
    def tearDown(self): self.temp.cleanup()
    def upload(self,c,p,n):
        self.calls.append(n);b=p.read_bytes();c.get_blob_client(n).data=b
        return dict(blob=n,bytes=len(b),sha256=sha(b))
    def read(self,b): return sha(b.data)
    def run_return(self): return return_snapshot(self.container,self.root,self.cfg,self.upload,self.read)
    def test_upload_full_readback_and_no_secret_url(self):
        r=self.run_return();self.assertEqual(len(self.calls),2);self.assertTrue(r['archive_reopen']['per_member_sha256_verified'])
        self.assertNotIn('must-not-appear',json.dumps(r));self.assertTrue(all(x['full_remote_sha_readback'] for x in r['objects']))
    def test_existing_verified_objects_reused_without_upload(self):
        self.run_return();self.calls.clear();r=self.run_return();self.assertEqual(self.calls,[]);self.assertTrue(all(x['reused'] for x in r['objects']))
    def test_different_remote_object_stops_without_overwrite(self):
        b=self.container.get_blob_client(self.cfg['azure_prefix']+'/experiment-records.tar.gz');b.data=b'x'
        with self.assertRaises(AssertionError): self.run_return()
        self.assertEqual(self.calls,[]);self.assertEqual(b.data,b'x')
    def test_corrupt_readback_rejected(self):
        def bad(c,p,n):
            r=self.upload(c,p,n);c.get_blob_client(n).data=b'x'*r['bytes'];return r
        with self.assertRaises(AssertionError): return_snapshot(self.container,self.root,self.cfg,bad,self.read)
    def test_config_scope_rejected(self):
        self.cfg['azure_prefix']='wrong-scope'
        with self.assertRaises(AssertionError): self.run_return()
        self.assertEqual(self.calls,[])
if __name__=='__main__': unittest.main()
