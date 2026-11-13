import hashlib,json,tempfile,unittest
from pathlib import Path
from public_file_receipts import validate_result_files

class ReceiptSchemas(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.files={}
        for n in ('processor_config.json','preprocessor_config.json'):
            b=(n+' synthetic fixture').encode();(self.root/n).write_bytes(b);self.files[n]=hashlib.sha256(b).hexdigest()
        self.processor=dict(status='passed',original_parameters_equal=True,files=self.files)
    def test_processor_mapping_full_sha(self):validate_result_files(self.processor,'processor-validation.json',self.root)
    def test_original_list_full_sha(self):
        n='processor_config.json';validate_result_files(dict(status='passed',files=[dict(path=str(self.root/n),sha256=self.files[n])]),'evaluation-validation.json')
    def test_same_size_corruption_rejected(self):
        n='processor_config.json';p=self.root/n;p.write_bytes(b'x'*p.stat().st_size)
        with self.assertRaises(AssertionError):validate_result_files(self.processor,'processor-validation.json',self.root)
    def test_unknown_processor_name_rejected(self):
        self.processor['files']={'elsewhere':next(iter(self.files.values()))}
        with self.assertRaises(AssertionError):validate_result_files(self.processor,'processor-validation.json',self.root)
    def test_other_mapping_rejected(self):
        with self.assertRaises(AssertionError):validate_result_files(self.processor,'judge-validation.json',self.root)
    def test_parameter_failure_rejected(self):
        self.processor['original_parameters_equal']=False
        with self.assertRaises(AssertionError):validate_result_files(self.processor,'processor-validation.json',self.root)
    def test_failed_receipt_rejected(self):
        self.processor['status']='failed'
        with self.assertRaises(AssertionError):validate_result_files(self.processor,'processor-validation.json',self.root)
if __name__=='__main__':unittest.main()
