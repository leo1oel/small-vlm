"""Verify both public file-receipt schemas without changing experiment gates."""
from pathlib import Path
import hashlib

def validate_result_files(report, name, checkpoint=None):
    assert report['status']=='passed'
    files=report.get('files', [])
    if name=='processor-validation.json':
        assert report['original_parameters_equal'] is True
        assert isinstance(files,dict) and set(files)=={'processor_config.json','preprocessor_config.json'}
        assert checkpoint is not None
        for relative,digest in files.items():
            assert hashlib.sha256((Path(checkpoint)/relative).read_bytes()).hexdigest()==digest
    else:
        assert isinstance(files,list)
        for item in files:
            assert isinstance(item,dict) and set(item)=={'path','sha256'}
            assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
