"""Metadata-only offline lookup in the fully verified worker-local HF cache."""
import hashlib,json,os,sys
from pathlib import Path

def cache_environment(setup, environ):
    digest=hashlib.sha256((Path(setup)/'models-eval-inputs.json').read_bytes()).hexdigest()
    home=Path('/tmp/small-vlm-inputs')/digest/'hf'
    assert environ['HF_HOME']==environ['VLM_HF_HOME']==str(home)
    assert environ['HF_HUB_CACHE']==environ['HUGGINGFACE_HUB_CACHE']==str(home/'hub')
    assert 'TRANSFORMERS_CACHE' not in environ
    assert environ['HF_HUB_OFFLINE']==environ['TRANSFORMERS_OFFLINE']=='1'
    return home

def main():
    config,setup,out=map(Path,sys.argv[1:]);c=json.loads(config.read_text());home=cache_environment(setup,os.environ)
    from contract_eval import PATHS
    assert [(entry['label'],entry['path']) for entry in c['paths']]==PATHS
    from transformers import AutoConfig
    rows=[]
    for entry in c['paths']:
        manifest=setup/entry['manifest'];digest=hashlib.sha256(manifest.read_bytes()).hexdigest();assert digest==entry['manifest_sha256']
        checkpoint=Path('/tmp/small-vlm-checkpoints')/digest;raw=(checkpoint/'config.json').read_bytes();d=json.loads(raw)
        name=d['hf_name'];assert name=='Qwen/Qwen3-0.6B'
        base=AutoConfig.from_pretrained(name,local_files_only=True,trust_remote_code=True)
        assert base.model_type=='qwen3'
        rows.append(dict(label=entry['label'],path=entry['path'],checkpoint_manifest_sha256=digest,checkpoint_config_sha256=hashlib.sha256(raw).hexdigest(),base_model_type=base.model_type))
    assert len(rows)==6
    with out.open('x') as f:json.dump(dict(status='passed',HF_HOME=str(home),offline=True,model_weight_reads=0,paths=rows),f,indent=2);f.write('\n')
    print(json.dumps(dict(status='passed',configurations=6,offline=True,model_weight_reads=0)))
if __name__=='__main__':main()
