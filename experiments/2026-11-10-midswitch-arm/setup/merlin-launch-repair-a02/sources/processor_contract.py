"""Validate the original RawImageProcessor sidecar; no Torch/model import."""
import hashlib,json
from pathlib import Path
REQUIRED={'checkpoint_complete.json','config.json','generation_config.json','model.safetensors','processor_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','trainer_state.json','chat_template.jinja'}
def validate(manifest,root):
 files={f['name']:f for f in manifest['files']};assert len(files)==len(manifest['files']) and set(files)==REQUIRED,'checkpoint file set mismatch'
 values={}
 for n in ['processor_config.json','preprocessor_config.json']:
  b=(Path(root)/n).read_bytes();f=files[n]
  assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'],'processor sidecar identity mismatch'
  values[n]=json.loads(b)
 raw=values['preprocessor_config.json'];embedded=values['processor_config.json']
 assert raw['image_processor_type']=='RawImageProcessor' and embedded['processor_class']=='VLMProcessor'
 assert raw==embedded['image_processor'],'processor parameters differ'
 return dict(status='passed',files={n:files[n]['sha256'] for n in values},original_parameters_equal=True)
