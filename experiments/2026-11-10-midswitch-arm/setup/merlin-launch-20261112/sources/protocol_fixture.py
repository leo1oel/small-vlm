"""Synthetic CPU callback fixture in the actual worker pipe; no model/optimizer."""
import ast
import hashlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

assert os.environ.get('TQDM_DISABLE') == '1'
assert os.environ.get('VLM_PUBLIC_TRAIN_METRICS') == '1'
from tqdm.auto import tqdm
from public_training_metrics import emit_public_training_metrics

callback_path = Path(importlib.util.find_spec('transformers').origin).parent/'trainer_callback.py'
assert hashlib.sha256(callback_path.read_bytes()).hexdigest() == 'a9703b60f3d585627054ed976eca3dbea69fddcfd4eb01b1cc19bff67bccf00a'
tree = ast.parse(callback_path.read_text())
tree.body = [n for n in tree.body if getattr(n,'name',None)=='ProgressCallback']
scope = {'TrainerCallback':object,'tqdm':tqdm}
exec(compile(tree,str(callback_path),'exec'),scope)
state = SimpleNamespace(is_world_process_zero=True,max_steps=22667,global_step=0,log_history=[])
callback = scope['ProgressCallback'](); callback.on_train_begin(None,state,None)
for step in range(1,5):
    row = dict(loss=11.713272094726562,grad_norm=218.31761169433594,peak_memory_allocated_gib=39.123456789,step=step)
    state.global_step=step; state.log_history.append(row)
    callback.on_step_end(None,state,None); callback.on_log(None,state,None,logs=dict(row))
    emit_public_training_metrics(state)
callback.on_train_end(None,state,None)
