import ast,contextlib,hashlib,io,json,os,sys
from pathlib import Path
from types import SimpleNamespace
from tqdm.auto import tqdm
D=Path(__file__).resolve().parent;R=D
sys.path.insert(0,str(D));from metric_guard import parse_record
sys.path.insert(0,str(D));from public_training_metrics import emit_public_training_metrics
scope={'TrainerCallback':object,'tqdm':tqdm}
tree=ast.parse((D/'pinned-trainer-callback.py').read_text());tree.body=[n for n in tree.body if getattr(n,'name',None)=='ProgressCallback'];exec(compile(tree,'pinned-trainer-callback.py','exec'),scope)
out=io.StringIO();state=SimpleNamespace(is_world_process_zero=True,max_steps=22667,global_step=0,log_history=[])
os.environ['VLM_PUBLIC_TRAIN_METRICS']='1';os.environ['COLUMNS']='4096';os.environ['NO_COLOR']='1';os.environ['TERM']='dumb'
with contextlib.redirect_stdout(out),contextlib.redirect_stderr(out):
 callback=scope['ProgressCallback']();callback.on_train_begin(None,state,None)
 for step in range(1,5):
  row=dict(loss=11.713272094726562,grad_norm=218.31761169433594,peak_memory_allocated_gib=39.123456789,step=step)
  state.global_step=step;state.log_history.append(row)
  callback.on_step_end(None,state,None);callback.on_log(None,state,None,logs=dict(row));emit_public_training_metrics(state)
 callback.on_train_end(None,state,None)
raw=out.getvalue();physical=raw.split('\n');protocol='svlm-public-training-metrics: '
parsed=[parse_record(line) for line in physical];parsed=[x for x in parsed if x is not None]
normalized=[parse_record(line[line.index(protocol):]) for line in physical if protocol in line]
disabled=os.environ.get('TQDM_DISABLE')=='1'
assert len(parsed)==(4 if disabled else 0) and len(normalized)==4
assert normalized==state.log_history
receipt=dict(status='display-fix-passed' if disabled else 'reproduced',pinned_trainer_callback_sha256=hashlib.sha256((D/'pinned-trainer-callback.py').read_bytes()).hexdigest(),tqdm_version='4.67.1',merged_stdout_stderr=True,line_delimiter='LF',expected_records=4,existing_reader_records=len(parsed),protocol_occurrences=raw.count(protocol),protocol_at_line_start=sum(line.startswith(protocol) for line in physical),prefix_normalized_records=len(normalized),exact_numeric_identity=normalized==state.log_history,leading_text_lengths=[line.index(protocol) for line in physical if protocol in line],tqdm_disabled=disabled,private_log_reads=0,gpu_jobs=0,real_training_or_model_imports=0,interpretation='Pinned ProgressCallback redraws a carriage-return progress bar before the hook prints; LF-only splitting presents a non-prefix physical line. This reproduces a sufficient mechanism for observed missing records without reading actual private logs; actual stream prefix remains uninspected.')
(D/('progress-framing-display-fix.json' if disabled else 'progress-framing-reproduction.json')).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
