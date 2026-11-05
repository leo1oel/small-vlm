"""Publish exception types/frames, never exception messages or private stdout."""
import datetime,json,re,runpy,sys,traceback
from pathlib import Path
def sanitized(error):
 chain=[];seen=set();current=error
 while current is not None and id(current) not in seen:
  seen.add(id(current));entry={'error_class':type(current).__name__,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(current.__traceback__)]}
  # ItemPool forwards a worker traceback through an exception argument. Parse only
  # fixed frame/type syntax in memory; never read a private log or retain messages.
  if isinstance(current,RuntimeError) and current.args and isinstance(current.args[0],str) and current.args[0].startswith('evaluation worker failed:\n'):
   text=current.args[0];entry['worker_frames']=[{'file':Path(m[0]).name,'line':int(m[1]),'function':m[2]} for m in re.findall(r'File "([^"\n]+)", line (\d+), in ([A-Za-z_][A-Za-z0-9_<>]*)',text)]
   types=re.findall(r'^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):',text,re.M)
   if types:entry['worker_error_class']=types[-1]
  chain.append(entry);current=current.__cause__ or current.__context__
 return chain
if __name__=='__main__':
 target=Path(sys.argv[1]);script=sys.argv[2];sys.argv=sys.argv[2:]
 try:runpy.run_path(script,run_name='__main__')
 except BaseException as error:
  if isinstance(error,SystemExit) and error.code in [None,0]:raise
  receipt={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'failed','exceptions':sanitized(error)}
  with target.open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
  raise
