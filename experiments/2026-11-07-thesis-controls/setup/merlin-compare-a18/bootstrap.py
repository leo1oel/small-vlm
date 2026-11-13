"""Public startup receipts around the unchanged CPU comparison worker."""
import datetime,hashlib,json,os,resource,runpy,sys,traceback
from pathlib import Path

def write(path,value):
 with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())

def execute(config):
 path=Path(config);c=json.loads(path.read_text());package=path.parent.parent;control=Path(c['control'])
 status='failed';exit_code=2
 try:
  assert control.is_dir() and not (control/'worker').exists()
  submission=json.loads((control/'submission.json').read_text())
  assert submission['config_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
  for name in ('bootstrap.py','worker.py'):
   assert hashlib.sha256((package/name).read_bytes()).hexdigest()==c['sources'][name]
  write(control/'bootstrap-start.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=submission['job_id'],config_sha256=submission['config_sha256'],python=sys.version.split()[0],scope='CPU comparison entrypoint'))
  old=list(sys.argv);sys.argv=[str(package/'worker.py'),str(path)]
  try:
   try:runpy.run_path(str(package/'worker.py'),run_name='__main__')
   except SystemExit as error:
    if error.code not in (None,0):raise
  finally:sys.argv=old
  status='passed';exit_code=0
 except BaseException as error:
  write(control/'bootstrap-error-public.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),error_class=type(error).__name__,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(error.__traceback__)]))
 finally:
  write(control/'bootstrap-completion.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status=status,exit_code=exit_code,worker_completion_exists=(control/'worker/completion.json').exists(),scope='bootstrap only; worker result remains authoritative'))
 return exit_code
if __name__=='__main__':
 os.umask(0o077);resource.setrlimit(resource.RLIMIT_CORE,(0,0));sys.dont_write_bytecode=True
 raise SystemExit(execute(sys.argv[1]))
