"""Observe exceptions at production; never reads a subprocess log or emits values."""
import datetime
import json
import os
from pathlib import Path
import re
import runpy
import sys
import traceback

def event(exc):
    # ItemPool transports worker tracebacks inside RuntimeError. Export only their
    # frame coordinates and exception class tokens, never messages or locals.
    frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(exc.__traceback__)]
    text=str(exc)
    for file,line,fn in re.findall(r'File "([^"\n]+)", line (\d+), in ([A-Za-z0-9_<>]+)',text):
        frames.append(dict(file=Path(file).name,line=int(line),function=fn))
    classes=re.findall(r'^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):?',text,re.M)
    return dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),error_class=type(exc).__name__,nested_error_classes=classes,frames=frames)

def main():
    args=sys.argv[1:]
    while args and args[0] in ['-u','-B']:args=args[1:]
    try:
        if args[0]=='-c':
            sys.argv=['-c',*args[2:]]
            exec(compile(args[1],'<string>','exec'),{'__name__':'__main__','__builtins__':__builtins__})
        elif args[0]=='-m':
            sys.argv=[args[1],*args[2:]];runpy.run_module(args[1],run_name='__main__',alter_sys=True)
        else:
            script=args[0];sys.argv=[script,*args[1:]];runpy.run_path(script,run_name='__main__')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and exc.code in (None,0):raise
        path=os.environ.get('VLM_PUBLIC_EXCEPTION_FILE')
        if path:
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
            try:os.write(fd,(json.dumps(event(exc))+'\n').encode())
            finally:os.close(fd)
        raise

if __name__=='__main__':main()
