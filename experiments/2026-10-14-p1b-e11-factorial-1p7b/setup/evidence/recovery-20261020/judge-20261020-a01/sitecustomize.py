"""Exception types/frames only: never serialize exception messages or locals."""
import datetime
import json
import os
from pathlib import Path
import sys
import traceback

original_hook = sys.excepthook


def public_hook(typ, value, tb):
    directory = os.environ.get("SMALL_VLM_PUBLIC_ERROR_DIR")
    if directory:
        frames = [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                  for f in traceback.extract_tb(tb)]
        receipt = {"at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   "error_class": typ.__name__, "errno": getattr(value, "errno", None),
                   "frames": frames, "messages_included": False}
        try:
            with (Path(directory) / ("child-error-%d.json" % os.getpid())).open("x") as out:
                json.dump(receipt, out, indent=2)
        except Exception:
            pass
    original_hook(typ, value, tb)


sys.excepthook = public_hook
