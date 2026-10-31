import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import submit
class T(unittest.TestCase):
 def test_consumed_is_not_replayed(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'configs').mkdir();(p/'manifests').mkdir();ctrl=p/'jobs/return-r01';ctrl.mkdir(parents=True)
   c=p/'configs/return-r01.json';c.write_text(json.dumps({'control':str(ctrl)}))
   m={'jobDefVersion':{'resource':{'arnoldConfig':{'roles':[dict(num=1,gpu=0,cpu=8,memory=32000)]}}},'jobRunParams':{'entrypointFullScript':'set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 86400s /usr/bin/python3 '+str(p/'worker.py')+' '+str(c)+'\n'}}
   (p/'manifests/return-r01.yaml').write_text(json.dumps(m))
   with patch('submit.validate'),patch('submit.subprocess.run') as call:
    with self.assertRaises(FileExistsError):submit.submit(c)
    call.assert_not_called()
