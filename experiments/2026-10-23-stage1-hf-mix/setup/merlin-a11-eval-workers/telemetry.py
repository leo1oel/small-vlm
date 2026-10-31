"""Public GPU telemetry only, scoped to the job allocation, no diagnostic workload."""
import datetime,json,os,re,shutil,subprocess,sys,time
from pathlib import Path

def sample(uuids):
 r={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sm_active':None,'sm_source':'unavailable'}
 try:
  x=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
  rows=[]
  for l in x.stdout.splitlines():
   v=[a.strip() for a in l.split(',')]
   if len(v)==6 and v[1] in uuids:rows.append(dict(index=int(v[0]),uuid=v[1],memory_used_mib=float(v[2]),memory_total_mib=float(v[3]),gpu_util_percent=float(v[4]),power_watts=float(v[5])))
  r['gpu']=rows
 except Exception as e:r['gpu_error']=type(e).__name__;rows=[]
 binary=shutil.which('dcgmi')
 if binary and rows:
  try:
   p=subprocess.run([binary,'dmon','-e','1002','-i',str(rows[0]['index']),'-d','1000','-c','2'],capture_output=True,text=True,timeout=12)
   values=[]
   for line in p.stdout.splitlines():
    m=re.match(r'^\s*GPU\s+'+str(rows[0]['index'])+r'\s+([0-9.]+)\s*$',line)
    if m and 0<=float(m.group(1))<=1:values.append(float(m.group(1)))
   if values:r.update(sm_active=values[-1],sm_source='DCGM_FI_PROF_SM_ACTIVE_1002')
   else:r['sm_error']='dcgmi_no_valid_sample';r['dcgmi_exit_code']=p.returncode
  except Exception as e:r['sm_error']=type(e).__name__
 elif not binary:r['sm_error']='dcgmi_unavailable'
 return r

def main():
 out=Path(sys.argv[1]);hw=json.loads(Path(sys.argv[2]).read_text());uuids=set(sys.argv[3:]);assert uuids
 with out.open('x') as f:
  while True:
   f.write(json.dumps(sample(uuids))+'\n');f.flush();time.sleep(30)
if __name__=='__main__':main()
