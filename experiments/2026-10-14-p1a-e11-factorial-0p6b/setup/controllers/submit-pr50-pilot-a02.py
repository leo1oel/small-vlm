#!/usr/bin/env python3
"""One reviewed PR50 pilot submission. Never rerun after invocation or unknown outcome."""
import os,json,hashlib,re,subprocess,time
from pathlib import Path
os.umask(0o077)
EXPERIMENT="2026-10-14-p1a-e11-factorial-0p6b"
CORE="0b42da3877cccc7e6d3770793d2fc101b8dbf217"
HEAD="fb3b2ae35aae53f126c5f9efc1674fff3934cb98"
BASE=Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai")
SCRATCH=BASE/"small-vlm-seed"
REPO=BASE/"small-vlm-launch-pr50-a02"
SETUP=REPO/"experiments"/EXPERIMENT/"setup"
ROOT=SCRATCH/"setup"/EXPERIMENT/"a02"
ATTEMPT="identity-smoke-x-dist-s42-a02"
DEST=ROOT/ATTEMPT
MANIFEST=SETUP/"manifests-a02"/(ATTEMPT+".yaml")
LOCAL_HASHES={'evidence/early-formal-20261016.json': 'acdf5eebce2ffef9d0081e32904c9dccf43522800b7b26acb19d3646ce0e6932', 'evidence/reapproval-20261015T1951Z.json': '052b5d57b37babb942baf4c5bb3abdc97a982b54e227d4ab8c14aba9fecef536', 'evidence/source-review-a02.json': '08b42ebda604472bc1efce18e6044a46ffec7f246460c633bddd36fbc1c2d7f2'}
REVIEW={'schema': 'small-vlm-pr50-source-review/v1', 'status': 'reviewed_not_executed', 'reviewed_at_utc': '2026-10-16T12:25:23.380653+00:00', 'approved_commit': '0b42da3877cccc7e6d3770793d2fc101b8dbf217', 'outside_allowed_paths': [], 'source_sha256': {'native_campaign_a02.py': '157db800a60d16767bce53e6b09e048d156996ee59a39dd307ac585fb2b01d5d', 'merlin_campaign_a02.sh': 'c48efdd57801d73a82efaa10082780610400a448985d50168dcbdd1dd7771fca', 'launch_smoke_validation.py': 'e3dee333786ba4a6996e61cea8d359b91af1bc7a4fd1277f401ab0e65ff8ddfd', 'runtime_stage.py': '7f75f1cf9ad1b03a80dc6ebbf781aa183c570711551f0bbf63d561d35d123c1b', 'stage_local_dataset.py': '3c2da9c3fa646c30298a36829f5048fd345c200e376774ecf9e1ab960c735912', 'worker_precheck.py': '59609e43a0f508f83fb71f93cca022fb7ac18c02454918450fcce8ecc89832ed'}, 'manifest_sha256': {'identity-smoke-x-dist-s42-a02.yaml': '36b6eb52d04a3955247953ad1be081cc6bd8886dccf7eae3931326c8acdc6d30', 'n-dist-s42-a02.yaml': '7817fc0317634bbead27d7b8f3fad81bfa699d5919afc75caf4f839f33c68c99', 'n-dist-s43-a02.yaml': 'b1059b92a10d200115a77166ba6519d81537792eb721da1771cb0c5656abeb0d', 'n-none-s42-a02.yaml': '78d02cebb4eed33213a62429b4f128b6ebfeef8dca16213772ddcc1b9baeb3ab', 'n-none-s43-a02.yaml': 'b16ba60d72136c89adad85932b6c12ee7a04fd734f2c8dce3cc091bb3523949c', 'x-dist-s43-a02.yaml': '8ab62846a46550724375b0760fcf550f8b631f50e6c6f746c35c1efa71dc2d70', 'x-none-s42-a02.yaml': 'd3580345fdd70b5a39de76181739b3f2061a3b1a3c6529d4bfd0f57d74f9f435', 'x-none-s43-a02.yaml': '9461a39296648e5e51413f29d378a79e3a4a34d9979f1f30072d88c0494e7362', 'x-sig-s42-a02.yaml': 'bccf88d8711e4dd2ee59ca538a24d447086ffeacda3e5025bc06e705861f91c8', 'x-sig-s43-a02.yaml': '50df4cf3090230c6d324b6610651f1dd04f5a5869a01ce056eb8d928d8d5d17d'}, 'unchanged_original_validation_functions': ['digest', 'read', 'expected_captions', 'validate_eval', 'validate_judge'], 'guards': ['global/experiment/attempt STOP', 'exclusive submit receipt; no retries', 'new approved core and runtime lock', 'per-worker hardware and complete local corpus', 'pilot actual four steps each arm plus original four-image eval/judge', 'fresh separate full output; same 22667 horizon and original launcher', 'job-local compiled/temp/stream caches', 'no old-source training or modification'], 'single_pilot_full_arm': 'x-dist-s42', 'remainder_submission_rule': 'actual pilot-ready with all evidence hashes; no allocations waiting for gates'}
def require(value,label):
 if not value:raise ValueError(label)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for block in iter(lambda:f.read(8<<20),b""):h.update(block)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def create(path,data):
 with path.open("x") as f:json.dump(data,f,indent=2);f.write("\n");f.flush();os.fsync(f.fileno())
def git(*args):return subprocess.check_output(["git","-C",str(REPO),*args],text=True,stderr=subprocess.DEVNULL,timeout=60,env={**os.environ,"GIT_OPTIONAL_LOCKS":"0"}).strip()
def stopped():
 require(not any(p.exists() for p in [SCRATCH/"setup/STOP",ROOT.parent/"STOP",ROOT/"STOP",DEST/"STOP"]),"STOP requested")
def validate():
 stopped()
 require(not (ROOT/"prelaunch-gate.json").exists() and not DEST.exists(),"pilot controller already consumed or ambiguous")
 require(git("rev-parse","HEAD")==HEAD and not git("status","--porcelain","--untracked-files=all"),"new frozen source identity")
 require(not git("diff","--name-only",CORE,"HEAD","--",".",":!experiments",":!devtools/clusters/merlin.sh",":!docs/clusters/merlin.md"),"approved core changed")
 require(sha(REPO/"uv.lock")=="47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560","runtime lock")
 require((SCRATCH/"private/runners-token").stat().st_mode&0o777==0o600,"private token permissions")
 for name,expected in LOCAL_HASHES.items():require(sha(SETUP/name)==expected,"reviewed provenance changed")
 for name,expected in REVIEW["source_sha256"].items():require(sha(SETUP/name)==expected,"reviewed adapter changed")
 for name,expected in REVIEW["manifest_sha256"].items():require(sha(SETUP/"manifests-a02"/name)==expected,"reviewed native shape changed")
 spec=(REPO/"experiments"/EXPERIMENT/"README.md").read_text()
 require(re.search(r"^commit: *"+CORE+r" *$",spec,re.M) and re.search(r"^runner: *seed *$",spec,re.M),"recorded approval")
 approval=read(SETUP/"evidence/reapproval-20261015T1951Z.json")
 require(approval["approved_commit"]==CORE and approval["approval_sync"]["recorded_commit"]==CORE and "exp:approved" in approval["pr"]["labels"],"actual approval evidence")
 for arm in ["n-none","n-dist","x-none","x-dist","x-sig"]:
  for seed in [42,43]:require(not (SCRATCH/"runs"/EXPERIMENT/arm/"0.6b"/f"s{seed}"/"cosine").exists(),"old output exists; do not overwrite")
 require(not (SCRATCH/"runs"/(EXPERIMENT+"-launch-smoke-a02")).exists(),"pilot smoke output exists")
 evidence={}
 for name,rel,expected in [
  ("smoke1","setup/smoke1-train-local-a02/worker/completion.json","09659e58e16bf42f60bb1fbc41a8a78eaa0ba2a0ba16afbc25175794205d8a7e"),
  ("smoke2","setup/smoke2-closeout-a01/completion.json","6b11d200e884f27ef6f8293ece1acdc87626df70f9a5cc5f6995a08a0badbd3b"),
  ("smoke6","setup/smoke6-collect-a01/completion.json","a4f13f8dcffb3645f05751ab64b687db934d36d22d2005434f9bafcc91f48d32")]:
  p=SCRATCH/rel;d=read(p)
  require(sha(p)==expected and d.get("status")=="passed" and d.get("exit_code")==0,"actual completed prerequisite changed: "+name)
  evidence[name]={"path":str(p),"sha256":expected}
 p=SCRATCH/"datasets/encoder-recap-clean-v1/download-completion.json"
 require(sha(p)=="309c5c3ec3313b03d1f2213f8b0d59d6d575cd63ef27d0bbdb4c1ae2224ca694" and read(p)["status"]=="verified","canonical corpus receipt")
 evidence["data"]={"path":str(p),"sha256":sha(p)}
 for name,expected in LOCAL_HASHES.items():evidence[name]={"path":str(SETUP/name),"sha256":expected}
 stopped()
 return {"schema":"small-vlm-pr50-a02/v1","status":"ready_for_single_pilot","approved_commit":CORE,"launch_commit":HEAD,"storage_route":"nas-to-node-local","operator_early_formal_authorized":True,"smoke4_complete":False,"evidence":evidence,"published_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"pilot_contract":"identity diagnostic; original four steps per arm; four-image x-dist eval plus one judge pass; validated pilot continues x-dist seed42 full; remaining nine require actual pilot-ready"}
def main():
 gate=validate()
 ROOT.mkdir(parents=True,exist_ok=True)
 create(ROOT/"prelaunch-gate.json",gate)
 DEST.mkdir()
 command=["/usr/local/bin/mlx","job","submitv2","--path",str(MANIFEST)]
 create(DEST/"submission-attempt.json",{"attempt":ATTEMPT,"launch_commit":HEAD,"approved_commit":CORE,"manifest_sha256":sha(MANIFEST),"gate_sha256":sha(ROOT/"prelaunch-gate.json"),"command":command,"started_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
 try:
  stopped()
  with (DEST/"submission.log").open("xb") as f:
   result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=180);f.flush();os.fsync(f.fileno())
  raw=(DEST/"submission.log").read_text(errors="replace")
  ids=list(dict.fromkeys(re.findall(r"/development/instance/jobs/([0-9a-f]{16})",raw)))
  receipt={"attempt":ATTEMPT,"job_id":ids[0] if len(ids)==1 else None,"job_ids":ids,"launch_commit":HEAD,"approved_commit":CORE,"manifest_sha256":sha(MANIFEST),"gate_sha256":sha(ROOT/"prelaunch-gate.json"),"exit_code":result.returncode,"status":"submitted" if result.returncode==0 and len(ids)==1 else "failed_or_ambiguous","submitted_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
  create(DEST/"submission.json",receipt)
 except Exception as error:
  create(DEST/"submission-error.json",{"error_class":type(error).__name__,"outcome":"unknown; inspect platform and receipts; never rerun this controller"})
  raise SystemExit("submission outcome unknown") from None
 print(json.dumps(receipt),flush=True)
 require(receipt["status"]=="submitted","failed or ambiguous submission")
if __name__=="__main__":main()
