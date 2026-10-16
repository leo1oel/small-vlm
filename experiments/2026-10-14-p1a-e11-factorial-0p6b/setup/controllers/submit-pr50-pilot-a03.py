#!/usr/bin/env python3
"""One reviewed PR50 pilot submission. Never rerun after invocation or unknown outcome."""
import os,json,hashlib,re,subprocess,time
from pathlib import Path
os.umask(0o077)
EXPERIMENT="2026-10-14-p1a-e11-factorial-0p6b"
CORE="0b42da3877cccc7e6d3770793d2fc101b8dbf217"
HEAD='f312b0d3cb4d1d304d0446a31b7d0443719c0906'
BASE=Path("/mnt/bn/tiktok-mm-5/aiic/users/liushuai")
SCRATCH=BASE/"small-vlm-seed"
REPO=BASE/"small-vlm-launch-pr50-a03"
SETUP=REPO/"experiments"/EXPERIMENT/"setup"
ROOT=SCRATCH/"setup"/EXPERIMENT/"a03"
ATTEMPT="identity-smoke-x-dist-s42-a03"
DEST=ROOT/ATTEMPT
MANIFEST=SETUP/"manifests-a03"/(ATTEMPT+".yaml")
LOCAL_HASHES={'evidence/early-formal-20261016.json': 'acdf5eebce2ffef9d0081e32904c9dccf43522800b7b26acb19d3646ce0e6932', 'evidence/reapproval-20261015T1951Z.json': '052b5d57b37babb942baf4c5bb3abdc97a982b54e227d4ab8c14aba9fecef536', 'evidence/source-review-a03.json': 'a20f28053c24aba8a4792ab4a7a0feefa061c3e846867e0b2e2f9b58acec57fe', 'evidence/plan-lock-failure-a02.json': 'a8bcceeb527ad38ea5154be605472816d5e901c0b758e2f7fd7d20d6935c5630', 'evidence/plan-lock-validation-a03.json': '509e45131e5e7a04bb92c14ab6524910b23bbfd18e1f8994a719fc78073a7aa7'}
REVIEW={'schema': 'small-vlm-pr50-source-review/v1', 'status': 'reviewed_not_executed', 'reviewed_at_utc': '2026-10-16T14:04:12.738319+00:00', 'approved_commit': '0b42da3877cccc7e6d3770793d2fc101b8dbf217', 'outside_allowed_paths': [], 'source_sha256': {'native_campaign_a03.py': '505d60f04181cb234ec1cd4abb22bf103f521566a05e5fb6307432070190a915', 'merlin_campaign_a03.sh': '8a44539ff6b912415efd19411ab872bc4205e58b1bcf72063374cb71085e5949', 'launch_smoke_validation.py': 'e3dee333786ba4a6996e61cea8d359b91af1bc7a4fd1277f401ab0e65ff8ddfd', 'runtime_stage.py': '7f75f1cf9ad1b03a80dc6ebbf781aa183c570711551f0bbf63d561d35d123c1b', 'stage_local_dataset.py': '3c2da9c3fa646c30298a36829f5048fd345c200e376774ecf9e1ab960c735912', 'worker_precheck.py': '59609e43a0f508f83fb71f93cca022fb7ac18c02454918450fcce8ecc89832ed'}, 'manifest_sha256': {'identity-smoke-x-dist-s42-a03.yaml': '40d30993a1701116fe68b5fb9244ee944c08292d7fe1e01bf0c3b2ebe25070d3', 'n-dist-s42-a03.yaml': 'ce966325aa2cec42cf0983dfa1707367b405dabf1ce42ad89802113123297bd4', 'n-dist-s43-a03.yaml': '2cb077ad08e6c2d889762ca75bbaa8f1e00fb9f995862abc1e6221ad560383f3', 'n-none-s42-a03.yaml': 'c8c8c7da4d1d14d957665858b11dfe16d3653f1da23b7f4c7371db0d5540a921', 'n-none-s43-a03.yaml': '9ecf9882163b735df747e53689f522a058363c2f1b7b0050057aa95ad2656225', 'x-dist-s43-a03.yaml': '551687dd9651871ec58d5b7fc7c04d05738103bb48919b9c47bdaf0f66df064d', 'x-none-s42-a03.yaml': 'd7841e201fc21180c8e73be752d257c6027329a531927901d17d4d8462c8e830', 'x-none-s43-a03.yaml': '6eeee2c6d440f9e47d1cac68d90fcadae7bbb17bc3372c4fe7804d4298dab630', 'x-sig-s42-a03.yaml': 'e96e4f6e2972291cfc74894382ee8247e09f282ff89d0464d92ccd0b041f362d', 'x-sig-s43-a03.yaml': 'cf373ebf86068d361d051b9d62dea4db31a52cd0f7f639169ce7737161d9dfa4'}, 'unchanged_original_validation_functions': ['digest', 'read', 'expected_captions', 'validate_eval', 'validate_judge'], 'guards': ['global/experiment/attempt STOP', 'exclusive submit receipt; no retries', 'new approved core and runtime lock', 'per-worker hardware and complete local corpus', 'pilot actual four steps each arm plus original four-image eval/judge', 'fresh separate full output; same 22667 horizon and original launcher', 'job-local compiled/temp/stream caches', 'no old-source training or modification'], 'single_pilot_full_arm': 'x-dist-s42', 'remainder_submission_rule': 'actual pilot-ready with all evidence hashes; no allocations waiting for gates', 'change': 'Only attempt/source paths and experiment-local plan serialization change: bounded atomic mkdir with owner token, no stale-lock removal; original campaign plan, trainer and validators unchanged.', 'plan_lock_validation_sha256': '509e45131e5e7a04bb92c14ab6524910b23bbfd18e1f8994a719fc78073a7aa7'}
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
 failed=SCRATCH/"setup"/EXPERIMENT/"a02/identity-smoke-x-dist-s42-a02/worker/completion.json"
 require(sha(failed)=="346183651972da6eb2f4c89a1b1b33be190dafe28ac2cdfc77bc544cc1447942", "original failure receipt changed")
 failed_data=read(failed)
 require(failed_data["job_id"]=="31bba3509d277822" and failed_data["status"]=="failed" and failed_data["phase"]=="launch_smoke_x-dist" and failed_data["child_exit_code"]==1, "retry must follow observed terminal plan-lock failure")
 require(not (failed.parent/"pilot-ready.json").exists(), "a02 unexpectedly passed; no duplicate retry")
 require(read(SETUP/"evidence/plan-lock-validation-a03.json")["status"]=="passed", "plan-lock validation missing")
 require(not (ROOT/"prelaunch-gate.json").exists() and not DEST.exists(),"pilot controller already consumed or ambiguous")
 require(git("rev-parse","HEAD")==HEAD and not git("status","--porcelain","--untracked-files=all"),"new frozen source identity")
 require(not git("diff","--name-only",CORE,"HEAD","--",".",":!experiments",":!devtools/clusters/merlin.sh",":!docs/clusters/merlin.md"),"approved core changed")
 require(sha(REPO/"uv.lock")=="47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560","runtime lock")
 require((SCRATCH/"private/runners-token").stat().st_mode&0o777==0o600,"private token permissions")
 for name,expected in LOCAL_HASHES.items():require(sha(SETUP/name)==expected,"reviewed provenance changed")
 for name,expected in REVIEW["source_sha256"].items():require(sha(SETUP/name)==expected,"reviewed adapter changed")
 for name,expected in REVIEW["manifest_sha256"].items():require(sha(SETUP/"manifests-a03"/name)==expected,"reviewed native shape changed")
 spec=(REPO/"experiments"/EXPERIMENT/"README.md").read_text()
 require(re.search(r"^commit: *"+CORE+r" *$",spec,re.M) and re.search(r"^runner: *seed *$",spec,re.M),"recorded approval")
 approval=read(SETUP/"evidence/reapproval-20261015T1951Z.json")
 require(approval["approved_commit"]==CORE and approval["approval_sync"]["recorded_commit"]==CORE and "exp:approved" in approval["pr"]["labels"],"actual approval evidence")
 for arm in ["n-none","n-dist","x-none","x-dist","x-sig"]:
  for seed in [42,43]:require(not (SCRATCH/"runs"/EXPERIMENT/arm/"0.6b"/f"s{seed}"/"cosine").exists(),"old output exists; do not overwrite")
 require(not (SCRATCH/"runs"/(EXPERIMENT+"-launch-smoke-a03")).exists(),"pilot smoke output exists")
 evidence={}
 for name,rel,expected in [
  ("smoke1","setup/smoke1-train-local-a03/worker/completion.json","09659e58e16bf42f60bb1fbc41a8a78eaa0ba2a0ba16afbc25175794205d8a7e"),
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
 return {"schema":"small-vlm-pr50-a03/v1","status":"ready_for_single_pilot","approved_commit":CORE,"launch_commit":HEAD,"storage_route":"nas-to-node-local","operator_early_formal_authorized":True,"smoke4_complete":False,"evidence":evidence,"published_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"pilot_contract":"identity diagnostic; original four steps per arm; four-image x-dist eval plus one judge pass; validated pilot continues x-dist seed42 full; remaining nine require actual pilot-ready"}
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
