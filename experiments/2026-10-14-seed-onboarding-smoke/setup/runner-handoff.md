# Seed continuation record — 2026-10-15 06:26 UTC

Operational state only. No smoke has passed and no training step is claimed yet.

## Active work

- Smoke 1 native allocation `69753752c1ccc42e` submitted06:18UTC, first queued then staging. Immutable `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke1-local-allocation-a01` at `15e974597029204e79750ce188fedec248f78b26`; recorded approval `c668a0fd8e333994df15408f0cf0d13692658f46`, core `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`. Four H100s/32CPU/500GiB, exact four-step precheck then external four-image eval/judge and hash-bound continuation to300steps. Do not edit the frozen checkout. See `smoke1-local-allocation.md` and `smoke1-train.md` for required real evidence and separate continuation checkout.
- PR50 ten independent4GPUjobs submitted06:19:57–06:20:35UTC after explicit operator prequeue authorization. Immutable `small-vlm-launch-pr50-a01` at `a17700a74f879da9e98feab2c40e15369a45d6a1`, recorded approval `e9093bb7608de0bfc606823f13f3ac1d50045199`. All were queued on firstcheck. Subsequent06:30check: six failed identity/source-freeze beforestart.json, four reachedrunningpreparation. PR50retries/releaseareheld underrepeated-failurerule; exactexceptionunavailablebecausemlxlogwebsocketbadhandshake. Currentimmutablechecks passbutdonotproveoriginalworkerspassed. FailureevidenceandreportareonPR50. Actual IDs are in PR50 Run section and `$VLM_SCRATCH/setup/2026-10-14-p1a-e11-factorial-0p6b/*/submission.json`. No releasegate exists: actual training waits Smoke1,Smoke2,required hardware andapproval evidence. Keep5arms×seeds42/43,4GPUs,GA2,8ktokens,22667steps. Native-prequeue.md documents bounded preparation waits and24hdeadline.
- Full canonical training corpus is downloading to `$VLM_SCRATCH/datasets/encoder-recap-clean-v1`; workers copy verifiedfiles to `/tmp/small-vlm-seed-data/encoder-recap-clean-v1`. No HDFS. Initial16workerdownload started06:13:57UTC; actual shortwindowrate~25.8MB/s. Increased actual acquisition to64workers at06:25:36UTC, PID3232069; preserved completed receipts/files. New log `$VLM_SCRATCH/setup/fetch-recap-a02.log`, launchreceipt `fetch-recap-launch-a02.json`. Canonical current-main fetcher/pipeline/hash checks unchanged. Wait verified `download-completion.json` beforelocalstaging; no partialdataset substitution.
- Main clones stay61b51460eb2b46eb62b53c34e41e7900539db9f7. SSH63662, dedicated root `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed`. Never operate other projects' jobs.

## Completed setup and retained inputs

- GPU747b1c2517dfb2fe andegress97a4a8855b841ba6 finished withverifiedreceipts. R535kernel+isolatedCUDA13compat loadedlib580 isexplicitdeviation; fp32/bf16matmul/FlashAttentionpassed. No repeatedGPUbenchmarkneeded.
- Fourparallel64MiBranges measured0.862265647Gbit/s on acomputehost; notthecurrentdownloadhost or sustainedcorpus throughput. OptionalCPUloadera081de37db1fb952 failedWORLD_SIZEinitguard, no validthroughput andno retry; notagateforlocalroute.
- Runtime archive8,320,860,160bytes SHA256b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180, worker `/tmp/small-vlm-seed-runtime`. PinnedQwen/SigLIP2,ARM-E,COCO1000,ReCap256,CAPEvalready onNAS.
- Earlier `small-vlm-launch-train-precheck-a01` and `/tmp/small-vlm-submit-train-precheck-a01.py` are obsolete streaming-only preparations; do not submit.

## Boundaries and next steps

- Known Xid109 faults: n124-174-050/10.124.174.50/GPU-f20547d1-ef13-fcbb-6672-d8c0b52c3818 and n124-173-212/10.124.173.212/GPU-6ed5f78c-48c5-22ee-f058-5a66bc1ba898. Newwrappers refuse thesehosts/IPs/assignedUUIDs; never reset sharedGPU. LarkMerlinbot userauth expired; notificationfeed isNOTconnected yet. Ownjoblogs/progress/checkpoint monitoring isactive.
- PR41 preparation follows originalspec: required one-GPU4stepreplay-smoke, then4GPU300replay andoriginalbandvalidator. No optionalbenchmarks.
- PR50/51 requiredhardware gate needs actualfacts andoriginalSTOPchecker, especiallynative2×8 inter-nodeNCCL; do notsubstituteAzureegress. PR52originaltwo-nodehelperusesSlurm; needpermittednativeequivalent orreportblock, neverfakeSlurmallocation.
- PR51 hasuncommitted --no-evalcorrection; PORTALalso requires --init-state "$BASE" beside --base-init-state "$BASE", preserving1024images/rank512/KVrank128. PR44overlapambiguityalreadyreported.
- Only ownexperiment,registry,merlinprofile/docs edits. PRcomments begin `🤖 seed (runner seed)`. NoLinear,mainpush,merge,exp:approvedlabelchanges,secretsinargv/outputor shapechanges. Samefailuretwice:reportcommand,error,tries thencontinueothers. Keepimmutablelaunches andneverduplicatesubmissionwithunknownoutcome.
- Rawmlxgetmeta containsaccess_token; decodefirstJSONandallowlist. `/tmp/small-vlm-status-batch.py` checks the11submittedjobs safely; `/tmp/small-vlm-native-status.py` checksone.
- Heartbeat `small-vlm-seed` every10minutes continues onlynineapprovedPRs,quietunchanged. Afterallnine evidencedterminalresults,PR40totaltableandstopheartbeat.
