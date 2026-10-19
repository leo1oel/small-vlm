#!/usr/bin/env python3
"""Create the ten reviewed native manifests; never submits anything."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--repo", default="/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr50-a01")
args = parser.parse_args()
here = Path(__file__).resolve().parent
target = here / "manifests"
target.mkdir(exist_ok=True)
experiment = "2026-10-14-p1a-e11-factorial-0p6b"
for seed in (42, 43):
    for arm in ("n-none", "n-dist", "x-none", "x-dist", "x-sig"):
        attempt = f"{arm}-s{seed}-a01"
        caption = "small_vlm_pr50_" + attempt.replace("-", "_")
        text = f'''# Prepared prequeue only: no training until the reviewed release gate passes.
caption: {caption}
namespace: /user/choiszt.liu
jobType: Evaluation
isContainTiktokData: "no"
complianceUserFilledInData:
  enforcementServiceUserFilledInData:
    trainingFramework: pytorch
    isNotSupportedFileType: NOT_SUPPORT
jobDefVersion:
  name: {caption}
  entrypointMode: FULL_SCRIPT
  lazyDownloadCode: true
  imageMeta:
    imageSource: url
    imageUrl: aliyun-va-hub.byted.org/base/devbox.pytorch2:8697e2e48a19ad3a776df5b94fcf00a9
    imageVid: d8vk90s7ebmldi46dnm0
  resource:
    backend: ARNOLD
    arnoldConfig:
      clusterId: 4
      clusterName: cloudnative-maliva
      groupIds: [430]
      keepMins: 0
      preemptible: false
      roles:
        - name: worker
          num: 1
          gpu: 4
          gpuv: H100-SXM-80GB
          cpu: 32
          memory: 512000
          ports: 10
          queueName: compute-590-aliyun.va-cloudnative-aiazure2-azure.test-guarantee
          schedulingOptions: '{{"__PLATFORM_preemptible":false}}'
      bytenasVolumes:
        - name: tiktok-mm-5
          accessMode: RW
          roles: [worker]
          subPath: /
jobRunParams:
  entrypointFullScript: |
    set -euo pipefail
    export VLM_NATIVE_STARTED_EPOCH=$(date +%s)
    exec timeout --signal=TERM --kill-after=30s 86400s bash {args.repo}/experiments/{experiment}/setup/merlin_campaign.sh
  envsList:
    MERLIN_JOB_INSTANCE_TYPE: Evaluation
    ML_FRAMEWORK: pytorch
    STORAGE_TYPE: ByteNAS
    NVIDIA_DRIVER_CAPABILITIES: compute,utility
    REPO: {json.dumps(args.repo)}
    VLM_CAMPAIGN_ARM: {json.dumps(arm)}
    VLM_CAMPAIGN_SEED: "{seed}"
    VLM_PREPARE_WAIT_SECONDS: "7200"
    VLM_SCRATCH: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed
    VLM_WANDB_MODE: online
    WANDB_MODE: online
'''
        with (target / (attempt + ".yaml")).open("x") as output: output.write(text)
        print(target / (attempt + ".yaml"))
