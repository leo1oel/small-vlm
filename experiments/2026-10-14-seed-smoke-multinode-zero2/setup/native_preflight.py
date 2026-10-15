#!/usr/bin/env python3
"""Native two-node scheduler adapter; upstream hardware/NCCL/STOP logic is unchanged."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

EXPERIMENT = "2026-10-14-seed-smoke-multinode-zero2"
CORE = "5bd49c9c11e7ddb75631396ca6f368d9de871ccc"
RUNTIME_CORE = "54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1"
RUNTIME_SHA = "b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180"
LOCK_SHA = "47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560"
ATTEMPT = "hardware-preflight-a01"
QUEUE = "compute-590-aliyun.va-cloudnative-aiazure2-azure.test-guarantee"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    pending = path.with_name(path.name + ".partial")
    with pending.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.link(pending, path)
    pending.unlink()


def main():
    repo, scratch = Path(os.environ["REPO"]), Path(os.environ["VLM_SCRATCH"])
    setup = repo / "experiments" / EXPERIMENT / "setup"
    root = scratch / "setup" / ATTEMPT
    node = int(os.environ["ARNOLD_ID"])
    if node not in (0, 1) or int(os.environ["ARNOLD_WORKER_NUM"]) != 2:
        raise RuntimeError("the actual Arnold allocation must contain exactly nodes zero and one")
    worker = root / "nodes" / f"node-{node}"
    worker.mkdir(parents=True, exist_ok=False)
    out = scratch / "runs" / EXPERIMENT / ATTEMPT
    deadline = float(os.environ["VLM_ALLOCATION_STARTED_EPOCH"]) + 1800
    phase, code, job, head, error_class = "identity", 2, None, None, None
    subprocess_returncode, timeout_seconds, active = None, None, None
    status, sources = "failed", {}
    os.environ.update(VLM_SMOKE_DIR=str(worker), VLM_WORKER_DIR=str(worker), PREFLIGHT_OUT=str(out))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))

    def check_stop():
        if (root / "STOP").exists() or (scratch / "setup/STOP").exists():
            raise RuntimeError("STOP requested")
        if time.time() >= deadline - 30:
            raise TimeoutError("allocation deadline")

    def terminate():
        nonlocal active
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                active.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait(timeout=5)
        active = None

    def wait_file(path, seconds=900):
        until = min(time.time() + seconds, deadline - 30)
        while not path.is_file():
            check_stop()
            peer = root / "nodes" / f"node-{1-node}" / "completion.json"
            if peer.is_file() and read(peer).get("exit_code") != 0:
                raise RuntimeError("peer node stopped; see its immutable completion")
            if time.time() >= until:
                raise TimeoutError("bounded peer/receipt wait")
            time.sleep(2)

    def run(args, log, seconds, overrides=None, allowed=(0,)):
        nonlocal active, subprocess_returncode, timeout_seconds
        check_stop()
        started = time.time()
        until = min(started + seconds, deadline - 30)
        env = os.environ.copy()
        env.update(overrides or {})
        with (worker / log).open("x") as output:
            active = subprocess.Popen(args, cwd=repo, env=env, stdout=output,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while active.poll() is None:
                    check_stop()
                    if time.time() >= until:
                        timeout_seconds = until - started
                        raise TimeoutError("phase deadline")
                    time.sleep(2)
                result = active.returncode
                if result not in allowed:
                    subprocess_returncode = result
                    raise RuntimeError("subprocess failed")
            finally:
                terminate()
        return result

    try:
        receipt_path = root / "submission.json"
        wait_file(receipt_path, 60)
        receipt = read(receipt_path)
        job = str(receipt.get("job_id", ""))
        if (not re.fullmatch(r"[0-9a-f]{16}", job) or receipt.get("attempt") != ATTEMPT
                or receipt.get("manifest_sha256") != sha(setup / "merlin-preflight.yaml")):
            raise RuntimeError("actual native submission receipt mismatch")
        if os.environ.get("VLM_MERLIN_JOB_ID", job) != job:
            raise RuntimeError("inherited native identity mismatch")
        phase = "git_head"
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=20).strip()
        if receipt.get("launch_commit") != head:
            raise RuntimeError("actual submitted checkout commit mismatch")
        phase = "git_core"
        subprocess.run(["git", "diff", "--quiet", "--exit-code", CORE, "HEAD", "--", ".", ":!experiments",
                        ":!devtools/clusters/merlin.sh", ":!docs/clusters/merlin.md"], cwd=repo, check=True, timeout=30)
        phase = "git_clean"
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo, text=True, timeout=30).strip():
            raise RuntimeError("launch checkout is not clean")
        phase = "approved_identity"
        if not re.search(r"^commit: *[0-9a-f]{40} *$", (repo / "experiments" / EXPERIMENT / "README.md").read_text(), re.M):
            raise RuntimeError("approved revision has not been recorded in the frozen spec")
        if sha(repo / "uv.lock") != LOCK_SHA or os.environ["VLM_RUNTIME_SHA256"] != RUNTIME_SHA:
            raise RuntimeError("approved runtime lock/archive mismatch")
        for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "VLM_NODE_GRES"):
            if os.environ.get(key):
                raise RuntimeError("unexpected inherited rank/GRES metadata")
        if any(key.startswith("SLURM_") and value for key, value in os.environ.items()):
            raise RuntimeError("Slurm environment must not be synthesized for this native job")
        ports = os.environ["METIS_WORKER_0_PORT"].split(",")
        if not ports or any(not re.fullmatch(r"[0-9]+", port) or not 1 <= int(port) <= 65535 for port in ports):
            raise RuntimeError("platform-assigned worker-zero ports unavailable")
        port = int(ports[0])
        os.environ.update(VLM_JOB_ID=job, VLM_MERLIN_JOB_ID=job)
        phase = "known_fault_guard"
        host_ips = subprocess.check_output(["hostname", "-I"], text=True, timeout=10).split()
        if (socket.gethostname().split(".")[0] in {"n124-174-050", "n124-173-212"}
                or set(host_ips) & {"10.124.174.50", "10.124.173.212"}):
            raise RuntimeError("known faulty assigned host/IP")
        # All writable caches are node-local; NAS holds only final evidence/logs.
        local = Path("/tmp/small-vlm-preflight") / job / f"node-{node}"
        for key, child in (("TMPDIR", "tmp"), ("TORCH_EXTENSIONS_DIR", "torch-extensions"),
                           ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                           ("CUDA_CACHE_PATH", "cuda-cache"), ("XDG_CACHE_HOME", "xdg")):
            directory = local / child
            directory.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(directory)
        for path in sorted(setup.iterdir()):
            if path.is_file():
                sources[str(path.relative_to(repo))] = sha(path)
        for name in ("uv.lock", "devtools/campaign_preflight.py", "devtools/check_egress.slurm",
                     "devtools/cluster_env.sh", "devtools/secrets.sh", "devtools/clusters/merlin.sh"):
            sources[name] = sha(repo / name)
        write(worker / "start.json", {"schema": "small-vlm-merlin-hardware-preflight/v1", "job_id": job,
              "native_node_rank": node, "native_nodes": 2, "host": socket.gethostname(), "attempt": ATTEMPT,
              "approved_commit": CORE, "launch_commit": head, "runtime_core": RUNTIME_CORE,
              "runtime_sha256": RUNTIME_SHA, "source_sha256": sources, "assigned_master_port": port,
              "deadline_epoch": deadline, "local_cache_root": str(local), "scheduler": "merlin/arnold"})
        phase = "runtime"
        run(["/usr/bin/python3", str(setup / "runtime_stage.py"), "stage"], "runtime.log", 900,
            {"VLM_APPROVED_COMMIT": RUNTIME_CORE})
        python = str(Path(os.environ["VLM_VENV"]) / "bin/python")
        phase = "hardware"
        hardware_code = run([python, str(setup / "preflight_hardware.py")], "hardware.log", 120, allowed=(0, 2, 3))
        if hardware_code:
            status = "blocked_dependency" if hardware_code == 3 else "failed"
            subprocess_returncode = hardware_code
            raise RuntimeError("assigned hardware or external RDMA dependency is unavailable")
        phase = "peer_identity"
        peer_worker = root / "nodes" / f"node-{1-node}"
        wait_file(peer_worker / "hardware.json")
        wait_file(peer_worker / "start.json")
        hardware = [read(root / "nodes" / f"node-{i}" / "hardware.json") for i in range(2)]
        starts = [read(root / "nodes" / f"node-{i}" / "start.json") for i in range(2)]
        if (any(item.get("status") != "ready" or item.get("job_id") != job or item.get("visible_devices") != 8 for item in hardware)
                or any(item.get("job_id") != job or item.get("launch_commit") != head or item.get("source_sha256") != sources
                       or item.get("assigned_master_port") != port for item in starts)
                or len({item["host"] for item in hardware}) != 2
                or len({item["ipv4_eth0"][0] for item in hardware}) != 2
                or len({gpu["uuid"] for item in hardware for gpu in item["devices"]}) != 16):
            raise RuntimeError("native allocation does not prove two distinct eight-GPU workers")
        master = hardware[0]["ipv4_eth0"][0]
        write(worker / "rendezvous.json", {"job_id": job, "master_ipv4": master, "assigned_port": port,
              "native_node_rank": node, "nodes": 2, "gpus_per_node": 8, "hardware_sha256":
              {str(i): sha(root / "nodes" / f"node-{i}" / "hardware.json") for i in range(2)}})
        phase = "egress"
        run(["bash", str(repo / "devtools/check_egress.slurm")], "egress.log", 300)
        write(worker / "egress-complete.json", {"job_id": job, "sha256": sha(worker / "egress.log")})
        phase = "job_facts"
        if node == 0:
            wait_file(peer_worker / "egress-complete.json", 300)
            out.mkdir(parents=True, exist_ok=False)
            (out / "native-ranks").mkdir()
            # Combine summaries conservatively: each required service must be reachable on both workers.
            lines = []
            for service in ("wandb", "azure-blob", "azure-openai"):
                both = all(re.search(rf"^{service}-egress: reachable$", (root / "nodes" / f"node-{i}" / "egress.log").read_text(), re.M)
                           for i in range(2))
                lines.append(f"{service}-egress: {'reachable' if both else 'unreachable'}")
            (out / "egress.log").write_text("\n".join(lines) + "\n")
            wall, wall_evidence = "", None
            policy = root / "wall-policy.json"
            if policy.is_file():
                fact = read(policy)
                if (fact.get("schema") != "small-vlm-native-wall-policy/v1" or fact.get("status") != "verified"
                        or fact.get("scheduler") != "merlin/arnold" or fact.get("queue") != QUEUE
                        or not isinstance(fact.get("wall_limit"), str) or not fact.get("evidence")):
                    raise RuntimeError("wall policy is not verified authoritative native evidence")
                for item in fact["evidence"]:
                    if not Path(item["path"]).is_absolute() or sha(item["path"]) != item["sha256"]:
                        raise RuntimeError("native wall policy evidence changed")
                wall, wall_evidence = fact["wall_limit"], sha(policy)
            write(out / "native-job.json", {"job_id": job, "scheduler": "merlin/arnold", "queue": QUEUE,
                  "wall_limit": wall or None, "wall_policy_sha256": wall_evidence,
                  "wall_limit_source": "verified native policy" if wall else "unknown; requested timeout is not policy evidence"})
            run([python, str(repo / "devtools/campaign_preflight.py"), "job-facts", str(out), "--scratch", str(scratch),
                 "--egress-log", str(out / "egress.log"), "--wall-limit", wall], "job-facts.log", 60)
            write(out / "native-ready.json", {"job_id": job, "job_facts_sha256": sha(out / "job-facts.json")})
        wait_file(out / "native-ready.json", 360)
        if read(out / "native-ready.json").get("job_id") != job:
            raise RuntimeError("stale shared preflight output")
        if any(sha(repo / name) != value for name, value in sources.items()):
            raise RuntimeError("frozen source changed before collectives")
        phase = "nccl_facts"
        # Static torchrun rendezvous derives global ranks from the two actual Arnold node IDs.
        # torchrun alone sets RANK/WORLD_SIZE/LOCAL_RANK; no Slurm variables are provided.
        run([str(Path(os.environ["VLM_VENV"]) / "bin/torchrun"), "--nnodes=2", "--nproc-per-node=8",
             f"--node-rank={node}", f"--master-addr={master}", f"--master-port={port}",
             "--rdzv-backend=static", f"--rdzv-id={job}", "--max-restarts=0", str(setup / "preflight_rank.py")],
            "nccl.log", 600, {"NCCL_SOCKET_IFNAME": "eth0", "GLOO_SOCKET_IFNAME": "eth0",
                              "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET"})
        write(worker / "collectives-complete.json", {"job_id": job, "exit_code": 0})
        phase = "original_check"
        if node == 0:
            wait_file(peer_worker / "collectives-complete.json", 60)
            ranks = [read(out / "native-ranks" / f"rank-{i}.json") for i in range(16)]
            for i, item in enumerate(ranks):
                assigned = hardware[i // 8]
                uuid = "gpu-" + str(item["gpu_uuid"]).lower().removeprefix("gpu-")
                if (item.get("job_id") != job or item.get("rank") != i or item.get("world_size") != 16
                        or item.get("local_rank") != i % 8 or item.get("local_world_size") != 8
                        or item.get("host") != assigned["host"] or uuid != assigned["devices"][i % 8]["uuid"]):
                    raise RuntimeError("actual rank/assigned GPU evidence mismatch")
            facts = read(out / "preflight.json")
            if (facts.get("nodes") != 2 or facts.get("world_size") != 16 or facts.get("gpus_per_node") != 8
                    or len(facts.get("gpus", [])) != 16 or sorted(facts.get("hosts", [])) != sorted(item["host"] for item in hardware)):
                raise RuntimeError("upstream facts did not observe the native two-by-eight allocation")
            result = run([python, str(repo / "devtools/campaign_preflight.py"), "check", str(out / "preflight.json")],
                         "check.log", 60, allowed=(0, 1))
            write(out / "native-verdict.json", {"schema": "small-vlm-merlin-hardware-preflight-verdict/v1",
                  "job_id": job, "status": "passed" if result == 0 else "stopped", "exit_code": result,
                  "preflight_sha256": sha(out / "preflight.json"), "check_log_sha256": sha(worker / "check.log"),
                  "rank_sha256": {str(i): sha(out / "native-ranks" / f"rank-{i}.json") for i in range(16)}})
        wait_file(out / "native-verdict.json", 120)
        verdict = read(out / "native-verdict.json")
        if verdict.get("job_id") != job or verdict.get("preflight_sha256") != sha(out / "preflight.json"):
            raise RuntimeError("shared verdict identity/hash mismatch")
        status, code = verdict["status"], verdict["exit_code"]
        phase = "completed" if code == 0 else "original_stop"
    except BaseException as error:
        error_class = type(error).__name__
        code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 2
        if isinstance(error, subprocess.CalledProcessError):
            subprocess_returncode = error.returncode
        if isinstance(error, subprocess.TimeoutExpired) and isinstance(error.timeout, (int, float)) and math.isfinite(error.timeout):
            timeout_seconds = error.timeout
        print("native-preflight-failed: " + error_class + " phase=" + phase, flush=True)
    finally:
        terminate()
        result = {"schema": "small-vlm-merlin-hardware-preflight/v1", "scheduler": "merlin/arnold",
                  "job_id": job, "native_node_rank": node, "attempt": ATTEMPT, "status": status,
                  "exit_code": code, "phase": phase, "error_class": error_class,
                  "subprocess_returncode": subprocess_returncode, "timeout_seconds": timeout_seconds,
                  "approved_commit": CORE, "launch_commit": head, "runtime_sha256": RUNTIME_SHA,
                  "source_sha256": sources, "ended_epoch": time.time(),
                  "artifact_sha256": {p.name: sha(p) for p in worker.iterdir() if p.is_file()}}
        write(worker / "completion.json", result)
        print("native-preflight-receipt: " + json.dumps(result, sort_keys=True), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
