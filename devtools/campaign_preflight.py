"""Check a cluster against the hardware the training campaign was planned for.

The campaign's budgets and slice shapes (docs/campaign-training.md) assume the
cluster facts of the design report's section 5.2. An external runner confirms them
with one 16-GPU job before Phase 1a, and stops when any does not hold, because then
the slice shapes, the ZeRO stage or the budget would have to change first:

  devtools/campaign.py preflight          # submits devtools/campaign_preflight.slurm

Inside that job every rank runs `facts` (its GPU, an all-reduce over the whole slice
and over its own node), rank 0 writes them with the job's scheduler, egress and scratch
facts to <out>/preflight.json, and `check` compares them with ASSUMPTIONS, printing
one line per assumption (with the worker filesystem probe of devtools/worker_preflight.py)
and ending with `campaign-preflight: ok` or
`campaign-preflight: STOP (<n> assumptions do not hold)`, with exit status 1.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from worker_preflight import probe_environment

GIB = 1024**3

# Section 5.2 of the design report: what the plan assumes about the external cluster.
ASSUMPTIONS: dict[str, Any] = {
    # H100/H200 class: an 80 GB card reports about 79.2 GiB to torch.
    "min_gpu_memory_gib": 75.0,
    # 4- and 8-GPU slices stay inside one node; only 16-GPU slices cross nodes.
    "min_gpus_per_node": 8,
    # InfiniBand or RoCE between the two nodes of a 16-GPU slice; 1-10 GbE Ethernet
    # gives well under 2 GB/s of all-reduce bus bandwidth.
    "min_internode_busbw_gbps": 10.0,
    # A run of a size's slice resumes across jobs, but each job needs at least a day.
    "min_wall_hours": 24.0,
    "min_scratch_free_tib": 1.0,
    # Streaming data and returning checkpoints (Azure blob), and the CAPEval judge.
    "required_egress": ("azure-blob", "azure-openai"),
    "torch": "2.14.1",
    "cuda": "13.0",
}


@dataclass
class Result:
    name: str
    ok: bool
    detail: str


def _wall_hours(limit: str | None) -> float | None:
    """Hours in a Slurm time limit such as 1-00:00:00, 24:00:00 or UNLIMITED."""
    if not limit:
        return None
    if limit.upper() in {"UNLIMITED", "INFINITE"}:
        return float("inf")
    match = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", limit)
    if not match:
        return None
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    if match.group(3) is None:  # "MM" alone is minutes in Slurm
        hours, minutes = 0, hours
    return days * 24 + hours + minutes / 60 + seconds / 3600


def check(facts: dict[str, Any], assumptions: dict[str, Any] = ASSUMPTIONS) -> list[Result]:
    """Compare gathered facts with the plan's assumptions, one result per assumption."""
    results = []
    gpus = facts.get("gpus") or []
    memory = min((gpu["memory_gib"] for gpu in gpus), default=0.0)
    names = sorted({gpu["name"] for gpu in gpus})
    results.append(
        Result(
            "gpu memory",
            memory >= assumptions["min_gpu_memory_gib"],
            f"{', '.join(names) or 'no GPU'}: {memory:.1f} GiB per GPU "
            f"(plan: >= {assumptions['min_gpu_memory_gib']} GiB)",
        )
    )
    per_node = facts.get("gpus_per_node") or 0
    results.append(
        Result(
            "gpus per node",
            per_node >= assumptions["min_gpus_per_node"],
            f"{per_node} (plan: >= {assumptions['min_gpus_per_node']}, so 4- and 8-GPU slices stay in a node)",
        )
    )
    nodes = facts.get("nodes") or 1
    internode = facts.get("allreduce_busbw_gbps")
    if nodes < 2:
        results.append(
            Result("16-GPU interconnect", False, "the check ran on one node; submit it on 2 nodes")
        )
    else:
        results.append(
            Result(
                "16-GPU interconnect",
                internode is not None and internode >= assumptions["min_internode_busbw_gbps"],
                f"all-reduce bus bandwidth over {facts.get('world_size')} ranks on {nodes} nodes: "
                f"{internode if internode is not None else 'n/a'} GB/s, within one node "
                f"{facts.get('intranode_busbw_gbps', 'n/a')} GB/s; fabric {facts.get('fabric') or 'none found'} "
                f"(plan: >= {assumptions['min_internode_busbw_gbps']} GB/s)",
            )
        )
    wall = _wall_hours(facts.get("wall_limit"))
    results.append(
        Result(
            "wall limit",
            wall is not None and wall >= assumptions["min_wall_hours"],
            f"{facts.get('wall_limit') or 'unknown'} (plan: >= {assumptions['min_wall_hours']:g} h per job)",
        )
    )
    egress = facts.get("egress") or {}
    for service in assumptions["required_egress"]:
        state = egress.get(service, "not measured")
        results.append(
            Result(f"{service} egress", state == "reachable", f"{state} from the compute nodes")
        )
    free = facts.get("scratch_free_tib")
    results.append(
        Result(
            "scratch",
            free is not None and free >= assumptions["min_scratch_free_tib"],
            f"{free if free is not None else 'unknown'} TiB free under {facts.get('scratch')} "
            f"(plan: >= {assumptions['min_scratch_free_tib']} TiB)",
        )
    )
    torch_version = str(facts.get("torch") or "")
    results.append(
        Result(
            "software stack",
            torch_version.startswith(assumptions["torch"])
            and str(facts.get("cuda")) == assumptions["cuda"],
            f"torch {torch_version or '?'} cuda {facts.get('cuda')} "
            f"(plan: torch {assumptions['torch']}, cuda {assumptions['cuda']})",
        )
    )
    if "worker_fs" in facts:
        # Probed on the worker: a login-node probe misses worker NAS without flock or exec.
        bad = sorted(name for name, entry in facts["worker_fs"].items() if not entry.get("ok"))
        results.append(
            Result(
                "worker filesystem",
                not bad,
                f"{', '.join(bad)} cannot hold what the job writes there "
                "(devtools/worker_preflight.py)"
                if bad
                else f"{len(facts['worker_fs'])} directories hold locks and compiled helpers",
            )
        )
    return results


def report(results: list[Result]) -> int:
    for result in results:
        print(f"{'ok  ' if result.ok else 'STOP'} {result.name}: {result.detail}")
    failed = [result for result in results if not result.ok]
    if failed:
        print(f"campaign-preflight: STOP ({len(failed)} assumptions do not hold)")
        return 1
    print("campaign-preflight: ok")
    return 0


def _busbw(group: Any, numel: int, iters: int) -> float:
    """NCCL all-reduce bus bandwidth in GB/s, as nccl-tests reports it."""
    import torch
    import torch.distributed as dist

    size = dist.get_world_size(group)
    tensor = torch.ones(numel, dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        dist.all_reduce(tensor, group=group)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(tensor, group=group)
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / iters
    algbw = tensor.numel() * tensor.element_size() / seconds / 1e9
    return round(algbw * 2 * (size - 1) / size, 2)


def gather_facts(out: Path, numel: int = 256 * 1024 * 1024, iters: int = 10) -> None:
    """Run under torchrun on every rank of the slice; rank 0 writes the facts."""
    import torch
    import torch.distributed as dist

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    props = torch.cuda.get_device_properties(local_rank)
    mine = {
        "host": os.uname().nodename,
        "name": props.name,
        "memory_gib": round(props.total_memory / GIB, 1),
        "visible": torch.cuda.device_count(),
    }
    gpus: list[Any] = [None] * world
    dist.all_gather_object(gpus, mine)
    # One group per node for the intra-node figure (ranks are node-contiguous).
    node_groups = [
        dist.new_group(list(range(start, start + local_world)))
        for start in range(0, world, local_world)
    ]
    intranode = _busbw(node_groups[rank // local_world], numel, iters)
    internode = _busbw(None, numel, iters) if world > local_world else None
    dist.barrier()
    if rank == 0:
        facts = json.loads((out / "job-facts.json").read_text())
        hosts = sorted({gpu["host"] for gpu in gpus})
        facts.update(
            {
                "gpus": gpus,
                "nodes": len(hosts),
                "hosts": hosts,
                "world_size": world,
                # What a node offers, not what this job asked for.
                "gpus_per_node": facts.get("node_gpus") or max(gpu["visible"] for gpu in gpus),
                "intranode_busbw_gbps": intranode,
                "allreduce_busbw_gbps": internode,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            }
        )
        (out / "preflight.json").write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n")
    dist.destroy_process_group()


def job_facts(out: Path, scratch: str, egress_log: Path | None, wall_limit: str | None) -> None:
    """The facts that need no GPU, gathered once by the batch step."""
    egress = {}
    if egress_log is not None and egress_log.is_file():
        for line in egress_log.read_text().splitlines():
            match = re.fullmatch(r"(\S+)-egress: (\w+).*", line.strip())
            if match:
                egress[match.group(1)] = match.group(2)
    fabric = []
    infiniband = Path("/sys/class/infiniband")
    if infiniband.is_dir():
        fabric = sorted(path.name for path in infiniband.iterdir())
    usage = shutil.disk_usage(scratch)
    node_gpus = None
    gres = os.environ.get("VLM_NODE_GRES", "")
    match = re.search(r"gpu(?::[^:(,]+)?:(\d+)", gres)
    if match:
        node_gpus = int(match.group(1))
    facts = {
        "cluster": os.environ.get("VLM_CLUSTER"),
        "job": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "wall_limit": wall_limit,
        "egress": egress,
        "fabric": ",".join(fabric),
        "scratch": scratch,
        "scratch_free_tib": round(usage.free / 1024**4, 2),
        "scratch_total_tib": round(usage.total / 1024**4, 2),
        "node_gpus": node_gpus,
        "worker_fs": probe_environment(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "job-facts.json").write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("job-facts", help="scheduler, egress and scratch facts (batch step)")
    p.add_argument("out", type=Path)
    p.add_argument("--scratch", required=True)
    p.add_argument("--egress-log", type=Path)
    p.add_argument("--wall-limit")
    p = sub.add_parser("facts", help="GPU and all-reduce facts (every rank, under torchrun)")
    p.add_argument("out", type=Path)
    p.add_argument("--numel", type=int, default=256 * 1024 * 1024)
    p = sub.add_parser("check", help="compare preflight.json with the plan's assumptions")
    p.add_argument("facts", type=Path)
    args = parser.parse_args(argv)
    if args.command == "job-facts":
        job_facts(args.out, args.scratch, args.egress_log, args.wall_limit)
        return 0
    if args.command == "facts":
        gather_facts(args.out, args.numel)
        return 0
    return report(check(json.loads(args.facts.read_text())))


if __name__ == "__main__":
    sys.exit(main())
