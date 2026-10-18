"""The campaign preflight stops when the cluster differs from the plan's assumptions."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from campaign_preflight import _wall_hours, check, job_facts, report
from worker_preflight import DIRECTORIES

DEVTOOLS = Path(__file__).resolve().parents[1] / "devtools"


def _facts(**changes):
    facts = {
        "gpus": [
            {"host": f"n{i // 8}", "name": "NVIDIA H200", "memory_gib": 139.8} for i in range(16)
        ],
        "gpus_per_node": 8,
        "nodes": 2,
        "world_size": 16,
        "allreduce_busbw_gbps": 180.0,
        "intranode_busbw_gbps": 400.0,
        "fabric": "mlx5_0",
        "wall_limit": "1-00:00:00",
        "egress": {"wandb": "reachable", "azure-blob": "reachable", "azure-openai": "reachable"},
        "scratch": "/scratch",
        "scratch_free_tib": 40.0,
        "torch": "2.14.1+cu130",
        "cuda": "13.0",
    }
    facts.update(changes)
    return facts


def _failed(facts):
    return {result.name for result in check(facts) if not result.ok}


def test_planned_cluster_passes(capsys):
    assert _failed(_facts()) == set()
    assert report(check(_facts())) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "campaign-preflight: ok"


@pytest.mark.parametrize(
    "changes,name",
    [
        (
            {"gpus": [{"host": "n0", "name": "NVIDIA A100-SXM4-40GB", "memory_gib": 39.4}]},
            "gpu memory",
        ),
        ({"gpus_per_node": 4}, "gpus per node"),
        ({"allreduce_busbw_gbps": 1.1}, "16-GPU interconnect"),
        ({"nodes": 1, "allreduce_busbw_gbps": None}, "16-GPU interconnect"),
        ({"wall_limit": "12:00:00"}, "wall limit"),
        ({"wall_limit": None}, "wall limit"),
        (
            {"egress": {"azure-blob": "unreachable", "azure-openai": "reachable"}},
            "azure-blob egress",
        ),
        ({"egress": {"azure-blob": "reachable"}}, "azure-openai egress"),
        ({"scratch_free_tib": 0.4}, "scratch"),
        ({"torch": "2.12.0+cu128", "cuda": "12.8"}, "software stack"),
    ],
)
def test_each_assumption_stops_the_campaign(changes, name, capsys):
    assert _failed(_facts(**changes)) == {name}
    assert report(check(_facts(**changes))) == 1
    assert "campaign-preflight: STOP (1 assumptions" in capsys.readouterr().out


def test_wall_hours_reads_slurm_limits():
    assert _wall_hours("1-00:00:00") == 24
    assert _wall_hours("24:00:00") == 24
    assert _wall_hours("2-12:30:00") == 60.5
    assert _wall_hours("90") == 1.5  # minutes alone
    assert _wall_hours("UNLIMITED") == float("inf")
    assert _wall_hours("") is None and _wall_hours("soon") is None


def test_job_facts_reads_the_egress_summary_and_node_gres(tmp_path, monkeypatch):
    log = tmp_path / "egress.log"
    log.write_text(
        "api.wandb.ai -> HTTP 200\nwandb-egress: reachable\n"
        "azure-blob-egress: unreachable\nazure-openai-egress: skipped (no AZURE_OPENAI_ENDPOINT)\n"
    )
    monkeypatch.setenv("VLM_NODE_GRES", "gpu:h200:8(S:0-1)")
    for name in DIRECTORIES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MSC_CACHE_DIR", str(tmp_path / "msc"))
    job_facts(tmp_path / "out", str(tmp_path), log, "1-00:00:00")
    facts = json.loads((tmp_path / "out/job-facts.json").read_text())
    assert facts["egress"] == {
        "wandb": "reachable",
        "azure-blob": "unreachable",
        "azure-openai": "skipped",
    }
    assert facts["node_gpus"] == 8 and facts["wall_limit"] == "1-00:00:00"
    assert facts["scratch_free_tib"] >= 0
    assert (
        list(facts["worker_fs"]) == ["MSC_CACHE_DIR"] and facts["worker_fs"]["MSC_CACHE_DIR"]["ok"]
    )


def _torchrun(env):
    script = f'source "{DEVTOOLS}/torchrun_slurm.sh"; vlm_torchrun 8 prog.py --flag'
    return subprocess.run(
        ["bash", "-c", script],
        env={"PATH": os.environ["PATH"], "VLM_TORCHRUN_DRY": "1", **env},
        capture_output=True,
        text=True,
        check=True,
    ).stderr


def test_torchrun_is_standalone_on_one_node():
    line = _torchrun({})
    assert "torchrun --standalone --nnodes=1 --nproc_per_node=8 prog.py --flag" in line
    assert "srun" not in line


def test_torchrun_rendezvouses_across_the_nodes_of_a_slice(tmp_path):
    # scontrol is stubbed: it names the job's nodes.
    (tmp_path / "scontrol").write_text("#!/bin/sh\nprintf 'g007\\ng008\\n'\n")
    (tmp_path / "scontrol").chmod(0o755)
    line = _torchrun(
        {
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "SLURM_JOB_NUM_NODES": "2",
            "SLURM_JOB_NODELIST": "g[007-008]",
            "SLURM_JOB_ID": "123456",
            "SLURM_CPUS_PER_TASK": "64",
        }
    )
    assert "srun --nodes=2 --ntasks-per-node=1 --kill-on-bad-exit=1 torchrun --nnodes=2" in line
    assert "--nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=g007:23456" in line
    assert "--rdzv_id=123456 prog.py --flag" in line
