"""The evaluation worker pool (devtools/eval_workers.py), on CPU with spawned processes."""

import os
import time

import pytest
import torch
from eval_workers import ItemPool, backend_switches, portable, prefetch


def make_state(offset: int) -> dict:
    return {"offset": offset, "pid": os.getpid(), "seen": 0}


def add_offset(state: dict, item: int) -> tuple[int, int, int]:
    # Later items finish first, so results arrive out of order.
    time.sleep(0.02 * (item % 3))
    state["seen"] += 1
    return item + state["offset"], state["pid"], state["seen"]


def double(item: int) -> int:
    return 2 * item


def fail_on_three(_state: dict, item: int) -> int:
    if item == 3:
        raise ValueError("item three")
    return item


def math_sdp_only(_state: dict, _item: None) -> dict:
    return backend_switches()


def die(_state: dict, _item: None) -> None:
    os._exit(3)


def test_one_worker_runs_in_this_process_in_order():
    with ItemPool(make_state, (10,), 1) as pool:
        results = list(pool.map(add_offset, range(5)))
    assert [item for item, _ in results] == list(range(5))
    assert [value for _, (value, _, _) in results] == [10, 11, 12, 13, 14]
    assert {pid for _, (_, pid, _) in results} == {os.getpid()}
    # One state across items, as a plain loop would keep it.
    assert [seen for _, (_, _, seen) in results] == [1, 2, 3, 4, 5]


def test_workers_return_every_result_in_item_order():
    with ItemPool(make_state, (100,), 3) as pool:
        workers = {process.pid for process in pool._processes}  # pyright: ignore[reportPrivateUsage]
        first = list(pool.map(add_offset, range(12), double))
        second = list(pool.map(add_offset, [7, 8]))
    assert [item for item, _ in first] == list(range(12))
    assert [value for _, (value, _, _) in first] == [2 * i + 100 for i in range(12)]
    assert os.getpid() not in workers
    assert {pid for _, (_, pid, _) in first} <= workers
    # The workers and their states persist across map calls: no new process serves the
    # second map, and each worker keeps counting from its first-map items. A worker that
    # was still starting while another drained the first map may serve only the second.
    assert {pid for _, (_, pid, _) in second} <= workers
    last_seen: dict[int, int] = {}
    for _, (_, pid, seen) in first:
        last_seen[pid] = max(last_seen.get(pid, 0), seen)
    assert all(seen > last_seen.get(pid, 0) for _, (_, pid, seen) in second)
    assert [value for _, (value, _, _) in second] == [107, 108]


def test_a_worker_error_is_raised_with_its_traceback():
    with pytest.raises(RuntimeError, match="item three"):
        with ItemPool(make_state, (0,), 2) as pool:
            list(pool.map(fail_on_three, range(6)))


def test_a_dead_worker_fails_the_map_instead_of_hanging():
    with pytest.raises(RuntimeError, match="exited"):
        with ItemPool(make_state, (0,), 2) as pool:
            list(pool.map(die, [None, None]))


def test_workers_inherit_the_callers_sdpa_backends():
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        expected = backend_switches()
        with ItemPool(make_state, (0,), 2) as pool:
            ((_, switches),) = pool.map(math_sdp_only, [None])
    assert switches == expected
    assert switches["math_sdp"] and not switches["flash_sdp"]


def test_portable_names_a_script_function_by_its_file():
    assert portable(add_offset) == ("test_eval_workers", "add_offset")


def test_prefetch_keeps_order_and_values():
    assert list(prefetch(double, range(20), depth=3)) == [2 * i for i in range(20)]
    assert list(prefetch(double, [])) == []
