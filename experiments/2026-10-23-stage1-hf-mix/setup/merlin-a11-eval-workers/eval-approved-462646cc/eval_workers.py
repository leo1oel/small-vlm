"""Run an evaluation's per-item work in several processes that share one GPU.

The tier-A measurements score one item at a time with a small model, so one process
keeps the GPU busy only while Python launches its kernels: a CPU-bound loop at a few
percent GPU utilization. `ItemPool` runs the same per-item function in `workers`
processes, each with its own copy of the model, and yields the results in item order,
so each item still runs alone through the same kernels as in a single process (greedy
captions stay token-identical) while the processes take turns on the GPU.

  pool = ItemPool(setup, (checkpoint,), workers)    # setup(*args) -> per-process state
  for item, result in pool.map(work, items):        # work(state, item) -> picklable result
      ...                                           # in item order
  pool.close()

With one worker everything runs in the calling process, exactly as before the pool
existed. Otherwise every worker calls `setup` once and keeps its state across `map`
calls, workers take the next item as they free up, and the caller buffers results that
arrive ahead of their turn. Each worker runs with its share of OMP_NUM_THREADS and copies
the caller's global backend switches (SDPA backends, TF32, matmul precision) before
`setup`, so a context such as `sdpa_kernel(MATH)` around the caller still applies to
every worker. An exception in a worker re-raises in the caller with the worker's
traceback; a worker that dies without one (for example killed for memory) fails the run
instead of hanging it.

`default_workers()` reads VLM_EVAL_WORKERS (eval_tier_a.slurm sets it from the job's
CPUs and the GPU's memory), else 1.
"""

from __future__ import annotations

import importlib
import multiprocessing
import os
import queue
import sys
import traceback
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")
_POLL_SECONDS = 5.0


def default_workers() -> int:
    """VLM_EVAL_WORKERS, else 1."""
    return max(1, int(os.environ.get("VLM_EVAL_WORKERS", "1") or 1))


def backend_switches() -> dict[str, Any]:
    """The process-global torch switches that change kernels or their numerics."""
    import torch

    cuda = torch.backends.cuda
    return {
        "flash_sdp": cuda.flash_sdp_enabled(),
        "mem_efficient_sdp": cuda.mem_efficient_sdp_enabled(),
        "math_sdp": cuda.math_sdp_enabled(),
        "cudnn_sdp": cuda.cudnn_sdp_enabled(),
        "matmul_tf32": cuda.matmul.allow_tf32,
        "matmul_bf16_reduced": cuda.matmul.allow_bf16_reduced_precision_reduction,
        "matmul_fp16_reduced": cuda.matmul.allow_fp16_reduced_precision_reduction,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def apply_backend_switches(switches: dict[str, Any]) -> None:
    import torch

    cuda = torch.backends.cuda
    cuda.enable_flash_sdp(switches["flash_sdp"])
    cuda.enable_mem_efficient_sdp(switches["mem_efficient_sdp"])
    cuda.enable_math_sdp(switches["math_sdp"])
    cuda.enable_cudnn_sdp(switches["cudnn_sdp"])
    cuda.matmul.allow_tf32 = switches["matmul_tf32"]
    cuda.matmul.allow_bf16_reduced_precision_reduction = switches["matmul_bf16_reduced"]
    cuda.matmul.allow_fp16_reduced_precision_reduction = switches["matmul_fp16_reduced"]
    torch.backends.cudnn.allow_tf32 = switches["cudnn_tf32"]
    torch.set_float32_matmul_precision(switches["float32_matmul_precision"])


def portable(function: Callable[..., Any]) -> tuple[str, str]:
    """(module, name) a spawned worker imports `function` by.

    A script run as ``__main__`` (directly, or through runpy) is imported by its file
    name instead, which devtools' PYTHONPATH makes importable."""
    module = function.__module__
    if module in ("__main__", "__mp_main__"):
        module = os.path.splitext(os.path.basename(sys.modules[module].__file__ or ""))[0]
    if getattr(importlib.import_module(module), function.__name__, None) is None:
        raise ValueError(f"{module}.{function.__name__} is not importable by a worker")
    return module, function.__name__


def _resolve(reference: tuple[str, str]) -> Callable[..., Any]:
    return getattr(importlib.import_module(reference[0]), reference[1])


def _worker_main(
    setup: tuple[str, str],
    args: tuple[Any, ...],
    switches: dict[str, Any],
    tasks: Any,
    results: Any,
) -> None:
    apply_backend_switches(switches)
    try:
        state = _resolve(setup)(*args)
    except BaseException:  # noqa: BLE001  # reported to the caller, which raises it
        results.put(("error", -1, -1, traceback.format_exc()))
        return
    while True:
        task = tasks.get()
        if task is None:
            return
        map_id, index, work, load, item = task
        try:
            if load is not None:
                item = _resolve(load)(item)
            results.put(("ok", map_id, index, _resolve(work)(state, item)))
        except BaseException:  # noqa: BLE001
            results.put(("error", map_id, index, traceback.format_exc()))
            return


class ItemPool:
    """`workers` processes, each holding `setup(*args)`, mapping per-item work in order."""

    def __init__(self, setup: Callable[..., Any], args: tuple[Any, ...], workers: int):
        self.workers = max(1, int(workers))
        self._maps = 0
        if self.workers == 1:
            self.state = setup(*args)
            return
        context = multiprocessing.get_context("spawn")
        self._tasks = context.Queue()
        self._results = context.Queue()
        switches = backend_switches()
        self._processes = [
            context.Process(
                target=_worker_main,
                args=(portable(setup), args, switches, self._tasks, self._results),
                daemon=True,
            )
            for _ in range(self.workers)
        ]
        # Each worker gets its share of the job's CPU threads, from its first import on.
        threads = max(1, int(os.environ.get("OMP_NUM_THREADS", "1") or 1) // self.workers)
        saved = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = str(threads)
        try:
            for process in self._processes:
                process.start()
        finally:
            if saved is None:
                del os.environ["OMP_NUM_THREADS"]
            else:
                os.environ["OMP_NUM_THREADS"] = saved

    def map(
        self,
        work: Callable[[Any, Any], R],
        items: Iterable[T],
        load: Callable[[T], Any] | None = None,
    ) -> Iterator[tuple[T, R]]:
        """(item, work(state, load(item))) for every item, in item order.

        `load` (default: none) reads an item's inputs, such as its image file; a single
        process runs it a few items ahead on threads, a worker just before `work`."""
        items = list(items)
        if self.workers == 1:
            loaded = prefetch(load, items) if load is not None else iter(items)
            for item, value in zip(items, loaded, strict=True):
                yield item, work(self.state, value)
            return
        self._maps += 1
        map_id = self._maps
        reference = portable(work)
        loader = portable(load) if load is not None else None
        for index, item in enumerate(items):
            self._tasks.put((map_id, index, reference, loader, item))
        ready: dict[int, R] = {}
        for index, item in enumerate(items):
            while index not in ready:
                status, got_map, got_index, value = self._next()
                if status == "error":
                    self.close(force=True)
                    raise RuntimeError(f"evaluation worker failed:\n{value}")
                if got_map == map_id:
                    ready[got_index] = value
            yield item, ready.pop(index)

    def _next(self) -> tuple[str, int, int, Any]:
        while True:
            try:
                return self._results.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                dead = [p for p in self._processes if not p.is_alive()]
                if dead:
                    self.close(force=True)
                    codes = sorted({p.exitcode for p in dead}, key=str)
                    raise RuntimeError(
                        f"{len(dead)} evaluation worker(s) exited (codes {codes}) "
                        "without reporting an error"
                    ) from None

    def close(self, force: bool = False) -> None:
        if self.workers == 1 or not self._processes:
            return
        if not force:
            for _ in self._processes:
                self._tasks.put(None)
        for process in self._processes:
            process.join(timeout=None if not force else 5)
            if process.is_alive():
                process.kill()
                process.join()
        self._processes = []

    def __enter__(self) -> ItemPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close(force=exc[0] is not None)


def prefetch(load: Callable[[T], R], items: Iterable[T], depth: int = 8) -> Iterator[R]:
    """load(item) for every item, in order, read up to `depth` items ahead on threads.

    Image files are opened and decoded while the GPU works on earlier items, which
    hides the storage latency of a network filesystem; the values are what `load`
    returns on its own, in the same order."""
    items = list(items)
    if not items:
        return
    with ThreadPoolExecutor(max_workers=min(depth, 4)) as executor:
        pending = [executor.submit(load, item) for item in items[:depth]]
        for index in range(len(items)):
            value = pending[index].result()
            pending[index] = None  # type: ignore[call-overload]
            ahead = index + depth
            if ahead < len(items):
                pending.append(executor.submit(load, items[ahead]))
            yield value
