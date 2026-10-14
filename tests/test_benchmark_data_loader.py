"""Tests for the rate arithmetic of devtools/benchmark_data_loader.py."""

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "benchmark_data_loader",
    Path(__file__).resolve().parents[1] / "devtools" / "benchmark_data_loader.py",
)
assert _SPEC is not None and _SPEC.loader is not None
benchmark_data_loader = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(benchmark_data_loader)


def test_rates_divide_counter_deltas_by_elapsed_time() -> None:
    before = (100.0, 1_000, 600_000, {"eth0": 5_000_000, "ib0": 7})
    after = (130.0, 4_000, 2_400_000, {"eth0": 95_000_000, "ib0": 7, "eth1": 3_000_000})

    assert benchmark_data_loader.rates(before, after) == {
        "seconds": 30.0,
        "samples_per_s": 100.0,
        "tokens_per_s": 60_000,
        "rx_mb_per_s": {"eth0": 3.0, "eth1": 0.1},
    }


def test_network_rx_bytes_reads_every_interface_but_loopback() -> None:
    rx = benchmark_data_loader.network_rx_bytes()

    assert "lo" not in rx
    assert all(isinstance(value, int) and value >= 0 for value in rx.values())
