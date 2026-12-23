"""Metrics tests with fake tensors / timings."""

from __future__ import annotations

import torch

from lifebench.bench.metrics import (
    count_non_padding_tokens,
    memory_stats,
    step_metrics,
)
from lifebench.bench.timer import TimingResult


def test_count_non_padding_tokens_excludes_zeros() -> None:
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    assert count_non_padding_tokens(mask) == 5


def test_step_metrics_throughput() -> None:
    timing = TimingResult(
        times_s=[0.5, 0.5, 0.5],
        mean_s=0.5,
        std_s=0.0,
        warmup_steps=0,
        repeats=3,
    )
    out = step_metrics(timing=timing, batch_size=8, non_pad_tokens=100)
    assert abs(out["sequences_per_s_mean"] - 16.0) < 1e-9
    assert abs(out["tokens_per_s_mean"] - 200.0) < 1e-9
    assert out["step_time_mean_s"] == 0.5
    assert out["non_pad_tokens"] == 100.0


def test_memory_stats_cpu_null() -> None:
    stats = memory_stats(torch.device("cpu"))
    assert stats["peak_allocated_bytes"] is None
    assert stats["peak_reserved_bytes"] is None


def test_memory_stats_mps_sampled_if_available() -> None:
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    from lifebench.bench.metrics import reset_peak_memory, sample_mps_memory

    device = torch.device("mps")
    reset_peak_memory(device)
    tensor = torch.ones(1024, 1024, device=device)
    torch.mps.synchronize()
    sample_mps_memory()
    stats = memory_stats(device)
    assert stats["peak_allocated_bytes"] is not None
    assert stats["peak_allocated_bytes"] > 0
    del tensor
