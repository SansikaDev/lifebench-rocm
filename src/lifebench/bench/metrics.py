"""Step time, throughput, and peak memory helpers."""

from __future__ import annotations

from typing import Any

import torch

from lifebench.bench.timer import TimingResult


def count_non_padding_tokens(attention_mask: torch.Tensor) -> int:
    """Count tokens where attention_mask == 1 (excludes padding)."""
    return int(attention_mask.to(dtype=torch.long).sum().item())


def step_metrics(
    *,
    timing: TimingResult,
    batch_size: int,
    non_pad_tokens: int,
) -> dict[str, float]:
    """
    Derive step latency and throughput from timed wall-clock seconds.

    sequences/sec and tokens/sec use non-pad token counts only for tok/s.
    """
    seq_throughputs = [batch_size / t for t in timing.times_s]
    tok_throughputs = [non_pad_tokens / t for t in timing.times_s]

    def _mean_std(values: list[float]) -> tuple[float, float]:
        mean = sum(values) / len(values)
        if len(values) > 1:
            var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
            return float(mean), float(var**0.5)
        return float(mean), 0.0

    seq_mean, seq_std = _mean_std(seq_throughputs)
    tok_mean, tok_std = _mean_std(tok_throughputs)
    return {
        "step_time_mean_s": timing.mean_s,
        "step_time_std_s": timing.std_s,
        "sequences_per_s_mean": seq_mean,
        "sequences_per_s_std": seq_std,
        "tokens_per_s_mean": tok_mean,
        "tokens_per_s_std": tok_std,
        "batch_size": float(batch_size),
        "non_pad_tokens": float(non_pad_tokens),
    }


# MPS has no CUDA-style peak counters; sample after each timed step.
_MPS_PEAK_ALLOCATED = 0.0
_MPS_PEAK_DRIVER = 0.0


def sample_mps_memory() -> None:
    """Update sampled MPS peaks from current allocator counters."""
    global _MPS_PEAK_ALLOCATED, _MPS_PEAK_DRIVER
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    _MPS_PEAK_ALLOCATED = max(_MPS_PEAK_ALLOCATED, float(torch.mps.current_allocated_memory()))
    _MPS_PEAK_DRIVER = max(_MPS_PEAK_DRIVER, float(torch.mps.driver_allocated_memory()))


def memory_stats(device: torch.device) -> dict[str, float | str | None]:
    """Peak allocated / reserved bytes on CUDA, sampled peaks on MPS, else None."""
    if device.type == "cuda" and torch.cuda.is_available():
        return {
            "peak_allocated_bytes": float(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": float(torch.cuda.max_memory_reserved(device)),
        }
    if device.type == "mps" and torch.backends.mps.is_available():
        sample_mps_memory()
        return {
            "peak_allocated_bytes": _MPS_PEAK_ALLOCATED,
            "peak_reserved_bytes": _MPS_PEAK_DRIVER,
            "memory_note": "mps_sampled_after_timed_steps",
        }
    return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}


def reset_peak_memory(device: torch.device) -> None:
    global _MPS_PEAK_ALLOCATED, _MPS_PEAK_DRIVER
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    if device.type == "mps":
        _MPS_PEAK_ALLOCATED = 0.0
        _MPS_PEAK_DRIVER = 0.0


def utilisation_placeholder() -> dict[str, Any]:
    """Do not invent GPU utilisation; leave null until sampled via rocm-smi."""
    return {"gpu_utilisation_pct": None, "gpu_utilisation_note": "not_sampled"}
