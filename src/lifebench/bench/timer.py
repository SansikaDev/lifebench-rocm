"""Warm-up, device sync, repeated timing, and compile-time separation."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TimingResult:
    """Mean / std over timed repeats (warm-up excluded)."""

    times_s: list[float]
    mean_s: float
    std_s: float
    warmup_steps: int
    repeats: int


@dataclass(frozen=True)
class CompileTiming:
    """Wall time spent compiling, separate from steady-state speed."""

    compile_time_s: float
    compiled: bool


def synchronize(device: torch.device) -> None:
    """Block until queued GPU work finishes (no-op on CPU)."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def time_callable(
    fn: Callable[[], None],
    *,
    device: torch.device,
    warmup_steps: int,
    repeats: int,
) -> TimingResult:
    """
    Time `fn` with warm-up excluded and device sync around each measurement.

    Requires repeats >= 3 per project rules.
    """
    if repeats < 3:
        raise ValueError("repeats must be >= 3")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be >= 0")

    for _ in range(warmup_steps):
        fn()
    synchronize(device)

    times: list[float] = []
    for _ in range(repeats):
        synchronize(device)
        t0 = time.perf_counter()
        fn()
        synchronize(device)
        times.append(time.perf_counter() - t0)

    mean_s = float(statistics.fmean(times))
    std_s = float(statistics.stdev(times)) if len(times) > 1 else 0.0
    return TimingResult(
        times_s=times,
        mean_s=mean_s,
        std_s=std_s,
        warmup_steps=warmup_steps,
        repeats=repeats,
    )


def measure_compile(
    compile_fn: Callable[[], object],
    *,
    device: torch.device,
    warmup_callable: Callable[[], None] | None = None,
) -> tuple[object, CompileTiming]:
    """
    Time model compilation and an optional first compiled invocation.

    `compile_fn` should call torch.compile (or equivalent) and return the module.
    If `warmup_callable` is provided, its first call is included in compile_time_s
    (covers CUDA graph / inductor first-run costs).
    """
    synchronize(device)
    t0 = time.perf_counter()
    compiled_obj = compile_fn()
    if warmup_callable is not None:
        warmup_callable()
        synchronize(device)
    compile_time_s = time.perf_counter() - t0
    return compiled_obj, CompileTiming(compile_time_s=compile_time_s, compiled=True)
