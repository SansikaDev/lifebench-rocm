"""Optional torch.profiler wrapper: chrome trace + top-10 kernels."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch


def _top_kernels(prof: torch.profiler.profile, limit: int = 10) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    key_avgs = prof.key_averages()
    # Sort by CUDA time if present else CPU self time
    def sort_key(evt: Any) -> float:
        cuda_t = getattr(evt, "self_cuda_time_total", 0.0) or 0.0
        cpu_t = getattr(evt, "self_cpu_time_total", 0.0) or 0.0
        return float(cuda_t if cuda_t else cpu_t)

    sorted_events = sorted(key_avgs, key=sort_key, reverse=True)
    for evt in sorted_events[:limit]:
        rows.append(
            {
                "name": evt.key,
                "self_cpu_time_total_us": float(evt.self_cpu_time_total),
                "self_cuda_time_total_us": float(getattr(evt, "self_cuda_time_total", 0.0) or 0.0),
                "cpu_time_total_us": float(evt.cpu_time_total),
                "count": int(evt.count),
            }
        )
    return rows


def run_profiler(
    fn: Callable[[], None],
    *,
    enabled: bool,
    trace_dir: Path | None,
    steps: int = 5,
) -> dict[str, Any]:
    """Run `fn` under profiler; export trace and top-10 kernel summary."""
    summary: dict[str, Any] = {"enabled": enabled, "top_kernels": [], "trace_path": None}
    if not enabled:
        return summary

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    schedule = torch.profiler.schedule(wait=1, warmup=1, active=max(1, steps - 2), repeat=1)
    trace_path: Path | None = None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trace_dir / "trace.json"

    def _on_trace(prof: torch.profiler.profile) -> None:
        if trace_path is not None:
            prof.export_chrome_trace(str(trace_path))

    with torch.profiler.profile(
        activities=activities,
        schedule=schedule,
        on_trace_ready=_on_trace if trace_path else None,
        record_shapes=True,
        with_stack=False,
    ) as prof:
        for _ in range(steps):
            fn()
            prof.step()
        summary["top_kernels"] = _top_kernels(prof, limit=10)

    summary["trace_path"] = str(trace_path) if trace_path else None
    return summary
