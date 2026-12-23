"""Aggregate raw JSON results into results/report.md."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from lifebench.report.plots import write_memory_plot, write_throughput_plot


_SKIP_JSON = frozenset({"validation_report.json", "sweep_summary.json"})


def _load_results(results_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(results_dir.glob("*.json")):
        if path.name in _SKIP_JSON:
            continue
        with path.open() as f:
            payload = json.load(f)
        if not isinstance(payload, dict) or "modes" not in payload:
            continue
        out[path.stem] = payload

    # Prefer sweep copies (stem_runN) over the last unsuffixed write of the same config.
    run_bases = {
        stem.rsplit("_run", 1)[0] for stem in out if "_run" in stem
    }
    return {
        stem: payload
        for stem, payload in out.items()
        if "_run" in stem or stem not in run_bases
    }


def _mode_metric(payload: dict[str, Any], mode: str, key: str) -> float | None:
    try:
        val = payload["modes"][mode]["metrics"][key]
    except (KeyError, TypeError):
        return None
    return float(val) if val is not None else None


def _speedup(baseline: float | None, value: float | None) -> float | None:
    if baseline is None or value is None or baseline == 0:
        return None
    return value / baseline


def _fmt(mean: float | None, std: float | None = None) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {std:.3f}"


def write_report(results_dir: Path, *, baseline_stem: str = "baseline_fp32") -> Path:
    """
    Build report.md with speed-up vs baseline (mean ± std) and plots.

    Does not invent numbers: missing measurements render as em-dash.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    results = _load_results(results_dir)
    baseline = results.get(baseline_stem)

    # Sweep may write stem_run{N}.json — group by config stem prefix
    grouped: dict[str, list[dict[str, Any]]] = {}
    for stem, payload in results.items():
        base = stem.rsplit("_run", 1)[0] if "_run" in stem else stem
        grouped.setdefault(base, []).append(payload)

    lines: list[str] = [
        "# LifeBench ROCm results",
        "",
        f"Baseline: `{baseline_stem}`",
        "",
        "| Config | Mode | tokens/s (mean ± std) | Speed-up vs baseline | Peak alloc (MiB) | Compile (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    plot_rows: list[dict[str, Any]] = []

    for stem in sorted(grouped.keys()):
        payloads = grouped[stem]
        for mode in ("infer", "train"):
            tok_vals = [
                v
                for v in (_mode_metric(p, mode, "tokens_per_s_mean") for p in payloads)
                if v is not None
            ]
            mem_vals = [
                v
                for v in (
                    _mode_metric(p, mode, "peak_allocated_bytes") for p in payloads
                )
                if v is not None
            ]
            compile_vals = [
                float(p["compile_time_s"])
                for p in payloads
                if p.get("compile_time_s") is not None
            ]

            if not tok_vals and mode not in (payloads[0].get("modes") or {}):
                continue

            tok_mean = statistics.fmean(tok_vals) if tok_vals else None
            tok_std = statistics.stdev(tok_vals) if len(tok_vals) > 1 else (0.0 if tok_vals else None)

            base_tok = (
                _mode_metric(baseline, mode, "tokens_per_s_mean") if baseline else None
            )
            # If multiple baseline runs grouped, use their mean
            if baseline_stem in grouped and mode:
                bvals = [
                    v
                    for v in (
                        _mode_metric(p, mode, "tokens_per_s_mean")
                        for p in grouped[baseline_stem]
                    )
                    if v is not None
                ]
                if bvals:
                    base_tok = statistics.fmean(bvals)

            sp = _speedup(base_tok, tok_mean)
            mem_mib = (
                statistics.fmean(mem_vals) / (1024 * 1024) if mem_vals else None
            )
            comp = statistics.fmean(compile_vals) if compile_vals else None

            lines.append(
                "| "
                + " | ".join(
                    [
                        stem,
                        mode,
                        _fmt(tok_mean, tok_std),
                        _fmt(sp) if sp is not None else "—",
                        _fmt(mem_mib) if mem_mib is not None else "—",
                        _fmt(comp) if comp is not None else "—",
                    ]
                )
                + " |"
            )
            plot_rows.append(
                {
                    "config": stem,
                    "mode": mode,
                    "tokens_per_s": tok_mean,
                    "peak_allocated_mib": mem_mib,
                }
            )

    lines.extend(["", "## Notes", ""])
    lines.append(
        "- Warm-up excluded; device synchronize (`torch.cuda.synchronize()` or `torch.mps.synchronize()`) around timed regions; ≥3 repeats."
    )
    lines.append("- tokens/s exclude padding tokens.")
    lines.append("- Em-dash (—) means not measured; numbers are never invented.")
    lines.append("")

    # Plots (only if we have real values)
    thr_path = write_throughput_plot(plot_rows, results_dir / "throughput.png")
    mem_path = write_memory_plot(plot_rows, results_dir / "memory.png")
    if thr_path:
        lines.append(f"![Throughput]({thr_path.name})")
        lines.append("")
    if mem_path:
        lines.append(f"![Memory]({mem_path.name})")
        lines.append("")

    out = results_dir / "report.md"
    out.write_text("\n".join(lines) + "\n")
    return out
