"""Throughput and memory plots for LifeBench reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_throughput_plot(rows: list[dict[str, Any]], path: Path) -> Path | None:
    usable = [r for r in rows if r.get("tokens_per_s") is not None]
    if not usable:
        return None
    import matplotlib.pyplot as plt

    labels = [f"{r['config']}:{r['mode']}" for r in usable]
    values = [float(r["tokens_per_s"]) for r in usable]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
    ax.bar(range(len(values)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("tokens/s (non-pad)")
    ax.set_title("LifeBench throughput")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def write_memory_plot(rows: list[dict[str, Any]], path: Path) -> Path | None:
    usable = [r for r in rows if r.get("peak_allocated_mib") is not None]
    if not usable:
        return None
    import matplotlib.pyplot as plt

    labels = [f"{r['config']}:{r['mode']}" for r in usable]
    values = [float(r["peak_allocated_mib"]) for r in usable]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), 4))
    ax.bar(range(len(values)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("peak allocated MiB")
    ax.set_title("LifeBench peak memory")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
