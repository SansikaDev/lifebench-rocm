#!/usr/bin/env python3
"""Run all configs 3 times and write raw JSON for report aggregation."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lifebench.bench.runner import run_benchmark  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_CONFIGS = [
    "configs/baseline_fp32.yaml",
    "configs/bf16.yaml",
    "configs/bf16_sdpa.yaml",
    "configs/bf16_sdpa_compile.yaml",
    "configs/ddp.yaml",
    "configs/fsdp.yaml",
]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="LifeBench config sweep")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--configs",
        nargs="*",
        default=DEFAULT_CONFIGS,
        help="Config paths relative to repo root",
    )
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []

    for cfg_rel in args.configs:
        cfg_path = ROOT / cfg_rel if not Path(cfg_rel).is_absolute() else Path(cfg_rel)
        if not cfg_path.exists():
            logger.warning("missing config %s — skip", cfg_path)
            continue
        for run_idx in range(1, args.repeats + 1):
            logger.info("sweep %s run %d/%d", cfg_path.name, run_idx, args.repeats)
            try:
                payload = run_benchmark(cfg_path, args.results_dir)
            except Exception as exc:  # keep sweep going; do not invent metrics
                logger.exception("failed %s run %d: %s", cfg_path, run_idx, exc)
                summary.append(
                    {
                        "config": str(cfg_path),
                        "run": run_idx,
                        "ok": False,
                        "error": str(exc),
                    }
                )
                continue

            stem = cfg_path.stem
            src = args.results_dir / f"{stem}.json"
            dst = args.results_dir / f"{stem}_run{run_idx}.json"
            if src.exists():
                shutil.copyfile(src, dst)
            summary.append({"config": str(cfg_path), "run": run_idx, "ok": True, "path": str(dst)})

    summary_path = args.results_dir / "sweep_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    logger.info("wrote %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
