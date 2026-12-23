"""lifebench CLI: run / validate / report / prepare-data."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lifebench", description="ROCm ESM-2 LifeBench")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a YAML-driven train/infer benchmark")
    run_p.add_argument("--config", type=Path, required=True)
    run_p.add_argument("--results-dir", type=Path, default=Path("results"))

    val_p = sub.add_parser("validate", help="Run data validation checks")
    val_p.add_argument("--config", type=Path, default=None)
    val_p.add_argument("--input", type=Path, default=None, help="Optional tabular input")
    val_p.add_argument("--report", type=Path, default=Path("results/validation_report.json"))

    rep_p = sub.add_parser("report", help="Aggregate results JSON into report.md")
    rep_p.add_argument("--results-dir", type=Path, default=Path("results"))
    rep_p.add_argument("--baseline", type=str, default="baseline_fp32")

    prep_p = sub.add_parser("prepare-data", help="Download, validate, and write clean Parquet")
    prep_p.add_argument("--data-dir", type=Path, default=Path("data"))
    prep_p.add_argument("--max-rows", type=int, default=10_000)
    prep_p.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)

    if args.command == "run":
        from lifebench.bench.runner import run_benchmark

        payload = run_benchmark(args.config, args.results_dir)
        print(json.dumps({"wrote": True, "config": str(args.config), "keys": list(payload)}, indent=2))
        return 0

    if args.command == "validate":
        from lifebench.data.prepare import run_validation_cli

        report = run_validation_cli(config_path=args.config, input_path=args.input, report_path=args.report)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "report":
        from lifebench.report.aggregate import write_report

        out = write_report(args.results_dir, baseline_stem=args.baseline)
        print(f"wrote {out}")
        return 0

    if args.command == "prepare-data":
        from lifebench.data.prepare import prepare_bindingdb

        summary = prepare_bindingdb(args.data_dir, max_rows=args.max_rows, seed=args.seed)
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
