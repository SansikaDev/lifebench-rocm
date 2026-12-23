"""Validate → clean Parquet + CLI validation entrypoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from lifebench.data.binding import synthetic_binding, validate_binding
from lifebench.data.download import download_bindingdb_subset, parse_bindingdb_tsv
from lifebench.data.molecules import synthetic_smiles, validate_molecules
from lifebench.data.splits import (
    bemis_murcko_scaffold,
    scaffold_split,
    sequence_cluster_id,
    sequence_cluster_split,
)
from lifebench.data.structures import synthetic_proteins, validate_structures

logger = logging.getLogger(__name__)


def combined_validation_report(
    *,
    molecule_rows: list[dict[str, object]] | None = None,
    structure_rows: list[dict[str, object]] | None = None,
    binding_rows: list[dict[str, object]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all validators; return JSON-serialisable counts per problem."""
    mol = validate_molecules(molecule_rows or synthetic_smiles(64, seed=seed))
    struct = validate_structures(structure_rows or synthetic_proteins(32, seed=seed))
    bind = validate_binding(binding_rows or synthetic_binding(64, seed=seed))
    return {
        "molecules": mol.to_json_dict(),
        "structures": struct.to_json_dict(),
        "binding": bind.to_json_dict(),
    }


def run_validation_cli(
    *,
    config_path: Path | None,
    input_path: Path | None,
    report_path: Path,
) -> dict[str, Any]:
    """CLI validate command: write JSON report of problem counts."""
    _ = config_path  # reserved for future config-driven sample sizes
    binding_rows = None
    if input_path is not None:
        if input_path.suffix.lower() in {".tsv", ".txt"}:
            binding_rows = parse_bindingdb_tsv(input_path)
        elif input_path.suffix.lower() == ".csv":
            df = pd.read_csv(input_path)
            binding_rows = df.to_dict(orient="records")
        else:
            raise ValueError(f"unsupported input type: {input_path}")

    report = combined_validation_report(binding_rows=binding_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    logger.info("wrote validation report %s", report_path)
    return report


def prepare_bindingdb(
    data_dir: Path,
    *,
    max_rows: int = 10_000,
    seed: int = 42,
    force_demo: bool = True,
) -> dict[str, Any]:
    """
    Download (or demo) BindingDB subset, validate, scaffold/cluster split, save Parquet.
    """
    raw_dir = data_dir / "raw"
    clean_dir = data_dir / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)

    tsv_path = download_bindingdb_subset(
        raw_dir, max_rows=max_rows, force_demo=force_demo
    )
    rows = parse_bindingdb_tsv(tsv_path, max_rows=max_rows)
    report = validate_binding(rows)
    valid = report.valid.copy()

    summary: dict[str, Any] = {
        "raw_tsv": str(tsv_path),
        "validation": report.to_json_dict(),
        "train_path": None,
        "test_path": None,
        "n_train": 0,
        "n_test": 0,
    }

    if valid.empty:
        logger.warning("no valid binding rows after validation")
        return summary

    has_seq = "sequence" in valid.columns and valid["sequence"].notna().any()
    if has_seq:
        train, test = sequence_cluster_split(
            valid, sequence_col="sequence", test_fraction=0.2, seed=seed
        )
        if train.empty or test.empty:
            train, test = scaffold_split(
                valid, smiles_col="smiles", test_fraction=0.2, seed=seed
            )
    else:
        train, test = scaffold_split(
            valid, smiles_col="smiles", test_fraction=0.2, seed=seed
        )

    train_path = clean_dir / "binding_train.parquet"
    test_path = clean_dir / "binding_test.parquet"
    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)
    valid.to_parquet(clean_dir / "binding_clean.parquet", index=False)

    summary.update(
        {
            "train_path": str(train_path),
            "test_path": str(test_path),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "scaffold_train_sample": sorted(
                {bemis_murcko_scaffold(s) for s in train["smiles"].astype(str)}
            )[:20],
            "cluster_test_sample": sorted(
                {
                    sequence_cluster_id(s)
                    for s in test.get("sequence", pd.Series(dtype=str))
                    .dropna()
                    .astype(str)
                    .head(50)
                }
            )[:20],
        }
    )
    logger.info(
        "prepared Parquet train=%d test=%d", summary["n_train"], summary["n_test"]
    )
    return summary
