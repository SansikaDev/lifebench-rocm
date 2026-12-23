"""Binding affinity cleaning: units, positivity, duplicate pairs."""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Iterable

import pandas as pd

from lifebench.data.molecules import ValidationReport, canonical_smiles
from lifebench.data.schemas import BindingSchema

logger = logging.getLogger(__name__)

ACTIVITY_TYPES = frozenset({"Ki", "Kd", "IC50", "EC50"})


def to_nm(value: float, unit: str) -> float | None:
    """Convert activity value to nM. Supports nM, uM/µM/um, mM, M."""
    u = unit.strip().lower().replace("μ", "u").replace("µ", "u")
    if u in {"nm", "nanomolar"}:
        return float(value)
    if u in {"um", "µm", "micromolar"}:
        return float(value) * 1_000.0
    if u in {"mm", "millimolar"}:
        return float(value) * 1_000_000.0
    if u in {"m", "molar"}:
        return float(value) * 1_000_000_000.0
    return None


def nm_to_pactivity(activity_value_nm: float) -> float:
    if activity_value_nm <= 0:
        raise ValueError("activity_value_nm must be > 0")
    return float(-math.log10(activity_value_nm * 1e-9))


def validate_binding(rows: Iterable[dict[str, object]]) -> ValidationReport:
    """
    Checks: invalid/empty SMILES, bad activity type, mixed units → nM,
    non-positive values, duplicate target–ligand pairs.
    """
    raw = pd.DataFrame(list(rows))
    report = ValidationReport(n_input=len(raw))
    cols = [
        "assay_id",
        "molecule_id",
        "target_id",
        "smiles",
        "activity_type",
        "activity_value_nm",
        "pactivity",
        "sequence",
    ]
    if report.n_input == 0:
        report.valid = pd.DataFrame(columns=cols)
        report.rejected = report.valid.copy()
        return report

    required = {
        "assay_id",
        "molecule_id",
        "target_id",
        "smiles",
        "activity_type",
        "activity_value",
        "activity_unit",
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"binding rows missing columns: {sorted(missing)}")

    reasons: list[str] = []
    reject: list[bool] = []
    values_nm: list[float | None] = []
    pacts: list[float | None] = []
    canons: list[str | None] = []

    for _, row in raw.iterrows():
        smiles_raw = row["smiles"]
        smiles = str(smiles_raw) if smiles_raw is not None else ""
        activity_type = str(row["activity_type"])
        unit = str(row["activity_unit"])
        try:
            value = float(row["activity_value"])
        except (TypeError, ValueError):
            reasons.append("non_numeric_activity")
            reject.append(True)
            values_nm.append(None)
            pacts.append(None)
            canons.append(None)
            continue

        row_problems: list[str] = []
        if not smiles.strip():
            row_problems.append("empty_smiles")
            canon = None
        else:
            canon = canonical_smiles(smiles)
            if canon is None:
                row_problems.append("invalid_smiles")

        if activity_type not in ACTIVITY_TYPES:
            row_problems.append("bad_activity_type")

        nm = to_nm(value, unit)
        if nm is None:
            row_problems.append("unknown_unit")
        elif not math.isfinite(nm) or nm <= 0:
            row_problems.append("non_positive_activity")

        canons.append(canon)
        if row_problems:
            reasons.append("+".join(row_problems))
            reject.append(True)
            values_nm.append(nm)
            pacts.append(None)
            continue

        assert nm is not None and canon is not None
        reasons.append("")
        reject.append(False)
        values_nm.append(nm)
        pacts.append(nm_to_pactivity(nm))

    work = raw.copy()
    work["canonical_smiles"] = canons
    work["activity_value_nm"] = values_nm
    work["pactivity"] = pacts
    if "sequence" not in work.columns:
        work["sequence"] = None
    work["_reason"] = reasons
    work["_reject"] = reject

    # Duplicate target–ligand pairs (by target_id + canonical SMILES)
    tentative = work.loc[~work["_reject"]].copy()
    pair_key = list(
        zip(tentative["target_id"].astype(str), tentative["canonical_smiles"].astype(str))
    )
    pair_counts = Counter(pair_key)
    dup_pairs = {p for p, c in pair_counts.items() if c > 1}
    seen: set[tuple[str, str]] = set()
    for idx, key in zip(tentative.index, pair_key):
        if key in dup_pairs:
            if key in seen:
                work.at[idx, "_reject"] = True
                work.at[idx, "_reason"] = "duplicate_target_ligand"
            else:
                seen.add(key)

    problem_counts: Counter[str] = Counter()
    for reason in work.loc[work["_reject"], "_reason"]:
        for part in str(reason).split("+"):
            if part:
                problem_counts[part] += 1

    rejected = work.loc[work["_reject"]].drop(columns=["_reject"]).reset_index(drop=True)
    candidates = work.loc[~work["_reject"]].copy()
    if not candidates.empty:
        candidates["smiles"] = candidates["canonical_smiles"]
        keep = [
            "assay_id",
            "molecule_id",
            "target_id",
            "smiles",
            "activity_type",
            "activity_value_nm",
            "pactivity",
            "sequence",
        ]
        candidates = candidates[keep].reset_index(drop=True)
        candidates = BindingSchema.validate(candidates)
    else:
        candidates = pd.DataFrame(columns=cols)

    if len(rejected) > 0:
        logger.warning(
            "rejected %d / %d binding rows: %s",
            len(rejected),
            report.n_input,
            dict(problem_counts),
        )

    report.valid = candidates
    report.rejected = rejected
    report.n_valid = len(candidates)
    report.n_rejected = len(rejected)
    report.problem_counts = dict(problem_counts)
    return report


def synthetic_binding(n: int, seed: int = 42) -> list[dict[str, object]]:
    smiles_catalog = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "C1CCCCC1"]
    types = ["Ki", "Kd", "IC50", "EC50"]
    units = ["nM", "uM", "nM", "uM"]
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    rows: list[dict[str, object]] = []
    for i in range(n):
        seq = "".join(alphabet[(i + seed + j) % len(alphabet)] for j in range(32))
        rows.append(
            {
                "assay_id": f"assay_{i:05d}",
                "molecule_id": f"mol_{i:05d}",
                "target_id": f"tgt_{(i + seed) % 17:03d}",
                "smiles": smiles_catalog[(i + seed) % len(smiles_catalog)],
                "activity_type": types[i % len(types)],
                "activity_value": float(10 ** ((i % 5) - 1)),
                "activity_unit": units[i % len(units)],
                "sequence": seq,
            }
        )
    return rows
