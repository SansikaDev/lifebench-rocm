"""RDKit molecule loading and validation checks."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd
from rdkit import Chem

from lifebench.data.schemas import MoleculeSchema

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    """Counts per problem; rejected rows retained (never silent drops)."""

    n_input: int = 0
    n_valid: int = 0
    n_rejected: int = 0
    problem_counts: dict[str, int] = field(default_factory=dict)
    valid: pd.DataFrame = field(default_factory=pd.DataFrame)
    rejected: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "n_input": self.n_input,
            "n_valid": self.n_valid,
            "n_rejected": self.n_rejected,
            "problem_counts": dict(self.problem_counts),
        }


def canonical_smiles(smiles: str) -> str | None:
    """Return RDKit canonical SMILES, or None if invalid/empty."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def count_atoms(smiles: str) -> int | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return int(mol.GetNumAtoms())


def validate_molecules(rows: Iterable[dict[str, object]]) -> ValidationReport:
    """
    Checks: empty strings, invalid SMILES, duplicates after canonicalisation.

    All problems are counted; rows with issues go to `rejected` with reasons.
    """
    raw = pd.DataFrame(list(rows))
    report = ValidationReport(n_input=len(raw))
    if report.n_input == 0:
        report.valid = pd.DataFrame(
            columns=["molecule_id", "smiles", "canonical_smiles", "num_atoms"]
        )
        report.rejected = report.valid.copy()
        return report

    if "molecule_id" not in raw.columns or "smiles" not in raw.columns:
        raise ValueError("molecule rows require molecule_id and smiles")

    reasons: list[str] = []
    canons: list[str | None] = []
    atom_counts: list[int | None] = []
    reject: list[bool] = []

    for smiles in raw["smiles"].tolist():
        if smiles is None or (isinstance(smiles, str) and not smiles.strip()):
            reasons.append("empty_smiles")
            canons.append(None)
            atom_counts.append(None)
            reject.append(True)
            continue
        canon = canonical_smiles(str(smiles))
        if canon is None:
            reasons.append("invalid_smiles")
            canons.append(None)
            atom_counts.append(None)
            reject.append(True)
            continue
        canons.append(canon)
        atom_counts.append(count_atoms(canon))
        reasons.append("")
        reject.append(False)

    work = raw.copy()
    work["canonical_smiles"] = canons
    work["num_atoms"] = atom_counts
    work["_reason"] = reasons
    work["_reject"] = reject

    # Duplicate detection after canonicalisation among non-rejected so far
    tentative = work.loc[~work["_reject"]].copy()
    dup_counts = Counter(tentative["canonical_smiles"].tolist())
    dup_set = {s for s, c in dup_counts.items() if c > 1}

    for idx in tentative.index:
        canon = work.at[idx, "canonical_smiles"]
        if canon in dup_set:
            # keep first occurrence valid; mark later as duplicate
            first_idx = tentative.index[tentative["canonical_smiles"] == canon][0]
            if idx != first_idx:
                work.at[idx, "_reject"] = True
                work.at[idx, "_reason"] = "duplicate_canonical_smiles"

    problem_counts: Counter[str] = Counter()
    for reason in work.loc[work["_reject"], "_reason"]:
        problem_counts[str(reason)] += 1

    rejected = work.loc[work["_reject"]].drop(columns=["_reject"]).reset_index(drop=True)
    candidates = (
        work.loc[~work["_reject"]]
        .drop(columns=["_reject", "_reason"])
        .reset_index(drop=True)
    )

    if len(rejected) > 0:
        logger.warning(
            "rejected %d / %d molecule rows: %s",
            len(rejected),
            report.n_input,
            dict(problem_counts),
        )

    valid = MoleculeSchema.validate(candidates) if not candidates.empty else candidates
    report.valid = valid
    report.rejected = rejected
    report.n_valid = len(valid)
    report.n_rejected = len(rejected)
    report.problem_counts = dict(problem_counts)
    return report


def synthetic_smiles(n: int, seed: int = 42) -> list[dict[str, object]]:
    catalog = ["CCO", "c1ccccc1", "CC(=O)O", "CCN(CC)CC", "C1CCCCC1", "CC(C)O"]
    return [
        {"molecule_id": f"mol_{i:05d}", "smiles": catalog[(i + seed) % len(catalog)]}
        for i in range(n)
    ]
