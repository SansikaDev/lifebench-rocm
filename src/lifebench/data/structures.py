"""PDB / mmCIF / FASTA structure parsing and checks."""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Iterable

import pandas as pd

from lifebench.data.molecules import ValidationReport
from lifebench.data.schemas import StructureSchema

logger = logging.getLogger(__name__)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
# gap / missing residue markers commonly seen in alignments / parsed seqs
MISSING_MARKERS = set("X.-?*")


def sequence_problems(sequence: str) -> list[str]:
    """
    Return problem codes for a polymer sequence string.

    - empty_sequence
    - missing_residues (X, ., -, ?, *)
    - non_standard_residues (letters outside standard AA, excluding missing markers)
    - chain_break (internal gap run indicating a break)
    """
    problems: list[str] = []
    if not isinstance(sequence, str) or not sequence.strip():
        return ["empty_sequence"]

    seq = sequence.upper().replace(" ", "")
    if any(ch in MISSING_MARKERS for ch in seq):
        problems.append("missing_residues")
    non_std = [ch for ch in seq if ch not in VALID_AA and ch not in MISSING_MARKERS]
    if non_std:
        problems.append("non_standard_residues")
    # chain break: gap characters spanning interior of the sequence
    if re.search(r"[A-Z][\.\-]+[A-Z]", seq):
        problems.append("chain_break")
    return problems


def validate_structures(rows: Iterable[dict[str, object]]) -> ValidationReport:
    """
    Validate structure rows. Rejects missing residues, non-standard residues,
    chain breaks, and empty sequences. Counts every problem type.
    """
    raw = pd.DataFrame(list(rows))
    report = ValidationReport(n_input=len(raw))
    cols = ["structure_id", "sequence", "num_residues", "source_format", "has_chain_break"]
    if report.n_input == 0:
        report.valid = pd.DataFrame(columns=cols)
        report.rejected = report.valid.copy()
        return report

    required = {"structure_id", "sequence", "source_format"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"structure rows missing columns: {sorted(missing)}")

    reasons: list[str] = []
    reject: list[bool] = []
    num_residues: list[int | None] = []
    has_break: list[bool] = []
    sequences: list[str] = []

    for _, row in raw.iterrows():
        seq = str(row["sequence"]) if row["sequence"] is not None else ""
        fmt = str(row["source_format"]).lower()
        sequences.append(seq.upper().replace(" ", ""))
        probs = sequence_problems(seq)
        if fmt not in {"pdb", "mmcif", "fasta"}:
            probs = [*probs, "bad_source_format"]
        chain_break = "chain_break" in probs
        has_break.append(chain_break)
        if probs:
            # primary reason = first problem for row-level reject tag; all counted below
            reasons.append("+".join(probs))
            reject.append(True)
            num_residues.append(None)
        else:
            reasons.append("")
            reject.append(False)
            clean = "".join(ch for ch in seq.upper() if ch in VALID_AA)
            num_residues.append(len(clean))

    work = raw.copy()
    work["sequence"] = sequences
    work["num_residues"] = num_residues
    work["source_format"] = work["source_format"].astype(str).str.lower()
    work["has_chain_break"] = has_break
    work["_reason"] = reasons
    work["_reject"] = reject

    problem_counts: Counter[str] = Counter()
    for reason in work.loc[work["_reject"], "_reason"]:
        for part in str(reason).split("+"):
            if part:
                problem_counts[part] += 1

    rejected = work.loc[work["_reject"]].drop(columns=["_reject"]).reset_index(drop=True)
    candidates = (
        work.loc[~work["_reject"]]
        .drop(columns=["_reject", "_reason"])
        .reset_index(drop=True)
    )

    if len(rejected) > 0:
        logger.warning(
            "rejected %d / %d structure rows: %s",
            len(rejected),
            report.n_input,
            dict(problem_counts),
        )

    valid = StructureSchema.validate(candidates) if not candidates.empty else candidates
    report.valid = valid
    report.rejected = rejected
    report.n_valid = len(valid)
    report.n_rejected = len(rejected)
    report.problem_counts = dict(problem_counts)
    return report


def synthetic_proteins(n: int, seed: int = 42, length: int = 64) -> list[dict[str, object]]:
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    rows: list[dict[str, object]] = []
    for i in range(n):
        seq = "".join(alphabet[(i + seed + j) % len(alphabet)] for j in range(length))
        rows.append(
            {
                "structure_id": f"prot_{i:05d}",
                "sequence": seq,
                "source_format": "fasta",
            }
        )
    return rows
