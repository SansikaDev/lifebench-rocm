"""Train/test splits that prevent near-duplicate leakage."""

from __future__ import annotations

from typing import Hashable

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def bemis_murcko_scaffold(smiles: str) -> str:
    """Return Bemis–Murcko scaffold SMILES, or empty string if unavailable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception:
        return ""


def sequence_cluster_id(sequence: str, *, k: int = 3) -> str:
    """
    Lightweight sequence cluster key via sorted unique k-mers.

    Not a full MMSeqs cluster; sufficient to keep near-identical sequences together.
    """
    seq = sequence.upper().replace(" ", "")
    if len(seq) < k:
        return seq
    kmers = {seq[i : i + k] for i in range(len(seq) - k + 1)}
    # Prefix with length bucket so distant lengths rarely collide into same cluster
    length_bucket = len(seq) // 10
    return f"L{length_bucket}:" + ",".join(sorted(kmers)[:32])


def group_split(
    df: pd.DataFrame,
    *,
    group_col: str,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split so that all rows sharing `group_col` fall entirely in train or test.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    groups = sorted(df[group_col].astype(str).unique().tolist())
    # Deterministic shuffle via seeded RandomState
    rng = pd.Series(groups).sample(frac=1.0, random_state=seed)
    n_test = max(1, int(round(len(rng) * test_fraction)))
    test_groups = set(rng.iloc[:n_test].tolist())
    test_mask = df[group_col].astype(str).isin(test_groups)
    train = df.loc[~test_mask].reset_index(drop=True)
    test = df.loc[test_mask].reset_index(drop=True)
    return train, test


def scaffold_split(
    df: pd.DataFrame,
    *,
    smiles_col: str = "smiles",
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["_scaffold"] = work[smiles_col].astype(str).map(bemis_murcko_scaffold)
    train, test = group_split(
        work, group_col="_scaffold", test_fraction=test_fraction, seed=seed
    )
    return train.drop(columns=["_scaffold"]), test.drop(columns=["_scaffold"])


def sequence_cluster_split(
    df: pd.DataFrame,
    *,
    sequence_col: str = "sequence",
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["_cluster"] = work[sequence_col].astype(str).map(sequence_cluster_id)
    train, test = group_split(
        work, group_col="_cluster", test_fraction=test_fraction, seed=seed
    )
    return train.drop(columns=["_cluster"]), test.drop(columns=["_cluster"])


def assert_no_group_leakage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    group_values_train: set[Hashable],
    group_values_test: set[Hashable],
) -> None:
    overlap = group_values_train & group_values_test
    if overlap:
        raise AssertionError(f"leakage: {len(overlap)} shared groups")
