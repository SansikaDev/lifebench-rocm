"""Ensure scaffold / sequence-cluster splits do not leak groups."""

from __future__ import annotations

import pandas as pd

from lifebench.data.splits import (
    bemis_murcko_scaffold,
    scaffold_split,
    sequence_cluster_id,
    sequence_cluster_split,
)


def test_scaffold_split_no_scaffold_leakage() -> None:
    rows = []
    # Two scaffolds: ethanol-like (no ring) and benzene derivatives
    smiles_a = ["CCO", "CCCO", "CCCCO"]  # aliphatic alcohols → similar/empty scaffolds
    smiles_b = ["c1ccccc1", "c1ccccc1O", "c1ccccc1N"]
    for i, s in enumerate(smiles_a + smiles_b):
        rows.append({"smiles": s, "id": i})
    df = pd.DataFrame(rows)
    train, test = scaffold_split(df, smiles_col="smiles", test_fraction=0.5, seed=0)
    train_sc = {bemis_murcko_scaffold(s) for s in train["smiles"]}
    test_sc = {bemis_murcko_scaffold(s) for s in test["smiles"]}
    assert train_sc.isdisjoint(test_sc)
    assert len(train) + len(test) == len(df)


def test_sequence_cluster_split_no_cluster_leakage() -> None:
    seqs = [
        "ACDEFGHIKLMNPQRSTVWYACDE",
        "ACDEFGHIKLMNPQRSTVWYACDF",  # near-duplicate → same-ish cluster
        "GGGGGGGGGGGGGGGGGGGGGGGG",
        "GGGGGGGGGGGGGGGGGGGGGGGA",
        "QQQQQQQQQQQQQQQQQQQQQQQQ",
        "QQQQQQQQQQQQQQQQQQQQQQQA",
    ]
    df = pd.DataFrame({"sequence": seqs, "id": range(len(seqs))})
    train, test = sequence_cluster_split(
        df, sequence_col="sequence", test_fraction=0.4, seed=1
    )
    train_c = {sequence_cluster_id(s) for s in train["sequence"]}
    test_c = {sequence_cluster_id(s) for s in test["sequence"]}
    assert train_c.isdisjoint(test_c)
    assert len(train) + len(test) == len(df)
