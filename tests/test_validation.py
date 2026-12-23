"""Deliberately broken rows for every validation check."""

from __future__ import annotations

from lifebench.data.binding import validate_binding
from lifebench.data.molecules import validate_molecules
from lifebench.data.structures import sequence_problems, validate_structures


def test_molecule_empty_smiles() -> None:
    report = validate_molecules(
        [{"molecule_id": "a", "smiles": ""}, {"molecule_id": "b", "smiles": "CCO"}]
    )
    assert report.problem_counts.get("empty_smiles", 0) == 1
    assert report.n_valid == 1
    assert report.n_rejected == 1


def test_molecule_invalid_smiles() -> None:
    report = validate_molecules(
        [
            {"molecule_id": "a", "smiles": "not_a_molecule%%%"},
            {"molecule_id": "b", "smiles": "c1ccccc1"},
        ]
    )
    assert report.problem_counts.get("invalid_smiles", 0) == 1
    assert report.n_valid == 1


def test_molecule_duplicate_after_canonicalisation() -> None:
    # CCO and OCC canonicalise to the same SMILES
    report = validate_molecules(
        [
            {"molecule_id": "a", "smiles": "CCO"},
            {"molecule_id": "b", "smiles": "OCC"},
            {"molecule_id": "c", "smiles": "c1ccccc1"},
        ]
    )
    assert report.problem_counts.get("duplicate_canonical_smiles", 0) == 1
    assert report.n_valid == 2
    assert report.n_rejected == 1


def test_structure_missing_residues() -> None:
    assert "missing_residues" in sequence_problems("ACDEFXGHIK")
    report = validate_structures(
        [
            {
                "structure_id": "s1",
                "sequence": "ACDEFXGHIK",
                "source_format": "fasta",
            },
            {
                "structure_id": "s2",
                "sequence": "ACDEFGHIK",
                "source_format": "fasta",
            },
        ]
    )
    assert report.problem_counts.get("missing_residues", 0) == 1
    assert report.n_valid == 1


def test_structure_non_standard_residues() -> None:
    assert "non_standard_residues" in sequence_problems("ACDEFGHIKB")
    report = validate_structures(
        [
            {
                "structure_id": "s1",
                "sequence": "ACDEFGHIKB",
                "source_format": "fasta",
            }
        ]
    )
    assert report.problem_counts.get("non_standard_residues", 0) == 1
    assert report.n_valid == 0


def test_structure_chain_break() -> None:
    assert "chain_break" in sequence_problems("ACDE---FHIK")
    report = validate_structures(
        [
            {
                "structure_id": "s1",
                "sequence": "ACDE---FHIK",
                "source_format": "fasta",
            }
        ]
    )
    assert report.problem_counts.get("chain_break", 0) == 1
    # also missing_residues because of '-'
    assert report.n_rejected == 1


def test_binding_mixed_units_converted() -> None:
    report = validate_binding(
        [
            {
                "assay_id": "1",
                "molecule_id": "m1",
                "target_id": "t1",
                "smiles": "CCO",
                "activity_type": "Ki",
                "activity_value": 1.0,
                "activity_unit": "uM",
            },
            {
                "assay_id": "2",
                "molecule_id": "m2",
                "target_id": "t2",
                "smiles": "c1ccccc1",
                "activity_type": "Kd",
                "activity_value": 1000.0,
                "activity_unit": "nM",
            },
        ]
    )
    assert report.n_valid == 2
    # 1 uM == 1000 nM
    nm_vals = set(report.valid["activity_value_nm"].tolist())
    assert 1000.0 in nm_vals


def test_binding_non_positive() -> None:
    report = validate_binding(
        [
            {
                "assay_id": "1",
                "molecule_id": "m1",
                "target_id": "t1",
                "smiles": "CCO",
                "activity_type": "Ki",
                "activity_value": -5.0,
                "activity_unit": "nM",
            }
        ]
    )
    assert report.problem_counts.get("non_positive_activity", 0) == 1
    assert report.n_valid == 0


def test_binding_duplicate_target_ligand() -> None:
    report = validate_binding(
        [
            {
                "assay_id": "1",
                "molecule_id": "m1",
                "target_id": "t1",
                "smiles": "CCO",
                "activity_type": "Ki",
                "activity_value": 10.0,
                "activity_unit": "nM",
            },
            {
                "assay_id": "2",
                "molecule_id": "m2",
                "target_id": "t1",
                "smiles": "OCC",  # same canonical as CCO
                "activity_type": "Kd",
                "activity_value": 20.0,
                "activity_unit": "nM",
            },
        ]
    )
    assert report.problem_counts.get("duplicate_target_ligand", 0) == 1
    assert report.n_valid == 1
    assert report.n_rejected == 1


def test_validation_report_json_counts() -> None:
    report = validate_molecules(
        [
            {"molecule_id": "a", "smiles": ""},
            {"molecule_id": "b", "smiles": "notreal"},
        ]
    )
    payload = report.to_json_dict()
    assert payload["n_input"] == 2
    assert payload["n_rejected"] == 2
    assert "empty_smiles" in payload["problem_counts"]
    assert "invalid_smiles" in payload["problem_counts"]
