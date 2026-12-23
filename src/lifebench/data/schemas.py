"""Pandera schemas for LifeBench tabular datasets."""

from __future__ import annotations

import pandera.pandas as pa
from pandera.typing import Series


class MoleculeSchema(pa.DataFrameModel):
    molecule_id: Series[str] = pa.Field(nullable=False)
    smiles: Series[str] = pa.Field(nullable=False, str_length={"min_value": 1})
    canonical_smiles: Series[str] = pa.Field(nullable=False, str_length={"min_value": 1})
    num_atoms: Series[int] = pa.Field(ge=1, nullable=False)

    class Config:
        strict = True
        coerce = True


class StructureSchema(pa.DataFrameModel):
    structure_id: Series[str] = pa.Field(nullable=False)
    sequence: Series[str] = pa.Field(nullable=False, str_length={"min_value": 1})
    num_residues: Series[int] = pa.Field(ge=1, nullable=False)
    source_format: Series[str] = pa.Field(isin=["pdb", "mmcif", "fasta"])
    has_chain_break: Series[bool] = pa.Field(nullable=False)

    class Config:
        strict = True
        coerce = True


class BindingSchema(pa.DataFrameModel):
    assay_id: Series[str] = pa.Field(nullable=False)
    molecule_id: Series[str] = pa.Field(nullable=False)
    target_id: Series[str] = pa.Field(nullable=False)
    smiles: Series[str] = pa.Field(nullable=False, str_length={"min_value": 1})
    activity_type: Series[str] = pa.Field(isin=["Ki", "Kd", "IC50", "EC50"])
    activity_value_nm: Series[float] = pa.Field(gt=0.0, nullable=False)
    pactivity: Series[float] = pa.Field(nullable=False)
    sequence: Series[str] = pa.Field(nullable=True)

    class Config:
        strict = True
        coerce = True
