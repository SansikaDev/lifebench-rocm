"""PyTorch Dataset / DataLoader for synthetic or Parquet protein sequences."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from lifebench.models.esm2 import make_synthetic_batch

AA = list("ACDEFGHIKLMNPQRSTVWY")


class TokenBatchDataset(Dataset[dict[str, torch.Tensor]]):
    """Holds a single prebuilt batch repeated for DataLoader compatibility."""

    def __init__(self, batch: dict[str, torch.Tensor], length: int = 64) -> None:
        self._batch = batch
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # Return row slices so DataLoader can re-collate; for synthetic we collate custom.
        return {
            "tokens": self._batch["tokens"][index % self._batch["tokens"].shape[0]],
            "attention_mask": self._batch["attention_mask"][
                index % self._batch["attention_mask"].shape[0]
            ],
        }


def _collate(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    tokens = torch.stack([r["tokens"] for r in rows], dim=0)
    mask = torch.stack([r["attention_mask"] for r in rows], dim=0)
    return {"tokens": tokens, "attention_mask": mask}


def encode_sequences_with_alphabet(
    sequences: list[str],
    alphabet: Any,
    *,
    max_len: int,
) -> dict[str, torch.Tensor]:
    """Encode protein sequences with ESM alphabet; pad/truncate to max_len."""
    pad_idx = alphabet.padding_idx
    batch_size = len(sequences)
    tokens = torch.full((batch_size, max_len), pad_idx, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)
    for i, seq in enumerate(sequences):
        ids: list[int] = []
        for ch in seq.upper()[: max_len - 2]:
            idx = alphabet.get_idx(ch)
            ids.append(idx)
        # leave room conceptually for cls/eos; store content from 0 for throughput
        n = min(len(ids), max_len)
        if n:
            tokens[i, :n] = torch.tensor(ids[:n], dtype=torch.long)
            attention_mask[i, :n] = 1
    return {"tokens": tokens, "attention_mask": attention_mask, "padding_idx": pad_idx}


def load_parquet_sequences(path: Path, limit: int | None = None) -> list[str]:
    df = pd.read_parquet(path)
    col = "sequence" if "sequence" in df.columns else None
    if col is None and "target_sequence" in df.columns:
        col = "target_sequence"
    if col is None:
        raise ValueError(f"parquet missing sequence column: {path}")
    seqs = df[col].astype(str).tolist()
    if limit is not None:
        seqs = seqs[:limit]
    return seqs


def build_batch_from_config(cfg: dict[str, Any], alphabet: Any) -> dict[str, torch.Tensor]:
    """Build one benchmark batch from synthetic data or parquet."""
    data_cfg = cfg["data"]
    source = data_cfg.get("source", "synthetic")
    batch_size = int(data_cfg["batch_size"])
    seq_len = int(data_cfg.get("seq_len", 128))
    seed = int(cfg["seed"])

    if source == "synthetic":
        return make_synthetic_batch(
            alphabet, batch_size=batch_size, seq_len=seq_len, seed=seed
        )

    if source == "parquet":
        path = Path(data_cfg["parquet_path"])
        seqs = load_parquet_sequences(path, limit=batch_size)
        if len(seqs) < batch_size:
            # repeat to fill batch; still real sequences, not invented metrics
            while len(seqs) < batch_size:
                seqs.extend(seqs[: batch_size - len(seqs)])
        return encode_sequences_with_alphabet(seqs[:batch_size], alphabet, max_len=seq_len)

    raise ValueError(f"unsupported data.source: {source}")


def build_dataloader(cfg: dict[str, Any], alphabet: Any) -> DataLoader[dict[str, torch.Tensor]]:
    batch = build_batch_from_config(cfg, alphabet)
    dl_cfg = cfg.get("dataloader", {})
    num_workers = int(dl_cfg.get("num_workers", 0))
    pin_memory = bool(dl_cfg.get("pin_memory", False))
    prefetch = dl_cfg.get("prefetch_factor", None)

    dataset = TokenBatchDataset(batch, length=max(64, int(cfg["data"]["batch_size"]) * 4))
    kwargs: dict[str, Any] = {
        "batch_size": int(cfg["data"]["batch_size"]),
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": _collate,
        "drop_last": True,
    }
    if num_workers > 0 and prefetch is not None:
        kwargs["prefetch_factor"] = int(prefetch)
    loader = DataLoader(dataset, **kwargs)
    # stash padding idx for runner
    loader.padding_idx = batch["padding_idx"]  # type: ignore[attr-defined]
    loader.reference_batch = batch  # type: ignore[attr-defined]
    return loader
