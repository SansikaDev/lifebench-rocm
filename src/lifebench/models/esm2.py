"""ESM-2 8M loaders and train/infer step helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

# fair-esm architecture for esm2_t6_8M_UR50D
ESM2_8M = {"num_layers": 6, "embed_dim": 320, "attention_heads": 20}
ESM2_35M = {"num_layers": 12, "embed_dim": 480, "attention_heads": 20}

SIZE_PRESETS = {
    "8M": ESM2_8M,
    "35M": ESM2_35M,
}


@dataclass
class Esm2Bundle:
    model: nn.Module
    alphabet: Any
    batch_converter: Any
    size: str


def _build_alphabet():
    import esm

    return esm.Alphabet.from_architecture("ESM-1b")


def build_esm2(
    size: str = "8M",
    *,
    load_pretrained: bool = False,
) -> Esm2Bundle:
    """
    Build ESM-2. By default constructs architecture without downloading weights
    so synthetic benches work offline. Set load_pretrained=True for checkpoint.
    """
    import esm
    from esm.model.esm2 import ESM2

    if size not in SIZE_PRESETS:
        raise ValueError(f"unsupported ESM-2 size: {size}")

    alphabet = _build_alphabet()
    batch_converter = alphabet.get_batch_converter()

    if load_pretrained:
        if size == "8M":
            model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        elif size == "35M":
            model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        else:
            raise ValueError(f"no pretrained mapping for size={size}")
        batch_converter = alphabet.get_batch_converter()
        return Esm2Bundle(model=model, alphabet=alphabet, batch_converter=batch_converter, size=size)

    cfg = SIZE_PRESETS[size]
    model = ESM2(
        num_layers=cfg["num_layers"],
        embed_dim=cfg["embed_dim"],
        attention_heads=cfg["attention_heads"],
        alphabet=alphabet,
        token_dropout=False,
    )
    return Esm2Bundle(model=model, alphabet=alphabet, batch_converter=batch_converter, size=size)


def make_synthetic_batch(
    alphabet: Any,
    *,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Synthetic token batch with padding mask (last 10% padded when seq_len>10)."""
    g = torch.Generator().manual_seed(seed)
    # reserve 0 for padding; sample from rest of vocab
    vocab = alphabet.all_toks
    pad_idx = alphabet.padding_idx
    # usable amino-acid tokens
    aa_indices = [
        alphabet.get_idx(t)
        for t in alphabet.standard_toks
        if alphabet.get_idx(t) != pad_idx
    ]
    aa_tensor = torch.tensor(aa_indices, dtype=torch.long)
    choices = torch.randint(0, len(aa_tensor), (batch_size, seq_len), generator=g)
    tokens = aa_tensor[choices]
    # BOS / EOS style: leave as content tokens for throughput; mask padding tail
    pad_start = max(1, int(seq_len * 0.9))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    if pad_start < seq_len:
        tokens[:, pad_start:] = pad_idx
        attention_mask[:, pad_start:] = 0
    return {"tokens": tokens, "attention_mask": attention_mask, "padding_idx": pad_idx}


def infer_step(model: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Forward pass without grad; returns logits."""
    model.eval()
    with torch.no_grad():
        out = model(tokens, repr_layers=[], return_contacts=False)
    return out["logits"]


def train_step(
    model: nn.Module,
    tokens: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    padding_idx: int,
) -> torch.Tensor:
    """
    One MLM-style training step: predict tokens at random masked positions.

    Masks ~15% non-pad tokens; cross-entropy over masked positions only.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)

    device = tokens.device
    non_pad = tokens.ne(padding_idx)
    # Bernoulli mask among non-pad
    rand = torch.rand(tokens.shape, device=device)
    mask = (rand < 0.15) & non_pad
    if not mask.any():
        # ensure at least one masked position for a stable loss
        flat = non_pad.view(-1).nonzero(as_tuple=False)
        if flat.numel() == 0:
            raise RuntimeError("batch has no non-padding tokens")
        idx = flat[0].item()
        mask = torch.zeros_like(non_pad)
        mask.view(-1)[idx] = True

    masked_tokens = tokens.clone()
    mask_idx = getattr(model, "mask_idx", None)
    if mask_idx is None:
        # fair-esm ESM2 stores mask on alphabet; use common default 32 if missing
        mask_idx = 32
    masked_tokens = masked_tokens.masked_fill(mask, int(mask_idx))

    out = model(masked_tokens, repr_layers=[], return_contacts=False)
    logits = out["logits"]  # [B, L, V]
    loss = nn.functional.cross_entropy(
        logits[mask],
        tokens[mask],
    )
    loss.backward()
    optimizer.step()
    return loss.detach()
