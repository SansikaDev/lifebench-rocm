# Methods

## What we measure

LifeBench times **ESM-2 (8M)** training and inference steps on AMD Instinct GPUs under ROCm PyTorch.

```mermaid
flowchart LR
  BATCH[One batch] --> FWD[Forward]
  FWD --> INF[Infer: logits]
  FWD --> TRN[Train: MLM loss + backward + AdamW]
  INF --> MET[Metrics]
  TRN --> MET
  MET --> T[step time mean ± std]
  MET --> S[sequences / s]
  MET --> K[tokens / s excluding padding]
  MET --> M[peak GPU memory]
```

| Metric | Definition |
| --- | --- |
| Step time | Wall-clock seconds for one train or infer step after warm-up |
| Sequences/s | `batch_size / step_time` |
| Tokens/s | Non-padding tokens in the batch / step_time |
| Peak memory | `torch.cuda.max_memory_allocated` / `max_memory_reserved` |
| Compile time | Wall time for `torch.compile` + first compiled invocation (separate from steady-state) |

## Timing protocol

```mermaid
sequenceDiagram
  participant R as Runner
  participant G as GPU
  R->>R: seed from YAML
  loop warmup_steps
    R->>G: train or infer step
  end
  R->>G: synchronize
  loop repeats ≥ 3
    R->>G: synchronize
    R->>R: start host timer
    R->>G: one step
    R->>G: synchronize
    R->>R: record seconds
  end
  R->>R: mean ± std, throughput, peak memory
  R->>R: write JSON with GPU, versions, git commit, config
```

1. Fixed seed from YAML.
2. Warm-up steps excluded from statistics.
3. `torch.cuda.synchronize()` before and after each timed region.
4. Mean and sample standard deviation over ≥3 repeats.
5. Every result JSON logs GPU name, ROCm/HIP + PyTorch versions, git commit, and the full config.

Missing measurements appear as em-dash in reports. Numbers are never invented.

## Models and modes

- **Inference:** forward only, `torch.no_grad()`.
- **Training:** one masked-language-model step (≈15% mask), AdamW update.
- Default architecture matches `esm2_t6_8M_UR50D` (6 layers, dim 320, 20 heads). Pretrained weights are optional (`model.load_pretrained`).

## Optimisation switches (independent)

```mermaid
flowchart TB
  YAML[YAML] --> P{precision / bf16}
  YAML --> A{sdpa}
  YAML --> C{compile}
  YAML --> D{dataloader}
  YAML --> M{ddp or fsdp}
  P --> RUN[Same ESM-2 step]
  A --> RUN
  C --> RUN
  D --> RUN
  M --> RUN
  RUN --> JSON[Comparable JSON results]
```

- `bf16` / `precision`: autocast dtype
- `sdpa`: enable flash / mem-efficient SDPA backends
- `compile`: `torch.compile` (compile time recorded separately)
- DataLoader: `num_workers`, `pin_memory`, `prefetch_factor`
- `ddp` / `fsdp`: multi-GPU via `torchrun`; skipped gracefully if `<2` GPUs

## Data validation

Rows failing checks are **rejected with counted reasons**, never silently dropped.

```mermaid
flowchart LR
  ROW[Input row] --> C1[Format / schema]
  C1 --> C2[Domain check]
  C2 --> C3[Duplicate check]
  C3 -->|pass| OK[Valid Parquet]
  C3 -->|fail| BAD[Reject + reason]
  BAD --> CNT[problem_counts in JSON]
```

- Molecules: empty SMILES, invalid SMILES, duplicates after RDKit canonicalisation
- Structures: missing residues, non-standard residues, chain breaks
- Binding: unit normalisation (nM/µM/…), non-positive values, duplicate target–ligand pairs

## Splits

```mermaid
flowchart TB
  CLEAN[Clean table] --> G{Group key}
  G -->|molecules| SC[Bemis–Murcko scaffold]
  G -->|proteins| CL[k-mer sequence cluster]
  SC --> SP[Assign whole group to train or test]
  CL --> SP
  SP --> TR[Train Parquet]
  SP --> TE[Test Parquet]
```

Train/test splits keep Bemis–Murcko scaffolds (molecules) or sequence k-mer clusters (proteins) entirely on one side to reduce near-duplicate leakage.
