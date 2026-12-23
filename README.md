# lifebench-rocm

Reproducible **ESM-2** train/infer benchmarks on **AMD Instinct** GPUs (ROCm PyTorch).

## Results

Measured on **Apple M2 Pro (MPS)**, PyTorch 2.15.0, git `bb3fc73`. This host has no ROCm / Instinct GPU, so the runner used MPS. Each config was run **3 times**; each run used 5 warm-up steps, device sync, and 3 timed repeats. tokens/s exclude padding.

| Config | Mode | tokens/s (mean ± std) | Speed-up vs baseline | Peak alloc (MiB) | Compile (s) |
| --- | --- | --- | --- | --- | --- |
| baseline_fp32 | infer | 55079.422 ± 339.197 | 1.000 | 117.366 | — |
| baseline_fp32 | train | 16630.263 ± 227.758 | 1.000 | 117.679 | — |
| bf16 | infer | 36626.592 ± 4909.597 | 0.665 | 116.382 | — |
| bf16 | train | 11947.491 ± 1796.257 | 0.718 | 116.382 | — |
| bf16_sdpa | infer | 39925.992 ± 776.713 | 0.725 | 116.382 | — |
| bf16_sdpa | train | 13105.376 ± 195.267 | 0.788 | 116.382 | — |
| bf16_sdpa_compile | infer | 69979.296 ± 790.970 | 1.271 | 116.425 | 0.213 ± 0.325 |
| bf16_sdpa_compile | train | 19467.645 ± 248.814 | 1.171 | 116.382 | 0.213 ± 0.325 |
| ddp | infer | 40311.660 ± 542.400 | 0.732 | 116.382 | — |
| ddp | train | 12976.412 ± 745.133 | 0.780 | 116.382 | — |
| fsdp | infer | 39713.659 ± 685.997 | 0.721 | 116.382 | — |
| fsdp | train | 13248.670 ± 188.342 | 0.797 | 116.382 | — |

Peak memory on MPS is sampled allocated bytes after timed steps (CUDA peak counters are unavailable here). `ddp` / `fsdp` requested multi-GPU and skipped (`device_count=0`); those rows are single-device bf16+SDPA runs. Instinct / ROCm numbers still need a run on that hardware (`make sweep && make report`).

## What this project is

LifeBench-ROCm is a **performance lab** for protein language-model work on AMD hardware.

It times **ESM-2 (8M)** training and inference from YAML configs, checks life-science tables (molecules, structures, binding affinities), and writes a report of speed-up versus an fp32 baseline.

```mermaid
flowchart TB
  subgraph people [Who uses it]
    Eng[Performance engineer]
    Sci[Life-science data owner]
  end

  subgraph lab [LifeBench-ROCm]
    YAML[YAML configs + fixed seed]
    CLI[lifebench CLI]
    Val[Data validation]
    Bench[ESM-2 timer / metrics]
    Rep[Report generator]
  end

  GPU[AMD Instinct GPU + ROCm PyTorch]
  JSON[results/*.json]
  MD[results/report.md]

  Eng --> YAML
  Sci --> Val
  YAML --> CLI
  CLI --> Val
  CLI --> Bench
  Bench --> GPU
  Bench --> JSON
  Val --> JSON
  JSON --> Rep
  Rep --> MD
```

### What you get from a run

| Output | Meaning |
| --- | --- |
| Step time | Wall-clock seconds for one train or infer step after warm-up |
| Sequences/s | `batch_size / step_time` |
| Tokens/s | Non-padding tokens / step_time |
| Peak memory | Peak allocated / reserved GPU bytes |
| Compile time | `torch.compile` + first compiled call, kept separate from steady-state speed |
| Metadata | GPU name, ROCm/HIP + PyTorch versions, git commit, full config |

## How a benchmark flows

```mermaid
flowchart LR
  CFG[YAML config] --> SEED[Set seed]
  SEED --> DATA[Synthetic batch or Parquet]
  DATA --> MODEL[ESM-2 8M]
  MODEL --> FLAGS{Optional flags}
  FLAGS --> BF16[bf16 autocast]
  FLAGS --> SDPA[SDPA kernels]
  FLAGS --> COMP[torch.compile]
  FLAGS --> DIST[DDP or FSDP]
  BF16 --> WARM[Warm-up steps excluded]
  SDPA --> WARM
  COMP --> WARM
  DIST --> WARM
  WARM --> SYNC["torch.cuda.synchronize"]
  SYNC --> TIME[Time ≥ 3 repeats]
  TIME --> MET[tokens/s, memory, mean ± std]
  MET --> OUT[JSON + report.md]
```

Timing rules:

1. Fixed seed from YAML.
2. Warm-up steps excluded.
3. GPU sync before and after each timed region.
4. Mean and standard deviation over at least 3 repeats.
5. Every result JSON logs GPU, versions, git commit, and the full config.

## Data pipeline

Bad rows are **logged, counted, and kept in a reject table**. They are never silently dropped.

```mermaid
flowchart TB
  RAW[Molecules / PDB-mmCIF / BindingDB-like TSV]
  RAW --> MOL[SMILES checks]
  RAW --> STR[Sequence / structure checks]
  RAW --> BIND[Affinity unit + pair checks]
  MOL --> Q{Pass schema?}
  STR --> Q
  BIND --> Q
  Q -->|no| REJ[Rejected rows + reason counts]
  Q -->|yes| CLEAN[Clean Parquet]
  CLEAN --> SPLIT[Train / test split]
  SPLIT --> SC[Molecule scaffolds]
  SPLIT --> CL[Protein sequence clusters]
  REJ --> VR[results/validation_report.json]
```

| Dataset | Checks |
| --- | --- |
| Molecules | Empty SMILES, invalid SMILES, duplicates after RDKit canonicalisation |
| Structures | Missing residues, non-standard residues, chain breaks |
| Binding | Mixed units (nM/µM → nM), non-positive values, duplicate target–ligand pairs |

Splits keep the same Bemis–Murcko scaffold or sequence cluster on one side of train/test so near-duplicates do not leak.

## Repo map

```mermaid
flowchart TB
  subgraph entry [Entry]
    MK[Makefile]
    CLI[src/lifebench/cli.py]
    SW[scripts/sweep.py]
  end

  subgraph core [src/lifebench]
    DATA[data: validate, download, splits, dataset]
    MOD[models/esm2.py]
    BENCH[bench: timer, metrics, profiler, runner, distributed]
    REP[report: aggregate, plots]
  end

  CFG[configs/*.yaml]
  TST[tests/]
  DOC[docs/METHODS.md]
  RES[results/]

  MK --> CLI
  MK --> SW
  CFG --> CLI
  SW --> BENCH
  CLI --> DATA
  CLI --> BENCH
  CLI --> REP
  BENCH --> MOD
  BENCH --> DATA
  REP --> RES
  TST --> DATA
  TST --> BENCH
  DOC --> MK
```

```
lifebench-rocm/
├── configs/          # one YAML per experiment (seed + flags)
├── src/lifebench/    # CLI, data, ESM-2, bench, report
├── tests/            # timer, metrics, validation, splits
├── scripts/sweep.py  # all configs × 3 runs
├── docs/METHODS.md   # what was measured and why
└── results/          # raw JSON + report.md (after a real run)
```

## Config flags

Each optimisation can be switched on its own.

```mermaid
flowchart LR
  BASE[baseline_fp32] --> BF16[bf16.yaml]
  BASE --> SDPA[bf16_sdpa.yaml]
  SDPA --> COMP[bf16_sdpa_compile.yaml]
  BASE --> DDP[ddp.yaml]
  BASE --> FSDP[fsdp.yaml]
```

| Flag | Effect |
| --- | --- |
| `bf16` | Autocast to bfloat16 |
| `sdpa` | Prefer flash / memory-efficient attention backends |
| `compile` | `torch.compile`; compile time stored separately |
| `dataloader.*` | `num_workers`, `pin_memory`, `prefetch_factor` |
| `ddp` / `fsdp` | Multi-GPU via `torchrun`; skipped if fewer than 2 GPUs |

## One-command rerun

Needs Python ≥ 3.10. Real GPU benches need a ROCm / Instinct machine (`device: cuda`). Unit tests and validation run on CPU.

```bash
pip install -e ".[dev]"
make test
make validate
make prepare-data                       # BindingDB-like subset → data/clean/
make bench                              # CONFIG=configs/baseline_fp32.yaml
make sweep && make report               # all configs × 3 → results/report.md
```

CLI:

```bash
lifebench run --config configs/baseline_fp32.yaml
lifebench validate --report results/validation_report.json
lifebench prepare-data --data-dir data
lifebench report --results-dir results
```

Multi-GPU (when ≥ 2 GPUs):

```bash
torchrun --nproc_per_node=2 -m lifebench.cli run --config configs/ddp.yaml
torchrun --nproc_per_node=2 -m lifebench.cli run --config configs/fsdp.yaml
```

Docker (ROCm host):

```bash
docker build -t lifebench-rocm .
docker run --device=/dev/kfd --device=/dev/dri --group-add video \
  -v "$PWD/results:/workspace/results" lifebench-rocm make sweep report
```

## More detail

- Timing, metrics, and validation protocol: [`docs/METHODS.md`](docs/METHODS.md)
- Agent / contributor rules: [`AGENTS.md`](AGENTS.md)
- Known measurement caveats: [`AI_NOTES.md`](AI_NOTES.md)
