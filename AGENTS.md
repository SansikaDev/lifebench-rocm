# lifebench-rocm
- Target: AMD Instinct GPUs, ROCm PyTorch. Do not assume CUDA-only libraries.
- Every run is driven by a YAML config with a fixed seed.
- Exclude warm-up steps, call torch.cuda.synchronize() before timing, report mean and std over 3+ runs.
- Log GPU name, ROCm/PyTorch versions, git commit and full config with each result.
- Never invent benchmark numbers. Never silently drop bad data rows; log and count them.
- Every validation check needs a pytest test with a deliberately broken example.
- Keep functions small and typed. Ask before adding a new dependency.