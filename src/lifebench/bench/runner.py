"""YAML-driven ESM-2 train/infer benchmark runner."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

from lifebench.bench.distributed import (
    cleanup_distributed,
    init_distributed,
    scaling_efficiency,
    wrap_ddp,
    wrap_fsdp,
)
from lifebench.bench.metrics import (
    count_non_padding_tokens,
    memory_stats,
    reset_peak_memory,
    sample_mps_memory,
    step_metrics,
    utilisation_placeholder,
)
from lifebench.bench.profiler import run_profiler
from lifebench.bench.timer import measure_compile, synchronize, time_callable
from lifebench.data.dataset import build_batch_from_config
from lifebench.models.esm2 import build_esm2, infer_step, train_step

logger = logging.getLogger(__name__)


def load_config(path: Path) -> dict[str, Any]:
    with path.open() as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    if "seed" not in cfg:
        raise ValueError("config requires fixed seed")
    return cfg


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str, local_rank: int = 0) -> torch.device:
    if name == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda", local_rank)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            logger.warning(
                "config.device=cuda but CUDA/ROCm is unavailable; using Apple MPS"
            )
            return torch.device("mps")
        raise RuntimeError(
            "config.device=cuda but neither CUDA/ROCm nor MPS is available "
            "(ROCm builds still expose the cuda API namespace)"
        )
    return torch.device(name)


def git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def env_metadata(device: torch.device) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": git_commit(),
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
    }
    meta["device"] = str(device)
    if device.type == "cuda" and torch.cuda.is_available():
        meta["gpu_name"] = torch.cuda.get_device_name(device)
        meta["gpu_count"] = torch.cuda.device_count()
    elif device.type == "mps":
        meta["gpu_name"] = _apple_gpu_name()
        meta["gpu_count"] = 1
        meta["mps_available"] = True
    else:
        meta["gpu_name"] = None
        meta["gpu_count"] = 0
    return meta


def _apple_gpu_name() -> str:
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if brand:
            return f"{brand} (MPS)"
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return "Apple GPU (MPS)"


def _configure_sdpa(enabled: bool) -> None:
    if not hasattr(torch.backends, "cuda"):
        return
    torch.backends.cuda.enable_flash_sdp(enabled)
    torch.backends.cuda.enable_mem_efficient_sdp(enabled)
    torch.backends.cuda.enable_math_sdp(True)


def _autocast_dtype(cfg: dict[str, Any]) -> torch.dtype | None:
    if cfg.get("bf16") or str(cfg.get("precision", "fp32")) == "bf16":
        return torch.bfloat16
    if str(cfg.get("precision", "")) == "fp16":
        return torch.float16
    return None


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def _bench_mode(
    *,
    mode: str,
    model: torch.nn.Module,
    tokens: torch.Tensor,
    attention_mask: torch.Tensor,
    padding_idx: int,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    dtype: torch.dtype | None,
    warmup_steps: int,
    repeats: int,
) -> dict[str, Any]:
    non_pad = count_non_padding_tokens(attention_mask)
    batch_size = int(tokens.shape[0])

    def step() -> None:
        if mode == "infer":
            with torch.no_grad():
                if dtype is None:
                    infer_step(_unwrap(model), tokens)
                else:
                    with torch.autocast(device_type=device.type, dtype=dtype):
                        infer_step(_unwrap(model), tokens)
        elif mode == "train":
            assert optimizer is not None
            if dtype is None:
                train_step(_unwrap(model), tokens, optimizer, padding_idx=padding_idx)
            else:
                with torch.autocast(device_type=device.type, dtype=dtype):
                    train_step(_unwrap(model), tokens, optimizer, padding_idx=padding_idx)
        else:
            raise ValueError(f"unknown mode: {mode}")
        if device.type == "mps":
            sample_mps_memory()

    reset_peak_memory(device)
    synchronize(device)
    timing = time_callable(
        step, device=device, warmup_steps=warmup_steps, repeats=repeats
    )
    metrics = step_metrics(timing=timing, batch_size=batch_size, non_pad_tokens=non_pad)
    mem = memory_stats(device)
    return {
        "timing": {
            "times_s": timing.times_s,
            "mean_s": timing.mean_s,
            "std_s": timing.std_s,
            "warmup_steps": timing.warmup_steps,
            "repeats": timing.repeats,
        },
        "metrics": {**metrics, **mem, **utilisation_placeholder()},
    }


def run_benchmark(config_path: Path, results_dir: Path) -> dict[str, Any]:
    """Run one config; write JSON under results_dir; return the payload."""
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    dist_ctx = init_distributed(cfg)
    device = resolve_device(str(cfg.get("device", "cuda")), local_rank=dist_ctx.local_rank)

    _configure_sdpa(bool(cfg.get("sdpa", False)))

    bundle = build_esm2(
        str(cfg["model"].get("size", "8M")),
        load_pretrained=bool(cfg["model"].get("load_pretrained", False)),
    )
    model = bundle.model.to(device)

    compile_time_s: float | None = None
    batch = build_batch_from_config(cfg, bundle.alphabet)
    tokens = batch["tokens"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    padding_idx = int(batch["padding_idx"])
    dtype = _autocast_dtype(cfg)

    # Compile timing separated from steady-state
    if cfg.get("compile"):
        def _compile() -> torch.nn.Module:
            return torch.compile(model)  # type: ignore[no-untyped-call]

        def _first_run() -> None:
            with torch.no_grad():
                if dtype is None:
                    infer_step(model, tokens)
                else:
                    with torch.autocast(device_type=device.type, dtype=dtype):
                        infer_step(model, tokens)

        model, compile_timing = measure_compile(
            _compile, device=device, warmup_callable=_first_run
        )
        compile_time_s = compile_timing.compile_time_s

    if dist_ctx.enabled:
        if cfg.get("fsdp"):
            model = wrap_fsdp(model, bf16=bool(cfg.get("bf16", False)))
        elif cfg.get("ddp"):
            model = wrap_ddp(model, dist_ctx.local_rank)

    lr = float(cfg.get("optim", {}).get("lr", 1e-4))
    optimizer = torch.optim.AdamW(_unwrap(model).parameters(), lr=lr)

    bench_cfg = cfg.get("bench", {})
    warmup_steps = int(bench_cfg.get("warmup_steps", 5))
    repeats = int(bench_cfg.get("repeats", 3))
    modes = list(cfg.get("modes", ["infer"]))

    mode_results: dict[str, Any] = {}
    for mode in modes:
        mode_results[mode] = _bench_mode(
            mode=mode,
            model=model,
            tokens=tokens,
            attention_mask=attention_mask,
            padding_idx=padding_idx,
            optimizer=optimizer if mode == "train" else None,
            device=device,
            dtype=dtype,
            warmup_steps=warmup_steps,
            repeats=repeats,
        )

    profile_summary: dict[str, Any] = {"enabled": False}
    if bench_cfg.get("profile"):
        def _prof_step() -> None:
            with torch.no_grad():
                infer_step(_unwrap(model), tokens)

        profile_summary = run_profiler(
            _prof_step,
            enabled=True,
            trace_dir=results_dir / "traces" / config_path.stem,
            steps=5,
        )

    # Scaling efficiency vs 1 GPU: only meaningful when multi-GPU ran
    scale: dict[str, Any] = {
        "world_size": dist_ctx.world_size,
        "ddp": bool(cfg.get("ddp", False)),
        "fsdp": bool(cfg.get("fsdp", False)),
        "dist_enabled": dist_ctx.enabled,
        "skipped_reason": dist_ctx.skipped_reason,
        "scaling_efficiency": None,
        "baseline_1gpu_tokens_per_s": None,
    }
    baseline_path = results_dir / "baseline_fp32.json"
    if dist_ctx.enabled and baseline_path.exists():
        with baseline_path.open() as f:
            baseline = json.load(f)
        base_tok = (
            baseline.get("modes", {})
            .get("infer", {})
            .get("metrics", {})
            .get("tokens_per_s_mean")
        )
        cur_tok = (
            mode_results.get("infer", {})
            .get("metrics", {})
            .get("tokens_per_s_mean")
        )
        scale["baseline_1gpu_tokens_per_s"] = base_tok
        scale["scaling_efficiency"] = scaling_efficiency(
            throughput_1gpu=base_tok,
            throughput_ngpu=cur_tok,
            world_size=dist_ctx.world_size,
        )

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config": cfg,
        "env": env_metadata(device),
        "compile_time_s": compile_time_s,
        "modes": mode_results,
        "profile": profile_summary,
        "distributed": scale,
        "dataloader": cfg.get("dataloader", {}),
        "flags": {
            "bf16": bool(cfg.get("bf16", False)),
            "sdpa": bool(cfg.get("sdpa", False)),
            "compile": bool(cfg.get("compile", False)),
            "ddp": bool(cfg.get("ddp", False)),
            "fsdp": bool(cfg.get("fsdp", False)),
        },
    }

    if dist_ctx.rank == 0:
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / f"{config_path.stem}.json"
        with out_path.open("w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        logger.info("wrote %s", out_path)

    cleanup_distributed(dist_ctx)
    return payload
