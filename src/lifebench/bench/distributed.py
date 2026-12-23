"""DDP / FSDP helpers and scaling-efficiency reporting."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass(frozen=True)
class DistContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    backend: str | None
    skipped_reason: str | None = None


def cuda_device_count() -> int:
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


def init_distributed(cfg: dict[str, Any]) -> DistContext:
    """
    Initialise process group when ddp/fsdp requested.

    If fewer than 2 GPUs are visible, skip gracefully.
    """
    want_ddp = bool(cfg.get("ddp", False))
    want_fsdp = bool(cfg.get("fsdp", False))
    if not want_ddp and not want_fsdp:
        return DistContext(False, 0, 1, 0, None)

    n_gpu = cuda_device_count()
    if n_gpu < 2:
        return DistContext(
            enabled=False,
            rank=0,
            world_size=1,
            local_rank=0,
            backend=None,
            skipped_reason=f"multi_gpu_requested_but_device_count={n_gpu}",
        )

    if not dist.is_initialized():
        # torchrun sets env; fall back to single-process init only if already launched
        if "RANK" not in os.environ:
            return DistContext(
                enabled=False,
                rank=0,
                world_size=1,
                local_rank=0,
                backend=None,
                skipped_reason="ddp_fsdp_requires_torchrun_env",
            )
        backend = "nccl"
        dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return DistContext(True, rank, world_size, local_rank, "nccl")


def wrap_ddp(model: torch.nn.Module, local_rank: int) -> torch.nn.Module:
    return DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)


def wrap_fsdp(model: torch.nn.Module, *, bf16: bool) -> torch.nn.Module:
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision

    mp = None
    if bf16:
        mp = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    return FSDP(model, mixed_precision=mp)


def scaling_efficiency(
    *,
    throughput_1gpu: float | None,
    throughput_ngpu: float | None,
    world_size: int,
) -> float | None:
    """Efficiency = (throughput_n / throughput_1) / world_size. None if missing inputs."""
    if throughput_1gpu is None or throughput_ngpu is None or world_size < 1:
        return None
    if throughput_1gpu <= 0:
        return None
    return float((throughput_ngpu / throughput_1gpu) / world_size)


def cleanup_distributed(ctx: DistContext) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.destroy_process_group()
