"""Timer tests with a fake workload (no GPU required)."""

from __future__ import annotations

import time

import pytest
import torch

from lifebench.bench.timer import measure_compile, synchronize, time_callable


def test_time_callable_excludes_warmup_and_returns_repeats() -> None:
    device = torch.device("cpu")
    calls = {"n": 0}

    def workload() -> None:
        calls["n"] += 1
        time.sleep(0.01)

    result = time_callable(workload, device=device, warmup_steps=2, repeats=3)
    assert calls["n"] == 5  # 2 warm-up + 3 timed
    assert result.warmup_steps == 2
    assert result.repeats == 3
    assert len(result.times_s) == 3
    assert result.mean_s > 0
    assert result.std_s >= 0
    assert all(t >= 0.005 for t in result.times_s)


def test_time_callable_rejects_few_repeats() -> None:
    with pytest.raises(ValueError, match="repeats"):
        time_callable(lambda: None, device=torch.device("cpu"), warmup_steps=0, repeats=2)


def test_synchronize_cpu_is_noop() -> None:
    synchronize(torch.device("cpu"))


def test_synchronize_mps_if_available() -> None:
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    synchronize(torch.device("mps"))


def test_measure_compile_records_positive_time() -> None:
    device = torch.device("cpu")
    marker = {"built": False}

    def compile_fn() -> str:
        time.sleep(0.01)
        marker["built"] = True
        return "compiled"

    obj, timing = measure_compile(compile_fn, device=device)
    assert obj == "compiled"
    assert marker["built"] is True
    assert timing.compiled is True
    assert timing.compile_time_s >= 0.005
