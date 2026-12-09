"""Time-sharing helpers for colocated local RL (Architecture A): alternate GPU residency between
sleeping vLLM rollout servers (level 1/2 offload to host RAM) and the FSDP2 trainer."""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import requests
import torch
import torch.nn as nn

from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.runtime.collectives import barrier
from halo.runtime.consensus import rank0_verdict
from halo.runtime.ranks import is_global_main_process
from halo.weight_sync.clients.server_calls import map_concurrently

logger = logging.getLogger(__name__)


@dataclass
class OffloadState:
    """Tracks which optimizer state entries lived on CUDA before offloading so reload is bit-exact."""

    device: torch.device
    optimizer_cuda_keys: list[tuple[Any, Any]] = field(default_factory=list)
    offloaded: bool = False


def _post_sleep(url: str, level: int, timeout: float) -> None:
    base = url.rstrip("/")
    resp = requests.post(f"{base}/sleep", params={"level": level}, timeout=timeout)
    resp.raise_for_status()
    check = requests.get(f"{base}/is_sleeping", timeout=min(timeout, 30.0))
    check.raise_for_status()
    body = check.json()
    if not body.get("is_sleeping", False):
        raise RuntimeError(f"vLLM server {base} did not enter sleep mode (is_sleeping={body!r})")


def _post_wake(url: str, timeout: float) -> None:
    base = url.rstrip("/")
    resp = requests.post(f"{base}/wake_up", timeout=timeout)
    resp.raise_for_status()
    check = requests.get(f"{base}/is_sleeping", timeout=min(timeout, 30.0))
    check.raise_for_status()
    body = check.json()
    if body.get("is_sleeping", True):
        raise RuntimeError(f"vLLM server {base} remained sleeping after /wake_up (is_sleeping={body!r})")


def sleep_vllm_servers(urls: Sequence[str], *, level: int = 1, timeout: float = 120.0) -> float:
    """COLLECTIVE. Wait for every rank to finish using the servers, then rank 0 puts every vLLM rollout server to
    sleep and verifies ``is_sleeping == True``."""
    barrier()
    target_urls = list(urls)
    started = time.monotonic()

    def _run() -> float:
        map_concurrently(lambda u: _post_sleep(u, level, timeout), target_urls)
        return time.monotonic() - started

    elapsed = rank0_verdict(_run, f"Sleep vLLM rollout servers (level={level})")
    if is_global_main_process():
        logger.info("Time-share: slept %d vLLM server(s) at level=%d in %.2fs", len(target_urls), level, elapsed)
    return elapsed


def wake_vllm_servers(urls: Sequence[str], *, timeout: float = 120.0) -> float:
    """COLLECTIVE. Wait for every rank to finish offloading, then rank 0 wakes every sleeping vLLM rollout server
    and verifies ``is_sleeping == False``."""
    barrier()
    target_urls = list(urls)
    started = time.monotonic()

    def _run() -> float:
        map_concurrently(lambda u: _post_wake(u, timeout), target_urls)
        return time.monotonic() - started

    elapsed = rank0_verdict(_run, "Wake vLLM rollout servers")
    if is_global_main_process():
        logger.info("Time-share: woke %d vLLM server(s) in %.2fs", len(target_urls), elapsed)
    return elapsed


def offload_trainer_to_cpu(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> OffloadState:
    """COLLECTIVE. Move FSDP2 model parameters/buffers and CUDA optimizer state tensors to host RAM."""
    started = time.monotonic()
    barrier()
    reshard_fsdp2_modules(model)
    model.to("cpu")

    opt_cuda_keys: list[tuple[Any, Any]] = []
    if optimizer is not None:
        for param, state in optimizer.state.items():
            if not isinstance(state, dict):
                continue
            for key, val in list(state.items()):
                if torch.is_tensor(val) and val.device.type == "cuda":
                    state[key] = val.to("cpu", non_blocking=False)
                    opt_cuda_keys.append((param, key))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        alloc_mb = torch.cuda.memory_allocated(device) / (1024**2)
        resv_mb = torch.cuda.memory_reserved(device) / (1024**2)
    else:
        alloc_mb = resv_mb = 0.0
    barrier()
    if is_global_main_process():
        logger.info(
            "Time-share: offloaded trainer to CPU in %.2fs (rank0 cuda alloc=%.1f MiB, reserved=%.1f MiB, opt_tensors=%d)",
            time.monotonic() - started,
            alloc_mb,
            resv_mb,
            len(opt_cuda_keys),
        )
    return OffloadState(device=device, optimizer_cuda_keys=opt_cuda_keys, offloaded=True)


def reload_trainer_to_cuda(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    offload_state: OffloadState | None,
) -> None:
    """COLLECTIVE. Restore FSDP2 model parameters/buffers and previously-CUDA optimizer tensors to CUDA."""
    if offload_state is None or not offload_state.offloaded:
        return
    started = time.monotonic()
    device = offload_state.device
    barrier()
    model.to(device)
    if optimizer is not None:
        for param, key in offload_state.optimizer_cuda_keys:
            state = optimizer.state.get(param)
            if isinstance(state, dict) and key in state and torch.is_tensor(state[key]):
                state[key] = state[key].to(device, non_blocking=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        alloc_mb = torch.cuda.memory_allocated(device) / (1024**2)
        resv_mb = torch.cuda.memory_reserved(device) / (1024**2)
    else:
        alloc_mb = resv_mb = 0.0
    offload_state.offloaded = False
    barrier()
    if is_global_main_process():
        logger.info(
            "Time-share: reloaded trainer to %s in %.2fs (rank0 cuda alloc=%.1f MiB, reserved=%.1f MiB)",
            device,
            time.monotonic() - started,
            alloc_mb,
            resv_mb,
        )
