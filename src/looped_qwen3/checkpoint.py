"""Graceful Slurm preemption signal handling and deterministic atomic checkpointing."""

from __future__ import annotations

import os
import random
import signal
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


_REQUIRED_CKPT_KEYS = (
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "loader_state_dict",
    "global_step",
    "rng_states",
)


class GracefulKiller:
    """Install signal handlers for SIGTERM, SIGINT, and SIGUSR1 to support graceful preemption."""

    def __init__(self) -> None:
        self.stop_requested: bool = False
        self.signal_received: Optional[int] = None
        self._previous_handlers: Dict[int, Any] = {}

        for sig_name in ("SIGTERM", "SIGINT", "SIGUSR1"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                self._previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.stop_requested = True
        self.signal_received = signum

    def restore(self) -> None:
        """Restore previously registered signal handlers."""
        for sig, prev in self._previous_handlers.items():
            if prev is not None:
                signal.signal(sig, prev)
        self._previous_handlers.clear()

    def __enter__(self) -> "GracefulKiller":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.restore()


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def _capture_rng_states() -> Dict[str, Any]:
    return {
        "torch": torch.get_rng_state(),
        "cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python_random": random.getstate(),
    }


def _restore_rng_states(rng_states: Dict[str, Any]) -> None:
    if rng_states.get("torch") is not None:
        cpu_state = torch.as_tensor(rng_states["torch"], dtype=torch.uint8, device="cpu")
        torch.set_rng_state(cpu_state)

    if torch.cuda.is_available() and rng_states.get("cuda_all") is not None:
        raw_cuda_states = rng_states["cuda_all"]
        cuda_states = [
            torch.as_tensor(s, dtype=torch.uint8, device="cpu") for s in raw_cuda_states
        ]
        num_devices = torch.cuda.device_count()
        if len(cuda_states) == num_devices:
            torch.cuda.set_rng_state_all(cuda_states)
        elif len(cuda_states) > 0:
            for dev_idx in range(min(len(cuda_states), num_devices)):
                torch.cuda.set_rng_state(cuda_states[dev_idx], device=dev_idx)

    if rng_states.get("numpy") is not None:
        np.random.set_state(rng_states["numpy"])

    if rng_states.get("python_random") is not None:
        random.setstate(rng_states["python_random"])


def save_resumable_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    loader: Optional[Any],
    global_step: int,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically save model, optimizer, scheduler, dataloader cursor, and RNG states, then verify."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")

    raw_model = _unwrap_model(model)
    clean_sd = {k.replace("._orig_mod.", "."): v for k, v in raw_model.state_dict().items()}
    payload: Dict[str, Any] = {
        "model_state_dict": clean_sd,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "loader_state_dict": loader.state_dict() if loader is not None else None,
        "global_step": int(global_step),
        "rng_states": _capture_rng_states(),
        "extra_meta": extra_meta,
    }

    with open(tmp_path, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, ckpt_path)

    # Verify readability and required keys before returning
    verified = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(verified, dict):
        raise RuntimeError(f"Checkpoint verification failed: expected dict, got {type(verified)}")
    missing = [k for k in _REQUIRED_CKPT_KEYS if k not in verified]
    if missing:
        raise RuntimeError(f"Checkpoint verification failed: missing keys {missing}")
    del verified

    return ckpt_path


def load_resumable_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    loader: Optional[Any] = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load a resumable checkpoint and restore model, optimizer, scheduler, loader, and RNG states."""
    ckpt_path = Path(path)
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)

    raw_model = _unwrap_model(model)
    loaded_sd = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model_state_dict"].items()}
    raw_model.load_state_dict(loaded_sd, strict=True)
    if hasattr(raw_model, "tie_weights") and getattr(getattr(raw_model, "config", None), "tie_word_embeddings", False):
        raw_model.tie_weights()

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if loader is not None and ckpt.get("loader_state_dict") is not None:
        loader.load_state_dict(ckpt["loader_state_dict"])

    if restore_rng and ckpt.get("rng_states") is not None:
        _restore_rng_states(ckpt["rng_states"])

    return {
        "global_step": int(ckpt["global_step"]),
        "loader_state_dict": ckpt.get("loader_state_dict"),
        "extra_meta": ckpt.get("extra_meta"),
    }
