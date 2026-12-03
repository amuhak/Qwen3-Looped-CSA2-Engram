"""Milestone 3 (Stage 1 Smoke Run): Looping R=3 + Engram (Dense Attention) vs. Iso-Token Dense Qwen3-0.6B-Base Control.

Runs two iso-token training passes over the exact same `train_shard_*.bin` cursor sequence:
  1. `control_dense_r1`: R=1, Engram disabled, dense attention (vanilla Qwen3-0.6B-Base parity).
  2. `stage1_looped_r3_engram`: R=3, Engram enabled (`engram_zero_init=True`, canonical vocab),
     input-preserving scalar mixing, learned early-exit gate (`eps=0.05`, `beta=0.01`), dense attention,
     and Hopper FP8 blockwise scaling on `model.core` (`Float8BlockScaling`, enabled by default).

Supports single-GPU execution and multi-GPU `torchrun` DDP:
    python scripts/train_stage1.py --max-steps 400
    torchrun --standalone --nproc_per_node=4 scripts/train_stage1.py
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

# Ensure `<repo_root>/src` and `<repo_root>/scripts` are importable even without external PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from looped_qwen3 import Qwen3LoopedCSAEngram  # noqa: E402
from looped_qwen3.checkpoint import (  # noqa: E402
    GracefulKiller,
    load_resumable_checkpoint,
    save_resumable_checkpoint,
)
from looped_qwen3.data import DeterministicMemmapLoader  # noqa: E402
from looped_qwen3.fp8 import configure_hopper_fp8_env  # noqa: E402
from train_stage3_fp4_and_sft import FP32MasterAdamW, load_stage_checkpoint_smart  # noqa: E402

configure_hopper_fp8_env()


def _init_dist() -> Tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        if world_size > 1:
            raise RuntimeError("Distributed training requires CUDA devices.")
        device = torch.device("cpu")

    is_distributed = world_size > 1
    if is_distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return is_distributed, rank, local_rank, world_size, device


def _barrier(is_distributed: bool) -> None:
    if is_distributed and dist.is_initialized():
        dist.barrier()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cleanup(*objs: object) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _discover_shards(shards_dir: Path) -> Tuple[List[Path], Path]:
    if not shards_dir.exists():
        raise FileNotFoundError(f"Shards directory not found: {shards_dir}")
    train_shards = sorted(shards_dir.glob("train_shard_*.bin"))
    if not train_shards:
        raise FileNotFoundError(
            f"No train_shard_*.bin files found in {shards_dir}. Run the Milestone 1 CPU packer first."
        )
    val_shard = shards_dir / "val_shard_0000.bin"
    if not val_shard.exists():
        raise FileNotFoundError(
            f"Validation shard not found: {val_shard}. Run the Milestone 1 CPU packer first."
        )
    return train_shards, val_shard


def _all_reduce_mean(value: float, device: torch.device, is_distributed: bool, world_size: int) -> float:
    if not is_distributed:
        return float(value)
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t / float(world_size)).item())


def _all_reduce_vec_mean(
    values: List[float],
    device: torch.device,
    is_distributed: bool,
    world_size: int,
) -> List[float]:
    if not values or not is_distributed:
        return [float(x) for x in values]
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return [float(x) for x in (t / float(world_size)).tolist()]


def _sync_stop_requested(
    killer: GracefulKiller,
    device: torch.device,
    is_distributed: bool,
) -> bool:
    if not is_distributed:
        return killer.stop_requested
    flag = torch.tensor([1 if killer.stop_requested else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item() > 0)


def _build_wsd_lambda(
    max_steps: int,
    warmup_frac: float,
    stable_frac: float,
    decay_frac: float,
    min_lr_ratio: float,
    warmup_steps_override: Optional[int] = None,
    decay_start_step_override: Optional[int] = None,
):
    if decay_start_step_override is not None:
        warmup_steps = min(
            max_steps,
            max(1, int(warmup_steps_override) if warmup_steps_override is not None else int(round(warmup_frac * max_steps))),
        )
        decay_start = min(max_steps, max(warmup_steps, int(decay_start_step_override)))
        stable_steps = max(0, decay_start - warmup_steps)
        decay_steps = max(0, max_steps - decay_start)
    elif warmup_steps_override is not None:
        warmup_steps = min(max_steps, max(1, int(warmup_steps_override)))
        decay_steps = max(0, int(round(decay_frac * max_steps)))
        stable_steps = max(0, max_steps - warmup_steps - decay_steps)
    else:
        total_frac = warmup_frac + stable_frac + decay_frac
        if abs(total_frac - 1.0) > 1e-5:
            raise ValueError(
                f"WSD fractions must sum to 1.0, got {warmup_frac} + {stable_frac} + {decay_frac} = {total_frac}"
            )
        warmup_steps = min(max_steps, max(1, int(round(warmup_frac * max_steps))))
        decay_steps = max(0, int(round(decay_frac * max_steps)))
        stable_steps = max(0, max_steps - warmup_steps - decay_steps)
        if warmup_steps + stable_steps + decay_steps != max_steps:
            decay_steps = max(0, max_steps - warmup_steps - stable_steps)

    def lr_lambda(step_idx: int) -> float:
        # step_idx is 0-based before the corresponding scheduler.step() call.
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        if step_idx < warmup_steps + stable_steps:
            return 1.0
        if decay_steps <= 0:
            return min_lr_ratio
        decay_pos = step_idx - warmup_steps - stable_steps + 1
        progress = min(1.0, max(0.0, float(decay_pos) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda, {
        "warmup_steps": warmup_steps,
        "stable_steps": stable_steps,
        "decay_steps": decay_steps,
    }


def _build_optimizer(
    raw_model: Qwen3LoopedCSAEngram,
    *,
    is_looped_run: bool,
    lr_backbone: float,
    lr_new: float,
    lr_engram_table: Optional[float],
    weight_decay_backbone: float,
    weight_decay_new: float,
    use_fp32_master: bool = False,
    depth_v2_lr_mult: float = 1.0,
    device: Optional[torch.device] = None,
) -> Tuple[Any, Dict[str, int]]:
    if use_fp32_master:
        dev = device if device is not None else next(raw_model.parameters()).device
        opt = FP32MasterAdamW(
            list(raw_model.named_parameters()),
            lr=lr_backbone,
            weight_decay=weight_decay_backbone,
            device=dev,
            special_token_lr_mult=1.0,
            depth_v2_lr_mult=depth_v2_lr_mult if is_looped_run else 1.0,
        )
        # Keep weight_decay=0.0 on engram_table rows during multi-billion-token CPT (zero shrinkage on rare hashes)
        for g in opt.param_groups:
            if g.get("group_name") == "backbone_decay":
                keep, moved = [], []
                for fp, name in zip(opt.fp32_params, opt.param_names):
                    if any(fp is p for p in g["params"]):
                        if "engram_table" in name:
                            moved.append(fp)
                        else:
                            keep.append(fp)
                if moved:
                    g["params"] = keep
                    opt.opt.add_param_group(
                        {"params": moved, "lr": lr_backbone, "weight_decay": 0.0, "group_name": "engram_table_no_decay"}
                    )
        counts = {
            "fp32_master_adamw": 1,
            "total_trainable_tensors": len(opt.fp32_params),
            "total_trainable_elements": sum(p.numel() for p in opt.fp32_params),
            "depth_v2_elements": int(opt.depth_v2_param_count),
        }
        return opt, counts

    seen_ids: set[int] = set()
    backbone_params: List[nn.Parameter] = []
    upcycle_params: List[nn.Parameter] = []
    engram_table_params: List[nn.Parameter] = []

    upcycle_prefixes = ("alpha_mix", "exit_gate.", "engram_table.", "engram_gates.")
    backbone_prefixes = ("embed_tokens.", "lm_head.", "prelude.", "core.", "coda.", "norm.")

    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        if name.startswith("engram_table.") and is_looped_run and lr_engram_table is not None:
            engram_table_params.append(param)
        elif name.startswith(upcycle_prefixes):
            if not is_looped_run:
                raise RuntimeError(
                    f"Control R=1 run should freeze upcycle parameter {name!r} before building optimizer."
                )
            upcycle_params.append(param)
        elif name.startswith(backbone_prefixes):
            backbone_params.append(param)
        else:
            raise ValueError(f"Unclassified trainable parameter {name!r}; refusing to drop or misroute.")

    # Double-check zero dropped or duplicated trainable parameters across raw_model.parameters()
    unique_trainable = {id(p): p for p in raw_model.parameters() if p.requires_grad}
    total_grouped = len(backbone_params) + len(upcycle_params) + len(engram_table_params)
    if total_grouped != len(unique_trainable):
        raise RuntimeError(
            f"Parameter count mismatch: grouped={total_grouped} vs unique_trainable={len(unique_trainable)}"
        )

    param_groups: List[Dict[str, Any]] = [
        {
            "name": "backbone",
            "params": backbone_params,
            "lr": lr_backbone,
            "weight_decay": weight_decay_backbone,
        }
    ]
    if is_looped_run and upcycle_params:
        param_groups.append(
            {
                "name": "upcycle_new",
                "params": upcycle_params,
                "lr": lr_new,
                "weight_decay": weight_decay_new,
            }
        )
    if is_looped_run and lr_engram_table is not None and engram_table_params:
        param_groups.append(
            {
                "name": "engram_table",
                "params": engram_table_params,
                "lr": lr_engram_table,
                "weight_decay": 0.0,
            }
        )

    adamw_kwargs: Dict[str, Any] = {"betas": (0.9, 0.95)}
    if torch.cuda.is_available():
        try:
            opt = torch.optim.AdamW(param_groups, **adamw_kwargs, fused=True)
        except Exception:
            opt = torch.optim.AdamW(param_groups, **adamw_kwargs)
    else:
        opt = torch.optim.AdamW(param_groups, **adamw_kwargs)

    counts = {
        "backbone_tensors": len(backbone_params),
        "backbone_elements": sum(p.numel() for p in backbone_params),
        "upcycle_new_tensors": len(upcycle_params),
        "upcycle_new_elements": sum(p.numel() for p in upcycle_params),
    }
    if engram_table_params:
        counts["engram_table_tensors"] = len(engram_table_params)
        counts["engram_table_elements"] = sum(p.numel() for p in engram_table_params)
    return opt, counts


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    raw_model: Qwen3LoopedCSAEngram,
    val_loader: DeterministicMemmapLoader,
    val_steps: int,
    device: torch.device,
    is_distributed: bool,
    world_size: int,
) -> Dict[str, Any]:
    """Evaluate a fixed deterministic slice of `val_shard_0000.bin` across all DDP ranks."""
    was_training = model.training
    model.eval()
    val_loader.load_state_dict({"shard_id": 0, "token_offset": 0, "epoch": 0})

    total_loss = 0.0
    total_lm_loss = 0.0
    total_kl_loss = 0.0
    per_loop_sums: Optional[List[float]] = None
    exit_probs_sum: Optional[List[float]] = None
    total_exit_entropy = 0.0
    total_engram_alpha = 0.0
    engram_alpha_count = 0

    for _ in range(val_steps):
        input_ids, labels = val_loader.next_batch()
        out = model(input_ids=input_ids, labels=labels)
        assert out.loss is not None and out.lm_loss is not None and out.kl_loss is not None

        total_loss += float(out.loss.detach().item())
        total_lm_loss += float(out.lm_loss.detach().item())
        total_kl_loss += float(out.kl_loss.detach().item())

        if out.per_loop_losses is not None:
            loop_vals = [float(x.detach().item()) for x in out.per_loop_losses]
            if per_loop_sums is None:
                per_loop_sums = [0.0] * len(loop_vals)
            for idx, val in enumerate(loop_vals):
                per_loop_sums[idx] += val

        if out.exit_probs is not None:
            p = out.exit_probs.detach().float()  # [B, L, R]
            p_mean = p.mean(dim=(0, 1)).tolist()
            if exit_probs_sum is None:
                exit_probs_sum = [0.0] * len(p_mean)
            for idx, val in enumerate(p_mean):
                exit_probs_sum[idx] += float(val)
            entropy = -(p * torch.log(p.clamp_min(1e-8))).sum(dim=-1).mean()
            total_exit_entropy += float(entropy.item())

        if out.engram_gate_mean is not None:
            total_engram_alpha += float(out.engram_gate_mean.detach().item())
            engram_alpha_count += 1

    denom = float(val_steps)
    val_loss = _all_reduce_mean(total_loss / denom, device, is_distributed, world_size)
    val_lm_loss = _all_reduce_mean(total_lm_loss / denom, device, is_distributed, world_size)
    val_kl_loss = _all_reduce_mean(total_kl_loss / denom, device, is_distributed, world_size)
    exit_entropy = _all_reduce_mean(total_exit_entropy / denom, device, is_distributed, world_size)

    per_loop_losses = (
        _all_reduce_vec_mean([x / denom for x in per_loop_sums], device, is_distributed, world_size)
        if per_loop_sums is not None
        else []
    )
    exit_probs_mean = (
        _all_reduce_vec_mean([x / denom for x in exit_probs_sum], device, is_distributed, world_size)
        if exit_probs_sum is not None
        else []
    )
    engram_alpha_mean: Optional[float] = None
    if engram_alpha_count > 0:
        engram_alpha_mean = _all_reduce_mean(
            total_engram_alpha / float(engram_alpha_count), device, is_distributed, world_size
        )

    sigmoid_alpha_mix = float(torch.sigmoid(raw_model.alpha_mix.detach().float()).item())
    engram_w_out_fro_norm: Optional[float] = None
    if raw_model.engram_gates is not None and "0" in raw_model.engram_gates:
        engram_w_out_fro_norm = float(
            raw_model.engram_gates["0"].w_out.weight.detach().float().norm().item()
        )

    if was_training:
        model.train()

    return {
        "val_loss": round(val_loss, 6),
        "val_lm_loss": round(val_lm_loss, 6),
        "val_kl_loss": round(val_kl_loss, 6),
        "val_ppl": round(math.exp(min(val_loss, 20.0)), 4),
        "val_lm_ppl": round(math.exp(min(val_lm_loss, 20.0)), 4),
        "per_loop_val_losses": [round(x, 6) for x in per_loop_losses],
        "per_loop_val_ppl": [round(math.exp(min(x, 20.0)), 4) for x in per_loop_losses],
        "delta_l_last_minus_l0": round(per_loop_losses[-1] - per_loop_losses[0], 6) if len(per_loop_losses) >= 2 else 0.0,
        "sigmoid_alpha_mix": round(sigmoid_alpha_mix, 6),
        "exit_probs_mean": [round(x, 6) for x in exit_probs_mean],
        "exit_gate_entropy": round(exit_entropy, 6),
        "engram_gate_alpha_mean": round(engram_alpha_mean, 6) if engram_alpha_mean is not None else None,
        "engram_w_out_fro_norm": round(engram_w_out_fro_norm, 6) if engram_w_out_fro_norm is not None else None,
    }


def _build_run_model(
    *,
    args: argparse.Namespace,
    is_looped_run: bool,
    device: torch.device,
    is_distributed: bool,
    rank: int,
) -> Qwen3LoopedCSAEngram:
    # Serialize HF cache download/load so rank 0 populates cache before other ranks read it.
    if is_distributed and rank != 0:
        dist.barrier()

    if is_looped_run:
        if args.init_from_ckpt is not None:
            overrides = {
                "num_loops": args.num_loops,
                "engram_enabled": bool(args.engram_enabled),
                "exit_loss_eps": args.exit_loss_eps,
                "exit_kl_beta": args.exit_kl_beta,
                "loop_loss_weights": tuple(args.loop_loss_weights) if args.loop_loss_weights else None,
                "csa2_mode": "dense",
                "ce_backend": args.ce_backend,
                "coda_loss_mode": args.coda_loss_mode,
                "loop_conditioned_norms": bool(args.loop_conditioned_norms),
                "loop_lora_rank": int(args.loop_lora_rank),
                "loop_lora_alpha": float(args.loop_lora_alpha),
            }
            raw_model, _ = load_stage_checkpoint_smart(
                args.init_from_ckpt,
                model_id=args.model_id,
                device=device,
                is_distributed=False,
                rank=rank,
                use_fp8=bool(args.fp8),
                fp8_format=args.fp8_format,
                config_overrides=overrides,
                enable_indexers=False,
            )
            if rank == 0:
                print(
                    f"[{args.run_name_looped}] Forked from {args.init_from_ckpt} "
                    f"(loop_conditioned_norms={args.loop_conditioned_norms}, lora_r={args.loop_lora_rank}, "
                    f"loop_loss_weights={overrides['loop_loss_weights']}, exit_kl_beta={args.exit_kl_beta}, fp8={args.fp8}).",
                    flush=True,
                )
        else:
            raw_model = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
                args.model_id,
                torch_dtype=torch.bfloat16,
                device=device,
                build_canonical_vocab=bool(args.engram_enabled),
                num_loops=args.num_loops,
                engram_enabled=bool(args.engram_enabled),
                engram_zero_init=True,
                engram_table_size=args.engram_table_size,
                alpha_mix_init=args.alpha_mix_init,
                exit_loss_eps=args.exit_loss_eps,
                exit_kl_beta=args.exit_kl_beta,
                loop_loss_weights=tuple(args.loop_loss_weights) if args.loop_loss_weights else None,
                loop_conditioned_norms=bool(args.loop_conditioned_norms),
                loop_lora_rank=int(args.loop_lora_rank),
                loop_lora_alpha=float(args.loop_lora_alpha),
                csa2_mode="dense",
                ce_backend=args.ce_backend,
                coda_loss_mode=args.coda_loss_mode,
            )
            if args.fp8:
                replaced = raw_model.enable_fp8_core(fp8_format=args.fp8_format)
                if rank == 0:
                    print(
                        f"[stage1_looped_r3_engram] Enabled Hopper Float8BlockScaling "
                        f"(format={args.fp8_format}) on {replaced} core linear projections.",
                        flush=True,
                    )
        if args.num_loops == 1:
            raw_model.alpha_mix.requires_grad_(False)
            for p in raw_model.exit_gate.parameters():
                p.requires_grad_(False)
        elif args.freeze_exit_gate:
            for p in raw_model.exit_gate.parameters():
                p.requires_grad_(False)
            if rank == 0:
                print(f"[{args.run_name_looped}] Froze exit_gate parameters for DDP stability.", flush=True)
    else:
        raw_model = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            device=device,
            num_loops=1,
            engram_enabled=False,
            csa2_mode="dense",
            ce_backend=args.ce_backend,
        )
        # At R=1, alpha_mix and exit_gate are bypassed by the fast-path forward; freeze them so
        # DDP(find_unused_parameters=False) runs cleanly with zero unused-parameter errors.
        raw_model.alpha_mix.requires_grad_(False)
        for p in raw_model.exit_gate.parameters():
            p.requires_grad_(False)
        if args.fp8_control:
            replaced = raw_model.enable_fp8_core(fp8_format=args.fp8_format)
            if rank == 0:
                print(
                    f"[control_dense_r1] Enabled Hopper Float8BlockScaling "
                    f"(format={args.fp8_format}) on {replaced} core linear projections.",
                    flush=True,
                )

    if is_distributed and rank == 0:
        dist.barrier()
    return raw_model


def _find_latest_checkpoint(ckpt_dir: Path, run_name: str) -> Optional[Path]:
    """Return the readable checkpoint with highest global_step for `run_name`."""
    candidates: List[Path] = []
    for name in (f"{run_name}.pt", f"{run_name}_latest.pt", f"{run_name}_preempt.pt"):
        p = ckpt_dir / name
        if p.exists():
            candidates.append(p)
    candidates.extend(ckpt_dir.glob(f"{run_name}_step*.pt"))

    best_step = -1
    best_path: Optional[Path] = None
    best_mtime = -1.0
    for p in candidates:
        try:
            meta = torch.load(p, map_location="cpu", weights_only=False)
            if not isinstance(meta, dict) or "global_step" not in meta or "model_state_dict" not in meta:
                continue
            step = int(meta["global_step"])
            mtime = p.stat().st_mtime
            if step > best_step or (step == best_step and mtime > best_mtime):
                best_step = step
                best_path = p
                best_mtime = mtime
        except Exception:
            continue
    return best_path


def _save_ddp_checkpoint(
    ckpt_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    loader: DeterministicMemmapLoader,
    global_step: int,
    extra_meta: Dict[str, Any],
    is_distributed: bool,
    rank: int,
) -> None:
    _barrier(is_distributed)
    if rank == 0:
        save_resumable_checkpoint(
            ckpt_path,
            model,
            optimizer,
            scheduler,
            loader,
            global_step=global_step,
            extra_meta=extra_meta,
        )
        print(f"  Saved verified checkpoint at step {global_step} -> {ckpt_path}", flush=True)
    _barrier(is_distributed)


def _write_progress_json(
    ckpt_dir: Path,
    run_name: str,
    payload: Dict[str, Any],
) -> None:
    progress_path = ckpt_dir / f"{run_name}_progress.json"
    tmp_path = ckpt_dir / f".{run_name}_progress.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, progress_path)


def run_training_experiment(
    *,
    run_name: str,
    is_looped_run: bool,
    args: argparse.Namespace,
    train_shards: List[Path],
    val_shard: Path,
    device: torch.device,
    is_distributed: bool,
    rank: int,
    local_rank: int,
    world_size: int,
    resume_path: Optional[Path],
    step0_control_val_loss: Optional[float] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Run one complete iso-token training experiment and return `(summary_dict, preempted)`."""
    _seed_everything(args.seed + rank)

    if rank == 0:
        print(f"\n{'=' * 72}\nStarting run: {run_name}\n{'=' * 72}", flush=True)

    raw_model = _build_run_model(
        args=args,
        is_looped_run=is_looped_run,
        device=device,
        is_distributed=is_distributed,
        rank=rank,
    )

    optimizer, param_counts = _build_optimizer(
        raw_model,
        is_looped_run=is_looped_run,
        lr_backbone=args.lr_backbone,
        lr_new=args.lr_new,
        lr_engram_table=args.lr_engram_table,
        weight_decay_backbone=args.weight_decay_backbone,
        weight_decay_new=args.weight_decay_new,
        use_fp32_master=bool(args.fp32_master_adamw),
        depth_v2_lr_mult=float(args.depth_v2_lr_mult),
        device=device,
    )
    lr_lambda, wsd_schedule_info = _build_wsd_lambda(
        max_steps=args.max_steps,
        warmup_frac=args.warmup_frac,
        stable_frac=args.stable_frac,
        decay_frac=args.decay_frac,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps_override=args.warmup_steps,
        decay_start_step_override=args.decay_start_step,
    )
    sched_opt = optimizer.opt if isinstance(optimizer, FP32MasterAdamW) else optimizer
    cli_base_lrs = [float(g["lr"]) for g in sched_opt.param_groups]
    scheduler = torch.optim.lr_scheduler.LambdaLR(sched_opt, lr_lambda=lr_lambda)

    train_loader = DeterministicMemmapLoader(
        train_shards,
        micro_batch=args.micro_batch,
        seq_len=args.seq_len,
        rank=rank,
        world_size=world_size,
        device=device,
        return_shifted_labels=False,
    )
    val_loader = DeterministicMemmapLoader(
        [val_shard],
        micro_batch=args.val_micro_batch,
        seq_len=args.seq_len,
        rank=rank,
        world_size=world_size,
        device=device,
        return_shifted_labels=False,
    )

    target_end_step = (
        min(args.max_steps, int(args.stop_at_step))
        if (is_looped_run and args.stop_at_step is not None)
        else args.max_steps
    )
    resolved_resume = resume_path
    if resolved_resume is None and args.auto_resume:
        resolved_resume = _find_latest_checkpoint(args.checkpoint_dir, run_name)

    start_step = 0
    prior_eval_history: List[Dict[str, Any]] = []
    prior_train_history: List[Dict[str, Any]] = []
    if resolved_resume is not None and resolved_resume.exists():
        meta = load_resumable_checkpoint(
            resolved_resume,
            raw_model,
            optimizer=optimizer,
            scheduler=scheduler,
            loader=train_loader,
            restore_rng=(rank == 0),
            map_location="cpu",
        )
        start_step = int(meta["global_step"])
        extra = meta.get("extra_meta") or {}
        if isinstance(extra.get("eval_history"), list):
            prior_eval_history = list(extra["eval_history"])
        if isinstance(extra.get("train_history"), list):
            prior_train_history = list(extra["train_history"])
        if rank == 0:
            print(f"[{run_name}] Resumed from {resolved_resume} at global_step={start_step}", flush=True)
        if args.override_lr_on_resume:
            if len(cli_base_lrs) != len(sched_opt.param_groups):
                raise RuntimeError(
                    f"--override-lr-on-resume param_group count mismatch: cli={len(cli_base_lrs)} vs loaded={len(sched_opt.param_groups)}"
                )
            mult = float(lr_lambda(start_step))
            for g, base_lr in zip(sched_opt.param_groups, cli_base_lrs):
                g["initial_lr"] = float(base_lr)
                g["lr"] = float(base_lr) * mult
            scheduler = torch.optim.lr_scheduler.LambdaLR(sched_opt, lr_lambda=lr_lambda, last_epoch=start_step)
            if rank == 0:
                group_lrs = {g.get("group_name", f"g{idx}"): f"{g['lr']:.3e} (base={g['initial_lr']:.3e})" for idx, g in enumerate(sched_opt.param_groups)}
                print(
                    f"[{run_name}] --override-lr-on-resume applied at step={start_step} (wsd={wsd_schedule_info}, mult={mult:.6f}): {group_lrs}",
                    flush=True,
                )

    if start_step >= target_end_step:
        if rank == 0:
            print(
                f"[{run_name}] Existing checkpoint already reached global_step={start_step} >= target_end_step={target_end_step}; skipping run.",
                flush=True,
            )
            (args.checkpoint_dir / ".DONE").write_text(f"{run_name} step={start_step}\n", encoding="utf-8")
        tokens_per_step = world_size * args.micro_batch * args.grad_accum * args.seq_len
        summary = {
            "run_name": run_name,
            "preempted": False,
            "already_completed": True,
            "steps_completed": start_step,
            "tokens_trained": start_step * tokens_per_step,
            "elapsed_sec": 0.0,
            "peak_memory_gb": 0.0,
            "fp8_enabled": raw_model.fp8_enabled,
            "config": raw_model.config.to_dict(),
            "step0_eval": prior_eval_history[0] if prior_eval_history else None,
            "final_eval": prior_eval_history[-1] if prior_eval_history else {},
            "eval_history": prior_eval_history,
            "train_history": prior_train_history,
            "checkpoint_path": str(resolved_resume),
        }
        _cleanup(raw_model, optimizer, scheduler, train_loader, val_loader)
        _barrier(is_distributed)
        return summary, False

    if args.compile_core:
        raw_model.compile_core(include_prelude_coda=True)
        if rank == 0:
            print(f"[{run_name}] Enabled torch.compile on core + prelude + coda + norm + exit_gate.", flush=True)

    model: nn.Module = (
        DDP(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
        if is_distributed
        else raw_model
    )

    tokens_per_step = world_size * args.micro_batch * args.grad_accum * args.seq_len
    if rank == 0:
        print(
            f"[{run_name}] param_counts={param_counts}, wsd={wsd_schedule_info}, "
            f"tokens/step={tokens_per_step:,}, target_end_step={target_end_step}/{args.max_steps}, "
            f"fp8_enabled={raw_model.fp8_enabled}, compile_core={args.compile_core}, "
            f"ce_backend={raw_model.config.ce_backend}, coda_loss_mode={raw_model.config.coda_loss_mode}, "
            f"uniform_exit_warmup_steps={args.uniform_exit_warmup_steps if is_looped_run else 0}, "
            f"uniform_exit_anneal_steps={args.uniform_exit_anneal_steps if is_looped_run else 0}",
            flush=True,
        )

    # Step-0 Validation & Init Parity Check (only at fresh start; reuse history on resume)
    eval_history: List[Dict[str, Any]] = list(prior_eval_history)
    train_history: List[Dict[str, Any]] = list(prior_train_history)
    step0_parity_diff: Optional[float] = None
    if start_step == 0 or not eval_history:
        step0_val = evaluate_validation(
            model=model,
            raw_model=raw_model,
            val_loader=val_loader,
            val_steps=args.val_steps,
            device=device,
            is_distributed=is_distributed,
            world_size=world_size,
        )
        if rank == 0:
            print(f"[{run_name}] Step-{start_step} validation: {step0_val}", flush=True)
        if is_looped_run and step0_control_val_loss is not None and start_step == 0:
            l0 = step0_val["per_loop_val_losses"][0]
            step0_parity_diff = abs(l0 - step0_control_val_loss)
            if rank == 0:
                print(
                    f"[Step-0 Parity Check] |L_0({l0:.6f}) - control_val_loss({step0_control_val_loss:.6f})| "
                    f"= {step0_parity_diff:.6e} (tol={args.step0_parity_tol:.1e})",
                    flush=True,
                )
            if step0_parity_diff >= args.step0_parity_tol:
                raise AssertionError(
                    f"Step-0 parity check failed: |L_0 - control_val_loss_step0| = {step0_parity_diff:.6e} "
                    f">= {args.step0_parity_tol:.1e}"
                )
        eval_history = [{"step": start_step, **step0_val}]
        if rank == 0:
            _write_progress_json(
                args.checkpoint_dir,
                run_name,
                {
                    "run_name": run_name,
                    "step": start_step,
                    "target_end_step": target_end_step,
                    "max_steps": args.max_steps,
                    "tokens_seen": start_step * tokens_per_step,
                    "preempted": False,
                    "eval_history": eval_history,
                    "train_history": train_history[-20:],
                },
            )
    else:
        step0_val = eval_history[0]

    final_ckpt_path = args.checkpoint_dir / f"{run_name}.pt"
    latest_ckpt_path = args.checkpoint_dir / f"{run_name}_latest.pt"
    preempt_ckpt_path = args.checkpoint_dir / f"{run_name}_preempt.pt"

    preempted = False
    last_step = start_step
    last_eval_step = eval_history[-1]["step"] if eval_history else -1
    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    t_run_start = time.perf_counter()

    def _compute_uniform_exit_weight(step_1based: int) -> float:
        if not is_looped_run:
            return 0.0
        zero_idx = step_1based - 1
        warm = int(args.uniform_exit_warmup_steps)
        anneal = int(args.uniform_exit_anneal_steps)
        if zero_idx < warm:
            return 1.0
        if anneal > 0 and zero_idx < (warm + anneal):
            prog = float(zero_idx - warm + 1) / float(anneal)
            return max(0.0, min(1.0, 1.0 - prog))
        return 0.0

    with GracefulKiller() as killer:
        for step in range(start_step + 1, target_end_step + 1):
            t_step_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)

            accum_loss_t = torch.zeros((), dtype=torch.float32, device=device)
            accum_lm_t = torch.zeros((), dtype=torch.float32, device=device)
            accum_kl_t = torch.zeros((), dtype=torch.float32, device=device)
            accum_loops_t: Optional[torch.Tensor] = None
            accum_engram_t = torch.zeros((), dtype=torch.float32, device=device)
            accum_engram_count = 0
            inv_accum = 1.0 / float(args.grad_accum)

            uniform_w = _compute_uniform_exit_weight(step)
            for micro_idx in range(args.grad_accum):
                sync_ctx = (
                    model.no_sync()
                    if (is_distributed and micro_idx < args.grad_accum - 1)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    input_ids, labels = train_loader.next_batch()
                    out = model(
                        input_ids=input_ids,
                        labels=labels,
                        force_uniform_exit=(uniform_w >= 1.0 - 1e-7),
                        uniform_exit_weight=uniform_w,
                    )
                    assert out.loss is not None
                    scaled_loss = out.loss * inv_accum
                    scaled_loss.backward()

                    accum_loss_t = accum_loss_t + out.loss.detach().float() * inv_accum
                    if out.lm_loss is not None:
                        accum_lm_t = accum_lm_t + out.lm_loss.detach().float() * inv_accum
                    if out.kl_loss is not None:
                        accum_kl_t = accum_kl_t + out.kl_loss.detach().float() * inv_accum
                    if out.per_loop_losses is not None:
                        loop_vec = torch.stack([x.detach().float() for x in out.per_loop_losses]) * inv_accum
                        accum_loops_t = loop_vec if accum_loops_t is None else (accum_loops_t + loop_vec)
                    if out.engram_gate_mean is not None:
                        accum_engram_t = accum_engram_t + out.engram_gate_mean.detach().float()
                        accum_engram_count += 1

            if isinstance(optimizer, FP32MasterAdamW):
                grad_norm = optimizer.copy_grads_and_clip(args.max_grad_norm)
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
            if not math.isfinite(grad_norm) or not bool(torch.isfinite(accum_loss_t).item()):
                raise FloatingPointError(
                    f"[{run_name}] Rank {rank} detected non-finite loss/grad_norm at step {step}: grad_norm={grad_norm}"
                )

            optimizer.step()
            scheduler.step()
            last_step = step

            step_time_s = time.perf_counter() - t_step_start
            toks_per_sec = float(tokens_per_step) / max(step_time_s, 1e-6)

            if step == start_step + 1 or step % args.log_interval == 0 or step == target_end_step:
                accum_loss = float(accum_loss_t.item())
                accum_lm_loss = float(accum_lm_t.item())
                accum_kl_loss = float(accum_kl_t.item())
                accum_per_loop = [float(x) for x in accum_loops_t.tolist()] if accum_loops_t is not None else None
                accum_engram_alpha = float(accum_engram_t.item())
                mean_loss = _all_reduce_mean(accum_loss, device, is_distributed, world_size)
                mean_lm = _all_reduce_mean(accum_lm_loss, device, is_distributed, world_size)
                mean_kl = _all_reduce_mean(accum_kl_loss, device, is_distributed, world_size)
                mean_loops = (
                    _all_reduce_vec_mean(accum_per_loop, device, is_distributed, world_size)
                    if accum_per_loop is not None
                    else []
                )
                mean_engram_a = (
                    _all_reduce_mean(
                        accum_engram_alpha / float(accum_engram_count), device, is_distributed, world_size
                    )
                    if accum_engram_count > 0
                    else None
                )
                lrs = scheduler.get_last_lr()
                record: Dict[str, Any] = {
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "uniform_exit_weight": round(uniform_w, 4),
                    "train_loss": round(mean_loss, 6),
                    "train_lm_loss": round(mean_lm, 6),
                    "train_kl_loss": round(mean_kl, 6),
                    "per_loop_train_losses": [round(x, 6) for x in mean_loops],
                    "grad_norm": round(grad_norm, 4),
                    "lr_backbone": lrs[0],
                    "lr_new": lrs[1] if len(lrs) > 1 else None,
                    "lr_engram_table": lrs[2] if len(lrs) > 2 else None,
                    "engram_gate_alpha_mean": round(mean_engram_a, 6) if mean_engram_a is not None else None,
                    "step_time_ms": round(step_time_s * 1000.0, 2),
                    "tokens_per_sec": round(toks_per_sec, 1),
                }
                train_history.append(record)
                if rank == 0:
                    print(
                        f"  [{run_name} step {step:5d}/{args.max_steps}] "
                        f"loss={mean_loss:.4f} lm={mean_lm:.4f} loops={record['per_loop_train_losses']} "
                        f"u_w={uniform_w:.2f} gnorm={grad_norm:.3f} lr_bb={lrs[0]:.2e} tok/s={toks_per_sec:,.0f}",
                        flush=True,
                    )

            if args.eval_interval > 0 and (step % args.eval_interval == 0 or step == target_end_step):
                val_metrics = evaluate_validation(
                    model=model,
                    raw_model=raw_model,
                    val_loader=val_loader,
                    val_steps=args.val_steps,
                    device=device,
                    is_distributed=is_distributed,
                    world_size=world_size,
                )
                eval_history.append({"step": step, **val_metrics})
                last_eval_step = step
                if rank == 0:
                    print(
                        f"  [{run_name} EVAL @ step {step:5d}] "
                        f"uniform_exit_weight={uniform_w:.3f} | "
                        f"{val_metrics}",
                        flush=True,
                    )
                    if args.watchdog_step is not None and step >= args.watchdog_step and last_eval_step == step:
                        wd_ppl = float(val_metrics.get("val_lm_ppl", 999.0))
                        wd_dl = float(val_metrics.get("delta_l_last_minus_l0", 999.0))
                        wd_ok = (wd_ppl < float(args.watchdog_ppl_ceiling)) and (wd_dl < 0.0)
                        print(
                            f"  [Gate-2 Watchdog @ step {step}] {'PASS' if wd_ok else 'WARN'}: "
                            f"val_lm_ppl={wd_ppl:.4f} (< {args.watchdog_ppl_ceiling:.4f}), "
                            f"dL(L_last-L_0)={wd_dl:+.6f} (< 0.0)",
                            flush=True,
                        )
                    _write_progress_json(
                        args.checkpoint_dir,
                        run_name,
                        {
                            "run_name": run_name,
                            "step": step,
                            "target_end_step": target_end_step,
                            "max_steps": args.max_steps,
                            "tokens_seen": step * tokens_per_step,
                            "uniform_exit_weight": round(uniform_w, 4),
                            "preempted": False,
                            "eval_history": eval_history,
                            "train_history": train_history[-20:],
                        },
                    )

            stop_now = _sync_stop_requested(killer, device, is_distributed)
            if stop_now:
                preempted = True
                if last_eval_step != step and not args.skip_preempt_eval:
                    val_metrics = evaluate_validation(
                        model=model,
                        raw_model=raw_model,
                        val_loader=val_loader,
                        val_steps=args.val_steps,
                        device=device,
                        is_distributed=is_distributed,
                        world_size=world_size,
                    )
                    eval_history.append({"step": step, **val_metrics})
                    last_eval_step = step
                _save_ddp_checkpoint(
                    preempt_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    loader=train_loader,
                    global_step=step,
                    extra_meta={
                        "run_name": run_name,
                        "reason": "sigterm_preempt",
                        "tokens_trained": step * tokens_per_step,
                        "config": raw_model.config.to_dict(),
                        "eval_history": eval_history,
                        "train_history": train_history,
                        "final_eval": eval_history[-1],
                    },
                    is_distributed=is_distributed,
                    rank=rank,
                )
                if rank == 0:
                    _write_progress_json(
                        args.checkpoint_dir,
                        run_name,
                        {
                            "run_name": run_name,
                            "step": step,
                            "target_end_step": target_end_step,
                            "max_steps": args.max_steps,
                            "tokens_seen": step * tokens_per_step,
                            "uniform_exit_weight": round(uniform_w, 4),
                            "preempted": True,
                            "eval_history": eval_history,
                            "train_history": train_history[-20:],
                        },
                    )
                break

            if args.save_milestone_steps and step in args.save_milestone_steps and step < target_end_step:
                ms_path = args.checkpoint_dir / f"{run_name}_step{step}.pt"
                _save_ddp_checkpoint(
                    ms_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    loader=train_loader,
                    global_step=step,
                    extra_meta={
                        "run_name": run_name,
                        "reason": f"milestone_step_{step}",
                        "tokens_trained": step * tokens_per_step,
                        "config": raw_model.config.to_dict(),
                        "eval_history": eval_history,
                        "train_history": train_history,
                        "final_eval": eval_history[-1],
                    },
                    is_distributed=is_distributed,
                    rank=rank,
                )

            if args.save_interval > 0 and step % args.save_interval == 0 and step < target_end_step:
                _save_ddp_checkpoint(
                    latest_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    loader=train_loader,
                    global_step=step,
                    extra_meta={
                        "run_name": run_name,
                        "reason": "periodic",
                        "tokens_trained": step * tokens_per_step,
                        "config": raw_model.config.to_dict(),
                        "eval_history": eval_history,
                        "train_history": train_history,
                        "final_eval": eval_history[-1],
                    },
                    is_distributed=is_distributed,
                    rank=rank,
                )

    elapsed_s = time.perf_counter() - t_run_start
    peak_mem_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
    )

    saved_ckpt_path = preempt_ckpt_path
    if not preempted:
        milestone_ckpt_path = (
            final_ckpt_path
            if last_step >= args.max_steps
            else (args.checkpoint_dir / f"{run_name}_step{last_step}.pt")
        )
        _save_ddp_checkpoint(
            milestone_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            loader=train_loader,
            global_step=last_step,
            extra_meta={
                "run_name": run_name,
                "reason": "final" if last_step >= args.max_steps else "stop_at_step",
                "tokens_trained": last_step * tokens_per_step,
                "step0_eval": step0_val,
                "config": raw_model.config.to_dict(),
                "final_eval": eval_history[-1],
                "eval_history": eval_history,
                "train_history": train_history,
            },
            is_distributed=is_distributed,
            rank=rank,
        )
        # Keep `_latest.pt` synced with target milestone unless finished completely
        if last_step < args.max_steps and rank == 0:
            import shutil

            shutil.copy2(milestone_ckpt_path, latest_ckpt_path)
            (args.checkpoint_dir / ".DONE").write_text(f"{run_name} step={last_step}\n", encoding="utf-8")
        elif last_step >= args.max_steps and rank == 0:
            (args.checkpoint_dir / ".DONE").write_text(f"{run_name} step={last_step}\n", encoding="utf-8")
        _barrier(is_distributed)
        saved_ckpt_path = milestone_ckpt_path

    final_cursor = train_loader.state_dict()
    summary: Dict[str, Any] = {
        "run_name": run_name,
        "preempted": preempted,
        "steps_completed": last_step,
        "tokens_trained": last_step * tokens_per_step,
        "elapsed_sec": round(elapsed_s, 2),
        "peak_memory_gb": round(peak_mem_gb, 3),
        "fp8_enabled": raw_model.fp8_enabled,
        "uniform_exit_warmup_steps": int(args.uniform_exit_warmup_steps) if is_looped_run else 0,
        "uniform_exit_anneal_steps": int(args.uniform_exit_anneal_steps) if is_looped_run else 0,
        "config": raw_model.config.to_dict(),
        "param_counts": param_counts,
        "wsd_schedule": wsd_schedule_info,
        "final_loader_cursor": final_cursor,
        "step0_eval": step0_val,
        "step0_parity_diff_vs_control": round(step0_parity_diff, 8) if step0_parity_diff is not None else None,
        "final_eval": eval_history[-1],
        "eval_history": eval_history,
        "train_history": train_history,
        "checkpoint_path": str(saved_ckpt_path),
    }

    _cleanup(model, raw_model, optimizer, scheduler, train_loader, val_loader)
    _barrier(is_distributed)
    return summary, preempted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Milestone 3 (Stage 1): R=3 Looping + Engram vs. Iso-Token Dense Qwen3-0.6B-Base Control."
    )
    parser.add_argument("--model-id", type=str, default=os.environ.get("QWEN3_MODEL_ID", "Qwen/Qwen3-0.6B-Base"))
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-json", type=Path, default=Path("logs/milestone3_stage1_metrics.json"))

    # Iso-token training budget: 4 GPUs * 4 micro * 2 accum * 2048 seq = 65,536 tok/step -> 400 steps = ~26.2M tokens
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--stop-at-step", type=int, default=None)
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--val-micro-batch", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--val-steps", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=200)

    # Optimizer & WSD schedule
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-new", type=float, default=2e-4)
    parser.add_argument("--lr-engram-table", type=float, default=None)
    parser.add_argument("--weight-decay-backbone", type=float, default=0.01)
    parser.add_argument("--weight-decay-new", type=float, default=0.0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-frac", type=float, default=0.10)
    parser.add_argument("--warmup-steps", type=int, default=None, help="Optional explicit warmup step count (overrides --warmup-frac).")
    parser.add_argument("--decay-start-step", type=int, default=None, help="Optional explicit global step to begin cosine decay toward --min-lr-ratio.")
    parser.add_argument("--override-lr-on-resume", action="store_true", help="Keep warm optimizer moments & shard cursor from resume ckpt, but override param_group LRs & rebuild WSD scheduler from CLI flags.")
    parser.add_argument("--skip-preempt-eval", action="store_true", help="Skip extra validation pass on SIGTERM so 15GB preempt.pt flushes well inside torchrun 30s timeout.")
    parser.add_argument("--stable-frac", type=float, default=0.70)
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--fp32-master-adamw", action="store_true", help="Use FP32MasterAdamW (zero BF16 ULP underflow).")
    parser.add_argument("--depth-v2-lr-mult", type=float, default=1.0, help="LR multiplier for Depth-V2 params under FP32MasterAdamW.")

    # Stage 1 Looping + Engram architecture
    parser.add_argument("--init-from-ckpt", type=Path, default=None, help="Fork model weights from a Stage 1 checkpoint (fresh step=0 / optimizer / loader).")
    parser.add_argument("--loop-conditioned-norms", action="store_true")
    parser.add_argument("--loop-lora-rank", type=int, default=0)
    parser.add_argument("--loop-lora-alpha", type=float, default=32.0)
    parser.add_argument("--freeze-exit-gate", action="store_true", help="Freeze exit_gate params for DDP when exit_kl_beta=0 with loop_loss_weights.")
    parser.add_argument("--watchdog-step", type=int, default=None, help="Non-blocking eval watchdog step checking val_lm_ppl < ceiling and dL < 0.")
    parser.add_argument("--watchdog-ppl-ceiling", type=float, default=3.6457)
    parser.add_argument("--num-loops", type=int, default=3)
    parser.add_argument("--engram-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--engram-table-size", type=int, default=500009)
    parser.add_argument("--loop-loss-weights", nargs="+", type=float, default=None, help="Optional explicit per-loop CE weights (e.g., 0.10 0.25 0.65).")
    parser.add_argument("--save-milestone-steps", nargs="*", type=int, default=[])
    parser.add_argument("--alpha-mix-init", type=float, default=0.15)
    parser.add_argument("--exit-loss-eps", type=float, default=0.05)
    parser.add_argument("--exit-kl-beta", type=float, default=0.01)
    parser.add_argument("--uniform-exit-warmup-steps", type=int, default=0)
    parser.add_argument("--uniform-exit-anneal-steps", type=int, default=0)

    # Precision, compilation & verification
    parser.add_argument("--fp8", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp8-control", action="store_true")
    parser.add_argument("--fp8-format", type=str, default="HYBRID", choices=["HYBRID", "E4M3"])
    parser.add_argument("--compile-core", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--ce-backend",
        type=str,
        default="auto",
        choices=["auto", "liger", "cut_ce", "compiled_chunk", "tiled_python"],
    )
    parser.add_argument(
        "--coda-loss-mode",
        type=str,
        default="all_loops",
        choices=["all_loops", "final_plus_random", "exit_weighted_single"],
    )
    parser.add_argument("--step0-parity-tol", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)

    # Resumption & control toggles
    parser.add_argument("--resume-control", type=Path, default=None)
    parser.add_argument("--resume-looped", type=Path, default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--only-control", action="store_true")
    parser.add_argument("--control-eval-from", type=Path, default=None)
    parser.add_argument("--run-name-looped", type=str, default="stage1_looped_r3_engram")
    return parser.parse_args()


def _load_control_summary_from(path: Path, tokens_per_step: int) -> Dict[str, Any]:
    """Load an existing `control_dense_r1` summary from a Milestone 3 metrics JSON or checkpoint."""
    if not path.exists():
        raise FileNotFoundError(f"--control-eval-from file not found: {path}")
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload.get("control_dense_r1"), dict):
            return payload["control_dense_r1"]
        if isinstance(payload.get("final_eval"), dict) and "tokens_trained" in payload:
            return payload
        raise ValueError(f"JSON file {path} does not contain a 'control_dense_r1' summary.")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    extra_meta = ckpt.get("extra_meta") or {}
    final_eval = extra_meta.get("final_eval")
    if not isinstance(final_eval, dict):
        raise ValueError(f"Checkpoint {path} is missing extra_meta['final_eval'].")
    global_step = int(ckpt["global_step"])
    return {
        "run_name": extra_meta.get("run_name", "control_dense_r1"),
        "steps_completed": global_step,
        "tokens_trained": int(extra_meta.get("tokens_trained", global_step * tokens_per_step)),
        "final_loader_cursor": ckpt.get("loader_state_dict"),
        "step0_eval": extra_meta.get("step0_eval"),
        "final_eval": final_eval,
        "checkpoint_path": str(path),
        "loaded_from": str(path),
    }


def main() -> int:
    args = parse_args()
    if not args.run_name_looped or not args.run_name_looped.strip():
        raise ValueError("--run-name-looped must be a non-empty string.")
    if not args.skip_control and args.run_name_looped == "control_dense_r1":
        raise ValueError("--run-name-looped cannot be 'control_dense_r1' when control run is active.")

    is_distributed, rank, local_rank, world_size, device = _init_dist()

    try:
        train_shards, val_shard = _discover_shards(args.shards_dir)
        tokens_per_step = world_size * args.micro_batch * args.grad_accum * args.seq_len
        if args.total_tokens is not None:
            if args.total_tokens <= 0:
                raise ValueError(f"--total-tokens must be positive, got {args.total_tokens}")
            args.max_steps = max(1, math.ceil(args.total_tokens / tokens_per_step))

        if rank == 0:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            print(
                f"=== Milestone 3 (Stage 1 Smoke Run) ===\n"
                f"  world_size={world_size}, device={device}, model_id={args.model_id}\n"
                f"  train_shards={len(train_shards)} files, val_shard={val_shard}\n"
                f"  micro_batch={args.micro_batch}, grad_accum={args.grad_accum}, seq_len={args.seq_len}, "
                f"tokens/step={tokens_per_step:,}, max_steps={args.max_steps} "
                f"(total_tokens={args.max_steps * tokens_per_step:,})\n"
                f"  val_steps={args.val_steps}, val_micro_batch={args.val_micro_batch} "
                f"(val_tokens_per_eval={world_size * args.val_micro_batch * args.seq_len * args.val_steps:,})",
                flush=True,
            )

        control_summary: Optional[Dict[str, Any]] = None
        step0_control_val_loss: Optional[float] = None
        if not args.skip_control:
            control_summary, control_preempted = run_training_experiment(
                run_name="control_dense_r1",
                is_looped_run=False,
                args=args,
                train_shards=train_shards,
                val_shard=val_shard,
                device=device,
                is_distributed=is_distributed,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                resume_path=args.resume_control,
            )
            step0_control_val_loss = float(control_summary["step0_eval"]["val_loss"])
            if control_preempted:
                if rank == 0:
                    print("Preempted during control_dense_r1; exiting cleanly for Slurm requeue.", flush=True)
                return 0
            if args.only_control:
                if rank == 0:
                    report = {
                        "milestone": "milestone3_stage1_dense_control",
                        "world_size": world_size,
                        "tokens_per_step": tokens_per_step,
                        "max_steps": args.max_steps,
                        "total_tokens_per_run": args.max_steps * tokens_per_step,
                        "preempted": False,
                        "control_dense_r1": control_summary,
                    }
                    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    print(f"\nSaved Dense R=1 control metrics -> {args.output_json}", flush=True)
                return 0
        elif args.control_eval_from is not None:
            control_summary = _load_control_summary_from(args.control_eval_from, tokens_per_step)
            if isinstance(control_summary.get("step0_eval"), dict) and "val_loss" in control_summary["step0_eval"]:
                step0_control_val_loss = float(control_summary["step0_eval"]["val_loss"])
            if rank == 0:
                print(
                    f"Loaded control_dense_r1 baseline from {args.control_eval_from} "
                    f"(tokens_trained={control_summary['tokens_trained']:,}, "
                    f"val_loss={control_summary['final_eval']['val_loss']}, "
                    f"val_ppl={control_summary['final_eval']['val_ppl']})",
                    flush=True,
                )

        looped_summary, looped_preempted = run_training_experiment(
            run_name=args.run_name_looped,
            is_looped_run=True,
            args=args,
            train_shards=train_shards,
            val_shard=val_shard,
            device=device,
            is_distributed=is_distributed,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            resume_path=args.resume_looped,
            step0_control_val_loss=step0_control_val_loss,
        )

        if rank == 0:
            comparison: Dict[str, Any] = {}
            if control_summary is not None:
                iso_token_match = control_summary["tokens_trained"] == looped_summary["tokens_trained"]
                iso_cursor_match = control_summary["final_loader_cursor"] == looped_summary["final_loader_cursor"]
                if args.skip_control and args.control_eval_from is not None and not looped_preempted:
                    if not iso_token_match or not iso_cursor_match:
                        raise ValueError(
                            f"Iso-token verification failed against {args.control_eval_from}: "
                            f"iso_token_match={iso_token_match} "
                            f"({control_summary['tokens_trained']} vs {looped_summary['tokens_trained']}), "
                            f"iso_cursor_match={iso_cursor_match} "
                            f"({control_summary['final_loader_cursor']} vs {looped_summary['final_loader_cursor']})"
                        )

                ctrl_final = control_summary["final_eval"]
                loop_final = looped_summary["final_eval"]
                comparison = {
                    "iso_token_match": iso_token_match,
                    "iso_cursor_match": iso_cursor_match,
                    "step0_l0_diff_vs_control": looped_summary["step0_parity_diff_vs_control"],
                    "control_final_val_loss": ctrl_final["val_loss"],
                    "control_final_val_ppl": ctrl_final["val_ppl"],
                    "looped_final_val_loss": loop_final["val_loss"],
                    "looped_final_val_lm_loss": loop_final["val_lm_loss"],
                    "looped_final_val_lm_ppl": loop_final["val_lm_ppl"],
                    "looped_final_per_loop_val_losses": loop_final["per_loop_val_losses"],
                    "delta_val_lm_loss_looped_minus_control": round(
                        loop_final["val_lm_loss"] - ctrl_final["val_loss"], 6
                    ),
                    "delta_best_loop_minus_control": round(
                        min(loop_final["per_loop_val_losses"]) - ctrl_final["val_loss"], 6
                    ),
                }

            report = {
                "milestone": "milestone3_stage1",
                "world_size": world_size,
                "tokens_per_step": tokens_per_step,
                "max_steps": args.max_steps,
                "total_tokens_per_run": args.max_steps * tokens_per_step,
                "preempted": looped_preempted,
                "looped_run_name": args.run_name_looped,
                "comparison": comparison,
                "control_dense_r1": control_summary,
                args.run_name_looped: looped_summary,
            }
            args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved Milestone 3 metrics -> {args.output_json}", flush=True)
            if comparison:
                print(f"Comparison summary: {json.dumps(comparison, indent=2)}", flush=True)

        return 0
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
