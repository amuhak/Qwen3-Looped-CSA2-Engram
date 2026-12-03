"""Milestone 2 verification: Hopper FP8 blockwise precision boundary, BF16 vs FP8 throughput/MFU,
and 200-step R=3 numerical stability on packed uint32 Nemotron shards.

Runnable on single GPU or multi-GPU DDP:
    python tests/test_milestone2_fp8.py --synthetic-fallback
    torchrun --standalone --nproc_per_node=4 tests/test_milestone2_fp8.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

# Configure Hopper FP8 env before importing Transformer Engine anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.fp8 import configure_hopper_fp8_env, count_te_linears  # noqa: E402

configure_hopper_fp8_env()


H200_BF16_PEAK_TFLOPS = 989.0
H200_FP8_PEAK_TFLOPS = 1979.0


class PackedShardBatchSampler:
    """Deterministic batch sampler over packed `uint32` `.bin` token shards."""

    def __init__(
        self,
        shards_dir: Path,
        batch_size: int,
        seq_len: int,
        vocab_size: int,
        rank: int = 0,
        world_size: int = 1,
        synthetic_fallback: bool = False,
        seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.tokens_per_batch = batch_size * seq_len

        shard_paths = sorted(shards_dir.rglob("*.bin")) if shards_dir.exists() else []
        self._memmaps: List[np.memmap] = []
        self._shard_tokens: List[int] = []
        self._usable_windows: List[int] = []

        for path in shard_paths:
            mm = np.memmap(path, dtype=np.uint32, mode="r")
            n_tok = int(mm.shape[0])
            n_win = n_tok // self.tokens_per_batch
            if n_win > 0:
                self._memmaps.append(mm)
                self._shard_tokens.append(n_tok)
                self._usable_windows.append(n_win)

        self.total_windows = sum(self._usable_windows)
        self.using_synthetic = False
        if self.total_windows == 0:
            if not synthetic_fallback:
                raise FileNotFoundError(
                    f"No packed uint32 `.bin` shards with >= {self.tokens_per_batch} tokens found in "
                    f"{shards_dir}. Run the Milestone 1 CPU packer first or pass `--synthetic-fallback`."
                )
            self.using_synthetic = True
            self.source_description = f"synthetic_fallback(seed={seed})"
            self._gen = torch.Generator(device="cpu").manual_seed(seed + rank * 1009)
        else:
            total_tokens = sum(self._shard_tokens)
            self.source_description = (
                f"packed_uint32_shards(dir={shards_dir}, files={len(self._memmaps)}, "
                f"tokens={total_tokens:,}, windows={self.total_windows:,})"
            )
            self._cum_windows = np.cumsum(self._usable_windows)
            self._cursor = rank

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.using_synthetic:
            input_ids = torch.randint(
                0,
                self.vocab_size,
                (self.batch_size, self.seq_len),
                generator=self._gen,
                dtype=torch.long,
            ).to(device, non_blocking=True)
            return input_ids, input_ids.clone()

        win_idx = self._cursor % self.total_windows
        self._cursor += max(1, self.world_size)

        shard_idx = int(np.searchsorted(self._cum_windows, win_idx, side="right"))
        prev_cum = int(self._cum_windows[shard_idx - 1]) if shard_idx > 0 else 0
        local_win = win_idx - prev_cum
        start = local_win * self.tokens_per_batch
        end = start + self.tokens_per_batch

        arr = np.asarray(self._memmaps[shard_idx][start:end], dtype=np.int64)
        max_tok = int(arr.max())
        if max_tok >= self.vocab_size:
            raise ValueError(
                f"Token ID {max_tok} >= vocab_size {self.vocab_size} in shard {shard_idx}; "
                "verify shard dtype is uint32 for Qwen3-0.6B-Base."
            )
        input_ids = torch.from_numpy(arr.reshape(self.batch_size, self.seq_len)).to(
            device=device, dtype=torch.long, non_blocking=True
        )
        return input_ids, input_ids.clone()


def _init_dist() -> Tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if not torch.cuda.is_available():
        raise RuntimeError("Milestone 2 FP8 test requires CUDA (H200 GPU).")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    is_distributed = world_size > 1
    if is_distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return is_distributed, rank, local_rank, world_size, device


def _cleanup(*objs: object) -> None:
    for obj in objs:
        del obj
    gc.collect()
    torch.cuda.empty_cache()


def _build_model(
    args: argparse.Namespace,
    device: torch.device,
    is_distributed: bool,
    rank: int,
) -> Qwen3LoopedCSAEngram:
    # Ensure rank 0 populates the HF cache before other ranks read it.
    if is_distributed and rank != 0:
        dist.barrier()

    if args.init_from_config:
        cfg = Qwen3LoopedCSAEngramConfig(
            num_loops=args.num_loops,
            engram_enabled=True,
            engram_zero_init=True,
            engram_table_size=args.engram_table_size,
            csa2_mode="dense",
        )
        model = Qwen3LoopedCSAEngram(cfg).to(device=device, dtype=torch.bfloat16)
        model.alpha_mix.data = model.alpha_mix.data.float()
    else:
        model = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            device=device,
            num_loops=args.num_loops,
            engram_enabled=True,
            engram_zero_init=True,
            engram_table_size=args.engram_table_size,
            csa2_mode="dense",
        )

    if is_distributed and rank == 0:
        dist.barrier()
    return model


def _estimate_active_flops_per_token(model: Qwen3LoopedCSAEngram, seq_len: int) -> Dict[str, float]:
    """Estimate active fwd+bwd FLOPs per token for R-looped Qwen3 + Engram training."""
    cfg = model.config
    R = cfg.num_loops

    def _linear_params(mod: nn.Module) -> int:
        total = 0
        for m in mod.modules():
            if hasattr(m, "in_features") and hasattr(m, "out_features"):
                total += int(m.in_features) * int(m.out_features)
        return total

    prelude_params = _linear_params(model.prelude)
    core_params = _linear_params(model.core)
    coda_params = _linear_params(model.coda)
    lm_head_params = int(cfg.hidden_size) * int(cfg.vocab_size)
    engram_gate_params = _linear_params(model.engram_gates) if model.engram_gates is not None else 0

    active_linear_params = (
        prelude_params + R * core_params + R * coda_params + R * lm_head_params + R * engram_gate_params
    )
    fp8_linear_params = R * core_params
    linear_flops = 6.0 * float(active_linear_params)
    fp8_linear_flops = 6.0 * float(fp8_linear_params)

    total_layer_passes = cfg.num_prelude_layers + R * cfg.num_core_layers + R * cfg.num_coda_layers
    # Causal self-attention fwd+bwd FLOPs per token: 6 * num_heads * head_dim * seq_len per layer-pass.
    attn_flops = 6.0 * float(total_layer_passes) * float(cfg.num_attention_heads * cfg.head_dim * seq_len)
    total_flops = linear_flops + attn_flops
    fp8_fraction = fp8_linear_flops / total_flops if total_flops > 0 else 0.0
    return {
        "total_flops_per_token": total_flops,
        "fp8_core_flops_per_token": fp8_linear_flops,
        "fp8_fraction": fp8_fraction,
        "active_linear_params": float(active_linear_params),
    }


def _verify_precision_boundary(model: Qwen3LoopedCSAEngram, expected_core_te: int) -> Dict[str, Any]:
    import transformer_engine.common.recipe as te_recipe  # type: ignore[import-not-found]
    import transformer_engine.pytorch as te  # type: ignore[import-not-found]

    assert os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES") == "1", (
        "NVTE_FP8_BLOCK_SCALING_FP32_SCALES must equal '1' on Hopper H200."
    )
    assert model.fp8_enabled is True
    assert isinstance(model.fp8_recipe, te_recipe.Float8BlockScaling), (
        f"Expected Float8BlockScaling recipe, got {type(model.fp8_recipe)}"
    )
    delayed_cls = getattr(te_recipe, "DelayedScaling", None)
    if delayed_cls is not None:
        assert not isinstance(model.fp8_recipe, delayed_cls), "DelayedScaling is strictly forbidden."

    counts = count_te_linears(model)
    assert counts["core"] == expected_core_te, f"Expected {expected_core_te} te.Linear in core, got {counts}"
    assert counts["prelude"] == 0, f"Prelude must stay BF16/FP32, got {counts}"
    assert counts["coda"] == 0, f"Coda must stay BF16/FP32, got {counts}"
    assert counts["other"] == 0, f"Non-core modules must stay BF16/FP32, got {counts}"

    # Verify non-core modules were not converted to te.Linear
    assert not isinstance(model.lm_head, te.Linear)
    assert not isinstance(model.exit_gate.proj, te.Linear)
    if model.engram_gates is not None:
        for gate in model.engram_gates.values():
            for sub in gate.modules():
                assert not isinstance(sub, te.Linear)

    for layer in model.core:
        for mod in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            assert isinstance(mod, te.Linear)
            assert mod.in_features % 128 == 0 and mod.out_features % 128 == 0

    return {
        "te_linear_counts": counts,
        "recipe_class": type(model.fp8_recipe).__name__,
        "fp8_format": str(getattr(model.fp8_recipe, "fp8_format", "unknown")),
        "nvte_fp8_block_scaling_fp32_scales": os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES"),
    }


def _make_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    except Exception:
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)


def _run_benchmark(
    model: nn.Module,
    raw_model: Qwen3LoopedCSAEngram,
    sampler: PackedShardBatchSampler,
    args: argparse.Namespace,
    device: torch.device,
    is_distributed: bool,
    world_size: int,
    label: str,
) -> Dict[str, Any]:
    optimizer = _make_optimizer(model, lr=args.lr)
    model.train()
    flops_info = _estimate_active_flops_per_token(raw_model, args.seq_len)
    tokens_per_gpu_step = args.batch_size * args.seq_len

    torch.cuda.reset_peak_memory_stats(device)

    for step in range(args.bench_warmup + args.bench_steps):
        if step == args.bench_warmup:
            torch.cuda.synchronize(device)
            if is_distributed:
                dist.barrier()
            t0 = time.perf_counter()

        input_ids, labels = sampler.next_batch(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        if not torch.isfinite(out.loss):
            raise RuntimeError(f"[{label}] Non-finite loss during benchmark step {step}: {out.loss}")
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    torch.cuda.synchronize(device)
    if is_distributed:
        dist.barrier()
    elapsed = time.perf_counter() - t0

    step_time_s = elapsed / float(args.bench_steps)
    toks_per_sec_per_gpu = float(tokens_per_gpu_step) / step_time_s
    agg_toks_per_sec = toks_per_sec_per_gpu * float(world_size)
    tflops_per_gpu = (toks_per_sec_per_gpu * flops_info["total_flops_per_token"]) / 1e12
    peak_mem_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)

    fp8_frac = flops_info["fp8_fraction"]
    hybrid_peak = 1.0 / (fp8_frac / H200_FP8_PEAK_TFLOPS + (1.0 - fp8_frac) / H200_BF16_PEAK_TFLOPS)

    metrics: Dict[str, Any] = {
        "step_time_ms": round(step_time_s * 1000.0, 3),
        "tokens_per_sec_per_gpu": round(toks_per_sec_per_gpu, 2),
        "aggregate_tokens_per_sec": round(agg_toks_per_sec, 2),
        "tflops_per_gpu": round(tflops_per_gpu, 2),
        "mfu_bf16_989_tflops": round(tflops_per_gpu / H200_BF16_PEAK_TFLOPS, 4),
        "mfu_fp8_1979_tflops": round(tflops_per_gpu / H200_FP8_PEAK_TFLOPS, 4),
        "mfu_hybrid_peak_tflops": round(tflops_per_gpu / hybrid_peak, 4),
        "hybrid_theoretical_peak_tflops": round(hybrid_peak, 2),
        "fp8_core_flop_fraction": round(fp8_frac, 4),
        "peak_memory_gb": round(peak_mem_gb, 3),
    }
    del optimizer
    return metrics


def _check_all_grads_finite(model: nn.Module, step: int, rank: int) -> None:
    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise FloatingPointError(
                f"Rank {rank} detected non-finite gradient on '{name}' at stability step {step}."
            )


def _run_stability_test(
    model: nn.Module,
    sampler: PackedShardBatchSampler,
    args: argparse.Namespace,
    device: torch.device,
    is_distributed: bool,
    rank: int,
) -> Dict[str, Any]:
    optimizer = _make_optimizer(model, lr=args.lr)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)

    losses: List[float] = []
    grad_norms: List[float] = []
    per_loop_first: Optional[List[float]] = None
    per_loop_last: Optional[List[float]] = None
    nan_inf_count = 0

    t_start = time.perf_counter()
    for step in range(args.stability_steps):
        input_ids, labels = sampler.next_batch(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)

        if out.logits is not None and not torch.isfinite(out.logits).all():
            nan_inf_count += 1
            raise FloatingPointError(f"Rank {rank} detected NaN/Inf logits at stability step {step}.")
        if out.loss is None or not torch.isfinite(out.loss):
            nan_inf_count += 1
            raise FloatingPointError(f"Rank {rank} detected NaN/Inf loss at stability step {step}: {out.loss}")
        if out.lm_loss is None or not torch.isfinite(out.lm_loss):
            nan_inf_count += 1
            raise FloatingPointError(f"Rank {rank} detected NaN/Inf lm_loss at stability step {step}")
        if out.kl_loss is None or not torch.isfinite(out.kl_loss):
            nan_inf_count += 1
            raise FloatingPointError(f"Rank {rank} detected NaN/Inf kl_loss at stability step {step}")
        if out.per_loop_losses is not None:
            for loop_idx, l_r in enumerate(out.per_loop_losses):
                if not torch.isfinite(l_r):
                    nan_inf_count += 1
                    raise FloatingPointError(
                        f"Rank {rank} detected NaN/Inf per_loop_losses[{loop_idx}] at step {step}"
                    )

        out.loss.backward()
        _check_all_grads_finite(model, step, rank)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not np.isfinite(grad_norm):
            nan_inf_count += 1
            raise FloatingPointError(f"Rank {rank} detected non-finite grad_norm at step {step}: {grad_norm}")

        optimizer.step()

        loss_val = float(out.loss.detach().item())
        losses.append(loss_val)
        grad_norms.append(grad_norm)

        if out.per_loop_losses is not None:
            cur_loop_vals = [round(float(x.item()), 5) for x in out.per_loop_losses]
            if step == 0:
                per_loop_first = cur_loop_vals
            per_loop_last = cur_loop_vals

        if rank == 0 and (step == 0 or (step + 1) % 20 == 0 or step == args.stability_steps - 1):
            print(
                f"  [stability step {step + 1:3d}/{args.stability_steps}] "
                f"loss={loss_val:.4f} grad_norm={grad_norm:.4f} per_loop={per_loop_last}",
                flush=True,
            )

    torch.cuda.synchronize(device)
    if is_distributed:
        dist.barrier()
    elapsed = time.perf_counter() - t_start
    peak_mem_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)

    del optimizer
    return {
        "steps_completed": len(losses),
        "nan_inf_count": nan_inf_count,
        "elapsed_sec": round(elapsed, 2),
        "initial_loss": round(losses[0], 5),
        "final_loss": round(losses[-1], 5),
        "min_loss": round(min(losses), 5),
        "max_loss": round(max(losses), 5),
        "max_grad_norm": round(max(grad_norms), 5),
        "per_loop_losses_first": per_loop_first,
        "per_loop_losses_last": per_loop_last,
        "peak_memory_gb": round(peak_mem_gb, 3),
        "loss_history": [round(x, 5) for x in losses],
        "passed": nan_inf_count == 0 and len(losses) == args.stability_steps,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 2 Hopper FP8 benchmark and stability verification.")
    parser.add_argument("--model-id", type=str, default=os.environ.get("QWEN3_MODEL_ID", "Qwen/Qwen3-0.6B-Base"))
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--synthetic-fallback", action="store_true")
    parser.add_argument("--init-from-config", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--num-loops", type=int, default=3)
    parser.add_argument("--engram-table-size", type=int, default=500009)
    parser.add_argument("--fp8-format", type=str, default="HYBRID", choices=["HYBRID", "E4M3"])
    parser.add_argument("--bench-warmup", type=int, default=5)
    parser.add_argument("--bench-steps", type=int, default=20)
    parser.add_argument("--stability-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-bf16-bench", action="store_true")
    parser.add_argument("--output-json", type=Path, default=Path("logs/milestone2_fp8_metrics.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    is_distributed, rank, local_rank, world_size, device = _init_dist()
    torch.manual_seed(args.seed + rank)

    try:
        tokens_per_gpu = args.batch_size * args.seq_len
        if rank == 0:
            print(
                f"=== Milestone 2 Hopper FP8 Verification ===\n"
                f"  gpu={torch.cuda.get_device_name(device)}, world_size={world_size}, "
                f"batch={args.batch_size}, seq_len={args.seq_len} (tokens/gpu={tokens_per_gpu}), "
                f"R={args.num_loops}, fp8_format={args.fp8_format}",
                flush=True,
            )

        sampler = PackedShardBatchSampler(
            shards_dir=args.shards_dir,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=151936,
            rank=rank,
            world_size=world_size,
            synthetic_fallback=args.synthetic_fallback,
            seed=args.seed,
        )
        if rank == 0:
            print(f"  data_source={sampler.source_description}", flush=True)

        bf16_metrics: Optional[Dict[str, Any]] = None
        if not args.skip_bf16_bench:
            if rank == 0:
                print("\n[1/3] Running BF16 baseline throughput benchmark...", flush=True)
            bf16_raw = _build_model(args, device, is_distributed, rank)
            bf16_model: nn.Module = (
                DDP(bf16_raw, device_ids=[local_rank], output_device=local_rank) if is_distributed else bf16_raw
            )
            bf16_metrics = _run_benchmark(
                bf16_model, bf16_raw, sampler, args, device, is_distributed, world_size, label="BF16"
            )
            if rank == 0:
                print(f"  BF16 metrics: {bf16_metrics}", flush=True)
            _cleanup(bf16_model, bf16_raw)

        if rank == 0:
            print("\n[2/3] Enabling Hopper Float8BlockScaling on core & verifying precision boundary...", flush=True)
        fp8_raw = _build_model(args, device, is_distributed, rank)
        expected_core_te = fp8_raw.config.num_core_layers * 7  # 20 * 7 = 140
        replaced = fp8_raw.enable_fp8_core(fp8_format=args.fp8_format)
        assert replaced == expected_core_te, f"Expected {expected_core_te} replacements, got {replaced}"
        boundary_info = _verify_precision_boundary(fp8_raw, expected_core_te)
        if rank == 0:
            print(f"  Precision boundary verified: {boundary_info}", flush=True)

        fp8_model: nn.Module = (
            DDP(fp8_raw, device_ids=[local_rank], output_device=local_rank) if is_distributed else fp8_raw
        )

        if rank == 0:
            print("\n[2b/3] Running FP8 throughput & MFU benchmark...", flush=True)
        fp8_metrics = _run_benchmark(
            fp8_model, fp8_raw, sampler, args, device, is_distributed, world_size, label="FP8"
        )
        if bf16_metrics is not None and bf16_metrics["tokens_per_sec_per_gpu"] > 0:
            fp8_metrics["speedup_vs_bf16"] = round(
                fp8_metrics["tokens_per_sec_per_gpu"] / bf16_metrics["tokens_per_sec_per_gpu"], 4
            )
        if rank == 0:
            print(f"  FP8 metrics: {fp8_metrics}", flush=True)

        if rank == 0:
            print(f"\n[3/3] Running {args.stability_steps}-step FP8 R={args.num_loops} stability test...", flush=True)
        # Re-initialize fresh weights for clean 200-step stability run from step 0
        _cleanup(fp8_model, fp8_raw)
        fp8_raw_stab = _build_model(args, device, is_distributed, rank)
        fp8_raw_stab.enable_fp8_core(fp8_format=args.fp8_format)
        fp8_stab_model: nn.Module = (
            DDP(fp8_raw_stab, device_ids=[local_rank], output_device=local_rank) if is_distributed else fp8_raw_stab
        )
        stability_metrics = _run_stability_test(fp8_stab_model, sampler, args, device, is_distributed, rank)
        _cleanup(fp8_stab_model, fp8_raw_stab)

        if rank == 0:
            report = {
                "config": {
                    "model_id": args.model_id,
                    "init_from_config": bool(args.init_from_config),
                    "gpu_name": torch.cuda.get_device_name(device),
                    "world_size": world_size,
                    "batch_size_per_gpu": args.batch_size,
                    "seq_len": args.seq_len,
                    "tokens_per_gpu_per_step": tokens_per_gpu,
                    "num_loops": args.num_loops,
                    "engram_enabled": True,
                    "engram_table_size": args.engram_table_size,
                    "fp8_format": args.fp8_format,
                    "data_source": sampler.source_description,
                },
                "precision_boundary": boundary_info,
                "throughput_bf16": bf16_metrics,
                "throughput_fp8": fp8_metrics,
                "stability_200_steps": stability_metrics,
            }
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved Milestone 2 metrics to {args.output_json}")
            print("ALL MILESTONE 2 CHECKS PASSED.")
        return 0
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
