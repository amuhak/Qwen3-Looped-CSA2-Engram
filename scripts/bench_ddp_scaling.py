"""Multi-GPU DDP scaling & batch/coda-mode throughput benchmark for Qwen3LoopedCSAEngram.

Benchmarks Compiled BF16 (`compile_core(include_prelude_coda=True)`, `DDP(..., gradient_as_bucket_view=True)`,
`AdamW(..., betas=(0.9, 0.95), fused=True)` with exact `train_stage1.py` parameter groups) across 1..8 GPUs:
  - b4_ga1_all_loops
  - b6_ga1_all_loops
  - b6_ga2_all_loops (with `no_sync()` on non-final microsteps)
  - b8_ga1_all_loops (cleanly catches OOM if it exceeds VRAM)
  - final_plus_random & exit_weighted_single at the winning `all_loops` batch size

Usage:
    CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 scripts/bench_ddp_scaling.py --out-json perf_reports/ddp_w1.json
    torchrun --standalone --nproc_per_node=2 scripts/bench_ddp_scaling.py --out-json perf_reports/ddp_w2.json --baseline-json perf_reports/ddp_w1.json --combined-out perf_reports/h200_final_opt_and_ddp.json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_qwen3.config import Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.fused_ce import resolve_ce_backend  # noqa: E402
from looped_qwen3.model import Qwen3LoopedCSAEngram  # noqa: E402


def _init_dist() -> Tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for bench_ddp_scaling.py")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    is_distributed = world_size > 1
    if is_distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    return is_distributed, rank, local_rank, world_size, device


def _barrier(is_distributed: bool) -> None:
    if is_distributed and dist.is_initialized():
        dist.barrier()


def _build_stage1_adamw(raw_model: Qwen3LoopedCSAEngram) -> torch.optim.Optimizer:
    """Match `train_stage1.py:_build_optimizer` parameter groups with `AdamW(fused=True)`."""
    seen_ids: set[int] = set()
    backbone_params: List[nn.Parameter] = []
    upcycle_params: List[nn.Parameter] = []
    engram_table_params: List[nn.Parameter] = []

    upcycle_prefixes = ("alpha_mix", "exit_gate.", "engram_table.", "engram_gates.")
    backbone_prefixes = ("embed_tokens.", "lm_head.", "prelude.", "core.", "coda.", "norm.")

    for name, param in raw_model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if name.startswith("engram_table."):
            engram_table_params.append(param)
        elif name.startswith(upcycle_prefixes):
            upcycle_params.append(param)
        elif name.startswith(backbone_prefixes):
            backbone_params.append(param)
        else:
            raise ValueError(f"Unclassified parameter {name!r}")

    groups: List[Dict[str, Any]] = [
        {"name": "backbone", "params": backbone_params, "lr": 2e-5, "weight_decay": 0.01},
    ]
    if upcycle_params:
        groups.append({"name": "upcycle_new", "params": upcycle_params, "lr": 2e-4, "weight_decay": 0.0})
    if engram_table_params:
        groups.append({"name": "engram_table", "params": engram_table_params, "lr": 2e-4, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)


def _cleanup(*objs: object) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_config(
    name: str,
    *,
    micro_batch: int,
    grad_accum: int,
    coda_loss_mode: str,
    args: argparse.Namespace,
    is_distributed: bool,
    rank: int,
    local_rank: int,
    world_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    raw_model: Optional[Qwen3LoopedCSAEngram] = None
    model: Optional[nn.Module] = None
    opt: Optional[torch.optim.Optimizer] = None
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []

    oom_flag = torch.zeros((), dtype=torch.int32, device=device)
    result: Dict[str, Any] = {
        "name": name,
        "micro_batch": int(micro_batch),
        "grad_accum": int(grad_accum),
        "seq_len": int(args.seq_len),
        "coda_loss_mode": coda_loss_mode,
        "world_size": int(world_size),
    }

    try:
        cfg = Qwen3LoopedCSAEngramConfig(
            num_loops=args.loops,
            engram_enabled=not args.no_engram,
            csa2_mode="dense",
            fused_linear_ce=True,
            ce_backend=args.ce_backend,
            coda_loss_mode=coda_loss_mode,
        )
        torch.manual_seed(args.seed + rank)
        raw_model = Qwen3LoopedCSAEngram(cfg).to(device=device, dtype=torch.bfloat16)
        raw_model.alpha_mix.data = raw_model.alpha_mix.data.float()
        raw_model.rotary_emb.inv_freq = raw_model.rotary_emb.inv_freq.float()
        raw_model.train()

        opt = _build_stage1_adamw(raw_model)
        if not args.no_compile:
            raw_model.compile_core(include_prelude_coda=True)

        model = (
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

        # Pre-allocate deterministic synthetic batches on device so input generation does not skew step time
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 100 + rank)
        num_pool = max(4, grad_accum)
        for _ in range(num_pool):
            ids = torch.randint(0, 151936, (micro_batch, args.seq_len), generator=gen, dtype=torch.long).to(device)
            batches.append((ids, ids.clone()))

        inv_accum = 1.0 / float(grad_accum)
        last_loss_t = torch.zeros((), dtype=torch.float32, device=device)

        def _do_step(step_idx: int) -> None:
            nonlocal last_loss_t
            assert model is not None and opt is not None
            opt.zero_grad(set_to_none=True)
            step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
            for micro_idx in range(grad_accum):
                x, y = batches[(step_idx * grad_accum + micro_idx) % len(batches)]
                sync_ctx = (
                    model.no_sync()
                    if (is_distributed and micro_idx < grad_accum - 1)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    out = model(input_ids=x, labels=y)
                    assert out.loss is not None
                    (out.loss * inv_accum).backward()
                    step_loss_t = step_loss_t + out.loss.detach().float() * inv_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss_t = step_loss_t

        # Warmup (compile specialization + DDP bucket setup)
        for w_idx in range(args.warmup_steps):
            _do_step(w_idx)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        _barrier(is_distributed)

        t0 = time.perf_counter()
        for b_idx in range(args.bench_steps):
            _do_step(args.warmup_steps + b_idx)
        torch.cuda.synchronize(device)
        _barrier(is_distributed)
        elapsed_s = time.perf_counter() - t0

        loss_val = float(last_loss_t.item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Non-finite loss in {name}: {loss_val}")

        peak_alloc_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        peak_res_gb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 3)
        if is_distributed:
            mem_t = torch.tensor([peak_alloc_gb, peak_res_gb], dtype=torch.float64, device=device)
            dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
            peak_alloc_gb, peak_res_gb = float(mem_t[0].item()), float(mem_t[1].item())

        mean_step_s = elapsed_s / float(args.bench_steps)
        toks_per_gpu = micro_batch * grad_accum * args.seq_len
        toks_global = toks_per_gpu * world_size
        tok_s_gpu = float(toks_per_gpu) / mean_step_s
        tok_s_agg = float(toks_global) / mean_step_s

        result.update(
            {
                "status": "ok",
                "ce_backend_resolved": resolve_ce_backend(args.ce_backend, device),
                "compiled": not args.no_compile,
                "tokens_per_step_per_gpu": int(toks_per_gpu),
                "tokens_per_step_global": int(toks_global),
                "mean_step_ms": round(mean_step_s * 1000.0, 2),
                "tok_per_sec_per_gpu": round(tok_s_gpu, 1),
                "tok_per_sec_aggregate": round(tok_s_agg, 1),
                "peak_alloc_gb": round(peak_alloc_gb, 3),
                "peak_reserved_gb": round(peak_res_gb, 3),
                "last_loss": round(loss_val, 5),
            }
        )
    except torch.cuda.OutOfMemoryError as exc:
        oom_flag.fill_(1)
        result.update({"status": "oom", "error": str(exc).splitlines()[0]})
    finally:
        if is_distributed and dist.is_initialized():
            dist.all_reduce(oom_flag, op=dist.ReduceOp.MAX)
            if int(oom_flag.item()) > 0 and result.get("status") != "oom":
                result.update({"status": "oom", "error": "peer rank hit OutOfMemoryError"})
        batches.clear()
        _cleanup(opt, model, raw_model)
        _barrier(is_distributed)

    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="1..8 GPU DDP scaling benchmark for Looped Qwen3.")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--bench-steps", type=int, default=15)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--ce-backend",
        choices=("auto", "liger", "cut_ce", "compiled_chunk", "tiled_python"),
        default="auto",
    )
    p.add_argument("--no-engram", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--out-json", type=Path, default=Path("perf_reports/ddp_bench.json"))
    p.add_argument("--baseline-json", type=Path, default=None, help="Optional world_size=1 JSON for scaling efficiency.")
    p.add_argument("--combined-out", type=Path, default=None, help="Optional merged JSON path.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    is_distributed, rank, local_rank, world_size, device = _init_dist()
    try:
        if rank == 0:
            print(
                f"=== DDP Scaling Benchmark | world_size={world_size} | gpu={torch.cuda.get_device_name(device)} | "
                f"seq_len={args.seq_len} | ce_backend={args.ce_backend} -> {resolve_ce_backend(args.ce_backend, device)} ===",
                flush=True,
            )

        base_specs = [
            ("b4_ga1_all_loops", 4, 1, "all_loops"),
            ("b6_ga1_all_loops", 6, 1, "all_loops"),
            ("b6_ga2_all_loops", 6, 2, "all_loops"),
            ("b8_ga1_all_loops", 8, 1, "all_loops"),
        ]
        results: List[Dict[str, Any]] = []
        best_batch = 4
        best_tps = -1.0

        for cfg_name, mb, ga, coda_mode in base_specs:
            res = _run_config(
                cfg_name,
                micro_batch=mb,
                grad_accum=ga,
                coda_loss_mode=coda_mode,
                args=args,
                is_distributed=is_distributed,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                device=device,
            )
            results.append(res)
            if res.get("status") == "ok" and ga == 1 and float(res["tok_per_sec_per_gpu"]) > best_tps:
                best_tps = float(res["tok_per_sec_per_gpu"])
                best_batch = mb
            if rank == 0:
                print(f"  [{cfg_name}] {res}", flush=True)

        # Evaluate fast coda_loss_mode options at winning batch size (prefer B=6 if it fit, else best_batch)
        fast_coda_mb = 6 if any(r["name"] == "b6_ga1_all_loops" and r["status"] == "ok" for r in results) else best_batch
        for coda_mode in ("final_plus_random", "exit_weighted_single"):
            cfg_name = f"b{fast_coda_mb}_ga1_{coda_mode}"
            res = _run_config(
                cfg_name,
                micro_batch=fast_coda_mb,
                grad_accum=1,
                coda_loss_mode=coda_mode,
                args=args,
                is_distributed=is_distributed,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                device=device,
            )
            results.append(res)
            if rank == 0:
                print(f"  [{cfg_name}] {res}", flush=True)

        baseline_by_name: Dict[str, Dict[str, Any]] = {}
        if args.baseline_json is not None and args.baseline_json.exists():
            base_payload = json.loads(args.baseline_json.read_text(encoding="utf-8"))
            for r in base_payload.get("results", []):
                if r.get("status") == "ok":
                    baseline_by_name[r["name"]] = r

        if baseline_by_name:
            for r in results:
                if r.get("status") == "ok" and r["name"] in baseline_by_name:
                    b_tps = float(baseline_by_name[r["name"]]["tok_per_sec_per_gpu"])
                    if b_tps > 0:
                        r["scaling_efficiency_pct"] = round(
                            100.0 * float(r["tok_per_sec_aggregate"]) / (float(world_size) * b_tps), 2
                        )

        if rank == 0:
            payload = {
                "world_size": world_size,
                "gpu_name": torch.cuda.get_device_name(device),
                "seq_len": args.seq_len,
                "loops": args.loops,
                "warmup_steps": args.warmup_steps,
                "bench_steps": args.bench_steps,
                "ce_backend": args.ce_backend,
                "ce_backend_resolved": resolve_ce_backend(args.ce_backend, device),
                "compiled": not args.no_compile,
                "results": results,
            }
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved DDP benchmark -> {args.out_json}", flush=True)

            if args.combined_out is not None:
                combined = {
                    "single_gpu": json.loads(args.baseline_json.read_text(encoding="utf-8"))
                    if (args.baseline_json is not None and args.baseline_json.exists())
                    else None,
                    f"ddp_w{world_size}": payload,
                }
                args.combined_out.parent.mkdir(parents=True, exist_ok=True)
                args.combined_out.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
                print(f"Saved combined DDP benchmark -> {args.combined_out}", flush=True)

        _barrier(is_distributed)
        return 0
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
