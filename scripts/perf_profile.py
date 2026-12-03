"""Adversarial single-GPU performance harness for Qwen3LoopedCSAEngram.

Captures a 5-step `torch.profiler` trace (record_shapes + profile_memory), reports
top CUDA kernels, GPU busy vs. wall (dispatch gap), VRAM breakdown, tok/s/GPU and
TFLOPS/GPU. Designed to run on 1x H200 (fp8 modes) or any single CUDA GPU (bf16).

Examples:
    python scripts/perf_profile.py --tag baseline
    python scripts/perf_profile.py --tag fused_ce --fused-ce
    python scripts/perf_profile.py --tag compiled --fused-ce --compile-core
    python scripts/perf_profile.py --tag fp8_block --fused-ce --fp8 block
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_qwen3.config import Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.fused_ce import resolve_ce_backend  # noqa: E402
from looped_qwen3.model import Qwen3LoopedCSAEngram  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tag", type=str, default="run")
    p.add_argument("--out-dir", type=str, default="perf_reports")
    p.add_argument("--no-engram", action="store_true")
    p.add_argument("--csa2", choices=("dense", "sparse", "sparse_fp4"), default="dense")
    p.add_argument("--no-fused-ce", action="store_true")
    p.add_argument(
        "--ce-backend",
        choices=("auto", "liger", "cut_ce", "compiled_chunk", "tiled_python"),
        default="auto",
    )
    p.add_argument(
        "--coda-loss-mode",
        choices=("all_loops", "final_plus_random", "exit_weighted_single"),
        default="all_loops",
    )
    p.add_argument("--compile-core", action="store_true")
    p.add_argument("--compile-probe", type=int, default=0, help="compile only first N core layers")
    p.add_argument("--no-compile-prelude-coda", action="store_true")
    p.add_argument("--compile-backend", type=str, default="inductor")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--with-optim", action="store_true", help="include clip_grad_norm_ + fused AdamW.step()")
    p.add_argument("--fp8", choices=("none", "block", "current"), default="none")
    p.add_argument("--trace", action="store_true", help="export chrome trace (large)")
    p.add_argument("--flops", action="store_true", help="measure FLOPs with FlopCounterMode")
    return p.parse_args()


def _build_model(args: argparse.Namespace) -> Qwen3LoopedCSAEngram:
    cfg = Qwen3LoopedCSAEngramConfig(
        num_loops=args.loops,
        engram_enabled=not args.no_engram,
        csa2_mode=args.csa2,
        fused_linear_ce=not args.no_fused_ce,
        ce_backend=args.ce_backend,
        coda_loss_mode=args.coda_loss_mode,
    )
    # Deterministic random init: perf runs do not need HF weights, but every
    # before/after comparison must start from the identical parameter set.
    torch.manual_seed(args.seed)
    model = Qwen3LoopedCSAEngram(cfg).to(device="cuda", dtype=torch.bfloat16)
    model.train()
    # alpha_mix must stay fp32 (parity with from_qwen3_pretrained)
    model.alpha_mix.data = model.alpha_mix.data.float()
    return model


def _make_batch(args: argparse.Namespace) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(args.seed + 1)
    b, l = args.micro_batch, args.seq_len
    ids = torch.randint(0, 151936, (b, l), generator=g, dtype=torch.long).cuda()
    labels = ids.clone()
    # Mask ~2% of positions to exercise the ignore_index path.
    mask = torch.rand((b, l), generator=g) < 0.02
    mask[:, 0] = True
    labels[mask] = -100
    return ids, labels


def _param_breakdown(model: torch.nn.Module) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for name, p in model.named_parameters():
        if name.startswith("embed_tokens") or name.startswith("lm_head"):
            g = "embed/lm_head"
        elif name.startswith("prelude"):
            g = "prelude"
        elif name.startswith("core"):
            g = "core"
        elif name.startswith("coda"):
            g = "coda"
        elif name.startswith("engram"):
            g = "engram"
        else:
            g = "other(norms/exit_gate/alpha_mix)"
        groups[g].append(p.numel() * p.element_size())
    out: Dict[str, Dict[str, float]] = {}
    for g, sizes in groups.items():
        out[g] = {"params_mb": round(sum(sizes) / 2**20, 2)}
    buf = sum(t.numel() * t.element_size() for t in model.buffers())
    out["_buffers"] = {"params_mb": round(buf / 2**20, 2)}
    return out


def _build_fused_adamw(model: Qwen3LoopedCSAEngram) -> torch.optim.Optimizer:
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name or name == "alpha_mix" or name.startswith("engram_table."):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": 0.01})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=2e-5, betas=(0.9, 0.95), fused=True)


def _step_once(
    model: Qwen3LoopedCSAEngram,
    ids: torch.Tensor,
    labels: torch.Tensor,
    opt: Optional[torch.optim.Optimizer],
) -> None:
    out = model(input_ids=ids, labels=labels)
    out.loss.backward()
    if opt is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    else:
        model.zero_grad(set_to_none=True)


def _timing_loop(model, ids, labels, args, opt: Optional[torch.optim.Optimizer]) -> Dict[str, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    wall = []
    for _ in range(args.steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _step_once(model, ids, labels, opt)
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1000.0)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    toks = args.micro_batch * args.seq_len
    mean_ms = sum(wall) / len(wall)
    return {
        "step_ms": round(mean_ms, 2),
        "step_ms_all": [round(x, 2) for x in wall],
        "tok_per_s": round(toks / (mean_ms / 1000.0), 1),
        "peak_alloc_mb": round(peak_alloc, 1),
        "peak_reserved_mb": round(peak_reserved, 1),
        "device_peak_allocated_gb": round(peak_alloc / 1024.0, 3),
        "device_peak_reserved_gb": round(peak_reserved / 1024.0, 3),
    }


def _count_flops(model, ids, labels, args) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc:
        out = model(input_ids=ids, labels=labels)
        out.loss.backward()
        model.zero_grad(set_to_none=True)
    return float(fc.get_total_flops())


def _profile(
    model, ids, labels, args, out_dir: Path, opt: Optional[torch.optim.Optimizer]
) -> Tuple[List[dict], List[dict], float, float]:
    from torch.profiler import ProfilerActivity, profile, schedule

    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    prof = profile(
        activities=acts,
        schedule=schedule(wait=0, warmup=1, active=args.steps, repeat=1),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    )
    torch.cuda.synchronize()
    prof.start()
    # First iteration is consumed by schedule(warmup=1) and is not recorded.
    _step_once(model, ids, labels, opt)
    prof.step()
    torch.cuda.synchronize()
    t0_ms = time.perf_counter()
    for _ in range(args.steps):
        _step_once(model, ids, labels, opt)
        prof.step()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0_ms) * 1000.0
    prof.stop()

    # Aggregate CUDA *kernel* events only. `key_averages()` also contains `aten::*`
    # host-side ops whose device time is the same kernels, which double counts and
    # produces nonsense busy percentages > 100%.
    from torch.autograd import DeviceType

    def _event_mem_bytes(ev) -> int:
        val = getattr(ev, "self_device_memory_usage", None)
        if val is None or val == 0:
            val = getattr(ev, "self_cuda_memory_usage", 0)
        return max(0, int(val or 0))

    agg: Dict[str, dict] = {}
    mem_agg: Dict[str, dict] = {}
    total_dev_us = 0.0
    for ev in prof.events():
        if (
            ev.name.startswith("ProfilerStep")
            or ev.name == "cudaDeviceSynchronize"
            or ev.name.startswith("## ")
        ):
            continue
        mem_b = _event_mem_bytes(ev)
        if mem_b > 0 and ev.name != "[memory]":
            m_entry = mem_agg.setdefault(ev.name, {"calls": 0, "mem_bytes": 0, "us": 0.0})
            m_entry["calls"] += 1
            m_entry["mem_bytes"] += mem_b
            m_entry["us"] += float(getattr(ev, "self_device_time_total", 0.0) or 0.0)
        if ev.device_type != DeviceType.CUDA:
            continue
        us = float(getattr(ev, "self_device_time_total", 0.0) or 0.0)
        entry = agg.setdefault(ev.name, {"calls": 0, "us": 0.0, "mem_bytes": 0})
        entry["calls"] += 1
        entry["us"] += us
        entry["mem_bytes"] += mem_b
        total_dev_us += us

    rows = [
        {
            "name": name,
            "calls": d["calls"],
            "dev_ms": d["us"] / 1000.0,
            "mem_mb": round(d["mem_bytes"] / 2**20, 3),
        }
        for name, d in agg.items()
    ]
    rows.sort(key=lambda r: r["dev_ms"], reverse=True)
    mem_rows = [
        {
            "name": name,
            "calls": d["calls"],
            "mem_mb": round(d["mem_bytes"] / 2**20, 2),
            "dev_ms": round(d["us"] / 1000.0, 3),
        }
        for name, d in mem_agg.items()
    ]
    mem_rows.sort(key=lambda r: r["mem_mb"], reverse=True)
    total_dev = total_dev_us

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.trace:
        prof.export_chrome_trace(str(out_dir / f"{args.tag}_trace.json"))
    return rows, mem_rows, wall_ms, total_dev / 1000.0


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    # Persistent caches: the whole point of the 2h Slurm chunks is zero cold start.
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(root / ".torch_cache" / "inductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(root / ".torch_cache" / "triton"))
    if sys.platform != "win32":
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    model = _build_model(args)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(True)
    if args.fp8 != "none":
        # Only reachable on Hopper with transformer_engine installed.
        model.enable_fp8_core(scaling_mode=args.fp8)

    include_prelude_coda = not args.no_compile_prelude_coda
    opt = _build_fused_adamw(model) if args.with_optim else None

    compile_s = 0.0
    if args.compile_core or args.compile_probe:
        n = args.compile_probe or len(model.core)
        t0 = time.perf_counter()
        model.compile_core(
            n_layers=n,
            backend=args.compile_backend,
            include_prelude_coda=include_prelude_coda,
        )
        # Force specialization now so timing does not include compilation.
        ids, labels = _make_batch(args)
        for _ in range(2):
            _step_once(model, ids, labels, opt)
        torch.cuda.synchronize()
        compile_s = time.perf_counter() - t0

    ids, labels = _make_batch(args)
    for _ in range(args.warmup):
        _step_once(model, ids, labels, opt)
    torch.cuda.synchronize()

    timing = _timing_loop(model, ids, labels, args, opt)
    flops = 0.0
    flops_error: Optional[str] = None
    if args.flops:
        try:
            flops = _count_flops(model, ids, labels, args)
        except Exception as exc:
            flops = 0.0
            flops_error = f"{type(exc).__name__}: {exc}"
            print(f"[WARN] FlopCounterMode failed ({flops_error}); continuing with flops=0.0", flush=True)
        finally:
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            else:
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
    rows, mem_rows, prof_wall_ms, dev_ms = _profile(model, ids, labels, args, Path(args.out_dir), opt)
    ce_resolved = resolve_ce_backend(args.ce_backend, "cuda") if not args.no_fused_ce else "disabled"

    tok = args.micro_batch * args.seq_len
    busy_pct = 100.0 * dev_ms / prof_wall_ms if prof_wall_ms else 0.0
    tflops = (flops / (timing["step_ms"] / 1000.0)) / 1e12 if flops else 0.0

    report = {
        "tag": args.tag,
        "gpu": torch.cuda.get_device_name(0),
        "cc": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "config": {
            "micro_batch": args.micro_batch,
            "seq_len": args.seq_len,
            "tokens_per_step": tok,
            "loops": args.loops,
            "engram": not args.no_engram,
            "csa2": args.csa2,
            "fused_ce": not args.no_fused_ce,
            "ce_backend": args.ce_backend,
            "ce_backend_resolved": ce_resolved,
            "coda_loss_mode": args.coda_loss_mode,
            "compile_core": bool(args.compile_core or args.compile_probe),
            "compile_prelude_coda": include_prelude_coda,
            "grad_checkpoint": args.grad_checkpoint,
            "with_optim": args.with_optim,
            "fp8": args.fp8,
            "fp8_scaling_mode": getattr(model, "fp8_scaling_mode", "none"),
        },
        "timing": timing,
        "flops": flops,
        "tflops": round(tflops, 2),
        "flops_measured": bool(flops),
        "flops_error": flops_error,
        "compile_seconds": round(compile_s, 1),
        "profile": {
            "wall_ms_incl_warmup_step": round(prof_wall_ms, 2),
            "kernel_ms": round(dev_ms, 2),
            "busy_pct": round(busy_pct, 1),
            "dispatch_gap_pct": round(100.0 - busy_pct, 1),
        },
        "vram_static": _param_breakdown(model),
        "top_kernels": rows[:15],
        "top_memory_ops": (mem_rows[:8] if mem_rows else sorted(rows, key=lambda r: r["mem_mb"], reverse=True)[:8]),
    }

    out_path = Path(args.out_dir) / f"{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print(f"\n=== {args.tag} | {report['gpu']} (sm{report['cc']}) ===")
    print(
        f"tokens/step {tok} | step {timing['step_ms']} ms | {timing['tok_per_s']} tok/s/GPU"
        f" | {tflops:.1f} TFLOPS"
    )
    print(
        f"peak alloc {timing['peak_alloc_mb']} MB | reserved {timing['peak_reserved_mb']} MB"
        f" | dispatch gap {100.0 - busy_pct:.1f}%"
    )
    if compile_s:
        print(f"compile+specialize {compile_s:.1f}s | cache {os.environ['TORCHINDUCTOR_CACHE_DIR']}")
    print(f"\n{'kernel':<62} {'calls':>7} {'ms':>9} {'%gpu':>6}")
    for r in rows[:15]:
        pct = 100.0 * r["dev_ms"] / dev_ms if dev_ms else 0.0
        print(f"{r['name'][:62]:<62} {r['calls']:>7} {r['dev_ms']:>9.3f} {pct:>6.1f}")
    print(f"\nartifacts: {out_path}")


if __name__ == "__main__":
    main()
