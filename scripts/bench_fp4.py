"""Bandwidth benchmark for the bit-packed FP4 (E2M1) KV unpack kernels.

Measures effective unpacked bytes/s (BF16 output) for `pack_fp4_e2m1` +
`unpack_fp4_e2m1_triton`, which is the number that matters for KV-cache reads:
the cache is stored at `D/2 + D/16` bytes per token and expanded in SRAM.

    python scripts/bench_fp4.py --rows 65536 --dim 1024
    TRITON_PRINT_AUTOTUNING=1 python scripts/bench_fp4.py --rows 65536 --dim 1024
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_qwen3.fp4_kernel import (  # noqa: E402
    pack_fp4_e2m1,
    unpack_fp4_e2m1_torch,
    unpack_fp4_e2m1_triton,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=65536)
    p.add_argument("--dim", type=int, default=1024, help="head_dim * num_kv_heads")
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    args = p.parse_args()

    torch.manual_seed(0)
    x = torch.randn(args.rows, args.dim, device="cuda", dtype=torch.bfloat16)
    packed, scales = pack_fp4_e2m1(x, group_size=args.group_size)
    print(
        f"rows={args.rows} dim={args.dim} packed={packed.numel()/2**20:.1f}MiB "
        f"scales={scales.numel()/2**20:.1f}MiB (+dtype {scales.dtype})"
    )

    ref = unpack_fp4_e2m1_torch(packed, scales, out_dtype=torch.bfloat16, group_size=args.group_size)
    got = unpack_fp4_e2m1_triton(packed, scales, out_dtype=torch.bfloat16, group_size=args.group_size)
    err = (ref.float() - got.float()).abs().max().item()
    print(f"triton vs torch reference max_abs_diff={err}")
    assert err == 0.0, "unpack kernels disagree"

    out_bytes = ref.numel() * ref.element_size()
    read_bytes = packed.numel() + scales.numel()

    for name, fn in (("triton", unpack_fp4_e2m1_triton), ("torch", unpack_fp4_e2m1_torch)):
        for _ in range(args.warmup):
            fn(packed, scales, out_dtype=torch.bfloat16, group_size=args.group_size)
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(args.iters):
            fn(packed, scales, out_dtype=torch.bfloat16, group_size=args.group_size)
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / args.iters
        print(
            f"{name:<7} {ms:8.3f} ms  "
            f"write {out_bytes/ms/1e6:7.1f} GB/s  "
            f"read+write {(out_bytes+read_bytes)/ms/1e6:7.1f} GB/s"
        )


if __name__ == "__main__":
    main()
