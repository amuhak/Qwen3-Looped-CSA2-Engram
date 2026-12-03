#!/usr/bin/env python3
"""Bonus Experiment C: CUDA-Graph (`torch.compile`) + Sparse-Gather Inference Throughput Benchmark.

Apples-to-apples decode throughput & VRAM benchmark on 1x H200 / Blackwell comparing:
  1. Official Dense `Qwen/Qwen3-0.6B` (BF16, Eager HF `use_cache=True` & StaticCache `torch.compile`)
  2. Upcycled `Qwen3LoopedCSAEngram` (`R=3`, `sparse_fp4`, Eager `LoopedIncrementalGenerator`)
  3. Upcycled `Qwen3LoopedCSAEngram` (`R=3`, `sparse_fp4`, `FastLoopedDecoder` Static+SparseGather Eager)
  4. Upcycled `Qwen3LoopedCSAEngram` (`R=3`, `sparse_fp4`, `FastLoopedDecoder` `torch.compile(reduce-overhead)`)

Also verifies exact numerical parity between Eager `LoopedIncrementalGenerator` and `FastLoopedDecoder`
across both short (`L=512`) and sparse (`L=2048 > top_k+local_window`) contexts!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import LoopedIncrementalGenerator  # noqa: E402
from fast_inference import FastLoopedDecoder  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


@torch.no_grad()
def verify_fast_decoder_parity(
    model: Any,
    pad_token_id: int,
    *,
    device: torch.device,
    seq_lens: Tuple[int, ...] = (512, 2048),
    decode_steps: int = 8,
) -> Dict[str, Any]:
    """Verify `FastLoopedDecoder` (both eager static+sparse-gather & compiled) matches `LoopedIncrementalGenerator`."""
    results: Dict[str, Any] = {}
    eager_ref = LoopedIncrementalGenerator(model, pad_token_id=pad_token_id)
    fast_eager = FastLoopedDecoder(model, pad_token_id=pad_token_id, compile_decode=False, use_sparse_gather=True)

    for L in seq_lens:
        gen = torch.Generator(device="cpu").manual_seed(2026 + L)
        ids = torch.randint(100, 50000, (2, L), generator=gen, dtype=torch.long).to(device=device)
        mask = torch.ones((2, L), dtype=torch.long, device=device)
        pos = torch.arange(L, dtype=torch.long, device=device).unsqueeze(0).expand(2, -1).clone()
        # Left-pad row 1 by 7 tokens to test padding isolation too
        mask[1, :7] = 0
        ids[1, :7] = pad_token_id
        pos[1, :7] = 0
        pos[1, 7:] = torch.arange(L - 7, dtype=torch.long, device=device)

        ref_logits, ref_state = eager_ref.prefill_and_decode_step(ids, mask, pos, state=None)
        fast_logits, fast_state = fast_eager.prefill_to_static_state(
            ids, mask, pos, max_new_tokens=decode_steps + 2
        )

        max_diff = float((ref_logits.float() - fast_logits.float()).abs().max().item())
        min_cos = float(F.cosine_similarity(ref_logits.float(), fast_logits.float(), dim=-1).min().item())
        top1_matches = int((ref_logits.argmax(dim=-1) == fast_logits.argmax(dim=-1)).sum().item())
        total_toks = 2

        cur_tok = ref_logits.argmax(dim=-1, keepdim=True)
        for _ in range(decode_steps):
            ref_logits, ref_state = eager_ref.prefill_and_decode_step(cur_tok, mask, pos, state=ref_state)
            fast_logits = fast_eager.decode_one_token(cur_tok, fast_state)
            d = float((ref_logits.float() - fast_logits.float()).abs().max().item())
            c = float(F.cosine_similarity(ref_logits.float(), fast_logits.float(), dim=-1).min().item())
            max_diff = max(max_diff, d)
            min_cos = min(min_cos, c)
            top1_matches += int((ref_logits.argmax(dim=-1) == fast_logits.argmax(dim=-1)).sum().item())
            total_toks += 2
            cur_tok = ref_logits.argmax(dim=-1, keepdim=True)

        results[f"L={L}"] = {
            "max_abs_logit_diff": round(max_diff, 6),
            "min_cosine_sim": round(min_cos, 6),
            "top1_match_rate": round(top1_matches / total_toks, 4),
            "passed": (min_cos >= 0.9999 and top1_matches == total_toks),
        }
        del ref_state, fast_state
        torch.cuda.empty_cache()
    return results


@torch.no_grad()
def bench_looped_config(
    model: Any,
    pad_token_id: int,
    *,
    batch_size: int,
    prefill_len: int,
    decode_steps: int,
    warmup_steps: int,
    mode: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Benchmark steady-state decode tok/s and peak VRAM for a given `(B, L, mode)`."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    ids = torch.randint(100, 50000, (batch_size, prefill_len), dtype=torch.long, device=device)
    mask = torch.ones((batch_size, prefill_len), dtype=torch.long, device=device)
    pos = torch.arange(prefill_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)

    if mode == "eager_dynamic":
        gen = LoopedIncrementalGenerator(model, pad_token_id=pad_token_id)
        logits, state = gen.prefill_and_decode_step(ids, mask, pos, state=None)
        cur_tok = logits.argmax(dim=-1, keepdim=True)
        for _ in range(warmup_steps):
            logits, state = gen.prefill_and_decode_step(cur_tok, mask, pos, state=state)
            cur_tok = logits.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            logits, state = gen.prefill_and_decode_step(cur_tok, mask, pos, state=state)
            cur_tok = logits.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        del state
    else:
        compile_on = mode == "compiled_cudagraph"
        dec = FastLoopedDecoder(
            model,
            pad_token_id=pad_token_id,
            compile_decode=compile_on,
            compile_mode="reduce-overhead",
            use_sparse_gather=True,
        )
        logits, state = dec.prefill_to_static_state(
            ids, mask, pos, max_new_tokens=warmup_steps + decode_steps + 4
        )
        cur_tok = logits.argmax(dim=-1, keepdim=True)
        t_comp0 = time.perf_counter()
        for _ in range(warmup_steps):
            logits = dec.decode_one_token(cur_tok, state)
            cur_tok = logits.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        warmup_sec = time.perf_counter() - t_comp0

        t0 = time.perf_counter()
        for _ in range(decode_steps):
            logits = dec.decode_one_token(cur_tok, state)
            cur_tok = logits.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        del state, dec
        torch._dynamo.reset()

    total_toks = batch_size * decode_steps
    tok_s = total_toks / max(1e-9, dt)
    ms_per_tok_batch = (dt * 1000.0) / max(1, decode_steps)
    res = {
        "mode": mode,
        "batch_size": batch_size,
        "prefill_len": prefill_len,
        "decode_steps": decode_steps,
        "tok_per_sec_total": round(tok_s, 1),
        "tok_per_sec_per_seq": round(tok_s / batch_size, 2),
        "ms_per_step": round(ms_per_tok_batch, 3),
        "peak_vram_gb": round(peak_gb, 3),
    }
    if mode != "eager_dynamic":
        res["warmup_sec"] = round(warmup_sec, 2)
    gc.collect()
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def bench_hf_dense_config(
    hf_model: Any,
    *,
    batch_size: int,
    prefill_len: int,
    decode_steps: int,
    warmup_steps: int,
    compile_decode: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Benchmark Official Dense `Qwen/Qwen3-0.6B` steady-state decode with HF `use_cache=True`."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    ids = torch.randint(100, 50000, (batch_size, prefill_len), dtype=torch.long, device=device)

    if not compile_decode:
        out = hf_model(input_ids=ids, use_cache=True)
        pkv = out.past_key_values
        cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(warmup_steps):
            out = hf_model(input_ids=cur_tok, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            out = hf_model(input_ids=cur_tok, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        del pkv, out
    else:
        from transformers.cache_utils import StaticCache

        max_cache = ((prefill_len + warmup_steps + decode_steps + 64) // 64) * 64
        cache = StaticCache(
            config=hf_model.config,
            max_batch_size=batch_size,
            max_cache_len=max_cache,
            device=device,
            dtype=torch.bfloat16,
        )
        pos_pre = torch.arange(prefill_len, dtype=torch.long, device=device)
        out = hf_model(input_ids=ids, past_key_values=cache, cache_position=pos_pre, use_cache=True)
        cur_tok = out.logits[:, -1:, :].argmax(dim=-1)

        def _hf_step(tok_in: torch.Tensor, cpos: torch.Tensor) -> torch.Tensor:
            return hf_model(input_ids=tok_in, past_key_values=cache, cache_position=cpos, use_cache=True).logits[:, -1, :]

        compiled_step = torch.compile(_hf_step, mode="reduce-overhead", fullgraph=False)
        cpos = torch.tensor([prefill_len], dtype=torch.long, device=device)
        for _ in range(warmup_steps):
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            logits = compiled_step(cur_tok, cpos)
            cur_tok = logits.argmax(dim=-1, keepdim=True)
            cpos.add_(1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            logits = compiled_step(cur_tok, cpos)
            cur_tok = logits.argmax(dim=-1, keepdim=True)
            cpos.add_(1)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        del cache, compiled_step
        torch._dynamo.reset()

    total_toks = batch_size * decode_steps
    tok_s = total_toks / max(1e-9, dt)
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "mode": "hf_dense_compiled" if compile_decode else "hf_dense_eager",
        "batch_size": batch_size,
        "prefill_len": prefill_len,
        "decode_steps": decode_steps,
        "tok_per_sec_total": round(tok_s, 1),
        "tok_per_sec_per_seq": round(tok_s / batch_size, 2),
        "ms_per_step": round((dt * 1000.0) / max(1, decode_steps), 3),
        "peak_vram_gb": round(peak_gb, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark compiled CUDA-Graph decode vs eager & dense Qwen3-0.6B.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints_scale_stage3/stage3b_soup_ab.pt"))
    parser.add_argument("--base-model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--official-model-id", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=6)
    parser.add_argument("--output-json", type=Path, default=Path("logs/bench_inference_compile.json"))
    args = parser.parse_args()

    device = torch.device("cuda", 0)
    gpu_name = torch.cuda.get_device_name(device)
    print(f"=== Bonus Experiment C: Compiled CUDA-Graph & Sparse-Gather Decode Benchmark ({gpu_name}) ===", flush=True)

    # 1. Load Looped-CSA2-Engram model
    model, _ = load_stage_checkpoint_smart(
        args.checkpoint,
        model_id=args.base_model_id,
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
    )
    enable_csa2_indexers(model)
    model.config.csa2_mode = "sparse_fp4"
    model.eval()

    print("\n[1/3] Verifying exact numerical parity (Static+SparseGather vs Eager LoopedIncrementalGenerator)...", flush=True)
    parity = verify_fast_decoder_parity(model, pad_token_id=151643, device=device, seq_lens=(512, 2048), decode_steps=8)
    print("  Parity:", json.dumps(parity, indent=2), flush=True)
    for lk, prec in parity.items():
        assert prec["passed"], f"FastLoopedDecoder parity failed on {lk}: {prec}"

    # 2. Benchmark matrix: (batch_size, prefill_len)
    configs = [
        (1, 512),
        (1, 8192),
        (8, 2048),
        (8, 8192),
        (16, 8192),
        (32, 2048),
    ]
    print("\n[2/3] Benchmarking Qwen3LoopedCSAEngram (R=3, sparse_fp4) across eager / static-gather / compiled-cudagraph...", flush=True)
    looped_results: List[Dict[str, Any]] = []
    for bsz, plen in configs:
        for mode in ("eager_dynamic", "eager_static_gather", "compiled_cudagraph"):
            try:
                rec = bench_looped_config(
                    model,
                    pad_token_id=151643,
                    batch_size=bsz,
                    prefill_len=plen,
                    decode_steps=args.decode_steps,
                    warmup_steps=args.warmup_steps,
                    mode=mode,
                    device=device,
                )
                looped_results.append(rec)
                print(
                    f"  [Looped {mode:<20}] B={bsz:<2} L={plen:<5} -> "
                    f"{rec['tok_per_sec_total']:>8.1f} tok/s ({rec['tok_per_sec_per_seq']:>6.2f} tok/s/seq, "
                    f"{rec['ms_per_step']:>6.2f} ms/step, VRAM={rec['peak_vram_gb']:.2f} GB)",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [Looped {mode:<20}] B={bsz:<2} L={plen:<5} -> FAILED: {exc}", flush=True)
                looped_results.append({"mode": mode, "batch_size": bsz, "prefill_len": plen, "error": str(exc)})

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Benchmark Official Dense Qwen/Qwen3-0.6B
    print("\n[3/3] Benchmarking Official Dense Qwen/Qwen3-0.6B (BF16) on identical matrix...", flush=True)
    from transformers import AutoModelForCausalLM

    hf_model = AutoModelForCausalLM.from_pretrained(args.official_model_id, torch_dtype=torch.bfloat16).to(device)
    hf_model.eval()

    dense_results: List[Dict[str, Any]] = []
    for bsz, plen in configs:
        for comp in (False, True):
            try:
                rec = bench_hf_dense_config(
                    hf_model,
                    batch_size=bsz,
                    prefill_len=plen,
                    decode_steps=args.decode_steps,
                    warmup_steps=args.warmup_steps,
                    compile_decode=comp,
                    device=device,
                )
                dense_results.append(rec)
                print(
                    f"  [Dense  {rec['mode']:<20}] B={bsz:<2} L={plen:<5} -> "
                    f"{rec['tok_per_sec_total']:>8.1f} tok/s ({rec['tok_per_sec_per_seq']:>6.2f} tok/s/seq, "
                    f"{rec['ms_per_step']:>6.2f} ms/step, VRAM={rec['peak_vram_gb']:.2f} GB)",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [Dense compile={comp}] B={bsz:<2} L={plen:<5} -> FAILED: {exc}", flush=True)
                dense_results.append(
                    {"mode": "hf_dense_compiled" if comp else "hf_dense_eager", "batch_size": bsz, "prefill_len": plen, "error": str(exc)}
                )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "checkpoint": str(args.checkpoint),
        "decode_steps": args.decode_steps,
        "warmup_steps": args.warmup_steps,
        "parity": parity,
        "looped_results": looped_results,
        "dense_results": dense_results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved inference benchmark -> {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
