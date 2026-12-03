#!/usr/bin/env python3
"""60-second H200 Audit:
1. Pinpoint exact root cause of Forced R=3 vs q=1.00 discrepancy on GSM8K No-Think (first 32 prompts).
2. Break down q=1.00 B=1 / B=8 decode throughput (38.7 / 302.0 tok/s vs Section 7.1's 58.0 / 465.8 tok/s):
   - Branch A v2 (no Depth-V2 LoRA/extra norms) monolithic vs per-loop compiled
   - Depth-V2 GRPO-best (with LoRA + extra norms) monolithic vs per-loop compiled
   - True CUDA-Graph capture check (cudagraphs active vs skipped).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import LoopedIncrementalGenerator, build_left_padded_batch, get_stop_token_ids  # noqa: E402
from eval_step1_grpo_and_pareto import _format_prompt, _load_math_dataset  # noqa: E402
from fast_inference import FastLoopedDecoder  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


class _MonolithicDecodeWrapper(nn.Module):
    """Calls Prelude + 3 Core loops + Coda inside ONE single torch.compile graph (like Section 7.1)."""

    def __init__(self, dec: FastLoopedDecoder) -> None:
        super().__init__()
        self.prelude = dec._prelude_mod
        self.cores = nn.ModuleList(dec._core_mods[:3])
        self.coda = dec._coda_mod

    def forward(
        self,
        cur_tok, cur_pos, write_idx, tok_hist, valid_keys,
        prelude_k, prelude_v, core_k, core_v, core_k_idx, coda_k, coda_v,
        engram_conv_by_loop, local_offsets,
    ):
        h_anchor, cos, sin, ek, ev = self.prelude(
            cur_tok, cur_pos, write_idx, tok_hist, valid_keys, prelude_k, prelude_v
        )
        h = h_anchor
        for r in range(3):
            h, _ = self.cores[r](
                h, h_anchor, cos, sin, write_idx, valid_keys,
                core_k, core_v, core_k_idx, ek, ev, engram_conv_by_loop[r], local_offsets
            )
        return self.coda(h, cos, sin, write_idx, valid_keys, coda_k, coda_v)


@torch.no_grad()
def audit_r3_vs_q1(model, tokenizer, device) -> Dict[str, Any]:
    pad_id, stop_ids = get_stop_token_ids(tokenizer)
    items = _load_math_dataset("gsm8k", max_samples=64)
    prompts = [_format_prompt(q, dataset="gsm8k", mode="nothink") for q, _ in items]
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    order = sorted(range(len(items)), key=lambda i: len(encoded[i]))
    batch_seqs = [encoded[i] for i in order[:32]]

    def _run_eager_r3():
        model.config.num_loops = 3
        model.config.exit_q_threshold = 1.0
        dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=False, use_sparse_gather=True)
        return dec.generate_batch(batch_seqs, max_new_tokens=128, stop_token_ids=stop_ids, device=device, q_threshold=1.0)

    def _run_compiled_after_r1_r2():
        torch._dynamo.reset()
        dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)
        for r_v in (1, 2, 3):
            model.config.num_loops = r_v
            model.config.exit_q_threshold = 1.0
            outs = dec.generate_batch(
                batch_seqs, max_new_tokens=128, stop_token_ids=stop_ids, device=device, cache_len_align=512, q_threshold=1.0
            )
        return outs

    def _run_compiled_after_q_sweep(reset_dynamo: bool):
        if reset_dynamo:
            torch._dynamo.reset()
        model.config.num_loops = 3
        dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)
        for q_v in (0.5, 1.0):
            outs = dec.generate_batch(
                batch_seqs, max_new_tokens=128, stop_token_ids=stop_ids, device=device, cache_len_align=512, q_threshold=q_v
            )
        return outs

    def _run_compiled_fresh_r3():
        torch._dynamo.reset()
        model.config.num_loops = 3
        model.config.exit_q_threshold = 1.0
        dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)
        return dec.generate_batch(
            batch_seqs, max_new_tokens=128, stop_token_ids=stop_ids, device=device, cache_len_align=512, q_threshold=1.0
        )

    out_eager = _run_eager_r3()
    out_eager2 = _run_eager_r3()
    out_fresh = _run_compiled_fresh_r3()
    out_after_r12 = _run_compiled_after_r1_r2()
    out_after_q_noreset = _run_compiled_after_q_sweep(reset_dynamo=False)
    out_after_q_reset = _run_compiled_after_q_sweep(reset_dynamo=True)

    # Also test eager after R=1,2 vs eager after q=0.5!
    dec_e = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=False, use_sparse_gather=True)
    for r_v in (1, 2, 3):
        model.config.num_loops = r_v
        out_eager_after_r12 = dec_e.generate_batch(batch_seqs, max_new_tokens=128, stop_token_ids=stop_ids, device=device, q_threshold=1.0)
    dec_e2 = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=False, use_sparse_gather=True)
    model.config.num_loops = 3
    _ = dec_e2.generate_batch(batch_seqs, max_new_tokens=128, stop_token_ids=stop_ids, device=device, q_threshold=0.5)
    out_eager_after_q = dec_e2.generate_batch(batch_seqs, max_new_tokens=128, stop_token_ids=stop_ids, device=device, q_threshold=1.0)

    def _diff_summary(a, b):
        exact_rows = sum(1 for x, y in zip(a, b) if x == y)
        first_diff = None
        for r_i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                for t_i, (tx, ty) in enumerate(zip(x, y)):
                    if tx != ty:
                        first_diff = {"row": r_i, "step": t_i, "tok_a": tx, "tok_b": ty}
                        break
                break
        return {"exact_rows_32": exact_rows, "first_diff": first_diff}

    res = {
        "eager_fresh_1_vs_eager_fresh_2": _diff_summary(out_eager, out_eager2),
        "eager_fresh_vs_eager_after_R12": _diff_summary(out_eager, out_eager_after_r12),
        "eager_fresh_vs_eager_after_q05": _diff_summary(out_eager, out_eager_after_q),
        "eager_fresh_vs_compiled_fresh": _diff_summary(out_eager, out_fresh),
        "compiled_fresh_vs_compiled_after_R12": _diff_summary(out_fresh, out_after_r12),
        "compiled_fresh_vs_compiled_after_q05_noreset": _diff_summary(out_fresh, out_after_q_noreset),
        "compiled_fresh_vs_compiled_after_q05_reset": _diff_summary(out_fresh, out_after_q_reset),
        "compiled_after_R12_vs_compiled_after_q05_noreset": _diff_summary(out_after_r12, out_after_q_noreset),
    }

    # Check step-0 logits & step-1 logits max_abs_diff between eager and compiled!
    torch._dynamo.reset()
    model.config.num_loops = 3
    input_ids, attn_mask, pos_ids = build_left_padded_batch(batch_seqs, pad_token_id=pad_id, device=device)
    de = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=False, use_sparse_gather=True)
    dc = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)
    le0, se = de.prefill_to_static_state(input_ids, attn_mask, pos_ids, max_new_tokens=16, cache_len_align=512, q_threshold=1.0)
    lc0, sc = dc.prefill_to_static_state(input_ids, attn_mask, pos_ids, max_new_tokens=16, cache_len_align=512, q_threshold=1.0)
    tok = le0.argmax(dim=-1, keepdim=True)
    le1 = de.decode_one_token(tok, se, q_threshold=1.0)
    lc1 = dc.decode_one_token(tok, sc, q_threshold=1.0)
    res["step1_logit_max_diff_eager_vs_compiled"] = round(float((le1.float() - lc1.float()).abs().max().item()), 6)
    res["step1_top1_matches_32"] = int((le1.argmax(dim=-1) == lc1.argmax(dim=-1)).sum().item())
    return res


@torch.no_grad()
def bench_speed_breakdown(ckpt_path: Path, label: str, device: torch.device) -> Dict[str, Any]:
    model, _ = load_stage_checkpoint_smart(
        ckpt_path, model_id="Qwen/Qwen3-0.6B-Base", device=device, is_distributed=False, rank=0, use_fp8=False
    )
    enable_csa2_indexers(model)
    model.config.csa2_mode = "sparse_fp4"
    model.config.num_loops = 3
    model.eval()
    pad_id = int(model.config.eos_token_id)

    out: Dict[str, Any] = {}
    for bsz, prefill_len in [(1, 8192), (8, 8192)]:
        key = f"B{bsz}_L{prefill_len}"
        out[key] = {}
        ids = torch.randint(100, 30000, (bsz, prefill_len), dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        pos = torch.arange(prefill_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)

        # 1. Per-loop 5-module compiled (current FastLoopedDecoder)
        torch._dynamo.reset()
        dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)
        l0, st = dec.prefill_to_static_state(ids, mask, pos, max_new_tokens=64, q_threshold=1.0)
        tok = l0.argmax(dim=-1, keepdim=True)
        for _ in range(8):
            tok = dec.decode_one_token(tok, st, q_threshold=1.0).argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(32):
            tok = dec.decode_one_token(tok, st, q_threshold=1.0).argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        out[key]["per_loop_5mod_tok_s"] = round((bsz * 32) / dt, 2)

        # 2. Monolithic 1-module compiled (like Section 7.1)
        torch._dynamo.reset()
        dec_m = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=False, use_sparse_gather=True)
        mono = torch.compile(_MonolithicDecodeWrapper(dec_m), mode="reduce-overhead", fullgraph=False)
        l0, st = dec_m.prefill_to_static_state(ids, mask, pos, max_new_tokens=64, q_threshold=1.0)
        tok = l0.argmax(dim=-1, keepdim=True)
        for _ in range(8):
            st["cur_pos"].add_(1)
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            tok = mono(
                tok, st["cur_pos"], st["write_idx"], st["tok_hist"], st["valid_keys"],
                st["prelude_k"], st["prelude_v"], st["core_k"], st["core_v"], st["core_k_idx"],
                st["coda_k"], st["coda_v"], st["engram_conv_by_loop"], st["local_offsets"]
            ).argmax(dim=-1, keepdim=True)
            st["write_idx"].add_(1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(32):
            st["cur_pos"].add_(1)
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            tok = mono(
                tok, st["cur_pos"], st["write_idx"], st["tok_hist"], st["valid_keys"],
                st["prelude_k"], st["prelude_v"], st["core_k"], st["core_v"], st["core_k_idx"],
                st["coda_k"], st["coda_v"], st["engram_conv_by_loop"], st["local_offsets"]
            ).argmax(dim=-1, keepdim=True)
            st["write_idx"].add_(1)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        out[key]["monolithic_1mod_tok_s"] = round((bsz * 32) / dt, 2)
        del dec, dec_m, mono, st
        torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    print(f"  [Speed Breakdown {label}] {json.dumps(out)}", flush=True)
    return out


def main() -> int:
    device = torch.device("cuda", 0)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    tokenizer.padding_side = "left"

    grpo_ckpt = Path("checkpoints_scale_stage4/stage4_depth_v2_grpo_best_ouro_calibrated.pt")
    ba_ckpt = Path("checkpoints_scale_stage3/stage3b_chat_reasoning.pt")

    model, _ = load_stage_checkpoint_smart(
        grpo_ckpt, model_id="Qwen/Qwen3-0.6B-Base", device=device, is_distributed=False, rank=0, use_fp8=False
    )
    enable_csa2_indexers(model)
    model.config.csa2_mode = "sparse_fp4"
    model.config.num_loops = 3
    model.eval()

    print("=== Audit 1A: Forced R=3 vs q=1.00 Discrepancy ===", flush=True)
    r3_audit = audit_r3_vs_q1(model, tokenizer, device)
    print(json.dumps(r3_audit, indent=2), flush=True)
    del model
    torch.cuda.empty_cache()

    if "--only-1a" in sys.argv:
        Path("logs/audit_step1_r3_post_fix.json").write_text(json.dumps(r3_audit, indent=2) + "\n", encoding="utf-8")
        print("\nSaved -> logs/audit_step1_r3_post_fix.json", flush=True)
        return 0

    print("\n=== Audit 1B: Throughput Breakdown (Branch A v2 vs Depth-V2, Monolithic vs 5-Module Per-Loop) ===", flush=True)
    sp_ba = bench_speed_breakdown(ba_ckpt, "branch_a_v2_no_lora", device)
    sp_dv2 = bench_speed_breakdown(grpo_ckpt, "depth_v2_with_lora", device)

    report = {
        "r3_vs_q1_audit": r3_audit,
        "speed_breakdown": {
            "branch_a_v2_no_lora": sp_ba,
            "depth_v2_with_lora": sp_dv2,
        },
    }
    Path("logs/audit_step1_r3_and_speed.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nSaved -> logs/audit_step1_r3_and_speed.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
