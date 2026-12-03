#!/usr/bin/env python3
"""Step 2B Full Evaluation Suite for Depth-V2.1 (`csa2_refresh_local_kv=True`, `--aux-indexer-kl-weight 0.25`).

Explicitly evaluates at **fixed R=3** (since per-token early exit breaks O(1) local K/V ring-buffer
consistency across tokens) and produces a head-to-head comparison against Step 2A:
  1. H200 `FastLoopedDecoder` O(1) W=256 Local-KV Ring-Buffer decode parity (vs `model.py` & eager) +
     real wall-clock decode throughput (B=1 & B=8 at L=2048 & L=8192).
  2. 8K Pretrain & 8K SFT-A Val PPL + detached `indexer_kl_loss` + `local_kv_gate` learned statistics.
  3. 8K / 16K / 32K RULER (`var_tracking_4hop` + `mk_niah`, `sparse_fp4_reindex` vs `sparse_fp4_reuse`).
  4. Full paired `R=1 / R=2 / R=3` McNemar + Bootstrap CIs on:
     - GSM8K No-Think (cap 768) & Think-2048 (cap 2048)
     - MATH-500 No-Think (cap 1024) & Think-2048 (cap 2048)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import get_stop_token_ids  # noqa: E402
from eval_credibility_suite import _build_ruler_items, _eval_ruler_mode, exact_mcnemar_test  # noqa: E402
from eval_step1_grpo_and_pareto import (  # noqa: E402
    _default_cap,
    _eval_math_run,
    _load_math_dataset,
    paired_mcnemar_and_ci,
)
from fast_inference import FastLoopedDecoder  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from run_step2a_indexer_realign import measure_indexer_kl  # noqa: E402
from train_stage3_fp4_and_sft import (  # noqa: E402
    evaluate_pretrain_val_ppl,
    evaluate_sft_validation,
    load_stage_checkpoint_smart,
)


def _save_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@torch.no_grad()
def inspect_local_kv_gates(model: Any) -> Dict[str, Any]:
    vals_r1: List[float] = []
    vals_r2: List[float] = []
    abs_all: List[float] = []
    for layer in model.core:
        g = getattr(layer.self_attn, "local_kv_gate", None)
        if g is not None:
            gf = g.detach().float().squeeze()
            if gf.ndim >= 2 and gf.shape[0] >= 1:
                vals_r1.append(float(gf[0].abs().mean().item()))
            if gf.ndim >= 2 and gf.shape[0] >= 2:
                vals_r2.append(float(gf[1].abs().mean().item()))
            abs_all.append(float(gf.abs().max().item()))
    return {
        "has_local_kv_gate": len(abs_all) > 0,
        "num_core_layers_with_gate": len(abs_all),
        "r1_mean_abs_gate": round(sum(vals_r1) / max(1, len(vals_r1)), 5) if vals_r1 else 0.0,
        "r2_mean_abs_gate": round(sum(vals_r2) / max(1, len(vals_r2)), 5) if vals_r2 else 0.0,
        "max_abs_gate": round(max(abs_all), 5) if abs_all else 0.0,
    }


@torch.no_grad()
def bench_local_kv_ring_parity_and_speed(model: Any, tokenizer: Any, device: torch.device) -> Dict[str, Any]:
    """Verify H200 O(1) W=256 ring-buffer parity (compiled vs eager vs model.py) + fixed-R=3 throughput."""
    pad_id, _ = get_stop_token_ids(tokenizer)
    model.config.num_loops = 3
    model.config.csa2_mode = "sparse_fp4"
    model.eval()

    # 1. Parity across 300-token prefill (> W=256 so wrap-around is active!) + 8 decode steps
    gen = torch.Generator(device="cpu").manual_seed(2026)
    prompt_ids = torch.randint(100, 30000, (1, 300), generator=gen, dtype=torch.long).to(device=device)
    attn_mask = torch.ones_like(prompt_ids)
    pos_ids = torch.arange(300, dtype=torch.long, device=device).unsqueeze(0)

    ref_logits = model(input_ids=prompt_ids, attention_mask=attn_mask, position_ids=pos_ids).logits[:, -1, :].float()

    eager_dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=False, use_sparse_gather=True)
    comp_dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)
    l_e0, st_e = eager_dec.prefill_to_static_state(prompt_ids, attn_mask, pos_ids, max_new_tokens=16, q_threshold=1.0)
    l_c0, st_c = comp_dec.prefill_to_static_state(prompt_ids, attn_mask, pos_ids, max_new_tokens=16, q_threshold=1.0)

    prefill_cos = float(F.cosine_similarity(l_c0.float(), ref_logits, dim=-1).min().item())
    prefill_diff = float((l_c0.float() - ref_logits).abs().max().item())

    cos_steps: List[float] = []
    top1_matches = 0
    tok = l_e0.argmax(dim=-1, keepdim=True)
    for _ in range(8):
        le = eager_dec.decode_one_token(tok, st_e, q_threshold=1.0)
        lc = comp_dec.decode_one_token(tok, st_c, q_threshold=1.0)
        cos_steps.append(float(F.cosine_similarity(le.float(), lc.float(), dim=-1).min().item()))
        top1_matches += int(int(le.argmax(dim=-1).item()) == int(lc.argmax(dim=-1).item()))
        tok = le.argmax(dim=-1, keepdim=True)

    parity = {
        "prefill_len": 300,
        "local_window": int(model.config.csa2_local_window),
        "prefill_max_abs_diff_vs_model": round(prefill_diff, 6),
        "prefill_cos_vs_model": round(prefill_cos, 6),
        "decode_8step_min_cos_compiled_vs_eager": round(min(cos_steps), 6),
        "decode_8step_top1_match_rate": round(top1_matches / 8.0, 4),
    }
    print(f"  [Step 2B Ring Parity (L=300 > W=256, fixed R=3)] {json.dumps(parity)}", flush=True)
    assert parity["prefill_cos_vs_model"] > 0.999 and parity["decode_8step_min_cos_compiled_vs_eager"] > 0.999, parity
    del eager_dec, comp_dec, st_e, st_c
    torch.cuda.empty_cache()

    # 2. Real H200 fixed-R=3 throughput at B=1 & B=8, L=2048 & L=8192
    speed: Dict[str, Any] = {}
    for bsz, prefill_len in [(1, 2048), (1, 8192), (8, 2048), (8, 8192)]:
        key = f"B{bsz}_L{prefill_len}"
        ids = torch.randint(100, 30000, (bsz, prefill_len), dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        pos = torch.arange(prefill_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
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
        speed[key] = {
            "tok_per_sec": round((bsz * 32) / dt, 2),
            "ms_per_step": round((dt / 32.0) * 1000.0, 2),
            "fixed_r": 3,
        }
        print(f"  [Step 2B Speed {key} fixed R=3] {speed[key]}", flush=True)
        del dec, st
        torch.cuda.empty_cache()

    return {"ring_buffer_parity": parity, "fixed_r3_throughput": speed}


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 2B Evaluation Suite for Depth-V2.1 (csa2_refresh_local_kv=True).")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage3/stage3b_depth_v21_lockv_chat_reasoning.pt"),
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["val_and_speed", "ruler", "math_nothink", "math_think2048"],
        choices=["val_and_speed", "ruler", "math_nothink", "math_think2048"],
    )
    parser.add_argument("--pretrain-shards-dir", type=Path, default=Path("data/shards_scale"))
    parser.add_argument("--sft-shards-dir", type=Path, default=Path("data/sft_branch_a_chat_reasoning"))
    parser.add_argument("--ruler-lengths", nargs="+", type=int, default=[8192, 16384, 32768])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=Path("logs/step2b_depthv21_lockv_eval.json"))
    args = parser.parse_args()

    device = torch.device("cuda", 0)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    tokenizer.padding_side = "left"

    model, _ = load_stage_checkpoint_smart(
        args.ckpt,
        model_id="Qwen/Qwen3-0.6B-Base",
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
    )
    enable_csa2_indexers(model)
    model.config.csa2_mode = "sparse_fp4"
    model.config.num_loops = 3
    model.eval()

    report: Dict[str, Any] = {}
    if args.output_json.exists():
        try:
            report = json.loads(args.output_json.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    report["checkpoint"] = str(args.ckpt)
    report["csa2_refresh_local_kv"] = bool(getattr(model.config, "csa2_refresh_local_kv", False))
    report["evaluation_policy"] = (
        "Fixed R=3 (and paired forced R=1/2/3): csa2_refresh_local_kv=True refreshes O(1) W=256 local K/V "
        "on Loops r>=1, trading off per-token early-exit KV consistency."
    )
    report["local_kv_gate_stats"] = inspect_local_kv_gates(model)
    print(f"[Step 2B Gate Stats] {json.dumps(report['local_kv_gate_stats'])}", flush=True)
    _save_json_atomic(args.output_json, report)

    pt_manifest = json.loads((args.pretrain_shards_dir / "manifest.json").read_text(encoding="utf-8"))
    pt_val_bin = args.pretrain_shards_dir / pt_manifest["val_shards"][0]["filename"]
    sft_manifest = json.loads((args.sft_shards_dir / "manifest.json").read_text(encoding="utf-8"))
    val_entries = sft_manifest.get("sft_val_shards") or sft_manifest.get("val_shards")
    if val_entries and isinstance(val_entries[0], dict) and "filename" in val_entries[0]:
        sft_val_bin = args.sft_shards_dir / val_entries[0]["filename"]
        sft_val_meta = args.sft_shards_dir / val_entries[0].get("meta_filename", "sft_val_shard_0000.meta.json")
    else:
        sft_val_bin = args.sft_shards_dir / "sft_val_shard_0000.bin"
        sft_val_meta = args.sft_shards_dir / "sft_val_shard_0000.meta.json"

    if "val_and_speed" in args.tasks:
        print("\n=== [Step 2B] 8K Val PPL + Indexer KL + O(1) Ring-Buffer Parity & Speed ===", flush=True)
        kl_res = measure_indexer_kl(model, pt_val_bin, sft_val_bin, sft_val_meta, seq_len=8192, num_batches=8, device=device)
        pt_fp4 = evaluate_pretrain_val_ppl(
            model, pt_val_bin, csa2_mode="sparse_fp4", seq_len=8192, micro_batch=1,
            num_batches=8, rank=0, world_size=1, device=device, is_distributed=False,
        )
        sft_fp4 = evaluate_sft_validation(
            model, sft_val_bin, sft_val_meta, csa2_mode="sparse_fp4", seq_len=8192, micro_batch=1,
            num_batches=16, rank=0, world_size=1, device=device, is_distributed=False,
        )
        print(
            f"  [8K Val] kl={kl_res} | pt_fp4_ppl={pt_fp4['final_loop_ppl']} dL={pt_fp4['delta_l_last_minus_l0']:+.5f} | "
            f"sft_fp4_ppl={sft_fp4['sft_final_loop_ppl']} dL={sft_fp4['delta_l_last_minus_l0']:+.5f}",
            flush=True,
        )
        sp_res = bench_local_kv_ring_parity_and_speed(model, tokenizer, device)
        report["val_8k"] = {"indexer_kl": kl_res, "pretrain_8k_fp4": pt_fp4, "sft_a_8k_fp4": sft_fp4}
        report["ring_parity_and_speed"] = sp_res
        _save_json_atomic(args.output_json, report)

    if "ruler" in args.tasks:
        print("\n=== [Step 2B] 8K / 16K / 32K RULER (Fixed R=3, Reindex vs Reuse) ===", flush=True)
        model.config.num_loops = 3
        ruler_out: Dict[str, Any] = {}
        for target_len in args.ruler_lengths:
            items = _build_ruler_items(tokenizer, target_len=target_len, seed=2026)
            len_res: Dict[str, Any] = {}
            raw_ok: Dict[str, List[bool]] = {}
            for mname, freuse in [("sparse_fp4_reindex", False), ("sparse_fp4_reuse", True)]:
                r = _eval_ruler_mode(
                    model, tokenizer, items, csa2_mode="sparse_fp4", force_reuse_all_later_loops=freuse, device=device
                )
                raw_ok[mname] = r.pop("_per_item_ok")
                len_res[mname] = r
                print(
                    f"  [Step 2B RULER L={target_len} | {mname:<18}] "
                    f"overall={r['overall_acc']*100:.1f}% tasks={r['by_task']} ({r['elapsed_sec']}s)",
                    flush=True,
                )
                torch.cuda.empty_cache()
            len_res["mcnemar_reindex_vs_reuse"] = exact_mcnemar_test(
                raw_ok["sparse_fp4_reuse"], raw_ok["sparse_fp4_reindex"]
            )
            ruler_out[f"L={target_len}"] = len_res
            report["ruler"] = ruler_out
            _save_json_atomic(args.output_json, report)

    pad_id, _ = get_stop_token_ids(tokenizer)
    math_modes: List[str] = []
    if "math_nothink" in args.tasks:
        math_modes.append("nothink")
    if "math_think2048" in args.tasks:
        math_modes.append("think2048")

    if math_modes:
        torch._dynamo.reset()
        decoder = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)
        math_out = report.setdefault("paired_r_math", {})
        for mode in math_modes:
            for ds_name in ("gsm8k", "math500"):
                items = _load_math_dataset(ds_name, args.max_samples)
                cap = _default_cap(ds_name, mode)
                key = f"{ds_name}_{mode}_cap{cap}"
                sec = math_out.setdefault(key, {"by_r": {}, "paired": {}})
                flags_by_r: Dict[int, List[bool]] = {}
                for r_val in (1, 2, 3):
                    model.config.num_loops = r_val
                    lbl = f"{key} R={r_val}"
                    res, flags = _eval_math_run(
                        decoder, tokenizer, items, dataset=ds_name, mode=mode,
                        max_new_tokens=cap, q_threshold=1.0, batch_size=args.batch_size,
                        device=device, label=lbl,
                    )
                    sec["by_r"][f"R={r_val}"] = res
                    flags_by_r[r_val] = flags
                    print(
                        f"  [{lbl}] acc={res['accuracy']*100:.2f}% trunc={res['truncation_rate']*100:.1f}% "
                        f"len={res['avg_generated_tokens']} ({res['elapsed_sec']}s)",
                        flush=True,
                    )
                    _save_json_atomic(args.output_json, report)
                sec["paired"]["R2_vs_R1"] = paired_mcnemar_and_ci(flags_by_r[1], flags_by_r[2])
                sec["paired"]["R3_vs_R1"] = paired_mcnemar_and_ci(flags_by_r[1], flags_by_r[3])
                sec["paired"]["R3_vs_R2"] = paired_mcnemar_and_ci(flags_by_r[2], flags_by_r[3])
                print(f"  [{key} Paired] {json.dumps(sec['paired'])}", flush=True)
                _save_json_atomic(args.output_json, report)
        model.config.num_loops = 3

    print(f"\nStep 2B eval tasks {args.tasks} complete -> {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
