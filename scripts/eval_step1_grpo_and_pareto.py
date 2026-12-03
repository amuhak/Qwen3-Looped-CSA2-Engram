#!/usr/bin/env python3
"""Step 1 Evaluation Suite: Forced R=1/2/3 Paired McNemar + Adaptive Early-Exit Pareto (Acc & H200 Speed).

Tasks:
  1. `paired_depth`: Forced R=1, 2, 3 paired McNemar on full GSM8K (No-Think 768 / Think 2048) and
     MATH-500 (No-Think 1024 / Think 2048), using FastLoopedDecoder for high throughput & incremental JSON saves.
  2. `pareto_acc`: Adaptive early-exit accuracy & avg loops/token sweep across q in {0.5, 0.7, 0.85, 1.0}.
  3. `pareto_speed`: Real H200 CUDA-Graph wall-clock decode throughput (tok/s, ms/tok, avg_loops/tok,
     batch_loops/step, peak VRAM) at B=1 and B=8 for L=2048 and L=8192 across q in {0.5, 0.7, 0.85, 1.0},
     preceded by a strict compiled-vs-eager parity gate at q=0.7.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import (  # noqa: E402
    build_left_padded_batch,
    extract_gsm8k_answer,
    extract_last_boxed,
    format_chatml_prompt,
    get_stop_token_ids,
    math_answers_equal,
    strip_think_block,
)
from eval_credibility_suite import exact_mcnemar_test, paired_bootstrap_ci  # noqa: E402
from fast_inference import FastLoopedDecoder  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


def paired_mcnemar_and_ci(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> Dict[str, Any]:
    return {**exact_mcnemar_test(a_correct, b_correct), **paired_bootstrap_ci(a_correct, b_correct)}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_json_atomic(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_math_dataset(name: str, max_samples: Optional[int] = None) -> List[Tuple[str, str]]:
    from datasets import load_dataset

    items: List[Tuple[str, str]] = []
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for ex in ds:
            gold = extract_gsm8k_answer(ex["answer"]) or ex["answer"].strip()
            items.append((ex["question"].strip(), gold))
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for ex in ds:
            items.append((ex["problem"].strip(), str(ex["answer"]).strip()))
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    if max_samples is not None and max_samples > 0:
        items = items[: int(max_samples)]
    return items


def _format_prompt(question: str, *, dataset: str, mode: str) -> str:
    if dataset == "gsm8k":
        if mode == "nothink":
            return (
                format_chatml_prompt(
                    [("user", "Solve the following math problem. Put your final numerical answer inside \\boxed{}.\n\n" + question)]
                )
                + "<think>\n\n</think>\n\n"
            )
        return format_chatml_prompt(
            [("user", "Solve the following math problem step by step. Put your final numerical answer inside \\boxed{}.\n\n" + question)]
        )
    else:  # math500
        if mode == "nothink":
            return (
                format_chatml_prompt(
                    [("user", "Solve the following math problem. Put your final answer inside \\boxed{}.\n\n" + question)]
                )
                + "<think>\n\n</think>\n\n"
            )
        return format_chatml_prompt(
            [("user", "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + question)]
        )


def _default_cap(dataset: str, mode: str) -> int:
    if mode == "nothink":
        return 768 if dataset == "gsm8k" else 1024
    if mode == "think512":
        return 512
    return 2048


@torch.no_grad()
def _eval_math_run(
    decoder: FastLoopedDecoder,
    tokenizer: Any,
    items: Sequence[Tuple[str, str]],
    *,
    dataset: str,
    mode: str,
    max_new_tokens: int,
    q_threshold: float,
    batch_size: int,
    device: torch.device,
    label: str,
) -> Tuple[Dict[str, Any], List[bool]]:
    pad_id, stop_ids = get_stop_token_ids(tokenizer)
    stop_set = set(int(t) for t in stop_ids)
    n = len(items)
    prompts = [_format_prompt(q, dataset=dataset, mode=mode) for q, _ in items]
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    order = sorted(range(n), key=lambda i: len(encoded[i]))

    gen_ids_all: List[Optional[List[int]]] = [None] * n
    R = int(decoder.model.config.num_loops)
    tot_loop_hist = [0] * R
    tot_tok_loops_sum = 0.0
    tot_tok_tracked = 0
    tot_batch_loops_weighted = 0.0
    tot_batch_weight = 0

    t0 = time.perf_counter()
    for b0 in range(0, n, batch_size):
        idxs = order[b0 : b0 + batch_size]
        seqs = [encoded[i] for i in idxs]
        outs = decoder.generate_batch(
            seqs,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
            device=device,
            temperature=0.0,
            cache_len_align=512 if decoder.compile_decode else 64,
            q_threshold=q_threshold,
        )
        for orig_i, g in zip(idxs, outs):
            gen_ids_all[orig_i] = g

        st = decoder.last_gen_stats
        if st:
            hist = st.get("loop_exit_hist") or []
            for r_i in range(min(R, len(hist))):
                tot_loop_hist[r_i] += int(hist[r_i])
            nt = int(st.get("total_tokens_tracked", 0))
            tot_tok_tracked += nt
            tot_tok_loops_sum += float(st.get("avg_loops_per_token", R)) * nt
            tot_batch_loops_weighted += float(st.get("avg_batch_loops_per_step", R)) * nt
            tot_batch_weight += nt

        done = min(n, b0 + len(idxs))
        if done == n or done == len(idxs) or (done % max(batch_size * 4, 128) == 0):
            print(f"    [{label}] {done}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)

    correct_flags: List[bool] = []
    trunc_cnt = 0
    unclosed_cnt = 0
    len_sum = 0
    for (q, gold), g_ids in zip(items, gen_ids_all):
        assert g_ids is not None
        stopped = bool(g_ids and int(g_ids[-1]) in stop_set)
        clean_ids = [t for t in g_ids if int(t) not in stop_set]
        raw_text = tokenizer.decode(clean_ids, skip_special_tokens=False)
        visible, had_open, had_close = strip_think_block(raw_text)
        cand = visible if visible else raw_text
        boxed = extract_last_boxed(cand)
        pred = boxed if boxed is not None else extract_gsm8k_answer(cand)
        ok = bool(math_answers_equal(pred, gold))
        correct_flags.append(ok)
        trunc_cnt += int(not stopped)
        unclosed_cnt += int(had_open and not had_close)
        len_sum += len(g_ids)

    elapsed = time.perf_counter() - t0
    acc = sum(int(x) for x in correct_flags) / max(1, n)
    res = {
        "dataset": dataset,
        "mode": mode,
        "num_loops": R,
        "q_threshold": float(q_threshold),
        "max_new_tokens": int(max_new_tokens),
        "n": n,
        "correct": sum(int(x) for x in correct_flags),
        "accuracy": round(acc, 4),
        "truncation_rate": round(trunc_cnt / max(1, n), 4),
        "unclosed_think_rate": round(unclosed_cnt / max(1, n), 4),
        "avg_generated_tokens": round(len_sum / max(1, n), 1),
        "avg_loops_per_token": round(tot_tok_loops_sum / max(1, tot_tok_tracked), 4),
        "avg_batch_loops_per_step": round(tot_batch_loops_weighted / max(1, tot_batch_weight), 4),
        "loop_exit_hist": tot_loop_hist,
        "loop_exit_fracs": [round(c / max(1, tot_tok_tracked), 4) for c in tot_loop_hist],
        "elapsed_sec": round(elapsed, 2),
        "effective_tok_per_s": round(len_sum / max(1e-6, elapsed), 1),
    }
    return res, correct_flags


def run_paired_depth(
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    report: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    pad_id, _ = get_stop_token_ids(tokenizer)
    decoder = FastLoopedDecoder(
        model, pad_token_id=pad_id, compile_decode=bool(args.compile_decode), use_sparse_gather=True
    )
    out: Dict[str, Any] = report.setdefault("paired_depth", {})
    for ds_name in args.datasets:
        items = _load_math_dataset(ds_name, args.max_samples)
        for mode in args.modes:
            cap = _default_cap(ds_name, mode)
            key = f"{ds_name}_{mode}_cap{cap}"
            sec = out.setdefault(key, {"by_r": {}, "paired": {}})
            flags_by_r: Dict[int, List[bool]] = {}
            for r_val in args.depths:
                model.config.num_loops = int(r_val)
                model.config.exit_q_threshold = 1.0
                lbl = f"{key} R={r_val}"
                res, flags = _eval_math_run(
                    decoder,
                    tokenizer,
                    items,
                    dataset=ds_name,
                    mode=mode,
                    max_new_tokens=cap,
                    q_threshold=1.0,
                    batch_size=args.batch_size,
                    device=device,
                    label=lbl,
                )
                sec["by_r"][f"R={r_val}"] = res
                flags_by_r[int(r_val)] = flags
                print(
                    f"  [{lbl}] acc={res['accuracy']*100:.2f}% trunc={res['truncation_rate']*100:.1f}% "
                    f"len={res['avg_generated_tokens']} ({res['elapsed_sec']}s)",
                    flush=True,
                )
                _save_json_atomic(args.output_json, report)

            if 1 in flags_by_r and 2 in flags_by_r:
                sec["paired"]["R2_vs_R1"] = paired_mcnemar_and_ci(flags_by_r[1], flags_by_r[2])
            if 1 in flags_by_r and 3 in flags_by_r:
                sec["paired"]["R3_vs_R1"] = paired_mcnemar_and_ci(flags_by_r[1], flags_by_r[3])
            if 2 in flags_by_r and 3 in flags_by_r:
                sec["paired"]["R3_vs_R2"] = paired_mcnemar_and_ci(flags_by_r[2], flags_by_r[3])
            print(f"  [{key} Paired] {json.dumps(sec['paired'])}", flush=True)
            _save_json_atomic(args.output_json, report)
    model.config.num_loops = 3
    return out


def run_pareto_acc(
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    report: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    pad_id, _ = get_stop_token_ids(tokenizer)
    model.config.num_loops = 3
    decoder = FastLoopedDecoder(
        model, pad_token_id=pad_id, compile_decode=bool(args.compile_decode), use_sparse_gather=True
    )
    out: Dict[str, Any] = report.setdefault("pareto_acc", {})
    for ds_name in args.datasets:
        items = _load_math_dataset(ds_name, args.max_samples)
        for mode in args.modes:
            cap = _default_cap(ds_name, mode)
            key = f"{ds_name}_{mode}_cap{cap}"
            sec = out.setdefault(key, {"by_q": {}, "paired_vs_q1": {}})
            flags_by_q: Dict[float, List[bool]] = {}
            for q in args.q_thresholds:
                lbl = f"{key} q={q}"
                res, flags = _eval_math_run(
                    decoder,
                    tokenizer,
                    items,
                    dataset=ds_name,
                    mode=mode,
                    max_new_tokens=cap,
                    q_threshold=float(q),
                    batch_size=args.batch_size,
                    device=device,
                    label=lbl,
                )
                sec["by_q"][f"q={q}"] = res
                flags_by_q[float(q)] = flags
                print(
                    f"  [{lbl}] acc={res['accuracy']*100:.2f}% avg_loops={res['avg_loops_per_token']:.3f} "
                    f"batch_loops={res['avg_batch_loops_per_step']:.3f} fracs={res['loop_exit_fracs']} "
                    f"trunc={res['truncation_rate']*100:.1f}% ({res['elapsed_sec']}s)",
                    flush=True,
                )
                _save_json_atomic(args.output_json, report)
            if 1.0 in flags_by_q:
                for q, fl in flags_by_q.items():
                    if abs(q - 1.0) > 1e-9:
                        sec["paired_vs_q1"][f"q={q}_vs_q=1.0"] = paired_mcnemar_and_ci(flags_by_q[1.0], fl)
                _save_json_atomic(args.output_json, report)
    return out


@torch.no_grad()
def run_pareto_speed(
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    report: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Measure real H200 CUDA-Graph wall-clock decode tok/s across q in {0.5, 0.7, 0.85, 1.0}."""
    pad_id, _ = get_stop_token_ids(tokenizer)
    model.config.num_loops = 3
    model.config.csa2_mode = "sparse_fp4"
    model.eval()

    # 1. Parity gate: verify compiled FastLoopedDecoder matches eager FastLoopedDecoder & model.py at q=0.7!
    print("\n=== Pareto Speed Parity Gate (Compiled vs Eager vs model.py at q=0.7, B=1) ===", flush=True)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    prompt_ids = torch.randint(100, 30000, (1, 128), generator=gen, dtype=torch.long).to(device=device)
    attn_mask = torch.ones_like(prompt_ids)
    pos_ids = torch.arange(128, dtype=torch.long, device=device).unsqueeze(0)

    ref_logits = model(input_ids=prompt_ids, attention_mask=attn_mask, position_ids=pos_ids, q_threshold=0.7).logits[:, -1, :].float()

    eager_dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=False, use_sparse_gather=True)
    comp_dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)

    l_e0, st_e = eager_dec.prefill_to_static_state(prompt_ids, attn_mask, pos_ids, max_new_tokens=16, q_threshold=0.7)
    l_c0, st_c = comp_dec.prefill_to_static_state(prompt_ids, attn_mask, pos_ids, max_new_tokens=16, q_threshold=0.7)
    prefill_cos = float(F.cosine_similarity(l_c0.float(), ref_logits, dim=-1).min().item())
    prefill_diff = float((l_c0.float() - ref_logits).abs().max().item())

    cos_steps: List[float] = []
    top1_matches = 0
    tok = l_e0.argmax(dim=-1, keepdim=True)
    for _ in range(8):
        le = eager_dec.decode_one_token(tok, st_e, q_threshold=0.7)
        lc = comp_dec.decode_one_token(tok, st_c, q_threshold=0.7)
        cos_steps.append(float(F.cosine_similarity(le.float(), lc.float(), dim=-1).min().item()))
        top1_matches += int(int(le.argmax(dim=-1).item()) == int(lc.argmax(dim=-1).item()))
        tok = le.argmax(dim=-1, keepdim=True)

    parity = {
        "prefill_max_abs_diff_vs_model": round(prefill_diff, 6),
        "prefill_cos_vs_model": round(prefill_cos, 6),
        "decode_8step_min_cos_compiled_vs_eager": round(min(cos_steps), 6),
        "decode_8step_top1_match_rate": round(top1_matches / 8.0, 4),
    }
    print(f"  [Parity Gate q=0.7] {json.dumps(parity)}", flush=True)
    assert parity["prefill_cos_vs_model"] > 0.999 and parity["decode_8step_min_cos_compiled_vs_eager"] > 0.999, parity

    # Real text prompts from SFT-A val shard (so exit_gate sees realistic reasoning/text distribution, not random noise!)
    val_bin = Path("data/sft_branch_a_chat_reasoning/sft_val_shard_0000.bin")
    import numpy as np

    if val_bin.exists():
        mm = np.memmap(val_bin, dtype=np.uint32, mode="r")
    else:
        mm = None

    configs = [(1, 2048), (1, 8192), (8, 2048), (8, 8192)]
    results: Dict[str, Any] = {"parity_gate": parity, "benchmarks": {}}
    warmup_toks = int(args.speed_warmup)
    measure_toks = int(args.speed_tokens)

    for bsz, prefill_len in configs:
        torch._dynamo.reset()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        dec = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=True, use_sparse_gather=True)
        cfg_key = f"B{bsz}_L{prefill_len}"
        results["benchmarks"][cfg_key] = {}

        if mm is not None and len(mm) >= bsz * prefill_len + 1024:
            rows = [
                torch.from_numpy(np.array(mm[b * prefill_len : (b + 1) * prefill_len], dtype=np.int64))
                for b in range(bsz)
            ]
            p_ids = torch.stack(rows, dim=0).to(device=device)
        else:
            p_ids = torch.randint(100, 30000, (bsz, prefill_len), generator=gen, dtype=torch.long).to(device=device)
        a_mask = torch.ones_like(p_ids)
        pos = torch.arange(prefill_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)

        # Warm up all 3 loop CUDA graphs first using q=1.0 so graph capture cost is NEVER charged to any q
        w_logits, w_state = dec.prefill_to_static_state(
            p_ids, a_mask, pos, max_new_tokens=warmup_toks + measure_toks + 4, q_threshold=1.0
        )
        cur = w_logits.argmax(dim=-1, keepdim=True)
        for _ in range(warmup_toks):
            cur = dec.decode_one_token(cur, w_state, q_threshold=1.0).argmax(dim=-1, keepdim=True)
        del w_state
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for q in args.q_thresholds:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            logits0, st = dec.prefill_to_static_state(
                p_ids, a_mask, pos, max_new_tokens=warmup_toks + measure_toks + 4, q_threshold=float(q)
            )
            tok = logits0.argmax(dim=-1, keepdim=True)
            for _ in range(4):
                tok = dec.decode_one_token(tok, st, q_threshold=float(q)).argmax(dim=-1, keepdim=True)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            tok_loops_sum = 0.0
            batch_loops_sum = 0
            hist = [0, 0, 0]
            for _ in range(measure_toks):
                logits_step = dec.decode_one_token(tok, st, q_threshold=float(q))
                tok = logits_step.argmax(dim=-1, keepdim=True)
                batch_loops_sum += int(st["last_step_loops_executed"])
                for lv in st["last_step_token_loops"].tolist():
                    li = max(1, min(3, int(round(lv))))
                    hist[li - 1] += 1
                    tok_loops_sum += float(li)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**3) if device.type == "cuda" else 0.0
            tot_toks = bsz * measure_toks
            rec = {
                "batch_size": bsz,
                "prefill_len": prefill_len,
                "q_threshold": float(q),
                "measure_steps": measure_toks,
                "tok_per_s": round(tot_toks / max(1e-6, dt), 2),
                "ms_per_step": round((dt * 1000.0) / max(1, measure_toks), 3),
                "avg_loops_per_token": round(tok_loops_sum / max(1, tot_toks), 4),
                "avg_batch_loops_per_step": round(batch_loops_sum / max(1, measure_toks), 4),
                "loop_exit_fracs": [round(c / max(1, tot_toks), 4) for c in hist],
                "peak_vram_gb": round(peak_gb, 2),
            }
            results["benchmarks"][cfg_key][f"q={q}"] = rec
            print(
                f"  [{cfg_key} q={q:.2f}] {rec['tok_per_s']:7.1f} tok/s ({rec['ms_per_step']:6.2f} ms/step) "
                f"avg_tok_loops={rec['avg_loops_per_token']:.3f} batch_loops={rec['avg_batch_loops_per_step']:.3f} "
                f"fracs={rec['loop_exit_fracs']} peak={rec['peak_vram_gb']:.2f} GB",
                flush=True,
            )
            del st

        report["pareto_speed"] = results
        _save_json_atomic(args.output_json, report)

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 1 Evaluation Suite: Forced R=1/2/3 + Adaptive Early-Exit Pareto.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--base-model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    p.add_argument(
        "--tasks",
        nargs="+",
        default=["paired_depth", "pareto_acc", "pareto_speed"],
        choices=["paired_depth", "pareto_acc", "pareto_speed"],
    )
    p.add_argument("--datasets", nargs="+", default=["gsm8k", "math500"], choices=["gsm8k", "math500"])
    p.add_argument("--modes", nargs="+", default=["nothink", "think2048"], choices=["nothink", "think512", "think2048"])
    p.add_argument("--depths", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--q-thresholds", nargs="+", type=float, default=[0.5, 0.7, 0.85, 1.0])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--compile-decode", action="store_true", default=False)
    p.add_argument("--speed-warmup", type=int, default=8)
    p.add_argument("--speed-tokens", type=int, default=64)
    p.add_argument("--output-json", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id)
    tokenizer.padding_side = "left"

    model, _ = load_stage_checkpoint_smart(
        args.ckpt,
        model_id=args.base_model_id,
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
    )
    enable_csa2_indexers(model)
    model.config.csa2_mode = "sparse_fp4"
    model.config.num_loops = 3
    model.eval()

    report: Dict[str, Any] = {
        "started_at_utc": _now_utc(),
        "ckpt": str(args.ckpt),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "tasks": list(args.tasks),
    }

    if "paired_depth" in args.tasks:
        run_paired_depth(model, tokenizer, args, report, device)
    if "pareto_acc" in args.tasks:
        run_pareto_acc(model, tokenizer, args, report, device)
    if "pareto_speed" in args.tasks:
        run_pareto_speed(model, tokenizer, args, report, device)

    report["finished_at_utc"] = _now_utc()
    _save_json_atomic(args.output_json, report)
    print(f"\nSaved Step 1 eval report -> {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
