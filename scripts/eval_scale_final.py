#!/usr/bin/env python3
"""Phase 6 Full Qwen3-0.6B Benchmark & Architecture Evaluation Suite.

Performs an apples-to-apples 3-way evaluation on 1x H200 (<= 4 GPU-h) and writes
`logs/phase6_final_eval.json`:
  1. `qwen3_0.6b_official`: Official `Qwen/Qwen3-0.6B` (BF16, `use_cache=True`)
  2. `branch_a_chat_reasoning`: `checkpoints_scale_stage3/stage3b_chat_reasoning.pt` (Looped-CSA2-Engram)
  3. `branch_b_agentic_code`: `checkpoints_scale_stage3/stage3b_agentic_code.pt` (Looped-CSA2-Engram)

Evaluates:
  A. All 8 live ungated Qwen3-0.6B benchmarks across ALL 3 models (batched left-padded):
       - MMLU-Redux-2.0 (`edinburgh-dawg/mmlu-redux-2.0`, 57 subjects, 5,436 clean items)
       - GPQA-Diamond (`Wanfq/gpqa`, `gpqa_diamond`, 198 items)
       - GSM8K (`openai/gsm8k`, `main/test`, 1,319 items)
       - MATH-500 (`HuggingFaceH4/MATH-500`, `test`, 500 items)
       - IFEval (`google/IFEval`, `train`, 541 prompts, 25 deterministic verifiers, strict & loose)
       - HumanEval (`openai/openai_humaneval`, `test`, 164 problems, sandboxed timeout=3s)
       - MBPP (`google-research-datasets/mbpp`, `sanitized/test`, 257 problems, timeout=3s)
       - BFCL v3 (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`, official AST simple/multiple/parallel/irrelevance)
  B. Full Looped-CSA2-Engram architecture telemetry for BOTH Branch A and Branch B:
       - Triton FP4 E2M1/E4M3 kernel bit-exactness (`diff == 0.0`) & combined KV cache compression (~10.67x)
       - Batched left-padded incremental parity verification (`B=2` left-padded == `B=1` unpadded)
       - Pretrain val PPL (`sparse` BF16 vs `sparse_fp4` STE vs packed Triton FP4 hooks) + per-loop losses,
         exit-gate entropy, Engram gate alpha, and exact `triton_vs_ste_logits_max_abs_diff == 0.0` assertion
       - Branch A SFT val PPL (`data/sft_branch_a_chat_reasoning`) & Branch B SFT val PPL
         (`data/sft_branch_b_agentic_code`)
       - CDF early exit (`q_threshold=0.7` vs `1.0`) speedup & logit cosine similarity
       - Cross-loop Top-K Indexer Jaccard at `L=8192`
       - Multi-depth NIAH at `L=8192` and `L=16384` (`depths=[0.1, 0.3, 0.5, 0.7, 0.9]`) under `sparse_fp4`
  C. Qualitative ChatML generations across ALL 3 models (packed Triton FP4 KV hooks on looped branches):
       - Casual greeting, math `<think>`, science `<think>`, dynamic 2-turn follow-up, AND `<tool_call>` prompt!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import (  # noqa: E402
    ALL_BENCHMARK_NAMES,
    DEFAULT_SYSTEM_PROMPT,
    UnifiedEvalBackend,
    format_chatml_prompt,
    format_qwen3_tool_prompt,
    get_stop_token_ids,
    parse_qwen3_tool_calls,
    run_all_qwen3_benchmarks,
    strip_think_block,
    verify_batched_left_pad_parity,
)
from looped_qwen3 import Qwen3LoopedCSAEngram  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from looped_qwen3.data import DeterministicMemmapLoader  # noqa: E402
from train_stage2_csa2 import evaluate_niah, verify_csa2_kv_cache_memory  # noqa: E402
from train_stage3_fp4_and_sft import (  # noqa: E402
    _measure_cross_loop_topk_jaccard,
    _open_sft_loader,
    _packed_triton_fp4_kv_hooks,
    evaluate_triton_fp4_and_early_exit,
    load_stage_checkpoint_smart,
    verify_triton_fp4_kernel,
)


DEFAULT_SYSTEM = DEFAULT_SYSTEM_PROMPT

QUALITATIVE_TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Retrieve the current temperature and weather conditions for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Atlanta'."},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit.",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_temperature",
            "description": "Convert a temperature value between Celsius and Fahrenheit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Numeric temperature value."},
                    "from_unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "to_unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
]


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _compute_token_cdf_loops(exit_probs: Optional[torch.Tensor], q_threshold: float, default_loops: int) -> float:
    if exit_probs is None:
        return float(default_loops)
    cdf = exit_probs.cumsum(dim=-1)
    reached = cdf >= q_threshold
    has_reached = reached.any(dim=-1)
    first_idx = reached.float().argmax(dim=-1)
    last_idx = torch.full_like(first_idx, exit_probs.shape[-1] - 1)
    tok_loops = torch.where(has_reached, first_idx, last_idx) + 1
    return float(tok_loops.float().mean().item())


def _accumulate_loop_and_exit_metrics(
    out: Any,
    labels: torch.Tensor,
    *,
    num_loops: int,
    loop_sums: List[float],
    exit_prob_sums: List[float],
) -> Tuple[float, float, float]:
    valid_mask = labels[:, 1:] != -100
    valid_toks = float(valid_mask.sum().item())
    if valid_toks <= 0.0:
        return 0.0, 0.0, 0.0

    if out.per_loop_losses is not None:
        for r_idx in range(min(num_loops, len(out.per_loop_losses))):
            loop_sums[r_idx] += float(out.per_loop_losses[r_idx].item()) * valid_toks

    entropy_sum = 0.0
    if out.exit_probs is not None:
        shift_p = out.exit_probs[:, :-1, :].float()
        mask_f = valid_mask.float()
        denom = max(1.0, valid_toks)
        for r_idx in range(min(num_loops, shift_p.shape[-1])):
            mean_pr = float((shift_p[:, :, r_idx] * mask_f).sum().item() / denom)
            exit_prob_sums[r_idx] += mean_pr * valid_toks
        tok_ent = -(shift_p * torch.log(shift_p.clamp_min(1e-8))).sum(dim=-1)
        entropy_sum = float((tok_ent * mask_f).sum().item())

    engram_val = float(out.engram_gate_mean.item()) if out.engram_gate_mean is not None else 0.0
    return valid_toks, entropy_sum, engram_val


@torch.no_grad()
def evaluate_pretrain_detailed(
    model: Qwen3LoopedCSAEngram,
    val_bin: Path,
    *,
    csa2_mode: str,
    use_triton_packed_hooks: bool,
    fp4_group_size: int,
    seq_len: int,
    micro_batch: int,
    num_batches: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate pretraining validation PPL + per-loop losses + exit entropy + Engram gate alpha."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = csa2_mode
    num_loops = int(model.config.num_loops)

    loader = DeterministicMemmapLoader(
        [val_bin],
        micro_batch=micro_batch,
        seq_len=seq_len,
        rank=0,
        world_size=1,
        device=device,
    )

    lm_sum = 0.0
    entropy_sum = 0.0
    total_tokens = 0.0
    loop_sums = [0.0] * num_loops
    exit_prob_sums = [0.0] * num_loops
    engram_vals: List[float] = []
    logits_ste_diff_max: Optional[float] = None

    try:
        batches = [loader.next_batch() for _ in range(max(1, num_batches))]

        if use_triton_packed_hooks and csa2_mode == "sparse_fp4":
            x0, _y0 = batches[0]
            sub_len = min(2048, x0.shape[1])
            ref_out = model(input_ids=x0[:1, :sub_len], labels=None, q_threshold=1.0)
            with _packed_triton_fp4_kv_hooks(model, group_size=fp4_group_size) as (_stats, reset_hooks):
                reset_hooks()
                tri_out = model(input_ids=x0[:1, :sub_len], labels=None, q_threshold=1.0)
            logits_ste_diff_max = float((ref_out.logits.float() - tri_out.logits.float()).abs().max().item())

        if use_triton_packed_hooks:
            with _packed_triton_fp4_kv_hooks(model, group_size=fp4_group_size) as (_stats, reset_hooks):
                for x, y in batches:
                    reset_hooks()
                    out = model(input_ids=x, labels=y, return_logits=False)
                    valid_toks, ent_s, eng_v = _accumulate_loop_and_exit_metrics(
                        out, y, num_loops=num_loops, loop_sums=loop_sums, exit_prob_sums=exit_prob_sums
                    )
                    if out.lm_loss is not None and valid_toks > 0:
                        lm_sum += float(out.lm_loss.item()) * valid_toks
                    entropy_sum += ent_s
                    total_tokens += valid_toks
                    if out.engram_gate_mean is not None:
                        engram_vals.append(eng_v)
        else:
            for x, y in batches:
                out = model(input_ids=x, labels=y, return_logits=False)
                valid_toks, ent_s, eng_v = _accumulate_loop_and_exit_metrics(
                    out, y, num_loops=num_loops, loop_sums=loop_sums, exit_prob_sums=exit_prob_sums
                )
                if out.lm_loss is not None and valid_toks > 0:
                    lm_sum += float(out.lm_loss.item()) * valid_toks
                entropy_sum += ent_s
                total_tokens += valid_toks
                if out.engram_gate_mean is not None:
                    engram_vals.append(eng_v)
    finally:
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    denom = max(1.0, total_tokens)
    lm_loss = lm_sum / denom
    per_loop_losses = [round(s / denom, 6) for s in loop_sums]
    per_loop_ppls = [round(math.exp(min(v, 20.0)), 4) for v in per_loop_losses]
    exit_probs_mean = [round(s / denom, 6) for s in exit_prob_sums]
    res: Dict[str, Any] = {
        "csa2_mode": csa2_mode,
        "packed_triton_fp4_hooks": bool(use_triton_packed_hooks),
        "seq_len": int(seq_len),
        "tokens_evaluated": int(total_tokens),
        "lm_loss": round(lm_loss, 6),
        "lm_ppl": round(math.exp(min(lm_loss, 20.0)), 4),
        "per_loop_losses": per_loop_losses,
        "per_loop_ppl": per_loop_ppls,
        "exit_probs_mean": exit_probs_mean,
        "exit_gate_entropy": round(entropy_sum / denom, 6),
        "engram_gate_alpha_mean": round(sum(engram_vals) / max(1, len(engram_vals)), 6),
    }
    if logits_ste_diff_max is not None:
        res["triton_vs_ste_logits_max_abs_diff"] = logits_ste_diff_max
    return res


@torch.no_grad()
def evaluate_sft_detailed(
    model: Qwen3LoopedCSAEngram,
    sft_val_bin: Path,
    sft_val_meta: Path,
    *,
    csa2_mode: str,
    use_triton_packed_hooks: bool,
    fp4_group_size: int,
    seq_len: int,
    micro_batch: int,
    num_batches: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate packed multi-turn ChatML SFT validation PPL + loop/exit/Engram telemetry."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = csa2_mode
    num_loops = int(model.config.num_loops)

    loader = _open_sft_loader(
        sft_val_bin,
        sft_val_meta,
        micro_batch=micro_batch,
        seq_len=seq_len,
        pad_token_id=model.config.eos_token_id,
        rank=0,
        world_size=1,
        device=device,
    )

    lm_sum = 0.0
    entropy_sum = 0.0
    total_tokens = 0.0
    loop_sums = [0.0] * num_loops
    exit_prob_sums = [0.0] * num_loops
    engram_vals: List[float] = []
    logits_ste_diff_max: Optional[float] = None

    try:
        batches = [loader.next_batch() for _ in range(max(1, num_batches))]

        if use_triton_packed_hooks and csa2_mode == "sparse_fp4":
            x0, _y0, pos0, mask0 = batches[0]
            ref_out = model(input_ids=x0[:1], position_ids=pos0[:1], attention_mask=mask0[:1], q_threshold=1.0)
            with _packed_triton_fp4_kv_hooks(model, group_size=fp4_group_size) as (_stats, reset_hooks):
                reset_hooks()
                tri_out = model(input_ids=x0[:1], position_ids=pos0[:1], attention_mask=mask0[:1], q_threshold=1.0)
            logits_ste_diff_max = float((ref_out.logits.float() - tri_out.logits.float()).abs().max().item())

        if use_triton_packed_hooks:
            with _packed_triton_fp4_kv_hooks(model, group_size=fp4_group_size) as (_stats, reset_hooks):
                for x, y, pos_ids, mask_4d in batches:
                    reset_hooks()
                    out = model(
                        input_ids=x,
                        labels=y,
                        position_ids=pos_ids,
                        attention_mask=mask_4d,
                        return_logits=False,
                    )
                    valid_toks, ent_s, eng_v = _accumulate_loop_and_exit_metrics(
                        out, y, num_loops=num_loops, loop_sums=loop_sums, exit_prob_sums=exit_prob_sums
                    )
                    if out.lm_loss is not None and valid_toks > 0:
                        lm_sum += float(out.lm_loss.item()) * valid_toks
                    entropy_sum += ent_s
                    total_tokens += valid_toks
                    if out.engram_gate_mean is not None:
                        engram_vals.append(eng_v)
        else:
            for x, y, pos_ids, mask_4d in batches:
                out = model(
                    input_ids=x,
                    labels=y,
                    position_ids=pos_ids,
                    attention_mask=mask_4d,
                    return_logits=False,
                )
                valid_toks, ent_s, eng_v = _accumulate_loop_and_exit_metrics(
                    out, y, num_loops=num_loops, loop_sums=loop_sums, exit_prob_sums=exit_prob_sums
                )
                if out.lm_loss is not None and valid_toks > 0:
                    lm_sum += float(out.lm_loss.item()) * valid_toks
                entropy_sum += ent_s
                total_tokens += valid_toks
                if out.engram_gate_mean is not None:
                    engram_vals.append(eng_v)
    finally:
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    denom = max(1.0, total_tokens)
    lm_loss = lm_sum / denom
    per_loop_losses = [round(s / denom, 6) for s in loop_sums]
    per_loop_ppls = [round(math.exp(min(v, 20.0)), 4) for v in per_loop_losses]
    exit_probs_mean = [round(s / denom, 6) for s in exit_prob_sums]
    res: Dict[str, Any] = {
        "csa2_mode": csa2_mode,
        "packed_triton_fp4_hooks": bool(use_triton_packed_hooks),
        "seq_len": int(seq_len),
        "response_tokens_evaluated": int(total_tokens),
        "sft_lm_loss": round(lm_loss, 6),
        "sft_lm_ppl": round(math.exp(min(lm_loss, 20.0)), 4),
        "per_loop_losses": per_loop_losses,
        "per_loop_ppl": per_loop_ppls,
        "exit_probs_mean": exit_probs_mean,
        "exit_gate_entropy": round(entropy_sum / denom, 6),
        "engram_gate_alpha_mean": round(sum(engram_vals) / max(1, len(engram_vals)), 6),
    }
    if logits_ste_diff_max is not None:
        res["triton_vs_ste_logits_max_abs_diff"] = logits_ste_diff_max
    return res


def _sample_next_token(
    logits_last: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: Optional[torch.Generator],
) -> int:
    if temperature <= 0.0:
        return int(logits_last.argmax(dim=-1).item())
    scaled = logits_last.float() / float(temperature)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs - sorted_probs > float(top_p)
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_pos = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return int(sorted_idx.gather(-1, sampled_pos).item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


@torch.no_grad()
def _generate_single_turn_looped(
    model: Qwen3LoopedCSAEngram,
    tokenizer: Any,
    *,
    prompt_text: str,
    q_threshold: float,
    fp4_group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    im_end_id: Optional[int],
    eos_id: Optional[int],
    device: torch.device,
) -> Dict[str, Any]:
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    cur_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    ref_step0 = model(input_ids=cur_ids, labels=None, q_threshold=q_threshold)
    ref_logits0 = ref_step0.logits.detach().float() if ref_step0.logits is not None else None

    gen = torch.Generator(device=device).manual_seed(seed) if temperature > 0.0 else None
    generated_ids: List[int] = []
    batch_loops_hist: List[int] = []
    token_cdf_loops_hist: List[float] = []
    step0_diff: Optional[float] = None
    stop_reason = "max_new_tokens"

    t0 = time.perf_counter()
    with _packed_triton_fp4_kv_hooks(model, group_size=fp4_group_size) as (_stats, reset_hooks):
        for step_idx in range(max_new_tokens):
            reset_hooks()
            out = model(input_ids=cur_ids, labels=None, q_threshold=q_threshold)
            assert out.logits is not None
            if step_idx == 0 and ref_logits0 is not None:
                step0_diff = float((ref_logits0 - out.logits.float()).abs().max().item())

            batch_loops_hist.append(int(out.num_loops_executed))
            token_cdf_loops_hist.append(
                _compute_token_cdf_loops(out.exit_probs, q_threshold, int(out.num_loops_executed))
            )

            next_tok = _sample_next_token(
                out.logits[:, -1, :],
                temperature=temperature,
                top_p=top_p,
                generator=gen,
            )
            generated_ids.append(next_tok)
            if im_end_id is not None and next_tok == im_end_id:
                stop_reason = "im_end"
                break
            if eos_id is not None and next_tok == eos_id:
                stop_reason = "eos"
                break
            cur_ids = torch.cat(
                [cur_ids, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=-1
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gen_sec = time.perf_counter() - t0

    raw_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    clean_ids = [t for t in generated_ids if t not in {x for x in (im_end_id, eos_id) if x is not None}]
    clean_text = tokenizer.decode(clean_ids, skip_special_tokens=False).strip()

    return {
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated_ids),
        "stop_reason": stop_reason,
        "clean_im_end_stop": stop_reason == "im_end",
        "avg_batch_loops_executed": round(sum(batch_loops_hist) / max(1, len(batch_loops_hist)), 4),
        "avg_token_cdf_loops": round(sum(token_cdf_loops_hist) / max(1, len(token_cdf_loops_hist)), 4),
        "step0_triton_vs_ste_max_abs_diff": round(step0_diff, 8) if step0_diff is not None else None,
        "elapsed_sec": round(gen_sec, 3),
        "generated_text_raw": raw_text,
        "generated_text_clean": clean_text,
    }


@torch.no_grad()
def _generate_single_turn_hf(
    model: Any,
    tokenizer: Any,
    *,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    im_end_id: Optional[int],
    eos_id: Optional[int],
    device: torch.device,
) -> Dict[str, Any]:
    pad_id, stop_ids = get_stop_token_ids(tokenizer)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    in_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    if temperature <= 0.0:
        gen_out = model.generate(
            input_ids=in_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
            eos_token_id=stop_ids,
            use_cache=True,
        )
    else:
        gen_out = model.generate(
            input_ids=in_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=pad_id,
            eos_token_id=stop_ids,
            use_cache=True,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gen_sec = time.perf_counter() - t0

    generated_ids = gen_out[0, len(prompt_ids) :].tolist()
    stop_reason = "max_new_tokens"
    if generated_ids:
        last_t = int(generated_ids[-1])
        if im_end_id is not None and last_t == im_end_id:
            stop_reason = "im_end"
        elif eos_id is not None and last_t == eos_id:
            stop_reason = "eos"

    raw_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    clean_ids = [t for t in generated_ids if t not in set(stop_ids)]
    clean_text = tokenizer.decode(clean_ids, skip_special_tokens=False).strip()
    return {
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated_ids),
        "stop_reason": stop_reason,
        "clean_im_end_stop": stop_reason == "im_end",
        "elapsed_sec": round(gen_sec, 3),
        "generated_text_raw": raw_text,
        "generated_text_clean": clean_text,
    }


def _build_qualitative_prompts(
    max_new_tokens_chat: int,
    max_new_tokens_reasoning: int,
) -> Tuple[List[Tuple[str, str, int]], str, str]:
    tool_prompt = format_qwen3_tool_prompt(
        [{"role": "user", "content": "What is the current weather in Atlanta in Celsius?"}],
        QUALITATIVE_TOOL_SPECS,
        system_prompt=DEFAULT_SYSTEM,
    )
    single_prompts: List[Tuple[str, str, int]] = [
        (
            "casual_greeting",
            format_chatml_prompt([("user", "Hey! Who are you and what can you help me with today?")]),
            max_new_tokens_chat,
        ),
        (
            "reasoning_math_multistep",
            format_chatml_prompt(
                [
                    (
                        "user",
                        "Solve step by step: A cyclist rides at 18 km/h for 40 minutes, rests for 15 minutes, "
                        "and then rides 24 km in 45 minutes. What is her average speed over the entire trip "
                        "including the rest stop, in km/h?",
                    )
                ]
            ),
            max_new_tokens_reasoning,
        ),
        (
            "reasoning_science",
            format_chatml_prompt(
                [
                    (
                        "user",
                        "Explain step by step why water expands when it freezes into ice, and why that matters for aquatic life in winter.",
                    )
                ]
            ),
            max_new_tokens_reasoning,
        ),
        (
            "tool_call_weather",
            tool_prompt,
            max_new_tokens_chat,
        ),
    ]
    turn1_user = "Give me a concise 3-day study plan to learn Python list comprehensions and dictionaries."
    turn2_user = "Great. Now turn Day 2 from your plan above into a concrete 15-minute coding exercise with one small bug for me to fix."
    return single_prompts, turn1_user, turn2_user


@torch.no_grad()
def run_qualitative_suite(
    model: Any,
    tokenizer: Any,
    *,
    is_looped: bool,
    fp4_group_size: int,
    max_new_tokens_chat: int,
    max_new_tokens_reasoning: int,
    device: torch.device,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Run qualitative ChatML + `<tool_call>` prompts (packed Triton FP4 KV on looped models)."""
    im_end_toks = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    im_end_id = int(im_end_toks[0]) if len(im_end_toks) == 1 else None
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

    chat_toks = 24 if smoke_test else max_new_tokens_chat
    reas_toks = 24 if smoke_test else max_new_tokens_reasoning
    single_prompts, turn1_user, turn2_user = _build_qualitative_prompts(chat_toks, reas_toks)

    if not is_looped:
        records: List[Dict[str, Any]] = []
        for pname, prompt_text, max_toks in single_prompts:
            res = _generate_single_turn_hf(
                model,
                tokenizer,
                prompt_text=prompt_text,
                max_new_tokens=max_toks,
                temperature=0.0,
                top_p=1.0,
                im_end_id=im_end_id,
                eos_id=eos_id,
                device=device,
            )
            res["name"] = pname
            if pname == "tool_call_weather":
                vis, _, _ = strip_think_block(res["generated_text_clean"])
                parsed, mal = parse_qwen3_tool_calls(vis or res["generated_text_clean"])
                res["parsed_tool_calls"] = parsed
                res["malformed_tool_calls"] = mal
            records.append(res)

        t1_prompt = format_chatml_prompt([("user", turn1_user)])
        t1_res = _generate_single_turn_hf(
            model, tokenizer, prompt_text=t1_prompt, max_new_tokens=chat_toks,
            temperature=0.0, top_p=1.0, im_end_id=im_end_id, eos_id=eos_id, device=device
        )
        t2_prompt = format_chatml_prompt(
            [("user", turn1_user), ("assistant", t1_res["generated_text_clean"]), ("user", turn2_user)]
        )
        t2_res = _generate_single_turn_hf(
            model, tokenizer, prompt_text=t2_prompt, max_new_tokens=reas_toks,
            temperature=0.0, top_p=1.0, im_end_id=im_end_id, eos_id=eos_id, device=device
        )
        records.append(
            {
                "name": "multi_turn_2turn_followup",
                "turn1_response": t1_res,
                "turn2_response": t2_res,
                "both_clean_im_end_stop": bool(t1_res["clean_im_end_stop"] and t2_res["clean_im_end_stop"]),
            }
        )
        return {"im_end_token_id": im_end_id, "eos_token_id": eos_id, "greedy_t0": records}

    # Looped model under real packed Triton FP4 KV hooks
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = "sparse_fp4"
    model.config.csa2_fp4_group_size = fp4_group_size

    q_list = (1.0,) if smoke_test else (1.0, 0.7)
    decode_configs = (("greedy_t0", 0.0, 1.0),) if smoke_test else (("greedy_t0", 0.0, 1.0), ("sampled_t0.2", 0.2, 0.95))

    all_results: Dict[str, Any] = {}
    try:
        for q_thresh in q_list:
            q_key = f"q_{q_thresh:.1f}"
            all_results[q_key] = {}
            for dec_name, temp, top_p in decode_configs:
                print(
                    f"  === [Qualitative] Packed Triton FP4 KV | {q_key} | {dec_name} (T={temp}) ===",
                    flush=True,
                )
                records = []
                for idx, (pname, prompt_text, max_toks) in enumerate(single_prompts):
                    res = _generate_single_turn_looped(
                        model,
                        tokenizer,
                        prompt_text=prompt_text,
                        q_threshold=q_thresh,
                        fp4_group_size=fp4_group_size,
                        max_new_tokens=max_toks,
                        temperature=temp,
                        top_p=top_p,
                        seed=42 + idx,
                        im_end_id=im_end_id,
                        eos_id=eos_id,
                        device=device,
                    )
                    res["name"] = pname
                    if pname == "tool_call_weather":
                        vis, _, _ = strip_think_block(res["generated_text_clean"])
                        parsed, mal = parse_qwen3_tool_calls(vis or res["generated_text_clean"])
                        res["parsed_tool_calls"] = parsed
                        res["malformed_tool_calls"] = mal
                    records.append(res)
                    print(
                        f"    [{pname}] tok={res['generated_tokens']} stop={res['stop_reason']} "
                        f"loops={res['avg_batch_loops_executed']}/{res['avg_token_cdf_loops']} "
                        f"step0_diff={res['step0_triton_vs_ste_max_abs_diff']}",
                        flush=True,
                    )

                turn1_prompt = format_chatml_prompt([("user", turn1_user)])
                turn1_res = _generate_single_turn_looped(
                    model, tokenizer, prompt_text=turn1_prompt, q_threshold=q_thresh,
                    fp4_group_size=fp4_group_size, max_new_tokens=chat_toks, temperature=temp,
                    top_p=top_p, seed=142, im_end_id=im_end_id, eos_id=eos_id, device=device,
                )
                turn2_prompt = format_chatml_prompt(
                    [("user", turn1_user), ("assistant", turn1_res["generated_text_clean"]), ("user", turn2_user)]
                )
                turn2_res = _generate_single_turn_looped(
                    model, tokenizer, prompt_text=turn2_prompt, q_threshold=q_thresh,
                    fp4_group_size=fp4_group_size, max_new_tokens=reas_toks, temperature=temp,
                    top_p=top_p, seed=242, im_end_id=im_end_id, eos_id=eos_id, device=device,
                )
                records.append(
                    {
                        "name": "multi_turn_2turn_followup",
                        "turn1_response": turn1_res,
                        "turn2_response": turn2_res,
                        "both_clean_im_end_stop": bool(
                            turn1_res["clean_im_end_stop"] and turn2_res["clean_im_end_stop"]
                        ),
                    }
                )
                all_results[q_key][dec_name] = records
    finally:
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    return {
        "im_end_token_id": im_end_id,
        "eos_token_id": eos_id,
        "by_q_threshold": all_results,
    }


def run_architecture_eval_for_looped_model(
    model: Qwen3LoopedCSAEngram,
    tokenizer: Any,
    args: argparse.Namespace,
    *,
    label: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Run all Looped-CSA2-Engram architecture verifications on one looped branch checkpoint."""
    arch: Dict[str, Any] = {}
    pt_seq_len = 256 if args.smoke_test else int(args.pretrain_seq_len)
    sft_seq_len = 256 if args.smoke_test else int(args.sft_seq_len)
    pt_batches = 1 if args.smoke_test else int(args.pretrain_eval_batches)
    sft_batches = 1 if args.smoke_test else int(args.sft_eval_batches)
    fp4_bench_seq = 256 if args.smoke_test else 8192
    fp4_bench_iters = 5 if args.smoke_test else 50

    # 1. Triton FP4 Kernel Bit-Exactness & Combined Compression
    print(f"  [{label} Arch 1/6] Triton FP4 kernel exactness & KV compression...", flush=True)
    fp4_kernel_metrics = verify_triton_fp4_kernel(
        batch_size=1 if args.smoke_test else 2,
        num_kv_heads=model.config.num_key_value_heads,
        seq_len=fp4_bench_seq,
        head_dim=model.config.head_dim,
        group_size=args.fp4_group_size,
        num_loops=model.config.num_loops,
        iters=fp4_bench_iters,
        device=device,
    )
    model.config.csa2_mode = "sparse_fp4"
    kv_mem_metrics = verify_csa2_kv_cache_memory(model, seq_len=pt_seq_len, device=device)
    combined_kv_compression = round(
        float(kv_mem_metrics["compression_ratio"]) * float(fp4_kernel_metrics["fp4_vs_bf16_ratio"]), 4
    )
    arch["fp4_kernel_verification"] = fp4_kernel_metrics
    arch["kv_cache_compression"] = {
        **kv_mem_metrics,
        "fp4_vs_bf16_ratio": fp4_kernel_metrics["fp4_vs_bf16_ratio"],
        "combined_csa2_fp4_compression_ratio": combined_kv_compression,
    }
    print(
        f"    Triton diff={fp4_kernel_metrics['max_abs_diff_vs_fake_quant_ste']}, "
        f"combined={combined_kv_compression}x, bw={fp4_kernel_metrics['triton_unpack_effective_bandwidth_gb_s']} GB/s",
        flush=True,
    )

    # 2. Batched Left-Padded Incremental Parity Check on the live model (BF16)
    print(f"  [{label} Arch 2/6] Verifying batched left-pad incremental == unbatched B=1 parity...", flush=True)
    arch["batched_left_pad_parity"] = verify_batched_left_pad_parity(
        model, device=device, decode_steps=3, atol=None, min_cosine_sim=0.999
    )
    print(
        f"    Left-pad parity PASS: max_diff={arch['batched_left_pad_parity']['max_overall_logit_diff']}, "
        f"exact_greedy={arch['batched_left_pad_parity']['exact_greedy_token_match']}",
        flush=True,
    )

    # 3. Pretrain Validation PPL (sparse BF16 vs sparse_fp4 STE vs packed Triton FP4 hooks)
    if args.pretrain_val_bin.exists():
        print(f"  [{label} Arch 3/6] Pretrain Validation PPL ({args.pretrain_val_bin})...", flush=True)
        pt_bf16 = evaluate_pretrain_detailed(
            model, args.pretrain_val_bin, csa2_mode="sparse", use_triton_packed_hooks=False,
            fp4_group_size=args.fp4_group_size, seq_len=pt_seq_len,
            micro_batch=args.pretrain_micro_batch, num_batches=pt_batches, device=device,
        )
        pt_ste = evaluate_pretrain_detailed(
            model, args.pretrain_val_bin, csa2_mode="sparse_fp4", use_triton_packed_hooks=False,
            fp4_group_size=args.fp4_group_size, seq_len=pt_seq_len,
            micro_batch=args.pretrain_micro_batch, num_batches=pt_batches, device=device,
        )
        pt_tri = evaluate_pretrain_detailed(
            model, args.pretrain_val_bin, csa2_mode="sparse_fp4", use_triton_packed_hooks=True,
            fp4_group_size=args.fp4_group_size, seq_len=pt_seq_len,
            micro_batch=args.pretrain_micro_batch, num_batches=pt_batches, device=device,
        )
        tri_diff = float(pt_tri.get("triton_vs_ste_logits_max_abs_diff", 0.0))
        assert tri_diff == 0.0, f"Expected bit-exact Triton vs STE logits (diff==0.0), got {tri_diff}!"
        arch["pretrain_validation"] = {
            "sparse_bf16": pt_bf16,
            "sparse_fp4_ste": pt_ste,
            "sparse_fp4_triton": pt_tri,
            "ppl_delta_fp4_minus_bf16": round(pt_ste["lm_ppl"] - pt_bf16["lm_ppl"], 4),
            "ppl_delta_triton_minus_ste": round(pt_tri["lm_ppl"] - pt_ste["lm_ppl"], 4),
        }
        print(
            f"    Pretrain PPL: bf16={pt_bf16['lm_ppl']}, fp4_ste={pt_ste['lm_ppl']}, "
            f"fp4_triton={pt_tri['lm_ppl']} (diff={tri_diff})",
            flush=True,
        )
    else:
        arch["pretrain_validation"] = {"skipped": f"missing {args.pretrain_val_bin}"}

    # 4. Branch A & Branch B SFT Validation PPL + Triton FP4 Early Exit
    sft_suites: List[Tuple[str, Path, Path]] = [
        ("sft_branch_a_chat_reasoning", args.sft_branch_a_val_bin, args.sft_branch_a_val_meta),
        ("sft_branch_b_agentic_code", args.sft_branch_b_val_bin, args.sft_branch_b_val_meta),
    ]
    sft_results: Dict[str, Any] = {}
    early_exit_done = False
    for sft_name, sbin, smeta in sft_suites:
        if not (sbin.exists() and smeta.exists()):
            sft_results[sft_name] = {"skipped": f"missing {sbin}"}
            continue
        print(f"  [{label} Arch 4/6] SFT Val PPL on {sft_name}...", flush=True)
        s_bf16 = evaluate_sft_detailed(
            model, sbin, smeta, csa2_mode="sparse", use_triton_packed_hooks=False,
            fp4_group_size=args.fp4_group_size, seq_len=sft_seq_len,
            micro_batch=args.sft_micro_batch, num_batches=sft_batches, device=device,
        )
        s_ste = evaluate_sft_detailed(
            model, sbin, smeta, csa2_mode="sparse_fp4", use_triton_packed_hooks=False,
            fp4_group_size=args.fp4_group_size, seq_len=sft_seq_len,
            micro_batch=args.sft_micro_batch, num_batches=sft_batches, device=device,
        )
        s_tri = evaluate_sft_detailed(
            model, sbin, smeta, csa2_mode="sparse_fp4", use_triton_packed_hooks=True,
            fp4_group_size=args.fp4_group_size, seq_len=sft_seq_len,
            micro_batch=args.sft_micro_batch, num_batches=sft_batches, device=device,
        )
        sft_results[sft_name] = {
            "sparse_bf16": s_bf16,
            "sparse_fp4_ste": s_ste,
            "sparse_fp4_triton": s_tri,
            "ppl_delta_fp4_minus_bf16": round(s_ste["sft_lm_ppl"] - s_bf16["sft_lm_ppl"], 4),
            "ppl_delta_triton_minus_ste": round(s_tri["sft_lm_ppl"] - s_ste["sft_lm_ppl"], 4),
        }
        print(
            f"    {sft_name} PPL: bf16={s_bf16['sft_lm_ppl']}, fp4_ste={s_ste['sft_lm_ppl']}, "
            f"fp4_triton={s_tri['sft_lm_ppl']}",
            flush=True,
        )
        # Run Triton FP4 + Early Exit telemetry on the branch's primary SFT val set (or first available)
        is_primary = (label == "branch_a_chat_reasoning" and "branch_a" in sft_name) or (
            label == "branch_b_agentic_code" and "branch_b" in sft_name
        )
        if not early_exit_done and (is_primary or sft_name == sft_suites[-1][0]):
            arch["triton_fp4_and_early_exit"] = evaluate_triton_fp4_and_early_exit(
                model, sbin, smeta, seq_len=sft_seq_len, micro_batch=args.sft_micro_batch,
                num_batches=1 if args.smoke_test else min(6, sft_batches),
                early_exit_q=args.early_exit_q, group_size=args.fp4_group_size, device=device,
            )
            early_exit_done = True
    arch["sft_validation"] = sft_results

    # 5. Cross-Loop Top-K Indexer Jaccard
    if args.pretrain_val_bin.exists():
        print(f"  [{label} Arch 5/6] Cross-Loop Top-K Indexer Jaccard (L={pt_seq_len})...", flush=True)
        j_loader = DeterministicMemmapLoader(
            [args.pretrain_val_bin], micro_batch=1, seq_len=pt_seq_len, rank=0, world_size=1, device=device
        )
        arch["cross_loop_topk_jaccard"] = _measure_cross_loop_topk_jaccard(
            model, j_loader, device=device, seq_len=pt_seq_len, num_batches=1 if args.smoke_test else 2
        )
    else:
        arch["cross_loop_topk_jaccard"] = {"skipped": f"missing {args.pretrain_val_bin}"}

    # 6. Multi-Depth NIAH (L=8192 & 16384 under sparse_fp4)
    if args.skip_niah or args.smoke_test:
        arch["niah_evaluation_sparse_fp4"] = {"skipped": True}
    else:
        print(
            f"  [{label} Arch 6/6] Multi-Depth NIAH (sparse_fp4) lengths={args.niah_lengths}, depths={args.niah_depths}...",
            flush=True,
        )
        prev_m = model.config.csa2_mode
        model.config.csa2_mode = "sparse_fp4"
        try:
            arch["niah_evaluation_sparse_fp4"] = evaluate_niah(
                model, model_id=args.base_model_id, lengths=args.niah_lengths, depths=args.niah_depths,
                device=device, rank=0, world_size=1, is_distributed=False,
            )
        finally:
            model.config.csa2_mode = prev_m
        print(f"    NIAH Summary: {arch['niah_evaluation_sparse_fp4'].get('by_length')}", flush=True)

    return arch


def run_depth_ablation_for_looped_model(
    model: Qwen3LoopedCSAEngram,
    tokenizer: Any,
    args: argparse.Namespace,
    *,
    label: str,
    device: torch.device,
    main_per_item: Optional[Dict[str, Dict[str, List[bool]]]] = None,
) -> Dict[str, Any]:
    """Run forced-depth `R=1` vs `R=2` vs `R=3` reasoning ablation on identical slices of GPQA/GSM8K/MATH-500.

    Reuses the main `R=3` benchmark predictions for the matched `[:sample_cap]` slice whenever available
    so `R=3` is never redundantly regenerated.
    """
    orig_loops = int(model.config.num_loops)
    prev_mode = model.config.csa2_mode
    model.config.csa2_mode = "sparse_fp4"
    depths = [r for r in (1, 2, 3) if r <= orig_loops]
    ablation_benches = [b for b in ("gpqa_diamond", "gsm8k", "math500") if b in args.benchmarks]
    if not ablation_benches:
        ablation_benches = ["gpqa_diamond", "gsm8k", "math500"]
    sample_cap = 2 if args.smoke_test else int(args.depth_ablation_samples)

    out: Dict[str, Any] = {
        "depths": depths,
        "benchmarks": ablation_benches,
        "max_samples_per_benchmark": sample_cap,
        "reused_full_depth_from_main": False,
        "by_depth": {},
    }
    try:
        for r in depths:
            # Reuse main full-depth (R=orig_loops) per-item predictions on matched [:sample_cap] slice!
            if r == orig_loops and main_per_item is not None and all(b in main_per_item for b in ablation_benches):
                reused_summary: Dict[str, float] = {}
                can_reuse = True
                for b in ablation_benches:
                    corr_list = main_per_item[b].get("_per_item_correct")
                    if not corr_list:
                        can_reuse = False
                        break
                    sl = corr_list[:sample_cap]
                    n_sl = max(1, len(sl))
                    acc = round(sum(1 for x in sl if x) / n_sl, 4)
                    if b == "gpqa_diamond":
                        reused_summary["gpqa_diamond_acc"] = acc
                    elif b == "gsm8k":
                        reused_summary["gsm8k_acc"] = acc
                        tr = main_per_item[b].get("_per_item_truncated", [])[:sample_cap]
                        ut = main_per_item[b].get("_per_item_unclosed_think", [])[:sample_cap]
                        if tr:
                            reused_summary["gsm8k_truncation_rate"] = round(sum(1 for x in tr if x) / len(tr), 4)
                        if ut:
                            reused_summary["gsm8k_unclosed_think_rate"] = round(sum(1 for x in ut if x) / len(ut), 4)
                    elif b == "math500":
                        reused_summary["math500_acc"] = acc
                        tr = main_per_item[b].get("_per_item_truncated", [])[:sample_cap]
                        ut = main_per_item[b].get("_per_item_unclosed_think", [])[:sample_cap]
                        if tr:
                            reused_summary["math500_truncation_rate"] = round(sum(1 for x in tr if x) / len(tr), 4)
                        if ut:
                            reused_summary["math500_unclosed_think_rate"] = round(sum(1 for x in ut if x) / len(ut), 4)
                if can_reuse:
                    print(
                        f"  [{label} Depth Ablation] Reusing main R={r} predictions on matched "
                        f"[:{sample_cap}] slice for {ablation_benches}: {reused_summary}",
                        flush=True,
                    )
                    out["reused_full_depth_from_main"] = True
                    out["by_depth"][f"R={r}"] = reused_summary
                    continue

            print(f"  [{label} Depth Ablation] Forced R={r} on {ablation_benches} (max_samples={sample_cap})...", flush=True)
            model.config.num_loops = int(r)
            backend = UnifiedEvalBackend(model, tokenizer, is_looped=True, device=device)
            res = run_all_qwen3_benchmarks(
                backend,
                benchmarks=ablation_benches,
                max_samples=sample_cap,
                gen_batch_size=args.gen_batch_size,
                mc_batch_size=args.mc_batch_size,
                math500_max_new_tokens=args.math500_max_new_tokens,
                gsm8k_max_new_tokens=args.gsm8k_max_new_tokens,
                smoke_test=args.smoke_test,
            )
            out["by_depth"][f"R={r}"] = res["summary"]
    finally:
        model.config.num_loops = orig_loops
        model.config.csa2_mode = prev_mode
    return out


def _print_comparison_table(report: Dict[str, Any]) -> None:
    models_data = report.get("models") or {}
    model_names = list(models_data.keys())
    if not model_names:
        return
    metric_keys = [
        ("MMLU-Redux-2.0", "mmlu_redux_acc"),
        ("GPQA-Diamond", "gpqa_diamond_acc"),
        ("GSM8K", "gsm8k_acc"),
        ("MATH-500", "math500_acc"),
        ("IFEval (Prompt Strict)", "ifeval_prompt_strict"),
        ("IFEval (Inst Strict)", "ifeval_inst_strict"),
        ("HumanEval (pass@1)", "humaneval_pass1"),
        ("MBPP (pass@1)", "mbpp_pass1"),
        ("BFCL v3 (AST Overall)", "bfcl_overall_acc"),
    ]
    print("\n================ PHASE 6 3-MODEL BENCHMARK SUMMARY ================", flush=True)
    header = f"| {'Benchmark':<24} | " + " | ".join(f"{m:<23}" for m in model_names) + " |"
    sep = "|" + "-" * 26 + "|" + "|".join("-" * 25 for _ in model_names) + "|"
    print(header, flush=True)
    print(sep, flush=True)
    for label, k in metric_keys:
        vals: List[str] = []
        for m in model_names:
            summ = (models_data[m].get("benchmarks") or {}).get("summary") or {}
            v = summ.get(k)
            vals.append(f"{v * 100.0:6.2f}%" if isinstance(v, (int, float)) else "   N/A ")
        print(f"| {label:<24} | " + " | ".join(f"{v:<23}" for v in vals) + " |", flush=True)
    print("===================================================================\n", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 6 Full Qwen3-0.6B Benchmark & Architecture Evaluation Suite (3-way comparison)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen3_0.6b_official", "branch_a_chat_reasoning", "branch_b_agentic_code"],
        choices=[
            "qwen3_0.6b_official",
            "branch_a_chat_reasoning",
            "branch_b_agentic_code",
            "soup_ab_generalist",
            "grpo_final",
            "dense_r1_control",
        ],
        help="Which models to evaluate (default: all 3).",
    )
    parser.add_argument("--official-model-id", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--base-model-id", type=str, default=os.environ.get("QWEN3_MODEL_ID", "Qwen/Qwen3-0.6B-Base"))
    parser.add_argument(
        "--branch-a-ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage3/stage3b_chat_reasoning.pt"),
    )
    parser.add_argument(
        "--branch-b-ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage3/stage3b_agentic_code.pt"),
    )
    parser.add_argument(
        "--soup-ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage3/stage3b_soup_ab.pt"),
    )
    parser.add_argument(
        "--grpo-ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage3/stage4_grpo_calibrated.pt"),
    )
    parser.add_argument(
        "--dense-ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage3/stage3b_dense_r1_control.pt"),
    )
    # Legacy alias kept for compatibility if invoked manually with `--checkpoint`
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--pretrain-val-bin", type=Path, default=Path("data/shards_scale/val_shard_0000.bin"))
    parser.add_argument(
        "--sft-branch-a-val-bin",
        type=Path,
        default=Path("data/sft_branch_a_chat_reasoning/sft_val_shard_0000.bin"),
    )
    parser.add_argument(
        "--sft-branch-a-val-meta",
        type=Path,
        default=Path("data/sft_branch_a_chat_reasoning/sft_val_shard_0000.meta.json"),
    )
    parser.add_argument(
        "--sft-branch-b-val-bin",
        type=Path,
        default=Path("data/sft_branch_b_agentic_code/sft_val_shard_0000.bin"),
    )
    parser.add_argument(
        "--sft-branch-b-val-meta",
        type=Path,
        default=Path("data/sft_branch_b_agentic_code/sft_val_shard_0000.meta.json"),
    )
    parser.add_argument("--output-json", type=Path, default=Path("logs/phase6_final_eval.json"))
    parser.add_argument("--benchmarks", nargs="+", default=list(ALL_BENCHMARK_NAMES), choices=list(ALL_BENCHMARK_NAMES))
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap per benchmark (for fast/smoke runs).")
    parser.add_argument("--gen-batch-size", type=int, default=32)
    parser.add_argument("--mc-batch-size", type=int, default=32)
    parser.add_argument("--fp8", action="store_true", default=False)
    parser.add_argument("--fp4-group-size", type=int, default=16)
    parser.add_argument("--pretrain-seq-len", type=int, default=8192)
    parser.add_argument("--pretrain-micro-batch", type=int, default=1)
    parser.add_argument("--pretrain-eval-batches", type=int, default=8)
    parser.add_argument("--sft-seq-len", type=int, default=8192)
    parser.add_argument("--sft-micro-batch", type=int, default=1)
    parser.add_argument("--sft-eval-batches", type=int, default=8)
    parser.add_argument("--niah-lengths", nargs="+", type=int, default=[8192, 16384])
    parser.add_argument("--niah-depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--max-new-tokens-chat", type=int, default=220)
    parser.add_argument("--max-new-tokens-reasoning", type=int, default=384)
    parser.add_argument("--math500-max-new-tokens", type=int, default=3072)
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=1024)
    parser.add_argument("--early-exit-q", type=float, default=0.7)
    parser.add_argument("--smoke-test", action="store_true", help="Fast end-to-end smoke test (2 samples/benchmark).")
    parser.add_argument(
        "--init-from-config",
        action="store_true",
        help="Allow tiny/random init for looped model if checkpoint is absent (CPU smoke tests only).",
    )
    parser.add_argument("--skip-niah", action="store_true")
    parser.add_argument("--skip-arch-eval", action="store_true")
    parser.add_argument("--skip-benchmarks", action="store_true")
    parser.add_argument("--skip-qualitative", action="store_true")
    parser.add_argument("--skip-depth-ablation", action="store_true")
    parser.add_argument(
        "--depth-ablation-samples",
        type=int,
        default=200,
        help="Matched slice cap per benchmark for forced R=1/2/3 reasoning ablation (GPQA=198 full, GSM8K/MATH-500=200).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t_global = time.perf_counter()
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if args.checkpoint is not None:
        args.branch_a_ckpt = args.checkpoint

    print(
        f"=== Phase 6 Full Qwen3-0.6B Benchmark & Architecture Suite ===\n"
        f"  device={device}, gpu={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}\n"
        f"  models={args.models}\n"
        f"  benchmarks={args.benchmarks}\n"
        f"  smoke_test={args.smoke_test}, max_samples={args.max_samples}\n"
        f"  output_json={args.output_json}",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    report: Dict[str, Any] = {
        "started_at_utc": _now_utc(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "smoke_test": bool(args.smoke_test),
        "models_requested": list(args.models),
        "benchmarks_requested": list(args.benchmarks),
        "models": {},
        "comparison_summary": {},
    }

    for model_key in args.models:
        t_m = time.perf_counter()
        print(f"\n==================== EVALUATING: {model_key} ====================", flush=True)
        model_entry: Dict[str, Any] = {"model_key": model_key}

        if model_key == "qwen3_0.6b_official":
            tokenizer = AutoTokenizer.from_pretrained(args.official_model_id)
            tokenizer.padding_side = "left"
            hf_model = AutoModelForCausalLM.from_pretrained(
                args.official_model_id,
                torch_dtype=torch.bfloat16,
            ).to(device=device)
            hf_model.eval()
            model_entry["model_id"] = args.official_model_id
            model_entry["is_looped"] = False

            if not args.skip_benchmarks:
                backend = UnifiedEvalBackend(hf_model, tokenizer, is_looped=False, device=device)
                model_entry["benchmarks"] = run_all_qwen3_benchmarks(
                    backend,
                    benchmarks=args.benchmarks,
                    max_samples=args.max_samples,
                    gen_batch_size=args.gen_batch_size,
                    mc_batch_size=args.mc_batch_size,
                    math500_max_new_tokens=args.math500_max_new_tokens,
                    gsm8k_max_new_tokens=args.gsm8k_max_new_tokens,
                    smoke_test=args.smoke_test,
                )

            if not args.skip_qualitative:
                model_entry["qualitative_chatml_generations"] = run_qualitative_suite(
                    hf_model,
                    tokenizer,
                    is_looped=False,
                    fp4_group_size=args.fp4_group_size,
                    max_new_tokens_chat=args.max_new_tokens_chat,
                    max_new_tokens_reasoning=args.max_new_tokens_reasoning,
                    device=device,
                    smoke_test=args.smoke_test,
                )

            del hf_model
        else:
            if model_key == "branch_a_chat_reasoning":
                ckpt_path = args.branch_a_ckpt
            elif model_key == "branch_b_agentic_code":
                ckpt_path = args.branch_b_ckpt
            elif model_key == "soup_ab_generalist":
                ckpt_path = args.soup_ckpt
            elif model_key == "grpo_final":
                ckpt_path = args.grpo_ckpt
            elif model_key == "dense_r1_control":
                ckpt_path = args.dense_ckpt
            else:
                raise ValueError(f"Unknown model_key: {model_key}")
            is_dense_control = model_key == "dense_r1_control"
            tokenizer = AutoTokenizer.from_pretrained(args.base_model_id)
            tokenizer.padding_side = "left"

            if not ckpt_path.exists() and not args.init_from_config:
                raise FileNotFoundError(
                    f"Checkpoint for {model_key} not found at {ckpt_path}. "
                    "Pass `--init-from-config` for synthetic CPU smoke testing."
                )

            cfg_overrides = (
                {
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 6,
                    "num_prelude_layers": 2,
                    "num_core_layers": 2,
                    "num_coda_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 32,
                    "engram_table_size": 1009,
                    "engram_head_dim": 16,
                    "engram_num_heads": 2,
                    "csa2_indexer_dim": 16,
                    "csa2_top_k": 32,
                    "csa2_local_window": 16,
                    "csa2_fp4_group_size": 16,
                }
                if (not ckpt_path.exists() and args.init_from_config)
                else None
            )

            model, ckpt_meta = load_stage_checkpoint_smart(
                ckpt_path if ckpt_path.exists() else None,
                model_id=args.base_model_id,
                device=device,
                is_distributed=False,
                rank=0,
                use_fp8=bool(args.fp8),
                fp8_format="HYBRID",
                init_from_config=bool(args.init_from_config and not ckpt_path.exists()),
                config_overrides=cfg_overrides,
                enable_indexers=not is_dense_control,
            )
            if is_dense_control:
                model.config.csa2_mode = "dense"
            else:
                enable_csa2_indexers(model)
                model.config.csa2_mode = "sparse_fp4"
                model.config.csa2_fp4_group_size = int(args.fp4_group_size)
            model.eval()

            model_entry["checkpoint"] = str(ckpt_path)
            model_entry["checkpoint_source"] = ckpt_meta.get("source")
            model_entry["checkpoint_global_step"] = ckpt_meta.get("global_step")
            model_entry["model_config"] = model.config.to_dict()
            model_entry["fp8_enabled"] = bool(model.fp8_enabled)
            model_entry["is_looped"] = not is_dense_control

            if not args.skip_arch_eval and not is_dense_control:
                model_entry["architecture_evaluation"] = run_architecture_eval_for_looped_model(
                    model, tokenizer, args, label=model_key, device=device
                )

            main_per_item: Optional[Dict[str, Dict[str, List[bool]]]] = None
            if not args.skip_benchmarks:
                model.config.csa2_mode = "dense" if is_dense_control else "sparse_fp4"
                backend = UnifiedEvalBackend(model, tokenizer, is_looped=True, device=device)
                bench_res = run_all_qwen3_benchmarks(
                    backend,
                    benchmarks=args.benchmarks,
                    max_samples=args.max_samples,
                    gen_batch_size=args.gen_batch_size,
                    mc_batch_size=args.mc_batch_size,
                    math500_max_new_tokens=args.math500_max_new_tokens,
                    gsm8k_max_new_tokens=args.gsm8k_max_new_tokens,
                    smoke_test=args.smoke_test,
                    keep_per_item=True,
                )
                main_per_item = bench_res.pop("_per_item", None)
                model_entry["benchmarks"] = bench_res
                # Incremental checkpoint before depth ablation so main benchmark scores are never lost
                report["models"][model_key] = model_entry
                report["comparison_summary"][model_key] = bench_res.get("summary", {})
                report["updated_at_utc"] = _now_utc()
                _atomic_write_json(args.output_json, report)

            if not args.skip_benchmarks and not args.skip_depth_ablation and not is_dense_control:
                model_entry["depth_ablation"] = run_depth_ablation_for_looped_model(
                    model, tokenizer, args, label=model_key, device=device, main_per_item=main_per_item
                )
                report["models"][model_key] = model_entry
                report["updated_at_utc"] = _now_utc()
                _atomic_write_json(args.output_json, report)

            if not args.skip_qualitative:
                model_entry["qualitative_chatml_generations"] = run_qualitative_suite(
                    model,
                    tokenizer,
                    is_looped=True,
                    fp4_group_size=args.fp4_group_size,
                    max_new_tokens_chat=args.max_new_tokens_chat,
                    max_new_tokens_reasoning=args.max_new_tokens_reasoning,
                    device=device,
                    smoke_test=args.smoke_test,
                )

            del model

        model_entry["elapsed_sec"] = round(time.perf_counter() - t_m, 2)
        report["models"][model_key] = model_entry
        report["comparison_summary"][model_key] = (model_entry.get("benchmarks") or {}).get("summary", {})
        report["updated_at_utc"] = _now_utc()
        report["total_elapsed_sec"] = round(time.perf_counter() - t_global, 2)
        _atomic_write_json(args.output_json, report)

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["finished_at_utc"] = _now_utc()
    report["total_elapsed_sec"] = round(time.perf_counter() - t_global, 2)
    _atomic_write_json(args.output_json, report)
    _print_comparison_table(report)
    print(f"Saved Phase 6 full 3-model evaluation -> {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
