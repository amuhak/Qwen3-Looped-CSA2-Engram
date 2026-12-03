#!/usr/bin/env python3
"""Bonus Experiment B: FP32-Master Dr. GRPO + Ouro Stage II Exit-Gate Calibration.

Implements post-SFT RLVR + adaptive early-exit calibration for `Qwen3LoopedCSAEngram`:
  Stage 4A — FP32-Master Dr. GRPO (Done Right GRPO, fixed depth R=3, sparse_fp4):
    - Mandatory FP32 master weights (`FP32MasterAdamW`) so low RL LRs (2e-6..5e-6) NEVER hit BF16 ULP underflow.
    - Fixed depth `R=3` (`q_threshold=1.0`) for all rollouts and log-prob updates.
    - Freezes BOTH `exit_gate.*` and `*.csa2_indexer.*` (and `engram_table.*` by default) during GRPO.
    - Uses `FastLoopedDecoder` (Static-Cache + Sparse-Gather + optional CUDA Graphs) for fast batched rollouts.
    - Unbiased Dr. GRPO objective: group-centered advantages `A_i = r_i - mean(r)` (NO std division) +
      constant-denominator token normalization `sum(...) / (G * max_new_tokens)` (NO length-bloat bias) +
      asymmetric DAPO clip (`eps_low=0.2, eps_high=0.28`) + Schulman k3 KL penalty against frozen `ref_model`.
    - 0.6B-scale reward shaping on decontaminated verifiable math prompts:
        +1.00 exact gold-answer match (`math_answers_equal`)
        +0.15 clean format (`<think>...</think>` closed + `\boxed{...}` + clean `<|im_end|>` stop)
        -0.15 unclosed `<think>` / max-token truncation penalty
        -0.25 8-gram repetition loop penalty

  Stage 4B — Ouro Stage II Exit-Gate Calibration (~2-3 minutes):
    - Freezes ENTIRE backbone, embeddings, Engram, CSA2 indexers, and `alpha_mix`.
    - Unfreezes ONLY `model.exit_gate` (1,025 params).
    - Computes detached per-token per-loop cross-entropy losses `L^(0), L^(1), L^(2)` under `sparse_fp4` and
      trains `exit_gate` against detached per-loop loss improvement `I_rem^(r) = max(0, L^(r) - min_{j>r} L^(j))`
      so easy tokens exit early at R=1-2 while hard reasoning tokens keep R=3!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import signal
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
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
from fast_inference import FastLoopedDecoder  # noqa: E402
from looped_qwen3 import Qwen3LoopedCSAEngram  # noqa: E402
from looped_qwen3.csa2 import CSA2LoopCache, enable_csa2_indexers  # noqa: E402
from looped_qwen3.data import DeterministicMemmapLoader  # noqa: E402
from looped_qwen3.engram import compute_doc_ids_from_position_ids  # noqa: E402
from looped_qwen3.model import _build_4d_causal_attention_mask  # noqa: E402
from train_stage3_fp4_and_sft import (  # noqa: E402
    FP32MasterAdamW,
    _inspect_special_token_embeddings,
    _open_sft_loader,
    _run_post_sft_stop_token_gate,
    load_stage_checkpoint_smart,
)


class GracefulKiller:
    def __init__(self) -> None:
        self.stop_requested = False
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGINT, self._handle)

    def _handle(self, signum: int, _frame: Any) -> None:
        self.stop_requested = True
        print(f"\n[SIGTERM/SIGINT] Received signal {signum}; will finish step and save checkpoint.", flush=True)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _init_dist() -> Tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        return True, dist.get_rank(), world_size, local_rank, torch.device("cuda", local_rank)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    return False, 0, 1, 0, device


# ---------------------------------------------------------------------------
# 1. Verifiable Math Reward Shaping (0.6B-Scale, Hack-Proof)
# ---------------------------------------------------------------------------

def _is_repetitive(token_ids: Sequence[int], n: int = 8, min_len: int = 96, max_repeat_count: int = 12) -> bool:
    """High-threshold safety fuse for severe degeneration loops (avoids penalizing legitimate math steps)."""
    if len(token_ids) < min_len:
        return False
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    if not ngrams:
        return False
    top_count = Counter(ngrams).most_common(1)[0][1]
    return top_count >= max_repeat_count


def score_math_rollout(
    gen_ids: Sequence[int],
    gold_answer: str,
    *,
    tokenizer: Any,
    im_end_id: int,
    stop_ids: Sequence[int],
    max_new_tokens: int = 2048,
    overlong_buffer: int = 512,
    overlong_penalty: float = 0.5,
    format_bonus: float = 0.0,
    trunc_penalty: float = 0.0,
    repeat_penalty: float = 0.25,
) -> Dict[str, Any]:
    """Opus-revised 0.6B RLVR reward: pure binary correctness + DAPO soft overlong penalty + repetition fuse."""
    stop_set = set(stop_ids)
    stopped_cleanly = bool(gen_ids) and (int(gen_ids[-1]) in stop_set)
    stopped_im_end = bool(gen_ids) and (int(gen_ids[-1]) == int(im_end_id))

    content_ids = list(gen_ids[:-1]) if stopped_cleanly else list(gen_ids)
    raw_text = tokenizer.decode(content_ids, skip_special_tokens=False)
    visible, had_open, had_close = strip_think_block(raw_text)

    candidate = visible if visible else raw_text
    boxed = extract_last_boxed(candidate)
    pred = boxed if boxed is not None else extract_gsm8k_answer(candidate)
    correct = math_answers_equal(pred, gold_answer)

    clean_format = bool(had_open and had_close and (boxed is not None) and stopped_im_end and len(visible.strip()) > 0)
    unclosed_or_trunc = (not stopped_cleanly) or (had_open and not had_close)
    repetitive = _is_repetitive(content_ids)

    # Pure binary correctness
    reward = 1.0 if correct else 0.0

    # DAPO-style soft overlong penalty ramping smoothly over [max_new_tokens - overlong_buffer, max_new_tokens]
    cur_len = len(gen_ids)
    soft_start = max(1, int(max_new_tokens) - int(overlong_buffer))
    if overlong_penalty > 0.0 and overlong_buffer > 0 and cur_len > soft_start:
        frac = min(1.0, float(cur_len - soft_start) / float(overlong_buffer))
        reward -= float(overlong_penalty) * frac

    if format_bonus > 0.0 and clean_format:
        reward += float(format_bonus)
    if trunc_penalty > 0.0 and unclosed_or_trunc:
        reward -= float(trunc_penalty)
    if repeat_penalty > 0.0 and repetitive:
        reward -= float(repeat_penalty)

    return {
        "reward": float(reward),
        "correct": bool(correct),
        "clean_format": bool(clean_format),
        "stopped_im_end": bool(stopped_im_end),
        "truncated": not stopped_cleanly,
        "unclosed_think": bool(had_open and not had_close),
        "repetitive": bool(repetitive),
        "gen_len": cur_len,
    }


# ---------------------------------------------------------------------------
# 2. Exact Fixed-Depth R=3 Completion Log-Probs (Memory-Efficient Chunked CE)
# ---------------------------------------------------------------------------

def forward_final_loop_coda_hidden(
    model: Qwen3LoopedCSAEngram,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    num_loops: Optional[int] = None,
) -> torch.Tensor:
    """Exact fixed-depth `R`-loop forward returning post-norm Coda hidden states `[B, L, H]`.

    Matches `model.forward(..., q_threshold=1.0)` identically while skipping `exit_gate`
    (which is frozen during GRPO) and never materializing `[B, L, V]` logits.
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    R = int(model.config.num_loops if num_loops is None else num_loops)

    hidden_states = model.embed_tokens(input_ids)
    position_embeddings = model.rotary_emb(hidden_states, position_ids)
    causal_mask = _build_4d_causal_attention_mask(
        attention_mask=attention_mask,
        seq_len=seq_len,
        dtype=hidden_states.dtype,
        device=device,
    )

    engram_doc_ids = (
        compute_doc_ids_from_position_ids(position_ids)
        if (model.engram_table is not None or model.engram_gates is not None)
        else None
    )
    engram_vec = (
        model.engram_table.fetch(input_ids, position_ids=position_ids) if model.engram_table is not None else None
    )
    engram_precomputed_kv = (
        {gk: gate.precompute_kv(engram_vec) for gk, gate in model.engram_gates.items()}
        if (model.engram_gates is not None and engram_vec is not None)
        else None
    )

    for layer in model.prelude:
        hidden_states = layer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            causal_mask=causal_mask,
            padding_mask=attention_mask,
        )

    h_anchor = hidden_states
    csa2_cache = CSA2LoopCache() if model.config.csa2_mode != "dense" else None
    engram_alphas: List[torch.Tensor] = []

    h = hidden_states
    for r in range(R):
        if r > 0:
            mix = torch.sigmoid(model.alpha_mix).to(dtype=h.dtype)
            h = (1.0 - mix) * h + mix * h_anchor
        h = model._run_core_pass(
            hidden_states=h,
            engram_vec=engram_vec,
            position_embeddings=position_embeddings,
            causal_mask=causal_mask,
            padding_mask=attention_mask,
            loop_idx=r,
            num_loops=R,
            csa2_cache=csa2_cache,
            engram_alphas=engram_alphas,
            indexer_kl_losses=None,
            engram_doc_ids=engram_doc_ids,
            engram_precomputed_kv=engram_precomputed_kv,
        )

    return model._run_coda(h, position_embeddings, causal_mask, attention_mask)


def compute_completion_token_logprobs(
    model: Qwen3LoopedCSAEngram,
    input_ids: torch.Tensor,  # [B, L]
    attention_mask: torch.Tensor,  # [B, L]
    position_ids: torch.Tensor,  # [B, L]
    comp_mask: torch.Tensor,  # [B, L-1] bool: True on completion targets (shifted by 1)
    *,
    num_loops: int = 3,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Compute exact per-token log-probabilities `[B, L-1]` on completion positions without `[B, L, V]` OOM."""
    coda_h = forward_final_loop_coda_hidden(
        model, input_ids, attention_mask, position_ids, num_loops=num_loops
    )
    bsz, seq_len, hidden = coda_h.shape
    t_len = seq_len - 1
    shift_h = coda_h[:, :-1, :].reshape(-1, hidden)  # [B*(L-1), H]
    shift_targets = input_ids[:, 1:].reshape(-1)  # [B*(L-1)]
    flat_mask = comp_mask.reshape(-1)  # [B*(L-1)]

    # Compute logits + log_softmax ONLY for active completion positions (massive memory & FLOP savings!)
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    logp_flat = torch.zeros((bsz * t_len,), dtype=torch.float32, device=input_ids.device)
    if active_idx.numel() == 0:
        return logp_flat.view(bsz, t_len)

    active_h = shift_h.index_select(0, active_idx)
    active_t = shift_targets.index_select(0, active_idx)

    pieces: List[torch.Tensor] = []
    lm_w = model.lm_head.weight
    for s0 in range(0, active_h.shape[0], chunk_tokens):
        s1 = min(active_h.shape[0], s0 + chunk_tokens)
        logits_chunk = F.linear(active_h[s0:s1], lm_w).float()
        # -cross_entropy == exact log_softmax(logits)[target]
        lp_chunk = -F.cross_entropy(logits_chunk, active_t[s0:s1], reduction="none")
        pieces.append(lp_chunk)

    active_logp = torch.cat(pieces, dim=0)
    logp_flat = logp_flat.scatter(0, active_idx, active_logp)
    return logp_flat.view(bsz, t_len)


def build_rollout_batch_tensors(
    prompt_ids_list: Sequence[Sequence[int]],
    gen_ids_list: Sequence[Sequence[int]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `(prompt + completion)` sequences right-padded (clean position_ids 0..N-1) with exact `comp_mask`."""
    bsz = len(prompt_ids_list)
    full_seqs: List[List[int]] = []
    prompt_lens: List[int] = []
    comp_lens: List[int] = []
    for p, g in zip(prompt_ids_list, gen_ids_list):
        # Ensure at least 1 completion token so batch is well-formed
        g_use = list(g) if len(g) > 0 else [pad_token_id]
        full_seqs.append(list(p) + g_use)
        prompt_lens.append(len(p))
        comp_lens.append(len(g))

    max_len = max(len(s) for s in full_seqs)
    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    position_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    comp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool, device=device)

    for b, seq in enumerate(full_seqs):
        n = len(seq)
        input_ids[b, :n] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[b, :n] = 1
        position_ids[b, :n] = torch.arange(n, dtype=torch.long, device=device)
        # Position t predicts token t+1. First completion token is at index `p_len`, predicted from `p_len - 1`.
        p_len = prompt_lens[b]
        c_len = comp_lens[b]
        if c_len > 0 and p_len >= 1:
            comp_mask[b, p_len - 1 : p_len - 1 + c_len] = True

    return input_ids, attention_mask, position_ids, comp_mask


# ---------------------------------------------------------------------------
# 3. Stage 4A: FP32-Master Dr. GRPO Trainer
# ---------------------------------------------------------------------------

def _load_prompts_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _format_grpo_prompt(problem: str) -> str:
    return format_chatml_prompt(
        [
            (
                "user",
                "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n"
                + problem.strip(),
            )
        ]
    )


@torch.no_grad()
def evaluate_grpo_val(
    model: Qwen3LoopedCSAEngram,
    val_items: Sequence[Dict[str, Any]],
    *,
    tokenizer: Any,
    pad_token_id: int,
    im_end_id: int,
    stop_ids: Sequence[int],
    max_new_tokens: int,
    batch_size: int,
    compile_rollout: bool,
    device: torch.device,
    decoder: Optional[FastLoopedDecoder] = None,
    cache_len_align: int = 512,
    overlong_buffer: int = 512,
    overlong_penalty: float = 0.0,
    repeat_penalty: float = 0.0,
) -> Dict[str, Any]:
    """Greedy validation accuracy & format metrics on held-out decontaminated RL prompts."""
    was_training = model.training
    model.eval()
    owns_decoder = decoder is None
    dec = (
        FastLoopedDecoder(model, pad_token_id=pad_token_id, compile_decode=compile_rollout, use_sparse_gather=True)
        if owns_decoder
        else decoder
    )
    assert dec is not None

    correct = 0
    clean_fmt = 0
    trunc = 0
    rep = 0
    rew_sum = 0.0
    len_sum = 0

    try:
        for s0 in range(0, len(val_items), batch_size):
            chunk = val_items[s0 : s0 + batch_size]
            p_ids = [tokenizer.encode(_format_grpo_prompt(it["problem"]), add_special_tokens=False) for it in chunk]
            outs = dec.generate_batch(
                p_ids,
                max_new_tokens=max_new_tokens,
                stop_token_ids=stop_ids,
                device=device,
                temperature=0.0,
                cache_len_align=cache_len_align,
            )
            for it, g_ids in zip(chunk, outs):
                sc = score_math_rollout(
                    g_ids,
                    it["gold"],
                    tokenizer=tokenizer,
                    im_end_id=im_end_id,
                    stop_ids=stop_ids,
                    max_new_tokens=max_new_tokens,
                    overlong_buffer=overlong_buffer,
                    overlong_penalty=overlong_penalty,
                    repeat_penalty=repeat_penalty,
                )
                correct += int(sc["correct"])
                clean_fmt += int(sc["clean_format"])
                trunc += int(sc["truncated"])
                rep += int(sc["repetitive"])
                rew_sum += sc["reward"]
                len_sum += sc["gen_len"]
    finally:
        if owns_decoder and compile_rollout:
            torch._dynamo.reset()
        if was_training:
            model.train()

    n = max(1, len(val_items))
    return {
        "n": len(val_items),
        "accuracy": round(correct / n, 4),
        "clean_format_rate": round(clean_fmt / n, 4),
        "truncation_rate": round(trunc / n, 4),
        "repetition_rate": round(rep / n, 4),
        "mean_reward": round(rew_sum / n, 4),
        "avg_gen_len": round(len_sum / n, 1),
    }


def _save_stage4_ckpt(
    path: Path,
    model: Qwen3LoopedCSAEngram,
    global_step: int,
    extra_meta: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"model_state_dict": sd, "global_step": int(global_step), "extra_meta": extra_meta}, tmp)
    tmp.replace(path)


def run_dr_grpo(
    model: Qwen3LoopedCSAEngram,
    *,
    tokenizer: Any,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    is_distributed: bool,
    device: torch.device,
    killer: GracefulKiller,
) -> Dict[str, Any]:
    """Run FP32-Master Dr. GRPO with fixed R=3, sparse_fp4, frozen exit_gate & csa2_indexer."""
    t0 = time.perf_counter()
    pad_token_id, stop_ids = get_stop_token_ids(tokenizer)
    im_end_enc = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    im_end_id = int(im_end_enc[0]) if len(im_end_enc) == 1 else 151645

    model.config.csa2_mode = args.csa2_mode
    model.config.num_loops = int(args.num_loops)

    # Build frozen reference policy snapshot on GPU (~2.1 GB in BF16 on 141 GB H200!)
    ref_model: Optional[Qwen3LoopedCSAEngram] = None
    if args.kl_beta > 0.0:
        import copy

        ref_model = copy.deepcopy(model).to(device=device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    # Freeze exit_gate, csa2_indexer, (by default) engram_table, and optionally the entire shared core (Loop 0 / prelude / coda / embed)
    frozen_counts = {"exit_gate": 0, "csa2_indexer": 0, "engram_table": 0, "shared_core": 0}
    trainable_params = 0
    _loop_res_hooks: List[Any] = []
    if getattr(args, "freeze_shared_core", False):
        _LOOP_GT0_SUBSTRINGS = (
            "_loop_lora.",
            ".extra_input_layernorms.",
            ".extra_post_attention_layernorms.",
            ".loop_res_scale_attn",
            ".loop_res_scale_mlp",
            ".local_kv_gate",
        )
        for name, p in model.named_parameters():
            is_loop_gt0 = (name == "alpha_mix") or any(s in name for s in _LOOP_GT0_SUBSTRINGS)
            if is_loop_gt0:
                p.requires_grad_(True)
                if ".loop_res_scale_attn" in name or ".loop_res_scale_mlp" in name:
                    # Keep Loop-0 residual scale strictly invariant so R=1 forward pass is bit-exact frozen!
                    _loop_res_hooks.append(
                        p.register_hook(lambda g: torch.cat([torch.zeros_like(g[:1]), g[1:]], dim=0))
                    )
                    trainable_params += max(0, p.numel() - 1)
                    frozen_counts["shared_core"] += 1
                else:
                    trainable_params += p.numel()
            else:
                p.requires_grad_(False)
                if name.startswith("exit_gate."):
                    frozen_counts["exit_gate"] += p.numel()
                elif ".csa2_indexer." in name:
                    frozen_counts["csa2_indexer"] += p.numel()
                elif name.startswith("engram_table."):
                    frozen_counts["engram_table"] += p.numel()
                else:
                    frozen_counts["shared_core"] += p.numel()
        if trainable_params <= 0:
            raise RuntimeError("--freeze-shared-core requested but 0 Loop r>=1 Depth-V2 parameters were found!")
    else:
        for name, p in model.named_parameters():
            if name.startswith("exit_gate."):
                p.requires_grad_(False)
                frozen_counts["exit_gate"] += p.numel()
            elif ".csa2_indexer." in name:
                p.requires_grad_(False)
                frozen_counts["csa2_indexer"] += p.numel()
            elif args.freeze_engram_table and name.startswith("engram_table."):
                p.requires_grad_(False)
                frozen_counts["engram_table"] += p.numel()
            else:
                p.requires_grad_(True)
                trainable_params += p.numel()

    # Mandatory FP32 master weights optimizer with decoupled Depth-V2 LR (zero BF16 ULP underflow at low RL LR!)
    dv2_lr_mult = float(args.depth_v2_lr_mult)
    optimizer = FP32MasterAdamW(
        list(model.named_parameters()),
        lr=float(args.grpo_lr),
        weight_decay=float(args.weight_decay),
        device=device,
        special_token_lr_mult=1.0,
        depth_v2_lr_mult=dv2_lr_mult,
    )
    dv2_param_count = int(getattr(optimizer, "depth_v2_param_count", 0))
    if rank == 0:
        print(
            f"=== Stage 4A: FP32-Master Dr. GRPO ===\n"
            f"  base_ckpt={args.base_ckpt}\n"
            f"  trainable_params={trainable_params:,} (depth_v2_params={dv2_param_count:,}) | frozen={frozen_counts}\n"
            f"  steps={args.grpo_steps}, prompts_per_rank={args.prompts_per_rank}, G={args.group_size}, "
            f"max_new_tokens={args.max_new_tokens}, backbone_lr={args.grpo_lr:.2e}, "
            f"depth_v2_lr={float(args.grpo_lr) * dv2_lr_mult:.2e} ({dv2_lr_mult:.1f}x), kl_beta={args.kl_beta}, "
            f"filter_r1_max_pass={args.filter_r1_max_pass}, concise_correct_bonus={args.concise_correct_bonus}",
            flush=True,
        )
    warmup = max(1, min(10, args.grpo_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup + 1) / float(max(1, args.grpo_steps - warmup)))
        return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer.opt, lr_lambda=_lr_lambda)

    train_items = _load_prompts_jsonl(args.train_prompts)
    val_items = _load_prompts_jsonl(args.val_prompts)[: args.val_eval_size]
    rng = random.Random(args.seed + rank * 1009)
    rng.shuffle(train_items)

    # Fast Static-Cache + Sparse-Gather (+ optional CUDA-Graph) rollout decoder
    rollout_cache_align = int(args.rollout_cache_align) if args.compile_rollouts else 64
    rollout_decoder = FastLoopedDecoder(
        model,
        pad_token_id=pad_token_id,
        compile_decode=bool(args.compile_rollouts),
        use_sparse_gather=True,
    )
    rollout_bsz = int(args.prompts_per_rank) * int(args.group_size)

    # Step-0 baseline validation (reuses compiled rollout_decoder at exact same batch size when possible!)
    step0_val: Optional[Dict[str, Any]] = None
    if rank == 0 and val_items and not args.skip_val_eval:
        val_bsz = rollout_bsz if (args.compile_rollouts and len(val_items) >= rollout_bsz) else min(32, len(val_items))
        step0_val = evaluate_grpo_val(
            model,
            val_items,
            tokenizer=tokenizer,
            pad_token_id=pad_token_id,
            im_end_id=im_end_id,
            stop_ids=stop_ids,
            max_new_tokens=args.max_new_tokens,
            batch_size=val_bsz,
            compile_rollout=bool(args.compile_rollouts),
            device=device,
            decoder=rollout_decoder,
            cache_len_align=rollout_cache_align,
            overlong_buffer=args.overlong_buffer,
            overlong_penalty=args.overlong_penalty,
            repeat_penalty=args.repeat_penalty,
        )
        print(f"  [Step 0 Val] {json.dumps(step0_val)}", flush=True)

    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(True)

    history: List[Dict[str, Any]] = []
    cursor = 0
    best_val_acc = step0_val["accuracy"] if step0_val is not None else -1.0

    for step in range(1, args.grpo_steps + 1):
        if killer.stop_requested:
            break
        t_step = time.perf_counter()

        # 1. Sample `prompts_per_rank` prompts (optionally screened by frozen detached R=1 filter: keep R=1 pass@k <= threshold)
        batch_items: List[Dict[str, Any]] = []
        r1_filter_screened = 0
        r1_filter_rejected = 0
        if float(args.filter_r1_max_pass) >= 0.0 and int(args.num_loops) >= 2:
            # Draw candidate pool (default 2x prompts_per_rank so B_screen == B_rollout for 100% CUDA-Graph reuse!)
            cand_pool: List[Dict[str, Any]] = []
            pool_mult = max(1, int(args.filter_r1_pool_mult))
            pool_size = max(int(args.prompts_per_rank) * pool_mult, int(args.prompts_per_rank))
            for _ in range(pool_size):
                if cursor >= len(train_items):
                    rng.shuffle(train_items)
                    cursor = 0
                cand_pool.append(train_items[cursor])
                cursor += 1

            k_scr = max(1, int(args.filter_r1_samples))
            scr_prompts: List[List[int]] = []
            scr_golds: List[str] = []
            for it in cand_pool:
                p_ids = tokenizer.encode(_format_grpo_prompt(it["problem"]), add_special_tokens=False)
                scr_prompts.extend([p_ids] * k_scr)
                scr_golds.extend([it["gold"]] * k_scr)

            model.eval()
            with torch.no_grad():
                prev_r = int(model.config.num_loops)
                model.config.num_loops = 1
                scr_gens = rollout_decoder.generate_batch(
                    scr_prompts,
                    max_new_tokens=args.max_new_tokens,
                    stop_token_ids=stop_ids,
                    device=device,
                    temperature=float(args.temperature),
                    top_p=float(args.top_p),
                    cache_len_align=rollout_cache_align,
                    return_logprobs=False,
                )
                model.config.num_loops = prev_r

            passed_candidates: List[Dict[str, Any]] = []
            fallback_candidates: List[Tuple[float, Dict[str, Any]]] = []
            for idx_c, it in enumerate(cand_pool):
                r1_filter_screened += 1
                c_gens = scr_gens[idx_c * k_scr : (idx_c + 1) * k_scr]
                c_pass = sum(
                    int(
                        score_math_rollout(
                            g,
                            it["gold"],
                            tokenizer=tokenizer,
                            im_end_id=im_end_id,
                            stop_ids=stop_ids,
                            max_new_tokens=args.max_new_tokens,
                            overlong_buffer=args.overlong_buffer,
                            overlong_penalty=args.overlong_penalty,
                            format_bonus=args.format_bonus,
                            trunc_penalty=args.trunc_penalty,
                            repeat_penalty=args.repeat_penalty,
                        )["correct"]
                    )
                    for g in c_gens
                ) / float(k_scr)
                if c_pass <= float(args.filter_r1_max_pass):
                    passed_candidates.append(it)
                else:
                    r1_filter_rejected += 1
                    fallback_candidates.append((c_pass, it))

            batch_items = passed_candidates[: args.prompts_per_rank]
            if len(batch_items) < args.prompts_per_rank:
                fallback_candidates.sort(key=lambda pair: pair[0])
                for _p, it in fallback_candidates:
                    if len(batch_items) >= args.prompts_per_rank:
                        break
                    batch_items.append(it)
        else:
            for _ in range(args.prompts_per_rank):
                if cursor >= len(train_items):
                    rng.shuffle(train_items)
                    cursor = 0
                batch_items.append(train_items[cursor])
                cursor += 1

        # Expand each prompt by `group_size` (G) — pure on-policy fixed-depth rollouts (NEVER mix R=1 & R=3 baselines!)
        prompt_ids_expanded: List[List[int]] = []
        gold_expanded: List[str] = []
        for it in batch_items:
            p_ids = tokenizer.encode(_format_grpo_prompt(it["problem"]), add_special_tokens=False)
            for _ in range(args.group_size):
                prompt_ids_expanded.append(p_ids)
                gold_expanded.append(it["gold"])

        step_loops = int(args.num_loops)
        if args.sample_depth_probs and int(args.num_loops) >= 3:
            step_loops = rng.choices([1, 2, 3], weights=list(args.sample_depth_probs), k=1)[0]
        model.config.num_loops = step_loops

        # 2. Pure on-policy rollouts at fixed `step_loops` (temperature sampling + exact rollout log-probs for TIS)
        model.eval()
        t_gen = time.perf_counter()
        gen_ids_list, rollout_lp_list = rollout_decoder.generate_batch(
            prompt_ids_expanded,
            max_new_tokens=args.max_new_tokens,
            stop_token_ids=stop_ids,
            device=device,
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            cache_len_align=rollout_cache_align,
            return_logprobs=True,
        )
        gen_sec = time.perf_counter() - t_gen
        rollout_depths = [step_loops] * len(gen_ids_list)

        # 3. Score rollouts & compute unbiased Dr. GRPO group-centered advantages (NO std division!)
        scores = [
            score_math_rollout(
                g_ids,
                gold,
                tokenizer=tokenizer,
                im_end_id=im_end_id,
                stop_ids=stop_ids,
                max_new_tokens=args.max_new_tokens,
                overlong_buffer=args.overlong_buffer,
                overlong_penalty=args.overlong_penalty,
                format_bonus=args.format_bonus,
                trunc_penalty=args.trunc_penalty,
                repeat_penalty=args.repeat_penalty,
            )
            for g_ids, gold in zip(gen_ids_list, gold_expanded)
        ]

        # Optional mild concise-thinking tie-breaker strictly among CORRECT rollouts (never penalizes wrong rollouts!)
        concise_bonus = float(args.concise_correct_bonus)
        if concise_bonus > 0.0:
            for sc in scores:
                if sc["correct"]:
                    len_frac = min(1.0, float(sc["gen_len"]) / float(max(1, args.max_new_tokens)))
                    sc["reward"] = float(sc["reward"]) + concise_bonus * (1.0 - len_frac)

        G = int(args.group_size)
        advantages_list: List[float] = []
        active_groups = 0
        for g_idx in range(args.prompts_per_rank):
            grp_rews = [scores[g_idx * G + j]["reward"] for j in range(G)]
            mean_r = sum(grp_rews) / float(G)
            advs = [r - mean_r for r in grp_rews]
            if any(abs(a) > 1e-6 for a in advs):
                active_groups += 1
            advantages_list.extend(advs)

        # Build padded tensors for log-prob evaluation
        input_ids, attn_mask, pos_ids, comp_mask = build_rollout_batch_tensors(
            prompt_ids_expanded, gen_ids_list, pad_token_id=pad_token_id, device=device
        )
        # Align rollout logprobs into `[N, L-1]` matching `comp_mask` for Truncated Importance Sampling (TIS)
        rollout_logp_all = torch.zeros_like(comp_mask, dtype=torch.float32)
        for b, (p_ids, lp_seq) in enumerate(zip(prompt_ids_expanded, rollout_lp_list)):
            p_len = len(p_ids)
            c_len = len(lp_seq)
            if c_len > 0 and p_len >= 1:
                rollout_logp_all[b, p_len - 1 : p_len - 1 + c_len] = torch.tensor(
                    lp_seq, dtype=torch.float32, device=device
                )

        advantages = torch.tensor(advantages_list, dtype=torch.float32, device=device)  # [N]
        n_rollouts = input_ids.shape[0]
        mb = max(1, int(args.train_micro_batch))

        # 4. Compute old_logp & ref_logp under no_grad + measure rollout/trainer mismatch (per-depth exact!)
        with torch.no_grad():
            old_logp_all = torch.zeros_like(comp_mask, dtype=torch.float32)
            ref_logp_all = torch.zeros_like(comp_mask, dtype=torch.float32) if ref_model is not None else None
            unique_depths = sorted(set(rollout_depths))
            for d_val in unique_depths:
                d_indices = [i for i, dv in enumerate(rollout_depths) if dv == d_val]
                for s0 in range(0, len(d_indices), mb):
                    sub_idx = torch.tensor(d_indices[s0 : s0 + mb], dtype=torch.long, device=device)
                    olp = compute_completion_token_logprobs(
                        model, input_ids[sub_idx], attn_mask[sub_idx], pos_ids[sub_idx], comp_mask[sub_idx], num_loops=d_val
                    )
                    old_logp_all[sub_idx] = olp
                    if ref_model is not None and ref_logp_all is not None:
                        rlp = compute_completion_token_logprobs(
                            ref_model, input_ids[sub_idx], attn_mask[sub_idx], pos_ids[sub_idx], comp_mask[sub_idx], num_loops=d_val
                        )
                        ref_logp_all[sub_idx] = rlp
            lp_gap = (old_logp_all - rollout_logp_all).abs()
            cm_tot = comp_mask.float().sum().clamp_min(1.0)
            rollout_train_lp_gap = float(((lp_gap * comp_mask.float()).sum() / cm_tot).item())
            # Truncated Importance Sampling weight: clip(pi_train_old / pi_rollout, max=tis_max)
            tis_weights_all = torch.exp((old_logp_all - rollout_logp_all).clamp(-5.0, 5.0)).clamp(
                max=float(args.tis_max)
            )

        # 5. Dr. GRPO Policy Update (unbiased constant-denominator normalization + TIS!)
        model.train()
        denom_const = float(n_rollouts * args.max_new_tokens)
        loss_val = 0.0
        kl_val = 0.0
        grad_norm = 0.0

        for _epoch in range(int(args.ppo_epochs)):
            optimizer.zero_grad(set_to_none=True)
            epoch_loss_sum = 0.0
            epoch_kl_sum = 0.0
            epoch_tok_sum = 0.0

            for d_val in sorted(set(rollout_depths)):
                d_indices = [i for i, dv in enumerate(rollout_depths) if dv == d_val]
                for s0 in range(0, len(d_indices), mb):
                    sub_idx = torch.tensor(d_indices[s0 : s0 + mb], dtype=torch.long, device=device)
                    new_logp = compute_completion_token_logprobs(
                        model, input_ids[sub_idx], attn_mask[sub_idx], pos_ids[sub_idx], comp_mask[sub_idx], num_loops=d_val
                    )
                    cm = comp_mask[sub_idx].float()
                    adv_b = advantages[sub_idx].unsqueeze(1)  # [mb, 1]
                    ratio = torch.exp((new_logp - old_logp_all[sub_idx]).clamp(-10.0, 10.0))
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - args.eps_low, 1.0 + args.eps_high) * adv_b
                    pg_loss_tok = -torch.minimum(surr1, surr2) * tis_weights_all[sub_idx]

                    if ref_logp_all is not None and args.kl_beta > 0.0:
                        log_r = (ref_logp_all[sub_idx] - new_logp).clamp(-15.0, 15.0)
                        kl_tok = torch.exp(log_r) - log_r - 1.0
                        total_tok = pg_loss_tok + float(args.kl_beta) * kl_tok
                        epoch_kl_sum += float((kl_tok.detach() * cm).sum().item())
                    else:
                        total_tok = pg_loss_tok

                    # Unbiased Dr. GRPO normalization: divide by constant `N * max_new_tokens`
                    mb_loss = (total_tok * cm).sum() / denom_const
                    mb_loss.backward()
                    epoch_loss_sum += float(mb_loss.detach().item())
                    epoch_tok_sum += float(cm.sum().item())

            if is_distributed:
                for p in optimizer.bf16_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

            grad_norm = optimizer.copy_grads_and_clip(float(args.grad_clip))
            if math.isfinite(grad_norm):
                optimizer.step()
                model.tie_weights()
                scheduler.step()
            else:
                if rank == 0:
                    print(f"  [Step {step}] WARN non-finite grad_norm={grad_norm}; skipped optimizer step.", flush=True)

            loss_val = epoch_loss_sum
            kl_val = epoch_kl_sum / max(1.0, epoch_tok_sum)

        step_sec = time.perf_counter() - t_step
        mean_rew = sum(s["reward"] for s in scores) / max(1, len(scores))
        acc_rate = sum(int(s["correct"]) for s in scores) / max(1, len(scores))
        fmt_rate = sum(int(s["clean_format"]) for s in scores) / max(1, len(scores))
        trunc_rate = sum(int(s["truncated"]) for s in scores) / max(1, len(scores))
        rep_rate = sum(int(s["repetitive"]) for s in scores) / max(1, len(scores))
        avg_len = sum(s["gen_len"] for s in scores) / max(1, len(scores))
        cur_lr = float(optimizer.param_groups[0]["lr"])

        rec: Dict[str, Any] = {
            "step": step,
            "step_loops": step_loops,
            "lr": round(cur_lr, 8),
            "depth_v2_lr": round(cur_lr * dv2_lr_mult, 8),
            "loss": round(loss_val, 6),
            "kl": round(kl_val, 5),
            "rollout_train_lp_gap": round(rollout_train_lp_gap, 5),
            "grad_norm": round(grad_norm, 4),
            "mean_reward": round(mean_rew, 4),
            "train_acc": round(acc_rate, 4),
            "clean_fmt": round(fmt_rate, 4),
            "trunc": round(trunc_rate, 4),
            "rep": round(rep_rate, 4),
            "avg_len": round(avg_len, 1),
            "active_groups": f"{active_groups}/{args.prompts_per_rank}",
            "r1_filter_screened": r1_filter_screened,
            "r1_filter_rejected": r1_filter_rejected,
            "gen_sec": round(gen_sec, 2),
            "step_sec": round(step_sec, 2),
        }

        if rank == 0 and (step % max(1, args.log_every) == 0 or step == 1 or step == args.grpo_steps):
            print(
                f"  [GRPO {step:>3}/{args.grpo_steps} R={step_loops}] rew={mean_rew:+.3f} acc={acc_rate:.3f} "
                f"trunc={trunc_rate:.3f} rep={rep_rate:.3f} len={avg_len:.0f} lp_gap={rollout_train_lp_gap:.4f} "
                f"kl={kl_val:.4f} gnorm={grad_norm:.2f} act={active_groups}/{args.prompts_per_rank} "
                f"lr={cur_lr:.2e} ({gen_sec:.1f}s gen / {step_sec:.1f}s total)",
                flush=True,
            )

        if rank == 0 and val_items and not args.skip_val_eval and (step % args.val_every == 0 or step == args.grpo_steps):
            val_bsz = rollout_bsz if (args.compile_rollouts and len(val_items) >= rollout_bsz) else min(32, len(val_items))
            val_res = evaluate_grpo_val(
                model,
                val_items,
                tokenizer=tokenizer,
                pad_token_id=pad_token_id,
                im_end_id=im_end_id,
                stop_ids=stop_ids,
                max_new_tokens=args.max_new_tokens,
                batch_size=val_bsz,
                compile_rollout=bool(args.compile_rollouts),
                device=device,
                decoder=rollout_decoder,
                cache_len_align=rollout_cache_align,
                overlong_buffer=args.overlong_buffer,
                overlong_penalty=args.overlong_penalty,
                repeat_penalty=args.repeat_penalty,
            )
            rec["val"] = val_res
            print(f"  [GRPO Step {step} Val] {json.dumps(val_res)}", flush=True)
            if val_res["accuracy"] >= best_val_acc:
                best_val_acc = val_res["accuracy"]
                _save_stage4_ckpt(
                    args.grpo_output_ckpt.with_name(args.grpo_output_ckpt.stem + "_best.pt"),
                    model,
                    step,
                    {"config": model.config.to_dict(), "grpo_step": step, "val": val_res},
                )

        history.append(rec)

    rollout_decoder._buffer_pool.clear()
    if args.compile_rollouts:
        torch._dynamo.reset()
    if ref_model is not None:
        del ref_model
    del optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if rank == 0:
        _save_stage4_ckpt(
            args.grpo_output_ckpt,
            model,
            len(history),
            {"config": model.config.to_dict(), "grpo_steps": len(history), "saved_at_utc": _now_utc()},
        )
        print(f"  Saved Stage 4A Dr. GRPO checkpoint -> {args.grpo_output_ckpt}", flush=True)

    return {
        "steps_completed": len(history),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "step0_val": step0_val,
        "best_val_acc": best_val_acc,
        "trainable_params": trainable_params,
        "depth_v2_params": dv2_param_count,
        "backbone_lr": float(args.grpo_lr),
        "depth_v2_lr_mult": dv2_lr_mult,
        "depth_v2_lr": float(args.grpo_lr) * dv2_lr_mult,
        "frozen_counts": frozen_counts,
        "special_tokens_post_grpo": _inspect_special_token_embeddings(model),
        "history": history,
    }


# ---------------------------------------------------------------------------
# 4. Stage 4B: Ouro Stage II Exit-Gate Calibration (Backbone 100% Frozen!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_per_loop_hidden_and_losses(
    model: Qwen3LoopedCSAEngram,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    labels: torch.Tensor,
) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Run all `R` loops detached under `sparse_fp4` and return `(loop_h_list, per_loop_ce [R, B, L-1], valid_mask)`."""
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    R = int(model.config.num_loops)
    if position_ids is None:
        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)

    hidden_states = model.embed_tokens(input_ids)
    position_embeddings = model.rotary_emb(hidden_states, position_ids)
    causal_mask = _build_4d_causal_attention_mask(
        attention_mask=attention_mask, seq_len=seq_len, dtype=hidden_states.dtype, device=device
    )

    engram_doc_ids = (
        compute_doc_ids_from_position_ids(position_ids)
        if (model.engram_table is not None or model.engram_gates is not None)
        else None
    )
    engram_vec = (
        model.engram_table.fetch(input_ids, position_ids=position_ids) if model.engram_table is not None else None
    )
    engram_precomputed_kv = (
        {gk: gate.precompute_kv(engram_vec) for gk, gate in model.engram_gates.items()}
        if (model.engram_gates is not None and engram_vec is not None)
        else None
    )

    for layer in model.prelude:
        hidden_states = layer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            causal_mask=causal_mask,
            padding_mask=attention_mask,
        )

    h_anchor = hidden_states
    csa2_cache = CSA2LoopCache() if model.config.csa2_mode != "dense" else None
    engram_alphas: List[torch.Tensor] = []

    h = hidden_states
    loop_hs: List[torch.Tensor] = []
    ce_list: List[torch.Tensor] = []
    valid_mask_out: Optional[torch.Tensor] = None

    for r in range(R):
        if r > 0:
            mix = torch.sigmoid(model.alpha_mix).to(dtype=h.dtype)
            h = (1.0 - mix) * h + mix * h_anchor
        h = model._run_core_pass(
            hidden_states=h,
            engram_vec=engram_vec,
            position_embeddings=position_embeddings,
            causal_mask=causal_mask,
            padding_mask=attention_mask,
            loop_idx=r,
            num_loops=R,
            csa2_cache=csa2_cache,
            engram_alphas=engram_alphas,
            indexer_kl_losses=None,
            engram_doc_ids=engram_doc_ids,
            engram_precomputed_kv=engram_precomputed_kv,
        )
        loop_hs.append(h[:, :-1, :].detach())
        coda_h = model._run_coda(h, position_embeddings, causal_mask, attention_mask)
        tok_ce, vmask = model._compute_shifted_token_ce_from_hidden(coda_h, labels, chunk_tokens=1024)
        ce_list.append(tok_ce.float())
        valid_mask_out = vmask

    assert valid_mask_out is not None
    return loop_hs, torch.stack(ce_list, dim=0), valid_mask_out


@torch.no_grad()
def _probe_exit_gate_calibration(
    model: Qwen3LoopedCSAEngram,
    eval_batches: Sequence[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]],
    *,
    q_thresholds: Tuple[float, ...] = (0.5, 0.7, 0.8),
) -> Dict[str, Any]:
    """Measure adaptive exit depth separately on EASY vs HARD tokens and expected CE under calibrated early exit."""
    R = int(model.config.num_loops)
    easy_loops: List[float] = []
    hard_loops: List[float] = []
    all_loops: List[float] = []
    p_means = torch.zeros(R, dtype=torch.float64)
    total_valid = 0
    ce_expected_sum = 0.0
    ce_r3_sum = 0.0
    cdf_loops_by_q: Dict[str, List[float]] = {f"q={q}": [] for q in q_thresholds}
    cdf_ce_by_q: Dict[str, float] = {f"q={q}": 0.0 for q in q_thresholds}

    for x, y, pos, mask in eval_batches:
        loop_hs, per_loop_ce, vmask = _collect_per_loop_hidden_and_losses(model, x, mask, pos, y)
        # Compute exit distribution [B, L-1, R]
        rem = torch.ones_like(per_loop_ce[0])
        ps: List[torch.Tensor] = []
        for r in range(R):
            if r < R - 1:
                eg_dtype = model.exit_gate.proj.weight.dtype
                sp = model.exit_gate(loop_hs[r].to(dtype=eg_dtype))
                p_r = rem * sp
                rem = rem * (1.0 - sp)
            else:
                p_r = rem
            ps.append(p_r)
        exit_p = torch.stack(ps, dim=-1)  # [B, L-1, R]

        vm = vmask
        if not bool(vm.any().item()):
            continue

        loop_idx_vec = torch.arange(1, R + 1, device=exit_p.device, dtype=torch.float32)
        exp_loops = (exit_p * loop_idx_vec).sum(dim=-1)  # [B, L-1]

        # Improvement from running past loop 0
        imp0 = (per_loop_ce[0] - per_loop_ce[1:].min(dim=0).values).clamp(min=0.0)
        easy_m = vm & (imp0 < 0.01)
        hard_m = vm & (imp0 > 0.10)

        all_loops.append(float(exp_loops[vm].mean().item()))
        if bool(easy_m.any().item()):
            easy_loops.append(float(exp_loops[easy_m].mean().item()))
        if bool(hard_m.any().item()):
            hard_loops.append(float(exp_loops[hard_m].mean().item()))

        p_means += exit_p[vm].double().sum(dim=0).cpu()
        n_v = int(vm.sum().item())
        total_valid += n_v

        ce_t = per_loop_ce.permute(1, 2, 0)  # [B, L-1, R]
        ce_expected_sum += float(((exit_p * ce_t).sum(dim=-1)[vm]).sum().item())
        ce_r3_sum += float(per_loop_ce[-1][vm].sum().item())

        cdf = exit_p.cumsum(dim=-1)
        for q in q_thresholds:
            reached = cdf >= q
            first_idx = torch.where(reached.any(dim=-1), reached.float().argmax(dim=-1), torch.full_like(vm, R - 1, dtype=torch.long))
            cdf_loops_by_q[f"q={q}"].append(float((first_idx[vm].float() + 1.0).mean().item()))
            sel_ce = ce_t.gather(-1, first_idx.unsqueeze(-1)).squeeze(-1)
            cdf_ce_by_q[f"q={q}"] += float(sel_ce[vm].sum().item())

    p_dist = (p_means / max(1, total_valid)).tolist()
    ent = -sum(p * math.log(max(p, 1e-12)) for p in p_dist)
    return {
        "exit_probs_mean": [round(p, 4) for p in p_dist],
        "exit_entropy": round(ent, 4),
        "expected_loops_all": round(sum(all_loops) / max(1, len(all_loops)), 4),
        "expected_loops_easy_tokens": round(sum(easy_loops) / max(1, len(easy_loops)), 4),
        "expected_loops_hard_tokens": round(sum(hard_loops) / max(1, len(hard_loops)), 4),
        "hard_minus_easy_loop_gap": round(
            (sum(hard_loops) / max(1, len(hard_loops))) - (sum(easy_loops) / max(1, len(easy_loops))), 4
        ),
        "ce_r3_full": round(ce_r3_sum / max(1, total_valid), 5),
        "ce_expected_exit": round(ce_expected_sum / max(1, total_valid), 5),
        "cdf_early_exit": {
            qk: {
                "avg_loops": round(sum(vals) / max(1, len(vals)), 4),
                "ce_loss": round(cdf_ce_by_q[qk] / max(1, total_valid), 5),
                "delta_ce_vs_r3": round((cdf_ce_by_q[qk] - ce_r3_sum) / max(1, total_valid), 5),
            }
            for qk, vals in cdf_loops_by_q.items()
        },
    }


def run_ouro_stage2_exit_calibration(
    model: Qwen3LoopedCSAEngram,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Ouro Stage II Calibration: freeze entire backbone and train ONLY `exit_gate` on detached per-loop gain."""
    t0 = time.perf_counter()
    model.config.csa2_mode = "sparse_fp4"
    model.config.num_loops = 3
    model.eval()

    # Freeze EVERYTHING except `exit_gate`
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("exit_gate."))

    # Promote exit_gate params to FP32 during calibration for crisp convergence, cast back after
    orig_dtype = model.exit_gate.proj.weight.dtype
    model.exit_gate.float()

    sft_loader = _open_sft_loader(
        args.cal_sft_bin,
        args.cal_sft_meta,
        micro_batch=args.cal_micro_batch,
        seq_len=args.cal_seq_len,
        pad_token_id=model.config.eos_token_id,
        rank=0,
        world_size=1,
        device=device,
    )
    pre_loader = DeterministicMemmapLoader(
        [args.cal_pretrain_bin],
        micro_batch=args.cal_micro_batch,
        seq_len=args.cal_seq_len,
        rank=0,
        world_size=1,
        device=device,
    )

    # Reserve 6 held-out eval batches (3 SFT + 3 pretrain) for apples-to-apples BEFORE vs AFTER probe
    sft_eval_batches: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
    pre_eval_batches: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
    for _ in range(3):
        x, y, pos, mask = sft_loader.next_batch()
        sft_eval_batches.append((x, y, pos, mask))
    for _ in range(3):
        x, y = pre_loader.next_batch()
        pre_eval_batches.append((x, y, None, None))
    eval_batches = sft_eval_batches + pre_eval_batches

    # Strict depth-gain gate: evaluate L_{R-1} < L_0 STRICTLY on SFT validation batches (not SFT+Pretrain average!)
    def _mean_per_loop_ce(
        batches: Sequence[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]
    ) -> Tuple[List[float], float, int]:
        sums = torch.zeros(int(model.config.num_loops), dtype=torch.float64)
        n_tok = 0
        for bx, by, bpos, bmask in batches:
            _lhs, pl_ce, vm = _collect_per_loop_hidden_and_losses(model, bx, bmask, bpos, by)
            if bool(vm.any().item()):
                for r_i in range(int(model.config.num_loops)):
                    sums[r_i] += float(pl_ce[r_i][vm].double().sum().item())
                n_tok += int(vm.sum().item())
        means = [round(float(v / max(1, n_tok)), 5) for v in sums.tolist()]
        delta = round(means[-1] - means[0], 5)
        return means, delta, n_tok

    sft_per_loop_ce, sft_delta_last_minus_0, sft_valid_toks = _mean_per_loop_ce(sft_eval_batches)
    pre_per_loop_ce, pre_delta_last_minus_0, pre_valid_toks = _mean_per_loop_ce(pre_eval_batches)
    print(
        f"  [Stage 4B Pre-Check] SFT ({sft_valid_toks:,} tok): per_loop={sft_per_loop_ce} "
        f"(L_last - L_0 = {sft_delta_last_minus_0:+.5f}) | "
        f"Pretrain ({pre_valid_toks:,} tok): per_loop={pre_per_loop_ce} "
        f"(L_last - L_0 = {pre_delta_last_minus_0:+.5f})",
        flush=True,
    )
    if (not args.allow_idempotent_calibration) and (sft_delta_last_minus_0 >= 0.0):
        print(
            f"  [Stage 4B GATED] Skipping Ouro exit calibration because SFT L_last >= L_0 "
            f"({sft_delta_last_minus_0:+.5f} >= 0.0). Pass --allow-idempotent-calibration to override.",
            flush=True,
        )
        model.exit_gate.to(dtype=orig_dtype)
        return {
            "skipped_by_depth_gate": True,
            "gate_scope": "sft_val_only",
            "sft_per_loop_ce_means": sft_per_loop_ce,
            "sft_delta_l_last_minus_l0": sft_delta_last_minus_0,
            "pretrain_per_loop_ce_means": pre_per_loop_ce,
            "pretrain_delta_l_last_minus_l0": pre_delta_last_minus_0,
        }

    before_probe = _probe_exit_gate_calibration(model, eval_batches)
    print(f"\n=== Stage 4B: Ouro Stage II Exit-Gate Calibration ({args.cal_steps} steps, backbone 100% frozen) ===", flush=True)
    print(f"  [Before Calibration] {json.dumps(before_probe)}", flush=True)

    opt = torch.optim.AdamW(model.exit_gate.parameters(), lr=float(args.cal_lr), weight_decay=0.0)
    tau = float(args.cal_tau)
    temp = float(args.cal_temp)
    R = int(model.config.num_loops)

    # Pre-cache a pool of detached `(h^(r), target_stop^(r))` batches so calibration runs in seconds!
    cached_steps = min(args.cal_steps, 40)
    cached_pairs: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
    for i in range(cached_steps):
        if i % 2 == 0:
            x, y, pos, mask = sft_loader.next_batch()
        else:
            x, y = pre_loader.next_batch()
            pos, mask = None, None
        loop_hs, per_loop_ce, vmask = _collect_per_loop_hidden_and_losses(model, x, mask, pos, y)
        vm = vmask
        if not bool(vm.any().item()):
            continue
        hs_valid = [loop_hs[r][vm].float().detach() for r in range(R - 1)]
        targs_valid: List[torch.Tensor] = []
        for r in range(R - 1):
            future_best = per_loop_ce[r + 1 :].min(dim=0).values
            imp_rem = (per_loop_ce[r] - future_best).clamp(min=0.0)
            y_stop = torch.sigmoid((tau - imp_rem) / temp)
            targs_valid.append(y_stop[vm].detach())
        cached_pairs.append((hs_valid, targs_valid))

    losses: List[float] = []
    for step in range(1, args.cal_steps + 1):
        hs_valid, targs_valid = cached_pairs[(step - 1) % len(cached_pairs)]
        opt.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), dtype=torch.float32, device=device)
        for r in range(R - 1):
            logits = model.exit_gate.proj(hs_valid[r]).squeeze(-1)
            step_loss = step_loss + F.binary_cross_entropy_with_logits(logits, targs_valid[r])
        step_loss = step_loss / float(R - 1)
        step_loss.backward()
        opt.step()
        losses.append(float(step_loss.item()))
        if step == 1 or step % 50 == 0 or step == args.cal_steps:
            print(f"  [Calib step {step:>3}/{args.cal_steps}] bce_loss={step_loss.item():.5f}", flush=True)

    model.exit_gate.to(dtype=orig_dtype)
    after_probe = _probe_exit_gate_calibration(model, eval_batches, q_thresholds=(0.5, 0.7, 0.85))
    after_probe_sft = _probe_exit_gate_calibration(model, sft_eval_batches, q_thresholds=(0.5, 0.7, 0.85))
    after_probe_pre = _probe_exit_gate_calibration(model, pre_eval_batches, q_thresholds=(0.5, 0.7, 0.85))
    print(f"  [After Calibration All]      {json.dumps(after_probe)}", flush=True)
    print(f"  [After Calibration SFT]      {json.dumps(after_probe_sft)}", flush=True)
    print(f"  [After Calibration Pretrain] {json.dumps(after_probe_pre)}", flush=True)

    _save_stage4_ckpt(
        args.calibrated_output_ckpt,
        model,
        args.cal_steps,
        {
            "config": model.config.to_dict(),
            "ouro_stage2_calibrated": True,
            "cal_tau": tau,
            "cal_temp": temp,
            "saved_at_utc": _now_utc(),
        },
    )
    print(f"  Saved Ouro Stage II calibrated checkpoint -> {args.calibrated_output_ckpt}", flush=True)

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gate_scope": "sft_val_only",
        "sft_per_loop_ce_means": sft_per_loop_ce,
        "sft_delta_l_last_minus_l0": sft_delta_last_minus_0,
        "pretrain_per_loop_ce_means": pre_per_loop_ce,
        "pretrain_delta_l_last_minus_l0": pre_delta_last_minus_0,
        "cal_steps": args.cal_steps,
        "cal_tau": tau,
        "cal_temp": temp,
        "loss_start": round(losses[0], 5) if losses else None,
        "loss_end": round(losses[-1], 5) if losses else None,
        "before_calibration": before_probe,
        "after_calibration": after_probe,
        "after_calibration_sft": after_probe_sft,
        "after_calibration_pretrain": after_probe_pre,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4A/4B: FP32-Master Dr. GRPO + Ouro Stage II Exit Calibration.")
    parser.add_argument(
        "--base-ckpt", type=Path, default=Path("checkpoints_scale_stage3/stage3b_depth_v2_chat_reasoning.pt")
    )
    parser.add_argument("--base-model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--grpo-output-ckpt", type=Path, default=Path("checkpoints_scale_stage4/stage4_depth_v2_grpo.pt"))
    parser.add_argument(
        "--calibrated-output-ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage4/stage4_depth_v2_grpo_ouro_calibrated.pt"),
    )
    parser.add_argument(
        "--metrics-json", type=Path, default=Path("logs/stage4_depth_v2_grpo_and_ouro_metrics.json")
    )

    # Stage selection
    parser.add_argument("--skip-grpo", action="store_true")
    parser.add_argument("--skip-calibrate-exit", action="store_true")

    # Dr. GRPO hyperparams (Opus 5.5 + User Refinement #5: pure fixed-R=3 on-policy + optional detached R=1 prompt filter)
    parser.add_argument("--num-loops", type=int, default=3)
    parser.add_argument("--csa2-mode", type=str, default="sparse_fp4", choices=["dense", "sparse", "sparse_fp4"])
    parser.add_argument("--sample-depth-probs", nargs=3, type=float, default=None, help="Optional [p1, p2, p3] depth sampling probs to keep early exits alive during RL.")
    parser.add_argument(
        "--filter-r1-max-pass",
        type=float,
        default=-1.0,
        help="If >= 0 (e.g. 0.5), screen prompts detached at R=1 (ZERO R=1 grads) and keep prompts with R=1 pass@k <= threshold before pure fixed-R=3 Dr. GRPO.",
    )
    parser.add_argument("--filter-r1-samples", type=int, default=4, help="Detached R=1 screening samples per candidate prompt.")
    parser.add_argument("--filter-r1-pool-mult", type=int, default=2, help="Candidate pool multiplier (2x keeps B_screen == B_rollout when G=8, k=4).")
    parser.add_argument("--rollout-cache-align", type=int, default=512, help="Static KV cache alignment bucket when --compile-rollouts is enabled.")
    parser.add_argument(
        "--concise-correct-bonus",
        type=float,
        default=0.0,
        help="Optional mild tie-breaker bonus (e.g. 0.05) strictly among CORRECT rollouts favoring shorter thinking.",
    )
    parser.add_argument(
        "--allow-idempotent-calibration",
        action="store_true",
        default=False,
        help="Override Stage 4B Ouro exit-calibration guard that normally requires L_last < L_0.",
    )
    parser.add_argument("--train-prompts", type=Path, default=Path("data/grpo_verifiable_train.jsonl"))
    parser.add_argument("--val-prompts", type=Path, default=Path("data/grpo_verifiable_val.jsonl"))
    parser.add_argument("--grpo-steps", type=int, default=150)
    parser.add_argument("--prompts-per-rank", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--overlong-buffer", type=int, default=512)
    parser.add_argument("--overlong-penalty", type=float, default=0.5)
    parser.add_argument("--tis-max", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--train-micro-batch", type=int, default=2)
    parser.add_argument("--grpo-lr", type=float, default=3e-6)
    parser.add_argument(
        "--depth-v2-lr-mult",
        type=float,
        default=4.0,
        help="LR multiplier for Depth-V2 params (per-loop LoRAs, unshared per-loop RMSNorms, per-loop residual scalars).",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eps-low", type=float, default=0.2)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument("--format-bonus", type=float, default=0.0)
    parser.add_argument("--trunc-penalty", type=float, default=0.0)
    parser.add_argument("--repeat-penalty", type=float, default=0.25)
    parser.add_argument("--freeze-engram-table", action="store_true", default=True)
    parser.add_argument("--train-engram-table", dest="freeze_engram_table", action="store_false")
    parser.add_argument(
        "--freeze-shared-core",
        action="store_true",
        default=False,
        help="Freeze embed/prelude/coda/engram/Loop-0 shared core weights so R=1 is bit-exact invariant and ONLY Loop r>=1 Depth-V2 params train.",
    )
    parser.add_argument("--grad-checkpoint", action="store_true", default=False)
    parser.add_argument("--compile-rollouts", action="store_true", default=False)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--val-every", type=int, default=30)
    parser.add_argument("--val-eval-size", type=int, default=64)
    parser.add_argument("--skip-val-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)

    # Ouro Stage II Exit Calibration hyperparams
    parser.add_argument(
        "--cal-sft-bin", type=Path, default=Path("data/sft_branch_a_chat_reasoning/sft_val_shard_0000.bin")
    )
    parser.add_argument(
        "--cal-sft-meta", type=Path, default=Path("data/sft_branch_a_chat_reasoning/sft_val_shard_0000.meta.json")
    )
    parser.add_argument("--cal-pretrain-bin", type=Path, default=Path("data/shards_scale/val_shard_0000.bin"))
    parser.add_argument("--cal-seq-len", type=int, default=2048)
    parser.add_argument("--cal-micro-batch", type=int, default=2)
    parser.add_argument("--cal-steps", type=int, default=250)
    parser.add_argument("--cal-lr", type=float, default=3e-3)
    parser.add_argument("--cal-tau", type=float, default=0.04)
    parser.add_argument("--cal-temp", type=float, default=0.025)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    is_distributed, rank, world_size, _local_rank, device = _init_dist()
    killer = GracefulKiller()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id)
    tokenizer.padding_side = "left"

    model, ckpt_meta = load_stage_checkpoint_smart(
        args.base_ckpt,
        model_id=args.base_model_id,
        device=device,
        is_distributed=is_distributed,
        rank=rank,
        use_fp8=False,
    )
    enable_csa2_indexers(model)
    model.config.csa2_mode = "sparse_fp4"
    model.config.num_loops = 3

    report: Dict[str, Any] = {
        "started_at_utc": _now_utc(),
        "base_ckpt": str(args.base_ckpt),
        "world_size": world_size,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }

    if not args.skip_grpo:
        report["stage4a_dr_grpo"] = run_dr_grpo(
            model,
            tokenizer=tokenizer,
            args=args,
            rank=rank,
            world_size=world_size,
            is_distributed=is_distributed,
            device=device,
            killer=killer,
        )

    if is_distributed:
        dist.barrier()

    if rank == 0 and not args.skip_calibrate_exit:
        report["stage4b_ouro_exit_calibration"] = run_ouro_stage2_exit_calibration(
            model, args=args, device=device
        )
        # Final post-RL stop-token sanity gate
        report["post_stage4_stop_token_gate"] = _run_post_sft_stop_token_gate(
            model, model_id=args.base_model_id, check_tool_call_sep=True, device=device
        )
        print("  [Post-Stage-4 Stop Gate]", json.dumps(report["post_stage4_stop_token_gate"], indent=2), flush=True)

    if rank == 0:
        report["finished_at_utc"] = _now_utc()
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved Stage 4 metrics -> {args.metrics_json}", flush=True)

    if is_distributed:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
