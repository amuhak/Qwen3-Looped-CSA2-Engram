#!/usr/bin/env python3
"""Qwen3-0.6B Benchmark Evaluation Suite & Exact Incremental Left-Padded Generator.

Provides unified, apples-to-apples evaluation across BOTH:
  - Hugging Face `AutoModelForCausalLM` (e.g., official `Qwen/Qwen3-0.6B`), and
  - Custom `Qwen3LoopedCSAEngram` (Looped + Cross-Loop CSA2 + Engram, `sparse_fp4` / `sparse` / `dense`).

Key engineering features:
  1. `LoopedIncrementalGenerator`: Exact incremental KV-cache + causal Engram sliding-window +
     Cross-Loop CSA2 (`Full` on Loop 0, `Reindex` on Loops 1..R-1) batched left-padded generator
     for `Qwen3LoopedCSAEngram`, with active-row compaction and zero modifications to `src/`.
  2. `verify_batched_left_pad_parity`: Strict numerical equivalence test asserting that:
       (a) `B=2` left-padded full `model.forward()` matches unbatched `B=1` full `model.forward()`,
       (b) `B=2` left-padded `LoopedIncrementalGenerator` prefill + multi-step decode matches
           unbatched `B=1` full `model.forward()` logits and greedy tokens identically!
  3. Live ungated HF benchmarks matching Qwen3-0.6B evaluation suite:
       - MMLU-Redux-2.0 (`edinburgh-dawg/mmlu-redux-2.0`, 57 subjects, 5,436 clean items)
       - GPQA-Diamond (`Wanfq/gpqa`, config `gpqa_diamond`, 198 items)
       - GSM8K (`openai/gsm8k`, config `main`, split `test`, 1,319 items)
       - MATH-500 (`HuggingFaceH4/MATH-500`, split `test`, 500 items)
       - IFEval (`google/IFEval`, split `train`, 541 prompts, all 25 deterministic verifiers, strict & loose)
       - HumanEval (`openai/openai_humaneval`, split `test`, 164 problems, sandboxed subprocess timeout=3s)
       - MBPP (`google-research-datasets/mbpp`, config `sanitized`, split `test`, 257 problems, timeout=3s)
       - BFCL v3 (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`, official AST simple/multiple/parallel/irrelevance)
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.csa2 import CSA2LoopCache, enable_csa2_indexers, fp4_e2m1_fake_quant_ste  # noqa: E402
from looped_qwen3.engram import compute_doc_ids_from_position_ids  # noqa: E402
from looped_qwen3.layers import apply_rotary_pos_emb, repeat_kv  # noqa: E402
from looped_qwen3.model import _build_4d_causal_attention_mask  # noqa: E402


DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
CODING_SYSTEM_PROMPT = "You are a helpful coding assistant."

ALL_BENCHMARK_NAMES: Tuple[str, ...] = (
    "mmlu_redux",
    "gpqa_diamond",
    "gsm8k",
    "math500",
    "ifeval",
    "humaneval",
    "mbpp",
    "bfcl",
)

_PYTHON_TO_JSON_TYPE: Dict[str, str] = {
    "dict": "object",
    "dictionary": "object",
    "map": "object",
    "str": "string",
    "int": "integer",
    "float": "number",
    "double": "number",
    "bool": "boolean",
    "list": "array",
    "tuple": "array",
    "set": "array",
    "none": "null",
}

_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


# ---------------------------------------------------------------------------
# 1. ChatML Formatting & Stop-Token Helpers
# ---------------------------------------------------------------------------

def format_chatml_prompt(
    messages: Sequence[Tuple[str, str]],
    *,
    system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
    assistant_prefix: str = "",
) -> str:
    """Format ChatML conversation ending with `<|im_start|>assistant\\n{assistant_prefix}`."""
    parts: List[str] = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    for role, content in messages:
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append(f"<|im_start|>assistant\n{assistant_prefix}")
    return "".join(parts)


def _normalize_schema_types(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k == "type" and isinstance(v, str):
                out[k] = _PYTHON_TO_JSON_TYPE.get(v.strip().lower(), v)
            else:
                out[k] = _normalize_schema_types(v)
        return out
    if isinstance(obj, list):
        return [_normalize_schema_types(x) for x in obj]
    return obj


def format_qwen3_tool_prompt(
    user_messages: Sequence[Dict[str, Any]],
    tools: Sequence[Dict[str, Any]],
    *,
    system_prompt: Optional[str] = None,
    assistant_prefix: str = "",
) -> str:
    """Build exact official Qwen3 `<tools>...</tools>` ChatML prompt (matching HF Qwen3 & Branch B SFT)."""
    wrapped_tools: List[Dict[str, Any]] = []
    for t in tools:
        t_norm = _normalize_schema_types(t)
        if "type" in t_norm and "function" in t_norm:
            wrapped_tools.append(t_norm)
        else:
            wrapped_tools.append({"type": "function", "function": t_norm})

    parts: List[str] = ["<|im_start|>system\n"]
    if system_prompt:
        parts.append(system_prompt.strip() + "\n\n")
    parts.append(
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>"
    )
    for wt in wrapped_tools:
        parts.append("\n" + json.dumps(wt, ensure_ascii=False))
    parts.append(
        "\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call><|im_end|>\n"
    )

    for m in user_messages:
        role = str(m.get("role", "user")).strip().lower()
        content = str(m.get("content", "") or "")
        if role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    parts.append(f"<|im_start|>assistant\n{assistant_prefix}")
    return "".join(parts)


def get_stop_token_ids(tokenizer: Any) -> Tuple[int, List[int]]:
    """Return `(pad_token_id, stop_token_ids)` for Qwen3 tokenizers."""
    stop_ids: List[int] = []
    im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end) == 1:
        stop_ids.append(int(im_end[0]))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and int(eos_id) not in stop_ids:
        stop_ids.append(int(eos_id))
    # Qwen3 endoftext (151643)
    eot = tokenizer.encode("<|endoftext|>", add_special_tokens=False)
    if len(eot) == 1 and int(eot[0]) not in stop_ids:
        stop_ids.append(int(eot[0]))
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = int(eot[0]) if len(eot) == 1 else (stop_ids[-1] if stop_ids else 0)
    return int(pad_id), stop_ids


def strip_think_block(text: str) -> Tuple[str, bool, bool]:
    """Strip `<think>...</think>` reasoning prefix cleanly.

    Returns `(visible_response, had_think_open, had_think_close)`.
    """
    raw = text or ""
    had_open = "<think>" in raw.lower()
    m = list(_THINK_CLOSE_RE.finditer(raw))
    if m:
        visible = raw[m[-1].end() :].strip()
        return visible, had_open, True
    if had_open:
        return "", True, False
    return raw.strip(), False, False


def build_left_padded_batch(
    token_id_lists: Sequence[Sequence[int]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build left-padded `(input_ids, attention_mask, position_ids)` tensors.

    Crucial invariant for `Qwen3LoopedCSAEngram`:
      Pad positions get `position_ids = 0` and real positions get `0, 1, ..., L_real - 1`.
      When `pad_len >= 1`, `position_ids[:, 1:] <= position_ids[:, :-1]` triggers doc-ID resets
      at every pad->pad and pad->first_real boundary, so BOTH `EngramMemoryTable._hash_ngram`
      AND `CausalShortConv1d` are 100% isolated from left-padding tokens!
    """
    bsz = len(token_id_lists)
    max_len = max((len(seq) for seq in token_id_lists), default=1)
    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    position_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)

    for b, seq in enumerate(token_id_lists):
        n = len(seq)
        if n == 0:
            continue
        start = max_len - n
        input_ids[b, start:] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[b, start:] = 1
        position_ids[b, start:] = torch.arange(n, dtype=torch.long, device=device)
    return input_ids, attention_mask, position_ids


# ---------------------------------------------------------------------------
# 2. Exact Incremental Batched Left-Padded Generator for Qwen3LoopedCSAEngram
# ---------------------------------------------------------------------------

class LoopedIncrementalGenerator:
    """Exact incremental KV-cache + Engram + Cross-Loop CSA2 generator for `Qwen3LoopedCSAEngram`.

    Zero edits to `src/looped_qwen3/` required. Implements exact prefill + single-token decode:
      - Prelude (layers 0..3): standard causal GQA KV cache.
      - Engram: causal n-gram hash history (last `max_order-1` real tokens) + per-(gate, loop)
        causal `ShortConv1d` sliding window (last `kernel_size-1` real gated values).
      - Shared Core (layers 4..23, iterated `R` times):
          * Loop 0 (`Full` mode): computes K, V, K_idx (from un-quantized K), applies `sparse_fp4`
            fake-quant STE if enabled, appends to Loop-0 cache, selects Top-K + local window mask.
          * Loops 1..R-1 (`Reindex` mode): reuses Loop-0 K, V, K_idx (0 new KV written!), computes
            fresh Q and Q_idx, rescores full K_idx cache for fresh Top-K + local window mask.
      - Coda (layers 24..27): standard causal GQA KV cache + `norm` + `lm_head` ONLY on last token.
      - Active-row compaction: finished batch rows are immediately dropped from all caches.
    """

    def __init__(self, model: Qwen3LoopedCSAEngram, pad_token_id: int) -> None:
        self.model = model
        self.pad_token_id = int(pad_token_id)

    @staticmethod
    def _sdpa_cached_dense(
        attn: Any,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]],
        causal_mask_prefill: Optional[torch.Tensor],
        valid_keys_decode: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = hidden_states.shape
        hidden_shape = (bsz, q_len, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        k_rep = repeat_kv(k, attn.num_key_value_groups)
        v_rep = repeat_kv(v, attn.num_key_value_groups)

        if kv_cache is None:
            is_causal = causal_mask_prefill is None and q_len > 1
            out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=causal_mask_prefill, dropout_p=0.0, is_causal=is_causal, scale=attn.scaling
            )
        else:
            # q_len == 1 decode attending to [0..T-1]
            if valid_keys_decode is not None:
                attn_mask = valid_keys_decode[:, None, None, :]  # [B, 1, 1, T] bool
                all_masked = ~attn_mask.any(dim=-1, keepdim=True)
                attn_mask = attn_mask | all_masked
            else:
                attn_mask = None
            out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=attn.scaling
            )

        out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, attn.num_heads * attn.head_dim)
        return attn.o_proj(out), new_cache

    @staticmethod
    def _decode_csa2_keep_mask(
        idxr: Any,
        hidden_states: torch.Tensor,
        k_idx_cache: torch.Tensor,
        valid_keys: torch.Tensor,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        """Compute exact CSA2 Top-K + local window keep mask `[B, 1, 1, T]` for single-token decode."""
        bsz = hidden_states.shape[0]
        total_len = k_idx_cache.shape[1]
        device = hidden_states.device

        local_start = max(0, total_len - int(idxr.local_window))
        effective_k = min(int(idxr.top_k), total_len)

        if total_len <= int(idxr.local_window) or effective_k >= total_len or effective_k <= 0:
            if effective_k <= 0:
                local_mask = torch.zeros((1, total_len), dtype=torch.bool, device=device)
                local_mask[:, local_start:] = True
                keep = valid_keys & local_mask
            else:
                keep = valid_keys
            return keep[:, None, None, :]

        q_proj = idxr.get_q_idx_proj(loop_idx) if hasattr(idxr, "get_q_idx_proj") else idxr.q_idx_proj
        q_idx = q_proj(hidden_states.to(dtype=q_proj.weight.dtype)).float()  # [B, 1, d_idx]
        scores = torch.matmul(q_idx, k_idx_cache.float().transpose(-1, -2)) * idxr.scale  # [B, 1, T]
        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~valid_keys[:, None, :], neg_inf)

        _, topk_indices = torch.topk(scores, k=effective_k, dim=-1)  # [B, 1, K]
        topk_mask = torch.zeros((bsz, 1, total_len), dtype=torch.bool, device=device)
        topk_mask.scatter_(-1, topk_indices, True)

        local_mask = torch.zeros((1, 1, total_len), dtype=torch.bool, device=device)
        local_mask[:, :, local_start:] = True

        keep_mask = ((topk_mask | local_mask) & valid_keys[:, None, :]).unsqueeze(1)  # [B, 1, 1, T]
        return keep_mask

    @staticmethod
    def _engram_fetch_single_step(
        engram_table: Any,
        cur_token_ids: torch.Tensor,       # [B, 1]
        hist_token_ids: torch.Tensor,      # [B, max_order - 1] (most recent on the right)
        cur_pos: torch.Tensor,             # [B] (0-indexed position of cur_token_ids)
    ) -> torch.Tensor:
        """Exact single-token causal Engram lookup matching `EngramMemoryTable.fetch`."""
        # Concatenate history + current token -> [B, max_order]
        window_ids = torch.cat([hist_token_ids, cur_token_ids], dim=1)
        canon_win = engram_table.canonical_table[window_ids] + 1  # [B, max_order]
        c0 = canon_win[:, -1]  # [B]
        w_len = window_ids.shape[1]

        parts: List[torch.Tensor] = []
        for table, (order, table_size, m0, m1, m2, seed) in zip(engram_table.tables, engram_table._head_specs):
            acc = (c0 * m0) ^ seed
            if order >= 2:
                c1 = torch.where(cur_pos >= 1, canon_win[:, w_len - 2], torch.zeros_like(c0))
                acc = acc ^ (c1 * m1)
            if order >= 3:
                c2 = torch.where(cur_pos >= 2, canon_win[:, w_len - 3], torch.zeros_like(c0))
                acc = acc ^ (c2 * m2)
            if order >= 4:
                for shift in range(3, order):
                    cs = torch.where(cur_pos >= shift, canon_win[:, w_len - 1 - shift], torch.zeros_like(c0))
                    acc = acc ^ (cs * (m2 ^ (shift * 0x9E3779B9)))
            bucket_ids = torch.remainder(acc & 0x7FFFFFFFFFFFFFFF, table_size)
            parts.append(table(bucket_ids))
        return torch.cat(parts, dim=-1).unsqueeze(1)  # [B, 1, engram_dim]

    @torch.no_grad()
    def prefill_and_decode_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        state: Optional[Dict[str, Any]] = None,
        q_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run exact prefill (if `state is None`) or single-token decode (if `state` provided).

        Honors true token-level CDF early exit when `q_threshold < 1.0` (matching `model.py:712-720`).
        Returns `(last_logits [B, V], updated_state)`.
        """
        m = self.model
        cfg = m.config
        bsz, q_len = input_ids.shape
        device = input_ids.device
        R = int(cfg.num_loops)
        use_csa2 = cfg.csa2_mode in ("sparse", "sparse_fp4")
        q_thresh = float(cfg.exit_q_threshold if q_threshold is None else q_threshold)
        if getattr(cfg, "csa2_refresh_local_kv", False) and q_thresh < 1.0:
            # Per-token early exit breaks O(1) local K/V ring-buffer consistency for later tokens; force fixed R
            q_thresh = 1.0
        do_early_exit = (q_thresh < 1.0) and (R > 1)

        is_prefill = state is None
        if is_prefill:
            valid_keys = attention_mask.bool()  # [B, L]
            causal_mask = _build_4d_causal_attention_mask(
                attention_mask=attention_mask, seq_len=q_len, dtype=m.embed_tokens.weight.dtype, device=device
            )
            engram_doc_ids = (
                compute_doc_ids_from_position_ids(position_ids)
                if (m.engram_table is not None or m.engram_gates is not None)
                else None
            )
            engram_vec = m.engram_table.fetch(input_ids, position_ids=position_ids) if m.engram_table is not None else None

            # Track last (max_order - 1) tokens for exact single-step Engram hashing
            max_order = max(cfg.engram_ngram_orders) if (m.engram_table is not None and cfg.engram_ngram_orders) else 1
            hist_len = max(0, max_order - 1)
            if hist_len > 0:
                if q_len >= hist_len:
                    tok_hist = input_ids[:, -hist_len:].clone()
                else:
                    pad_cols = torch.zeros((bsz, hist_len - q_len), dtype=torch.long, device=device)
                    tok_hist = torch.cat([pad_cols, input_ids], dim=1)
            else:
                tok_hist = torch.empty((bsz, 0), dtype=torch.long, device=device)

            # Current position of last real token (for next step's pos = last_pos + 1)
            last_pos = position_ids[:, -1].clone()  # [B]
            real_lengths = valid_keys.sum(dim=1)  # [B]

            state = {
                "prelude_kv": [None] * len(m.prelude),
                "core_kv": [None] * len(m.core),        # For dense mode: per (loop, core_layer) -> list of R lists; for CSA2: per core_layer
                "core_k_idx": [None] * len(m.core),     # [B, T, d_idx] for CSA2
                "core_local_kv": {},                     # (r, core_idx) -> (k_loc, v_loc) sliding ring buffer <= local_window
                "coda_kv": [None] * len(m.coda),
                "engram_conv": {},                       # (gate_key, loop_idx) -> [B, k-1, C]
                "valid_keys": valid_keys,                # [B, T] bool
                "tok_hist": tok_hist,                    # [B, max_order - 1]
                "last_pos": last_pos,                    # [B]
                "use_csa2": use_csa2,
            }
            if not use_csa2:
                state["core_kv"] = [[None] * len(m.core) for _ in range(R)]
        else:
            assert q_len == 1, f"Decode step expects q_len=1, got {q_len}"
            cur_pos = state["last_pos"] + 1  # [B]
            position_ids = cur_pos.unsqueeze(1)  # [B, 1]
            valid_keys = torch.cat([state["valid_keys"], torch.ones((bsz, 1), dtype=torch.bool, device=device)], dim=1)
            state["valid_keys"] = valid_keys
            causal_mask = None
            engram_doc_ids = None
            if m.engram_table is not None:
                engram_vec = self._engram_fetch_single_step(
                    m.engram_table, input_ids, state["tok_hist"], cur_pos
                )
            else:
                engram_vec = None

            if state["tok_hist"].shape[1] > 0:
                if state["tok_hist"].shape[1] == 1:
                    state["tok_hist"] = input_ids.clone()
                else:
                    state["tok_hist"] = torch.cat([state["tok_hist"][:, 1:], input_ids], dim=1)
            state["last_pos"] = cur_pos
            real_lengths = None

        hidden_states = m.embed_tokens(input_ids)
        cos, sin = m.rotary_emb(hidden_states, position_ids)

        engram_precomputed_kv: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None
        if m.engram_gates is not None and engram_vec is not None:
            engram_precomputed_kv = {
                gk: gate.precompute_kv(engram_vec) for gk, gate in m.engram_gates.items()
            }

        # 1. Prelude (layers 0..3)
        h = hidden_states
        for idx, layer in enumerate(m.prelude):
            residual = h
            h_norm = layer.input_layernorm(h)
            attn_out, new_kv = self._sdpa_cached_dense(
                layer.self_attn,
                h_norm,
                cos,
                sin,
                kv_cache=state["prelude_kv"][idx],
                causal_mask_prefill=causal_mask,
                valid_keys_decode=valid_keys if not is_prefill else None,
            )
            state["prelude_kv"][idx] = new_kv
            h = residual + attn_out
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        h_anchor = h

        # 2. Shared Looped Core (layers 4..23, iterated r = 0 .. R-1 with optional CDF early exit)
        last_csa2_masks: Dict[int, torch.Tensor] = {}
        remaining_prob = torch.ones((bsz, q_len), dtype=torch.float32, device=device) if do_early_exit else None
        cdf_prob = torch.zeros((bsz, q_len), dtype=torch.float32, device=device) if do_early_exit else None
        exited_mask = torch.zeros((bsz, q_len), dtype=torch.bool, device=device) if do_early_exit else None
        selected_hidden: Optional[torch.Tensor] = None
        token_exit_loops = torch.full((bsz, q_len), float(R), dtype=torch.float32, device=device)
        loops_executed = 0

        for r in range(R):
            if r > 0:
                mix = torch.sigmoid(m.alpha_mix).to(dtype=h.dtype)
                h = (1.0 - mix) * h + mix * h_anchor

            for core_idx, layer in enumerate(m.core):
                gate_key = str(core_idx)
                if m.engram_gates is not None and engram_vec is not None and gate_key in m.engram_gates:
                    gate = m.engram_gates[gate_key]
                    k_e, v_e = engram_precomputed_kv[gate_key]  # type: ignore[index]
                    q_e = gate.q_norm(gate.w_q(h))
                    gate_logits = (q_e * k_e.to(dtype=q_e.dtype)).sum(dim=-1, keepdim=True) * gate.gate_scale
                    alpha = torch.sigmoid(gate_logits)
                    val = alpha * v_e.to(dtype=alpha.dtype)  # [B, q_len, C]

                    k_size = int(gate.short_conv.kernel_size)
                    conv_key = (gate_key, r)
                    if is_prefill:
                        smoothed = gate.short_conv(val, doc_ids=engram_doc_ids)
                        if k_size > 1:
                            buf = val.new_zeros((bsz, k_size - 1, val.shape[-1]))
                            assert real_lengths is not None
                            for b in range(bsz):
                                rl = int(real_lengths[b].item())
                                take = min(k_size - 1, rl)
                                if take > 0:
                                    buf[b, (k_size - 1) - take :, :] = val[b, q_len - take :, :]
                            state["engram_conv"][conv_key] = buf
                    else:
                        if k_size > 1:
                            buf = state["engram_conv"][conv_key]  # [B, k-1, C]
                            win = torch.cat([buf, val], dim=1)    # [B, k, C]
                            smoothed = F.conv1d(
                                win.transpose(1, 2),
                                gate.short_conv.conv.weight,
                                bias=None,
                                padding=0,
                                groups=gate.short_conv.conv.groups,
                            ).transpose(1, 2)
                            state["engram_conv"][conv_key] = win[:, 1:, :]
                        else:
                            smoothed = gate.short_conv(val, doc_ids=None)
                    h = h + gate.w_out(smoothed)

                residual = h
                h_norm = layer.get_input_layernorm(r)(h) if hasattr(layer, "get_input_layernorm") else layer.input_layernorm(h)
                attn = layer.self_attn

                if not use_csa2:
                    attn_out, new_kv = self._sdpa_cached_dense(
                        attn,
                        h_norm,
                        cos,
                        sin,
                        kv_cache=state["core_kv"][r][core_idx],
                        causal_mask_prefill=causal_mask,
                        valid_keys_decode=valid_keys if not is_prefill else None,
                    )
                    state["core_kv"][r][core_idx] = new_kv
                else:
                    assert attn.csa2_indexer is not None
                    hidden_shape = (bsz, q_len, -1, attn.head_dim)
                    q_raw = attn.q_proj(h_norm)
                    if r > 0 and getattr(attn, "q_loop_lora", None) is not None:
                        q_raw = q_raw + attn.q_loop_lora(h_norm, r)
                    q_states = attn.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)

                    if r == 0:
                        k_new = attn.k_norm(attn.k_proj(h_norm).view(hidden_shape)).transpose(1, 2)
                        v_new = attn.v_proj(h_norm).view(hidden_shape).transpose(1, 2)
                        q_states, k_new = apply_rotary_pos_emb(q_states, k_new, cos, sin)
                        k_idx_new = attn.csa2_indexer.compute_indexer_keys(k_new)
                        if cfg.csa2_mode == "sparse_fp4":
                            k_new = fp4_e2m1_fake_quant_ste(k_new, group_size=cfg.csa2_fp4_group_size)
                            v_new = fp4_e2m1_fake_quant_ste(v_new, group_size=cfg.csa2_fp4_group_size)

                        if state["core_kv"][core_idx] is None:
                            k_all, v_all, k_idx_all = k_new, v_new, k_idx_new
                        else:
                            prev_k, prev_v = state["core_kv"][core_idx]
                            k_all = torch.cat([prev_k, k_new], dim=2)
                            v_all = torch.cat([prev_v, v_new], dim=2)
                            k_idx_all = torch.cat([state["core_k_idx"][core_idx], k_idx_new], dim=1)
                        state["core_kv"][core_idx] = (k_all, v_all)
                        state["core_k_idx"][core_idx] = k_idx_all

                        if is_prefill:
                            keep_mask = attn.csa2_indexer.select_sparse_mask(
                                h_norm, k_idx_all, padding_mask=attention_mask, loop_idx=r
                            )
                        else:
                            keep_mask = self._decode_csa2_keep_mask(
                                attn.csa2_indexer, h_norm, k_idx_all, valid_keys, loop_idx=r
                            )
                        if cfg.csa2_reuse_last_loop:
                            last_csa2_masks[core_idx] = keep_mask
                    else:
                        q_states = attn._apply_rotary_q_only(q_states, cos, sin)
                        k_all, v_all = state["core_kv"][core_idx]
                        k_idx_all = state["core_k_idx"][core_idx]
                        reuse_final = (
                            cfg.csa2_reuse_last_loop and r == (R - 1) and core_idx in last_csa2_masks
                        )
                        if reuse_final:
                            keep_mask = last_csa2_masks[core_idx]
                        else:
                            if is_prefill:
                                keep_mask = attn.csa2_indexer.select_sparse_mask(
                                    h_norm, k_idx_all, padding_mask=attention_mask, loop_idx=r
                                )
                            else:
                                keep_mask = self._decode_csa2_keep_mask(
                                    attn.csa2_indexer, h_norm, k_idx_all, valid_keys, loop_idx=r
                                )
                            if cfg.csa2_reuse_last_loop:
                                last_csa2_masks[core_idx] = keep_mask

                    k_rep = repeat_kv(k_all, attn.num_key_value_groups)
                    v_rep = repeat_kv(v_all, attn.num_key_value_groups)
                    all_masked = ~keep_mask.any(dim=-1, keepdim=True)
                    safe_keep = keep_mask | all_masked
                    neg_inf = torch.finfo(q_states.dtype).min
                    additive_mask = torch.zeros_like(safe_keep, dtype=q_states.dtype).masked_fill(~safe_keep, neg_inf)

                    attn_out = F.scaled_dot_product_attention(
                        q_states, k_rep, v_rep, attn_mask=additive_mask, dropout_p=0.0, is_causal=False, scale=attn.scaling
                    )

                    # Hybrid CSA2 Local-Window Fresh K/V Refresh (O(1) sliding ring buffer <= local_window)
                    if r > 0 and getattr(attn, "local_kv_gate", None) is not None:
                        win = max(1, int(cfg.csa2_local_window))
                        k_loc_new = attn.k_norm(attn.k_proj(h_norm).view(hidden_shape)).transpose(1, 2)
                        v_loc_new = attn.v_proj(h_norm).view(hidden_shape).transpose(1, 2)
                        k_loc_new = attn._apply_rotary_q_only(k_loc_new, cos, sin)
                        lk_key = (r, core_idx)
                        if is_prefill:
                            k_loc_all, v_loc_all = k_loc_new, v_loc_new
                            pos_i = torch.arange(q_len, device=device)
                            rel = pos_i[:, None] - pos_i[None, :]
                            loc_mask = ((rel >= 0) & (rel < win))[None, None, :, :] & valid_keys[:, None, None, :]
                            loc_mask = loc_mask | (~loc_mask.any(dim=-1, keepdim=True))
                        else:
                            prev_kl, prev_vl = state["core_local_kv"][lk_key]
                            k_loc_all = torch.cat([prev_kl, k_loc_new], dim=2)[:, :, -win:, :]
                            v_loc_all = torch.cat([prev_vl, v_loc_new], dim=2)[:, :, -win:, :]
                            loc_vk = valid_keys[:, -k_loc_all.shape[2] :]
                            loc_mask = loc_vk[:, None, None, :]
                            loc_mask = loc_mask | (~loc_mask.any(dim=-1, keepdim=True))
                        # Always cap stored ring buffer to <= win tokens (O(1) memory regardless of context len!)
                        state["core_local_kv"][lk_key] = (
                            k_loc_all[:, :, -win:, :].contiguous(),
                            v_loc_all[:, :, -win:, :].contiguous(),
                        )
                        loc_out = F.scaled_dot_product_attention(
                            q_states,
                            repeat_kv(k_loc_all, attn.num_key_value_groups),
                            repeat_kv(v_loc_all, attn.num_key_value_groups),
                            attn_mask=loc_mask,
                            dropout_p=0.0,
                            is_causal=False,
                            scale=attn.scaling,
                        )
                        g_idx = min(r - 1, attn.local_kv_gate.shape[0] - 1)
                        attn_out = attn_out + attn.local_kv_gate[g_idx].to(dtype=attn_out.dtype) * loc_out

                    attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, attn.num_heads * attn.head_dim)
                    attn_proj = attn.o_proj(attn_out)
                    if r > 0 and getattr(attn, "o_loop_lora", None) is not None:
                        attn_proj = attn_proj + attn.o_loop_lora(attn_out, r)
                    attn_out = attn_proj

                if getattr(layer, "loop_res_scale_attn", None) is not None:
                    s_idx = min(r, layer.loop_res_scale_attn.shape[0] - 1)
                    attn_out = attn_out * layer.loop_res_scale_attn[s_idx].to(dtype=attn_out.dtype)
                h = residual + attn_out
                h_post = layer.get_post_attention_layernorm(r)(h) if hasattr(layer, "get_post_attention_layernorm") else layer.post_attention_layernorm(h)
                mlp_out = layer.mlp(h_post, loop_idx=r)
                if getattr(layer, "loop_res_scale_mlp", None) is not None:
                    s_idx = min(r, layer.loop_res_scale_mlp.shape[0] - 1)
                    mlp_out = mlp_out * layer.loop_res_scale_mlp[s_idx].to(dtype=mlp_out.dtype)
                h = h + mlp_out

            loops_executed = r + 1
            if do_early_exit:
                assert remaining_prob is not None and cdf_prob is not None and exited_mask is not None
                if r < R - 1:
                    stop_prob = m.exit_gate(h).float()  # [B, q_len] in (0, 1)
                    p_r = remaining_prob * stop_prob
                    remaining_prob = remaining_prob * (1.0 - stop_prob)
                else:
                    p_r = remaining_prob
                cdf_prob = cdf_prob + p_r
                newly_exited = (~exited_mask) & ((cdf_prob >= q_thresh) | (r == R - 1))
                if selected_hidden is None:
                    selected_hidden = h.clone()
                else:
                    selected_hidden = torch.where(newly_exited.unsqueeze(-1), h, selected_hidden)
                token_exit_loops = torch.where(
                    newly_exited, torch.full_like(token_exit_loops, float(r + 1)), token_exit_loops
                )
                exited_mask = exited_mask | newly_exited
                if bool(exited_mask.all().item()):
                    break

        # If prefill exited early before running all R loops, zero-init skipped engram_conv slots so decode never KeyErrors
        if is_prefill and m.engram_gates is not None and engram_vec is not None and loops_executed < R:
            for gate_key, gate in m.engram_gates.items():
                k_size = int(gate.short_conv.kernel_size)
                if k_size > 1:
                    for r_miss in range(loops_executed, R):
                        conv_key = (gate_key, r_miss)
                        if conv_key not in state["engram_conv"]:
                            state["engram_conv"][conv_key] = h.new_zeros((bsz, k_size - 1, int(cfg.hidden_size)))

        if do_early_exit and selected_hidden is not None:
            h = selected_hidden
        state["last_step_token_loops"] = token_exit_loops
        state["last_step_loops_executed"] = loops_executed

        # 3. Coda (layers 24..27) + Norm + LM head ONLY on last position
        for idx, layer in enumerate(m.coda):
            residual = h
            h_norm = layer.input_layernorm(h)
            attn_out, new_kv = self._sdpa_cached_dense(
                layer.self_attn,
                h_norm,
                cos,
                sin,
                kv_cache=state["coda_kv"][idx],
                causal_mask_prefill=causal_mask,
                valid_keys_decode=valid_keys if not is_prefill else None,
            )
            state["coda_kv"][idx] = new_kv
            h = residual + attn_out
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        h_last = m.norm(h[:, -1:, :])
        last_logits = m.lm_head(h_last).squeeze(1)  # [B, V]
        return last_logits, state

    @staticmethod
    def _compact_state(state: Dict[str, Any], keep_idx: torch.Tensor) -> None:
        """Drop finished sequences from all incremental caches along dim=0."""
        state["valid_keys"] = state["valid_keys"].index_select(0, keep_idx)
        state["last_pos"] = state["last_pos"].index_select(0, keep_idx)
        if state["tok_hist"].shape[1] > 0:
            state["tok_hist"] = state["tok_hist"].index_select(0, keep_idx)
        state["prelude_kv"] = [
            (kv[0].index_select(0, keep_idx), kv[1].index_select(0, keep_idx)) if kv is not None else None
            for kv in state["prelude_kv"]
        ]
        state["coda_kv"] = [
            (kv[0].index_select(0, keep_idx), kv[1].index_select(0, keep_idx)) if kv is not None else None
            for kv in state["coda_kv"]
        ]
        if state["use_csa2"]:
            state["core_kv"] = [
                (kv[0].index_select(0, keep_idx), kv[1].index_select(0, keep_idx)) if kv is not None else None
                for kv in state["core_kv"]
            ]
            state["core_k_idx"] = [
                ki.index_select(0, keep_idx) if ki is not None else None
                for ki in state["core_k_idx"]
            ]
        else:
            state["core_kv"] = [
                [
                    (kv[0].index_select(0, keep_idx), kv[1].index_select(0, keep_idx)) if kv is not None else None
                    for kv in loop_kvs
                ]
                for loop_kvs in state["core_kv"]
            ]
        for ck, buf in list(state["engram_conv"].items()):
            state["engram_conv"][ck] = buf.index_select(0, keep_idx)
        for lk, kv in list(state.get("core_local_kv", {}).items()):
            state["core_local_kv"][lk] = (kv[0].index_select(0, keep_idx), kv[1].index_select(0, keep_idx))

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_token_lists: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        stop_token_ids: Sequence[int],
        device: torch.device,
        q_threshold: Optional[float] = None,
    ) -> List[List[int]]:
        """Greedy batched generation with left-padding, active-row compaction & optional CDF early exit."""
        bsz = len(prompt_token_lists)
        if bsz == 0:
            self.last_gen_stats = {}
            return []
        R = int(self.model.config.num_loops)
        q_thresh = float(self.model.config.exit_q_threshold if q_threshold is None else q_threshold)
        stop_set = set(int(t) for t in stop_token_ids)
        input_ids, attention_mask, position_ids = build_left_padded_batch(
            prompt_token_lists, pad_token_id=self.pad_token_id, device=device
        )

        outputs: List[List[int]] = [[] for _ in range(bsz)]
        active_orig_indices = list(range(bsz))

        loop_hist = [0] * R
        tok_loops_sum = 0.0
        tok_count = 0
        batch_loops_sum = 0
        decode_steps = 0

        logits, state = self.prefill_and_decode_step(
            input_ids, attention_mask, position_ids, state=None, q_threshold=q_thresh
        )
        prefill_tl = state.get("last_step_token_loops")
        if prefill_tl is not None and prefill_tl.ndim == 2:
            for lv in prefill_tl[:, -1].tolist():
                lp_i = max(1, min(R, int(round(lv))))
                loop_hist[lp_i - 1] += 1
                tok_loops_sum += float(lp_i)
                tok_count += 1

        for step in range(max_new_tokens):
            next_toks = logits.argmax(dim=-1)  # [B_active]
            next_list = next_toks.tolist()

            still_active_local: List[int] = []
            still_active_orig: List[int] = []
            for local_i, orig_i in enumerate(active_orig_indices):
                tok = int(next_list[local_i])
                outputs[orig_i].append(tok)
                if tok not in stop_set:
                    still_active_local.append(local_i)
                    still_active_orig.append(orig_i)

            if not still_active_local or step + 1 >= max_new_tokens:
                break

            if len(still_active_local) < len(active_orig_indices):
                keep_idx = torch.tensor(still_active_local, dtype=torch.long, device=device)
                self._compact_state(state, keep_idx)
                next_toks = next_toks.index_select(0, keep_idx)
                active_orig_indices = still_active_orig

            cur_in = next_toks.unsqueeze(1)
            logits, state = self.prefill_and_decode_step(
                cur_in, attention_mask, position_ids, state=state, q_threshold=q_thresh
            )
            decode_steps += 1
            batch_loops_sum += int(state.get("last_step_loops_executed", R))
            step_tl = state.get("last_step_token_loops")
            if step_tl is not None:
                for lv in step_tl.squeeze(-1).tolist():
                    lp_i = max(1, min(R, int(round(lv))))
                    loop_hist[lp_i - 1] += 1
                    tok_loops_sum += float(lp_i)
                    tok_count += 1

        self.last_gen_stats = {
            "q_threshold": q_thresh,
            "num_loops": R,
            "total_tokens_tracked": tok_count,
            "avg_loops_per_token": round(tok_loops_sum / max(1, tok_count), 4),
            "avg_batch_loops_per_step": round(batch_loops_sum / max(1, decode_steps), 4) if decode_steps > 0 else float(R),
            "loop_exit_hist": loop_hist,
            "loop_exit_fracs": [round(c / max(1, tok_count), 4) for c in loop_hist],
        }
        return outputs


# ---------------------------------------------------------------------------
# 3. Unified Batched Generation & Log-Prob Scoring Wrapper (HF + Custom Looped)
# ---------------------------------------------------------------------------

class UnifiedEvalBackend:
    """Uniform batched generation & MC log-prob scoring for HF `AutoModelForCausalLM` or `Qwen3LoopedCSAEngram`."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        is_looped: bool,
        device: torch.device,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.is_looped = bool(is_looped)
        self.device = device
        self.pad_token_id, self.stop_token_ids = get_stop_token_ids(tokenizer)
        self._looped_gen = LoopedIncrementalGenerator(model, self.pad_token_id) if is_looped else None

    @torch.no_grad()
    def generate_texts(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        batch_size: int = 32,
        desc: str = "",
    ) -> List[Dict[str, Any]]:
        """Length-sorted batched greedy generation returning original-order records."""
        n = len(prompts)
        if n == 0:
            return []

        encoded = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        order = sorted(range(n), key=lambda i: len(encoded[i]))
        results: List[Optional[Dict[str, Any]]] = [None] * n
        stop_set = set(self.stop_token_ids)

        t_start = time.perf_counter()
        for b_start in range(0, n, max(1, batch_size)):
            idxs = order[b_start : b_start + max(1, batch_size)]
            batch_seqs = [encoded[i] for i in idxs]

            if self.is_looped:
                assert self._looped_gen is not None
                gen_id_lists = self._looped_gen.generate_batch(
                    batch_seqs,
                    max_new_tokens=max_new_tokens,
                    stop_token_ids=self.stop_token_ids,
                    device=self.device,
                )
            else:
                input_ids, attention_mask, position_ids = build_left_padded_batch(
                    batch_seqs, pad_token_id=self.pad_token_id, device=self.device
                )
                in_len = input_ids.shape[1]
                gen_out = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.pad_token_id,
                    eos_token_id=self.stop_token_ids,
                    use_cache=True,
                )
                gen_id_lists = []
                for row_i in range(len(idxs)):
                    raw_gen = gen_out[row_i, in_len:].tolist()
                    trimmed: List[int] = []
                    for tok in raw_gen:
                        trimmed.append(int(tok))
                        if int(tok) in stop_set:
                            break
                    gen_id_lists.append(trimmed)

            for orig_i, g_ids in zip(idxs, gen_id_lists):
                clean_ids = [t for t in g_ids if t not in stop_set]
                raw_text = self.tokenizer.decode(clean_ids, skip_special_tokens=False)
                visible_text, had_open, had_close = strip_think_block(raw_text)
                results[orig_i] = {
                    "raw_text": raw_text,
                    "visible_text": visible_text,
                    "generated_tokens": len(g_ids),
                    "stopped_cleanly": bool(g_ids and g_ids[-1] in stop_set),
                    "had_think_open": had_open,
                    "had_think_close": had_close,
                }

            done = min(n, b_start + max(1, batch_size))
            if desc and (done == n or (b_start // max(1, batch_size)) % 5 == 0):
                el = time.perf_counter() - t_start
                print(f"    [{desc}] {done}/{n} generated ({el:.1f}s)", flush=True)

        return [r for r in results if r is not None]

    @torch.no_grad()
    def score_mc_choices(
        self,
        prompts: Sequence[str],
        choice_token_ids: Sequence[int],
        *,
        batch_size: int = 32,
        desc: str = "",
    ) -> List[int]:
        """Single-forward-pass batched log-prob argmax over `choice_token_ids`."""
        n = len(prompts)
        if n == 0:
            return []

        encoded = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        order = sorted(range(n), key=lambda i: len(encoded[i]))
        preds = [0] * n
        choice_idx_t = torch.tensor(list(choice_token_ids), dtype=torch.long, device=self.device)

        t_start = time.perf_counter()
        for b_start in range(0, n, max(1, batch_size)):
            idxs = order[b_start : b_start + max(1, batch_size)]
            batch_seqs = [encoded[i] for i in idxs]
            input_ids, attention_mask, position_ids = build_left_padded_batch(
                batch_seqs, pad_token_id=self.pad_token_id, device=self.device
            )

            if self.is_looped:
                assert self._looped_gen is not None
                last_logits, _ = self._looped_gen.prefill_and_decode_step(
                    input_ids, attention_mask, position_ids, state=None
                )
            else:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                last_logits = out.logits[:, -1, :]

            choice_logits = last_logits.float().index_select(-1, choice_idx_t)  # [B, C]
            best = choice_logits.argmax(dim=-1).tolist()
            for orig_i, b_choice in zip(idxs, best):
                preds[orig_i] = int(b_choice)

            done = min(n, b_start + max(1, batch_size))
            if desc and (done == n or (b_start // max(1, batch_size)) % 20 == 0):
                el = time.perf_counter() - t_start
                print(f"    [{desc}] {done}/{n} scored ({el:.1f}s)", flush=True)

        return preds


# ---------------------------------------------------------------------------
# 4. Strict Numerical Parity Unit Test (Left-Padded Batched == Unpadded B=1)
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_batched_left_pad_parity(
    model: Optional[Qwen3LoopedCSAEngram] = None,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    decode_steps: int = 4,
    atol: Optional[float] = None,
    min_cosine_sim: float = 0.9995,
) -> Dict[str, Any]:
    """Verify exact numerical parity between:
      1. Unbatched `B=1` full `model.forward()` from scratch,
      2. Batched `B=2` left-padded full `model.forward()`, and
      3. Batched `B=2` left-padded `LoopedIncrementalGenerator` (prefill + multi-step decode),
    across `sparse_fp4` (with Engram non-zero `W_out` weights active and `csa2_top_k < seq_len`)!
    """
    dev = device or (torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu"))
    created_tiny = False
    if model is None:
        created_tiny = True
        torch.manual_seed(1234)
        cfg = Qwen3LoopedCSAEngramConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_prelude_layers=2,
            num_core_layers=2,
            num_coda_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_loops=3,
            engram_enabled=True,
            engram_zero_init=False,
            engram_table_size=127,
            engram_head_dim=16,
            engram_num_heads=2,
            engram_ngram_orders=(2, 3),
            engram_conv_kernel_size=4,
            csa2_mode="sparse_fp4",
            csa2_indexer_dim=16,
            csa2_top_k=6,
            csa2_local_window=4,
            csa2_fp4_group_size=16,
            fused_linear_ce=False,
        )
        model = Qwen3LoopedCSAEngram(cfg).to(device=dev, dtype=dtype)
        # Non-zero W_out so Engram & ShortConv differences would immediately surface!
        assert model.engram_gates is not None
        for gate in model.engram_gates.values():
            torch.nn.init.normal_(gate.w_out.weight, mean=0.0, std=0.05)
        enable_csa2_indexers(model)
        model.eval()
        pad_id = 0
        seq_a = [12, 34, 56, 78, 90, 11, 22, 33, 44, 55, 66, 77]       # len 12 (> local_window & > top_k)
        seq_b = [99, 88, 77, 66, 55, 44, 33]                            # len 7 (left-padded by 5!)
    else:
        model.eval()
        pad_id = int(model.config.eos_token_id)
        seq_a = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 9707, 151645]
        seq_b = [151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]

    # 1) Unbatched B=1 reference prefill + greedy decode via full `model.forward()`
    ref_prefill_logits: List[torch.Tensor] = []
    ref_greedy_seqs: List[List[int]] = []
    ref_step_logits: List[List[torch.Tensor]] = []
    for seq in (seq_a, seq_b):
        cur = torch.tensor([seq], dtype=torch.long, device=dev)
        out0 = model(input_ids=cur, q_threshold=1.0)
        assert out0.logits is not None
        ref_prefill_logits.append(out0.logits[0, -1, :].float())

        gen_toks: List[int] = []
        step_lg: List[torch.Tensor] = []
        for s in range(decode_steps):
            out_s = out0 if s == 0 else model(input_ids=cur, q_threshold=1.0)
            assert out_s.logits is not None
            lg = out_s.logits[0, -1, :].float()
            step_lg.append(lg)
            nxt = int(lg.argmax(dim=-1).item())
            gen_toks.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
        ref_greedy_seqs.append(gen_toks)
        ref_step_logits.append(step_lg)

    # 2) Batched B=2 left-padded full `model.forward()` prefill check
    in_ids, attn_mask, pos_ids = build_left_padded_batch([seq_a, seq_b], pad_token_id=pad_id, device=dev)
    batched_full_out = model(input_ids=in_ids, attention_mask=attn_mask, position_ids=pos_ids, q_threshold=1.0)
    assert batched_full_out.logits is not None
    full_prefill_diff_a = float((batched_full_out.logits[0, -1, :].float() - ref_prefill_logits[0]).abs().max().item())
    full_prefill_diff_b = float((batched_full_out.logits[1, -1, :].float() - ref_prefill_logits[1]).abs().max().item())

    # 3) Batched B=2 left-padded `LoopedIncrementalGenerator` prefill + multi-step decode
    gen = LoopedIncrementalGenerator(model, pad_token_id=pad_id)
    lg_inc, state = gen.prefill_and_decode_step(in_ids, attn_mask, pos_ids, state=None)
    inc_vs_batched_prefill_diff = float(
        (lg_inc.float() - batched_full_out.logits[:, -1, :].float()).abs().max().item()
    )
    inc_vs_batched_prefill_cos = float(
        F.cosine_similarity(lg_inc.float(), batched_full_out.logits[:, -1, :].float(), dim=-1).min().item()
    )
    inc_max_diffs = [0.0, 0.0]
    min_cos = 1.0
    inc_toks: List[List[int]] = [[], []]
    for s in range(decode_steps):
        for bi in (0, 1):
            # Only compare logits against B=1 ref when prefixes up to step s match
            if inc_toks[bi][:s] == ref_greedy_seqs[bi][:s]:
                d = float((lg_inc[bi].float() - ref_step_logits[bi][s]).abs().max().item())
                inc_max_diffs[bi] = max(inc_max_diffs[bi], d)
                cos_v = float(
                    F.cosine_similarity(
                        lg_inc[bi].float().unsqueeze(0), ref_step_logits[bi][s].unsqueeze(0), dim=-1
                    ).item()
                )
                min_cos = min(min_cos, cos_v)
        nxt_t = lg_inc.argmax(dim=-1)
        inc_toks[0].append(int(nxt_t[0].item()))
        inc_toks[1].append(int(nxt_t[1].item()))
        if s + 1 < decode_steps:
            lg_inc, state = gen.prefill_and_decode_step(nxt_t.unsqueeze(1), attn_mask, pos_ids, state=state)

    # Also test `generate_batch` with active-row compaction (force early stop on row 0 after step 0)
    gen_batch_out = gen.generate_batch([seq_a, seq_b], max_new_tokens=decode_steps, stop_token_ids=[-1], device=dev)
    exact_greedy_match = (inc_toks == ref_greedy_seqs) and (gen_batch_out == ref_greedy_seqs)

    # Test active-row compaction specifically (stop row 0 on its actual 1st batched token)
    forced_stop = [inc_toks[0][0]]
    compacted_out = gen.generate_batch([seq_a, seq_b], max_new_tokens=decode_steps, stop_token_ids=forced_stop, device=dev)
    compaction_ok = (compacted_out[0] == [inc_toks[0][0]]) and (
        compacted_out[1] == inc_toks[1]
        or (inc_toks[0][0] in inc_toks[1] and compacted_out[1][-1] == inc_toks[0][0])
    )

    param_dtype = model.embed_tokens.weight.dtype
    eff_atol = atol if atol is not None else (1e-4 if param_dtype == torch.float32 else None)
    max_overall_diff = max(full_prefill_diff_a, full_prefill_diff_b, inc_max_diffs[0], inc_max_diffs[1])
    res = {
        "created_tiny_model": created_tiny,
        "csa2_mode": model.config.csa2_mode,
        "dtype": str(param_dtype),
        "full_forward_leftpad_max_diff_unpadded_row": round(full_prefill_diff_a, 8),
        "full_forward_leftpad_max_diff_padded_row": round(full_prefill_diff_b, 8),
        "incremental_leftpad_max_diff_unpadded_row": round(inc_max_diffs[0], 8),
        "incremental_leftpad_max_diff_padded_row": round(inc_max_diffs[1], 8),
        "incremental_vs_batched_full_prefill_diff": round(inc_vs_batched_prefill_diff, 8),
        "incremental_vs_batched_full_prefill_cos": round(inc_vs_batched_prefill_cos, 6),
        "max_overall_logit_diff": round(max_overall_diff, 8),
        "min_logit_cosine_similarity": round(min_cos, 6),
        "exact_greedy_token_match": bool(exact_greedy_match),
        "active_row_compaction_ok": bool(compaction_ok),
        "ref_greedy_tokens": ref_greedy_seqs,
        "inc_greedy_tokens": inc_toks,
    }
    is_bf16_fp4 = (param_dtype == torch.bfloat16) and (str(model.config.csa2_mode) == "sparse_fp4")
    if not exact_greedy_match and not is_bf16_fp4:
        raise AssertionError(f"Batched left-padded greedy tokens mismatch! {res}")
    if not compaction_ok:
        raise AssertionError(f"Active-row compaction mismatch! {res}")
    prefill_atol = 1e-4 if param_dtype == torch.float32 else 0.5
    if inc_vs_batched_prefill_diff > prefill_atol or inc_vs_batched_prefill_cos < 0.9999:
        raise AssertionError(
            f"Incremental vs batched full prefill mismatch (diff={inc_vs_batched_prefill_diff}, "
            f"cos={inc_vs_batched_prefill_cos})! {res}"
        )
    if eff_atol is not None and max_overall_diff > eff_atol:
        raise AssertionError(f"Batched left-padded max_overall_logit_diff={max_overall_diff} > atol={eff_atol}! {res}")
    eff_min_cos = min(min_cosine_sim, 0.99) if is_bf16_fp4 else min_cosine_sim
    if min_cos < eff_min_cos:
        raise AssertionError(f"Batched left-padded min_cosine_similarity={min_cos} < {eff_min_cos}! {res}")
    return res


# ---------------------------------------------------------------------------
# 5. MMLU-Redux-2.0 & GPQA-Diamond (Multiple-Choice Log-Prob)
# ---------------------------------------------------------------------------

def _get_mc_choice_token_ids(tokenizer: Any) -> Tuple[str, List[int]]:
    """Return `(assistant_prefix, [id_A, id_B, id_C, id_D])` using single-token choices."""
    # Prefer leading-space tokens (" A", " B", " C", " D") after "Answer:" (clean BPE boundary)
    spaced = [tokenizer.encode(f" {ch}", add_special_tokens=False) for ch in ("A", "B", "C", "D")]
    if all(len(x) == 1 for x in spaced):
        return "<think>\n\n</think>\n\nAnswer:", [int(x[0]) for x in spaced]
    bare = [tokenizer.encode(ch, add_special_tokens=False) for ch in ("A", "B", "C", "D")]
    if all(len(x) == 1 for x in bare):
        return "<think>\n\n</think>\n\nAnswer: ", [int(x[0]) for x in bare]
    raise RuntimeError(f"Could not resolve single-token A/B/C/D IDs: spaced={spaced}, bare={bare}")


def _format_mc_prompt(question: str, choices: Sequence[str], assistant_prefix: str) -> str:
    letters = ("A", "B", "C", "D")
    opts = "\n".join(f"{let}. {str(c).strip()}" for let, c in zip(letters, choices))
    user_txt = (
        "Answer the following multiple-choice question by selecting the letter (A, B, C, or D) "
        "of the correct option.\n\n"
        f"Question: {question.strip()}\n{opts}"
    )
    return format_chatml_prompt([("user", user_txt)], assistant_prefix=assistant_prefix)


_MMLU_REDUX_SUBJECTS: Tuple[str, ...] = (
    "abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge",
    "college_biology", "college_chemistry", "college_computer_science", "college_mathematics",
    "college_medicine", "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics", "formal_logic",
    "global_facts", "high_school_biology", "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology", "high_school_statistics",
    "high_school_us_history", "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies", "machine_learning", "management",
    "marketing", "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios",
    "nutrition", "philosophy", "prehistory", "professional_accounting", "professional_law",
    "professional_medicine", "professional_psychology", "public_relations", "security_studies",
    "sociology", "us_foreign_policy", "virology", "world_religions",
)


def _get_mmlu_redux_subjects() -> List[str]:
    """Resolve all 57 MMLU-Redux-2.0 subject configs cleanly in both online and offline HF modes."""
    from datasets import get_dataset_config_names

    try:
        cfgs = sorted(get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0"))
        if len(cfgs) >= 50 and cfgs != ["default"]:
            return cfgs
    except Exception:
        pass
    cache_root = os.environ.get("HF_DATASETS_CACHE") or str(Path(os.environ.get("HF_HOME", "")) / "datasets")
    cache_dir = Path(cache_root) / "edinburgh-dawg___mmlu-redux-2.0"
    if cache_dir.is_dir():
        cached = sorted(p.name for p in cache_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        if len(cached) >= 50:
            return cached
    return list(_MMLU_REDUX_SUBJECTS)


def eval_mmlu_redux(
    backend: UnifiedEvalBackend,
    *,
    max_samples: Optional[int] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    from datasets import load_dataset
    from datasets.utils import logging as ds_logging

    prev_verbosity = ds_logging.get_verbosity()
    ds_logging.set_verbosity_error()
    t0 = time.perf_counter()
    try:
        subjects = _get_mmlu_redux_subjects()
        asst_prefix, choice_ids = _get_mc_choice_token_ids(backend.tokenizer)

        items: List[Tuple[str, str, int, str]] = []  # (subject, prompt, gold_idx, status)
        ok_count = 0
        corrected_count = 0
        dropped_count = 0

        for subj in subjects:
            ds = load_dataset("edinburgh-dawg/mmlu-redux-2.0", subj, split="test")
            for row in ds:
                et = row.get("error_type")
                choices = row.get("choices") or []
                if len(choices) != 4:
                    dropped_count += 1
                    continue
                if et in (None, "ok"):
                    gold = int(row["answer"])
                    ok_count += 1
                    status = "ok"
                elif et == "wrong_groundtruth" and row.get("correct_answer") is not None:
                    raw_ca = str(row["correct_answer"]).strip().upper()
                    if raw_ca in ("0", "1", "2", "3"):
                        gold = int(raw_ca)
                    elif raw_ca in ("A", "B", "C", "D"):
                        gold = ("A", "B", "C", "D").index(raw_ca)
                    else:
                        dropped_count += 1
                        continue
                    corrected_count += 1
                    status = "corrected"
                else:
                    dropped_count += 1
                    continue
                if 0 <= gold <= 3:
                    items.append((subj, _format_mc_prompt(row["question"], choices, asst_prefix), gold, status))
    finally:
        ds_logging.set_verbosity(prev_verbosity)

    if max_samples is not None and max_samples > 0 and len(items) > max_samples:
        # Deterministic stratified subsample across subjects
        step = max(1, len(items) // max_samples)
        items = items[::step][:max_samples]

    prompts = [it[1] for it in items]
    preds = backend.score_mc_choices(prompts, choice_ids, batch_size=batch_size, desc="MMLU-Redux-2.0")

    correct = 0
    subj_correct: Dict[str, int] = defaultdict(int)
    subj_total: Dict[str, int] = defaultdict(int)
    for (subj, _, gold, _), pred in zip(items, preds):
        subj_total[subj] += 1
        if pred == gold:
            correct += 1
            subj_correct[subj] += 1

    micro_acc = correct / max(1, len(items))
    macro_acc = sum(subj_correct[s] / subj_total[s] for s in subj_total) / max(1, len(subj_total))
    return {
        "dataset": "edinburgh-dawg/mmlu-redux-2.0",
        "subjects_evaluated": len(subj_total),
        "total_clean_pool": ok_count + corrected_count,
        "ok_pool": ok_count,
        "wrong_groundtruth_corrected_pool": corrected_count,
        "error_rows_filtered": dropped_count,
        "evaluated": len(items),
        "correct": correct,
        "accuracy": round(micro_acc, 4),
        "macro_subject_accuracy": round(macro_acc, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def eval_gpqa_diamond(
    backend: UnifiedEvalBackend,
    *,
    max_samples: Optional[int] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset("Wanfq/gpqa", "gpqa_diamond", split="train")
    asst_prefix, choice_ids = _get_mc_choice_token_ids(backend.tokenizer)

    items: List[Tuple[str, str, int]] = []  # (domain, prompt, gold_idx)
    for idx, row in enumerate(ds):
        q = str(row["Question"]).strip()
        corr = str(row["Correct Answer"]).strip()
        opts = [
            corr,
            str(row["Incorrect Answer 1"]).strip(),
            str(row["Incorrect Answer 2"]).strip(),
            str(row["Incorrect Answer 3"]).strip(),
        ]
        rng = random.Random(42 + idx)
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        shuffled = [opts[p] for p in perm]
        gold = perm.index(0)
        dom = str(row.get("High-level domain") or "Unknown")
        items.append((dom, _format_mc_prompt(q, shuffled, asst_prefix), gold))

    if max_samples is not None and max_samples > 0 and len(items) > max_samples:
        items = items[:max_samples]

    prompts = [it[1] for it in items]
    preds = backend.score_mc_choices(prompts, choice_ids, batch_size=batch_size, desc="GPQA-Diamond")

    correct = 0
    dom_corr: Dict[str, int] = defaultdict(int)
    dom_tot: Dict[str, int] = defaultdict(int)
    per_item_correct: List[bool] = []
    for (dom, _, gold), pred in zip(items, preds):
        dom_tot[dom] += 1
        ok = pred == gold
        per_item_correct.append(bool(ok))
        if ok:
            correct += 1
            dom_corr[dom] += 1

    return {
        "dataset": "Wanfq/gpqa (gpqa_diamond)",
        "evaluated": len(items),
        "correct": correct,
        "accuracy": round(correct / max(1, len(items)), 4),
        "by_domain": {d: round(dom_corr[d] / max(1, dom_tot[d]), 4) for d in sorted(dom_tot)},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "_per_item_correct": per_item_correct,
    }


# ---------------------------------------------------------------------------
# 6. GSM8K & MATH-500 (Math Extraction & Symbolic/Numeric Equivalence)
# ---------------------------------------------------------------------------

def extract_last_boxed(text: str) -> Optional[str]:
    """Extract content of the last balanced `\\boxed{...}` (or `\\fbox{...}`) in `text`."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
    if idx < 0:
        return None
    brace_start = text.find("{", idx)
    if brace_start < 0:
        return None
    depth = 0
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : i].strip()
    return None


def _parse_numeric(s: str) -> Optional[float]:
    if not s:
        return None
    t = s.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    t = t.rstrip(".")
    # Handle \frac{a}{b}
    m_frac = re.fullmatch(r"(-?)\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", t)
    if m_frac:
        try:
            sign = -1.0 if m_frac.group(1) == "-" else 1.0
            num = float(m_frac.group(2))
            den = float(m_frac.group(3))
            if den != 0.0:
                return sign * (num / den)
        except Exception:
            pass
    if "/" in t and re.fullmatch(r"-?\d+(?:\.\d+)?/-?\d+(?:\.\d+)?", t):
        try:
            num_s, den_s = t.split("/", 1)
            den = float(den_s)
            if den != 0.0:
                return float(num_s) / den
        except Exception:
            pass
    try:
        return float(t)
    except Exception:
        return None


def extract_gsm8k_answer(text: str) -> Optional[str]:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    m_hash = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", text)
    if m_hash:
        return m_hash[-1]
    m_ans = re.findall(
        r"(?:final answer|the answer is|answer:|therefore,? the answer is)\s*[:=]?\s*\$?([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if m_ans:
        return m_ans[-1]
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1] if nums else None


def normalize_math_latex(s: str) -> str:
    if s is None:
        return ""
    t = str(s).strip()
    t = t.strip("$").strip()
    for cmd in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad"):
        t = t.replace(cmd, "")
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = re.sub(r"\\text\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", t)
    t = t.replace("\\%", "%").replace("\\$", "").replace("$", "")
    # Remove thousands commas inside numbers (not tuple commas like (3, pi/2))
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"\s+", "", t)
    t = t.rstrip(".")
    # Strip trailing degree/unit wrappers if identical
    if t.endswith("^\\circ"):
        t = t[:-6]
    return t


def math_answers_equal(pred: Optional[str], gold: Optional[str]) -> bool:
    if pred is None or gold is None:
        return False
    p_norm = normalize_math_latex(pred)
    g_norm = normalize_math_latex(gold)
    if not p_norm or not g_norm:
        return False
    if p_norm == g_norm:
        return True
    p_num = _parse_numeric(p_norm)
    g_num = _parse_numeric(g_norm)
    if p_num is not None and g_num is not None:
        return math.isclose(p_num, g_num, rel_tol=1e-4, abs_tol=1e-5)

    # Optional sympy equivalence for simple algebraic LaTeX expressions
    try:
        import sympy

        def _to_sympy(expr: str) -> Any:
            s = expr
            # Convert \frac{a}{b} -> ((a)/(b))
            for _ in range(4):
                new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
                if new_s == s:
                    break
                s = new_s
            s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
            s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
            if "\\" in s or len(s) > 80:
                return None
            return sympy.sympify(s)

        sp_p = _to_sympy(p_norm)
        sp_g = _to_sympy(g_norm)
        if sp_p is not None and sp_g is not None:
            diff = sympy.simplify(sp_p - sp_g)
            return bool(diff == 0)
    except Exception:
        pass
    return False


def eval_gsm8k(
    backend: UnifiedEvalBackend,
    *,
    max_samples: Optional[int] = None,
    max_new_tokens: int = 1024,
    batch_size: int = 32,
) -> Dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = list(ds)
    if max_samples is not None and max_samples > 0 and len(rows) > max_samples:
        rows = rows[:max_samples]

    prompts = [
        format_chatml_prompt(
            [
                (
                    "user",
                    "Solve the following math problem step by step. Put your final numerical answer inside \\boxed{}.\n\n"
                    + str(r["question"]).strip(),
                )
            ]
        )
        for r in rows
    ]
    gens = backend.generate_texts(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, desc="GSM8K")

    correct = 0
    think_open_cnt = 0
    think_close_cnt = 0
    unclosed_think_cnt = 0
    truncated_cnt = 0
    total_gen_toks = 0
    per_item_correct: List[bool] = []
    per_item_truncated: List[bool] = []
    per_item_unclosed_think: List[bool] = []
    for r, g in zip(rows, gens):
        gold = extract_gsm8k_answer(str(r["answer"]))
        candidate_text = g["visible_text"] if g["visible_text"] else g["raw_text"]
        pred = extract_gsm8k_answer(candidate_text)
        ok = math_answers_equal(pred, gold)
        per_item_correct.append(bool(ok))
        if ok:
            correct += 1
        h_open = bool(g["had_think_open"])
        h_close = bool(g["had_think_close"])
        unclosed = h_open and not h_close
        trunc = not bool(g["stopped_cleanly"])
        per_item_truncated.append(trunc)
        per_item_unclosed_think.append(unclosed)
        think_open_cnt += int(h_open)
        think_close_cnt += int(h_close)
        unclosed_think_cnt += int(unclosed)
        truncated_cnt += int(trunc)
        total_gen_toks += int(g["generated_tokens"])

    n = max(1, len(rows))
    return {
        "dataset": "openai/gsm8k (main/test)",
        "evaluated": len(rows),
        "correct": correct,
        "accuracy": round(correct / n, 4),
        "max_new_tokens": int(max_new_tokens),
        "avg_generated_tokens": round(total_gen_toks / n, 1),
        "truncation_rate": round(truncated_cnt / n, 4),
        "unclosed_think_rate": round(unclosed_think_cnt / n, 4),
        "think_open_rate": round(think_open_cnt / n, 4),
        "think_close_rate": round(think_close_cnt / n, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "_per_item_correct": per_item_correct,
        "_per_item_truncated": per_item_truncated,
        "_per_item_unclosed_think": per_item_unclosed_think,
    }


def eval_math500(
    backend: UnifiedEvalBackend,
    *,
    max_samples: Optional[int] = None,
    max_new_tokens: int = 3072,
    batch_size: int = 32,
) -> Dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = list(ds)
    if max_samples is not None and max_samples > 0 and len(rows) > max_samples:
        rows = rows[:max_samples]

    prompts = [
        format_chatml_prompt(
            [
                (
                    "user",
                    "Solve the following mathematics problem step by step. Put your final answer inside \\boxed{}.\n\n"
                    + str(r["problem"]).strip(),
                )
            ]
        )
        for r in rows
    ]
    gens = backend.generate_texts(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, desc="MATH-500")

    correct = 0
    lvl_corr: Dict[int, int] = defaultdict(int)
    lvl_tot: Dict[int, int] = defaultdict(int)
    think_open_cnt = 0
    think_close_cnt = 0
    unclosed_think_cnt = 0
    truncated_cnt = 0
    total_gen_toks = 0
    per_item_correct: List[bool] = []
    per_item_truncated: List[bool] = []
    per_item_unclosed_think: List[bool] = []

    for r, g in zip(rows, gens):
        gold = str(r["answer"]).strip()
        cand = g["visible_text"] if g["visible_text"] else g["raw_text"]
        pred = extract_last_boxed(cand)
        if pred is None:
            pred = extract_gsm8k_answer(cand)
        lvl = int(r.get("level", 0))
        lvl_tot[lvl] += 1
        ok = math_answers_equal(pred, gold)
        per_item_correct.append(bool(ok))
        if ok:
            correct += 1
            lvl_corr[lvl] += 1
        h_open = bool(g["had_think_open"])
        h_close = bool(g["had_think_close"])
        unclosed = h_open and not h_close
        trunc = not bool(g["stopped_cleanly"])
        per_item_truncated.append(trunc)
        per_item_unclosed_think.append(unclosed)
        think_open_cnt += int(h_open)
        think_close_cnt += int(h_close)
        unclosed_think_cnt += int(unclosed)
        truncated_cnt += int(trunc)
        total_gen_toks += int(g["generated_tokens"])

    n = max(1, len(rows))
    return {
        "dataset": "HuggingFaceH4/MATH-500 (test)",
        "evaluated": len(rows),
        "correct": correct,
        "accuracy": round(correct / n, 4),
        "by_level": {f"level_{lv}": round(lvl_corr[lv] / max(1, lvl_tot[lv]), 4) for lv in sorted(lvl_tot)},
        "max_new_tokens": int(max_new_tokens),
        "avg_generated_tokens": round(total_gen_toks / n, 1),
        "truncation_rate": round(truncated_cnt / n, 4),
        "unclosed_think_rate": round(unclosed_think_cnt / n, 4),
        "think_open_rate": round(think_open_cnt / n, 4),
        "think_close_rate": round(think_close_cnt / n, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "_per_item_correct": per_item_correct,
        "_per_item_truncated": per_item_truncated,
        "_per_item_unclosed_think": per_item_unclosed_think,
    }


# ---------------------------------------------------------------------------
# 7. IFEval (Complete Deterministic 25-Instruction Programmatic Verifier)
# ---------------------------------------------------------------------------

def _ifeval_compare(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "less than":
        return actual < target
    if rel == "at least":
        return actual >= target
    if rel == "at most":
        return actual <= target
    return actual >= target


def _ifeval_count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _ifeval_count_sentences(text: str) -> int:
    s = text.strip()
    if not s:
        return 0
    # Split on sentence-ending punctuation followed by whitespace/EOF (skip common abbreviations)
    cleaned = re.sub(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", "ABBR", s)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if p.strip()]
    return len(parts)


_SCRIPT_RANGES: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "ar": ((0x0600, 0x06FF),),
    "fa": ((0x0600, 0x06FF),),
    "ur": ((0x0600, 0x06FF),),
    "he": ((0x0590, 0x05FF),),
    "ru": ((0x0400, 0x04FF),),
    "bg": ((0x0400, 0x04FF),),
    "uk": ((0x0400, 0x04FF),),
    "hi": ((0x0900, 0x097F),),
    "mr": ((0x0900, 0x097F),),
    "ne": ((0x0900, 0x097F),),
    "bn": ((0x0980, 0x09FF),),
    "pa": ((0x0A00, 0x0A7F),),
    "gu": ((0x0A80, 0x0AFF),),
    "ta": ((0x0B80, 0x0BFF),),
    "te": ((0x0C00, 0x0C7F),),
    "kn": ((0x0C80, 0x0CFF),),
    "ml": ((0x0D00, 0x0D7F),),
    "th": ((0x0E00, 0x0E7F),),
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),
    "ja": ((0x3040, 0x30FF), (0x4E00, 0x9FFF)),
    "zh": ((0x4E00, 0x9FFF),),
    "zh-cn": ((0x4E00, 0x9FFF),),
    "zh-tw": ((0x4E00, 0x9FFF),),
    "el": ((0x0370, 0x03FF),),
}

_LATIN_STOPWORDS: Dict[str, set[str]] = {
    "en": {"the", "and", "is", "in", "to", "of", "for", "with", "that", "this", "are", "was", "have"},
    "es": {"el", "la", "los", "las", "de", "que", "en", "para", "con", "por", "una", "del", "como"},
    "fr": {"le", "la", "les", "de", "des", "et", "est", "dans", "pour", "avec", "une", "qui", "que"},
    "de": {"der", "die", "das", "und", "ist", "ein", "eine", "mit", "für", "auf", "nicht", "von", "zu"},
    "it": {"il", "la", "di", "che", "per", "con", "una", "sono", "della", "delle", "nel", "gli"},
    "pt": {"o", "a", "os", "as", "de", "que", "em", "para", "com", "uma", "por", "não", "dos"},
    "nl": {"de", "het", "een", "van", "en", "in", "op", "met", "voor", "dat", "zijn", "niet"},
    "fi": {"ja", "on", "ei", "se", "että", "oli", "kun", "mutta", "niin", "hän", "ovat", "myös"},
    "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "au", "lakini", "kama", "za", "la", "kutoka"},
    "id": {"yang", "dan", "di", "dari", "untuk", "dengan", "pada", "adalah", "ini", "tidak", "ke"},
    "vi": {"của", "và", "là", "có", "trong", "được", "cho", "với", "một", "không", "những", "các"},
    "pl": {"i", "w", "na", "z", "do", "nie", "się", "jest", "to", "że", "od", "oraz"},
    "tr": {"ve", "bir", "bu", "için", "ile", "da", "de", "olarak", "daha", "çok", "olan"},
}


def _ifeval_check_language(text: str, lang_code: str) -> bool:
    code = (lang_code or "en").strip().lower()
    if not text.strip():
        return False
    try:
        import langdetect

        detected = langdetect.detect(text).lower()
        return detected == code or detected.split("-")[0] == code.split("-")[0]
    except Exception:
        pass

    # Deterministic script-range + Latin stopword fallback
    if code in _SCRIPT_RANGES:
        ranges = _SCRIPT_RANGES[code]
        alpha_chars = [ch for ch in text if ch.isalpha()]
        if not alpha_chars:
            return False
        in_script = sum(1 for ch in alpha_chars if any(lo <= ord(ch) <= hi for lo, hi in ranges))
        return (in_script / len(alpha_chars)) >= 0.35

    words = re.findall(r"[a-zA-ZÀ-ÿđĐ]+", text.lower())
    if not words:
        return False
    target_stops = _LATIN_STOPWORDS.get(code.split("-")[0])
    if target_stops is None:
        return True
    scores = {lc: sum(1 for w in words if w in sw) for lc, sw in _LATIN_STOPWORDS.items()}
    best_lang = max(scores, key=lambda lc: scores[lc])
    return best_lang == code.split("-")[0] and scores[best_lang] >= 1


def check_ifeval_instruction(text: str, inst_id: str, kwargs: Dict[str, Any]) -> bool:
    """Deterministic programmatic verifier covering all 25 official Google IFEval instruction types."""
    kw = kwargs or {}
    s = text or ""

    if inst_id == "punctuation:no_comma":
        return "," not in s

    if inst_id == "detectable_format:number_highlighted_sections":
        num_h = int(kw.get("num_highlights") or 1)
        # Match *text* or **text** highlights (non-empty)
        highlights = re.findall(r"\*\*[^\n*]+\*\*|\*[^\n*]+\*", s)
        return len(highlights) >= num_h

    if inst_id == "length_constraints:number_words":
        return _ifeval_compare(_ifeval_count_words(s), int(kw.get("num_words") or 0), str(kw.get("relation") or "at least"))

    if inst_id == "length_constraints:number_sentences":
        return _ifeval_compare(
            _ifeval_count_sentences(s), int(kw.get("num_sentences") or 0), str(kw.get("relation") or "at least")
        )

    if inst_id == "length_constraints:number_paragraphs":
        num_p = int(kw.get("num_paragraphs") or 1)
        # Official IFEval splits on markdown divider `***`
        parts = [p.strip() for p in re.split(r"\s?\*\*\*\s?", s) if p.strip()]
        if "***" in s:
            return len(parts) == num_p
        # Also allow strict double-newline check to fail when divider missing (official behavior)
        return False

    if inst_id == "length_constraints:nth_paragraph_first_word":
        num_p = int(kw.get("num_paragraphs") or 1)
        nth = int(kw.get("nth_paragraph") or 1)
        first_word = str(kw.get("first_word") or "").strip().lower()
        paras = [p.strip() for p in re.split(r"\n\n+", s.strip()) if p.strip()]
        if len(paras) != num_p or nth < 1 or nth > len(paras):
            return False
        m_w = re.match(r"[\W_]*([A-Za-z0-9']+)", paras[nth - 1])
        return bool(m_w and m_w.group(1).lower() == first_word)

    if inst_id == "detectable_format:number_bullet_lists":
        num_b = int(kw.get("num_bullets") or 1)
        bullets = re.findall(r"^\s*\*[^*\n].*$|^\s*-[^-\n].*$", s, flags=re.MULTILINE)
        return len(bullets) == num_b

    if inst_id == "detectable_format:json_format":
        cand = s.strip()
        m_fence = re.match(r"^```(?:json|JSON)?\s*\n(.*?)\n```\s*$", cand, re.DOTALL)
        if m_fence:
            cand = m_fence.group(1).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False

    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^\n]+>>", s))

    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        num_s = int(kw.get("num_sections") or 1)
        pattern = re.escape(splitter) + r"\s+\d+"
        return len(re.findall(pattern, s)) >= num_s

    if inst_id == "detectable_format:constrained_response":
        stripped = s.strip()
        return any(opt in stripped for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))

    if inst_id == "detectable_content:number_placeholders":
        num_ph = int(kw.get("num_placeholders") or 1)
        return len(re.findall(r"\[[^\]]+\]", s)) >= num_ph

    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        if marker.upper() == "P.P.S":
            pat = r"\s+p\.\s?p\.\s?s.*$"
        elif marker.upper() == "P.S.":
            pat = r"\s+p\.\s?s\..*$"
        else:
            pat = r"\s+" + re.escape(marker.lower()) + r".*$"
        return bool(re.search(pat, s.lower(), flags=re.MULTILINE))

    if inst_id == "keywords:existence":
        kws = kw.get("keywords") or []
        low = s.lower()
        return all(bool(re.search(re.escape(str(k).lower()), low)) for k in kws)

    if inst_id == "keywords:forbidden_words":
        fws = kw.get("forbidden_words") or []
        return all(not bool(re.search(r"\b" + re.escape(str(w)) + r"\b", s, flags=re.IGNORECASE)) for w in fws)

    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword") or "")
        freq = int(kw.get("frequency") or 1)
        rel = str(kw.get("relation") or "at least")
        actual = len(re.findall(r"\b" + re.escape(word) + r"\b", s, flags=re.IGNORECASE))
        return _ifeval_compare(actual, freq, rel)

    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        freq = int(kw.get("let_frequency") or 1)
        rel = str(kw.get("let_relation") or "at least")
        actual = s.lower().count(letter) if letter else 0
        return _ifeval_compare(actual, freq, rel)

    if inst_id == "change_case:english_capital":
        return s.isupper() and _ifeval_check_language(s, "en")

    if inst_id == "change_case:english_lowercase":
        return s.islower() and _ifeval_check_language(s, "en")

    if inst_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency") or 1)
        rel = str(kw.get("capital_relation") or "at least")
        words = re.findall(r"\b[A-Za-z]+\b", s)
        cap_words = [w for w in words if w.isupper()]
        return _ifeval_compare(len(cap_words), freq, rel)

    if inst_id == "startend:end_checker":
        end_phrase = str(kw.get("end_phrase") or "").strip().strip('"').lower()
        cand = s.strip().strip('"').lower()
        return cand.endswith(end_phrase) if end_phrase else True

    if inst_id == "startend:quotation":
        cand = s.strip()
        return len(cand) >= 2 and cand[0] == '"' and cand[-1] == '"'

    if inst_id == "combination:repeat_prompt":
        p_rep = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return s.strip().lower().startswith(p_rep) if p_rep else True

    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in s.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if inst_id == "language:response_language":
        return _ifeval_check_language(s, str(kw.get("language") or "en"))

    return False


def _ifeval_loose_variants(text: str) -> List[str]:
    """Standard Google IFEval 8 loose response transformations."""
    r = text or ""
    lines = r.split("\n")
    r_rm_first = "\n".join(lines[1:]).strip()
    r_rm_last = "\n".join(lines[:-1]).strip()
    r_rm_both = "\n".join(lines[1:-1]).strip()
    base_list = [r, r_rm_first, r_rm_last, r_rm_both]
    out: List[str] = []
    for cand in base_list:
        out.append(cand)
        out.append(cand.replace("*", ""))
    return out


def eval_ifeval(
    backend: UnifiedEvalBackend,
    *,
    max_samples: Optional[int] = None,
    max_new_tokens: int = 1024,
    batch_size: int = 32,
) -> Dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset("google/IFEval", split="train")
    rows = list(ds)
    if max_samples is not None and max_samples > 0 and len(rows) > max_samples:
        rows = rows[:max_samples]

    prompts = [format_chatml_prompt([("user", str(r["prompt"]).strip())]) for r in rows]
    gens = backend.generate_texts(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, desc="IFEval")

    p_strict = p_loose = 0
    i_strict = i_loose = i_total = 0
    total_gen_toks = 0
    truncated_cnt = 0
    unclosed_think_cnt = 0

    for r, g in zip(rows, gens):
        resp = g["visible_text"]
        total_gen_toks += int(g["generated_tokens"])
        truncated_cnt += int(not bool(g["stopped_cleanly"]))
        unclosed_think_cnt += int(bool(g["had_think_open"]) and not bool(g["had_think_close"]))
        inst_ids = r["instruction_id_list"]
        kwargs_list = r["kwargs"]
        variants = _ifeval_loose_variants(resp)

        strict_flags: List[bool] = []
        loose_flags: List[bool] = []
        for iid, kw in zip(inst_ids, kwargs_list):
            s_ok = check_ifeval_instruction(resp, iid, kw)
            l_ok = s_ok or any(check_ifeval_instruction(v, iid, kw) for v in variants)
            strict_flags.append(s_ok)
            loose_flags.append(l_ok)
            i_total += 1
            i_strict += int(s_ok)
            i_loose += int(l_ok)

        if all(strict_flags):
            p_strict += 1
        if all(loose_flags):
            p_loose += 1

    n = max(1, len(rows))
    it = max(1, i_total)
    return {
        "dataset": "google/IFEval (train)",
        "evaluated_prompts": len(rows),
        "evaluated_instructions": i_total,
        "prompt_level_strict_acc": round(p_strict / n, 4),
        "instruction_level_strict_acc": round(i_strict / it, 4),
        "prompt_level_loose_acc": round(p_loose / n, 4),
        "instruction_level_loose_acc": round(i_loose / it, 4),
        "avg_generated_tokens": round(total_gen_toks / n, 1),
        "truncation_rate": round(truncated_cnt / n, 4),
        "unclosed_think_rate": round(unclosed_think_cnt / n, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 8. HumanEval & MBPP (Sandboxed Subprocess Execution, timeout=3s)
# ---------------------------------------------------------------------------

def extract_python_code(text: str) -> str:
    """Extract Python code block from model output cleanly."""
    s = (text or "").strip()
    m_py = re.findall(r"```python\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m_py:
        return m_py[-1].strip("\n")
    m_any = re.findall(r"```\s*\n(.*?)```", s, flags=re.DOTALL)
    if m_any:
        return m_any[-1].strip("\n")
    return s


def _run_python_test_sandboxed(code: str, *, timeout_sec: float = 3.0) -> Tuple[bool, str]:
    """Execute untrusted generated Python code in an isolated subprocess with hard timeout."""
    # Prepend soft resource limit on POSIX so runaway memory/CPU is killed cleanly
    prelude = (
        "import sys\n"
        "try:\n"
        "    import resource\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (1024*1024*1024, 1024*1024*1024))\n"
        "except Exception:\n"
        "    pass\n"
    )
    full_script = prelude + code + "\n"
    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError as e:
        return False, f"syntax_error: {e.msg}"

    with tempfile.TemporaryDirectory(prefix="eval_sandbox_") as td:
        script_path = Path(td) / "run_test.py"
        script_path.write_text(full_script, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": td,
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode == 0:
                return True, "ok"
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            return False, (err_tail[-1][:160] if err_tail else f"exit_{proc.returncode}")
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"exec_error: {type(exc).__name__}"


def _build_humaneval_program(prompt: str, entry_point: str, generated_text: str) -> str:
    code = extract_python_code(generated_text)
    if f"def {entry_point}" in code:
        # Preserve any imports/helpers from prompt above the function signature
        sig_idx = prompt.find(f"def {entry_point}")
        header = prompt[:sig_idx] if sig_idx > 0 else ""
        return header + "\n" + code
    # Completion-style body: ensure indentation matches function body
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln for ln in lines]
    return prompt + "\n" + "\n".join(lines)


def eval_humaneval(
    backend: UnifiedEvalBackend,
    *,
    max_samples: Optional[int] = None,
    max_new_tokens: int = 768,
    batch_size: int = 32,
    timeout_sec: float = 3.0,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset("openai/openai_humaneval", split="test")
    rows = list(ds)
    if max_samples is not None and max_samples > 0 and len(rows) > max_samples:
        rows = rows[:max_samples]

    asst_prefix = "" if enable_thinking else "<think>\n\n</think>\n\n"
    prompts = [
        format_chatml_prompt(
            [
                (
                    "user",
                    "Complete the following Python function. Return the complete Python implementation inside a ```python``` code block.\n\n"
                    f"```python\n{str(r['prompt']).rstrip()}\n```",
                )
            ],
            system_prompt=CODING_SYSTEM_PROMPT,
            assistant_prefix=asst_prefix,
        )
        for r in rows
    ]
    gens = backend.generate_texts(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, desc="HumanEval")

    passed = 0
    syntax_errs = 0
    timeouts = 0
    total_gen_toks = 0
    for r, g in zip(rows, gens):
        total_gen_toks += int(g["generated_tokens"])
        vis = g["visible_text"] if g["visible_text"] else g["raw_text"]
        prog = _build_humaneval_program(str(r["prompt"]), str(r["entry_point"]), vis)
        test_code = prog + "\n\n" + str(r["test"]) + f"\n\ncheck({r['entry_point']})\n"
        ok, reason = _run_python_test_sandboxed(test_code, timeout_sec=timeout_sec)
        if ok:
            passed += 1
        elif reason.startswith("syntax_error"):
            syntax_errs += 1
        elif reason == "timeout":
            timeouts += 1

    n = max(1, len(rows))
    return {
        "dataset": "openai/openai_humaneval (test)",
        "enable_thinking": bool(enable_thinking),
        "evaluated": len(rows),
        "passed": passed,
        "pass_at_1": round(passed / n, 4),
        "syntax_errors": syntax_errs,
        "timeouts": timeouts,
        "avg_generated_tokens": round(total_gen_toks / n, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def eval_mbpp(
    backend: UnifiedEvalBackend,
    *,
    max_samples: Optional[int] = None,
    max_new_tokens: int = 768,
    batch_size: int = 32,
    timeout_sec: float = 3.0,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    rows = list(ds)
    if max_samples is not None and max_samples > 0 and len(rows) > max_samples:
        rows = rows[:max_samples]

    asst_prefix = "" if enable_thinking else "<think>\n\n</think>\n\n"
    prompts = []
    for r in rows:
        tlist = list(r.get("test_list") or [])
        sample_assert = tlist[0] if tlist else ""
        user_txt = (
            f"{str(r['prompt']).strip()}\n\n"
            f"Your solution must pass this test:\n{sample_assert}\n\n"
            "Return only the Python code inside a ```python``` code block."
        )
        prompts.append(
            format_chatml_prompt(
                [("user", user_txt)],
                system_prompt=CODING_SYSTEM_PROMPT,
                assistant_prefix=asst_prefix,
            )
        )

    gens = backend.generate_texts(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, desc="MBPP-sanitized")

    passed = 0
    syntax_errs = 0
    timeouts = 0
    total_gen_toks = 0
    for r, g in zip(rows, gens):
        total_gen_toks += int(g["generated_tokens"])
        vis = g["visible_text"] if g["visible_text"] else g["raw_text"]
        code = extract_python_code(vis)
        imports = "\n".join(str(x) for x in (r.get("test_imports") or []))
        tests = "\n".join(str(x) for x in (r.get("test_list") or []))
        full_prog = f"{imports}\n{code}\n\n{tests}\n"
        ok, reason = _run_python_test_sandboxed(full_prog, timeout_sec=timeout_sec)
        if ok:
            passed += 1
        elif reason.startswith("syntax_error"):
            syntax_errs += 1
        elif reason == "timeout":
            timeouts += 1

    n = max(1, len(rows))
    return {
        "dataset": "google-research-datasets/mbpp (sanitized/test)",
        "enable_thinking": bool(enable_thinking),
        "evaluated": len(rows),
        "passed": passed,
        "pass_at_1": round(passed / n, 4),
        "syntax_errors": syntax_errs,
        "timeouts": timeouts,
        "avg_generated_tokens": round(total_gen_toks / n, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 9. Official BFCL v3 Tool-Calling Evaluation (AST/JSON Exact Match)
# ---------------------------------------------------------------------------

def parse_qwen3_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], int]:
    """Parse `<tool_call>{...}</tool_call>` blocks into `[{'name': str, 'arguments': dict}]`.

    Returns `(parsed_calls, malformed_block_count)`.
    """
    calls: List[Dict[str, Any]] = []
    malformed = 0
    for m in _TOOL_CALL_RE.finditer(text or ""):
        payload = m.group(1).strip()
        try:
            obj = json.loads(payload)
        except Exception:
            malformed += 1
            continue
        if isinstance(obj, list):
            items = obj
        elif isinstance(obj, dict):
            items = [obj]
        else:
            malformed += 1
            continue
        for item in items:
            if not isinstance(item, dict):
                malformed += 1
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = fn.get("name")
            args = fn.get("arguments", fn.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    malformed += 1
                    continue
            if isinstance(name, str) and name.strip() and isinstance(args, dict):
                calls.append({"name": name.strip(), "arguments": args})
            else:
                malformed += 1
    return calls, malformed


def _bfcl_norm_str(s: str) -> str:
    return re.sub(r"[\s,.'\"/\-_]+", "", s.strip().lower())


def _bfcl_value_matches(pred_val: Any, allowed_vals: Sequence[Any]) -> bool:
    for ref in allowed_vals:
        if isinstance(ref, bool):
            if isinstance(pred_val, bool) and pred_val == ref:
                return True
        elif isinstance(ref, (int, float)) and not isinstance(ref, bool):
            if isinstance(pred_val, (int, float)) and not isinstance(pred_val, bool):
                if math.isclose(float(pred_val), float(ref), rel_tol=1e-4, abs_tol=1e-5):
                    return True
            elif isinstance(pred_val, str):
                pv = _parse_numeric(pred_val)
                if pv is not None and math.isclose(pv, float(ref), rel_tol=1e-4, abs_tol=1e-5):
                    return True
        elif isinstance(ref, str):
            if isinstance(pred_val, str):
                if pred_val.strip() == ref.strip() or _bfcl_norm_str(pred_val) == _bfcl_norm_str(ref):
                    return True
        elif isinstance(ref, list):
            if isinstance(pred_val, list) and len(pred_val) == len(ref):
                if all(_bfcl_value_matches(p, [r]) for p, r in zip(pred_val, ref)):
                    return True
        elif isinstance(ref, dict):
            if isinstance(pred_val, dict):
                ok = True
                for rk, rv in ref.items():
                    rv_list = rv if isinstance(rv, list) else [rv]
                    if rk not in pred_val:
                        if "" in rv_list or None in rv_list:
                            continue
                        ok = False
                        break
                    if not _bfcl_value_matches(pred_val[rk], rv_list):
                        ok = False
                        break
                if ok:
                    return True
        elif ref is None and pred_val is None:
            return True
    return False


def _bfcl_single_call_matches(
    pred_call: Dict[str, Any],
    gt_entry: Dict[str, Dict[str, List[Any]]],
    valid_param_map: Dict[str, set[str]],
) -> bool:
    if len(gt_entry) != 1:
        return False
    gt_name, gt_params = next(iter(gt_entry.items()))
    if pred_call["name"] != gt_name:
        return False
    pred_args = pred_call["arguments"]
    if not isinstance(pred_args, dict):
        return False

    allowed_param_names = valid_param_map.get(gt_name, set(gt_params.keys()))
    for pk in pred_args:
        if pk not in allowed_param_names and pk not in gt_params:
            return False

    for param, allowed_vals in gt_params.items():
        if param not in pred_args:
            if "" in allowed_vals or None in allowed_vals:
                continue
            return False
        if not _bfcl_value_matches(pred_args[param], allowed_vals):
            return False
    return True


def score_bfcl_prediction(
    visible_text: str,
    *,
    category: str,
    gt_calls: Optional[List[Dict[str, Dict[str, List[Any]]]]],
    tools: Sequence[Dict[str, Any]],
) -> Tuple[bool, bool]:
    """Score one BFCL v3 prediction. Returns `(passed, valid_json_format)`."""
    parsed, malformed = parse_qwen3_tool_calls(visible_text)
    if category == "irrelevance":
        return (len(parsed) == 0 and malformed == 0), (malformed == 0)

    if not gt_calls or malformed > 0 or len(parsed) != len(gt_calls):
        return False, (malformed == 0 and len(parsed) > 0)

    valid_param_map: Dict[str, set[str]] = {}
    for t in tools:
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        fname = fn.get("name")
        props = (fn.get("parameters") or {}).get("properties") or {}
        if isinstance(fname, str):
            valid_param_map[fname] = set(props.keys())

    # Order-independent bipartite matching (small N, usually 1..4 parallel calls)
    used = [False] * len(gt_calls)

    def _backtrack(idx: int) -> bool:
        if idx == len(parsed):
            return True
        for j, gt_item in enumerate(gt_calls):
            if not used[j] and _bfcl_single_call_matches(parsed[idx], gt_item, valid_param_map):
                used[j] = True
                if _backtrack(idx + 1):
                    return True
                used[j] = False
        return False

    return _backtrack(0), True


def eval_bfcl(
    backend: UnifiedEvalBackend,
    *,
    max_samples: Optional[int] = None,
    per_category_default: int = 100,
    max_new_tokens: int = 512,
    batch_size: int = 32,
) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    repo_id = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    specs = [
        ("simple", "BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
        ("multiple", "BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
        ("parallel", "BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json"),
        ("irrelevance", "BFCL_v3_irrelevance.json", None),
    ]

    per_cat_limit = per_category_default
    if max_samples is not None and max_samples > 0:
        per_cat_limit = max(1, math.ceil(max_samples / len(specs)))

    items: List[Dict[str, Any]] = []
    for cat, q_file, a_file in specs:
        q_path = hf_hub_download(repo_id, q_file, repo_type="dataset")
        with open(q_path, "r", encoding="utf-8") as f:
            q_rows = [json.loads(line) for line in f if line.strip()]

        gt_map: Dict[str, Any] = {}
        if a_file is not None:
            a_path = hf_hub_download(repo_id, a_file, repo_type="dataset")
            with open(a_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        gt_map[obj["id"]] = obj["ground_truth"]

        for row in q_rows[:per_cat_limit]:
            # BFCL `question` is list of turns: `[[{"role": "user", "content": "..."}]]`
            q_turns = row.get("question") or [[]]
            msgs = q_turns[0] if (q_turns and isinstance(q_turns[0], list)) else q_turns
            tools = row.get("function") or []
            prompt = format_qwen3_tool_prompt(msgs, tools)
            items.append(
                {
                    "id": row["id"],
                    "category": cat,
                    "prompt": prompt,
                    "tools": tools,
                    "gt": gt_map.get(row["id"]),
                }
            )

    if max_samples is not None and max_samples > 0 and len(items) > max_samples:
        items = items[:max_samples]

    prompts = [it["prompt"] for it in items]
    gens = backend.generate_texts(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, desc="BFCL-v3")

    cat_pass: Dict[str, int] = defaultdict(int)
    cat_tot: Dict[str, int] = defaultdict(int)
    valid_json_cnt = 0
    total_pass = 0
    total_gen_toks = 0

    for it, g in zip(items, gens):
        cat = it["category"]
        vis = g["visible_text"] if g["visible_text"] else g["raw_text"]
        ok, valid_fmt = score_bfcl_prediction(vis, category=cat, gt_calls=it["gt"], tools=it["tools"])
        cat_tot[cat] += 1
        cat_pass[cat] += int(ok)
        total_pass += int(ok)
        valid_json_cnt += int(valid_fmt)
        total_gen_toks += int(g["generated_tokens"])

    n = max(1, len(items))
    return {
        "dataset": "gorilla-llm/Berkeley-Function-Calling-Leaderboard (BFCL v3 AST)",
        "evaluated": len(items),
        "passed": total_pass,
        "overall_accuracy": round(total_pass / n, 4),
        "valid_format_rate": round(valid_json_cnt / n, 4),
        "by_category": {
            cat: {
                "passed": cat_pass[cat],
                "total": cat_tot[cat],
                "accuracy": round(cat_pass[cat] / max(1, cat_tot[cat]), 4),
            }
            for cat in ("simple", "multiple", "parallel", "irrelevance")
            if cat_tot[cat] > 0
        },
        "avg_generated_tokens": round(total_gen_toks / n, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 10. Unified Suite Orchestrator & Self-Test
# ---------------------------------------------------------------------------

def run_all_qwen3_benchmarks(
    backend: UnifiedEvalBackend,
    *,
    benchmarks: Sequence[str] = ALL_BENCHMARK_NAMES,
    max_samples: Optional[int] = None,
    gen_batch_size: int = 32,
    mc_batch_size: int = 32,
    math500_max_new_tokens: int = 3072,
    gsm8k_max_new_tokens: int = 1024,
    smoke_test: bool = False,
    keep_per_item: bool = False,
) -> Dict[str, Any]:
    """Run requested Qwen3-0.6B benchmarks and return structured metrics + headline summary."""
    results: Dict[str, Any] = {}
    summary: Dict[str, float] = {}
    per_item: Dict[str, Dict[str, List[bool]]] = {}

    cap = 2 if (smoke_test and max_samples is None) else max_samples
    tok_gsm = 32 if smoke_test else int(gsm8k_max_new_tokens)
    tok_math = 32 if smoke_test else int(math500_max_new_tokens)
    tok_if = 32 if smoke_test else 1024
    tok_code = 32 if smoke_test else 768
    tok_bfcl = 32 if smoke_test else 512

    for name in benchmarks:
        print(f"  -> Running benchmark: {name} (max_samples={cap})...", flush=True)
        if name == "mmlu_redux":
            r = eval_mmlu_redux(backend, max_samples=cap, batch_size=mc_batch_size)
            summary["mmlu_redux_acc"] = r["accuracy"]
        elif name == "gpqa_diamond":
            r = eval_gpqa_diamond(backend, max_samples=cap, batch_size=mc_batch_size)
            summary["gpqa_diamond_acc"] = r["accuracy"]
        elif name == "gsm8k":
            r = eval_gsm8k(backend, max_samples=cap, max_new_tokens=tok_gsm, batch_size=gen_batch_size)
            summary["gsm8k_acc"] = r["accuracy"]
            summary["gsm8k_truncation_rate"] = r["truncation_rate"]
            summary["gsm8k_unclosed_think_rate"] = r["unclosed_think_rate"]
        elif name == "math500":
            r = eval_math500(backend, max_samples=cap, max_new_tokens=tok_math, batch_size=gen_batch_size)
            summary["math500_acc"] = r["accuracy"]
            summary["math500_truncation_rate"] = r["truncation_rate"]
            summary["math500_unclosed_think_rate"] = r["unclosed_think_rate"]
        elif name == "ifeval":
            r = eval_ifeval(backend, max_samples=cap, max_new_tokens=tok_if, batch_size=gen_batch_size)
            summary["ifeval_prompt_strict"] = r["prompt_level_strict_acc"]
            summary["ifeval_inst_strict"] = r["instruction_level_strict_acc"]
        elif name == "humaneval":
            r = eval_humaneval(backend, max_samples=cap, max_new_tokens=tok_code, batch_size=gen_batch_size)
            summary["humaneval_pass1"] = r["pass_at_1"]
        elif name == "mbpp":
            r = eval_mbpp(backend, max_samples=cap, max_new_tokens=tok_code, batch_size=gen_batch_size)
            summary["mbpp_pass1"] = r["pass_at_1"]
        elif name == "bfcl":
            r = eval_bfcl(backend, max_samples=cap, max_new_tokens=tok_bfcl, batch_size=gen_batch_size)
            summary["bfcl_overall_acc"] = r["overall_accuracy"]
        else:
            raise ValueError(f"Unknown benchmark name: {name!r}")

        # Pop internal per-item vectors so JSON stays compact while callers (e.g. R=3 slice reuse) can read them
        item_entry: Dict[str, List[bool]] = {}
        for pk in list(r.keys()):
            if pk.startswith("_per_item_"):
                item_entry[pk] = r.pop(pk)
        if item_entry:
            per_item[name] = item_entry

        results[name] = r
        print(f"     done {name}: { {k: v for k, v in r.items() if k not in ('by_level', 'by_domain', 'by_category')} }", flush=True)

    out: Dict[str, Any] = {"summary": summary, "benchmarks": results}
    if keep_per_item:
        out["_per_item"] = per_item
    return out


def run_self_test() -> int:
    """Offline unit tests: batched left-pad parity, IFEval verifiers, math/code/BFCL scorers."""
    print("=== [eval_benchmarks_qwen3] Running Unit & Parity Self-Tests ===", flush=True)

    # 1. Batched left-padded numerical parity (FP32 exactness)
    parity_fp32 = verify_batched_left_pad_parity(dtype=torch.float32, decode_steps=4, atol=1e-4)
    print(f"  [PASS] Left-pad parity (FP32 sparse_fp4 + non-zero Engram): max_diff={parity_fp32['max_overall_logit_diff']}", flush=True)

    # 2. Batched left-padded numerical parity (BF16: inc_vs_batched == 0.0, cosine_sim >= 0.999, exact greedy tokens)
    parity_bf16 = verify_batched_left_pad_parity(dtype=torch.bfloat16, decode_steps=4, atol=None, min_cosine_sim=0.999)
    print(
        f"  [PASS] Left-pad parity (BF16 sparse_fp4 + non-zero Engram): "
        f"max_diff={parity_bf16['max_overall_logit_diff']}, "
        f"inc_vs_batched={parity_bf16['incremental_vs_batched_full_prefill_diff']}, "
        f"cos={parity_bf16['min_logit_cosine_similarity']}",
        flush=True,
    )

    # 3. Math extractors & equivalence
    assert math_answers_equal(extract_gsm8k_answer("Step 1... \\boxed{1,250}"), "1250")
    assert math_answers_equal(extract_last_boxed("So $\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}$."), "\\left( 3, \\frac{\\pi}{2} \\right)")
    assert math_answers_equal("\\dfrac{3}{6}", "0.5")
    assert not math_answers_equal("42", "43")
    print("  [PASS] GSM8K & MATH-500 answer extraction & equivalence", flush=True)

    # 4. IFEval verifiers
    assert check_ifeval_instruction("Hello world without commas", "punctuation:no_comma", {})
    assert not check_ifeval_instruction("Hello, world", "punctuation:no_comma", {})
    assert check_ifeval_instruction('```json\n{"a": 1}\n```', "detectable_format:json_format", {})
    assert check_ifeval_instruction("<<My Title>>\n* bullet one\n* bullet two", "detectable_format:title", {})
    assert check_ifeval_instruction("* bullet one\n* bullet two", "detectable_format:number_bullet_lists", {"num_bullets": 2})
    assert check_ifeval_instruction("Para one *** Para two", "length_constraints:number_paragraphs", {"num_paragraphs": 2})
    assert check_ifeval_instruction("Weekend starts.\n\nMonday ends.", "length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 1, "first_word": "weekend"})
    assert check_ifeval_instruction("First ****** Second", "combination:two_responses", {})
    assert check_ifeval_instruction('"Quoted text here."', "startend:quotation", {})
    assert check_ifeval_instruction("Text here.\nP.S. Don't forget.", "detectable_content:postscript", {"postscript_marker": "P.S."})
    assert check_ifeval_instruction("THE QUICK BROWN FOX", "change_case:english_capital", {})
    assert check_ifeval_instruction("the quick brown fox", "change_case:english_lowercase", {})
    print("  [PASS] IFEval deterministic verifiers", flush=True)

    # 5. HumanEval/MBPP sandboxed execution + timeout
    ok_code, _ = _run_python_test_sandboxed("def add(a, b): return a + b\nassert add(2, 3) == 5", timeout_sec=3.0)
    assert ok_code
    bad_code, bad_reason = _run_python_test_sandboxed("def broken(:\n  pass", timeout_sec=3.0)
    assert not bad_code and bad_reason.startswith("syntax_error")
    to_code, to_reason = _run_python_test_sandboxed("while True: pass", timeout_sec=0.5)
    assert not to_code and to_reason == "timeout"
    print("  [PASS] Sandboxed Python execution & timeout", flush=True)

    # 6. BFCL AST scorer (simple, parallel order-independent, irrelevance)
    tools = [{"name": "spotify.play", "parameters": {"properties": {"artist": {}, "duration": {}}}}]
    pred_par = (
        '<tool_call>\n{"name": "spotify.play", "arguments": {"artist": "Maroon 5", "duration": 15}}\n</tool_call>\n'
        '<tool_call>\n{"name": "spotify.play", "arguments": {"artist": "Taylor Swift", "duration": 20}}\n</tool_call>'
    )
    gt_par = [
        {"spotify.play": {"artist": ["Taylor Swift"], "duration": [20]}},
        {"spotify.play": {"artist": ["Maroon 5"], "duration": [15]}},
    ]
    ok_p, fmt_p = score_bfcl_prediction(pred_par, category="parallel", gt_calls=gt_par, tools=tools)
    assert ok_p and fmt_p
    ok_irr, _ = score_bfcl_prediction("Sorry, none of the provided tools can solve this.", category="irrelevance", gt_calls=None, tools=tools)
    assert ok_irr
    bad_irr, _ = score_bfcl_prediction(pred_par, category="irrelevance", gt_calls=None, tools=tools)
    assert not bad_irr
    print("  [PASS] BFCL v3 AST/JSON scorer (parallel + irrelevance)", flush=True)

    print("=== ALL SELF-TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Qwen3-0.6B Benchmark Suite Helper & Self-Test")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        raise SystemExit(run_self_test())
    print("Run with `--self-test` or import from `scripts/eval_scale_final.py`.")
