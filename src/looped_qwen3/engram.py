"""Engram (Conditional Memory) module: canonical vocab compression, deterministic n-gram hashing,
fetch-once static lookup, and per-loop context-aware re-gating with zero-initialized residual injection.
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen3LoopedCSAEngramConfig


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    limit = math.isqrt(n)
    for d in range(3, limit + 1, 2):
        if n % d == 0:
            return False
    return True


def _next_primes(start: int, count: int) -> List[int]:
    primes: List[int] = []
    candidate = max(3, start)
    if candidate % 2 == 0:
        candidate += 1
    while len(primes) < count:
        if _is_prime(candidate):
            primes.append(candidate)
        candidate += 2
    return primes


def build_canonical_vocab_table(tokenizer: Any, vocab_size: Optional[int] = None) -> torch.Tensor:
    """Build static lookup table mapping raw Qwen3 token IDs -> canonical IDs.

    Applies NFKC normalization + lowercase + stripped whitespace equivalence so surface
    variants map to the same canonical bucket while preserving distinct special tokens.
    """
    n_tokens = int(vocab_size if vocab_size is not None else len(tokenizer))
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    canonical_map: dict[str, int] = {}
    table = torch.empty(n_tokens, dtype=torch.int64)
    next_id = 0

    for tok_id in range(n_tokens):
        if tok_id in special_ids:
            key = f"__RAW_{tok_id}__"
        else:
            raw_text = tokenizer.decode([tok_id], skip_special_tokens=False)
            if raw_text == "" or "\ufffd" in raw_text:
                key = f"__RAW_{tok_id}__"
            else:
                norm_text = unicodedata.normalize("NFKC", raw_text).lower().strip()
                # Keep pure-whitespace tokens grouped distinctly from empty fallback
                key = norm_text if norm_text else f"__WS_{repr(raw_text)}__"

        cid = canonical_map.get(key)
        if cid is None:
            cid = next_id
            canonical_map[key] = cid
            next_id += 1
        table[tok_id] = cid

    return table


class _EngramRMSNorm(nn.Module):
    """RMSNorm used inside Engram context-aware gating (matches Qwen3 RMSNorm semantics)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(-1, keepdim=True)
        x_norm = x_fp32 * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x_norm.to(input_dtype)


def compute_doc_ids_from_position_ids(position_ids: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Return packed `[B, L]` document IDs whenever `position_ids` contains resets, else `None`."""
    if position_ids is None or position_ids.shape[1] <= 1:
        return None
    resets_after = position_ids[:, 1:] <= position_ids[:, :-1]
    compiler_mod = getattr(torch, "compiler", None)
    is_comp_fn = getattr(compiler_mod, "is_compiling", None)
    is_compiling = bool(is_comp_fn()) if callable(is_comp_fn) else False
    if not is_compiling and not bool(resets_after.any().item()):
        return None
    resets = torch.zeros_like(position_ids, dtype=torch.bool)
    resets[:, 1:] = resets_after
    return resets.to(dtype=torch.int64).cumsum(dim=-1)


class CausalShortConv1d(nn.Module):
    """Causal depthwise 1D convolution over sequence positions with optional packed doc isolation."""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=False,
        )

    def forward(self, x: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, L, C] -> [B, C, L]
        x_t = x.transpose(1, 2)
        k_size = self.kernel_size
        if k_size > 1:
            x_t = F.pad(x_t, (k_size - 1, 0))
        out = self.conv(x_t).transpose(1, 2)

        if doc_ids is None or k_size <= 1:
            return out

        # Mask out cross-document taps ONLY at the few boundary tokens within `k_size - 1` of a reset
        d_pad = F.pad(doc_ids, (k_size - 1, 0), value=-1)
        d_win = d_pad.unfold(1, k_size, 1)  # [B, L, K]
        same_doc = d_win == doc_ids.unsqueeze(-1)
        contaminated = ((d_win >= 0) & (~same_doc)).any(dim=-1)  # [B, L]
        if not bool(contaminated.any().item()):
            return out

        b_idx, t_idx = contaminated.nonzero(as_tuple=True)
        x_pad = F.pad(x, (0, 0, k_size - 1, 0))  # [B, L + K - 1, C]
        t_offs = t_idx[:, None] + torch.arange(k_size, device=x.device)[None, :]
        x_win_n = x_pad[b_idx[:, None], t_offs].transpose(1, 2)  # [N, C, K]
        same_n = same_doc[b_idx, t_idx]  # [N, K]
        x_win_n = torch.where(same_n.unsqueeze(1), x_win_n, x_win_n.new_zeros(()))
        fixed_n = F.conv1d(
            x_win_n, self.conv.weight, bias=None, padding=0, groups=self.conv.groups
        ).squeeze(-1)
        return out.index_put((b_idx, t_idx), fixed_n)


def _splitmix64_odd_int64(z: int) -> int:
    """Deterministic SplitMix64 mixing mapped to a positive odd 64-bit integer."""
    z = (z + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return (z & 0x7FFFFFFFFFFFFFFF) | 1


class EngramMemoryTable(nn.Module):
    """Fetch-once static multi-head n-gram hash table resident in GPU HBM during training."""

    def __init__(
        self,
        config: Qwen3LoopedCSAEngramConfig,
        canonical_table: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.ngram_orders: Tuple[int, ...] = tuple(config.engram_ngram_orders)
        self.num_heads = config.engram_num_heads
        self.head_dim = config.engram_head_dim
        self.total_heads = len(self.ngram_orders) * self.num_heads

        if canonical_table is None:
            canonical_table = torch.arange(config.vocab_size, dtype=torch.int64)
        else:
            canonical_table = canonical_table.to(dtype=torch.int64).clone()
            if canonical_table.shape != (config.vocab_size,):
                raise ValueError(
                    f"canonical_table shape {tuple(canonical_table.shape)} != ({config.vocab_size},)"
                )
        self.register_buffer("canonical_table", canonical_table, persistent=True)

        # Assign distinct prime table sizes per (order, head)
        self.table_sizes: List[int] = _next_primes(config.engram_table_size, self.total_heads)
        self.tables = nn.ModuleList(
            [nn.Embedding(prime_size, self.head_dim) for prime_size in self.table_sizes]
        )
        for emb in self.tables:
            nn.init.normal_(emb.weight, mean=0.0, std=config.initializer_range)

        # Generate deterministic unique odd 64-bit hash constants per head via SplitMix64
        self._head_specs: List[Tuple[int, int, int, int, int, int]] = []
        seen_consts: set[int] = set()
        sm_counter = 0

        def _next_unique_const() -> int:
            nonlocal sm_counter
            while True:
                val = _splitmix64_odd_int64(sm_counter)
                sm_counter += 1
                if val not in seen_consts:
                    seen_consts.add(val)
                    return val

        head_idx = 0
        for order in self.ngram_orders:
            for _ in range(self.num_heads):
                m0 = _next_unique_const()
                m1 = _next_unique_const()
                m2 = _next_unique_const()
                seed = _next_unique_const()
                self._head_specs.append((order, self.table_sizes[head_idx], m0, m1, m2, seed))
                head_idx += 1

    def set_canonical_table(self, canonical_table: torch.Tensor) -> None:
        if canonical_table.shape != (self.vocab_size,):
            raise ValueError(f"Expected shape ({self.vocab_size},), got {tuple(canonical_table.shape)}")
        self.canonical_table.copy_(canonical_table.to(device=self.canonical_table.device, dtype=torch.int64))

    def _hash_ngram(
        self,
        canonical_ids: torch.Tensor,
        order: int,
        table_size: int,
        m0: int,
        m1: int,
        m2: int,
        seed: int,
        doc_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Deterministic causal n-gram hash in int64, padded with 0 on the left and across packed doc boundaries."""
        seq_len = canonical_ids.shape[1]

        def _shift_right(t: torch.Tensor, shift: int) -> torch.Tensor:
            if seq_len <= shift:
                return torch.zeros_like(t)
            shifted = F.pad(t[:, :-shift], (shift, 0), value=0)
            if doc_ids is None:
                return shifted
            shifted_docs = F.pad(doc_ids[:, :-shift], (shift, 0), value=-1)
            return torch.where(shifted_docs == doc_ids, shifted, torch.zeros_like(shifted))

        # Shift right with 0 padding for preceding tokens
        c0 = canonical_ids + 1
        acc = (c0 * m0) ^ seed
        if order >= 2:
            c1 = _shift_right(c0, 1)
            acc = acc ^ (c1 * m1)
        if order >= 3:
            c2 = _shift_right(c0, 2)
            acc = acc ^ (c2 * m2)
        if order >= 4:
            # Generic fallback for higher-order n-grams if configured
            for shift in range(3, order):
                cs = _shift_right(c0, shift)
                acc = acc ^ (cs * (m2 ^ (shift * 0x9E3779B9)))
        # Keep non-negative int64 before modulo
        return torch.remainder(acc & 0x7FFFFFFFFFFFFFFF, table_size)

    def fetch(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fetch static Engram vector `e_t` ONCE per token before Loop 0.

        Args:
            input_ids: `[B, L]` token IDs.
            position_ids: Optional `[B, L]` position IDs; resets (`pos[:, 1:] <= pos[:, :-1]`)
                prevent n-gram hashes from crossing packed document boundaries.
        Returns:
            `e_t`: `[B, L, engram_dim]` static lookup embeddings.
        """
        doc_ids = compute_doc_ids_from_position_ids(position_ids)
        canonical_ids = self.canonical_table[input_ids]  # [B, L] int64
        parts: List[torch.Tensor] = []
        for table, (order, table_size, m0, m1, m2, seed) in zip(self.tables, self._head_specs):
            bucket_ids = self._hash_ngram(canonical_ids, order, table_size, m0, m1, m2, seed, doc_ids=doc_ids)
            parts.append(table(bucket_ids))
        return torch.cat(parts, dim=-1)


class EngramReGate(nn.Module):
    """Per-loop context-aware re-gating, causal ShortConv smoothing, and zero-init residual injection."""

    def __init__(self, config: Qwen3LoopedCSAEngramConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.engram_dim = config.engram_dim
        self.gate_scale = self.hidden_size ** -0.5

        self.w_q = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.w_k = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.w_v = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.q_norm = _EngramRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.k_norm = _EngramRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.short_conv = CausalShortConv1d(self.hidden_size, kernel_size=config.engram_conv_kernel_size)
        self.w_out = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        if config.engram_zero_init:
            nn.init.zeros_(self.w_out.weight)

    def precompute_kv(self, engram_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project static `engram_vec` into `(k_norm(w_k(e)), w_v(e))` once per token before Loop 0."""
        e = engram_vec.to(dtype=self.w_k.weight.dtype)
        return self.k_norm(self.w_k(e)), self.w_v(e)

    def forward(
        self,
        hidden_states: torch.Tensor,
        engram_vec: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
        precomputed_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inject re-gated Engram memory into `hidden_states`.

        Returns:
            `(updated_hidden_states, gate_alpha)` where `gate_alpha` has shape `[B, L, 1]`.
        """
        if precomputed_kv is None:
            k, v_proj = self.precompute_kv(engram_vec)
        else:
            k, v_proj = precomputed_kv
        q = self.q_norm(self.w_q(hidden_states))
        gate_logits = (q * k.to(dtype=q.dtype)).sum(dim=-1, keepdim=True) * self.gate_scale
        alpha = torch.sigmoid(gate_logits)

        val = alpha * v_proj.to(dtype=alpha.dtype)
        smoothed = self.short_conv(val, doc_ids=doc_ids)
        delta = self.w_out(smoothed)
        return hidden_states + delta, alpha
