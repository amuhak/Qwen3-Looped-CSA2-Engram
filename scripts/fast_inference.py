#!/usr/bin/env python3
"""Static-Cache + Sparse-Gather + CUDA-Graph (`torch.compile`) Fast Decoder for Qwen3LoopedCSAEngram.

Key optimizations over eager `LoopedIncrementalGenerator`:
  1. Zero-allocation Static Pre-Allocated KV & Indexer Caches (in-place `index_copy_`, zero `torch.cat` copies).
  2. Exact Disjoint-Union Sparse Gather SDPA for CSA2 (`[B, top_k + local_window] = 1280` keys/values per loop
     regardless of whether context length is 4K, 8K, 16K, or 32K — 100% mathematically equivalent to full
     `topk_mask | local_mask`).
  3. CUDA-Graph-safe per-loop decomposition (`Prelude`, `Core[r]` for `r=0..R-1`, `Coda`):
     - Each loop body is compiled separately under `torch.compile(..., mode="reduce-overhead")`,
       enabling **true token-level CDF early exit (`q_threshold < 1.0`)** with a lightweight CDF check
       between loop invocations (immediately skipping remaining loops at `B=1` or once all active rows
       in a batch cross `q_threshold`, while remaining 100% KV-consistent because CSA2 global K/V and
       `K_idx` are written strictly during Loop 0).
     - Also allows switching forced depth `R=1/2/3` without recompiling loop bodies.
  4. Supports both greedy (`temperature=0.0`) and stochastic (`temperature > 0`, `top_p`) batched sampling
     (accelerating both long-context inference benchmarks and Dr. GRPO rollouts).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import LoopedIncrementalGenerator, build_left_padded_batch  # noqa: E402
from looped_qwen3 import Qwen3LoopedCSAEngram  # noqa: E402
from looped_qwen3.csa2 import fp4_e2m1_fake_quant_ste  # noqa: E402
from looped_qwen3.layers import apply_rotary_pos_emb, repeat_kv  # noqa: E402


def _engram_fetch_single_step_static(
    engram_table: Any,
    cur_token_ids: torch.Tensor,  # [B, 1]
    hist_token_ids: torch.Tensor,  # [B, max_order - 1]
    cur_pos: torch.Tensor,  # [B]
) -> torch.Tensor:
    window_ids = torch.cat([hist_token_ids, cur_token_ids], dim=1)
    canon_win = engram_table.canonical_table[window_ids] + 1
    c0 = canon_win[:, -1]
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
    return torch.cat(parts, dim=-1).unsqueeze(1)


def _sdpa_static_dense(
    attn: Any,
    h_norm: torch.Tensor,  # [B, 1, H]
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_buf: torch.Tensor,  # [B, n_kv, C, D]
    v_buf: torch.Tensor,  # [B, n_kv, C, D]
    write_idx: torch.Tensor,  # [1] long
    valid_keys: torch.Tensor,  # [B, C] bool
) -> torch.Tensor:
    bsz = h_norm.shape[0]
    hidden_shape = (bsz, 1, -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(h_norm).view(hidden_shape)).transpose(1, 2)
    k_new = attn.k_norm(attn.k_proj(h_norm).view(hidden_shape)).transpose(1, 2)
    v_new = attn.v_proj(h_norm).view(hidden_shape).transpose(1, 2)
    q, k_new = apply_rotary_pos_emb(q, k_new, cos, sin)

    k_buf.index_copy_(2, write_idx, k_new)
    v_buf.index_copy_(2, write_idx, v_new)

    k_rep = repeat_kv(k_buf, attn.num_key_value_groups)
    v_rep = repeat_kv(v_buf, attn.num_key_value_groups)
    attn_mask = valid_keys[:, None, None, :]  # [B, 1, 1, C] bool
    out = F.scaled_dot_product_attention(
        q, k_rep, v_rep, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=attn.scaling
    )
    out = out.transpose(1, 2).contiguous().reshape(bsz, 1, attn.num_heads * attn.head_dim)
    return attn.o_proj(out)


class _StaticPreludeStepModule(nn.Module):
    """Static-shape Prelude + Engram fetch step for CUDA-Graph per-loop execution."""

    def __init__(self, model: Qwen3LoopedCSAEngram) -> None:
        super().__init__()
        self.model = model
        self.gate_keys_sorted: List[str] = (
            sorted(model.engram_gates.keys(), key=int) if model.engram_gates is not None else []
        )

    def forward(
        self,
        cur_tok: torch.Tensor,  # [B, 1] long
        cur_pos: torch.Tensor,  # [B] long
        write_idx: torch.Tensor,  # [1] long
        tok_hist: torch.Tensor,  # [B, hist_len] long (mutated in-place)
        valid_keys: torch.Tensor,  # [B, C] bool (mutated in-place)
        prelude_k: List[torch.Tensor],
        prelude_v: List[torch.Tensor],
        local_valid_ring: Optional[torch.Tensor] = None,  # [B, W] bool (mutated in-place when refresh_local_kv)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        m = self.model

        # Mark newly written slot valid (global cache + optional O(1) local KV ring buffer)
        valid_keys.index_fill_(1, write_idx, True)
        if local_valid_ring is not None:
            ring_slot = torch.remainder(write_idx, int(local_valid_ring.shape[1]))
            local_valid_ring.index_fill_(1, ring_slot, True)

        # Fetch static Engram vector ONCE before Loop 0
        engram_k_list: List[torch.Tensor] = []
        engram_v_list: List[torch.Tensor] = []
        if m.engram_table is not None:
            engram_vec = _engram_fetch_single_step_static(m.engram_table, cur_tok, tok_hist, cur_pos)
            if tok_hist.shape[1] == 1:
                tok_hist.copy_(cur_tok)
            elif tok_hist.shape[1] > 1:
                tok_hist[:, :-1].copy_(tok_hist[:, 1:].clone())
                tok_hist[:, -1:].copy_(cur_tok)
            if m.engram_gates is not None:
                for gk in self.gate_keys_sorted:
                    k_e, v_e = m.engram_gates[gk].precompute_kv(engram_vec)
                    engram_k_list.append(k_e)
                    engram_v_list.append(v_e)

        hidden_states = m.embed_tokens(cur_tok)
        cos, sin = m.rotary_emb(hidden_states, cur_pos.unsqueeze(1))

        h = hidden_states
        for idx, layer in enumerate(m.prelude):
            residual = h
            h_norm = layer.input_layernorm(h)
            attn_out = _sdpa_static_dense(
                layer.self_attn, h_norm, cos, sin, prelude_k[idx], prelude_v[idx], write_idx, valid_keys
            )
            h = residual + attn_out
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        return h, cos, sin, engram_k_list, engram_v_list


class _StaticCoreLoopStepModule(nn.Module):
    """Static-shape single Core loop pass `r` + `exit_gate` stop probability (CUDA-Graph-safe)."""

    def __init__(
        self,
        model: Qwen3LoopedCSAEngram,
        *,
        loop_idx: int,
        use_sparse_gather: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.loop_idx = int(loop_idx)
        self.use_sparse_gather = bool(use_sparse_gather)
        self.gate_keys_sorted: List[str] = (
            sorted(model.engram_gates.keys(), key=int) if model.engram_gates is not None else []
        )
        self.gate_key_to_idx: Dict[str, int] = {gk: gi for gi, gk in enumerate(self.gate_keys_sorted)}

    def _csa2_attend_static(
        self,
        attn: Any,
        h_norm: torch.Tensor,  # [B, 1, H]
        q_states: torch.Tensor,  # [B, n_q, 1, D]
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_buf: torch.Tensor,  # [B, n_kv, C, D]
        v_buf: torch.Tensor,  # [B, n_kv, C, D]
        k_idx_buf: torch.Tensor,  # [B, C, d_idx]
        write_idx: torch.Tensor,  # [1] long
        valid_keys: torch.Tensor,  # [B, C] bool
        local_offsets: torch.Tensor,  # [W] long: [-(W-1)..0]
        loop_idx: int = 0,
        local_k_ring: Optional[torch.Tensor] = None,  # [B, n_kv, W, D] for r >= 1 when refresh_local_kv
        local_v_ring: Optional[torch.Tensor] = None,  # [B, n_kv, W, D]
        local_valid_ring: Optional[torch.Tensor] = None,  # [B, W] bool
    ) -> torch.Tensor:
        bsz = h_norm.shape[0]
        max_len = k_buf.shape[2]
        idxr = attn.csa2_indexer
        top_k = int(idxr.top_k)
        local_win = int(idxr.local_window)
        q_idx_proj = idxr.get_q_idx_proj(loop_idx) if hasattr(idxr, "get_q_idx_proj") else idxr.q_idx_proj

        if self.use_sparse_gather and max_len > (top_k + local_win) and top_k > 0:
            # Exact disjoint-union sparse gather: (TopK \ LocalWindow) U LocalWindow -> fixed static [B, K + W]
            q_idx = q_idx_proj(h_norm.to(dtype=q_idx_proj.weight.dtype)).float()  # [B, 1, d_idx]
            scores = torch.matmul(q_idx, k_idx_buf.float().transpose(-1, -2)).squeeze(1) * idxr.scale  # [B, C]
            neg_inf = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(~valid_keys, neg_inf)

            _, topk_idx = torch.topk(scores, k=top_k, dim=-1)  # [B, K]

            raw_local = write_idx + local_offsets  # [W]
            local_in_bounds = raw_local >= 0  # [W]
            local_idx = raw_local.clamp(min=0).unsqueeze(0).expand(bsz, -1)  # [B, W]
            local_start = (write_idx - local_win + 1).clamp(min=0)  # [1]

            sel_idx = torch.cat([topk_idx, local_idx], dim=-1)  # [B, K + W]
            topk_valid = valid_keys.gather(1, topk_idx) & (topk_idx < local_start)
            local_valid = valid_keys.gather(1, local_idx) & local_in_bounds.unsqueeze(0)
            sel_valid = torch.cat([topk_valid, local_valid], dim=-1)  # [B, K + W]
            sel_valid = sel_valid | (~sel_valid.any(dim=-1, keepdim=True))

            n_kv = k_buf.shape[1]
            head_dim = k_buf.shape[3]
            g_idx = sel_idx[:, None, :, None].expand(bsz, n_kv, top_k + local_win, head_dim)
            k_sel = k_buf.gather(2, g_idx)
            v_sel = v_buf.gather(2, g_idx)

            k_rep = repeat_kv(k_sel, attn.num_key_value_groups)
            v_rep = repeat_kv(v_sel, attn.num_key_value_groups)
            out = F.scaled_dot_product_attention(
                q_states,
                k_rep,
                v_rep,
                attn_mask=sel_valid[:, None, None, :],
                dropout_p=0.0,
                is_causal=False,
                scale=attn.scaling,
            )
        else:
            if top_k <= 0:
                ar = torch.arange(max_len, device=h_norm.device, dtype=torch.long)
                local_start = (write_idx - local_win + 1).clamp(min=0)
                keep = valid_keys & (ar >= local_start) & (ar <= write_idx)
            elif max_len <= top_k:
                keep = valid_keys
            else:
                q_idx = q_idx_proj(h_norm.to(dtype=q_idx_proj.weight.dtype)).float()
                scores = torch.matmul(q_idx, k_idx_buf.float().transpose(-1, -2)).squeeze(1) * idxr.scale
                neg_inf = torch.finfo(scores.dtype).min
                scores = scores.masked_fill(~valid_keys, neg_inf)
                _, topk_idx = torch.topk(scores, k=top_k, dim=-1)
                topk_mask = torch.zeros_like(valid_keys)
                topk_mask.scatter_(1, topk_idx, True)
                ar = torch.arange(max_len, device=h_norm.device, dtype=torch.long)
                local_start = (write_idx - local_win + 1).clamp(min=0)
                local_mask = (ar >= local_start) & (ar <= write_idx)
                keep = (topk_mask | local_mask.unsqueeze(0)) & valid_keys
            keep = keep | (~keep.any(dim=-1, keepdim=True))
            k_rep = repeat_kv(k_buf, attn.num_key_value_groups)
            v_rep = repeat_kv(v_buf, attn.num_key_value_groups)
            out = F.scaled_dot_product_attention(
                q_states,
                k_rep,
                v_rep,
                attn_mask=keep[:, None, None, :],
                dropout_p=0.0,
                is_causal=False,
                scale=attn.scaling,
            )

        # Hybrid CSA2 O(1) W=local_window Local-KV Fresh Refresh on Loops r >= 1 (zero-allocation ring buffer)
        if (
            loop_idx > 0
            and getattr(attn, "local_kv_gate", None) is not None
            and local_k_ring is not None
            and local_v_ring is not None
            and local_valid_ring is not None
        ):
            hidden_shape = (bsz, 1, -1, attn.head_dim)
            k_loc_new = attn.k_norm(attn.k_proj(h_norm).view(hidden_shape)).transpose(1, 2)
            v_loc_new = attn.v_proj(h_norm).view(hidden_shape).transpose(1, 2)
            k_loc_new = attn._apply_rotary_q_only(k_loc_new, cos, sin)
            ring_slot = torch.remainder(write_idx, int(local_k_ring.shape[2]))
            local_k_ring.index_copy_(2, ring_slot, k_loc_new)
            local_v_ring.index_copy_(2, ring_slot, v_loc_new)
            loc_mask = local_valid_ring[:, None, None, :]
            loc_mask = loc_mask | (~loc_mask.any(dim=-1, keepdim=True))
            loc_out = F.scaled_dot_product_attention(
                q_states,
                repeat_kv(local_k_ring, attn.num_key_value_groups),
                repeat_kv(local_v_ring, attn.num_key_value_groups),
                attn_mask=loc_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=attn.scaling,
            )
            g_idx_gate = min(loop_idx - 1, attn.local_kv_gate.shape[0] - 1)
            out = out + attn.local_kv_gate[g_idx_gate].to(dtype=out.dtype) * loc_out

        out = out.transpose(1, 2).contiguous().reshape(bsz, 1, attn.num_heads * attn.head_dim)
        proj = attn.o_proj(out)
        if loop_idx > 0 and getattr(attn, "o_loop_lora", None) is not None:
            proj = proj + attn.o_loop_lora(out, loop_idx)
        return proj

    def forward(
        self,
        h: torch.Tensor,  # [B, 1, H]
        h_anchor: torch.Tensor,  # [B, 1, H]
        cos: torch.Tensor,
        sin: torch.Tensor,
        write_idx: torch.Tensor,  # [1] long
        valid_keys: torch.Tensor,  # [B, C] bool
        core_k: List[torch.Tensor],
        core_v: List[torch.Tensor],
        core_k_idx: List[torch.Tensor],
        engram_k_list: List[torch.Tensor],
        engram_v_list: List[torch.Tensor],
        engram_conv_bufs_r: List[torch.Tensor],  # one per gate_key for this loop r
        local_offsets: torch.Tensor,  # [W] long
        local_k_ring_r: Optional[List[torch.Tensor]] = None,
        local_v_ring_r: Optional[List[torch.Tensor]] = None,
        local_valid_ring: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        cfg = m.config
        bsz = h.shape[0]
        r = self.loop_idx

        if r > 0:
            mix = torch.sigmoid(m.alpha_mix).to(dtype=h.dtype)
            h = (1.0 - mix) * h + mix * h_anchor

        has_engram = (m.engram_gates is not None) and (len(engram_k_list) > 0)
        for core_idx, layer in enumerate(m.core):
            gate_key = str(core_idx)
            if has_engram and gate_key in self.gate_key_to_idx:
                gi = self.gate_key_to_idx[gate_key]
                gate = m.engram_gates[gate_key]  # type: ignore[index]
                k_e = engram_k_list[gi]
                v_e = engram_v_list[gi]
                q_e = gate.q_norm(gate.w_q(h))
                gate_logits = (q_e * k_e.to(dtype=q_e.dtype)).sum(dim=-1, keepdim=True) * gate.gate_scale
                alpha = torch.sigmoid(gate_logits)
                val = alpha * v_e.to(dtype=alpha.dtype)

                k_size = int(gate.short_conv.kernel_size)
                if k_size > 1:
                    buf = engram_conv_bufs_r[gi]
                    win = torch.cat([buf, val], dim=1)  # [B, k_size, C]
                    smoothed = F.conv1d(
                        win.transpose(1, 2),
                        gate.short_conv.conv.weight,
                        bias=None,
                        padding=0,
                        groups=gate.short_conv.conv.groups,
                    ).transpose(1, 2)
                    buf.copy_(win[:, 1:, :])
                else:
                    smoothed = gate.short_conv(val, doc_ids=None)
                h = h + gate.w_out(smoothed)

            residual = h
            h_norm = (
                layer.get_input_layernorm(r)(h) if hasattr(layer, "get_input_layernorm") else layer.input_layernorm(h)
            )
            attn = layer.self_attn
            hidden_shape = (bsz, 1, -1, attn.head_dim)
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
                core_k[core_idx].index_copy_(2, write_idx, k_new)
                core_v[core_idx].index_copy_(2, write_idx, v_new)
                core_k_idx[core_idx].index_copy_(1, write_idx, k_idx_new)
            else:
                q_states = attn._apply_rotary_q_only(q_states, cos, sin)

            attn_out = self._csa2_attend_static(
                attn,
                h_norm,
                q_states,
                cos,
                sin,
                core_k[core_idx],
                core_v[core_idx],
                core_k_idx[core_idx],
                write_idx,
                valid_keys,
                local_offsets,
                loop_idx=r,
                local_k_ring=(local_k_ring_r[core_idx] if local_k_ring_r else None),
                local_v_ring=(local_v_ring_r[core_idx] if local_v_ring_r else None),
                local_valid_ring=local_valid_ring,
            )
            if getattr(layer, "loop_res_scale_attn", None) is not None:
                s_idx = min(r, layer.loop_res_scale_attn.shape[0] - 1)
                attn_out = attn_out * layer.loop_res_scale_attn[s_idx].to(dtype=attn_out.dtype)
            h = residual + attn_out
            h_post = (
                layer.get_post_attention_layernorm(r)(h)
                if hasattr(layer, "get_post_attention_layernorm")
                else layer.post_attention_layernorm(h)
            )
            mlp_out = layer.mlp(h_post, loop_idx=r)
            if getattr(layer, "loop_res_scale_mlp", None) is not None:
                s_idx = min(r, layer.loop_res_scale_mlp.shape[0] - 1)
                mlp_out = mlp_out * layer.loop_res_scale_mlp[s_idx].to(dtype=mlp_out.dtype)
            h = h + mlp_out

        stop_prob = m.exit_gate(h).squeeze(-1)  # [B] float32 in (0, 1)
        return h, stop_prob


class _StaticCodaStepModule(nn.Module):
    """Static-shape Coda + Norm + LM head step (CUDA-Graph-safe)."""

    def __init__(self, model: Qwen3LoopedCSAEngram) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        h: torch.Tensor,  # [B, 1, H]
        cos: torch.Tensor,
        sin: torch.Tensor,
        write_idx: torch.Tensor,  # [1] long
        valid_keys: torch.Tensor,  # [B, C] bool
        coda_k: List[torch.Tensor],
        coda_v: List[torch.Tensor],
    ) -> torch.Tensor:
        m = self.model
        for idx, layer in enumerate(m.coda):
            residual = h
            h_norm = layer.input_layernorm(h)
            attn_out = _sdpa_static_dense(
                layer.self_attn, h_norm, cos, sin, coda_k[idx], coda_v[idx], write_idx, valid_keys
            )
            h = residual + attn_out
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        h_last = m.norm(h)
        return m.lm_head(h_last).squeeze(1)  # [B, V]


class FastLoopedDecoder:
    """High-throughput Static-Cache + Sparse-Gather + Per-Loop CUDA-Graph Decoder with True CDF Early Exit."""

    def __init__(
        self,
        model: Qwen3LoopedCSAEngram,
        pad_token_id: int,
        *,
        compile_decode: bool = True,
        compile_mode: str = "reduce-overhead",
        use_sparse_gather: bool = True,
        max_compiled_loops: Optional[int] = None,
    ) -> None:
        self.model = model
        self.pad_token_id = int(pad_token_id)
        self.compile_decode = bool(compile_decode)
        self.compile_mode = str(compile_mode)
        self.use_sparse_gather = bool(use_sparse_gather)
        self._max_loops = max(int(model.config.num_loops), int(max_compiled_loops or 0), 3)
        self._prefill_helper = LoopedIncrementalGenerator(model, pad_token_id=pad_token_id)

        self._prelude_mod = _StaticPreludeStepModule(model)
        self._core_mods: List[_StaticCoreLoopStepModule] = [
            _StaticCoreLoopStepModule(model, loop_idx=r, use_sparse_gather=use_sparse_gather)
            for r in range(self._max_loops)
        ]
        self._coda_mod = _StaticCodaStepModule(model)

        self._prelude_fn: Any = self._prelude_mod
        self._core_fns: List[Any] = list(self._core_mods)
        self._coda_fn: Any = self._coda_mod
        if self.compile_decode:
            try:
                import torch._inductor.config as _ind_cfg

                if hasattr(_ind_cfg.triton, "cudagraph_support_input_mutation"):
                    _ind_cfg.triton.cudagraph_support_input_mutation = True
            except Exception:
                pass
            self._prelude_fn = torch.compile(self._prelude_mod, mode=self.compile_mode, fullgraph=False)
            self._core_fns = [
                torch.compile(cm, mode=self.compile_mode, fullgraph=False) for cm in self._core_mods
            ]
            self._coda_fn = torch.compile(self._coda_mod, mode=self.compile_mode, fullgraph=False)

        self.last_gen_stats: Dict[str, Any] = {}
        # Persistent static buffer pool keyed by (bsz, max_cache_len, device_str) for zero-recapture CUDA Graphs
        self._buffer_pool: Dict[Tuple[int, int, str], Dict[str, Any]] = {}

    def _ensure_loop_modules(self, R: int) -> None:
        while len(self._core_mods) < R:
            r = len(self._core_mods)
            cm = _StaticCoreLoopStepModule(self.model, loop_idx=r, use_sparse_gather=self.use_sparse_gather)
            self._core_mods.append(cm)
            self._core_fns.append(
                torch.compile(cm, mode=self.compile_mode, fullgraph=False) if self.compile_decode else cm
            )

    @staticmethod
    def _mark_cudagraph_step(compile_decode: bool) -> None:
        if compile_decode and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

    @torch.no_grad()
    def prefill_to_static_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        cache_len_align: int = 64,
        q_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run exact prefill (honoring `q_threshold`) and copy into pre-allocated static buffers."""
        bsz, prefill_len = input_ids.shape
        device = input_ids.device
        raw_cap = prefill_len + max_new_tokens + 1
        max_cache_len = ((raw_cap + cache_len_align - 1) // cache_len_align) * cache_len_align

        m = self.model
        cfg = m.config
        use_local_kv_ring = bool(getattr(cfg, "csa2_refresh_local_kv", False))
        eff_q_thresh = float(cfg.exit_q_threshold if q_threshold is None else q_threshold)
        if use_local_kv_ring and eff_q_thresh < 1.0:
            if not getattr(self, "_warned_local_kv_fixed_r", False):
                print(
                    f"[FastLoopedDecoder] csa2_refresh_local_kv=True: forcing fixed R={int(cfg.num_loops)} "
                    f"(q_threshold {eff_q_thresh} -> 1.0) because per-token early exit breaks local K/V ring consistency.",
                    flush=True,
                )
                self._warned_local_kv_fixed_r = True
            eff_q_thresh = 1.0

        logits, dyn_state = self._prefill_helper.prefill_and_decode_step(
            input_ids, attention_mask, position_ids, state=None, q_threshold=eff_q_thresh
        )

        dtype = m.embed_tokens.weight.dtype
        n_kv = int(cfg.num_key_value_heads)
        head_dim = int(cfg.head_dim)
        d_idx = int(cfg.csa2_indexer_dim)
        R = int(cfg.num_loops)
        alloc_loops = max(R, self._max_loops)
        self._ensure_loop_modules(alloc_loops)
        gate_keys_sorted = sorted(m.engram_gates.keys(), key=int) if m.engram_gates is not None else []
        hist_len = int(dyn_state["tok_hist"].shape[1])
        idxr0 = m.core[0].self_attn.csa2_indexer if len(m.core) > 0 else None
        local_win = max(1, int(idxr0.local_window)) if idxr0 is not None else max(1, int(cfg.csa2_local_window))

        pool_key = (bsz, max_cache_len, str(device))
        static_state = self._buffer_pool.get(pool_key)
        is_reused_pool = static_state is not None
        if static_state is None:
            # Cap pool size to 2 buckets to prevent unbounded VRAM accumulation if lengths vary widely
            if len(self._buffer_pool) >= 2:
                self._buffer_pool.clear()

            def _alloc_kv_list(n_layers: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
                ks = [torch.zeros((bsz, n_kv, max_cache_len, head_dim), dtype=dtype, device=device) for _ in range(n_layers)]
                vs = [torch.zeros((bsz, n_kv, max_cache_len, head_dim), dtype=dtype, device=device) for _ in range(n_layers)]
                return ks, vs

            prelude_k, prelude_v = _alloc_kv_list(len(m.prelude))
            core_k, core_v = _alloc_kv_list(len(m.core))
            coda_k, coda_v = _alloc_kv_list(len(m.coda))
            ki_dtype = dyn_state["core_k_idx"][0].dtype if dyn_state["core_k_idx"] else dtype
            core_k_idx = [torch.zeros((bsz, max_cache_len, d_idx), dtype=ki_dtype, device=device) for _ in range(len(m.core))]
            valid_keys = torch.zeros((bsz, max_cache_len), dtype=torch.bool, device=device)

            # Optional O(1) W=local_window ring buffers for Hybrid CSA2 local K/V refresh (Loops r >= 1)
            local_k_ring_by_loop: List[Optional[List[torch.Tensor]]] = [None]
            local_v_ring_by_loop: List[Optional[List[torch.Tensor]]] = [None]
            local_valid_ring: Optional[torch.Tensor] = None
            if use_local_kv_ring:
                local_valid_ring = torch.zeros((bsz, local_win), dtype=torch.bool, device=device)
                for _r in range(1, alloc_loops):
                    local_k_ring_by_loop.append(
                        [torch.zeros((bsz, n_kv, local_win, head_dim), dtype=dtype, device=device) for _ in range(len(m.core))]
                    )
                    local_v_ring_by_loop.append(
                        [torch.zeros((bsz, n_kv, local_win, head_dim), dtype=dtype, device=device) for _ in range(len(m.core))]
                    )
            else:
                for _r in range(1, alloc_loops):
                    local_k_ring_by_loop.append(None)
                    local_v_ring_by_loop.append(None)

            engram_conv_by_loop: List[List[torch.Tensor]] = []
            for _r in range(alloc_loops):
                loop_bufs: List[torch.Tensor] = []
                for gk in gate_keys_sorted:
                    gate = m.engram_gates[gk]  # type: ignore[index]
                    k_size = int(gate.short_conv.kernel_size)
                    if k_size > 1:
                        loop_bufs.append(torch.zeros((bsz, k_size - 1, int(cfg.hidden_size)), dtype=dtype, device=device))
                engram_conv_by_loop.append(loop_bufs)

            local_offsets = torch.arange(-local_win + 1, 1, dtype=torch.long, device=device)
            static_state = {
                "prelude_k": prelude_k,
                "prelude_v": prelude_v,
                "core_k": core_k,
                "core_v": core_v,
                "core_k_idx": core_k_idx,
                "coda_k": coda_k,
                "coda_v": coda_v,
                "local_k_ring_by_loop": local_k_ring_by_loop,
                "local_v_ring_by_loop": local_v_ring_by_loop,
                "local_valid_ring": local_valid_ring,
                "engram_conv_by_loop": engram_conv_by_loop,
                "valid_keys": valid_keys,
                "tok_hist": torch.zeros((bsz, hist_len), dtype=torch.long, device=device),
                "cur_pos": torch.zeros((bsz,), dtype=torch.long, device=device),
                "write_idx": torch.zeros((1,), dtype=torch.long, device=device),
                "local_offsets": local_offsets,
                "max_cache_len": max_cache_len,
            }
            self._buffer_pool[pool_key] = static_state

        # Copy prefill states in-place into persistent static buffers (exact same GPU addresses for CUDA Graphs!)
        # Zero stale tails on buffer reuse so masked SDPA tiles never accumulate dirty values across calls.
        for idx, (k_src, v_src) in enumerate(dyn_state["prelude_kv"]):
            static_state["prelude_k"][idx][:, :, :prefill_len, :].copy_(k_src)
            static_state["prelude_v"][idx][:, :, :prefill_len, :].copy_(v_src)
            if is_reused_pool and prefill_len < max_cache_len:
                static_state["prelude_k"][idx][:, :, prefill_len:, :].zero_()
                static_state["prelude_v"][idx][:, :, prefill_len:, :].zero_()
        for idx, (k_src, v_src) in enumerate(dyn_state["core_kv"]):
            static_state["core_k"][idx][:, :, :prefill_len, :].copy_(k_src)
            static_state["core_v"][idx][:, :, :prefill_len, :].copy_(v_src)
            if is_reused_pool and prefill_len < max_cache_len:
                static_state["core_k"][idx][:, :, prefill_len:, :].zero_()
                static_state["core_v"][idx][:, :, prefill_len:, :].zero_()
        for idx, (k_src, v_src) in enumerate(dyn_state["coda_kv"]):
            static_state["coda_k"][idx][:, :, :prefill_len, :].copy_(k_src)
            static_state["coda_v"][idx][:, :, :prefill_len, :].copy_(v_src)
            if is_reused_pool and prefill_len < max_cache_len:
                static_state["coda_k"][idx][:, :, prefill_len:, :].zero_()
                static_state["coda_v"][idx][:, :, prefill_len:, :].zero_()
        for idx, ki_src in enumerate(dyn_state["core_k_idx"]):
            static_state["core_k_idx"][idx][:, :prefill_len, :].copy_(ki_src)
            if is_reused_pool and prefill_len < max_cache_len:
                static_state["core_k_idx"][idx][:, prefill_len:, :].zero_()

        # Populate O(1) W=local_window ring buffers using exact circular slot mapping `slot = t % local_win`
        if use_local_kv_ring and static_state["local_valid_ring"] is not None:
            static_state["local_valid_ring"].zero_()
            take = min(prefill_len, local_win)
            t_start = prefill_len - take
            ring_slots = torch.remainder(torch.arange(t_start, prefill_len, dtype=torch.long, device=device), local_win)
            static_state["local_valid_ring"].index_copy_(1, ring_slots, dyn_state["valid_keys"][:, t_start:prefill_len])
            core_local_kv = dyn_state.get("core_local_kv", {})
            for r in range(1, alloc_loops):
                rk_list = static_state["local_k_ring_by_loop"][r]
                rv_list = static_state["local_v_ring_by_loop"][r]
                if rk_list is None or rv_list is None:
                    continue
                for core_idx in range(len(m.core)):
                    if is_reused_pool or take < local_win:
                        rk_list[core_idx].zero_()
                        rv_list[core_idx].zero_()
                    kv_pair = core_local_kv.get((r, core_idx))
                    if kv_pair is not None:
                        k_loc_src, v_loc_src = kv_pair
                        rk_list[core_idx].index_copy_(2, ring_slots, k_loc_src)
                        rv_list[core_idx].index_copy_(2, ring_slots, v_loc_src)

        static_state["valid_keys"].zero_()
        static_state["valid_keys"][:, :prefill_len].copy_(dyn_state["valid_keys"])
        if hist_len > 0:
            static_state["tok_hist"].copy_(dyn_state["tok_hist"])
        static_state["cur_pos"].copy_(dyn_state["last_pos"])
        static_state["write_idx"].fill_(prefill_len)

        for r in range(alloc_loops):
            slot = 0
            for gk in gate_keys_sorted:
                gate = m.engram_gates[gk]  # type: ignore[index]
                if int(gate.short_conv.kernel_size) > 1:
                    buf = dyn_state["engram_conv"].get((gk, r))
                    if buf is not None:
                        static_state["engram_conv_by_loop"][r][slot].copy_(buf)
                    else:
                        static_state["engram_conv_by_loop"][r][slot].zero_()
                    slot += 1

        static_state["last_step_token_loops"] = dyn_state.get("last_step_token_loops")
        static_state["last_step_loops_executed"] = dyn_state.get("last_step_loops_executed", R)
        del dyn_state
        return logits, static_state

    @torch.no_grad()
    def decode_one_token(
        self,
        next_tok: torch.Tensor,
        state: Dict[str, Any],
        *,
        q_threshold: Optional[float] = None,
        active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Advance static cache by 1 token (`next_tok: [B, 1]`) with optional true CDF early exit (`q < 1.0`)."""
        m = self.model
        cfg = m.config
        R = int(cfg.num_loops)
        self._ensure_loop_modules(R)
        q_thresh = float(cfg.exit_q_threshold if q_threshold is None else q_threshold)
        if getattr(cfg, "csa2_refresh_local_kv", False) and q_thresh < 1.0:
            q_thresh = 1.0
        do_early_exit = (q_thresh < 1.0) and (R > 1)
        bsz = next_tok.shape[0]
        device = next_tok.device

        state["cur_pos"].add_(1)

        # 1. Prelude + Engram fetch (always once per token)
        self._mark_cudagraph_step(self.compile_decode)
        h_anchor, cos, sin, engram_k_list, engram_v_list = self._prelude_fn(
            next_tok,
            state["cur_pos"],
            state["write_idx"],
            state["tok_hist"],
            state["valid_keys"],
            state["prelude_k"],
            state["prelude_v"],
            state.get("local_valid_ring"),
        )

        # 2. Per-loop Core with lightweight CDF early exit check between loop invocations
        h = h_anchor
        selected_h: Optional[torch.Tensor] = None
        if do_early_exit:
            remaining_prob = torch.ones((bsz,), dtype=torch.float32, device=device)
            cdf_prob = torch.zeros((bsz,), dtype=torch.float32, device=device)
            # Finished batch rows (if any) are treated as already exited so they never block early break!
            if active_mask is not None:
                exited_mask = ~active_mask
            else:
                exited_mask = torch.zeros((bsz,), dtype=torch.bool, device=device)
            tok_loops = torch.full((bsz,), float(R), dtype=torch.float32, device=device)
        else:
            remaining_prob = None
            cdf_prob = None
            exited_mask = None
            tok_loops = torch.full((bsz,), float(R), dtype=torch.float32, device=device)

        loops_executed = 0
        loc_k_rings = state.get("local_k_ring_by_loop")
        loc_v_rings = state.get("local_v_ring_by_loop")
        loc_valid_ring = state.get("local_valid_ring")
        for r in range(R):
            self._mark_cudagraph_step(self.compile_decode)
            h, stop_prob = self._core_fns[r](
                h,
                h_anchor,
                cos,
                sin,
                state["write_idx"],
                state["valid_keys"],
                state["core_k"],
                state["core_v"],
                state["core_k_idx"],
                engram_k_list,
                engram_v_list,
                state["engram_conv_by_loop"][r],
                state["local_offsets"],
                (loc_k_rings[r] if loc_k_rings is not None else None),
                (loc_v_rings[r] if loc_v_rings is not None else None),
                loc_valid_ring,
            )
            loops_executed = r + 1

            if do_early_exit:
                assert remaining_prob is not None and cdf_prob is not None and exited_mask is not None
                if r < R - 1:
                    sp = stop_prob.float()
                    p_r = remaining_prob * sp
                    remaining_prob = remaining_prob * (1.0 - sp)
                else:
                    p_r = remaining_prob
                cdf_prob = cdf_prob + p_r

                newly_exited = (~exited_mask) & ((cdf_prob >= q_thresh) | (r == R - 1))
                if selected_h is None:
                    selected_h = h.clone()
                else:
                    selected_h = torch.where(newly_exited[:, None, None], h, selected_h)
                tok_loops = torch.where(newly_exited, torch.full_like(tok_loops, float(r + 1)), tok_loops)
                exited_mask = exited_mask | newly_exited
                if bool(exited_mask.all().item()):
                    break

        final_h = selected_h if (do_early_exit and selected_h is not None) else h

        # 3. Coda + Norm + LM head
        self._mark_cudagraph_step(self.compile_decode)
        logits = self._coda_fn(
            final_h,
            cos,
            sin,
            state["write_idx"],
            state["valid_keys"],
            state["coda_k"],
            state["coda_v"],
        )

        state["write_idx"].add_(1)
        state["last_step_token_loops"] = tok_loops
        state["last_step_loops_executed"] = loops_executed
        return logits.clone() if self.compile_decode else logits

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_token_lists: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        stop_token_ids: Sequence[int],
        device: torch.device,
        temperature: float = 0.0,
        top_p: float = 1.0,
        cache_len_align: int = 64,
        return_logprobs: bool = False,
        q_threshold: Optional[float] = None,
    ) -> Any:
        """Generate `max_new_tokens` with fixed-batch static KV, per-loop CUDA Graphs & optional CDF early exit."""
        bsz = len(prompt_token_lists)
        if bsz == 0:
            self.last_gen_stats = {}
            return ([], []) if return_logprobs else []
        R = int(self.model.config.num_loops)
        q_thresh = float(self.model.config.exit_q_threshold if q_threshold is None else q_threshold)
        if getattr(self.model.config, "csa2_refresh_local_kv", False) and q_thresh < 1.0:
            q_thresh = 1.0
        stop_set = set(int(t) for t in stop_token_ids)
        input_ids, attention_mask, position_ids = build_left_padded_batch(
            prompt_token_lists, pad_token_id=self.pad_token_id, device=device
        )
        logits, state = self.prefill_to_static_state(
            input_ids,
            attention_mask,
            position_ids,
            max_new_tokens=max_new_tokens,
            cache_len_align=cache_len_align,
            q_threshold=q_thresh,
        )

        outputs: List[List[int]] = [[] for _ in range(bsz)]
        out_logprobs: List[List[float]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        pad_id = self.pad_token_id

        # Track per-token exit depth & batch-step loops executed across generated tokens
        loop_hist = [0] * R
        tok_loops_sum = 0.0
        tok_count = 0
        batch_loops_sum = 0
        decode_steps = 0

        # Account for first generated token (produced by prefill's last position)
        prefill_tl = state.get("last_step_token_loops")
        if prefill_tl is not None and prefill_tl.ndim == 2:
            last_prefill_loops = prefill_tl[:, -1].tolist()
        else:
            last_prefill_loops = [float(R)] * bsz
        for i in range(bsz):
            lp_i = max(1, min(R, int(round(last_prefill_loops[i]))))
            loop_hist[lp_i - 1] += 1
            tok_loops_sum += float(lp_i)
            tok_count += 1

        for step in range(max_new_tokens):
            raw_logits_f = logits.float()
            if temperature <= 0.0:
                next_toks = raw_logits_f.argmax(dim=-1)
            else:
                scaled = raw_logits_f / float(temperature)
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cumprobs = probs.cumsum(dim=-1)
                    remove = cumprobs > float(top_p)
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    probs = F.softmax(sorted_logits, dim=-1)
                    sampled = torch.multinomial(probs, num_samples=1)
                    next_toks = sorted_idx.gather(-1, sampled).squeeze(-1)
                else:
                    probs = F.softmax(scaled, dim=-1)
                    next_toks = torch.multinomial(probs, num_samples=1).squeeze(-1)

            if return_logprobs:
                step_lp = -F.cross_entropy(raw_logits_f, next_toks, reduction="none")
                lp_list = step_lp.tolist()
            else:
                lp_list = None

            tok_list = next_toks.tolist()
            all_done = True
            for i in range(bsz):
                if not finished[i]:
                    t = int(tok_list[i])
                    outputs[i].append(t)
                    if lp_list is not None:
                        out_logprobs[i].append(float(lp_list[i]))
                    if t in stop_set:
                        finished[i] = True
                if not finished[i]:
                    all_done = False

            if all_done or step + 1 >= max_new_tokens:
                break

            # Keep finished rows feeding pad_id so static batch shape stays invariant for CUDA Graphs
            feed_toks = next_toks.clone()
            active_rows = [not finished[i] for i in range(bsz)]
            for i in range(bsz):
                if finished[i]:
                    feed_toks[i] = pad_id
            active_mask = torch.tensor(active_rows, dtype=torch.bool, device=device)
            logits = self.decode_one_token(
                feed_toks.unsqueeze(1), state, q_threshold=q_thresh, active_mask=active_mask
            )
            decode_steps += 1
            batch_loops_sum += int(state.get("last_step_loops_executed", R))
            step_tl = state.get("last_step_token_loops")
            if step_tl is not None:
                step_tl_list = step_tl.tolist()
                for i in range(bsz):
                    if active_rows[i]:
                        lp_i = max(1, min(R, int(round(step_tl_list[i]))))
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
        return (outputs, out_logprobs) if return_logprobs else outputs
