"""Qwen3 backbone building blocks with exact Hugging Face Qwen3-0.6B-Base numerical parity
plus Cross-Loop CSA2 integration hooks.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen3LoopedCSAEngramConfig
from .csa2 import CSA2Indexer, CSA2LayerCache, CSA2LoopCache, fp4_e2m1_fake_quant_ste


def _check_sdpa_enable_gqa() -> bool:
    try:
        q = torch.zeros(1, 2, 1, 1)
        k = torch.zeros(1, 1, 1, 1)
        v = torch.zeros(1, 1, 1, 1)
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_ENABLE_GQA = _check_sdpa_enable_gqa()


class Qwen3RMSNorm(nn.Module):
    """Exact replica of Hugging Face `Qwen3RMSNorm` (FP32 variance, cast back before weight multiply)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Qwen3RotaryEmbedding(nn.Module):
    """Exact replica of Hugging Face `Qwen3RotaryEmbedding` (default RoPE with theta=1e6)."""

    def __init__(self, config: Qwen3LoopedCSAEngramConfig) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64).float() / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype != torch.float32:
            dev = self.inv_freq.device
            inv_freq = 1.0 / (
                self.rope_theta
                ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=dev).float() / self.head_dim)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class LoopLoRADelta(nn.Module):
    """Zero-init per-loop LoRA delta for Loops `r >= 1` (exact 0.0 contribution at Step 0 and Loop 0)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_extra_loops: int,
        rank: int,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.num_extra_loops = max(1, int(num_extra_loops))
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, self.rank))
        self.lora_a = nn.Parameter(torch.empty(self.num_extra_loops, self.rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.num_extra_loops, out_features, self.rank))
        for idx in range(self.num_extra_loops):
            nn.init.kaiming_uniform_(self.lora_a[idx], a=math.sqrt(5))

    def forward(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        idx = min(max(0, int(loop_idx) - 1), self.num_extra_loops - 1)
        h = F.linear(x, self.lora_a[idx].to(dtype=x.dtype))
        return F.linear(h, self.lora_b[idx].to(dtype=x.dtype)) * self.scale


class Qwen3MLP(nn.Module):
    """Exact Qwen3 SwiGLU MLP (`1024 -> 3072 -> 1024`), with optional per-loop LoRA for core Loops r>=1."""

    def __init__(self, config: Qwen3LoopedCSAEngramConfig, is_core_layer: bool = False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        rank = int(getattr(config, "loop_lora_rank", 0))
        if is_core_layer and rank > 0 and config.num_loops > 1:
            n_extra = config.num_loops - 1
            alpha = float(getattr(config, "loop_lora_alpha", 32.0))
            self.gate_loop_lora: Optional[LoopLoRADelta] = LoopLoRADelta(
                self.hidden_size, self.intermediate_size, n_extra, rank, alpha
            )
            self.up_loop_lora: Optional[LoopLoRADelta] = LoopLoRADelta(
                self.hidden_size, self.intermediate_size, n_extra, rank, alpha
            )
            self.down_loop_lora: Optional[LoopLoRADelta] = LoopLoRADelta(
                self.intermediate_size, self.hidden_size, n_extra, rank, alpha
            )
        else:
            self.gate_loop_lora = None
            self.up_loop_lora = None
            self.down_loop_lora = None

    def forward(self, x: torch.Tensor, loop_idx: int = 0) -> torch.Tensor:
        gate = self.gate_proj(x)
        if loop_idx > 0 and self.gate_loop_lora is not None:
            gate = gate + self.gate_loop_lora(x, loop_idx)
        up = self.up_proj(x)
        if loop_idx > 0 and self.up_loop_lora is not None:
            up = up + self.up_loop_lora(x, loop_idx)
        mid = F.silu(gate) * up
        out = self.down_proj(mid)
        if loop_idx > 0 and self.down_loop_lora is not None:
            out = out + self.down_loop_lora(mid, loop_idx)
        return out


class Qwen3Attention(nn.Module):
    """Qwen3 GQA with per-head QK-Norm and optional Cross-Loop CSA2 support.

    Important width invariant for Qwen3-0.6B-Base:
      - hidden_size = 1024
      - num_attention_heads * head_dim = 16 * 128 = 2048
      - num_key_value_heads * head_dim = 8 * 128 = 1024
    """

    def __init__(
        self,
        config: Qwen3LoopedCSAEngramConfig,
        layer_idx: int,
        is_core_layer: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_core_layer = is_core_layer

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout

        # Explicit projection dimensions (never infer head_dim from hidden_size // num_heads)
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # CSA2 indexer is only attached to core layers when CSA2 sparse mode is active
        self.csa2_indexer: Optional[CSA2Indexer] = (
            CSA2Indexer(config) if (is_core_layer and config.csa2_mode != "dense") else None
        )

        # Optional Depth-V2 per-loop LoRA (r>=1) on q_proj & o_proj
        rank = int(getattr(config, "loop_lora_rank", 0))
        if is_core_layer and rank > 0 and config.num_loops > 1:
            n_extra = config.num_loops - 1
            alpha = float(getattr(config, "loop_lora_alpha", 32.0))
            self.q_loop_lora: Optional[LoopLoRADelta] = LoopLoRADelta(
                self.hidden_size, self.num_heads * self.head_dim, n_extra, rank, alpha
            )
            self.o_loop_lora: Optional[LoopLoRADelta] = LoopLoRADelta(
                self.num_heads * self.head_dim, self.hidden_size, n_extra, rank, alpha
            )
        else:
            self.q_loop_lora = None
            self.o_loop_lora = None

        # Optional Hybrid CSA2 zero-init residual local-window K/V refresh gate for Loops r>=1
        if is_core_layer and bool(getattr(config, "csa2_refresh_local_kv", False)) and config.num_loops > 1:
            self.local_kv_gate: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(config.num_loops - 1, self.num_heads, 1, 1, dtype=torch.float32)
            )
        else:
            self.local_kv_gate = None

    def _apply_rotary_q_only(
        self,
        q: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        return (q * cos_u) + (rotate_half(q) * sin_u)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        causal_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        loop_idx: int = 0,
        num_loops: int = 1,
        csa2_cache: Optional[CSA2LoopCache] = None,
        indexer_kl_losses: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        hidden_shape = (bsz, seq_len, -1, self.head_dim)
        cos, sin = position_embeddings

        use_csa2 = self.is_core_layer and self.config.csa2_mode in ("sparse", "sparse_fp4")

        # Always compute fresh query from current loop's hidden state (+ optional Loop r>=1 LoRA)
        q_raw = self.q_proj(hidden_states)
        if loop_idx > 0 and self.q_loop_lora is not None:
            q_raw = q_raw + self.q_loop_lora(hidden_states, loop_idx)
        query_states = self.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)

        if not use_csa2:
            # --- Exact dense Qwen3 GQA path (matches HF sdpa_attention_forward) ---
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if indexer_kl_losses is not None and self.is_core_layer and self.csa2_indexer is not None:
                indexer_keys = self.csa2_indexer.compute_indexer_keys(key_states.detach())
                distill_mask = causal_mask if causal_mask is not None else padding_mask
                kl_loss = self.csa2_indexer.compute_distillation_loss(
                    hidden_states=hidden_states.detach(),
                    query_states=query_states,
                    key_states=key_states,
                    indexer_keys=indexer_keys,
                    num_key_value_groups=self.num_key_value_groups,
                    attn_scale=self.scaling,
                    padding_mask=distill_mask,
                    loop_idx=loop_idx,
                )
                indexer_kl_losses.append(kl_loss)

            # Match HF `use_gqa_in_sdpa`: when no explicit attn_mask is passed and head_dim <= 256,
            # pass `enable_gqa=True` directly so PyTorch SDPA selects the exact same backend
            # (Flash/cuDNN in BF16, math in FP32) as Hugging Face `Qwen3Attention`.
            use_native_gqa = (
                _SDPA_SUPPORTS_ENABLE_GQA
                and causal_mask is None
                and self.num_key_value_groups > 1
                and self.head_dim <= 256
            )
            if not use_native_gqa:
                key_states = repeat_kv(key_states, self.num_key_value_groups)
                value_states = repeat_kv(value_states, self.num_key_value_groups)

            is_causal = causal_mask is None and seq_len > 1
            sdpa_kwargs = {"enable_gqa": True} if use_native_gqa else {}
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=causal_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=is_causal,
                scale=self.scaling,
                **sdpa_kwargs,
            )
            attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.num_heads * self.head_dim)
            out = self.o_proj(attn_output)
            if loop_idx > 0 and self.o_loop_lora is not None:
                out = out + self.o_loop_lora(attn_output, loop_idx)
            return out

        # --- Cross-Loop CSA2 path ("sparse" or "sparse_fp4") ---
        assert self.csa2_indexer is not None
        if csa2_cache is None:
            csa2_cache = CSA2LoopCache()

        use_ste_bias = bool(getattr(self.config, "csa2_use_ste_bias", False)) and self.training
        ste_bias: Optional[torch.Tensor] = None
        if loop_idx == 0 or self.layer_idx not in csa2_cache.layers:
            # Loop 0 (Full mode): compute global KV + indexer keys once
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            raw_key_states = key_states

            # Project K_idx from un-quantized keys so indexer remains in BF16/FP32 precision
            if use_ste_bias:
                indexer_keys = self.csa2_indexer.compute_indexer_keys(raw_key_states)
                sparse_keep_mask, ste_bias = self.csa2_indexer.select_sparse_mask_with_ste(
                    hidden_states, indexer_keys, padding_mask=padding_mask, loop_idx=loop_idx
                )
            else:
                # DeepSeek-V3.2 / DSA detached indexer: never backprop SDPA logits through indexer
                with torch.no_grad():
                    indexer_keys = self.csa2_indexer.compute_indexer_keys(raw_key_states.detach())
                    sparse_keep_mask = self.csa2_indexer.select_sparse_mask(
                        hidden_states.detach(), indexer_keys, padding_mask=padding_mask, loop_idx=loop_idx
                    )

            if indexer_kl_losses is not None:
                # Detached auxiliary KL distillation: trains ONLY csa2_indexer without leaking grads to backbone
                idx_k_grad = self.csa2_indexer.compute_indexer_keys(raw_key_states.detach())
                kl_loss = self.csa2_indexer.compute_distillation_loss(
                    hidden_states=hidden_states.detach(),
                    query_states=query_states,
                    key_states=raw_key_states,
                    indexer_keys=idx_k_grad,
                    num_key_value_groups=self.num_key_value_groups,
                    attn_scale=self.scaling,
                    padding_mask=padding_mask,
                    loop_idx=loop_idx,
                )
                indexer_kl_losses.append(kl_loss)

            if self.config.csa2_mode == "sparse_fp4":
                key_states = fp4_e2m1_fake_quant_ste(key_states, group_size=self.config.csa2_fp4_group_size)
                value_states = fp4_e2m1_fake_quant_ste(value_states, group_size=self.config.csa2_fp4_group_size)

            csa2_cache.layers[self.layer_idx] = CSA2LayerCache(
                key_states=key_states,
                value_states=value_states,
                indexer_keys=indexer_keys,
                last_selected_mask=sparse_keep_mask if self.config.csa2_reuse_last_loop else None,
            )
        else:
            # Loops 1..R-1 (Reindex mode, or optional Reuse on final loop): 0 new global KV written
            layer_cache = csa2_cache.layers[self.layer_idx]
            query_states = self._apply_rotary_q_only(query_states, cos, sin)
            key_states = layer_cache.key_states
            value_states = layer_cache.value_states

            reuse_final = (
                self.config.csa2_reuse_last_loop
                and loop_idx == num_loops - 1
                and layer_cache.last_selected_mask is not None
            )
            if reuse_final:
                sparse_keep_mask = layer_cache.last_selected_mask
            else:
                if use_ste_bias:
                    sparse_keep_mask, ste_bias = self.csa2_indexer.select_sparse_mask_with_ste(
                        hidden_states, layer_cache.indexer_keys, padding_mask=padding_mask, loop_idx=loop_idx
                    )
                else:
                    with torch.no_grad():
                        sparse_keep_mask = self.csa2_indexer.select_sparse_mask(
                            hidden_states.detach(), layer_cache.indexer_keys, padding_mask=padding_mask, loop_idx=loop_idx
                        )
                if self.config.csa2_reuse_last_loop:
                    layer_cache.last_selected_mask = sparse_keep_mask

            if indexer_kl_losses is not None:
                idx_k_grad = self.csa2_indexer.compute_indexer_keys(key_states.detach())
                kl_loss = self.csa2_indexer.compute_distillation_loss(
                    hidden_states=hidden_states.detach(),
                    query_states=query_states,
                    key_states=key_states,
                    indexer_keys=idx_k_grad,
                    num_key_value_groups=self.num_key_value_groups,
                    attn_scale=self.scaling,
                    padding_mask=padding_mask,
                    loop_idx=loop_idx,
                )
                indexer_kl_losses.append(kl_loss)

        key_states_rep = repeat_kv(key_states, self.num_key_value_groups)
        value_states_rep = repeat_kv(value_states, self.num_key_value_groups)

        # Guard against all-False rows (e.g., left-padded queries) before SDPA
        all_masked_rows = ~sparse_keep_mask.any(dim=-1, keepdim=True)
        safe_keep_mask = sparse_keep_mask | all_masked_rows

        if ste_bias is not None:
            neg_inf = torch.finfo(query_states.dtype).min
            attn_mask: torch.Tensor = ste_bias.to(dtype=query_states.dtype).masked_fill(~safe_keep_mask, neg_inf)
        else:
            # Pure boolean keep-mask (True = attend, False = mask out); requires_grad=False & 2x smaller than BF16.
            attn_mask = safe_keep_mask

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states_rep,
            value_states_rep,
            attn_mask=attn_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=False,
            scale=self.scaling,
        )

        # Hybrid CSA2 Local-Window Fresh K/V Refresh on Loops r >= 1 (zero-init residual gate -> exact Step-0 parity)
        if loop_idx > 0 and self.local_kv_gate is not None:
            k_loc = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v_loc = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k_loc = self._apply_rotary_q_only(k_loc, cos, sin)
            k_loc_rep = repeat_kv(k_loc, self.num_key_value_groups)
            v_loc_rep = repeat_kv(v_loc, self.num_key_value_groups)

            # Build causal local-window mask [B or 1, 1, L, L] respecting packed 4D/2D masks
            win = max(1, int(self.config.csa2_local_window))
            pos_i = torch.arange(seq_len, device=hidden_states.device)
            rel = pos_i[:, None] - pos_i[None, :]
            loc_mask = (rel >= 0) & (rel < win)  # [L, L]
            loc_mask = loc_mask[None, None, :, :]
            if causal_mask is not None and causal_mask.dim() == 4:
                c_bool = causal_mask if causal_mask.dtype == torch.bool else (causal_mask == 0)
                loc_mask = loc_mask & c_bool
            elif padding_mask is not None and padding_mask.dim() == 2:
                loc_mask = loc_mask & padding_mask.bool()[:, None, None, :]
            loc_all_masked = ~loc_mask.any(dim=-1, keepdim=True)
            loc_mask = loc_mask | loc_all_masked

            loc_out = F.scaled_dot_product_attention(
                query_states,
                k_loc_rep,
                v_loc_rep,
                attn_mask=loc_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=False,
                scale=self.scaling,
            )
            g_idx = min(loop_idx - 1, self.local_kv_gate.shape[0] - 1)
            attn_output = attn_output + self.local_kv_gate[g_idx].to(dtype=attn_output.dtype) * loc_out

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.num_heads * self.head_dim)
        out = self.o_proj(attn_output)
        if loop_idx > 0 and self.o_loop_lora is not None:
            out = out + self.o_loop_lora(attn_output, loop_idx)
        return out


class Qwen3DecoderLayer(nn.Module):
    """Pre-norm Qwen3 Transformer decoder layer with optional Depth-V2 per-loop RMSNorm & residual scaling."""

    def __init__(
        self,
        config: Qwen3LoopedCSAEngramConfig,
        layer_idx: int,
        is_core_layer: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_core_layer = is_core_layer
        self.self_attn = Qwen3Attention(config, layer_idx=layer_idx, is_core_layer=is_core_layer)
        self.mlp = Qwen3MLP(config, is_core_layer=is_core_layer)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if is_core_layer and bool(getattr(config, "loop_conditioned_norms", False)) and config.num_loops > 1:
            n_extra = config.num_loops - 1
            self.extra_input_layernorms: Optional[nn.ModuleList] = nn.ModuleList(
                [Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for _ in range(n_extra)]
            )
            self.extra_post_attention_layernorms: Optional[nn.ModuleList] = nn.ModuleList(
                [Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for _ in range(n_extra)]
            )
            self.loop_res_scale_attn: Optional[nn.Parameter] = nn.Parameter(
                torch.ones(config.num_loops, dtype=torch.float32)
            )
            self.loop_res_scale_mlp: Optional[nn.Parameter] = nn.Parameter(
                torch.ones(config.num_loops, dtype=torch.float32)
            )
        else:
            self.extra_input_layernorms = None
            self.extra_post_attention_layernorms = None
            self.loop_res_scale_attn = None
            self.loop_res_scale_mlp = None

    def get_input_layernorm(self, loop_idx: int) -> Qwen3RMSNorm:
        if loop_idx > 0 and self.extra_input_layernorms is not None:
            idx = min(loop_idx - 1, len(self.extra_input_layernorms) - 1)
            return self.extra_input_layernorms[idx]  # type: ignore[return-value]
        return self.input_layernorm

    def get_post_attention_layernorm(self, loop_idx: int) -> Qwen3RMSNorm:
        if loop_idx > 0 and self.extra_post_attention_layernorms is not None:
            idx = min(loop_idx - 1, len(self.extra_post_attention_layernorms) - 1)
            return self.extra_post_attention_layernorms[idx]  # type: ignore[return-value]
        return self.post_attention_layernorm

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        causal_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        loop_idx: int = 0,
        num_loops: int = 1,
        csa2_cache: Optional[CSA2LoopCache] = None,
        indexer_kl_losses: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.get_input_layernorm(loop_idx)(hidden_states)
        attn_out = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            causal_mask=causal_mask,
            padding_mask=padding_mask,
            loop_idx=loop_idx,
            num_loops=num_loops,
            csa2_cache=csa2_cache,
            indexer_kl_losses=indexer_kl_losses,
        )
        if self.loop_res_scale_attn is not None:
            s_idx = min(loop_idx, self.loop_res_scale_attn.shape[0] - 1)
            attn_out = attn_out * self.loop_res_scale_attn[s_idx].to(dtype=attn_out.dtype)
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.get_post_attention_layernorm(loop_idx)(hidden_states)
        mlp_out = self.mlp(hidden_states, loop_idx=loop_idx)
        if self.loop_res_scale_mlp is not None:
            s_idx = min(loop_idx, self.loop_res_scale_mlp.shape[0] - 1)
            mlp_out = mlp_out * self.loop_res_scale_mlp[s_idx].to(dtype=mlp_out.dtype)
        hidden_states = residual + mlp_out
        return hidden_states
