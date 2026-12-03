"""Cross-Loop CSA2 (Compressed Sparse Attention 2) indexer, cache, and FP4 KV fake-quantization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen3LoopedCSAEngramConfig

if TYPE_CHECKING:
    from .model import Qwen3LoopedCSAEngram


# E2M1 FP4 representable non-negative magnitudes: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
_E2M1_POSITIVE_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_MAX = 6.0
_E4M3_MAX = 448.0
_E4M3_MIN_SUBNORMAL = 2.0 ** -9
_FP4_CONST_CACHE: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_fp4_tables(device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    cached = _FP4_CONST_CACHE.get(key)
    if cached is None:
        cached = (
            torch.tensor(_E2M1_BOUNDARIES, device=device, dtype=dtype),
            torch.tensor(_E2M1_POSITIVE_LEVELS, device=device, dtype=dtype),
        )
        _FP4_CONST_CACHE[key] = cached
    return cached


def fp4_e2m1_fake_quant_ste(x: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """Blockwise FP4 (E2M1) fake quantization with per-group E4M3 scale and STE.

    Quantizes along the last dimension (head_dim) in groups of `group_size` (default 16).
    Used for Stage 3 global KV cache quantization-aware training on Hopper H200.
    """
    orig_dtype = x.dtype
    orig_shape = x.shape
    if orig_shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {orig_shape[-1]} must be divisible by group_size {group_size}.")

    x_fp32 = x.contiguous().float().reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    amax = x_fp32.abs().amax(dim=-1, keepdim=True)
    zero_block = amax == 0

    # Compute block scale clamped to E4M3 positive representable dynamic range (including subnormals).
    scale = (amax / _E2M1_MAX).clamp(min=_E4M3_MIN_SUBNORMAL, max=_E4M3_MAX)
    scale = torch.where(zero_block, torch.ones_like(scale), scale)
    if hasattr(torch, "float8_e4m3fn"):
        # Snap scale to actual FP8 E4M3 values when supported by PyTorch.
        scale = scale.to(torch.float8_e4m3fn).float()
        scale = torch.where(zero_block, torch.ones_like(scale), scale.clamp(min=_E4M3_MIN_SUBNORMAL))

    scaled = x_fp32 / scale
    sign = torch.where(scaled < 0, -torch.ones_like(scaled), torch.ones_like(scaled))
    mag = scaled.abs().clamp(max=_E2M1_MAX)

    boundaries, levels = _get_fp4_tables(x_fp32.device, x_fp32.dtype)
    nearest_idx = torch.bucketize(mag, boundaries)
    q_mag = levels[nearest_idx]
    dequant = sign * q_mag * scale
    dequant = torch.where(zero_block, torch.zeros_like(dequant), dequant)
    dequant = dequant.reshape(orig_shape).to(orig_dtype)

    if not x.requires_grad or not torch.is_grad_enabled():
        return dequant
    # Straight-Through Estimator (`x - x.detach()` is exact 0.0 so BF16 rounding never perturbs `dequant`)
    return dequant.detach() + (x - x.detach())


@dataclass
class CSA2LayerCache:
    """Global KV cache + indexer keys written once on Loop 0 (Full mode) and reused on Loops 1..R-1."""

    key_states: torch.Tensor       # [B, H_kv, L, D]
    value_states: torch.Tensor     # [B, H_kv, L, D]
    indexer_keys: torch.Tensor     # [B, L, d_idx]
    last_selected_mask: Optional[torch.Tensor] = None  # [B, 1, L, L] bool (True = keep)


@dataclass
class CSA2LoopCache:
    """Container holding per-core-layer global KV caches across recurrent loop iterations."""

    layers: Dict[int, CSA2LayerCache] = field(default_factory=dict)

    def clear(self) -> None:
        self.layers.clear()


class CSA2Indexer(nn.Module):
    """Lightweight Top-K token indexer for Cross-Loop CSA2.

    Projects Loop 0 global keys directly to lightweight `K_idx` (kept in BF16/FP32)
    and projects each loop's hidden state to fresh `Q_idx^(r)` to rescore global tokens.
    """

    def __init__(self, config: Qwen3LoopedCSAEngramConfig) -> None:
        super().__init__()
        self.indexer_dim = config.csa2_indexer_dim
        self.top_k = config.csa2_top_k
        self.local_window = config.csa2_local_window
        self.kv_flat_dim = config.num_key_value_heads * config.head_dim

        self.q_idx_proj = nn.Linear(config.hidden_size, self.indexer_dim, bias=False)
        self.k_idx_proj = nn.Linear(self.kv_flat_dim, self.indexer_dim, bias=False)
        if bool(getattr(config, "csa2_per_loop_q_idx", False)) and config.num_loops > 1:
            self.extra_q_idx_projs: Optional[nn.ModuleList] = nn.ModuleList(
                [nn.Linear(config.hidden_size, self.indexer_dim, bias=False) for _ in range(config.num_loops - 1)]
            )
        else:
            self.extra_q_idx_projs = None
        self.scale = self.indexer_dim ** -0.5

    def get_q_idx_proj(self, loop_idx: int = 0) -> nn.Linear:
        if loop_idx > 0 and self.extra_q_idx_projs is not None:
            idx = min(int(loop_idx) - 1, len(self.extra_q_idx_projs) - 1)
            return self.extra_q_idx_projs[idx]  # type: ignore[return-value]
        return self.q_idx_proj

    @torch.no_grad()
    def init_extra_q_idx_from_loop0(self) -> int:
        if self.extra_q_idx_projs is None:
            return 0
        for mod in self.extra_q_idx_projs:
            mod.weight.data.copy_(self.q_idx_proj.weight.data)
        return len(self.extra_q_idx_projs)

    def compute_indexer_keys(self, key_states: torch.Tensor) -> torch.Tensor:
        """Project global K `[B, H_kv, L, D]` -> `K_idx [B, L, d_idx]`."""
        bsz, num_kv_heads, seq_len, head_dim = key_states.shape
        k_flat = key_states.transpose(1, 2).contiguous().reshape(bsz, seq_len, num_kv_heads * head_dim)
        return self.k_idx_proj(k_flat.to(dtype=self.k_idx_proj.weight.dtype))

    @staticmethod
    def _apply_padding_mask_to_keys(
        valid_keys: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        q_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Intersect causal key allow-mask `[B, Q, L]` with 2D or 4D `padding_mask`."""
        if padding_mask is None:
            return valid_keys
        if padding_mask.dim() == 4:
            allowed_4d = (
                padding_mask
                if padding_mask.dtype == torch.bool
                else (padding_mask > (torch.finfo(padding_mask.dtype).min / 2))
            )
            allowed_2d = allowed_4d[:, 0, :, :] if allowed_4d.shape[1] == 1 else allowed_4d.any(dim=1)
            if q_positions is not None:
                allowed_2d = allowed_2d[:, q_positions, :]
            return valid_keys & allowed_2d.to(device=valid_keys.device)
        return valid_keys & padding_mask.to(device=valid_keys.device, dtype=torch.bool)[:, None, :]

    def _compute_sparse_scores_and_mask(
        self,
        hidden_states: torch.Tensor,
        indexer_keys: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        return_ste_bias: bool = False,
        loop_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute Top-K + local window keep-mask `[B, 1, L, L]` and optional zero-valued STE bias."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        q_proj = self.get_q_idx_proj(loop_idx)

        positions = torch.arange(seq_len, device=device)
        rel_dist = positions[:, None] - positions[None, :]  # [L, L]; >= 0 means causal
        causal_allowed = rel_dist >= 0
        local_allowed = causal_allowed & (rel_dist < self.local_window)

        effective_k = min(self.top_k, seq_len)
        if seq_len <= self.local_window or effective_k >= seq_len or effective_k <= 0:
            base_allowed = local_allowed if effective_k <= 0 else causal_allowed
            valid_keys = self._apply_padding_mask_to_keys(
                base_allowed.unsqueeze(0).expand(bsz, seq_len, seq_len), padding_mask
            )
            keep_mask = valid_keys.unsqueeze(1)
            if return_ste_bias and self.training:
                q_dummy = q_proj(hidden_states[:, :1, :].to(dtype=q_proj.weight.dtype))
                k_dummy = indexer_keys[:, :1, :]
                dummy_zero = 0.0 * (q_dummy.sum() + k_dummy.sum())
                ste_bias = dummy_zero.to(dtype=hidden_states.dtype).view(1, 1, 1, 1).expand(bsz, 1, seq_len, seq_len)
                return keep_mask, ste_bias
            return keep_mask, None

        # Compute indexer logits in FP32 for numerical stability
        q_idx = q_proj(hidden_states.to(dtype=q_proj.weight.dtype)).float()
        k_idx = indexer_keys.float()
        scores = torch.matmul(q_idx, k_idx.transpose(-1, -2)) * self.scale  # [B, L, L]

        neg_inf = torch.finfo(scores.dtype).min
        valid_keys = self._apply_padding_mask_to_keys(
            causal_allowed.unsqueeze(0).expand(bsz, seq_len, seq_len), padding_mask
        )
        scores = scores.masked_fill(~valid_keys, neg_inf)

        topk_vals, topk_indices = torch.topk(scores, k=effective_k, dim=-1)
        topk_mask = torch.zeros((bsz, seq_len, seq_len), dtype=torch.bool, device=device)
        topk_mask.scatter_(-1, topk_indices, True)

        keep_mask = ((topk_mask | local_allowed.unsqueeze(0)) & valid_keys).unsqueeze(1)
        if not (return_ste_bias and self.training):
            return keep_mask, None

        valid_topk = torch.gather(valid_keys, -1, topk_indices)
        ste_vals = torch.where(valid_topk, topk_vals - topk_vals.detach(), torch.zeros_like(topk_vals))
        ste_vals = ste_vals.to(dtype=hidden_states.dtype)
        ste_bias = torch.zeros((bsz, seq_len, seq_len), dtype=hidden_states.dtype, device=device)
        ste_bias = ste_bias.scatter(-1, topk_indices, ste_vals).unsqueeze(1)
        return keep_mask, ste_bias

    def select_sparse_mask(
        self,
        hidden_states: torch.Tensor,
        indexer_keys: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        """Return boolean attention allow-mask `[B, 1, L, L]` combining local window + Top-K global keys."""
        keep_mask, _ = self._compute_sparse_scores_and_mask(
            hidden_states, indexer_keys, padding_mask=padding_mask, return_ste_bias=False, loop_idx=loop_idx
        )
        return keep_mask

    def select_sparse_mask_with_ste(
        self,
        hidden_states: torch.Tensor,
        indexer_keys: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        loop_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return `(keep_mask, ste_bias)` where `ste_bias` carries zero-valued STE logits during training."""
        return self._compute_sparse_scores_and_mask(
            hidden_states, indexer_keys, padding_mask=padding_mask, return_ste_bias=True, loop_idx=loop_idx
        )

    def compute_distillation_loss(
        self,
        hidden_states: torch.Tensor,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        indexer_keys: torch.Tensor,
        num_key_value_groups: int,
        attn_scale: float,
        padding_mask: Optional[torch.Tensor] = None,
        max_query_samples: int = 256,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        """KL distillation loss aligning `CSA2Indexer` logits with detached GQA-averaged dense attention logits."""
        if max_query_samples <= 0:
            raise ValueError(f"max_query_samples must be >= 1, got {max_query_samples}.")

        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        q_proj = self.get_q_idx_proj(loop_idx)

        if seq_len <= max_query_samples:
            q_pos = torch.arange(seq_len, device=device, dtype=torch.long)
        elif max_query_samples == 1:
            q_pos = torch.tensor([seq_len - 1], device=device, dtype=torch.long)
        else:
            q_pos = (torch.arange(max_query_samples, device=device, dtype=torch.long) * (seq_len - 1)) // (
                max_query_samples - 1
            )
        q_sub_len = int(q_pos.shape[0])

        # Detach backbone activations so warmup trains ONLY CSA2Indexer weights
        hidden_sub = hidden_states.detach()[:, q_pos, :].to(dtype=q_proj.weight.dtype)
        q_idx = q_proj(hidden_sub).float()  # [B, Q_sub, d_idx]
        s_student = torch.matmul(q_idx, indexer_keys.float().transpose(-1, -2)) * self.scale  # [B, Q_sub, L]

        q_sub = query_states[:, :, q_pos, :].detach().float()  # [B, H_q, Q_sub, D]
        k_t = key_states.detach().float()  # [B, H_kv, L, D] or [B, H_q, L, D]
        num_q_heads = q_sub.shape[1]
        num_kv_heads = k_t.shape[1]
        head_dim = q_sub.shape[-1]

        if num_kv_heads == num_q_heads:
            head_logits = torch.matmul(q_sub, k_t.transpose(-1, -2)) * float(attn_scale)
            s_teacher = head_logits.mean(dim=1)
        else:
            if num_kv_heads * num_key_value_groups != num_q_heads:
                raise ValueError(
                    f"GQA mismatch: num_kv_heads ({num_kv_heads}) * num_key_value_groups ({num_key_value_groups}) "
                    f"!= num_q_heads ({num_q_heads})."
                )
            q_sub_grouped = q_sub.reshape(bsz, num_kv_heads, num_key_value_groups * q_sub_len, head_dim)
            head_logits = torch.matmul(q_sub_grouped, k_t.transpose(-1, -2)) * float(attn_scale)
            s_teacher = head_logits.reshape(
                bsz, num_kv_heads, num_key_value_groups, q_sub_len, seq_len
            ).mean(dim=(1, 2))

        key_pos = torch.arange(seq_len, device=device, dtype=torch.long)
        valid_mask = (key_pos[None, :] <= q_pos[:, None]).unsqueeze(0).expand(bsz, q_sub_len, seq_len)
        valid_mask = self._apply_padding_mask_to_keys(valid_mask, padding_mask, q_positions=q_pos)
        safe_valid_mask = valid_mask | (~valid_mask.any(dim=-1, keepdim=True))

        s_teacher = s_teacher.masked_fill(~safe_valid_mask, -1e9)
        s_student = s_student.masked_fill(~safe_valid_mask, -1e9)

        log_p_student = F.log_softmax(s_student.reshape(-1, seq_len), dim=-1)
        p_teacher = F.softmax(s_teacher.reshape(-1, seq_len), dim=-1)
        return F.kl_div(log_p_student, p_teacher, reduction="batchmean")


def enable_csa2_indexers(model: "Qwen3LoopedCSAEngram") -> int:
    """Attach BF16/FP32 `CSA2Indexer` modules to any `model.core` layer lacking one."""
    enabled_count = 0
    for layer in model.core:
        if layer.self_attn.csa2_indexer is None:
            ref_weight = getattr(layer.self_attn.q_proj, "weight", None)
            if ref_weight is None:
                ref_weight = next(layer.self_attn.parameters())
            target_dtype = (
                ref_weight.dtype
                if ref_weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
                else torch.bfloat16
            )
            layer.self_attn.csa2_indexer = CSA2Indexer(model.config).to(
                device=ref_weight.device, dtype=target_dtype
            )
            enabled_count += 1
    return enabled_count


def measure_csa2_kv_bytes(
    model: "Qwen3LoopedCSAEngram",
    csa2_cache: CSA2LoopCache,
    num_loops: int,
) -> Dict[str, Any]:
    """Measure global KV cache bytes stored in `csa2_cache` vs naive `R * 2 * K * V` BF16 bytes."""
    csa2_kv_bytes = 0
    indexer_bytes = 0
    naive_bytes = 0
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.head_dim

    for entry in csa2_cache.layers.values():
        csa2_kv_bytes += entry.key_states.numel() * entry.key_states.element_size()
        csa2_kv_bytes += entry.value_states.numel() * entry.value_states.element_size()
        indexer_bytes += entry.indexer_keys.numel() * entry.indexer_keys.element_size()

        bsz, seq_len, _ = entry.indexer_keys.shape
        # Naive looped BF16 cache stores K and V (2 tensors) per layer for each of `num_loops` passes
        naive_bytes += int(num_loops) * 2 * bsz * num_kv_heads * seq_len * head_dim * 2

    total_csa2_bytes = csa2_kv_bytes + indexer_bytes
    return {
        "csa2_bytes": csa2_kv_bytes,
        "naive_bytes": naive_bytes,
        "compression_ratio": (naive_bytes / csa2_kv_bytes) if csa2_kv_bytes > 0 else 0.0,
        "indexer_bytes": indexer_bytes,
        "total_csa2_bytes": total_csa2_bytes,
        "total_compression_ratio": (naive_bytes / total_csa2_bytes) if total_csa2_bytes > 0 else 0.0,
        "num_cached_layers": len(csa2_cache.layers),
        "num_loops": int(num_loops),
    }
