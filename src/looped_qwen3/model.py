"""Qwen3LoopedCSAEngram: Looped + Cross-Loop CSA2 + Engram upcycled Qwen3-0.6B-Base."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint

from .config import Qwen3LoopedCSAEngramConfig
from .csa2 import CSA2LoopCache
from .engram import (
    EngramMemoryTable,
    EngramReGate,
    build_canonical_vocab_table,
    compute_doc_ids_from_position_ids,
)
from .fused_ce import fused_linear_cross_entropy
from .fp8 import (
    build_fp8_block_scaling_recipe,
    configure_hopper_fp8_env,
    fp8_autocast_disabled,
    fp8_core_autocast,
    replace_core_linears_with_te,
)
from .layers import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding


@dataclass
class LoopedCausalLMOutput:
    """Structured forward output for Qwen3LoopedCSAEngram."""

    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    lm_loss: Optional[torch.Tensor] = None
    kl_loss: Optional[torch.Tensor] = None
    per_loop_losses: Optional[Tuple[torch.Tensor, ...]] = None
    exit_probs: Optional[torch.Tensor] = None          # [B, L, R_exec]
    engram_gate_mean: Optional[torch.Tensor] = None
    num_loops_executed: int = 1
    indexer_kl_loss: Optional[torch.Tensor] = None


class ExitGate(nn.Module):
    """Lightweight learned early-exit gate (Linear[hidden_size -> 1] -> sigmoid)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Compute exit probability in FP32 for numerical stability across loops
        logits = self.proj(hidden_states).squeeze(-1).float()
        return torch.sigmoid(logits)  # [B, L]


def _call_core_layer(layer: nn.Module, kwargs: Dict[str, Any]) -> torch.Tensor:
    return layer(**kwargs)


def _call_coda_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    causal_mask: Optional[torch.Tensor],
    padding_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    return layer(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        causal_mask=causal_mask,
        padding_mask=padding_mask,
    )


def _is_compiling() -> bool:
    compiler_mod = getattr(torch, "compiler", None)
    is_comp = getattr(compiler_mod, "is_compiling", None)
    return bool(is_comp()) if callable(is_comp) else False


def _build_4d_causal_attention_mask(
    attention_mask: Optional[torch.Tensor],
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build 4D causal + padding mask `[B, 1, L, L]` matching HF SDPA semantics.

    Returns `None` when `attention_mask is None` or when a 2D padding mask has no masked-out
    tokens (matching HF `masking_utils._ignore_causal_mask_sdpa`), enabling Flash/cuDNN SDPA
    `is_causal=True` + `enable_gqa=True`. Pre-built 4D masks (e.g., packed document-boundary masks)
    are passed through directly.
    """
    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        if attention_mask.dtype == torch.bool:
            return attention_mask.to(device=device)
        return attention_mask.to(dtype=dtype, device=device)
    if attention_mask.dim() != 2:
        raise ValueError(
            f"Expected 2D [B, L] or 4D [B, 1/H, L, L] attention_mask, got shape {tuple(attention_mask.shape)}"
        )

    if not _is_compiling():
        valid_2d = attention_mask.bool()
        if bool((valid_2d.sum() == valid_2d.numel()).item()):
            return None

    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    # key_valid: [B, 1, 1, L]
    key_valid = attention_mask.to(device=device, dtype=torch.bool)[:, None, None, :]
    allowed = causal[None, None, :, :] & key_valid  # [B, 1, L, L]

    # Guard against rows where all keys are masked (e.g., left-padded prefix positions) so SDPA avoids NaNs,
    # matching Hugging Face `AttentionMaskConverter._unmask_unattended`.
    all_masked_rows = ~allowed.any(dim=-1, keepdim=True)
    allowed = allowed | all_masked_rows
    return allowed


class Qwen3LoopedCSAEngram(nn.Module):
    """Upcycled Qwen3-0.6B-Base with Recurrent Looping, Engram Conditional Memory, and CSA2.

    Layer partitioning (28 pretrained layers, zero weights discarded):
      - Prelude: layers `0..3` (4 layers, run once)
      - Shared Looped Core: layers `4..23` (20 layers, iterated `r = 0 .. R-1`)
      - Coda: layers `24..27` (4 layers, run after exit or per loop during training)

    Parity invariant:
      With `num_loops=1`, `engram_zero_init=True` (or `engram_enabled=False`), and `csa2_mode="dense"`,
      the forward pass is numerically identical to vanilla `Qwen/Qwen3-0.6B-Base`.
    """

    def __init__(
        self,
        config: Qwen3LoopedCSAEngramConfig,
        canonical_vocab_table: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.config = config

        # Token embeddings & RoPE
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

        # Partitioned 28-layer Qwen3 backbone
        p_end = config.num_prelude_layers
        c_end = p_end + config.num_core_layers
        self.prelude = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx=i, is_core_layer=False) for i in range(0, p_end)]
        )
        self.core = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx=i, is_core_layer=True) for i in range(p_end, c_end)]
        )
        self.coda = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx=i, is_core_layer=False) for i in range(c_end, config.num_hidden_layers)]
        )

        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.tie_weights()

        # Qwen3 Looping Stabilization:
        # 1) Input-preserving learned scalar mixing: h_in^(r) = (1 - sig(a)) * h_out^(r-1) + sig(a) * h_anchor
        if config.alpha_mix_init == 0.0:
            init_logit = -20.0
        else:
            p = min(max(config.alpha_mix_init, 1e-6), 1.0 - 1e-6)
            init_logit = math.log(p / (1.0 - p))
        self.alpha_mix = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))

        # 2) Learned Early-Exit Gate
        self.exit_gate = ExitGate(config.hidden_size)

        # Engram Conditional Memory (Fetch once before Loop 0, re-gate inside each loop)
        if config.engram_enabled:
            self.engram_table: Optional[EngramMemoryTable] = EngramMemoryTable(
                config, canonical_table=canonical_vocab_table
            )
            self.engram_gates: Optional[nn.ModuleDict] = nn.ModuleDict(
                {str(idx): EngramReGate(config) for idx in config.engram_inject_core_indices}
            )
        else:
            self.engram_table = None
            self.engram_gates = None

        # Hopper FP8 scaling state (disabled by default for Milestone 0/1 parity)
        self.fp8_enabled: bool = False
        self.fp8_recipe: Any = None
        self.fp8_scaling_mode: str = "none"

        # Optional activation checkpointing. Off by default: it is a pure memory/time
        # trade (exact recompute, no RNG dependence since attention_dropout == 0).
        self.gradient_checkpointing: bool = False
        # Deterministic counter for unbiased auxiliary loop selection (`coda_loss_mode="final_plus_random"`).
        self._aux_loop_step: int = 0

    def gradient_checkpointing_enable(self, enabled: bool = True) -> None:
        """Recompute decoder-layer activations in backward to trade ~30% step time for memory."""
        self.gradient_checkpointing = bool(enabled)

    def compile_core(
        self,
        n_layers: Optional[int] = None,
        backend: str = "inductor",
        include_prelude_coda: bool = True,
        include_norm_and_gates: bool = True,
    ) -> None:
        """`torch.compile` the shared core layers and optionally prelude/coda/norm/exit_gate.

        Applied per layer because `nn.ModuleList` has no forward of its own. Layer weights are
        distinct module parameters, so Dynamo specializes one graph per layer; with a persistent
        `TORCHINDUCTOR_CACHE_DIR` that cost is paid once per cluster job, not per chunk.
        """
        limit = len(self.core) if n_layers is None else int(n_layers)
        for idx in range(limit):
            self.core[idx] = torch.compile(self.core[idx], backend=backend, dynamic=False)
        if include_prelude_coda and (n_layers is None or limit >= len(self.core)):
            for idx in range(len(self.prelude)):
                self.prelude[idx] = torch.compile(self.prelude[idx], backend=backend, dynamic=False)
            for idx in range(len(self.coda)):
                self.coda[idx] = torch.compile(self.coda[idx], backend=backend, dynamic=False)
            if include_norm_and_gates:
                self.norm = torch.compile(self.norm, backend=backend, dynamic=False)
                self.exit_gate = torch.compile(self.exit_gate, backend=backend, dynamic=False)

    def enable_fp8_core(self, fp8_format: str = "HYBRID", scaling_mode: str = "block") -> int:
        """Enable Hopper FP8 scaling (`block` or `current`) on `self.core` linears."""
        configure_hopper_fp8_env()
        self.fp8_recipe = build_fp8_block_scaling_recipe(fp8_format=fp8_format, scaling_mode=scaling_mode)
        self.fp8_scaling_mode = scaling_mode
        replaced = replace_core_linears_with_te(self)
        self.fp8_enabled = True
        return replaced

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @torch.no_grad()
    def init_depth_v2_from_loop0(self) -> int:
        """Initialize Depth-V2 unshared per-loop RMSNorms from Loop-0 weights (exact Step-0 parity)."""
        copied = 0
        for layer in self.core:
            if getattr(layer, "extra_input_layernorms", None) is not None:
                for extra_norm in layer.extra_input_layernorms:  # type: ignore[union-attr]
                    extra_norm.weight.data.copy_(layer.input_layernorm.weight.data)
                    copied += 1
            if getattr(layer, "extra_post_attention_layernorms", None) is not None:
                for extra_norm in layer.extra_post_attention_layernorms:  # type: ignore[union-attr]
                    extra_norm.weight.data.copy_(layer.post_attention_layernorm.weight.data)
                    copied += 1
        return copied

    def _run_core_pass(
        self,
        hidden_states: torch.Tensor,
        engram_vec: Optional[torch.Tensor],
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        causal_mask: Optional[torch.Tensor],
        padding_mask: Optional[torch.Tensor],
        loop_idx: int,
        num_loops: int,
        csa2_cache: Optional[CSA2LoopCache],
        engram_alphas: List[torch.Tensor],
        indexer_kl_losses: Optional[List[torch.Tensor]],
        engram_doc_ids: Optional[torch.Tensor] = None,
        engram_precomputed_kv: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        h = hidden_states
        fp8_active_for_pass = self.fp8_enabled and ((h.shape[0] * h.shape[1]) % 8 == 0)
        if not self.fp8_enabled:
            ctx = contextlib.nullcontext()
        elif fp8_active_for_pass:
            ctx = fp8_core_autocast(True, self.fp8_recipe)
        else:
            ctx = fp8_autocast_disabled(True)

        with ctx:
            for core_idx, layer in enumerate(self.core):
                gate_key = str(core_idx)
                if self.engram_gates is not None and engram_vec is not None and gate_key in self.engram_gates:
                    pre_kv = engram_precomputed_kv.get(gate_key) if engram_precomputed_kv is not None else None
                    # Keep Engram context-aware gate strictly in BF16/FP32 outside FP8 autocast
                    gate_ctx = fp8_autocast_disabled(True) if fp8_active_for_pass else contextlib.nullcontext()
                    with gate_ctx:
                        h, alpha = self.engram_gates[gate_key](
                            h,
                            engram_vec,
                            doc_ids=engram_doc_ids,
                            precomputed_kv=pre_kv,
                        )
                        engram_alphas.append(alpha.detach().float().mean())
                layer_kwargs: Dict[str, Any] = {
                    "hidden_states": h,
                    "position_embeddings": position_embeddings,
                    "causal_mask": causal_mask,
                    "padding_mask": padding_mask,
                    "loop_idx": loop_idx,
                    "num_loops": num_loops,
                    "csa2_cache": csa2_cache,
                }
                if indexer_kl_losses is not None:
                    layer_kwargs["indexer_kl_losses"] = indexer_kl_losses
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    h = torch_checkpoint.checkpoint(
                        _call_core_layer, layer, layer_kwargs, use_reentrant=False
                    )
                else:
                    h = layer(**layer_kwargs)
        return h

    def _run_coda(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        causal_mask: Optional[torch.Tensor],
        padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h = hidden_states
        for layer in self.coda:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                h = torch_checkpoint.checkpoint(
                    _call_coda_layer,
                    layer,
                    h,
                    position_embeddings,
                    causal_mask,
                    padding_mask,
                    use_reentrant=False,
                )
            else:
                h = layer(
                    hidden_states=h,
                    position_embeddings=position_embeddings,
                    causal_mask=causal_mask,
                    padding_mask=padding_mask,
                )
        return self.norm(h)

    def _run_coda_and_head(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        causal_mask: Optional[torch.Tensor],
        padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return self.lm_head(
            self._run_coda(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                causal_mask=causal_mask,
                padding_mask=padding_mask,
            )
        )

    def _compute_shifted_token_ce_from_hidden(
        self,
        coda_hidden: torch.Tensor,
        labels: torch.Tensor,
        chunk_tokens: int = 4096,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute shifted per-token CE `[B, L-1]` directly from post-norm Coda hidden states.

        Uses the configured fused linear-CE backend (`ce_backend`: `auto` | `liger` | `cut_ce` |
        `compiled_chunk` | `tiled_python`) so `[B, L, vocab_size]` logits are never materialized.
        Falls back to the checkpointed chunked path when `config.fused_linear_ce=False`.
        """
        bsz, seq_len, _ = coda_hidden.shape
        shift_h = coda_hidden[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        target_seq_len = seq_len - 1
        if target_seq_len <= 0:
            return coda_hidden.new_zeros((bsz, 0), dtype=torch.float32), valid_mask

        if chunk_tokens <= 0:
            raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")

        if self.config.fused_linear_ce:
            assert self.lm_head.bias is None, (
                "fused_linear_ce=True requires lm_head.bias is None; set fused_linear_ce=False."
            )
            n_tokens = bsz * target_seq_len
            token_loss = fused_linear_cross_entropy(
                shift_h.reshape(n_tokens, -1),
                self.lm_head.weight,
                shift_labels.reshape(n_tokens),
                ignore_index=-100,
                chunk_tokens=chunk_tokens,
                vocab_tile=8192,
                backend=self.config.ce_backend,
            )
            return token_loss.view(bsz, target_seq_len), valid_mask

        lm_weight = self.lm_head.weight
        lm_bias = self.lm_head.bias
        use_ckpt = torch.is_grad_enabled() and (
            coda_hidden.requires_grad
            or lm_weight.requires_grad
            or (lm_bias is not None and lm_bias.requires_grad)
        )

        def _chunk_linear_ce(
            h_chunk: torch.Tensor,
            labels_chunk: torch.Tensor,
            weight: torch.Tensor,
            bias: Optional[torch.Tensor],
        ) -> torch.Tensor:
            logits_chunk = F.linear(h_chunk, weight, bias)
            return F.cross_entropy(
                logits_chunk.reshape(-1, logits_chunk.shape[-1]).float(),
                labels_chunk.reshape(-1),
                ignore_index=-100,
                reduction="none",
            )

        def _eval_chunk(h_chunk: torch.Tensor, labels_chunk: torch.Tensor) -> torch.Tensor:
            if use_ckpt:
                return torch_checkpoint.checkpoint(
                    _chunk_linear_ce,
                    h_chunk,
                    labels_chunk,
                    lm_weight,
                    lm_bias,
                    use_reentrant=False,
                )
            return _chunk_linear_ce(h_chunk, labels_chunk, lm_weight, lm_bias)

        if bsz <= chunk_tokens:
            seq_chunk = max(1, chunk_tokens // bsz)
            loss_chunks: List[torch.Tensor] = []
            for t_start in range(0, target_seq_len, seq_chunk):
                t_end = min(target_seq_len, t_start + seq_chunk)
                chunk_loss = _eval_chunk(shift_h[:, t_start:t_end, :], shift_labels[:, t_start:t_end])
                loss_chunks.append(chunk_loss.view(bsz, t_end - t_start))
            token_loss = loss_chunks[0] if len(loss_chunks) == 1 else torch.cat(loss_chunks, dim=1)
            return token_loss, valid_mask

        row_chunks: List[torch.Tensor] = []
        for t_idx in range(target_seq_len):
            b_chunks: List[torch.Tensor] = []
            for b_start in range(0, bsz, chunk_tokens):
                b_end = min(bsz, b_start + chunk_tokens)
                b_chunks.append(
                    _eval_chunk(
                        shift_h[b_start:b_end, t_idx : t_idx + 1, :],
                        shift_labels[b_start:b_end, t_idx : t_idx + 1],
                    )
                )
            row_chunks.append(b_chunks[0] if len(b_chunks) == 1 else torch.cat(b_chunks, dim=0))
        token_loss = torch.stack(row_chunks, dim=1)
        return token_loss, valid_mask

    def _compute_shifted_token_ce(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        chunk_tokens: int = 1024,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-token cross-entropy `[B, L-1]` and boolean valid mask `[B, L-1]`.

        Chunks across flattened valid positions (`chunk_tokens=1024`) so only small `[chunk, V]`
        slices are cast to FP32 inside checkpointed `F.cross_entropy`, keeping peak FP32 CE
        memory < 1 GB across `R=3` loops at `B*L=16384`.
        """
        bsz, seq_len, vocab_size = logits.shape
        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        target_seq_len = seq_len - 1
        if target_seq_len <= 0:
            return logits.new_zeros((bsz, 0), dtype=torch.float32), valid_mask

        if chunk_tokens <= 0:
            raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")

        use_ckpt = torch.is_grad_enabled() and logits.requires_grad

        def _chunk_ce(logits_chunk: torch.Tensor, labels_chunk: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(
                logits_chunk.reshape(-1, vocab_size).float(),
                labels_chunk.reshape(-1),
                ignore_index=-100,
                reduction="none",
            )

        def _eval_chunk(logits_chunk: torch.Tensor, labels_chunk: torch.Tensor) -> torch.Tensor:
            if use_ckpt:
                return torch_checkpoint.checkpoint(_chunk_ce, logits_chunk, labels_chunk, use_reentrant=False)
            return _chunk_ce(logits_chunk, labels_chunk)

        if bsz <= chunk_tokens:
            seq_chunk = max(1, chunk_tokens // bsz)
            loss_chunks: List[torch.Tensor] = []
            for t_start in range(0, target_seq_len, seq_chunk):
                t_end = min(target_seq_len, t_start + seq_chunk)
                chunk_loss = _eval_chunk(logits[:, t_start:t_end, :], shift_labels[:, t_start:t_end])
                loss_chunks.append(chunk_loss.view(bsz, t_end - t_start))
            token_loss = loss_chunks[0] if len(loss_chunks) == 1 else torch.cat(loss_chunks, dim=1)
            return token_loss, valid_mask

        row_chunks: List[torch.Tensor] = []
        for t_idx in range(target_seq_len):
            b_chunks: List[torch.Tensor] = []
            for b_start in range(0, bsz, chunk_tokens):
                b_end = min(bsz, b_start + chunk_tokens)
                b_chunks.append(
                    _eval_chunk(
                        logits[b_start:b_end, t_idx : t_idx + 1, :],
                        shift_labels[b_start:b_end, t_idx : t_idx + 1],
                    )
                )
            row_chunks.append(b_chunks[0] if len(b_chunks) == 1 else torch.cat(b_chunks, dim=0))
        token_loss = torch.stack(row_chunks, dim=1)
        return token_loss, valid_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        q_threshold: Optional[float] = None,
        compute_indexer_warmup_loss: bool = False,
        return_logits: Optional[bool] = None,
        force_uniform_exit: bool = False,
        uniform_exit_weight: float = 0.0,
    ) -> LoopedCausalLMOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        R = int(self.config.num_loops if num_loops is None else num_loops)
        if R < 1:
            raise ValueError(f"num_loops must be >= 1, got {R}")
        q_thresh = float(self.config.exit_q_threshold if q_threshold is None else q_threshold)
        should_return_logits = (labels is None) if return_logits is None else bool(return_logits)

        # Match HF Qwen3Model.forward: default position_ids are sequential [0..seq_len-1]
        if position_ids is None:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)

        hidden_states = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        causal_mask = _build_4d_causal_attention_mask(
            attention_mask=attention_mask,
            seq_len=seq_len,
            dtype=hidden_states.dtype,
            device=device,
        )

        # Fetch static Engram lookup vector ONCE before Loop 0 (with packed doc-boundary isolation if resets exist)
        engram_doc_ids: Optional[torch.Tensor] = (
            compute_doc_ids_from_position_ids(position_ids)
            if (self.engram_table is not None or self.engram_gates is not None)
            else None
        )
        engram_vec: Optional[torch.Tensor] = None
        if self.engram_table is not None:
            engram_vec = self.engram_table.fetch(input_ids, position_ids=position_ids)
        engram_precomputed_kv: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None
        if self.engram_gates is not None and engram_vec is not None:
            engram_precomputed_kv = {
                gate_key: gate.precompute_kv(engram_vec)
                for gate_key, gate in self.engram_gates.items()
            }

        # 1. Prelude (layers 0..3, run once)
        for layer in self.prelude:
            hidden_states = layer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                causal_mask=causal_mask,
                padding_mask=attention_mask,
            )

        # Cache pre-loop anchor for input-preserving scalar mixing
        h_anchor = hidden_states
        csa2_cache: Optional[CSA2LoopCache] = CSA2LoopCache() if self.config.csa2_mode != "dense" else None
        indexer_kl_losses: Optional[List[torch.Tensor]] = [] if compute_indexer_warmup_loss else None

        # Fast-path / exact parity path when R == 1
        engram_alphas: List[torch.Tensor] = []
        if R == 1:
            h = self._run_core_pass(
                hidden_states=hidden_states,
                engram_vec=engram_vec,
                position_embeddings=position_embeddings,
                causal_mask=causal_mask,
                padding_mask=attention_mask,
                loop_idx=0,
                num_loops=1,
                csa2_cache=csa2_cache,
                engram_alphas=engram_alphas,
                indexer_kl_losses=indexer_kl_losses,
                engram_doc_ids=engram_doc_ids,
                engram_precomputed_kv=engram_precomputed_kv,
            )

            exit_probs = torch.ones((bsz, seq_len, 1), dtype=torch.float32, device=device)
            engram_gate_mean = torch.stack(engram_alphas).mean() if engram_alphas else None
            indexer_kl_loss = (
                torch.stack(indexer_kl_losses).mean() if (indexer_kl_losses is not None and indexer_kl_losses) else None
            )

            loss = lm_loss = kl_loss = None
            per_loop_losses = None
            if labels is not None and not should_return_logits:
                coda_h = self._run_coda(h, position_embeddings, causal_mask, attention_mask)
                token_ce, valid_mask = self._compute_shifted_token_ce_from_hidden(coda_h, labels)
                logits: Optional[torch.Tensor] = None
            else:
                logits = self._run_coda_and_head(h, position_embeddings, causal_mask, attention_mask)
                token_ce = valid_mask = None

            if labels is not None:
                if token_ce is None or valid_mask is None:
                    assert logits is not None
                    token_ce, valid_mask = self._compute_shifted_token_ce(logits, labels)
                denom = valid_mask.sum().clamp_min(1)
                loss_0 = (token_ce * valid_mask).sum() / denom
                lm_loss = loss_0
                kl_loss = torch.zeros((), dtype=torch.float32, device=device)
                loss = lm_loss
                per_loop_losses = (loss_0.detach(),)

            return LoopedCausalLMOutput(
                logits=logits,
                loss=loss,
                lm_loss=lm_loss,
                kl_loss=kl_loss,
                per_loop_losses=per_loop_losses,
                exit_probs=exit_probs,
                engram_gate_mean=engram_gate_mean,
                num_loops_executed=1,
                indexer_kl_loss=indexer_kl_loss,
            )

        # 2. Recurrent Shared Core (layers 4..23, iterated r = 0 .. R-1)
        remaining_prob = torch.ones((bsz, seq_len), dtype=torch.float32, device=device)
        cdf_prob = torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
        exit_probs_list: List[torch.Tensor] = []
        loop_hidden_states: List[torch.Tensor] = []

        # Track early-exit hidden states for inference when q_threshold < 1.0
        do_early_exit = (labels is None) and (not self.training) and (q_thresh < 1.0)
        eff_uniform_w = (
            1.0
            if (force_uniform_exit or self.config.exit_gate_uniform_warmup)
            else max(0.0, min(1.0, float(uniform_exit_weight)))
        )
        use_uniform_exit = (eff_uniform_w > 0.0) and (labels is not None)
        exited_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        selected_hidden: Optional[torch.Tensor] = None

        h = hidden_states
        loops_executed = 0
        for r in range(R):
            if r > 0:
                mix = torch.sigmoid(self.alpha_mix).to(dtype=h.dtype)
                h = (1.0 - mix) * h + mix * h_anchor

            h = self._run_core_pass(
                hidden_states=h,
                engram_vec=engram_vec,
                position_embeddings=position_embeddings,
                causal_mask=causal_mask,
                padding_mask=attention_mask,
                loop_idx=r,
                num_loops=R,
                csa2_cache=csa2_cache,
                engram_alphas=engram_alphas,
                indexer_kl_losses=indexer_kl_losses,
                engram_doc_ids=engram_doc_ids,
                engram_precomputed_kv=engram_precomputed_kv,
            )

            loops_executed = r + 1

            # Learned Exit Gate stick-breaking distribution (optionally blended with Uniform(R))
            if r < R - 1:
                stop_prob = self.exit_gate(h)  # [B, L] in (0, 1)
                p_r_learned = remaining_prob * stop_prob
                remaining_prob = remaining_prob * (1.0 - stop_prob)
            else:
                p_r_learned = remaining_prob

            if use_uniform_exit:
                uniform_p = 1.0 / float(R)
                if eff_uniform_w >= 1.0 - 1e-7:
                    # Preserve exit_gate autograd graph for DDP with zero exit weighting
                    p_r = torch.full_like(p_r_learned, uniform_p) + 0.0 * p_r_learned
                else:
                    p_r = (1.0 - eff_uniform_w) * p_r_learned + eff_uniform_w * uniform_p
            else:
                p_r = p_r_learned

            exit_probs_list.append(p_r)
            cdf_prob = cdf_prob + p_r

            if labels is not None:
                loop_hidden_states.append(h)
            elif do_early_exit:
                newly_exited = (~exited_mask) & ((cdf_prob >= q_thresh) | (r == R - 1))
                if selected_hidden is None:
                    selected_hidden = h.clone()
                else:
                    selected_hidden = torch.where(newly_exited.unsqueeze(-1), h, selected_hidden)
                exited_mask = exited_mask | newly_exited
                if bool(exited_mask.all().item()):
                    break

        exit_probs = torch.stack(exit_probs_list, dim=-1)  # [B, L, loops_executed]
        engram_gate_mean = torch.stack(engram_alphas).mean() if engram_alphas else None
        indexer_kl_loss = (
            torch.stack(indexer_kl_losses).mean() if (indexer_kl_losses is not None and indexer_kl_losses) else None
        )

        # 3. Coda + LM Head & Loss
        if labels is None:
            final_h = selected_hidden if (do_early_exit and selected_hidden is not None) else h
            logits = self._run_coda_and_head(final_h, position_embeddings, causal_mask, attention_mask) if should_return_logits else None
            return LoopedCausalLMOutput(
                logits=logits,
                exit_probs=exit_probs,
                engram_gate_mean=engram_gate_mean,
                num_loops_executed=loops_executed,
                indexer_kl_loss=indexer_kl_loss,
            )

        # Training / evaluation with labels: compute Coda + fused Linear-CE loss and smoothed exit objective
        eps = float(self.config.exit_loss_eps)
        beta = float(self.config.exit_kl_beta)
        shift_p = exit_probs[:, :-1, :]  # [B, L-1, R]
        num_eval_loops = len(loop_hidden_states)
        last_logits: Optional[torch.Tensor] = None
        coda_mode = self.config.coda_loss_mode if (self.training and not use_uniform_exit and R >= 2) else "all_loops"

        if coda_mode == "final_plus_random" and R >= 3:
            r_aux = self._aux_loop_step % (R - 1)
            self._aux_loop_step += 1
            eval_indices = (r_aux, R - 1)
            eval_token_ce: List[torch.Tensor] = []
            valid_mask = None
            for r_idx in eval_indices:
                coda_h_r = self._run_coda(loop_hidden_states[r_idx], position_embeddings, causal_mask, attention_mask)
                token_ce_r, valid_mask = self._compute_shifted_token_ce_from_hidden(coda_h_r, labels)
                if should_return_logits and r_idx == R - 1:
                    last_logits = self.lm_head(coda_h_r)
                eval_token_ce.append(token_ce_r)

            assert valid_mask is not None
            denom = valid_mask.sum().clamp_min(1)
            weighted_token_ce = torch.zeros_like(eval_token_ce[0])
            per_loop_mean_ce: List[torch.Tensor] = []
            for r_idx, token_ce_r in zip(eval_indices, eval_token_ce):
                w_r = (1.0 - eps) * shift_p[:, :, r_idx] + (eps / float(R))
                if r_idx == r_aux:
                    w_r = w_r * float(R - 1)
                weighted_token_ce = weighted_token_ce + w_r * token_ce_r
                per_loop_mean_ce.append((token_ce_r * valid_mask).sum() / denom)
            lm_loss = (weighted_token_ce * valid_mask).sum() / denom
        elif coda_mode == "exit_weighted_single":
            eff_w = (1.0 - eps) * exit_probs + (eps / float(R))  # [B, L, R]
            h_exit = eff_w[:, :, 0:1].to(dtype=loop_hidden_states[0].dtype) * loop_hidden_states[0]
            for r_idx in range(1, num_eval_loops):
                h_exit = h_exit + (
                    eff_w[:, :, r_idx : r_idx + 1].to(dtype=loop_hidden_states[r_idx].dtype)
                    * loop_hidden_states[r_idx]
                )
            coda_h = self._run_coda(h_exit, position_embeddings, causal_mask, attention_mask)
            token_ce, valid_mask = self._compute_shifted_token_ce_from_hidden(coda_h, labels)
            if should_return_logits:
                last_logits = self.lm_head(coda_h)
            denom = valid_mask.sum().clamp_min(1)
            lm_loss = (token_ce * valid_mask).sum() / denom
            per_loop_mean_ce = [lm_loss]
        else:
            per_loop_token_ce: List[torch.Tensor] = []
            per_loop_mean_ce = []
            valid_mask = None
            for r_idx, h_r in enumerate(loop_hidden_states):
                coda_h_r = self._run_coda(h_r, position_embeddings, causal_mask, attention_mask)
                token_ce_r, valid_mask = self._compute_shifted_token_ce_from_hidden(coda_h_r, labels)
                if should_return_logits and r_idx == num_eval_loops - 1:
                    last_logits = self.lm_head(coda_h_r)
                denom = valid_mask.sum().clamp_min(1)
                per_loop_token_ce.append(token_ce_r)
                per_loop_mean_ce.append((token_ce_r * valid_mask).sum() / denom)

            assert valid_mask is not None
            denom = valid_mask.sum().clamp_min(1)
            stacked_ce = torch.stack(per_loop_token_ce, dim=-1)  # [B, L-1, R]
            if self.config.loop_loss_weights is not None and len(self.config.loop_loss_weights) == num_eval_loops:
                lw = torch.tensor(self.config.loop_loss_weights, dtype=torch.float32, device=device)
                lw = lw / lw.sum().clamp_min(1e-8)
                # Explicit progressive loop weighting (keeps exit_gate in graph with 0.0* for DDP safety)
                lm_loss = (torch.stack(per_loop_mean_ce) * lw).sum() + 0.0 * shift_p.sum()
            else:
                weighted_token_ce = (shift_p * stacked_ce).sum(dim=-1)  # [B, L-1]
                weighted_ce = (weighted_token_ce * valid_mask).sum() / denom
                uniform_ce = torch.stack(per_loop_mean_ce).mean()
                lm_loss = (1.0 - eps) * weighted_ce + eps * uniform_ce

        # Uniform-prior KL regularization: KL(p || Uniform(R)) = sum_r p_r * (log(p_r) + log(R))
        log_r = math.log(R)
        kl_per_token = (shift_p * (torch.log(shift_p.clamp_min(1e-8)) + log_r)).sum(dim=-1)
        kl_loss = (kl_per_token * valid_mask).sum() / denom

        total_loss = lm_loss + beta * kl_loss

        return LoopedCausalLMOutput(
            logits=last_logits,
            loss=total_loss,
            lm_loss=lm_loss.detach(),
            kl_loss=kl_loss.detach(),
            per_loop_losses=tuple(x.detach() for x in per_loop_mean_ce),
            exit_probs=exit_probs,
            engram_gate_mean=engram_gate_mean,
            num_loops_executed=loops_executed,
            indexer_kl_loss=indexer_kl_loss,
        )

    def load_from_hf_qwen3_state_dict(
        self,
        hf_state_dict: Dict[str, torch.Tensor],
        strict_backbone: bool = True,
    ) -> Tuple[List[str], List[str]]:
        """Load every pretrained weight from a Hugging Face `Qwen3ForCausalLM` state dict.

        Maps `model.layers.{0..27}` into `prelude.{0..3}`, `core.{0..19}`, `coda.{0..3}` without
        discarding any pretrained parameter.
        """
        p_end = self.config.num_prelude_layers
        c_end = p_end + self.config.num_core_layers

        mapped: Dict[str, torch.Tensor] = {}
        unmapped_hf_keys: List[str] = []

        for key, tensor in hf_state_dict.items():
            if key == "model.embed_tokens.weight":
                mapped["embed_tokens.weight"] = tensor
            elif key == "model.norm.weight":
                mapped["norm.weight"] = tensor
            elif key == "lm_head.weight":
                mapped["lm_head.weight"] = tensor
            elif key.startswith("model.layers."):
                rest = key[len("model.layers.") :]
                layer_str, suffix = rest.split(".", 1)
                layer_idx = int(layer_str)
                if layer_idx < p_end:
                    mapped[f"prelude.{layer_idx}.{suffix}"] = tensor
                elif layer_idx < c_end:
                    mapped[f"core.{layer_idx - p_end}.{suffix}"] = tensor
                else:
                    mapped[f"coda.{layer_idx - c_end}.{suffix}"] = tensor
            else:
                unmapped_hf_keys.append(key)

        if self.config.tie_word_embeddings and "lm_head.weight" not in mapped and "embed_tokens.weight" in mapped:
            mapped["lm_head.weight"] = mapped["embed_tokens.weight"]

        if strict_backbone and unmapped_hf_keys:
            raise ValueError(f"Unmapped Hugging Face Qwen3 keys: {unmapped_hf_keys}")

        incompatible = self.load_state_dict(mapped, strict=False)
        self.tie_weights()

        # Verify no base Qwen3 backbone keys were missed
        allowed_missing_prefixes = (
            "alpha_mix",
            "exit_gate.",
            "engram_table.",
            "engram_gates.",
            "core.",  # only csa2_indexer subkeys inside core are allowed to be missing
        )
        unexpected_missing: List[str] = []
        for missing_key in incompatible.missing_keys:
            if missing_key.startswith("core."):
                if ".self_attn.csa2_indexer." not in missing_key:
                    unexpected_missing.append(missing_key)
            elif not missing_key.startswith(allowed_missing_prefixes):
                unexpected_missing.append(missing_key)

        if strict_backbone and (unexpected_missing or incompatible.unexpected_keys):
            raise ValueError(
                f"Strict Qwen3 backbone loading failed. "
                f"Unexpected missing: {unexpected_missing}; "
                f"Unexpected extra: {incompatible.unexpected_keys}"
            )

        return list(incompatible.missing_keys), list(incompatible.unexpected_keys)

    @classmethod
    def from_qwen3_pretrained(
        cls,
        model_name_or_path: str = "Qwen/Qwen3-0.6B-Base",
        *,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device | str] = None,
        build_canonical_vocab: bool = False,
        **config_overrides: Any,
    ) -> "Qwen3LoopedCSAEngram":
        """Instantiate `Qwen3LoopedCSAEngram` and load all pretrained weights from `Qwen/Qwen3-0.6B-Base`."""
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        hf_config = AutoConfig.from_pretrained(model_name_or_path)
        config = Qwen3LoopedCSAEngramConfig.from_hf_config(hf_config, **config_overrides)

        canonical_table: Optional[torch.Tensor] = None
        if config.engram_enabled and build_canonical_vocab:
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            canonical_table = build_canonical_vocab_table(tokenizer, vocab_size=config.vocab_size)

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
        )
        model = cls(config, canonical_vocab_table=canonical_table).to(dtype=torch_dtype)
        model.load_from_hf_qwen3_state_dict(hf_model.state_dict(), strict_backbone=True)
        # Keep alpha_mix in float32 for precision across loops
        model.alpha_mix.data = model.alpha_mix.data.float()
        del hf_model

        if device is not None:
            model = model.to(device=device)
        assert model.rotary_emb.inv_freq.dtype == torch.float32
        return model
