"""Configuration for Qwen3LoopedCSAEngram."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional, Tuple


CSA2Mode = Literal["dense", "sparse", "sparse_fp4"]


@dataclass
class Qwen3LoopedCSAEngramConfig:
    """Configuration matching Qwen/Qwen3-0.6B-Base plus Looping, Engram, and CSA2."""

    # --- Base Qwen3-0.6B-Base architectural parameters ---
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    attention_bias: bool = False
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = True
    bos_token_id: int = 151643
    eos_token_id: int = 151643

    # Stream the LM head + CE instead of materializing [B, L, vocab].
    fused_linear_ce: bool = True
    ce_backend: str = "auto"  # "auto" | "liger" | "cut_ce" | "compiled_chunk" | "tiled_python"
    coda_loss_mode: str = "all_loops"  # "all_loops" | "final_plus_random" | "exit_weighted_single"

    # --- Layer partitioning & recurrent looping (UpLoop + Qwen3 stability fixes) ---
    num_prelude_layers: int = 4
    num_core_layers: int = 20
    num_coda_layers: int = 4
    num_loops: int = 3
    alpha_mix_init: float = 0.15
    exit_loss_eps: float = 0.05
    exit_kl_beta: float = 0.01
    exit_q_threshold: float = 1.0
    exit_gate_uniform_warmup: bool = False
    # Optional explicit per-loop loss weights (e.g., (0.10, 0.25, 0.65) for depth-progressive training).
    # When None, uses the standard learned ExitGate stick-breaking distribution + exit_loss_eps smoothing.
    loop_loss_weights: Optional[Tuple[float, ...]] = None
    # Depth-V2 loop conditioning (all default off -> 100% bit-identical to existing checkpoints):
    # 1) Unshare RMSNorm per loop (r=0..R-1) + per-loop residual scalars (init to copy of Loop 0 / 1.0)
    loop_conditioned_norms: bool = False
    # 2) Zero-init per-loop LoRA adapters on Loops r>=1 for core q_proj, o_proj, up_proj, down_proj
    loop_lora_rank: int = 0
    loop_lora_alpha: float = 32.0
    # 3) Hybrid CSA2: refresh local-window (W=csa2_local_window) K/V on Loops r>=1 via zero-init residual gate
    csa2_refresh_local_kv: bool = False

    # --- Engram (Conditional Memory) ---
    engram_enabled: bool = True
    engram_zero_init: bool = True
    engram_ngram_orders: Tuple[int, ...] = (2, 3)
    engram_num_heads: int = 4
    engram_head_dim: int = 128
    engram_table_size: int = 500009  # Prime base size; 2 orders * 4 heads * 500k * 128 ~= 512M params
    engram_conv_kernel_size: int = 4
    engram_inject_core_indices: Tuple[int, ...] = (0,)

    # --- Cross-Loop CSA2 (Compressed Sparse Attention 2) ---
    csa2_mode: CSA2Mode = "dense"
    csa2_indexer_dim: int = 64
    csa2_top_k: int = 512
    csa2_local_window: int = 128
    csa2_fp4_group_size: int = 16
    csa2_reuse_last_loop: bool = False
    csa2_use_ste_bias: bool = False  # DeepSeek-V3.2/DSA: detached indexer (no STE through SDPA logits)
    csa2_per_loop_q_idx: bool = False  # Step 2A ablation: optional unshared per-loop q_idx_proj for r>=1 (+2.6M params)

    def __post_init__(self) -> None:
        total_partitioned = self.num_prelude_layers + self.num_core_layers + self.num_coda_layers
        if total_partitioned != self.num_hidden_layers:
            raise ValueError(
                f"Layer partition ({self.num_prelude_layers} + {self.num_core_layers} + "
                f"{self.num_coda_layers} = {total_partitioned}) must equal "
                f"num_hidden_layers ({self.num_hidden_layers})."
            )
        if self.num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {self.num_loops}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.csa2_mode not in ("dense", "sparse", "sparse_fp4"):
            raise ValueError(f"Unsupported csa2_mode: {self.csa2_mode}")
        if self.ce_backend not in ("auto", "liger", "cut_ce", "compiled_chunk", "tiled_python"):
            raise ValueError(f"Unsupported ce_backend: {self.ce_backend!r}")
        if self.coda_loss_mode not in ("all_loops", "final_plus_random", "exit_weighted_single"):
            raise ValueError(f"Unsupported coda_loss_mode: {self.coda_loss_mode!r}")
        if not (0.0 <= self.alpha_mix_init < 1.0):
            raise ValueError(f"alpha_mix_init must be in [0, 1), got {self.alpha_mix_init}")
        if self.csa2_fp4_group_size <= 0 or self.head_dim % self.csa2_fp4_group_size != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be divisible by csa2_fp4_group_size ({self.csa2_fp4_group_size})."
            )
        for idx in self.engram_inject_core_indices:
            if not (0 <= idx < self.num_core_layers):
                raise ValueError(
                    f"engram_inject_core_indices entry {idx} out of range [0, {self.num_core_layers})."
                )

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def engram_dim(self) -> int:
        return len(self.engram_ngram_orders) * self.engram_num_heads * self.engram_head_dim

    @classmethod
    def from_hf_config(cls, hf_config: Any, **overrides: Any) -> "Qwen3LoopedCSAEngramConfig":
        """Construct config from a Hugging Face Qwen3Config with optional overrides."""
        raw_hd = getattr(hf_config, "head_dim", None)
        head_dim = int(raw_hd if raw_hd is not None else hf_config.hidden_size // hf_config.num_attention_heads)
        kwargs = {
            "vocab_size": int(hf_config.vocab_size),
            "hidden_size": int(hf_config.hidden_size),
            "intermediate_size": int(hf_config.intermediate_size),
            "num_hidden_layers": int(hf_config.num_hidden_layers),
            "num_attention_heads": int(hf_config.num_attention_heads),
            "num_key_value_heads": int(hf_config.num_key_value_heads),
            "head_dim": head_dim,
            "hidden_act": str(getattr(hf_config, "hidden_act", "silu")),
            "max_position_embeddings": int(hf_config.max_position_embeddings),
            "initializer_range": float(getattr(hf_config, "initializer_range", 0.02)),
            "rms_norm_eps": float(hf_config.rms_norm_eps),
            "rope_theta": float(getattr(hf_config, "rope_theta", 1000000.0)),
            "attention_bias": bool(getattr(hf_config, "attention_bias", False)),
            "attention_dropout": float(getattr(hf_config, "attention_dropout", 0.0)),
            "tie_word_embeddings": bool(getattr(hf_config, "tie_word_embeddings", True)),
            "bos_token_id": int(getattr(hf_config, "bos_token_id", 151643)),
            "eos_token_id": int(getattr(hf_config, "eos_token_id", 151643)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
