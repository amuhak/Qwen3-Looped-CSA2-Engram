"""Milestone 4 (Stage 2 CSA2 Activation):
1. Phase 4A: CSA2Indexer distillation warmup (`csa2_mode="dense"`, `compute_indexer_warmup_loss=True`)
   with frozen backbone/Engram so only `csa2_indexer` params train, plus pre/post Top-K Recall@K & KL checks.
2. Phase 4B: Cross-loop `Full -> Reindex` sparse training (`csa2_mode="sparse"`) on longer sequences (`L=8192`).
3. Quantitative verification:
   - Global KV cache memory compression via `measure_csa2_kv_bytes` (assert `compression_ratio >= 2.9`).
   - Dense Stage 1 vs Sparse Stage 2 validation perplexity on `val_shard_0000.bin` at `L=2048` and `L=8192`.
   - Multi-depth Needle-In-A-Haystack (NIAH) passkey retrieval at `L=8192` and `L=16384`.

Supports single-GPU or `torchrun` DDP multi-GPU execution with Hopper FP8 blockwise scaling and SIGTERM preemption.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint
from torch.nn.parallel import DistributedDataParallel as DDP

# Configure Hopper FP8 env before importing Transformer Engine anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from train_stage3_fp4_and_sft import (  # noqa: E402
    FP32MasterAdamW,
    load_stage_checkpoint_smart as _load_stage_ckpt_depth_v2,
)
from looped_qwen3.checkpoint import (  # noqa: E402
    GracefulKiller,
    save_resumable_checkpoint,
)
from looped_qwen3.csa2 import (  # noqa: E402
    CSA2LoopCache,
    enable_csa2_indexers,
    measure_csa2_kv_bytes,
)
from looped_qwen3.data import DeterministicMemmapLoader, QWEN3_VOCAB_SIZE  # noqa: E402
from looped_qwen3.fp8 import configure_hopper_fp8_env, fp8_core_autocast  # noqa: E402
from looped_qwen3.layers import apply_rotary_pos_emb  # noqa: E402

configure_hopper_fp8_env()


def _init_dist() -> Tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    is_distributed = world_size > 1
    if is_distributed and not dist.is_initialized():
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=45))
    return is_distributed, rank, local_rank, world_size, device


def _log(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _barrier(is_distributed: bool) -> None:
    if is_distributed and dist.is_initialized():
        dist.barrier()


def _all_reduce_mean(value: float, device: torch.device, is_distributed: bool) -> float:
    if not is_distributed:
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return float(t.item())


def _all_reduce_stop_flag(killer: GracefulKiller, device: torch.device, is_distributed: bool) -> bool:
    if not is_distributed:
        return killer.stop_requested
    flag = torch.tensor([1 if killer.stop_requested else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item() > 0)


def _resolve_fp8_enabled(fp8_flag: Optional[bool], device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if fp8_flag is False:
        return False
    try:
        import transformer_engine.pytorch  # noqa: F401
        import transformer_engine.common.recipe as te_recipe

        return hasattr(te_recipe, "Float8BlockScaling")
    except ImportError:
        if fp8_flag is True:
            raise
        return False


def _infer_config_from_state_dict(
    clean_sd: Dict[str, torch.Tensor],
    ckpt_cfg: Optional[Dict[str, Any]],
    base_hf_config: Optional[Any],
    overrides: Dict[str, Any],
) -> Qwen3LoopedCSAEngramConfig:
    """Build a matching `Qwen3LoopedCSAEngramConfig` from saved metadata or checkpoint tensor shapes."""
    kwargs: Dict[str, Any] = {}
    if ckpt_cfg:
        kwargs.update(ckpt_cfg)

    if "engram_enabled" not in kwargs:
        kwargs["engram_enabled"] = any(k.startswith("engram_table.") for k in clean_sd)
    if kwargs.get("engram_enabled", True) and "engram_table.tables.0.weight" in clean_sd:
        kwargs.setdefault("engram_table_size", int(clean_sd["engram_table.tables.0.weight"].shape[0]))
        if "engram_head_dim" not in kwargs:
            kwargs["engram_head_dim"] = int(clean_sd["engram_table.tables.0.weight"].shape[1])

    gate_indices = sorted(
        {
            int(k.split(".")[1])
            for k in clean_sd
            if k.startswith("engram_gates.") and len(k.split(".")) >= 3 and k.split(".")[1].isdigit()
        }
    )
    if gate_indices and "engram_inject_core_indices" not in kwargs:
        kwargs["engram_inject_core_indices"] = tuple(gate_indices)
    if isinstance(kwargs.get("engram_inject_core_indices"), list):
        kwargs["engram_inject_core_indices"] = tuple(kwargs["engram_inject_core_indices"])
    if isinstance(kwargs.get("engram_ngram_orders"), list):
        kwargs["engram_ngram_orders"] = tuple(kwargs["engram_ngram_orders"])

    if "core.0.self_attn.csa2_indexer.q_idx_proj.weight" in clean_sd:
        kwargs.setdefault(
            "csa2_indexer_dim",
            int(clean_sd["core.0.self_attn.csa2_indexer.q_idx_proj.weight"].shape[0]),
        )

    # Apply explicit non-None CLI overrides
    for k, v in overrides.items():
        if v is not None:
            kwargs[k] = v

    if base_hf_config is not None and not ckpt_cfg:
        return Qwen3LoopedCSAEngramConfig.from_hf_config(base_hf_config, **kwargs)
    return Qwen3LoopedCSAEngramConfig(**kwargs)


def load_stage_checkpoint_smart(
    ckpt_path: Optional[Path],
    *,
    model_id: str,
    device: torch.device,
    is_distributed: bool,
    rank: int,
    use_fp8: bool,
    fp8_format: str = "HYBRID",
    init_from_pretrained: bool = False,
    init_from_config: bool = False,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Qwen3LoopedCSAEngram, Dict[str, Any]]:
    """Depth-V2-aware Stage 1 / Stage 2 loader (delegates to train_stage3 loader + attaches CSA2 indexers)."""
    overrides = dict(config_overrides or {})
    if ckpt_path is not None and ckpt_path.exists():
        model, ckpt_meta = _load_stage_ckpt_depth_v2(
            ckpt_path,
            model_id=model_id,
            device=device,
            is_distributed=is_distributed,
            rank=rank,
            use_fp8=False,
            fp8_format=fp8_format,
            init_from_pretrained=False,
            init_from_config=False,
            config_overrides=overrides,
        )
    elif init_from_config or init_from_pretrained:
        model, ckpt_meta = _load_stage_ckpt_depth_v2(
            None,
            model_id=model_id,
            device=device,
            is_distributed=is_distributed,
            rank=rank,
            use_fp8=False,
            fp8_format=fp8_format,
            init_from_pretrained=init_from_pretrained,
            init_from_config=init_from_config,
            config_overrides=overrides,
        )
    else:
        raise FileNotFoundError(
            f"Stage 1 checkpoint not found at {ckpt_path}. "
            "Provide `--stage1-checkpoint <path>` or pass `--init-from-pretrained` for standalone testing."
        )

    # Ensure CSA2 indexers are attached to all 20 core layers in BF16/FP32 and synced to target hyperparams
    if "csa2_indexer_dim" in overrides and overrides["csa2_indexer_dim"] is not None:
        model.config.csa2_indexer_dim = int(overrides["csa2_indexer_dim"])
    if "csa2_top_k" in overrides and overrides["csa2_top_k"] is not None:
        model.config.csa2_top_k = int(overrides["csa2_top_k"])
    if "csa2_local_window" in overrides and overrides["csa2_local_window"] is not None:
        model.config.csa2_local_window = int(overrides["csa2_local_window"])
    if "csa2_reuse_last_loop" in overrides and overrides["csa2_reuse_last_loop"] is not None:
        model.config.csa2_reuse_last_loop = bool(overrides["csa2_reuse_last_loop"])

    newly_attached = enable_csa2_indexers(model)
    for layer in model.core:
        idxr = layer.self_attn.csa2_indexer
        assert idxr is not None
        idxr.top_k = model.config.csa2_top_k
        idxr.local_window = model.config.csa2_local_window
    ckpt_meta["newly_attached_indexers"] = newly_attached

    if use_fp8:
        replaced = model.enable_fp8_core(fp8_format=fp8_format)
        ckpt_meta["fp8_core_replaced"] = replaced
    else:
        ckpt_meta["fp8_core_replaced"] = 0

    return model, ckpt_meta


def _resolve_pretrain_shards(
    shards_dir: Path,
    synthetic_fallback: bool,
    seq_len: int,
    micro_batch: int,
    world_size: int,
) -> Tuple[List[Path], Optional[Path]]:
    """Locate pretraining train shards and `val_shard_0000.bin` from `manifest.json` or filesystem."""
    manifest_path = shards_dir / "manifest.json"
    train_shards: List[Path] = []
    val_shard: Optional[Path] = None

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        train_shards = [shards_dir / e["filename"] for e in manifest.get("train_shards", [])]
        val_entries = manifest.get("val_shards", [])
        if val_entries:
            val_shard = shards_dir / val_entries[0]["filename"]

    if not train_shards and shards_dir.exists():
        train_shards = sorted(shards_dir.glob("train_shard_*.bin"))
    if val_shard is None and (shards_dir / "val_shard_0000.bin").exists():
        val_shard = shards_dir / "val_shard_0000.bin"

    train_shards = [p for p in train_shards if p.exists()]
    if val_shard is not None and not val_shard.exists():
        val_shard = None

    if not train_shards:
        if not synthetic_fallback:
            raise FileNotFoundError(
                f"No packed uint32 `train_shard_*.bin` files found in {shards_dir}. "
                "Run Milestone 1 packer first or pass `--synthetic-fallback`."
            )
        synth_dir = shards_dir / "_synthetic_stage2"
        synth_dir.mkdir(parents=True, exist_ok=True)
        min_tokens = max(65536, 4 * world_size * micro_batch * seq_len)
        rng = np.random.default_rng(42)
        synth_train = synth_dir / "train_shard_0000.bin"
        synth_val = synth_dir / "val_shard_0000.bin"
        if not synth_train.exists():
            rng.integers(0, QWEN3_VOCAB_SIZE, size=min_tokens, dtype=np.uint32).tofile(synth_train)
        if not synth_val.exists():
            rng.integers(0, QWEN3_VOCAB_SIZE, size=max(32768, 2 * seq_len), dtype=np.uint32).tofile(synth_val)
        return [synth_train], synth_val

    return train_shards, val_shard


def _build_adamw_param_groups(params_with_names: Sequence[Tuple[str, nn.Parameter]], weight_decay: float) -> List[Dict[str, Any]]:
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    seen_ids: set[int] = set()
    for name, p in params_with_names:
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name or name == "alpha_mix":
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def _make_adamw(
    params_with_names: Sequence[Tuple[str, nn.Parameter]],
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.Optimizer:
    groups = _build_adamw_param_groups(params_with_names, weight_decay=weight_decay)
    kwargs: Dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95)}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kwargs)


def _make_wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.1,
    decay_frac: float = 0.2,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup_steps = min(total - 1, max(1, int(round(total * warmup_frac)))) if total > 2 else 0
    decay_steps = min(total - warmup_steps, max(1, int(round(total * decay_frac)))) if total > 2 else 0
    stable_end = total - decay_steps

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(min_lr_ratio, float(step + 1) / float(warmup_steps))
        if step < stable_end or decay_steps <= 0:
            return 1.0
        progress = min(1.0, float(step - stable_end + 1) / float(decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


class _LoopSafeGradCheckpointer:
    """Enable gradient checkpointing on `coda` and `core` (for `loop_idx > 0`, where `csa2_cache` is read-only).

    Loop 0 writes `csa2_cache` and stays un-checkpointed so Loop 0's `k_proj`/`v_proj`/`k_idx_proj`
    retain live autograd edges for Loops 1..R-1; Loops 1..R-1 only read `csa2_cache`, saving ~67% of
    core mask & activation memory while preserving exact FP8 autocast semantics inside recomputation.
    """

    def __init__(self, model: Qwen3LoopedCSAEngram) -> None:
        self.model = model
        self._orig_core_forwards: List[Callable[..., torch.Tensor]] = []
        self._orig_coda_forwards: List[Callable[..., torch.Tensor]] = []
        self._active = False

    def __enter__(self) -> "_LoopSafeGradCheckpointer":
        self._orig_core_forwards = [layer.forward for layer in self.model.core]
        self._orig_coda_forwards = [layer.forward for layer in self.model.coda]

        for layer, orig_fwd in zip(self.model.core, self._orig_core_forwards):
            model_ref = self.model

            def _make_core_fwd(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
                def _wrapped_core_fwd(
                    hidden_states: torch.Tensor,
                    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
                    causal_mask: Optional[torch.Tensor] = None,
                    padding_mask: Optional[torch.Tensor] = None,
                    loop_idx: int = 0,
                    num_loops: int = 1,
                    csa2_cache: Optional[CSA2LoopCache] = None,
                    indexer_kl_losses: Optional[List[torch.Tensor]] = None,
                ) -> torch.Tensor:
                    if loop_idx > 0 and model_ref.training and torch.is_grad_enabled() and hidden_states.requires_grad:
                        def _ckpt_call(
                            h: torch.Tensor,
                            cos: torch.Tensor,
                            sin: torch.Tensor,
                            c_mask: Optional[torch.Tensor],
                            p_mask: Optional[torch.Tensor],
                        ) -> torch.Tensor:
                            with fp8_core_autocast(model_ref.fp8_enabled, model_ref.fp8_recipe):
                                return fn(
                                    hidden_states=h,
                                    position_embeddings=(cos, sin),
                                    causal_mask=c_mask,
                                    padding_mask=p_mask,
                                    loop_idx=loop_idx,
                                    num_loops=num_loops,
                                    csa2_cache=csa2_cache,
                                    indexer_kl_losses=None,
                                )

                        return torch_checkpoint.checkpoint(
                            _ckpt_call,
                            hidden_states,
                            position_embeddings[0],
                            position_embeddings[1],
                            causal_mask,
                            padding_mask,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    return fn(
                        hidden_states=hidden_states,
                        position_embeddings=position_embeddings,
                        causal_mask=causal_mask,
                        padding_mask=padding_mask,
                        loop_idx=loop_idx,
                        num_loops=num_loops,
                        csa2_cache=csa2_cache,
                        indexer_kl_losses=indexer_kl_losses,
                    )

                return _wrapped_core_fwd

            layer.forward = _make_core_fwd(orig_fwd)  # type: ignore[method-assign]

        for layer, orig_fwd in zip(self.model.coda, self._orig_coda_forwards):
            model_ref = self.model

            def _make_coda_fwd(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
                def _wrapped_coda_fwd(
                    hidden_states: torch.Tensor,
                    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
                    causal_mask: Optional[torch.Tensor] = None,
                    padding_mask: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
                    if model_ref.training and torch.is_grad_enabled() and hidden_states.requires_grad:
                        def _ckpt_call(
                            h: torch.Tensor,
                            cos: torch.Tensor,
                            sin: torch.Tensor,
                            c_mask: Optional[torch.Tensor],
                            p_mask: Optional[torch.Tensor],
                        ) -> torch.Tensor:
                            return fn(
                                hidden_states=h,
                                position_embeddings=(cos, sin),
                                causal_mask=c_mask,
                                padding_mask=p_mask,
                            )

                        return torch_checkpoint.checkpoint(
                            _ckpt_call,
                            hidden_states,
                            position_embeddings[0],
                            position_embeddings[1],
                            causal_mask,
                            padding_mask,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    return fn(
                        hidden_states=hidden_states,
                        position_embeddings=position_embeddings,
                        causal_mask=causal_mask,
                        padding_mask=padding_mask,
                    )

                return _wrapped_coda_fwd

            layer.forward = _make_coda_fwd(orig_fwd)  # type: ignore[method-assign]

        self._active = True
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self._active:
            return
        for layer, orig_fwd in zip(self.model.core, self._orig_core_forwards):
            layer.forward = orig_fwd  # type: ignore[method-assign]
        for layer, orig_fwd in zip(self.model.coda, self._orig_coda_forwards):
            layer.forward = orig_fwd  # type: ignore[method-assign]
        self._active = False


@torch.no_grad()
def evaluate_indexer_kl_and_recall(
    model: Qwen3LoopedCSAEngram,
    val_shard: Path,
    *,
    seq_len: int,
    micro_batch: int,
    num_batches: int,
    rank: int,
    world_size: int,
    device: torch.device,
    is_distributed: bool,
    max_query_samples: int = 128,
) -> Dict[str, Any]:
    """Evaluate `CSA2Indexer` distillation KL loss and Top-K Recall@K against dense GQA-averaged attention."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = "dense"

    eval_k = min(int(model.config.csa2_top_k), seq_len)
    if eval_k >= seq_len:
        eval_k = max(1, seq_len // 2)
    probe_k = min(eval_k, max(1, seq_len // 8))

    loader = DeterministicMemmapLoader(
        [val_shard],
        micro_batch=micro_batch,
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
        device=device,
    )

    recall_scores: List[torch.Tensor] = []
    probe_recall_scores: List[torch.Tensor] = []

    def _compute_recall_at_k(
        s_teacher: torch.Tensor,
        s_student: torch.Tensor,
        k: int,
    ) -> torch.Tensor:
        bsz, q_sub_len, cur_len = s_teacher.shape
        teacher_topk = torch.topk(s_teacher, k=k, dim=-1).indices
        student_topk = torch.topk(s_student, k=k, dim=-1).indices
        student_mask = torch.zeros((bsz, q_sub_len, cur_len), dtype=torch.bool, device=s_teacher.device)
        student_mask.scatter_(-1, student_topk, True)
        return torch.gather(student_mask, -1, teacher_topk).float().mean()

    def _recall_pre_hook(attn_mod: Any, _args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        idxr = getattr(attn_mod, "csa2_indexer", None)
        if idxr is None:
            return
        hidden_states = kwargs["hidden_states"]
        cos, sin = kwargs["position_embeddings"]
        bsz, cur_len, _ = hidden_states.shape
        hidden_shape = (bsz, cur_len, -1, attn_mod.head_dim)

        q = attn_mod.q_norm(attn_mod.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k_idx = idxr.compute_indexer_keys(k)

        # Evaluate query positions >= eval_k so causal candidate set size strictly exceeds eval_k
        q_start = min(eval_k, max(0, cur_len - 1))
        avail_q = cur_len - q_start
        if avail_q <= max_query_samples:
            q_pos = torch.arange(q_start, cur_len, device=device, dtype=torch.long)
        else:
            q_pos = q_start + (
                torch.arange(max_query_samples, device=device, dtype=torch.long) * (avail_q - 1)
            ) // (max_query_samples - 1)
        q_sub_len = int(q_pos.shape[0])

        q_idx = idxr.q_idx_proj(hidden_states[:, q_pos, :].to(dtype=idxr.q_idx_proj.weight.dtype)).float()
        s_student = torch.matmul(q_idx, k_idx.float().transpose(-1, -2)) * idxr.scale  # [B, Q_sub, L]

        q_sub = q[:, :, q_pos, :].float()
        k_t = k.float()
        q_grouped = q_sub.reshape(bsz, attn_mod.num_key_value_heads, attn_mod.num_key_value_groups * q_sub_len, attn_mod.head_dim)
        head_logits = torch.matmul(q_grouped, k_t.transpose(-1, -2)) * float(attn_mod.scaling)
        s_teacher = head_logits.reshape(
            bsz, attn_mod.num_key_value_heads, attn_mod.num_key_value_groups, q_sub_len, cur_len
        ).mean(dim=(1, 2))

        key_pos = torch.arange(cur_len, device=device, dtype=torch.long)
        causal = key_pos[None, :] <= q_pos[:, None]
        neg_inf = torch.finfo(torch.float32).min
        s_teacher = s_teacher.masked_fill(~causal.unsqueeze(0), neg_inf)
        s_student = s_student.masked_fill(~causal.unsqueeze(0), neg_inf)

        recall_scores.append(_compute_recall_at_k(s_teacher, s_student, eval_k))
        probe_recall_scores.append(_compute_recall_at_k(s_teacher, s_student, probe_k))

    handles = [layer.self_attn.register_forward_pre_hook(_recall_pre_hook, with_kwargs=True) for layer in model.core]
    kl_vals: List[float] = []
    try:
        for _ in range(max(1, num_batches)):
            x, _ = loader.next_batch()
            out = model(input_ids=x, labels=None, compute_indexer_warmup_loss=True)
            if out.indexer_kl_loss is not None:
                kl_vals.append(float(out.indexer_kl_loss.item()))
    finally:
        for h in handles:
            h.remove()
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    mean_kl = _all_reduce_mean(sum(kl_vals) / max(1, len(kl_vals)), device, is_distributed)
    mean_recall = _all_reduce_mean(
        float(torch.stack(recall_scores).mean().item()) if recall_scores else 0.0,
        device,
        is_distributed,
    )
    mean_probe_recall = _all_reduce_mean(
        float(torch.stack(probe_recall_scores).mean().item()) if probe_recall_scores else 0.0,
        device,
        is_distributed,
    )
    return {
        "indexer_kl_loss": round(mean_kl, 6),
        "topk_recall_at_k": round(mean_recall, 6),
        "eval_top_k": int(eval_k),
        "probe_recall_at_k": round(mean_probe_recall, 6),
        "probe_top_k": int(probe_k),
        "configured_top_k": int(model.config.csa2_top_k),
        "seq_len": int(seq_len),
        "num_batches_per_rank": int(num_batches),
    }


@torch.no_grad()
def evaluate_pretrain_perplexity(
    model: Qwen3LoopedCSAEngram,
    val_shard: Path,
    *,
    csa2_mode: str,
    seq_len: int,
    micro_batch: int,
    num_batches: int,
    rank: int,
    world_size: int,
    device: torch.device,
    is_distributed: bool,
) -> Dict[str, Any]:
    """Evaluate LM validation loss & perplexity on `val_shard` under `csa2_mode`."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = csa2_mode

    loader = DeterministicMemmapLoader(
        [val_shard],
        micro_batch=micro_batch,
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
        device=device,
    )

    lm_sum = 0.0
    last_loop_sum = 0.0
    total_tokens = 0.0

    try:
        for _ in range(max(1, num_batches)):
            x, y = loader.next_batch()
            out = model(input_ids=x, labels=y)
            valid_toks = float((y[:, 1:] != -100).sum().item())
            if out.lm_loss is not None:
                lm_sum += float(out.lm_loss.item()) * valid_toks
            if out.per_loop_losses is not None and len(out.per_loop_losses) > 0:
                last_loop_sum += float(out.per_loop_losses[-1].item()) * valid_toks
            total_tokens += valid_toks
    finally:
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    stats = torch.tensor([lm_sum, last_loop_sum, total_tokens], dtype=torch.float64, device=device)
    if is_distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    denom = max(1.0, float(stats[2].item()))
    lm_loss = float(stats[0].item()) / denom
    last_loop_loss = float(stats[1].item()) / denom
    return {
        "csa2_mode": csa2_mode,
        "seq_len": int(seq_len),
        "tokens_evaluated": int(stats[2].item()),
        "lm_loss": round(lm_loss, 6),
        "lm_ppl": round(math.exp(min(lm_loss, 20.0)), 4),
        "final_loop_loss": round(last_loop_loss, 6),
        "final_loop_ppl": round(math.exp(min(last_loop_loss, 20.0)), 4),
    }


@torch.no_grad()
def verify_csa2_kv_cache_memory(
    model: Qwen3LoopedCSAEngram,
    *,
    seq_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Capture `CSA2LoopCache` via hook on `model.core[0]` at `R=num_loops`, `L=seq_len` and verify >= 2.9x compression."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    if prev_mode == "dense":
        model.config.csa2_mode = "sparse"

    captured_caches: List[CSA2LoopCache] = []
    observed_k_ptrs: List[int] = []
    observed_v_ptrs: List[int] = []
    layer0_idx = model.core[0].layer_idx

    def _hook(_mod: object, _args: Tuple[object, ...], kwargs: Dict[str, object], _output: object) -> None:
        cache = kwargs.get("csa2_cache")
        if isinstance(cache, CSA2LoopCache):
            if not captured_caches:
                captured_caches.append(cache)
            entry = cache.layers.get(layer0_idx)
            if entry is not None:
                observed_k_ptrs.append(entry.key_states.data_ptr())
                observed_v_ptrs.append(entry.value_states.data_ptr())

    handle = model.core[0].register_forward_hook(_hook, with_kwargs=True)
    try:
        test_ids = torch.randint(0, model.config.vocab_size, (1, seq_len), dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _ = model(input_ids=test_ids, labels=None, q_threshold=1.0)
        assert len(captured_caches) == 1, f"Expected 1 captured CSA2LoopCache, got {len(captured_caches)}"
        cache = captured_caches[0]
        num_loops = int(model.config.num_loops)

        assert len(observed_k_ptrs) == num_loops and len(set(observed_k_ptrs)) == 1, (
            f"Expected 1 unique K buffer reused across {num_loops} loops, got ptrs={observed_k_ptrs}"
        )
        assert len(observed_v_ptrs) == num_loops and len(set(observed_v_ptrs)) == 1, (
            f"Expected 1 unique V buffer reused across {num_loops} loops, got ptrs={observed_v_ptrs}"
        )

        kv_stats = measure_csa2_kv_bytes(model, cache, num_loops=num_loops)
        assert kv_stats["num_cached_layers"] == model.config.num_core_layers
        assert kv_stats["compression_ratio"] >= 2.9, (
            f"Expected CSA2 KV compression_ratio >= 2.9, got {kv_stats['compression_ratio']}"
        )
        if model.config.csa2_indexer_dim <= 64 and (model.config.num_key_value_heads * model.config.head_dim) >= 1024:
            assert kv_stats["total_compression_ratio"] >= 2.9, (
                f"Expected total CSA2 compression_ratio (incl. indexer_keys) >= 2.9, got {kv_stats['total_compression_ratio']}"
            )
        kv_stats["seq_len"] = int(seq_len)
        kv_stats["unique_k_buffers"] = len(set(observed_k_ptrs))
        kv_stats["unique_v_buffers"] = len(set(observed_v_ptrs))
        if device.type == "cuda":
            kv_stats["eval_peak_memory_gb"] = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 3)
        return kv_stats
    finally:
        handle.remove()
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()


@torch.no_grad()
def evaluate_niah(
    model: Qwen3LoopedCSAEngram,
    *,
    model_id: str,
    lengths: Sequence[int],
    depths: Sequence[float],
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    is_distributed: bool = False,
) -> Dict[str, Any]:
    """Run multi-depth passkey Needle-In-A-Haystack (NIAH) retrieval in parallel across DDP ranks."""
    from transformers import AutoTokenizer

    if is_distributed and rank != 0:
        _barrier(is_distributed)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if is_distributed and rank == 0:
        _barrier(is_distributed)

    was_training = model.training
    model.eval()

    filler_sentence = (
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
        "Clouds drift slowly over quiet valleys while rivers wind toward distant coastlines.\n"
    )
    filler_toks = tokenizer.encode(filler_sentence, add_special_tokens=False)
    suffix_text = "\nQuestion: What is the secret passkey? The secret passkey is:"
    suffix_toks = tokenizer.encode(suffix_text, add_special_tokens=False)

    tasks: List[Tuple[int, int, float]] = [
        (int(seq_len), d_idx, float(depth))
        for seq_len in lengths
        for d_idx, depth in enumerate(depths)
    ]
    local_tasks = tasks[rank::max(1, world_size)]
    local_results: List[Dict[str, Any]] = []

    def _tile_tokens(toks: List[int], target_n: int) -> List[int]:
        if target_n <= 0:
            return []
        reps = (target_n + len(toks) - 1) // len(toks)
        return (toks * reps)[:target_n]

    try:
        for seq_len, d_idx, depth in local_tasks:
            passkey = f"{10000 + ((int(seq_len) * 31 + d_idx * 1777) % 89999)}"
            needle_text = (
                f"\nRemember this secret passkey: {passkey}. "
                f"The secret passkey is {passkey}.\n"
            )
            needle_toks = tokenizer.encode(needle_text, add_special_tokens=False)

            combined_ans_toks = tokenizer.encode(f"{suffix_text} {passkey}", add_special_tokens=False)
            if combined_ans_toks[: len(suffix_toks)] == suffix_toks:
                passkey_toks = combined_ans_toks[len(suffix_toks) :]
            else:
                passkey_toks = tokenizer.encode(f" {passkey}", add_special_tokens=False)

            budget = seq_len - len(needle_toks) - len(suffix_toks)
            if budget < 1:
                raise ValueError(f"NIAH seq_len={seq_len} too short for needle+suffix.")

            target_needle_center = int(round(depth * seq_len))
            prefix_len = min(budget, max(0, target_needle_center - len(needle_toks) // 2))
            post_len = budget - prefix_len

            prompt_toks = (
                _tile_tokens(filler_toks, prefix_len)
                + needle_toks
                + _tile_tokens(filler_toks, post_len)
                + suffix_toks
            )
            assert len(prompt_toks) == seq_len

            # 1) Greedy generation for exact passkey match
            cur_ids = torch.tensor(prompt_toks, dtype=torch.long, device=device).unsqueeze(0)
            gen_tokens: List[int] = []
            max_new = max(6, len(passkey_toks) + 2)
            for _ in range(max_new):
                out = model(input_ids=cur_ids, labels=None, q_threshold=1.0)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tok_id = int(next_tok.item())
                gen_tokens.append(tok_id)
                if tokenizer.eos_token_id is not None and tok_id == int(tokenizer.eos_token_id):
                    break
                cur_ids = torch.cat([cur_ids, next_tok], dim=-1)

            gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            match = re.search(r"\d+", gen_text)
            extracted_digits = match.group(0) if match is not None else ""
            exact_match = (extracted_digits == passkey) or (passkey in gen_text)
            first_tok_match = len(gen_tokens) > 0 and len(passkey_toks) > 0 and (gen_tokens[0] == passkey_toks[0])

            # 2) Teacher-forced passkey token accuracy & NLL
            full_ids = torch.tensor(prompt_toks + passkey_toks, dtype=torch.long, device=device).unsqueeze(0)
            tf_out = model(input_ids=full_ids, labels=None, q_threshold=1.0)
            ans_start = len(prompt_toks) - 1
            ans_logits = tf_out.logits[0, ans_start : ans_start + len(passkey_toks), :].float()
            ans_targets = torch.tensor(passkey_toks, dtype=torch.long, device=device)
            pred_ans = ans_logits.argmax(dim=-1)
            tok_acc = float((pred_ans == ans_targets).float().mean().item())
            passkey_nll = float(torch.nn.functional.cross_entropy(ans_logits, ans_targets).item())

            print(
                f"  rank {rank}: NIAH L={seq_len} depth={depth:.1f} exact={exact_match} "
                f"tok_acc={tok_acc:.3f} nll={passkey_nll:.3f} pred={extracted_digits or '-'} target={passkey}",
                flush=True,
            )

            local_results.append(
                {
                    "seq_len": int(seq_len),
                    "target_depth": float(depth),
                    "actual_depth": round((prefix_len + 0.5 * len(needle_toks)) / float(seq_len), 4),
                    "passkey": passkey,
                    "generated_text": gen_text.strip()[:40],
                    "extracted_digits": extracted_digits,
                    "exact_match": bool(exact_match),
                    "first_token_match": bool(first_tok_match),
                    "passkey_token_acc": round(tok_acc, 4),
                    "passkey_nll": round(passkey_nll, 4),
                }
            )
            del cur_ids, full_ids, tf_out
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if is_distributed:
            gathered: List[List[Dict[str, Any]]] = [[] for _ in range(world_size)]
            dist.all_gather_object(gathered, local_results)
            results = [item for sub in gathered for item in sub]
        else:
            results = local_results

        results.sort(key=lambda r: (r["seq_len"], r["target_depth"]))

        by_length: Dict[str, Dict[str, Any]] = {}
        for seq_len in lengths:
            len_probes = [r for r in results if r["seq_len"] == int(seq_len)]
            n_d = max(1, len(len_probes))
            by_length[str(seq_len)] = {
                "exact_match_acc": round(sum(1 for r in len_probes if r["exact_match"]) / n_d, 4),
                "first_token_acc": round(sum(1 for r in len_probes if r["first_token_match"]) / n_d, 4),
                "mean_passkey_token_acc": round(sum(r["passkey_token_acc"] for r in len_probes) / n_d, 4),
                "mean_passkey_nll": round(sum(r["passkey_nll"] for r in len_probes) / n_d, 4),
                "num_depths": len(len_probes),
            }

        overall_exact = sum(1 for r in results if r["exact_match"]) / max(1, len(results))
        overall_tok_acc = sum(r["passkey_token_acc"] for r in results) / max(1, len(results))
        return {
            "overall_exact_match_acc": round(overall_exact, 4),
            "overall_passkey_token_acc": round(overall_tok_acc, 4),
            "by_length": by_length,
            "probes": results,
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def _measure_cross_loop_topk_jaccard(
    model: Qwen3LoopedCSAEngram,
    pretrain_val_loader: DeterministicMemmapLoader,
    device: torch.device,
    seq_len: int = 8192,
    num_batches: int = 2,
    max_query_samples: int = 512,
) -> Dict[str, Any]:
    """Measure cross-loop Top-K Jaccard & overlap (`Loop 0 vs 1`, `0 vs 2`, `1 vs 2`) across all core layers."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = "sparse"

    num_loops = int(model.config.num_loops)
    loop_pairs: List[Tuple[int, int]] = [
        (a, b) for a, b in ((0, 1), (0, 2), (1, 2)) if a < num_loops and b < num_loops
    ]

    captured: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}
    meta_info: Dict[str, int] = {}
    handles: List[Any] = []

    def _capture_hook(attn_mod: Any, _args: Tuple[Any, ...], kwargs: Dict[str, Any], _output: Any) -> None:
        idxr = getattr(attn_mod, "csa2_indexer", None)
        cache = kwargs.get("csa2_cache")
        if idxr is None or not isinstance(cache, CSA2LoopCache):
            return
        entry = cache.layers.get(attn_mod.layer_idx)
        if entry is None:
            return

        loop_idx = int(kwargs.get("loop_idx", 0))
        hidden_states = kwargs["hidden_states"]
        bsz, cur_len, _ = hidden_states.shape

        configured_k = int(idxr.top_k)
        if cur_len > configured_k and configured_k > 0:
            eval_k = configured_k
            q_start = configured_k
        else:
            eval_k = max(1, min(configured_k, cur_len // 4)) if cur_len >= 4 else 1
            q_start = max(0, min(cur_len - 1, cur_len // 2))

        avail_q = cur_len - q_start
        if avail_q <= max_query_samples:
            q_pos = torch.arange(q_start, cur_len, device=device, dtype=torch.long)
        else:
            q_pos = q_start + (
                torch.arange(max_query_samples, device=device, dtype=torch.long) * (avail_q - 1)
            ) // (max_query_samples - 1)
        q_sub_len = int(q_pos.shape[0])

        q_idx = idxr.q_idx_proj(hidden_states[:, q_pos, :].to(dtype=idxr.q_idx_proj.weight.dtype)).float()
        scores = torch.matmul(q_idx, entry.indexer_keys.float().transpose(-1, -2)) * idxr.scale

        key_pos = torch.arange(cur_len, device=device, dtype=torch.long)
        rel_dist = q_pos[:, None] - key_pos[None, :]
        causal = rel_dist >= 0
        scores = scores.masked_fill(~causal.unsqueeze(0), torch.finfo(torch.float32).min)

        topk_indices = torch.topk(scores, k=eval_k, dim=-1).indices
        topk_mask = torch.zeros((bsz, q_sub_len, cur_len), dtype=torch.bool, device=device)
        topk_mask.scatter_(-1, topk_indices, True)

        local_allowed = causal & (rel_dist < int(idxr.local_window))
        full_keep_mask = topk_mask | local_allowed.unsqueeze(0)

        captured.setdefault(attn_mod.layer_idx, {})[loop_idx] = (topk_mask, full_keep_mask)
        if not meta_info:
            meta_info["seq_len"] = int(cur_len)
            meta_info["eval_top_k"] = int(eval_k)
            meta_info["query_start_pos"] = int(q_start)
            meta_info["query_positions_sampled"] = int(q_sub_len)

    for layer in model.core:
        handles.append(layer.self_attn.register_forward_hook(_capture_hook, with_kwargs=True))

    strict_stats: Dict[Tuple[int, int], List[Tuple[float, float]]] = {pair: [] for pair in loop_pairs}
    full_stats: Dict[Tuple[int, int], List[Tuple[float, float]]] = {pair: [] for pair in loop_pairs}

    def _pair_metrics(m_a: torch.Tensor, m_b: torch.Tensor) -> Tuple[float, float]:
        inter = (m_a & m_b).sum(dim=-1).float()
        union = (m_a | m_b).sum(dim=-1).float().clamp_min(1.0)
        size_a = m_a.sum(dim=-1).float().clamp_min(1.0)
        return float((inter / union).mean().item()), float((inter / size_a).mean().item())

    try:
        for _ in range(max(1, num_batches)):
            captured.clear()
            x, _ = pretrain_val_loader.next_batch()
            if x.shape[1] > seq_len:
                x = x[:, :seq_len]
            _ = model(input_ids=x, labels=None, q_threshold=1.0)

            for _layer_idx, loop_dict in captured.items():
                for a, b in loop_pairs:
                    if a in loop_dict and b in loop_dict:
                        tk_a, fk_a = loop_dict[a]
                        tk_b, fk_b = loop_dict[b]
                        strict_stats[(a, b)].append(_pair_metrics(tk_a, tk_b))
                        full_stats[(a, b)].append(_pair_metrics(fk_a, fk_b))
            captured.clear()
    finally:
        for h in handles:
            h.remove()
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    def _summarize(stats_map: Dict[Tuple[int, int], List[Tuple[float, float]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for a, b in loop_pairs:
            vals = stats_map[(a, b)]
            key = f"loop{a}_vs_loop{b}"
            if vals:
                out[key] = {
                    "jaccard": round(sum(v[0] for v in vals) / len(vals), 6),
                    "overlap_frac": round(sum(v[1] for v in vals) / len(vals), 6),
                    "num_samples": len(vals),
                }
            else:
                out[key] = {"jaccard": None, "overlap_frac": None, "num_samples": 0}
        return out

    return {
        "seq_len": meta_info.get("seq_len", int(seq_len)),
        "num_batches": int(num_batches),
        "num_core_layers": int(model.config.num_core_layers),
        "csa2_top_k": int(model.config.csa2_top_k),
        "csa2_local_window": int(model.config.csa2_local_window),
        "eval_top_k": meta_info.get("eval_top_k", int(model.config.csa2_top_k)),
        "query_start_pos": meta_info.get("query_start_pos", 0),
        "query_positions_sampled": meta_info.get("query_positions_sampled", 0),
        "strict_topk": _summarize(strict_stats),
        "full_keep_mask": _summarize(full_stats),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 4: Stage 2 CSA2 Distillation Warmup + Sparse Training.")
    parser.add_argument("--stage1-checkpoint", type=Path, default=Path("checkpoints/stage1_looped_r3_engram.pt"))
    parser.add_argument("--resume-checkpoint", "--resume", dest="resume_checkpoint", type=Path, default=None)
    parser.add_argument("--init-from-pretrained", action="store_true")
    parser.add_argument("--init-from-config", action="store_true")
    parser.add_argument("--model-id", type=str, default=os.environ.get("QWEN3_MODEL_ID", "Qwen/Qwen3-0.6B-Base"))
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--synthetic-fallback", action="store_true")
    parser.add_argument("--output-checkpoint", type=Path, default=Path("checkpoints/stage2_csa2_sparse.pt"))
    parser.add_argument("--output-json", type=Path, default=Path("logs/milestone4_stage2_metrics.json"))

    # Architecture & precision
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument("--engram-table-size", type=int, default=None)
    parser.add_argument("--csa2-indexer-dim", type=int, default=64)
    parser.add_argument("--csa2-top-k", type=int, default=1024)
    parser.add_argument("--csa2-local-window", type=int, default=256)
    parser.add_argument("--csa2-reuse-last-loop", action="store_true")
    parser.add_argument("--fp8", dest="fp8", action="store_true", default=None)
    parser.add_argument("--no-fp8", dest="fp8", action="store_false")
    parser.add_argument("--fp8-format", type=str, default="HYBRID", choices=["HYBRID", "E4M3"])
    parser.add_argument("--compile-core", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--ce-backend",
        type=str,
        default="auto",
        choices=["auto", "liger", "cut_ce", "compiled_chunk", "tiled_python"],
    )
    parser.add_argument("--exit-kl-beta", type=float, default=None)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--auto-resume", action="store_true")

    # Phase 4A: Indexer warmup
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--warmup-seq-len", type=int, default=2048)
    parser.add_argument("--warmup-micro-batch", type=int, default=4)
    parser.add_argument("--warmup-grad-accum", type=int, default=1)
    parser.add_argument("--warmup-lr", type=float, default=1e-3)
    parser.add_argument("--warmup-eval-batches", type=int, default=4)

    # Phase 4B: Cross-loop sparse training
    parser.add_argument("--sparse-steps", type=int, default=200)
    parser.add_argument("--sparse-seq-len", type=int, default=8192)
    parser.add_argument("--sparse-micro-batch", type=int, default=1)
    parser.add_argument("--sparse-grad-accum", type=int, default=4)
    parser.add_argument("--sparse-lr", type=float, default=3e-5)
    parser.add_argument("--sparse-min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--sparse-weight-decay", type=float, default=0.01)
    parser.add_argument("--fp32-master-adamw", action="store_true", help="Use FP32MasterAdamW (wd=sparse_weight_decay, engram_table wd=0.0, depth_v2_lr_mult).")
    parser.add_argument("--depth-v2-lr-mult", type=float, default=2.0, help="LR multiplier for Depth-V2 params in Phase 4B under FP32MasterAdamW.")
    parser.add_argument("--freeze-exit-gate", action="store_true", help="Freeze exit_gate in Phase 4B for DDP stability under loop_loss_weights.")
    parser.add_argument("--loop-loss-weights", nargs="+", type=float, default=None, help="Optional explicit per-loop CE weights override.")
    parser.add_argument(
        "--aux-indexer-kl-weight",
        type=float,
        default=0.25,
        help="Weight for detached auxiliary CSA2 indexer KL distillation during Phase 4B (<=0 freezes indexer).",
    )
    parser.add_argument("--grad-checkpoint", action="store_true")

    # Verification
    parser.add_argument("--eval-batches-2k", type=int, default=8)
    parser.add_argument("--eval-batches-8k", type=int, default=4)
    parser.add_argument("--niah-lengths", nargs="+", type=int, default=[8192, 16384])
    parser.add_argument("--niah-depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--skip-niah", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    is_distributed, rank, local_rank, world_size, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    use_fp8 = _resolve_fp8_enabled(args.fp8, device)
    clean_exit = False

    try:
        train_shards, val_shard = _resolve_pretrain_shards(
            args.shards_dir,
            args.synthetic_fallback,
            seq_len=max(args.warmup_seq_len, args.sparse_seq_len),
            micro_batch=max(args.warmup_micro_batch, args.sparse_micro_batch),
            world_size=world_size,
        )
        if val_shard is None:
            val_shard = train_shards[0]

        if args.resume_checkpoint is not None and args.resume_checkpoint.exists():
            load_path = args.resume_checkpoint
            resuming = True
        elif args.auto_resume and args.output_checkpoint.exists():
            load_path = args.output_checkpoint
            resuming = True
        else:
            load_path = args.stage1_checkpoint
            resuming = False

        overrides_2: Dict[str, Any] = {
            "num_loops": args.num_loops,
            "engram_table_size": args.engram_table_size,
            "csa2_indexer_dim": args.csa2_indexer_dim,
            "csa2_top_k": args.csa2_top_k,
            "csa2_local_window": args.csa2_local_window,
            "csa2_reuse_last_loop": args.csa2_reuse_last_loop,
            "ce_backend": args.ce_backend,
        }
        if args.exit_kl_beta is not None:
            overrides_2["exit_kl_beta"] = float(args.exit_kl_beta)
        if args.loop_loss_weights is not None:
            overrides_2["loop_loss_weights"] = tuple(float(x) for x in args.loop_loss_weights)

        raw_model, ckpt_meta = load_stage_checkpoint_smart(
            load_path if load_path.exists() else None,
            model_id=args.model_id,
            device=device,
            is_distributed=is_distributed,
            rank=rank,
            use_fp8=use_fp8,
            fp8_format=args.fp8_format,
            init_from_pretrained=args.init_from_pretrained,
            init_from_config=args.init_from_config,
            config_overrides=overrides_2,
        )
        resume_extra = ckpt_meta.get("extra_meta") or {}
        resume_phase = resume_extra.get("phase") if resuming else None

        _log(
            rank,
            f"=== Milestone 4: Stage 2 CSA2 Activation ===\n"
            f"  device={device}, world_size={world_size}, fp8={use_fp8} ({args.fp8_format}), "
            f"source={ckpt_meta.get('source')}\n"
            f"  R={raw_model.config.num_loops}, csa2_top_k={raw_model.config.csa2_top_k}, "
            f"csa2_local_window={raw_model.config.csa2_local_window}, indexer_dim={raw_model.config.csa2_indexer_dim}, "
            f"grad_checkpoint={args.grad_checkpoint}",
        )

        # Baseline dense Stage 1 validation PPL & pre-warmup indexer metrics
        if (
            resume_phase in ("4A", "4B", "complete")
            and isinstance(resume_extra.get("dense_val_2k"), dict)
            and isinstance(resume_extra.get("dense_val_8k"), dict)
            and isinstance(resume_extra.get("pre_warmup_idx"), dict)
        ):
            dense_val_2k = resume_extra["dense_val_2k"]
            dense_val_8k = resume_extra["dense_val_8k"]
            pre_warmup_idx = resume_extra["pre_warmup_idx"]
            if resume_phase == "complete":
                _log(rank, f"\n[Resume] Detected completed Stage 2 checkpoint ({load_path}); skipping Phase 4A/4B training.")
            _log(rank, f"\n[Baseline] Restored cached Stage 1 Dense PPL & pre-warmup Indexer metrics from resume checkpoint (phase={resume_phase}).")
        else:
            if resume_phase == "complete":
                _log(rank, f"\n[Resume] Detected completed Stage 2 checkpoint ({load_path}); skipping Phase 4A/4B training.")
                if args.stage1_checkpoint.exists() and load_path.resolve() != args.stage1_checkpoint.resolve():
                    _log(rank, f"\n[Baseline] Loading Stage 1 checkpoint ({args.stage1_checkpoint}) for dense baseline & pre-warmup Recall@K...")
                    stage1_model, _ = load_stage_checkpoint_smart(
                        args.stage1_checkpoint,
                        model_id=args.model_id,
                        device=device,
                        is_distributed=is_distributed,
                        rank=rank,
                        use_fp8=use_fp8,
                        fp8_format=args.fp8_format,
                        config_overrides={
                            "num_loops": args.num_loops,
                            "engram_table_size": args.engram_table_size,
                            "csa2_indexer_dim": args.csa2_indexer_dim,
                            "csa2_top_k": args.csa2_top_k,
                            "csa2_local_window": args.csa2_local_window,
                            "csa2_reuse_last_loop": args.csa2_reuse_last_loop,
                        },
                    )
                    baseline_model = stage1_model
                else:
                    _log(rank, "\n[Baseline] Stage 1 checkpoint unavailable; evaluating dense mode on loaded checkpoint...")
                    stage1_model = None
                    baseline_model = raw_model
            else:
                _log(rank, "\n[Baseline] Evaluating Stage 1 Dense PPL & pre-warmup CSA2Indexer KL / Recall@K...")
                stage1_model = None
                baseline_model = raw_model

            dense_val_2k = evaluate_pretrain_perplexity(
                baseline_model,
                val_shard,
                csa2_mode="dense",
                seq_len=args.warmup_seq_len,
                micro_batch=args.warmup_micro_batch,
                num_batches=args.eval_batches_2k,
                rank=rank,
                world_size=world_size,
                device=device,
                is_distributed=is_distributed,
            )
            dense_val_8k = evaluate_pretrain_perplexity(
                baseline_model,
                val_shard,
                csa2_mode="dense",
                seq_len=args.sparse_seq_len,
                micro_batch=1,
                num_batches=args.eval_batches_8k,
                rank=rank,
                world_size=world_size,
                device=device,
                is_distributed=is_distributed,
            )
            pre_warmup_idx = evaluate_indexer_kl_and_recall(
                baseline_model,
                val_shard,
                seq_len=args.warmup_seq_len,
                micro_batch=args.warmup_micro_batch,
                num_batches=args.warmup_eval_batches,
                rank=rank,
                world_size=world_size,
                device=device,
                is_distributed=is_distributed,
            )
            if stage1_model is not None:
                del stage1_model, baseline_model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _barrier(is_distributed)
        _log(
            rank,
            f"  Stage 1 Dense PPL: L={args.warmup_seq_len} -> {dense_val_2k['lm_ppl']} "
            f"(final_loop={dense_val_2k['final_loop_ppl']}), "
            f"L={args.sparse_seq_len} -> {dense_val_8k['lm_ppl']} (final_loop={dense_val_8k['final_loop_ppl']})",
        )
        _log(rank, f"  Pre-warmup Indexer: {pre_warmup_idx}")

        if resume_phase == "4B" and isinstance(resume_extra.get("phase4a_metrics"), dict):
            phase4a_metrics = resume_extra["phase4a_metrics"]
        else:
            phase4a_metrics = {"skipped": resume_phase in ("4B", "complete")}
        phase4b_metrics: Dict[str, Any] = {}

        if resume_phase == "complete":
            post_warmup_idx = evaluate_indexer_kl_and_recall(
                raw_model,
                val_shard,
                seq_len=args.warmup_seq_len,
                micro_batch=args.warmup_micro_batch,
                num_batches=args.warmup_eval_batches,
                rank=rank,
                world_size=world_size,
                device=device,
                is_distributed=is_distributed,
            )
            _log(rank, f"  Post-Stage-2 Indexer (live): {post_warmup_idx}")
            phase4a_metrics = resume_extra.get("phase4a_metrics") or {
                "resumed_completed_checkpoint": True,
                "val_pre_warmup": pre_warmup_idx,
                "val_post_warmup": post_warmup_idx,
            }
            phase4b_metrics = resume_extra.get("phase4b_metrics") or {
                "resumed_completed_checkpoint": True,
                "checkpoint_path": str(load_path),
                "steps": int(ckpt_meta.get("global_step", args.sparse_steps)),
            }
        else:
            with GracefulKiller() as killer:
                # --- Phase 4A: CSA2 Indexer Distillation Warmup ---
                if resume_phase != "4B" and args.warmup_steps > 0:
                    _log(
                        rank,
                        f"\n[Phase 4A] Indexer Distillation Warmup: {args.warmup_steps} steps "
                        f"(seq_len={args.warmup_seq_len}, micro_batch={args.warmup_micro_batch}, "
                        f"grad_accum={args.warmup_grad_accum}, lr={args.warmup_lr})...",
                    )
                    raw_model.config.csa2_mode = "dense"
                    for name, param in raw_model.named_parameters():
                        param.requires_grad = ".csa2_indexer." in name

                    trainable_4a = [(n, p) for n, p in raw_model.named_parameters() if p.requires_grad]
                    assert len(trainable_4a) == raw_model.config.num_core_layers * 2, (
                        f"Expected {raw_model.config.num_core_layers * 2} indexer params, got {len(trainable_4a)}"
                    )

                    model_4a: nn.Module = (
                        DDP(
                            raw_model,
                            device_ids=[local_rank],
                            output_device=local_rank,
                            gradient_as_bucket_view=True,
                        )
                        if is_distributed
                        else raw_model
                    )
                    opt_4a = _make_adamw(trainable_4a, lr=args.warmup_lr, weight_decay=0.01, device=device)
                    sched_4a = _make_wsd_scheduler(opt_4a, total_steps=args.warmup_steps, warmup_frac=0.1, decay_frac=0.8)
                    loader_4a = DeterministicMemmapLoader(
                        train_shards,
                        micro_batch=args.warmup_micro_batch,
                        seq_len=args.warmup_seq_len,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                    )

                    start_4a = 0
                    kl_history: List[float] = []
                    if resume_phase == "4A":
                        start_4a = int(ckpt_meta.get("global_step", 0))
                        if ckpt_meta.get("optimizer_state_dict") is not None:
                            opt_4a.load_state_dict(ckpt_meta["optimizer_state_dict"])
                        if ckpt_meta.get("scheduler_state_dict") is not None:
                            sched_4a.load_state_dict(ckpt_meta["scheduler_state_dict"])
                        if ckpt_meta.get("loader_state_dict") is not None:
                            loader_4a.load_state_dict(ckpt_meta["loader_state_dict"])
                        if isinstance(resume_extra.get("kl_history"), list):
                            kl_history = [float(v) for v in resume_extra["kl_history"]]
                        _log(rank, f"  Resuming Phase 4A from step {start_4a}/{args.warmup_steps}")

                    model_4a.train()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter()

                    inv_accum_4a = 1.0 / float(args.warmup_grad_accum)
                    for step in range(start_4a, args.warmup_steps):
                        opt_4a.zero_grad(set_to_none=True)
                        step_kl_t = torch.zeros((), dtype=torch.float32, device=device)
                        for micro_idx in range(args.warmup_grad_accum):
                            x, _ = loader_4a.next_batch()
                            is_last_micro = micro_idx == args.warmup_grad_accum - 1
                            if is_distributed and not is_last_micro:
                                with model_4a.no_sync():  # type: ignore[operator]
                                    out = model_4a(input_ids=x, labels=None, compute_indexer_warmup_loss=True)
                                    assert out.indexer_kl_loss is not None
                                    (out.indexer_kl_loss * inv_accum_4a).backward()
                            else:
                                out = model_4a(input_ids=x, labels=None, compute_indexer_warmup_loss=True)
                                assert out.indexer_kl_loss is not None
                                (out.indexer_kl_loss * inv_accum_4a).backward()
                            step_kl_t = step_kl_t + out.indexer_kl_loss.detach().float() * inv_accum_4a

                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_([p for _, p in trainable_4a], 1.0).item()
                        )
                        if not math.isfinite(grad_norm) or not bool(torch.isfinite(step_kl_t).item()):
                            raise FloatingPointError(f"Non-finite indexer_kl_loss/grad at Phase 4A step {step}")
                        opt_4a.step()
                        sched_4a.step()

                        mean_kl = _all_reduce_mean(float(step_kl_t.item()), device, is_distributed)
                        kl_history.append(mean_kl)
                        if step == start_4a or (step + 1) % 25 == 0 or step == args.warmup_steps - 1:
                            _log(
                                rank,
                                f"  [Phase 4A step {step + 1:3d}/{args.warmup_steps}] "
                                f"indexer_kl={mean_kl:.5f} grad_norm={grad_norm:.4f} lr={sched_4a.get_last_lr()[0]:.3e}",
                            )

                        if _all_reduce_stop_flag(killer, device, is_distributed):
                            _log(rank, f"  SIGTERM preemption detected at Phase 4A step {step + 1}; saving checkpoint...")
                            if rank == 0:
                                save_resumable_checkpoint(
                                    args.output_checkpoint,
                                    raw_model,
                                    opt_4a,
                                    sched_4a,
                                    loader_4a,
                                    global_step=step + 1,
                                    extra_meta={
                                        "phase": "4A",
                                        "config": raw_model.config.to_dict(),
                                        "dense_val_2k": dense_val_2k,
                                        "dense_val_8k": dense_val_8k,
                                        "pre_warmup_idx": pre_warmup_idx,
                                        "kl_history": kl_history,
                                    },
                                )
                            _barrier(is_distributed)
                            clean_exit = True
                            return 0

                        if args.save_interval > 0 and (step + 1) % args.save_interval == 0 and (step + 1) < args.warmup_steps:
                            _barrier(is_distributed)
                            if rank == 0:
                                save_resumable_checkpoint(
                                    args.output_checkpoint,
                                    raw_model,
                                    opt_4a,
                                    sched_4a,
                                    loader_4a,
                                    global_step=step + 1,
                                    extra_meta={
                                        "phase": "4A",
                                        "config": raw_model.config.to_dict(),
                                        "dense_val_2k": dense_val_2k,
                                        "dense_val_8k": dense_val_8k,
                                        "pre_warmup_idx": pre_warmup_idx,
                                        "kl_history": kl_history,
                                    },
                                )
                            _barrier(is_distributed)

                    elapsed_4a = time.perf_counter() - t0
                    peak_mem_4a = (
                        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    del model_4a, opt_4a, sched_4a, loader_4a
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    _barrier(is_distributed)

                    post_warmup_idx = evaluate_indexer_kl_and_recall(
                        raw_model,
                        val_shard,
                        seq_len=args.warmup_seq_len,
                        micro_batch=args.warmup_micro_batch,
                        num_batches=args.warmup_eval_batches,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                        is_distributed=is_distributed,
                    )
                    _log(
                        rank,
                        f"  Phase 4A complete ({elapsed_4a:.1f}s, peak={peak_mem_4a:.2f} GB) | "
                        f"Val KL: {pre_warmup_idx['indexer_kl_loss']:.5f} -> {post_warmup_idx['indexer_kl_loss']:.5f} | "
                        f"Top-K Recall@{post_warmup_idx['eval_top_k']}: "
                        f"{pre_warmup_idx['topk_recall_at_k']:.4f} -> {post_warmup_idx['topk_recall_at_k']:.4f}",
                    )
                    phase4a_metrics = {
                        "steps": int(args.warmup_steps),
                        "elapsed_sec": round(elapsed_4a, 2),
                        "peak_memory_gb": round(peak_mem_4a, 3),
                        "train_kl_first": round(kl_history[0], 6) if kl_history else None,
                        "train_kl_last": round(kl_history[-1], 6) if kl_history else None,
                        "val_pre_warmup": pre_warmup_idx,
                        "val_post_warmup": post_warmup_idx,
                    }
                else:
                    post_warmup_idx = pre_warmup_idx

                # --- Phase 4B: Cross-Loop Full -> Reindex Sparse Activation ---
                _log(
                    rank,
                    f"\n[Phase 4B] Cross-Loop Full -> Reindex Sparse Training: {args.sparse_steps} steps "
                    f"(seq_len={args.sparse_seq_len}, micro_batch={args.sparse_micro_batch}, "
                    f"grad_accum={args.sparse_grad_accum}, top_k={raw_model.config.csa2_top_k}, "
                    f"local_window={raw_model.config.csa2_local_window}, lr={args.sparse_lr})...",
                )
                use_aux_idx_kl = (float(args.aux_indexer_kl_weight) > 0.0) and (
                    not bool(getattr(raw_model.config, "csa2_use_ste_bias", False))
                )
                freeze_eg = bool(args.freeze_exit_gate) or (
                    raw_model.config.loop_loss_weights is not None and float(raw_model.config.exit_kl_beta) == 0.0
                )
                for name, param in raw_model.named_parameters():
                    if ".csa2_indexer." in name and not use_aux_idx_kl and not bool(getattr(raw_model.config, "csa2_use_ste_bias", False)):
                        param.requires_grad = False
                    elif freeze_eg and name.startswith("exit_gate."):
                        param.requires_grad = False
                    else:
                        param.requires_grad = True
                raw_model.config.csa2_mode = "sparse"

                # Sort deterministically by parameter name so FP32MasterAdamW / AdamW param ordering is
                # invariant between fresh Stage 1 load (dense -> enable_csa2_indexers) and Phase 4B resume (sparse).
                trainable_4b = sorted(
                    ((n, p) for n, p in raw_model.named_parameters() if p.requires_grad),
                    key=lambda kv: kv[0],
                )
                trainable_4b_params = [p for _, p in trainable_4b]
                _log(
                    rank,
                    f"  [Phase 4B] csa2_use_ste_bias={getattr(raw_model.config, 'csa2_use_ste_bias', False)}, "
                    f"aux_indexer_kl_weight={args.aux_indexer_kl_weight} (detached_kl={use_aux_idx_kl}), "
                    f"freeze_exit_gate={freeze_eg}, fp32_master_adamw={args.fp32_master_adamw}, "
                    f"wd={args.sparse_weight_decay}, depth_v2_lr_mult={args.depth_v2_lr_mult}, "
                    f"trainable_tensors={len(trainable_4b)}",
                )
                if args.fp32_master_adamw:
                    opt_4b: Any = FP32MasterAdamW(
                        trainable_4b,
                        lr=args.sparse_lr,
                        weight_decay=args.sparse_weight_decay,
                        device=device,
                        special_token_lr_mult=1.0,
                        depth_v2_lr_mult=float(args.depth_v2_lr_mult),
                    )
                    # Keep weight_decay=0.0 on engram_table rows
                    for g in opt_4b.param_groups:
                        if g.get("group_name") == "backbone_decay":
                            keep, moved = [], []
                            for fp, pname in zip(opt_4b.fp32_params, opt_4b.param_names):
                                if any(fp is p for p in g["params"]):
                                    if "engram_table" in pname:
                                        moved.append(fp)
                                    else:
                                        keep.append(fp)
                            if moved:
                                g["params"] = keep
                                opt_4b.opt.add_param_group(
                                    {"params": moved, "lr": args.sparse_lr, "weight_decay": 0.0, "group_name": "engram_table_no_decay"}
                                )
                    sched_opt_4b = opt_4b.opt
                else:
                    opt_4b = _make_adamw(trainable_4b, lr=args.sparse_lr, weight_decay=args.sparse_weight_decay, device=device)
                    sched_opt_4b = opt_4b
                sched_4b = _make_wsd_scheduler(
                    sched_opt_4b,
                    total_steps=args.sparse_steps,
                    warmup_frac=0.1,
                    decay_frac=0.2,
                    min_lr_ratio=args.sparse_min_lr_ratio,
                )
                loader_4b = DeterministicMemmapLoader(
                    train_shards,
                    micro_batch=args.sparse_micro_batch,
                    seq_len=args.sparse_seq_len,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                )

                start_4b = 0
                if resume_phase == "4B":
                    start_4b = int(ckpt_meta.get("global_step", 0))
                    if ckpt_meta.get("optimizer_state_dict") is not None:
                        opt_4b.load_state_dict(ckpt_meta["optimizer_state_dict"])
                    if ckpt_meta.get("scheduler_state_dict") is not None:
                        sched_4b.load_state_dict(ckpt_meta["scheduler_state_dict"])
                    if ckpt_meta.get("loader_state_dict") is not None:
                        loader_4b.load_state_dict(ckpt_meta["loader_state_dict"])
                    _log(rank, f"  Resuming Phase 4B from step {start_4b}/{args.sparse_steps}")

                if args.compile_core:
                    if args.grad_checkpoint:
                        _log(rank, "  [Phase 4B] Skipping compile_core because --grad-checkpoint monkey-patches layer.forward.")
                    else:
                        raw_model.compile_core(include_prelude_coda=True)
                        _log(rank, "  [Phase 4B] Enabled torch.compile on core + prelude + coda + norm + exit_gate.")

                ckpt_ctx = _LoopSafeGradCheckpointer(raw_model) if args.grad_checkpoint else None
                if ckpt_ctx is not None:
                    ckpt_ctx.__enter__()

                model_4b: nn.Module = (
                    DDP(
                        raw_model,
                        device_ids=[local_rank],
                        output_device=local_rank,
                        gradient_as_bucket_view=True,
                    )
                    if is_distributed
                    else raw_model
                )

                try:
                    model_4b.train()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter()
                    loss_history: List[float] = (
                        [float(v) for v in resume_extra["loss_history"]]
                        if (resume_phase == "4B" and isinstance(resume_extra.get("loss_history"), list))
                        else []
                    )
                    lm_loss_history: List[float] = (
                        [float(v) for v in resume_extra["lm_loss_history"]]
                        if (resume_phase == "4B" and isinstance(resume_extra.get("lm_loss_history"), list))
                        else []
                    )
                    last_per_loop: Optional[List[float]] = (
                        resume_extra.get("last_per_loop") if resume_phase == "4B" else None
                    )
                    last_engram_gate: Optional[float] = (
                        resume_extra.get("last_engram_gate") if resume_phase == "4B" else None
                    )
                    inv_accum_4b = 1.0 / float(args.sparse_grad_accum)

                    for step in range(start_4b, args.sparse_steps):
                        opt_4b.zero_grad(set_to_none=True)
                        step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
                        step_lm_loss_t = torch.zeros((), dtype=torch.float32, device=device)
                        step_idx_kl_t = torch.zeros((), dtype=torch.float32, device=device)
                        last_per_loop_t: Optional[torch.Tensor] = None
                        last_engram_gate_t: Optional[torch.Tensor] = None

                        for micro_idx in range(args.sparse_grad_accum):
                            x, y = loader_4b.next_batch()
                            is_last_micro = micro_idx == args.sparse_grad_accum - 1
                            if is_distributed and not is_last_micro:
                                with model_4b.no_sync():  # type: ignore[operator]
                                    out = model_4b(
                                        input_ids=x,
                                        labels=y,
                                        compute_indexer_warmup_loss=use_aux_idx_kl,
                                    )
                                    assert out.loss is not None
                                    micro_loss = out.loss
                                    if use_aux_idx_kl and out.indexer_kl_loss is not None:
                                        micro_loss = micro_loss + float(args.aux_indexer_kl_weight) * out.indexer_kl_loss
                                    (micro_loss * inv_accum_4b).backward()
                            else:
                                out = model_4b(
                                    input_ids=x,
                                    labels=y,
                                    compute_indexer_warmup_loss=use_aux_idx_kl,
                                )
                                assert out.loss is not None
                                micro_loss = out.loss
                                if use_aux_idx_kl and out.indexer_kl_loss is not None:
                                    micro_loss = micro_loss + float(args.aux_indexer_kl_weight) * out.indexer_kl_loss
                                (micro_loss * inv_accum_4b).backward()

                            step_loss_t = step_loss_t + out.loss.detach().float() * inv_accum_4b
                            if out.lm_loss is not None:
                                step_lm_loss_t = step_lm_loss_t + out.lm_loss.detach().float() * inv_accum_4b
                            if out.indexer_kl_loss is not None:
                                step_idx_kl_t = step_idx_kl_t + out.indexer_kl_loss.detach().float() * inv_accum_4b
                            if out.per_loop_losses is not None:
                                last_per_loop_t = torch.stack([v.detach().float() for v in out.per_loop_losses])
                            if out.engram_gate_mean is not None:
                                last_engram_gate_t = out.engram_gate_mean.detach().float()

                        if isinstance(opt_4b, FP32MasterAdamW):
                            grad_norm = opt_4b.copy_grads_and_clip(1.0)
                        else:
                            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_4b_params, 1.0).item())
                        if not math.isfinite(grad_norm) or not bool(torch.isfinite(step_loss_t).item()):
                            raise FloatingPointError(f"Non-finite loss/grad_norm at Phase 4B step {step}: grad_norm={grad_norm}")
                        opt_4b.step()
                        if isinstance(opt_4b, FP32MasterAdamW):
                            raw_model.tie_weights()
                        sched_4b.step()

                        mean_loss = _all_reduce_mean(float(step_loss_t.item()), device, is_distributed)
                        mean_lm = _all_reduce_mean(float(step_lm_loss_t.item()), device, is_distributed)
                        mean_idx_kl = _all_reduce_mean(float(step_idx_kl_t.item()), device, is_distributed)
                        loss_history.append(mean_loss)
                        lm_loss_history.append(mean_lm)

                        if step == start_4b or (step + 1) % 20 == 0 or step == args.sparse_steps - 1:
                            if last_per_loop_t is not None:
                                last_per_loop = [round(float(v), 5) for v in last_per_loop_t.tolist()]
                            if last_engram_gate_t is not None:
                                last_engram_gate = round(float(last_engram_gate_t.item()), 4)
                            idx_str = f" idx_kl={mean_idx_kl:.4f}" if use_aux_idx_kl else ""
                            _log(
                                rank,
                                f"  [Phase 4B step {step + 1:3d}/{args.sparse_steps}] "
                                f"loss={mean_loss:.4f} lm_loss={mean_lm:.4f}{idx_str} grad_norm={grad_norm:.4f} "
                                f"per_loop={last_per_loop} engram_alpha={last_engram_gate} "
                                f"lr={sched_4b.get_last_lr()[0]:.3e}",
                            )

                        if _all_reduce_stop_flag(killer, device, is_distributed):
                            _log(rank, f"  SIGTERM preemption detected at Phase 4B step {step + 1}; saving checkpoint...")
                            if rank == 0:
                                save_resumable_checkpoint(
                                    args.output_checkpoint,
                                    raw_model,
                                    opt_4b,
                                    sched_4b,
                                    loader_4b,
                                    global_step=step + 1,
                                    extra_meta={
                                        "phase": "4B",
                                        "config": raw_model.config.to_dict(),
                                        "dense_val_2k": dense_val_2k,
                                        "dense_val_8k": dense_val_8k,
                                        "pre_warmup_idx": pre_warmup_idx,
                                        "phase4a_metrics": phase4a_metrics,
                                        "loss_history": loss_history,
                                        "lm_loss_history": lm_loss_history,
                                        "last_per_loop": last_per_loop,
                                        "last_engram_gate": last_engram_gate,
                                    },
                                )
                            _barrier(is_distributed)
                            clean_exit = True
                            return 0

                        if args.save_interval > 0 and (step + 1) % args.save_interval == 0 and (step + 1) < args.sparse_steps:
                            _barrier(is_distributed)
                            if rank == 0:
                                save_resumable_checkpoint(
                                    args.output_checkpoint,
                                    raw_model,
                                    opt_4b,
                                    sched_4b,
                                    loader_4b,
                                    global_step=step + 1,
                                    extra_meta={
                                        "phase": "4B",
                                        "config": raw_model.config.to_dict(),
                                        "dense_val_2k": dense_val_2k,
                                        "dense_val_8k": dense_val_8k,
                                        "pre_warmup_idx": pre_warmup_idx,
                                        "phase4a_metrics": phase4a_metrics,
                                        "loss_history": loss_history,
                                        "lm_loss_history": lm_loss_history,
                                        "last_per_loop": last_per_loop,
                                        "last_engram_gate": last_engram_gate,
                                    },
                                )
                            _barrier(is_distributed)

                    elapsed_4b = time.perf_counter() - t0
                    peak_mem_4b = (
                        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    tokens_trained_4b = (
                        max(0, args.sparse_steps - start_4b)
                        * world_size
                        * args.sparse_micro_batch
                        * args.sparse_grad_accum
                        * args.sparse_seq_len
                    )
                    phase4b_metrics = {
                        "steps": int(args.sparse_steps),
                        "tokens_processed": int(tokens_trained_4b),
                        "elapsed_sec": round(elapsed_4b, 2),
                        "tokens_per_sec": round(tokens_trained_4b / max(1e-6, elapsed_4b), 1),
                        "peak_memory_gb": round(peak_mem_4b, 3),
                        "initial_loss": round(loss_history[0], 5) if loss_history else None,
                        "final_loss": round(loss_history[-1], 5) if loss_history else None,
                        "initial_lm_loss": round(lm_loss_history[0], 5) if lm_loss_history else None,
                        "final_lm_loss": round(lm_loss_history[-1], 5) if lm_loss_history else None,
                        "final_per_loop_losses": last_per_loop,
                        "final_engram_gate_mean": last_engram_gate,
                    }
                finally:
                    if ckpt_ctx is not None:
                        ckpt_ctx.__exit__(None, None, None)

                del model_4b, opt_4b, sched_4b, loader_4b
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _barrier(is_distributed)

        # Persist trained Stage 2 weights immediately before long-context verification sweeps
        raw_model.eval()
        raw_model.config.csa2_mode = "sparse"
        should_save_stage2 = not (
            resume_phase == "complete" and load_path.resolve() == args.output_checkpoint.resolve()
        )
        if should_save_stage2:
            if rank == 0:
                save_resumable_checkpoint(
                    args.output_checkpoint,
                    raw_model,
                    optimizer=None,
                    scheduler=None,
                    loader=None,
                    global_step=args.sparse_steps,
                    extra_meta={
                        "stage": "stage2_csa2_sparse",
                        "phase": "complete",
                        "config": raw_model.config.to_dict(),
                        "fp8_enabled": raw_model.fp8_enabled,
                        "dense_val_2k": dense_val_2k,
                        "dense_val_8k": dense_val_8k,
                        "pre_warmup_idx": pre_warmup_idx,
                        "phase4a_metrics": phase4a_metrics,
                        "phase4b_metrics": phase4b_metrics,
                    },
                )
                _log(rank, f"\nSaved Stage 2 checkpoint (post-Phase 4B) -> {args.output_checkpoint}")
            _barrier(is_distributed)

        # --- Quantitative Verification ---
        _log(rank, f"\n[Verify 1/3] Measuring CSA2 Global KV Cache Memory at R={raw_model.config.num_loops}, L={args.sparse_seq_len}...")
        kv_mem_metrics: Dict[str, Any] = {}
        if rank == 0:
            kv_mem_metrics = verify_csa2_kv_cache_memory(raw_model, seq_len=args.sparse_seq_len, device=device)
            _log(rank, f"  CSA2 KV Memory: {kv_mem_metrics}")
        _barrier(is_distributed)

        _log(rank, "\n[Verify 2/3] Evaluating Sparse Stage 2 Validation Perplexity (L=2048 & L=8192)...")
        sparse_val_2k = evaluate_pretrain_perplexity(
            raw_model,
            val_shard,
            csa2_mode="sparse",
            seq_len=args.warmup_seq_len,
            micro_batch=args.warmup_micro_batch,
            num_batches=args.eval_batches_2k,
            rank=rank,
            world_size=world_size,
            device=device,
            is_distributed=is_distributed,
        )
        sparse_val_8k = evaluate_pretrain_perplexity(
            raw_model,
            val_shard,
            csa2_mode="sparse",
            seq_len=args.sparse_seq_len,
            micro_batch=1,
            num_batches=args.eval_batches_8k,
            rank=rank,
            world_size=world_size,
            device=device,
            is_distributed=is_distributed,
        )
        _log(
            rank,
            f"  Sparse Stage 2 PPL: L={args.warmup_seq_len} -> {sparse_val_2k['lm_ppl']} "
            f"(vs dense {dense_val_2k['lm_ppl']}), "
            f"L={args.sparse_seq_len} -> {sparse_val_8k['lm_ppl']} (vs dense {dense_val_8k['lm_ppl']})",
        )

        _log(rank, "\n[Verify 2.2/3] Evaluating post-Phase-4B CSA2Indexer KL & Recall@K...")
        post_4b_idx = evaluate_indexer_kl_and_recall(
            raw_model,
            val_shard,
            seq_len=args.warmup_seq_len,
            micro_batch=args.warmup_micro_batch,
            num_batches=args.warmup_eval_batches,
            rank=rank,
            world_size=world_size,
            device=device,
            is_distributed=is_distributed,
        )
        _log(rank, f"  Post-Phase-4B Indexer: {post_4b_idx}")

        _log(rank, "\n[Verify 2.5/3] Measuring Cross-Loop Top-K Indexer Jaccard Overlap...")
        cross_loop_jaccard_metrics: Dict[str, Any] = {}
        if rank == 0:
            avail_val_tokens = int(val_shard.stat().st_size // 4)
            jaccard_seq_len = min(args.sparse_seq_len, avail_val_tokens)
            jaccard_loader = DeterministicMemmapLoader(
                [val_shard],
                micro_batch=1,
                seq_len=jaccard_seq_len,
                rank=0,
                world_size=1,
                device=device,
            )
            cross_loop_jaccard_metrics = _measure_cross_loop_topk_jaccard(
                raw_model,
                jaccard_loader,
                device=device,
                seq_len=jaccard_seq_len,
                num_batches=2,
            )
            _log(rank, f"  Cross-Loop Top-K Jaccard: {cross_loop_jaccard_metrics}")
        _barrier(is_distributed)

        niah_metrics: Dict[str, Any] = {"skipped": bool(args.skip_niah)}
        if not args.skip_niah:
            _log(
                rank,
                f"\n[Verify 3/3] Running Multi-Depth NIAH Passkey Retrieval across {world_size} rank(s) "
                f"at lengths={args.niah_lengths}, depths={args.niah_depths}...",
            )
            niah_metrics = evaluate_niah(
                raw_model,
                model_id=args.model_id,
                lengths=args.niah_lengths,
                depths=args.niah_depths,
                device=device,
                rank=rank,
                world_size=world_size,
                is_distributed=is_distributed,
            )
            _log(rank, f"  NIAH Summary: by_length={niah_metrics['by_length']}")
            _barrier(is_distributed)

        if rank == 0:
            report = {
                "config": {
                    "model_id": args.model_id,
                    "world_size": world_size,
                    "fp8_enabled": bool(raw_model.fp8_enabled),
                    "fp8_format": args.fp8_format if raw_model.fp8_enabled else None,
                    "grad_checkpoint": bool(args.grad_checkpoint),
                    "model_config": raw_model.config.to_dict(),
                    "stage1_source": ckpt_meta.get("source"),
                },
                "phase4a_indexer_warmup": phase4a_metrics,
                "phase4b_sparse_training": phase4b_metrics,
                "post_phase4b_indexer": post_4b_idx,
                "kv_cache_compression": kv_mem_metrics,
                "cross_loop_topk_jaccard": cross_loop_jaccard_metrics,
                "validation_perplexity": {
                    "dense_stage1_2k": dense_val_2k,
                    "dense_stage1_8k": dense_val_8k,
                    "sparse_stage2_2k": sparse_val_2k,
                    "sparse_stage2_8k": sparse_val_8k,
                    "ppl_delta_2k": round(sparse_val_2k["lm_ppl"] - dense_val_2k["lm_ppl"], 4),
                    "ppl_delta_8k": round(sparse_val_8k["lm_ppl"] - dense_val_8k["lm_ppl"], 4),
                },
                "niah_evaluation": niah_metrics,
                "output_checkpoint": str(args.output_checkpoint),
            }
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            args.output_checkpoint.with_name(f".{args.output_checkpoint.stem}.DONE").write_text(
                f"stage2 complete step={args.sparse_steps}\n", encoding="utf-8"
            )
            _log(rank, f"\nSaved Stage 2 checkpoint -> {args.output_checkpoint}")
            _log(rank, f"Saved Milestone 4 metrics -> {args.output_json}")
            _log(rank, "MILESTONE 4 (STAGE 2 CSA2) COMPLETED SUCCESSFULLY.")

        clean_exit = True
        return 0
    finally:
        if clean_exit and is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
