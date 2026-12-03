"""Milestone 5 (Stage 3 FP4 KV QAT + WSD Cooldown + Triton FP4 Kernel Check + Packed SFT):
1. Step 5.1: Triton FP4 (E2M1 + E4M3 group scales) pack/unpack numerical & bandwidth verification on H200.
2. Step 5.2 (Phase 5A): Load Stage 2 checkpoint, enable `csa2_mode="sparse_fp4"`, and run WSD cooldown on
   `sft_train_shard_0000.bin` (`lr -> 0.1 * lr`).
3. Step 5.3 (Phase 5B): Post-training SFT using `PackedSFTLoader` with explicit prompt-token loss masking
   (`labels == -100`) and 4D document-boundary isolation masks (`attn_mask_4d` + reset `position_ids`).
4. Quantitative verification:
   - SFT validation loss/PPL before vs after SFT (`sft_val_shard_0000.bin`).
   - `sparse_fp4` vs `sparse` BF16 KV validation PPL comparison.
   - End-to-end packed Triton FP4 KV inference check (`max_abs_diff == 0.0` vs fake-quant STE) + CDF early
     exit (`q_threshold=0.7` vs `1.0`) logging average loops executed, latency, and logits agreement.

Supports single-GPU or `torchrun` DDP multi-GPU execution with Hopper FP8 blockwise scaling and SIGTERM preemption.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

# Configure Hopper FP8 env before importing Transformer Engine anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import looped_qwen3.layers as _layers_mod  # noqa: E402
from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.checkpoint import GracefulKiller, save_resumable_checkpoint  # noqa: E402
from looped_qwen3.csa2 import (  # noqa: E402
    CSA2LoopCache,
    enable_csa2_indexers,
    fp4_e2m1_fake_quant_ste,
)
from looped_qwen3.data import (  # noqa: E402
    QWEN3_EOS_TOKEN_ID,
    QWEN3_VOCAB_SIZE,
    DeterministicMemmapLoader,
    PackedMultiTurnChatSFTLoader,
    PackedSFTLoader,
)
from looped_qwen3.fp4_kernel import (  # noqa: E402
    pack_fp4_e2m1,
    unpack_fp4_e2m1_torch,
    unpack_fp4_e2m1_triton,
)
from looped_qwen3.fp8 import configure_hopper_fp8_env  # noqa: E402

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
    if isinstance(kwargs.get("loop_loss_weights"), list):
        kwargs["loop_loss_weights"] = tuple(float(w) for w in kwargs["loop_loss_weights"])

    if "core.0.self_attn.csa2_indexer.q_idx_proj.weight" in clean_sd:
        kwargs.setdefault(
            "csa2_indexer_dim",
            int(clean_sd["core.0.self_attn.csa2_indexer.q_idx_proj.weight"].shape[0]),
        )
    if any(".csa2_indexer.extra_q_idx_projs." in k for k in clean_sd):
        kwargs.setdefault("csa2_per_loop_q_idx", True)
    if any(".self_attn.local_kv_gate" in k for k in clean_sd):
        kwargs.setdefault("csa2_refresh_local_kv", True)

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
    enable_indexers: bool = True,
) -> Tuple[Qwen3LoopedCSAEngram, Dict[str, Any]]:
    """Load Stage 2 or resumed Stage 3 checkpoint cleanly across BF16 / TE FP8 `._extra_state` boundaries."""
    overrides = dict(config_overrides or {})
    ckpt_meta: Dict[str, Any] = {}

    if is_distributed and rank != 0:
        _barrier(is_distributed)

    hf_config = None
    if not init_from_config:
        try:
            from transformers import AutoConfig

            hf_config = AutoConfig.from_pretrained(model_id)
        except Exception:
            hf_config = None

    if ckpt_path is not None and ckpt_path.exists():
        raw_ckpt: Dict[str, Any] = {}
        st_file: Optional[Path] = None
        cfg_file: Optional[Path] = None
        if ckpt_path.is_dir():
            cand = ckpt_path / "model.safetensors"
            if cand.exists():
                st_file = cand
                cfg_file = ckpt_path / "config.json"
        elif ckpt_path.suffix == ".safetensors":
            st_file = ckpt_path
            cfg_file = ckpt_path.parent / "config.json"

        if st_file is not None:
            from safetensors.torch import load_file as safetensors_load_file

            raw_sd = safetensors_load_file(str(st_file), device="cpu")
            extra_meta_loaded: Dict[str, Any] = {}
            if cfg_file is not None and cfg_file.exists():
                extra_meta_loaded["config"] = json.loads(cfg_file.read_text(encoding="utf-8"))
            ckpt_meta = {"global_step": 0, "extra_meta": extra_meta_loaded}
            raw_ckpt = {"config": extra_meta_loaded.get("config")}
        else:
            raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
                raw_sd = raw_ckpt["model_state_dict"]
                ckpt_meta = {
                    "global_step": int(raw_ckpt.get("global_step", 0)),
                    "extra_meta": raw_ckpt.get("extra_meta") or {},
                    "optimizer_state_dict": raw_ckpt.get("optimizer_state_dict"),
                    "scheduler_state_dict": raw_ckpt.get("scheduler_state_dict"),
                    "loader_state_dict": raw_ckpt.get("loader_state_dict"),
                }
            elif isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
                raw_sd = raw_ckpt["state_dict"]
                ckpt_meta = {"global_step": int(raw_ckpt.get("global_step", 0)), "extra_meta": {}}
            elif isinstance(raw_ckpt, dict):
                raw_sd = raw_ckpt
                ckpt_meta = {"global_step": 0, "extra_meta": {}}
            else:
                raise TypeError(f"Unsupported checkpoint format at {ckpt_path}: {type(raw_ckpt)}")

        stripped_sd: Dict[str, torch.Tensor] = {}
        te_extra_count = 0
        for key, val in raw_sd.items():
            norm_key = key[len("module.") :] if key.startswith("module.") else key
            norm_key = norm_key.replace("._orig_mod.", ".")
            if norm_key.endswith("._extra_state"):
                te_extra_count += 1
                continue
            stripped_sd[norm_key] = val

        extra_cfg = (ckpt_meta.get("extra_meta") or {}).get("config") or raw_ckpt.get("config")
        config = _infer_config_from_state_dict(stripped_sd, extra_cfg, hf_config, overrides)

        model = Qwen3LoopedCSAEngram(config).to(dtype=torch.bfloat16)
        model.alpha_mix.data = model.alpha_mix.data.float()
        model.rotary_emb.inv_freq = model.rotary_emb.inv_freq.float()

        has_indexers = any(".self_attn.csa2_indexer." in k for k in stripped_sd)
        if has_indexers:
            enable_csa2_indexers(model)

        if config.tie_word_embeddings and "lm_head.weight" not in stripped_sd and "embed_tokens.weight" in stripped_sd:
            stripped_sd["lm_head.weight"] = stripped_sd["embed_tokens.weight"]

        incompatible = model.load_state_dict(stripped_sd, strict=False)
        model.tie_weights()

        depth_v2_substrings = (
            ".extra_input_layernorms.",
            ".extra_post_attention_layernorms.",
            ".loop_res_scale_attn",
            ".loop_res_scale_mlp",
            "_loop_lora.",
            ".local_kv_gate",
            ".extra_q_idx_projs.",
        )
        missing_depth_v2 = [k for k in incompatible.missing_keys if any(s in k for s in depth_v2_substrings)]
        if missing_depth_v2:
            copied_norms = 0
            if any((".extra_input_layernorms." in k or ".extra_post_attention_layernorms." in k) for k in missing_depth_v2):
                copied_norms = model.init_depth_v2_from_loop0()
            copied_q_idx = 0
            if any(".extra_q_idx_projs." in k for k in missing_depth_v2):
                for layer in model.core:
                    idxr = layer.self_attn.csa2_indexer
                    if idxr is not None and hasattr(idxr, "init_extra_q_idx_from_loop0"):
                        copied_q_idx += idxr.init_extra_q_idx_from_loop0()
            if rank == 0:
                print(
                    f"[Depth-V2 Fork] Initialized {len(missing_depth_v2)} new Depth-V2 params "
                    f"(copied {copied_norms} Loop-0 RMSNorms, {copied_q_idx} per-loop q_idx_projs; "
                    f"LoRA B=0, local_kv_gate=0 -> exact Step-0 parity).",
                    flush=True,
                )

        unexpected = list(incompatible.unexpected_keys)
        unexpected_missing = [
            k
            for k in incompatible.missing_keys
            if not (has_indexers is False and ".self_attn.csa2_indexer." in k)
            and not any(s in k for s in depth_v2_substrings)
        ]
        if unexpected or unexpected_missing:
            raise RuntimeError(
                f"Checkpoint {ckpt_path} key mismatch! missing={unexpected_missing}, unexpected={unexpected}"
            )

        model = model.to(device=device)
        ckpt_meta["source"] = f"checkpoint:{ckpt_path}"
        ckpt_meta["stripped_te_extra_keys"] = te_extra_count
        ckpt_meta["had_indexers"] = has_indexers
        del raw_ckpt, raw_sd, stripped_sd
    elif init_from_config:
        cfg_kwargs = {k: v for k, v in overrides.items() if v is not None}
        cfg_kwargs.setdefault("num_loops", 3)
        cfg_kwargs.setdefault("engram_enabled", True)
        cfg_kwargs.setdefault("engram_zero_init", True)
        cfg_kwargs.setdefault("csa2_mode", "sparse_fp4")
        config = Qwen3LoopedCSAEngramConfig(**cfg_kwargs)
        model = Qwen3LoopedCSAEngram(config).to(device=device, dtype=torch.bfloat16)
        model.alpha_mix.data = model.alpha_mix.data.float()
        model.rotary_emb.inv_freq = model.rotary_emb.inv_freq.float()
        ckpt_meta = {"global_step": 0, "extra_meta": {}, "source": "init_from_config", "had_indexers": False}
    elif init_from_pretrained:
        pretrain_kwargs = {k: v for k, v in overrides.items() if v is not None}
        pretrain_kwargs.setdefault("num_loops", 3)
        pretrain_kwargs.setdefault("engram_enabled", True)
        pretrain_kwargs.setdefault("engram_zero_init", True)
        pretrain_kwargs.setdefault("csa2_mode", "sparse_fp4")
        model = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device=device,
            build_canonical_vocab=True,
            **pretrain_kwargs,
        )
        ckpt_meta = {"global_step": 0, "extra_meta": {}, "source": f"pretrained:{model_id}", "had_indexers": False}
    else:
        raise FileNotFoundError(
            f"Stage 2 checkpoint not found at {ckpt_path}. "
            "Provide `--stage2-checkpoint <path>` or pass `--init-from-pretrained` for standalone testing."
        )

    if is_distributed and rank == 0:
        _barrier(is_distributed)

    if enable_indexers:
        enable_csa2_indexers(model)
        for layer in model.core:
            idxr = layer.self_attn.csa2_indexer
            assert idxr is not None
            idxr.top_k = model.config.csa2_top_k
            idxr.local_window = model.config.csa2_local_window

    if use_fp8:
        replaced = model.enable_fp8_core(fp8_format=fp8_format)
        ckpt_meta["fp8_core_replaced"] = replaced
    else:
        ckpt_meta["fp8_core_replaced"] = 0

    return model, ckpt_meta


def _open_sft_loader(
    shard_bin_path: Path,
    meta_json_path: Path,
    *,
    micro_batch: int,
    seq_len: int,
    pad_token_id: int,
    rank: int,
    world_size: int,
    device: torch.device,
) -> Any:
    """Open `PackedMultiTurnChatSFTLoader` when `.loss_mask.bin` + `.doc_boundaries.json` exist, else `PackedSFTLoader`."""
    loss_mask_p = shard_bin_path.with_suffix(".loss_mask.bin")
    doc_bounds_p = shard_bin_path.with_suffix(".doc_boundaries.json")
    if loss_mask_p.exists():
        if not doc_bounds_p.exists():
            raise FileNotFoundError(
                f"Found {loss_mask_p} but missing {doc_bounds_p}! "
                "Refusing to silently fall back to single-turn PackedSFTLoader and ignore multi-turn loss_mask."
            )
        if rank == 0:
            print(f"  [SFT Loader] Using PackedMultiTurnChatSFTLoader on {shard_bin_path.name} (+ loss_mask.bin)", flush=True)
        return PackedMultiTurnChatSFTLoader(
            shard_bin_path=shard_bin_path,
            loss_mask_bin_path=loss_mask_p,
            doc_boundaries_json_path=doc_bounds_p,
            micro_batch=micro_batch,
            seq_len=seq_len,
            pad_token_id=pad_token_id,
            rank=rank,
            world_size=world_size,
            device=device,
        )
    if rank == 0:
        print(f"  [SFT Loader] Using single-turn PackedSFTLoader on {shard_bin_path.name}", flush=True)
    return PackedSFTLoader(
        shard_bin_path=shard_bin_path,
        meta_json_path=meta_json_path,
        micro_batch=micro_batch,
        seq_len=seq_len,
        pad_token_id=pad_token_id,
        rank=rank,
        world_size=world_size,
        device=device,
    )


def _resolve_sft_and_val_files(
    sft_shards_dir: Path,
    pretrain_shards_dir: Path,
    synthetic_fallback: bool,
    seq_len: int,
) -> Tuple[Path, Path, Path, Path, Optional[Path]]:
    """Locate SFT train/val `.bin` + `.meta.json` and optional pretrain `val_shard_0000.bin`."""
    manifest_path = sft_shards_dir / "manifest.json"
    sft_train_bin: Optional[Path] = None
    sft_train_meta: Optional[Path] = None
    sft_val_bin: Optional[Path] = None
    sft_val_meta: Optional[Path] = None
    pretrain_val_bin: Optional[Path] = None

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("sft_train_shards"):
            e = manifest["sft_train_shards"][0]
            sft_train_bin = sft_shards_dir / e["filename"]
            sft_train_meta = sft_shards_dir / e["meta_filename"]
        if manifest.get("sft_val_shards"):
            e = manifest["sft_val_shards"][0]
            sft_val_bin = sft_shards_dir / e["filename"]
            sft_val_meta = sft_shards_dir / e["meta_filename"]
        if manifest.get("val_shards"):
            pretrain_val_bin = sft_shards_dir / manifest["val_shards"][0]["filename"]

    sft_train_bin = sft_train_bin or (sft_shards_dir / "sft_train_shard_0000.bin")
    sft_train_meta = sft_train_meta or (sft_shards_dir / "sft_train_shard_0000.meta.json")
    sft_val_bin = sft_val_bin or (sft_shards_dir / "sft_val_shard_0000.bin")
    sft_val_meta = sft_val_meta or (sft_shards_dir / "sft_val_shard_0000.meta.json")

    pt_manifest_path = pretrain_shards_dir / "manifest.json"
    if pt_manifest_path.exists():
        with open(pt_manifest_path, "r", encoding="utf-8") as f:
            pt_manifest = json.load(f)
        if pt_manifest.get("val_shards"):
            cand_pt_val = pretrain_shards_dir / pt_manifest["val_shards"][0]["filename"]
            if cand_pt_val.exists():
                pretrain_val_bin = cand_pt_val
    if (pretrain_val_bin is None or not pretrain_val_bin.exists()) and (pretrain_shards_dir / "val_shard_0000.bin").exists():
        pretrain_val_bin = pretrain_shards_dir / "val_shard_0000.bin"

    if all(p.exists() for p in (sft_train_bin, sft_train_meta, sft_val_bin, sft_val_meta)):
        if pretrain_val_bin is not None and not pretrain_val_bin.exists():
            pretrain_val_bin = None
        return sft_train_bin, sft_train_meta, sft_val_bin, sft_val_meta, pretrain_val_bin

    if not synthetic_fallback:
        raise FileNotFoundError(
            f"Missing packed SFT shards in {sft_shards_dir} "
            "(expected sft_train_shard_0000.bin/.meta.json and sft_val_shard_0000.bin/.meta.json). "
            "Run Milestone 1 or Chat/Reasoning CPU packer first or pass `--synthetic-fallback`."
        )

    synth_dir = sft_shards_dir / "_synthetic_stage3"
    synth_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    def _write_synth_sft(bin_p: Path, meta_p: Path, num_docs: int) -> None:
        if bin_p.exists() and meta_p.exists():
            return
        toks: List[int] = []
        meta: List[List[int]] = []
        cursor = 0
        for d in range(num_docs):
            p_len = 64 + (d % 4) * 32
            r_len = 96 + (d % 5) * 48
            d_len = min(seq_len - 16, p_len + r_len)
            doc = rng.integers(0, QWEN3_VOCAB_SIZE - 1, size=d_len, dtype=np.uint32)
            doc[-1] = QWEN3_EOS_TOKEN_ID
            toks.extend(doc.tolist())
            meta.append([cursor, p_len, d_len])
            cursor += d_len
        np.asarray(toks, dtype="<u4").tofile(bin_p)
        meta_p.write_text(json.dumps(meta), encoding="utf-8")

    s_tr_bin = synth_dir / "sft_train_shard_0000.bin"
    s_tr_meta = synth_dir / "sft_train_shard_0000.meta.json"
    s_va_bin = synth_dir / "sft_val_shard_0000.bin"
    s_va_meta = synth_dir / "sft_val_shard_0000.meta.json"
    s_pt_val = synth_dir / "val_shard_0000.bin"
    _write_synth_sft(s_tr_bin, s_tr_meta, num_docs=128)
    _write_synth_sft(s_va_bin, s_va_meta, num_docs=32)
    if not s_pt_val.exists():
        rng.integers(0, QWEN3_VOCAB_SIZE, size=max(32768, 4 * seq_len), dtype=np.uint32).tofile(s_pt_val)
    return s_tr_bin, s_tr_meta, s_va_bin, s_va_meta, s_pt_val


_SPECIAL_TOKEN_SYMMETRY_IDS: Tuple[int, ...] = (151644, 151645, 151657, 151658, 151667, 151668)
_SPECIAL_TOKEN_ROW_SLICE: Tuple[int, int] = (151643, 151669)  # inclusive 151643..151668
_DEPTH_V2_KEY_SUBSTRINGS: Tuple[str, ...] = (
    ".extra_input_layernorms.",
    ".extra_post_attention_layernorms.",
    ".loop_res_scale_attn",
    ".loop_res_scale_mlp",
    "_loop_lora.",
    ".local_kv_gate",
    ".extra_q_idx_projs.",
)


def _is_depth_v2_param(name: str) -> bool:
    return any(s in name for s in _DEPTH_V2_KEY_SUBSTRINGS)


@torch.no_grad()
def _inspect_depth_v2_params(model: Qwen3LoopedCSAEngram) -> Dict[str, Any]:
    """Summarize Depth-V2 parameter movement (LoRA B norms, extra RMSNorm drift from Loop 0, residual scales)."""
    lora_b_norms: List[float] = []
    lora_a_norms: List[float] = []
    extra_norm_diffs: List[float] = []
    res_attn_vals: List[List[float]] = []
    res_mlp_vals: List[List[float]] = []

    for layer in model.core:
        if getattr(layer, "extra_input_layernorms", None) is not None:
            w0 = layer.input_layernorm.weight.detach().float()
            for en in layer.extra_input_layernorms:  # type: ignore[union-attr]
                extra_norm_diffs.append(float((en.weight.detach().float() - w0).norm().item()))
        if getattr(layer, "extra_post_attention_layernorms", None) is not None:
            w0 = layer.post_attention_layernorm.weight.detach().float()
            for en in layer.extra_post_attention_layernorms:  # type: ignore[union-attr]
                extra_norm_diffs.append(float((en.weight.detach().float() - w0).norm().item()))
        if getattr(layer, "loop_res_scale_attn", None) is not None:
            res_attn_vals.append(layer.loop_res_scale_attn.detach().float().tolist())
        if getattr(layer, "loop_res_scale_mlp", None) is not None:
            res_mlp_vals.append(layer.loop_res_scale_mlp.detach().float().tolist())

        for mod in (
            getattr(layer.self_attn, "q_loop_lora", None),
            getattr(layer.self_attn, "o_loop_lora", None),
            getattr(layer.mlp, "gate_loop_lora", None),
            getattr(layer.mlp, "up_loop_lora", None),
            getattr(layer.mlp, "down_loop_lora", None),
        ):
            if mod is not None:
                lora_a_norms.append(float(mod.lora_a.detach().float().norm().item()))
                lora_b_norms.append(float(mod.lora_b.detach().float().norm().item()))

    res_attn_mean = (
        [round(sum(row[i] for row in res_attn_vals) / len(res_attn_vals), 4) for i in range(len(res_attn_vals[0]))]
        if res_attn_vals
        else None
    )
    res_mlp_mean = (
        [round(sum(row[i] for row in res_mlp_vals) / len(res_mlp_vals), 4) for i in range(len(res_mlp_vals[0]))]
        if res_mlp_vals
        else None
    )
    return {
        "has_depth_v2": bool(lora_b_norms or extra_norm_diffs or res_attn_vals),
        "lora_b_mean_norm": round(sum(lora_b_norms) / len(lora_b_norms), 5) if lora_b_norms else 0.0,
        "lora_b_max_norm": round(max(lora_b_norms), 5) if lora_b_norms else 0.0,
        "lora_a_mean_norm": round(sum(lora_a_norms) / len(lora_a_norms), 5) if lora_a_norms else 0.0,
        "extra_norm_l2_diff_from_loop0_mean": (
            round(sum(extra_norm_diffs) / len(extra_norm_diffs), 5) if extra_norm_diffs else 0.0
        ),
        "loop_res_scale_attn_mean": res_attn_mean,
        "loop_res_scale_mlp_mean": res_mlp_mean,
        "alpha_mix_sigmoid": round(float(torch.sigmoid(model.alpha_mix).item()), 5),
    }


def _inspect_special_token_embeddings(model: Qwen3LoopedCSAEngram) -> Dict[str, Any]:
    """Measure norms & pairwise cosine similarities of Qwen3 ChatML/reasoning/tool special tokens."""
    emb = model.embed_tokens.weight.detach()
    vocab_n = int(emb.shape[0])
    named_ids = [
        ("eot", 151643),
        ("im_start", 151644),
        ("im_end", 151645),
        ("tool_call", 151657),
        ("end_tool_call", 151658),
        ("think", 151667),
        ("end_think", 151668),
    ]
    if vocab_n <= 151668:
        return {"skipped": f"vocab_size={vocab_n} <= 151668"}

    vecs = {nm: emb[tid].float() for nm, tid in named_ids}
    norms = {nm: round(float(v.norm().item()), 5) for nm, v in vecs.items()}

    def _cos(a: str, b: str) -> float:
        return round(float(F.cosine_similarity(vecs[a].unsqueeze(0), vecs[b].unsqueeze(0), dim=-1).item()), 4)

    return {
        "norms": norms,
        "cos_im_start_vs_im_end": _cos("im_start", "im_end"),
        "cos_im_end_vs_end_think": _cos("im_end", "end_think"),
        "cos_think_vs_end_think": _cos("think", "end_think"),
        "cos_tool_call_vs_end_tool_call": _cos("tool_call", "end_tool_call"),
        "cos_eot_vs_im_end": _cos("eot", "im_end"),
    }


def _break_special_token_symmetry(
    model: Qwen3LoopedCSAEngram,
    *,
    seed: int = 151645,
    mix_orth: float = 0.5,
    min_target_norm: float = 0.37,
) -> Dict[str, Any]:
    """Break Qwen3-0.6B-Base identical special-token collapse on rows (151644, 151645, 151657, 151658, 151667, 151668).

    Also restores norm to at least `min_target_norm` (~0.37, matching Qwen3-0.6B-Base healthy vocab norm)
    in case unseen special tokens shrank during long CPT via tied `lm_head` negative softmax gradients.
    Leaves regular vocab rows `0..151642` and `<|endoftext|>` (`151643`) bit-identical.
    Deterministic across DDP ranks via CPU generator seeded with `seed`.
    """
    emb = model.embed_tokens.weight
    if emb.shape[0] <= max(_SPECIAL_TOKEN_SYMMETRY_IDS):
        return {"skipped": f"vocab_size={emb.shape[0]} too small"}

    before = _inspect_special_token_embeddings(model)
    n_toks = len(_SPECIAL_TOKEN_SYMMETRY_IDS)
    dim = int(emb.shape[1])

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rand_mat = torch.randn((n_toks, dim), generator=gen, dtype=torch.float32)
    # Orthonormalize the 6 directions via QR on transpose so all pairwise dot products are 0
    q_mat, _ = torch.linalg.qr(rand_mat.T, mode="reduced")  # [dim, n_toks]
    orth_dirs = q_mat.T.to(device=emb.device, dtype=torch.float32)  # [n_toks, dim], unit norm

    with torch.no_grad():
        for i, tid in enumerate(_SPECIAL_TOKEN_SYMMETRY_IDS):
            orig = emb.data[tid].float()
            orig_norm = orig.norm().clamp_min(1e-6)
            target_norm = torch.clamp(orig_norm, min=float(min_target_norm))
            base_dir = orig / orig_norm
            # Remove component along base_dir from orth_dirs[i] for clean separation
            o_dir = orth_dirs[i] - (orth_dirs[i] * base_dir).sum() * base_dir
            o_dir = o_dir / o_dir.norm().clamp_min(1e-6)
            mixed = (1.0 - float(mix_orth)) * base_dir + float(mix_orth) * o_dir
            mixed = mixed / mixed.norm().clamp_min(1e-6) * target_norm
            emb.data[tid].copy_(mixed.to(dtype=emb.dtype))
        model.tie_weights()

    after = _inspect_special_token_embeddings(model)
    return {
        "before": before,
        "after": after,
        "token_ids": list(_SPECIAL_TOKEN_SYMMETRY_IDS),
        "mix_orth": mix_orth,
        "min_target_norm": float(min_target_norm),
    }


class FP32MasterAdamW:
    """Mixed-precision FP32-master AdamW wrapper for BF16 models with exact special-token LR scaling.

    - Keeps forward/backward/DDP/`torch.compile` strictly in BF16 (zero throughput penalty).
    - Maintains FP32 master weights so small SFT/RL updates (`1e-6..3e-5`) NEVER underflow BF16 ULP.
    - Applies `special_token_lr_mult` strictly to the actual post-AdamW delta of `embed_tokens` rows
      `151643..151668` (avoiding AdamW's `m / sqrt(v)` scale invariance), while regular vocab rows
      `0..151642` stay at the exact backbone LR with `weight_decay=0.0`.
    """

    def __init__(
        self,
        params_with_names: Sequence[Tuple[str, nn.Parameter]],
        *,
        lr: float,
        weight_decay: float,
        device: torch.device,
        special_token_lr_mult: float = 1.0,
        special_token_slice: Tuple[int, int] = _SPECIAL_TOKEN_ROW_SLICE,
        depth_v2_lr_mult: float = 1.0,
    ) -> None:
        self.special_token_lr_mult = float(special_token_lr_mult)
        self.special_token_slice = (int(special_token_slice[0]), int(special_token_slice[1]))
        self.depth_v2_lr_mult = float(depth_v2_lr_mult)
        self.bf16_params: List[nn.Parameter] = []
        self.fp32_params: List[nn.Parameter] = []
        self.param_names: List[str] = []
        self._embed_fp32_param: Optional[nn.Parameter] = None

        decay_fp32: List[nn.Parameter] = []
        no_decay_fp32: List[nn.Parameter] = []
        dv2_decay_fp32: List[nn.Parameter] = []
        dv2_no_decay_fp32: List[nn.Parameter] = []
        seen_ids: set[int] = set()

        for name, p in params_with_names:
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            fp32_p = nn.Parameter(p.detach().float().clone())
            self.bf16_params.append(p)
            self.fp32_params.append(fp32_p)
            self.param_names.append(name)

            is_emb = "embed_tokens" in name or "lm_head" in name
            if is_emb and self._embed_fp32_param is None:
                self._embed_fp32_param = fp32_p

            is_no_decay = (
                p.ndim < 2
                or name.endswith(".bias")
                or "norm" in name
                or name == "alpha_mix"
                or "loop_res_scale" in name
                or "local_kv_gate" in name
                or is_emb
            )
            is_dv2 = (self.depth_v2_lr_mult != 1.0) and _is_depth_v2_param(name)
            if is_dv2:
                if is_no_decay:
                    dv2_no_decay_fp32.append(fp32_p)
                else:
                    dv2_decay_fp32.append(fp32_p)
            else:
                if is_no_decay:
                    no_decay_fp32.append(fp32_p)
                else:
                    decay_fp32.append(fp32_p)

        groups: List[Dict[str, Any]] = []
        if decay_fp32:
            groups.append({"params": decay_fp32, "lr": lr, "weight_decay": weight_decay, "group_name": "backbone_decay"})
        if no_decay_fp32:
            groups.append({"params": no_decay_fp32, "lr": lr, "weight_decay": 0.0, "group_name": "backbone_no_decay"})
        if dv2_decay_fp32:
            groups.append(
                {
                    "params": dv2_decay_fp32,
                    "lr": lr * self.depth_v2_lr_mult,
                    "weight_decay": weight_decay,
                    "group_name": "depth_v2_decay",
                }
            )
        if dv2_no_decay_fp32:
            groups.append(
                {
                    "params": dv2_no_decay_fp32,
                    "lr": lr * self.depth_v2_lr_mult,
                    "weight_decay": 0.0,
                    "group_name": "depth_v2_no_decay",
                }
            )
        self.depth_v2_param_count = sum(p.numel() for p in dv2_decay_fp32) + sum(p.numel() for p in dv2_no_decay_fp32)

        kwargs: Dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95)}
        opt: Optional[torch.optim.Optimizer] = None
        if device.type == "cuda":
            try:
                opt = torch.optim.AdamW(groups, fused=True, **kwargs)
            except Exception:
                opt = None
        self.opt: torch.optim.Optimizer = opt if opt is not None else torch.optim.AdamW(groups, **kwargs)

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        return self.opt.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.bf16_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.opt.zero_grad(set_to_none=set_to_none)

    def copy_grads_and_clip(self, max_norm: float) -> float:
        for bp, fp in zip(self.bf16_params, self.fp32_params):
            if bp.grad is not None:
                fp.grad = bp.grad.detach().float()
            else:
                fp.grad = None
        return float(torch.nn.utils.clip_grad_norm_(self.fp32_params, max_norm).item())

    @torch.no_grad()
    def step(self) -> None:
        s0, s1 = self.special_token_slice
        scale_special = (
            self.special_token_lr_mult != 1.0
            and self._embed_fp32_param is not None
            and self._embed_fp32_param.shape[0] >= s1
        )
        prev_spec = self._embed_fp32_param.data[s0:s1].clone() if scale_special else None  # type: ignore[union-attr]

        self.opt.step()

        if scale_special and prev_spec is not None and self._embed_fp32_param is not None:
            delta = self._embed_fp32_param.data[s0:s1] - prev_spec
            self._embed_fp32_param.data[s0:s1].copy_(prev_spec + self.special_token_lr_mult * delta)

        for bp, fp in zip(self.bf16_params, self.fp32_params):
            bp.data.copy_(fp.data.to(dtype=bp.dtype))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "is_fp32_master_wrapper": True,
            "adamw": self.opt.state_dict(),
            "fp32_masters": [p.detach().cpu() for p in self.fp32_params],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if isinstance(state, dict) and state.get("is_fp32_master_wrapper"):
            self.opt.load_state_dict(state["adamw"])
            saved_masters = state.get("fp32_masters") or []
            if len(saved_masters) == len(self.fp32_params):
                with torch.no_grad():
                    for bp, fp, sm in zip(self.bf16_params, self.fp32_params, saved_masters):
                        fp.data.copy_(sm.to(device=fp.device, dtype=torch.float32))
                        bp.data.copy_(fp.data.to(dtype=bp.dtype))
        else:
            self.opt.load_state_dict(state)


@torch.no_grad()
def _run_post_sft_stop_token_gate(
    model: Qwen3LoopedCSAEngram,
    *,
    model_id: str,
    check_tool_call_sep: bool,
    device: torch.device,
    csa2_mode: str = "sparse_fp4",
) -> Dict[str, Any]:
    """Verify post-SFT special-token separation AND clean `<|im_end|>` (151645) termination."""
    from transformers import AutoTokenizer

    emb_stats = _inspect_special_token_embeddings(model)
    tok = AutoTokenizer.from_pretrained(model_id)
    im_end_toks = tok.encode("<|im_end|>", add_special_tokens=False)
    im_end_id = int(im_end_toks[0]) if len(im_end_toks) == 1 else 151645
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 151643

    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)
    from eval_benchmarks_qwen3 import LoopedIncrementalGenerator, format_chatml_prompt  # noqa: E402

    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = csa2_mode
    gen = LoopedIncrementalGenerator(model, pad_token_id=eos_id)
    stop_ids = [im_end_id, eos_id] if eos_id != im_end_id else [im_end_id]

    prompts = [
        (
            "casual_greeting",
            format_chatml_prompt([("user", "Hey! Who are you and what can you help me with today?")]),
            256,
        ),
        (
            "thinking_math",
            format_chatml_prompt(
                [
                    (
                        "user",
                        "Solve step by step: What is 17 * 24? Put your final numerical answer inside \\boxed{}.",
                    )
                ]
            ),
            384,
        ),
    ]
    samples: Dict[str, Any] = {}
    try:
        for pname, ptxt, max_toks in prompts:
            p_ids = tok.encode(ptxt, add_special_tokens=False)
            out_ids = gen.generate_batch([p_ids], max_new_tokens=max_toks, stop_token_ids=stop_ids, device=device)[0]
            last_id = int(out_ids[-1]) if out_ids else -1
            if last_id == im_end_id:
                stop_reason = "im_end"
            elif last_id == eos_id:
                stop_reason = "eos"
            else:
                stop_reason = "max_new_tokens"
            samples[pname] = {
                "generated_tokens": len(out_ids),
                "stop_reason": stop_reason,
                "clean_im_end_stop": stop_reason == "im_end",
                "last_token_id": last_id,
                "preview": tok.decode(out_ids, skip_special_tokens=False)[:320],
            }
    finally:
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    failures: List[str] = []
    if not emb_stats.get("skipped"):
        if float(emb_stats["cos_im_end_vs_end_think"]) >= 0.85:
            failures.append(f"cos_im_end_vs_end_think={emb_stats['cos_im_end_vs_end_think']} >= 0.85")
        if float(emb_stats["cos_think_vs_end_think"]) >= 0.85:
            failures.append(f"cos_think_vs_end_think={emb_stats['cos_think_vs_end_think']} >= 0.85")
        if check_tool_call_sep and float(emb_stats["cos_tool_call_vs_end_tool_call"]) >= 0.85:
            failures.append(
                f"cos_tool_call_vs_end_tool_call={emb_stats['cos_tool_call_vs_end_tool_call']} >= 0.85"
            )
    for pname, rec in samples.items():
        if not rec["clean_im_end_stop"]:
            failures.append(f"{pname} did not stop on im_end(151645): stop={rec['stop_reason']} tok={rec['generated_tokens']}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "check_tool_call_sep": bool(check_tool_call_sep),
        "special_token_embeddings": emb_stats,
        "samples": samples,
    }


def _make_adamw(
    params_with_names: Sequence[Tuple[str, nn.Parameter]],
    lr: float,
    weight_decay: float,
    device: torch.device,
    *,
    no_embed_decay: bool = False,
    depth_v2_lr_mult: float = 1.0,
) -> torch.optim.Optimizer:
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    dv2_decay_params: List[nn.Parameter] = []
    dv2_no_decay_params: List[nn.Parameter] = []
    seen_ids: set[int] = set()
    for name, p in params_with_names:
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        is_emb = "embed_tokens" in name or "lm_head" in name
        is_no_decay = (
            p.ndim < 2
            or name.endswith(".bias")
            or "norm" in name
            or name == "alpha_mix"
            or "loop_res_scale" in name
            or "local_kv_gate" in name
            or (no_embed_decay and is_emb)
        )
        is_dv2 = (float(depth_v2_lr_mult) != 1.0) and _is_depth_v2_param(name)
        if is_dv2:
            if is_no_decay:
                dv2_no_decay_params.append(p)
            else:
                dv2_decay_params.append(p)
        else:
            if is_no_decay:
                no_decay_params.append(p)
            else:
                decay_params.append(p)

    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})
    if dv2_decay_params:
        groups.append({"params": dv2_decay_params, "lr": lr * float(depth_v2_lr_mult), "weight_decay": weight_decay})
    if dv2_no_decay_params:
        groups.append({"params": dv2_no_decay_params, "lr": lr * float(depth_v2_lr_mult), "weight_decay": 0.0})

    kwargs: Dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95)}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kwargs)


def _make_cooldown_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    min_lr_ratio: float = 0.1,
    warmup_frac: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """WSD cooldown LR decay from `1.0 * lr` down to `min_lr_ratio * lr` (with optional brief warmup)."""
    total = max(1, int(total_steps))
    warmup_steps = int(round(total * warmup_frac)) if (warmup_frac > 0.0 and total > 4) else 0
    decay_steps = max(1, total - warmup_steps)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(min_lr_ratio, float(step + 1) / float(warmup_steps))
        progress = min(1.0, float(step - warmup_steps + 1) / float(decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def verify_triton_fp4_kernel(
    *,
    batch_size: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    group_size: int,
    num_loops: int,
    iters: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Verify Triton FP4 E2M1 + E4M3 group-scale kernel bit-exactness, compression ratio, and H200 bandwidth."""
    shape = (batch_size, num_kv_heads, seq_len, head_dim)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    x = (torch.randn(shape, generator=gen, dtype=torch.float32) * 1.5).to(device=device, dtype=torch.bfloat16)
    # Include exact-zero groups and tiny-magnitude groups to cover subnormal/zero E4M3 scale paths
    x[:, :, :16, :] = 0.0
    x[:, :, 16:32, :] = 1e-3

    packed, scales = pack_fp4_e2m1(x, group_size=group_size)
    unpacked_triton = unpack_fp4_e2m1_triton(packed, scales, out_dtype=torch.bfloat16, group_size=group_size)
    unpacked_torch = unpack_fp4_e2m1_torch(packed, scales, out_dtype=torch.bfloat16, group_size=group_size)
    fake_quant = fp4_e2m1_fake_quant_ste(x, group_size=group_size)

    max_diff_vs_fake_quant = float((unpacked_triton.float() - fake_quant.float()).abs().max().item())
    max_diff_vs_torch = float((unpacked_triton.float() - unpacked_torch.float()).abs().max().item())
    assert max_diff_vs_fake_quant == 0.0, (
        f"Triton FP4 unpack max_abs_diff vs fake_quant_ste = {max_diff_vs_fake_quant} (expected 0.0)"
    )
    assert max_diff_vs_torch == 0.0, (
        f"Triton FP4 unpack max_abs_diff vs PyTorch ref = {max_diff_vs_torch} (expected 0.0)"
    )

    bf16_bytes = x.numel() * x.element_size()
    packed_bytes = packed.numel() * packed.element_size() + scales.numel() * scales.element_size()
    fp4_bytes_per_elem = float(packed_bytes) / float(x.numel())
    fp4_vs_bf16_ratio = float(bf16_bytes) / float(packed_bytes)
    combined_ratio = fp4_vs_bf16_ratio * float(num_loops)

    if group_size == 16:
        assert abs(fp4_vs_bf16_ratio - (32.0 / 9.0)) < 1e-6, (
            f"Expected exact 32/9=3.5556x FP4 ratio, got {fp4_vs_bf16_ratio}"
        )

    # Benchmark Triton unpack latency & effective DRAM bandwidth
    for _ in range(10):
        _ = unpack_fp4_e2m1_triton(packed, scales, out_dtype=torch.bfloat16, group_size=group_size)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(max(1, iters)):
            _ = unpack_fp4_e2m1_triton(packed, scales, out_dtype=torch.bfloat16, group_size=group_size)
        end_ev.record()
        torch.cuda.synchronize(device)
        avg_ms = float(start_ev.elapsed_time(end_ev)) / float(max(1, iters))
    else:
        t0 = time.perf_counter()
        for _ in range(max(1, iters)):
            _ = unpack_fp4_e2m1_triton(packed, scales, out_dtype=torch.bfloat16, group_size=group_size)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / float(max(1, iters))

    total_io_bytes = packed_bytes + unpacked_triton.numel() * unpacked_triton.element_size()
    bandwidth_gb_s = (float(total_io_bytes) / (avg_ms * 1e-3)) / 1e9

    return {
        "tensor_shape": list(shape),
        "group_size": int(group_size),
        "max_abs_diff_vs_fake_quant_ste": max_diff_vs_fake_quant,
        "max_abs_diff_vs_torch_unpack": max_diff_vs_torch,
        "bf16_bytes": int(bf16_bytes),
        "fp4_packed_bytes": int(packed_bytes),
        "bf16_bytes_per_elem": 2.0,
        "fp4_bytes_per_elem": round(fp4_bytes_per_elem, 4),
        "fp4_vs_bf16_ratio": round(fp4_vs_bf16_ratio, 4),
        "combined_csa2_r_x_fp4_ratio": round(combined_ratio, 4),
        "triton_unpack_latency_ms": round(avg_ms, 4),
        "triton_unpack_effective_bandwidth_gb_s": round(bandwidth_gb_s, 2),
    }


def _verify_packed_sft_batch(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask_4d: torch.Tensor,
) -> Dict[str, Any]:
    """Assert prompt-token masking (`labels == -100`) and 4D document-boundary isolation invariants."""
    bsz, seq_len = input_ids.shape
    assert labels.shape == (bsz, seq_len)
    assert position_ids.shape == (bsz, seq_len)
    assert attn_mask_4d.shape == (bsz, 1, seq_len, seq_len)
    assert attn_mask_4d.dtype == torch.bool

    masked_count = int((labels == -100).sum().item())
    active_count = int((labels != -100).sum().item())
    assert masked_count > 0, "Expected prompt/doc-start tokens masked with -100 in PackedSFTLoader batch."
    assert active_count > 0, "Expected active assistant response tokens (!= -100) in PackedSFTLoader batch."

    active_mask = labels != -100
    assert torch.equal(labels[active_mask], input_ids[active_mask]), (
        "Active SFT response labels must equal target input_ids."
    )
    if int((input_ids == 151645).sum().item()) > 0:
        assert int((labels == 151645).sum().item()) > 0, (
            "Assistant <|im_end|> (151645) tokens must remain supervised in packed multi-turn SFT batches."
        )

    doc_starts_per_seq: List[int] = []
    for b in range(bsz):
        pos_row = position_ids[b]
        lbl_row = labels[b]
        mask_row = attn_mask_4d[b, 0]

        # Reconstruct document start boundaries where position_ids resets to 0 and is not padding
        doc_starts: List[int] = []
        for t in range(seq_len):
            if int(pos_row[t].item()) == 0:
                is_pad = (t > 0) and (int(lbl_row[t].item()) == -100) and (
                    t + 1 >= seq_len or not bool(mask_row[t + 1, t].item())
                )
                if not is_pad:
                    doc_starts.append(t)
        assert doc_starts and doc_starts[0] == 0
        doc_starts_per_seq.append(len(doc_starts))

        for start_t in doc_starts:
            assert int(lbl_row[start_t].item()) == -100, (
                f"Document start token at b={b}, t={start_t} must be masked (-100)."
            )
            if start_t > 0:
                # Document boundary isolation: queries in later doc must not attend to any earlier doc key
                assert not bool(mask_row[start_t:, :start_t].any().item()), (
                    f"Cross-document attention leakage detected at b={b}, doc_start={start_t}!"
                )

    return {
        "masked_tokens": masked_count,
        "active_response_tokens": active_count,
        "response_token_fraction": round(active_count / float(bsz * seq_len), 4),
        "max_docs_packed_in_sequence": max(doc_starts_per_seq),
    }


@torch.no_grad()
def evaluate_sft_validation(
    model: Qwen3LoopedCSAEngram,
    sft_val_bin: Path,
    sft_val_meta: Path,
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
    """Evaluate SFT validation loss & PPL over assistant response tokens with 4D doc-boundary masks."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = csa2_mode

    loader = _open_sft_loader(
        sft_val_bin,
        sft_val_meta,
        micro_batch=micro_batch,
        seq_len=seq_len,
        pad_token_id=model.config.eos_token_id,
        rank=rank,
        world_size=world_size,
        device=device,
    )

    lm_sum = 0.0
    last_loop_sum = 0.0
    per_loop_sums: Optional[List[float]] = None
    total_valid_tokens = 0.0

    try:
        for _ in range(max(1, num_batches)):
            x, y, pos_ids, mask_4d = loader.next_batch()
            out = model(input_ids=x, labels=y, position_ids=pos_ids, attention_mask=mask_4d)
            valid_toks = float((y[:, 1:] != -100).sum().item())
            if out.lm_loss is not None and valid_toks > 0:
                lm_sum += float(out.lm_loss.item()) * valid_toks
            if out.per_loop_losses is not None and len(out.per_loop_losses) > 0 and valid_toks > 0:
                last_loop_sum += float(out.per_loop_losses[-1].item()) * valid_toks
                if per_loop_sums is None:
                    per_loop_sums = [0.0] * len(out.per_loop_losses)
                for r_i, pl in enumerate(out.per_loop_losses):
                    per_loop_sums[r_i] += float(pl.item()) * valid_toks
            total_valid_tokens += valid_toks
    finally:
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    n_loops = len(per_loop_sums) if per_loop_sums is not None else int(model.config.num_loops)
    pl_vec = per_loop_sums if per_loop_sums is not None else [0.0] * n_loops
    stats = torch.tensor([lm_sum, last_loop_sum, total_valid_tokens] + pl_vec, dtype=torch.float64, device=device)
    if is_distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    denom = max(1.0, float(stats[2].item()))
    lm_loss = float(stats[0].item()) / denom
    last_loop_loss = float(stats[1].item()) / denom
    per_loop_avg = [round(float(stats[3 + i].item()) / denom, 6) for i in range(n_loops)]
    return {
        "csa2_mode": csa2_mode,
        "seq_len": int(seq_len),
        "response_tokens_evaluated": int(stats[2].item()),
        "sft_lm_loss": round(lm_loss, 6),
        "sft_lm_ppl": round(math.exp(min(lm_loss, 20.0)), 4),
        "sft_final_loop_loss": round(last_loop_loss, 6),
        "sft_final_loop_ppl": round(math.exp(min(last_loop_loss, 20.0)), 4),
        "per_loop_sft_losses": per_loop_avg,
        "delta_l_last_minus_l0": round(per_loop_avg[-1] - per_loop_avg[0], 6) if len(per_loop_avg) >= 2 else 0.0,
    }


@torch.no_grad()
def evaluate_pretrain_val_ppl(
    model: Qwen3LoopedCSAEngram,
    val_bin: Path,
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
    """Compare `sparse_fp4` vs `sparse` BF16 KV perplexity on pretraining validation tokens."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = csa2_mode

    loader = DeterministicMemmapLoader(
        [val_bin],
        micro_batch=micro_batch,
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
        device=device,
    )

    lm_sum = 0.0
    last_loop_sum = 0.0
    per_loop_sums: Optional[List[float]] = None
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
                if per_loop_sums is None:
                    per_loop_sums = [0.0] * len(out.per_loop_losses)
                for r_i, pl in enumerate(out.per_loop_losses):
                    per_loop_sums[r_i] += float(pl.item()) * valid_toks
            total_tokens += valid_toks
    finally:
        model.config.csa2_mode = prev_mode
        if was_training:
            model.train()

    n_loops = len(per_loop_sums) if per_loop_sums is not None else int(model.config.num_loops)
    pl_vec = per_loop_sums if per_loop_sums is not None else [0.0] * n_loops
    stats = torch.tensor([lm_sum, last_loop_sum, total_tokens] + pl_vec, dtype=torch.float64, device=device)
    if is_distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    denom = max(1.0, float(stats[2].item()))
    lm_loss = float(stats[0].item()) / denom
    last_loop_loss = float(stats[1].item()) / denom
    per_loop_avg = [round(float(stats[3 + i].item()) / denom, 6) for i in range(n_loops)]
    return {
        "csa2_mode": csa2_mode,
        "seq_len": int(seq_len),
        "tokens_evaluated": int(stats[2].item()),
        "lm_loss": round(lm_loss, 6),
        "lm_ppl": round(math.exp(min(lm_loss, 20.0)), 4),
        "final_loop_loss": round(last_loop_loss, 6),
        "final_loop_ppl": round(math.exp(min(last_loop_loss, 20.0)), 4),
        "per_loop_losses": per_loop_avg,
        "delta_l_last_minus_l0": round(per_loop_avg[-1] - per_loop_avg[0], 6) if len(per_loop_avg) >= 2 else 0.0,
    }


@contextlib.contextmanager
def _packed_triton_fp4_kv_hooks(
    model: Qwen3LoopedCSAEngram,
    group_size: int,
):
    """Store Loop 0 global KV exclusively as packed FP4 + E4M3 scales and unpack via Triton on Loops 1..R-1."""
    packed_store: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    temp_packed_kv: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    active_ctx: Dict[str, Optional[int]] = {"layer_idx": None, "loop_idx": None}
    stats: Dict[str, int] = {"packed_kv_bytes": 0, "naive_bf16_kv_bytes": 0, "triton_unpack_calls": 0}
    handles: List[Any] = []

    orig_fake_quant = _layers_mod.fp4_e2m1_fake_quant_ste

    def _wrapped_fake_quant(x: torch.Tensor, group_size: int = group_size) -> torch.Tensor:
        cur_layer = active_ctx["layer_idx"]
        cur_loop = active_ctx["loop_idx"]
        if cur_layer is not None and cur_loop == 0:
            packed, scales = pack_fp4_e2m1(x, group_size=group_size)
            temp_packed_kv.setdefault(cur_layer, []).append((packed, scales))
            stats["packed_kv_bytes"] += (
                packed.numel() * packed.element_size() + scales.numel() * scales.element_size()
            )
            stats["naive_bf16_kv_bytes"] += int(model.config.num_loops) * x.numel() * 2
            return unpack_fp4_e2m1_triton(packed, scales, out_dtype=x.dtype, group_size=group_size)
        return orig_fake_quant(x, group_size=group_size)

    def _pre_hook(attn_mod: Any, _args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        loop_idx = int(kwargs.get("loop_idx", 0))
        layer_idx = int(attn_mod.layer_idx)
        active_ctx["layer_idx"] = layer_idx
        active_ctx["loop_idx"] = loop_idx
        cache = kwargs.get("csa2_cache")
        if loop_idx == 0:
            temp_packed_kv[layer_idx] = []
        elif isinstance(cache, CSA2LoopCache) and layer_idx in packed_store:
            k_pack, k_scale, v_pack, v_scale = packed_store[layer_idx]
            entry = cache.layers[layer_idx]
            entry.key_states = unpack_fp4_e2m1_triton(
                k_pack, k_scale, out_dtype=torch.bfloat16, group_size=group_size
            )
            entry.value_states = unpack_fp4_e2m1_triton(
                v_pack, v_scale, out_dtype=torch.bfloat16, group_size=group_size
            )
            stats["triton_unpack_calls"] += 2

    def _post_hook(attn_mod: Any, _args: Tuple[Any, ...], kwargs: Dict[str, Any], _output: Any) -> None:
        loop_idx = int(kwargs.get("loop_idx", 0))
        layer_idx = int(attn_mod.layer_idx)
        cache = kwargs.get("csa2_cache")
        if loop_idx == 0 and layer_idx in temp_packed_kv:
            pairs = temp_packed_kv.pop(layer_idx)
            assert len(pairs) == 2, f"Expected K and V FP4 packs for layer {layer_idx}, got {len(pairs)}"
            (k_pack, k_scale), (v_pack, v_scale) = pairs
            packed_store[layer_idx] = (k_pack, k_scale, v_pack, v_scale)
        active_ctx["layer_idx"] = None
        active_ctx["loop_idx"] = None
        if isinstance(cache, CSA2LoopCache) and layer_idx in cache.layers:
            entry = cache.layers[layer_idx]
            entry.key_states = torch.empty(0, device=entry.key_states.device, dtype=entry.key_states.dtype)
            entry.value_states = torch.empty(0, device=entry.value_states.device, dtype=entry.value_states.dtype)

    _layers_mod.fp4_e2m1_fake_quant_ste = _wrapped_fake_quant
    for layer in model.core:
        handles.append(layer.self_attn.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(_post_hook, with_kwargs=True))

    def _reset() -> None:
        packed_store.clear()
        temp_packed_kv.clear()
        active_ctx["layer_idx"] = None
        active_ctx["loop_idx"] = None
        stats["packed_kv_bytes"] = 0
        stats["naive_bf16_kv_bytes"] = 0
        stats["triton_unpack_calls"] = 0

    try:
        yield stats, _reset
    finally:
        _layers_mod.fp4_e2m1_fake_quant_ste = orig_fake_quant
        for h in handles:
            h.remove()


@torch.no_grad()
def evaluate_triton_fp4_and_early_exit(
    model: Qwen3LoopedCSAEngram,
    sft_val_bin: Path,
    sft_val_meta: Path,
    *,
    seq_len: int,
    micro_batch: int,
    num_batches: int,
    early_exit_q: float,
    group_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Verify exact equivalence of packed Triton FP4 KV inference and compare CDF early exit `q=0.7` vs `1.0`."""
    was_training = model.training
    prev_mode = model.config.csa2_mode
    model.eval()
    model.config.csa2_mode = "sparse_fp4"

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
    batches = [loader.next_batch() for _ in range(max(1, min(num_batches, 6)))]

    try:
        # 1) Exact equivalence: fake_quant_ste (`sparse_fp4`) vs real packed Triton FP4 KV on batch 0
        x0, _y0, pos0, mask0 = batches[0]
        ref_out = model(input_ids=x0, position_ids=pos0, attention_mask=mask0, q_threshold=1.0)

        with _packed_triton_fp4_kv_hooks(model, group_size=group_size) as (hook_stats, reset_hooks):
            reset_hooks()
            triton_out = model(input_ids=x0, position_ids=pos0, attention_mask=mask0, q_threshold=1.0)
            packed_bytes = hook_stats["packed_kv_bytes"]
            naive_bytes = hook_stats["naive_bf16_kv_bytes"]
            unpack_calls = hook_stats["triton_unpack_calls"]

        triton_vs_ste_max_diff = float((ref_out.logits.float() - triton_out.logits.float()).abs().max().item())
        del ref_out, triton_out
        if device.type == "cuda":
            torch.cuda.empty_cache()
        assert triton_vs_ste_max_diff == 0.0, (
            f"Packed Triton FP4 inference diverged from fake_quant_ste: max_abs_diff={triton_vs_ste_max_diff}"
        )
        assert unpack_calls == model.config.num_core_layers * (model.config.num_loops - 1) * 2
        kv_total_compression = float(naive_bytes) / float(max(1, packed_bytes))

        # 2) CDF Early Exit comparison (`q_threshold=early_exit_q` vs `1.0`) under packed Triton FP4 KV
        full_times_ms: List[float] = []
        early_times_ms: List[float] = []
        early_batch_loops: List[int] = []
        early_token_loops: List[float] = []
        max_diffs: List[float] = []
        mean_diffs: List[float] = []
        cos_sims: List[float] = []
        top1_agrees: List[float] = []

        with _packed_triton_fp4_kv_hooks(model, group_size=group_size) as (_stats, reset_hooks):
            # Warmup 1 pass
            reset_hooks()
            _ = model(input_ids=x0, position_ids=pos0, attention_mask=mask0, q_threshold=1.0)
            reset_hooks()
            _ = model(input_ids=x0, position_ids=pos0, attention_mask=mask0, q_threshold=early_exit_q)
            if device.type == "cuda":
                torch.cuda.empty_cache()

            for x_b, _y_b, pos_b, mask_b in batches:
                reset_hooks()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                out_full = model(input_ids=x_b, position_ids=pos_b, attention_mask=mask_b, q_threshold=1.0)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                full_times_ms.append((time.perf_counter() - t0) * 1000.0)
                lf = out_full.logits.detach()
                del out_full

                reset_hooks()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                out_early = model(
                    input_ids=x_b, position_ids=pos_b, attention_mask=mask_b, q_threshold=early_exit_q
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                early_times_ms.append((time.perf_counter() - t1) * 1000.0)
                le = out_early.logits.detach()
                early_batch_loops.append(int(out_early.num_loops_executed))

                if out_early.exit_probs is not None:
                    cdf = out_early.exit_probs.cumsum(dim=-1)
                    reached = cdf >= early_exit_q
                    has_reached = reached.any(dim=-1)
                    first_idx = reached.float().argmax(dim=-1)
                    last_idx = torch.full_like(first_idx, out_early.exit_probs.shape[-1] - 1)
                    tok_loops = torch.where(has_reached, first_idx, last_idx) + 1
                    early_token_loops.append(float(tok_loops.float().mean().item()))
                del out_early

                # Stream metrics per batch (chunked along seq dim to stay well under 48GB MIG VRAM)
                b_max = 0.0
                b_sum = 0.0
                b_cnt = 0
                b_cos_sum = 0.0
                b_top1_sum = 0.0
                b_toks = 0
                lf_flat = lf.reshape(-1, lf.shape[-1])
                le_flat = le.reshape(-1, le.shape[-1])
                for s0 in range(0, lf_flat.shape[0], 1024):
                    s1 = min(lf_flat.shape[0], s0 + 1024)
                    cf = lf_flat[s0:s1].float()
                    ce = le_flat[s0:s1].float()
                    d = (cf - ce).abs()
                    b_max = max(b_max, float(d.max().item()))
                    b_sum += float(d.sum().item())
                    b_cnt += d.numel()
                    b_cos_sum += float(F.cosine_similarity(cf, ce, dim=-1).sum().item())
                    b_top1_sum += float((cf.argmax(dim=-1) == ce.argmax(dim=-1)).float().sum().item())
                    b_toks += (s1 - s0)
                max_diffs.append(b_max)
                mean_diffs.append(b_sum / max(1, b_cnt))
                cos_sims.append(b_cos_sum / max(1, b_toks))
                top1_agrees.append(b_top1_sum / max(1, b_toks))
                del lf, le, lf_flat, le_flat
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        mean_full_ms = sum(full_times_ms) / len(full_times_ms)
        mean_early_ms = sum(early_times_ms) / len(early_times_ms)
        return {
            "triton_vs_ste_max_abs_diff": triton_vs_ste_max_diff,
            "packed_fp4_kv_bytes": int(packed_bytes),
            "naive_r_loops_bf16_kv_bytes": int(naive_bytes),
            "packed_kv_compression_ratio": round(kv_total_compression, 4),
            "triton_unpack_calls_per_forward": int(unpack_calls),
            "q_full": 1.0,
            "q_early_exit": float(early_exit_q),
            "avg_batch_loops_q_full": float(model.config.num_loops),
            "avg_batch_loops_q_early": round(sum(early_batch_loops) / len(early_batch_loops), 4),
            "avg_token_cdf_loops_q_early": round(sum(early_token_loops) / max(1, len(early_token_loops)), 4),
            "latency_ms_q_full": round(mean_full_ms, 3),
            "latency_ms_q_early": round(mean_early_ms, 3),
            "early_exit_speedup": round(mean_full_ms / max(1e-6, mean_early_ms), 4),
            "logits_max_abs_diff": round(max(max_diffs), 6),
            "logits_mean_abs_diff": round(sum(mean_diffs) / len(mean_diffs), 6),
            "logits_cosine_similarity": round(sum(cos_sims) / len(cos_sims), 6),
            "top1_token_agreement": round(sum(top1_agrees) / len(top1_agrees), 4),
        }
    finally:
        model.config.csa2_mode = prev_mode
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
        scores = torch.matmul(q_idx, entry.indexer_keys.float().transpose(-1, -2)) * idxr.scale  # [B, Q_sub, L]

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
                j_mean = sum(v[0] for v in vals) / len(vals)
                o_mean = sum(v[1] for v in vals) / len(vals)
                out[key] = {
                    "jaccard": round(j_mean, 6),
                    "overlap_frac": round(o_mean, 6),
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
    parser = argparse.ArgumentParser(
        description="Milestone 5: Triton FP4 KV Verification + FP4 QAT WSD Cooldown + Packed SFT."
    )
    parser.add_argument("--stage2-checkpoint", type=Path, default=Path("checkpoints/stage2_csa2_sparse.pt"))
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--init-from-pretrained", action="store_true")
    parser.add_argument("--init-from-config", action="store_true")
    parser.add_argument("--model-id", type=str, default=os.environ.get("QWEN3_MODEL_ID", "Qwen/Qwen3-0.6B-Base"))
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--pretrain-shards-dir", type=Path, default=None)
    parser.add_argument("--cooldown-shards-dir", type=Path, default=None)
    parser.add_argument("--sft-shards-dir", type=Path, default=None)
    parser.add_argument("--synthetic-fallback", action="store_true")
    parser.add_argument("--output-checkpoint", type=Path, default=Path("checkpoints/stage3_final_fp4_sft.pt"))
    parser.add_argument("--output-json", type=Path, default=Path("logs/milestone5_stage3_metrics.json"))

    # Precision & CSA2 overrides
    parser.add_argument("--fp8", dest="fp8", action="store_true", default=None)
    parser.add_argument("--no-fp8", dest="fp8", action="store_false")
    parser.add_argument("--fp8-format", type=str, default="HYBRID", choices=["HYBRID", "E4M3"])
    parser.add_argument(
        "--ce-backend",
        type=str,
        default="auto",
        choices=["auto", "liger", "cut_ce", "compiled_chunk", "tiled_python"],
    )
    parser.add_argument("--exit-kl-beta", type=float, default=None)
    parser.add_argument("--csa2-top-k", type=int, default=None)
    parser.add_argument("--csa2-local-window", type=int, default=None)
    parser.add_argument("--fp4-group-size", type=int, default=16)
    parser.add_argument(
        "--aux-indexer-kl-weight",
        type=float,
        default=0.0,
        help="Optional detached CSA2 indexer KL weight during Stage 3 (<=0 freezes csa2_indexer for speed/stability).",
    )

    # Step 5.1: Triton FP4 kernel check
    parser.add_argument("--fp4-bench-batch", type=int, default=2)
    parser.add_argument("--fp4-bench-seq-len", type=int, default=8192)
    parser.add_argument("--fp4-bench-iters", type=int, default=50)

    # Phase 5A: FP4 QAT + WSD Cooldown
    parser.add_argument("--cooldown-steps", type=int, default=120)
    parser.add_argument("--cooldown-seq-len", type=int, default=2048)
    parser.add_argument("--cooldown-micro-batch", type=int, default=4)
    parser.add_argument("--cooldown-grad-accum", type=int, default=1)
    parser.add_argument("--cooldown-lr", type=float, default=3e-5)
    parser.add_argument("--cooldown-warmup-frac", type=float, default=0.0)
    parser.add_argument("--cooldown-min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--cooldown-depth-v2-lr", type=float, default=None)
    parser.add_argument("--cooldown-pretrain-replay-ratio", type=float, default=0.25)

    # Phase 5B: Post-Training Packed SFT
    parser.add_argument("--sft-steps", type=int, default=250)
    parser.add_argument("--sft-seq-len", type=int, default=2048)
    parser.add_argument("--sft-micro-batch", type=int, default=4)
    parser.add_argument("--sft-grad-accum", type=int, default=1)
    parser.add_argument("--sft-lr", type=float, default=2e-5)
    parser.add_argument("--sft-min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--sft-depth-v2-lr", type=float, default=None)
    parser.add_argument("--grad-checkpoint", action="store_true", default=False)
    parser.add_argument(
        "--fp32-master-weights",
        action="store_true",
        help="Use FP32 master weights in Phase 5B AdamW (eliminates BF16 ULP underflow; zero WD on embed_tokens).",
    )
    parser.add_argument(
        "--break-special-token-symmetry",
        action="store_true",
        help="Break Qwen3-0.6B-Base identical special-token collapse on (151644,151645,151657,151658,151667,151668) on fresh Phase 5B start.",
    )
    parser.add_argument(
        "--special-token-lr-mult",
        type=float,
        default=1.0,
        help="Post-AdamW delta multiplier strictly on embed_tokens special rows 151643..151668 (requires --fp32-master-weights).",
    )

    # Depth-V2 architectural & loss overrides (all off by default -> 100% backwards-compatible)
    parser.add_argument("--loop-conditioned-norms", action="store_true", default=False)
    parser.add_argument("--loop-lora-rank", type=int, default=0)
    parser.add_argument("--loop-lora-alpha", type=float, default=32.0)
    parser.add_argument("--csa2-refresh-local-kv", action="store_true", default=False)
    parser.add_argument("--csa2-per-loop-q-idx", action="store_true", default=False)
    parser.add_argument("--loop-loss-weights", nargs="+", type=float, default=None)
    parser.add_argument(
        "--dense-control",
        action="store_true",
        default=False,
        help="Run exact iso-recipe Cooldown + SFT on a dense R=1 control checkpoint (csa2_mode='dense', skips CSA2/FP4/early-exit checks).",
    )

    # Evaluations
    parser.add_argument("--sft-eval-batches", type=int, default=16)
    parser.add_argument("--pretrain-eval-batches", type=int, default=8)
    parser.add_argument("--early-exit-q", type=float, default=0.7)
    parser.add_argument("--skip-niah", action="store_true")
    parser.add_argument("--compile-core", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--auto-resume", action="store_true")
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
        sft_dir = args.sft_shards_dir or args.shards_dir
        pretrain_dir = args.pretrain_shards_dir or args.shards_dir
        cooldown_dir = args.cooldown_shards_dir or pretrain_dir

        # Locate SFT and optional pretrain validation shards
        sft_train_bin, sft_train_meta, sft_val_bin, sft_val_meta, pretrain_val_bin = _resolve_sft_and_val_files(
            sft_dir,
            pretrain_dir,
            args.synthetic_fallback,
            seq_len=max(args.cooldown_seq_len, args.sft_seq_len),
        )

        if args.resume_checkpoint is not None and args.resume_checkpoint.exists():
            resuming = True
            load_path = args.resume_checkpoint
        elif args.auto_resume and args.output_checkpoint.exists():
            resuming = True
            load_path = args.output_checkpoint
        else:
            resuming = False
            load_path = args.stage2_checkpoint

        overrides_3: Dict[str, Any] = {
            "csa2_top_k": args.csa2_top_k,
            "csa2_local_window": args.csa2_local_window,
            "csa2_fp4_group_size": args.fp4_group_size,
            "ce_backend": args.ce_backend,
        }
        if args.exit_kl_beta is not None:
            overrides_3["exit_kl_beta"] = float(args.exit_kl_beta)
        if args.loop_conditioned_norms:
            overrides_3["loop_conditioned_norms"] = True
        if int(args.loop_lora_rank) > 0:
            overrides_3["loop_lora_rank"] = int(args.loop_lora_rank)
            overrides_3["loop_lora_alpha"] = float(args.loop_lora_alpha)
        if args.csa2_refresh_local_kv:
            overrides_3["csa2_refresh_local_kv"] = True
        if args.csa2_per_loop_q_idx:
            overrides_3["csa2_per_loop_q_idx"] = True
        if args.loop_loss_weights:
            overrides_3["loop_loss_weights"] = tuple(float(w) for w in args.loop_loss_weights)

        dense_control = bool(args.dense_control)
        active_csa2_mode = "dense" if dense_control else "sparse_fp4"
        bf16_csa2_mode = "dense" if dense_control else "sparse"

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
            config_overrides=overrides_3,
            enable_indexers=not dense_control,
        )
        raw_model.config.csa2_mode = active_csa2_mode
        raw_model.config.csa2_fp4_group_size = args.fp4_group_size
        if args.grad_checkpoint:
            raw_model.gradient_checkpointing_enable(True)

        resume_extra = ckpt_meta.get("extra_meta") or {}
        resume_phase = resume_extra.get("phase") if resuming else None

        _log(
            rank,
            f"=== Milestone 5: Stage 3 {'Dense R=1 Control ' if dense_control else 'FP4 KV QAT, '}Cooldown & Packed SFT ===\n"
            f"  device={device}, world_size={world_size}, fp8={use_fp8} ({args.fp8_format}), "
            f"source={ckpt_meta.get('source')}\n"
            f"  R={raw_model.config.num_loops}, engram={raw_model.config.engram_enabled}, "
            f"csa2_mode={raw_model.config.csa2_mode}, top_k={raw_model.config.csa2_top_k}, "
            f"local_window={raw_model.config.csa2_local_window}, fp4_group_size={raw_model.config.csa2_fp4_group_size}",
        )

        # --- Step 5.1: Triton FP4 Kernel Verification ---
        fp4_kernel_metrics: Dict[str, Any] = {"skipped": "dense_control"} if dense_control else {}
        if not dense_control:
            _log(rank, "\n[Step 5.1] Verifying Triton FP4 E2M1 + E4M3 group-scale kernel on H200...")
            if rank == 0:
                fp4_kernel_metrics = verify_triton_fp4_kernel(
                    batch_size=args.fp4_bench_batch,
                    num_kv_heads=raw_model.config.num_key_value_heads,
                    seq_len=args.fp4_bench_seq_len,
                    head_dim=raw_model.config.head_dim,
                    group_size=args.fp4_group_size,
                    num_loops=raw_model.config.num_loops,
                    iters=args.fp4_bench_iters,
                    device=device,
                )
                _log(rank, f"  Triton FP4 Kernel Metrics: {fp4_kernel_metrics}")
            _barrier(is_distributed)

        # --- Cross-Loop Top-K Jaccard Diagnostic on loaded Stage 2 model (`csa2_mode="sparse"`) ---
        cross_loop_jaccard_metrics: Dict[str, Any] = {"skipped": "dense_control"} if dense_control else {}
        if not dense_control:
            _log(rank, "\n[Diagnostic] Measuring Cross-Loop CSA2 Top-K Jaccard Overlap on Stage 2 model...")
            if rank == 0:
                jaccard_bin = pretrain_val_bin if pretrain_val_bin is not None else sft_val_bin
                avail_tokens = int(jaccard_bin.stat().st_size // 4)
                jaccard_seq_len = min(8192, avail_tokens)
                jaccard_loader = DeterministicMemmapLoader(
                    [jaccard_bin],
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

        # Baseline SFT validation PPL before Stage 3 cooldown & SFT (preserve across SIGTERM resumes)
        if resuming and isinstance(resume_extra.get("pre_sft_val_fp4"), dict) and isinstance(resume_extra.get("pre_sft_val_bf16"), dict):
            pre_sft_val_fp4 = resume_extra["pre_sft_val_fp4"]
            pre_sft_val_bf16 = resume_extra["pre_sft_val_bf16"]
            _log(
                rank,
                f"\n[Baseline] Restored pre-Stage-3 SFT Val PPL from checkpoint: "
                f"{active_csa2_mode}={pre_sft_val_fp4['sft_lm_ppl']} ({bf16_csa2_mode}={pre_sft_val_bf16['sft_lm_ppl']})",
            )
        else:
            _log(rank, f"\n[Baseline] Evaluating pre-Stage-3 SFT validation PPL (`{active_csa2_mode}` vs `{bf16_csa2_mode}`)...")
            pre_sft_val_fp4 = evaluate_sft_validation(
                raw_model,
                sft_val_bin,
                sft_val_meta,
                csa2_mode=active_csa2_mode,
                seq_len=args.sft_seq_len,
                micro_batch=args.sft_micro_batch,
                num_batches=args.sft_eval_batches,
                rank=rank,
                world_size=world_size,
                device=device,
                is_distributed=is_distributed,
            )
            if dense_control:
                pre_sft_val_bf16 = dict(pre_sft_val_fp4)
            else:
                pre_sft_val_bf16 = evaluate_sft_validation(
                    raw_model,
                    sft_val_bin,
                    sft_val_meta,
                    csa2_mode=bf16_csa2_mode,
                    seq_len=args.sft_seq_len,
                    micro_batch=args.sft_micro_batch,
                    num_batches=args.sft_eval_batches,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    is_distributed=is_distributed,
                )
            _log(
                rank,
                f"  Pre-Stage-3 SFT Val PPL: {active_csa2_mode}={pre_sft_val_fp4['sft_lm_ppl']} "
                f"({bf16_csa2_mode}={pre_sft_val_bf16['sft_lm_ppl']})",
            )

        phase5a_metrics: Dict[str, Any] = resume_extra.get("phase5a_metrics") or {"skipped": resume_phase in ("5B", "complete")}
        phase5b_metrics: Dict[str, Any] = resume_extra.get("phase5b_metrics") or {}
        post_cooldown_pretrain_kv_compare: Optional[Dict[str, Any]] = resume_extra.get("post_cooldown_pretrain_kv_compare")

        with GracefulKiller() as killer:
            # --- Step 5.2 / Phase 5A: FP4 Global KV QAT + WSD Cooldown ---
            if resume_phase not in ("5B", "complete") and args.cooldown_steps > 0:
                cooldown_shards: List[Path] = []
                cd_manifest_p = cooldown_dir / "manifest.json"
                if cd_manifest_p.exists():
                    with open(cd_manifest_p, "r", encoding="utf-8") as mf:
                        cd_mdata = json.load(mf)
                    cooldown_shards = [
                        cooldown_dir / e["filename"]
                        for e in cd_mdata.get("cooldown_train_shards", [])
                        if (cooldown_dir / e["filename"]).exists()
                    ]
                if not cooldown_shards and cooldown_dir.exists():
                    cooldown_shards = sorted(cooldown_dir.glob("cooldown_shard_*.bin"))
                if not cooldown_shards:
                    if args.cooldown_shards_dir is not None:
                        raise FileNotFoundError(
                            f"No cooldown_shard_*.bin found in --cooldown-shards-dir={cooldown_dir}"
                        )
                    cooldown_shards = [sft_train_bin]

                _log(
                    rank,
                    f"\n[Phase 5A] FP4 Global KV QAT + WSD Cooldown: {args.cooldown_steps} steps on "
                    f"{len(cooldown_shards)} cooldown shard(s) from {cooldown_dir} "
                    f"(seq_len={args.cooldown_seq_len}, micro_batch={args.cooldown_micro_batch}, "
                    f"grad_accum={args.cooldown_grad_accum}, lr={args.cooldown_lr} -> "
                    f"{args.cooldown_lr * args.cooldown_min_lr_ratio:.2e})...",
                )
                use_aux_idx_kl_5a = (not dense_control) and (float(args.aux_indexer_kl_weight) > 0.0) and (
                    not bool(getattr(raw_model.config, "csa2_use_ste_bias", False))
                )
                for n, p in raw_model.named_parameters():
                    if ".csa2_indexer." in n and not use_aux_idx_kl_5a and not bool(getattr(raw_model.config, "csa2_use_ste_bias", False)):
                        p.requires_grad = False
                    elif int(raw_model.config.num_loops) <= 1 and (n == "alpha_mix" or n.startswith("exit_gate.")):
                        p.requires_grad = False
                    else:
                        p.requires_grad = True
                raw_model.config.csa2_mode = active_csa2_mode
                trainable_5a = [(n, p) for n, p in raw_model.named_parameters() if p.requires_grad]
                trainable_5a_params = [p for _, p in trainable_5a]
                _log(
                    rank,
                    f"  [Phase 5A] csa2_use_ste_bias={getattr(raw_model.config, 'csa2_use_ste_bias', False)}, "
                    f"aux_indexer_kl_weight={args.aux_indexer_kl_weight} (detached_kl={use_aux_idx_kl_5a}), "
                    f"trainable_tensors={len(trainable_5a)}",
                )
                if args.compile_core and not getattr(raw_model, "_compiled_core_done", False):
                    raw_model.compile_core(include_prelude_coda=True)
                    raw_model._compiled_core_done = True  # type: ignore[attr-defined]
                    _log(rank, "  [Phase 5A] Enabled torch.compile on core + prelude + coda + norm + exit_gate.")

                model_5a: nn.Module = (
                    DDP(
                        raw_model,
                        device_ids=[local_rank],
                        output_device=local_rank,
                        gradient_as_bucket_view=True,
                    )
                    if is_distributed
                    else raw_model
                )
                dv2_mult_5a = (
                    float(args.cooldown_depth_v2_lr) / max(1e-12, float(args.cooldown_lr))
                    if args.cooldown_depth_v2_lr is not None
                    else 1.0
                )
                if args.fp32_master_weights:
                    opt_5a: Any = FP32MasterAdamW(
                        trainable_5a,
                        lr=args.cooldown_lr,
                        weight_decay=0.1,
                        device=device,
                        special_token_lr_mult=1.0,
                        depth_v2_lr_mult=dv2_mult_5a,
                    )
                    sched_5a = _make_cooldown_scheduler(
                        opt_5a.opt,
                        total_steps=args.cooldown_steps,
                        min_lr_ratio=args.cooldown_min_lr_ratio,
                        warmup_frac=float(args.cooldown_warmup_frac),
                    )
                    _log(
                        rank,
                        f"  [Phase 5A] Enabled FP32MasterAdamW (lr={args.cooldown_lr}, "
                        f"warmup_frac={args.cooldown_warmup_frac}, depth_v2_lr_mult={dv2_mult_5a:.2f}, "
                        f"depth_v2_params={opt_5a.depth_v2_param_count:,}).",
                    )
                else:
                    opt_5a = _make_adamw(
                        trainable_5a,
                        lr=args.cooldown_lr,
                        weight_decay=0.1,
                        device=device,
                        depth_v2_lr_mult=dv2_mult_5a,
                    )
                    sched_5a = _make_cooldown_scheduler(
                        opt_5a,
                        total_steps=args.cooldown_steps,
                        min_lr_ratio=args.cooldown_min_lr_ratio,
                        warmup_frac=float(args.cooldown_warmup_frac),
                    )
                loader_5a = DeterministicMemmapLoader(
                    cooldown_shards,
                    micro_batch=args.cooldown_micro_batch,
                    seq_len=args.cooldown_seq_len,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                )

                replay_shards: List[Path] = []
                manifest_p = pretrain_dir / "manifest.json"
                if manifest_p.exists():
                    with open(manifest_p, "r", encoding="utf-8") as mf:
                        mdata = json.load(mf)
                    replay_shards = [
                        pretrain_dir / e["filename"]
                        for e in mdata.get("train_shards", [])
                        if (pretrain_dir / e["filename"]).exists()
                    ]
                if not replay_shards and pretrain_dir.exists():
                    replay_shards = sorted(
                        set(
                            p
                            for p in list(pretrain_dir.glob("train_shard_*.bin"))
                            + list(pretrain_dir.glob("train_*.bin"))
                            if p.exists()
                        )
                    )

                replay_ratio = max(0.0, min(1.0, float(args.cooldown_pretrain_replay_ratio)))
                pretrain_cooldown_loader: Optional[DeterministicMemmapLoader] = None
                if replay_shards and replay_ratio > 0.0:
                    pretrain_cooldown_loader = DeterministicMemmapLoader(
                        replay_shards,
                        micro_batch=args.cooldown_micro_batch,
                        seq_len=args.cooldown_seq_len,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                    )
                    _log(
                        rank,
                        f"  Enabled Phase 5A pretrain replay: ratio={replay_ratio:.2f} over {len(replay_shards)} shard(s)",
                    )

                start_5a = 0
                if resume_phase == "5A":
                    start_5a = int(ckpt_meta.get("global_step", 0))
                    if ckpt_meta.get("optimizer_state_dict") is not None:
                        opt_5a.load_state_dict(ckpt_meta["optimizer_state_dict"])
                    if ckpt_meta.get("scheduler_state_dict") is not None:
                        sched_5a.load_state_dict(ckpt_meta["scheduler_state_dict"])
                    if ckpt_meta.get("loader_state_dict") is not None:
                        loader_5a.load_state_dict(ckpt_meta["loader_state_dict"])
                    if pretrain_cooldown_loader is not None and resume_extra.get("pretrain_loader_state_dict") is not None:
                        pretrain_cooldown_loader.load_state_dict(resume_extra["pretrain_loader_state_dict"])
                    _log(rank, f"  Resuming Phase 5A from step {start_5a}/{args.cooldown_steps}")

                model_5a.train()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                losses_5a: List[float] = (
                    [float(v) for v in resume_extra["losses_5a"]]
                    if (resume_phase == "5A" and isinstance(resume_extra.get("losses_5a"), list))
                    else []
                )
                lm_losses_5a: List[float] = (
                    [float(v) for v in resume_extra["lm_losses_5a"]]
                    if (resume_phase == "5A" and isinstance(resume_extra.get("lm_losses_5a"), list))
                    else []
                )
                last_per_loop_5a: Optional[List[float]] = (
                    resume_extra.get("last_per_loop_5a") if resume_phase == "5A" else None
                )
                replay_accum = 0.0
                if resume_phase == "5A":
                    replay_accum = float(resume_extra.get("replay_accum", 0.0))
                pretrain_replay_batches = int(resume_extra.get("pretrain_replay_batches", 0)) if resume_phase == "5A" else 0
                sft_cooldown_batches = int(resume_extra.get("sft_cooldown_batches", 0)) if resume_phase == "5A" else 0

                inv_accum_5a = 1.0 / float(args.cooldown_grad_accum)
                for step in range(start_5a, args.cooldown_steps):
                    opt_5a.zero_grad(set_to_none=True)
                    step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
                    step_lm_t = torch.zeros((), dtype=torch.float32, device=device)
                    last_per_loop_t: Optional[torch.Tensor] = None
                    use_pretrain_step = False
                    if pretrain_cooldown_loader is not None:
                        replay_accum += replay_ratio
                        if replay_accum >= 1.0 - 1e-9:
                            replay_accum -= 1.0
                            use_pretrain_step = True

                    active_loader = pretrain_cooldown_loader if use_pretrain_step else loader_5a
                    for micro_idx in range(args.cooldown_grad_accum):
                        assert active_loader is not None
                        x, y = active_loader.next_batch()
                        if use_pretrain_step:
                            pretrain_replay_batches += 1
                        else:
                            sft_cooldown_batches += 1
                        is_last_micro = micro_idx == args.cooldown_grad_accum - 1
                        if is_distributed and not is_last_micro:
                            with model_5a.no_sync():  # type: ignore[operator]
                                out = model_5a(input_ids=x, labels=y, compute_indexer_warmup_loss=use_aux_idx_kl_5a)
                                assert out.loss is not None
                                micro_loss_5a = out.loss
                                if use_aux_idx_kl_5a and out.indexer_kl_loss is not None:
                                    micro_loss_5a = micro_loss_5a + float(args.aux_indexer_kl_weight) * out.indexer_kl_loss
                                (micro_loss_5a * inv_accum_5a).backward()
                        else:
                            out = model_5a(input_ids=x, labels=y, compute_indexer_warmup_loss=use_aux_idx_kl_5a)
                            assert out.loss is not None
                            micro_loss_5a = out.loss
                            if use_aux_idx_kl_5a and out.indexer_kl_loss is not None:
                                micro_loss_5a = micro_loss_5a + float(args.aux_indexer_kl_weight) * out.indexer_kl_loss
                            (micro_loss_5a * inv_accum_5a).backward()

                        step_loss_t = step_loss_t + out.loss.detach().float() * inv_accum_5a
                        if out.lm_loss is not None:
                            step_lm_t = step_lm_t + out.lm_loss.detach().float() * inv_accum_5a
                        if out.per_loop_losses is not None:
                            last_per_loop_t = torch.stack([v.detach().float() for v in out.per_loop_losses])

                    if isinstance(opt_5a, FP32MasterAdamW):
                        grad_norm = opt_5a.copy_grads_and_clip(1.0)
                    else:
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_5a_params, 1.0).item())
                    if not math.isfinite(grad_norm) or not bool(torch.isfinite(step_loss_t).item()):
                        raise FloatingPointError(f"Non-finite loss/grad_norm at Phase 5A step {step}: grad_norm={grad_norm}")
                    opt_5a.step()
                    if isinstance(opt_5a, FP32MasterAdamW):
                        raw_model.tie_weights()
                    sched_5a.step()

                    mean_loss = _all_reduce_mean(float(step_loss_t.item()), device, is_distributed)
                    mean_lm = _all_reduce_mean(float(step_lm_t.item()), device, is_distributed)
                    losses_5a.append(mean_loss)
                    lm_losses_5a.append(mean_lm)

                    if step == start_5a or (step + 1) % 20 == 0 or step == args.cooldown_steps - 1:
                        if last_per_loop_t is not None:
                            last_per_loop_5a = [round(float(v), 5) for v in last_per_loop_t.tolist()]
                        lrs_5a = sched_5a.get_last_lr()
                        lr_str_5a = (
                            f"{lrs_5a[0]:.3e} (dv2={lrs_5a[-1]:.3e})"
                            if len(lrs_5a) > 2 and abs(lrs_5a[-1] - lrs_5a[0]) > 1e-12
                            else f"{lrs_5a[0]:.3e}"
                        )
                        _log(
                            rank,
                            f"  [Phase 5A step {step + 1:3d}/{args.cooldown_steps}] "
                            f"src={'pretrain' if use_pretrain_step else 'sft'} "
                            f"loss={mean_loss:.4f} lm_loss={mean_lm:.4f} grad_norm={grad_norm:.4f} "
                            f"per_loop={last_per_loop_5a} lr={lr_str_5a}",
                        )

                    if _all_reduce_stop_flag(killer, device, is_distributed):
                        _log(rank, f"  SIGTERM preemption at Phase 5A step {step + 1}; saving checkpoint...")
                        if rank == 0:
                            save_resumable_checkpoint(
                                args.output_checkpoint,
                                raw_model,
                                opt_5a,
                                sched_5a,
                                loader_5a,
                                global_step=step + 1,
                                extra_meta={
                                    "phase": "5A",
                                    "config": raw_model.config.to_dict(),
                                    "pre_sft_val_fp4": pre_sft_val_fp4,
                                    "pre_sft_val_bf16": pre_sft_val_bf16,
                                    "losses_5a": losses_5a,
                                    "lm_losses_5a": lm_losses_5a,
                                    "last_per_loop_5a": last_per_loop_5a,
                                    "replay_accum": replay_accum,
                                    "pretrain_replay_batches": pretrain_replay_batches,
                                    "sft_cooldown_batches": sft_cooldown_batches,
                                    "pretrain_loader_state_dict": (
                                        pretrain_cooldown_loader.state_dict()
                                        if pretrain_cooldown_loader is not None
                                        else None
                                    ),
                                },
                            )
                        _barrier(is_distributed)
                        clean_exit = True
                        return 0

                    if args.save_interval > 0 and (step + 1) % args.save_interval == 0 and (step + 1) < args.cooldown_steps:
                        _barrier(is_distributed)
                        if rank == 0:
                            save_resumable_checkpoint(
                                args.output_checkpoint,
                                raw_model,
                                opt_5a,
                                sched_5a,
                                loader_5a,
                                global_step=step + 1,
                                extra_meta={
                                    "phase": "5A",
                                    "config": raw_model.config.to_dict(),
                                    "pre_sft_val_fp4": pre_sft_val_fp4,
                                    "pre_sft_val_bf16": pre_sft_val_bf16,
                                    "losses_5a": losses_5a,
                                    "lm_losses_5a": lm_losses_5a,
                                    "last_per_loop_5a": last_per_loop_5a,
                                    "replay_accum": replay_accum,
                                    "pretrain_replay_batches": pretrain_replay_batches,
                                    "sft_cooldown_batches": sft_cooldown_batches,
                                    "pretrain_loader_state_dict": (
                                        pretrain_cooldown_loader.state_dict()
                                        if pretrain_cooldown_loader is not None
                                        else None
                                    ),
                                },
                            )
                        _barrier(is_distributed)

                elapsed_5a = time.perf_counter() - t0
                peak_5a = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                phase5a_metrics = {
                    "steps": int(args.cooldown_steps),
                    "pretrain_replay_ratio": float(replay_ratio if pretrain_cooldown_loader is not None else 0.0),
                    "pretrain_replay_batches": int(pretrain_replay_batches),
                    "sft_cooldown_batches": int(sft_cooldown_batches),
                    "elapsed_sec": round(elapsed_5a, 2),
                    "peak_memory_gb": round(peak_5a, 3),
                    "initial_loss": round(losses_5a[0], 5) if losses_5a else None,
                    "final_loss": round(losses_5a[-1], 5) if losses_5a else None,
                    "initial_lm_loss": round(lm_losses_5a[0], 5) if lm_losses_5a else None,
                    "final_lm_loss": round(lm_losses_5a[-1], 5) if lm_losses_5a else None,
                    "final_per_loop_losses": last_per_loop_5a,
                }
                del model_5a, opt_5a, sched_5a, loader_5a, pretrain_cooldown_loader
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _barrier(is_distributed)

            post_cooldown_pre_sft_val = evaluate_sft_validation(
                raw_model,
                sft_val_bin,
                sft_val_meta,
                csa2_mode=active_csa2_mode,
                seq_len=args.sft_seq_len,
                micro_batch=args.sft_micro_batch,
                num_batches=args.sft_eval_batches,
                rank=rank,
                world_size=world_size,
                device=device,
                is_distributed=is_distributed,
            )
            _log(
                rank,
                f"  Post-Cooldown / Pre-SFT SFT Val PPL ({active_csa2_mode}): {post_cooldown_pre_sft_val['sft_lm_ppl']}",
            )
            if pretrain_val_bin is not None and post_cooldown_pretrain_kv_compare is None:
                pc_fp4 = evaluate_pretrain_val_ppl(
                    raw_model,
                    pretrain_val_bin,
                    csa2_mode=active_csa2_mode,
                    seq_len=args.cooldown_seq_len,
                    micro_batch=min(2, args.cooldown_micro_batch),
                    num_batches=args.pretrain_eval_batches,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    is_distributed=is_distributed,
                )
                pc_bf16 = (
                    dict(pc_fp4)
                    if dense_control
                    else evaluate_pretrain_val_ppl(
                        raw_model,
                        pretrain_val_bin,
                        csa2_mode=bf16_csa2_mode,
                        seq_len=args.cooldown_seq_len,
                        micro_batch=min(2, args.cooldown_micro_batch),
                        num_batches=args.pretrain_eval_batches,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                        is_distributed=is_distributed,
                    )
                )
                post_cooldown_pretrain_kv_compare = {
                    "sparse_fp4": pc_fp4,
                    "sparse_bf16": pc_bf16,
                    "ppl_delta_fp4_minus_bf16": round(pc_fp4["lm_ppl"] - pc_bf16["lm_ppl"], 4),
                }
                _log(
                    rank,
                    f"  Post-Cooldown Pretrain Val PPL: sparse_fp4={pc_fp4['lm_ppl']} "
                    f"(per_loop={pc_fp4['per_loop_losses']}, dL={pc_fp4['delta_l_last_minus_l0']:+.5f}), "
                    f"sparse_bf16={pc_bf16['lm_ppl']}, delta={post_cooldown_pretrain_kv_compare['ppl_delta_fp4_minus_bf16']:+.4f}",
                )
                dv2_stats_5a = _inspect_depth_v2_params(raw_model)
                if dv2_stats_5a.get("has_depth_v2"):
                    _log(rank, f"  Post-Cooldown Depth-V2 Stats: {dv2_stats_5a}")

            # --- Step 5.3 / Phase 5B: Post-Training Packed SFT ---
            if resume_phase != "complete" and args.sft_steps > 0:
                _log(
                    rank,
                    f"\n[Phase 5B] Post-Training Packed SFT: {args.sft_steps} steps "
                    f"(seq_len={args.sft_seq_len}, micro_batch={args.sft_micro_batch}, "
                    f"grad_accum={args.sft_grad_accum}, lr={args.sft_lr})...",
                )
                use_aux_idx_kl_5b = (not dense_control) and (float(args.aux_indexer_kl_weight) > 0.0) and (
                    not bool(getattr(raw_model.config, "csa2_use_ste_bias", False))
                )
                for n, p in raw_model.named_parameters():
                    if ".csa2_indexer." in n and not use_aux_idx_kl_5b and not bool(getattr(raw_model.config, "csa2_use_ste_bias", False)):
                        p.requires_grad = False
                    elif int(raw_model.config.num_loops) <= 1 and (n == "alpha_mix" or n.startswith("exit_gate.")):
                        p.requires_grad = False
                    else:
                        p.requires_grad = True
                raw_model.config.csa2_mode = active_csa2_mode
                trainable_5b = [(n, p) for n, p in raw_model.named_parameters() if p.requires_grad]
                trainable_5b_params = [p for _, p in trainable_5b]
                _log(
                    rank,
                    f"  [Phase 5B] csa2_use_ste_bias={getattr(raw_model.config, 'csa2_use_ste_bias', False)}, "
                    f"aux_indexer_kl_weight={args.aux_indexer_kl_weight} (detached_kl={use_aux_idx_kl_5b}), "
                    f"trainable_tensors={len(trainable_5b)}",
                )
                if args.compile_core and not getattr(raw_model, "_compiled_core_done", False):
                    raw_model.compile_core(include_prelude_coda=True)
                    raw_model._compiled_core_done = True  # type: ignore[attr-defined]
                    _log(rank, "  [Phase 5B] Enabled torch.compile on core + prelude + coda + norm + exit_gate.")

                special_sym_report: Optional[Dict[str, Any]] = None
                if args.break_special_token_symmetry and resume_phase != "5B":
                    special_sym_report = _break_special_token_symmetry(raw_model, seed=151645, mix_orth=0.5)
                    _log(rank, f"  [Phase 5B] Broke special-token symmetry: {special_sym_report}")
                else:
                    _log(rank, f"  [Phase 5B] Special-token embeddings at start: {_inspect_special_token_embeddings(raw_model)}")

                model_5b: nn.Module = (
                    DDP(
                        raw_model,
                        device_ids=[local_rank],
                        output_device=local_rank,
                        gradient_as_bucket_view=True,
                    )
                    if is_distributed
                    else raw_model
                )
                dv2_mult_5b = (
                    float(args.sft_depth_v2_lr) / max(1e-12, float(args.sft_lr))
                    if args.sft_depth_v2_lr is not None
                    else 1.0
                )
                if args.fp32_master_weights:
                    opt_5b: Any = FP32MasterAdamW(
                        trainable_5b,
                        lr=args.sft_lr,
                        weight_decay=0.1,
                        device=device,
                        special_token_lr_mult=float(args.special_token_lr_mult),
                        depth_v2_lr_mult=dv2_mult_5b,
                    )
                    sched_5b = _make_cooldown_scheduler(
                        opt_5b.opt,
                        total_steps=args.sft_steps,
                        min_lr_ratio=args.sft_min_lr_ratio,
                        warmup_frac=0.1,
                    )
                    _log(
                        rank,
                        f"  [Phase 5B] Enabled FP32MasterAdamW (lr={args.sft_lr}, embed_wd=0.0, "
                        f"special_token_lr_mult={args.special_token_lr_mult} on rows 151643..151668, "
                        f"depth_v2_lr_mult={dv2_mult_5b:.2f}, depth_v2_params={opt_5b.depth_v2_param_count:,}).",
                    )
                else:
                    opt_5b = _make_adamw(
                        trainable_5b,
                        lr=args.sft_lr,
                        weight_decay=0.1,
                        device=device,
                        no_embed_decay=True,
                        depth_v2_lr_mult=dv2_mult_5b,
                    )
                    sched_5b = _make_cooldown_scheduler(
                        opt_5b,
                        total_steps=args.sft_steps,
                        min_lr_ratio=args.sft_min_lr_ratio,
                        warmup_frac=0.1,
                    )
                loader_5b = _open_sft_loader(
                    sft_train_bin,
                    sft_train_meta,
                    micro_batch=args.sft_micro_batch,
                    seq_len=args.sft_seq_len,
                    pad_token_id=raw_model.config.eos_token_id,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                )

                start_5b = 0
                losses_5b: List[float] = []
                lm_losses_5b: List[float] = []
                last_per_loop_5b: Optional[List[float]] = None
                last_engram_alpha_5b: Optional[float] = None
                prior_masked_5b = 0
                prior_active_5b = 0
                if resume_phase == "5B":
                    start_5b = int(ckpt_meta.get("global_step", 0))
                    if ckpt_meta.get("optimizer_state_dict") is not None:
                        opt_5b.load_state_dict(ckpt_meta["optimizer_state_dict"])
                    if ckpt_meta.get("scheduler_state_dict") is not None:
                        sched_5b.load_state_dict(ckpt_meta["scheduler_state_dict"])
                    if ckpt_meta.get("loader_state_dict") is not None:
                        loader_5b.load_state_dict(ckpt_meta["loader_state_dict"])
                    if isinstance(resume_extra.get("losses_5b"), list):
                        losses_5b = [float(v) for v in resume_extra["losses_5b"]]
                    if isinstance(resume_extra.get("lm_losses_5b"), list):
                        lm_losses_5b = [float(v) for v in resume_extra["lm_losses_5b"]]
                    last_per_loop_5b = resume_extra.get("last_per_loop_5b")
                    last_engram_alpha_5b = resume_extra.get("last_engram_alpha_5b")
                    prior_masked_5b = int(resume_extra.get("total_sft_masked", 0))
                    prior_active_5b = int(resume_extra.get("total_sft_active", 0))
                    _log(rank, f"  Resuming Phase 5B from step {start_5b}/{args.sft_steps}")

                model_5b.train()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                total_sft_masked_t = torch.tensor(prior_masked_5b, dtype=torch.int64, device=device)
                total_sft_active_t = torch.tensor(prior_active_5b, dtype=torch.int64, device=device)
                verified_first_batch_info: Optional[Dict[str, Any]] = None
                inv_accum_5b = 1.0 / float(args.sft_grad_accum)

                for step in range(start_5b, args.sft_steps):
                    opt_5b.zero_grad(set_to_none=True)
                    step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
                    step_lm_t = torch.zeros((), dtype=torch.float32, device=device)
                    last_per_loop_t: Optional[torch.Tensor] = None
                    last_engram_t: Optional[torch.Tensor] = None

                    for micro_idx in range(args.sft_grad_accum):
                        x, y, pos_ids, mask_4d = loader_5b.next_batch()
                        if step == start_5b and micro_idx == 0:
                            verified_first_batch_info = _verify_packed_sft_batch(x, y, pos_ids, mask_4d)
                            _log(rank, f"  Verified PackedSFT batch invariants: {verified_first_batch_info}")
                        is_masked = y == -100
                        masked_count = is_masked.sum()
                        total_sft_masked_t = total_sft_masked_t + masked_count
                        total_sft_active_t = total_sft_active_t + (y.numel() - masked_count)

                        is_last_micro = micro_idx == args.sft_grad_accum - 1
                        if is_distributed and not is_last_micro:
                            with model_5b.no_sync():  # type: ignore[operator]
                                out = model_5b(
                                    input_ids=x,
                                    labels=y,
                                    position_ids=pos_ids,
                                    attention_mask=mask_4d,
                                    compute_indexer_warmup_loss=use_aux_idx_kl_5b,
                                )
                                assert out.loss is not None
                                micro_loss_5b = out.loss
                                if use_aux_idx_kl_5b and out.indexer_kl_loss is not None:
                                    micro_loss_5b = micro_loss_5b + float(args.aux_indexer_kl_weight) * out.indexer_kl_loss
                                (micro_loss_5b * inv_accum_5b).backward()
                        else:
                            out = model_5b(
                                input_ids=x,
                                labels=y,
                                position_ids=pos_ids,
                                attention_mask=mask_4d,
                                compute_indexer_warmup_loss=use_aux_idx_kl_5b,
                            )
                            assert out.loss is not None
                            micro_loss_5b = out.loss
                            if use_aux_idx_kl_5b and out.indexer_kl_loss is not None:
                                micro_loss_5b = micro_loss_5b + float(args.aux_indexer_kl_weight) * out.indexer_kl_loss
                            (micro_loss_5b * inv_accum_5b).backward()

                        step_loss_t = step_loss_t + out.loss.detach().float() * inv_accum_5b
                        if out.lm_loss is not None:
                            step_lm_t = step_lm_t + out.lm_loss.detach().float() * inv_accum_5b
                        if out.per_loop_losses is not None:
                            last_per_loop_t = torch.stack([v.detach().float() for v in out.per_loop_losses])
                        if out.engram_gate_mean is not None:
                            last_engram_t = out.engram_gate_mean.detach().float()

                    if isinstance(opt_5b, FP32MasterAdamW):
                        grad_norm = opt_5b.copy_grads_and_clip(1.0)
                    else:
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_5b_params, 1.0).item())
                    if not math.isfinite(grad_norm) or not bool(torch.isfinite(step_loss_t).item()):
                        raise FloatingPointError(f"Non-finite loss/grad_norm at Phase 5B SFT step {step}: grad_norm={grad_norm}")
                    opt_5b.step()
                    if isinstance(opt_5b, FP32MasterAdamW):
                        raw_model.tie_weights()
                    sched_5b.step()

                    mean_loss = _all_reduce_mean(float(step_loss_t.item()), device, is_distributed)
                    mean_lm = _all_reduce_mean(float(step_lm_t.item()), device, is_distributed)
                    losses_5b.append(mean_loss)
                    lm_losses_5b.append(mean_lm)

                    if step == start_5b or (step + 1) % 25 == 0 or step == args.sft_steps - 1:
                        if last_per_loop_t is not None:
                            last_per_loop_5b = [round(float(v), 5) for v in last_per_loop_t.tolist()]
                        if last_engram_t is not None:
                            last_engram_alpha_5b = round(float(last_engram_t.item()), 4)
                        lrs_5b = sched_5b.get_last_lr()
                        lr_str_5b = (
                            f"{lrs_5b[0]:.3e} (dv2={lrs_5b[-1]:.3e})"
                            if len(lrs_5b) > 2 and abs(lrs_5b[-1] - lrs_5b[0]) > 1e-12
                            else f"{lrs_5b[0]:.3e}"
                        )
                        _log(
                            rank,
                            f"  [Phase 5B SFT step {step + 1:3d}/{args.sft_steps}] "
                            f"loss={mean_loss:.4f} lm_loss={mean_lm:.4f} grad_norm={grad_norm:.4f} "
                            f"per_loop={last_per_loop_5b} engram_alpha={last_engram_alpha_5b} "
                            f"lr={lr_str_5b}",
                        )
                    if (step + 1) % 250 == 0 or step == args.sft_steps - 1:
                        _log(rank, f"  [Phase 5B special-tok cos @ step {step + 1}] {_inspect_special_token_embeddings(raw_model)}")

                    def _phase5b_extra_meta() -> Dict[str, Any]:
                        return {
                            "phase": "5B",
                            "config": raw_model.config.to_dict(),
                            "pre_sft_val_fp4": pre_sft_val_fp4,
                            "pre_sft_val_bf16": pre_sft_val_bf16,
                            "phase5a_metrics": phase5a_metrics,
                            "post_cooldown_pretrain_kv_compare": post_cooldown_pretrain_kv_compare,
                            "losses_5b": losses_5b,
                            "lm_losses_5b": lm_losses_5b,
                            "last_per_loop_5b": last_per_loop_5b,
                            "last_engram_alpha_5b": last_engram_alpha_5b,
                            "total_sft_masked": int(total_sft_masked_t.item()),
                            "total_sft_active": int(total_sft_active_t.item()),
                        }

                    if _all_reduce_stop_flag(killer, device, is_distributed):
                        _log(rank, f"  SIGTERM preemption at Phase 5B SFT step {step + 1}; saving checkpoint...")
                        if rank == 0:
                            save_resumable_checkpoint(
                                args.output_checkpoint,
                                raw_model,
                                opt_5b,
                                sched_5b,
                                loader_5b,
                                global_step=step + 1,
                                extra_meta=_phase5b_extra_meta(),
                            )
                        _barrier(is_distributed)
                        clean_exit = True
                        return 0

                    if args.save_interval > 0 and (step + 1) % args.save_interval == 0 and (step + 1) < args.sft_steps:
                        _barrier(is_distributed)
                        if rank == 0:
                            save_resumable_checkpoint(
                                args.output_checkpoint,
                                raw_model,
                                opt_5b,
                                sched_5b,
                                loader_5b,
                                global_step=step + 1,
                                extra_meta=_phase5b_extra_meta(),
                            )
                        _barrier(is_distributed)

                total_sft_masked = int(total_sft_masked_t.item())
                total_sft_active = int(total_sft_active_t.item())
                elapsed_5b = time.perf_counter() - t0
                peak_5b = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                phase5b_metrics = {
                    "steps": int(args.sft_steps),
                    "elapsed_sec": round(elapsed_5b, 2),
                    "peak_memory_gb": round(peak_5b, 3),
                    "initial_loss": round(losses_5b[0], 5) if losses_5b else None,
                    "final_loss": round(losses_5b[-1], 5) if losses_5b else None,
                    "initial_lm_loss": round(lm_losses_5b[0], 5) if lm_losses_5b else None,
                    "final_lm_loss": round(lm_losses_5b[-1], 5) if lm_losses_5b else None,
                    "final_per_loop_losses": last_per_loop_5b,
                    "final_engram_gate_mean": last_engram_alpha_5b,
                    "verified_batch_invariants": verified_first_batch_info,
                    "rank0_masked_prompt_pad_tokens": total_sft_masked,
                    "rank0_active_response_tokens": total_sft_active,
                }
                del model_5b, opt_5b, sched_5b, loader_5b
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _barrier(is_distributed)

        # Persist trained Stage 3 weights immediately after Phase 5B before verification sweeps
        raw_model.eval()
        if resume_phase != "complete" and rank == 0:
            save_resumable_checkpoint(
                args.output_checkpoint,
                raw_model,
                optimizer=None,
                scheduler=None,
                loader=None,
                global_step=args.cooldown_steps + args.sft_steps,
                extra_meta={
                    "stage": "stage3_final_fp4_sft",
                    "phase": "complete",
                    "config": raw_model.config.to_dict(),
                    "fp8_enabled": raw_model.fp8_enabled,
                    "phase5a_metrics": phase5a_metrics,
                    "phase5b_metrics": phase5b_metrics,
                    "post_cooldown_pretrain_kv_compare": post_cooldown_pretrain_kv_compare,
                },
            )
            _log(rank, f"\nSaved final Stage 3 checkpoint (post-Phase 5B) -> {args.output_checkpoint}")
        _barrier(is_distributed)

        # --- Final Quantitative Verification ---

        _log(rank, f"\n[Verify 1/3] Evaluating Post-SFT Validation Loss/PPL (`{active_csa2_mode}` vs `{bf16_csa2_mode}`)...")
        post_sft_val_fp4 = evaluate_sft_validation(
            raw_model,
            sft_val_bin,
            sft_val_meta,
            csa2_mode=active_csa2_mode,
            seq_len=args.sft_seq_len,
            micro_batch=args.sft_micro_batch,
            num_batches=args.sft_eval_batches,
            rank=rank,
            world_size=world_size,
            device=device,
            is_distributed=is_distributed,
        )
        post_sft_val_bf16 = (
            dict(post_sft_val_fp4)
            if dense_control
            else evaluate_sft_validation(
                raw_model,
                sft_val_bin,
                sft_val_meta,
                csa2_mode=bf16_csa2_mode,
                seq_len=args.sft_seq_len,
                micro_batch=args.sft_micro_batch,
                num_batches=args.sft_eval_batches,
                rank=rank,
                world_size=world_size,
                device=device,
                is_distributed=is_distributed,
            )
        )
        _log(
            rank,
            f"  SFT Val PPL ({active_csa2_mode}): {pre_sft_val_fp4['sft_lm_ppl']} -> {post_sft_val_fp4['sft_lm_ppl']} "
            f"(per_loop={post_sft_val_fp4['per_loop_sft_losses']}, dL={post_sft_val_fp4['delta_l_last_minus_l0']:+.5f}, "
            f"{bf16_csa2_mode}={post_sft_val_bf16['sft_lm_ppl']})",
        )

        pretrain_kv_compare: Optional[Dict[str, Any]] = None
        if pretrain_val_bin is not None:
            _log(rank, f"\n[Verify 2/3] Comparing `{active_csa2_mode}` vs `{bf16_csa2_mode}` on pretrain val shard...")
            pt_fp4 = evaluate_pretrain_val_ppl(
                raw_model,
                pretrain_val_bin,
                csa2_mode=active_csa2_mode,
                seq_len=args.sft_seq_len,
                micro_batch=args.sft_micro_batch,
                num_batches=args.pretrain_eval_batches,
                rank=rank,
                world_size=world_size,
                device=device,
                is_distributed=is_distributed,
            )
            pt_bf16 = (
                dict(pt_fp4)
                if dense_control
                else evaluate_pretrain_val_ppl(
                    raw_model,
                    pretrain_val_bin,
                    csa2_mode=bf16_csa2_mode,
                    seq_len=args.sft_seq_len,
                    micro_batch=args.sft_micro_batch,
                    num_batches=args.pretrain_eval_batches,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    is_distributed=is_distributed,
                )
            )
            pretrain_kv_compare = {
                "sparse_fp4": pt_fp4,
                "sparse_bf16": pt_bf16,
                "ppl_delta_fp4_minus_bf16": round(pt_fp4["lm_ppl"] - pt_bf16["lm_ppl"], 4),
            }
            _log(
                rank,
                f"  Pretrain Val PPL: {active_csa2_mode}={pt_fp4['lm_ppl']}, {bf16_csa2_mode}={pt_bf16['lm_ppl']}",
            )

        inference_metrics: Dict[str, Any] = {"skipped": "dense_control"} if dense_control else {}
        if not dense_control:
            _log(
                rank,
                f"\n[Verify 3/4] Testing Packed Triton FP4 KV Inference + CDF Early Exit "
                f"(q_threshold={args.early_exit_q} vs 1.0)...",
            )
            if rank == 0:
                inference_metrics = evaluate_triton_fp4_and_early_exit(
                    raw_model,
                    sft_val_bin,
                    sft_val_meta,
                    seq_len=args.sft_seq_len,
                    micro_batch=args.sft_micro_batch,
                    num_batches=min(6, args.sft_eval_batches),
                    early_exit_q=args.early_exit_q,
                    group_size=args.fp4_group_size,
                    device=device,
                )
                _log(rank, f"  Triton FP4 Inference & Early Exit Metrics: {inference_metrics}")
            _barrier(is_distributed)

        post_stage3_niah_8k_fp4: Dict[str, Any] = {"skipped": bool(args.skip_niah)}
        post_stage3_indexer: Optional[Dict[str, Any]] = None
        post_stage3_exit_probs: Optional[List[float]] = None
        raw_model.eval()
        raw_model.config.csa2_mode = active_csa2_mode
        if not dense_control:
            _log(rank, "\n[Verify 4/4] Checking Post-Stage-3 Frozen Indexer Drift (8K FP4 NIAH, Indexer KL/Recall, Exit Probs)...")
            try:
                _scripts_dir = str(Path(__file__).resolve().parent)
                if _scripts_dir not in sys.path:
                    sys.path.insert(0, _scripts_dir)
                from train_stage2_csa2 import evaluate_indexer_kl_and_recall, evaluate_niah  # noqa: E402

                if not args.skip_niah:
                    post_stage3_niah_8k_fp4 = evaluate_niah(
                        raw_model,
                        model_id=args.model_id,
                        lengths=[8192],
                        depths=[0.1, 0.3, 0.5, 0.7, 0.9],
                        device=device,
                        rank=rank,
                        world_size=world_size,
                        is_distributed=is_distributed,
                    )
                    _log(rank, f"  Post-Stage-3 8K FP4 NIAH: {post_stage3_niah_8k_fp4.get('by_length')}")
                if pretrain_val_bin is not None:
                    post_stage3_indexer = evaluate_indexer_kl_and_recall(
                        raw_model,
                        pretrain_val_bin,
                        seq_len=min(4096, args.cooldown_seq_len),
                        micro_batch=2,
                        num_batches=4,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                        is_distributed=is_distributed,
                    )
                    _log(rank, f"  Post-Stage-3 Indexer KL/Recall: {post_stage3_indexer}")
                    if rank == 0:
                        ep_loader = DeterministicMemmapLoader(
                            [pretrain_val_bin],
                            micro_batch=1,
                            seq_len=min(8192, args.cooldown_seq_len),
                            rank=0,
                            world_size=1,
                            device=device,
                        )
                        ep_acc = torch.zeros(raw_model.config.num_loops, dtype=torch.float64, device=device)
                        with torch.no_grad():
                            for _ in range(4):
                                ex, _ = ep_loader.next_batch()
                                eout = raw_model(input_ids=ex, labels=None, q_threshold=1.0)
                                if eout.exit_probs is not None:
                                    ep_acc += eout.exit_probs.float().mean(dim=(0, 1)).double()
                        post_stage3_exit_probs = [round(float(v / 4.0), 4) for v in ep_acc.tolist()]
                        _log(rank, f"  Post-Stage-3 Mean Exit Probs (8K sparse_fp4): {post_stage3_exit_probs}")
            except Exception as _exc:
                _log(rank, f"  [WARN] Post-Stage-3 NIAH/Indexer drift check raised: {_exc}")
            _barrier(is_distributed)

        post_sft_stop_token_gate: Optional[Dict[str, Any]] = None
        if args.sft_steps > 0:
            _log(rank, "\n[Verify 5/5] Running Post-SFT Special-Token Separation & Clean `<|im_end|>` Stop Gate...")
            if rank == 0:
                try:
                    check_tc = "agent" in str(sft_dir).lower() or "code" in str(sft_dir).lower()
                    post_sft_stop_token_gate = _run_post_sft_stop_token_gate(
                        raw_model,
                        model_id=args.model_id,
                        check_tool_call_sep=check_tc,
                        device=device,
                        csa2_mode=active_csa2_mode,
                    )
                    _log(rank, f"  Post-SFT Stop-Token Gate: {json.dumps(post_sft_stop_token_gate, indent=2)}")
                except Exception as _exc:
                    post_sft_stop_token_gate = {"passed": False, "error": str(_exc)}
                    _log(rank, f"  [WARN] Post-SFT Stop-Token Gate raised: {_exc}")
            _barrier(is_distributed)

        if rank == 0:
            report = {
                "config": {
                    "model_id": args.model_id,
                    "world_size": world_size,
                    "fp8_enabled": bool(raw_model.fp8_enabled),
                    "fp8_format": args.fp8_format if raw_model.fp8_enabled else None,
                    "model_config": raw_model.config.to_dict(),
                    "stage2_source": ckpt_meta.get("source"),
                    "fp32_master_weights": bool(args.fp32_master_weights),
                    "break_special_token_symmetry": bool(args.break_special_token_symmetry),
                    "special_token_lr_mult": float(args.special_token_lr_mult),
                },
                "step5_1_triton_fp4_kernel": fp4_kernel_metrics,
                "cross_loop_topk_jaccard": cross_loop_jaccard_metrics,
                "phase5a_fp4_qat_cooldown": phase5a_metrics,
                "post_cooldown_pretrain_kv_compare": post_cooldown_pretrain_kv_compare,
                "phase5b_packed_sft": phase5b_metrics,
                "sft_validation": {
                    "pre_stage3_sparse_fp4": pre_sft_val_fp4,
                    "pre_stage3_sparse_bf16": pre_sft_val_bf16,
                    "post_cooldown_pre_sft_sparse_fp4": post_cooldown_pre_sft_val,
                    "post_sft_sparse_fp4": post_sft_val_fp4,
                    "post_sft_sparse_bf16": post_sft_val_bf16,
                    "sft_ppl_improvement": round(pre_sft_val_fp4["sft_lm_ppl"] - post_sft_val_fp4["sft_lm_ppl"], 4),
                    "fp4_vs_bf16_sft_ppl_delta": round(
                        post_sft_val_fp4["sft_lm_ppl"] - post_sft_val_bf16["sft_lm_ppl"], 4
                    ),
                },
                "pretrain_validation_fp4_vs_bf16": pretrain_kv_compare,
                "triton_fp4_inference_and_early_exit": inference_metrics,
                "post_stage3_niah_8k_fp4": post_stage3_niah_8k_fp4,
                "post_stage3_indexer": post_stage3_indexer,
                "post_stage3_exit_probs": post_stage3_exit_probs,
                "post_sft_stop_token_gate": post_sft_stop_token_gate,
                "depth_v2_param_stats": _inspect_depth_v2_params(raw_model),
                "output_checkpoint": str(args.output_checkpoint),
            }
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            args.output_checkpoint.with_name(f".{args.output_checkpoint.stem}.DONE").write_text(
                f"stage3 complete step={args.cooldown_steps + args.sft_steps}\n", encoding="utf-8"
            )
            _log(rank, f"\nSaved final Stage 3 checkpoint -> {args.output_checkpoint}")
            _log(rank, f"Saved Milestone 5 metrics -> {args.output_json}")
            _log(rank, "MILESTONE 5 (STAGE 3 FP4 QAT + PACKED SFT) COMPLETED SUCCESSFULLY.")

        clean_exit = True
        return 0
    finally:
        if clean_exit and is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
