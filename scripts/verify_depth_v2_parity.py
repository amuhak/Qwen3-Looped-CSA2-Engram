#!/usr/bin/env python3
"""Verify exact Step-0 parity (`max_abs_logit_diff == 0.0`) for Depth-V2 fork + FastLoopedDecoder + FP32MasterAdamW.

Supports both:
  1) Synthetic small-config local unit test (`--synthetic`, runs in < 5s on CPU), AND
  2) Real checkpoint parity check on `checkpoints_scale_stage3/stage3a_post_cooldown.pt` on `ice-cpu` (`0 GPU-h`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_inference import FastLoopedDecoder  # noqa: E402
from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from train_stage3_fp4_and_sft import FP32MasterAdamW, _inspect_depth_v2_params, load_stage_checkpoint_smart  # noqa: E402


@torch.no_grad()
def _check_parity(
    base_model: Qwen3LoopedCSAEngram,
    dv2_model: Qwen3LoopedCSAEngram,
    *,
    seq_len: int,
    gen_steps: int,
    device: torch.device,
) -> None:
    base_model.eval()
    dv2_model.eval()
    base_model.config.csa2_mode = "sparse_fp4"
    dv2_model.config.csa2_mode = "sparse_fp4"
    if device.type == "cpu":
        base_model.config.ce_backend = "tiled_python"
        dv2_model.config.ce_backend = "tiled_python"

    gen = torch.Generator(device="cpu").manual_seed(2026)
    vocab = int(base_model.config.vocab_size)
    x = torch.randint(10, min(vocab - 10, 50000), (2, seq_len), generator=gen, dtype=torch.long).to(device)
    y = x.clone()

    # 1. Exact Step-0 full-sequence forward parity (logits + per_loop_losses)
    out_base_l = base_model(input_ids=x, labels=None, q_threshold=1.0)
    out_dv2_l = dv2_model(input_ids=x, labels=None, q_threshold=1.0)
    out_base = base_model(input_ids=x, labels=y, q_threshold=1.0)
    out_dv2 = dv2_model(input_ids=x, labels=y, q_threshold=1.0)

    max_logit_diff = float((out_base_l.logits.float() - out_dv2_l.logits.float()).abs().max().item())
    base_pl = [round(float(v.item()), 6) for v in (out_base.per_loop_losses or [])]
    dv2_pl = [round(float(v.item()), 6) for v in (out_dv2.per_loop_losses or [])]
    max_pl_diff = max(abs(a - b) for a, b in zip(base_pl, dv2_pl)) if base_pl else 0.0

    print(
        f"[Step-0 Full Forward Parity] max_abs_logit_diff={max_logit_diff:.8f} | "
        f"base_per_loop={base_pl} | dv2_per_loop={dv2_pl} | max_pl_diff={max_pl_diff:.8f}",
        flush=True,
    )
    assert max_logit_diff == 0.0, f"Expected exact 0.0 Step-0 logit diff, got {max_logit_diff}!"
    assert max_pl_diff == 0.0, f"Expected exact 0.0 Step-0 per-loop loss diff, got {max_pl_diff}!"

    # 2. FastLoopedDecoder incremental decode parity (Step 0: Base vs Depth-V2 AND non-zero LoRA parity!)
    dec_base = FastLoopedDecoder(base_model, pad_token_id=0, compile_decode=False, use_sparse_gather=True)
    dec_dv2 = FastLoopedDecoder(dv2_model, pad_token_id=0, compile_decode=False, use_sparse_gather=True)
    prompts = [x[0, : max(8, seq_len // 2)].tolist(), x[1, : max(8, seq_len // 2) - 2].tolist()]
    out_ids_b = dec_base.generate_batch(prompts, max_new_tokens=gen_steps, stop_token_ids=[], device=device, temperature=0.0)
    out_ids_d = dec_dv2.generate_batch(prompts, max_new_tokens=gen_steps, stop_token_ids=[], device=device, temperature=0.0)
    assert out_ids_b == out_ids_d, f"Step-0 FastLoopedDecoder token mismatch: {out_ids_b} != {out_ids_d}"
    print(f"[Step-0 FastLoopedDecoder Parity] Exact {gen_steps}-token greedy match across batch=2!", flush=True)

    # 3. Verify FastLoopedDecoder matches full forward when Depth-V2 LoRA B & residual scales are NON-ZERO!
    dv2_copy = dv2_model
    for layer in dv2_copy.core:
        if getattr(layer, "loop_res_scale_attn", None) is not None:
            layer.loop_res_scale_attn.data.copy_(torch.tensor([1.0, 0.9, 1.1], dtype=layer.loop_res_scale_attn.dtype))
        if getattr(layer, "loop_res_scale_mlp", None) is not None:
            layer.loop_res_scale_mlp.data.copy_(torch.tensor([1.0, 1.05, 0.95], dtype=layer.loop_res_scale_mlp.dtype))
        for mod in (
            getattr(layer.self_attn, "q_loop_lora", None),
            getattr(layer.self_attn, "o_loop_lora", None),
            getattr(layer.mlp, "gate_loop_lora", None),
            getattr(layer.mlp, "up_loop_lora", None),
            getattr(layer.mlp, "down_loop_lora", None),
        ):
            if mod is not None:
                mod.lora_b.data.fill_(0.01)

    seq_p = x[:1, : max(12, seq_len // 2)]
    dec_nz = FastLoopedDecoder(dv2_copy, pad_token_id=0, compile_decode=False, use_sparse_gather=True)
    attn_m = torch.ones_like(seq_p)
    pos_m = torch.arange(seq_p.shape[1], device=device).unsqueeze(0)
    logits_pf, st = dec_nz.prefill_to_static_state(seq_p, attn_m, pos_m, max_new_tokens=4)
    next_tok = logits_pf.argmax(dim=-1, keepdim=True)
    logits_dec1 = dec_nz.decode_one_token(next_tok, st)
    full_seq = torch.cat([seq_p, next_tok], dim=1)
    logits_full = dv2_copy(input_ids=full_seq, q_threshold=1.0).logits[:, -1, :]
    nz_diff = float((logits_dec1.float() - logits_full.float()).abs().max().item())
    nz_cos = float(torch.nn.functional.cosine_similarity(logits_dec1.float(), logits_full.float(), dim=-1).min().item())
    nz_top1 = bool((logits_dec1.argmax(dim=-1) == logits_full.argmax(dim=-1)).all().item())
    print(
        f"[Non-Zero Depth-V2 FastLoopedDecoder vs Full Forward] max_abs_diff={nz_diff:.6f} cos={nz_cos:.6f} top1_match={nz_top1}",
        flush=True,
    )
    assert nz_top1 and nz_cos >= 0.999, f"Non-zero Depth-V2 FastLoopedDecoder diverged: diff={nz_diff}, cos={nz_cos}"


def _check_optimizer_groups(model: Qwen3LoopedCSAEngram, device: torch.device) -> None:
    for n, p in model.named_parameters():
        p.requires_grad_(not (".csa2_indexer." in n))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = FP32MasterAdamW(
        trainable,
        lr=2.5e-5,
        weight_decay=0.1,
        device=device,
        special_token_lr_mult=5.0,
        depth_v2_lr_mult=6.0,
    )
    group_info = [
        (g.get("group_name"), g["lr"], g["weight_decay"], sum(p.numel() for p in g["params"]))
        for g in opt.param_groups
    ]
    print(f"[FP32MasterAdamW Decoupled LR Groups] {group_info}", flush=True)
    dv2_groups = [g for g in opt.param_groups if str(g.get("group_name", "")).startswith("depth_v2")]
    assert len(dv2_groups) == 2, f"Expected 2 depth_v2 param groups (decay + no_decay), got {dv2_groups}"
    assert abs(dv2_groups[0]["lr"] - 1.5e-4) < 1e-10, f"Unexpected depth_v2 lr: {dv2_groups[0]['lr']}"
    assert opt.depth_v2_param_count > 0, "Expected > 0 depth_v2 params!"
    print(f"[Depth-V2 Param Count] {opt.depth_v2_param_count:,} params at 6.0x LR (1.5e-4 vs 2.5e-5)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--loop-lora-rank", type=int, default=16)
    parser.add_argument("--loop-lora-alpha", type=float, default=32.0)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.synthetic or args.checkpoint is None:
        cfg_base = Qwen3LoopedCSAEngramConfig(
            vocab_size=2048,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=6,
            num_prelude_layers=1,
            num_core_layers=4,
            num_coda_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_loops=3,
            engram_enabled=True,
            engram_table_size=257,
            engram_head_dim=16,
            engram_inject_core_indices=(0, 2),
            csa2_mode="sparse_fp4",
            csa2_top_k=16,
            csa2_local_window=8,
            csa2_indexer_dim=16,
        )
        torch.manual_seed(42)
        base_model = Qwen3LoopedCSAEngram(cfg_base).to(device=device, dtype=torch.bfloat16)
        enable_csa2_indexers(base_model)
        base_model.alpha_mix.data = base_model.alpha_mix.data.float()
        base_model.rotary_emb.inv_freq = base_model.rotary_emb.inv_freq.float()

        cfg_dv2 = Qwen3LoopedCSAEngramConfig(**cfg_base.to_dict())
        cfg_dv2.loop_conditioned_norms = True
        cfg_dv2.loop_lora_rank = int(args.loop_lora_rank)
        cfg_dv2.loop_lora_alpha = float(args.loop_lora_alpha)
        cfg_dv2.csa2_refresh_local_kv = False
        cfg_dv2.loop_loss_weights = (0.05, 0.15, 0.80)
        cfg_dv2.exit_kl_beta = 0.0

        dv2_model = Qwen3LoopedCSAEngram(cfg_dv2).to(device=device, dtype=torch.bfloat16)
        enable_csa2_indexers(dv2_model)
        dv2_model.alpha_mix.data = dv2_model.alpha_mix.data.float()
        dv2_model.rotary_emb.inv_freq = dv2_model.rotary_emb.inv_freq.float()
        dv2_model.load_state_dict(base_model.state_dict(), strict=False)
        dv2_model.tie_weights()
        copied = dv2_model.init_depth_v2_from_loop0()
        print(f"[Synthetic Depth-V2] copied={copied} norms; stats={_inspect_depth_v2_params(dv2_model)}", flush=True)
        _check_optimizer_groups(dv2_model, device)
        _check_parity(base_model, dv2_model, seq_len=args.seq_len, gen_steps=6, device=device)
    else:
        print(f"[Real Checkpoint Parity] Loading vanilla {args.checkpoint}...", flush=True)
        base_model, _ = load_stage_checkpoint_smart(
            args.checkpoint,
            model_id="Qwen/Qwen3-0.6B-Base",
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
        )
        print(f"[Real Checkpoint Parity] Loading Depth-V2 fork of {args.checkpoint}...", flush=True)
        dv2_model, _ = load_stage_checkpoint_smart(
            args.checkpoint,
            model_id="Qwen/Qwen3-0.6B-Base",
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
            config_overrides={
                "loop_conditioned_norms": True,
                "loop_lora_rank": int(args.loop_lora_rank),
                "loop_lora_alpha": float(args.loop_lora_alpha),
                "csa2_refresh_local_kv": False,
                "loop_loss_weights": (0.05, 0.15, 0.80),
                "exit_kl_beta": 0.0,
            },
        )
        print(f"[Real Depth-V2 Stats] {_inspect_depth_v2_params(dv2_model)}", flush=True)
        assert dv2_model.config.csa2_refresh_local_kv is False, "Proposal #3 must stay OFF!"
        _check_optimizer_groups(dv2_model, device)
        _check_parity(base_model, dv2_model, seq_len=args.seq_len, gen_steps=4, device=device)

    print("ALL DEPTH-V2 PARITY & OPTIMIZER CHECKS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
