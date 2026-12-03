#!/usr/bin/env python3
"""0-GPU-h CPU verification gates for Track A (Step 4 Dense R=1 Control) & Track C (Frozen-Core Dr. GRPO)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from train_stage3_fp4_and_sft import FP32MasterAdamW, load_stage_checkpoint_smart  # noqa: E402


def test_frozen_core_r1_invariance() -> None:
    print("=== Gate 1: Frozen-Core RL exact R=1 invariance ===", flush=True)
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
        head_dim=16,
        num_loops=3,
        engram_enabled=True,
        engram_table_size=101,
        engram_head_dim=8,
        engram_num_heads=2,
        csa2_mode="sparse_fp4",
        csa2_indexer_dim=8,
        csa2_top_k=8,
        csa2_local_window=4,
        csa2_fp4_group_size=16,
        loop_conditioned_norms=True,
        loop_lora_rank=4,
        loop_lora_alpha=8.0,
    )
    torch.manual_seed(42)
    model = Qwen3LoopedCSAEngram(cfg).to(dtype=torch.float32)
    # Initialize LoRA B non-zero slightly so gradients flow into A & B immediately
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "_loop_lora.lora_b" in name:
                p.normal_(0.0, 0.02)

    x = torch.randint(0, 256, (2, 12))
    y = x.clone()

    model.eval()
    with torch.no_grad():
        model.config.num_loops = 1
        r1_before = model(input_ids=x, q_threshold=1.0).logits.clone()
        model.config.num_loops = 3
        r3_before = model(input_ids=x, q_threshold=1.0).logits.clone()

    # Apply exact Frozen-Core freezing logic from train_grpo_and_calibrate_exit.py
    _LOOP_GT0_SUBSTRINGS = (
        "_loop_lora.",
        ".extra_input_layernorms.",
        ".extra_post_attention_layernorms.",
        ".loop_res_scale_attn",
        ".loop_res_scale_mlp",
        ".local_kv_gate",
    )
    hooks = []
    trainable = 0
    for name, p in model.named_parameters():
        is_loop_gt0 = (name == "alpha_mix") or any(s in name for s in _LOOP_GT0_SUBSTRINGS)
        if is_loop_gt0:
            p.requires_grad_(True)
            if ".loop_res_scale_attn" in name or ".loop_res_scale_mlp" in name:
                hooks.append(p.register_hook(lambda g: torch.cat([torch.zeros_like(g[:1]), g[1:]], dim=0)))
                trainable += max(0, p.numel() - 1)
            else:
                trainable += p.numel()
        else:
            p.requires_grad_(False)

    opt = FP32MasterAdamW(
        list(model.named_parameters()),
        lr=1e-2,
        weight_decay=0.01,
        device=torch.device("cpu"),
        special_token_lr_mult=1.0,
        depth_v2_lr_mult=1.0,
    )
    model.train()
    model.config.num_loops = 3
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=y)
        out.loss.backward()
        gn = opt.copy_grads_and_clip(1.0)
        assert gn > 0.0, f"Expected non-zero grad_norm, got {gn}"
        opt.step()

    for h in hooks:
        h.remove()

    model.eval()
    with torch.no_grad():
        model.config.num_loops = 1
        r1_after = model(input_ids=x, q_threshold=1.0).logits.clone()
        model.config.num_loops = 3
        r3_after = model(input_ids=x, q_threshold=1.0).logits.clone()

    r1_diff = float((r1_after - r1_before).abs().max().item())
    r3_diff = float((r3_after - r3_before).abs().max().item())
    print(f"  trainable={trainable:,} | max|R1_after - R1_before|={r1_diff:.8f} | max|R3_after - R3_before|={r3_diff:.6f}", flush=True)
    assert r1_diff == 0.0, f"R=1 invariance VIOLATED! diff={r1_diff}"
    assert r3_diff > 1e-4, f"R=3 failed to update! diff={r3_diff}"
    print("  [PASS] Frozen-Core RL R=1 bit-exact invariance verified!", flush=True)


def test_dense_r1_control_ckpt() -> None:
    print("=== Gate 2: Real Dense R=1 Control ckpt load + DDP all-params-used check ===", flush=True)
    ckpt_path = REPO_ROOT / "checkpoints_dense_control_stage1" / "control_dense_r1.pt"
    if not ckpt_path.exists():
        print(f"  [SKIP] {ckpt_path} not present locally.", flush=True)
        return

    model, meta = load_stage_checkpoint_smart(
        ckpt_path,
        model_id="Qwen/Qwen3-0.6B-Base",
        device=torch.device("cpu"),
        is_distributed=False,
        rank=0,
        use_fp8=False,
        config_overrides={"ce_backend": "tiled_python"},
        enable_indexers=False,
    )
    model.config.csa2_mode = "dense"
    assert model.config.num_loops == 1, f"Expected num_loops=1, got {model.config.num_loops}"
    assert not model.config.engram_enabled, "Expected engram_enabled=False"
    assert model.engram_table is None and model.engram_gates is None

    for n, p in model.named_parameters():
        if int(model.config.num_loops) <= 1 and (n == "alpha_mix" or n.startswith("exit_gate.")):
            p.requires_grad = False
        else:
            p.requires_grad = True

    model.train()
    x = torch.randint(10, 1000, (1, 16))
    y = x.clone()
    out = model(input_ids=x, labels=y)
    out.loss.backward()

    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  source={meta.get('source')} | trainable={n_train:,} | loss={float(out.loss.item()):.4f} | unused_grad_tensors={len(unused)}", flush=True)
    assert len(unused) == 0, f"DDP unused-param hazard: {unused}"
    print("  [PASS] Dense R=1 Control ckpt verified (0 unused trainable tensors)!", flush=True)


if __name__ == "__main__":
    test_frozen_core_r1_invariance()
    test_dense_r1_control_ckpt()
    print("ALL OVERNIGHT CPU GATES PASSED!", flush=True)
