#!/usr/bin/env python3
"""Zero-GPU-h CPU Parity & Unit Gate for Step 2A (Per-Loop q_idx_proj) and Step 2B (csa2_refresh_local_kv).

Verifies BEFORE spending any H200 GPU-h:
  1. Step 2A Step-0 Parity: Forking `stage3b_depth_v2_chat_reasoning.pt` (or tiny fallback) with
     `csa2_per_loop_q_idx=True` gives EXACT 0.000000 logit diff vs `csa2_per_loop_q_idx=False`,
     and freezing non-`.csa2_indexer.` params routes non-zero gradients ONLY to `k_idx_proj`, `q_idx_proj`,
     and `extra_q_idx_projs`!
  2. Step 2B Step-0 Parity: Forking `stage3a_post_cooldown.pt` with Depth-V2 flags + `csa2_refresh_local_kv=True`
     (zero-init `local_kv_gate`) gives EXACT 0.000000 logit diff vs `csa2_refresh_local_kv=False`!
  3. Step 2B O(1) Local-KV Ring-Buffer Decode Parity:
     With NON-ZERO `local_kv_gate` weights and `local_window=8`, verifies `FastLoopedDecoder` (static O(1)
     ring buffer) matches BOTH `LoopedIncrementalGenerator` AND full-sequence `model.forward()` across
     left-padded prefill + 20 decode steps (crossing multiple W=8 wrap-arounds!), AND enforces fixed R=3
     when `csa2_refresh_local_kv=True` even if `q_threshold=0.5` is passed.
  4. FastLoopedDecoder Buffer-Pool Reuse Determinism:
     Verifies repeated `generate_batch` calls (`fresh` vs `after R=1/2` vs `after q=0.5`) produce
     bit-exact identical token IDs (`0` diffs across all rows & steps).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import LoopedIncrementalGenerator, build_left_padded_batch  # noqa: E402
from fast_inference import FastLoopedDecoder  # noqa: E402
from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


def _make_tiny_config(**overrides) -> Qwen3LoopedCSAEngramConfig:
    kw = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_prelude_layers=1,
        num_core_layers=4,
        num_coda_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_loops=3,
        engram_enabled=True,
        engram_table_size=67,
        engram_head_dim=8,
        engram_num_heads=4,
        engram_ngram_orders=(2, 3),
        engram_conv_kernel_size=4,
        engram_inject_core_indices=(0, 2),
        csa2_mode="sparse_fp4",
        csa2_top_k=6,
        csa2_local_window=8,
        csa2_indexer_dim=16,
        csa2_fp4_group_size=16,
        loop_conditioned_norms=True,
        loop_lora_rank=4,
        loop_lora_alpha=8.0,
        csa2_refresh_local_kv=True,
        csa2_per_loop_q_idx=True,
        fused_linear_ce=False,
    )
    kw.update(overrides)
    return Qwen3LoopedCSAEngramConfig(**kw)


def test_step2a_and_2b_real_ckpts(device: torch.device) -> None:
    print("=== [Test 1 & 2] Real Checkpoint Step-0 Zero-Diff Parity ===", flush=True)
    x = torch.randint(10, 1000, (1, 16), dtype=torch.long, device=device)

    dv2_ckpt = Path("checkpoints_scale_stage3/stage3b_depth_v2_chat_reasoning.pt")
    if dv2_ckpt.exists():
        m_shared, _ = load_stage_checkpoint_smart(
            dv2_ckpt,
            model_id="Qwen/Qwen3-0.6B-Base",
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
            config_overrides={"csa2_per_loop_q_idx": False},
        )
        m_perloop, _ = load_stage_checkpoint_smart(
            dv2_ckpt,
            model_id="Qwen/Qwen3-0.6B-Base",
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
            config_overrides={"csa2_per_loop_q_idx": True},
        )
        m_shared.eval()
        m_perloop.eval()
        with torch.no_grad():
            o1 = m_shared(input_ids=x, labels=None, return_logits=True).logits.float()
            o2 = m_perloop(input_ids=x, labels=None, return_logits=True).logits.float()
        diff_2a = float((o1 - o2).abs().max().item())
        print(f"  [Step 2A Real Ckpt] stage3b_depth_v2 shared vs per_loop_q_idx max_logit_diff = {diff_2a:.8f}", flush=True)
        assert diff_2a == 0.0, f"Step 2A Step-0 diff must be 0.0, got {diff_2a}"

        # Also check detached indexer KL backward routes grads ONLY to `.csa2_indexer.`
        for name, p in m_perloop.named_parameters():
            p.requires_grad_(".csa2_indexer." in name)
        out_kl = m_perloop(input_ids=x, labels=None, return_logits=False, compute_indexer_warmup_loss=True)
        assert out_kl.indexer_kl_loss is not None
        out_kl.indexer_kl_loss.backward()
        n_q0 = sum(1 for n, p in m_perloop.named_parameters() if ".q_idx_proj." in n and p.grad is not None and p.grad.abs().sum() > 0)
        n_qe = sum(1 for n, p in m_perloop.named_parameters() if ".extra_q_idx_projs." in n and p.grad is not None and p.grad.abs().sum() > 0)
        n_k = sum(1 for n, p in m_perloop.named_parameters() if ".k_idx_proj." in n and p.grad is not None and p.grad.abs().sum() > 0)
        n_non = sum(1 for n, p in m_perloop.named_parameters() if ".csa2_indexer." not in n and p.grad is not None)
        print(f"  [Step 2A Grad Routing] k_idx={n_k}, q_idx_0={n_q0}, extra_q_idx={n_qe}, non_indexer_grads={n_non}", flush=True)
        assert n_k == 20 and n_q0 == 20 and n_qe == 40 and n_non == 0
        del m_shared, m_perloop
    else:
        print(f"  [Skip Real 2A] {dv2_ckpt} not present locally.", flush=True)

    s3a_ckpt = Path("checkpoints_scale_stage3/stage3a_post_cooldown.pt")
    if s3a_ckpt.exists():
        dv2_base_ov = {
            "loop_conditioned_norms": True,
            "loop_lora_rank": 16,
            "loop_lora_alpha": 32.0,
            "csa2_refresh_local_kv": False,
        }
        dv2_loc_ov = dict(dv2_base_ov, csa2_refresh_local_kv=True)
        m_no_loc, _ = load_stage_checkpoint_smart(
            s3a_ckpt,
            model_id="Qwen/Qwen3-0.6B-Base",
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
            config_overrides=dv2_base_ov,
        )
        m_with_loc, _ = load_stage_checkpoint_smart(
            s3a_ckpt,
            model_id="Qwen/Qwen3-0.6B-Base",
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
            config_overrides=dv2_loc_ov,
        )
        m_no_loc.eval()
        m_with_loc.eval()
        with torch.no_grad():
            o1 = m_no_loc(input_ids=x, labels=None, return_logits=True).logits.float()
            o2 = m_with_loc(input_ids=x, labels=None, return_logits=True).logits.float()
        diff_2b = float((o1 - o2).abs().max().item())
        max_gate = max(float(l.self_attn.local_kv_gate.abs().max().item()) for l in m_with_loc.core)
        print(
            f"  [Step 2B Real Ckpt] stage3a_post_cooldown Depth-V2 vs Depth-V2.1(refresh_local_kv=True) "
            f"max_logit_diff = {diff_2b:.8f}, max_|local_kv_gate| = {max_gate:.8f}",
            flush=True,
        )
        assert diff_2b == 0.0 and max_gate == 0.0, f"Step 2B Step-0 diff must be 0.0, got {diff_2b}"
        del m_no_loc, m_with_loc
    else:
        print(f"  [Skip Real 2B] {s3a_ckpt} not present locally.", flush=True)


def test_step2b_ring_buffer_decode_parity(device: torch.device) -> None:
    print("\n=== [Test 3] O(1) W=8 Local-KV Ring-Buffer Decode Parity & Wrap-Around ===", flush=True)
    torch.manual_seed(1234)
    cfg = _make_tiny_config()
    model = Qwen3LoopedCSAEngram(cfg).to(device=device, dtype=torch.float32)
    enable_csa2_indexers(model)

    # Activate NON-ZERO local_kv_gate, LoRA B, extra_q_idx_projs, and Engram w_out so EVERY path is live!
    with torch.no_grad():
        for layer in model.core:
            assert layer.self_attn.local_kv_gate is not None
            layer.self_attn.local_kv_gate.normal_(mean=0.0, std=0.4)
            for mod_attr in (
                getattr(layer.self_attn, "q_loop_lora", None),
                getattr(layer.self_attn, "o_loop_lora", None),
                getattr(layer.mlp, "gate_loop_lora", None),
                getattr(layer.mlp, "up_loop_lora", None),
                getattr(layer.mlp, "down_loop_lora", None),
            ):
                if mod_attr is not None:
                    mod_attr.lora_b.normal_(mean=0.0, std=0.05)
            for p in layer.self_attn.csa2_indexer.extra_q_idx_projs:
                p.weight.normal_(mean=0.0, std=0.1)
        for g in model.engram_gates.values():
            g.w_out.weight.normal_(mean=0.0, std=0.05)
    model.eval()

    # Left-padded batch of 3 variable-length prompts (one shorter than W=8, two longer than W=8!)
    pad_id = 0
    prompts = [
        [5, 11, 22, 33, 44],
        [7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77],
        [9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99, 108, 117, 126],
    ]
    input_ids, attn_mask, pos_ids = build_left_padded_batch(prompts, pad_token_id=pad_id, device=device)

    gen_dyn = LoopedIncrementalGenerator(model, pad_token_id=pad_id)
    dec_fast = FastLoopedDecoder(model, pad_token_id=pad_id, compile_decode=False, use_sparse_gather=True)

    # Prefill parity
    l_dyn, st_dyn = gen_dyn.prefill_and_decode_step(input_ids, attn_mask, pos_ids, state=None, q_threshold=1.0)
    l_fast, st_fast = dec_fast.prefill_to_static_state(
        input_ids, attn_mask, pos_ids, max_new_tokens=24, cache_len_align=16, q_threshold=1.0
    )
    prefill_diff = float((l_dyn - l_fast).abs().max().item())
    print(f"  Prefill diff (FastLoopedDecoder vs LoopedIncrementalGenerator): {prefill_diff:.7f}", flush=True)
    assert prefill_diff < 1e-5

    # Run 20 decode steps (crosses W=8 ring wrap-around 2.5 times!) and compare BOTH against full-sequence model.forward()!
    cur_ids = input_ids.clone()
    cur_mask = attn_mask.clone()
    cur_pos = pos_ids.clone()
    max_dyn_vs_fast = 0.0
    max_full_vs_fast = 0.0
    min_cos_full = 1.0
    for step in range(20):
        next_tok = l_fast.argmax(dim=-1, keepdim=True)
        l_dyn, st_dyn = gen_dyn.prefill_and_decode_step(next_tok, cur_mask, cur_pos, state=st_dyn, q_threshold=1.0)
        l_fast = dec_fast.decode_one_token(next_tok, st_fast, q_threshold=1.0)

        cur_ids = torch.cat([cur_ids, next_tok], dim=1)
        cur_mask = torch.cat([cur_mask, torch.ones((len(prompts), 1), dtype=torch.long, device=device)], dim=1)
        cur_pos = torch.cat([cur_pos, cur_pos[:, -1:] + 1], dim=1)
        with torch.no_grad():
            l_full = model(
                input_ids=cur_ids, attention_mask=cur_mask, position_ids=cur_pos, labels=None, return_logits=True
            ).logits[:, -1, :]

        d_df = float((l_dyn - l_fast).abs().max().item())
        d_ff = float((l_full - l_fast).abs().max().item())
        cos_ff = float(F.cosine_similarity(l_full, l_fast, dim=-1).min().item())
        max_dyn_vs_fast = max(max_dyn_vs_fast, d_df)
        max_full_vs_fast = max(max_full_vs_fast, d_ff)
        min_cos_full = min(min_cos_full, cos_ff)
        assert torch.equal(l_full.argmax(dim=-1), l_fast.argmax(dim=-1)), f"Argmax mismatch at step {step}!"

    print(
        f"  20-step decode (2.5x W=8 wrap-around): max|dyn-fast|={max_dyn_vs_fast:.7f}, "
        f"max|full-fast|={max_full_vs_fast:.7f}, min_cos={min_cos_full:.7f}",
        flush=True,
    )
    assert max_dyn_vs_fast < 1e-4 and max_full_vs_fast < 1e-4 and min_cos_full > 0.999999

    # Verify fixed-R enforcement when csa2_refresh_local_kv=True and q_threshold=0.5 is passed
    outs_q05 = dec_fast.generate_batch(prompts, max_new_tokens=8, stop_token_ids=[255], device=device, q_threshold=0.5)
    assert dec_fast.last_gen_stats["avg_loops_per_token"] == 3.0, f"Expected fixed R=3, got {dec_fast.last_gen_stats}"
    assert dec_fast.last_gen_stats["q_threshold"] == 1.0, f"Expected effective q=1.0, got {dec_fast.last_gen_stats}"
    print(f"  Fixed-R=3 enforcement under q=0.5 PASSED: {dec_fast.last_gen_stats}", flush=True)


def test_buffer_pool_reuse_determinism(device: torch.device) -> None:
    print("\n=== [Test 4] FastLoopedDecoder Buffer-Pool Reuse Determinism ===", flush=True)
    torch.manual_seed(99)
    cfg = _make_tiny_config(csa2_refresh_local_kv=False, csa2_per_loop_q_idx=False)
    model = Qwen3LoopedCSAEngram(cfg).to(device=device, dtype=torch.float32)
    enable_csa2_indexers(model)
    model.eval()
    prompts = [
        [3, 12, 24, 36, 48, 60],
        [4, 15, 25, 35, 45, 55, 65, 75],
        [5, 19, 29, 39, 49, 59, 69, 79, 89, 99],
    ]
    dec_fresh = FastLoopedDecoder(model, pad_token_id=0, compile_decode=False, use_sparse_gather=True)
    out_fresh = dec_fresh.generate_batch(prompts, max_new_tokens=16, stop_token_ids=[255], device=device, q_threshold=1.0)

    dec_reuse = FastLoopedDecoder(model, pad_token_id=0, compile_decode=False, use_sparse_gather=True)
    for r_v in (1, 2, 3):
        model.config.num_loops = r_v
        out_after_r12 = dec_reuse.generate_batch(prompts, max_new_tokens=16, stop_token_ids=[255], device=device, q_threshold=1.0)
    _ = dec_reuse.generate_batch(prompts, max_new_tokens=16, stop_token_ids=[255], device=device, q_threshold=0.5)
    out_after_q05 = dec_reuse.generate_batch(prompts, max_new_tokens=16, stop_token_ids=[255], device=device, q_threshold=1.0)

    assert out_fresh == out_after_r12, "Mismatch fresh vs after_R12!"
    assert out_fresh == out_after_q05, "Mismatch fresh vs after_q05!"
    print("  Buffer-pool reuse determinism (fresh == after_R12 == after_q05) PASSED 100%!", flush=True)


def main() -> int:
    device = torch.device("cpu")
    if "--skip-real-ckpts" not in sys.argv:
        test_step2a_and_2b_real_ckpts(device)
    test_step2b_ring_buffer_decode_parity(device)
    test_buffer_pool_reuse_determinism(device)
    print("\nALL STEP 2A + 2B CPU PARITY & UNIT GATES PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
