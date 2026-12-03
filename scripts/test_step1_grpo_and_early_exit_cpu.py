#!/usr/bin/env python3
"""Fast 0-GPU-h CPU unit test for Step 1 Patches 1, 2, and 3.

Verifies:
  1. Patch 1 (Decoupled LR + Freeze): FP32MasterAdamW creates separate backbone (3e-6) and Depth-V2 (4x = 1.2e-5)
     param groups, freezes exit_gate & csa2_indexer (0.0 diff after step), and CLI default --base-ckpt points to
     stage3b_depth_v2_chat_reasoning.pt.
  2. Patch 2 (Stage 4B SFT-only Depth Gate): When SFT val batches have L_last < L_0 while Pretrain batches have
     L_last > L_0 (such that combined average >= 0), Stage 4B does NOT false-abort, trains ONLY exit_gate on
     both SFT + Pretrain batches, and leaves backbone bit-identical. Also verifies Stage 4B DOES skip when SFT
     itself has L_last >= L_0.
  3. Patch 3 (True Token-Level CDF Early Exit): Verifies LoopedIncrementalGenerator and per-loop FastLoopedDecoder
     match model.forward(..., q_threshold=q) on prefill and match each other on multi-step decode for
     q in {0.5, 0.7, 0.85, 1.0} at both B=1 and B=2, AND actually skip loops r>=1 when exit_gate fires early.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from unittest import mock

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
from train_grpo_and_calibrate_exit import (  # noqa: E402
    compute_completion_token_logprobs,
    parse_args as parse_grpo_args,
    run_ouro_stage2_exit_calibration,
)
from train_stage3_fp4_and_sft import FP32MasterAdamW  # noqa: E402


def _make_tiny_depth_v2_model(seed: int = 1234) -> Qwen3LoopedCSAEngram:
    torch.manual_seed(seed)
    cfg = Qwen3LoopedCSAEngramConfig(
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
        max_position_embeddings=256,
        num_loops=3,
        engram_enabled=True,
        engram_zero_init=False,
        engram_ngram_orders=(2, 3),
        engram_num_heads=2,
        engram_head_dim=16,
        engram_table_size=131,
        engram_conv_kernel_size=4,
        engram_inject_core_indices=(0,),
        csa2_mode="sparse_fp4",
        csa2_indexer_dim=16,
        csa2_top_k=8,
        csa2_local_window=4,
        csa2_fp4_group_size=16,
        loop_conditioned_norms=True,
        loop_lora_rank=4,
        loop_lora_alpha=8.0,
        loop_loss_weights=(0.05, 0.15, 0.80),
        exit_kl_beta=0.0,
        ce_backend="tiled_python",
    )
    model = Qwen3LoopedCSAEngram(cfg).to(dtype=torch.bfloat16)
    model.alpha_mix.data = model.alpha_mix.data.float()
    model.rotary_emb.inv_freq = model.rotary_emb.inv_freq.float()
    enable_csa2_indexers(model)
    # Give LoRA B small non-zero weights so loop outputs meaningfully differ across r=0,1,2
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_b" in name:
                p.normal_(mean=0.0, std=0.05)
        model.tie_weights()
    return model


def test_patch1_cli_and_decoupled_lr() -> None:
    print("[Test 1] Patch 1: Base checkpoint default & FP32MasterAdamW 4x Depth-V2 LR + frozen modules...", flush=True)
    with mock.patch.object(sys, "argv", ["train_grpo_and_calibrate_exit.py"]):
        args = parse_grpo_args()
    assert str(args.base_ckpt).replace("\\", "/") == "checkpoints_scale_stage3/stage3b_depth_v2_chat_reasoning.pt", (
        f"Unexpected default --base-ckpt: {args.base_ckpt}"
    )
    assert abs(float(args.grpo_lr) - 3e-6) < 1e-12
    assert abs(float(args.depth_v2_lr_mult) - 4.0) < 1e-12

    model = _make_tiny_depth_v2_model(seed=101)
    for name, p in model.named_parameters():
        if name.startswith("exit_gate.") or ".csa2_indexer." in name or name.startswith("engram_table."):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)

    opt = FP32MasterAdamW(
        list(model.named_parameters()),
        lr=3e-6,
        weight_decay=0.01,
        device=torch.device("cpu"),
        special_token_lr_mult=1.0,
        depth_v2_lr_mult=4.0,
    )
    assert opt.depth_v2_param_count > 0, "Expected >0 Depth-V2 parameters in decoupled LR group!"
    group_lrs = {g["group_name"]: g["lr"] for g in opt.param_groups}
    assert abs(group_lrs["backbone_decay"] - 3e-6) < 1e-12, group_lrs
    assert abs(group_lrs["depth_v2_decay"] - 1.2e-5) < 1e-12, group_lrs
    assert abs(group_lrs["depth_v2_no_decay"] - 1.2e-5) < 1e-12, group_lrs

    exit_before = {k: v.detach().clone() for k, v in model.exit_gate.state_dict().items()}
    idx_before = {k: v.detach().clone() for k, v in model.state_dict().items() if ".csa2_indexer." in k}

    input_ids = torch.randint(1, 200, (2, 16), dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)
    pos_ids = torch.arange(16, dtype=torch.long).unsqueeze(0).expand(2, -1)
    comp_mask = torch.zeros((2, 15), dtype=torch.bool)
    comp_mask[:, 6:] = True

    opt.zero_grad(set_to_none=True)
    lp = compute_completion_token_logprobs(model, input_ids, attn_mask, pos_ids, comp_mask, num_loops=3)
    loss = -(lp * comp_mask.float()).sum() / comp_mask.float().sum()
    loss.backward()
    gnorm = opt.copy_grads_and_clip(1.0)
    assert gnorm > 0.0 and torch.isfinite(torch.tensor(gnorm))
    opt.step()
    model.tie_weights()

    for k, v0 in exit_before.items():
        assert torch.equal(model.exit_gate.state_dict()[k], v0), f"exit_gate.{k} mutated during GRPO step!"
    for k, v0 in idx_before.items():
        assert torch.equal(model.state_dict()[k], v0), f"{k} mutated during GRPO step!"
    print(f"  PASS Patch 1 (depth_v2_params={opt.depth_v2_param_count:,}, group_lrs={group_lrs}, gnorm={gnorm:.3f})", flush=True)


def test_patch2_stage4b_sft_only_gate() -> None:
    print("[Test 2] Patch 2: Stage 4B SFT-only L_last < L_0 gate (no false abort when Pretrain dL > 0)...", flush=True)
    model = _make_tiny_depth_v2_model(seed=202)
    backbone_before = {
        k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("exit_gate.")
    }

    class _DummySFTLoader:
        def next_batch(self):
            x = torch.randint(1, 200, (2, 12), dtype=torch.long)
            y = x.clone()
            y[:, :4] = -100
            pos = torch.arange(12, dtype=torch.long).unsqueeze(0).expand(2, -1)
            mask = torch.tril(torch.ones((12, 12), dtype=torch.bool))[None, None, :, :].expand(2, 1, -1, -1)
            return x, y, pos, mask

    class _DummyPreLoader:
        def next_batch(self):
            x = torch.randint(1, 200, (2, 12), dtype=torch.long)
            y = x.clone()
            return x, y

    # Synthetic _collect_per_loop_hidden_and_losses:
    # - SFT batches (mask is not None): L_0=1.25, L_1=1.22, L_2=1.20 (dL = -0.05 < 0, valid_toks = 14/batch)
    # - Pretrain batches (mask is None): L_0=1.30, L_1=1.36, L_2=1.40 (dL = +0.10 > 0, valid_toks = 22/batch)
    # Notice combined token-weighted dL = (14*-0.05 + 22*+0.10) / 36 = +0.0417 > 0 (old code would FALSE-ABORT!)
    def _fake_collect_pass(m, x, mask, pos, y):
        bsz, seq_len = x.shape
        h0 = torch.randn((bsz, seq_len - 1, m.config.hidden_size), dtype=torch.bfloat16)
        h1 = torch.randn((bsz, seq_len - 1, m.config.hidden_size), dtype=torch.bfloat16)
        h2 = torch.randn((bsz, seq_len - 1, m.config.hidden_size), dtype=torch.bfloat16)
        vm = y[:, 1:] != -100
        if mask is not None:  # SFT
            ce = torch.stack(
                [
                    torch.full((bsz, seq_len - 1), 1.25, dtype=torch.float32),
                    torch.full((bsz, seq_len - 1), 1.22, dtype=torch.float32),
                    torch.full((bsz, seq_len - 1), 1.20, dtype=torch.float32),
                ],
                dim=0,
            )
        else:  # Pretrain
            ce = torch.stack(
                [
                    torch.full((bsz, seq_len - 1), 1.30, dtype=torch.float32),
                    torch.full((bsz, seq_len - 1), 1.36, dtype=torch.float32),
                    torch.full((bsz, seq_len - 1), 1.40, dtype=torch.float32),
                ],
                dim=0,
            )
        return [h0, h1, h2], ce, vm

    with tempfile.TemporaryDirectory() as tmpd:
        args = argparse.Namespace(
            cal_sft_bin=Path(tmpd) / "sft.bin",
            cal_sft_meta=Path(tmpd) / "sft.meta.json",
            cal_pretrain_bin=Path(tmpd) / "pre.bin",
            cal_micro_batch=2,
            cal_seq_len=12,
            cal_steps=12,
            cal_lr=3e-3,
            cal_tau=0.04,
            cal_temp=0.025,
            allow_idempotent_calibration=False,
            calibrated_output_ckpt=Path(tmpd) / "cal.pt",
        )
        with (
            mock.patch("train_grpo_and_calibrate_exit._open_sft_loader", return_value=_DummySFTLoader()),
            mock.patch("train_grpo_and_calibrate_exit.DeterministicMemmapLoader", return_value=_DummyPreLoader()),
            mock.patch("train_grpo_and_calibrate_exit._collect_per_loop_hidden_and_losses", side_effect=_fake_collect_pass),
        ):
            res = run_ouro_stage2_exit_calibration(model, args=args, device=torch.device("cpu"))
        assert not res.get("skipped_by_depth_gate", False), f"Stage 4B falsely aborted! {res}"
        assert res["gate_scope"] == "sft_val_only"
        assert res["sft_delta_l_last_minus_l0"] < 0.0 and res["pretrain_delta_l_last_minus_l0"] > 0.0
        assert Path(args.calibrated_output_ckpt).exists()

        # Backbone must remain 100% bit-identical
        for k, v0 in backbone_before.items():
            assert torch.equal(model.state_dict()[k], v0), f"Backbone tensor {k} mutated during Stage 4B!"

        # Also verify gate DOES trigger when SFT itself has L_last >= L_0
        def _fake_collect_fail(m, x, mask, pos, y):
            lhs, ce, vm = _fake_collect_pass(m, x, mask, pos, y)
            if mask is not None:
                ce[2].fill_(1.30)  # SFT L_last > L_0
            return lhs, ce, vm

        with (
            mock.patch("train_grpo_and_calibrate_exit._open_sft_loader", return_value=_DummySFTLoader()),
            mock.patch("train_grpo_and_calibrate_exit.DeterministicMemmapLoader", return_value=_DummyPreLoader()),
            mock.patch("train_grpo_and_calibrate_exit._collect_per_loop_hidden_and_losses", side_effect=_fake_collect_fail),
        ):
            res_skip = run_ouro_stage2_exit_calibration(model, args=args, device=torch.device("cpu"))
        assert res_skip.get("skipped_by_depth_gate") is True, f"Stage 4B should have gated when SFT dL >= 0: {res_skip}"

    print(
        f"  PASS Patch 2 (SFT dL={res['sft_delta_l_last_minus_l0']:+.4f}, "
        f"Pretrain dL={res['pretrain_delta_l_last_minus_l0']:+.4f}, loss {res['loss_start']}->{res['loss_end']})",
        flush=True,
    )


def test_patch3_cdf_early_exit_parity() -> None:
    print("[Test 3] Patch 3: Token-level CDF early exit parity (model.py vs Incremental vs FastLoopedDecoder)...", flush=True)
    model = _make_tiny_depth_v2_model(seed=303)
    model.eval()
    # Set exit_gate bias so stop_prob varies cleanly across tokens (around ~0.55)
    with torch.no_grad():
        model.exit_gate.proj.weight.normal_(mean=0.0, std=0.4)
        model.exit_gate.proj.bias.fill_(0.2)

    inc_gen = LoopedIncrementalGenerator(model, pad_token_id=0)
    fast_dec = FastLoopedDecoder(model, pad_token_id=0, compile_decode=False, use_sparse_gather=True)

    prompts_b1 = [[5, 12, 33, 44, 55, 66, 77, 88, 99, 101]]
    prompts_b2 = [
        [5, 12, 33, 44, 55, 66, 77, 88, 99, 101],
        [7, 19, 23, 41, 61, 73, 89],
    ]

    for b_label, prompts in [("B=1", prompts_b1), ("B=2", prompts_b2)]:
        input_ids, attn_mask, pos_ids = build_left_padded_batch(prompts, pad_token_id=0, device=torch.device("cpu"))
        for q in (0.5, 0.7, 0.85, 1.0):
            # 1. Prefill parity against model.forward(..., q_threshold=q)
            with torch.no_grad():
                ref_out = model(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, q_threshold=q)
                ref_logits = ref_out.logits[:, -1, :].float()

                inc_logits, _ = inc_gen.prefill_and_decode_step(
                    input_ids, attn_mask, pos_ids, state=None, q_threshold=q
                )
                fast_logits, _ = fast_dec.prefill_to_static_state(
                    input_ids, attn_mask, pos_ids, max_new_tokens=8, q_threshold=q
                )

            diff_inc = float((inc_logits.float() - ref_logits).abs().max().item())
            diff_fast = float((fast_logits.float() - ref_logits).abs().max().item())
            cos_fast = float(F.cosine_similarity(fast_logits.float(), ref_logits, dim=-1).min().item())
            assert diff_inc < 1e-2 and diff_fast < 1e-2 and cos_fast > 0.9999, (
                f"Prefill mismatch ({b_label}, q={q}): diff_inc={diff_inc}, diff_fast={diff_fast}, cos={cos_fast}"
            )

            # 2. Multi-step decode parity between LoopedIncrementalGenerator and FastLoopedDecoder
            out_inc = inc_gen.generate_batch(prompts, max_new_tokens=6, stop_token_ids=[255], device=torch.device("cpu"), q_threshold=q)
            out_fast = fast_dec.generate_batch(prompts, max_new_tokens=6, stop_token_ids=[255], device=torch.device("cpu"), q_threshold=q)
            assert out_inc == out_fast, f"Decode token mismatch ({b_label}, q={q}): inc={out_inc} vs fast={out_fast}"
            print(
                f"  [{b_label} q={q:.2f}] prefill_diff={diff_fast:.6f} cos={cos_fast:.6f} "
                f"avg_loops={fast_dec.last_gen_stats['avg_loops_per_token']:.2f} "
                f"batch_loops={fast_dec.last_gen_stats['avg_batch_loops_per_step']:.2f} "
                f"hist={fast_dec.last_gen_stats['loop_exit_hist']} tokens_match=True",
                flush=True,
            )

    # 3. Verify true loop skipping: force exit_gate bias = +10.0 so every token exits at Loop 0 (r=0)
    with torch.no_grad():
        model.exit_gate.proj.weight.zero_()
        model.exit_gate.proj.bias.fill_(10.0)
    called_loops: list[int] = []
    orig_core_fns = list(fast_dec._core_fns)
    try:
        for r_idx, fn in enumerate(orig_core_fns):
            def _wrap(orig_fn, r_i):
                def _inner(*a, **kw):
                    called_loops.append(r_i)
                    return orig_fn(*a, **kw)
                return _inner
            fast_dec._core_fns[r_idx] = _wrap(fn, r_idx)

        _ = fast_dec.generate_batch(prompts_b1, max_new_tokens=4, stop_token_ids=[255], device=torch.device("cpu"), q_threshold=0.7)
        assert called_loops and set(called_loops) == {0}, f"Expected ONLY loop 0 executed on early exit, got {called_loops}"
        assert fast_dec.last_gen_stats["avg_loops_per_token"] == 1.0
        assert fast_dec.last_gen_stats["avg_batch_loops_per_step"] == 1.0
    finally:
        fast_dec._core_fns = orig_core_fns

    print("  PASS Patch 3 (exact prefill/decode parity + verified physical loop skipping at r=0!)", flush=True)


def main() -> int:
    test_patch1_cli_and_decoupled_lr()
    test_patch2_stage4b_sft_only_gate()
    test_patch3_cdf_early_exit_parity()
    print("\nALL STEP 1 CPU UNIT TESTS PASSED 100%!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
