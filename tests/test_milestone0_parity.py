"""Milestone 0 verification test suite: exact Qwen/Qwen3-0.6B-Base parity,
Engram zero-init invariance, parameter count & canonical vocab checks,
R=3 looping + early exit, and Cross-Loop CSA2 (sparse & sparse_fp4) smoke tests.

Runnable via both:
    pytest tests/test_milestone0_parity.py
    python tests/test_milestone0_parity.py
"""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

# Ensure `<repo_root>/src` is importable when running directly via `python tests/test_milestone0_parity.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.csa2 import CSA2LoopCache  # noqa: E402
from looped_qwen3.engram import build_canonical_vocab_table  # noqa: E402


MODEL_ID = os.environ.get("QWEN3_MODEL_ID", "Qwen/Qwen3-0.6B-Base")


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cleanup(*objs: object) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _compare_logits(
    name: str,
    logits_ours: torch.Tensor,
    logits_hf: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    diff = (logits_ours.float() - logits_hf.float()).abs()
    all_max = float(diff.max().item())
    all_mean = float(diff.mean().item())
    if attention_mask is not None:
        valid = attention_mask.bool()
        valid_diff = diff[valid]
        valid_max = float(valid_diff.max().item())
        valid_mean = float(valid_diff.mean().item())
        print(
            f"  [{name}] valid max_abs_diff={valid_max:.6e}, valid mean_abs_diff={valid_mean:.6e} | "
            f"full max_abs_diff={all_max:.6e}, full mean_abs_diff={all_mean:.6e}"
        )
        return valid_max, valid_mean
    print(f"  [{name}] max_abs_diff={all_max:.6e}, mean_abs_diff={all_mean:.6e}")
    return all_max, all_mean


def _ensure_pad_token(tokenizer: AutoTokenizer) -> AutoTokenizer:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def test_base_parity_bf16_engram_zero_init() -> None:
    """Verify BF16 forward logit parity (< 1e-3) against HF Qwen/Qwen3-0.6B-Base."""
    device = _get_device()
    dtype = torch.bfloat16
    print(f"\n[test_base_parity_bf16_engram_zero_init] device={device}, dtype={dtype}")

    tokenizer = _ensure_pad_token(AutoTokenizer.from_pretrained(MODEL_ID))
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
    ours = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device=device,
        num_loops=1,
        engram_enabled=True,
        engram_zero_init=True,
        engram_table_size=4099,
        csa2_mode="dense",
    ).eval()

    try:
        with torch.no_grad():
            assert ours.rotary_emb.inv_freq.dtype == torch.float32, (
                f"Expected rotary_emb.inv_freq in float32, got {ours.rotary_emb.inv_freq.dtype}"
            )
            assert ours.alpha_mix.dtype == torch.float32, (
                f"Expected alpha_mix in float32, got {ours.alpha_mix.dtype}"
            )
            assert all(layer.self_attn.csa2_indexer is None for layer in ours.core), (
                "Dense mode must not instantiate csa2_indexer parameters"
            )

            # (a1) Single real tokenized prompt
            prompt = "Explain why recurrent weight-tied Transformer layers require input-preserving residual mixing:"
            enc_single = tokenizer(prompt, return_tensors="pt").to(device)
            hf_out = hf_model(input_ids=enc_single["input_ids"], attention_mask=enc_single["attention_mask"])
            our_out = ours(input_ids=enc_single["input_ids"], attention_mask=enc_single["attention_mask"])
            max_diff, _ = _compare_logits("single_prompt_bf16", our_out.logits, hf_out.logits)
            assert max_diff < 1e-3, f"Single prompt BF16 max_abs_diff {max_diff} >= 1e-3"

            # (a2) Batched right-padded prompts with attention_mask (position_ids=None)
            prompts = [
                "Short prompt.",
                "A significantly longer prompt discussing sparse attention, n-gram hashing, and FP8 blockwise scaling on Hopper GPUs.",
            ]
            tokenizer.padding_side = "right"
            enc_right = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            hf_right = hf_model(input_ids=enc_right["input_ids"], attention_mask=enc_right["attention_mask"])
            our_right = ours(input_ids=enc_right["input_ids"], attention_mask=enc_right["attention_mask"])
            max_diff, _ = _compare_logits(
                "batched_right_pad_bf16", our_right.logits, hf_right.logits, enc_right["attention_mask"]
            )
            assert max_diff < 1e-3, f"Right-padded BF16 max_abs_diff {max_diff} >= 1e-3"

            # (a3) Batched left-padded prompts with attention_mask (position_ids=None)
            tokenizer.padding_side = "left"
            enc_left = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            hf_left = hf_model(input_ids=enc_left["input_ids"], attention_mask=enc_left["attention_mask"])
            our_left = ours(input_ids=enc_left["input_ids"], attention_mask=enc_left["attention_mask"])
            max_diff, _ = _compare_logits(
                "batched_left_pad_bf16", our_left.logits, hf_left.logits, enc_left["attention_mask"]
            )
            assert max_diff < 1e-3, f"Left-padded BF16 max_abs_diff {max_diff} >= 1e-3"

            # (a4) Batched left-padded prompts with explicit position_ids (matching .generate() behavior)
            left_pos_ids = enc_left["attention_mask"].long().cumsum(-1) - 1
            left_pos_ids.masked_fill_(enc_left["attention_mask"] == 0, 1)
            hf_left_pos = hf_model(
                input_ids=enc_left["input_ids"],
                attention_mask=enc_left["attention_mask"],
                position_ids=left_pos_ids,
            )
            our_left_pos = ours(
                input_ids=enc_left["input_ids"],
                attention_mask=enc_left["attention_mask"],
                position_ids=left_pos_ids,
            )
            max_diff, _ = _compare_logits(
                "batched_left_pad_explicit_pos_bf16",
                our_left_pos.logits,
                hf_left_pos.logits,
                enc_left["attention_mask"],
            )
            assert max_diff < 1e-3, f"Left-padded explicit position_ids BF16 max_abs_diff {max_diff} >= 1e-3"

            # (b) Random token IDs across L=1, L=64, L=256
            gen = torch.Generator(device="cpu").manual_seed(42)
            vocab_size = ours.config.vocab_size
            for seq_len in (1, 64, 256):
                rand_ids = torch.randint(0, vocab_size, (2, seq_len), generator=gen, dtype=torch.long).to(device)
                hf_rand = hf_model(input_ids=rand_ids)
                our_rand = ours(input_ids=rand_ids)
                max_diff, _ = _compare_logits(f"random_L{seq_len}_bf16", our_rand.logits, hf_rand.logits)
                assert max_diff < 1e-3, f"Random L={seq_len} BF16 max_abs_diff {max_diff} >= 1e-3"
    finally:
        _cleanup(hf_model, ours)


def test_engram_zero_init_exact_zero_delta() -> None:
    """Verify engram_enabled=True + engram_zero_init=True produces exact 0.0 diff vs engram_enabled=False."""
    device = _get_device()
    dtype = torch.bfloat16
    print(f"\n[test_engram_zero_init_exact_zero_delta] device={device}, dtype={dtype}")

    hf_config = AutoConfig.from_pretrained(MODEL_ID)
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
    hf_sd = hf_model.state_dict()
    del hf_model

    cfg_on = Qwen3LoopedCSAEngramConfig.from_hf_config(
        hf_config,
        num_loops=1,
        engram_enabled=True,
        engram_zero_init=True,
        engram_table_size=4099,
        csa2_mode="dense",
    )
    cfg_off = Qwen3LoopedCSAEngramConfig.from_hf_config(
        hf_config,
        num_loops=1,
        engram_enabled=False,
        csa2_mode="dense",
    )

    model_on = Qwen3LoopedCSAEngram(cfg_on).to(dtype=dtype)
    model_on.load_from_hf_qwen3_state_dict(hf_sd, strict_backbone=True)
    model_on = model_on.to(device=device).eval()

    model_off = Qwen3LoopedCSAEngram(cfg_off).to(dtype=dtype)
    model_off.load_from_hf_qwen3_state_dict(hf_sd, strict_backbone=True)
    model_off = model_off.to(device=device).eval()
    del hf_sd

    try:
        gen = torch.Generator(device="cpu").manual_seed(123)
        input_ids = torch.randint(0, cfg_on.vocab_size, (2, 64), generator=gen, dtype=torch.long).to(device)
        with torch.no_grad():
            out_on = model_on(input_ids=input_ids)
            out_off = model_off(input_ids=input_ids)
        max_delta = float((out_on.logits - out_off.logits).abs().max().item())
        print(f"  [engram_zero_init_delta] max_abs_diff={max_delta:.6e}")
        assert max_delta == 0.0, f"Expected exact 0.0 logit delta for zero-init Engram, got {max_delta}"
    finally:
        _cleanup(model_on, model_off)


def test_base_parity_fp32() -> None:
    """Verify FP32 forward logit parity (< 1e-4) against HF Qwen/Qwen3-0.6B-Base."""
    device = _get_device()
    dtype = torch.float32
    print(f"\n[test_base_parity_fp32] device={device}, dtype={dtype}")

    tokenizer = _ensure_pad_token(AutoTokenizer.from_pretrained(MODEL_ID))
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
    ours = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device=device,
        num_loops=1,
        engram_enabled=True,
        engram_zero_init=True,
        engram_table_size=4099,
        csa2_mode="dense",
    ).eval()

    try:
        enc = tokenizer("The quick brown fox jumps over the lazy dog.", return_tensors="pt").to(device)
        with torch.no_grad():
            hf_out = hf_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            our_out = ours(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        max_diff, _ = _compare_logits("short_prompt_fp32", our_out.logits, hf_out.logits)
        assert max_diff < 1e-4, f"FP32 max_abs_diff {max_diff} >= 1e-4"
    finally:
        _cleanup(hf_model, ours)


def test_parameter_counts_and_canonical_vocab() -> None:
    """Verify exact HF parameter count parity (~440.4M backbone + ~155.6M tied embed) and canonical vocab compression."""
    print("\n[test_parameter_counts_and_canonical_vocab]")

    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    hf_unique_params = list(dict.fromkeys(hf_model.parameters()))
    hf_total_params = sum(p.numel() for p in hf_unique_params)
    hf_embed_params = hf_model.get_input_embeddings().weight.numel()
    hf_backbone_params = hf_total_params - hf_embed_params

    cfg = Qwen3LoopedCSAEngramConfig.from_hf_config(
        hf_model.config,
        num_loops=1,
        engram_enabled=False,
        csa2_mode="dense",
    )
    ours = Qwen3LoopedCSAEngram(cfg).to(dtype=torch.bfloat16)
    ours.load_from_hf_qwen3_state_dict(hf_model.state_dict(), strict_backbone=True)
    del hf_model

    try:
        assert ours.lm_head.weight is ours.embed_tokens.weight, "Word embeddings must be tied to lm_head"
        our_embed_params = ours.embed_tokens.weight.numel()
        our_backbone_params = (
            sum(p.numel() for p in ours.prelude.parameters())
            + sum(
                p.numel()
                for name, p in ours.core.named_parameters()
                if ".self_attn.csa2_indexer." not in name
            )
            + sum(p.numel() for p in ours.coda.parameters())
            + sum(p.numel() for p in ours.norm.parameters())
        )
        our_total_base_params = our_embed_params + our_backbone_params

        print(
            f"  HF total={hf_total_params:,} (backbone={hf_backbone_params:,}, tied_embed={hf_embed_params:,})"
        )
        print(
            f"  Ours base={our_total_base_params:,} (backbone={our_backbone_params:,}, tied_embed={our_embed_params:,})"
        )

        assert our_embed_params == hf_embed_params
        assert our_backbone_params == hf_backbone_params
        assert our_total_base_params == hf_total_params
        assert 155_000_000 < our_embed_params < 156_000_000
        assert 440_000_000 < our_backbone_params < 441_000_000

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        canonical_table = build_canonical_vocab_table(tokenizer, vocab_size=151936)
        assert canonical_table.shape == (151936,)
        assert canonical_table.dtype == torch.int64
        unique_canonical = int(canonical_table.unique().numel())
        compression_pct = 100.0 * (1.0 - unique_canonical / 151936.0)
        print(
            f"  Canonical vocab: 151,936 -> {unique_canonical:,} unique IDs "
            f"({compression_pct:.2f}% compression)"
        )
        assert 0 < unique_canonical < 151936
    finally:
        _cleanup(ours)


def test_looping_r3_forward_backward_and_early_exit() -> None:
    """Verify R=3 looping forward/backward (with -100 labels), gradient flow, and inference CDF early exit."""
    device = _get_device()
    dtype = torch.bfloat16
    print(f"\n[test_looping_r3_forward_backward_and_early_exit] device={device}, dtype={dtype}")

    model = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device=device,
        num_loops=3,
        engram_enabled=True,
        engram_zero_init=True,
        engram_table_size=4099,
        csa2_mode="dense",
    )

    try:
        bsz, seq_len = 2, 32
        gen = torch.Generator(device="cpu").manual_seed(7)
        input_ids = torch.randint(0, model.config.vocab_size, (bsz, seq_len), generator=gen, dtype=torch.long).to(
            device
        )
        labels = input_ids.clone()
        labels[:, :4] = -100
        labels[:, -2:] = -100

        model.train()
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)

        assert out.loss is not None and torch.isfinite(out.loss), f"Non-finite loss: {out.loss}"
        assert out.lm_loss is not None and torch.isfinite(out.lm_loss), f"Non-finite lm_loss: {out.lm_loss}"
        assert out.kl_loss is not None and torch.isfinite(out.kl_loss), f"Non-finite kl_loss: {out.kl_loss}"
        assert out.per_loop_losses is not None and len(out.per_loop_losses) == 3
        for idx, l_r in enumerate(out.per_loop_losses):
            assert torch.isfinite(l_r), f"Non-finite per_loop_losses[{idx}]: {l_r}"
        assert out.num_loops_executed == 3

        assert out.exit_probs is not None and out.exit_probs.shape == (bsz, seq_len, 3)
        prob_sums = out.exit_probs.sum(dim=-1)
        assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5)

        out.loss.backward()

        assert model.alpha_mix.grad is not None and model.alpha_mix.grad.abs().item() > 0.0
        assert (
            model.exit_gate.proj.weight.grad is not None
            and model.exit_gate.proj.weight.grad.abs().max().item() > 0.0
        )
        assert model.engram_gates is not None
        assert (
            model.engram_gates["0"].w_out.weight.grad is not None
            and model.engram_gates["0"].w_out.weight.grad.abs().max().item() > 0.0
        )
        assert (
            model.core[0].self_attn.q_proj.weight.grad is not None
            and model.core[0].self_attn.q_proj.weight.grad.abs().max().item() > 0.0
        )
        assert (
            model.core[0].mlp.down_proj.weight.grad is not None
            and model.core[0].mlp.down_proj.weight.grad.abs().max().item() > 0.0
        )

        print(
            f"  loss={float(out.loss):.4f}, lm_loss={float(out.lm_loss):.4f}, kl_loss={float(out.kl_loss):.6f}, "
            f"per_loop={[round(float(x), 4) for x in out.per_loop_losses]}"
        )
        print(
            f"  grads: alpha_mix={float(model.alpha_mix.grad.abs()):.3e}, "
            f"exit_gate={float(model.exit_gate.proj.weight.grad.abs().max()):.3e}, "
            f"engram_w_out={float(model.engram_gates['0'].w_out.weight.grad.abs().max()):.3e}"
        )

        # Inference CDF early exit check
        model.eval()
        with torch.no_grad():
            out_ee = model(input_ids=input_ids, num_loops=3, q_threshold=0.4)
        assert 1 <= out_ee.num_loops_executed <= 3
        assert out_ee.logits.shape == (bsz, seq_len, model.config.vocab_size)
        assert torch.isfinite(out_ee.logits).all()
        print(f"  early_exit (q_threshold=0.4): num_loops_executed={out_ee.num_loops_executed}")
    finally:
        _cleanup(model)


def test_csa2_full_reindex_and_fp4_smoke() -> None:
    """Verify R=3 CSA2 sparse & sparse_fp4 forward+backward and zero R-fold global KV cache growth."""
    device = _get_device()
    dtype = torch.bfloat16
    print(f"\n[test_csa2_full_reindex_and_fp4_smoke] device={device}, dtype={dtype}")

    bsz, seq_len = 2, 96
    gen = torch.Generator(device="cpu").manual_seed(99)
    base_ids = torch.randint(0, 151936, (bsz, seq_len), generator=gen, dtype=torch.long).to(device)
    labels = base_ids.clone()
    labels[:, :8] = -100

    for mode in ("sparse", "sparse_fp4"):
        model = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            device=device,
            num_loops=3,
            engram_enabled=True,
            engram_zero_init=True,
            engram_table_size=4099,
            csa2_mode=mode,
            csa2_local_window=16,
            csa2_top_k=32,
        )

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
            model.train()
            model.zero_grad(set_to_none=True)
            out = model(input_ids=base_ids, labels=labels)

            assert out.loss is not None and torch.isfinite(out.loss), f"[{mode}] Non-finite loss: {out.loss}"
            assert out.num_loops_executed == 3
            assert out.per_loop_losses is not None and len(out.per_loop_losses) == 3
            assert all(torch.isfinite(x) for x in out.per_loop_losses)

            out.loss.backward()

            # Check gradients across core weights and zero NaNs/Infs
            assert (
                model.core[0].self_attn.q_proj.weight.grad is not None
                and model.core[0].self_attn.q_proj.weight.grad.abs().max().item() > 0.0
            )
            assert (
                model.core[0].mlp.down_proj.weight.grad is not None
                and model.core[0].mlp.down_proj.weight.grad.abs().max().item() > 0.0
            )
            for name, param in model.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), f"[{mode}] Non-finite grad on {name}"

            # Verify CSA2LoopCache contains exactly 1 global KV entry per core layer (no R-fold growth)
            assert len(captured_caches) == 1
            cache = captured_caches[0]
            assert len(cache.layers) == model.config.num_core_layers, (
                f"[{mode}] Expected {model.config.num_core_layers} cache entries, got {len(cache.layers)}"
            )
            expected_kv_shape = (bsz, model.config.num_key_value_heads, seq_len, model.config.head_dim)
            for layer_idx, entry in cache.layers.items():
                assert entry.key_states.shape == expected_kv_shape, f"Layer {layer_idx} K shape {entry.key_states.shape}"
                assert entry.value_states.shape == expected_kv_shape, f"Layer {layer_idx} V shape {entry.value_states.shape}"
                assert entry.last_selected_mask is None, (
                    f"Layer {layer_idx} should not cache last_selected_mask when csa2_reuse_last_loop=False"
                )

            # Loop 0 wrote once; Loops 1 and 2 reused the exact same global KV buffers
            assert len(observed_k_ptrs) == 3 and len(set(observed_k_ptrs)) == 1
            assert len(observed_v_ptrs) == 3 and len(set(observed_v_ptrs)) == 1

            print(
                f"  [{mode}] loss={float(out.loss):.4f}, cache_layers={len(cache.layers)}, "
                f"unique_kv_buffers=(K:{len(set(observed_k_ptrs))}, V:{len(set(observed_v_ptrs))}), "
                f"kv_shape={expected_kv_shape}"
            )
        finally:
            handle.remove()
            _cleanup(model)


def main() -> int:
    tests = [
        test_base_parity_bf16_engram_zero_init,
        test_engram_zero_init_exact_zero_delta,
        test_base_parity_fp32,
        test_parameter_counts_and_canonical_vocab,
        test_looping_r3_forward_backward_and_early_exit,
        test_csa2_full_reindex_and_fp4_smoke,
    ]
    print(f"Running Milestone 0 verification suite on {MODEL_ID} (device={_get_device()})...")
    for fn in tests:
        fn()
    print("\nALL MILESTONE 0 TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
