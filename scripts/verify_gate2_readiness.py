#!/usr/bin/env python3
"""Pre-Launch Verification Suite for Option B Gate 2 (`stage1_scale_r3_engram.pt`, 6B -> 20B Dense 4K CPT + Depth-V2).

Modes:
  --mode cpu  (0 GPU-h on ice-cpu):
    1. Exact Step-0 per-loop logit parity (`r=0,1,2`, `max_logit_diff == 0.0`) comparing vanilla
       `stage1_scale_r3_engram.pt` vs. Depth-V2 fork (`loop_conditioned_norms=True`, `loop_lora_rank=16`,
       `loop_lora_alpha=32.0`, `loop_loss_weights=(0.05,0.15,0.80)`, `exit_kl_beta=0.0`, `freeze_exit_gate=True`,
       NO Stage 3B special-token QR init or 5x row multiplier).
    2. Deterministic 3-step `FP32MasterAdamW` + `LambdaLR` + `DeterministicMemmapLoader` checkpoint save/reload
       resume parity test (exact bit-for-bit loss & weight match on Step 3).

  --mode gpu  (~2-3 min on 1x H200):
    20-step throughput, VRAM (<132 GB, NO --grad-checkpoint), and gradient-stability gate comparing:
      - Compiled BF16 + `cut_ce` (`b6_ga4` and `b4_ga6` at 98,304 tok/GPU/step = 393,216 tok/step on 4 GPUs)
      - TE `Float8BlockScaling` (`HYBRID`) + `cut_ce` (eager & compiled, `b6_ga4` and `b4_ga6`)
    on our EXACT `stage1_scale_r3_engram.pt` + Depth-V2 + `FP32MasterAdamW` model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.checkpoint import load_resumable_checkpoint, save_resumable_checkpoint  # noqa: E402
from looped_qwen3.data import DeterministicMemmapLoader  # noqa: E402
from looped_qwen3.fp8 import configure_hopper_fp8_env  # noqa: E402
from train_stage3_fp4_and_sft import FP32MasterAdamW, load_stage_checkpoint_smart  # noqa: E402

configure_hopper_fp8_env()


def _per_loop_logits(model: Qwen3LoopedCSAEngram, input_ids: torch.Tensor) -> List[torch.Tensor]:
    """Run forward pass and capture exact Coda + LM-head logits for every loop r in 0..R-1."""
    was_loops = model.config.num_loops
    outs: List[torch.Tensor] = []
    try:
        for r in range(1, was_loops + 1):
            model.config.num_loops = r
            out = model(input_ids=input_ids, return_logits=True)
            assert out.logits is not None
            outs.append(out.logits.detach().float().cpu())
    finally:
        model.config.num_loops = was_loops
    return outs


def run_cpu_parity_and_resume(ckpt_path: Path, model_id: str, output_json: Path) -> Dict[str, Any]:
    device = torch.device("cpu")
    print(f"=== [Gate-2 CPU 1/2] Exact Step-0 Per-Loop Parity ({ckpt_path}) ===", flush=True)
    base_overrides = {
        "csa2_mode": "dense",
        "ce_backend": "tiled_python",
        "coda_loss_mode": "all_loops",
    }
    vanilla, _ = load_stage_checkpoint_smart(
        ckpt_path,
        model_id=model_id,
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
        config_overrides=base_overrides,
        enable_indexers=False,
    )
    dv2_overrides = {
        **base_overrides,
        "loop_conditioned_norms": True,
        "loop_lora_rank": 16,
        "loop_lora_alpha": 32.0,
        "loop_loss_weights": (0.05, 0.15, 0.80),
        "exit_kl_beta": 0.0,
    }
    dv2, _ = load_stage_checkpoint_smart(
        ckpt_path,
        model_id=model_id,
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
        config_overrides=dv2_overrides,
        enable_indexers=False,
    )
    for p in dv2.exit_gate.parameters():
        p.requires_grad_(False)

    vanilla.eval()
    dv2.eval()

    gen = torch.Generator(device="cpu").manual_seed(2026)
    inp = torch.randint(100, 30000, (1, 64), generator=gen, dtype=torch.long)

    with torch.no_grad():
        v_logits = _per_loop_logits(vanilla, inp)
        d_logits = _per_loop_logits(dv2, inp)

    per_loop_diffs = [float((a - b).abs().max().item()) for a, b in zip(v_logits, d_logits)]
    max_diff = max(per_loop_diffs)
    emb_diff = float((vanilla.embed_tokens.weight.float() - dv2.embed_tokens.weight.float()).abs().max().item())

    # Verify Depth-V2 param classification & optimizer groups with FP32MasterAdamW (special_token_lr_mult=1.0)
    opt_check = FP32MasterAdamW(
        list(dv2.named_parameters()),
        lr=3e-5,
        weight_decay=0.01,
        device=device,
        special_token_lr_mult=1.0,
        depth_v2_lr_mult=5.0,
    )
    group_summary = [
        {"name": g.get("group_name"), "lr": g["lr"], "wd": g["weight_decay"], "n_params": sum(p.numel() for p in g["params"])}
        for g in opt_check.param_groups
    ]
    exit_gate_trainable = sum(p.numel() for p in dv2.exit_gate.parameters() if p.requires_grad)

    print(f"  per_loop_max_logit_diff = {per_loop_diffs} (max={max_diff:.8f})", flush=True)
    print(f"  embed_tokens_max_diff   = {emb_diff:.8f}", flush=True)
    print(f"  exit_gate_trainable     = {exit_gate_trainable}", flush=True)
    print(f"  optimizer_groups        = {group_summary}", flush=True)

    assert max_diff == 0.0, f"Step-0 Depth-V2 per-loop parity FAILED: {per_loop_diffs}"
    assert emb_diff == 0.0, f"Embeddings mutated at Step 0: {emb_diff}"
    assert exit_gate_trainable == 0, f"exit_gate must be frozen, got {exit_gate_trainable} trainable"
    assert opt_check.depth_v2_param_count > 10_000_000, f"Depth-V2 param count too low: {opt_check.depth_v2_param_count}"

    del vanilla, dv2, opt_check
    gc.collect()

    print("\n=== [Gate-2 CPU 2/2] Deterministic FP32MasterAdamW Resume Test ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        shard = tdir / "train_shard_0000.bin"
        rng = np.random.default_rng(1234)
        rng.integers(10, 500, size=(2048,), dtype=np.uint32).tofile(shard)

        tiny_cfg = Qwen3LoopedCSAEngramConfig(
            vocab_size=512,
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
            engram_table_size=127,
            engram_head_dim=8,
            loop_conditioned_norms=True,
            loop_lora_rank=4,
            loop_lora_alpha=8.0,
            loop_loss_weights=(0.05, 0.15, 0.80),
            exit_kl_beta=0.0,
            csa2_mode="dense",
            ce_backend="tiled_python",
        )

        def _make_run():
            torch.manual_seed(999)
            m = Qwen3LoopedCSAEngram(tiny_cfg).to(dtype=torch.bfloat16)
            m.alpha_mix.data = m.alpha_mix.data.float()
            m.rotary_emb.inv_freq = m.rotary_emb.inv_freq.float()
            for p in m.exit_gate.parameters():
                p.requires_grad_(False)
            opt = FP32MasterAdamW(
                list(m.named_parameters()),
                lr=3e-5,
                weight_decay=0.01,
                device=device,
                special_token_lr_mult=1.0,
                depth_v2_lr_mult=5.0,
            )
            sched = torch.optim.lr_scheduler.LambdaLR(opt.opt, lr_lambda=lambda s: min(1.0, (s + 1) / 3.0))
            ldr = DeterministicMemmapLoader([shard], micro_batch=2, seq_len=32, rank=0, world_size=1, device=device, return_shifted_labels=False)
            return m, opt, sched, ldr

        def _one_step(m, opt, sched, ldr):
            opt.zero_grad(set_to_none=True)
            x, y = ldr.next_batch()
            out = m(input_ids=x, labels=y)
            out.loss.backward()
            gn = opt.copy_grads_and_clip(1.0)
            opt.step()
            sched.step()
            return float(out.loss.detach().item()), gn

        # Continuous 3-step reference
        m_ref, opt_ref, sched_ref, ldr_ref = _make_run()
        ckpt_file = tdir / "step2.pt"
        ref_losses = []
        for st in (1, 2, 3):
            loss_val, _ = _one_step(m_ref, opt_ref, sched_ref, ldr_ref)
            ref_losses.append(loss_val)
            if st == 2:
                save_resumable_checkpoint(ckpt_file, m_ref, opt_ref, sched_ref, ldr_ref, global_step=2)

        # Resumed from step 2 -> step 3
        m_res, opt_res, sched_res, ldr_res = _make_run()
        meta = load_resumable_checkpoint(ckpt_file, m_res, optimizer=opt_res, scheduler=sched_res, loader=ldr_res, restore_rng=True)
        assert meta["global_step"] == 2
        res_loss3, _ = _one_step(m_res, opt_res, sched_res, ldr_res)

        loss3_diff = abs(ref_losses[2] - res_loss3)
        weight_diff = max(
            float((a.float() - b.float()).abs().max().item())
            for a, b in zip(m_ref.parameters(), m_res.parameters())
        )
        print(f"  step3_loss_diff = {loss3_diff:.10f}, post_step3_max_weight_diff = {weight_diff:.10f}", flush=True)
        assert loss3_diff == 0.0 and weight_diff == 0.0, f"Resume mismatch: loss={loss3_diff}, weight={weight_diff}"

    report = {
        "mode": "cpu_parity_and_resume",
        "ckpt": str(ckpt_path),
        "per_loop_max_logit_diff": per_loop_diffs,
        "max_logit_diff": max_diff,
        "embed_tokens_max_diff": emb_diff,
        "exit_gate_trainable_params": exit_gate_trainable,
        "depth_v2_param_count": sum(g["n_params"] for g in group_summary if str(g["name"]).startswith("depth_v2")),
        "optimizer_groups": group_summary,
        "resume_step3_loss_diff": loss3_diff,
        "resume_step3_weight_diff": weight_diff,
        "status": "PASS",
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nGATE2_CPU_PARITY_AND_RESUME_PASS -> {output_json}", flush=True)
    return report


def _bench_one_config(
    *,
    name: str,
    ckpt_path: Path,
    model_id: str,
    shard_path: Path,
    use_fp8: bool,
    compile_core: bool,
    micro_batch: int,
    grad_accum: int,
    seq_len: int,
    warmup_steps: int,
    measure_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    print(
        f"\n--- Benchmarking [{name}] fp8={use_fp8} compile={compile_core} b={micro_batch} ga={grad_accum} seq={seq_len} ---",
        flush=True,
    )
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    try:
        overrides = {
            "csa2_mode": "dense",
            "ce_backend": "cut_ce",
            "coda_loss_mode": "all_loops",
            "loop_conditioned_norms": True,
            "loop_lora_rank": 16,
            "loop_lora_alpha": 32.0,
            "loop_loss_weights": (0.05, 0.15, 0.80),
            "exit_kl_beta": 0.0,
        }
        model, _ = load_stage_checkpoint_smart(
            ckpt_path,
            model_id=model_id,
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=use_fp8,
            fp8_format="HYBRID",
            config_overrides=overrides,
            enable_indexers=False,
        )
        for p in model.exit_gate.parameters():
            p.requires_grad_(False)
        if compile_core:
            model.compile_core(include_prelude_coda=True)

        opt = FP32MasterAdamW(
            list(model.named_parameters()),
            lr=3e-5,
            weight_decay=0.01,
            device=device,
            special_token_lr_mult=1.0,
            depth_v2_lr_mult=5.0,
        )
        loader = DeterministicMemmapLoader(
            [shard_path],
            micro_batch=micro_batch,
            seq_len=seq_len,
            rank=0,
            world_size=1,
            device=device,
            return_shifted_labels=False,
        )
        model.train()

        toks_per_step_gpu = micro_batch * grad_accum * seq_len
        step_times: List[float] = []
        losses: List[float] = []
        gnorms: List[float] = []
        nan_steps = 0

        total_steps = warmup_steps + measure_steps
        for step in range(1, total_steps + 1):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(grad_accum):
                x, y = loader.next_batch()
                out = model(input_ids=x, labels=y)
                loss = out.loss / float(grad_accum)
                loss.backward()
                loss_acc += float(out.loss.detach().item()) / float(grad_accum)
            gn = opt.copy_grads_and_clip(1.0)
            if not math.isfinite(gn) or not math.isfinite(loss_acc):
                nan_steps += 1
            opt.step()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            if step > warmup_steps:
                step_times.append(dt)
                losses.append(loss_acc)
                gnorms.append(gn)
            if step in (1, warmup_steps, total_steps):
                print(
                    f"  [{name} step {step:2d}/{total_steps}] dt={dt:.3f}s ({toks_per_step_gpu/dt:,.0f} tok/s/GPU) "
                    f"loss={loss_acc:.4f} gn={gn:.3f}",
                    flush=True,
                )

        peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        mean_dt = sum(step_times) / len(step_times)
        tok_s_gpu = toks_per_step_gpu / mean_dt
        gpu_h_per_b = 1e9 / (tok_s_gpu * 3600.0)
        res = {
            "name": name,
            "status": "OK",
            "use_fp8": use_fp8,
            "compile_core": compile_core,
            "micro_batch": micro_batch,
            "grad_accum": grad_accum,
            "seq_len": seq_len,
            "tokens_per_step_per_gpu": toks_per_step_gpu,
            "tokens_per_step_4gpu": toks_per_step_gpu * 4,
            "mean_step_sec": round(mean_dt, 4),
            "tok_per_sec_per_gpu": round(tok_s_gpu, 1),
            "est_4gpu_agg_tok_per_sec": round(tok_s_gpu * 4 * 0.97, 1),
            "est_gpu_hours_per_1B_tok": round(gpu_h_per_b / 0.97, 2),
            "est_gpu_hours_for_14B_tok": round(14.0 * gpu_h_per_b / 0.97, 1),
            "peak_vram_gb": round(peak_gb, 2),
            "vram_under_132gb": peak_gb < 132.0,
            "nan_steps": nan_steps,
            "first_loss": round(losses[0], 4),
            "last_loss": round(losses[-1], 4),
            "min_grad_norm": round(min(gnorms), 4),
            "max_grad_norm": round(max(gnorms), 4),
        }
        print(f"  => RESULT [{name}]: {json.dumps(res)}", flush=True)
        del model, opt, loader
        gc.collect()
        torch.cuda.empty_cache()
        return res
    except Exception as exc:
        peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        print(f"  => FAILED [{name}]: {type(exc).__name__}: {exc} (peak_vram={peak_gb:.2f} GB)", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "name": name,
            "status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}",
            "use_fp8": use_fp8,
            "compile_core": compile_core,
            "micro_batch": micro_batch,
            "grad_accum": grad_accum,
            "peak_vram_gb": round(peak_gb, 2),
        }


def run_gpu_bench(ckpt_path: Path, model_id: str, shard_path: Path, output_json: Path, measure_steps: int) -> Dict[str, Any]:
    device = torch.device("cuda", 0)
    gpu_name = torch.cuda.get_device_name(device)
    print(f"=== Gate-2 20-Step FP8 vs. Compiled BF16 + cut_ce Benchmark ({gpu_name}) ===", flush=True)

    configs = [
        ("bf16_compiled_b6_ga4", False, True, 6, 4),
        ("bf16_compiled_b4_ga6", False, True, 4, 6),
        ("fp8_hybrid_eager_b6_ga4", True, False, 6, 4),
        ("fp8_hybrid_eager_b4_ga6", True, False, 4, 6),
        ("fp8_hybrid_compiled_b4_ga6", True, True, 4, 6),
    ]
    results = []
    for name, fp8, comp, b, ga in configs:
        results.append(
            _bench_one_config(
                name=name,
                ckpt_path=ckpt_path,
                model_id=model_id,
                shard_path=shard_path,
                use_fp8=fp8,
                compile_core=comp,
                micro_batch=b,
                grad_accum=ga,
                seq_len=4096,
                warmup_steps=3,
                measure_steps=measure_steps,
                device=device,
            )
        )

    valid = [r for r in results if r.get("status") == "OK" and r.get("vram_under_132gb") and r.get("nan_steps", 1) == 0]
    best = max(valid, key=lambda r: r["tok_per_sec_per_gpu"]) if valid else None
    report = {
        "gpu_name": gpu_name,
        "ckpt": str(ckpt_path),
        "shard": str(shard_path),
        "measure_steps": measure_steps,
        "results": results,
        "recommended": best,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nRECOMMENDED_GATE2_CONFIG: {json.dumps(best, indent=2)}", flush=True)
    print(f"Saved Gate-2 benchmark report -> {output_json}", flush=True)
    return report


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cpu", "gpu"], required=True)
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints_scale_stage1/stage1_scale_r3_engram.pt"))
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--shard", type=Path, default=Path("data/shards_scale_20b/train_shard_0000.bin"))
    p.add_argument("--measure-steps", type=int, default=20)
    p.add_argument("--output-json", type=Path, required=True)
    args = p.parse_args()

    if args.mode == "cpu":
        run_cpu_parity_and_resume(args.ckpt, args.model_id, args.output_json)
    else:
        run_gpu_bench(args.ckpt, args.model_id, args.shard, args.output_json, args.measure_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
