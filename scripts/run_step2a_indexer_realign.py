#!/usr/bin/env python3
"""Step 2A — De-Confounded CSA2 Indexer-Only Realignment (Strictly Long-Context Scoped).

Forks from `checkpoints_scale_stage3/stage3b_depth_v2_chat_reasoning.pt` (`csa2_refresh_local_kv=False`),
freezes the ENTIRE backbone + Depth-V2 LoRAs/norms + Engram + exit_gate, and trains ONLY `.csa2_indexer.`
on 8K sequences (50% Pretrain + 50% SFT-A) using detached KL distillation until `indexer_kl_loss < 0.25`.

Tests two strictly controlled variants against the drifted baseline:
  1. `baseline_drifted`      : unmodified `stage3b_depth_v2_chat_reasoning.pt`
  2. `step2a_shared_q_idx`   : train ONLY `.csa2_indexer.` with shared `q_idx_proj` across loops
  3. `step2a_perloop_q_idx`  : train ONLY `.csa2_indexer.` with per-loop `q_idx_proj` (+2.62M params)

Evaluates STRICTLY where CSA2 sparsity is active (`L > top_k + local_window = 1,280`):
  - 8K Pretrain & 8K SFT-A Val PPL + detached `indexer_kl_loss`
  - 8K / 16K / 32K RULER (`var_tracking_4hop` + `mk_niah`, `sparse_fp4_reindex` vs `sparse_fp4_reuse`)
Does NOT waste GPU-h on short GSM8K / short MATH-500 where CSA2 keeps 100% of tokens.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_credibility_suite import _build_ruler_items, _eval_ruler_mode, exact_mcnemar_test  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from looped_qwen3.data import DeterministicMemmapLoader  # noqa: E402
from looped_qwen3.checkpoint import save_resumable_checkpoint  # noqa: E402
from train_stage3_fp4_and_sft import (  # noqa: E402
    _open_sft_loader,
    evaluate_pretrain_val_ppl,
    evaluate_sft_validation,
    load_stage_checkpoint_smart,
)


@torch.no_grad()
def measure_indexer_kl(
    model: nn.Module,
    pretrain_val_bin: Path,
    sft_val_bin: Path,
    sft_val_meta: Path,
    *,
    seq_len: int = 8192,
    num_batches: int = 8,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure detached CSA2 `indexer_kl_loss` on identical 8K Pretrain & 8K SFT-A val batches."""
    model.eval()
    pt_loader = DeterministicMemmapLoader(
        [pretrain_val_bin], micro_batch=1, seq_len=seq_len, rank=0, world_size=1, device=device
    )
    pt_kls: List[float] = []
    for _ in range(num_batches):
        x, _ = pt_loader.next_batch()
        out = model(input_ids=x, labels=None, return_logits=False, compute_indexer_warmup_loss=True)
        if out.indexer_kl_loss is not None:
            pt_kls.append(float(out.indexer_kl_loss.detach().float().item()))

    sft_loader = _open_sft_loader(
        sft_val_bin,
        sft_val_meta,
        micro_batch=1,
        seq_len=seq_len,
        pad_token_id=151643,
        rank=0,
        world_size=1,
        device=device,
    )
    sft_kls: List[float] = []
    for _ in range(num_batches):
        x, _, pos_ids, mask_4d = sft_loader.next_batch()
        out = model(
            input_ids=x,
            labels=None,
            position_ids=pos_ids,
            attention_mask=mask_4d,
            return_logits=False,
            compute_indexer_warmup_loss=True,
        )
        if out.indexer_kl_loss is not None:
            sft_kls.append(float(out.indexer_kl_loss.detach().float().item()))

    pt_mean = sum(pt_kls) / max(1, len(pt_kls))
    sft_mean = sum(sft_kls) / max(1, len(sft_kls))
    return {
        "pretrain_8k_indexer_kl": round(pt_mean, 5),
        "sft_a_8k_indexer_kl": round(sft_mean, 5),
        "combined_8k_indexer_kl": round(0.5 * (pt_mean + sft_mean), 5),
    }


def evaluate_long_context_suite(
    model: nn.Module,
    tokenizer: Any,
    *,
    label: str,
    pretrain_val_bin: Path,
    sft_val_bin: Path,
    sft_val_meta: Path,
    ruler_lengths: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate 8K Val PPL + 8K Indexer KL + 8K/16K/32K RULER (Reindex vs Reuse)."""
    model.eval()
    model.config.csa2_mode = "sparse_fp4"
    model.config.num_loops = 3

    kl_res = measure_indexer_kl(
        model, pretrain_val_bin, sft_val_bin, sft_val_meta, seq_len=8192, num_batches=8, device=device
    )
    pt_fp4 = evaluate_pretrain_val_ppl(
        model,
        pretrain_val_bin,
        csa2_mode="sparse_fp4",
        seq_len=8192,
        micro_batch=1,
        num_batches=8,
        rank=0,
        world_size=1,
        device=device,
        is_distributed=False,
    )
    sft_fp4 = evaluate_sft_validation(
        model,
        sft_val_bin,
        sft_val_meta,
        csa2_mode="sparse_fp4",
        seq_len=8192,
        micro_batch=1,
        num_batches=16,
        rank=0,
        world_size=1,
        device=device,
        is_distributed=False,
    )
    print(
        f"  [{label} | 8K Val] kl={kl_res} | "
        f"pt_fp4_ppl={pt_fp4['final_loop_ppl']} dL={pt_fp4['delta_l_last_minus_l0']:+.5f} | "
        f"sft_fp4_ppl={sft_fp4['sft_final_loop_ppl']} dL={sft_fp4['delta_l_last_minus_l0']:+.5f}",
        flush=True,
    )

    ruler_out: Dict[str, Any] = {}
    for target_len in ruler_lengths:
        items = _build_ruler_items(tokenizer, target_len=target_len, seed=2026)
        len_res: Dict[str, Any] = {}
        raw_ok: Dict[str, List[bool]] = {}
        for mname, freuse in [("sparse_fp4_reindex", False), ("sparse_fp4_reuse", True)]:
            r = _eval_ruler_mode(
                model,
                tokenizer,
                items,
                csa2_mode="sparse_fp4",
                force_reuse_all_later_loops=freuse,
                device=device,
            )
            raw_ok[mname] = r.pop("_per_item_ok")
            len_res[mname] = r
            print(
                f"  [{label} | RULER L={target_len} | {mname:<18}] "
                f"overall={r['overall_acc']*100:.1f}% tasks={r['by_task']} ({r['elapsed_sec']}s)",
                flush=True,
            )
            torch.cuda.empty_cache()

        len_res["mcnemar_reindex_vs_reuse"] = exact_mcnemar_test(
            raw_ok["sparse_fp4_reuse"], raw_ok["sparse_fp4_reindex"]
        )
        ruler_out[f"L={target_len}"] = len_res

    return {
        "indexer_kl": kl_res,
        "pretrain_8k_fp4": pt_fp4,
        "sft_a_8k_fp4": sft_fp4,
        "ruler": ruler_out,
    }


def train_indexer_only(
    *,
    base_ckpt: Path,
    output_ckpt: Path,
    per_loop_q_idx: bool,
    pretrain_train_bins: List[Path],
    sft_train_bin: Path,
    sft_train_meta: Path,
    pretrain_val_bin: Path,
    sft_val_bin: Path,
    sft_val_meta: Path,
    max_steps: int,
    grad_accum: int,
    seq_len: int,
    lr: float,
    target_kl: float,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Freeze all non-indexer params and train ONLY `.csa2_indexer.` with detached KL distillation."""
    label = "step2a_perloop_q_idx" if per_loop_q_idx else "step2a_shared_q_idx"
    print(f"\n=== Training {label} (per_loop_q_idx={per_loop_q_idx}, max_steps={max_steps}, lr={lr}) ===", flush=True)

    overrides: Dict[str, Any] = {"csa2_per_loop_q_idx": bool(per_loop_q_idx)}
    model, _ = load_stage_checkpoint_smart(
        base_ckpt,
        model_id="Qwen/Qwen3-0.6B-Base",
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
        config_overrides=overrides,
    )
    enable_csa2_indexers(model)
    model.config.csa2_mode = "sparse_fp4"
    model.config.num_loops = 3

    # Strictly freeze everything EXCEPT `.csa2_indexer.`
    trainable_params: List[nn.Parameter] = []
    trainable_names: List[str] = []
    for name, p in model.named_parameters():
        if ".csa2_indexer." in name:
            p.requires_grad_(True)
            trainable_params.append(p)
            trainable_names.append(name)
        else:
            p.requires_grad_(False)

    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"  [{label}] Trainable `.csa2_indexer.` tensors={len(trainable_params)} "
        f"params={n_trainable:,} ({n_trainable / 1e6:.3f}M); all backbone/LoRA/norm/Engram/exit params FROZEN.",
        flush=True,
    )

    pre_kl = measure_indexer_kl(
        model, pretrain_val_bin, sft_val_bin, sft_val_meta, seq_len=8192, num_batches=8, device=device
    )
    print(f"  [{label}] Pre-train 8K Val KL: {pre_kl}", flush=True)

    # Optimize in FP32 master copy? `.csa2_indexer.` weights are BF16 or FP32 -> promote `.csa2_indexer.` params
    # to FP32 during training (or cast back to BF16 at save) so AdamW has zero BF16 ULP underflow!
    for p in trainable_params:
        p.data = p.data.float()

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    def _lr_lambda(step_idx: int) -> float:
        warmup = max(1, min(20, max_steps // 10))
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / float(max(1, max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    pt_loader = DeterministicMemmapLoader(
        pretrain_train_bins, micro_batch=1, seq_len=seq_len, rank=0, world_size=1, device=device
    )
    sft_loader = _open_sft_loader(
        sft_train_bin,
        sft_train_meta,
        micro_batch=1,
        seq_len=seq_len,
        pad_token_id=151643,
        rank=0,
        world_size=1,
        device=device,
    )

    model.eval()  # keep deterministic dropout=0, backbone frozen; gradients still flow into `.csa2_indexer.`!
    t0 = time.perf_counter()
    kl_history: List[Dict[str, Any]] = []
    best_combined_kl = pre_kl["combined_8k_indexer_kl"]
    steps_run = 0

    for step in range(max_steps):
        optimizer.zero_grad(set_to_none=True)
        step_kl_sum = 0.0

        for m_idx in range(grad_accum):
            # Alternate 50% Pretrain 8K + 50% SFT-A 8K so indexer works on both long narrative/code & chat/reasoning
            if (step * grad_accum + m_idx) % 2 == 0:
                x, _ = pt_loader.next_batch()
                out = model(
                    input_ids=x,
                    labels=None,
                    return_logits=False,
                    compute_indexer_warmup_loss=True,
                )
            else:
                x, _, pos_ids, mask_4d = sft_loader.next_batch()
                out = model(
                    input_ids=x,
                    labels=None,
                    position_ids=pos_ids,
                    attention_mask=mask_4d,
                    return_logits=False,
                    compute_indexer_warmup_loss=True,
                )
            assert out.indexer_kl_loss is not None
            loss = out.indexer_kl_loss / float(grad_accum)
            loss.backward()
            step_kl_sum += float(out.indexer_kl_loss.detach().float().item()) / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        if not math.isfinite(grad_norm) or not math.isfinite(step_kl_sum):
            raise FloatingPointError(f"[{label}] Non-finite KL/grad_norm at step {step}: kl={step_kl_sum}, gn={grad_norm}")
        optimizer.step()
        scheduler.step()
        steps_run = step + 1

        if step == 0 or (step + 1) % 25 == 0 or (step + 1) == max_steps:
            val_kl = measure_indexer_kl(
                model, pretrain_val_bin, sft_val_bin, sft_val_meta, seq_len=8192, num_batches=8, device=device
            )
            cur_lr = scheduler.get_last_lr()[0]
            rec = {
                "step": step + 1,
                "train_kl": round(step_kl_sum, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": round(cur_lr, 7),
                **val_kl,
            }
            kl_history.append(rec)
            print(
                f"  [{label} step {step + 1:3d}/{max_steps}] train_kl={step_kl_sum:.4f} "
                f"val_pt_kl={val_kl['pretrain_8k_indexer_kl']:.4f} val_sft_kl={val_kl['sft_a_8k_indexer_kl']:.4f} "
                f"comb_kl={val_kl['combined_8k_indexer_kl']:.4f} gn={grad_norm:.3f} lr={cur_lr:.2e}",
                flush=True,
            )
            if val_kl["combined_8k_indexer_kl"] < best_combined_kl:
                best_combined_kl = val_kl["combined_8k_indexer_kl"]
            # Early stop only after minimum 100 steps AND both pretrain & SFT val KL are safely below target_kl
            if (
                (step + 1) >= 100
                and val_kl["pretrain_8k_indexer_kl"] < target_kl
                and val_kl["sft_a_8k_indexer_kl"] < target_kl
            ):
                print(
                    f"  [{label}] Both pretrain ({val_kl['pretrain_8k_indexer_kl']:.4f}) & "
                    f"SFT-A ({val_kl['sft_a_8k_indexer_kl']:.4f}) val KL < {target_kl}! Early stopping at step {step + 1}.",
                    flush=True,
                )
                break

    elapsed_sec = round(time.perf_counter() - t0, 2)
    # Cast trained `.csa2_indexer.` back to BF16 to match checkpoint dtype cleanly
    for p in trainable_params:
        p.data = p.data.to(dtype=torch.bfloat16)

    post_kl = measure_indexer_kl(
        model, pretrain_val_bin, sft_val_bin, sft_val_meta, seq_len=8192, num_batches=8, device=device
    )
    print(f"  [{label}] Post-train (BF16) 8K Val KL: {post_kl} ({elapsed_sec}s)", flush=True)

    output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_resumable_checkpoint(
        output_ckpt,
        model,
        optimizer=None,
        scheduler=None,
        loader=None,
        global_step=steps_run,
        extra_meta={
            "stage": "step2a_indexer_realign",
            "variant": label,
            "base_checkpoint": str(base_ckpt),
            "config": model.config.to_dict(),
            "pre_kl": pre_kl,
            "post_kl": post_kl,
            "steps_run": steps_run,
        },
    )
    print(f"  [{label}] Saved checkpoint -> {output_ckpt}", flush=True)

    train_meta = {
        "variant": label,
        "per_loop_q_idx": per_loop_q_idx,
        "trainable_params": n_trainable,
        "steps_run": steps_run,
        "elapsed_sec": elapsed_sec,
        "pre_kl": pre_kl,
        "post_kl": post_kl,
        "history": kl_history,
        "output_checkpoint": str(output_ckpt),
    }
    return model, train_meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 2A: Indexer-Only Realignment (Strictly Long-Context Scoped).")
    parser.add_argument(
        "--base-ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage3/stage3b_depth_v2_chat_reasoning.pt"),
    )
    parser.add_argument("--pretrain-shards-dir", type=Path, default=Path("data/shards_scale"))
    parser.add_argument("--sft-shards-dir", type=Path, default=Path("data/sft_branch_a_chat_reasoning"))
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target-kl", type=float, default=0.22)
    parser.add_argument("--ruler-lengths", nargs="+", type=int, default=[8192, 16384, 32768])
    parser.add_argument("--output-json", type=Path, default=Path("logs/step2a_indexer_realign.json"))
    args = parser.parse_args()

    device = torch.device("cuda", 0)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    tokenizer.padding_side = "left"

    # Resolve 8K pretrain + SFT shards
    pt_manifest = json.loads((args.pretrain_shards_dir / "manifest.json").read_text(encoding="utf-8"))
    pt_train_bins = [args.pretrain_shards_dir / e["filename"] for e in pt_manifest["train_shards"][:4]]
    pt_val_bin = args.pretrain_shards_dir / pt_manifest["val_shards"][0]["filename"]

    sft_manifest = json.loads((args.sft_shards_dir / "manifest.json").read_text(encoding="utf-8"))
    sft_train_bin = args.sft_shards_dir / sft_manifest["sft_train_shards"][0]["filename"]
    sft_train_meta = args.sft_shards_dir / sft_manifest["sft_train_shards"][0]["meta_filename"]
    sft_val_bin = args.sft_shards_dir / sft_manifest["sft_val_shards"][0]["filename"]
    sft_val_meta = args.sft_shards_dir / sft_manifest["sft_val_shards"][0]["meta_filename"]

    report: Dict[str, Any] = {
        "base_checkpoint": str(args.base_ckpt),
        "scope": "strictly_long_context_L_gt_1280",
        "ruler_lengths": args.ruler_lengths,
        "variants": {},
    }

    # 1. Baseline drifted Depth-V2
    print("\n=== [1/3] Baseline Drifted Depth-V2 (stage3b_depth_v2_chat_reasoning.pt) ===", flush=True)
    base_model, _ = load_stage_checkpoint_smart(
        args.base_ckpt,
        model_id="Qwen/Qwen3-0.6B-Base",
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
    )
    enable_csa2_indexers(base_model)
    report["variants"]["baseline_drifted"] = {
        "eval": evaluate_long_context_suite(
            base_model,
            tokenizer,
            label="baseline_drifted",
            pretrain_val_bin=pt_val_bin,
            sft_val_bin=sft_val_bin,
            sft_val_meta=sft_val_meta,
            ruler_lengths=args.ruler_lengths,
            device=device,
        )
    }
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # Persist partial report after each variant
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 2. Step 2A-Shared & 3. Step 2A-PerLoop
    for per_loop, key, ckpt_name in [
        (False, "step2a_shared_q_idx", "checkpoints_scale_stage3/stage3b_depth_v2_step2a_idx_shared.pt"),
        (True, "step2a_perloop_q_idx", "checkpoints_scale_stage3/stage3b_depth_v2_step2a_idx_perloop.pt"),
    ]:
        model, train_meta = train_indexer_only(
            base_ckpt=args.base_ckpt,
            output_ckpt=Path(ckpt_name),
            per_loop_q_idx=per_loop,
            pretrain_train_bins=pt_train_bins,
            sft_train_bin=sft_train_bin,
            sft_train_meta=sft_train_meta,
            pretrain_val_bin=pt_val_bin,
            sft_val_bin=sft_val_bin,
            sft_val_meta=sft_val_meta,
            max_steps=args.max_steps,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            lr=args.lr,
            target_kl=args.target_kl,
            device=device,
        )
        eval_res = evaluate_long_context_suite(
            model,
            tokenizer,
            label=key,
            pretrain_val_bin=pt_val_bin,
            sft_val_bin=sft_val_bin,
            sft_val_meta=sft_val_meta,
            ruler_lengths=args.ruler_lengths,
            device=device,
        )
        report["variants"][key] = {"train": train_meta, "eval": eval_res}
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nStep 2A complete! Saved full report -> {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
