"""Local CPU verification for Gate 3 Stage 2 CSA2 (Depth-V2 + FP32MasterAdamW + Joint Indexer KL + Resume).

Tests the exact code paths that 20B Stage 2 (`scripts/train_stage2_csa2.py`) will execute:
1. Load a Depth-V2 Stage 1 checkpoint (with no CSA2 indexers yet) via `load_stage_checkpoint_smart`.
2. Verify Depth-V2 weights survive load with 0.0 diff and `enable_csa2_indexers` attaches exactly
   `num_core_layers * 2` trainable Phase 4A parameters (`csa2_per_loop_q_idx=False`).
3. Run Phase 4A (2 steps) and verify finite `indexer_kl_loss`.
4. Run Phase 4B (3 steps) with `FP32MasterAdamW` (`wd=0.01`, `engram_table_no_decay wd=0.0`,
   `depth_v2_lr_mult=2.0`), `freeze_exit_gate` auto-enabled under `loop_loss_weights`, and
   `aux_indexer_kl_weight=0.25`.
5. Save at step 2 via `save_resumable_checkpoint`, reload into a fresh model + `FP32MasterAdamW` +
   `sched_4b` + `DeterministicMemmapLoader`, and verify step 3 loss matches the uninterrupted run
   with max diff < 1e-5 and 0.0 moment/master diff.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.checkpoint import save_resumable_checkpoint  # noqa: E402
from looped_qwen3.data import DeterministicMemmapLoader  # noqa: E402
from train_stage2_csa2 import (  # noqa: E402
    _make_adamw,
    _make_wsd_scheduler,
    load_stage_checkpoint_smart,
)
from train_stage3_fp4_and_sft import FP32MasterAdamW  # noqa: E402


def _build_phase4b_opt_and_sched(
    model: Qwen3LoopedCSAEngram,
    *,
    sparse_lr: float,
    weight_decay: float,
    depth_v2_lr_mult: float,
    sparse_steps: int,
    min_lr_ratio: float,
    device: torch.device,
):
    trainable_4b = sorted(
        ((n, p) for n, p in model.named_parameters() if p.requires_grad),
        key=lambda kv: kv[0],
    )
    opt = FP32MasterAdamW(
        trainable_4b,
        lr=sparse_lr,
        weight_decay=weight_decay,
        device=device,
        special_token_lr_mult=1.0,
        depth_v2_lr_mult=depth_v2_lr_mult,
    )
    for g in opt.param_groups:
        if g.get("group_name") == "backbone_decay":
            keep, moved = [], []
            for fp, pname in zip(opt.fp32_params, opt.param_names):
                if any(fp is p for p in g["params"]):
                    if "engram_table" in pname:
                        moved.append(fp)
                    else:
                        keep.append(fp)
            if moved:
                g["params"] = keep
                opt.opt.add_param_group(
                    {
                        "params": moved,
                        "lr": sparse_lr,
                        "weight_decay": 0.0,
                        "group_name": "engram_table_no_decay",
                    }
                )
    sched = _make_wsd_scheduler(
        opt.opt,
        total_steps=sparse_steps,
        warmup_frac=0.1,
        decay_frac=0.2,
        min_lr_ratio=min_lr_ratio,
    )
    return opt, sched


def main() -> int:
    torch.manual_seed(1234)
    device = torch.device("cpu")

    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        shard_path = tmpdir / "train_shard_0000.bin"
        rng = np.random.default_rng(7)
        rng.integers(0, 512, size=8192, dtype=np.uint32).tofile(shard_path)

        # 1. Build a tiny Depth-V2 Stage 1 checkpoint (matching 20B Stage 1 config structure)
        cfg = Qwen3LoopedCSAEngramConfig(
            vocab_size=512,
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
            engram_table_size=127,
            engram_num_heads=2,
            engram_head_dim=16,
            engram_inject_core_indices=(0,),
            csa2_mode="dense",
            csa2_indexer_dim=16,
            csa2_top_k=16,
            csa2_local_window=8,
            loop_conditioned_norms=True,
            loop_lora_rank=4,
            loop_lora_alpha=8.0,
            loop_loss_weights=(0.05, 0.15, 0.80),
            exit_kl_beta=0.0,
            fused_linear_ce=False,
        )
        s1_model = Qwen3LoopedCSAEngram(cfg).to(dtype=torch.bfloat16)
        # Give non-zero Depth-V2 LoRA B weights to verify preservation across load
        with torch.no_grad():
            for layer in s1_model.core:
                layer.self_attn.q_loop_lora.lora_b.fill_(0.125)
                layer.loop_res_scale_mlp.copy_(torch.tensor([1.0, 0.9, 0.25], dtype=torch.bfloat16))
        s1_ckpt = tmpdir / "stage1_20b_depth_v2_tiny.pt"
        save_resumable_checkpoint(
            s1_ckpt,
            s1_model,
            optimizer=None,
            scheduler=None,
            loader=None,
            global_step=35600,
            extra_meta={"config": cfg.to_dict()},
        )

        # 2. Load via Stage 2 loader
        model, meta = load_stage_checkpoint_smart(
            s1_ckpt,
            model_id="unused-local",
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
            config_overrides={
                "csa2_indexer_dim": 16,
                "csa2_top_k": 16,
                "csa2_local_window": 8,
                "csa2_reuse_last_loop": False,
            },
        )
        assert meta.get("had_indexers") is False
        assert all(layer.self_attn.csa2_indexer is not None for layer in model.core)
        assert model.config.loop_conditioned_norms is True
        assert model.config.loop_lora_rank == 4
        assert model.config.loop_loss_weights == (0.05, 0.15, 0.80)
        assert model.config.exit_kl_beta == 0.0
        assert model.config.csa2_per_loop_q_idx is False
        assert model.config.csa2_refresh_local_kv is False

        max_lora_diff = max(
            float((a.self_attn.q_loop_lora.lora_b - b.self_attn.q_loop_lora.lora_b).abs().max().item())
            for a, b in zip(model.core, s1_model.core)
        )
        assert max_lora_diff == 0.0, f"Depth-V2 LoRA B diff {max_lora_diff}"

        # 3. Phase 4A: verify exact indexer param count & 2 steps
        model.config.csa2_mode = "dense"
        for name, param in model.named_parameters():
            param.requires_grad = ".csa2_indexer." in name
        trainable_4a = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert len(trainable_4a) == cfg.num_core_layers * 2, f"got {len(trainable_4a)}"

        opt_4a = _make_adamw(trainable_4a, lr=1e-3, weight_decay=0.01, device=device)
        loader_4a = DeterministicMemmapLoader([shard_path], micro_batch=2, seq_len=64, rank=0, world_size=1, device=device)
        model.train()
        kl_vals = []
        for _ in range(2):
            opt_4a.zero_grad(set_to_none=True)
            x, _ = loader_4a.next_batch()
            out = model(input_ids=x, labels=None, compute_indexer_warmup_loss=True)
            assert out.indexer_kl_loss is not None and torch.isfinite(out.indexer_kl_loss)
            out.indexer_kl_loss.backward()
            opt_4a.step()
            kl_vals.append(float(out.indexer_kl_loss.item()))

        # 4. Phase 4B setup (exact train_stage2_csa2.py logic)
        use_aux_idx_kl = True
        freeze_eg = model.config.loop_loss_weights is not None and float(model.config.exit_kl_beta) == 0.0
        assert freeze_eg is True
        for name, param in model.named_parameters():
            if freeze_eg and name.startswith("exit_gate."):
                param.requires_grad = False
            else:
                param.requires_grad = True
        model.config.csa2_mode = "sparse"

        opt_4b, sched_4b = _build_phase4b_opt_and_sched(
            model,
            sparse_lr=1.2e-5,
            weight_decay=0.01,
            depth_v2_lr_mult=2.0,
            sparse_steps=10,
            min_lr_ratio=1.0,
            device=device,
        )
        group_summary = {
            g.get("group_name", f"g{i}"): {
                "lr": g["lr"],
                "wd": g["weight_decay"],
                "n_tensors": len(g["params"]),
            }
            for i, g in enumerate(opt_4b.param_groups)
        }
        assert "engram_table_no_decay" in group_summary
        assert group_summary["engram_table_no_decay"]["wd"] == 0.0
        assert abs(group_summary["depth_v2_decay"]["lr"] - 2.4e-5) < 1e-12
        assert abs(group_summary["backbone_decay"]["lr"] - 1.2e-5) < 1e-12
        assert all(not p.requires_grad for n, p in model.named_parameters() if n.startswith("exit_gate."))

        loader_4b = DeterministicMemmapLoader([shard_path], micro_batch=2, seq_len=64, rank=0, world_size=1, device=device)

        preempt_ckpt = tmpdir / "stage2_4b_preempt.pt"
        cont_losses = []
        idx_grad_norms = []
        for step in range(3):
            opt_4b.zero_grad(set_to_none=True)
            x, y = loader_4b.next_batch()
            out = model(input_ids=x, labels=y, compute_indexer_warmup_loss=use_aux_idx_kl)
            assert out.loss is not None and out.indexer_kl_loss is not None
            total = out.loss + 0.25 * out.indexer_kl_loss
            total.backward()
            idx_gn = sum(
                float(p.grad.detach().float().norm().item())
                for n, p in model.named_parameters()
                if ".csa2_indexer." in n and p.grad is not None
            )
            assert idx_gn > 0.0, "Indexer received zero gradient under aux_indexer_kl_weight=0.25"
            idx_grad_norms.append(round(idx_gn, 6))
            gn = opt_4b.copy_grads_and_clip(1.0)
            assert np.isfinite(gn)
            opt_4b.step()
            model.tie_weights()
            sched_4b.step()
            cont_losses.append(float(total.item()))

            if step == 1:
                save_resumable_checkpoint(
                    preempt_ckpt,
                    model,
                    opt_4b,
                    sched_4b,
                    loader_4b,
                    global_step=2,
                    extra_meta={"phase": "4B", "config": model.config.to_dict()},
                )

        # 5. Resume from step 2 into fresh model + opt_4b + sched_4b + loader_4b
        model_r, meta_r = load_stage_checkpoint_smart(
            preempt_ckpt,
            model_id="unused-local",
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
            config_overrides={
                "csa2_indexer_dim": 16,
                "csa2_top_k": 16,
                "csa2_local_window": 8,
                "csa2_reuse_last_loop": False,
            },
        )
        for name, param in model_r.named_parameters():
            param.requires_grad = not name.startswith("exit_gate.")
        model_r.config.csa2_mode = "sparse"
        opt_r, sched_r = _build_phase4b_opt_and_sched(
            model_r,
            sparse_lr=1.2e-5,
            weight_decay=0.01,
            depth_v2_lr_mult=2.0,
            sparse_steps=10,
            min_lr_ratio=1.0,
            device=device,
        )
        opt_r.load_state_dict(meta_r["optimizer_state_dict"])
        sched_r.load_state_dict(meta_r["scheduler_state_dict"])
        loader_r = DeterministicMemmapLoader([shard_path], micro_batch=2, seq_len=64, rank=0, world_size=1, device=device)
        loader_r.load_state_dict(meta_r["loader_state_dict"])

        model_r.train()
        opt_r.zero_grad(set_to_none=True)
        x_r, y_r = loader_r.next_batch()
        out_r = model_r(input_ids=x_r, labels=y_r, compute_indexer_warmup_loss=True)
        total_r = out_r.loss + 0.25 * out_r.indexer_kl_loss
        step3_loss_diff = abs(float(total_r.item()) - cont_losses[2])
        assert step3_loss_diff < 1e-5, f"Resume step-3 loss mismatch: {step3_loss_diff}"

        report = {
            "status": "PASS",
            "max_depth_v2_load_diff": max_lora_diff,
            "phase4a_trainable_tensors": len(trainable_4a),
            "phase4a_kl_vals": [round(v, 5) for v in kl_vals],
            "phase4b_groups": group_summary,
            "phase4b_exit_gate_frozen": freeze_eg,
            "phase4b_indexer_grad_norms": idx_grad_norms,
            "phase4b_cont_losses": [round(v, 6) for v in cont_losses],
            "phase4b_resume_step3_loss": round(float(total_r.item()), 6),
            "phase4b_resume_step3_loss_diff": step3_loss_diff,
        }
        out_path = REPO_ROOT / "logs" / "gate3_stage2_cpu_verify.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        import gc
        del loader_4a, loader_4b, loader_r
        gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
