#!/usr/bin/env python3
"""1-min CPU verification for Gate-2 15.5B -> 20.0B LR step-down:
1. Inspects exact (layer_idx, loop_idx) of all loop_res_scale tensors at 15.0B (step22888.pt) — Guardrail #3.
2. Verifies --override-lr-on-resume + --decay-start-step 30518 on a synthetic FP32MasterAdamW + DeterministicMemmapLoader
   checkpoint save/reload:
   - Warm Adam moments (exp_avg, exp_avg_sq, step) are preserved bit-identically.
   - Exact DeterministicMemmapLoader (shard_id, token_offset, epoch) cursor is preserved bit-identically.
   - param_group LRs cleanly override [3e-5, 1.5e-4] -> [1.5e-5, 3.0e-5] (2x mult) at step 24060,
     stay flat at 30517, cosine-decay through 33059 -> 1.0e-5 / 2.0e-5 at 35599 (monotonic, no re-heat).
   - Verifies resuming a second time mid-decay (step 32000) reproduces the exact same LR seamlessly.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / ".pydeps", _REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from looped_qwen3.checkpoint import load_resumable_checkpoint, save_resumable_checkpoint  # noqa: E402
from looped_qwen3.config import Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.data import DeterministicMemmapLoader  # noqa: E402
from looped_qwen3.model import Qwen3LoopedCSAEngram  # noqa: E402
from train_stage1 import _build_optimizer, _build_wsd_lambda  # noqa: E402
from train_stage3_fp4_and_sft import FP32MasterAdamW  # noqa: E402


def inspect_15b_res_scales(ckpt_path: Path) -> dict:
    """Fast zero-RAM zipfile reader for all 40 core.*.loop_res_scale_* tensors (avoids loading 14GB AdamW state)."""
    import pickletools
    import struct
    import zipfile

    with zipfile.ZipFile(ckpt_path, "r") as zf:
        pkl = zf.read("archive/data.pkl")
        ops = list(pickletools.genops(pkl))
        # Find global_step
        gstep = -1
        for i, (op, arg, _) in enumerate(ops):
            if arg == "global_step" and i + 2 < len(ops) and isinstance(ops[i + 2][1], int):
                gstep = int(ops[i + 2][1])
                break
        # Find each loop_res_scale key and its following storage entry + offset + size
        rows = []
        for i, (op, arg, _) in enumerate(ops):
            if isinstance(arg, str) and "loop_res_scale" in arg and "core." in arg:
                nk = arg[len("module.") :] if arg.startswith("module.") else arg
                nk = nk.replace("._orig_mod.", ".")
                # Search next 40 ops for BINPERSID storage key string & dtype
                storage_key = None
                dtype_name = None
                for j in range(i + 1, min(i + 45, len(ops))):
                    op_j, oa, _ = ops[j]
                    on = op_j.name
                    if on == "GLOBAL" and isinstance(oa, str) and "Storage" in oa:
                        dtype_name = oa
                    elif on in ("BINUNICODE", "SHORT_BINUNICODE") and isinstance(oa, str) and oa.isdigit():
                        storage_key = oa
                        break
                if storage_key is None:
                    continue
                raw_bytes = zf.read(f"archive/data/{storage_key}")
                if len(raw_bytes) == 6 or (dtype_name and "BFloat16" in dtype_name):
                    u16 = struct.unpack(f"<{len(raw_bytes)//2}H", raw_bytes)
                    vals = [round(struct.unpack("<f", struct.pack("<I", h << 16))[0], 5) for h in u16]
                else:
                    vals = [round(v, 5) for v in struct.unpack(f"<{len(raw_bytes)//4}f", raw_bytes)]
                parts = nk.split(".")
                layer_idx = int(parts[1]) if len(parts) > 2 and parts[0] == "core" and parts[1].isdigit() else -1
                rows.append({"key": nk, "layer_idx": layer_idx, "kind": parts[-1], "per_loop_values": vals})

    flat = []
    for r in rows:
        for loop_idx, val in enumerate(r["per_loop_values"]):
            flat.append((val, r["layer_idx"], loop_idx, r["kind"], r["key"]))
    flat.sort(key=lambda x: x[0])
    loop0_vals = [x for x in flat if x[2] == 0]
    loop12_vals = [x for x in flat if x[2] in (1, 2)]
    out = {
        "ckpt": str(ckpt_path),
        "global_step": gstep,
        "num_tensors": len(rows),
        "smallest_10": [
            {"value": v, "core_layer_idx": li, "loop_idx": lo, "kind": kd} for v, li, lo, kd, _ in flat[:10]
        ],
        "largest_5": [
            {"value": v, "core_layer_idx": li, "loop_idx": lo, "kind": kd} for v, li, lo, kd, _ in flat[-5:]
        ],
        "loop0_min_max": [loop0_vals[0][0], loop0_vals[-1][0]] if loop0_vals else [],
        "loop0_smallest_3": [
            {"value": v, "core_layer_idx": li, "loop_idx": lo, "kind": kd} for v, li, lo, kd, _ in loop0_vals[:3]
        ],
        "loop12_min_max": [loop12_vals[0][0], loop12_vals[-1][0]] if loop12_vals else [],
    }
    print("=== Guardrail #3: 15.0B loop_res_scale Inspection ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


def verify_override_lr_resume() -> dict:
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
        num_loops=3,
        engram_enabled=True,
        engram_table_size=101,
        loop_conditioned_norms=True,
        loop_lora_rank=4,
        loop_lora_alpha=8.0,
        loop_loss_weights=(0.05, 0.15, 0.80),
        exit_kl_beta=0.0,
        csa2_mode="dense",
    )
    torch.manual_seed(123)
    dev = torch.device("cpu")
    model = Qwen3LoopedCSAEngram(cfg).to(dtype=torch.bfloat16)
    for p in model.exit_gate.parameters():
        p.requires_grad_(False)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        shards = []
        for si in range(3):
            sp = tdir / f"train_shard_{si:04d}.bin"
            np.arange(si * 1000, (si + 1) * 1000, dtype=np.uint32) % 256
            arr = (np.arange(si * 4096, (si + 1) * 4096, dtype=np.uint32) % 250) + 1
            arr.tofile(sp)
            shards.append(sp)

        # Phase A: train 5 steps at old hot LR (3e-5 / 1.5e-4, 5x mult)
        opt_old, _ = _build_optimizer(
            model,
            is_looped_run=True,
            lr_backbone=3e-5,
            lr_new=1.5e-4,
            lr_engram_table=None,
            weight_decay_backbone=0.01,
            weight_decay_new=0.0,
            use_fp32_master=True,
            depth_v2_lr_mult=5.0,
            device=dev,
        )
        lam_old, _ = _build_wsd_lambda(35600, 0.01, 0.99, 0.0, 0.1, warmup_steps_override=200)
        sched_old = torch.optim.lr_scheduler.LambdaLR(opt_old.opt, lr_lambda=lam_old)
        loader_old = DeterministicMemmapLoader(shards, micro_batch=2, seq_len=32, rank=0, world_size=1, device=dev)

        for _ in range(5):
            x, y = loader_old.next_batch()
            opt_old.zero_grad(set_to_none=True)
            out = model(input_ids=x, labels=y, num_loops=3)
            out.loss.backward()
            opt_old.copy_grads_and_clip(1.0)
            opt_old.step()
            sched_old.step()

        saved_cursor = loader_old.state_dict()
        # Capture warm Adam moment tensors before saving
        orig_moments = {}
        for idx, p in enumerate(opt_old.fp32_params):
            st = opt_old.opt.state.get(p, {})
            if "exp_avg" in st:
                orig_moments[idx] = (
                    st["exp_avg"].detach().clone(),
                    st["exp_avg_sq"].detach().clone(),
                    float(st["step"].item()),
                )
        assert len(orig_moments) > 0, "Expected non-empty warm Adam moments"

        ckpt_file = tdir / "fake_step24060.pt"
        save_resumable_checkpoint(
            ckpt_file,
            model,
            optimizer=opt_old,
            scheduler=sched_old,
            loader=loader_old,
            global_step=24060,
            extra_meta={"note": "synthetic_15.5b"},
        )

        # Phase B: resume with NEW stepped-down LRs (1.5e-5 / 3.0e-5, 2x mult) + decay_start_step=30518 + min_lr_ratio=2/3
        model_new = Qwen3LoopedCSAEngram(cfg).to(dtype=torch.bfloat16)
        for p in model_new.exit_gate.parameters():
            p.requires_grad_(False)
        opt_new, _ = _build_optimizer(
            model_new,
            is_looped_run=True,
            lr_backbone=1.5e-5,
            lr_new=3.0e-5,
            lr_engram_table=None,
            weight_decay_backbone=0.01,
            weight_decay_new=0.0,
            use_fp32_master=True,
            depth_v2_lr_mult=2.0,
            device=dev,
        )
        lam_new, wsd_info = _build_wsd_lambda(
            max_steps=35600,
            warmup_frac=0.01,
            stable_frac=0.99,
            decay_frac=0.0,
            min_lr_ratio=(1.0e-5 / 1.5e-5),
            warmup_steps_override=200,
            decay_start_step_override=30518,
        )
        sched_opt = opt_new.opt
        cli_base_lrs = [float(g["lr"]) for g in sched_opt.param_groups]
        sched_new = torch.optim.lr_scheduler.LambdaLR(sched_opt, lr_lambda=lam_new)
        loader_new = DeterministicMemmapLoader(shards, micro_batch=2, seq_len=32, rank=0, world_size=1, device=dev)

        meta = load_resumable_checkpoint(
            ckpt_file, model_new, optimizer=opt_new, scheduler=sched_new, loader=loader_new, restore_rng=True, map_location="cpu"
        )
        start_step = int(meta["global_step"])
        assert start_step == 24060

        # Apply exact --override-lr-on-resume logic from train_stage1.py
        mult = float(lam_new(start_step))
        for g, base_lr in zip(sched_opt.param_groups, cli_base_lrs):
            g["initial_lr"] = float(base_lr)
            g["lr"] = float(base_lr) * mult
        sched_new = torch.optim.lr_scheduler.LambdaLR(sched_opt, lr_lambda=lam_new, last_epoch=start_step)

        # Verify 1: shard cursor preserved exactly
        assert loader_new.state_dict() == saved_cursor, f"Cursor mismatch: {loader_new.state_dict()} != {saved_cursor}"

        # Verify 2: warm Adam moments preserved bit-identically
        max_m_diff = 0.0
        max_v_diff = 0.0
        for idx, (m0, v0, s0) in orig_moments.items():
            st = opt_new.opt.state[opt_new.fp32_params[idx]]
            max_m_diff = max(max_m_diff, float((st["exp_avg"] - m0).abs().max().item()))
            max_v_diff = max(max_v_diff, float((st["exp_avg_sq"] - v0).abs().max().item()))
            assert float(st["step"].item()) == s0
        assert max_m_diff == 0.0 and max_v_diff == 0.0

        # Verify 3: LR values at key landmarks
        lrs_by_group = {g["group_name"]: g["lr"] for g in sched_opt.param_groups}
        assert abs(lrs_by_group["backbone_decay"] - 1.5e-5) < 1e-12, lrs_by_group
        assert abs(lrs_by_group["depth_v2_decay"] - 3.0e-5) < 1e-12, lrs_by_group
        assert abs(lrs_by_group["engram_table_no_decay"] - 1.5e-5) < 1e-12, lrs_by_group

        # Verify 4: monotonic schedule across 24060 -> 30517 -> 30518 -> 33059 -> 35599
        probe_steps = [24060, 29246, 30517, 30518, 33059, 35599]
        schedule_table = {}
        prev_bb = 1.0
        for stp in probe_steps:
            bb = 1.5e-5 * lam_new(stp)
            dv2 = 3.0e-5 * lam_new(stp)
            assert bb <= prev_bb + 1e-15, f"Non-monotonic LR at step {stp}: {bb} > {prev_bb}"
            prev_bb = bb
            schedule_table[stp] = {"lr_backbone": round(bb, 9), "lr_depth_v2": round(dv2, 9)}
        assert abs(schedule_table[30517]["lr_backbone"] - 1.5e-5) < 1e-10
        assert abs(schedule_table[35599]["lr_backbone"] - 1.0e-5) < 1e-9
        assert abs(schedule_table[35599]["lr_depth_v2"] - 2.0e-5) < 1e-9

        # Verify 5: taking 1 optimizer + scheduler step works cleanly and moves LR monotonically
        x, y = loader_new.next_batch()
        opt_new.zero_grad(set_to_none=True)
        out = model_new(input_ids=x, labels=y, num_loops=3)
        out.loss.backward()
        opt_new.copy_grads_and_clip(1.0)
        opt_new.step()
        sched_new.step()
        post_step_lrs = {g["group_name"]: g["lr"] for g in sched_opt.param_groups}
        assert abs(post_step_lrs["backbone_decay"] - 1.5e-5) < 1e-12

        # Verify 6: mid-decay resume at step 33059 reproduces exact midpoint LR (1.25e-5 / 2.50e-5)
        for g, base_lr in zip(sched_opt.param_groups, cli_base_lrs):
            g["initial_lr"] = float(base_lr)
            g["lr"] = float(base_lr) * float(lam_new(33059))
        sched_mid = torch.optim.lr_scheduler.LambdaLR(sched_opt, lr_lambda=lam_new, last_epoch=33059)
        mid_bb = sched_mid.get_last_lr()[0]
        assert abs(mid_bb - 1.25e-5) < 1e-8, f"Mid-decay LR mismatch: {mid_bb}"

        for ld in (loader_old, loader_new):
            for mm in ld._memmaps:
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()
            ld._memmaps.clear()

        res = {
            "PASS": True,
            "wsd_info": wsd_info,
            "saved_cursor": saved_cursor,
            "warm_moment_tensors_verified": len(orig_moments),
            "max_exp_avg_diff": max_m_diff,
            "max_exp_avg_sq_diff": max_v_diff,
            "resumed_lrs_at_24060": lrs_by_group,
            "mid_decay_resume_lr_at_33059": round(mid_bb, 9),
            "schedule_landmarks": schedule_table,
        }
        print("=== Guardrail #2: --override-lr-on-resume CPU Verification PASS ===", flush=True)
        print(json.dumps(res, indent=2), flush=True)
        return res


def main() -> int:
    out = {}
    ckpt_15b = Path("checkpoints_scale_stage1_20b/stage1_20b_depth_v2_step22888.pt")
    if ckpt_15b.exists():
        out["guardrail3_15b_res_scales"] = inspect_15b_res_scales(ckpt_15b)
    out["guardrail2_override_lr_resume"] = verify_override_lr_resume()
    Path("logs/gate2_stepdown_cpu_verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved logs/gate2_stepdown_cpu_verify.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
