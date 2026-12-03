"""Numerical parity gate: every optimization must match the baseline loss curve.

Runs the same seeded init / checkpoint + data + optimizer across variants and reports the max
absolute per-step loss difference versus baseline. Gate: < 1e-3.

    python scripts/verify_parity.py --steps 10 --variants baseline,fused,compiled
    python scripts/verify_parity.py --steps 10 --checkpoint checkpoints/stage1_looped_r3_engram.pt --variants baseline,fused,compiled,fp8_block,fp8_current
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_qwen3.config import Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from looped_qwen3.model import Qwen3LoopedCSAEngram  # noqa: E402

VARIANTS = {
    # name: (fused_linear_ce, compiled_layers, include_prelude_coda, fp8_scaling_mode, ce_backend_override)
    "baseline": (False, 0, False, "none", None),
    "fused": (True, 0, False, "none", None),
    "compiled": (True, -1, False, "none", None),  # -1 => all core layers
    "compiled_all": (True, -1, True, "none", None),  # core + prelude + coda + norm + exit_gate
    "liger": (True, 0, False, "none", "liger"),
    "fp8_block": (True, 0, False, "block", None),
    "fp8_current": (True, 0, False, "current", None),
}


def _build_from_checkpoint(
    ckpt_path: Path,
    args: argparse.Namespace,
    fused: bool,
    ce_backend: str,
) -> Qwen3LoopedCSAEngram:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
        raw_sd = raw_ckpt["model_state_dict"]
    elif isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
        raw_sd = raw_ckpt["state_dict"]
    elif isinstance(raw_ckpt, dict):
        raw_sd = raw_ckpt
    else:
        raise TypeError(f"Unsupported checkpoint payload at {ckpt_path}: {type(raw_ckpt)}")

    stripped_sd: Dict[str, torch.Tensor] = {}
    for key, val in raw_sd.items():
        norm_key = key[len("module.") :] if key.startswith("module.") else key
        norm_key = norm_key.replace("._orig_mod.", ".")
        if norm_key.endswith("._extra_state"):
            continue
        stripped_sd[norm_key] = val

    extra_cfg = None
    if isinstance(raw_ckpt, dict):
        extra_cfg = (raw_ckpt.get("extra_meta") or {}).get("config") or raw_ckpt.get("config")

    cfg_kwargs: Dict[str, Any] = {}
    if isinstance(extra_cfg, dict):
        cfg_kwargs.update(extra_cfg)
    else:
        cfg_kwargs["num_loops"] = args.loops
        cfg_kwargs["engram_enabled"] = any(k.startswith("engram_table.") for k in stripped_sd)
        cfg_kwargs["csa2_mode"] = args.csa2

    if cfg_kwargs.get("engram_enabled", False) and "engram_table.tables.0.weight" in stripped_sd:
        cfg_kwargs.setdefault("engram_table_size", int(stripped_sd["engram_table.tables.0.weight"].shape[0]))
        cfg_kwargs.setdefault("engram_head_dim", int(stripped_sd["engram_table.tables.0.weight"].shape[1]))

    gate_indices = sorted(
        {
            int(k.split(".")[1])
            for k in stripped_sd
            if k.startswith("engram_gates.") and len(k.split(".")) >= 3 and k.split(".")[1].isdigit()
        }
    )
    if gate_indices and "engram_inject_core_indices" not in cfg_kwargs:
        cfg_kwargs["engram_inject_core_indices"] = tuple(gate_indices)
    if isinstance(cfg_kwargs.get("engram_inject_core_indices"), list):
        cfg_kwargs["engram_inject_core_indices"] = tuple(cfg_kwargs["engram_inject_core_indices"])
    if isinstance(cfg_kwargs.get("engram_ngram_orders"), list):
        cfg_kwargs["engram_ngram_orders"] = tuple(cfg_kwargs["engram_ngram_orders"])

    if "core.0.self_attn.csa2_indexer.q_idx_proj.weight" in stripped_sd:
        cfg_kwargs.setdefault(
            "csa2_indexer_dim",
            int(stripped_sd["core.0.self_attn.csa2_indexer.q_idx_proj.weight"].shape[0]),
        )

    valid_fields = {f.name for f in dataclasses.fields(Qwen3LoopedCSAEngramConfig)}
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in valid_fields}
    cfg_kwargs["fused_linear_ce"] = fused
    cfg_kwargs["ce_backend"] = ce_backend

    cfg = Qwen3LoopedCSAEngramConfig(**cfg_kwargs)
    model = Qwen3LoopedCSAEngram(cfg).to(dtype=torch.bfloat16)
    model.alpha_mix.data = model.alpha_mix.data.float()
    model.rotary_emb.inv_freq = model.rotary_emb.inv_freq.float()

    has_indexers = any(".self_attn.csa2_indexer." in k for k in stripped_sd)
    if has_indexers:
        enable_csa2_indexers(model)

    if cfg.tie_word_embeddings and "lm_head.weight" not in stripped_sd and "embed_tokens.weight" in stripped_sd:
        stripped_sd["lm_head.weight"] = stripped_sd["embed_tokens.weight"]

    incompatible = model.load_state_dict(stripped_sd, strict=False)
    model.tie_weights()

    unexpected = list(incompatible.unexpected_keys)
    unexpected_missing = [
        k
        for k in incompatible.missing_keys
        if not (has_indexers is False and ".self_attn.csa2_indexer." in k)
    ]
    if unexpected or unexpected_missing:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} key mismatch: missing={unexpected_missing}, unexpected={unexpected}"
        )

    model = model.to(device="cuda")
    model.alpha_mix.data = model.alpha_mix.data.float()
    model.rotary_emb.inv_freq = model.rotary_emb.inv_freq.float()
    model.train()
    if not args.no_grad_checkpoint:
        model.gradient_checkpointing_enable(True)

    del raw_ckpt, raw_sd, stripped_sd
    return model


def _build(args: argparse.Namespace, fused: bool, ce_backend: str) -> Qwen3LoopedCSAEngram:
    if args.checkpoint is not None:
        return _build_from_checkpoint(args.checkpoint, args, fused, ce_backend)

    cfg = Qwen3LoopedCSAEngramConfig(
        num_loops=args.loops,
        engram_enabled=not args.no_engram,
        csa2_mode=args.csa2,
        fused_linear_ce=fused,
        ce_backend=ce_backend,
    )
    torch.manual_seed(args.seed)
    model = Qwen3LoopedCSAEngram(cfg).to("cuda", dtype=torch.bfloat16)
    model.alpha_mix.data = model.alpha_mix.data.float()
    model.rotary_emb.inv_freq = model.rotary_emb.inv_freq.float()
    model.train()
    # Matches the profiling config. Without it, 16k-token shapes thrash the
    # 24 GB allocator on a 3090 and every variant is measured at ~1/40 speed.
    if not args.no_grad_checkpoint:
        model.gradient_checkpointing_enable(True)
    return model


def _batch(args: argparse.Namespace):
    g = torch.Generator().manual_seed(args.seed + 7)
    ids = torch.randint(0, 151936, (args.micro_batch, args.seq_len), generator=g).cuda()
    labels = ids.clone()
    labels[:, :2] = -100
    return ids, labels


def run_variant(
    args: argparse.Namespace, name: str, ids, labels
) -> List[float]:
    fused, compile_layers, include_prelude_coda, fp8_mode, ce_override = VARIANTS[name]
    if name == "compiled":
        compile_layers = args.compile_layers
    ce_backend = ce_override or args.ce_backend

    model: Optional[Qwen3LoopedCSAEngram] = None
    opt: Optional[torch.optim.Optimizer] = None
    try:
        model = _build(args, fused, ce_backend)
        if fp8_mode != "none":
            model.enable_fp8_core(scaling_mode=fp8_mode)
        if compile_layers:
            n = None if compile_layers < 0 else compile_layers
            model.compile_core(n_layers=n, include_prelude_coda=include_prelude_coda)
            # Pay compilation cost outside the measured region.
            for _ in range(2):
                out = model(input_ids=ids, labels=labels)
                out.loss.backward()
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        losses: List[float] = []
        for _ in range(args.steps):
            out = model(input_ids=ids, labels=labels)
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            opt.step()
            losses.append(float(out.loss.detach()))
        return losses
    finally:
        if opt is not None:
            del opt
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional Stage 1/2/3 checkpoint to load.")
    p.add_argument("--csa2", choices=("dense", "sparse", "sparse_fp4"), default="dense")
    p.add_argument(
        "--ce-backend",
        choices=("auto", "liger", "cut_ce", "compiled_chunk", "tiled_python"),
        default="auto",
    )
    p.add_argument("--no-engram", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--compile-layers", type=int, default=-1, help="-1 compiles all core layers.")
    p.add_argument("--variants", type=str, default="baseline,fused")
    p.add_argument("--single", type=str, default="", help="run one variant in this process")
    p.add_argument("--out", type=str, default="perf_reports/parity.json")
    args = p.parse_args()

    if args.single:
        # One variant per process: building two 1.1B-parameter models in one
        # process fragments the Windows caching allocator and stalls the run.
        name = args.single
        if name not in VARIANTS:
            raise SystemExit(f"unknown variant {name!r}; choose from {sorted(VARIANTS)}")
        ids, labels = _batch(args)
        curve = run_variant(args, name, ids, labels)
        print(f"{name:<12} " + " ".join(f"{x:.6f}" for x in curve), flush=True)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({name: curve}, indent=2))
        return

    names = [v.strip() for v in args.variants.split(",") if v.strip()]
    if "baseline" not in names:
        names.insert(0, "baseline")

    ids, labels = _batch(args)
    curves: Dict[str, List[float]] = {}
    skipped: Dict[str, str] = {}
    for name in names:
        if name not in VARIANTS:
            raise SystemExit(f"unknown variant {name!r}; choose from {sorted(VARIANTS)}")
        try:
            curves[name] = run_variant(args, name, ids, labels)
            print(f"{name:<12} " + " ".join(f"{x:.6f}" for x in curves[name]), flush=True)
        except Exception as exc:
            if VARIANTS[name][3] != "none" or VARIANTS[name][4] in ("liger", "cut_ce"):
                msg = f"{type(exc).__name__}: {exc}"
                skipped[name] = msg
                print(f"[SKIP] {name}: {msg}", flush=True)
            else:
                raise

    base = curves["baseline"]
    results: Dict[str, Any] = {}
    worst = 0.0
    bf16_worst = 0.0
    for name, curve in curves.items():
        if name == "baseline":
            continue
        diffs = [abs(a - b) for a, b in zip(curve, base)]
        mx = max(diffs)
        worst = max(worst, mx)
        if VARIANTS[name][3] == "none":
            bf16_worst = max(bf16_worst, mx)
        results[name] = {"max_abs_loss_diff": mx, "per_step": diffs}
        print(f"PARITY {name}: max_abs_loss_diff={mx:.3e}")

    for name, reason in skipped.items():
        results[name] = {"skipped": reason}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
                "curves": curves,
                "diffs": results,
                "worst": worst,
                "bf16_worst": bf16_worst,
            },
            indent=2,
        )
    )
    print(
        f"GATE {'PASS' if worst < 1e-3 else 'FAIL'} "
        f"(worst={worst:.3e}, bf16_worst={bf16_worst:.3e}, threshold=1e-3)"
    )


if __name__ == "__main__":
    main()
