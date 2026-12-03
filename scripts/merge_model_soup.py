#!/usr/bin/env python3
"""Linear / SLERP Model Soup Merger for Upcycled Looped-CSA2-Engram Checkpoints.

Merges Branch A v2 (`stage3b_chat_reasoning.pt`) and Branch B v2 (`stage3b_agentic_code.pt`),
both forked from the exact same `stage3a_post_cooldown.pt` ancestor with identical QR
special-token initialization (`seed=2026`) and identical frozen `CSA2Indexer` weights.

Features:
  - Row-wise SLERP on `embed_tokens.weight` (preserving exact norms of special tokens
    `151643..151668` and all vocab rows) + tensor-wise SLERP (or linear) on backbone/Engram/gates.
  - Verifies exact equality of non-float buffers and frozen `.csa2_indexer.` tensors.
  - Computes basin / task-vector alignment (`||Delta_A||`, `||Delta_B||`, `cos(Delta_A, Delta_B)`)
    against `stage3a_post_cooldown.pt` if provided.
  - Audits all pairwise Qwen3 special-token cosines (`<|im_start|>`, `<|im_end|>`, `<think>`,
    `</think>`, `<tool_call>`, `</tool_call>`) on Base, Branch A, Branch B, and Merged Soup.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


NAMED_SPECIAL_IDS: List[Tuple[str, int]] = [
    ("eot", 151643),
    ("im_start", 151644),
    ("im_end", 151645),
    ("tool_call", 151657),
    ("end_tool_call", 151658),
    ("think", 151667),
    ("end_think", 151668),
]


def _normalize_sd(raw_ckpt: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    if "model_state_dict" in raw_ckpt:
        raw_sd = raw_ckpt["model_state_dict"]
        meta = {
            "global_step": int(raw_ckpt.get("global_step", 0)),
            "extra_meta": raw_ckpt.get("extra_meta") or {},
            "config": (raw_ckpt.get("extra_meta") or {}).get("config") or raw_ckpt.get("config"),
        }
    elif "state_dict" in raw_ckpt:
        raw_sd = raw_ckpt["state_dict"]
        meta = {"global_step": int(raw_ckpt.get("global_step", 0)), "extra_meta": {}, "config": raw_ckpt.get("config")}
    else:
        raw_sd = raw_ckpt
        meta = {"global_step": 0, "extra_meta": {}, "config": None}

    clean_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        nk = nk.replace("._orig_mod.", ".")
        if nk.endswith("._extra_state"):
            continue
        clean_sd[nk] = v
    return clean_sd, meta


def _slerp_vectors(va: torch.Tensor, vb: torch.Tensor, alpha_a: float, dot_thresh: float = 0.9995) -> torch.Tensor:
    """Spherical linear interpolation along last dim with exact norm interpolation.

    Returns interpolated tensor at weight `alpha_a` on `va` and `(1 - alpha_a)` on `vb`.
    Falls back smoothly to linear interpolation where vectors are nearly collinear or near-zero.
    """
    t = 1.0 - float(alpha_a)
    a = va.float()
    b = vb.float()

    na = torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    nb = torch.linalg.vector_norm(b, dim=-1, keepdim=True)
    safe_a = a / na.clamp_min(1e-12)
    safe_b = b / nb.clamp_min(1e-12)

    dot = (safe_a * safe_b).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    use_linear = (dot.abs() > dot_thresh) | (sin_omega.abs() < 1e-6) | (na < 1e-10) | (nb < 1e-10)

    w0 = torch.sin((1.0 - t) * omega) / sin_omega.clamp_min(1e-8)
    w1 = torch.sin(t * omega) / sin_omega.clamp_min(1e-8)
    slerp_dir = w0 * safe_a + w1 * safe_b
    target_norm = (1.0 - t) * na + t * nb
    slerp_out = slerp_dir * target_norm

    lin_out = (1.0 - t) * a + t * b
    return torch.where(use_linear, lin_out, slerp_out)


def _merge_tensor(
    ta: torch.Tensor,
    tb: torch.Tensor,
    *,
    key: str,
    method: str,
    alpha_a: float,
    tbase: Optional[torch.Tensor] = None,
    task_arith_lambda: float = 0.70,
    disjoint_engram_ratio: float = 3.0,
) -> torch.Tensor:
    if not ta.is_floating_point():
        if not torch.equal(ta, tb):
            raise ValueError(f"Non-floating buffer mismatch on key={key}!")
        return ta.clone()

    if torch.equal(ta, tb):
        return ta.clone()

    if method == "task_arithmetic" and tbase is not None:
        base_f = tbase.float()
        da = ta.float() - base_f
        db = tb.float() - base_f
        # Aligned components (exit_gate / alpha_mix / embed_tokens) -> weighted average
        if key.startswith("exit_gate.") or key == "alpha_mix" or key in ("embed_tokens.weight", "lm_head.weight"):
            out = float(alpha_a) * ta.float() + (1.0 - float(alpha_a)) * tb.float()
            return out.to(dtype=ta.dtype)
        # Disjoint n-gram Engram rows -> full-strength merge for rows trained primarily by one branch!
        if key.startswith("engram_table.") and ta.ndim == 2:
            na = torch.linalg.vector_norm(da, dim=-1, keepdim=True)
            nb = torch.linalg.vector_norm(db, dim=-1, keepdim=True)
            a_dom = na > (float(disjoint_engram_ratio) * nb.clamp_min(1e-12))
            b_dom = nb > (float(disjoint_engram_ratio) * na.clamp_min(1e-12))
            avg_delta = float(alpha_a) * da + (1.0 - float(alpha_a)) * db
            merged_delta = torch.where(a_dom, da, torch.where(b_dom, db, avg_delta))
            return (base_f + merged_delta).to(dtype=ta.dtype)
        # Complementary backbone blocks (prelude, core, coda, engram_gates) -> scaled task arithmetic
        out = base_f + float(task_arith_lambda) * (da + db)
        return out.to(dtype=ta.dtype)

    if method == "linear" or ta.numel() <= 4:
        out = float(alpha_a) * ta.float() + (1.0 - float(alpha_a)) * tb.float()
        return out.to(dtype=ta.dtype)

    if method == "slerp":
        if key in ("embed_tokens.weight", "lm_head.weight") and ta.ndim == 2:
            # Row-wise SLERP preserves exact per-token embedding norms (critical for special tokens)
            out = _slerp_vectors(ta, tb, alpha_a=alpha_a)
            return out.to(dtype=ta.dtype)
        # Tensor-wise SLERP
        out_flat = _slerp_vectors(ta.reshape(1, -1), tb.reshape(1, -1), alpha_a=alpha_a)
        return out_flat.reshape_as(ta).to(dtype=ta.dtype)

    raise ValueError(f"Unsupported merge method: {method}")


def _inspect_special_tokens_sd(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    emb = sd["embed_tokens.weight"].float()
    if emb.shape[0] <= 151668:
        return {"skipped": f"vocab_size={emb.shape[0]}"}
    vecs = {nm: emb[tid] for nm, tid in NAMED_SPECIAL_IDS}
    norms = {nm: round(float(v.norm().item()), 5) for nm, v in vecs.items()}

    def _cos(a: str, b: str) -> float:
        return round(float(F.cosine_similarity(vecs[a].unsqueeze(0), vecs[b].unsqueeze(0), dim=-1).item()), 4)

    return {
        "norms": norms,
        "cos_im_start_vs_im_end": _cos("im_start", "im_end"),
        "cos_im_end_vs_end_think": _cos("im_end", "end_think"),
        "cos_think_vs_end_think": _cos("think", "end_think"),
        "cos_tool_call_vs_end_tool_call": _cos("tool_call", "end_tool_call"),
        "cos_eot_vs_im_end": _cos("eot", "im_end"),
    }


def _bucket_name(key: str) -> str:
    if key.startswith("prelude."):
        return "prelude"
    if ".csa2_indexer." in key:
        return "csa2_indexer"
    if key.startswith("core."):
        return "core"
    if key.startswith("coda.") or key == "norm.weight":
        return "coda"
    if key.startswith("engram_table."):
        return "engram_table"
    if key.startswith("engram_gates."):
        return "engram_gates"
    if key.startswith("exit_gate.") or key == "alpha_mix":
        return "loop_control"
    if key in ("embed_tokens.weight", "lm_head.weight"):
        return "embed_tokens"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Branch A v2 + Branch B v2 into a unified Model Soup.")
    parser.add_argument("--ckpt-a", type=Path, default=Path("checkpoints_scale_stage3/stage3b_chat_reasoning.pt"))
    parser.add_argument("--ckpt-b", type=Path, default=Path("checkpoints_scale_stage3/stage3b_agentic_code.pt"))
    parser.add_argument(
        "--base-ckpt",
        type=Path,
        default=Path("checkpoints_scale_stage3/stage3a_post_cooldown.pt"),
        help="Optional ancestor checkpoint for task-vector alignment diagnostics.",
    )
    parser.add_argument("--output", type=Path, default=Path("checkpoints_scale_stage3/stage3b_soup_ab.pt"))
    parser.add_argument("--method", choices=["slerp", "linear", "task_arithmetic"], default="slerp")
    parser.add_argument("--alpha-a", type=float, default=0.55, help="Weight on Branch A (Branch B gets 1 - alpha_a).")
    parser.add_argument(
        "--task-arith-lambda",
        type=float,
        default=0.70,
        help="Task-arithmetic scale `base + lam*(dA + dB)` for complementary backbone blocks (used when method=task_arithmetic).",
    )
    parser.add_argument(
        "--disjoint-engram-ratio",
        type=float,
        default=3.0,
        help="Row-norm ratio threshold for full-strength disjoint Engram bucket merging (used when method=task_arithmetic).",
    )
    parser.add_argument(
        "--graft-b-token-ids",
        nargs="*",
        type=int,
        default=[151657, 151658, 151665, 151666],
        help="Embedding row IDs to graft from Branch B (default: <tool_call>, </tool_call>, <tool_response>, </tool_response>).",
    )
    parser.add_argument(
        "--graft-b-weight",
        type=float,
        default=1.0,
        help="Branch B weight for grafted token rows (1.0 = 100%% Branch B graft).",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=Path("logs/stage3b_soup_ab_merge_report.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading Branch A: {args.ckpt_a}", flush=True)
    raw_a = torch.load(args.ckpt_a, map_location="cpu", weights_only=False)
    sd_a, meta_a = _normalize_sd(raw_a)
    del raw_a

    print(f"Loading Branch B: {args.ckpt_b}", flush=True)
    raw_b = torch.load(args.ckpt_b, map_location="cpu", weights_only=False)
    sd_b, meta_b = _normalize_sd(raw_b)
    del raw_b

    sd_base: Optional[Dict[str, torch.Tensor]] = None
    if args.base_ckpt is not None and args.base_ckpt.exists():
        print(f"Loading Base ancestor for diagnostics: {args.base_ckpt}", flush=True)
        raw_base = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
        sd_base, _ = _normalize_sd(raw_base)
        del raw_base

    keys_a = set(sd_a.keys())
    keys_b = set(sd_b.keys())
    if keys_a != keys_b:
        raise RuntimeError(
            f"State dict key mismatch! only_in_a={sorted(keys_a - keys_b)}, only_in_b={sorted(keys_b - keys_a)}"
        )

    merged_sd: Dict[str, torch.Tensor] = {}
    csa2_max_diff = 0.0
    bucket_stats: Dict[str, Dict[str, float]] = {}

    for k in sorted(sd_a.keys()):
        ta = sd_a[k]
        tb = sd_b[k]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            raise RuntimeError(f"Tensor shape/dtype mismatch on {k}: {ta.shape}/{ta.dtype} vs {tb.shape}/{tb.dtype}")

        if ".csa2_indexer." in k:
            diff = float((ta.float() - tb.float()).abs().max().item())
            csa2_max_diff = max(csa2_max_diff, diff)

        if k == "lm_head.weight" and "embed_tokens.weight" in merged_sd:
            # Keep exact weight tying
            merged_sd[k] = merged_sd["embed_tokens.weight"]
            continue

        tbase = sd_base.get(k) if sd_base is not None else None
        merged_sd[k] = _merge_tensor(
            ta,
            tb,
            key=k,
            method=args.method,
            alpha_a=args.alpha_a,
            tbase=tbase,
            task_arith_lambda=args.task_arith_lambda,
            disjoint_engram_ratio=args.disjoint_engram_ratio,
        )

        # Task-vector alignment diagnostics vs Stage 3A ancestor
        if sd_base is not None and k in sd_base and ta.is_floating_point() and k != "lm_head.weight":
            t0_base = sd_base[k].float()
            da = ta.float() - t0_base
            db = tb.float() - t0_base
            bname = _bucket_name(k)
            rec = bucket_stats.setdefault(bname, {"na2": 0.0, "nb2": 0.0, "dot": 0.0, "ab_diff2": 0.0})
            rec["na2"] += float((da * da).sum().item())
            rec["nb2"] += float((db * db).sum().item())
            rec["dot"] += float((da * db).sum().item())
            diff_ab = ta.float() - tb.float()
            rec["ab_diff2"] += float((diff_ab * diff_ab).sum().item())

            if k == "embed_tokens.weight" and ta.shape[0] > 151668:
                # Track special-token rows 151643..151668 separately
                da_s = da[151643:151669]
                db_s = db[151643:151669]
                dab_s = diff_ab[151643:151669]
                bucket_stats["embed_special_151643_151668"] = {
                    "na2": float((da_s * da_s).sum().item()),
                    "nb2": float((db_s * db_s).sum().item()),
                    "dot": float((da_s * db_s).sum().item()),
                    "ab_diff2": float((dab_s * dab_s).sum().item()),
                }

    # Apply surgical Branch-B special-token row grafting (e.g., <tool_call>, </tool_call>, <tool_response>, </tool_response>)
    grafted_ids = [int(tid) for tid in (args.graft_b_token_ids or [])]
    graft_b_w = float(args.graft_b_weight)
    if grafted_ids and "embed_tokens.weight" in merged_sd:
        emb_m = merged_sd["embed_tokens.weight"]
        emb_a = sd_a["embed_tokens.weight"]
        emb_b = sd_b["embed_tokens.weight"]
        for tid in grafted_ids:
            if 0 <= tid < emb_m.shape[0]:
                if graft_b_w >= 1.0 - 1e-7:
                    emb_m[tid].copy_(emb_b[tid])
                else:
                    row_merged = _slerp_vectors(
                        emb_a[tid : tid + 1], emb_b[tid : tid + 1], alpha_a=1.0 - graft_b_w
                    )[0]
                    emb_m[tid].copy_(row_merged.to(dtype=emb_m.dtype))
        print(f"  Grafted Branch-B embedding rows {grafted_ids} (weight_b={graft_b_w})", flush=True)

    # Finalize tying check
    if "embed_tokens.weight" in merged_sd and "lm_head.weight" in merged_sd:
        merged_sd["lm_head.weight"] = merged_sd["embed_tokens.weight"]

    task_vector_summary: Dict[str, Dict[str, float]] = {}
    for bname, rec in sorted(bucket_stats.items()):
        na = math.sqrt(max(0.0, rec["na2"]))
        nb = math.sqrt(max(0.0, rec["nb2"]))
        cos = rec["dot"] / max(1e-12, na * nb) if (na > 1e-12 and nb > 1e-12) else 1.0
        task_vector_summary[bname] = {
            "delta_a_l2": round(na, 5),
            "delta_b_l2": round(nb, 5),
            "delta_cos_a_vs_b": round(cos, 4),
            "a_vs_b_l2": round(math.sqrt(max(0.0, rec["ab_diff2"])), 5),
        }

    special_audit = {
        "base_stage3a": _inspect_special_tokens_sd(sd_base) if sd_base is not None else None,
        "branch_a_v2": _inspect_special_tokens_sd(sd_a),
        "branch_b_v2": _inspect_special_tokens_sd(sd_b),
        "merged_soup": _inspect_special_tokens_sd(merged_sd),
    }

    assert csa2_max_diff == 0.0, f"Expected frozen CSA2 indexers to match bit-for-bit, got max_diff={csa2_max_diff}"

    out_meta = dict(meta_a.get("extra_meta") or {})
    out_meta["merge_info"] = {
        "method": args.method,
        "alpha_a": float(args.alpha_a),
        "alpha_b": round(1.0 - float(args.alpha_a), 6),
        "graft_b_token_ids": grafted_ids,
        "graft_b_weight": graft_b_w,
        "ckpt_a": str(args.ckpt_a),
        "ckpt_b": str(args.ckpt_b),
        "base_ckpt": str(args.base_ckpt) if args.base_ckpt is not None else None,
        "merged_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if meta_a.get("config") is not None:
        out_meta["config"] = meta_a["config"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state_dict": merged_sd,
            "global_step": max(int(meta_a["global_step"]), int(meta_b["global_step"])),
            "extra_meta": out_meta,
        },
        tmp_out,
    )
    tmp_out.replace(args.output)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "merged_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        "method": args.method,
        "alpha_a": float(args.alpha_a),
        "alpha_b": round(1.0 - float(args.alpha_a), 6),
        "graft_b_token_ids": grafted_ids,
        "graft_b_weight": graft_b_w,
        "ckpt_a": str(args.ckpt_a),
        "ckpt_b": str(args.ckpt_b),
        "output": str(args.output),
        "num_tensors": len(merged_sd),
        "csa2_indexer_max_abs_diff_a_vs_b": csa2_max_diff,
        "task_vector_alignment_vs_stage3a": task_vector_summary,
        "special_token_audit": special_audit,
    }
    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Model Soup Merge Complete ({elapsed}s) ===", flush=True)
    print(f"  Output: {args.output} ({args.method}, alpha_a={args.alpha_a})", flush=True)
    print(f"  Frozen CSA2Indexer max_abs_diff(A, B) = {csa2_max_diff}", flush=True)
    print("  Merged Special-Token Cosines:", json.dumps(special_audit["merged_soup"]), flush=True)
    print("  Task-Vector Alignment vs Stage 3A:", json.dumps(task_vector_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
