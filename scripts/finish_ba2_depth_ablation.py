#!/usr/bin/env python3
"""Complete the remaining R=2 MATH-500 (200) and R=3 [:200] matched depth-ablation slices for Branch A v2.

Job 7266629 (bw-eval-ba2-math) completed all full R=3 benchmarks (GPQA 198, GSM8K 1319, MATH-500 500),
all R=1 depth-ablation slices (GPQA 198, GSM8K 200, MATH-500 200), and R=2 GPQA (198) + GSM8K (200),
before hitting its 02:30:00 walltime during R=2 MATH-500 (200).

This script runs ONLY the missing deterministic greedy [:200] slices:
  1. R=2 MATH-500 (max_samples=200)
  2. R=3 GSM8K (max_samples=200)
  3. R=3 MATH-500 (max_samples=200)
and merges them with the exact logged 7266629 full & R=1/R=2 results into the canonical
`logs/phase6_part_ba_v2_math.json` matching `eval_scale_final.py`'s exact schema.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import UnifiedEvalBackend, run_all_qwen3_benchmarks  # noqa: E402
from eval_scale_final import _atomic_write_json, _now_utc  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


# Exact verified full & partial results printed by job 7266629 (greedy deterministic, sparse_fp4)
LOGGED_7266629_MAIN: Dict[str, Any] = {
    "benchmarks": {
        "gpqa_diamond": {
            "dataset": "Wanfq/gpqa (gpqa_diamond)",
            "evaluated": 198,
            "correct": 59,
            "accuracy": 0.298,
            "elapsed_sec": 7.45,
        },
        "gsm8k": {
            "dataset": "openai/gsm8k (main/test)",
            "evaluated": 1319,
            "correct": 680,
            "accuracy": 0.5155,
            "max_new_tokens": 1024,
            "avg_generated_tokens": 341.4,
            "truncation_rate": 0.0842,
            "unclosed_think_rate": 0.0766,
            "think_open_rate": 1.0,
            "think_close_rate": 0.9234,
            "elapsed_sec": 2419.56,
        },
        "math500": {
            "dataset": "HuggingFaceH4/MATH-500 (test)",
            "evaluated": 500,
            "correct": 118,
            "accuracy": 0.236,
            "max_new_tokens": 3072,
            "avg_generated_tokens": 1486.9,
            "truncation_rate": 0.378,
            "unclosed_think_rate": 0.352,
            "think_open_rate": 1.0,
            "think_close_rate": 0.648,
            "elapsed_sec": 4155.57,
        },
    },
    "summary": {
        "gpqa_diamond_acc": 0.298,
        "gsm8k_acc": 0.5155,
        "math500_acc": 0.236,
    },
    "source_job_id": "7266629",
}

LOGGED_7266629_R1: Dict[str, Any] = {
    "benchmarks": {
        "gpqa_diamond": {
            "dataset": "Wanfq/gpqa (gpqa_diamond)",
            "evaluated": 198,
            "correct": 59,
            "accuracy": 0.298,
            "elapsed_sec": 2.24,
        },
        "gsm8k": {
            "dataset": "openai/gsm8k (main/test)",
            "evaluated": 200,
            "correct": 104,
            "accuracy": 0.52,
            "max_new_tokens": 1024,
            "avg_generated_tokens": 358.6,
            "truncation_rate": 0.105,
            "unclosed_think_rate": 0.095,
            "think_open_rate": 1.0,
            "think_close_rate": 0.905,
            "elapsed_sec": 261.94,
        },
        "math500": {
            "dataset": "HuggingFaceH4/MATH-500 (test)",
            "evaluated": 200,
            "correct": 62,
            "accuracy": 0.31,
            "max_new_tokens": 3072,
            "avg_generated_tokens": 1478.1,
            "truncation_rate": 0.375,
            "unclosed_think_rate": 0.355,
            "think_open_rate": 1.0,
            "think_close_rate": 0.645,
            "elapsed_sec": 1006.21,
        },
    },
    "summary": {
        "gpqa_diamond_acc": 0.298,
        "gsm8k_acc": 0.52,
        "math500_acc": 0.31,
    },
    "source_job_id": "7266629",
}

LOGGED_7266629_R2_PARTIAL: Dict[str, Any] = {
    "gpqa_diamond": {
        "dataset": "Wanfq/gpqa (gpqa_diamond)",
        "evaluated": 198,
        "correct": 61,
        "accuracy": 0.3081,
        "elapsed_sec": 3.27,
    },
    "gsm8k": {
        "dataset": "openai/gsm8k (main/test)",
        "evaluated": 200,
        "correct": 105,
        "accuracy": 0.525,
        "max_new_tokens": 1024,
        "avg_generated_tokens": 339.6,
        "truncation_rate": 0.085,
        "unclosed_think_rate": 0.075,
        "think_open_rate": 1.0,
        "think_close_rate": 0.925,
        "elapsed_sec": 331.35,
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Finish Branch A v2 R=2/R=3 depth ablation slices.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints_scale_stage3/stage3b_chat_reasoning.pt"))
    parser.add_argument("--base-model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--output-json", type=Path, default=Path("logs/phase6_part_ba_v2_math.json"))
    parser.add_argument("--gen-batch-size", type=int, default=32)
    parser.add_argument("--mc-batch-size", type=int, default=32)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id)
    tokenizer.padding_side = "left"

    model, ckpt_meta = load_stage_checkpoint_smart(
        args.checkpoint,
        model_id=args.base_model_id,
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
        fp8_format="HYBRID",
    )
    enable_csa2_indexers(model)
    model.config.csa2_mode = "sparse_fp4"
    model.config.csa2_fp4_group_size = 16
    model.eval()

    model_entry: Dict[str, Any] = {
        "model_key": "branch_a_chat_reasoning",
        "checkpoint": str(args.checkpoint),
        "checkpoint_source": ckpt_meta.get("source"),
        "checkpoint_global_step": ckpt_meta.get("global_step"),
        "model_config": model.config.to_dict(),
        "fp8_enabled": bool(model.fp8_enabled),
        "is_looped": True,
        "benchmarks": LOGGED_7266629_MAIN,
        "depth_ablation": {
            "depths": [1, 2, 3],
            "benchmarks": ["gpqa_diamond", "gsm8k", "math500"],
            "max_samples_per_benchmark": 200,
            "reused_full_depth_from_main": False,
            "by_depth": {
                "R=1": LOGGED_7266629_R1,
            },
        },
    }

    report: Dict[str, Any] = {
        "started_at_utc": _now_utc(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "smoke_test": False,
        "models_requested": ["branch_a_chat_reasoning"],
        "benchmarks_requested": ["gpqa_diamond", "gsm8k", "math500"],
        "models": {"branch_a_chat_reasoning": model_entry},
        "comparison_summary": {"branch_a_chat_reasoning": LOGGED_7266629_MAIN["summary"]},
    }

    backend = UnifiedEvalBackend(model, tokenizer, is_looped=True, device=device)

    # 1. R=2 MATH-500 (200)
    print("=== [1/3] Running R=2 MATH-500 (max_samples=200) ===", flush=True)
    model.config.num_loops = 2
    r2_math = run_all_qwen3_benchmarks(
        backend,
        benchmarks=["math500"],
        max_samples=200,
        gen_batch_size=args.gen_batch_size,
        mc_batch_size=args.mc_batch_size,
        math500_max_new_tokens=3072,
        gsm8k_max_new_tokens=1024,
        smoke_test=False,
    )
    r2_benches = dict(LOGGED_7266629_R2_PARTIAL)
    r2_benches["math500"] = r2_math["benchmarks"]["math500"]
    model_entry["depth_ablation"]["by_depth"]["R=2"] = {
        "benchmarks": r2_benches,
        "summary": {
            "gpqa_diamond_acc": 0.3081,
            "gsm8k_acc": 0.525,
            "math500_acc": r2_benches["math500"]["accuracy"],
        },
    }
    report["updated_at_utc"] = _now_utc()
    _atomic_write_json(args.output_json, report)
    print(f"  Saved incremental R=2 -> {args.output_json}", flush=True)

    # 2. R=3 GSM8K (200) & MATH-500 (200) matched slices (GPQA 198 is already full)
    print("=== [2/3 & 3/3] Running R=3 GSM8K (200) & MATH-500 (200) matched slices ===", flush=True)
    model.config.num_loops = 3
    r3_slice = run_all_qwen3_benchmarks(
        backend,
        benchmarks=["gsm8k", "math500"],
        max_samples=200,
        gen_batch_size=args.gen_batch_size,
        mc_batch_size=args.mc_batch_size,
        math500_max_new_tokens=3072,
        gsm8k_max_new_tokens=1024,
        smoke_test=False,
    )
    r3_benches = {
        "gpqa_diamond": LOGGED_7266629_MAIN["benchmarks"]["gpqa_diamond"],
        "gsm8k": r3_slice["benchmarks"]["gsm8k"],
        "math500": r3_slice["benchmarks"]["math500"],
    }
    model_entry["depth_ablation"]["by_depth"]["R=3"] = {
        "benchmarks": r3_benches,
        "summary": {
            "gpqa_diamond_acc": r3_benches["gpqa_diamond"]["accuracy"],
            "gsm8k_acc": r3_benches["gsm8k"]["accuracy"],
            "math500_acc": r3_benches["math500"]["accuracy"],
        },
    }

    # Add clean delta_R3_minus_R1 summary
    s1 = model_entry["depth_ablation"]["by_depth"]["R=1"]["summary"]
    s2 = model_entry["depth_ablation"]["by_depth"]["R=2"]["summary"]
    s3 = model_entry["depth_ablation"]["by_depth"]["R=3"]["summary"]
    model_entry["depth_ablation"]["delta_R3_minus_R1"] = {
        k: round(s3[k] - s1[k], 4) for k in ("gpqa_diamond_acc", "gsm8k_acc", "math500_acc")
    }
    model_entry["depth_ablation"]["delta_R2_minus_R1"] = {
        k: round(s2[k] - s1[k], 4) for k in ("gpqa_diamond_acc", "gsm8k_acc", "math500_acc")
    }

    model_entry["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    report["finished_at_utc"] = _now_utc()
    report["total_elapsed_sec"] = model_entry["elapsed_sec"]
    _atomic_write_json(args.output_json, report)

    print("\n=== BRANCH A V2 FORCED DEPTH ABLATION (R=1 vs R=2 vs R=3) ===", flush=True)
    for k in ("gpqa_diamond_acc", "gsm8k_acc", "math500_acc"):
        print(
            f"  {k:<18}: R=1={s1[k]*100:5.2f}% | R=2={s2[k]*100:5.2f}% | R=3={s3[k]*100:5.2f}% "
            f"(dR3-R1={(s3[k]-s1[k])*100:+.2f}%)",
            flush=True,
        )
    print(f"Saved canonical Branch A v2 math+ablation JSON -> {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
