#!/usr/bin/env python3
"""Complete Step 4 Dense R=1 Control apples-to-apples slices: 4-perm GPQA + No-Think (768/1024) + Think-2048."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_benchmarks_qwen3 import (  # noqa: E402
    UnifiedEvalBackend,
    extract_gsm8k_answer,
    extract_last_boxed,
    format_chatml_prompt,
    get_stop_token_ids,
    math_answers_equal,
    strip_think_block,
)
from eval_credibility_suite import eval_gpqa_perm4_backend  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


@torch.no_grad()
def _eval_math_slice(
    be: UnifiedEvalBackend,
    tok: Any,
    dataset_name: str,
    *,
    max_new_tokens: int,
    assistant_prefix: str,
    batch_size: int = 32,
) -> Dict[str, Any]:
    from datasets import load_dataset

    if dataset_name == "gsm8k":
        ds = list(load_dataset("openai/gsm8k", "main", split="test"))
        prompts = [
            format_chatml_prompt(
                [("user", f"Solve the following math problem step by step and put your final numerical answer inside \\boxed{{}}.\n\n{row['question']}")],
                assistant_prefix=assistant_prefix,
            )
            for row in ds
        ]
        golds = [extract_gsm8k_answer(row["answer"]) for row in ds]
    else:
        ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
        prompts = [
            format_chatml_prompt(
                [("user", f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{row['problem']}")],
                assistant_prefix=assistant_prefix,
            )
            for row in ds
        ]
        golds = [str(row["answer"]).strip() for row in ds]

    _, stop_ids = get_stop_token_ids(tok)
    stop_set = set(int(s) for s in stop_ids)
    t0 = time.perf_counter()
    correct = 0
    trunc = 0
    total_toks = 0
    for s0 in range(0, len(prompts), batch_size):
        batch_p = prompts[s0 : s0 + batch_size]
        batch_g = golds[s0 : s0 + batch_size]
        p_ids = [tok.encode(p, add_special_tokens=False) for p in batch_p]
        outs = be._looped_gen.generate_batch(p_ids, max_new_tokens=max_new_tokens, stop_token_ids=stop_ids, device=be.device)
        for out_ids, gold in zip(outs, batch_g):
            total_toks += len(out_ids)
            stopped = bool(out_ids) and (int(out_ids[-1]) in stop_set)
            if not stopped:
                trunc += 1
            txt, _, _ = strip_think_block(tok.decode(out_ids, skip_special_tokens=True))
            pred = extract_gsm8k_answer(txt) if dataset_name == "gsm8k" else (extract_last_boxed(txt) or extract_gsm8k_answer(txt))
            if math_answers_equal(pred, gold):
                correct += 1
        if (s0 + len(batch_p)) % 256 == 0 or (s0 + len(batch_p)) == len(prompts):
            print(f"    [{dataset_name} cap={max_new_tokens}] {s0 + len(batch_p)}/{len(prompts)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    n = len(prompts)
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / max(1, n), 4),
        "truncation_rate": round(trunc / max(1, n), 4),
        "avg_generated_tokens": round(total_toks / max(1, n), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    from transformers import AutoTokenizer

    ckpt = Path("checkpoints_scale_stage3/stage3b_dense_r1_control.pt")
    out_json = Path("logs/step4_dense_r1_extra_slices.json")
    device = torch.device("cuda", 0)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    tok.padding_side = "left"

    model, _ = load_stage_checkpoint_smart(
        ckpt,
        model_id="Qwen/Qwen3-0.6B-Base",
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=False,
        enable_indexers=False,
    )
    model.config.csa2_mode = "dense"
    model.config.num_loops = 1
    model.eval()

    report: Dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "ckpt": str(ckpt),
        "gpu": torch.cuda.get_device_name(device),
        "results": {},
    }

    be = UnifiedEvalBackend(model, tok, is_looped=True, device=device)
    gpqa4 = eval_gpqa_perm4_backend(be, batch_size=32)
    gpqa4.pop("_all_correct", None)
    report["results"]["gpqa_perm4"] = gpqa4
    print(f"[Dense R=1 4-perm GPQA] {json.dumps(gpqa4)}", flush=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    specs = [
        ("nothink", "<think>\n\n</think>\n\n", "gsm8k", 768),
        ("nothink", "<think>\n\n</think>\n\n", "math500", 1024),
        ("think2048", "", "gsm8k", 2048),
        ("think2048", "", "math500", 2048),
    ]
    for mode, pref, bname, cap in specs:
        res = _eval_math_slice(be, tok, bname, max_new_tokens=cap, assistant_prefix=pref, batch_size=32)
        key = f"{mode}_{bname}_cap{cap}"
        report["results"][key] = res
        print(
            f"[Dense R=1 {key}] acc={res['accuracy']*100:.2f}% trunc={res['truncation_rate']*100:.1f}% "
            f"len={res['avg_generated_tokens']} ({res['elapsed_sec']}s)",
            flush=True,
        )
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
