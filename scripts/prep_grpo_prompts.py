#!/usr/bin/env python3
"""CPU-Only Verifiable RL Prompt Pool Builder for FP32-Master Dr. GRPO (Zero GPU-h).

Builds `data/grpo_verifiable_prompts.jsonl` with strictly verified, decontaminated math/reasoning prompts:
  1. `openai/gsm8k` (`main`, `train` split, 7,473 problems -> grade-school multi-step arithmetic)
  2. `ProCreations/Beam-Reasoning-Traces` (`sft` split, streamed verified problems with exact `\boxed{}` gold answers
     -> competition math / AMC / AIME / MATH-level difficulty)

Decontamination Guarantee:
  - Builds normalized exact-question AND 13-gram index over `openai/gsm8k` (`test`), `HuggingFaceH4/MATH-500` (`test`),
    and `Wanfq/gpqa` (`gpqa_diamond`).
  - Drops ANY candidate prompt that matches either normalized question text OR shares a 13-gram with any test item!
  - Balances difficulty cleanly (default: 4,000 GSM8K-train + 6,000 Beam competition-math = 10,000 prompts,
    plus a held-out 200-prompt RL validation split for in-loop reward tracking).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_benchmarks_qwen3 import extract_gsm8k_answer, extract_last_boxed, normalize_math_latex  # noqa: E402


_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def _norm_text(s: str) -> str:
    return _WS_RE.sub(" ", _NON_ALNUM_RE.sub(" ", s.lower())).strip()


def _extract_13grams(s: str) -> List[str]:
    toks = _norm_text(s).split()
    if len(toks) < 13:
        return []
    return [" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)]


def _build_eval_decontam_index() -> Tuple[Set[str], Set[str]]:
    """Build exact-normalized and 13-gram sets from GSM8K test, MATH-500 test, and GPQA-Diamond."""
    from datasets import load_dataset

    exact_set: Set[str] = set()
    ngram_set: Set[str] = set()

    def _add(txt: str) -> None:
        nt = _norm_text(txt)
        if nt:
            exact_set.add(nt)
        for ng in _extract_13grams(txt):
            ngram_set.add(ng)

    for row in load_dataset("openai/gsm8k", "main", split="test"):
        _add(str(row["question"]))
    for row in load_dataset("HuggingFaceH4/MATH-500", split="test"):
        _add(str(row["problem"]))
    for row in load_dataset("Wanfq/gpqa", "gpqa_diamond", split="train"):
        _add(str(row["Question"]))

    return exact_set, ngram_set


def _is_contaminated(prompt: str, exact_set: Set[str], ngram_set: Set[str]) -> bool:
    nt = _norm_text(prompt)
    if not nt or nt in exact_set:
        return True
    for ng in _extract_13grams(prompt):
        if ng in ngram_set:
            return True
    return False


def _extract_beam_problem_and_gold(row: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Extract `(question, gold_boxed_answer)` from a verified `ProCreations/Beam-Reasoning-Traces` row."""
    n_correct = row.get("n_correct")
    n_samples = row.get("n_samples")
    if n_correct is not None and n_samples is not None:
        if int(n_samples) <= 0 or int(n_correct) <= 0:
            return None

    question: Optional[str] = None
    answer_src: Optional[str] = None

    raw_msgs = row.get("messages") or row.get("conversations")
    if isinstance(raw_msgs, list) and len(raw_msgs) >= 2:
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("from") or "").lower()
            content = str(m.get("content") if m.get("content") is not None else m.get("value", ""))
            if role in ("user", "human") and question is None:
                question = content.strip()
            elif role in ("assistant", "gpt"):
                answer_src = content.strip()

    if question is None:
        for k in ("problem", "question", "prompt", "instruction", "user"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                question = v.strip()
                break

    if not question or len(question) < 20 or len(question) > 1800:
        return None

    # Prefer explicit gold/ground_truth field if present, else boxed answer from verified assistant solution
    gold: Optional[str] = None
    for k in ("expected_answer", "ground_truth", "gold_answer", "final_answer", "answer"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            boxed = extract_last_boxed(v)
            gold = boxed if boxed is not None else v.strip()
            break

    if gold is None and answer_src:
        gold = extract_last_boxed(answer_src)
    if gold is None:
        for k in ("solution", "response", "output", "completion"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                gold = extract_last_boxed(v)
                if gold is not None:
                    break

    if not gold:
        return None
    gold_clean = gold.strip()
    norm = normalize_math_latex(gold_clean)
    # Keep concise verifiable math/numeric/algebraic gold answers (reject long prose)
    if not norm or len(norm) > 48 or "\n" in gold_clean or len(gold_clean.split()) > 6:
        return None
    return question, gold_clean


def main() -> int:
    parser = argparse.ArgumentParser(description="Build decontaminated verifiable RL prompt pool for Dr. GRPO.")
    parser.add_argument("--output-train", type=Path, default=Path("data/grpo_verifiable_train.jsonl"))
    parser.add_argument("--output-val", type=Path, default=Path("data/grpo_verifiable_val.jsonl"))
    parser.add_argument("--max-gsm8k", type=int, default=4000)
    parser.add_argument("--max-math-train", type=int, default=6000)
    parser.add_argument("--max-beam", type=int, default=6000)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    from datasets import load_dataset

    t0 = time.perf_counter()
    print("[1/4] Building exact + 13-gram decontamination index over GSM8K-test, MATH-500-test, GPQA-Diamond...", flush=True)
    exact_eval, ngram_eval = _build_eval_decontam_index()
    print(f"  Indexed {len(exact_eval)} test questions, {len(ngram_eval)} test 13-grams.", flush=True)

    seen_prompts: Set[str] = set()
    pool: List[Dict[str, Any]] = []
    stats = {
        "gsm8k_kept": 0,
        "gsm8k_contam": 0,
        "math_train_kept": 0,
        "math_train_contam": 0,
        "beam_scanned": 0,
        "beam_kept": 0,
        "beam_contam": 0,
    }

    print("[2/4] Loading openai/gsm8k train split...", flush=True)
    gsm_rows = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng = random.Random(args.seed)
    rng.shuffle(gsm_rows)
    for row in gsm_rows:
        if stats["gsm8k_kept"] >= args.max_gsm8k:
            break
        q = str(row["question"]).strip()
        g = extract_gsm8k_answer(str(row["answer"]))
        if not q or not g:
            continue
        nq = _norm_text(q)
        if nq in seen_prompts or _is_contaminated(q, exact_eval, ngram_eval):
            stats["gsm8k_contam"] += 1
            continue
        seen_prompts.add(nq)
        pool.append({"source": "gsm8k_train", "problem": q, "gold": g.strip()})
        stats["gsm8k_kept"] += 1

    print(f"  GSM8K kept={stats['gsm8k_kept']}, filtered={stats['gsm8k_contam']}.", flush=True)

    print("[3/4] Loading competition MATH train split (levels 1-4, strictly disjoint from MATH-500 test)...", flush=True)
    math_candidates = [
        ("DigitalLearningGmbH/MATH-lighteval", None, "train"),
        ("qwedsacf/competition_math", None, "train"),
        ("hendrycks/competition_math", None, "train"),
    ]
    math_rows = []
    for ds_id, cfg, spl in math_candidates:
        try:
            ds_m = load_dataset(ds_id, cfg, split=spl) if cfg else load_dataset(ds_id, split=spl)
            math_rows = list(ds_m)
            print(f"  Loaded {len(math_rows)} rows from {ds_id} ({spl})", flush=True)
            break
        except Exception as exc:
            print(f"  Mirror {ds_id} unavailable ({exc})", flush=True)
    rng.shuffle(math_rows)
    for row in math_rows:
        if stats["math_train_kept"] >= args.max_math_train:
            break
        lvl_str = str(row.get("level", ""))
        # Keep Levels 1-4 (high-signal learnable difficulty for 0.6B RLVR)
        if "5" in lvl_str:
            continue
        q = str(row.get("problem") or "").strip()
        sol = str(row.get("solution") or "").strip()
        g = extract_last_boxed(sol)
        if not q or not g:
            continue
        g_clean = g.strip()
        norm_g = normalize_math_latex(g_clean)
        if not norm_g or len(norm_g) > 48 or "\n" in g_clean:
            continue
        nq = _norm_text(q)
        if nq in seen_prompts or _is_contaminated(q, exact_eval, ngram_eval):
            stats["math_train_contam"] += 1
            continue
        seen_prompts.add(nq)
        pool.append({"source": "math_train_l1_4", "problem": q, "gold": g_clean})
        stats["math_train_kept"] += 1
    print(f"  MATH-train (L1-4) kept={stats['math_train_kept']}, filtered={stats['math_train_contam']}.", flush=True)

    print("[4/4] Streaming ProCreations/Beam-Reasoning-Traces (config='sft', split='train') for verified competition math...", flush=True)
    try:
        beam_ds = load_dataset("ProCreations/Beam-Reasoning-Traces", "sft", split="train", streaming=True)
        for row in beam_ds:
            stats["beam_scanned"] += 1
            if stats["beam_kept"] >= args.max_beam or stats["beam_scanned"] >= args.max_beam * 10:
                break
            parsed = _extract_beam_problem_and_gold(row)
            if parsed is None:
                continue
            q, g = parsed
            nq = _norm_text(q)
            if nq in seen_prompts or _is_contaminated(q, exact_eval, ngram_eval):
                stats["beam_contam"] += 1
                continue
            seen_prompts.add(nq)
            pool.append({"source": "beam_math", "problem": q, "gold": g})
            stats["beam_kept"] += 1
    except Exception as exc:
        print(f"  WARN: Beam streaming interrupted ({exc}); continuing with {stats['beam_kept']} Beam items.", flush=True)

    rng.shuffle(pool)
    val_items = pool[: args.val_size]
    train_items = pool[args.val_size :]

    args.output_train.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_train, "w", encoding="utf-8") as f:
        for item in train_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(args.output_val, "w", encoding="utf-8") as f:
        for item in val_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    manifest = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "train_count": len(train_items),
        "val_count": len(val_items),
        "stats": stats,
        "decontam_test_questions": len(exact_eval),
        "decontam_test_13grams": len(ngram_eval),
    }
    manifest_path = args.output_train.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Saved train={len(train_items)}, val={len(val_items)} -> {args.output_train}", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
