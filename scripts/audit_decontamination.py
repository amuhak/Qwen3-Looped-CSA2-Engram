#!/usr/bin/env python3
"""Fast Exact 13-Gram Normalized Decontamination Audit (0 GPU-h, CPU-parallel).

Scans Cooldown, Branch A (Chat-Reasoning), and Branch B (Agentic-Code) tokenized
`uint32` shards against all 8 cached Phase 6 benchmark test splits:
  1. MMLU-Redux-2.0 (`edinburgh-dawg/mmlu-redux-2.0`, 57 subjects)
  2. GPQA-Diamond (`Wanfq/gpqa`, `gpqa_diamond`)
  3. GSM8K (`openai/gsm8k`, `main/test`)
  4. MATH-500 (`HuggingFaceH4/MATH-500`, `test`)
  5. IFEval (`google/IFEval`, `train`)
  6. HumanEval (`openai/openai_humaneval`, `test`)
  7. MBPP (`google-research-datasets/mbpp`, `sanitized/test`)
  8. BFCL v3 (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`, simple/multiple/parallel/irrelevance)

Algorithm (100% exact, zero false negatives):
  - Normalizes text with NFKC + lowercase + `[a-z0-9]+` word tokenization.
  - Builds an integer vocabulary of all words appearing in the 8 benchmark test sets.
  - Indexes every 13-gram (`n=13`) for benchmark items with >=13 words, and exact
    full-prompt k-grams (`8 <= k < 13`) for short benchmark prompts (common in BFCL/MBPP).
  - Scans training documents in parallel via `fork` workers: any word not in the benchmark
    vocabulary breaks the current consecutive non-zero run immediately, making exact 13-gram
    scanning ~10x faster than naive string n-gram slicing while guaranteeing 100% exact recall.
  - Reports BOTH `any_ngram_doc_hits` (any >=1 matching 13-gram or short exact match) and
    `strong_leak_doc_hits` (matching >=2 distinct 13-grams OR >=50% of a test item's n-grams
    OR an exact short-prompt match), plus exact `(shard, doc_idx, tok_start, tok_len)` spans
    so any genuine leak can be scrubbed before Stage 3A / 3B launch.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")

# Global read-only state shared via Linux fork() across worker processes
_G_TOKENIZER: Any = None
_G_WORD_TO_ID: Dict[str, int] = {}
_G_GRAM_INDEX: Dict[int, Dict[Tuple[int, ...], List[Tuple[str, int]]]] = {}  # k -> gram -> [(bench, item_idx)]
_G_ITEM_TOTAL_GRAMS: Dict[Tuple[str, int], int] = {}
_G_ITEM_PREVIEWS: Dict[Tuple[str, int], str] = {}
_G_GRAM_LENGTHS: Tuple[int, ...] = (13,)
_G_MAX_N: int = 13
_G_MIN_N: int = 8
_G_SHARD_PATH: Optional[str] = None
_G_EOS_ID: int = 151643


def normalize_words(text: str) -> List[str]:
    norm = unicodedata.normalize("NFKC", text or "").lower()
    return _WORD_RE.findall(norm)


_MMLU_REDUX_SUBJECTS: Tuple[str, ...] = (
    "abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge",
    "college_biology", "college_chemistry", "college_computer_science", "college_mathematics",
    "college_medicine", "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics", "formal_logic",
    "global_facts", "high_school_biology", "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology", "high_school_statistics",
    "high_school_us_history", "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies", "machine_learning", "management",
    "marketing", "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios",
    "nutrition", "philosophy", "prehistory", "professional_accounting", "professional_law",
    "professional_medicine", "professional_psychology", "public_relations", "security_studies",
    "sociology", "us_foreign_policy", "virology", "world_religions",
)


def _get_mmlu_redux_subjects() -> List[str]:
    from datasets import get_dataset_config_names

    try:
        cfgs = sorted(get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0"))
        if len(cfgs) >= 50 and cfgs != ["default"]:
            return cfgs
    except Exception:
        pass
    cache_root = os.environ.get("HF_DATASETS_CACHE") or str(Path(os.environ.get("HF_HOME", "")) / "datasets")
    cache_dir = Path(cache_root) / "edinburgh-dawg___mmlu-redux-2.0"
    if cache_dir.is_dir():
        cached = sorted(p.name for p in cache_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        if len(cached) >= 50:
            return cached
    return list(_MMLU_REDUX_SUBJECTS)


def load_all_benchmark_items() -> Dict[str, List[Tuple[str, str]]]:
    """Load all 8 cached Phase 6 benchmark test prompts as `{bench: [(item_id, text), ...]}`."""
    from datasets import load_dataset
    from datasets.utils import logging as ds_logging
    from huggingface_hub import hf_hub_download

    prev_v = ds_logging.get_verbosity()
    ds_logging.set_verbosity_error()
    benches: Dict[str, List[Tuple[str, str]]] = {}

    try:
        # 1. MMLU-Redux-2.0
        mmlu_items: List[Tuple[str, str]] = []
        for subj in _get_mmlu_redux_subjects():
            ds = load_dataset("edinburgh-dawg/mmlu-redux-2.0", subj, split="test")
            for idx, row in enumerate(ds):
                et = row.get("error_type")
                choices = row.get("choices") or []
                if len(choices) != 4:
                    continue
                if et in (None, "ok") or (et == "wrong_groundtruth" and row.get("correct_answer") is not None):
                    mmlu_items.append((f"{subj}:{idx}", str(row["question"]).strip()))
        benches["mmlu_redux"] = mmlu_items

        # 2. GPQA-Diamond
        gpqa_ds = load_dataset("Wanfq/gpqa", "gpqa_diamond", split="train")
        benches["gpqa_diamond"] = [(f"gpqa:{i}", str(r["Question"]).strip()) for i, r in enumerate(gpqa_ds)]

        # 3. GSM8K
        gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
        benches["gsm8k"] = [(f"gsm8k:{i}", str(r["question"]).strip()) for i, r in enumerate(gsm_ds)]

        # 4. MATH-500
        math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        benches["math500"] = [(str(r.get("unique_id") or f"math500:{i}"), str(r["problem"]).strip()) for i, r in enumerate(math_ds)]

        # 5. IFEval
        if_ds = load_dataset("google/IFEval", split="train")
        benches["ifeval"] = [(str(r.get("key") or f"ifeval:{i}"), str(r["prompt"]).strip()) for i, r in enumerate(if_ds)]

        # 6. HumanEval
        he_ds = load_dataset("openai/openai_humaneval", split="test")
        benches["humaneval"] = [(str(r.get("task_id") or f"he:{i}"), str(r["prompt"]).strip()) for i, r in enumerate(he_ds)]

        # 7. MBPP (sanitized/test)
        mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        benches["mbpp"] = [(str(r.get("task_id") or f"mbpp:{i}"), str(r["prompt"]).strip()) for i, r in enumerate(mbpp_ds)]

        # 8. BFCL v3 AST (all 4 evaluated categories, ALL rows in each category file)
        bfcl_items: List[Tuple[str, str]] = []
        repo_id = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
        for cat, q_file in (
            ("simple", "BFCL_v3_simple.json"),
            ("multiple", "BFCL_v3_multiple.json"),
            ("parallel", "BFCL_v3_parallel.json"),
            ("irrelevance", "BFCL_v3_irrelevance.json"),
        ):
            q_path = hf_hub_download(repo_id, q_file, repo_type="dataset")
            with open(q_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    q_turns = row.get("question") or [[]]
                    msgs = q_turns[0] if (q_turns and isinstance(q_turns[0], list)) else q_turns
                    user_txt = " ".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict)).strip()
                    if user_txt:
                        bfcl_items.append((str(row.get("id") or f"{cat}:{len(bfcl_items)}"), user_txt))
        benches["bfcl"] = bfcl_items
    finally:
        ds_logging.set_verbosity(prev_v)

    return benches


def build_ngram_index(
    benches: Dict[str, List[Tuple[str, str]]],
    *,
    ngram_size: int = 13,
    min_short_ngram: int = 8,
) -> Tuple[
    Dict[str, int],
    Dict[int, Dict[Tuple[int, ...], List[Tuple[str, int]]]],
    Dict[Tuple[str, int], int],
    Dict[Tuple[str, int], str],
    Dict[str, Dict[str, int]],
]:
    """Build exact integer-mapped n-gram index across all 8 benchmarks."""
    word_to_id: Dict[str, int] = {}
    gram_index: Dict[int, Dict[Tuple[int, ...], List[Tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
    item_total_grams: Dict[Tuple[str, int], int] = {}
    item_previews: Dict[Tuple[str, int], str] = {}
    stats: Dict[str, Dict[str, int]] = {}

    for bname, items in benches.items():
        n_full = 0
        n_short = 0
        n_skipped = 0
        unique_grams = 0
        for idx, (item_id, text) in enumerate(items):
            words = normalize_words(text)
            L = len(words)
            item_previews[(bname, idx)] = f"[{item_id}] {text[:180].replace(chr(10), ' ')}"
            if L < min_short_ngram:
                n_skipped += 1
                continue
            wids: List[int] = []
            for w in words:
                wid = word_to_id.get(w)
                if wid is None:
                    wid = len(word_to_id) + 1
                    word_to_id[w] = wid
                wids.append(wid)

            if L >= ngram_size:
                n_full += 1
                seen_local = set()
                idx_n = gram_index[ngram_size]
                for s in range(0, L - ngram_size + 1):
                    g = tuple(wids[s : s + ngram_size])
                    if g not in seen_local:
                        seen_local.add(g)
                        idx_n[g].append((bname, idx))
                        unique_grams += 1
                item_total_grams[(bname, idx)] = len(seen_local)
            else:
                # Short benchmark prompt (8..12 words): require exact full-prompt word tuple match
                n_short += 1
                g = tuple(wids)
                gram_index[L][g].append((bname, idx))
                item_total_grams[(bname, idx)] = 1
                unique_grams += 1

        stats[bname] = {
            "total_items": len(items),
            "indexed_13gram_items": n_full,
            "indexed_short_exact_items": n_short,
            "too_short_skipped": n_skipped,
            "indexed_gram_entries": unique_grams,
        }

    # Freeze defaultdicts into plain dicts for clean fork sharing
    frozen_index = {k: dict(v) for k, v in gram_index.items()}
    return word_to_id, frozen_index, item_total_grams, item_previews, stats


def _scan_text_against_index(text: str) -> Dict[Tuple[str, int], int]:
    """Return `{(bench, item_idx): matched_unique_gram_count}` for one document (100% exact)."""
    words = normalize_words(text)
    if len(words) < _G_MIN_N:
        return {}

    w_get = _G_WORD_TO_ID.get
    gram_index = _G_GRAM_INDEX
    gram_lengths = _G_GRAM_LENGTHS
    min_n = _G_MIN_N

    # Track consecutive runs of in-benchmark-vocabulary words (exact: any 0 breaks any n-gram!)
    run: List[int] = []
    matched_grams_per_item: Dict[Tuple[str, int], set[Tuple[int, ...]]] = {}

    def _flush_run(r: List[int]) -> None:
        rlen = len(r)
        if rlen < min_n:
            return
        for k in gram_lengths:
            if rlen < k:
                continue
            tbl = gram_index[k]
            tbl_get = tbl.get
            for i in range(0, rlen - k + 1):
                g = tuple(r[i : i + k])
                hits = tbl_get(g)
                if hits is not None:
                    for key in hits:
                        s_set = matched_grams_per_item.get(key)
                        if s_set is None:
                            matched_grams_per_item[key] = {g}
                        else:
                            s_set.add(g)

    for w in words:
        wid = w_get(w)
        if wid is not None:
            run.append(wid)
        else:
            if len(run) >= min_n:
                _flush_run(run)
            if run:
                run = []
    if len(run) >= min_n:
        _flush_run(run)

    return {k: len(v) for k, v in matched_grams_per_item.items()}


def _worker_scan_spans(task: Tuple[int, List[Tuple[int, int, int]]]) -> Dict[str, Any]:
    """Worker scanning a chunk of `(doc_idx, tok_start, tok_len)` spans from `_G_SHARD_PATH`."""
    chunk_id, spans = task
    assert _G_SHARD_PATH is not None
    arr = np.memmap(_G_SHARD_PATH, dtype=np.uint32, mode="r")

    any_hits_by_bench: Dict[str, int] = defaultdict(int)
    strong_hits_by_bench: Dict[str, int] = defaultdict(int)
    matched_items_by_bench: Dict[str, set[int]] = defaultdict(set)
    strong_items_by_bench: Dict[str, set[int]] = defaultdict(set)
    flagged_docs_any = 0
    flagged_docs_strong = 0
    sample_hits: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    decode_bs = 256
    for i in range(0, len(spans), decode_bs):
        sub = spans[i : i + decode_bs]
        tok_lists = [arr[start : start + length].tolist() for (_didx, start, length) in sub]
        texts = _G_TOKENIZER.batch_decode(tok_lists, skip_special_tokens=False)

        for (doc_idx, start, length), txt in zip(sub, texts):
            hits = _scan_text_against_index(txt)
            if not hits:
                continue
            flagged_docs_any += 1
            doc_strong = False
            per_bench_best: Dict[str, Tuple[int, int, float]] = {}  # bench -> (item_idx, n_grams, cov)
            for (bname, item_idx), n_matched in hits.items():
                tot_g = max(1, _G_ITEM_TOTAL_GRAMS.get((bname, item_idx), 1))
                cov = n_matched / tot_g
                is_strong = (n_matched >= 2) or (cov >= 0.5)
                matched_items_by_bench[bname].add(item_idx)
                if is_strong:
                    strong_items_by_bench[bname].add(item_idx)
                    doc_strong = True
                prev = per_bench_best.get(bname)
                if prev is None or (n_matched, cov) > (prev[1], prev[2]):
                    per_bench_best[bname] = (item_idx, n_matched, cov)

            if doc_strong:
                flagged_docs_strong += 1

            for bname, (best_item, n_matched, cov) in per_bench_best.items():
                any_hits_by_bench[bname] += 1
                is_strong = (n_matched >= 2) or (cov >= 0.5)
                if is_strong:
                    strong_hits_by_bench[bname] += 1
                if len(sample_hits[bname]) < 8:
                    sample_hits[bname].append(
                        {
                            "doc_idx": doc_idx,
                            "tok_start": start,
                            "tok_len": length,
                            "matched_ngrams": n_matched,
                            "item_coverage": round(cov, 4),
                            "strong_overlap": bool(is_strong),
                            "bench_item": _G_ITEM_PREVIEWS.get((bname, best_item), ""),
                            "doc_preview": txt[:240].replace("\n", " "),
                        }
                    )

    return {
        "chunk_id": chunk_id,
        "docs_scanned": len(spans),
        "flagged_docs_any": flagged_docs_any,
        "flagged_docs_strong": flagged_docs_strong,
        "any_hits_by_bench": dict(any_hits_by_bench),
        "strong_hits_by_bench": dict(strong_hits_by_bench),
        "matched_items_by_bench": {k: list(v) for k, v in matched_items_by_bench.items()},
        "strong_items_by_bench": {k: list(v) for k, v in strong_items_by_bench.items()},
        "sample_hits": dict(sample_hits),
    }


def extract_doc_spans(shard_bin: Path, meta_json: Optional[Path], eos_id: int) -> List[Tuple[int, int, int]]:
    """Return list of `(doc_idx, tok_start, tok_len)` from SFT `.meta.json` or EOS-delimited pretrain `.bin`."""
    if meta_json is not None and meta_json.exists():
        raw = json.loads(meta_json.read_text(encoding="utf-8"))
        # Format: [[offset, prompt_len, total_len], ...]
        return [(idx, int(row[0]), int(row[2])) for idx, row in enumerate(raw) if int(row[2]) > 0]

    arr = np.memmap(shard_bin, dtype=np.uint32, mode="r")
    n_toks = int(arr.shape[0])
    eos_pos = np.flatnonzero(arr == np.uint32(eos_id))
    spans: List[Tuple[int, int, int]] = []
    start = 0
    for ep in eos_pos.tolist():
        length = int(ep) - start
        if length > 0:
            spans.append((len(spans), start, length))
        start = int(ep) + 1
    if start < n_toks:
        spans.append((len(spans), start, n_toks - start))
    return spans


def scan_pack(
    pack_name: str,
    shard_specs: Sequence[Tuple[Path, Optional[Path]]],
    *,
    workers: int,
    eos_id: int,
    max_docs_per_shard: Optional[int] = None,
) -> Dict[str, Any]:
    global _G_SHARD_PATH
    t0 = time.perf_counter()
    total_docs = 0
    total_tokens = 0
    flagged_docs_any = 0
    flagged_docs_strong = 0
    any_hits_by_bench: Dict[str, int] = defaultdict(int)
    strong_hits_by_bench: Dict[str, int] = defaultdict(int)
    matched_items_by_bench: Dict[str, set[int]] = defaultdict(set)
    strong_items_by_bench: Dict[str, set[int]] = defaultdict(set)
    samples_by_bench: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for shard_bin, meta_json in shard_specs:
        if not shard_bin.exists():
            print(f"  [WARN] Missing shard: {shard_bin}", flush=True)
            continue
        t_s = time.perf_counter()
        spans = extract_doc_spans(shard_bin, meta_json, eos_id)
        if max_docs_per_shard is not None and max_docs_per_shard > 0:
            spans = spans[:max_docs_per_shard]
        shard_toks = sum(s[2] for s in spans)
        total_docs += len(spans)
        total_tokens += shard_toks

        _G_SHARD_PATH = str(shard_bin)
        # Partition into ~4*workers chunks for balanced CPU utilization
        n_chunks = max(1, min(len(spans), workers * 4))
        chunk_size = max(1, (len(spans) + n_chunks - 1) // n_chunks)
        tasks = [(ci, spans[ci * chunk_size : (ci + 1) * chunk_size]) for ci in range(n_chunks) if spans[ci * chunk_size : (ci + 1) * chunk_size]]

        if workers > 1 and len(tasks) > 1:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=workers) as pool:
                chunk_results = pool.map(_worker_scan_spans, tasks)
        else:
            chunk_results = [_worker_scan_spans(t) for t in tasks]

        for cr in chunk_results:
            flagged_docs_any += cr["flagged_docs_any"]
            flagged_docs_strong += cr["flagged_docs_strong"]
            for b, cnt in cr["any_hits_by_bench"].items():
                any_hits_by_bench[b] += cnt
            for b, cnt in cr["strong_hits_by_bench"].items():
                strong_hits_by_bench[b] += cnt
            for b, idxs in cr["matched_items_by_bench"].items():
                matched_items_by_bench[b].update(idxs)
            for b, idxs in cr["strong_items_by_bench"].items():
                strong_items_by_bench[b].update(idxs)
            for b, s_list in cr["sample_hits"].items():
                for s_item in s_list:
                    if len(samples_by_bench[b]) < 15:
                        s_item["shard"] = shard_bin.name
                        samples_by_bench[b].append(s_item)

        print(
            f"  [{pack_name}] {shard_bin.name}: docs={len(spans):,}, toks={shard_toks/1e6:.1f}M, "
            f"elapsed={time.perf_counter() - t_s:.1f}s",
            flush=True,
        )

    bench_summary: Dict[str, Any] = {}
    for b in ("mmlu_redux", "gpqa_diamond", "gsm8k", "math500", "ifeval", "humaneval", "mbpp", "bfcl"):
        bench_summary[b] = {
            "any_13gram_doc_hits": any_hits_by_bench.get(b, 0),
            "strong_overlap_doc_hits": strong_hits_by_bench.get(b, 0),
            "unique_test_items_any_hit": len(matched_items_by_bench.get(b, set())),
            "unique_test_items_strong_hit": len(strong_items_by_bench.get(b, set())),
            "strong_doc_hit_rate_pct": round(100.0 * strong_hits_by_bench.get(b, 0) / max(1, total_docs), 5),
        }

    return {
        "pack_name": pack_name,
        "shards": [str(p) for p, _ in shard_specs],
        "docs_scanned": total_docs,
        "tokens_scanned": total_tokens,
        "flagged_docs_any": flagged_docs_any,
        "flagged_docs_strong": flagged_docs_strong,
        "flagged_docs_strong_pct": round(100.0 * flagged_docs_strong / max(1, total_docs), 5),
        "by_benchmark": bench_summary,
        "sample_hits": dict(samples_by_bench),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    global _G_TOKENIZER, _G_WORD_TO_ID, _G_GRAM_INDEX, _G_ITEM_TOTAL_GRAMS, _G_ITEM_PREVIEWS
    global _G_GRAM_LENGTHS, _G_MAX_N, _G_MIN_N, _G_EOS_ID

    parser = argparse.ArgumentParser(description="Exact 13-gram normalized decontamination audit (0 GPU-h).")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--ngram-size", type=int, default=13)
    parser.add_argument("--min-short-ngram", type=int, default=8)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--packs", nargs="+", default=["cooldown", "branch_a", "branch_b"], choices=["cooldown", "branch_a", "branch_b"])
    parser.add_argument("--max-docs-per-shard", type=int, default=None, help="Optional cap for quick smoke test.")
    parser.add_argument("--output-json", type=Path, default=Path("logs/decontamination_audit.json"))
    args = parser.parse_args()

    t_all = time.perf_counter()
    print(f"=== 13-Gram Normalized Decontamination Audit (workers={args.workers}, n={args.ngram_size}) ===", flush=True)

    from transformers import AutoTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _G_TOKENIZER = AutoTokenizer.from_pretrained(args.model_id)
    _G_EOS_ID = int(getattr(_G_TOKENIZER, "eos_token_id", 151643) or 151643)

    t_idx = time.perf_counter()
    benches = load_all_benchmark_items()
    word_to_id, gram_index, item_total_grams, item_previews, bench_stats = build_ngram_index(
        benches, ngram_size=args.ngram_size, min_short_ngram=args.min_short_ngram
    )
    _G_WORD_TO_ID = word_to_id
    _G_GRAM_INDEX = gram_index
    _G_ITEM_TOTAL_GRAMS = item_total_grams
    _G_ITEM_PREVIEWS = item_previews
    _G_GRAM_LENGTHS = tuple(sorted(gram_index.keys()))
    _G_MAX_N = args.ngram_size
    _G_MIN_N = min(_G_GRAM_LENGTHS) if _G_GRAM_LENGTHS else args.ngram_size

    print(
        f"Indexed 8 benchmarks in {time.perf_counter() - t_idx:.1f}s: "
        f"bench_vocab={len(word_to_id):,} words, gram_lengths={_G_GRAM_LENGTHS}",
        flush=True,
    )
    for bname, st in bench_stats.items():
        print(f"  [Bench] {bname:<14}: {st}", flush=True)

    pack_defs: Dict[str, List[Tuple[Path, Optional[Path]]]] = {
        "cooldown": [(p, None) for p in sorted(Path("data/shards_scale").glob("cooldown_shard_*.bin"))],
        "branch_a": [
            (
                Path("data/sft_branch_a_chat_reasoning/sft_train_shard_0000.bin"),
                Path("data/sft_branch_a_chat_reasoning/sft_train_shard_0000.meta.json"),
            )
        ],
        "branch_b": [
            (
                Path("data/sft_branch_b_agentic_code/sft_train_shard_0000.bin"),
                Path("data/sft_branch_b_agentic_code/sft_train_shard_0000.meta.json"),
            )
        ],
    }

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ngram_size": args.ngram_size,
        "min_short_ngram": args.min_short_ngram,
        "benchmark_index_stats": bench_stats,
        "packs": {},
    }

    for pname in args.packs:
        print(f"\n--- Scanning pack: {pname} ---", flush=True)
        res = scan_pack(
            pname,
            pack_defs[pname],
            workers=args.workers,
            eos_id=_G_EOS_ID,
            max_docs_per_shard=args.max_docs_per_shard,
        )
        report["packs"][pname] = res
        print(
            f"  [Summary {pname}] docs={res['docs_scanned']:,}, toks={res['tokens_scanned']/1e6:.1f}M, "
            f"any_hit_docs={res['flagged_docs_any']}, strong_hit_docs={res['flagged_docs_strong']} "
            f"({res['flagged_docs_strong_pct']}%), elapsed={res['elapsed_sec']}s",
            flush=True,
        )
        for bname, bs in res["by_benchmark"].items():
            if bs["any_13gram_doc_hits"] > 0 or bs["strong_overlap_doc_hits"] > 0:
                print(
                    f"    -> {bname:<14}: any_docs={bs['any_13gram_doc_hits']} "
                    f"(items={bs['unique_test_items_any_hit']}), "
                    f"strong_docs={bs['strong_overlap_doc_hits']} "
                    f"(items={bs['unique_test_items_strong_hit']})",
                    flush=True,
                )

    report["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved decontamination audit -> {args.output_json} (total={report['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
