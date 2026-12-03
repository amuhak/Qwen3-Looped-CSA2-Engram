#!/usr/bin/env python3
"""Surgical Exact Decontamination Scrubber (0 GPU-h, CPU-parallel, atomic in-place rewrite).

Removes genuine verbatim test-set leaks (against all 8 cached Phase 6 benchmarks)
from Cooldown (`data/shards_scale/cooldown_shard_*.bin`), Branch A
(`data/sft_branch_a_chat_reasoning/sft_train_shard_0000.*`), and Branch B
(`data/sft_branch_b_agentic_code/sft_train_shard_0000.*`) without touching
legitimate synthetic variants or generic boilerplate templates.

Safety guarantees:
  - Uses the exact same NFKC + lowercase + `[a-z0-9]+` 13-gram index as `audit_decontamination.py`.
  - Asserts `removed_docs < 2.0%` of each shard before committing (prevents accidental over-scrub).
  - Writes `.tmp` files and performs atomic `os.replace` across all synchronized SFT files:
      * `.bin` (`uint32` tokens)
      * `.loss_mask.bin` (`uint8` mask, exact length match)
      * `.meta.json` (`[offset, prompt_len, total_len]`)
      * `.doc_boundaries.json` (`[offset, total_len, prompt_len]`)
  - Supports `--verify-only` to re-scan scrubbed shards and assert `0` remaining verbatim leaks.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import audit_decontamination as audit  # noqa: E402

# Fork-shared read-only state for scrub workers
_G_ITEM_WORD_LENS: Dict[Tuple[str, int], int] = {}
_G_PACK_MODE: str = "sft"  # "sft" | "cooldown"


def _is_verbatim_leak(pack_mode: str, bname: str, item_idx: int, n_matched: int) -> Tuple[bool, float]:
    """Return `(should_drop, item_coverage)` using surgical verbatim-leak thresholds."""
    tot_g = max(1, audit._G_ITEM_TOTAL_GRAMS.get((bname, item_idx), 1))
    cov = n_matched / tot_g
    wlen = _G_ITEM_WORD_LENS.get((bname, item_idx), 0)

    if pack_mode == "sft":
        if bname == "ifeval":
            # Only drop full IFEval prompt leaks (not generic IF constraint suffixes on different prompts)
            return (wlen >= 13 and cov >= 0.85 and n_matched >= 2), cov
        if bname == "mmlu_redux" and wlen < 13:
            # Skip short generic MMLU question stems like "Which one of the following statements is correct?"
            return False, cov
        if wlen < 13:
            # Short exact prompt match (e.g., MBPP/395 12-word function prompt)
            return (bname in ("mbpp", "bfcl", "math500") and wlen >= 9 and cov >= 1.0), cov
        # Standard >=13-word test item: genuine verbatim overlap
        return (cov >= 0.55 and (n_matched >= 2 or cov >= 0.90)), cov
    else:
        # Cooldown: drop true verbatim test items while keeping OpenMathInstruct-2 different-number variants
        if bname == "mmlu_redux" and wlen < 13:
            return False, cov
        if wlen < 13:
            return (bname in ("mbpp", "math500") and wlen >= 10 and cov >= 1.0), cov
        return (cov >= 0.85 and (n_matched >= 2 or cov >= 0.95)), cov


def _worker_find_leaks(task: Tuple[int, List[Tuple[int, int, int]]]) -> Dict[str, Any]:
    chunk_id, spans = task
    assert audit._G_SHARD_PATH is not None
    arr = np.memmap(audit._G_SHARD_PATH, dtype=np.uint32, mode="r")

    flagged: List[Dict[str, Any]] = []
    hits_by_bench: Dict[str, int] = defaultdict(int)
    items_by_bench: Dict[str, set[int]] = defaultdict(set)

    decode_bs = 256
    for i in range(0, len(spans), decode_bs):
        sub = spans[i : i + decode_bs]
        tok_lists = [arr[start : start + length].tolist() for (_didx, start, length) in sub]
        texts = audit._G_TOKENIZER.batch_decode(tok_lists, skip_special_tokens=False)

        for (doc_idx, start, length), txt in zip(sub, texts):
            hits = audit._scan_text_against_index(txt)
            if not hits:
                continue
            best_drop: Optional[Tuple[str, int, int, float]] = None
            for (bname, item_idx), n_matched in hits.items():
                drop, cov = _is_verbatim_leak(_G_PACK_MODE, bname, item_idx, n_matched)
                if drop:
                    items_by_bench[bname].add(item_idx)
                    if best_drop is None or (cov, n_matched) > (best_drop[3], best_drop[2]):
                        best_drop = (bname, item_idx, n_matched, cov)
            if best_drop is not None:
                bname, item_idx, n_matched, cov = best_drop
                hits_by_bench[bname] += 1
                flagged.append(
                    {
                        "doc_idx": doc_idx,
                        "tok_start": start,
                        "tok_len": length,
                        "benchmark": bname,
                        "matched_ngrams": n_matched,
                        "item_coverage": round(cov, 4),
                        "bench_item": audit._G_ITEM_PREVIEWS.get((bname, item_idx), ""),
                        "doc_preview": txt[:200].replace("\n", " "),
                    }
                )

    return {
        "chunk_id": chunk_id,
        "flagged": flagged,
        "hits_by_bench": dict(hits_by_bench),
        "items_by_bench": {k: list(v) for k, v in items_by_bench.items()},
    }


def _find_flagged_docs(
    shard_bin: Path,
    spans: List[Tuple[int, int, int]],
    *,
    pack_mode: str,
    workers: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], Dict[str, set[int]]]:
    global _G_PACK_MODE
    _G_PACK_MODE = pack_mode
    audit._G_SHARD_PATH = str(shard_bin)

    n_chunks = max(1, min(len(spans), workers * 4))
    chunk_size = max(1, (len(spans) + n_chunks - 1) // n_chunks)
    tasks = [
        (ci, spans[ci * chunk_size : (ci + 1) * chunk_size])
        for ci in range(n_chunks)
        if spans[ci * chunk_size : (ci + 1) * chunk_size]
    ]

    if workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            results = pool.map(_worker_find_leaks, tasks)
    else:
        results = [_worker_find_leaks(t) for t in tasks]

    all_flagged: List[Dict[str, Any]] = []
    hits_by_bench: Dict[str, int] = defaultdict(int)
    items_by_bench: Dict[str, set[int]] = defaultdict(set)
    for r in results:
        all_flagged.extend(r["flagged"])
        for b, c in r["hits_by_bench"].items():
            hits_by_bench[b] += c
        for b, idxs in r["items_by_bench"].items():
            items_by_bench[b].update(idxs)
    all_flagged.sort(key=lambda x: x["doc_idx"])
    return all_flagged, dict(hits_by_bench), dict(items_by_bench)


def scrub_sft_pack(
    pack_name: str,
    shard_dir: Path,
    *,
    workers: int,
    verify_only: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bin_path = shard_dir / "sft_train_shard_0000.bin"
    mask_path = shard_dir / "sft_train_shard_0000.loss_mask.bin"
    meta_path = shard_dir / "sft_train_shard_0000.meta.json"
    bounds_path = shard_dir / "sft_train_shard_0000.doc_boundaries.json"

    meta_rows: List[List[int]] = json.loads(meta_path.read_text(encoding="utf-8"))
    spans = [(idx, int(r[0]), int(r[2])) for idx, r in enumerate(meta_rows) if int(r[2]) > 0]

    flagged, hits_by_bench, items_by_bench = _find_flagged_docs(
        bin_path, spans, pack_mode="sft", workers=workers
    )
    drop_indices = {f["doc_idx"] for f in flagged}
    orig_docs = len(meta_rows)
    orig_toks = sum(int(r[2]) for r in meta_rows)
    removed_toks = sum(int(meta_rows[i][2]) for i in drop_indices)

    rewritten = False
    new_docs = orig_docs
    new_toks = orig_toks
    if not verify_only and drop_indices:
        drop_frac = len(drop_indices) / max(1, orig_docs)
        assert drop_frac < 0.02, (
            f"Safety abort on {pack_name}: drop fraction {drop_frac:.4f} >= 2% ({len(drop_indices)}/{orig_docs})!"
        )
        tok_arr = np.memmap(bin_path, dtype=np.uint32, mode="r")
        mask_arr = np.memmap(mask_path, dtype=np.uint8, mode="r")
        assert tok_arr.shape[0] == mask_arr.shape[0], (
            f"Length mismatch: tokens={tok_arr.shape[0]} vs mask={mask_arr.shape[0]}"
        )

        bin_tmp = bin_path.with_name(bin_path.name + ".tmp")
        mask_tmp = mask_path.with_name(mask_path.name + ".tmp")
        meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
        bounds_tmp = bounds_path.with_name(bounds_path.name + ".tmp")

        new_meta: List[List[int]] = []
        new_bounds: List[List[int]] = []
        cur_off = 0
        tok_buf: List[np.ndarray] = []
        mask_buf: List[np.ndarray] = []
        buf_toks = 0

        with open(bin_tmp, "wb") as f_bin, open(mask_tmp, "wb") as f_mask:
            for idx, row in enumerate(meta_rows):
                if idx in drop_indices:
                    continue
                off, plen, tlen = int(row[0]), int(row[1]), int(row[2])
                tok_buf.append(np.asarray(tok_arr[off : off + tlen], dtype=np.uint32))
                mask_buf.append(np.asarray(mask_arr[off : off + tlen], dtype=np.uint8))
                buf_toks += tlen
                new_meta.append([cur_off, plen, tlen])
                new_bounds.append([cur_off, tlen, plen])
                cur_off += tlen
                if buf_toks >= 4_000_000:
                    np.concatenate(tok_buf).tofile(f_bin)
                    np.concatenate(mask_buf).tofile(f_mask)
                    tok_buf.clear()
                    mask_buf.clear()
                    buf_toks = 0
            if tok_buf:
                np.concatenate(tok_buf).tofile(f_bin)
                np.concatenate(mask_buf).tofile(f_mask)

        # Verify exact byte counts before atomic swap
        assert bin_tmp.stat().st_size == cur_off * 4, f"bin_tmp size mismatch: {bin_tmp.stat().st_size} vs {cur_off * 4}"
        assert mask_tmp.stat().st_size == cur_off, f"mask_tmp size mismatch: {mask_tmp.stat().st_size} vs {cur_off}"
        assert len(new_meta) == orig_docs - len(drop_indices)
        assert len(new_bounds) == len(new_meta)

        meta_tmp.write_text(json.dumps(new_meta, indent=2) + "\n", encoding="utf-8")
        bounds_tmp.write_text(json.dumps(new_bounds, indent=2) + "\n", encoding="utf-8")

        del tok_arr, mask_arr
        os.replace(bin_tmp, bin_path)
        os.replace(mask_tmp, mask_path)
        os.replace(meta_tmp, meta_path)
        os.replace(bounds_tmp, bounds_path)
        rewritten = True
        new_docs = len(new_meta)
        new_toks = cur_off

    return {
        "pack_name": pack_name,
        "verify_only": verify_only,
        "rewritten": rewritten,
        "orig_docs": orig_docs,
        "removed_docs": len(drop_indices),
        "remaining_docs": new_docs,
        "removed_doc_pct": round(100.0 * len(drop_indices) / max(1, orig_docs), 5),
        "orig_tokens": orig_toks,
        "removed_tokens": removed_toks,
        "remaining_tokens": new_toks,
        "removed_by_benchmark": hits_by_bench,
        "unique_items_removed_by_benchmark": {k: len(v) for k, v in items_by_bench.items()},
        "sample_removed_docs": flagged[:25],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def scrub_cooldown_pack(
    shard_paths: Sequence[Path],
    *,
    eos_id: int,
    workers: int,
    verify_only: bool,
    pack_name: str = "cooldown",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    orig_docs = 0
    removed_docs = 0
    orig_toks = 0
    removed_toks = 0
    remaining_toks = 0
    hits_by_bench: Dict[str, int] = defaultdict(int)
    items_by_bench: Dict[str, set[int]] = defaultdict(set)
    sample_removed: List[Dict[str, Any]] = []
    rewritten_shards: List[str] = []

    eos_arr = np.array([eos_id], dtype=np.uint32)

    for shard_bin in shard_paths:
        arr = np.memmap(shard_bin, dtype=np.uint32, mode="r")
        n_total = int(arr.shape[0])
        spans = audit.extract_doc_spans(shard_bin, None, eos_id)
        flagged, hb, ib = _find_flagged_docs(shard_bin, spans, pack_mode="cooldown", workers=workers)
        drop_indices = {f["doc_idx"] for f in flagged}

        orig_docs += len(spans)
        removed_docs += len(drop_indices)
        orig_toks += n_total
        for b, c in hb.items():
            hits_by_bench[b] += c
        for b, idxs in ib.items():
            items_by_bench[b].update(idxs)
        for f in flagged:
            if len(sample_removed) < 25:
                f["shard"] = shard_bin.name
                sample_removed.append(f)

        if not verify_only and drop_indices:
            drop_frac = len(drop_indices) / max(1, len(spans))
            assert drop_frac < 0.02, (
                f"Safety abort on {shard_bin.name}: drop fraction {drop_frac:.4f} >= 2% ({len(drop_indices)}/{len(spans)})!"
            )
            bin_tmp = shard_bin.with_name(shard_bin.name + ".tmp")
            tok_buf: List[np.ndarray] = []
            buf_len = 0
            written = 0
            with open(bin_tmp, "wb") as f_out:
                for didx, start, length in spans:
                    if didx in drop_indices:
                        continue
                    end = start + length
                    has_eos = end < n_total and int(arr[end]) == eos_id
                    slice_end = end + 1 if has_eos else end
                    seg = np.asarray(arr[start:slice_end], dtype=np.uint32)
                    tok_buf.append(seg)
                    buf_len += seg.shape[0]
                    written += seg.shape[0]
                    if not has_eos and end == n_total:
                        pass
                    if buf_len >= 8_000_000:
                        np.concatenate(tok_buf).tofile(f_out)
                        tok_buf.clear()
                        buf_len = 0
                if tok_buf:
                    np.concatenate(tok_buf).tofile(f_out)
            assert bin_tmp.stat().st_size == written * 4
            del arr
            os.replace(bin_tmp, shard_bin)
            rewritten_shards.append(shard_bin.name)
            removed_toks += n_total - written
            remaining_toks += written
        else:
            remaining_toks += n_total
            del arr

        print(
            f"  [{pack_name}] {shard_bin.name}: docs={len(spans):,}, removed={len(drop_indices)}",
            flush=True,
        )

    return {
        "pack_name": pack_name,
        "verify_only": verify_only,
        "rewritten_shards": rewritten_shards,
        "orig_docs": orig_docs,
        "removed_docs": removed_docs,
        "remaining_docs": orig_docs - removed_docs,
        "removed_doc_pct": round(100.0 * removed_docs / max(1, orig_docs), 5),
        "orig_tokens": orig_toks,
        "removed_tokens": removed_toks,
        "remaining_tokens": remaining_toks,
        "removed_by_benchmark": dict(hits_by_bench),
        "unique_items_removed_by_benchmark": {k: len(v) for k, v in items_by_bench.items()},
        "sample_removed_docs": sample_removed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    global _G_ITEM_WORD_LENS

    parser = argparse.ArgumentParser(description="Surgical verbatim-leak decontamination scrubber (0 GPU-h).")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument(
        "--packs",
        nargs="+",
        default=["branch_a", "branch_b", "cooldown"],
        choices=["branch_a", "branch_b", "cooldown", "scale_20b"],
    )
    parser.add_argument("--verify-only", action="store_true", help="Scan without rewriting and assert 0 verbatim leaks.")
    parser.add_argument("--output-json", type=Path, default=Path("logs/decontamination_scrub_report.json"))
    args = parser.parse_args()

    t_all = time.perf_counter()
    mode_lbl = "VERIFY-ONLY" if args.verify_only else "SCRUB"
    print(f"=== Surgical Decontamination [{mode_lbl}] (workers={args.workers}) ===", flush=True)

    from transformers import AutoTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    audit._G_TOKENIZER = AutoTokenizer.from_pretrained(args.model_id)
    audit._G_EOS_ID = int(getattr(audit._G_TOKENIZER, "eos_token_id", 151643) or 151643)

    benches = audit.load_all_benchmark_items()
    _G_ITEM_WORD_LENS = {
        (bname, idx): len(audit.normalize_words(text))
        for bname, items in benches.items()
        for idx, (_iid, text) in enumerate(items)
    }
    word_to_id, gram_index, item_total_grams, item_previews, bench_stats = audit.build_ngram_index(
        benches, ngram_size=13, min_short_ngram=8
    )
    audit._G_WORD_TO_ID = word_to_id
    audit._G_GRAM_INDEX = gram_index
    audit._G_ITEM_TOTAL_GRAMS = item_total_grams
    audit._G_ITEM_PREVIEWS = item_previews
    audit._G_GRAM_LENGTHS = tuple(sorted(gram_index.keys()))
    audit._G_MAX_N = 13
    audit._G_MIN_N = min(audit._G_GRAM_LENGTHS) if audit._G_GRAM_LENGTHS else 13

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode_lbl,
        "packs": {},
    }

    for pname in args.packs:
        print(f"\n--- [{mode_lbl}] Pack: {pname} ---", flush=True)
        if pname == "branch_a":
            res = scrub_sft_pack(
                "branch_a", Path("data/sft_branch_a_chat_reasoning"), workers=args.workers, verify_only=args.verify_only
            )
        elif pname == "branch_b":
            res = scrub_sft_pack(
                "branch_b", Path("data/sft_branch_b_agentic_code"), workers=args.workers, verify_only=args.verify_only
            )
        elif pname == "scale_20b":
            shards = sorted(Path("data/shards_scale_20b").glob("train_shard_*.bin"))
            if not shards:
                raise FileNotFoundError("No train_shard_*.bin found in data/shards_scale_20b")
            res = scrub_cooldown_pack(
                shards,
                eos_id=audit._G_EOS_ID,
                workers=args.workers,
                verify_only=args.verify_only,
                pack_name="scale_20b",
            )
        else:
            shards = sorted(Path("data/shards_scale").glob("cooldown_shard_*.bin"))
            res = scrub_cooldown_pack(
                shards, eos_id=audit._G_EOS_ID, workers=args.workers, verify_only=args.verify_only, pack_name="cooldown"
            )
        report["packs"][pname] = res
        print(
            f"  [{mode_lbl} {pname}] orig_docs={res['orig_docs']:,}, removed={res['removed_docs']:,} "
            f"({res['removed_doc_pct']}%), rem_toks={res['remaining_tokens']/1e6:.2f}M, "
            f"by_bench={res['removed_by_benchmark']}, elapsed={res['elapsed_sec']}s",
            flush=True,
        )
        if args.verify_only and res["removed_docs"] > 0:
            raise AssertionError(
                f"Post-scrub verification FAILED on {pname}: {res['removed_docs']} verbatim leaks still present!"
            )

    report["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    if not args.verify_only:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved scrub report -> {args.output_json} (total={report['total_elapsed_sec']}s)", flush=True)
    else:
        print(f"\nPOST_SCRUB_VERIFY_PASS: 0 verbatim leaks across {args.packs} ({report['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
