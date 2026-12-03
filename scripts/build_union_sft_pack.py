#!/usr/bin/env python3
"""Build a clean, interleaved, 100%-decontaminated Union SFT (`A U B`) shard pack on CPU (0 GPU-h).

Combines the already-scrubbed, already-tokenized `data/sft_branch_a_chat_reasoning` and
`data/sft_branch_b_agentic_code` shards document-by-document (interleaving A and B docs uniformly
with a fixed seed) into `data/sft_union_ab/` in the exact format expected by `PackedMultiTurnChatSFTLoader`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _load_docs(shard_dir: Path, prefix: str) -> List[Tuple[np.ndarray, np.ndarray, int, str]]:
    """Load `(tokens_uint32, loss_mask_uint8, prompt_len, source)` for every document in `shard_dir`."""
    docs: List[Tuple[np.ndarray, np.ndarray, int, str]] = []
    bin_files = sorted(shard_dir.glob(f"{prefix}_shard_*.bin"))
    for bf in bin_files:
        if bf.name.endswith(".loss_mask.bin"):
            continue
        mf = bf.with_suffix(".meta.json")
        lmf = bf.with_suffix(".loss_mask.bin")
        toks = np.memmap(bf, dtype=np.uint32, mode="r")
        lmask = np.memmap(lmf, dtype=np.uint8, mode="r")
        meta = json.loads(mf.read_text(encoding="utf-8"))
        # Meta format is list of [start_offset, prompt_len, doc_len]
        doc_entries = meta if isinstance(meta, list) else (meta.get("documents") or meta.get("docs") or [])
        for entry in doc_entries:
            if isinstance(entry, dict):
                off = int(entry["offset"])
                plen = int(entry.get("prompt_len", 0))
                length = int(entry["length"])
            else:
                off = int(entry[0])
                plen = int(entry[1])
                length = int(entry[2])
            docs.append((np.array(toks[off : off + length], dtype=np.uint32), np.array(lmask[off : off + length], dtype=np.uint8), plen, shard_dir.name))
    return docs


def _write_pack(
    docs: List[Tuple[np.ndarray, np.ndarray, int, str]],
    out_dir: Path,
    prefix: str,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_toks = sum(int(d[0].shape[0]) for d in docs)
    all_toks = np.empty((total_toks,), dtype=np.uint32)
    all_mask = np.empty((total_toks,), dtype=np.uint8)
    meta_docs: List[List[int]] = []

    cursor = 0
    sup_toks = 0
    for t_arr, m_arr, plen, _src in docs:
        n = int(t_arr.shape[0])
        all_toks[cursor : cursor + n] = t_arr
        all_mask[cursor : cursor + n] = m_arr
        meta_docs.append([cursor, int(plen), n])
        sup_toks += int(m_arr.sum())
        cursor += n

    bin_path = out_dir / f"{prefix}_shard_0000.bin"
    lm_path = out_dir / f"{prefix}_shard_0000.loss_mask.bin"
    meta_path = out_dir / f"{prefix}_shard_0000.meta.json"
    all_toks.tofile(bin_path)
    all_mask.tofile(lm_path)
    meta_path.write_text(json.dumps(meta_docs) + "\n", encoding="utf-8")
    return {
        "num_documents": len(meta_docs),
        "total_tokens": total_toks,
        "supervised_tokens": sup_toks,
        "supervised_fraction": round(sup_toks / max(1, total_toks), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build interleaved Union SFT (Branch A U Branch B) pack.")
    parser.add_argument("--dir-a", type=Path, default=Path("data/sft_branch_a_chat_reasoning"))
    parser.add_argument("--dir-b", type=Path, default=Path("data/sft_branch_b_agentic_code"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft_union_ab"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)

    summary: Dict[str, Any] = {}
    for split in ("sft_train", "sft_val"):
        docs_a = _load_docs(args.dir_a, split)
        docs_b = _load_docs(args.dir_b, split)
        combined = docs_a + docs_b
        rng.shuffle(combined)
        info = _write_pack(combined, args.out_dir, split)
        info["docs_from_a"] = len(docs_a)
        info["docs_from_b"] = len(docs_b)
        summary[split] = info
        print(f"[{split}] A={len(docs_a)} + B={len(docs_b)} -> {info}", flush=True)

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (args.out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Union SFT (A U B) pack -> {args.out_dir} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
