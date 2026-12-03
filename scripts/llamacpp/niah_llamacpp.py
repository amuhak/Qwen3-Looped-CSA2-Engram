#!/usr/bin/env python3
"""Multi-depth passkey NIAH on a llama.cpp `qwen3looped` GGUF, with the exact prompts of
train_stage2_csa2.evaluate_niah (same filler, needle, suffix, passkey formula and depths).

  python scripts/llamacpp/niah_llamacpp.py --gguf ../llama.cpp/models-looped/qwen3looped-bf16.gguf
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    "Clouds drift slowly over quiet valleys while rivers wind toward distant coastlines.\n"
)
SUFFIX = "\nQuestion: What is the secret passkey? The secret passkey is:"


def build_prompt(tok, seq_len: int, d_idx: int, depth: float) -> tuple[list[int], str]:
    filler = tok.encode(FILLER, add_special_tokens=False)
    suffix = tok.encode(SUFFIX, add_special_tokens=False)
    passkey = f"{10000 + ((seq_len * 31 + d_idx * 1777) % 89999)}"
    needle = tok.encode(f"\nRemember this secret passkey: {passkey}. The secret passkey is {passkey}.\n",
                        add_special_tokens=False)

    def tile(n: int) -> list[int]:
        return (filler * ((n + len(filler) - 1) // len(filler)))[:n] if n > 0 else []

    budget = seq_len - len(needle) - len(suffix)
    prefix_len = min(budget, max(0, int(round(depth * seq_len)) - len(needle) // 2))
    toks = tile(prefix_len) + needle + tile(budget - prefix_len) + suffix
    assert len(toks) == seq_len
    return toks, passkey


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tool", default=str(REPO_ROOT.parent / "llama.cpp/build-cuda/bin/llama-qwen3looped-parity.exe"))
    ap.add_argument("--lengths", nargs="+", type=int, default=[8192, 16384])
    ap.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--cache", default="f16", help="KV cache type: f16 | q8_0 | q4_0")
    ap.add_argument("--fa", type=int, default=1)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok_dir = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))[0]
    tok = AutoTokenizer.from_pretrained(tok_dir)

    results = []
    with tempfile.TemporaryDirectory() as td:
        for seq_len in args.lengths:
            for d_idx, depth in enumerate(args.depths):
                toks, passkey = build_prompt(tok, seq_len, d_idx, depth)
                tf = os.path.join(td, "t.i32")
                np.asarray(toks, dtype=np.int32).tofile(tf)
                prefix = os.path.join(td, "o")
                cmd = [args.tool, args.gguf, tf, str(len(toks)), prefix, "8", "99", "512", str(args.fa), args.cache, "1"]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise SystemExit(proc.stderr[-3000:])
                gen = np.fromfile(prefix + ".gen.i32", dtype=np.int32).tolist()
                text = tok.decode(gen, skip_special_tokens=True)
                m = re.search(r"\d+", text)
                digits = m.group(0) if m else ""
                ok = digits == passkey or passkey in text
                timing = next((ln for ln in proc.stderr.splitlines() if ln.startswith("prefill")), "")
                results.append({"seq_len": seq_len, "depth": depth, "passkey": passkey, "pred": digits, "exact": ok,
                                "timing": timing})
                print(f"L={seq_len} depth={depth:.1f} exact={ok} pred={digits or '-'} target={passkey} | {timing}", flush=True)

    summary = {
        str(L): sum(r["exact"] for r in results if r["seq_len"] == L) / max(1, sum(r["seq_len"] == L for r in results))
        for L in args.lengths
    }
    print(json.dumps({"cache": args.cache, "fa": args.fa, "accuracy": summary}))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"summary": summary, "results": results}, indent=2))


if __name__ == "__main__":
    main()
