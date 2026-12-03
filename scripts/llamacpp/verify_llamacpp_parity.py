#!/usr/bin/env python3
"""Parity check: llama.cpp `qwen3looped` GGUF vs the PyTorch Qwen3LoopedCSAEngram reference.

The reference runs in FP32 with csa2_mode="sparse" (loop 0 writes K/V, loops 1..R-1 reuse it; identical to
"sparse_fp4" minus the FP4 fake-quant of the cache). For prompts of <= top_k tokens CSA2 keeps every cell, so the
comparison is dense; longer prompts exercise top-k + local-window selection.

  python scripts/llamacpp/verify_llamacpp_parity.py --gguf ../llama.cpp/models-looped/qwen3looped-bf16.gguf
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from looped_qwen3.config import Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.model import Qwen3LoopedCSAEngram  # noqa: E402

DEFAULT_PROMPT = (
    "<|im_start|>user\nWhat is 17 * 24? Explain your reasoning step by step, then double-check the answer."
    "<|im_end|>\n<|im_start|>assistant\n<think>\nLet me compute 17 * 24. 17 * 24 = 17 * 20 + 17 * 4 = 340 + 68"
)


def load_reference(ckpt_path: str, csa2_mode: str, device: str, top_k: int = 0) -> tuple[Qwen3LoopedCSAEngram, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    cfg = dict(ckpt["extra_meta"]["config"])
    cfg["csa2_mode"] = csa2_mode
    if top_k > 0:
        cfg["csa2_top_k"] = top_k
    for k, v in list(cfg.items()):
        if isinstance(v, list):
            cfg[k] = tuple(v)
    config = Qwen3LoopedCSAEngramConfig(**cfg)
    model = Qwen3LoopedCSAEngram(config)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    model.tie_weights()
    return model.float().to(device).eval(), cfg


@torch.no_grad()
def reference_logits(model: Qwen3LoopedCSAEngram, ids: list[int], device: str) -> np.ndarray:
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model(x, num_loops=model.config.num_loops, q_threshold=1.0, return_logits=True)
    return out.logits[0].float().cpu().numpy()


@torch.no_grad()
def reference_greedy(model: Qwen3LoopedCSAEngram, ids: list[int], n_gen: int, device: str) -> list[int]:
    seq = list(ids)
    gen = []
    for _ in range(n_gen):
        logits = reference_logits(model, seq, device)
        nxt = int(np.argmax(logits[-1]))
        gen.append(nxt)
        seq.append(nxt)
    return gen


def compare(ref: np.ndarray, got: np.ndarray) -> dict:
    ref64, got64 = ref.astype(np.float64), got.astype(np.float64)
    cos = (ref64 * got64).sum(-1) / (np.linalg.norm(ref64, axis=-1) * np.linalg.norm(got64, axis=-1))
    top1 = (ref.argmax(-1) == got.argmax(-1))
    lp_ref = ref64 - np.log(np.exp(ref64 - ref64.max(-1, keepdims=True)).sum(-1, keepdims=True)) - ref64.max(-1, keepdims=True)
    lp_got = got64 - np.log(np.exp(got64 - got64.max(-1, keepdims=True)).sum(-1, keepdims=True)) - got64.max(-1, keepdims=True)
    kl = (np.exp(lp_ref) * (lp_ref - lp_got)).sum(-1)
    return {
        "min_cos": float(cos.min()),
        "max_abs_diff": float(np.abs(ref - got).max()),
        "top1_match": float(top1.mean()),
        "max_kl": float(kl.max()),
        "mean_kl": float(kl.mean()),
        "worst_pos": [int(i) + 1 for i in np.argsort(-kl)[:6]],
        "worst_kl": [round(float(x), 4) for x in np.sort(kl)[::-1][:6]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "checkpoints/stage4_20b_flagship_grpo_best_ouro.pt"))
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tool", default=str(REPO_ROOT.parent / "llama.cpp/build-cuda/bin/llama-qwen3looped-parity.exe"))
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--prompt-file", default=None, help="read the prompt from a file (long-context CSA2 tests)")
    ap.add_argument("--max-tokens", type=int, default=0, help="truncate the prompt to this many tokens")
    ap.add_argument("--n-prefill", type=int, default=-16, help="tokens in the first batch (<0: all but |n|)")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--csa2-mode", default="sparse", choices=["sparse", "sparse_fp4", "dense"])
    ap.add_argument("--tool-args", default="99 512 0 f16", help="ngl n_ubatch fa cache")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ref-top-k", type=int, default=0, help="override the reference CSA2 top_k (sanity checks)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoTokenizer

    tok_dir = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))[0]
    tok = AutoTokenizer.from_pretrained(tok_dir)
    text = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt
    ids = tok.encode(text, add_special_tokens=False)
    if args.max_tokens > 0:
        ids = ids[: args.max_tokens]
    n_prefill = args.n_prefill if args.n_prefill > 0 else max(1, len(ids) + args.n_prefill)

    with tempfile.TemporaryDirectory() as td:
        tok_file = os.path.join(td, "tokens.i32")
        np.asarray(ids, dtype=np.int32).tofile(tok_file)
        prefix = os.path.join(td, "out")
        cmd = [args.tool, args.gguf, tok_file, str(n_prefill), prefix, str(args.n_gen), *args.tool_args.split()]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr[-4000:])
            raise SystemExit(f"llama.cpp tool failed ({proc.returncode})")
        timing = [line for line in proc.stderr.splitlines() if line.startswith("prefill")]
        got = np.fromfile(prefix + ".logits.f32", dtype=np.float32).reshape(len(ids), -1)
        got_gen = np.fromfile(prefix + ".gen.i32", dtype=np.int32).tolist()

    model, _ = load_reference(args.checkpoint, args.csa2_mode, device, args.ref_top_k)
    ref = reference_logits(model, ids, device)
    ref_gen = reference_greedy(model, ids, args.n_gen, device) if args.n_gen > 0 else []

    res = {
        "n_tokens": len(ids),
        "n_prefill": n_prefill,
        "csa2_mode_ref": args.csa2_mode,
        "tool_args": args.tool_args,
        # position 0 (no context, attention-sink activations) is reported apart: it is never sampled in chat use
        "prefill": compare(ref[1:n_prefill], got[1:n_prefill]),
        "pos0_kl": compare(ref[:1], got[:1])["max_kl"],
        "incremental": compare(ref[n_prefill:], got[n_prefill:]) if n_prefill < len(ids) else None,
        "greedy_match": sum(a == b for a, b in zip(ref_gen, got_gen)) / max(1, len(ref_gen)),
        "greedy_first_divergence": next((i for i, (a, b) in enumerate(zip(ref_gen, got_gen)) if a != b), None),
        "llama_timing": timing[0] if timing else None,
        "ref_text": tok.decode(ref_gen),
        "llama_text": tok.decode(got_gen),
    }
    div = res["greedy_first_divergence"]
    if div is not None:
        # the reference's own preference between the two picks at the divergence: ~0 means a near-tie
        lg = reference_logits(model, ids + ref_gen[:div], device)[-1]
        res["divergence_ref_margin"] = float(lg[ref_gen[div]] - lg[got_gen[div]])
        res["divergence_ref_top1_minus_top2"] = float(np.sort(lg)[-1] - np.sort(lg)[-2])
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
