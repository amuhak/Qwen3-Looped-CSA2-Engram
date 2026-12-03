#!/usr/bin/env python3
"""2-minute 1x H100 milestone probe for Gate 2 step-down checkpoints (17.5B / 20.0B).

Computes apples-to-apples against our 2B/4.75B/6B/10B/15B scaling curve:
1. val_524k & val_1048k PPL + per-loop losses + dL on data/shards_scale/val_shard_0000.bin
2. Plain-text MMLU-Redux (exact 600-q stratified subset) at R=1 & R=3 + pred histogram
3. Depth-V2 parameter health (lora_a/b norms, loop_res_scale min/max + per-loop breakdown, special-token norms)
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / ".pydeps", _REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transformers import AutoTokenizer  # noqa: E402
from diag_15b_plain_vs_chatml import load_mmlu_subset, param_health  # noqa: E402
from eval_benchmarks_qwen3 import UnifiedEvalBackend  # noqa: E402
from eval_pretrain_scaling_probe import eval_val_slices  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2-min milestone probe: val_524k/1048k + plain_mmlu_600 + param_health.")
    p.add_argument("--ckpts", nargs="+", required=True, help="Pairs label=path")
    p.add_argument("--val-shard", type=Path, default=Path("data/shards_scale/val_shard_0000.bin"))
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    _ = torch.empty(1, device=dev)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.padding_side = "left"
    items, choice_ids = load_mmlu_subset(tok, max_n=600)
    plain_prompts = [x[0] for x in items]
    golds = [x[2] for x in items]

    report = {}
    for spec in args.ckpts:
        label, path_str = spec.split("=", 1)
        t0 = time.perf_counter()
        m, meta = load_stage_checkpoint_smart(
            Path(path_str),
            model_id=args.model_id,
            device=dev,
            is_distributed=False,
            rank=0,
            use_fp8=False,
        )
        m.config.csa2_mode = "dense"
        m.eval()

        ph = param_health(m)
        val_res = eval_val_slices(m, args.val_shard, dev, seq_len=4096, micro_batch=2)
        be = UnifiedEvalBackend(m, tok, is_looped=True, device=dev)

        mmlu_res = {}
        for r in (1, 3):
            m.config.num_loops = r
            pp = be.score_mc_choices(plain_prompts, choice_ids, batch_size=32, desc=f"{label}-plain-R{r}")
            acc = sum(int(a == b) for a, b in zip(pp, golds)) / len(golds)
            mmlu_res[f"R{r}"] = {
                "plain_mmlu_600": round(acc, 4),
                "plain_pred_hist": dict(sorted(collections.Counter(pp).items())),
            }

        elapsed = round(time.perf_counter() - t0, 1)
        entry = {
            "ckpt": path_str,
            "global_step": meta.get("global_step"),
            "elapsed_sec": elapsed,
            "val_524k": val_res["val_524k"],
            "val_1048k": val_res["val_1048k"],
            "plain_mmlu_600": mmlu_res,
            "plain_mmlu_r3_minus_r1": round(mmlu_res["R3"]["plain_mmlu_600"] - mmlu_res["R1"]["plain_mmlu_600"], 4),
            "param_health": ph,
        }
        print(
            f"[{label} step={entry['global_step']} ({elapsed}s)] "
            f"val_524k={val_res['val_524k']['val_lm_ppl']} (dL={val_res['val_524k']['delta_l_last_minus_l0']:+.5f}) | "
            f"val_1048k={val_res['val_1048k']['val_lm_ppl']} (dL={val_res['val_1048k']['delta_l_last_minus_l0']:+.5f}) | "
            f"PlainMMLU R1={mmlu_res['R1']['plain_mmlu_600']*100:.2f}% -> R3={mmlu_res['R3']['plain_mmlu_600']*100:.2f}% "
            f"({entry['plain_mmlu_r3_minus_r1']*100:+.2f}%) | "
            f"lora_b mean/max={ph['lora_b_mean_norm']}/{ph['lora_b_max_norm']}",
            flush=True,
        )
        report[label] = entry
        del m, be
        gc.collect()
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved probe -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
