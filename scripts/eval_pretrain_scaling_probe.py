#!/usr/bin/env python3
"""Lightweight 1x H100 pretraining scaling probe for Stage-1 checkpoints (2B/4.75B/6B/10B/15B/20B).

Evaluates each checkpoint in dense mode on:
  1. Fixed val_shard_0000.bin slices: 524k tokens (4-GPU Stage 1 slice) and 1.05M tokens (8-GPU Stage 1 slice),
     reporting per-loop PPL [L_0, L_1, L_2], dL = L_2 - L_0, and weighted val_lm_ppl.
  2. Full MMLU-Redux (logprob 4-choice) at R=1 and R=3.
  3. Full 4-permutation GPQA-Diamond (logprob 4-choice) at R=1 and R=3.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / ".pydeps", _REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transformers import AutoTokenizer  # noqa: E402
from eval_benchmarks_qwen3 import UnifiedEvalBackend, eval_mmlu_redux  # noqa: E402
from eval_credibility_suite import eval_gpqa_perm4_backend  # noqa: E402
from looped_qwen3.data import DeterministicMemmapLoader  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


@torch.no_grad()
def eval_val_slices(
    model: torch.nn.Module,
    val_shard: Path,
    device: torch.device,
    seq_len: int = 4096,
    micro_batch: int = 2,
) -> Dict[str, Any]:
    """Evaluate first 524k (128 seqs) and 1.05M (256 seqs) tokens of val_shard in one pass."""
    loader = DeterministicMemmapLoader(
        [val_shard],
        micro_batch=micro_batch,
        seq_len=seq_len,
        rank=0,
        world_size=1,
        device=device,
        return_shifted_labels=False,
    )
    model.eval()
    num_loops = int(model.config.num_loops)
    sum_lm = {128: 0.0, 256: 0.0}
    sum_loops = {128: [0.0] * num_loops, 256: [0.0] * num_loops}
    counts = {128: 0, 256: 0}

    total_batches = 256 // micro_batch
    half_batches = 128 // micro_batch
    for step_idx in range(total_batches):
        input_ids, labels = loader.next_batch()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, labels=labels, num_loops=num_loops, return_logits=False)
        lm = float(out.lm_loss.detach().float().item())
        pl = [float(x.detach().float().item()) for x in out.per_loop_losses]
        for bucket, limit in ((128, half_batches), (256, total_batches)):
            if step_idx < limit:
                sum_lm[bucket] += lm
                for r in range(num_loops):
                    sum_loops[bucket][r] += pl[r]
                counts[bucket] += 1

    res: Dict[str, Any] = {}
    for bucket, tag in ((128, "val_524k"), (256, "val_1048k")):
        n = max(1, counts[bucket])
        mean_lm = sum_lm[bucket] / n
        mean_pl = [x / n for x in sum_loops[bucket]]
        res[tag] = {
            "val_lm_loss": round(mean_lm, 6),
            "val_lm_ppl": round(math.exp(min(mean_lm, 20.0)), 4),
            "per_loop_val_losses": [round(x, 6) for x in mean_pl],
            "per_loop_val_ppl": [round(math.exp(min(x, 20.0)), 4) for x in mean_pl],
            "delta_l_last_minus_l0": round(mean_pl[-1] - mean_pl[0], 6),
        }
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pretraining scaling probe (Val PPL + MMLU-Redux + 4p GPQA).")
    p.add_argument("--ckpts", nargs="+", required=True, help="Pairs label=path")
    p.add_argument("--val-shard", type=Path, default=Path("data/shards_scale/val_shard_0000.bin"))
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    _ = torch.empty(1, device=dev)
    print(f"GPU: {torch.cuda.get_device_name(dev)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.padding_side = "left"

    results: Dict[str, Any] = {}
    if args.out.exists():
        try:
            results = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    for spec in args.ckpts:
        label, path_str = spec.split("=", 1)
        ckpt_path = Path(path_str)
        if not ckpt_path.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt_path}", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"\n=== Probing {label} ({ckpt_path}) ===", flush=True)
        model, meta = load_stage_checkpoint_smart(
            ckpt_path,
            model_id=args.model_id,
            device=dev,
            is_distributed=False,
            rank=0,
            use_fp8=False,
        )
        model.config.csa2_mode = "dense"
        model.config.num_loops = 3
        model.eval()

        val_res = eval_val_slices(model, args.val_shard, dev)
        print(
            f"  [Val] 524k PPL={val_res['val_524k']['val_lm_ppl']:.4f} (dL={val_res['val_524k']['delta_l_last_minus_l0']:+.6f}) | "
            f"1.05M PPL={val_res['val_1048k']['val_lm_ppl']:.4f} (dL={val_res['val_1048k']['delta_l_last_minus_l0']:+.6f})",
            flush=True,
        )

        be = UnifiedEvalBackend(model, tok, is_looped=True, device=dev)
        mc_res: Dict[str, Any] = {}
        for r in (1, 3):
            model.config.num_loops = r
            mmlu = eval_mmlu_redux(be, batch_size=args.batch_size)
            gpqa4 = eval_gpqa_perm4_backend(be, batch_size=args.batch_size)
            gpqa4.pop("_all_correct", None)
            n_eval = int(mmlu.get("evaluated", mmlu.get("total", 0)))
            mc_res[f"R{r}"] = {
                "mmlu_redux_acc": round(float(mmlu["accuracy"]), 6),
                "mmlu_redux_correct": int(mmlu["correct"]),
                "mmlu_redux_evaluated": n_eval,
                "gpqa_perm4_mean_acc": round(float(gpqa4["perm4_mean_acc"]), 6),
                "gpqa_perm4_maj_acc": round(float(gpqa4.get("majority_vote_acc", 0.0)), 6),
                "gpqa_per_perm_acc": gpqa4.get("per_perm_acc"),
            }
            print(
                f"  [R={r}] MMLU-Redux={mmlu['accuracy']*100:.2f}% ({mmlu['correct']}/{n_eval}) | "
                f"GPQA-4p={gpqa4['perm4_mean_acc']*100:.2f}% (maj={gpqa4.get('majority_vote_acc',0.0)*100:.2f}%)",
                flush=True,
            )

        results[label] = {
            "ckpt": str(ckpt_path),
            "global_step": int(meta.get("global_step", -1)),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **val_res,
            **mc_res,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        del model, be
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nSaved scaling probe to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
