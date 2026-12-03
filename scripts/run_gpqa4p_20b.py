#!/usr/bin/env python3
"""Quick 4-perm GPQA-Diamond evaluator for 20B Flagship checkpoints (~1.5 min on 1x H100)."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / ".pydeps", _REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transformers import AutoTokenizer  # noqa: E402
from eval_benchmarks_qwen3 import UnifiedEvalBackend  # noqa: E402
from eval_credibility_suite import eval_gpqa_perm4_backend  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


def main() -> int:
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    _ = torch.empty(1, device=dev)
    print(f"GPU: {torch.cuda.get_device_name(dev)}", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    tok.padding_side = "left"

    ckpts = {
        "stage3b_20b_pre_rl": "checkpoints_scale_stage3_20b/stage3b_20b_unified_flagship.pt",
        "stage4_20b_grpo_best_ouro": "checkpoints_scale_stage4_20b/stage4_20b_flagship_grpo_best_ouro.pt",
        "stage4_20b_grpo_step100_ouro": "checkpoints_scale_stage4_20b/stage4_20b_flagship_grpo_ouro.pt",
    }
    gpqa_out = {}
    for k, p in ckpts.items():
        if not Path(p).exists():
            print(f"  [SKIP] missing {p}", flush=True)
            continue
        m, _ = load_stage_checkpoint_smart(
            Path(p),
            model_id="Qwen/Qwen3-0.6B-Base",
            device=dev,
            is_distributed=False,
            rank=0,
            use_fp8=False,
        )
        enable_csa2_indexers(m)
        m.config.csa2_mode = "sparse_fp4"
        m.config.num_loops = 3
        m.eval()
        be = UnifiedEvalBackend(m, tok, is_looped=True, device=dev)
        res = eval_gpqa_perm4_backend(be, batch_size=32)
        res.pop("_all_correct", None)
        gpqa_out[k] = res
        print(
            f"  [4p GPQA] {k}: mean={res['perm4_mean_acc']*100:.2f}% per_shift={res.get('per_shift_acc')}",
            flush=True,
        )
        del m, be
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path("logs/gpqa_4perm_20b_flagship.json")
    out_path.write_text(json.dumps(gpqa_out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
