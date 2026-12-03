#!/usr/bin/env python3
"""Quick 1x H100 utility (~2 min):
1. 4-perm GPQA-Diamond for Track E, Step 2B, and Step 1 GRPO-Best -> logs/gpqa_4perm_gate1_and_step1.json
2. 10-step Gate-2 Depth-V2 Compiled BF16 + cut_ce (b4_ga6) H100 80GB VRAM & throughput check -> logs/gate2_h100_b4ga6_bench.json
"""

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
from verify_gate2_readiness import _bench_one_config  # noqa: E402


def main() -> int:
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    _ = torch.empty(1, device=dev)  # initialize CUDA context cleanly
    print(f"GPU: {torch.cuda.get_device_name(dev)}", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    tok.padding_side = "left"
    ckpts = {
        "track_e_jointkl": "checkpoints_scale_stage3/stage3b_depth_v2_jointkl_chat_reasoning.pt",
        "step2b_lockv": "checkpoints_scale_stage3/stage3b_depth_v21_lockv_chat_reasoning.pt",
        "step1_grpo_best_ouro": "checkpoints_scale_stage4/stage4_depth_v2_grpo_best_ouro_calibrated.pt",
    }
    gpqa_out = {}
    for k, p in ckpts.items():
        m, _ = load_stage_checkpoint_smart(
            Path(p), model_id="Qwen/Qwen3-0.6B-Base", device=dev, is_distributed=False, rank=0, use_fp8=False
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
            f"  [4p GPQA] {k}: mean={res['perm4_mean_acc']*100:.2f}% per_perm={res.get('per_perm_acc')}",
            flush=True,
        )
        del m, be
        gc.collect()
        torch.cuda.empty_cache()

    Path("logs/gpqa_4perm_gate1_and_step1.json").write_text(json.dumps(gpqa_out, indent=2) + "\n", encoding="utf-8")
    print("Saved logs/gpqa_4perm_gate1_and_step1.json", flush=True)

    bench = _bench_one_config(
        name="h100_bf16_compiled_b4_ga6",
        ckpt_path=Path("checkpoints_scale_stage1/stage1_scale_r3_engram.pt"),
        model_id="Qwen/Qwen3-0.6B-Base",
        shard_path=Path("data/shards_scale_20b/train_shard_0000.bin"),
        use_fp8=False,
        compile_core=True,
        micro_batch=4,
        grad_accum=6,
        seq_len=4096,
        warmup_steps=3,
        measure_steps=10,
        device=dev,
    )
    Path("logs/gate2_h100_b4ga6_bench.json").write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
    print("Saved logs/gate2_h100_b4ga6_bench.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
