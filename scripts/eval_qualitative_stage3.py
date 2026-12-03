"""Milestone 5 Qualitative Generation & R=3 Fused Linear-CE + torch.compile Benchmark.

Part A: Qualitative generation under real packed Triton FP4 KV cache (`q_threshold=1.0` and `0.7`)
        on diverse STEM, Math, Code, and ChatML prompts from `checkpoints/stage3_final_fp4_sft.pt`.
Part B: Single-H200 throughput & peak VRAM benchmark (`B=4, L=4096 = 16,384 tok/step`, `R=3`) comparing:
        1. `bf16_materialized_baseline` (`use_fp8=False`, `return_logits=True`)
        2. `bf16_fused_linear_ce` (`use_fp8=False`, `return_logits=False`)
        3. `fp8_fused_linear_ce` (`use_fp8=True HYBRID`, `return_logits=False`)
        4. `fp8_fused_linear_ce_compiled` (`use_fp8=True HYBRID`, `return_logits=False`, `torch.compile`)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.data import DeterministicMemmapLoader, QWEN3_VOCAB_SIZE  # noqa: E402
from looped_qwen3.fp8 import configure_hopper_fp8_env  # noqa: E402
from train_stage3_fp4_and_sft import (  # noqa: E402
    _make_adamw,
    _packed_triton_fp4_kv_hooks,
    _resolve_fp8_enabled,
    load_stage_checkpoint_smart,
)

configure_hopper_fp8_env()


QUALITATIVE_PROMPTS: List[Tuple[str, str]] = [
    (
        "stem_completion",
        "In a transformer neural network, multi-head self-attention works by",
    ),
    (
        "math_reasoning",
        "Solve step by step: If a train travels at 60 mph for 2.5 hours, how far does it travel? Answer:",
    ),
    (
        "python_binary_search",
        "def binary_search(arr, target):\n    # Return the index of target in sorted list arr, or -1 if absent\n",
    ),
    (
        "chatml_greeting",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nHey, how are you doing today?<|im_end|>\n"
        "<|im_start|>assistant\n",
    ),
    (
        "chatml_math_think",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWhat is 17 * 24? Show your steps.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
    ),
]


def _compute_token_cdf_loops(exit_probs: Optional[torch.Tensor], q_threshold: float, default_loops: int) -> float:
    if exit_probs is None:
        return float(default_loops)
    cdf = exit_probs.cumsum(dim=-1)
    reached = cdf >= q_threshold
    has_reached = reached.any(dim=-1)
    first_idx = reached.float().argmax(dim=-1)
    last_idx = torch.full_like(first_idx, exit_probs.shape[-1] - 1)
    tok_loops = torch.where(has_reached, first_idx, last_idx) + 1
    return float(tok_loops.float().mean().item())


@torch.no_grad()
def run_qualitative_generation(
    *,
    checkpoint_path: Path,
    model_id: str,
    use_fp8: bool,
    fp4_group_size: int,
    max_new_tokens: int,
    device: torch.device,
    init_from_pretrained: bool = False,
    init_from_config: bool = False,
) -> Dict[str, Any]:
    """Generate greedy completions under real packed Triton FP4 KV at `q_threshold=1.0` and `0.7`."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    stop_token_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        stop_token_ids.add(int(tokenizer.eos_token_id))
    im_end_toks = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end_toks) == 1:
        stop_token_ids.add(int(im_end_toks[0]))

    model, ckpt_meta = load_stage_checkpoint_smart(
        checkpoint_path if checkpoint_path.exists() else None,
        model_id=model_id,
        device=device,
        is_distributed=False,
        rank=0,
        use_fp8=use_fp8,
        fp8_format="HYBRID",
        init_from_pretrained=init_from_pretrained,
        init_from_config=init_from_config,
    )
    model.config.csa2_mode = "sparse_fp4"
    model.config.csa2_fp4_group_size = fp4_group_size
    model.eval()

    results_by_threshold: Dict[str, Any] = {}
    try:
        for q_thresh in (1.0, 0.7):
            q_key = f"q_{q_thresh:.1f}"
            prompt_records: List[Dict[str, Any]] = []
            print(f"\n=== [Part A] Qualitative Generation (Triton Packed FP4 KV, q_threshold={q_thresh}) ===", flush=True)

            for name, prompt_text in QUALITATIVE_PROMPTS:
                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                cur_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

                # Step-0 parity check: fake_quant_ste (`sparse_fp4`) vs packed Triton FP4 KV hook
                ref_step0 = model(input_ids=cur_ids, labels=None, q_threshold=q_thresh)
                ref_logits0 = ref_step0.logits.detach().float() if ref_step0.logits is not None else None

                generated_ids: List[int] = []
                batch_loops_hist: List[int] = []
                token_cdf_loops_hist: List[float] = []
                step0_diff: Optional[float] = None
                stop_reason = "max_new_tokens"

                t0 = time.perf_counter()
                with _packed_triton_fp4_kv_hooks(model, group_size=fp4_group_size) as (_stats, reset_hooks):
                    for step_idx in range(max_new_tokens):
                        reset_hooks()
                        out = model(input_ids=cur_ids, labels=None, q_threshold=q_thresh)
                        assert out.logits is not None
                        if step_idx == 0 and ref_logits0 is not None:
                            step0_diff = float((ref_logits0 - out.logits.float()).abs().max().item())

                        batch_loops_hist.append(int(out.num_loops_executed))
                        token_cdf_loops_hist.append(
                            _compute_token_cdf_loops(out.exit_probs, q_thresh, int(out.num_loops_executed))
                        )

                        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
                        generated_ids.append(next_tok)
                        if next_tok in stop_token_ids:
                            stop_reason = "eos_or_im_end"
                            break
                        cur_ids = torch.cat(
                            [cur_ids, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=-1
                        )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                gen_sec = time.perf_counter() - t0

                gen_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
                avg_batch_loops = sum(batch_loops_hist) / max(1, len(batch_loops_hist))
                avg_cdf_loops = sum(token_cdf_loops_hist) / max(1, len(token_cdf_loops_hist))

                print(
                    f"  [{name}] tokens={len(generated_ids)} stop={stop_reason} "
                    f"avg_batch_loops={avg_batch_loops:.2f} avg_cdf_loops={avg_cdf_loops:.2f} "
                    f"step0_triton_diff={step0_diff} time={gen_sec:.2f}s\n"
                    f"    OUTPUT: {gen_text!r}",
                    flush=True,
                )
                prompt_records.append(
                    {
                        "name": name,
                        "prompt": prompt_text,
                        "prompt_tokens": len(prompt_ids),
                        "generated_tokens": len(generated_ids),
                        "stop_reason": stop_reason,
                        "avg_batch_loops_executed": round(avg_batch_loops, 4),
                        "avg_token_cdf_loops": round(avg_cdf_loops, 4),
                        "step0_max_abs_diff_vs_ste": round(step0_diff, 8) if step0_diff is not None else None,
                        "elapsed_sec": round(gen_sec, 3),
                        "generated_text": gen_text,
                    }
                )
            results_by_threshold[q_key] = prompt_records

        return {
            "checkpoint_source": ckpt_meta.get("source"),
            "fp8_enabled": bool(model.fp8_enabled),
            "csa2_mode": model.config.csa2_mode,
            "stop_token_ids": sorted(stop_token_ids),
            "results": results_by_threshold,
        }
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _prepare_bench_batches(
    shards_dir: Path,
    batch_size: int,
    seq_len: int,
    total_steps: int,
    device: torch.device,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], str]:
    val_bin = shards_dir / "val_shard_0000.bin"
    if val_bin.exists() and (val_bin.stat().st_size // 4) >= batch_size * seq_len:
        loader = DeterministicMemmapLoader(
            [val_bin], micro_batch=batch_size, seq_len=seq_len, rank=0, world_size=1, device=device
        )
        batches = [loader.next_batch() for _ in range(total_steps)]
        return batches, f"val_shard:{val_bin}"

    gen = torch.Generator(device="cpu").manual_seed(42)
    batches = []
    for _ in range(total_steps):
        x = torch.randint(0, QWEN3_VOCAB_SIZE, (batch_size, seq_len), generator=gen, dtype=torch.long).to(device)
        batches.append((x, x.clone()))
    return batches, "synthetic_fallback"


def _run_single_throughput_mode(
    mode_name: str,
    *,
    checkpoint_path: Path,
    model_id: str,
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    bench_warmup: int,
    bench_iters: int,
    use_fp8: bool,
    return_logits: bool,
    use_compile: bool,
    bench_csa2_mode: str,
    device: torch.device,
    init_from_pretrained: bool = False,
    init_from_config: bool = False,
) -> Dict[str, Any]:
    """Benchmark one training step configuration and return timing, tok/s, and peak VRAM."""
    model: Optional[Qwen3LoopedCSAEngram] = None
    opt: Optional[torch.optim.Optimizer] = None
    try:
        model, _ = load_stage_checkpoint_smart(
            checkpoint_path if checkpoint_path.exists() else None,
            model_id=model_id,
            device=device,
            is_distributed=False,
            rank=0,
            use_fp8=use_fp8,
            fp8_format="HYBRID",
            init_from_pretrained=init_from_pretrained,
            init_from_config=init_from_config,
        )
        model.config.csa2_mode = bench_csa2_mode
        model.train()

        if use_compile:
            for idx in range(len(model.core)):
                model.core[idx] = torch.compile(model.core[idx], fullgraph=False)  # type: ignore[assignment]

        opt = _make_adamw(list(model.named_parameters()), lr=1e-5, weight_decay=0.1, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        t0 = 0.0
        for step_idx, (x, y) in enumerate(batches):
            if step_idx == bench_warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            out = model(input_ids=x, labels=y, return_logits=return_logits)
            assert out.loss is not None
            if return_logits:
                assert out.logits is not None
            else:
                assert out.logits is None
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        step_ms = (elapsed / float(bench_iters)) * 1000.0
        tokens_per_step = batches[0][0].numel()
        toks_per_sec = float(tokens_per_step) / (step_ms / 1000.0)
        peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3) if device.type == "cuda" else 0.0

        return {
            "status": "ok",
            "mode": mode_name,
            "use_fp8": use_fp8,
            "return_logits": return_logits,
            "compiled_core": use_compile,
            "csa2_mode": bench_csa2_mode,
            "step_time_ms": round(step_ms, 3),
            "tokens_per_sec": round(toks_per_sec, 1),
            "peak_memory_gb": round(peak_gb, 3),
        }
    except Exception as exc:
        return {
            "status": "error",
            "mode": mode_name,
            "use_fp8": use_fp8,
            "return_logits": return_logits,
            "compiled_core": use_compile,
            "csa2_mode": bench_csa2_mode,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if opt is not None:
            del opt
        if model is not None:
            del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_throughput_benchmark(
    *,
    checkpoint_path: Path,
    model_id: str,
    shards_dir: Path,
    batch_size: int,
    seq_len: int,
    bench_warmup: int,
    bench_iters: int,
    bench_csa2_mode: str,
    can_use_fp8: bool,
    device: torch.device,
    init_from_pretrained: bool = False,
    init_from_config: bool = False,
) -> Dict[str, Any]:
    """Benchmark the 4 R=3 throughput & memory configurations on a single GPU."""
    total_steps = bench_warmup + bench_iters
    batches, data_source = _prepare_bench_batches(shards_dir, batch_size, seq_len, total_steps, device)

    configs: List[Tuple[str, bool, bool, bool]] = [
        ("bf16_materialized_baseline", False, True, False),
        ("bf16_fused_linear_ce", False, False, False),
    ]
    if can_use_fp8:
        configs.extend(
            [
                ("fp8_fused_linear_ce", True, False, False),
                ("fp8_fused_linear_ce_compiled", True, False, True),
            ]
        )

    print(
        f"\n=== [Part B] R=3 Throughput & Memory Benchmark "
        f"(B={batch_size}, L={seq_len}, tok/step={batch_size * seq_len:,}, "
        f"warmup={bench_warmup}, iters={bench_iters}, csa2_mode={bench_csa2_mode}, data={data_source}) ===",
        flush=True,
    )

    mode_results: Dict[str, Dict[str, Any]] = {}
    for name, use_fp8, ret_logits, do_compile in configs:
        res = _run_single_throughput_mode(
            name,
            checkpoint_path=checkpoint_path,
            model_id=model_id,
            batches=batches,
            bench_warmup=bench_warmup,
            bench_iters=bench_iters,
            use_fp8=use_fp8,
            return_logits=ret_logits,
            use_compile=do_compile,
            bench_csa2_mode=bench_csa2_mode,
            device=device,
            init_from_pretrained=init_from_pretrained,
            init_from_config=init_from_config,
        )
        mode_results[name] = res

    mat_tps = mode_results.get("bf16_materialized_baseline", {}).get("tokens_per_sec")
    fused_tps = mode_results.get("bf16_fused_linear_ce", {}).get("tokens_per_sec")
    for name, res in mode_results.items():
        if res.get("status") == "ok":
            tps = float(res["tokens_per_sec"])
            if fused_tps:
                res["speedup_vs_bf16_fused"] = round(tps / float(fused_tps), 4)
            if mat_tps:
                res["speedup_vs_materialized"] = round(tps / float(mat_tps), 4)
        print(f"  [{name}] {res}", flush=True)

    return {
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "tokens_per_step": int(batch_size * seq_len),
        "bench_warmup": int(bench_warmup),
        "bench_iters": int(bench_iters),
        "bench_csa2_mode": bench_csa2_mode,
        "data_source": data_source,
        "modes": mode_results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3 Qualitative Generation + R=3 Fused Linear-CE & torch.compile Benchmark."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/stage3_final_fp4_sft.pt"))
    parser.add_argument("--model-id", type=str, default=os.environ.get("QWEN3_MODEL_ID", "Qwen/Qwen3-0.6B-Base"))
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument(
        "--output-json", type=Path, default=Path("logs/milestone5_qualitative_and_throughput.json")
    )
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bench-warmup", type=int, default=3)
    parser.add_argument("--bench-iters", type=int, default=10)
    parser.add_argument("--bench-csa2-mode", type=str, default="dense", choices=["dense", "sparse", "sparse_fp4"])
    parser.add_argument("--fp4-group-size", type=int, default=16)
    parser.add_argument("--init-from-pretrained", action="store_true")
    parser.add_argument("--init-from-config", action="store_true")
    parser.add_argument("--skip-qualitative", action="store_true")
    parser.add_argument("--skip-throughput", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    can_use_fp8 = _resolve_fp8_enabled(None, device)

    print(
        f"=== Stage 3 Qualitative & R=3 Throughput Evaluation ===\n"
        f"  device={device}, gpu={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}, "
        f"te_fp8_available={can_use_fp8}, checkpoint={args.checkpoint}",
        flush=True,
    )

    qualitative_report: Dict[str, Any] = {"skipped": bool(args.skip_qualitative)}
    if not args.skip_qualitative:
        qualitative_report = run_qualitative_generation(
            checkpoint_path=args.checkpoint,
            model_id=args.model_id,
            use_fp8=can_use_fp8,
            fp4_group_size=args.fp4_group_size,
            max_new_tokens=args.max_new_tokens,
            device=device,
            init_from_pretrained=args.init_from_pretrained,
            init_from_config=args.init_from_config,
        )

    throughput_report: Dict[str, Any] = {"skipped": bool(args.skip_throughput)}
    if not args.skip_throughput:
        throughput_report = run_throughput_benchmark(
            checkpoint_path=args.checkpoint,
            model_id=args.model_id,
            shards_dir=args.shards_dir,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            bench_warmup=args.bench_warmup,
            bench_iters=args.bench_iters,
            bench_csa2_mode=args.bench_csa2_mode,
            can_use_fp8=can_use_fp8,
            device=device,
            init_from_pretrained=args.init_from_pretrained,
            init_from_config=args.init_from_config,
        )

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "te_fp8_available": can_use_fp8,
        "qualitative_generation": qualitative_report,
        "throughput_benchmark": throughput_report,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved qualitative & throughput report -> {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
