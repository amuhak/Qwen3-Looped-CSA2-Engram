#!/usr/bin/env python3
"""60-second diagnostic on pt_6b vs pt_10b vs pt_15b:
1. Plain-text (NO ChatML / NO <think>) MMLU-Redux (500-q stratified) & 4-perm GPQA at R=1 & R=3
2. ChatML-wrapped MMLU-Redux (500-q) & choice prediction histogram [A,B,C,D]
3. Depth-V2 parameter norms (LoRA A/B, loop_res_scale, loop_rms_norm, special-token embed norms)
"""

from __future__ import annotations

import collections
import gc
import json
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / ".pydeps", _REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from eval_benchmarks_qwen3 import UnifiedEvalBackend, _get_mc_choice_token_ids, _get_mmlu_redux_subjects, _format_mc_prompt  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


def load_mmlu_subset(tokenizer, max_n: int = 500):
    subjects = _get_mmlu_redux_subjects()
    asst_prefix, choice_ids = _get_mc_choice_token_ids(tokenizer)
    items = []
    for subj in subjects:
        ds = load_dataset("edinburgh-dawg/mmlu-redux-2.0", subj, split="test")
        for row in ds:
            et = row.get("error_type")
            choices = row.get("choices") or []
            if len(choices) != 4:
                continue
            if et in (None, "ok"):
                gold = int(row["answer"])
            elif et == "wrong_groundtruth" and row.get("correct_answer") is not None:
                raw_ca = str(row["correct_answer"]).strip().upper()
                gold = int(raw_ca) if raw_ca in ("0", "1", "2", "3") else ("A", "B", "C", "D").index(raw_ca) if raw_ca in ("A", "B", "C", "D") else -1
            else:
                continue
            if 0 <= gold <= 3:
                opts = "\n".join(f"{let}. {str(c).strip()}" for let, c in zip(("A", "B", "C", "D"), choices))
                plain_p = f"Question: {row['question'].strip()}\n{opts}\nAnswer:"
                chat_p = _format_mc_prompt(row["question"], choices, asst_prefix)
                items.append((plain_p, chat_p, gold))
    step = max(1, len(items) // max_n)
    return items[::step][:max_n], choice_ids


def param_health(model):
    lora_a, lora_b, res_vals, norm_diffs = [], [], [], []
    for n, p in model.named_parameters():
        if "loop_lora_a" in n or ".lora_a" in n:
            lora_a.append(float(p.detach().float().norm().item()))
        elif "loop_lora_b" in n or ".lora_b" in n:
            lora_b.append(float(p.detach().float().norm().item()))
        elif "loop_res_scale" in n:
            res_vals.extend([round(float(x), 4) for x in p.detach().float().flatten().tolist()])
    emb = model.embed_tokens.weight.detach().float()
    spec_norms = {tid: round(float(emb[tid].norm().item()), 4) for tid in (151643, 151644, 151645, 151667, 151668)}
    return {
        "lora_a_mean_norm": round(sum(lora_a) / max(1, len(lora_a)), 4) if lora_a else 0.0,
        "lora_b_mean_norm": round(sum(lora_b) / max(1, len(lora_b)), 4) if lora_b else 0.0,
        "lora_b_max_norm": round(max(lora_b), 4) if lora_b else 0.0,
        "res_scale_min_max": [min(res_vals), max(res_vals)] if res_vals else [],
        "special_embed_norms": spec_norms,
    }


def main():
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    _ = torch.empty(1, device=dev)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    tok.padding_side = "left"
    items, choice_ids = load_mmlu_subset(tok, max_n=600)
    plain_prompts = [x[0] for x in items]
    chat_prompts = [x[1] for x in items]
    golds = [x[2] for x in items]

    ckpts = [
        ("pt_6b", "checkpoints_scale_stage1/stage1_scale_r3_engram.pt"),
        ("pt_10b", "checkpoints_scale_stage1_20b/stage1_20b_depth_v2_step10172.pt"),
        ("pt_15b", "checkpoints_scale_stage1_20b/stage1_20b_depth_v2_step22888.pt"),
    ]
    out = {}
    for label, path in ckpts:
        m, _ = load_stage_checkpoint_smart(Path(path), model_id="Qwen/Qwen3-0.6B-Base", device=dev, is_distributed=False, rank=0, use_fp8=False)
        m.config.csa2_mode = "dense"
        m.eval()
        ph = param_health(m)
        be = UnifiedEvalBackend(m, tok, is_looped=True, device=dev)
        entry = {"param_health": ph}
        for r in (1, 3):
            m.config.num_loops = r
            pp = be.score_mc_choices(plain_prompts, choice_ids, batch_size=32, desc=f"{label}-plain-R{r}")
            cp = be.score_mc_choices(chat_prompts, choice_ids, batch_size=32, desc=f"{label}-chat-R{r}")
            p_acc = sum(int(a == b) for a, b in zip(pp, golds)) / len(golds)
            c_acc = sum(int(a == b) for a, b in zip(cp, golds)) / len(golds)
            entry[f"R{r}"] = {
                "plain_mmlu_600": round(p_acc, 4),
                "plain_pred_hist": dict(sorted(collections.Counter(pp).items())),
                "chat_mmlu_600": round(c_acc, 4),
                "chat_pred_hist": dict(sorted(collections.Counter(cp).items())),
            }
            print(
                f"[{label} R={r}] PLAIN={p_acc*100:.2f}% hist={entry[f'R{r}']['plain_pred_hist']} | "
                f"CHATML={c_acc*100:.2f}% hist={entry[f'R{r}']['chat_pred_hist']}",
                flush=True,
            )
        print(f"[{label} HEALTH] {ph}", flush=True)
        out[label] = entry
        del m, be
        gc.collect()
        torch.cuda.empty_cache()

    Path("logs/diag_15b_plain_vs_chatml.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
