#!/usr/bin/env python3
"""Offline post-training SFT data packer for 70/30 Reasoning + Multi-Turn Chat blend.

Produces uint32 token shards, uint8 per-token loss masks, `.meta.json` (PackedSFTLoader-compatible),
`.doc_boundaries.json`, and `manifest.json` using verbatim Qwen3 native ChatML + `<think>` tokens
(zero vocabulary resizing).

Also provides `PackedMultiTurnChatSFTLoader` yielding `(input_ids, labels, position_ids, attention_mask)`
with multi-turn per-token `-100` masking, cross-document first-token `-100` masking, per-document
`position_ids` resets, and 4D document-boundary causal isolation masks.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from looped_qwen3.data import PackedMultiTurnChatSFTLoader  # noqa: E402,F401


QWEN3_MODEL_ID = "Qwen/Qwen3-0.6B-Base"
QWEN3_VOCAB_SIZE = 151936
QWEN3_EOS_TOKEN_ID = 151643
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

REQUIRED_CHATML_TOKENS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
)

_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)


def _atomic_write_bytes(path: Path, arr: np.ndarray, dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    contiguous = np.ascontiguousarray(arr, dtype=dtype)
    with open(tmp_path, "wb") as f:
        contiguous.tofile(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def verify_qwen3_chatml_vocab(tokenizer: Any) -> Dict[str, int]:
    """Verify Qwen3 native ChatML + <think> tokens exist in vocab with zero resizing."""
    token_ids: Dict[str, int] = {}
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for tok in REQUIRED_CHATML_TOKENS:
        encoded = tokenizer.encode(tok, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(
                f"Expected token {tok!r} to encode to a single token ID without vocab resizing, "
                f"got {encoded}."
            )
        tid = int(encoded[0])
        if unk_id is not None and tid == int(unk_id):
            raise ValueError(f"Token {tok!r} mapped to unk_token_id ({unk_id}).")
        token_ids[tok] = tid

    eos_id = int(getattr(tokenizer, "eos_token_id", QWEN3_EOS_TOKEN_ID) or QWEN3_EOS_TOKEN_ID)
    token_ids["eos_token_id"] = eos_id
    return token_ids


def _extract_think_and_content(text: str, explicit_reasoning: Optional[str] = None) -> Tuple[str, str]:
    """Split optional `<think>...</think>` block cleanly without double-wrapping."""
    if explicit_reasoning is not None and len(explicit_reasoning.strip()) > 0:
        # Strip accidental <think> wrapper if both explicit reasoning and tags appear
        m = _THINK_BLOCK_RE.match(text)
        clean_content = m.group(2).strip() if m is not None else text.strip()
        return explicit_reasoning.strip(), clean_content

    m = _THINK_BLOCK_RE.match(text)
    if m is not None:
        return m.group(1).strip(), m.group(2).strip()
    return "", text.strip()


def _format_assistant_body(content: str, reasoning: str = "") -> str:
    """Format assistant response with Qwen3 `<think>...</think>` and trailing `<|im_end|>`."""
    clean_reasoning = reasoning.strip()
    clean_content = content.strip()
    if clean_reasoning:
        return f"<think>\n{clean_reasoning}\n</think>\n\n{clean_content}<|im_end|>"
    return f"<think>\n\n</think>\n\n{clean_content}<|im_end|>"


def build_turn_segments(
    messages: Sequence[Dict[str, str]],
    default_system: str = DEFAULT_SYSTEM_PROMPT,
) -> List[Tuple[str, int]]:
    """Convert normalized conversation messages into `(text_segment, loss_mask_bit)` pairs.

    - `system`, every `user` turn, and every `<|im_start|>assistant\\n` header get `loss_mask = 0`.
    - `<think>...</think>`, assistant `content`, and trailing `<|im_end|>` get `loss_mask = 1`.
    - Inter-turn `\\n` after `<|im_end|>` before the next turn gets `loss_mask = 0`.
    """
    if not messages:
        return []

    norm_msgs: List[Dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "bot", "model"):
            role = "assistant"
        elif role == "system":
            role = "system"
        else:
            continue
        content = str(msg.get("content", ""))
        reasoning = msg.get("reasoning_content")
        norm_msgs.append(
            {
                "role": role,
                "content": content,
                "reasoning_content": "" if reasoning is None else str(reasoning),
            }
        )

    while norm_msgs and norm_msgs[-1]["role"] != "assistant":
        norm_msgs.pop()

    if not norm_msgs or not any(m["role"] == "user" for m in norm_msgs) or not any(m["role"] == "assistant" for m in norm_msgs):
        return []

    segments: List[Tuple[str, int]] = []
    has_system = norm_msgs[0]["role"] == "system"
    if not has_system and default_system:
        segments.append((f"<|im_start|>system\n{default_system}<|im_end|>\n", 0))

    n_msgs = len(norm_msgs)
    for idx, msg in enumerate(norm_msgs):
        role = msg["role"]
        content = msg["content"]
        is_last = idx == (n_msgs - 1)

        if role == "system":
            segments.append((f"<|im_start|>system\n{content}<|im_end|>\n", 0))
        elif role == "user":
            segments.append((f"<|im_start|>user\n{content}<|im_end|>\n", 0))
        elif role == "assistant":
            reasoning, body = _extract_think_and_content(content, msg.get("reasoning_content"))
            segments.append(("<|im_start|>assistant\n", 0))
            segments.append((_format_assistant_body(body, reasoning=reasoning), 1))
            if not is_last:
                segments.append(("\n", 0))

    return segments


def tokenize_segments(
    segments: Sequence[Tuple[str, int]],
    tokenizer: Any,
    vocab_limit: int = QWEN3_VOCAB_SIZE,
) -> Tuple[List[int], List[int], int]:
    """Tokenize `(text_segment, mask_bit)` pairs into exact `(token_ids, loss_mask, first_prompt_len)`."""
    all_ids: List[int] = []
    all_mask: List[int] = []
    first_prompt_len: Optional[int] = None

    for seg_text, mask_bit in segments:
        if not seg_text:
            continue
        ids = tokenizer.encode(seg_text, add_special_tokens=False)
        if not ids:
            continue
        for tid in ids:
            if tid < 0 or tid >= vocab_limit:
                raise ValueError(f"Token ID {tid} out of range [0, {vocab_limit}).")
        if mask_bit == 1 and first_prompt_len is None:
            first_prompt_len = len(all_ids)
        all_ids.extend(int(t) for t in ids)
        all_mask.extend([int(mask_bit)] * len(ids))

    if first_prompt_len is None:
        first_prompt_len = len(all_ids)

    return all_ids, all_mask, first_prompt_len


def _parse_beam_reasoning_row(row: Dict[str, Any], min_correct_mode: str) -> Optional[List[Dict[str, str]]]:
    """Validate and extract a verified reasoning conversation from `ProCreations/Beam-Reasoning-Traces`."""
    n_correct = row.get("n_correct")
    n_samples = row.get("n_samples")
    if min_correct_mode == "exact":
        if n_correct is None or n_samples is None:
            return None
        if int(n_samples) <= 0 or int(n_correct) != int(n_samples):
            return None
    elif min_correct_mode == "any":
        if n_correct is not None and int(n_correct) <= 0:
            return None
    else:
        raise ValueError(f"Unsupported min_correct_mode: {min_correct_mode!r}")

    # Direct messages list if present
    raw_msgs = row.get("messages") or row.get("conversations")
    if isinstance(raw_msgs, list) and raw_msgs:
        parsed: List[Dict[str, str]] = []
        has_reasoning = False
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role") or m.get("from") or ""
            content = m.get("content") if m.get("content") is not None else m.get("value", "")
            rc = m.get("reasoning_content") or m.get("reasoning") or m.get("thought") or ""
            rc_str = str(rc).strip()
            c_str = str(content)
            if rc_str or _THINK_BLOCK_RE.match(c_str) is not None:
                has_reasoning = True
            parsed.append({"role": str(role), "content": c_str, "reasoning_content": str(rc)})
        if any(m["role"].lower() in ("assistant", "gpt") for m in parsed) and (has_reasoning or min_correct_mode != "exact"):
            return parsed
        return None

    # Flat prompt + reasoning + answer fields
    user_text = None
    for key in ("problem", "question", "prompt", "instruction", "user", "input", "query"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            user_text = val.strip()
            break

    reasoning_text = None
    for key in ("reasoning_content", "reasoning", "thought", "thinking", "cot", "trace"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            reasoning_text = val.strip()
            break

    answer_text = None
    for key in ("solution", "answer", "response", "output", "content", "final_answer", "completion"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            answer_text = val.strip()
            break

    if not user_text or not answer_text:
        return None
    if reasoning_text is None:
        extracted_r, extracted_a = _extract_think_and_content(answer_text)
        reasoning_text = extracted_r
        answer_text = extracted_a
    if not reasoning_text:
        return None

    return [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": answer_text, "reasoning_content": reasoning_text},
    ]


def _parse_chat_row(row: Dict[str, Any], *, strip_reasoning: bool = False) -> Optional[List[Dict[str, str]]]:
    """Extract normalized multi-turn chat messages from Nemotron-Post-Training-Dataset-v2 or smoltalk."""
    raw_msgs = row.get("messages") or row.get("conversations") or row.get("conversation")
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except Exception:
            raw_msgs = None

    if isinstance(raw_msgs, list) and raw_msgs:
        parsed: List[Dict[str, str]] = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role") or m.get("from") or ""
            content = m.get("content") if m.get("content") is not None else m.get("value", "")
            content_str = str(content)
            rc = "" if strip_reasoning else (m.get("reasoning_content") or m.get("reasoning") or "")
            if strip_reasoning:
                _, content_str = _extract_think_and_content(content_str)
            if not content_str.strip():
                continue
            parsed.append({"role": str(role), "content": content_str, "reasoning_content": str(rc)})
        while parsed and parsed[-1]["role"].lower() not in ("assistant", "gpt", "model", "bot"):
            parsed.pop()
        has_user = any(m["role"].lower() in ("user", "human") for m in parsed)
        has_asst = bool(parsed) and parsed[-1]["role"].lower() in ("assistant", "gpt", "model", "bot")
        if has_user and has_asst:
            return parsed
        return None

    # Fallback single-turn prompt/response schema
    user_text = row.get("prompt") or row.get("input") or row.get("question")
    asst_text = row.get("response") or row.get("output") or row.get("completion")
    if isinstance(user_text, str) and isinstance(asst_text, str) and user_text.strip() and asst_text.strip():
        clean_asst = _extract_think_and_content(asst_text.strip())[1] if strip_reasoning else asst_text.strip()
        if not clean_asst:
            return None
        return [
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "content": clean_asst, "reasoning_content": ""},
        ]
    return None


def _interleave_two_pools(
    reasoning_docs: List[Tuple[List[int], List[int], int, str]],
    chat_docs: List[Tuple[List[int], List[int], int, str]],
    seed: int,
) -> List[Tuple[List[int], List[int], int, str]]:
    """Deterministically shuffle and smoothly interleave reasoning & chat documents."""
    rng = random.Random(seed)
    r_list = list(reasoning_docs)
    c_list = list(chat_docs)
    rng.shuffle(r_list)
    rng.shuffle(c_list)

    pools = [p for p in (r_list, c_list) if p]
    if not pools:
        return []

    heap: List[Tuple[float, int, int]] = []
    for p_idx, pool in enumerate(pools):
        heapq.heappush(heap, ((0.0 + p_idx / len(pools)) / len(pool), p_idx, 0))

    out: List[Tuple[List[int], List[int], int, str]] = []
    while heap:
        _, p_idx, d_idx = heapq.heappop(heap)
        pool = pools[p_idx]
        out.append(pool[d_idx])
        nxt = d_idx + 1
        if nxt < len(pool):
            heapq.heappush(heap, ((nxt + p_idx / len(pools)) / len(pool), p_idx, nxt))
    return out


def _write_sft_split(
    docs: Sequence[Tuple[List[int], List[int], int, str]],
    shards_dir: Path,
    split_prefix: str,
) -> Dict[str, Any]:
    """Write `uint32` token shard, `uint8` loss mask shard, `.meta.json`, and `.doc_boundaries.json`."""
    bin_name = f"{split_prefix}_shard_0000.bin"
    mask_name = f"{split_prefix}_shard_0000.loss_mask.bin"
    meta_name = f"{split_prefix}_shard_0000.meta.json"
    bounds_name = f"{split_prefix}_shard_0000.doc_boundaries.json"

    total_tokens = sum(len(ids) for ids, _, _, _ in docs)
    tok_arr = np.empty(total_tokens, dtype="<u4")
    mask_arr = np.empty(total_tokens, dtype=np.uint8)
    meta_records: List[List[int]] = []
    boundary_records: List[List[int]] = []

    cursor = 0
    supervised_tokens = 0
    source_counts = {"reasoning": 0, "chat": 0}
    source_tokens = {"reasoning": 0, "chat": 0}

    for ids, lmask, first_prompt_len, src_tag in docs:
        n = len(ids)
        tok_arr[cursor : cursor + n] = ids
        mask_arr[cursor : cursor + n] = lmask
        meta_records.append([cursor, int(first_prompt_len), n])
        boundary_records.append([cursor, n, int(first_prompt_len)])
        sup = int(sum(lmask))
        supervised_tokens += sup
        source_counts[src_tag] = source_counts.get(src_tag, 0) + 1
        source_tokens[src_tag] = source_tokens.get(src_tag, 0) + n
        cursor += n

    _atomic_write_bytes(shards_dir / bin_name, tok_arr, dtype="<u4")
    _atomic_write_bytes(shards_dir / mask_name, mask_arr, dtype="uint8")
    _atomic_write_json(shards_dir / meta_name, meta_records)
    _atomic_write_json(shards_dir / bounds_name, boundary_records)

    lengths = [len(ids) for ids, _, _, _ in docs]
    len_arr = np.asarray(lengths, dtype=np.int64) if lengths else np.asarray([0], dtype=np.int64)
    length_stats = {
        "min": int(len_arr.min()),
        "p50": int(np.percentile(len_arr, 50)),
        "p90": int(np.percentile(len_arr, 90)),
        "p95": int(np.percentile(len_arr, 95)),
        "p99": int(np.percentile(len_arr, 99)),
        "max": int(len_arr.max()),
        "mean": round(float(len_arr.mean()), 2),
    }

    return {
        "filename": bin_name,
        "loss_mask_filename": mask_name,
        "meta_filename": meta_name,
        "doc_boundaries_filename": bounds_name,
        "num_tokens": int(total_tokens),
        "num_docs": int(len(docs)),
        "supervised_tokens": int(supervised_tokens),
        "masked_tokens": int(total_tokens - supervised_tokens),
        "supervised_ratio": float(supervised_tokens / max(total_tokens, 1)),
        "source_doc_counts": source_counts,
        "source_token_counts": source_tokens,
        "doc_length_stats": length_stats,
    }


def _select_blended_pools(
    reasoning_docs: List[Tuple[List[int], List[int], int, str]],
    chat_docs: List[Tuple[List[int], List[int], int, str]],
    reasoning_ratio: float,
    max_examples: Optional[int],
) -> Tuple[List[Tuple[List[int], List[int], int, str]], List[Tuple[List[int], List[int], int, str]]]:
    """Cap pools cleanly to honor `reasoning_ratio` without duplicating examples."""
    if not (0.0 < reasoning_ratio < 1.0):
        raise ValueError(f"reasoning_ratio must be in (0, 1), got {reasoning_ratio}")
    if not reasoning_docs or not chat_docs:
        raise ValueError(
            f"Both reasoning ({len(reasoning_docs)}) and chat ({len(chat_docs)}) pools must be non-empty."
        )

    max_total_by_r = int(len(reasoning_docs) / reasoning_ratio)
    max_total_by_c = int(len(chat_docs) / (1.0 - reasoning_ratio))
    target_total = min(max_total_by_r, max_total_by_c)
    if max_examples is not None and max_examples > 0:
        target_total = min(target_total, int(max_examples))

    n_r = max(1, min(len(reasoning_docs), int(round(target_total * reasoning_ratio))))
    n_c = max(1, min(len(chat_docs), target_total - n_r))
    return reasoning_docs[:n_r], chat_docs[:n_c]


def _iter_general_chat_rows(
    chat_dataset: str,
    chat_split: str,
    chat_fallback_dataset: str,
    seed: int,
) -> Tuple[str, str, Any]:
    """Return `(used_dataset, used_split, iterator)` preferring general conversational subsets."""
    from datasets import load_dataset

    try:
        c_ds = load_dataset(chat_dataset, split=chat_split, streaming=True)
        c_iter = iter(c_ds)
        first_row = next(c_iter)

        def _gen():
            yield first_row
            yield from c_iter

        return chat_dataset, chat_split, _gen()
    except Exception as exc:
        print(
            f"[pack_chat_reasoning_sft] Warning: failed to stream {chat_dataset} ({chat_split}): {exc}. "
            f"Falling back to {chat_fallback_dataset} general multi-turn chat configs."
        )

    smoltalk_configs = (
        "everyday-conversations",
        "systemchats-30k",
        "smol-magpie-ultra",
        "smol-summarize",
        "smol-rewrite",
    )
    active_iters: List[Tuple[str, Any]] = []
    if chat_fallback_dataset == "HuggingFaceTB/smoltalk":
        for cfg in smoltalk_configs:
            try:
                ds_cfg = load_dataset(chat_fallback_dataset, cfg, split="train", streaming=True)
                it = iter(ds_cfg)
                row0 = next(it)

                def _make_gen(first, rest):
                    yield first
                    yield from rest

                active_iters.append((cfg, _make_gen(row0, it)))
            except Exception as sub_exc:
                print(f"[pack_chat_reasoning_sft] Skipping smoltalk/{cfg}: {sub_exc}")

    if active_iters:
        rng = random.Random(seed)
        used_cfgs = ",".join(n for n, _ in active_iters)

        def _round_robin_smoltalk():
            pools = list(active_iters)
            while pools:
                # Emit everyday-conversations slightly more eagerly so casual greetings stay well represented
                next_pools = []
                for name, it in pools:
                    count = 2 if name == "everyday-conversations" else 1
                    exhausted = False
                    for _ in range(count):
                        try:
                            yield next(it)
                        except StopIteration:
                            exhausted = True
                            break
                    if not exhausted:
                        next_pools.append((name, it))
                pools = next_pools
                rng.shuffle(pools)

        return f"{chat_fallback_dataset}[{used_cfgs}]", "train", _round_robin_smoltalk()

    c_ds = load_dataset(chat_fallback_dataset, "all", split="train", streaming=True)
    return chat_fallback_dataset, "train", iter(c_ds)


def pack_chat_reasoning_sft(
    output_dir: str | Path,
    tokenizer_name: str = QWEN3_MODEL_ID,
    reasoning_dataset: str = "ProCreations/Beam-Reasoning-Traces",
    reasoning_config: Optional[str] = None,
    reasoning_split: str = "train",
    min_correct_mode: str = "exact",
    chat_dataset: str = "nvidia/Nemotron-Post-Training-Dataset-v2",
    chat_split: str = "chat",
    chat_fallback_dataset: str = "HuggingFaceTB/smoltalk",
    reasoning_ratio: float = 0.70,
    max_doc_len: int = 8192,
    max_examples: Optional[int] = None,
    val_fraction: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Download, filter, ChatML-format, mask, and pack the 70/30 reasoning + multi-turn chat SFT blend."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    special_ids = verify_qwen3_chatml_vocab(tokenizer)
    im_end_id = special_ids["<|im_end|>"]

    if reasoning_config is None and reasoning_dataset == "ProCreations/Beam-Reasoning-Traces":
        reasoning_config = "sft"

    # 1. Load & filter reasoning traces
    if reasoning_config:
        r_ds = load_dataset(reasoning_dataset, reasoning_config, split=reasoning_split, streaming=True)
    else:
        r_ds = load_dataset(reasoning_dataset, split=reasoning_split, streaming=True)
    r_raw_count = 0
    r_filtered_count = 0
    r_dropped_len = 0
    r_docs: List[Tuple[List[int], List[int], int, str]] = []
    # Cap streaming scan conservatively if max_examples is requested
    r_scan_cap = None if max_examples is None else max(int(max_examples * reasoning_ratio * 2.0), 5000)

    for row in r_ds:
        r_raw_count += 1
        msgs = _parse_beam_reasoning_row(row, min_correct_mode=min_correct_mode)
        if msgs is None:
            continue
        r_filtered_count += 1
        segs = build_turn_segments(msgs)
        if not segs:
            continue
        ids, lmask, prompt_len = tokenize_segments(segs, tokenizer)
        if len(ids) > max_doc_len:
            r_dropped_len += 1
            continue
        assert ids[-1] == im_end_id and lmask[-1] == 1, "Assistant <|im_end|> must remain supervised"
        r_docs.append((ids, lmask, prompt_len, "reasoning"))
        if r_scan_cap is not None and len(r_docs) >= r_scan_cap:
            break

    # 2. Load multi-turn chat dataset (with clean general chat fallback & empty <think>\n\n</think>\n)
    used_chat_dataset, used_chat_split, chat_row_iter = _iter_general_chat_rows(
        chat_dataset=chat_dataset,
        chat_split=chat_split,
        chat_fallback_dataset=chat_fallback_dataset,
        seed=seed,
    )
    strip_chat_reasoning = used_chat_dataset != chat_dataset

    c_raw_count = 0
    c_parsed_count = 0
    c_dropped_len = 0
    c_docs: List[Tuple[List[int], List[int], int, str]] = []
    target_c_needed = int(len(r_docs) * (1.0 - reasoning_ratio) / reasoning_ratio) + 1500
    if max_examples is not None:
        target_c_needed = min(target_c_needed, max(int(max_examples * (1.0 - reasoning_ratio) * 2.0), 2000))

    for row in chat_row_iter:
        c_raw_count += 1
        msgs = _parse_chat_row(row, strip_reasoning=strip_chat_reasoning)
        if msgs is None:
            continue
        c_parsed_count += 1
        segs = build_turn_segments(msgs)
        if not segs:
            continue
        ids, lmask, prompt_len = tokenize_segments(segs, tokenizer)
        if len(ids) > max_doc_len:
            c_dropped_len += 1
            continue
        assert ids[-1] == im_end_id and lmask[-1] == 1, "Chat assistant <|im_end|> must remain supervised"
        c_docs.append((ids, lmask, prompt_len, "chat"))
        if len(c_docs) >= target_c_needed:
            break

    return _finalize_packed_sft(
        output_dir=out_path,
        r_docs=r_docs,
        c_docs=c_docs,
        reasoning_ratio=reasoning_ratio,
        max_examples=max_examples,
        val_fraction=val_fraction,
        seed=seed,
        meta_info={
            "tokenizer": tokenizer_name,
            "special_tokens": special_ids,
            "vocab_resized": False,
            "reasoning_dataset": reasoning_dataset,
            "reasoning_config": reasoning_config,
            "reasoning_split": reasoning_split,
            "min_correct_mode": min_correct_mode,
            "chat_dataset": used_chat_dataset,
            "chat_split": used_chat_split,
            "chat_empty_think_enforced": bool(strip_chat_reasoning),
            "max_doc_len": int(max_doc_len),
            "untruncated_over_max_doc_len_dropped": True,
            "reasoning_raw_scanned": r_raw_count,
            "reasoning_verified_kept": r_filtered_count,
            "reasoning_dropped_over_max_len": r_dropped_len,
            "chat_raw_scanned": c_raw_count,
            "chat_parsed_kept": c_parsed_count,
            "chat_dropped_over_max_len": c_dropped_len,
        },
    )


def _finalize_packed_sft(
    output_dir: Path,
    r_docs: List[Tuple[List[int], List[int], int, str]],
    c_docs: List[Tuple[List[int], List[int], int, str]],
    reasoning_ratio: float,
    max_examples: Optional[int],
    val_fraction: float,
    seed: int,
    meta_info: Dict[str, Any],
) -> Dict[str, Any]:
    r_sel, c_sel = _select_blended_pools(r_docs, c_docs, reasoning_ratio=reasoning_ratio, max_examples=max_examples)
    blended = _interleave_two_pools(r_sel, c_sel, seed=seed)
    if len(blended) < 2:
        raise ValueError(f"Expected >= 2 blended documents, got {len(blended)}.")

    n_val = max(1, int(round(len(blended) * val_fraction)))
    if n_val >= len(blended):
        n_val = 1
    val_docs = blended[:n_val]
    train_docs = blended[n_val:]

    train_meta = _write_sft_split(train_docs, output_dir, "sft_train")
    val_meta = _write_sft_split(val_docs, output_dir, "sft_val")

    manifest: Dict[str, Any] = {
        **meta_info,
        "dtype": "uint32",
        "loss_mask_dtype": "uint8",
        "vocab_size_limit": QWEN3_VOCAB_SIZE,
        "reasoning_ratio_target": float(reasoning_ratio),
        "val_fraction": float(val_fraction),
        "seed": int(seed),
        "blend_counts": {
            "reasoning_selected": len(r_sel),
            "chat_selected": len(c_sel),
            "total_selected": len(blended),
            "actual_reasoning_doc_ratio": float(len(r_sel) / len(blended)),
            "train_docs": len(train_docs),
            "val_docs": len(val_docs),
        },
        "sft_train_shards": [train_meta],
        "sft_val_shards": [val_meta],
        "total_sft_train_tokens": train_meta["num_tokens"],
        "total_sft_val_tokens": val_meta["num_tokens"],
    }
    _atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


class _OfflineMockQwen3Tokenizer:
    """Deterministic offline mock tokenizer preserving exact Qwen3 special token IDs."""

    eos_token_id = QWEN3_EOS_TOKEN_ID
    unk_token_id = None

    _SPECIALS = {
        "<|endoftext|>": 151643,
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "<think>": 151667,
        "</think>": 151668,
    }
    _SPLIT_RE = re.compile(r"(<\|endoftext\|>|<\|im_start\|>|<\|im_end\|>|<think>|</think>)")

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        out: List[int] = []
        for chunk in self._SPLIT_RE.split(text):
            if not chunk:
                continue
            if chunk in self._SPECIALS:
                out.append(self._SPECIALS[chunk])
            else:
                # Encode bytes deterministically into safe non-special vocab range [256, 150000)
                for piece in re.findall(r"\S+|\s+", chunk):
                    if len(piece) == 1 and ord(piece) < 256:
                        out.append(1000 + ord(piece))
                    else:
                        h = 2000 + (sum((i + 1) * ord(ch) for i, ch in enumerate(piece)) % 140000)
                        out.append(h)
        return out


def _load_tokenizer_for_self_test(tokenizer_name: str) -> Tuple[Any, str]:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        return tok, f"hf_local({tokenizer_name})"
    except Exception:
        return _OfflineMockQwen3Tokenizer(), "offline_mock_qwen3"


def run_synthetic_self_test() -> None:
    """Verify ChatML + <think> masking, <max_doc_len drop, multi-turn masking, and 4D loader locally."""
    print("[pack_chat_reasoning_sft] Running synthetic self-test...")
    tokenizer, tok_kind = _load_tokenizer_for_self_test(QWEN3_MODEL_ID)
    special_ids = verify_qwen3_chatml_vocab(tokenizer)
    im_start_id = special_ids["<|im_start|>"]
    im_end_id = special_ids["<|im_end|>"]
    think_id = special_ids["<think>"]
    think_end_id = special_ids["</think>"]
    print(f"  Tokenizer: {tok_kind} | special_ids={special_ids}")

    # 1. Verify verified vs unverified Beam-Reasoning-Traces filtering
    raw_reasoning_rows = [
        {
            "problem": "Compute 17 * 23.",
            "reasoning_content": "17 * 20 = 340 and 17 * 3 = 51, so 340 + 51 = 391.",
            "solution": "391",
            "n_correct": 4,
            "n_samples": 4,
        },
        {
            "problem": "Unverified sample should be dropped in exact mode.",
            "reasoning_content": "Guessing.",
            "solution": "0",
            "n_correct": 2,
            "n_samples": 4,
        },
        {
            "problem": "Compute 12 + 30.",
            "reasoning_content": "12 + 30 = 42.",
            "solution": "42",
            "n_correct": 8,
            "n_samples": 8,
        },
        {
            "problem": "Too long trace " + ("word " * 400),
            "reasoning_content": "Long reasoning " + ("step " * 400),
            "solution": "done",
            "n_correct": 4,
            "n_samples": 4,
        },
    ]

    max_doc_len = 256
    r_docs: List[Tuple[List[int], List[int], int, str]] = []
    dropped_over = 0
    for row in raw_reasoning_rows:
        msgs = _parse_beam_reasoning_row(row, min_correct_mode="exact")
        if msgs is None:
            continue
        segs = build_turn_segments(msgs)
        ids, lmask, prompt_len = tokenize_segments(segs, tokenizer)
        # Verify segment tokenization matches full string tokenization
        full_text = "".join(s for s, _ in segs)
        assert ids == tokenizer.encode(full_text, add_special_tokens=False), (
            "Segment-level tokenization diverged from full-document encoding!"
        )
        if len(ids) > max_doc_len:
            dropped_over += 1
            continue
        r_docs.append((ids, lmask, prompt_len, "reasoning"))

    assert len(r_docs) == 2 and dropped_over == 1, (
        f"Expected 2 kept reasoning docs and 1 dropped_over_len, got kept={len(r_docs)}, dropped={dropped_over}"
    )

    # Check exact single-turn reasoning masking
    r0_ids, r0_mask, r0_prompt_len, _ = r_docs[0]
    assert r0_ids[r0_prompt_len] == think_id, "Supervised span must begin at <think>"
    assert all(m == 0 for m in r0_mask[:r0_prompt_len]), "System, user, and assistant header must be masked (0)"
    assert r0_ids[-1] == im_end_id and r0_mask[-1] == 1, "Trailing <|im_end|> must be supervised (loss_mask == 1)"
    assert think_end_id in r0_ids[r0_prompt_len:]

    # 2. Verify multi-turn general chat masking across 2 user + 2 assistant turns
    chat_rows = [
        {
            "messages": [
                {"role": "user", "content": "Hello, who are you?"},
                {"role": "assistant", "content": "I am an AI assistant."},
                {"role": "user", "content": "Give one prime number."},
                {"role": "assistant", "content": "7"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Explain gravity briefly."},
                {"role": "assistant", "content": "Gravity attracts mass."},
            ]
        },
    ]
    c_docs: List[Tuple[List[int], List[int], int, str]] = []
    for row in chat_rows:
        msgs = _parse_chat_row(row)
        assert msgs is not None
        segs = build_turn_segments(msgs)
        ids, lmask, prompt_len = tokenize_segments(segs, tokenizer)
        assert len(ids) <= max_doc_len
        c_docs.append((ids, lmask, prompt_len, "chat"))

    # Inspect multi-turn doc 0: expect exactly two supervised spans (one per assistant turn),
    # each starting at <think> and ending at <|im_end|>, with the second user turn masked (0).
    mt_ids, mt_mask, _, _ = c_docs[0]
    supervised_runs: List[Tuple[int, int]] = []
    in_run = False
    run_start = 0
    for idx, bit in enumerate(mt_mask):
        if bit == 1 and not in_run:
            in_run = True
            run_start = idx
        elif bit == 0 and in_run:
            supervised_runs.append((run_start, idx))
            in_run = False
    if in_run:
        supervised_runs.append((run_start, len(mt_mask)))

    assert len(supervised_runs) == 2, f"Expected 2 supervised assistant runs in 2-turn chat, got {supervised_runs}"
    for s_idx, e_idx in supervised_runs:
        assert mt_ids[s_idx] == think_id, f"Assistant supervised run must start with <think>, got {mt_ids[s_idx]}"
        assert mt_ids[e_idx - 1] == im_end_id, (
            f"Assistant supervised run must end with <|im_end|>, got {mt_ids[e_idx - 1]}"
        )
    # Between run 0 and run 1, verify user turn 2 (<|im_start|>user...) has loss_mask == 0
    between_ids = mt_ids[supervised_runs[0][1] : supervised_runs[1][0]]
    between_mask = mt_mask[supervised_runs[0][1] : supervised_runs[1][0]]
    assert im_start_id in between_ids and im_end_id in between_ids
    assert all(m == 0 for m in between_mask), "Second user turn + assistant header must all have loss_mask == 0"

    # 2b. Verify trailing unanswered user turn is trimmed cleanly
    trailing_user_msgs = _parse_chat_row(
        {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "<think>hidden</think>Hello!"},
                {"role": "user", "content": "Unanswered follow-up"},
            ]
        },
        strip_reasoning=True,
    )
    assert trailing_user_msgs is not None and trailing_user_msgs[-1]["role"] == "assistant"
    tu_segs = build_turn_segments(trailing_user_msgs)
    tu_ids, tu_mask, _ = tokenize_segments(tu_segs, tokenizer)
    assert tu_ids[-1] == im_end_id and tu_mask[-1] == 1

    # 3. Write shards to temp dir and validate PackedMultiTurnChatSFTLoader
    # Duplicate pools slightly to produce >= 4 blended docs across train and val
    r_pool = r_docs * 4
    c_pool = c_docs * 2
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        manifest = _finalize_packed_sft(
            output_dir=out_dir,
            r_docs=r_pool,
            c_docs=c_pool,
            reasoning_ratio=0.70,
            max_examples=None,
            val_fraction=0.20,
            seed=42,
            meta_info={
                "tokenizer": QWEN3_MODEL_ID,
                "special_tokens": special_ids,
                "max_doc_len": max_doc_len,
                "synthetic_self_test": True,
            },
        )
        tr_entry = manifest["sft_train_shards"][0]
        loader = PackedMultiTurnChatSFTLoader(
            shard_bin_path=out_dir / tr_entry["filename"],
            loss_mask_bin_path=out_dir / tr_entry["loss_mask_filename"],
            doc_boundaries_json_path=out_dir / tr_entry["doc_boundaries_filename"],
            micro_batch=2,
            seq_len=256,
            pad_token_id=special_ids["eos_token_id"],
            device="cpu",
        )
        x, y, pos_ids, mask_4d = loader.next_batch()
        assert x.shape == (2, 256) and y.shape == (2, 256) and pos_ids.shape == (2, 256)
        assert mask_4d.shape == (2, 1, 256, 256) and mask_4d.dtype == torch.bool

        for b in range(2):
            # Token 0 of packed sequence must be masked (-100)
            assert y[b, 0].item() == -100
            # Verify every <im_start> position is masked (-100)
            im_start_positions = (x[b] == im_start_id).nonzero(as_tuple=False).squeeze(-1)
            for p in im_start_positions.tolist():
                assert y[b, p].item() == -100, f"<|im_start|> at pos {p} must be masked (-100)"
            # Verify doc boundary resets and 4D causal isolation
            zero_pos = (pos_ids[b] == 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            # Identify real doc starts (where pos_ids[b, t+1] == 1)
            real_doc_starts = [t for t in zero_pos if (t + 1 < 256 and pos_ids[b, t + 1].item() == 1)]
            assert len(real_doc_starts) >= 2, "Expected >= 2 packed docs in seq_len=256 batch"
            d0_end = real_doc_starts[1]
            d1_start = real_doc_starts[1]
            # Doc 1 cannot attend to Doc 0
            assert not bool(mask_4d[b, 0, d1_start, :d0_end].any().item())
            # Doc 1 position 1 can attend to Doc 1 position 0
            assert bool(mask_4d[b, 0, d1_start + 1, d1_start].item())
            # Cross-doc first token of Doc 1 has label == -100
            assert y[b, d1_start].item() == -100
            # Active response tokens have labels == input_ids
            active = y[b] != -100
            assert active.any() and torch.equal(y[b, active], x[b, active])

        # Explicitly drop memmap-backed loader before Windows TemporaryDirectory cleanup
        del loader

    print("  [PASS] Synthetic self-test verified ChatML+<think>, <|im_end|> supervision, "
          "multi-turn masking, >max_doc_len drop, and 4D packed loader.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack 70/30 Reasoning + Multi-Turn Chat SFT dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft_chat_reasoning"))
    parser.add_argument("--tokenizer-name", type=str, default=QWEN3_MODEL_ID)
    parser.add_argument("--reasoning-dataset", type=str, default="ProCreations/Beam-Reasoning-Traces")
    parser.add_argument("--reasoning-config", type=str, default=None)
    parser.add_argument("--reasoning-split", type=str, default="train")
    parser.add_argument("--min-correct-mode", choices=("exact", "any"), default="exact")
    parser.add_argument("--chat-dataset", type=str, default="nvidia/Nemotron-Post-Training-Dataset-v2")
    parser.add_argument("--chat-split", type=str, default="chat")
    parser.add_argument("--chat-fallback-dataset", type=str, default="HuggingFaceTB/smoltalk")
    parser.add_argument("--reasoning-ratio", type=float, default=0.70)
    parser.add_argument("--max-doc-len", type=int, default=8192)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.synthetic_self_test:
        run_synthetic_self_test()
        return 0

    manifest = pack_chat_reasoning_sft(
        output_dir=args.output_dir,
        tokenizer_name=args.tokenizer_name,
        reasoning_dataset=args.reasoning_dataset,
        reasoning_config=args.reasoning_config,
        reasoning_split=args.reasoning_split,
        min_correct_mode=args.min_correct_mode,
        chat_dataset=args.chat_dataset,
        chat_split=args.chat_split,
        chat_fallback_dataset=args.chat_fallback_dataset,
        reasoning_ratio=args.reasoning_ratio,
        max_doc_len=args.max_doc_len,
        max_examples=args.max_examples,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
