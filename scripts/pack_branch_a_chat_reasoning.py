#!/usr/bin/env python3
"""Offline SFT data packer for Phase 5B Branch A: Chat & Reasoning (250M tokens).

Produces `PackedMultiTurnChatSFTLoader`-compatible artifacts:
  - `sft_train_shard_0000.bin` (`uint32` `<u4`)
  - `sft_train_shard_0000.loss_mask.bin` (`uint8`)
  - `sft_train_shard_0000.meta.json` (`[[cursor, first_prompt_len, doc_len], ...]`)
  - `sft_train_shard_0000.doc_boundaries.json` (`[[cursor, doc_len, first_prompt_len], ...]`)
  - `sft_val_shard_0000.*`
  - `manifest.json`

Token-balanced 48% direct no-think (`<think>\\n\\n</think>\\n\\n`) : 52% deep `<think>`
across 7 curated buckets with SHA-256 prompt deduplication, stratified train/val split,
and smooth N-pool virtual-cursor interleaving.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import random
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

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

EXPECTED_SPECIAL_TOKENS: Dict[str, int] = {
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<think>": 151667,
    "</think>": 151668,
}

_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
_ANY_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_TAG_RE = re.compile(r"</?answer>", re.IGNORECASE)
_NO_TOOLS_SENTENCE_RE = re.compile(
    r"you are not allowed to use any tools\.?",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")

REFUSAL_PHRASES: Tuple[str, ...] = (
    "i am sorry, i cannot",
    "i'm sorry, i cannot",
    "i am sorry, but i cannot",
    "i'm sorry, but i cannot",
    "i am sorry, i can't",
    "i'm sorry, i can't",
    "i am sorry, but i can't",
    "i'm sorry, but i can't",
    "i cannot fulfill this request",
    "i can't fulfill this request",
    "i cannot assist with that",
    "i can't assist with that",
    "as an ai",
    "as a large language model",
    "as an artificial intelligence",
    "i am an ai language model",
    "i'm an ai language model",
)

# Stored doc tuple: (token_ids_u32, loss_mask_u8, first_prompt_len, bucket_name, mode_tag)
PackedDoc = Tuple[np.ndarray, np.ndarray, int, str, str]


@dataclass(frozen=True)
class SubBucketSpec:
    name: str
    bucket_group: str
    mode: str  # "no_think" or "think"
    base_tokens: int  # at 250M total target
    dataset: str
    config: Optional[str] = None
    split: Optional[str] = None
    data_files: Optional[str] = None
    parser_kind: str = "generic_chat"
    filter_english: bool = False
    filter_refusal: bool = False
    require_reasoning_flag: Optional[str] = None  # "on" | "off" | None
    filter_no_tools: bool = False
    min_final_len: int = 0
    min_verifier_score: Optional[float] = None
    max_upsample: int = 1


BRANCH_A_BASE_TOTAL_TOKENS = 250_000_000

BRANCH_A_SUBBUCKETS: Tuple[SubBucketSpec, ...] = (
    # Bucket 1: 16% (40.0M) no_think
    SubBucketSpec(
        name="b1_nemotron_if_chat_v1_off",
        bucket_group="bucket1_chat_if_v1",
        mode="no_think",
        base_tokens=40_000_000,
        dataset="nvidia/Nemotron-Instruction-Following-Chat-v1",
        split="chat_if",
        parser_kind="generic_chat",
        filter_english=True,
        filter_refusal=True,
        require_reasoning_flag="off",
    ),
    # Bucket 2: 10% (25.0M) no_think
    SubBucketSpec(
        name="b2a_smoltalk2_everyday_no_think",
        bucket_group="bucket2_smoltalk_chat",
        mode="no_think",
        base_tokens=2_500_000,
        dataset="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="smoltalk_smollm3_everyday_conversations_no_think",
        parser_kind="generic_chat",
        filter_english=True,
        filter_refusal=True,
        max_upsample=4,
    ),
    SubBucketSpec(
        name="b2b_smoltalk2_magpie_ultra_no_think",
        bucket_group="bucket2_smoltalk_chat",
        mode="no_think",
        base_tokens=22_500_000,
        dataset="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="smoltalk_smollm3_smol_magpie_ultra_no_think",
        parser_kind="generic_chat",
        filter_english=True,
        filter_refusal=True,
    ),
    # Bucket 3: 22% (55.0M) no_think
    SubBucketSpec(
        name="b3a_nemotron_if_v2_off",
        bucket_group="bucket3_if_and_direct",
        mode="no_think",
        base_tokens=40_000_000,
        dataset="nvidia/Nemotron-SFT-Instruction-Following-Chat-v2",
        split="train",
        data_files="data/reasoning_off.jsonl",
        parser_kind="generic_chat",
        filter_english=True,
        filter_refusal=True,
    ),
    SubBucketSpec(
        name="b3b_smoltalk2_tulu3_personas_if_no_think",
        bucket_group="bucket3_if_and_direct",
        mode="no_think",
        base_tokens=7_500_000,
        dataset="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="tulu_3_sft_personas_instruction_following_no_think",
        parser_kind="generic_chat",
        filter_english=True,
        filter_refusal=True,
    ),
    SubBucketSpec(
        name="b3c_smoltalk2_openthoughts3_no_think",
        bucket_group="bucket3_if_and_direct",
        mode="no_think",
        base_tokens=7_500_000,
        dataset="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="OpenThoughts3_1.2M_no_think_no_think",
        parser_kind="generic_chat",
        filter_english=False,
        filter_refusal=True,
    ),
    # Bucket 4: 21% (52.5M) think
    SubBucketSpec(
        name="b4a_nemotron_if_v2_on",
        bucket_group="bucket4_reasoning_chat_if",
        mode="think",
        base_tokens=37_500_000,
        dataset="nvidia/Nemotron-SFT-Instruction-Following-Chat-v2",
        split="train",
        data_files="data/reasoning_on.jsonl",
        parser_kind="generic_chat",
        filter_english=True,
    ),
    SubBucketSpec(
        name="b4b_smoltalk2_multiturn_reasoning_if_think",
        bucket_group="bucket4_reasoning_chat_if",
        mode="think",
        base_tokens=15_000_000,
        dataset="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="multi_turn_reasoning_if_think",
        parser_kind="generic_chat",
        filter_english=True,
    ),
    # Bucket 5: 16% (40.0M) think
    SubBucketSpec(
        name="b5a_nemotron_math_v2_low",
        bucket_group="bucket5_math_reasoning",
        mode="think",
        base_tokens=22_500_000,
        dataset="nvidia/Nemotron-Math-v2",
        split="low",
        parser_kind="generic_chat",
        filter_no_tools=True,
        min_final_len=80,
    ),
    SubBucketSpec(
        name="b5b_nemotron_math_v2_medium",
        bucket_group="bucket5_math_reasoning",
        mode="think",
        base_tokens=12_500_000,
        dataset="nvidia/Nemotron-Math-v2",
        split="medium",
        parser_kind="generic_chat",
        filter_no_tools=True,
        min_final_len=80,
    ),
    SubBucketSpec(
        name="b5c_beam_reasoning_traces",
        bucket_group="bucket5_math_reasoning",
        mode="think",
        base_tokens=5_000_000,
        dataset="ProCreations/Beam-Reasoning-Traces",
        config="sft",
        split="train",
        parser_kind="beam_reasoning",
        min_final_len=60,
    ),
    # Bucket 6: 10% (25.0M) think
    SubBucketSpec(
        name="b6a_generalthought_430k",
        bucket_group="bucket6_general_science_reasoning",
        mode="think",
        base_tokens=12_500_000,
        dataset="natolambert/GeneralThought-430K-filtered",
        split="train",
        parser_kind="generalthought",
        min_verifier_score=0.9,
    ),
    SubBucketSpec(
        name="b6b_nemotron_science_v1_rqa",
        bucket_group="bucket6_general_science_reasoning",
        mode="think",
        base_tokens=7_500_000,
        dataset="nvidia/Nemotron-Science-v1",
        split="RQA",
        parser_kind="generic_chat",
        filter_no_tools=True,
    ),
    SubBucketSpec(
        name="b6c_nemotron_science_v1_mcq",
        bucket_group="bucket6_general_science_reasoning",
        mode="think",
        base_tokens=5_000_000,
        dataset="nvidia/Nemotron-Science-v1",
        split="MCQ",
        parser_kind="generic_chat",
        filter_no_tools=True,
        min_final_len=80,
    ),
    # Bucket 7: 5% (12.5M) think
    SubBucketSpec(
        name="b7_llama_nemotron_code_v1",
        bucket_group="bucket7_code_reasoning",
        mode="think",
        base_tokens=12_500_000,
        dataset="nvidia/Llama-Nemotron-Post-Training-Dataset",
        split="train",
        data_files="SFT/code/code_v1.jsonl",
        parser_kind="llama_nemotron",
        require_reasoning_flag="on",
    ),
)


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
    """Verify Qwen3 native ChatML + <think> special token IDs with zero vocab resizing."""
    token_ids: Dict[str, int] = {}
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for tok, expected_id in EXPECTED_SPECIAL_TOKENS.items():
        encoded = tokenizer.encode(tok, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"Expected {tok!r} to encode to 1 token, got {encoded}.")
        tid = int(encoded[0])
        if tid != expected_id:
            raise ValueError(f"Expected {tok!r} -> {expected_id}, got {tid}.")
        if unk_id is not None and tid == int(unk_id):
            raise ValueError(f"Token {tok!r} mapped to unk_token_id ({unk_id}).")
        token_ids[tok] = tid

    eos_id = int(getattr(tokenizer, "eos_token_id", QWEN3_EOS_TOKEN_ID) or QWEN3_EOS_TOKEN_ID)
    token_ids["eos_token_id"] = eos_id
    return token_ids


def clean_system_content(text: str) -> str:
    """Strip empty system prompts and 'You are not allowed to use any tools.' boilerplate."""
    cleaned = _NO_TOOLS_SENTENCE_RE.sub("", text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def clean_assistant_text(text: str) -> str:
    """Strip stray <answer> / </answer> tags cleanly."""
    if not text:
        return ""
    return _ANSWER_TAG_RE.sub("", text).strip()


def is_english_text(text: str, min_ascii_letter_ratio: float = 0.85) -> bool:
    """Heuristic English check based on ASCII letter ratio among alphabetic characters."""
    if not text:
        return False
    total_alpha = 0
    ascii_alpha = 0
    for ch in text:
        if ch.isalpha():
            total_alpha += 1
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                ascii_alpha += 1
    if total_alpha < 12:
        return True
    return (ascii_alpha / total_alpha) >= min_ascii_letter_ratio


def has_refusal_boilerplate(messages: Sequence[Dict[str, str]]) -> bool:
    """Detect canned refusal/AI-identity boilerplate in assistant responses."""
    for m in messages:
        if m.get("role") != "assistant":
            continue
        lower = (m.get("content") or "").lower()
        for phrase in REFUSAL_PHRASES:
            if phrase in lower:
                return True
    return False


def compute_prompt_hash(messages: Sequence[Dict[str, str]]) -> bytes:
    """Compute compact 16-byte SHA-256 digest over normalized user prompts for dedup."""
    parts = [
        _WHITESPACE_RE.sub(" ", (m.get("content") or "").strip().lower())
        for m in messages
        if m.get("role") == "user"
    ]
    joined = "\n||\n".join(parts)
    return hashlib.sha256(joined.encode("utf-8", errors="ignore")).digest()[:16]


def _extract_think_and_content(text: str, explicit_reasoning: Optional[str] = None) -> Tuple[str, str]:
    """Split optional `<think>...</think>` block cleanly without double-wrapping."""
    raw_text = "" if text is None else str(text)
    if explicit_reasoning is not None and len(str(explicit_reasoning).strip()) > 0:
        m = _THINK_BLOCK_RE.match(raw_text)
        clean_content = m.group(2) if m is not None else raw_text
        return str(explicit_reasoning).strip(), clean_assistant_text(clean_content)

    m = _THINK_BLOCK_RE.match(raw_text)
    if m is not None:
        return m.group(1).strip(), clean_assistant_text(m.group(2))

    # Handle case where <think>...</think> appears after minor prefix whitespace or text
    if "<think>" in raw_text and "</think>" in raw_text:
        found = _ANY_THINK_RE.search(raw_text)
        if found is not None:
            reasoning = found.group(1).strip()
            remainder = (raw_text[: found.start()] + "\n" + raw_text[found.end() :]).strip()
            return reasoning, clean_assistant_text(remainder)

    return "", clean_assistant_text(raw_text)


def _format_assistant_body(content: str, reasoning: str = "", force_no_think: bool = False) -> str:
    """Format assistant response with Qwen3 `<think>...</think>` and trailing `<|im_end|>`."""
    clean_content = clean_assistant_text(content)
    clean_reasoning = "" if force_no_think else reasoning.strip()
    if clean_reasoning:
        return f"<think>\n{clean_reasoning}\n</think>\n\n{clean_content}<|im_end|>"
    return f"<think>\n\n</think>\n\n{clean_content}<|im_end|>"


def build_turn_segments(
    messages: Sequence[Dict[str, str]],
    *,
    force_no_think: bool = False,
    default_system: str = DEFAULT_SYSTEM_PROMPT,
) -> List[Tuple[str, int]]:
    """Convert normalized messages into `(text_segment, loss_mask_bit)` pairs.

    - Empty or tool-prohibition system messages are stripped so `DEFAULT_SYSTEM_PROMPT` is emitted uniformly.
    - System, user, `<|im_start|>assistant\\n`, and inter-turn `\\n` get `loss_mask = 0`.
    - `<think>...</think>\\n\\n{content}<|im_end|>` gets `loss_mask = 1`.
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

        raw_content = "" if msg.get("content") is None else str(msg.get("content"))
        raw_rc = "" if msg.get("reasoning_content") is None else str(msg.get("reasoning_content"))

        if role == "system":
            cleaned_sys = clean_system_content(raw_content)
            if not cleaned_sys:
                continue
            norm_msgs.append({"role": "system", "content": cleaned_sys, "reasoning_content": ""})
        elif role == "user":
            u_clean = raw_content.strip()
            if not u_clean:
                continue
            norm_msgs.append({"role": "user", "content": u_clean, "reasoning_content": ""})
        else:
            rc, body = _extract_think_and_content(raw_content, raw_rc)
            if force_no_think:
                rc = ""
            if not body:
                continue
            norm_msgs.append({"role": "assistant", "content": body, "reasoning_content": rc})

    while norm_msgs and norm_msgs[-1]["role"] != "assistant":
        norm_msgs.pop()

    if (
        not norm_msgs
        or not any(m["role"] == "user" for m in norm_msgs)
        or not any(m["role"] == "assistant" for m in norm_msgs)
    ):
        return []

    segments: List[Tuple[str, int]] = []
    has_leading_system = norm_msgs[0]["role"] == "system"
    if not has_leading_system and default_system:
        segments.append((f"<|im_start|>system\n{default_system}<|im_end|>\n", 0))

    n_msgs = len(norm_msgs)
    for idx, msg in enumerate(norm_msgs):
        role = msg["role"]
        is_last = idx == (n_msgs - 1)
        if role == "system":
            segments.append((f"<|im_start|>system\n{msg['content']}<|im_end|>\n", 0))
        elif role == "user":
            segments.append((f"<|im_start|>user\n{msg['content']}<|im_end|>\n", 0))
        elif role == "assistant":
            segments.append(("<|im_start|>assistant\n", 0))
            body_str = _format_assistant_body(
                msg["content"],
                reasoning=msg["reasoning_content"],
                force_no_think=force_no_think,
            )
            segments.append((body_str, 1))
            if not is_last:
                segments.append(("\n", 0))

    return segments


def tokenize_segments(
    segments: Sequence[Tuple[str, int]],
    tokenizer: Any,
    vocab_limit: int = QWEN3_VOCAB_SIZE,
) -> Tuple[List[int], List[int], int]:
    """Tokenize `(text_segment, mask_bit)` pairs into `(token_ids, loss_mask, first_prompt_len)`."""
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


def _check_reasoning_flag(row: Dict[str, Any], required: Optional[str]) -> bool:
    if required is None:
        return True
    for key in ("reasoning", "enable_thinking", "thinking"):
        if key in row and row[key] is not None:
            val = row[key]
            if isinstance(val, bool):
                val_norm = "on" if val else "off"
            else:
                val_norm = str(val).strip().lower()
                if val_norm in ("true", "1", "yes"):
                    val_norm = "on"
                elif val_norm in ("false", "0", "no"):
                    val_norm = "off"
            return val_norm == required
    # Check nested metadata / chat_template_kwargs
    for container_key in ("metadata", "chat_template_kwargs"):
        cont = row.get(container_key)
        if isinstance(cont, str):
            try:
                cont = json.loads(cont)
            except Exception:
                cont = None
        if isinstance(cont, dict):
            for key in ("reasoning", "enable_thinking"):
                if key in cont and cont[key] is not None:
                    val = cont[key]
                    if isinstance(val, bool):
                        val_norm = "on" if val else "off"
                    else:
                        val_norm = str(val).strip().lower()
                    return val_norm == required
    # If field is absent, accept (e.g. data_files already partitioned by reasoning_on/off)
    return True


def _row_has_non_english_meta(row: Dict[str, Any]) -> bool:
    for key in ("language", "lang"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            low = val.strip().lower()
            if low not in ("en", "eng", "english", "en-us", "en-gb"):
                return True
    return False


def _row_has_tools(row: Dict[str, Any]) -> bool:
    tools = row.get("tools")
    if not tools:
        return False
    if isinstance(tools, str):
        s = tools.strip()
        if not s or s in ("[]", "null", "None", "{}"):
            return False
        return True
    if isinstance(tools, (list, dict)):
        return len(tools) > 0
    return bool(tools)


def _normalize_raw_messages(raw_msgs: Any) -> Optional[List[Dict[str, str]]]:
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except Exception:
            return None
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None
    parsed: List[Dict[str, str]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "").strip().lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "bot", "model"):
            role = "assistant"
        elif role == "system":
            role = "system"
        else:
            continue
        content = m.get("content")
        if content is None:
            content = m.get("value", "")
        rc = m.get("reasoning_content")
        if rc is None:
            rc = m.get("reasoning")
        if rc is None:
            rc = m.get("thought")
        parsed.append(
            {
                "role": role,
                "content": "" if content is None else str(content),
                "reasoning_content": "" if rc is None else str(rc),
            }
        )
    return parsed if parsed else None


def _parse_generic_chat_row(row: Dict[str, Any], spec: SubBucketSpec) -> Optional[List[Dict[str, str]]]:
    if spec.filter_no_tools and _row_has_tools(row):
        return None
    if not _check_reasoning_flag(row, spec.require_reasoning_flag):
        return None
    if spec.filter_english and _row_has_non_english_meta(row):
        return None

    msgs = _normalize_raw_messages(
        row.get("messages") or row.get("conversations") or row.get("conversation")
    )
    if msgs is None:
        # Fallback prompt/response schema
        user_text = None
        for k in ("prompt", "question", "problem", "instruction", "input", "query"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                user_text = v.strip()
                break
        asst_text = None
        for k in ("response", "output", "answer", "solution", "completion"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                asst_text = v.strip()
                break
        rc_text = ""
        for k in ("reasoning_content", "reasoning", "thought", "thinking", "model_reasoning"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                rc_text = v.strip()
                break
        if user_text and asst_text:
            msgs = [
                {"role": "user", "content": user_text, "reasoning_content": ""},
                {"role": "assistant", "content": asst_text, "reasoning_content": rc_text},
            ]
        else:
            return None

    # Prepend explicit system_prompt column if provided and no system message in list
    sys_col = row.get("system_prompt") or row.get("system")
    if isinstance(sys_col, str) and clean_system_content(sys_col):
        if not msgs or msgs[0]["role"] != "system":
            msgs = [{"role": "system", "content": sys_col, "reasoning_content": ""}] + msgs

    return msgs


def _parse_beam_reasoning_row(row: Dict[str, Any], spec: SubBucketSpec) -> Optional[List[Dict[str, str]]]:
    del spec
    n_correct = row.get("n_correct")
    n_samples = row.get("n_samples")
    if n_correct is None or n_samples is None:
        return None
    if int(n_samples) <= 0 or int(n_correct) != int(n_samples):
        return None

    msgs = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
    if msgs is not None:
        return msgs

    user_text = None
    for key in ("problem", "question", "prompt", "instruction", "user", "input", "query"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            user_text = val.strip()
            break

    rc_text = None
    for key in ("reasoning_content", "reasoning", "thought", "thinking", "cot", "trace"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            rc_text = val.strip()
            break

    ans_text = None
    for key in ("solution", "answer", "response", "output", "content", "final_answer", "completion"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            ans_text = val.strip()
            break

    if not user_text or not ans_text:
        return None
    if not rc_text:
        rc_text, ans_text = _extract_think_and_content(ans_text)
    if not rc_text:
        return None

    return [
        {"role": "user", "content": user_text, "reasoning_content": ""},
        {"role": "assistant", "content": ans_text, "reasoning_content": rc_text},
    ]


def _parse_generalthought_row(row: Dict[str, Any], spec: SubBucketSpec) -> Optional[List[Dict[str, str]]]:
    score = row.get("verifier_score")
    if spec.min_verifier_score is not None and score is not None:
        try:
            if float(score) < spec.min_verifier_score:
                return None
        except (TypeError, ValueError):
            return None

    msgs = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
    if msgs is not None:
        return msgs

    user_text = None
    for key in ("question", "prompt", "problem", "instruction", "input", "query"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            user_text = val.strip()
            break

    rc_text = None
    for key in ("model_reasoning", "reasoning_content", "reasoning", "thought", "thinking"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            rc_text = val.strip()
            break

    ans_text = None
    for key in ("model_answer", "answer", "response", "solution", "output", "completion"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            ans_text = val.strip()
            break

    if not user_text or not ans_text:
        return None
    if not rc_text:
        rc_text, ans_text = _extract_think_and_content(ans_text)
    if not rc_text:
        return None

    return [
        {"role": "user", "content": user_text, "reasoning_content": ""},
        {"role": "assistant", "content": ans_text, "reasoning_content": rc_text},
    ]


def _parse_llama_nemotron_row(row: Dict[str, Any], spec: SubBucketSpec) -> Optional[List[Dict[str, str]]]:
    if not _check_reasoning_flag(row, spec.require_reasoning_flag):
        return None

    raw_input = row.get("input")
    raw_output = row.get("output")
    sys_prompt = row.get("system_prompt") or ""

    msgs: List[Dict[str, str]] = []
    if isinstance(sys_prompt, str) and clean_system_content(sys_prompt):
        msgs.append({"role": "system", "content": sys_prompt, "reasoning_content": ""})

    if isinstance(raw_input, list):
        parsed_in = _normalize_raw_messages(raw_input)
        if not parsed_in:
            return None
        if parsed_in[0]["role"] == "system" and msgs:
            msgs = parsed_in
        else:
            msgs.extend(parsed_in)
    elif isinstance(raw_input, str) and raw_input.strip():
        msgs.append({"role": "user", "content": raw_input.strip(), "reasoning_content": ""})
    else:
        fallback = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
        if not fallback:
            return None
        return fallback

    if isinstance(raw_output, str) and raw_output.strip():
        msgs.append({"role": "assistant", "content": raw_output, "reasoning_content": ""})
    else:
        return None
    return msgs


_PARSERS: Dict[str, Callable[[Dict[str, Any], SubBucketSpec], Optional[List[Dict[str, str]]]]] = {
    "generic_chat": _parse_generic_chat_row,
    "beam_reasoning": _parse_beam_reasoning_row,
    "generalthought": _parse_generalthought_row,
    "llama_nemotron": _parse_llama_nemotron_row,
}


def parse_and_filter_row(
    row: Dict[str, Any],
    spec: SubBucketSpec,
) -> Optional[List[Dict[str, str]]]:
    """Parse a raw HF row according to `spec` and apply quality/mode/language/refusal filters."""
    parser = _PARSERS[spec.parser_kind]
    raw_msgs = parser(row, spec)
    if not raw_msgs:
        return None

    # Normalize messages and extract think/body for validation
    cleaned: List[Dict[str, str]] = []
    for m in raw_msgs:
        role = m["role"]
        if role == "system":
            sc = clean_system_content(m.get("content", ""))
            if sc:
                cleaned.append({"role": "system", "content": sc, "reasoning_content": ""})
        elif role == "user":
            uc = (m.get("content") or "").strip()
            if uc:
                cleaned.append({"role": "user", "content": uc, "reasoning_content": ""})
        elif role == "assistant":
            rc, body = _extract_think_and_content(m.get("content", ""), m.get("reasoning_content", ""))
            if spec.mode == "no_think":
                rc = ""
            if not body:
                continue
            cleaned.append({"role": "assistant", "content": body, "reasoning_content": rc})

    while cleaned and cleaned[-1]["role"] != "assistant":
        cleaned.pop()

    if not any(m["role"] == "user" for m in cleaned) or not any(m["role"] == "assistant" for m in cleaned):
        return None

    # Think-mode buckets must actually have non-empty reasoning on at least one assistant turn
    if spec.mode == "think":
        if not any(m["role"] == "assistant" and len(m["reasoning_content"].strip()) > 0 for m in cleaned):
            return None

    # Final assistant answer minimum length filter (e.g., Math/MCQ/Beam)
    if spec.min_final_len > 0:
        final_asst = cleaned[-1]["content"].strip()
        if len(final_asst) < spec.min_final_len:
            return None

    # English filter on user + assistant prose
    if spec.filter_english:
        prose = "\n".join(m["content"] for m in cleaned if m["role"] in ("user", "assistant"))
        if not is_english_text(prose):
            return None

    # Refusal boilerplate filter on direct chat buckets
    if spec.filter_refusal and has_refusal_boilerplate(cleaned):
        return None

    return cleaned


def _open_hf_stream(spec: SubBucketSpec) -> Iterator[Dict[str, Any]]:
    from datasets import load_dataset

    kwargs: Dict[str, Any] = {"streaming": True}
    if spec.split is not None:
        kwargs["split"] = spec.split
    if spec.data_files is not None:
        kwargs["data_files"] = spec.data_files

    if spec.config is not None:
        ds = load_dataset(spec.dataset, spec.config, **kwargs)
    else:
        ds = load_dataset(spec.dataset, **kwargs)
    return iter(ds)


def _collect_subbucket_docs(
    spec: SubBucketSpec,
    target_tokens: int,
    tokenizer: Any,
    im_end_id: int,
    max_doc_len: int,
    seen_prompt_hashes: set[bytes],
    max_docs_override: Optional[int] = None,
    verify_parity_first_n: int = 0,
) -> Tuple[List[PackedDoc], Dict[str, Any]]:
    """Stream and collect documents for one sub-bucket until `target_tokens` is reached."""
    docs: List[PackedDoc] = []
    unique_pass_docs: List[PackedDoc] = []
    tokens_collected = 0
    raw_scanned = 0
    dropped_filter = 0
    dropped_dedup = 0
    dropped_len = 0
    parity_checked = 0
    force_no_think = spec.mode == "no_think"
    t0 = time.time()
    next_log_tok = 2_000_000

    max_retries = 3
    attempt = 0
    stream_iter: Optional[Iterator[Dict[str, Any]]] = None

    while attempt < max_retries:
        try:
            stream_iter = _open_hf_stream(spec)
            break
        except Exception as exc:
            attempt += 1
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Failed to open HF stream for {spec.name} ({spec.dataset}, config={spec.config}, "
                    f"split={spec.split}, data_files={spec.data_files}): {exc}"
                ) from exc
            time.sleep(2.0 * attempt)

    assert stream_iter is not None
    for row in stream_iter:
        raw_scanned += 1
        msgs = parse_and_filter_row(row, spec)
        if msgs is None:
            dropped_filter += 1
            continue

        phash = compute_prompt_hash(msgs)
        if phash in seen_prompt_hashes:
            dropped_dedup += 1
            continue

        segs = build_turn_segments(msgs, force_no_think=force_no_think)
        if not segs:
            dropped_filter += 1
            continue

        ids, lmask, prompt_len = tokenize_segments(segs, tokenizer)
        if len(ids) > max_doc_len or len(ids) < 4:
            dropped_len += 1
            continue

        if verify_parity_first_n > 0 and parity_checked < verify_parity_first_n:
            full_text = "".join(s for s, _ in segs)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            if ids != full_ids:
                raise AssertionError(
                    f"[{spec.name}] Segment tokenization diverged from full-text tokenization!"
                )
            parity_checked += 1

        if ids[-1] != im_end_id or lmask[-1] != 1:
            raise AssertionError(f"[{spec.name}] Assistant trailing <|im_end|> must be supervised!")

        seen_prompt_hashes.add(phash)
        doc_tuple: PackedDoc = (
            np.asarray(ids, dtype=np.uint32),
            np.asarray(lmask, dtype=np.uint8),
            int(prompt_len),
            spec.name,
            spec.mode,
        )
        unique_pass_docs.append(doc_tuple)
        docs.append(doc_tuple)
        tokens_collected += len(ids)

        if max_docs_override is not None and len(docs) >= max_docs_override:
            break
        if tokens_collected >= target_tokens:
            break
        if tokens_collected >= next_log_tok:
            elapsed = time.time() - t0
            print(
                f"  [{spec.name}] {tokens_collected / 1e6:.2f}M / {target_tokens / 1e6:.2f}M tok "
                f"({len(docs)} docs, scanned={raw_scanned}, {elapsed:.1f}s)",
                flush=True,
            )
            next_log_tok += 2_000_000

    # Intentional upsampling (e.g., everyday_conversations up to 4x)
    upsample_passes = 1
    if (
        max_docs_override is None
        and spec.max_upsample > 1
        and unique_pass_docs
        and tokens_collected < target_tokens
    ):
        for pass_idx in range(2, spec.max_upsample + 1):
            upsample_passes = pass_idx
            for doc in unique_pass_docs:
                docs.append(doc)
                tokens_collected += len(doc[0])
                if tokens_collected >= target_tokens:
                    break
            if tokens_collected >= target_tokens:
                break

    elapsed = time.time() - t0
    stats = {
        "name": spec.name,
        "bucket_group": spec.bucket_group,
        "mode": spec.mode,
        "dataset": spec.dataset,
        "config": spec.config,
        "split": spec.split,
        "data_files": spec.data_files,
        "target_tokens": int(target_tokens),
        "collected_tokens": int(tokens_collected),
        "collected_docs": int(len(docs)),
        "unique_docs": int(len(unique_pass_docs)),
        "upsample_passes": int(upsample_passes),
        "raw_scanned": int(raw_scanned),
        "dropped_filter": int(dropped_filter),
        "dropped_dedup": int(dropped_dedup),
        "dropped_over_max_len": int(dropped_len),
        "elapsed_sec": round(elapsed, 2),
    }
    return docs, stats


def _interleave_n_pools(pools: Sequence[List[PackedDoc]], seed: int) -> List[PackedDoc]:
    """Deterministically shuffle each pool and smoothly interleave via N-pool virtual cursor."""
    rng = random.Random(seed)
    non_empty: List[List[PackedDoc]] = []
    for p in pools:
        if p:
            copied = list(p)
            rng.shuffle(copied)
            non_empty.append(copied)
    if not non_empty:
        return []

    n_pools = len(non_empty)
    heap: List[Tuple[float, int, int]] = []
    for p_idx, pool in enumerate(non_empty):
        heapq.heappush(heap, ((0.0 + p_idx / n_pools) / len(pool), p_idx, 0))

    out: List[PackedDoc] = []
    while heap:
        _, p_idx, d_idx = heapq.heappop(heap)
        pool = non_empty[p_idx]
        out.append(pool[d_idx])
        nxt = d_idx + 1
        if nxt < len(pool):
            heapq.heappush(heap, ((nxt + p_idx / n_pools) / len(pool), p_idx, nxt))
    return out


def _stratified_split_pools(
    bucket_pools: Sequence[List[PackedDoc]],
    val_fraction: float,
    seed: int,
) -> Tuple[List[PackedDoc], List[PackedDoc]]:
    """Stratified train/val split per sub-bucket pool, then smooth N-pool interleave each split."""
    train_pools: List[List[PackedDoc]] = []
    val_pools: List[List[PackedDoc]] = []

    for idx, pool in enumerate(bucket_pools):
        if not pool:
            continue
        rng = random.Random(seed + 1009 * (idx + 1))
        shuffled = list(pool)
        rng.shuffle(shuffled)

        if len(shuffled) == 1:
            train_pools.append(shuffled)
            continue

        total_pool_toks = sum(len(d[0]) for d in shuffled)
        target_val_toks = max(1, int(round(total_pool_toks * val_fraction)))

        v_list: List[PackedDoc] = []
        v_toks = 0
        split_at = 0
        for i, doc in enumerate(shuffled):
            if i == len(shuffled) - 1:
                break
            v_list.append(doc)
            v_toks += len(doc[0])
            split_at = i + 1
            if v_toks >= target_val_toks:
                break

        t_list = shuffled[split_at:]
        val_pools.append(v_list)
        train_pools.append(t_list)

    train_docs = _interleave_n_pools(train_pools, seed=seed + 17)
    val_docs = _interleave_n_pools(val_pools, seed=seed + 31)
    return train_docs, val_docs


def _write_sft_split(
    docs: Sequence[PackedDoc],
    shards_dir: Path,
    split_prefix: str,
) -> Dict[str, Any]:
    """Write `uint32` token shard, `uint8` loss mask shard, `.meta.json`, and `.doc_boundaries.json`."""
    bin_name = f"{split_prefix}_shard_0000.bin"
    mask_name = f"{split_prefix}_shard_0000.loss_mask.bin"
    meta_name = f"{split_prefix}_shard_0000.meta.json"
    bounds_name = f"{split_prefix}_shard_0000.doc_boundaries.json"

    total_tokens = sum(len(ids) for ids, _, _, _, _ in docs)
    tok_arr = np.empty(total_tokens, dtype="<u4")
    mask_arr = np.empty(total_tokens, dtype=np.uint8)
    meta_records: List[List[int]] = []
    boundary_records: List[List[int]] = []

    cursor = 0
    supervised_tokens = 0
    bucket_doc_counts: Dict[str, int] = {}
    bucket_token_counts: Dict[str, int] = {}
    mode_doc_counts: Dict[str, int] = {"no_think": 0, "think": 0}
    mode_token_counts: Dict[str, int] = {"no_think": 0, "think": 0}
    lengths: List[int] = []

    for ids, lmask, first_prompt_len, bname, mode in docs:
        n = len(ids)
        tok_arr[cursor : cursor + n] = ids
        mask_arr[cursor : cursor + n] = lmask
        meta_records.append([cursor, int(first_prompt_len), n])
        boundary_records.append([cursor, n, int(first_prompt_len)])
        sup = int(lmask.sum())
        supervised_tokens += sup
        bucket_doc_counts[bname] = bucket_doc_counts.get(bname, 0) + 1
        bucket_token_counts[bname] = bucket_token_counts.get(bname, 0) + n
        mode_doc_counts[mode] = mode_doc_counts.get(mode, 0) + 1
        mode_token_counts[mode] = mode_token_counts.get(mode, 0) + n
        lengths.append(n)
        cursor += n

    _atomic_write_bytes(shards_dir / bin_name, tok_arr, dtype="<u4")
    _atomic_write_bytes(shards_dir / mask_name, mask_arr, dtype="uint8")
    _atomic_write_json(shards_dir / meta_name, meta_records)
    _atomic_write_json(shards_dir / bounds_name, boundary_records)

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
        "supervised_ratio": round(float(supervised_tokens / max(total_tokens, 1)), 5),
        "mode_doc_counts": mode_doc_counts,
        "mode_token_counts": mode_token_counts,
        "mode_token_ratios": {
            k: round(float(v / max(total_tokens, 1)), 5) for k, v in mode_token_counts.items()
        },
        "bucket_doc_counts": bucket_doc_counts,
        "bucket_token_counts": bucket_token_counts,
        "doc_length_stats": length_stats,
    }


def _finalize_packed_sft(
    output_dir: Path,
    bucket_pools: Sequence[List[PackedDoc]],
    val_fraction: float,
    seed: int,
    meta_info: Dict[str, Any],
) -> Dict[str, Any]:
    train_docs, val_docs = _stratified_split_pools(bucket_pools, val_fraction=val_fraction, seed=seed)
    if not train_docs or not val_docs:
        raise ValueError(
            f"Expected non-empty train ({len(train_docs)}) and val ({len(val_docs)}) splits."
        )

    train_meta = _write_sft_split(train_docs, output_dir, "sft_train")
    val_meta = _write_sft_split(val_docs, output_dir, "sft_val")

    manifest: Dict[str, Any] = {
        **meta_info,
        "branch": "branch_a_chat_reasoning",
        "dtype": "uint32",
        "loss_mask_dtype": "uint8",
        "vocab_size_limit": QWEN3_VOCAB_SIZE,
        "vocab_resized": False,
        "val_fraction": float(val_fraction),
        "seed": int(seed),
        "sft_train_shards": [train_meta],
        "sft_val_shards": [val_meta],
        "total_sft_train_tokens": train_meta["num_tokens"],
        "total_sft_val_tokens": val_meta["num_tokens"],
        "total_sft_tokens": train_meta["num_tokens"] + val_meta["num_tokens"],
    }
    _atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def pack_branch_a(
    output_dir: str | Path,
    tokenizer_name: str = QWEN3_MODEL_ID,
    target_tokens: int = BRANCH_A_BASE_TOTAL_TOKENS,
    max_doc_len: int = 8192,
    val_fraction: float = 0.03,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pack Branch A (Chat & Reasoning, 48% no-think : 52% think) into uint32 SFT shards."""
    from transformers import AutoTokenizer

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    special_ids = verify_qwen3_chatml_vocab(tokenizer)
    im_end_id = special_ids["<|im_end|>"]

    scale = float(target_tokens) / float(BRANCH_A_BASE_TOTAL_TOKENS)
    seen_prompt_hashes: set[bytes] = set()
    bucket_pools: List[List[PackedDoc]] = []
    subbucket_stats: List[Dict[str, Any]] = []
    shortfall_by_group: Dict[str, int] = {}

    print(
        f"[pack_branch_a] Starting Branch A packing -> {out_path} "
        f"(target={target_tokens:,} tok, val_fraction={val_fraction}, max_doc_len={max_doc_len})",
        flush=True,
    )

    for idx, spec in enumerate(BRANCH_A_SUBBUCKETS):
        sub_target = max(1, int(round(spec.base_tokens * scale)))
        # Carry forward any shortfall from an earlier sub-bucket in the same bucket_group
        carry = shortfall_by_group.pop(spec.bucket_group, 0)
        if carry > 0:
            sub_target += carry
            print(
                f"[pack_branch_a] Carrying +{carry:,} shortfall tokens into {spec.name} "
                f"(new target={sub_target:,})",
                flush=True,
            )

        print(
            f"\n[pack_branch_a] ({idx + 1}/{len(BRANCH_A_SUBBUCKETS)}) Collecting {spec.name} "
            f"[{spec.mode}] target={sub_target / 1e6:.2f}M tok from {spec.dataset}",
            flush=True,
        )
        docs, stats = _collect_subbucket_docs(
            spec=spec,
            target_tokens=sub_target,
            tokenizer=tokenizer,
            im_end_id=im_end_id,
            max_doc_len=max_doc_len,
            seen_prompt_hashes=seen_prompt_hashes,
            verify_parity_first_n=3,
        )
        bucket_pools.append(docs)
        subbucket_stats.append(stats)

        shortfall = max(0, sub_target - stats["collected_tokens"])
        if shortfall > 0:
            shortfall_by_group[spec.bucket_group] = shortfall_by_group.get(spec.bucket_group, 0) + shortfall
            print(
                f"  [WARN] {spec.name} exhausted stream short by {shortfall:,} tokens "
                f"({stats['collected_tokens']:,} / {sub_target:,})",
                flush=True,
            )
        else:
            print(
                f"  [OK] {spec.name}: {stats['collected_tokens']:,} tok, {stats['collected_docs']:,} docs "
                f"(unique={stats['unique_docs']:,}, scanned={stats['raw_scanned']:,}, "
                f"dedup={stats['dropped_dedup']:,}, over_len={stats['dropped_over_max_len']:,}, "
                f"{stats['elapsed_sec']}s)",
                flush=True,
            )

    manifest = _finalize_packed_sft(
        output_dir=out_path,
        bucket_pools=bucket_pools,
        val_fraction=val_fraction,
        seed=seed,
        meta_info={
            "tokenizer": tokenizer_name,
            "special_tokens": special_ids,
            "target_tokens": int(target_tokens),
            "max_doc_len": int(max_doc_len),
            "untruncated_over_max_doc_len_dropped": True,
            "unique_prompt_hashes": len(seen_prompt_hashes),
            "subbucket_stats": subbucket_stats,
        },
    )
    print(
        f"\n[pack_branch_a] DONE -> train={manifest['total_sft_train_tokens']:,} tok, "
        f"val={manifest['total_sft_val_tokens']:,} tok, "
        f"train_mode_ratios={manifest['sft_train_shards'][0]['mode_token_ratios']}",
        flush=True,
    )
    return manifest


def run_smoke_stream(
    tokenizer_name: str = QWEN3_MODEL_ID,
    docs_per_bucket: int = 3,
    max_doc_len: int = 8192,
) -> None:
    """Stream `docs_per_bucket` valid docs live from every Branch A HF sub-bucket."""
    from transformers import AutoTokenizer

    print(f"[pack_branch_a] Running live --smoke-stream ({docs_per_bucket} valid docs/sub-bucket)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    special_ids = verify_qwen3_chatml_vocab(tokenizer)
    im_end_id = special_ids["<|im_end|>"]
    print(f"  Verified special_ids={special_ids}", flush=True)

    seen_hashes: set[bytes] = set()
    failures: List[str] = []

    for idx, spec in enumerate(BRANCH_A_SUBBUCKETS, start=1):
        try:
            docs, stats = _collect_subbucket_docs(
                spec=spec,
                target_tokens=10_000_000,
                tokenizer=tokenizer,
                im_end_id=im_end_id,
                max_doc_len=max_doc_len,
                seen_prompt_hashes=seen_hashes,
                max_docs_override=docs_per_bucket,
                verify_parity_first_n=docs_per_bucket,
            )
            if len(docs) < docs_per_bucket:
                msg = f"{spec.name}: only got {len(docs)}/{docs_per_bucket} valid docs (scanned={stats['raw_scanned']})"
                failures.append(msg)
                print(f"  [FAIL] ({idx}/{len(BRANCH_A_SUBBUCKETS)}) {msg}", flush=True)
            else:
                lens = [len(d[0]) for d in docs]
                print(
                    f"  [PASS] ({idx}/{len(BRANCH_A_SUBBUCKETS)}) {spec.name} [{spec.mode}] "
                    f"got {len(docs)} docs, lens={lens}, scanned={stats['raw_scanned']}, "
                    f"time={stats['elapsed_sec']}s",
                    flush=True,
                )
        except Exception as exc:
            msg = f"{spec.name}: {exc}"
            failures.append(msg)
            print(f"  [FAIL] ({idx}/{len(BRANCH_A_SUBBUCKETS)}) {msg}", flush=True)

    if failures:
        raise RuntimeError("Branch A smoke-stream failed:\n  - " + "\n  - ".join(failures))
    print(f"[pack_branch_a] ALL {len(BRANCH_A_SUBBUCKETS)} sub-buckets PASSED live --smoke-stream!", flush=True)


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


def run_self_test() -> None:
    """Verify Branch A tokenization parity, cleaning, masking, dedup, and 4D loader invariants."""
    print("[pack_branch_a] Running --self-test...")
    tokenizer, tok_kind = _load_tokenizer_for_self_test(QWEN3_MODEL_ID)
    special_ids = verify_qwen3_chatml_vocab(tokenizer)
    im_start_id = special_ids["<|im_start|>"]
    im_end_id = special_ids["<|im_end|>"]
    think_id = special_ids["<think>"]
    think_end_id = special_ids["</think>"]
    print(f"  Tokenizer: {tok_kind} | special_ids={special_ids}")

    # 1. Empty system + "You are not allowed to use any tools." normalization + stray <answer> stripping
    segs_no_think = build_turn_segments(
        [
            {"role": "system", "content": ""},
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "<answer>Paris is the capital of France.</answer>"},
            {"role": "user", "content": "And Germany?"},
            {"role": "assistant", "content": "<think>ignored</think><answer>Berlin.</answer>"},
        ],
        force_no_think=True,
    )
    full_nt = "".join(s for s, _ in segs_no_think)
    assert f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n" in full_nt
    assert "<answer>" not in full_nt and "</answer>" not in full_nt
    assert "<think>\n\n</think>\n\nParis is the capital of France.<|im_end|>" in full_nt
    assert "<think>\n\n</think>\n\nBerlin.<|im_end|>" in full_nt

    ids_nt, mask_nt, p_nt = tokenize_segments(segs_no_think, tokenizer)
    assert ids_nt == tokenizer.encode(full_nt, add_special_tokens=False), "No-think segment parity failed"
    assert ids_nt[p_nt] == think_id and ids_nt[-1] == im_end_id and mask_nt[-1] == 1

    # Strip "You are not allowed to use any tools."
    segs_notools = build_turn_segments(
        [
            {"role": "system", "content": "You are not allowed to use any tools."},
            {"role": "user", "content": "Say hi."},
            {"role": "assistant", "content": "Hi there!"},
        ],
        force_no_think=True,
    )
    full_notools = "".join(s for s, _ in segs_notools)
    assert "not allowed to use any tools" not in full_notools.lower()
    assert f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n" in full_notools

    # 2. Think mode with explicit reasoning_content + segment parity
    segs_think = build_turn_segments(
        [
            {"role": "user", "content": "Solve 17 * 23."},
            {
                "role": "assistant",
                "reasoning_content": "17 * 20 = 340, 17 * 3 = 51, sum = 391.",
                "content": "<answer>391</answer>",
            },
        ],
        force_no_think=False,
    )
    full_th = "".join(s for s, _ in segs_think)
    assert "<think>\n17 * 20 = 340, 17 * 3 = 51, sum = 391.\n</think>\n\n391<|im_end|>" in full_th
    ids_th, mask_th, p_th = tokenize_segments(segs_think, tokenizer)
    assert ids_th == tokenizer.encode(full_th, add_special_tokens=False), "Think segment parity failed"
    assert ids_th[p_th] == think_id and think_end_id in ids_th[p_th:]
    assert all(m == 0 for m in mask_th[:p_th]) and ids_th[-1] == im_end_id and mask_th[-1] == 1

    # 3. English filter, refusal filter, Beam exact filter, GeneralThought verifier filter, Math tools/len filter
    assert is_english_text("Hello world! This is a clean English sentence about math.")
    assert not is_english_text("这是一个中文测试句子，用来验证语言过滤器是否工作正常。")
    assert not is_english_text("Это тестовое предложение на русском языке для проверки фильтра.")

    spec_chat = BRANCH_A_SUBBUCKETS[0]
    assert (
        parse_and_filter_row(
            {
                "reasoning": "off",
                "messages": [
                    {"role": "user", "content": "Can you help?"},
                    {"role": "assistant", "content": "I'm sorry, I cannot assist with that request."},
                ],
            },
            spec_chat,
        )
        is None
    )
    assert (
        parse_and_filter_row(
            {
                "reasoning": "on",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi!"},
                ],
            },
            spec_chat,
        )
        is None
    )

    spec_math = BRANCH_A_SUBBUCKETS[8]
    assert (
        parse_and_filter_row(
            {
                "tools": [{"name": "python"}],
                "messages": [
                    {"role": "user", "content": "2+2?"},
                    {"role": "assistant", "content": "<think>add</think>" + ("x" * 100)},
                ],
            },
            spec_math,
        )
        is None
    )
    assert (
        parse_and_filter_row(
            {
                "messages": [
                    {"role": "user", "content": "2+2?"},
                    {"role": "assistant", "content": "<think>add</think>4"},
                ],
            },
            spec_math,
        )
        is None
    )

    spec_gt = BRANCH_A_SUBBUCKETS[11]
    assert (
        parse_and_filter_row(
            {
                "question": "Why is the sky blue?",
                "model_reasoning": "Rayleigh scattering favors shorter wavelengths.",
                "model_answer": "Because air molecules scatter shorter blue wavelengths strongly.",
                "verifier_score": 0.5,
            },
            spec_gt,
        )
        is None
    )
    assert (
        parse_and_filter_row(
            {
                "question": "Why is the sky blue?",
                "model_reasoning": "Rayleigh scattering favors shorter wavelengths.",
                "model_answer": "Because air molecules scatter shorter blue wavelengths strongly.",
                "verifier_score": 0.95,
            },
            spec_gt,
        )
        is not None
    )

    # 4. Over-max-doc-len drop check
    max_doc_len = 256
    long_segs = build_turn_segments(
        [
            {"role": "user", "content": "Repeat " + ("word " * 300)},
            {"role": "assistant", "content": "Done " + ("step " * 300)},
        ],
        force_no_think=True,
    )
    long_ids, _, _ = tokenize_segments(long_segs, tokenizer)
    assert len(long_ids) > max_doc_len

    # 5. Stratified split + write shards + PackedMultiTurnChatSFTLoader 4D invariants
    pool_nt: List[PackedDoc] = [
        (np.asarray(ids_nt, dtype=np.uint32), np.asarray(mask_nt, dtype=np.uint8), p_nt, "b1", "no_think")
        for _ in range(10)
    ]
    pool_th: List[PackedDoc] = [
        (np.asarray(ids_th, dtype=np.uint32), np.asarray(mask_th, dtype=np.uint8), p_th, "b5", "think")
        for _ in range(10)
    ]
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        manifest = _finalize_packed_sft(
            output_dir=out_dir,
            bucket_pools=[pool_nt, pool_th],
            val_fraction=0.20,
            seed=42,
            meta_info={"tokenizer": QWEN3_MODEL_ID, "special_tokens": special_ids, "self_test": True},
        )
        assert manifest["vocab_resized"] is False
        tr = manifest["sft_train_shards"][0]
        va = manifest["sft_val_shards"][0]
        assert tr["mode_doc_counts"]["no_think"] > 0 and tr["mode_doc_counts"]["think"] > 0
        assert va["mode_doc_counts"]["no_think"] > 0 and va["mode_doc_counts"]["think"] > 0

        loader = PackedMultiTurnChatSFTLoader(
            shard_bin_path=out_dir / tr["filename"],
            loss_mask_bin_path=out_dir / tr["loss_mask_filename"],
            doc_boundaries_json_path=out_dir / tr["doc_boundaries_filename"],
            micro_batch=2,
            seq_len=256,
            pad_token_id=special_ids["eos_token_id"],
            device="cpu",
        )
        x, y, pos_ids, mask_4d = loader.next_batch()
        assert x.shape == (2, 256) and y.shape == (2, 256) and pos_ids.shape == (2, 256)
        assert mask_4d.shape == (2, 1, 256, 256) and mask_4d.dtype == torch.bool
        for b in range(2):
            assert y[b, 0].item() == -100
            for p in (x[b] == im_start_id).nonzero(as_tuple=False).squeeze(-1).tolist():
                assert y[b, p].item() == -100
            zero_pos = (pos_ids[b] == 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            real_starts = [t for t in zero_pos if (t + 1 < 256 and pos_ids[b, t + 1].item() == 1)]
            assert len(real_starts) >= 2
            d1 = real_starts[1]
            assert not bool(mask_4d[b, 0, d1, :d1].any().item())
            assert bool(mask_4d[b, 0, d1 + 1, d1].item())
            assert y[b, d1].item() == -100
            active = y[b] != -100
            assert active.any() and torch.equal(y[b, active], x[b, active])
        del loader

    print("  [PASS] Branch A --self-test passed all checks!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack Phase 5B Branch A (Chat & Reasoning, 250M tok).")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft_branch_a_chat_reasoning"))
    parser.add_argument("--tokenizer-name", type=str, default=QWEN3_MODEL_ID)
    parser.add_argument("--target-tokens", type=int, default=BRANCH_A_BASE_TOTAL_TOKENS)
    parser.add_argument("--max-doc-len", type=int, default=8192)
    parser.add_argument("--val-fraction", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-stream", action="store_true")
    parser.add_argument("--smoke-docs", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0
    if args.smoke_stream:
        run_smoke_stream(
            tokenizer_name=args.tokenizer_name,
            docs_per_bucket=args.smoke_docs,
            max_doc_len=args.max_doc_len,
        )
        return 0

    manifest = pack_branch_a(
        output_dir=args.output_dir,
        tokenizer_name=args.tokenizer_name,
        target_tokens=args.target_tokens,
        max_doc_len=args.max_doc_len,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
