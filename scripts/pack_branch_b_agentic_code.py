#!/usr/bin/env python3
"""Offline SFT data packer for Phase 5B Branch B: Agentic, Tool-Use & Deep Code (220M tokens).

Produces `PackedMultiTurnChatSFTLoader`-compatible artifacts:
  - `sft_train_shard_0000.bin` (`uint32` `<u4`)
  - `sft_train_shard_0000.loss_mask.bin` (`uint8`)
  - `sft_train_shard_0000.meta.json` (`[[cursor, first_prompt_len, doc_len], ...]`)
  - `sft_train_shard_0000.doc_boundaries.json` (`[[cursor, doc_len, first_prompt_len], ...]`)
  - `sft_val_shard_0000.*`
  - `manifest.json`

Token-balanced 35% Tool Calling | 25% Agentic SWE/Terminal | 25% Deep Code `<think>` | 15% Chat/IF Anchor
using exact official Qwen3 tool-calling ChatML (`<tools>`, `<tool_call>`, `<tool_response>`, `<think>`)
with all 8 Qwen3 native special tokens verified and zero vocabulary resizing.
"""

from __future__ import annotations

import argparse
import copy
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
    "<tool_call>": 151657,
    "</tool_call>": 151658,
    "<tool_response>": 151665,
    "</tool_response>": 151666,
    "<think>": 151667,
    "</think>": 151668,
}

SWE_BASH_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command in the repository environment.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute.",
                }
            },
            "required": ["command"],
        },
    },
}

SWE_SYSTEM_PROMPT = (
    "You are an autonomous software engineering assistant. "
    "Inspect the repository, run commands via the bash tool, and resolve the issue cleanly."
)

_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
_ANY_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOOL_RESPONSE_WRAP_RE = re.compile(r"^\s*<tool_response>\s*(.*?)\s*</tool_response>\s*$", re.DOTALL)
_TOOLS_XML_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
_BASH_FENCE_RE = re.compile(r"```(?:bash|sh)?\s*\n(.*?)\n```", re.DOTALL)
_THOUGHT_PREFIX_RE = re.compile(r"^\s*THOUGHT\s*:\s*", re.IGNORECASE)
_NO_TOOLS_SENTENCE_RE = re.compile(r"you are not allowed to use any tools\.?", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_PYTHON_TO_JSON_TYPE: Dict[str, str] = {
    "dict": "object",
    "dictionary": "object",
    "map": "object",
    "str": "string",
    "int": "integer",
    "float": "number",
    "double": "number",
    "bool": "boolean",
    "list": "array",
    "tuple": "array",
    "set": "array",
    "none": "null",
}

# Stored doc tuple: (token_ids_u32, loss_mask_u8, first_prompt_len, bucket_name, pillar_tag)
PackedDoc = Tuple[np.ndarray, np.ndarray, int, str, str]


@dataclass(frozen=True)
class SubBucketSpec:
    name: str
    bucket_group: str
    pillar: str  # "tool_calling" | "agentic_swe_terminal" | "deep_code" | "chat_if_anchor"
    base_tokens: int  # at 220M total target
    dataset: str
    config: Optional[str] = None
    split: Optional[str] = None
    data_files: Optional[str] = None
    fallback_config: Optional[str] = None
    fallback_split: Optional[str] = None
    parser_kind: str = "tool_chat"
    require_reasoning_flag: Optional[str] = None
    require_think: bool = False
    relevance_max_fraction: Optional[float] = None


BRANCH_B_BASE_TOTAL_TOKENS = 220_000_000

BRANCH_B_SUBBUCKETS: Tuple[SubBucketSpec, ...] = (
    # --- Tool Calling (35% = 77.0M) ---
    # 1. 20% (44.0M)
    SubBucketSpec(
        name="b1_nemotron_agentic_v4_tool_calling",
        bucket_group="b1_tool_calling",
        pillar="tool_calling",
        base_tokens=44_000_000,
        dataset="nvidia/Nemotron-SFT-Agentic-v4",
        split="train",
        data_files="data/tool_calling.jsonl",
        parser_kind="tool_chat",
    ),
    # 2. 8% (17.6M)
    SubBucketSpec(
        name="b2_nemotron_agentic_v2_interactive",
        bucket_group="b2_interactive_agent",
        pillar="tool_calling",
        base_tokens=17_600_000,
        dataset="nvidia/Nemotron-SFT-Agentic-v2",
        split="train",
        data_files="data/interactive_agent.jsonl",
        parser_kind="tool_chat",
    ),
    # 3. 7% (15.4M)
    SubBucketSpec(
        name="b3_hermes_reasoning_tool_use",
        bucket_group="b3_hermes_tool",
        pillar="tool_calling",
        base_tokens=15_400_000,
        dataset="interstellarninja/hermes_reasoning_tool_use",
        split="train",
        parser_kind="hermes_tool",
        relevance_max_fraction=0.25,
    ),
    # --- Agentic SWE/Terminal (25% = 55.0M) ---
    # 4. 10% (22.0M)
    SubBucketSpec(
        name="b4_swe_smith_mini_agent_66k",
        bucket_group="b4_swe_smith",
        pillar="agentic_swe_terminal",
        base_tokens=22_000_000,
        dataset="Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k",
        split="train",
        parser_kind="swe_smith",
    ),
    # 5. 8% (17.6M)
    SubBucketSpec(
        name="b5_nemotron_cascade2_terminal_agent",
        bucket_group="b5_terminal_agent",
        pillar="agentic_swe_terminal",
        base_tokens=17_600_000,
        dataset="nvidia/Nemotron-Cascade-2-SFT-Data",
        config="terminal_agent",
        split="train",
        parser_kind="terminal_agent",
    ),
    # 6. 7% (15.4M)
    SubBucketSpec(
        name="b6_nemotron_cascade2_swe_agentless",
        bucket_group="b6_swe_agentless",
        pillar="agentic_swe_terminal",
        base_tokens=15_400_000,
        dataset="nvidia/Nemotron-Cascade-2-SFT-Data",
        split="train",
        data_files="swe/swe_agentless.jsonl",
        parser_kind="tool_chat",
        require_think=True,
    ),
    # --- Deep Code <think> (25% = 55.0M) ---
    # 7. 12% (26.4M)
    SubBucketSpec(
        name="b7_llama_nemotron_code_v1",
        bucket_group="b7_llama_nemotron_code",
        pillar="deep_code",
        base_tokens=26_400_000,
        dataset="nvidia/Llama-Nemotron-Post-Training-Dataset",
        split="train",
        data_files="SFT/code/code_v1.jsonl",
        parser_kind="llama_nemotron",
        require_reasoning_flag="on",
        require_think=True,
    ),
    # 8. 8% (17.6M)
    SubBucketSpec(
        name="b8_kodcode_v1_sft_r1",
        bucket_group="b8_kodcode",
        pillar="deep_code",
        base_tokens=17_600_000,
        dataset="KodCode/KodCode-V1-SFT-R1",
        split="train",
        parser_kind="kodcode",
        require_think=True,
    ),
    # 9. 5% (11.0M) — split_0 has full problem statements; split_1 has '-' input placeholders
    SubBucketSpec(
        name="b9_opencodereasoning",
        bucket_group="b9_opencodereasoning",
        pillar="deep_code",
        base_tokens=11_000_000,
        dataset="nvidia/OpenCodeReasoning",
        config="split_0",
        split="split_0",
        parser_kind="opencodereasoning",
        require_think=True,
    ),
    # --- Chat/IF Anchor (15% = 33.0M) ---
    # 10. 8% (17.6M)
    SubBucketSpec(
        name="b10a_smoltalk2_everyday_qwen3_think",
        bucket_group="b10_smoltalk2_anchor",
        pillar="chat_if_anchor",
        base_tokens=2_000_000,
        dataset="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
        parser_kind="smoltalk_anchor",
    ),
    SubBucketSpec(
        name="b10b_smoltalk2_systemchats_qwen3_think",
        bucket_group="b10_smoltalk2_anchor",
        pillar="chat_if_anchor",
        base_tokens=6_000_000,
        dataset="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="smoltalk_systemchats_Qwen3_32B_think",
        parser_kind="smoltalk_anchor",
    ),
    SubBucketSpec(
        name="b10c_smoltalk2_multiturn_if_think",
        bucket_group="b10_smoltalk2_anchor",
        pillar="chat_if_anchor",
        base_tokens=9_600_000,
        dataset="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="multi_turn_reasoning_if_think",
        parser_kind="smoltalk_anchor",
    ),
    # 11. 7% (15.4M)
    SubBucketSpec(
        name="b11a_nemotron_cascade2_if",
        bucket_group="b11_cascade2_anchor",
        pillar="chat_if_anchor",
        base_tokens=8_800_000,
        dataset="nvidia/Nemotron-Cascade-2-SFT-Data",
        config="instruction_following",
        split="train",
        parser_kind="tool_chat",
    ),
    SubBucketSpec(
        name="b11b_nemotron_cascade2_chat",
        bucket_group="b11_cascade2_anchor",
        pillar="chat_if_anchor",
        base_tokens=6_600_000,
        dataset="nvidia/Nemotron-Cascade-2-SFT-Data",
        config="chat",
        split="train",
        parser_kind="tool_chat",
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


def verify_qwen3_agentic_vocab(tokenizer: Any) -> Dict[str, int]:
    """Verify all 8 Qwen3 native special tokens exist with exact IDs and zero vocab resizing."""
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


def _coalesce_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    return str(val)


def _clean_system_content(text: str) -> str:
    cleaned = _NO_TOOLS_SENTENCE_RE.sub("", text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _normalize_schema_types(obj: Any) -> Any:
    """Recursively normalize Python-style JSON schema types (`dict`->`object`, `str`->`string`, etc.)."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k == "type" and isinstance(v, str):
                low = v.strip().lower()
                out[k] = _PYTHON_TO_JSON_TYPE.get(low, v)
            else:
                out[k] = _normalize_schema_types(v)
        return out
    if isinstance(obj, list):
        return [_normalize_schema_types(item) for item in obj]
    return obj


def _parse_tools_list(raw_tools: Any, normalize_types: bool = False) -> List[Any]:
    if not raw_tools:
        return []
    parsed: Any = raw_tools
    if isinstance(raw_tools, str):
        s = raw_tools.strip()
        if not s or s in ("[]", "null", "None", "{}"):
            return []
        try:
            parsed = json.loads(s)
        except Exception:
            # Try line-delimited JSON objects
            objs = []
            for line in s.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    objs.append(json.loads(line))
                except Exception:
                    continue
            parsed = objs

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    out: List[Any] = []
    for item in parsed:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except Exception:
                continue
        if isinstance(item, dict):
            out.append(_normalize_schema_types(item) if normalize_types else item)
    return out


def _normalize_tool_calls(raw_calls: Any) -> List[Dict[str, Any]]:
    """Normalize tool_calls list to `[{'name': str, 'arguments': str_or_obj}, ...]`."""
    if not raw_calls:
        return []
    if isinstance(raw_calls, str):
        try:
            raw_calls = json.loads(raw_calls)
        except Exception:
            return []
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list):
        return []

    out: List[Dict[str, Any]] = []
    for tc in raw_calls:
        if isinstance(tc, str):
            try:
                tc = json.loads(tc)
            except Exception:
                continue
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        args = fn.get("arguments")
        if args is None:
            args = fn.get("parameters", {})
        if isinstance(args, str):
            args_s = args.strip()
            if not args_s:
                args_s = "{}"
            else:
                try:
                    args_obj = json.loads(args_s)
                    args_s = json.dumps(args_obj, ensure_ascii=False)
                except Exception:
                    pass
            args_val: Any = args_s
        else:
            args_val = json.dumps(args, ensure_ascii=False)
        out.append({"name": name.strip(), "arguments": args_val})
    return out


def _extract_think_and_content(text: str, explicit_reasoning: Optional[str] = None) -> Tuple[str, str]:
    """Split optional `<think>...</think>` block cleanly without double-wrapping."""
    raw_text = _coalesce_str(text)
    if explicit_reasoning is not None and len(str(explicit_reasoning).strip()) > 0:
        m = _THINK_BLOCK_RE.match(raw_text)
        clean_content = m.group(2) if m is not None else raw_text
        return str(explicit_reasoning).strip(), clean_content.strip()

    m = _THINK_BLOCK_RE.match(raw_text)
    if m is not None:
        return m.group(1).strip(), m.group(2).strip()

    if "<think>" in raw_text and "</think>" in raw_text:
        found = _ANY_THINK_RE.search(raw_text)
        if found is not None:
            reasoning = found.group(1).strip()
            remainder = (raw_text[: found.start()] + "\n" + raw_text[found.end() :]).strip()
            return reasoning, remainder

    return "", raw_text.strip()


def _extract_inline_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract inline `<tool_call>...</tool_call>` blocks into structured tool_calls."""
    if "<tool_call>" not in text:
        return text, []
    found_calls: List[Dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        payload = match.group(1).strip()
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        found_calls.extend(_normalize_tool_calls([obj]))
    if not found_calls:
        return text, []
    cleaned = _TOOL_CALL_RE.sub("", text).strip()
    return cleaned, found_calls


def _strip_tool_response_wrapper(text: str) -> str:
    """Strip outer `<tool_response>...</tool_response>` so we never double-wrap."""
    s = _coalesce_str(text).strip()
    m = _TOOL_RESPONSE_WRAP_RE.match(s)
    if m is not None:
        return m.group(1).strip()
    return s


def _format_tool_call_xml(tc: Dict[str, Any]) -> str:
    name_json = json.dumps(str(tc["name"]), ensure_ascii=False)
    args = tc["arguments"]
    if isinstance(args, str):
        args_json = args
    else:
        args_json = json.dumps(args, ensure_ascii=False)
    return f'<tool_call>\n{{"name": {name_json}, "arguments": {args_json}}}\n</tool_call>'


def build_qwen3_tool_segments(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[Sequence[Any]] = None,
    *,
    default_system: str = DEFAULT_SYSTEM_PROMPT,
) -> List[Tuple[str, int]]:
    """Build exact official Qwen3 tool-calling ChatML `(text_segment, loss_mask_bit)` pairs.

    Matches `Qwen/Qwen3-0.6B-Base` `chat_template` without Jinja `None.lstrip()` crashes:
      - Coalesces `None` content/reasoning to `""`.
      - Drops empty leading `system` content cleanly.
      - Emits official `# Tools ... <tools>...</tools> ... <tool_call>...</tool_call><|im_end|>\\n`
        when `tools` is non-empty (`loss_mask=0`).
      - Groups consecutive `role="tool"` turns into ONE `<|im_start|>user` ... `<|im_end|>\\n` turn
        with `\\n<tool_response>\\n{content}\\n</tool_response>` per response (`loss_mask=0`).
      - Follows Qwen3 `last_query_index` rule for assistant `<think>` blocks.
      - Supervises assistant body + `<tool_call>` blocks + trailing `<|im_end|>` (`loss_mask=1`).
    """
    if not messages:
        return []

    norm_msgs: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "bot", "model"):
            role = "assistant"
        elif role in ("tool", "function", "observation"):
            role = "tool"
        elif role == "system":
            role = "system"
        else:
            continue

        content = _coalesce_str(msg.get("content") if "content" in msg else msg.get("value", ""))
        reasoning = _coalesce_str(
            msg.get("reasoning_content")
            if msg.get("reasoning_content") is not None
            else (msg.get("reasoning") if msg.get("reasoning") is not None else "")
        )
        tcalls = _normalize_tool_calls(msg.get("tool_calls"))

        if role == "system":
            cleaned_sys = _clean_system_content(content)
            if not cleaned_sys:
                continue
            norm_msgs.append({"role": "system", "content": cleaned_sys, "reasoning_content": "", "tool_calls": []})
        elif role == "user":
            u_text = content.strip()
            if not u_text:
                continue
            norm_msgs.append({"role": "user", "content": u_text, "reasoning_content": "", "tool_calls": []})
        elif role == "tool":
            t_text = _strip_tool_response_wrapper(content)
            norm_msgs.append({"role": "tool", "content": t_text, "reasoning_content": "", "tool_calls": []})
        else:
            rc, body = _extract_think_and_content(content, reasoning)
            if not tcalls and "<tool_call>" in body:
                body, inline_calls = _extract_inline_tool_calls(body)
                if inline_calls:
                    tcalls = inline_calls
            if not body and not tcalls and not rc:
                continue
            norm_msgs.append(
                {
                    "role": "assistant",
                    "content": body.strip(),
                    "reasoning_content": rc.strip(),
                    "tool_calls": tcalls,
                }
            )

    while norm_msgs and norm_msgs[-1]["role"] != "assistant":
        norm_msgs.pop()

    if (
        not norm_msgs
        or not any(m["role"] == "user" for m in norm_msgs)
        or not any(m["role"] == "assistant" for m in norm_msgs)
    ):
        return []

    tool_list = list(tools) if tools else []
    segments: List[Tuple[str, int]] = []

    # 1. System + <tools> header (loss_mask=0)
    lead_is_sys = norm_msgs[0]["role"] == "system"
    if tool_list:
        parts = ["<|im_start|>system\n"]
        if lead_is_sys:
            parts.append(norm_msgs[0]["content"] + "\n\n")
        parts.append(
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>"
        )
        for tool in tool_list:
            parts.append("\n" + json.dumps(tool, ensure_ascii=False))
        parts.append(
            "\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments "
            "within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n'
            "</tool_call><|im_end|>\n"
        )
        segments.append(("".join(parts), 0))
    else:
        if lead_is_sys:
            segments.append((f"<|im_start|>system\n{norm_msgs[0]['content']}<|im_end|>\n", 0))
        elif default_system:
            segments.append((f"<|im_start|>system\n{default_system}<|im_end|>\n", 0))

    # 2. Compute official Qwen3 `last_query_index`
    n_msgs = len(norm_msgs)
    last_query_index = n_msgs - 1
    for idx in range(n_msgs - 1, -1, -1):
        m = norm_msgs[idx]
        if m["role"] == "user":
            c = m["content"]
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                last_query_index = idx
                break

    # 3. Emit turns
    idx = 0
    while idx < n_msgs:
        m = norm_msgs[idx]
        role = m["role"]

        if role == "system":
            if idx > 0:
                segments.append((f"<|im_start|>system\n{m['content']}<|im_end|>\n", 0))
            idx += 1
            continue

        if role == "user":
            segments.append((f"<|im_start|>user\n{m['content']}<|im_end|>\n", 0))
            idx += 1
            continue

        if role == "tool":
            # Group consecutive tool responses into ONE <|im_start|>user ... <|im_end|>\n turn
            t_parts = ["<|im_start|>user"]
            while idx < n_msgs and norm_msgs[idx]["role"] == "tool":
                t_parts.append(f"\n<tool_response>\n{norm_msgs[idx]['content']}\n</tool_response>")
                idx += 1
            t_parts.append("<|im_end|>\n")
            segments.append(("".join(t_parts), 0))
            continue

        if role == "assistant":
            is_last = idx == (n_msgs - 1)
            body = m["content"].lstrip("\n")
            rc = m["reasoning_content"].strip()
            tcalls = m["tool_calls"]

            segments.append(("<|im_start|>assistant\n", 0))
            sup_parts: List[str] = []

            if idx > last_query_index:
                if is_last or rc:
                    if rc:
                        sup_parts.append(f"<think>\n{rc}\n</think>\n\n{body}")
                    else:
                        sup_parts.append(f"<think>\n\n</think>\n\n{body}")
                else:
                    sup_parts.append(body)
            else:
                # Historical assistant turn before last_query_index: omit historical <think>
                sup_parts.append(body)

            if tcalls:
                for tc_idx, tc in enumerate(tcalls):
                    if (tc_idx == 0 and body) or (tc_idx > 0):
                        sup_parts.append("\n")
                    sup_parts.append(_format_tool_call_xml(tc))

            sup_parts.append("<|im_end|>")
            segments.append(("".join(sup_parts), 1))
            if not is_last:
                segments.append(("\n", 0))
            idx += 1
            continue

        idx += 1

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


def compute_prompt_hash(messages: Sequence[Dict[str, Any]]) -> bytes:
    """Compute compact 16-byte SHA-256 digest over normalized user prompts for dedup."""
    parts = [
        _WHITESPACE_RE.sub(" ", _coalesce_str(m.get("content")).strip().lower())
        for m in messages
        if str(m.get("role", "")).lower() in ("user", "human")
    ]
    joined = "\n||\n".join(parts)
    return hashlib.sha256(joined.encode("utf-8", errors="ignore")).digest()[:16]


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
    return True


def _normalize_raw_messages(raw_msgs: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except Exception:
            return None
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None
    out: List[Dict[str, Any]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "").strip().lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "bot", "model"):
            role = "assistant"
        elif role in ("tool", "function", "observation"):
            role = "tool"
        elif role == "system":
            role = "system"
        else:
            continue
        content = m.get("content") if "content" in m else m.get("value", "")
        rc = m.get("reasoning_content")
        if rc is None:
            rc = m.get("reasoning")
        if rc is None:
            rc = m.get("thought")
        out.append(
            {
                "role": role,
                "content": _coalesce_str(content),
                "reasoning_content": _coalesce_str(rc),
                "tool_calls": _normalize_tool_calls(m.get("tool_calls")),
            }
        )
    return out if out else None


# ---------------------------------------------------------------------------
# Per-dataset parsers returning `(messages, tools, metadata_tags)`
# ---------------------------------------------------------------------------

def _parse_tool_chat_row(
    row: Dict[str, Any], spec: SubBucketSpec
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    if not _check_reasoning_flag(row, spec.require_reasoning_flag):
        return None
    msgs = _normalize_raw_messages(
        row.get("messages") or row.get("conversations") or row.get("conversation")
    )
    if not msgs:
        return None
    tools = _parse_tools_list(row.get("tools"))
    sys_col = row.get("system_prompt") or row.get("system")
    if isinstance(sys_col, str) and _clean_system_content(sys_col):
        if msgs[0]["role"] != "system":
            msgs = [{"role": "system", "content": sys_col, "reasoning_content": "", "tool_calls": []}] + msgs
    return msgs, tools, {}


def _strip_hermes_system_tool_boilerplate(sys_text: str) -> Tuple[str, List[Any]]:
    """Extract embedded `<tools>...</tools>` JSON from Hermes system prompt and strip boilerplate."""
    extracted_tools: List[Any] = []
    m = _TOOLS_XML_RE.search(sys_text)
    if m is not None:
        extracted_tools = _parse_tools_list(m.group(1), normalize_types=True)
        # Keep only custom instruction text before Hermes's standard tool preamble
        before = sys_text[: m.start()]
        for marker in (
            "# Tools",
            "You are a function calling AI model",
            "You are provided with function signatures",
        ):
            pos = before.find(marker)
            if pos != -1:
                before = before[:pos]
        cleaned_sys = _clean_system_content(before)
        return cleaned_sys, extracted_tools
    return _clean_system_content(sys_text), []


def _merge_consecutive_assistant_turns(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge and deduplicate consecutive `assistant` turns (common in Hermes ShareGPT exports)."""
    merged: List[Dict[str, Any]] = []
    for m in msgs:
        if m["role"] == "assistant" and merged and merged[-1]["role"] == "assistant":
            prev = merged[-1]
            # Exact duplicate drop
            if (
                prev["content"].strip() == m["content"].strip()
                and prev["reasoning_content"].strip() == m["reasoning_content"].strip()
                and prev["tool_calls"] == m["tool_calls"]
            ):
                continue
            # Merge reasoning, body, and tool_calls cleanly without duplicating identical text
            if m["reasoning_content"].strip() and m["reasoning_content"].strip() not in prev["reasoning_content"]:
                prev["reasoning_content"] = (
                    (prev["reasoning_content"] + "\n" + m["reasoning_content"]).strip()
                    if prev["reasoning_content"]
                    else m["reasoning_content"].strip()
                )
            if m["content"].strip() and m["content"].strip() not in prev["content"]:
                prev["content"] = (
                    (prev["content"] + "\n\n" + m["content"]).strip()
                    if prev["content"]
                    else m["content"].strip()
                )
            if m["tool_calls"]:
                seen_tc = {json.dumps(tc, sort_keys=True) for tc in prev["tool_calls"]}
                for tc in m["tool_calls"]:
                    key = json.dumps(tc, sort_keys=True)
                    if key not in seen_tc:
                        prev["tool_calls"].append(tc)
                        seen_tc.add(key)
        else:
            merged.append(copy.deepcopy(m))
    return merged


def _parse_hermes_tool_row(
    row: Dict[str, Any], spec: SubBucketSpec
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    del spec
    raw_msgs = _normalize_raw_messages(row.get("conversations") or row.get("messages"))
    if not raw_msgs:
        return None

    tools = _parse_tools_list(row.get("tools"), normalize_types=True)

    # Extract embedded tools from leading system prompt and clean Hermes boilerplate
    cleaned_msgs: List[Dict[str, Any]] = []
    for idx, m in enumerate(raw_msgs):
        if m["role"] == "system" and idx == 0:
            clean_sys, emb_tools = _strip_hermes_system_tool_boilerplate(m["content"])
            if not tools and emb_tools:
                tools = emb_tools
            if clean_sys:
                cleaned_msgs.append({"role": "system", "content": clean_sys, "reasoning_content": "", "tool_calls": []})
        elif m["role"] == "tool":
            cleaned_msgs.append(
                {
                    "role": "tool",
                    "content": _strip_tool_response_wrapper(m["content"]),
                    "reasoning_content": "",
                    "tool_calls": [],
                }
            )
        elif m["role"] == "assistant":
            rc, body = _extract_think_and_content(m["content"], m["reasoning_content"])
            tcalls = list(m["tool_calls"])
            if not tcalls and "<tool_call>" in body:
                body, inline_calls = _extract_inline_tool_calls(body)
                tcalls = inline_calls
            cleaned_msgs.append(
                {
                    "role": "assistant",
                    "content": body,
                    "reasoning_content": rc,
                    "tool_calls": tcalls,
                }
            )
        else:
            cleaned_msgs.append(m)

    cleaned_msgs = _merge_consecutive_assistant_turns(cleaned_msgs)

    # Detect relevance/abstention sample (explicit category or tools provided with zero tool calls)
    cat = str(row.get("category") or row.get("scenario") or row.get("task_type") or "").strip().lower()
    has_any_call = any(bool(m.get("tool_calls")) for m in cleaned_msgs if m["role"] == "assistant")
    is_relevance = ("relevance" in cat) or ("irrelevance" in cat) or ("abstain" in cat) or (bool(tools) and not has_any_call)

    return cleaned_msgs, tools, {"is_relevance": is_relevance}


def _convert_swe_smith_assistant_turn(content: str, existing_rc: str = "") -> Dict[str, Any]:
    """Convert SWE-smith `THOUGHT: ... ```bash ... ``` ` turn into Qwen3 `<think>` + `bash` tool_call."""
    rc = existing_rc.strip()
    text = content.strip()

    # Check if already contains <think>
    if not rc and "<think>" in text and "</think>" in text:
        rc, text = _extract_think_and_content(text)

    match = _BASH_FENCE_RE.search(text)
    if match is not None:
        before = text[: match.start()].strip()
        cmd = match.group(1).strip()
        after = text[match.end() :].strip()
        thought_from_before = _THOUGHT_PREFIX_RE.sub("", before).strip()
        if thought_from_before:
            rc = (rc + "\n" + thought_from_before).strip() if rc else thought_from_before
        tcalls = [{"name": "bash", "arguments": json.dumps({"command": cmd}, ensure_ascii=False)}] if cmd else []
        return {
            "role": "assistant",
            "content": after,
            "reasoning_content": rc,
            "tool_calls": tcalls,
        }

    # No bash fence (e.g., final response or summary turn)
    if _THOUGHT_PREFIX_RE.match(text):
        cleaned = _THOUGHT_PREFIX_RE.sub("", text).strip()
        return {
            "role": "assistant",
            "content": cleaned,
            "reasoning_content": rc,
            "tool_calls": [],
        }
    return {
        "role": "assistant",
        "content": text,
        "reasoning_content": rc,
        "tool_calls": [],
    }


def _parse_swe_smith_row(
    row: Dict[str, Any], spec: SubBucketSpec
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    del spec
    raw_msgs = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
    if not raw_msgs:
        return None

    out: List[Dict[str, Any]] = [
        {"role": "system", "content": SWE_SYSTEM_PROMPT, "reasoning_content": "", "tool_calls": []}
    ]
    seen_first_user = False
    converted_any_bash = False

    for m in raw_msgs:
        role = m["role"]
        if role == "system":
            # Replace SWE-smith THOUGHT/bash format instructions with Qwen3 tool system prompt
            continue
        if role == "user":
            c = m["content"].strip()
            if not c:
                continue
            if not seen_first_user:
                seen_first_user = True
                out.append({"role": "user", "content": c, "reasoning_content": "", "tool_calls": []})
            elif "<returncode>" in c or "<output>" in c:
                out.append({"role": "tool", "content": c, "reasoning_content": "", "tool_calls": []})
            else:
                out.append({"role": "user", "content": c, "reasoning_content": "", "tool_calls": []})
        elif role == "tool":
            out.append({"role": "tool", "content": m["content"].strip(), "reasoning_content": "", "tool_calls": []})
        elif role == "assistant":
            conv = _convert_swe_smith_assistant_turn(m["content"], m["reasoning_content"])
            if conv["tool_calls"]:
                converted_any_bash = True
            out.append(conv)

    if not converted_any_bash:
        return None
    return out, [SWE_BASH_TOOL], {}


def _parse_terminal_agent_row(
    row: Dict[str, Any], spec: SubBucketSpec
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    del spec
    raw_msgs = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
    if not raw_msgs:
        return None
    # Drop empty system prompts; preserve Terminus user/terminal-output turns (loss_mask=0)
    # and assistant <think> + JSON command turns (loss_mask=1)
    tools = _parse_tools_list(row.get("tools"))
    return raw_msgs, tools, {}


def _parse_llama_nemotron_row(
    row: Dict[str, Any], spec: SubBucketSpec
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    if not _check_reasoning_flag(row, spec.require_reasoning_flag):
        return None

    raw_input = row.get("input")
    raw_output = row.get("output")
    sys_prompt = row.get("system_prompt") or ""

    msgs: List[Dict[str, Any]] = []
    if isinstance(sys_prompt, str) and _clean_system_content(sys_prompt):
        msgs.append({"role": "system", "content": sys_prompt, "reasoning_content": "", "tool_calls": []})

    if isinstance(raw_input, list):
        parsed_in = _normalize_raw_messages(raw_input)
        if not parsed_in:
            return None
        if parsed_in[0]["role"] == "system" and msgs:
            msgs = parsed_in
        else:
            msgs.extend(parsed_in)
    elif isinstance(raw_input, str) and raw_input.strip():
        msgs.append({"role": "user", "content": raw_input.strip(), "reasoning_content": "", "tool_calls": []})
    else:
        fallback = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
        if not fallback:
            return None
        return fallback, [], {}

    if isinstance(raw_output, str) and raw_output.strip():
        msgs.append({"role": "assistant", "content": raw_output, "reasoning_content": "", "tool_calls": []})
    else:
        return None
    return msgs, [], {}


def _parse_kodcode_row(
    row: Dict[str, Any], spec: SubBucketSpec
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    del spec
    if str(row.get("r1_correctness")).strip().lower() != "true":
        return None

    msgs = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
    if msgs:
        return msgs, [], {}

    q = None
    for k in ("question", "prompt", "problem", "instruction"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            q = v.strip()
            break
    resp = None
    for k in ("r1_response", "response", "solution", "output", "completion"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            resp = v.strip()
            break
    rc = ""
    for k in ("r1_reasoning", "reasoning_content", "reasoning", "thought"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            rc = v.strip()
            break

    if not q or not resp:
        return None
    return (
        [
            {"role": "user", "content": q, "reasoning_content": "", "tool_calls": []},
            {"role": "assistant", "content": resp, "reasoning_content": rc, "tool_calls": []},
        ],
        [],
        {},
    )


def _parse_opencodereasoning_row(
    row: Dict[str, Any], spec: SubBucketSpec
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    del spec
    msgs = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
    if msgs:
        return msgs, [], {}

    q = None
    for k in ("input", "question", "problem", "prompt"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            q = v.strip()
            break
    out_text = None
    for k in ("output", "response", "solution", "completion"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            out_text = v.strip()
            break
    rc = ""
    for k in ("reasoning_content", "reasoning", "thought"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            rc = v.strip()
            break

    if not q or len(q) < 20 or q == "-" or not out_text:
        return None
    return (
        [
            {"role": "user", "content": q, "reasoning_content": "", "tool_calls": []},
            {"role": "assistant", "content": out_text, "reasoning_content": rc, "tool_calls": []},
        ],
        [],
        {},
    )


def _parse_smoltalk_anchor_row(
    row: Dict[str, Any], spec: SubBucketSpec
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    del spec
    msgs = _normalize_raw_messages(row.get("messages") or row.get("conversations"))
    if not msgs:
        return None

    # Inject `chat_template_kwargs.custom_instructions` if present (smoltalk_systemchats_Qwen3_32B_think)
    ctk = row.get("chat_template_kwargs")
    if isinstance(ctk, str):
        try:
            ctk = json.loads(ctk)
        except Exception:
            ctk = None
    if isinstance(ctk, dict):
        ci = ctk.get("custom_instructions")
        if isinstance(ci, str) and _clean_system_content(ci):
            if msgs[0]["role"] == "system":
                if ci.strip() not in msgs[0]["content"]:
                    msgs[0]["content"] = (msgs[0]["content"].strip() + "\n\n" + ci.strip()).strip()
            else:
                msgs = [{"role": "system", "content": ci.strip(), "reasoning_content": "", "tool_calls": []}] + msgs

    tools = _parse_tools_list(row.get("tools"))
    return msgs, tools, {}


_PARSERS: Dict[
    str,
    Callable[[Dict[str, Any], SubBucketSpec], Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]],
] = {
    "tool_chat": _parse_tool_chat_row,
    "hermes_tool": _parse_hermes_tool_row,
    "swe_smith": _parse_swe_smith_row,
    "terminal_agent": _parse_terminal_agent_row,
    "llama_nemotron": _parse_llama_nemotron_row,
    "kodcode": _parse_kodcode_row,
    "opencodereasoning": _parse_opencodereasoning_row,
    "smoltalk_anchor": _parse_smoltalk_anchor_row,
}


def parse_and_filter_row(
    row: Dict[str, Any],
    spec: SubBucketSpec,
) -> Optional[Tuple[List[Dict[str, Any]], List[Any], Dict[str, Any]]]:
    parser = _PARSERS[spec.parser_kind]
    res = parser(row, spec)
    if res is None:
        return None
    msgs, tools, tags = res

    if spec.require_think:
        has_think = False
        for m in msgs:
            if m["role"] == "assistant":
                rc, _ = _extract_think_and_content(m.get("content", ""), m.get("reasoning_content", ""))
                if rc:
                    has_think = True
                    break
        if not has_think:
            return None

    return msgs, tools, tags


def _open_hf_stream(
    dataset: str,
    config: Optional[str],
    split: Optional[str],
    data_files: Optional[str],
) -> Iterator[Dict[str, Any]]:
    from datasets import load_dataset

    kwargs: Dict[str, Any] = {"streaming": True}
    if split is not None:
        kwargs["split"] = split
    if data_files is not None:
        kwargs["data_files"] = data_files

    if config is not None:
        ds = load_dataset(dataset, config, **kwargs)
    else:
        ds = load_dataset(dataset, **kwargs)
    return iter(ds)


def _iter_spec_rows_with_fallback(spec: SubBucketSpec) -> Iterator[Dict[str, Any]]:
    """Yield rows from primary spec, falling back/supplementing from fallback_config/split if set."""
    primary_ok = False
    try:
        for row in _open_hf_stream(spec.dataset, spec.config, spec.split, spec.data_files):
            primary_ok = True
            yield row
    except Exception as exc:
        if spec.fallback_config is None and spec.fallback_split is None:
            raise
        print(
            f"  [WARN] Primary stream failed for {spec.name} ({exc}); falling back to "
            f"config={spec.fallback_config}, split={spec.fallback_split}",
            flush=True,
        )

    if spec.fallback_config is not None or spec.fallback_split is not None:
        if primary_ok:
            print(
                f"  [INFO] Supplementing {spec.name} from fallback "
                f"config={spec.fallback_config}, split={spec.fallback_split}",
                flush=True,
            )
        yield from _open_hf_stream(
            spec.dataset,
            spec.fallback_config,
            spec.fallback_split,
            None,
        )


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
    """Stream and collect documents for one Branch B sub-bucket until `target_tokens` is reached."""
    docs: List[PackedDoc] = []
    tokens_collected = 0
    relevance_tokens = 0
    non_relevance_tokens = 0
    relevance_cap = (
        int(round(target_tokens * spec.relevance_max_fraction))
        if (spec.relevance_max_fraction is not None and max_docs_override is None)
        else None
    )
    non_relevance_cap = (
        (target_tokens - int(round(target_tokens * (spec.relevance_max_fraction * 0.80))))
        if (spec.relevance_max_fraction is not None and max_docs_override is None)
        else None
    )

    raw_scanned = 0
    dropped_filter = 0
    dropped_dedup = 0
    dropped_len = 0
    dropped_quota = 0
    parity_checked = 0
    t0 = time.time()
    next_log_tok = 2_000_000

    for row in _iter_spec_rows_with_fallback(spec):
        raw_scanned += 1
        parsed = parse_and_filter_row(row, spec)
        if parsed is None:
            dropped_filter += 1
            continue
        msgs, tools, tags = parsed

        is_rel = bool(tags.get("is_relevance", False))
        if relevance_cap is not None and is_rel and relevance_tokens >= relevance_cap:
            dropped_quota += 1
            continue
        if non_relevance_cap is not None and (not is_rel) and non_relevance_tokens >= non_relevance_cap:
            # Reserve ~20% headroom for relevance/abstention samples when streaming Hermes
            dropped_quota += 1
            continue

        phash = compute_prompt_hash(msgs)
        if phash in seen_prompt_hashes:
            dropped_dedup += 1
            continue

        segs = build_qwen3_tool_segments(msgs, tools=tools)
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
            spec.pillar,
        )
        docs.append(doc_tuple)
        tokens_collected += len(ids)
        if is_rel:
            relevance_tokens += len(ids)
        else:
            non_relevance_tokens += len(ids)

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

    elapsed = time.time() - t0
    stats = {
        "name": spec.name,
        "bucket_group": spec.bucket_group,
        "pillar": spec.pillar,
        "dataset": spec.dataset,
        "config": spec.config,
        "split": spec.split,
        "data_files": spec.data_files,
        "target_tokens": int(target_tokens),
        "collected_tokens": int(tokens_collected),
        "collected_docs": int(len(docs)),
        "relevance_tokens": int(relevance_tokens),
        "raw_scanned": int(raw_scanned),
        "dropped_filter": int(dropped_filter),
        "dropped_dedup": int(dropped_dedup),
        "dropped_over_max_len": int(dropped_len),
        "dropped_quota": int(dropped_quota),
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
    pillar_doc_counts: Dict[str, int] = {}
    pillar_token_counts: Dict[str, int] = {}
    lengths: List[int] = []

    for ids, lmask, first_prompt_len, bname, pillar in docs:
        n = len(ids)
        tok_arr[cursor : cursor + n] = ids
        mask_arr[cursor : cursor + n] = lmask
        meta_records.append([cursor, int(first_prompt_len), n])
        boundary_records.append([cursor, n, int(first_prompt_len)])
        sup = int(lmask.sum())
        supervised_tokens += sup
        bucket_doc_counts[bname] = bucket_doc_counts.get(bname, 0) + 1
        bucket_token_counts[bname] = bucket_token_counts.get(bname, 0) + n
        pillar_doc_counts[pillar] = pillar_doc_counts.get(pillar, 0) + 1
        pillar_token_counts[pillar] = pillar_token_counts.get(pillar, 0) + n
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
        "pillar_doc_counts": pillar_doc_counts,
        "pillar_token_counts": pillar_token_counts,
        "pillar_token_ratios": {
            k: round(float(v / max(total_tokens, 1)), 5) for k, v in pillar_token_counts.items()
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
        "branch": "branch_b_agentic_code",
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


def pack_branch_b(
    output_dir: str | Path,
    tokenizer_name: str = QWEN3_MODEL_ID,
    target_tokens: int = BRANCH_B_BASE_TOTAL_TOKENS,
    max_doc_len: int = 8192,
    val_fraction: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pack Branch B (Agentic, Tool-Use & Deep Code, 220M tok) into uint32 SFT shards."""
    from transformers import AutoTokenizer

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    special_ids = verify_qwen3_agentic_vocab(tokenizer)
    im_end_id = special_ids["<|im_end|>"]

    scale = float(target_tokens) / float(BRANCH_B_BASE_TOTAL_TOKENS)
    seen_prompt_hashes: set[bytes] = set()
    bucket_pools: List[List[PackedDoc]] = []
    subbucket_stats: List[Dict[str, Any]] = []
    shortfall_by_pillar: Dict[str, int] = {}

    print(
        f"[pack_branch_b] Starting Branch B packing -> {out_path} "
        f"(target={target_tokens:,} tok, val_fraction={val_fraction}, max_doc_len={max_doc_len})",
        flush=True,
    )

    for idx, spec in enumerate(BRANCH_B_SUBBUCKETS):
        sub_target = max(1, int(round(spec.base_tokens * scale)))
        carry = shortfall_by_pillar.pop(spec.pillar, 0)
        if carry > 0:
            sub_target += carry
            print(
                f"[pack_branch_b] Carrying +{carry:,} pillar shortfall tokens into {spec.name} "
                f"(new target={sub_target:,})",
                flush=True,
            )

        print(
            f"\n[pack_branch_b] ({idx + 1}/{len(BRANCH_B_SUBBUCKETS)}) Collecting {spec.name} "
            f"[{spec.pillar}] target={sub_target / 1e6:.2f}M tok from {spec.dataset}",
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
            shortfall_by_pillar[spec.pillar] = shortfall_by_pillar.get(spec.pillar, 0) + shortfall
            print(
                f"  [WARN] {spec.name} exhausted stream short by {shortfall:,} tokens "
                f"({stats['collected_tokens']:,} / {sub_target:,})",
                flush=True,
            )
        else:
            print(
                f"  [OK] {spec.name}: {stats['collected_tokens']:,} tok, {stats['collected_docs']:,} docs "
                f"(scanned={stats['raw_scanned']:,}, dedup={stats['dropped_dedup']:,}, "
                f"over_len={stats['dropped_over_max_len']:,}, {stats['elapsed_sec']}s)",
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
        f"\n[pack_branch_b] DONE -> train={manifest['total_sft_train_tokens']:,} tok, "
        f"val={manifest['total_sft_val_tokens']:,} tok, "
        f"train_pillar_ratios={manifest['sft_train_shards'][0]['pillar_token_ratios']}",
        flush=True,
    )
    return manifest


def run_smoke_stream(
    tokenizer_name: str = QWEN3_MODEL_ID,
    docs_per_bucket: int = 3,
    max_doc_len: int = 8192,
) -> None:
    """Stream `docs_per_bucket` valid docs live from every Branch B HF sub-bucket."""
    from transformers import AutoTokenizer

    print(f"[pack_branch_b] Running live --smoke-stream ({docs_per_bucket} valid docs/sub-bucket)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    special_ids = verify_qwen3_agentic_vocab(tokenizer)
    im_end_id = special_ids["<|im_end|>"]
    print(f"  Verified all 8 special_ids={special_ids}", flush=True)

    seen_hashes: set[bytes] = set()
    failures: List[str] = []

    for idx, spec in enumerate(BRANCH_B_SUBBUCKETS, start=1):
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
                print(f"  [FAIL] ({idx}/{len(BRANCH_B_SUBBUCKETS)}) {msg}", flush=True)
            else:
                lens = [len(d[0]) for d in docs]
                print(
                    f"  [PASS] ({idx}/{len(BRANCH_B_SUBBUCKETS)}) {spec.name} [{spec.pillar}] "
                    f"got {len(docs)} docs, lens={lens}, scanned={stats['raw_scanned']}, "
                    f"time={stats['elapsed_sec']}s",
                    flush=True,
                )
        except Exception as exc:
            msg = f"{spec.name}: {exc}"
            failures.append(msg)
            print(f"  [FAIL] ({idx}/{len(BRANCH_B_SUBBUCKETS)}) {msg}", flush=True)

    if failures:
        raise RuntimeError("Branch B smoke-stream failed:\n  - " + "\n  - ".join(failures))
    print(f"[pack_branch_b] ALL {len(BRANCH_B_SUBBUCKETS)} sub-buckets PASSED live --smoke-stream!", flush=True)


class _OfflineMockQwen3AgenticTokenizer:
    """Deterministic offline mock tokenizer preserving all 8 exact Qwen3 special token IDs."""

    eos_token_id = QWEN3_EOS_TOKEN_ID
    unk_token_id = None

    _SPECIALS = {
        "<|endoftext|>": 151643,
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "<tool_call>": 151657,
        "</tool_call>": 151658,
        "<tool_response>": 151665,
        "</tool_response>": 151666,
        "<think>": 151667,
        "</think>": 151668,
    }
    _SPLIT_RE = re.compile(
        r"(<\|endoftext\|>|<\|im_start\|>|<\|im_end\|>|<tool_call>|</tool_call>|"
        r"<tool_response>|</tool_response>|<think>|</think>)"
    )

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
        return _OfflineMockQwen3AgenticTokenizer(), "offline_mock_qwen3_agentic"


def run_self_test() -> None:
    """Verify Branch B tool_call/tool_response masking, SWE-smith, Hermes dedup, parity & 4D loader."""
    print("[pack_branch_b] Running --self-test...")
    tokenizer, tok_kind = _load_tokenizer_for_self_test(QWEN3_MODEL_ID)
    special_ids = verify_qwen3_agentic_vocab(tokenizer)
    im_start_id = special_ids["<|im_start|>"]
    im_end_id = special_ids["<|im_end|>"]
    tc_start_id = special_ids["<tool_call>"]
    tc_end_id = special_ids["</tool_call>"]
    tr_start_id = special_ids["<tool_response>"]
    tr_end_id = special_ids["</tool_response>"]
    think_id = special_ids["<think>"]
    print(f"  Tokenizer: {tok_kind} | special_ids={special_ids}")

    # 1. Verify Qwen3 tool-calling template with None content, parallel tool calls, consecutive tool responses,
    #    and `last_query_index` historical-think omission.
    sample_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    tool_msgs = [
        {"role": "system", "content": ""},  # empty system must be dropped cleanly
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "<think>old thought</think>Hello!"},  # historical -> omit <think>
        {"role": "user", "content": "Check weather in NYC and LA."},
        {
            "role": "assistant",
            "content": None,  # must coalesce None -> "" without crash
            "reasoning_content": "Need two parallel weather lookups.",
            "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "NYC"}}},
                {"type": "function", "function": {"name": "get_weather", "arguments": '{"city": "LA"}'}},
            ],
        },
        {"role": "tool", "content": '{"temp": 72}'},
        {"role": "tool", "content": '<tool_response>\n{"temp": 80}\n</tool_response>'},  # no double wrap
        {
            "role": "assistant",
            "reasoning_content": "Both cities returned temperatures.",
            "content": "NYC is 72F and LA is 80F.",
        },
    ]
    segs = build_qwen3_tool_segments(tool_msgs, tools=sample_tools)
    full_str = "".join(s for s, _ in segs)
    assert full_str.startswith("<|im_start|>system\n# Tools\n\n")
    assert "old thought" not in full_str, "Historical <think> before last_query_index must be omitted!"
    assert "<tool_response>\n<tool_response>" not in full_str, "Double <tool_response> wrapping!"
    # Consecutive tool turns grouped under ONE <|im_start|>user
    assert full_str.count("<|im_start|>user\n<tool_response>") == 1
    assert full_str.count("<tool_response>") == 2 and full_str.count("</tool_response>") == 2
    assert full_str.count("<tool_call>") == 4  # 2 in system prompt + 2 parallel calls

    ids, lmask, p_len = tokenize_segments(segs, tokenizer)
    assert ids == tokenizer.encode(full_str, add_special_tokens=False), "Tool-call segment parity failed!"
    assert ids[-1] == im_end_id and lmask[-1] == 1
    # Verify ALL <tool_response> tokens are masked (0)
    for pos, tid in enumerate(ids):
        if tid in (tr_start_id, tr_end_id):
            assert lmask[pos] == 0, f"<tool_response> at {pos} must have loss_mask=0!"
    # Verify assistant <tool_call> tokens (after system prompt) are supervised (1)
    tc_positions = [pos for pos, tid in enumerate(ids) if tid == tc_start_id]
    assert len(tc_positions) == 4
    assert lmask[tc_positions[0]] == 0 and lmask[tc_positions[1]] == 0  # system prompt template
    assert lmask[tc_positions[2]] == 1 and lmask[tc_positions[3]] == 1  # assistant parallel calls
    assert tc_end_id in ids[tc_positions[2] :]

    # 2. Verify Hermes normalization (Python types -> JSON schema, dedup consecutive gpt turns, strip <tool_response>)
    hermes_row = {
        "category": "function_calling",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {
                        "type": "dict",
                        "properties": {"q": {"type": "str"}, "k": {"type": "int"}, "tags": {"type": "list"}},
                    },
                },
            }
        ],
        "conversations": [
            {
                "from": "system",
                "value": "Custom persona.\n# Tools\nYou are provided with function signatures\n<tools>\n[]\n</tools>",
            },
            {"from": "human", "value": "Search LoopedLLM"},
            {"from": "gpt", "value": '<think>search it</think><tool_call>{"name": "search", "arguments": {"q": "LoopedLLM"}}</tool_call>'},
            {"from": "gpt", "value": '<think>search it</think><tool_call>{"name": "search", "arguments": {"q": "LoopedLLM"}}</tool_call>'},
            {"from": "tool", "value": "<tool_response>\nFound 1 hit\n</tool_response>"},
            {"from": "gpt", "value": "<think>summarize</think>Found 1 hit for LoopedLLM."},
        ],
    }
    h_parsed = parse_and_filter_row(hermes_row, BRANCH_B_SUBBUCKETS[2])
    assert h_parsed is not None
    h_msgs, h_tools, h_tags = h_parsed
    assert h_tags["is_relevance"] is False
    params = h_tools[0]["function"]["parameters"]
    assert params["type"] == "object" and params["properties"]["q"]["type"] == "string"
    assert params["properties"]["k"]["type"] == "integer" and params["properties"]["tags"]["type"] == "array"
    h_assts = [m for m in h_msgs if m["role"] == "assistant"]
    assert len(h_assts) == 2, f"Expected consecutive duplicate gpt turns merged/deduped, got {len(h_assts)}"
    h_segs = build_qwen3_tool_segments(h_msgs, tools=h_tools)
    h_full = "".join(s for s, _ in h_segs)
    assert "Custom persona.\n\n# Tools" in h_full
    h_ids, h_mask, h_plen = tokenize_segments(h_segs, tokenizer)
    assert h_ids == tokenizer.encode(h_full, add_special_tokens=False), "Hermes segment parity failed!"

    # 3. Verify SWE-smith THOUGHT + ```bash conversion to Qwen3 <think> + bash <tool_call> + <tool_response>
    swe_row = {
        "messages": [
            {"role": "system", "content": "Old THOUGHT / bash instructions"},
            {"role": "user", "content": "Fix bug in foo.py"},
            {"role": "assistant", "content": "THOUGHT: Inspect foo.py first.\n```bash\ncat foo.py\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>print(1/0)</output>"},
            {"role": "assistant", "content": "THOUGHT: Fix zero division.\n```bash\nsed -i 's|1/0|1/1|' foo.py\n```"},
        ]
    }
    s_parsed = parse_and_filter_row(swe_row, BRANCH_B_SUBBUCKETS[3])
    assert s_parsed is not None
    s_msgs, s_tools, _ = s_parsed
    assert len(s_tools) == 1 and s_tools[0]["function"]["name"] == "bash"
    assert any(m["role"] == "tool" and "<returncode>0</returncode>" in m["content"] for m in s_msgs)
    s_segs = build_qwen3_tool_segments(s_msgs, tools=s_tools)
    s_full = "".join(s for s, _ in s_segs)
    assert '<tool_call>\n{"name": "bash", "arguments": {"command": "cat foo.py"}}\n</tool_call>' in s_full
    assert "<tool_response>\n<returncode>0</returncode>\n<output>print(1/0)</output>\n</tool_response>" in s_full
    s_ids, s_mask, s_plen = tokenize_segments(s_segs, tokenizer)
    assert s_ids == tokenizer.encode(s_full, add_special_tokens=False), "SWE-smith segment parity failed!"
    assert s_ids[-1] == im_end_id and s_mask[-1] == 1

    # 4. Verify smoltalk systemchats custom_instructions injection + KodCode r1_correctness filter
    smol_row = {
        "chat_template_kwargs": {"custom_instructions": "Always reply in haiku."},
        "messages": [
            {"role": "user", "content": "Describe rain."},
            {"role": "assistant", "content": "<think>5-7-5</think>Soft drops from gray clouds\nDancing on the quiet roof\nEarth drinks and wakes up"},
        ],
    }
    sm_parsed = parse_and_filter_row(smol_row, BRANCH_B_SUBBUCKETS[10])
    assert sm_parsed is not None and sm_parsed[0][0]["role"] == "system"
    assert "Always reply in haiku." in sm_parsed[0][0]["content"]

    assert parse_and_filter_row({"r1_correctness": False, "question": "q", "r1_response": "<think>t</think>a"}, BRANCH_B_SUBBUCKETS[7]) is None
    assert parse_and_filter_row({"r1_correctness": "True", "question": "q", "r1_response": "<think>t</think>a"}, BRANCH_B_SUBBUCKETS[7]) is not None

    # 5. Write shards and verify PackedMultiTurnChatSFTLoader 4D mask invariants
    d1: PackedDoc = (np.asarray(ids, dtype=np.uint32), np.asarray(lmask, dtype=np.uint8), p_len, "b1", "tool_calling")
    d2: PackedDoc = (np.asarray(s_ids, dtype=np.uint32), np.asarray(s_mask, dtype=np.uint8), s_plen, "b4", "agentic_swe_terminal")
    d3: PackedDoc = (np.asarray(h_ids, dtype=np.uint32), np.asarray(h_mask, dtype=np.uint8), h_plen, "b3", "tool_calling")
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        manifest = _finalize_packed_sft(
            output_dir=out_dir,
            bucket_pools=[[d1] * 8, [d2] * 8, [d3] * 8],
            val_fraction=0.20,
            seed=42,
            meta_info={"tokenizer": QWEN3_MODEL_ID, "special_tokens": special_ids, "self_test": True},
        )
        assert manifest["vocab_resized"] is False
        tr = manifest["sft_train_shards"][0]
        loader = PackedMultiTurnChatSFTLoader(
            shard_bin_path=out_dir / tr["filename"],
            loss_mask_bin_path=out_dir / tr["loss_mask_filename"],
            doc_boundaries_json_path=out_dir / tr["doc_boundaries_filename"],
            micro_batch=2,
            seq_len=1024,
            pad_token_id=special_ids["eos_token_id"],
            device="cpu",
        )
        try:
            x, y, pos_ids, mask_4d = loader.next_batch()
            assert x.shape == (2, 1024) and y.shape == (2, 1024) and pos_ids.shape == (2, 1024)
            assert mask_4d.shape == (2, 1, 1024, 1024) and mask_4d.dtype == torch.bool
            for b in range(2):
                assert y[b, 0].item() == -100
                for p in (x[b] == im_start_id).nonzero(as_tuple=False).squeeze(-1).tolist():
                    assert y[b, p].item() == -100
                for p in (x[b] == tr_start_id).nonzero(as_tuple=False).squeeze(-1).tolist():
                    assert y[b, p].item() == -100
                zero_pos = (pos_ids[b] == 0).nonzero(as_tuple=False).squeeze(-1).tolist()
                real_starts = [t for t in zero_pos if (t + 1 < 1024 and pos_ids[b, t + 1].item() == 1)]
                assert len(real_starts) >= 2
                second = real_starts[1]
                assert not bool(mask_4d[b, 0, second, :second].any().item())
                assert bool(mask_4d[b, 0, second + 1, second].item())
                assert y[b, second].item() == -100
                active = y[b] != -100
                assert active.any() and torch.equal(y[b, active], x[b, active])
        finally:
            del loader

    assert think_id == 151667
    print("  [PASS] Branch B --self-test passed all checks!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack Phase 5B Branch B (Agentic & Code, 220M tok).")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft_branch_b_agentic_code"))
    parser.add_argument("--tokenizer-name", type=str, default=QWEN3_MODEL_ID)
    parser.add_argument("--target-tokens", type=int, default=BRANCH_B_BASE_TOTAL_TOKENS)
    parser.add_argument("--max-doc-len", type=int, default=8192)
    parser.add_argument("--val-fraction", type=float, default=0.05)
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

    manifest = pack_branch_b(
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
