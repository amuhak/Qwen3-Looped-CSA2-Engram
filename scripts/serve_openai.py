#!/usr/bin/env python3
"""OpenAI-compatible API server (/v1) + built-in Web Chat UI (/) for Qwen3-Looped-CSA2-Engram.

Usage:
  python scripts/serve_openai.py \
    --ckpt checkpoints/stage4_20b_flagship_grpo_best_ouro.pt \
    --host 127.0.0.1 --port 8001
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_benchmarks_qwen3 import (  # noqa: E402
    build_left_padded_batch,
    get_stop_token_ids,
    parse_qwen3_tool_calls,
    strip_think_block,
)
from fast_inference import FastLoopedDecoder  # noqa: E402
from looped_qwen3.csa2 import enable_csa2_indexers  # noqa: E402
from train_stage3_fp4_and_sft import load_stage_checkpoint_smart  # noqa: E402


# ---------------------------------------------------------------------------
# Request / Response Schemas (OpenAI /v1 compatible + Looped extensions)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "qwen3-looped-csa2-engram-20b"
    messages: List[ChatMessage]
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=2048, ge=1, le=16384)
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    # Looped + Ouro extensions (can be passed top-level or via extra_body)
    q_threshold: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    num_loops: Optional[int] = Field(default=None, ge=1, le=3)
    enable_thinking: Optional[bool] = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "qwen3-looped-csa2-engram-20b"
    prompt: Union[str, List[str]]
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=512, ge=1, le=16384)
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    q_threshold: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    num_loops: Optional[int] = Field(default=None, ge=1, le=3)


# ---------------------------------------------------------------------------
# Engine Wrapper around FastLoopedDecoder
# ---------------------------------------------------------------------------

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*.*?\s*</tool_call>", re.DOTALL)


def _flatten_content(content: Optional[Union[str, List[Dict[str, Any]]]]) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: List[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    return "".join(parts)


def _serialize_assistant_tool_calls(tool_calls: Sequence[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name", "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = raw_args
        else:
            args_obj = raw_args
        payload = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
        blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks)


def format_messages_chatml(
    messages: Sequence[ChatMessage],
    enable_thinking: bool = True,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
) -> str:
    """Official Qwen3 ChatML + native `<tools>` / `<tool_call>` / `<tool_response>` formatter."""
    use_tools = bool(tools) and (tool_choice != "none")

    sys_chunks: List[str] = []
    non_sys: List[ChatMessage] = []
    for m in messages:
        role = (m.role or "user").strip().lower()
        if role in ("system", "developer"):
            txt = _flatten_content(m.content).strip()
            if txt:
                sys_chunks.append(txt)
        else:
            non_sys.append(m)

    parts: List[str] = []
    if sys_chunks or use_tools:
        parts.append("<|im_start|>system\n")
        if sys_chunks:
            parts.append("\n\n".join(sys_chunks))
            if use_tools:
                parts.append("\n\n")
        if use_tools and tools is not None:
            parts.append(
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>"
            )
            for t in tools:
                wt = t if ("type" in t and "function" in t) else {"type": "function", "function": t}
                parts.append("\n" + json.dumps(wt, ensure_ascii=False))
            parts.append(
                "\n</tools>\n\n"
                "For each function call, return a json object with function name and arguments "
                "within <tool_call></tool_call> XML tags:\n"
                "<tool_call>\n"
                '{"name": <function-name>, "arguments": <args-json-object>}\n'
                "</tool_call>"
            )
            if tool_choice == "required":
                parts.append("\n\nYou MUST call at least one of the provided tools to answer the user.")
            elif isinstance(tool_choice, dict):
                forced_name = (tool_choice.get("function") or {}).get("name")
                if forced_name:
                    parts.append(f"\n\nYou MUST call the function `{forced_name}` using <tool_call></tool_call> tags.")
        parts.append("<|im_end|>\n")

    i = 0
    while i < len(non_sys):
        m = non_sys[i]
        role = (m.role or "user").strip().lower()
        if role == "tool":
            # Group consecutive tool responses inside one user turn per official Qwen3 template
            resp_blocks: List[str] = []
            while i < len(non_sys) and (non_sys[i].role or "").strip().lower() == "tool":
                tm = non_sys[i]
                t_body = _flatten_content(tm.content)
                resp_blocks.append(f"<tool_response>\n{t_body}\n</tool_response>")
                i += 1
            parts.append("<|im_start|>user\n" + "\n".join(resp_blocks) + "<|im_end|>\n")
            continue

        text = _flatten_content(m.content)
        if role == "assistant" and m.tool_calls:
            tc_xml = _serialize_assistant_tool_calls(m.tool_calls)
            body = f"{text}\n{tc_xml}" if text.strip() else tc_xml
            parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
        i += 1

    parts.append("<|im_start|>assistant\n")
    if not enable_thinking:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


def _extract_openai_tool_calls(raw_text: str) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Parse native Qwen3 `<tool_call>` blocks into OpenAI `tool_calls` format."""
    stripped = strip_think_block(raw_text)
    visible = stripped[0] if isinstance(stripped, tuple) else stripped
    parsed, _malformed = parse_qwen3_tool_calls(visible)
    if not parsed:
        # Fallback: also inspect full raw_text in case a model emitted <tool_call> without closing </think>
        parsed, _malformed = parse_qwen3_tool_calls(raw_text)
    if not parsed:
        return raw_text, []

    openai_calls: List[Dict[str, Any]] = []
    for c in parsed:
        openai_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": c["name"],
                    "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                },
            }
        )
    cleaned = _TOOL_CALL_TAG_RE.sub("", raw_text).strip()
    return (cleaned if cleaned else None), openai_calls


def _sample_token(logits_1d: torch.Tensor, temperature: float, top_p: float) -> int:
    raw = logits_1d.float()
    if temperature <= 1e-5:
        return int(raw.argmax(dim=-1).item())
    scaled = raw / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = probs.cumsum(dim=-1)
        remove = cumprobs > float(top_p)
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1)
        return int(sorted_idx.gather(-1, sampled).item())
    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


class _NativeCUDAGraphRunner:
    """Zero-compiler native torch.cuda.CUDAGraph runner for B=1 FastLoopedDecoder steps.

    Captures 5 static graphs (prelude, core[0..R-1], coda) bound to a specific static_state
    buffer pool entry. Works natively on both Windows and Linux with zero Inductor/C++ overhead.
    """

    def __init__(self, decoder: FastLoopedDecoder, state: Dict[str, Any], max_loops: int = 3) -> None:
        m = decoder.model
        device = state["cur_pos"].device
        dtype = m.embed_tokens.weight.dtype
        H = int(m.config.hidden_size)
        self.state_id = id(state["core_k"][0])
        self.max_loops = int(max_loops)
        self.cur_tok_buf = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.h_in_buf = torch.zeros((1, 1, H), dtype=dtype, device=device)
        self.final_h_buf = torch.zeros((1, 1, H), dtype=dtype, device=device)

        decoder._ensure_loop_modules(self.max_loops)
        loc_k_rings = state.get("local_k_ring_by_loop")
        loc_v_rings = state.get("local_v_ring_by_loop")
        loc_valid_ring = state.get("local_valid_ring")

        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device=device))
        with torch.no_grad(), torch.cuda.stream(s):
            for _ in range(3):
                h_anc_w, cos_w, sin_w, ek_w, ev_w = decoder._prelude_mod(
                    self.cur_tok_buf,
                    state["cur_pos"],
                    state["write_idx"],
                    state["tok_hist"],
                    state["valid_keys"],
                    state["prelude_k"],
                    state["prelude_v"],
                    loc_valid_ring,
                )
            for r in range(self.max_loops):
                for _ in range(3):
                    decoder._core_mods[r](
                        self.h_in_buf,
                        h_anc_w,
                        cos_w,
                        sin_w,
                        state["write_idx"],
                        state["valid_keys"],
                        state["core_k"],
                        state["core_v"],
                        state["core_k_idx"],
                        ek_w,
                        ev_w,
                        state["engram_conv_by_loop"][r],
                        state["local_offsets"],
                        (loc_k_rings[r] if loc_k_rings is not None else None),
                        (loc_v_rings[r] if loc_v_rings is not None else None),
                        loc_valid_ring,
                    )
            for _ in range(3):
                decoder._coda_mod(
                    self.final_h_buf,
                    cos_w,
                    sin_w,
                    state["write_idx"],
                    state["valid_keys"],
                    state["coda_k"],
                    state["coda_v"],
                )
        torch.cuda.current_stream(device=device).wait_stream(s)

        # Share ONE CUDA Graph memory pool across all 5 graphs so scratch buffers never duplicate.
        self.graph_pool = torch.cuda.graph_pool_handle()

        self.g_pre = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.g_pre, pool=self.graph_pool):
            self.h_anc_buf, self.cos_buf, self.sin_buf, self.ek_buf, self.ev_buf = decoder._prelude_mod(
                self.cur_tok_buf,
                state["cur_pos"],
                state["write_idx"],
                state["tok_hist"],
                state["valid_keys"],
                state["prelude_k"],
                state["prelude_v"],
                loc_valid_ring,
            )

        self.g_cores: List[torch.cuda.CUDAGraph] = []
        self.core_h_bufs: List[torch.Tensor] = []
        self.core_sp_bufs: List[torch.Tensor] = []
        for r in range(self.max_loops):
            gc_r = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(gc_r, pool=self.graph_pool):
                ho, sp = decoder._core_mods[r](
                    self.h_in_buf,
                    self.h_anc_buf,
                    self.cos_buf,
                    self.sin_buf,
                    state["write_idx"],
                    state["valid_keys"],
                    state["core_k"],
                    state["core_v"],
                    state["core_k_idx"],
                    self.ek_buf,
                    self.ev_buf,
                    state["engram_conv_by_loop"][r],
                    state["local_offsets"],
                    (loc_k_rings[r] if loc_k_rings is not None else None),
                    (loc_v_rings[r] if loc_v_rings is not None else None),
                    loc_valid_ring,
                )
            self.g_cores.append(gc_r)
            self.core_h_bufs.append(ho)
            self.core_sp_bufs.append(sp)

        self.g_coda = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.g_coda, pool=self.graph_pool):
            self.logits_buf = decoder._coda_mod(
                self.final_h_buf,
                self.cos_buf,
                self.sin_buf,
                state["write_idx"],
                state["valid_keys"],
                state["coda_k"],
                state["coda_v"],
            )
        torch.cuda.synchronize(device=device)

    @torch.no_grad()
    def decode_one_token(
        self, tok_id: int, state: Dict[str, Any], *, num_loops: int, q_threshold: float
    ) -> Tuple[torch.Tensor, int]:
        R = min(int(num_loops), self.max_loops)
        do_early_exit = (q_threshold < 1.0) and (R > 1)
        self.cur_tok_buf.fill_(int(tok_id))
        state["cur_pos"].add_(1)
        self.g_pre.replay()

        self.h_in_buf.copy_(self.h_anc_buf)
        rem = 1.0
        cdf = 0.0
        loops_run = 0
        exited = False
        for r in range(R):
            self.g_cores[r].replay()
            loops_run = r + 1
            if do_early_exit:
                sp = float(self.core_sp_bufs[r][0].item())
                p_r = rem * sp if r < R - 1 else rem
                rem = rem * (1.0 - sp)
                cdf += p_r
                if cdf >= q_threshold or r == R - 1:
                    self.final_h_buf.copy_(self.core_h_bufs[r])
                    exited = True
                    break
            if r < R - 1:
                self.h_in_buf.copy_(self.core_h_bufs[r])
        if not exited:
            self.final_h_buf.copy_(self.core_h_bufs[R - 1])

        self.g_coda.replay()
        state["write_idx"].add_(1)
        return self.logits_buf, loops_run


class LoopedServingEngine:
    def __init__(
        self,
        ckpt_path: Path,
        *,
        base_model_id: str = "Qwen/Qwen3-0.6B-Base",
        model_name: str = "qwen3-looped-csa2-engram-20b",
        csa2_mode: str = "sparse",
        default_q: float = 0.70,
        compile_decode: bool = False,
        use_cuda_graphs: bool = True,
        cache_bucket: int = 4096,
    ) -> None:
        from transformers import AutoTokenizer

        self.ckpt_path = ckpt_path
        self.model_name = model_name
        self.default_q = float(default_q)
        self.device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        self._lock = threading.Lock()

        print(f"[Server] Loading tokenizer from {base_model_id}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        self.tokenizer.padding_side = "left"
        self.stop_ids: set[int] = set()
        raw_stops = get_stop_token_ids(self.tokenizer)
        def _collect_ints(obj: Any) -> None:
            if isinstance(obj, int) and obj >= 0:
                self.stop_ids.add(obj)
            elif isinstance(obj, (list, tuple, set)):
                for item in obj:
                    _collect_ints(item)
        _collect_ints(raw_stops)
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                self.stop_ids.add(tid)

        print(f"[Server] Loading checkpoint {ckpt_path} onto {self.device} ({self.gpu_name})...", flush=True)
        t0 = time.perf_counter()
        self.model, self.ckpt_meta = load_stage_checkpoint_smart(
            ckpt_path,
            model_id=base_model_id,
            device=self.device,
            is_distributed=False,
            rank=0,
            use_fp8=False,
        )
        enable_csa2_indexers(self.model)
        self.model.config.csa2_mode = csa2_mode
        self.model.config.num_loops = 3
        self.model.eval()
        self.csa2_mode = csa2_mode

        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else (self.tokenizer.eos_token_id or 0)
        )
        self.decoder = FastLoopedDecoder(
            self.model,
            pad_token_id=int(pad_id),
            compile_decode=bool(compile_decode and self.device.type == "cuda"),
        )
        self.use_cuda_graphs = bool(use_cuda_graphs and self.device.type == "cuda" and not self.decoder.compile_decode)
        self.cache_bucket = int(cache_bucket)
        self._single_graph_runner: Optional[_NativeCUDAGraphRunner] = None

        # Capture ONE fixed-size CUDA Graph runner (default 16,384 tokens) with a shared pool.
        # Every request <= cache_bucket reuses this exact buffer+graph -> O(1) constant VRAM forever!
        if self.use_cuda_graphs:
            t_g = time.perf_counter()
            dummy_ids = torch.tensor([[int(pad_id)]], dtype=torch.long, device=self.device)
            dummy_mask = torch.ones((1, 1), dtype=torch.bool, device=self.device)
            dummy_pos = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            _, dummy_state = self.decoder.prefill_to_static_state(
                dummy_ids,
                dummy_mask,
                dummy_pos,
                max_new_tokens=max(1, self.cache_bucket - 2),
                cache_len_align=self.cache_bucket,
                q_threshold=self.default_q,
            )
            self._single_graph_runner = _NativeCUDAGraphRunner(self.decoder, dummy_state, max_loops=3)
            del dummy_ids, dummy_mask, dummy_pos, dummy_state
            torch.cuda.empty_cache()
            print(
                f"[Server] Captured single shared-pool CUDA Graph runner for cache_len={self.cache_bucket} "
                f"in {time.perf_counter() - t_g:.2f}s!",
                flush=True,
            )

        dt = time.perf_counter() - t0
        vram_gb = (
            torch.cuda.memory_allocated(self.device) / (1024.0 ** 3)
            if self.device.type == "cuda"
            else 0.0
        )
        vram_res = (
            torch.cuda.memory_reserved(self.device) / (1024.0 ** 3)
            if self.device.type == "cuda"
            else 0.0
        )
        print(
            f"[Server] Ready in {dt:.1f}s | device={self.gpu_name} | csa2_mode={csa2_mode} | "
            f"cuda_graphs={self.use_cuda_graphs} (bucket={self.cache_bucket}) | "
            f"VRAM={vram_gb:.2f} GB alloc / {vram_res:.2f} GB res | stop_ids={sorted(self.stop_ids)}",
            flush=True,
        )

    @torch.no_grad()
    def stream_generate(
        self,
        prompt_text: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.6,
        top_p: float = 0.95,
        q_threshold: Optional[float] = None,
        num_loops: Optional[int] = None,
        stop_strings: Optional[List[str]] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Yields streaming token deltas and a final summary event."""
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [self.tokenizer.eos_token_id or 0]
        prompt_len = len(prompt_ids)
        q_val = float(self.default_q if q_threshold is None else q_threshold)
        stops = [s for s in (stop_strings or []) if s]

        with self._lock:
            prev_loops = int(self.model.config.num_loops)
            R = int(num_loops) if num_loops is not None else 3
            self.model.config.num_loops = R
            dyn_state: Optional[Dict[str, Any]] = None
            state: Optional[Dict[str, Any]] = None
            logits: Optional[torch.Tensor] = None
            input_ids = attention_mask = position_ids = None
            try:
                t_start = time.perf_counter()
                input_ids, attention_mask, position_ids = build_left_padded_batch(
                    [prompt_ids], pad_token_id=self.decoder.pad_token_id, device=self.device
                )
                use_graph_path = (
                    self._single_graph_runner is not None
                    and prompt_len <= (self.cache_bucket - 32)
                )
                if use_graph_path:
                    eff_max_tokens = min(int(max_tokens), max(1, self.cache_bucket - prompt_len - 2))
                    logits, state = self.decoder.prefill_to_static_state(
                        input_ids,
                        attention_mask,
                        position_ids,
                        max_new_tokens=eff_max_tokens,
                        cache_len_align=self.cache_bucket,
                        q_threshold=q_val,
                    )
                    graph_runner = self._single_graph_runner
                else:
                    # Overflow (>cache_bucket prompt): run dynamic KV without mutating static pool or capturing new graphs
                    eff_max_tokens = int(max_tokens)
                    logits, dyn_state = self.decoder._prefill_helper.prefill_and_decode_step(
                        input_ids, attention_mask, position_ids, state=None, q_threshold=q_val
                    )
                    graph_runner = None
                del input_ids, attention_mask, position_ids
                input_ids = attention_mask = position_ids = None
                t_prefill = time.perf_counter()

                generated_ids: List[int] = []
                emitted_text = ""
                finish_reason = "length"
                loop_hist = [0] * R
                tok_loops_sum = 0.0
                tok_count = 0

                active_st = state if state is not None else dyn_state
                assert active_st is not None and logits is not None
                prefill_tl = active_st.get("last_step_token_loops")
                if prefill_tl is not None and prefill_tl.ndim == 2:
                    lp0 = max(1, min(R, int(round(float(prefill_tl[0, -1].item())))))
                else:
                    lp0 = R
                last_lp = lp0

                for step in range(eff_max_tokens):
                    tok_id = _sample_token(logits[0], temperature, top_p)
                    if tok_id in self.stop_ids:
                        finish_reason = "stop"
                        break

                    generated_ids.append(tok_id)
                    lp = lp0 if step == 0 else last_lp
                    loop_hist[lp - 1] += 1
                    tok_loops_sum += float(lp)
                    tok_count += 1

                    # Incremental UTF-8 safe decode (avoid splitting multi-byte chars)
                    full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                    # Check custom stop strings
                    hit_stop = False
                    if stops:
                        for s in stops:
                            idx = full_text.find(s)
                            if idx != -1:
                                full_text = full_text[:idx]
                                finish_reason = "stop"
                                hit_stop = True
                                break

                    if not full_text.endswith("\ufffd") and len(full_text) > len(emitted_text):
                        delta = full_text[len(emitted_text) :]
                        emitted_text = full_text
                        yield {"type": "delta", "text": delta}

                    if hit_stop or step + 1 >= eff_max_tokens:
                        break

                    if graph_runner is not None and state is not None:
                        logits, last_lp = graph_runner.decode_one_token(
                            tok_id, state, num_loops=R, q_threshold=q_val
                        )
                    elif dyn_state is not None:
                        next_t = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
                        next_mask = torch.ones((1, 1), dtype=torch.bool, device=self.device)
                        next_pos = (dyn_state["last_pos"] + 1).unsqueeze(1)
                        logits, dyn_state = self.decoder._prefill_helper.prefill_and_decode_step(
                            next_t, next_mask, next_pos, state=dyn_state, q_threshold=q_val
                        )
                        stl = dyn_state.get("last_step_token_loops")
                        last_lp = max(1, min(R, int(round(float(stl[0, -1].item()))))) if stl is not None else R
                    elif state is not None:
                        next_t = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
                        logits = self.decoder.decode_one_token(next_t, state, q_threshold=q_val)
                        stl = state.get("last_step_token_loops")
                        last_lp = max(1, min(R, int(round(float(stl[0].item()))))) if stl is not None else R

                # Flush any remaining buffered characters
                final_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                if stops:
                    for s in stops:
                        idx = final_text.find(s)
                        if idx != -1:
                            final_text = final_text[:idx]
                            break
                if len(final_text) > len(emitted_text):
                    yield {"type": "delta", "text": final_text[len(emitted_text) :]}
                    emitted_text = final_text

                t_end = time.perf_counter()
                gen_sec = max(1e-6, t_end - t_prefill)
                total_sec = max(1e-6, t_end - t_start)
                comp_tokens = len(generated_ids)
                stats = {
                    "q_threshold": q_val,
                    "num_loops": R,
                    "avg_loops_per_token": round(tok_loops_sum / max(1, tok_count), 3),
                    "loop_exit_fracs": [round(c / max(1, tok_count), 4) for c in loop_hist],
                    "prefill_ms": round((t_prefill - t_start) * 1000.0, 1),
                    "decode_tok_per_sec": round(comp_tokens / gen_sec, 1),
                    "total_sec": round(total_sec, 2),
                }
                yield {
                    "type": "done",
                    "text": emitted_text,
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_len,
                    "completion_tokens": comp_tokens,
                    "stats": stats,
                }
            finally:
                self.model.config.num_loops = prev_loops
                del dyn_state, logits, input_ids, attention_mask, position_ids
                if self.device.type == "cuda":
                    res_b = torch.cuda.memory_reserved(self.device)
                    alloc_b = torch.cuda.memory_allocated(self.device)
                    if (res_b - alloc_b) > 1.5 * (1024.0 ** 3):
                        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Built-in Simple Modern Web Chat UI (served at /)
# ---------------------------------------------------------------------------

WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Qwen3-Looped-CSA2-Engram · Local Chat</title>
  <style>
    :root {
      --bg: #0b0f19;
      --panel: #111827;
      --panel-2: #182235;
      --ink: #f8fafc;
      --muted: #94a3b8;
      --border: #1f2937;
      --accent: #3b82f6;
      --accent-soft: rgba(59, 130, 246, 0.14);
      --emerald: #10b981;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); }
    .app { display: grid; grid-template-columns: 280px 1fr; height: 100vh; }
    @media (max-width: 820px) { .app { grid-template-columns: 1fr; } .sidebar { display: none; } }

    .sidebar {
      background: var(--panel);
      border-right: 1px solid var(--border);
      padding: 18px 16px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      overflow-y: auto;
    }
    .logo { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 0.94rem; }
    .logo-badge {
      width: 28px; height: 28px; border-radius: 8px;
      background: linear-gradient(135deg, #3b82f6, #8b5cf6);
      display: grid; place-items: center; font-family: var(--mono); font-size: 11px; color: #fff;
    }
    .status-pill {
      font-family: var(--mono); font-size: 0.72rem; color: var(--emerald);
      background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3);
      padding: 6px 10px; border-radius: 8px; line-height: 1.4;
    }
    .ctrl-group { display: flex; flex-direction: column; gap: 6px; }
    .ctrl-label { display: flex; justify-content: space-between; font-size: 0.76rem; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
    .ctrl-val { font-family: var(--mono); color: var(--ink); }
    input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
    select, textarea.sys-input {
      width: 100%; background: var(--panel-2); color: var(--ink); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px; font-family: var(--sans); font-size: 0.84rem;
    }
    textarea.sys-input { resize: vertical; min-height: 68px; }
    .toggle-row {
      display: flex; align-items: center; justify-content: space-between;
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-size: 0.84rem;
    }
    .btn {
      width: 100%; border: 1px solid var(--border); background: var(--panel-2); color: var(--ink);
      border-radius: 8px; padding: 9px 12px; font-size: 0.84rem; font-weight: 600; cursor: pointer;
    }
    .btn:hover { border-color: #334155; background: #1e293b; }
    .api-hint {
      margin-top: auto; font-family: var(--mono); font-size: 0.72rem; color: var(--muted);
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px; line-height: 1.5;
    }
    .api-hint a { color: #60a5fa; text-decoration: none; }

    /* Main Chat Area */
    .main { display: flex; flex-direction: column; height: 100vh; min-width: 0; }
    .header {
      height: 54px; border-bottom: 1px solid var(--border); padding: 0 20px;
      display: flex; align-items: center; justify-content: space-between; background: var(--panel);
    }
    .header-title { font-size: 0.9rem; font-weight: 600; }
    .header-sub { font-family: var(--mono); font-size: 0.75rem; color: var(--muted); }
    .messages { flex: 1; overflow-y: auto; padding: 24px 20px; display: flex; flex-direction: column; gap: 18px; }
    .msg { max-width: 820px; width: 100%; margin: 0 auto; display: flex; flex-direction: column; gap: 6px; }
    .msg-role { font-family: var(--mono); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
    .msg-bubble {
      padding: 14px 16px; border-radius: 12px; line-height: 1.62; font-size: 0.94rem;
      white-space: pre-wrap; word-break: break-word; border: 1px solid var(--border);
    }
    .msg.user .msg-bubble { background: var(--accent-soft); border-color: rgba(59,130,246,0.3); }
    .msg.assistant .msg-bubble { background: var(--panel); }

    details.think-box {
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      padding: 8px 12px; margin-bottom: 10px; font-size: 0.85rem; color: var(--muted);
    }
    details.think-box summary {
      cursor: pointer; font-family: var(--mono); font-size: 0.76rem; color: #93c5fd; font-weight: 600; user-select: none;
    }
    .think-content { margin-top: 8px; white-space: pre-wrap; border-top: 1px dashed var(--border); padding-top: 8px; }

    .telemetry {
      display: flex; flex-wrap: wrap; gap: 8px; font-family: var(--mono); font-size: 0.72rem; color: var(--muted);
    }
    .t-chip {
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 999px; padding: 2px 9px;
    }
    .t-chip strong { color: var(--emerald); }

    .composer-wrap {
      border-top: 1px solid var(--border); background: var(--panel); padding: 14px 20px 18px;
    }
    .composer {
      max-width: 820px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
    }
    .composer textarea {
      flex: 1; background: var(--panel-2); color: var(--ink); border: 1px solid var(--border);
      border-radius: 12px; padding: 12px 14px; font-family: var(--sans); font-size: 0.94rem;
      resize: none; min-height: 48px; max-height: 180px; outline: none;
    }
    .composer textarea:focus { border-color: var(--accent); }
    .send-btn {
      background: var(--accent); color: #fff; border: none; border-radius: 10px;
      padding: 12px 18px; font-weight: 600; font-size: 0.88rem; cursor: pointer; min-width: 84px;
    }
    .send-btn.stop { background: #dc2626; }
    .send-btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .welcome {
      max-width: 720px; margin: 48px auto; text-align: center; color: var(--muted);
    }
    .welcome h2 { color: var(--ink); margin: 0 0 8px; font-size: 1.35rem; }
    .prompt-chips { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 18px; }
    .prompt-chip {
      background: var(--panel); border: 1px solid var(--border); color: var(--ink);
      border-radius: 999px; padding: 7px 14px; font-size: 0.82rem; cursor: pointer;
    }
    .prompt-chip:hover { border-color: var(--accent); background: var(--accent-soft); }
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="logo">
        <span class="logo-badge">Q3L</span>
        <span>Qwen3-Looped 20B</span>
      </div>
      <div class="status-pill" id="healthBox">Connecting to /health...</div>

      <div class="ctrl-group">
        <label class="ctrl-label"><span>Ouro Early-Exit (q)</span><span class="ctrl-val" id="qVal">0.70</span></label>
        <select id="qSelect">
          <option value="0.5">0.50 — Fastest (2.55× speedup)</option>
          <option value="0.7" selected>0.70 — Balanced (2.35×)</option>
          <option value="0.85">0.85 — Conservative (2.15×)</option>
          <option value="1.0">1.00 — Fixed Full R=3</option>
        </select>
      </div>

      <div class="ctrl-group">
        <label class="ctrl-label"><span>Max Loops (R)</span><span class="ctrl-val" id="rVal">3</span></label>
        <select id="rSelect">
          <option value="3" selected>R = 3 (Full 68L depth)</option>
          <option value="2">R = 2 (48L depth)</option>
          <option value="1">R = 1 (28L base depth)</option>
        </select>
      </div>

      <label class="toggle-row">
        <span>Thinking Mode (<code>&lt;think&gt;</code>)</span>
        <input type="checkbox" id="thinkToggle" checked />
      </label>

      <div class="ctrl-group">
        <label class="ctrl-label"><span>Temperature</span><span class="ctrl-val" id="tempVal">0.60</span></label>
        <input type="range" id="tempRange" min="0" max="1.2" step="0.05" value="0.6" />
      </div>

      <div class="ctrl-group">
        <label class="ctrl-label"><span>Max Tokens</span><span class="ctrl-val" id="maxTokVal">1024</span></label>
        <input type="range" id="maxTokRange" min="128" max="4096" step="128" value="1024" />
      </div>

      <div class="ctrl-group">
        <label class="ctrl-label"><span>System Prompt</span></label>
        <textarea class="sys-input" id="sysPrompt">You are a helpful, concise AI assistant.</textarea>
      </div>

      <button class="btn" id="clearBtn" type="button">Clear Conversation</button>

      <div class="api-hint">
        OpenAI API Base URL:<br/>
        <strong style="color:#f8fafc;">http://localhost:8001/v1</strong><br/>
        Model: <code>qwen3-looped-csa2-engram-20b</code><br/>
        <a href="/report" target="_blank">Open Release Report ↗</a>
      </div>
    </aside>

    <main class="main">
      <div class="header">
        <div>
          <div class="header-title">Qwen3-Looped-CSA2-Engram · 20B Flagship</div>
          <div class="header-sub" id="headerSub">R=3 Depth-V2 · Cross-Loop CSA2 FP4 (10.67× KV) · Ouro Adaptive Early Exit</div>
        </div>
      </div>

      <div class="messages" id="messages">
        <div class="welcome" id="welcome">
          <h2>Local Qwen3-Looped-CSA2-Engram Playground</h2>
          <p>Live streaming from <code>/v1/chat/completions</code> on your local GPU with real-time Ouro early-exit loop telemetry.</p>
          <div class="prompt-chips">
            <button class="prompt-chip" type="button">Write a Python function to merge overlapping intervals with unit tests.</button>
            <button class="prompt-chip" type="button">A train leaves at 8:00 AM at 60 mph and another leaves 1.5 hours later at 80 mph. When do they meet?</button>
            <button class="prompt-chip" type="button">Explain how recurrent looping in Transformers saves parameters compared to deeper dense models.</button>
          </div>
        </div>
      </div>

      <div class="composer-wrap">
        <div class="composer">
          <textarea id="inputBox" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter for newline)"></textarea>
          <button class="send-btn" id="sendBtn" type="button">Send</button>
        </div>
      </div>
    </main>
  </div>

  <script>
    const messagesEl = document.getElementById("messages");
    const welcomeEl = document.getElementById("welcome");
    const inputBox = document.getElementById("inputBox");
    const sendBtn = document.getElementById("sendBtn");
    const qSelect = document.getElementById("qSelect");
    const rSelect = document.getElementById("rSelect");
    const thinkToggle = document.getElementById("thinkToggle");
    const tempRange = document.getElementById("tempRange");
    const maxTokRange = document.getElementById("maxTokRange");
    const sysPrompt = document.getElementById("sysPrompt");

    let history = [];
    let abortCtrl = null;

    qSelect.addEventListener("change", () => document.getElementById("qVal").textContent = Number(qSelect.value).toFixed(2));
    rSelect.addEventListener("change", () => document.getElementById("rVal").textContent = rSelect.value);
    tempRange.addEventListener("input", () => document.getElementById("tempVal").textContent = Number(tempRange.value).toFixed(2));
    maxTokRange.addEventListener("input", () => document.getElementById("maxTokVal").textContent = maxTokRange.value);

    async function loadHealth() {
      try {
        const res = await fetch("/health");
        const d = await res.json();
        document.getElementById("healthBox").innerHTML =
          `● ONLINE · ${d.gpu}<br/>Mode: ${d.csa2_mode} · VRAM: ${d.vram_gb} GB`;
      } catch {
        document.getElementById("healthBox").textContent = "Server offline";
      }
    }
    loadHealth();

    function renderAssistantContent(el, rawText, isStreaming) {
      el.innerHTML = "";
      const openIdx = rawText.indexOf("<think>");
      if (openIdx !== -1) {
        const closeIdx = rawText.indexOf("</think>", openIdx + 7);
        const thinkBody = closeIdx !== -1 ? rawText.slice(openIdx + 7, closeIdx).trim() : rawText.slice(openIdx + 7).trim();
        const answerBody = closeIdx !== -1 ? rawText.slice(closeIdx + 8).trimStart() : "";
        if (thinkBody.length > 0 || isStreaming) {
          const det = document.createElement("details");
          det.className = "think-box";
          if (closeIdx === -1 && isStreaming) det.open = true;
          const sum = document.createElement("summary");
          sum.textContent = closeIdx === -1 ? "Thinking..." : `Thought process (${thinkBody.length} chars)`;
          const tc = document.createElement("div");
          tc.className = "think-content";
          tc.textContent = thinkBody;
          det.appendChild(sum);
          det.appendChild(tc);
          el.appendChild(det);
        }
        const ans = document.createElement("div");
        ans.textContent = answerBody;
        el.appendChild(ans);
      } else {
        el.textContent = rawText;
      }
    }

    function addMsg(role, text) {
      if (welcomeEl) welcomeEl.style.display = "none";
      const wrap = document.createElement("div");
      wrap.className = `msg ${role}`;
      const rEl = document.createElement("div");
      rEl.className = "msg-role";
      rEl.textContent = role;
      const bEl = document.createElement("div");
      bEl.className = "msg-bubble";
      bEl.textContent = text;
      const tEl = document.createElement("div");
      tEl.className = "telemetry";
      wrap.appendChild(rEl);
      wrap.appendChild(bEl);
      wrap.appendChild(tEl);
      messagesEl.appendChild(wrap);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return { wrap, bEl, tEl };
    }

    async function sendMessage(overrideText) {
      if (abortCtrl) {
        abortCtrl.abort();
        abortCtrl = null;
        return;
      }
      const text = (overrideText !== undefined ? overrideText : inputBox.value).trim();
      if (!text) return;
      inputBox.value = "";
      inputBox.style.height = "auto";

      addMsg("user", text);
      history.push({ role: "user", content: text });

      const payloadMsgs = [];
      if (sysPrompt.value.trim()) payloadMsgs.push({ role: "system", content: sysPrompt.value.trim() });
      payloadMsgs.push(...history);

      const { bEl, tEl } = addMsg("assistant", "...");
      abortCtrl = new AbortController();
      sendBtn.textContent = "Stop";
      sendBtn.classList.add("stop");

      let fullText = "";
      try {
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: abortCtrl.signal,
          body: JSON.stringify({
            model: "qwen3-looped-csa2-engram-20b",
            messages: payloadMsgs,
            stream: true,
            temperature: Number(tempRange.value),
            top_p: 0.95,
            max_tokens: Number(maxTokRange.value),
            q_threshold: Number(qSelect.value),
            num_loops: Number(rSelect.value),
            enable_thinking: thinkToggle.checked
          })
        });
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (data === "[DONE]") continue;
            try {
              const obj = JSON.parse(data);
              const delta = obj.choices?.[0]?.delta?.content;
              if (delta) {
                fullText += delta;
                renderAssistantContent(bEl, fullText, true);
                messagesEl.scrollTop = messagesEl.scrollHeight;
              }
              if (obj.looped_stats) {
                const s = obj.looped_stats;
                const fr = (s.loop_exit_fracs || []).map((x, i) => `L${i+1}:${(x*100).toFixed(0)}%`).join(" ");
                tEl.innerHTML = `
                  <span class="t-chip"><strong>${s.decode_tok_per_sec} tok/s</strong></span>
                  <span class="t-chip">avg loops: <strong>${s.avg_loops_per_token}</strong> / ${s.num_loops} (q=${s.q_threshold})</span>
                  <span class="t-chip">${fr}</span>
                  <span class="t-chip">prefill ${s.prefill_ms} ms</span>
                `;
              }
            } catch {}
          }
        }
        renderAssistantContent(bEl, fullText, false);
        history.push({ role: "assistant", content: fullText });
      } catch (err) {
        if (err.name === "AbortError") {
          renderAssistantContent(bEl, fullText + "\n[stopped]", false);
        } else {
          bEl.textContent = "Error: " + err.message;
        }
      } finally {
        abortCtrl = null;
        sendBtn.textContent = "Send";
        sendBtn.classList.remove("stop");
      }
    }

    sendBtn.addEventListener("click", () => sendMessage());
    inputBox.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
    });
    inputBox.addEventListener("input", () => {
      inputBox.style.height = "auto";
      inputBox.style.height = Math.min(inputBox.scrollHeight, 180) + "px";
    });
    document.getElementById("clearBtn").addEventListener("click", () => {
      history = [];
      messagesEl.querySelectorAll(".msg").forEach(m => m.remove());
      if (welcomeEl) welcomeEl.style.display = "block";
    });
    document.querySelectorAll(".prompt-chip").forEach(btn => {
      btn.addEventListener("click", () => sendMessage(btn.textContent));
    });
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------

def create_app(engine: LoopedServingEngine) -> FastAPI:
    app = FastAPI(title="Qwen3-Looped-CSA2-Engram OpenAI Server", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def root_ui() -> HTMLResponse:
        return HTMLResponse(WEB_UI_HTML)

    @app.get("/report")
    def release_report() -> Any:
        report_path = _REPO_ROOT / "release_report.html"
        if not report_path.exists():
            raise HTTPException(status_code=404, detail="release_report.html not found")
        return FileResponse(report_path, media_type="text/html")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        vram = (
            round(torch.cuda.memory_allocated(engine.device) / (1024.0 ** 3), 2)
            if engine.device.type == "cuda"
            else 0.0
        )
        vram_res = (
            round(torch.cuda.memory_reserved(engine.device) / (1024.0 ** 3), 2)
            if engine.device.type == "cuda"
            else 0.0
        )
        return {
            "status": "ok",
            "model": engine.model_name,
            "checkpoint": str(engine.ckpt_path),
            "gpu": engine.gpu_name,
            "csa2_mode": engine.csa2_mode,
            "cuda_graphs": engine.use_cuda_graphs,
            "cache_bucket": engine.cache_bucket,
            "vram_gb": vram,
            "vram_reserved_gb": vram_res,
            "default_q_threshold": engine.default_q,
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_name,
                    "object": "model",
                    "created": now,
                    "owned_by": "looped-llm",
                },
                {
                    "id": f"{engine.model_name}-nothink",
                    "object": "model",
                    "created": now,
                    "owned_by": "looped-llm",
                },
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Any:
        model_id = req.model or engine.model_name
        use_thinking = (
            req.enable_thinking
            if req.enable_thinking is not None
            else ("nothink" not in model_id.lower())
        )
        has_tools = bool(req.tools) and (req.tool_choice != "none")
        prompt_text = format_messages_chatml(
            req.messages,
            enable_thinking=use_thinking,
            tools=req.tools,
            tool_choice=req.tool_choice,
        )
        stops = [req.stop] if isinstance(req.stop, str) else list(req.stop or [])
        max_toks = int(req.max_tokens or 2048)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if req.stream:
            def event_stream() -> Generator[str, None, None]:
                first_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first_chunk)}\n\n"

                # When tools are supplied, hold back `<tool_call>...` XML from delta.content
                # and emit spec-compliant `delta.tool_calls` chunks cleanly!
                tag_open = "<tool_call>"
                pending_buf = ""
                in_tool_zone = False

                for ev in engine.stream_generate(
                    prompt_text,
                    max_tokens=max_toks,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    q_threshold=req.q_threshold,
                    num_loops=req.num_loops,
                    stop_strings=stops,
                ):
                    if ev["type"] == "delta":
                        if not has_tools:
                            chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        elif not in_tool_zone:
                            pending_buf += ev["text"]
                            tag_idx = pending_buf.find(tag_open)
                            if tag_idx != -1:
                                pre = pending_buf[:tag_idx]
                                if pre:
                                    chunk = {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [{"index": 0, "delta": {"content": pre}, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(chunk)}\n\n"
                                pending_buf = ""
                                in_tool_zone = True
                            else:
                                # Keep up to len(tag_open)-1 trailing chars in case `<tool_call>` splits across tokens
                                keep_tail = 0
                                for k in range(min(len(tag_open) - 1, len(pending_buf)), 0, -1):
                                    if tag_open.startswith(pending_buf[-k:]):
                                        keep_tail = k
                                        break
                                emit_now = pending_buf[: len(pending_buf) - keep_tail] if keep_tail else pending_buf
                                pending_buf = pending_buf[len(emit_now) :]
                                if emit_now:
                                    chunk = {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [{"index": 0, "delta": {"content": emit_now}, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(chunk)}\n\n"
                    elif ev["type"] == "done":
                        finish_reason = ev["finish_reason"]
                        if has_tools:
                            if pending_buf and not in_tool_zone:
                                chunk = {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": {"content": pending_buf}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk)}\n\n"
                            _cleaned, tool_calls = _extract_openai_tool_calls(ev["text"])
                            if tool_calls:
                                finish_reason = "tool_calls"
                                print(
                                    f"[ToolCall stream] parsed {len(tool_calls)} call(s): "
                                    f"{[tc['function']['name'] for tc in tool_calls]}",
                                    flush=True,
                                )
                                for idx_tc, tc in enumerate(tool_calls):
                                    tc_chunk = {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {
                                                    "tool_calls": [
                                                        {
                                                            "index": idx_tc,
                                                            "id": tc["id"],
                                                            "type": "function",
                                                            "function": {
                                                                "name": tc["function"]["name"],
                                                                "arguments": tc["function"]["arguments"],
                                                            },
                                                        }
                                                    ]
                                                },
                                                "finish_reason": None,
                                            }
                                        ],
                                    }
                                    yield f"data: {json.dumps(tc_chunk)}\n\n"

                        final_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": ev["prompt_tokens"],
                                "completion_tokens": ev["completion_tokens"],
                                "total_tokens": ev["prompt_tokens"] + ev["completion_tokens"],
                            },
                            "looped_stats": ev["stats"],
                        }
                        yield f"data: {json.dumps(final_chunk)}\n\n"
                        yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # Non-streaming response
        final_ev: Optional[Dict[str, Any]] = None
        for ev in engine.stream_generate(
            prompt_text,
            max_tokens=max_toks,
            temperature=req.temperature,
            top_p=req.top_p,
            q_threshold=req.q_threshold,
            num_loops=req.num_loops,
            stop_strings=stops,
        ):
            if ev["type"] == "done":
                final_ev = ev
        assert final_ev is not None

        msg_obj: Dict[str, Any] = {"role": "assistant", "content": final_ev["text"]}
        finish_reason = final_ev["finish_reason"]
        if has_tools:
            cleaned_content, tool_calls = _extract_openai_tool_calls(final_ev["text"])
            if tool_calls:
                msg_obj["content"] = cleaned_content
                msg_obj["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
                print(
                    f"[ToolCall] parsed {len(tool_calls)} call(s): {[tc['function']['name'] for tc in tool_calls]}",
                    flush=True,
                )

        return JSONResponse(
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": final_ev["prompt_tokens"],
                    "completion_tokens": final_ev["completion_tokens"],
                    "total_tokens": final_ev["prompt_tokens"] + final_ev["completion_tokens"],
                },
                "looped_stats": final_ev["stats"],
            }
        )

    @app.post("/v1/completions")
    def completions(req: CompletionRequest) -> Any:
        prompt_text = req.prompt if isinstance(req.prompt, str) else (req.prompt[0] if req.prompt else "")
        stops = [req.stop] if isinstance(req.stop, str) else list(req.stop or [])
        max_toks = int(req.max_tokens or 512)
        cid = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_id = req.model or engine.model_name

        if req.stream:
            def event_stream() -> Generator[str, None, None]:
                for ev in engine.stream_generate(
                    prompt_text,
                    max_tokens=max_toks,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    q_threshold=req.q_threshold,
                    num_loops=req.num_loops,
                    stop_strings=stops,
                ):
                    if ev["type"] == "delta":
                        chunk = {
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": ev["text"], "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif ev["type"] == "done":
                        final_chunk = {
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": "", "finish_reason": ev["finish_reason"]}],
                            "looped_stats": ev["stats"],
                        }
                        yield f"data: {json.dumps(final_chunk)}\n\n"
                        yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        final_ev: Optional[Dict[str, Any]] = None
        for ev in engine.stream_generate(
            prompt_text,
            max_tokens=max_toks,
            temperature=req.temperature,
            top_p=req.top_p,
            q_threshold=req.q_threshold,
            num_loops=req.num_loops,
            stop_strings=stops,
        ):
            if ev["type"] == "done":
                final_ev = ev
        assert final_ev is not None
        return JSONResponse(
            {
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "text": final_ev["text"], "finish_reason": final_ev["finish_reason"]}],
                "usage": {
                    "prompt_tokens": final_ev["prompt_tokens"],
                    "completion_tokens": final_ev["completion_tokens"],
                    "total_tokens": final_ev["prompt_tokens"] + final_ev["completion_tokens"],
                },
                "looped_stats": final_ev["stats"],
            }
        )

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenAI-compatible /v1 API server + Web UI for Qwen3-Looped-CSA2-Engram.")
    p.add_argument(
        "--ckpt",
        type=Path,
        default=Path("checkpoints/stage4_20b_flagship_grpo_best_ouro.pt"),
        help="Path to Qwen3LoopedCSAEngram checkpoint.",
    )
    p.add_argument("--base-model-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--model-name", type=str, default="qwen3-looped-csa2-engram-20b")
    p.add_argument("--csa2-mode", type=str, default="sparse", choices=["dense", "sparse", "sparse_fp4"])
    p.add_argument("--default-q", type=float, default=0.70, help="Default Ouro CDF early-exit threshold.")
    p.add_argument("--cache-bucket", type=int, default=16384, help="Single fixed static KV bucket for O(1)-VRAM CUDA Graphs.")
    p.add_argument("--no-cuda-graphs", action="store_true", default=False)
    p.add_argument("--compile-decode", action="store_true", default=False)
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    engine = LoopedServingEngine(
        args.ckpt,
        base_model_id=args.base_model_id,
        model_name=args.model_name,
        csa2_mode=args.csa2_mode,
        default_q=args.default_q,
        compile_decode=args.compile_decode and (platform.system() != "Windows"),
        use_cuda_graphs=not args.no_cuda_graphs,
        cache_bucket=args.cache_bucket,
    )
    app = create_app(engine)
    print(f"[Server] Web UI:      http://{args.host}:{args.port}/", flush=True)
    print(f"[Server] OpenAI API:  http://{args.host}:{args.port}/v1", flush=True)
    print(f"[Server] Report page: http://{args.host}:{args.port}/report", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
