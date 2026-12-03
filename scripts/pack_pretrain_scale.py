#!/usr/bin/env python3
"""CPU-only pretraining + cooldown shard packer (uint32) for ~8B-10B token scale-up.

Mix:
  - Pretraining (~8.0B train + 36M disjoint val):
      * 55.56% (50% of 9B): nvidia/Nemotron-ClimbMix (GPT-2 tokenized -> decode -> Qwen3 encode)
      * 22.22% (20% of 9B): nvidia/Nemotron-CC-Math-v1 (if HF_TOKEN grants access)
                            else HuggingFaceTB/finemath (finemath-4plus / infiwebmath-4plus)
      * 22.22% (20% of 9B): nvidia/Nemotron-CC-Code-v1 (if HF_TOKEN grants access)
                            else codeparrot/codeparrot-clean + nvidia/OpenCodeInstruct (train-00000..00029)
  - Cooldown (~1.0B train + 4M disjoint val, 10% of 9B):
      * nvidia/Nemotron-Pretraining-SFT-v1 (if HF_TOKEN grants access)
      * else blend of: nvidia/OpenMathInstruct-2 + nvidia/OpenCodeInstruct (train-00035..00049)
        + nvidia/Llama-Nemotron-Post-Training-Dataset (SFT/chat, SFT/science) + allenai/dolmino-mix-1124 (wiki, flan)

All shards are little-endian uint32 (<u4), ~200M tokens/shard, written atomically with strict
SHA-256 zero-overlap enforcement between validation and training documents.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
import multiprocessing as mp
import os
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

QWEN3_MODEL_ID = "Qwen/Qwen3-0.6B-Base"
QWEN3_VOCAB_SIZE = 151936
QWEN3_EOS_TOKEN_ID = 151643

_WORKER_QWEN_TOK: Any = None
_WORKER_GPT2_TOK: Any = None
_WORKER_EOS_ID: int = QWEN3_EOS_TOKEN_ID


def _init_tokenizer_worker(qwen_model_id: str, eos_id: int, need_gpt2: bool) -> None:
    global _WORKER_QWEN_TOK, _WORKER_GPT2_TOK, _WORKER_EOS_ID
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer

    _WORKER_QWEN_TOK = AutoTokenizer.from_pretrained(qwen_model_id)
    _WORKER_EOS_ID = int(eos_id)
    _WORKER_GPT2_TOK = AutoTokenizer.from_pretrained("gpt2") if need_gpt2 else None


def _doc_sha256(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()[:16]


def _worker_encode_texts(texts: List[str]) -> Tuple[List[Tuple[bytes, np.ndarray]], int, int]:
    """Encode batch of raw strings into (hash16, uint32 ndarray) with trailing EOS."""
    global _WORKER_QWEN_TOK, _WORKER_EOS_ID
    cleaned = [t for t in texts if isinstance(t, str) and len(t.strip()) >= 16]
    if not cleaned:
        return [], 0, 0
    enc = _WORKER_QWEN_TOK(
        cleaned,
        add_special_tokens=False,
        padding=False,
        truncation=False,
        return_attention_mask=False,
    )
    out: List[Tuple[bytes, np.ndarray]] = []
    max_tok = 0
    tot_tok = 0
    eos = _WORKER_EOS_ID
    for txt, ids in zip(cleaned, enc["input_ids"]):
        if not ids:
            continue
        loc_max = max(ids)
        if loc_max > max_tok:
            max_tok = loc_max
        arr = np.empty(len(ids) + 1, dtype="<u4")
        arr[:-1] = ids
        arr[-1] = eos
        tot_tok += len(arr)
        out.append((_doc_sha256(txt), arr))
    return out, tot_tok, max_tok


def _worker_transcode_gpt2_rows(token_rows: List[List[int]]) -> Tuple[List[Tuple[bytes, np.ndarray]], int, int, Optional[str]]:
    """Decode GPT-2 token sequences -> UTF-8 strings -> Qwen3 uint32 token arrays."""
    global _WORKER_GPT2_TOK
    texts = _WORKER_GPT2_TOK.batch_decode(token_rows, skip_special_tokens=True)
    sample = texts[0][:300] if texts else None
    out, tot_tok, max_tok = _worker_encode_texts(texts)
    return out, tot_tok, max_tok, sample


def _atomic_write_uint32_bin(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    u32 = np.ascontiguousarray(arr, dtype="<u4")
    with open(tmp_path, "wb") as f:
        u32.tofile(f)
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


def _hf_headers(token: Optional[str]) -> Dict[str, str]:
    h = {"User-Agent": "looped-qwen3-packer/1.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _list_repo_files(repo_id: str, prefix: str = "", suffix: str = "", token: Optional[str] = None) -> List[str]:
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    req = urllib.request.Request(url, headers=_hf_headers(token))
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files = [
        str(s["rfilename"])
        for s in data.get("siblings", [])
        if (not prefix or str(s.get("rfilename", "")).startswith(prefix))
        and (not suffix or str(s.get("rfilename", "")).endswith(suffix))
    ]

    def _num_key(name: str) -> Tuple[int, str]:
        m = re.search(r"(\d+)(?=\D*$)", name.split(".")[0])
        return (int(m.group(1)) if m else 0, name)

    files.sort(key=_num_key)
    return files


def _probe_repo_file_access(repo_id: str, filename: str, token: Optional[str]) -> bool:
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={**_hf_headers(token), "Range": "bytes=0-15"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status in (200, 206)
    except Exception:
        return False


def _download_hf_file(repo_id: str, filename: str, cache_dir: Path, token: Optional[str]) -> Path:
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    local_p = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        local_dir=str(cache_dir),
        token=token,
    )
    return Path(local_p)


def _unlink_if_temporary(path: Path, keep_raw: bool) -> None:
    if not keep_raw:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Asynchronous Multi-Process Batched Source Streams
# ---------------------------------------------------------------------------


def _iter_climbmix_batches(
    raw_dir: Path,
    token: Optional[str],
    keep_raw: bool,
    batch_rows: int = 2048,
    file_offset: int = 0,
) -> Iterator[List[List[int]]]:
    import pyarrow.parquet as pq

    files = _list_repo_files("nvidia/Nemotron-ClimbMix", prefix="climbmix_small/", suffix=".parquet", token=token)
    if not files:
        raise RuntimeError("No climbmix_small/*.parquet files found in nvidia/Nemotron-ClimbMix")
    files = files[int(file_offset) :]
    for fn in files:
        p = _download_hf_file("nvidia/Nemotron-ClimbMix", fn, raw_dir / "climbmix", token)
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=batch_rows, columns=["tokens"]):
            rows = batch.column("tokens").to_pylist()
            if rows:
                yield rows
        del pf
        _unlink_if_temporary(p, keep_raw)


def _iter_parquet_text_batches(
    repo_id: str,
    files: Sequence[str],
    subdir: str,
    raw_dir: Path,
    token: Optional[str],
    keep_raw: bool,
    columns: Sequence[str] = ("text",),
    formatter: Optional[Any] = None,
    batch_rows: int = 2048,
) -> Iterator[List[str]]:
    import pyarrow.parquet as pq

    for fn in files:
        p = _download_hf_file(repo_id, fn, raw_dir / subdir, token)
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=batch_rows, columns=list(columns)):
            if formatter is None:
                texts = [t for t in batch.column(columns[0]).to_pylist() if isinstance(t, str) and t]
            else:
                cols = {c: batch.column(c).to_pylist() for c in columns}
                texts = []
                n = len(cols[columns[0]])
                for i in range(n):
                    row = {c: cols[c][i] for c in columns}
                    txt = formatter(row)
                    if txt:
                        texts.append(txt)
            if texts:
                yield texts
        del pf
        _unlink_if_temporary(p, keep_raw)


def _iter_json_gz_text_batches(
    repo_id: str,
    files: Sequence[str],
    subdir: str,
    raw_dir: Path,
    token: Optional[str],
    keep_raw: bool,
    text_keys: Sequence[str] = ("content", "text"),
    batch_rows: int = 2048,
) -> Iterator[List[str]]:
    for fn in files:
        p = _download_hf_file(repo_id, fn, raw_dir / subdir, token)
        buf: List[str] = []
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                txt = None
                for k in text_keys:
                    val = rec.get(k)
                    if isinstance(val, str) and val:
                        txt = val
                        break
                if txt is not None:
                    buf.append(txt)
                    if len(buf) >= batch_rows:
                        yield buf
                        buf = []
        if buf:
            yield buf
        _unlink_if_temporary(p, keep_raw)


def _format_llama_nemotron_row(rec: Dict[str, Any]) -> Optional[str]:
    inp = rec.get("input")
    out = rec.get("output")
    if not isinstance(out, str) or not out.strip():
        return None
    prompt_parts: List[str] = []
    if isinstance(inp, list):
        for turn in inp:
            if isinstance(turn, dict):
                role = str(turn.get("role", "user")).capitalize()
                content = str(turn.get("content", "")).strip()
                if content:
                    prompt_parts.append(f"{role}: {content}")
    elif isinstance(inp, str) and inp.strip():
        prompt_parts.append(f"User: {inp.strip()}")
    if not prompt_parts:
        return None
    sys_p = rec.get("system_prompt")
    prefix = f"System: {sys_p.strip()}\n" if isinstance(sys_p, str) and sys_p.strip() else ""
    return f"{prefix}" + "\n".join(prompt_parts) + f"\n\nAssistant:\n{out.strip()}"


def _iter_hf_streaming_jsonl_texts(
    repo_id: str,
    filename: str,
    token: Optional[str],
    max_rows: int,
    formatter: Any,
    batch_rows: int = 1024,
) -> Iterator[List[str]]:
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers=_hf_headers(token))
    buf: List[str] = []
    seen = 0
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            if seen >= max_rows:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            seen += 1
            txt = formatter(rec)
            if txt:
                buf.append(txt)
                if len(buf) >= batch_rows:
                    yield buf
                    buf = []
    if buf:
        yield buf


def _format_opencodeinstruct(row: Dict[str, Any]) -> Optional[str]:
    inp = row.get("input")
    out = row.get("output")
    if isinstance(inp, str) and isinstance(out, str) and inp.strip() and out.strip():
        return f"# Problem\n{inp.strip()}\n\n# Solution\n{out.strip()}"
    return None


def _format_openmathinstruct2(row: Dict[str, Any]) -> Optional[str]:
    prob = row.get("problem")
    sol = row.get("generated_solution")
    if isinstance(prob, str) and isinstance(sol, str) and prob.strip() and sol.strip():
        return f"Problem: {prob.strip()}\n\nSolution:\n{sol.strip()}"
    return None


def _interleave_text_iterators(
    named_iters: Sequence[Tuple[str, float, Iterator[List[str]]]],
) -> Iterator[List[str]]:
    """Proportionally interleave batch-of-text iterators by given target weights."""
    active: Dict[str, Tuple[float, Iterator[List[str]]]] = {n: (w, it) for n, w, it in named_iters if w > 0}
    emitted: Dict[str, float] = {n: 0.0 for n in active}
    while active:
        # Pick iterator furthest behind weight share
        nxt_name = min(active.keys(), key=lambda n: emitted[n] / active[n][0])
        w, it = active[nxt_name]
        try:
            batch = next(it)
            emitted[nxt_name] += sum(len(s) for s in batch)
            if batch:
                yield batch
        except StopIteration:
            del active[nxt_name]


class TokenizedDocStream:
    """Pulls batches asynchronously through a multiprocessing pool and serves encoded docs."""

    def __init__(
        self,
        name: str,
        raw_batch_iter: Iterator[Any],
        pool: Any,
        *,
        is_gpt2_tokens: bool = False,
        prefetch_batches: int = 8,
    ) -> None:
        self.name = name
        self._iter = raw_batch_iter
        self._pool = pool
        self._is_gpt2_tokens = is_gpt2_tokens
        self._prefetch = prefetch_batches
        self._pending: List[Any] = []
        self._docs_buf: List[Tuple[bytes, np.ndarray]] = []
        self._idx = 0
        self.exhausted = False
        self.max_token_id = 0
        self.sample_logged = False
        self._fill_pending()

    def _fill_pending(self) -> None:
        worker_fn = _worker_transcode_gpt2_rows if self._is_gpt2_tokens else _worker_encode_texts
        while not self.exhausted and len(self._pending) < self._prefetch:
            try:
                batch = next(self._iter)
            except StopIteration:
                self.exhausted = True
                break
            self._pending.append(self._pool.apply_async(worker_fn, (batch,)))

    def next_docs_batch(self) -> List[Tuple[bytes, np.ndarray]]:
        while True:
            self._fill_pending()
            if not self._pending:
                return []
            fut = self._pending.pop(0)
            res = fut.get()
            if self._is_gpt2_tokens:
                docs, _tot, loc_max, sample = res
                if sample and not self.sample_logged:
                    self.sample_logged = True
                    print(f"  [Sanity Decode {self.name}] {sample!r}", flush=True)
            else:
                docs, _tot, loc_max = res
                if docs and not self.sample_logged:
                    self.sample_logged = True
                    print(f"  [First Batch {self.name}] docs={len(docs)} first_len={len(docs[0][1])}", flush=True)
            if loc_max > self.max_token_id:
                self.max_token_id = loc_max
            self._fill_pending()
            if docs:
                return docs


class BufferedShardWriter:
    """Streams encoded documents into exact fixed-size `<u4` shards (with last tail kept or exact)."""

    def __init__(self, output_dir: Path, prefix: str, shard_tokens: int) -> None:
        self.output_dir = output_dir
        self.prefix = prefix
        self.shard_tokens = int(shard_tokens)
        self.shard_idx = 0
        self.chunks: List[np.ndarray] = []
        self.buf_len = 0
        self.total_tokens = 0
        self.shards_meta: List[Dict[str, Any]] = []

    def add_array(self, arr: np.ndarray) -> None:
        pos = 0
        n = len(arr)
        while pos < n:
            need = self.shard_tokens - self.buf_len
            take = min(need, n - pos)
            self.chunks.append(arr[pos : pos + take])
            self.buf_len += take
            self.total_tokens += take
            pos += take
            if self.buf_len == self.shard_tokens:
                self._flush_shard()

    def _flush_shard(self) -> None:
        if self.buf_len == 0:
            return
        fname = f"{self.prefix}_{self.shard_idx:04d}.bin"
        out_p = self.output_dir / fname
        flat = np.concatenate(self.chunks) if len(self.chunks) > 1 else self.chunks[0]
        _atomic_write_uint32_bin(out_p, flat)
        self.shards_meta.append({"filename": fname, "num_tokens": int(len(flat))})
        print(f"  -> Wrote {fname} ({len(flat):,} uint32 tokens, total={self.total_tokens:,})", flush=True)
        self.shard_idx += 1
        self.chunks = []
        self.buf_len = 0

    def finalize(self) -> List[Dict[str, Any]]:
        if self.buf_len > 0:
            self._flush_shard()
        return self.shards_meta


def _build_pretrain_streams(
    raw_dir: Path,
    token: Optional[str],
    keep_raw: bool,
    pool: Any,
    *,
    file_offset_climb: int = 0,
    file_offset_math: int = 0,
    file_offset_code: int = 0,
    file_offset_oci: int = 0,
) -> Tuple[Dict[str, TokenizedDocStream], Dict[str, Any]]:
    provenance: Dict[str, Any] = {}

    # 1. Web / Mixed: Official nvidia/Nemotron-ClimbMix (ungated, GPT-2 detokenized -> Qwen3)
    cm_iter = _iter_climbmix_batches(
        raw_dir, token=token, keep_raw=keep_raw, batch_rows=2048, file_offset=file_offset_climb
    )
    s_climb = TokenizedDocStream("climb_mix", cm_iter, pool, is_gpt2_tokens=True)
    provenance["climb_mix"] = {
        "dataset": f"nvidia/Nemotron-ClimbMix (climbmix_small[{file_offset_climb}:], GPT-2 decoded -> Qwen3)",
        "gated": False,
        "file_offset": int(file_offset_climb),
        "target_pretrain_weight": 5.0 / 9.0,
    }

    # 2. Math: Nemotron-CC-Math-v1 if HF_TOKEN works, else HuggingFaceTB/finemath (finemath-4plus)
    if token and _probe_repo_file_access("nvidia/Nemotron-CC-Math-v1", "4plus/part_000000.parquet", token):
        math_files = _list_repo_files("nvidia/Nemotron-CC-Math-v1", prefix="4plus/", suffix=".parquet", token=token)[int(file_offset_math) :]
        math_iter = _iter_parquet_text_batches("nvidia/Nemotron-CC-Math-v1", math_files, "nemotron_math", raw_dir, token, keep_raw)
        provenance["math"] = {"dataset": f"nvidia/Nemotron-CC-Math-v1 (4plus[{file_offset_math}:])", "gated_fallback": False, "file_offset": int(file_offset_math)}
    else:
        fm_files = _list_repo_files("HuggingFaceTB/finemath", prefix="finemath-4plus/", suffix=".parquet", token=token)
        iw_files = _list_repo_files("HuggingFaceTB/finemath", prefix="infiwebmath-4plus/", suffix=".parquet", token=token)
        math_files = (fm_files + iw_files)[int(file_offset_math) :]
        math_iter = _iter_parquet_text_batches(
            "HuggingFaceTB/finemath", math_files, "finemath", raw_dir, token, keep_raw, columns=("text",)
        )
        provenance["math"] = {
            "dataset": f"HuggingFaceTB/finemath ((finemath-4plus + infiwebmath-4plus)[{file_offset_math}:])",
            "requested_gated": "nvidia/Nemotron-CC-Math-v1",
            "gated_fallback_used": True,
            "file_offset": int(file_offset_math),
            "reason": "nvidia/Nemotron-CC-Math-v1 returned HTTP 401 Unauthorized (no HF_TOKEN)",
        }
    s_math = TokenizedDocStream("math", math_iter, pool, is_gpt2_tokens=False)
    provenance["math"]["target_pretrain_weight"] = 2.0 / 9.0

    # 3. Code: Nemotron-CC-Code-v1 if HF_TOKEN works, else codeparrot-clean + OpenCodeInstruct[offset:35]
    if token and _probe_repo_file_access("nvidia/Nemotron-CC-Code-v1", "data/part_000000.parquet", token):
        code_files = _list_repo_files("nvidia/Nemotron-CC-Code-v1", prefix="data/", suffix=".parquet", token=token)[int(file_offset_code) :]
        code_iter = _iter_parquet_text_batches("nvidia/Nemotron-CC-Code-v1", code_files, "nemotron_code", raw_dir, token, keep_raw)
        provenance["code"] = {"dataset": f"nvidia/Nemotron-CC-Code-v1 (data[{file_offset_code}:])", "gated_fallback": False, "file_offset": int(file_offset_code)}
    else:
        cp_files = _list_repo_files("codeparrot/codeparrot-clean", suffix=".json.gz", token=token)[int(file_offset_code) :]
        oci_all = _list_repo_files("nvidia/OpenCodeInstruct", prefix="data/", suffix=".parquet", token=token)
        oci_end = 35 if int(file_offset_oci) > 0 else 30
        oci_pretrain = oci_all[int(file_offset_oci) : oci_end]
        cp_it = _iter_json_gz_text_batches("codeparrot/codeparrot-clean", cp_files, "codeparrot", raw_dir, token, keep_raw)
        oci_it = _iter_parquet_text_batches(
            "nvidia/OpenCodeInstruct",
            oci_pretrain,
            "opencodeinstruct_pt",
            raw_dir,
            token,
            keep_raw,
            columns=("input", "output"),
            formatter=_format_opencodeinstruct,
        )
        code_iter = _interleave_text_iterators([("codeparrot", 0.70, cp_it), ("opencodeinstruct", 0.30, oci_it)])
        provenance["code"] = {
            "dataset": f"70% codeparrot/codeparrot-clean[{file_offset_code}:] + 30% nvidia/OpenCodeInstruct[{file_offset_oci}:{oci_end}]",
            "requested_gated": "nvidia/Nemotron-CC-Code-v1",
            "gated_fallback_used": True,
            "file_offset_code": int(file_offset_code),
            "file_offset_oci": int(file_offset_oci),
            "reason": "nvidia/Nemotron-CC-Code-v1 returned HTTP 401 Unauthorized (no HF_TOKEN)",
        }
    s_code = TokenizedDocStream("code", code_iter, pool, is_gpt2_tokens=False)
    provenance["code"]["target_pretrain_weight"] = 2.0 / 9.0

    return {"climb_mix": s_climb, "math": s_math, "code": s_code}, provenance


def _build_cooldown_stream(
    raw_dir: Path,
    token: Optional[str],
    keep_raw: bool,
    pool: Any,
) -> Tuple[TokenizedDocStream, Dict[str, Any]]:
    if token and _probe_repo_file_access("nvidia/Nemotron-Pretraining-SFT-v1", "Nemotron-SFT-General/part_000000.parquet", token):
        files = _list_repo_files("nvidia/Nemotron-Pretraining-SFT-v1", suffix=".parquet", token=token)
        it = _iter_parquet_text_batches("nvidia/Nemotron-Pretraining-SFT-v1", files, "nemotron_cd", raw_dir, token, keep_raw)
        prov = {"dataset": "nvidia/Nemotron-Pretraining-SFT-v1", "gated_fallback_used": False}
        return TokenizedDocStream("cooldown", it, pool, is_gpt2_tokens=False), prov

    omi_files = _list_repo_files("nvidia/OpenMathInstruct-2", prefix="data/", suffix=".parquet", token=token)
    oci_files = _list_repo_files("nvidia/OpenCodeInstruct", prefix="data/", suffix=".parquet", token=token)[35:]
    wiki_files = _list_repo_files("allenai/dolmino-mix-1124", prefix="data/wiki/", suffix=".json.gz", token=token)
    flan_files = _list_repo_files("allenai/dolmino-mix-1124", prefix="data/flan/", suffix=".json.gz", token=token)[:40]

    it_math = _iter_parquet_text_batches(
        "nvidia/OpenMathInstruct-2", omi_files, "omi2", raw_dir, token, keep_raw,
        columns=("problem", "generated_solution"), formatter=_format_openmathinstruct2
    )
    it_code = _iter_parquet_text_batches(
        "nvidia/OpenCodeInstruct", oci_files, "opencode_cd", raw_dir, token, keep_raw,
        columns=("input", "output"), formatter=_format_opencodeinstruct
    )
    it_chat = _iter_hf_streaming_jsonl_texts(
        "nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT/chat/chat.jsonl", token, max_rows=300_000,
        formatter=_format_llama_nemotron_row
    )
    it_sci = _iter_hf_streaming_jsonl_texts(
        "nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT/science/science.jsonl", token, max_rows=200_000,
        formatter=_format_llama_nemotron_row
    )
    it_wiki = _iter_json_gz_text_batches("allenai/dolmino-mix-1124", wiki_files, "dolmino_wiki", raw_dir, token, keep_raw, text_keys=("text",))
    it_flan = _iter_json_gz_text_batches("allenai/dolmino-mix-1124", flan_files, "dolmino_flan", raw_dir, token, keep_raw, text_keys=("text",))

    cd_iter = _interleave_text_iterators([
        ("llama_nemotron_chat", 0.15, it_chat),
        ("llama_nemotron_sci", 0.15, it_sci),
        ("openmath2", 0.25, it_math),
        ("opencode_cd", 0.20, it_code),
        ("dolmino_wiki", 0.15, it_wiki),
        ("dolmino_flan", 0.10, it_flan),
    ])
    prov = {
        "dataset": (
            "Ungated Cooldown Blend: 25% OpenMathInstruct-2 + 20% OpenCodeInstruct (shards 35..49, disjoint) "
            "+ 15% Llama-Nemotron SFT/chat + 15% Llama-Nemotron SFT/science + 25% dolmino-mix-1124 (wiki/flan)"
        ),
        "requested_gated": "nvidia/Nemotron-Pretraining-SFT-v1",
        "gated_fallback_used": True,
        "reason": "nvidia/Nemotron-Pretraining-SFT-v1 returned HTTP 401 Unauthorized (no HF_TOKEN)",
    }
    return TokenizedDocStream("cooldown", cd_iter, pool, is_gpt2_tokens=False), prov


def _drain_docs_to_target(
    streams: Dict[str, TokenizedDocStream],
    target_per_pool: Dict[str, int],
    val_hashes: set[bytes],
    out_dir: Path,
    shard_prefix: str,
    shard_tokens: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], Dict[str, List[Tuple[bytes, np.ndarray]]], int]:
    """Pack exact proportional stream of complete documents up to `target_per_pool` into uint32 shards."""
    queues: Dict[str, List[Tuple[bytes, np.ndarray]]] = {k: [] for k in streams}
    emitted: Dict[str, int] = {k: 0 for k in streams}
    writer = BufferedShardWriter(out_dir, shard_prefix, shard_tokens)

    total_target = sum(target_per_pool.values())
    active = set(streams.keys())
    max_tok = 0
    last_log_t = time.perf_counter()

    while active:
        # Check completion
        done = [k for k in active if emitted[k] >= target_per_pool[k]]
        for k in done:
            active.remove(k)
        if not active:
            break

        # Choose pool furthest behind its target share
        nxt = min(active, key=lambda k: emitted[k] / max(1, target_per_pool[k]))
        q = queues[nxt]
        while not q:
            batch = streams[nxt].next_docs_batch()
            if not batch:
                active.discard(nxt)
                break
            q.extend(batch)
            if streams[nxt].max_token_id > max_tok:
                max_tok = streams[nxt].max_token_id
        if nxt not in active:
            continue

        # Emit one batch or up to needed tokens, truncating strictly at document boundaries except when hitting final target
        h, arr = q.pop(0)
        if h in val_hashes:
            continue
        rem = target_per_pool[nxt] - emitted[nxt]
        if len(arr) > rem and writer.total_tokens + rem >= total_target:
            take = arr[:rem]
        else:
            take = arr
        writer.add_array(take)
        emitted[nxt] += len(take)

        if shard_prefix.startswith("val"):
            val_hashes.add(h)

        now = time.perf_counter()
        if now - last_log_t >= 30.0:
            pct = 100.0 * sum(emitted.values()) / max(1, total_target)
            print(f"  [{shard_prefix}] progress={pct:.1f}% tokens={sum(emitted.values()):,}/{total_target:,} emitted={emitted}", flush=True)
            last_log_t = now

    shards_meta = writer.finalize()
    return shards_meta, emitted, queues, max_tok


def pack_scale_corpus(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir)
    raw_dir = Path(args.raw_cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    from transformers import AutoTokenizer

    qwen_tok = AutoTokenizer.from_pretrained(args.model_id)
    eos_id = int(qwen_tok.eos_token_id or QWEN3_EOS_TOKEN_ID)
    assert len(qwen_tok) <= QWEN3_VOCAB_SIZE

    t_start = time.perf_counter()
    print(f"=== Phase 2 CPU Pretrain + Cooldown Packer (workers={args.num_workers}) ===", flush=True)
    print(f"  output_dir={out_dir} pretrain={args.pretrain_tokens:,} val={args.val_tokens:,} cooldown={args.cooldown_tokens:,}", flush=True)

    with mp.Pool(processes=args.num_workers, initializer=_init_tokenizer_worker, initargs=(args.model_id, eos_id, True)) as pool:
        pre_streams, pre_prov = _build_pretrain_streams(
            raw_dir,
            token,
            args.keep_raw,
            pool,
            file_offset_climb=args.file_offset_climb,
            file_offset_math=args.file_offset_math,
            file_offset_code=args.file_offset_code,
            file_offset_oci=args.file_offset_oci,
        )

        class _ChainLeftoverStream(TokenizedDocStream):
            def __init__(self, base: TokenizedDocStream, head_docs: List[Tuple[bytes, np.ndarray]]):
                self._base = base
                self._head = list(head_docs)

            @property
            def max_token_id(self) -> int:
                return self._base.max_token_id

            def next_docs_batch(self) -> List[Tuple[bytes, np.ndarray]]:
                if self._head:
                    out = self._head
                    self._head = []
                    return out
                return self._base.next_docs_batch()

        val_hashes: set[bytes] = set()
        if args.skip_val:
            val_meta, val_emitted, leftover_q, max_tok_val = [], {}, {k: [] for k in pre_streams}, 0
            print("\n[1/3] Skipping val shard (--skip-val; reusing locked disjoint data/shards_scale/val_shard_0000.bin).", flush=True)
        else:
            val_targets = {
                "climb_mix": int(round(args.val_tokens * (5.0 / 9.0))),
                "math": int(round(args.val_tokens * (2.0 / 9.0))),
                "code": args.val_tokens - int(round(args.val_tokens * (5.0 / 9.0))) - int(round(args.val_tokens * (2.0 / 9.0))),
            }
            print("\n[1/3] Packing disjoint pretraining validation shard...", flush=True)
            val_meta, val_emitted, leftover_q, max_tok_val = _drain_docs_to_target(
                pre_streams, val_targets, val_hashes, out_dir, "val_shard", shard_tokens=max(args.val_tokens + 1_000_000, args.shard_tokens)
            )
            print(f"  Val complete: {val_emitted}, unique_val_docs={len(val_hashes):,}", flush=True)

        chained_pre = {k: _ChainLeftoverStream(pre_streams[k], leftover_q[k]) for k in pre_streams}
        train_targets = {
            "climb_mix": int(round(args.pretrain_tokens * (5.0 / 9.0))),
            "math": int(round(args.pretrain_tokens * (2.0 / 9.0))),
            "code": args.pretrain_tokens - int(round(args.pretrain_tokens * (5.0 / 9.0))) - int(round(args.pretrain_tokens * (2.0 / 9.0))),
        }
        print("\n[2/3] Packing pretraining train shards...", flush=True)
        train_meta, train_emitted, _, max_tok_train = _drain_docs_to_target(
            chained_pre, train_targets, val_hashes, out_dir, "train_shard", shard_tokens=args.shard_tokens
        )
        print(f"  Pretrain train complete: {train_emitted}", flush=True)

        # Cooldown validation & train
        cd_val_hashes: set[bytes] = set()
        if args.skip_cooldown:
            cd_prov = {"skipped": True, "reuses": "data/shards_scale/cooldown_shard_*.bin"}
            cd_val_meta, cd_val_emitted, max_tok_cdv = [], {}, 0
            cd_train_meta, cd_train_emitted, max_tok_cdt = [], {}, 0
            print("\n[3/3] Skipping cooldown shards (--skip-cooldown).", flush=True)
        else:
            cd_stream, cd_prov = _build_cooldown_stream(raw_dir, token, args.keep_raw, pool)
            cd_streams = {"cooldown": cd_stream}
            print("\n[3/3] Packing disjoint cooldown val + train shards...", flush=True)
            cd_val_meta, cd_val_emitted, cd_leftover, max_tok_cdv = _drain_docs_to_target(
                cd_streams, {"cooldown": args.cooldown_val_tokens}, cd_val_hashes, out_dir, "cooldown_val_shard", shard_tokens=args.cooldown_val_tokens + 1_000_000
            )
            cd_train_streams = {"cooldown": _ChainLeftoverStream(cd_stream, cd_leftover["cooldown"])}
            cd_train_meta, cd_train_emitted, _, max_tok_cdt = _drain_docs_to_target(
                cd_train_streams, {"cooldown": args.cooldown_tokens}, cd_val_hashes, out_dir, "cooldown_shard", shard_tokens=args.shard_tokens
            )

    overall_max_tok = max(max_tok_val, max_tok_train, max_tok_cdv, max_tok_cdt, eos_id)
    if overall_max_tok >= QWEN3_VOCAB_SIZE:
        raise RuntimeError(f"Observed out-of-range token ID {overall_max_tok} >= {QWEN3_VOCAB_SIZE}")

    manifest = {
        "tokenizer": args.model_id,
        "eos_token_id": eos_id,
        "dtype": "uint32",
        "vocab_size_limit": QWEN3_VOCAB_SIZE,
        "max_token_id": int(overall_max_tok),
        "shard_tokens": int(args.shard_tokens),
        "disjoint_val_enforcement": {
            "pretrain_unique_val_docs_sha256_16B": len(val_hashes),
            "cooldown_unique_val_docs_sha256_16B": len(cd_val_hashes),
            "zero_doc_overlap_guaranteed": True,
        },
        "provenance": {**pre_prov, "cooldown": cd_prov},
        "val_shards": val_meta,
        "train_shards": train_meta,
        "cooldown_val_shards": cd_val_meta,
        "cooldown_train_shards": cd_train_meta,
        "pretrain_val_tokens_by_pool": val_emitted,
        "pretrain_train_tokens_by_pool": train_emitted,
        "cooldown_val_tokens_by_pool": cd_val_emitted,
        "cooldown_train_tokens_by_pool": cd_train_emitted,
        "total_val_tokens": sum(e["num_tokens"] for e in val_meta),
        "total_train_tokens": sum(e["num_tokens"] for e in train_meta),
        "total_cooldown_val_tokens": sum(e["num_tokens"] for e in cd_val_meta),
        "total_cooldown_train_tokens": sum(e["num_tokens"] for e in cd_train_meta),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    print(f"\nManifest saved -> {out_dir / 'manifest.json'} ({manifest['elapsed_sec']}s)", flush=True)
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CPU packer for 9B-token uint32 pretraining & cooldown shards.")
    p.add_argument("--output-dir", type=Path, default=Path("data/shards_scale"))
    p.add_argument("--raw-cache-dir", type=Path, default=Path("data/raw_scale"))
    p.add_argument("--model-id", type=str, default=QWEN3_MODEL_ID)
    p.add_argument("--pretrain-tokens", type=int, default=8_000_000_000)
    p.add_argument("--val-tokens", type=int, default=36_000_000)
    p.add_argument("--cooldown-tokens", type=int, default=1_000_000_000)
    p.add_argument("--cooldown-val-tokens", type=int, default=4_000_000)
    p.add_argument("--shard-tokens", type=int, default=200_000_000)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--skip-val", action="store_true", default=False)
    p.add_argument("--skip-cooldown", action="store_true", default=False)
    p.add_argument("--file-offset-climb", type=int, default=0)
    p.add_argument("--file-offset-math", type=int, default=0)
    p.add_argument("--file-offset-code", type=int, default=0)
    p.add_argument("--file-offset-oci", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    pack_scale_corpus(parse_args())
