"""CPU data packer, deterministic uint32 memmap dataloader, and packed SFT dataloader."""

from __future__ import annotations

import heapq
import json
import os
import random
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


NEMOTRON_SAMPLE_REPO = "nvidia/Nemotron-Pretraining-Dataset-sample"

PRETRAIN_PARQUETS: Tuple[str, ...] = (
    "Nemotron-CC-High-Quality/part_000000.parquet",
    "Nemotron-CC-High-Quality-Synthetic/part_000000.parquet",
    "Nemotron-CC-Diverse-QA/part_000000.parquet",
    "Nemotron-CC-Translated-Diverse-QA/part_000000.parquet",
    "Nemotron-CC-MATH/part_0000.parquet",
    "Nemotron-Synthetic-Code/part_000000.parquet",
)

SFT_PARQUETS: Tuple[str, ...] = (
    "Nemotron-SFT-MATH/part_000000.parquet",
    "Nemotron-SFT-Code/part_000000.parquet",
    "Nemotron-SFT-General/part_000000.parquet",
)

QWEN3_VOCAB_SIZE = 151936
QWEN3_EOS_TOKEN_ID = 151643


def _download_parquet(repo_id: str, filename: str, raw_dir: Path) -> Path:
    """Download a dataset parquet file into `raw_dir` using huggingface_hub or HTTP fallback."""
    target_path = raw_dir / filename
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=filename,
            local_dir=str(raw_dir),
        )
        return Path(downloaded)
    except ImportError:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
        tmp_path = target_path.with_name(target_path.name + ".tmp")
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, target_path)
        return target_path


def _read_parquet_texts(parquet_path: Path) -> List[str]:
    """Read the `text` column from a parquet file using pyarrow (with pandas fallback)."""
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path, columns=["text"])
        raw_texts = table.column("text").to_pylist()
    except ImportError:
        import pandas as pd

        df = pd.read_parquet(parquet_path, columns=["text"])
        raw_texts = df["text"].tolist()

    return [t for t in raw_texts if isinstance(t, str) and len(t) > 0]


def _interleave_subsets(subset_items: List[List[Any]], seed: int) -> List[Any]:
    """Deterministically shuffle each subset and smoothly interleave across all subsets."""
    rng = random.Random(seed)
    shuffled_subsets: List[List[Any]] = []
    for items in subset_items:
        copied = list(items)
        rng.shuffle(copied)
        if copied:
            shuffled_subsets.append(copied)

    num_subsets = len(shuffled_subsets)
    if num_subsets == 0:
        return []

    # Smooth proportional interleaving via normalized virtual position in [0, 1)
    # ensures both early validation shards and late training shards contain a balanced mix.
    heap: List[Tuple[float, int, int]] = []
    for s_idx, docs in enumerate(shuffled_subsets):
        pos = (0.0 + (s_idx / num_subsets)) / len(docs)
        heapq.heappush(heap, (pos, s_idx, 0))

    interleaved: List[Any] = []
    while heap:
        _, s_idx, d_idx = heapq.heappop(heap)
        docs = shuffled_subsets[s_idx]
        interleaved.append(docs[d_idx])
        next_idx = d_idx + 1
        if next_idx < len(docs):
            next_pos = (next_idx + (s_idx / num_subsets)) / len(docs)
            heapq.heappush(heap, (next_pos, s_idx, next_idx))

    return interleaved


def _batch_tokenize(
    tokenizer: Any,
    texts: Sequence[str],
    eos_token_id: int,
    append_eos: bool = True,
    batch_size: int = 512,
) -> Tuple[List[List[int]], int]:
    """Batch-tokenize strings without special tokens, returning token lists and max token ID."""
    tokenized: List[List[int]] = []
    max_token_id = 0
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )
        for ids in enc["input_ids"]:
            if append_eos:
                ids = list(ids) + [eos_token_id]
            else:
                ids = list(ids)
            if ids:
                local_max = max(ids)
                if local_max > max_token_id:
                    max_token_id = local_max
            tokenized.append(ids)
    return tokenized, max_token_id


def _atomic_write_uint32_bin(path: Path, arr: np.ndarray) -> None:
    """Atomically write a 1D little-endian uint32 numpy array to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    u32 = np.ascontiguousarray(arr, dtype="<u4")
    with open(tmp_path, "wb") as f:
        u32.tofile(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    """Atomically write JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _manifest_is_valid(shards_dir: Path, manifest_path: Path) -> Optional[Dict[str, Any]]:
    """Load `manifest.json` if it exists and all referenced shard/meta files are present."""
    if not manifest_path.exists():
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for key in ("train_shards", "val_shards"):
            entries = manifest.get(key, [])
            if not entries:
                return None
            for entry in entries:
                if not (shards_dir / entry["filename"]).exists():
                    return None
        for key in ("sft_train_shards", "sft_val_shards"):
            entries = manifest.get(key, [])
            if not entries:
                return None
            for entry in entries:
                if not (shards_dir / entry["filename"]).exists():
                    return None
                if not (shards_dir / entry["meta_filename"]).exists():
                    return None
        return manifest
    except Exception:
        return None


def _split_sft_prompt_response(text: str) -> Tuple[str, str]:
    """Split an SFT `'input: ... output: ...'` record cleanly at the output marker."""
    sep = " output:"
    idx = text.find(sep)
    if idx == -1:
        sep = "\noutput:"
        idx = text.find(sep)
    if idx == -1:
        return "", text
    split_pos = idx + len(sep)
    return text[:split_pos], text[split_pos:]


def _pack_sft_split(
    docs: Sequence[str],
    tokenizer: Any,
    eos_token_id: int,
    bin_path: Path,
    meta_path: Path,
    batch_size: int = 512,
) -> Tuple[int, int, int]:
    """Tokenize and write an SFT split with `[doc_start, prompt_len, doc_len]` metadata."""
    prompts: List[str] = []
    responses: List[str] = []
    for text in docs:
        p_txt, r_txt = _split_sft_prompt_response(text)
        prompts.append(p_txt)
        responses.append(r_txt)

    prompt_toks_list, max_p = _batch_tokenize(
        tokenizer, prompts, eos_token_id=eos_token_id, append_eos=False, batch_size=batch_size
    )
    resp_toks_list, max_r = _batch_tokenize(
        tokenizer, responses, eos_token_id=eos_token_id, append_eos=True, batch_size=batch_size
    )
    max_tok = max(max_p, max_r, eos_token_id)

    all_tokens: List[int] = []
    meta_records: List[List[int]] = []
    cursor = 0
    for p_toks, r_toks in zip(prompt_toks_list, resp_toks_list):
        doc_toks = p_toks + r_toks
        doc_len = len(doc_toks)
        prompt_len = len(p_toks)
        all_tokens.extend(doc_toks)
        meta_records.append([cursor, prompt_len, doc_len])
        cursor += doc_len

    if max_tok >= QWEN3_VOCAB_SIZE:
        raise ValueError(f"Observed token ID {max_tok} >= QWEN3_VOCAB_SIZE ({QWEN3_VOCAB_SIZE})")

    arr = np.asarray(all_tokens, dtype="<u4")
    _atomic_write_uint32_bin(bin_path, arr)
    _atomic_write_json(meta_path, meta_records)
    return len(all_tokens), len(meta_records), max_tok


def pack_nemotron_dataset(
    raw_dir: str | Path,
    shards_dir: str | Path,
    tokenizer_name: str = "Qwen/Qwen3-0.6B-Base",
    shard_tokens: int = 2_000_000,
    val_tokens: int = 300_000,
    sft_val_fraction: float = 0.1,
    force: bool = False,
) -> Dict[str, Any]:
    """Download, tokenize, and pack `nvidia/Nemotron-Pretraining-Dataset-sample` into uint32 shards."""
    raw_path = Path(raw_dir)
    shards_path = Path(shards_dir)
    shards_path.mkdir(parents=True, exist_ok=True)
    manifest_path = shards_path / "manifest.json"

    if not force:
        existing = _manifest_is_valid(shards_path, manifest_path)
        if existing is not None:
            return existing

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    eos_token_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else QWEN3_EOS_TOKEN_ID)

    # 1. Pretraining parquets
    pretrain_subset_texts: List[List[str]] = []
    for rel_file in PRETRAIN_PARQUETS:
        local_pq = _download_parquet(NEMOTRON_SAMPLE_REPO, rel_file, raw_path)
        texts = _read_parquet_texts(local_pq)
        pretrain_subset_texts.append(texts)

    interleaved_pretrain = _interleave_subsets(pretrain_subset_texts, seed=42)
    pretrain_docs_tokens, max_pretrain_tok = _batch_tokenize(
        tokenizer,
        interleaved_pretrain,
        eos_token_id=eos_token_id,
        append_eos=True,
        batch_size=512,
    )
    if max_pretrain_tok >= QWEN3_VOCAB_SIZE:
        raise ValueError(f"Observed pretrain token ID {max_pretrain_tok} >= {QWEN3_VOCAB_SIZE}")

    total_pretrain_all = sum(len(doc) for doc in pretrain_docs_tokens)
    flat_pretrain = np.empty(total_pretrain_all, dtype="<u4")
    write_pos = 0
    for doc in pretrain_docs_tokens:
        n = len(doc)
        flat_pretrain[write_pos : write_pos + n] = doc
        write_pos += n
    del pretrain_docs_tokens, interleaved_pretrain, pretrain_subset_texts

    if total_pretrain_all <= val_tokens:
        raise ValueError(
            f"Total pretrain tokens ({total_pretrain_all}) must exceed val_tokens ({val_tokens})."
        )

    # Reserve first `val_tokens` tokens as val_shard_0000.bin
    val_arr = flat_pretrain[:val_tokens]
    val_filename = "val_shard_0000.bin"
    _atomic_write_uint32_bin(shards_path / val_filename, val_arr)
    val_shards_meta = [{"filename": val_filename, "num_tokens": int(len(val_arr))}]

    # Split remaining tokens into train_shard_XXXX.bin
    train_arr = flat_pretrain[val_tokens:]
    train_shards_meta: List[Dict[str, Any]] = []
    num_train_tokens = int(len(train_arr))
    shard_idx = 0
    for start in range(0, num_train_tokens, shard_tokens):
        end = min(start + shard_tokens, num_train_tokens)
        shard_name = f"train_shard_{shard_idx:04d}.bin"
        _atomic_write_uint32_bin(shards_path / shard_name, train_arr[start:end])
        train_shards_meta.append({"filename": shard_name, "num_tokens": int(end - start)})
        shard_idx += 1
    del flat_pretrain, train_arr, val_arr

    # 2. SFT / Cooldown parquets
    sft_subset_texts: List[List[str]] = []
    for rel_file in SFT_PARQUETS:
        local_pq = _download_parquet(NEMOTRON_SAMPLE_REPO, rel_file, raw_path)
        texts = _read_parquet_texts(local_pq)
        sft_subset_texts.append(texts)

    interleaved_sft = _interleave_subsets(sft_subset_texts, seed=42)
    n_sft_total = len(interleaved_sft)
    if n_sft_total < 2:
        raise ValueError(f"Expected >= 2 SFT documents, got {n_sft_total}")

    n_sft_val = max(1, int(round(n_sft_total * sft_val_fraction)))
    if n_sft_val >= n_sft_total:
        n_sft_val = max(1, n_sft_total // 10)
    sft_val_docs = interleaved_sft[:n_sft_val]
    sft_train_docs = interleaved_sft[n_sft_val:]

    sft_train_bin = "sft_train_shard_0000.bin"
    sft_train_meta = "sft_train_shard_0000.meta.json"
    n_sft_train_toks, n_sft_train_docs, max_sft_train_tok = _pack_sft_split(
        sft_train_docs,
        tokenizer=tokenizer,
        eos_token_id=eos_token_id,
        bin_path=shards_path / sft_train_bin,
        meta_path=shards_path / sft_train_meta,
    )

    sft_val_bin = "sft_val_shard_0000.bin"
    sft_val_meta = "sft_val_shard_0000.meta.json"
    n_sft_val_toks, n_sft_val_docs, max_sft_val_tok = _pack_sft_split(
        sft_val_docs,
        tokenizer=tokenizer,
        eos_token_id=eos_token_id,
        bin_path=shards_path / sft_val_bin,
        meta_path=shards_path / sft_val_meta,
    )

    overall_max_tok = max(max_pretrain_tok, max_sft_train_tok, max_sft_val_tok)

    manifest: Dict[str, Any] = {
        "dataset": NEMOTRON_SAMPLE_REPO,
        "tokenizer": tokenizer_name,
        "eos_token_id": eos_token_id,
        "dtype": "uint32",
        "vocab_size_limit": QWEN3_VOCAB_SIZE,
        "max_token_id": int(overall_max_tok),
        "shard_tokens": int(shard_tokens),
        "val_tokens": int(val_tokens),
        "sft_val_fraction": float(sft_val_fraction),
        "train_shards": train_shards_meta,
        "val_shards": val_shards_meta,
        "sft_train_shards": [
            {
                "filename": sft_train_bin,
                "meta_filename": sft_train_meta,
                "num_tokens": int(n_sft_train_toks),
                "num_docs": int(n_sft_train_docs),
            }
        ],
        "sft_val_shards": [
            {
                "filename": sft_val_bin,
                "meta_filename": sft_val_meta,
                "num_tokens": int(n_sft_val_toks),
                "num_docs": int(n_sft_val_docs),
            }
        ],
        "total_train_tokens": int(num_train_tokens),
        "total_val_tokens": int(val_tokens),
        "total_sft_train_tokens": int(n_sft_train_toks),
        "total_sft_val_tokens": int(n_sft_val_toks),
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


class DeterministicMemmapLoader:
    """Sequential, zero-copy-friendly uint32 memmap loader with exact `(shard_id, token_offset, epoch)` state."""

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        micro_batch: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
        return_shifted_labels: bool = False,
    ) -> None:
        if not shard_paths:
            raise ValueError("shard_paths must be non-empty.")
        if micro_batch < 1 or seq_len < 1:
            raise ValueError(f"micro_batch ({micro_batch}) and seq_len ({seq_len}) must be >= 1.")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}.")

        self.shard_paths = [Path(p) for p in shard_paths]
        self.micro_batch = int(micro_batch)
        self.seq_len = int(seq_len)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = torch.device(device)
        self.return_shifted_labels = bool(return_shifted_labels)

        self._memmaps: List[np.memmap] = []
        for p in self.shard_paths:
            if not p.exists():
                raise FileNotFoundError(f"Shard file not found: {p}")
            if p.stat().st_size % 4 != 0:
                raise ValueError(f"Shard file size is not a multiple of 4 bytes (uint32): {p}")
            mm = np.memmap(p, dtype=np.uint32, mode="r")
            if len(mm) == 0:
                raise ValueError(f"Shard file is empty: {p}")
            self._memmaps.append(mm)

        self.shard_id: int = 0
        self.token_offset: int = 0
        self.epoch: int = 0

    @property
    def shard_lengths(self) -> List[int]:
        return [len(mm) for mm in self._memmaps]

    def _advance_shard_if_needed(self, sid: int, off: int, ep: int) -> Tuple[int, int, int]:
        if off >= len(self._memmaps[sid]):
            sid += 1
            off = 0
            if sid >= len(self._memmaps):
                sid = 0
                ep += 1
        return sid, off, ep

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read next deterministic `[micro_batch, seq_len]` `(input_ids, labels)` batch.

        By default (`return_shifted_labels=False`), `labels == input_ids` (matching Hugging Face
        `Qwen3ForCausalLM` and `Qwen3LoopedCSAEngram.forward`, which perform the 1-token causal
        shift internally). Set `return_shifted_labels=True` only for external pre-shifted loops.
        """
        stride = (self.seq_len + 1) if self.return_shifted_labels else self.seq_len
        total_tokens = self.world_size * self.micro_batch * stride
        buf = np.empty(total_tokens, dtype=np.int64)

        sid = self.shard_id
        off = self.token_offset
        ep = self.epoch

        pos = 0
        while pos < total_tokens:
            sid, off, ep = self._advance_shard_if_needed(sid, off, ep)
            mm = self._memmaps[sid]
            avail = len(mm) - off
            take = min(avail, total_tokens - pos)
            buf[pos : pos + take] = mm[off : off + take]
            pos += take
            off += take
            sid, off, ep = self._advance_shard_if_needed(sid, off, ep)

        # Commit exact cursor atomically after reading the full batch
        self.shard_id = sid
        self.token_offset = off
        self.epoch = ep

        reshaped = buf.reshape(self.world_size, self.micro_batch, stride)
        rank_chunk = np.ascontiguousarray(reshaped[self.rank])
        tensor_chunk = torch.from_numpy(rank_chunk).to(device=self.device, dtype=torch.long)
        if self.return_shifted_labels:
            input_ids = tensor_chunk[:, :-1].contiguous()
            labels = tensor_chunk[:, 1:].contiguous()
            return input_ids, labels
        return tensor_chunk, tensor_chunk.clone()

    def state_dict(self) -> Dict[str, int]:
        return {
            "shard_id": int(self.shard_id),
            "token_offset": int(self.token_offset),
            "epoch": int(self.epoch),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        sid = int(state["shard_id"])
        off = int(state["token_offset"])
        ep = int(state["epoch"])
        if not (0 <= sid < len(self._memmaps)):
            raise ValueError(f"shard_id {sid} out of range [0, {len(self._memmaps)})")
        if not (0 <= off <= len(self._memmaps[sid])):
            raise ValueError(f"token_offset {off} out of range [0, {len(self._memmaps[sid])}]")
        if ep < 0:
            raise ValueError(f"epoch must be >= 0, got {ep}")
        self.shard_id = sid
        self.token_offset = off
        self.epoch = ep


class PackedSFTLoader:
    """Packs SFT documents into fixed-length sequences with prompt masking and 4D doc-boundary masks."""

    def __init__(
        self,
        shard_bin_path: str | Path,
        meta_json_path: str | Path,
        micro_batch: int,
        seq_len: int,
        pad_token_id: int = QWEN3_EOS_TOKEN_ID,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        if micro_batch < 1 or seq_len < 1:
            raise ValueError(f"micro_batch ({micro_batch}) and seq_len ({seq_len}) must be >= 1.")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}.")

        self.shard_bin_path = Path(shard_bin_path)
        self.meta_json_path = Path(meta_json_path)
        self.micro_batch = int(micro_batch)
        self.seq_len = int(seq_len)
        self.pad_token_id = int(pad_token_id)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = torch.device(device)

        self._memmap = np.memmap(self.shard_bin_path, dtype=np.uint32, mode="r")
        with open(self.meta_json_path, "r", encoding="utf-8") as f:
            raw_meta = json.load(f)
        if not raw_meta:
            raise ValueError(f"SFT metadata is empty: {self.meta_json_path}")
        self._docs: List[Tuple[int, int, int]] = [
            (int(entry[0]), int(entry[1]), int(entry[2])) for entry in raw_meta
        ]

        self.doc_cursor: int = 0
        self.epoch: int = 0

    def _pack_single_sequence(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        L = self.seq_len
        seq_tokens = np.full(L, self.pad_token_id, dtype=np.int64)
        seq_labels = np.full(L, -100, dtype=np.int64)
        seq_pos_ids = np.zeros(L, dtype=np.int64)
        seq_doc_ids = np.full(L, -1, dtype=np.int64)

        cur_pos = 0
        local_doc_id = 0
        while cur_pos < L:
            if self.doc_cursor >= len(self._docs):
                self.doc_cursor = 0
                self.epoch += 1

            doc_start, prompt_len, doc_len = self._docs[self.doc_cursor]
            remaining = L - cur_pos

            # Wait until next sequence if doc won't fit alongside earlier docs;
            # if sequence is empty and doc > L, truncate to L so we always make forward progress.
            if doc_len > remaining and cur_pos > 0:
                break

            take_len = min(doc_len, remaining)
            doc_slice = self._memmap[doc_start : doc_start + take_len].astype(np.int64)

            seq_tokens[cur_pos : cur_pos + take_len] = doc_slice
            seq_pos_ids[cur_pos : cur_pos + take_len] = np.arange(take_len, dtype=np.int64)
            seq_doc_ids[cur_pos : cur_pos + take_len] = local_doc_id

            # Mask prompt tokens AND always mask token 0 of each document (cross-doc boundary)
            mask_until = max(1, min(prompt_len, take_len))
            if mask_until < take_len:
                seq_labels[cur_pos + mask_until : cur_pos + take_len] = doc_slice[mask_until:]

            cur_pos += take_len
            local_doc_id += 1
            self.doc_cursor += 1
            if self.doc_cursor >= len(self._docs):
                self.doc_cursor = 0
                self.epoch += 1

        return seq_tokens, seq_labels, seq_pos_ids, seq_doc_ids

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(input_ids, labels, position_ids, attn_mask_4d)` for packed SFT."""
        total_seqs = self.world_size * self.micro_batch
        all_tokens = np.empty((total_seqs, self.seq_len), dtype=np.int64)
        all_labels = np.empty((total_seqs, self.seq_len), dtype=np.int64)
        all_pos_ids = np.empty((total_seqs, self.seq_len), dtype=np.int64)
        all_doc_ids = np.empty((total_seqs, self.seq_len), dtype=np.int64)

        for idx in range(total_seqs):
            toks, labs, pids, dids = self._pack_single_sequence()
            all_tokens[idx] = toks
            all_labels[idx] = labs
            all_pos_ids[idx] = pids
            all_doc_ids[idx] = dids

        s0 = self.rank * self.micro_batch
        s1 = s0 + self.micro_batch

        input_ids = torch.from_numpy(np.ascontiguousarray(all_tokens[s0:s1])).to(device=self.device, dtype=torch.long)
        labels = torch.from_numpy(np.ascontiguousarray(all_labels[s0:s1])).to(device=self.device, dtype=torch.long)
        position_ids = torch.from_numpy(np.ascontiguousarray(all_pos_ids[s0:s1])).to(device=self.device, dtype=torch.long)
        doc_ids = torch.from_numpy(np.ascontiguousarray(all_doc_ids[s0:s1])).to(device=self.device, dtype=torch.long)

        # Document-boundary causal isolation: [B, 1, L, L] bool
        doc_q = doc_ids[:, None, :, None]
        doc_k = doc_ids[:, None, None, :]
        pos_q = position_ids[:, None, :, None]
        pos_k = position_ids[:, None, None, :]

        valid_doc = (doc_q >= 0) & (doc_q == doc_k) & (pos_q >= pos_k)
        # Guard padding rows with self-only diagonal attention so SDPA never receives an all-False row
        diag = torch.eye(self.seq_len, dtype=torch.bool, device=self.device)[None, None, :, :]
        pad_self = (doc_q < 0) & diag
        attn_mask_4d = (valid_doc | pad_self).contiguous()

        return input_ids, labels, position_ids, attn_mask_4d

    def state_dict(self) -> Dict[str, int]:
        return {"doc_cursor": int(self.doc_cursor), "epoch": int(self.epoch)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        doc_cursor = int(state["doc_cursor"])
        epoch = int(state["epoch"])
        if not (0 <= doc_cursor < len(self._docs)):
            raise ValueError(f"doc_cursor {doc_cursor} out of range [0, {len(self._docs)})")
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        self.doc_cursor = doc_cursor
        self.epoch = epoch


class PackedMultiTurnChatSFTLoader:
    """Packs multi-turn ChatML SFT documents into fixed-length sequences.

    Yields `(input_ids, labels, position_ids, attention_mask)` where:
      - `labels` uses per-token `loss_mask.bin` (`0` -> `-100`) AND masks token 0 of every
        packed document (`-100`) to prevent cross-document causal prediction leakage.
      - `position_ids` resets to `0..doc_len-1` at the start of every packed document.
      - `attention_mask` is `[B, 1, L, L]` `torch.bool` enforcing strict per-document causal
        isolation (`(doc_id_q >= 0) & (doc_id_q == doc_id_k) & (pos_q >= pos_k)`) plus
        diagonal self-attention on padding tokens.
    """

    def __init__(
        self,
        shard_bin_path: str | Path,
        loss_mask_bin_path: str | Path,
        doc_boundaries_json_path: str | Path,
        micro_batch: int,
        seq_len: int,
        pad_token_id: int = QWEN3_EOS_TOKEN_ID,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        if micro_batch < 1 or seq_len < 1:
            raise ValueError(f"micro_batch ({micro_batch}) and seq_len ({seq_len}) must be >= 1.")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}.")

        self.shard_bin_path = Path(shard_bin_path)
        self.loss_mask_bin_path = Path(loss_mask_bin_path)
        self.doc_boundaries_json_path = Path(doc_boundaries_json_path)
        self.micro_batch = int(micro_batch)
        self.seq_len = int(seq_len)
        self.pad_token_id = int(pad_token_id)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = torch.device(device)

        self._tok_mm = np.memmap(self.shard_bin_path, dtype=np.uint32, mode="r")
        self._mask_mm = np.memmap(self.loss_mask_bin_path, dtype=np.uint8, mode="r")
        if len(self._tok_mm) != len(self._mask_mm):
            raise ValueError(
                f"Token shard length ({len(self._tok_mm)}) != loss mask length ({len(self._mask_mm)})."
            )

        with open(self.doc_boundaries_json_path, "r", encoding="utf-8") as f:
            raw_bounds = json.load(f)
        if not raw_bounds:
            raise ValueError(f"Document boundaries JSON is empty: {self.doc_boundaries_json_path}")

        self._docs: List[Tuple[int, int]] = [(int(entry[0]), int(entry[1])) for entry in raw_bounds]
        self.doc_cursor: int = 0
        self.epoch: int = 0

    def _pack_single_sequence(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        L = self.seq_len
        seq_tokens = np.full(L, self.pad_token_id, dtype=np.int64)
        seq_labels = np.full(L, -100, dtype=np.int64)
        seq_pos_ids = np.zeros(L, dtype=np.int64)
        seq_doc_ids = np.full(L, -1, dtype=np.int64)

        cur_pos = 0
        local_doc_id = 0
        while cur_pos < L:
            if self.doc_cursor >= len(self._docs):
                self.doc_cursor = 0
                self.epoch += 1

            doc_start, doc_len = self._docs[self.doc_cursor]
            remaining = L - cur_pos
            if doc_len > remaining and cur_pos > 0:
                break

            take_len = min(doc_len, remaining)
            tok_slice = self._tok_mm[doc_start : doc_start + take_len].astype(np.int64)
            mask_slice = self._mask_mm[doc_start : doc_start + take_len]

            seq_tokens[cur_pos : cur_pos + take_len] = tok_slice
            seq_pos_ids[cur_pos : cur_pos + take_len] = np.arange(take_len, dtype=np.int64)
            seq_doc_ids[cur_pos : cur_pos + take_len] = local_doc_id

            doc_labels = np.where(mask_slice > 0, tok_slice, -100)
            # Always mask token 0 of every packed document to prevent cross-document leakage
            doc_labels[0] = -100
            seq_labels[cur_pos : cur_pos + take_len] = doc_labels

            cur_pos += take_len
            local_doc_id += 1
            self.doc_cursor += 1
            if self.doc_cursor >= len(self._docs):
                self.doc_cursor = 0
                self.epoch += 1

        return seq_tokens, seq_labels, seq_pos_ids, seq_doc_ids

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(input_ids, labels, position_ids, attention_mask)`."""
        total_seqs = self.world_size * self.micro_batch
        all_tokens = np.empty((total_seqs, self.seq_len), dtype=np.int64)
        all_labels = np.empty((total_seqs, self.seq_len), dtype=np.int64)
        all_pos_ids = np.empty((total_seqs, self.seq_len), dtype=np.int64)
        all_doc_ids = np.empty((total_seqs, self.seq_len), dtype=np.int64)

        for idx in range(total_seqs):
            toks, labs, pids, dids = self._pack_single_sequence()
            all_tokens[idx] = toks
            all_labels[idx] = labs
            all_pos_ids[idx] = pids
            all_doc_ids[idx] = dids

        s0 = self.rank * self.micro_batch
        s1 = s0 + self.micro_batch

        input_ids = torch.from_numpy(np.ascontiguousarray(all_tokens[s0:s1])).to(device=self.device, dtype=torch.long)
        labels = torch.from_numpy(np.ascontiguousarray(all_labels[s0:s1])).to(device=self.device, dtype=torch.long)
        position_ids = torch.from_numpy(np.ascontiguousarray(all_pos_ids[s0:s1])).to(device=self.device, dtype=torch.long)
        doc_ids = torch.from_numpy(np.ascontiguousarray(all_doc_ids[s0:s1])).to(device=self.device, dtype=torch.long)

        doc_q = doc_ids[:, None, :, None]
        doc_k = doc_ids[:, None, None, :]
        pos_q = position_ids[:, None, :, None]
        pos_k = position_ids[:, None, None, :]

        valid_doc = (doc_q >= 0) & (doc_q == doc_k) & (pos_q >= pos_k)
        diag = torch.eye(self.seq_len, dtype=torch.bool, device=self.device)[None, None, :, :]
        pad_self = (doc_q < 0) & diag
        attn_mask_4d = (valid_doc | pad_self).contiguous()

        return input_ids, labels, position_ids, attn_mask_4d

    def state_dict(self) -> Dict[str, int]:
        return {"doc_cursor": int(self.doc_cursor), "epoch": int(self.epoch)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        doc_cursor = int(state["doc_cursor"])
        epoch = int(state["epoch"])
        if not (0 <= doc_cursor < len(self._docs)):
            raise ValueError(f"doc_cursor {doc_cursor} out of range [0, {len(self._docs)})")
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        self.doc_cursor = doc_cursor
        self.epoch = epoch
