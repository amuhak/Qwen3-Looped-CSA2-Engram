"""Milestone 1 verification suite:
1. CPU data packing (`nvidia/Nemotron-Pretraining-Dataset-sample`), uint32 shard integrity,
   multi-shard rollover in `DeterministicMemmapLoader`, and prompt-masking / 4D doc-boundary
   isolation in `PackedSFTLoader`.
2. Deterministic 20-step training + mid-step-10 `SIGTERM` preemption + checkpoint resume
   matching steps 11-20 losses and exact `(shard_id, token_offset, epoch)` cursors.

Runnable via both:
    pytest tests/test_milestone1_data_and_resume.py
    python tests/test_milestone1_data_and_resume.py
"""

from __future__ import annotations

import gc
import json
import os
import random
import signal
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

# Ensure `<repo_root>/src` is importable when running directly via `python tests/test_milestone1_data_and_resume.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from looped_qwen3 import Qwen3LoopedCSAEngram, Qwen3LoopedCSAEngramConfig  # noqa: E402
from looped_qwen3.checkpoint import (  # noqa: E402
    GracefulKiller,
    load_resumable_checkpoint,
    save_resumable_checkpoint,
)
from looped_qwen3.data import (  # noqa: E402
    QWEN3_VOCAB_SIZE,
    DeterministicMemmapLoader,
    PackedSFTLoader,
    pack_nemotron_dataset,
)


MODEL_ID = os.environ.get("QWEN3_MODEL_ID", "Qwen/Qwen3-0.6B-Base")
_CLUSTER_WORK = Path(os.environ.get("LOOPED_LLM_WORK_DIR", "."))


def _default_base_dir() -> Path:
    if _CLUSTER_WORK.exists():
        return _CLUSTER_WORK
    return _REPO_ROOT


def _get_dirs() -> Tuple[Path, Path, Path]:
    base = _default_base_dir()
    raw_dir = Path(os.environ.get("LOOPED_QWEN3_RAW_DIR", str(base / "data" / "raw")))
    shards_dir = Path(os.environ.get("LOOPED_QWEN3_SHARDS_DIR", str(base / "data" / "shards")))
    ckpt_dir = Path(os.environ.get("LOOPED_QWEN3_M1_CKPT_DIR", str(base / "checkpoints" / "milestone1_test")))
    return raw_dir, shards_dir, ckpt_dir


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cleanup(*objs: object) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_determinism() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def test_pack_and_shard_integrity() -> None:
    """Pack Nemotron-Pretraining-Dataset-sample and verify uint32 shards, rollover, and PackedSFTLoader."""
    raw_dir, shards_dir, _ = _get_dirs()
    print(f"\n[test_pack_and_shard_integrity] raw_dir={raw_dir}, shards_dir={shards_dir}")

    manifest = pack_nemotron_dataset(
        raw_dir=raw_dir,
        shards_dir=shards_dir,
        tokenizer_name=MODEL_ID,
        shard_tokens=2_000_000,
        val_tokens=300_000,
        sft_val_fraction=0.1,
        force=False,
    )

    assert manifest["dtype"] == "uint32"
    assert manifest["max_token_id"] < QWEN3_VOCAB_SIZE

    train_shard_paths = [shards_dir / entry["filename"] for entry in manifest["train_shards"]]
    val_shard_paths = [shards_dir / entry["filename"] for entry in manifest["val_shards"]]
    sft_train_bin = shards_dir / manifest["sft_train_shards"][0]["filename"]
    sft_train_meta = shards_dir / manifest["sft_train_shards"][0]["meta_filename"]
    sft_val_bin = shards_dir / manifest["sft_val_shards"][0]["filename"]
    sft_val_meta = shards_dir / manifest["sft_val_shards"][0]["meta_filename"]

    assert len(train_shard_paths) >= 2, f"Expected >= 2 train shards, got {len(train_shard_paths)}"
    assert (shards_dir / "val_shard_0000.bin").exists()
    assert sft_train_bin.exists() and sft_train_meta.exists()
    assert sft_val_bin.exists() and sft_val_meta.exists()

    # Check every .bin file is uint32 and strictly < 151936
    all_bins = train_shard_paths + val_shard_paths + [sft_train_bin, sft_val_bin]
    for bin_path in all_bins:
        assert bin_path.exists(), f"Missing shard: {bin_path}"
        nbytes = bin_path.stat().st_size
        assert nbytes > 0 and nbytes % 4 == 0, f"Invalid uint32 byte size ({nbytes}) on {bin_path}"
        mm = np.memmap(bin_path, dtype=np.uint32, mode="r")
        assert mm.dtype == np.uint32
        max_id = int(mm.max())
        assert max_id < QWEN3_VOCAB_SIZE, f"{bin_path} has token ID {max_id} >= {QWEN3_VOCAB_SIZE}"

    print(
        f"  Packed {len(train_shard_paths)} train shards ({manifest['total_train_tokens']:,} tokens), "
        f"val={manifest['total_val_tokens']:,} tokens, "
        f"sft_train={manifest['total_sft_train_tokens']:,} tokens, "
        f"sft_val={manifest['total_sft_val_tokens']:,} tokens, max_token_id={manifest['max_token_id']}"
    )

    # 1) Test DeterministicMemmapLoader multi-shard rollover and epoch wrap
    micro_batch, seq_len = 2, 16
    stride = seq_len
    loader = DeterministicMemmapLoader(
        train_shard_paths, micro_batch=micro_batch, seq_len=seq_len, rank=0, world_size=1, device="cpu"
    )
    shard0_mm = np.memmap(train_shard_paths[0], dtype=np.uint32, mode="r")
    shard1_mm = np.memmap(train_shard_paths[1], dtype=np.uint32, mode="r")

    start_off = len(shard0_mm) - 10
    loader.load_state_dict({"shard_id": 0, "token_offset": start_off, "epoch": 0})
    in_ids, labels = loader.next_batch()
    assert in_ids.shape == (micro_batch, seq_len)
    assert labels.shape == (micro_batch, seq_len)

    state_after = loader.state_dict()
    expected_shard1_off = micro_batch * stride - 10
    assert state_after == {"shard_id": 1, "token_offset": expected_shard1_off, "epoch": 0}, (
        f"Unexpected rollover state: {state_after}"
    )

    expected_flat = np.concatenate([shard0_mm[start_off:], shard1_mm[:expected_shard1_off]]).astype(np.int64)
    expected_chunk = torch.from_numpy(expected_flat.reshape(micro_batch, stride))
    assert torch.equal(in_ids, expected_chunk)
    assert torch.equal(labels, expected_chunk)

    # Epoch wrap from last shard back to shard 0
    last_sid = len(train_shard_paths) - 1
    last_mm = np.memmap(train_shard_paths[last_sid], dtype=np.uint32, mode="r")
    loader.load_state_dict({"shard_id": last_sid, "token_offset": len(last_mm) - 5, "epoch": 0})
    loader.next_batch()
    wrap_state = loader.state_dict()
    assert wrap_state == {"shard_id": 0, "token_offset": micro_batch * stride - 5, "epoch": 1}, (
        f"Unexpected epoch wrap state: {wrap_state}"
    )

    # Multi-rank slicing check
    r0_loader = DeterministicMemmapLoader(
        train_shard_paths, micro_batch=2, seq_len=16, rank=0, world_size=2, device="cpu"
    )
    r1_loader = DeterministicMemmapLoader(
        train_shard_paths, micro_batch=2, seq_len=16, rank=1, world_size=2, device="cpu"
    )
    x0, _ = r0_loader.next_batch()
    x1, _ = r1_loader.next_batch()
    assert not torch.equal(x0, x1), "Rank 0 and Rank 1 batches must differ"
    assert r0_loader.state_dict() == r1_loader.state_dict()

    # 2) Test PackedSFTLoader prompt-masking & 4D doc-boundary causal isolation
    with open(sft_train_meta, "r", encoding="utf-8") as f:
        sft_meta_entries = json.load(f)
    has_prompt_masked_docs = any(entry[1] > 0 and entry[2] > entry[1] for entry in sft_meta_entries)
    assert has_prompt_masked_docs, "Expected SFT dataset to contain prompt+response documents with prompt_len > 0"

    sft_loader = PackedSFTLoader(
        shard_bin_path=sft_train_bin,
        meta_json_path=sft_train_meta,
        micro_batch=2,
        seq_len=512,
        device="cpu",
    )
    seen_multi_doc = False
    seen_masked_prompt = False
    seen_active_response = False

    for _ in range(10):
        s_in, s_lbl, s_pos, s_mask = sft_loader.next_batch()
        assert s_in.shape == (2, 512)
        assert s_lbl.shape == (2, 512)
        assert s_pos.shape == (2, 512)
        assert s_mask.shape == (2, 1, 512, 512)
        assert s_mask.dtype == torch.bool

        for b in range(2):
            # Reconstruct doc boundaries from position_ids resets (pos == 0) and padding
            pos_row = s_pos[b]
            lbl_row = s_lbl[b]
            in_row = s_in[b]
            mask_row = s_mask[b, 0]

            # Find non-padding prefix length:
            # First token is always part of a doc (pos=0), subsequent docs start where pos==0
            # Padding positions also have pos==0 and labels==-100 and self-only attention
            doc_starts: List[int] = []
            for t in range(512):
                if pos_row[t].item() == 0:
                    # Check if padding: padding rows only attend to themselves and have label -100,
                    # whereas a real doc of length >= 2 attends to its second token at t+1 -> t
                    is_pad = (t > 0) and (lbl_row[t].item() == -100) and (
                        t + 1 >= 512 or not bool(mask_row[t + 1, t].item())
                    )
                    if not is_pad:
                        doc_starts.append(t)

            assert len(doc_starts) >= 1 and doc_starts[0] == 0
            if len(doc_starts) >= 2:
                seen_multi_doc = True

            # Compute per-position doc_id (-1 for padding)
            doc_id_of = [-1] * 512
            for d_idx, start_t in enumerate(doc_starts):
                end_t = doc_starts[d_idx + 1] if d_idx + 1 < len(doc_starts) else 512
                for t in range(start_t, end_t):
                    if t > start_t and pos_row[t].item() == 0:
                        break
                    assert pos_row[t].item() == (t - start_t), (
                        f"position_ids mismatch at b={b}, t={t}: got {pos_row[t].item()}, expected {t - start_t}"
                    )
                    doc_id_of[t] = d_idx

            # Check cross-document first-token masking & valid response labels match input_ids
            for d_idx, start_t in enumerate(doc_starts):
                assert lbl_row[start_t].item() == -100, f"Doc {d_idx} first token at {start_t} must be masked (-100)"
            for t in range(512):
                if doc_id_of[t] == -1:
                    assert lbl_row[t].item() == -100
                    assert bool(mask_row[t, t].item()) is True
                    if t > 0:
                        assert not bool(mask_row[t, :t].any().item())
                else:
                    if lbl_row[t].item() == -100:
                        seen_masked_prompt = True
                    else:
                        seen_active_response = True
                        assert lbl_row[t].item() == in_row[t].item()

            # Check 4D causal + doc-boundary isolation across sampled pairs
            doc_id_t = torch.tensor(doc_id_of, dtype=torch.long)
            valid_q = doc_id_t >= 0
            same_doc = (doc_id_t[:, None] == doc_id_t[None, :]) & valid_q[:, None]
            causal = torch.tril(torch.ones((512, 512), dtype=torch.bool))
            pad_diag = (~valid_q[:, None]) & torch.eye(512, dtype=torch.bool)
            expected_mask = (same_doc & causal) | pad_diag
            assert torch.equal(mask_row, expected_mask), "4D doc-boundary mask mismatch!"

    assert seen_multi_doc, "Expected at least one packed sequence with >= 2 SFT documents"
    assert seen_masked_prompt, "Expected prompt tokens masked with -100"
    assert seen_active_response, "Expected active response tokens with non-(-100) labels"
    print("  Verified uint32 shards, multi-shard rollover, epoch wrap, SFT prompt masking, and 4D doc-boundary masks.")


def _build_training_components(
    config: Qwen3LoopedCSAEngramConfig,
    train_shards: List[Path],
    micro_batch: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[Qwen3LoopedCSAEngram, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, DeterministicMemmapLoader]:
    model = Qwen3LoopedCSAEngram(config).to(dtype=torch.bfloat16, device=device)
    # Match from_qwen3_pretrained precision for alpha_mix & rotary inv_freq
    model.alpha_mix.data = model.alpha_mix.data.float()
    model.rotary_emb.inv_freq = model.rotary_emb.inv_freq.float()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: max(0.1, 1.0 - 0.02 * step)
    )
    loader = DeterministicMemmapLoader(
        train_shards, micro_batch=micro_batch, seq_len=seq_len, rank=0, world_size=1, device=device
    )
    return model, optimizer, scheduler, loader


def test_deterministic_sigterm_kill_and_resume_20_steps() -> None:
    """Verify killing a 20-step R=3 run via SIGTERM at step 10 and resuming reproduces steps 11-20."""
    _configure_determinism()
    device = _get_device()
    raw_dir, shards_dir, ckpt_dir = _get_dirs()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_step0 = ckpt_dir / "ckpt_step0.pt"
    ckpt_step10 = ckpt_dir / "ckpt_step10.pt"

    print(f"\n[test_deterministic_sigterm_kill_and_resume_20_steps] device={device}, ckpt_dir={ckpt_dir}")

    manifest = pack_nemotron_dataset(
        raw_dir=raw_dir,
        shards_dir=shards_dir,
        tokenizer_name=MODEL_ID,
        shard_tokens=2_000_000,
        val_tokens=300_000,
        sft_val_fraction=0.1,
        force=False,
    )
    train_shards = [shards_dir / entry["filename"] for entry in manifest["train_shards"]]
    micro_batch = 2
    seq_len = 128

    # Seed and save step-0 checkpoint from pretrained Qwen/Qwen3-0.6B-Base
    _seed_everything(1234)
    init_model = Qwen3LoopedCSAEngram.from_qwen3_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device=device,
        num_loops=3,
        engram_enabled=True,
        engram_zero_init=True,
        engram_table_size=4099,
        csa2_mode="dense",
    )
    config = init_model.config
    init_opt = torch.optim.AdamW(init_model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
    init_sched = torch.optim.lr_scheduler.LambdaLR(
        init_opt, lr_lambda=lambda step: max(0.1, 1.0 - 0.02 * step)
    )
    init_loader = DeterministicMemmapLoader(
        train_shards, micro_batch=micro_batch, seq_len=seq_len, rank=0, world_size=1, device=device
    )
    save_resumable_checkpoint(ckpt_step0, init_model, init_opt, init_sched, init_loader, global_step=0)
    _cleanup(init_model, init_opt, init_sched, init_loader)

    # --- Run A: uninterrupted steps 1..20 ---
    losses_a: List[float] = []
    model_a, opt_a, sched_a, loader_a = _build_training_components(
        config, train_shards, micro_batch, seq_len, device
    )
    load_resumable_checkpoint(ckpt_step0, model_a, opt_a, sched_a, loader_a, restore_rng=True, map_location="cpu")
    model_a.train()
    cursor_a_10: Dict[str, int] = {}
    for step in range(1, 21):
        opt_a.zero_grad(set_to_none=True)
        x, y = loader_a.next_batch()
        out = model_a(input_ids=x, labels=y)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()
        opt_a.step()
        sched_a.step()
        losses_a.append(float(out.loss.detach().item()))
        if step == 10:
            cursor_a_10 = loader_a.state_dict()
    cursor_a_20 = loader_a.state_dict()
    _cleanup(model_a, opt_a, sched_a, loader_a)

    # --- Run B Part 1: steps 1..10 with SIGTERM triggered during step 10 ---
    losses_b: List[float] = []
    model_b1, opt_b1, sched_b1, loader_b1 = _build_training_components(
        config, train_shards, micro_batch, seq_len, device
    )
    load_resumable_checkpoint(
        ckpt_step0, model_b1, opt_b1, sched_b1, loader_b1, restore_rng=True, map_location="cpu"
    )
    model_b1.train()

    with GracefulKiller() as killer:
        for step in range(1, 21):
            opt_b1.zero_grad(set_to_none=True)
            x, y = loader_b1.next_batch()
            out = model_b1(input_ids=x, labels=y)
            assert out.loss is not None and torch.isfinite(out.loss)
            out.loss.backward()

            if step == 10:
                if os.name == "posix":
                    os.kill(os.getpid(), signal.SIGTERM)
                else:
                    signal.raise_signal(signal.SIGTERM)
                assert killer.stop_requested, "GracefulKiller did not capture SIGTERM"

            opt_b1.step()
            sched_b1.step()
            losses_b.append(float(out.loss.detach().item()))

            if killer.stop_requested:
                save_resumable_checkpoint(
                    ckpt_step10,
                    model_b1,
                    opt_b1,
                    sched_b1,
                    loader_b1,
                    global_step=step,
                    extra_meta={"reason": "sigterm_preempt"},
                )
                break

    assert len(losses_b) == 10, f"Expected clean exit after step 10, ran {len(losses_b)} steps"
    cursor_b_10 = loader_b1.state_dict()
    assert cursor_b_10 == cursor_a_10, f"Step 10 cursor mismatch: {cursor_b_10} != {cursor_a_10}"
    _cleanup(model_b1, opt_b1, sched_b1, loader_b1)

    # --- Run B Part 2: fresh model/optimizer/scheduler/loader resumed from ckpt_step10 ---
    model_b2, opt_b2, sched_b2, loader_b2 = _build_training_components(
        config, train_shards, micro_batch, seq_len, device
    )
    meta = load_resumable_checkpoint(
        ckpt_step10, model_b2, opt_b2, sched_b2, loader_b2, restore_rng=True, map_location="cpu"
    )
    assert meta["global_step"] == 10
    assert loader_b2.state_dict() == cursor_a_10
    model_b2.train()

    for step in range(meta["global_step"] + 1, 21):
        opt_b2.zero_grad(set_to_none=True)
        x, y = loader_b2.next_batch()
        out = model_b2(input_ids=x, labels=y)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()
        opt_b2.step()
        sched_b2.step()
        losses_b.append(float(out.loss.detach().item()))

    cursor_b_20 = loader_b2.state_dict()
    _cleanup(model_b2, opt_b2, sched_b2, loader_b2)

    assert cursor_b_20 == cursor_a_20, f"Step 20 cursor mismatch: {cursor_b_20} != {cursor_a_20}"

    print("  Step-by-step comparison (Steps 11..20 after SIGTERM resume):")
    diffs_11_20: List[float] = []
    for idx in range(10, 20):
        diff = abs(losses_a[idx] - losses_b[idx])
        diffs_11_20.append(diff)
        print(
            f"    step {idx + 1:2d}: loss_A={losses_a[idx]:.6f}, loss_B={losses_b[idx]:.6f}, abs_diff={diff:.3e}"
        )

    step11_diff = diffs_11_20[0]
    max_diff_11_20 = max(diffs_11_20)
    print(f"  step11_diff={step11_diff:.3e}, max_diff(11..20)={max_diff_11_20:.3e}")
    assert step11_diff < 1e-4, f"Step 11 loss diff {step11_diff} >= 1e-4"
    assert max_diff_11_20 < 1e-2, f"Max loss diff across steps 11..20 ({max_diff_11_20}) >= 1e-2"


def main() -> int:
    tests = [
        test_pack_and_shard_integrity,
        test_deterministic_sigterm_kill_and_resume_20_steps,
    ]
    print(f"Running Milestone 1 verification suite on {MODEL_ID} (device={_get_device()})...")
    for fn in tests:
        fn()
    print("\nALL MILESTONE 1 TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
