#!/usr/bin/env python3
"""Convert a Qwen3LoopedCSAEngram `.pt` checkpoint to a `qwen3looped` GGUF for llama.cpp.

Usage:
  python scripts/llamacpp/convert_qwen3_looped_to_gguf.py \
      --checkpoint checkpoints/stage4_20b_flagship_grpo_best_ouro.pt \
      --llama-cpp ../llama.cpp --outfile qwen3looped-bf16.gguf

Layout (see LLAMA_CPP_PORT_PLAN.md): prelude/core/coda map to blk.0..27 with standard Qwen3 names;
core layers add per-loop norms, residual scales, LoRAs (scale folded into lora_b) and CSA2 indexer
weights; Engram lives on blk.<loop.start> plus global `engram_table.<h>` tensors.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from looped_qwen3.engram import _next_primes, _splitmix64_odd_int64  # noqa: E402

ARCH = "qwen3looped"
QWEN3_BASE = "Qwen/Qwen3-0.6B-Base"


def _hf_snapshot_dir() -> str:
    hits = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))
    if not hits:
        raise FileNotFoundError(f"tokenizer for {QWEN3_BASE} not found in the HF cache")
    return hits[0]


def _engram_head_specs(cfg: dict) -> list[tuple[int, int, int, int, int, int]]:
    """Replicates EngramMemoryTable.__init__ (order, size, m0, m1, m2, seed) per head."""
    orders = list(cfg["engram_ngram_orders"])
    n_heads = int(cfg["engram_num_heads"])
    sizes = _next_primes(int(cfg["engram_table_size"]), len(orders) * n_heads)
    seen: set[int] = set()
    counter = 0

    def next_const() -> int:
        nonlocal counter
        while True:
            val = _splitmix64_odd_int64(counter)
            counter += 1
            if val not in seen:
                seen.add(val)
                return val

    specs = []
    h = 0
    for order in orders:
        for _ in range(n_heads):
            m0, m1, m2, seed = next_const(), next_const(), next_const(), next_const()
            specs.append((order, sizes[h], m0, m1, m2, seed))
            h += 1
    return specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--llama-cpp", required=True, help="llama.cpp checkout (for gguf-py)")
    ap.add_argument("--outfile", required=True)
    ap.add_argument("--tokenizer-dir", default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.llama_cpp) / "gguf-py"))
    import gguf  # noqa: E402

    ckpt = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    sd: dict[str, torch.Tensor] = ckpt["model_state_dict"]
    cfg: dict = ckpt["extra_meta"]["config"]

    n_pre, n_core, n_coda = cfg["num_prelude_layers"], cfg["num_core_layers"], cfg["num_coda_layers"]
    n_loops = int(cfg["num_loops"])
    loop_start, loop_end = n_pre, n_pre + n_core
    assert cfg["tie_word_embeddings"] and torch.equal(sd["lm_head.weight"], sd["embed_tokens.weight"])
    assert cfg["loop_conditioned_norms"] and cfg["loop_lora_rank"] > 0 and not cfg["csa2_refresh_local_kv"]
    assert not cfg["csa2_per_loop_q_idx"] and not cfg["csa2_reuse_last_loop"]
    assert list(cfg["engram_inject_core_indices"]) == [0], "only Engram injection at core layer 0 is supported"
    lora_scale = float(cfg["loop_lora_alpha"]) / float(cfg["loop_lora_rank"])

    w = gguf.GGUFWriter(args.outfile, ARCH)
    used: set[str] = set()

    def get(key: str) -> torch.Tensor:
        used.add(key)
        return sd[key]

    def add_f32(name: str, t: torch.Tensor) -> None:
        w.add_tensor(name, t.detach().float().contiguous().numpy())

    def add_bf16(name: str, t: torch.Tensor) -> None:
        t = t.detach().to(torch.bfloat16).contiguous()
        raw = t.view(torch.int16).numpy().view(np.uint8).reshape(*t.shape[:-1], t.shape[-1] * 2)
        w.add_tensor(name, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)

    # ---- hparams ----
    w.add_context_length(int(cfg["max_position_embeddings"]))
    w.add_embedding_length(int(cfg["hidden_size"]))
    w.add_feed_forward_length(int(cfg["intermediate_size"]))
    w.add_block_count(int(cfg["num_hidden_layers"]))
    w.add_head_count(int(cfg["num_attention_heads"]))
    w.add_head_count_kv(int(cfg["num_key_value_heads"]))
    w.add_key_length(int(cfg["head_dim"]))
    w.add_value_length(int(cfg["head_dim"]))
    w.add_layer_norm_rms_eps(float(cfg["rms_norm_eps"]))
    w.add_rope_freq_base(float(cfg["rope_theta"]))
    w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)

    w.add_uint32(f"{ARCH}.loop.start", loop_start)
    w.add_uint32(f"{ARCH}.loop.end", loop_end)
    w.add_uint32(f"{ARCH}.loop.count", n_loops)
    anchor_mix = float(torch.sigmoid(get("alpha_mix").float()).item())
    w.add_float32(f"{ARCH}.loop.anchor_mix", anchor_mix)

    w.add_uint32(f"{ARCH}.csa2.top_k", int(cfg["csa2_top_k"]))
    w.add_uint32(f"{ARCH}.csa2.local_window", int(cfg["csa2_local_window"]))

    specs = _engram_head_specs(cfg)
    canon = get("engram_table.canonical_table")
    assert canon.shape == (int(cfg["vocab_size"]),) and int(canon.max()) < 2**31
    arr, i32, u32 = gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32, gguf.GGUFValueType.UINT32
    w.add_key_value(f"{ARCH}.engram.token_map", [int(x) for x in canon.tolist()], arr, sub_type=i32)
    w.add_key_value(f"{ARCH}.engram.ngram_orders", [s[0] for s in specs], arr, sub_type=u32)
    w.add_key_value(f"{ARCH}.engram.table_sizes", [s[1] for s in specs], arr, sub_type=u32)
    hash_consts: list[int] = []
    for _, _, m0, m1, m2, seed in specs:
        hash_consts += [m0, m1, m2, seed]
    w.add_key_value(f"{ARCH}.engram.hash_consts", hash_consts, gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.UINT64)

    # ---- tokenizer (mirrors llama.cpp conversion/base.py get_vocab_base for Qwen3) ----
    tok_dir = args.tokenizer_dir or _hf_snapshot_dir()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    vocab_size = int(cfg["vocab_size"])
    reverse_vocab = {i: t for t, i in tokenizer.vocab.items()}
    added_vocab = tokenizer.get_added_vocab()
    added_dec = tokenizer.added_tokens_decoder
    tokens: list[str] = []
    toktypes: list[int] = []
    for i in range(vocab_size):
        if i not in reverse_vocab:
            tokens.append(f"[PAD{i}]")
            toktypes.append(gguf.TokenType.UNUSED)
            continue
        token = reverse_vocab[i]
        if token in added_vocab:
            if not added_dec[i].normalized:
                token = tokenizer.decode(tokenizer.encode(token, add_special_tokens=False))
            looks_special = token.startswith("<|") and token.endswith("|>")
            toktypes.append(gguf.TokenType.CONTROL if (added_dec[i].special or looks_special)
                            else gguf.TokenType.USER_DEFINED)
        else:
            toktypes.append(gguf.TokenType.NORMAL)
        tokens.append(token)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(toktypes)
    gguf.SpecialVocab(tok_dir, load_merges=True).add_to_gguf(w)

    # ---- tensors ----
    add_bf16("token_embd.weight", get("embed_tokens.weight"))
    used.add("lm_head.weight")  # tied
    add_f32("output_norm.weight", get("norm.weight"))

    def layer_prefix(il: int) -> str:
        if il < loop_start:
            return f"prelude.{il}"
        if il < loop_end:
            return f"core.{il - loop_start}"
        return f"coda.{il - loop_end}"

    for il in range(int(cfg["num_hidden_layers"])):
        p = layer_prefix(il)
        b = f"blk.{il}"
        add_f32(f"{b}.attn_norm.weight", get(f"{p}.input_layernorm.weight"))
        add_f32(f"{b}.ffn_norm.weight", get(f"{p}.post_attention_layernorm.weight"))
        add_bf16(f"{b}.attn_q.weight", get(f"{p}.self_attn.q_proj.weight"))
        add_bf16(f"{b}.attn_k.weight", get(f"{p}.self_attn.k_proj.weight"))
        add_bf16(f"{b}.attn_v.weight", get(f"{p}.self_attn.v_proj.weight"))
        add_bf16(f"{b}.attn_output.weight", get(f"{p}.self_attn.o_proj.weight"))
        add_f32(f"{b}.attn_q_norm.weight", get(f"{p}.self_attn.q_norm.weight"))
        add_f32(f"{b}.attn_k_norm.weight", get(f"{p}.self_attn.k_norm.weight"))
        add_bf16(f"{b}.ffn_gate.weight", get(f"{p}.mlp.gate_proj.weight"))
        add_bf16(f"{b}.ffn_up.weight", get(f"{p}.mlp.up_proj.weight"))
        add_bf16(f"{b}.ffn_down.weight", get(f"{p}.mlp.down_proj.weight"))
        if not (loop_start <= il < loop_end):
            continue

        n_extra = n_loops - 1
        add_f32(f"{b}.attn_norm_loop.weight",
                torch.stack([get(f"{p}.extra_input_layernorms.{j}.weight") for j in range(n_extra)]))
        add_f32(f"{b}.ffn_norm_loop.weight",
                torch.stack([get(f"{p}.extra_post_attention_layernorms.{j}.weight") for j in range(n_extra)]))
        add_f32(f"{b}.loop_res_attn.weight", get(f"{p}.loop_res_scale_attn"))
        add_f32(f"{b}.loop_res_ffn.weight", get(f"{p}.loop_res_scale_mlp"))
        for src, dst in (("self_attn.q_loop_lora", "attn_q"), ("self_attn.o_loop_lora", "attn_output"),
                         ("mlp.gate_loop_lora", "ffn_gate"), ("mlp.up_loop_lora", "ffn_up"),
                         ("mlp.down_loop_lora", "ffn_down")):
            # [n_extra, rank, in] / [n_extra, out, rank]; the power-of-two scale folds exactly into lora_b
            add_bf16(f"{b}.{dst}_lora_a.weight", get(f"{p}.{src}.lora_a"))
            add_bf16(f"{b}.{dst}_lora_b.weight", get(f"{p}.{src}.lora_b").float() * lora_scale)
        add_bf16(f"{b}.csa2_q_idx.weight", get(f"{p}.self_attn.csa2_indexer.q_idx_proj.weight"))
        # stored transposed: scores = K_flat . (W_k_idx^T q_idx), so no indexer-key cache is needed
        add_bf16(f"{b}.csa2_k_idx_t.weight", get(f"{p}.self_attn.csa2_indexer.k_idx_proj.weight").t())

    # exit gate
    add_bf16("exit_gate.weight", get("exit_gate.proj.weight"))
    add_f32("exit_gate.bias", get("exit_gate.proj.bias"))

    # Engram: gate on the first core layer, tables global
    g = "engram_gates.0"
    b = f"blk.{loop_start}"
    add_bf16(f"{b}.engram_q.weight", get(f"{g}.w_q.weight"))
    add_bf16(f"{b}.engram_k.weight", get(f"{g}.w_k.weight"))
    add_bf16(f"{b}.engram_v.weight", get(f"{g}.w_v.weight"))
    add_bf16(f"{b}.engram_out.weight", get(f"{g}.w_out.weight"))
    add_f32(f"{b}.engram_q_norm.weight", get(f"{g}.q_norm.weight"))
    add_f32(f"{b}.engram_k_norm.weight", get(f"{g}.k_norm.weight"))
    add_f32(f"{b}.engram_conv.weight", get(f"{g}.short_conv.conv.weight").squeeze(1))  # [C, K] -> ne [K, C]
    # all heads in one [sum(sizes), head_dim] table; head h starts at row sum(sizes[:h])
    tables = []
    for h, (_, size, *_rest) in enumerate(specs):
        t = get(f"engram_table.tables.{h}.weight")
        assert t.shape[0] == size, (h, tuple(t.shape), size)
        tables.append(t)
    add_bf16("engram_table.weight", torch.cat(tables, dim=0))

    missing = sorted(set(sd.keys()) - used)
    if missing:
        raise RuntimeError(f"checkpoint tensors not exported: {missing[:20]} ({len(missing)} total)")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
    print(f"wrote {args.outfile} (anchor_mix={anchor_mix:.6f}, lora_scale={lora_scale})")


if __name__ == "__main__":
    main()
