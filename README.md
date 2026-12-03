# Qwen3-Looped-CSA2-Engram

**Recurrent-depth, cross-loop sparse-KV, and conditional-memory upcycling of `Qwen/Qwen3-0.6B-Base` — with a native `llama.cpp` port.**

- **Technical Release Report (Live Site):** [qwen3-looped.amuhak.com](https://qwen3-looped.amuhak.com/) ([`docs/index.html`](docs/index.html))
- **Weights (`safetensors`):** [`amuhak/Qwen3-Looped-CSA2-Engram-0.6B`](https://huggingface.co/amuhak/Qwen3-Looped-CSA2-Engram-0.6B)
- **Imatrix GGUFs (`BF16` → `Q8_0` → `Q4_K_M-compact` → `IQ1_S`):** [`amuhak/Qwen3-Looped-CSA2-Engram-0.6B-GGUF`](https://huggingface.co/amuhak/Qwen3-Looped-CSA2-Engram-0.6B-GGUF)
- **`llama.cpp` Port:** [`amuhak/llama.cpp-qwen3-looped`](https://github.com/amuhak/llama.cpp-qwen3-looped) (branch `qwen3-looped`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quant_benchmarks_github_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/quant_benchmarks_unsloth.png">
  <img alt="Qwen3-Looped-CSA2-Engram-0.6B Imatrix GGUF Benchmarks" src="docs/quant_benchmarks_unsloth.png">
</picture>

---

## Architecture Overview

Starting from `Qwen/Qwen3-0.6B-Base` (preserving all 28 pretrained layers with a strict **Step-0 Parity Invariant**, `max_logit_diff = 0.0` at `R=1`), we combine three complementary mechanisms:

1. **Depth-V2 Recurrent Looping (`4L Prelude + 20L Shared Core × R=3 + 4L Coda = 68 effective layers`):**
   - Unshared per-loop RMSNorms, per-loop residual scalars, and rank-16 per-loop LoRAs (`11.88M` params) break weight-tied symmetry while keeping parameter count compact (~1.2B effective active params per full `R=3` pass).
   - Input-preserving anchor mixing caches the Prelude output and blends it back before loops `r >= 1`.
   - **Ouro Stage II Exit Calibration** freezes the backbone and trains only the `1,025`-param exit gate, delivering up to **2.55× real wall-clock decode speedup** on H200 (`90.9 tok/s` at `q=0.50` vs. `35.6 tok/s` fixed `R=3`).
2. **Cross-Loop CSA2 + Triton Packed FP4 Global KV (`10.67×` core KV compression):**
   - Loop `0` runs in `Full` mode, writing packed E2M1/E4M3 group-16 FP4 global KV + lightweight indexer keys `K_idx` (`d=64`).
   - Loops `1..2` run in `Reindex` mode: **0 bytes** of new global KV written, issuing fresh Top-K (`K=1024`) sparse queries per loop (`max_abs_diff = 0.0` vs. STE, `805.1 GB/s` Triton unpack).
3. **Engram Conditional Memory (~512M params):**
   - Deterministic multi-head SplitMix64 `2`/`3`-gram hash table over NFKC-canonicalized Qwen3 tokens, fetched **once** per token before Loop 0 and re-gated via RMSNorm dot-product + causal `ShortConv` inside every loop pass (`W_out = 0` init).

---

## Headline Results

All Looped+CSA2+Engram evaluations run in full `sparse_fp4` mode (`10.67×` core KV compression). Compare **6B Looped (Iso)** vs. **6B Dense R=1** for pure architecture isolation at matched tokens & SFT, and **20B** columns for the full 20B scale-up + unified multi-turn SFT + Dr. GRPO recipe:

| Benchmark | 6B Dense R=1 | 6B Looped (Iso) | 20B Pre-RL SFT | 20B Post-RL + Ouro |
| :--- | :---: | :---: | :---: | :---: |
| **8K Pretrain Val PPL** (↓) | 3.5965 | 3.2126 (`-10.7%`) | **2.9639** (`-17.6%`) | 2.9827 (`-17.1%`) |
| **HumanEval** (`pass@1`) | 39.02% | 38.41% | 42.07% | **47.56%** (`+8.54%`) |
| **MBPP** (`pass@1`) | 41.25% | 38.52% | **48.64%** (`+7.39%`) | 43.97% |
| **BFCL v3 AST** (`n=400`) | 25.00% | 25.00% | **61.25%** | 58.50% |
| **MATH-500 (No-Think, cap=1024)** | 33.60% | 31.80% | — | **34.80%** (`R1 33.0 → R3 34.8%`) |
| **GPQA-Diamond (4-Perm Mean)** | 27.53% | **30.30%** (`+2.77%`) | 27.65% | 29.17% *(Step-100: 29.67%)* |
| **8K / 16K FP4 NIAH** | — | **100% / 100%** | **100% / 100%** | **100% / 100%** |
| **8K RULER (`Reindex` / `Reuse`)** | — | 71.9% / 75.0% | 53.1% / 50.0% | **68.75% / 65.62%** (`+3.13%`) |

### KV Cache Footprint (per 1M tokens)
- Naive Looped `R=3` (68 eff. layers, BF16): `278.5 GB / 1M`
- PyTorch `sparse_fp4` Core + BF16 Prelude/Coda + `K_idx`: `58.4 GB / 1M` (`23.0 GB` core KV)
- `llama.cpp` recommended (`K q8_0 + V q4_0`, all 28 layers + `K_idx`): **`49.2 GB / 1M`** (~`805 MB` at 16K context)

---

## Quickstart

### 1. Run Locally with `llama.cpp` (Recommended)
Build the `qwen3-looped` branch of `amuhak/llama.cpp-qwen3-looped` and download `qwen3looped-Q8_0.gguf` (`1.37 GB`, `0.0015` mean KL / `98.2%` top-1 parity vs. PyTorch):

```bash
llama-server -m qwen3looped-Q8_0.gguf \
  -c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q4_0 \
  --host 0.0.0.0 --port 8001
```

> **Why `K q8_0 + V q4_0` instead of `q4_0` for both?** Prelude (`0..3`) and Coda (`24..27`) layers were never trained with 4-bit KV QAT; quantizing their Keys to `q4_0` causes `KL = 1.37`, whereas `K q8_0 + V q4_0` achieves **`KL = 0.0043` / `96.6%` top-1 agreement** at ~`760–805 MB` for 16K context.

### 2. Run Locally with PyTorch (OpenAI-Compatible Server + Web UI)

```bash
pip install -e .
pip install fastapi uvicorn

python scripts/serve_openai.py \
  --ckpt path/to/Qwen3-Looped-CSA2-Engram-0.6B \
  --port 8001
```

### 3. Convert PyTorch Checkpoint to GGUF

```bash
python scripts/llamacpp/convert_qwen3_looped_to_gguf.py \
  --checkpoint path/to/stage4_20b_flagship_grpo_best_ouro.pt \
  --llama-cpp path/to/llama.cpp-qwen3-looped \
  --outfile qwen3looped-bf16.gguf
```

---

## Repository Layout

- `src/looped_qwen3/` — Model architecture, Depth-V2 looping, Engram conditional memory, Cross-Loop CSA2, Triton FP4 KV kernels, `FastLoopedDecoder`
- `scripts/` — Training (`train_stage1.py`, `train_stage2_csa2.py`, `train_stage3.py`, `train_grpo_depth.py`), data packing, evaluation, OpenAI serving (`serve_openai.py`), and `llamacpp/` GGUF conversion & parity tools
- `tests/` — Base parity, data resumption, and architectural unit tests
- `docs/index.html` — Interactive technical release report (system light/dark synced)

---

## Honest Limitations

- **Context beyond 8K on multi-key retrieval:** Because 20B Stage 2 CSA2 trained at `L=8192`, single-needle NIAH generalizes cleanly to `16K` (`100%`), whereas multi-key RULER drops at `16K/32K` (`15.6% / 0.0%`). (The 6B reference run that included 16K/32K Stage-2 steps scores `75.0% / 50.0%` at `16K / 32K`.)
- **GRPO chain-of-thought verbosity:** Unfrozen-core Dr. GRPO boosted HumanEval (`+5.5%`), 4-perm GPQA (`+1.5%`), and 8K RULER (`+15.6%`) while slightly lengthening `<think>` traces (`52%` hitting a 2,048-token cap on MATH-500 Think mode vs. `34.8%` in matched No-Think mode).

---

## License & Attribution

- Code in this repository is licensed under **Apache-2.0** ([`LICENSE`](LICENSE)).
- Upcycled from [`Qwen/Qwen3-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-0.6B-Base) (Apache-2.0).
- Pretraining and post-training mixtures derived from NVIDIA Nemotron open datasets (`Nemotron-ClimbMix`, `Nemotron-CC-Math-v1`, `Nemotron-CC-Code-v1`, `Nemotron-Pretraining-SFT-v1`, `Nemotron-Post-Training-Dataset-v2`).
