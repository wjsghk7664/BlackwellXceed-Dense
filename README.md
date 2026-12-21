# BlackwellXceed-Dense (`bxd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/release-v0.2.0-2563EB.svg" alt="Release v0.2.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Blackwell%20sm__120a%20%7C%20sm__121a-0D9488.svg" alt="CUDA Blackwell sm_120a / sm_121a" /></a>
  <a href="#pre-quantized-models-on-huggingface"><img src="https://img.shields.io/badge/Formats-NVFP4%20%7C%20VTQ%20%7C%2028%20GGUF-F59E0B.svg" alt="Quant Formats" /></a>
  <a href="#multimodal-vision-50l-qat-mxfp8--nvfp4"><img src="https://img.shields.io/badge/Vision-50L%20QAT%20MXFP8%20VLM-7C3AED.svg" alt="Vision" /></a>
  <a href="#rtx-5090-32gb-benchmarks-pure-nvfp4"><img src="https://img.shields.io/badge/DFlash--2-1,034.5%20tok%2Fs%20Lossless-059669.svg" alt="DFlash-2 1034.5 tok/s" /></a>
</p>

**BlackwellXceed-Dense (`bxd`)** is a native C++20/CUDA inference engine engineered exclusively for **NVIDIA Blackwell (`sm_120a` & `sm_121a`)** GPUs — spanning consumer **12 GB / 16 GB Windows WDDM** cards (`RTX 5070`, `RTX 5060 Ti`, `RTX 5080`), **32 GB+** flagships (`RTX 5090`, `RTX PRO 6000`), and **NVIDIA DGX Spark (`GB10`, `sm_121a` ARM64 128 GB Unified Memory)**.
It runs **universal Dense Transformer GGUF models** (`Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`, `Phi-3/4`, `DeepSeek-R1-Distill`, `EXAONE`, `Cohere`) across **all 28 standard GGML quant formats (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`, `BF16`, ...)** alongside Blackwell-native **`NVFP4`**, **`VTQ`**, **`MXFP4`**, and **`MXFP8`** fast paths — with zero external driver-API/TMA dependencies on **Windows MSVC**, **Linux x86_64**, and **Linux ARM64 (`aarch64`)**.

**Jump to:** [Quick Start](#quick-start) · [Pre-Quantized Models](#pre-quantized-models-on-huggingface) · [Key Architecture](#key-architecture-highlights) · [VRAM & Context Ledger](#vram-ledger--max-int8-kv-capacity-0-offload) · [RTX 5090 Benchmarks](#rtx-5090-32gb-benchmarks-pure-nvfp4) · [RTX 5060 Ti Benchmarks](#rtx-5060-ti-16gb-benchmarks-16-gb--12-gb-tiers) · [Vision](#multimodal-vision-50l-qat-mxfp8--nvfp4)

---

## Pre-Quantized Models on HuggingFace

Consumer 12 GB / 16 GB **`NVFP4+VTQ`** bundles are pre-converted on HuggingFace (main GGUF + `DFlash-2` drafter + 50L `MXFP8+NVFP4` Vision `mmproj`).
For **24 GB / 32 GB+ GPUs (RTX 5090)**, repack Meta's official `NVFP4` weights directly on CPU in **~28 seconds** (no GPU needed).

| Target GPU Tier | Weight Recipe | Source / HuggingFace Repository | Main Size | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **RTX 5090 32GB** *(24GB+ / Linux 16GB AR)* | **Pure `NVFP4`** (`4.50 bpw`) | CPU repack [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (~28s) | **`14.61 GiB`** | 100% bit-exact Meta QAT; **`1,034.5 tok/s`** lossless |
| **RTX 5060 Ti / 5080 16GB** *(Win WDDM)* ⭐ | **`Win16G`** (`NVFP4+VTQ`, `3.85 bpw`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | NVFP4 Attn/Head + `VTQ_T3P5` FFN (`18.93 dB`); **`13.94 GiB`** w/ DF2 |
| **RTX 5070 12GB** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash`** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | `3.22 bpw` AR (`33.8 tok/s`) & `2.94 bpw` +DF2 `VTQ_T3` (`10.57 GiB`) |
| **16 GB Uncensored** *(Win WDDM)* | **`Win16G` Uncensored** (`NVFP4+VTQ`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.50 GiB`** | [`OpenUncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) via [`melkorvp`](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4); `o_proj 1.00%` + DF2 + 50L Vision |
| **12 GB Uncensored** *(Win WDDM / Linux)* | **`Win12G` Uncensored** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.44` / `9.54 GiB`** | Same uncensored base (`KL=0.017`, MMLU `87.7%`); includes DF2 `VTQ_T3` *(5090: repack `melkorvp --preset nvfp4`)* |

---

## Quick Start

### 1. Download Prebuilt Binary (`v0.2.0`) or Build from Source

#### Linux (`x86_64`, RTX 50xx / PRO 6000 `sm_120a`, CUDA 12.8+, GCC 13)

```bash
# Option A: Prebuilt Blackwell sm_120a binary
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.2.0/bxd-linux-x86_64-sm120a -o bxd
chmod +x bxd
export BXD=./bxd

# Option B: Build from source
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda -j
export BXD=./build-cuda/bxd

# Verify host tests & sm_120a kernels
./build-cuda/bxd-host-tests
"$BXD" kcheck --device 0
```

#### NVIDIA DGX Spark (`aarch64` / ARM64, GB10 `sm_121a` 128 GB Unified Memory, CUDA 12.9+)

```bash
# Option A: Prebuilt Blackwell sm_121a ARM64 binary
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.2.0/bxd-linux-aarch64-sm121a -o bxd
chmod +x bxd
export BXD=./bxd

# Option B: Build from source (auto-detects aarch64 -> 121a-real on CUDA 12.9+)
cmake -S . -B build-spark -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_WERROR=ON
cmake --build build-spark -j
export BXD=./build-spark/bxd

# Run any standard Dense GGUF (e.g. Llama 3.3 70B / Qwen3-32B Q4_K_M / Gemma 3 / Phi-4)
"$BXD" serve --model ./Llama-3.3-70B-Instruct-Q4_K_M.gguf --ctx 32768 --port 8080
```

#### Windows (`x64`, RTX 50xx `sm_120a`, MSVC + CUDA 12.8+, PowerShell)

```powershell
# Option A: Prebuilt Windows x64 Blackwell sm_120a binary
curl.exe -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.2.0/bxd-win64-sm120a.exe -o bxd.exe

# Option B: Build from source
cmake -S . -B build-cuda -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda --config Release -j

# Verify host tests & sm_120a kernels
.\build-cuda\Release\bxd-host-tests.exe
.\build-cuda\Release\bxd.exe kcheck --device 0
```

### 2. Get Weights (Pre-Quantized Bundle or 28-Second CPU Repack)

```bash
# 16 GB consumer GPU (RTX 5060 Ti / 5080 16GB):
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models_win16g

# 12 GB consumer GPU (RTX 5070 12GB):
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ --local-dir ./models_win12g

# 32 GB GPU (RTX 5090 — 100% bit-exact CPU repack in ~28s, zero GPU needed):
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./hf_muse_nvfp4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./hf_dflash_nvfp4

python3 tools/blackwell/convert_hf_muse_glimmer_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf --preset nvfp4
python3 tools/blackwell/convert_hf_dflash_blackwell.py \
  ./hf_dflash_nvfp4 ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf --mode NVFP4
python3 tools/blackwell/convert_hf_mmproj_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf
```

### 3. Run Inference, Prefill Benchmark & OpenAI Server

> On Windows, replace `"$BXD"` with `.\bxd.exe` (prebuilt) or `.\build-cuda\Release\bxd.exe` (source build). For `Win16G` / `Win12G` bundles, point `--model`, `--drafter`, and `--mmproj` to the `.gguf` files inside `./models_win16g/` or `./models_win12g/`.

```bash
# 1. Lossless DFlash-2 generation (T=0.0)
"$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "Implement binary search in Python."

# 2. Adaptive Relax (faster prose & free JSON)
"$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --relax 0.30 --relax-prose 0.10 \
  --prompt "Explain how a hash map resolves collisions."

# 3. Pure Prefill benchmark (BXD_W4A4_MODE=1 default Zero-KLD | MODE=2 All 1-Term)
BXD_W4A4_MODE=2 "$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none --prefill-only 4096 --prefill-only 16384 --prefill-only 65536 --reps 3

# 4. OpenAI-compatible HTTP/SSE server + built-in Web UI (Text + Vision)
"$BXD" serve \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --ctx 32768 --host 0.0.0.0 --port 8080
```

---

## Key Architecture Highlights

### 1. Pure QAT `NVFP4` & Hardware-Adaptive W4A4 Prefill
- **Bit-Exact `NVFP4` (`4.50 bpw`, `NVFP4-SP`)**: Lossless CPU repack of NVIDIA ModelOpt / Meta QAT `NVFP4` weights (`weight` + `UE4M3` scales + `scale2`) in ~28 seconds.
- **Live Per-SKU Micro-Autotuner**: Queries `(SM count, L2, max SMEM)` and runs a one-time ~3 ms autotune on Layer 0 comparing **Compact 2-CTA/SM** (`128×128` 1-Term / `64×128` 2-Term) vs **Large 1-CTA/SM 3-Stage Ring** (`128×256` 1-Term / `128×128` 2-Term, 512t).
- **Memory & Fusion Pipeline**: L1 B-Cache (`cp.async.ca`) + L1-Bypass A (`cp.async.cg`), transposed 16B-coalesced `a_scales`, 1-pass `48 KiB` SMEM `SwiGLU+Quant`, and full-rate `f16_f16` FlashPrefill.
  - **`BXD_W4A4_MODE=1` (Default Zero-KLD)**: 2-Term Residual NVFP4 Attention (`cos=0.999963`) + 1-Term NVFP4 MLP.
  - **`BXD_W4A4_MODE=2` (All 1-Term)**: Peak prefill throughput — **`16,610 tok/s`** (`2K`), **`15,843 tok/s`** (`4K`), **`10,142 tok/s`** (`64K`) on RTX 5090.

### 2. Consumer 16 GB & 12 GB Tiers (Windows WDDM Safe)
- **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)**: Pairs bit-exact `NVFP4` Attention & `lm_head` with `VTQ_T3P5` FFN (`18.93 dB` SQNR) for `0%` offload on 16 GB Windows cards.
- **`Win12G` / `Win12G-DFlash` (`3.22` / `2.94 bpw`)**: Packs Attention/FFN in `VTQ_T3`/`VTQ_T2P5` and `lm_head` in `VTQ_T3P5` (`NVFP4` `embed_tokens` in Host RAM) using native `sm_120a` Tensor Cores (`185T` MXFP8 strip prefill + FP16-accum `m16n8k16` decode) — up to **`295.3 tok/s`** lossless.

### 3. `DFlash-2` Speculative Decoding, Tool Calling & Serving
- **CUDA Graph SpecTree (`B=16`)**: Batch-invariant verification (`spec_mm=0/16`) and zero-barrier `k_flash_tree_attention_d128`.
- **Strict Lossless Default (`relax=0.0`)**: Automatic domain router (`--reasoning-effort auto`), optional adaptive relax (`--relax 0.30 --relax-prose 0.10`), and Byte-Trie JSON Schema grammar.
- **Full OpenAI / MCP Serving**: Tool calling (`tools`, `tool_choice`, `tool_calls`, `role: "tool"`, SSE streaming) for both Muse-Glimmer (`<atem:function_calls>`) and universal Dense models (Hermes/Qwen `<tool_call>`), `0%`-leak multi-segment & `<think>...</think>` reasoning separation, and full samplers (`top_p`, `top_k`, `min_p`, penalties).

### 4. Universal Dense GGUF & DGX Spark (`sm_121a`) Support (`v0.2.0`)
- **All 28 Standard GGML Quant Formats**: Direct Blackwell GPU execution (`k_ggml_gemv_sm120` decode + cuBLAS FP16-strip Tensor Core prefill) and CPU reference support for `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, and `TQ2_0` — including heterogeneous mixed-quant GGUFs (`Q4_K_M`, `Q5_K_M`, `Q3_K_M`, dynamic mixes) with zero overhead on specialized `NVFP4`/`VTQ`/`MXFP` fast paths.
- **Universal Dense Transformer Architectures**: Native GGUF loading for `Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`, `Phi-3/4` (fused `attn_qkv` & fused `ffn_up`), `DeepSeek-R1-Distill`, and `EXAONE`, supporting `Linear` / `Llama-3` / `YaRN` RoPE scaling (`rope_freqs.weight` & metadata) and arbitrary `head_dim <= 512`. *(Dense-only: MoE, recurrent/SSM, and parallel-attention architectures without `ffn_norm` such as Cohere/Command-R are intentionally out of scope.)*
- **NVIDIA DGX Spark (`GB10`, `sm_121a` ARM64)**: Native Linux `aarch64` build & release binary (`bxd-linux-aarch64-sm121a`), unified-memory planner (`dgx-spark-128g` with reclaimable page-cache sizing and 2 GiB OS headroom), and 256-elem K/I-quant alignment.

---

## VRAM Ledger & Max INT8 KV Capacity (`0%` Offload)

`bxd` keeps `embed_tokens` (`0.70 GiB`) in Host RAM (`0.00 GiB` VRAM, `O(1)` lookup) and quantizes target KV (`39` SWA `win=2048` + `13` Global layers) to symmetric **`INT8`**:

- **Target 30B INT8 KV**: `50.8 MiB` fixed SWA + **`6.70 MiB / 1K tokens`** (`4K=78 MiB`, `32K=266 MiB`, `64K=480 MiB`, `128K=0.89 GiB`, `256K=1.75 GiB`).
- **`DFlash-2` Drafter (Fixed KV — `0.00 MiB / 1K` growth)**: All 5 layers are SWA (`50.8 MiB` fixed FP16 KV even at `256K`). Total fixed footprint: **`1.42 GiB`** (`VTQ_T3`) or **`1.83 GiB`** (`NVFP4`).

| GPU / OS Preset | Quantization | Base VRAM (`ctx=4K`) | Max Context (`+ DFlash-2`) | Max Context (`Pure AR`) |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** | Pure `NVFP4` (`4.50 bpw`) | **`16.05 GiB`** *(+DF2)* / `14.23` *(AR)* | **`256K`** *(+ 50L Vision `1.61 GiB` co-resident!)* | **`256K`** (`15.88 / 30.41G`) |
| **16 GB (Win WDDM)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`100K`** *(DF2 `T3`)* · **`40K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.22G`) |
| **16 GB (Linux)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`208K`** *(DF2 `T3`)* · **`148K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.98G`) |
| **16 GB (Linux)** | Pure `NVFP4` (`4.50 bpw`) | `14.23 GiB` *(AR)* | *(Use `Win16G` for Full-VRAM DF2)* | **`116K`** (`14.96 / 14.98G`) |
| **12 GB (Win / Linux)** | `Win12G` High-Q (`3.22 bpw`) | **`10.06 GiB`** *(AR)* | *(Use `Win12G-DFlash` for DF2)* | **`64K`** Win / **`128K`** Linux |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.94 bpw`) | `9.15` *(AR)* / **`10.57 GiB`** *(+DF2 `T3`)* | **`64K`** Linux *(Win: ~2–4% PCIe stream)* | **`192K`** Win / **`256K`** Linux |

> *Budgets verified via `bxd plan` (`rtx5090-32g`: `30.41 GiB`; `16g` Win/Linux: `14.22 / 14.98 GiB`; `12g` Win/Linux: `10.46 / 11.08 GiB`). For `256K–512K` or co-residency, cap activation workspace with `BXD_MAX_BATCH=1024` (or `512`).*

---

## RTX 5090 32GB Benchmarks (Pure `NVFP4`)

Measured on **`1× NVIDIA GeForce RTX 5090 32GB`** (`170 SMs`, `600 W`, `1,534 GB/s` GDDR7, `T=0.0`, Best-of-3 excl. warmup, `sparkDash` EN + `sparkDash-KO`).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5090_en.png" alt="BlackwellXceed-Dense v0.1.0 RTX 5090 32GB Benchmark" width="760" />
</p>

### 1. Pure Prefill (`2K – 64K`, Hardware-Adaptive Auto W4A4)

| Context Length | `bxd` `MODE=1` *(Default Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term)* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`15,044.8 tok/s`** | **`16,610.2 tok/s`** |
| **`4K`** (`4,096`) | **`14,310.3 tok/s`** | **`15,842.6 tok/s`** |
| **`8K`** (`8,192`) | **`13,715.6 tok/s`** | **`15,122.5 tok/s`** |
| **`16K`** (`16,384`) | **`12,867.4 tok/s`** | **`14,059.4 tok/s`** |
| **`32K`** (`32,768`) | **`11,491.7 tok/s`** | **`12,422.7 tok/s`** |
| **`64K`** (`65,536`) | **`9,501.5 tok/s`** | **`10,141.5 tok/s`** |

### 2. Pure AR & `DFlash-2` Speculative Decode (Pure `NVFP4`, `16.05 GiB` Full-VRAM)

- **Pure AR (`M=1`, `--drafter none`)**: Structured **`93.00`** · Code **`94.36`** · Prose **`92.92 tok/s`**.
- **50L Vision Encoder (`512×512`, Warm `--reps 3`)**: **`28.34 ms`** (`35.3 img/s`, `rms=0.999831`).

| Domain (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `256 tok`) | Auto Route | **Lossless `T=0.0`** (`E[τ]`) | **Adaptive Relax** (`E[τ]`, `rel`) | Speedup vs AR |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`1,034.53 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`960.15 tok/s`** (`14.50`) | **`960.78 tok/s`** (`14.33`, `rel=1`) | **10.2×** |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`486.89 tok/s`** (`7.29`) | **`558.78 tok/s`** (`8.50`, `rel=5`) | **5.2× / 6.0×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema)* | `to=user` | **`441.19 tok/s`** (`7.73`) | *(100% lossless grammar)* | **4.7×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`301.56 tok/s`** (`4.55`) | **`312.60 tok/s`** (`4.81`, `rel=6`) | **3.2× / 3.4×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`1,031.75 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`744.27 tok/s`** (`11.09`) | **`778.21 tok/s`** (`11.59`, `rel=1`) | **7.9× / 8.2×** |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`527.64 tok/s`** (`7.97`) | **`553.18 tok/s`** (`8.50`, `rel=1`) | **5.7× / 5.9×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema)* | `to=user` | **`474.61 tok/s`** (`8.50`) | *(100% lossless grammar)* | **5.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`179.35 tok/s`** (`2.68`) | **`184.16 tok/s`** (`2.83`, `rel=16`) | **1.9× / 2.0×** |

---

## RTX 5060 Ti 16GB Benchmarks (16 GB & 12 GB Tiers)

Measured on **`1× NVIDIA GeForce RTX 5060 Ti 16GB`** (`36 SMs`, `180 W`, `448 GB/s` GDDR7, `T=0.0`, Best-of-3).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5060ti_en.png" alt="BlackwellXceed-Dense v0.1.0 RTX 5060 Ti 16GB Benchmark" width="760" />
</p>

### 1. Pure Prefill (`4K / 16K / 32K`) & Pure AR (`M=1`)

| Preset / Quantization | `4K` Prefill | `16K` Prefill | `32K` Prefill | Pure AR (`M=1`) | 50L Vision (`512×512`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Pure `NVFP4` (`MODE=2` All 1-Term)** | **`3,689.2 tok/s`** | **`3,263.5 tok/s`** | **`2,913.7 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **Pure `NVFP4` (`MODE=1` Zero-KLD)** | **`3,285.3 tok/s`** | **`2,935.4 tok/s`** | **`2,642.1 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)** | **`1,699.0 tok/s`** | **`1,612.3 tok/s`** | **`1,529.6 tok/s`** | **`27.16 tok/s`** | **`203.36 ms`** |
| **`Win12G` High-Q (`3.22 bpw`, `10.43 GiB`)** | **`1,634.6 tok/s`** | **`1,549.6 tok/s`** | **`1,473.7 tok/s`** | **`33.80 tok/s`** | **`203.36 ms`** |

### 2. `DFlash-2` Speculative Decode — `Win16G` (`13.94 GiB`) & `Win12G-DFlash` (`10.57 GiB`)

| Domain (`T=0.0`, `256 tok`) | `Win16G` Lossless (`E[τ]`) | `Win16G` Relax (`E[τ]`) | `Win12G-DFlash` Lossless (`E[τ]`) | `Win12G-DFlash` Relax (`E[τ]`) |
| :--- | ---: | ---: | ---: | ---: |
| **EN `structured_c1`** | **`273.97 tok/s`** (`15.94`) | — | **`295.26 tok/s`** (`15.94`) | — |
| **EN `code_c1`** | **`253.31 tok/s`** (`14.50`) | **`253.90 tok/s`** (`14.33`) | **`159.55 tok/s`** (`8.50`) | **`201.18 tok/s`** (`10.62`) |
| **EN `json_c1` (Free)** | **`130.44 tok/s`** (`7.29`) | **`148.67 tok/s`** (`8.50`) | **`126.41 tok/s`** (`6.54`) | **`143.39 tok/s`** (`7.50`) |
| **EN `json_guided_c1`** *(Schema)* | **`133.53 tok/s`** (`7.73`) | *(lossless)* | **`127.96 tok/s`** (`6.89`) | *(lossless)* |
| **EN `prose_c1`** | **`70.91 tok/s`** (`3.81`) | **`89.04 tok/s`** (`5.10`) | **`72.59 tok/s`** (`3.49`) | **`101.05 tok/s`** (`5.20`) |
| **KO `structured_c1`** | **`271.24 tok/s`** (`15.94`) | — | **`293.08 tok/s`** (`15.94`) | — |
| **KO `code_c1`** | **`193.87 tok/s`** (`10.88`) | **`249.46 tok/s`** (`14.50`) | **`269.53 tok/s`** (`14.33`) | **`269.43 tok/s`** (`14.33`) |
| **KO `json_c1` (Free)** | **`157.04 tok/s`** (`9.11`) | **`150.44 tok/s`** (`8.79`) | **`153.63 tok/s`** (`7.97`) | **`154.79 tok/s`** (`8.23`) |
| **KO `json_guided_c1`** *(Schema)* | **`186.57 tok/s`** (`11.09`) | *(lossless)* | **`146.80 tok/s`** (`7.97`) | *(lossless)* |
| **KO `prose_c1`** | **`53.17 tok/s`** (`2.83`) | **`57.05 tok/s`** (`3.23`) | **`53.87 tok/s`** (`2.60`) | **`80.38 tok/s`** (`4.11`) |

---

## Multimodal Vision (50L QAT `MXFP8` + `NVFP4`)

`bxd` bundles a zero-dependency C++/CUDA 50-layer Vision Tower (`1.61 GiB`) repacked bit-exact from Meta's QAT `MXFP8` + `NVFP4` checkpoint.
It uses overflow-proof FP32-accum `d=96` Bidirectional FlashAttention (**`28.34 ms`** on RTX 5090, **`203.36 ms`** on RTX 5060 Ti at `512×512`) and supports `--image` in CLI and OpenAI `image_url` (`data:image/...;base64,...`) with automatic tiering (`--vision-mode auto|vram|hybrid|stream`).

```bash
# Benchmark 50-layer Vision encoder (Warm Best-of-3)
"$BXD" vision-check \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --image sample.png --reps 3

# Run Vision + Text with DFlash-2
"$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --image sample.png --prompt "Describe this image in detail."
```

---

## Environment Variables (Advanced Tuning)

| Variable | Values | Description |
| :--- | :--- | :--- |
| `BXD_W4A4_MODE` | `1` *(default)* / `2` | `1`: Zero-KLD 2-Term Attn + 1-Term MLP; `2`: All 1-Term peak prefill |
| `BXD_W4A4_TILE` | `auto` *(default)* / `compact` / `large` | Overrides live per-SKU W4A4 tile autotuner (`compact` 2-CTA vs `large` 3-stage ring) |
| `BXD_W4A4_GM` | positive int *(default: auto)* | Overrides L2-adaptive 2D CTA swizzle group size (`group_m`) |
| `BXD_W4A4_VERBOSE` | `1` | Prints live per-SKU W4A4 autotuner timings on first prefill |
| `BXD_MAX_BATCH` | `256`–`4096` *(default: auto)* | Caps prefill activation batch (multiple of 64) to save VRAM on `256K–512K` or co-residency |

---

## License

Apache License 2.0.
