# BlackwellXceed-Dense (`bxd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

[![Release](https://img.shields.io/badge/release-v0.1.1-2563EB.svg)](https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/tag/v0.1.1)
[![Arch](https://img.shields.io/badge/CUDA-Blackwell%20sm__120a-0D9488.svg)](#quick-start)
[![HF Models](https://img.shields.io/badge/HuggingFace-Win16G%20%7C%20Win12G%20NVFP4%2BVTQ-F59E0B.svg)](#pre-quantized-models-on-huggingface)
[![Vision](https://img.shields.io/badge/Vision-50L%20QAT%20MXFP8%20VLM-7C3AED.svg)](#multimodal-vision-50l-qat-mxfp8--nvfp4)
[![SpecDecode](https://img.shields.io/badge/DFlash--2-1,034.5%20tok%2Fs%20Lossless-059669.svg)](#rtx-5090-32gb-benchmarks-pure-nvfp4)

**BlackwellXceed-Dense (`bxd`)** is a native C++20 / CUDA inference engine engineered for **NVIDIA Blackwell (`sm_120a`)** GPUs — spanning consumer **12 GB / 16 GB Windows WDDM** cards (`RTX 5070 12GB`, `RTX 5060 Ti 16GB`, `RTX 5080 16GB`) up to flagship **32 GB+** cards (`RTX 5090 32GB`, `RTX PRO 6000`). It runs **30B-class Dense VLMs (`Muse-Glimmer-1.5-30B`) + 5-layer `DFlash-2` Speculative Decoding + 50-layer Vision** with zero external driver-API / TMA dependencies (full Windows MSVC & Linux support).

---

## Key Architecture Highlights

- **Pure QAT `NVFP4` (`4.50 bpw`, `NVFP4-SP`)**: 100% bit-exact lossless repack of NVIDIA ModelOpt / Meta QAT `NVFP4` weights (`weight` + `UE4M3` block scales + `scale2`, converted on CPU in ~28 seconds).
- **Hardware-Adaptive Blackwell W4A4 Prefill**: Queries runtime `(SM count, L2 cache size, max SMEM)` and runs a one-time ~3 ms live per-SKU micro-autotuner on Layer 0 comparing **Compact 2-CTA/SM (`128×128` 1-Term / `64×128` 2-Term)** vs **Large 1-CTA/SM 3-Stage 1-Barrier Ring (`128×256` 1-Term / `128×128` 2-Term, 512t)** with **L1 B-Cache (`cp.async.ca`) + L1-Bypass A (`cp.async.cg`)**, transposed 16B-coalesced `a_scales`, FP16 `GateUp` output + 1-pass `48 KiB` SMEM `SwiGLU+Quant`, and full-rate `f16_f16` FlashPrefill.
  - **`BXD_W4A4_MODE=1` (Default Zero-KLD)**: 2-Term Residual NVFP4 for Attention (`cos=0.999963`) + 1-Term NVFP4 for MLP.
  - **`BXD_W4A4_MODE=2` (All 1-Term)**: Maximum prefill throughput (**`16,610 tok/s`** at 2K, **`15,843 tok/s`** at 4K, **`10,142 tok/s`** at 64K on RTX 5090).
- **Consumer 16 GB & 12 GB Tiers (`Win16G` `NVFP4+VTQ` / `Win12G` `VTQ`, Windows WDDM Safe)**: Where pure `4.50 bpw` NVFP4 (`14.6 GiB` + `1.87 GiB` DFlash-2) exceeds 16 GB / 12 GB desktop VRAM, **`Win16G`** pairs bit-exact `NVFP4` Attention & `lm_head` with `VTQ_T3P5` FFN (`3.85 bpw`, `12.48 GiB`), while **`Win12G` / `Win12G-DFlash`** pack Attention/FFN in `VTQ_T3`/`VTQ_T2P5` and `lm_head` in `VTQ_T3P5` (keeping `NVFP4` `embed_tokens` in Host RAM) on native `sm_120a` Tensor Cores (`185T` MXFP8 strip prefill + zero-loss FP16-accum `m16n8k16` decode) — up to **`295.3 tok/s`** lossless.
- **`DFlash-2` Lossless Speculative Decoding, OpenAI Tool Calling & Byte-Trie JSON Grammar**: Full CUDA Graph capture, `B=16` batch-invariant SpecTree verification (`spec_mm=0/16`), zero-barrier pipelined `k_flash_tree_attention_d128`, automatic domain router (`--reasoning-effort auto`), strict lossless default (`relax=0.0`, optional `--relax 0.30 --relax-prose 0.10`), full OpenAI/MCP tool calling (`tools`, `tool_choice`, `tool_calls`, `role: "tool"`, SSE streaming), `0%`-leak multi-segment reasoning separation, and full sampling filters (`top_p`, `top_k`, `min_p`, penalties).
- **50-Layer QAT `MXFP8` + `NVFP4` Vision Tower (`1.61 GiB`)**: Native C++/CUDA encoder with overflow-proof FP32-accum `d=96` Bidirectional FlashAttention (**`28.34 ms`** on RTX 5090, **`203.36 ms`** on RTX 5060 Ti at `512×512`) and automatic `FULL-VRAM` / `HYBRID` / `RAM-STREAM` placement.

---

## Pre-Quantized Models on HuggingFace & Pure `NVFP4` Repack

Consumer 12 GB / 16 GB **`NVFP4+VTQ`** bundles are pre-converted on HuggingFace (each includes the main GGUF, `DFlash-2` drafter, and 50L `MXFP8+NVFP4` Vision `mmproj`). For **24 GB / 32 GB+ GPUs (RTX 5090)**, repack Meta's official `NVFP4` weights directly on CPU in **~28 seconds** (zero GPU required):

| Target GPU Tier | Weight Recipe | Source / HuggingFace Repository | Main GGUF Size | Notes |
|---|---|---|---:|---|
| **RTX 5090 32GB** *(24GB+ / Linux 16GB AR)* | **Pure `NVFP4`** (`4.50 bpw`) | CPU repack from [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (~28s) | **`14.61 GiB`** | 100% bit-exact Meta QAT NVFP4; **`1,034.5 tok/s`** lossless |
| **RTX 5060 Ti / 5080 16GB** *(Win WDDM)* ⭐ | **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`)** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | QAT NVFP4 Attn/Head + `VTQ_T3P5` FFN (`18.93 dB`); **`13.94 GiB`** Full-VRAM w/ DFlash-2 |
| **RTX 5070 12GB** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash`** (`VTQ_T3`/`T2P5` + `VTQ_T3P5` Head) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | `Win12G` (`3.22 bpw` AR `33.8 tok/s`) & `Win12G-DFlash` (`2.94 bpw`, `9.15 GiB` AR / `10.57 GiB` +DF2 `VTQ_T3`) |
| **16 GB Uncensored** *(Win WDDM)* | **`Win16G` Uncensored (`NVFP4+VTQ`)** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.50 GiB`** | [`OpenUncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) via [`melkorvp` QAT NVFP4](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4); `o_proj` `1.00%` residual, includes `DFlash-2` + `50L Vision` |
| **12 GB Uncensored** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash` Uncensored** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.44` / `9.54 GiB`** | Same uncensored base (`KL=0.017`, MMLU `87.7%`); includes `DFlash-2 VTQ_T3` *(RTX 5090 pure `NVFP4`: CPU repack `melkorvp` with `--preset nvfp4` in ~28s)* |

---

## VRAM Ledger & Maximum INT8 KV Cache Capacity (`0%` Offload)

`bxd` keeps `embed_tokens` (`0.70 GiB`) in Host RAM (`O(1)` lookup, `0.00 GiB` VRAM) and quantizes the target 30B KV cache (`39` SWA `win=2048` + `13` Global layers) to symmetric **`INT8`**:
- **Target 30B INT8 KV Cache**: `50.8 MiB` fixed SWA (`2048` + prefill/spec ring) + **`6.70 MiB / 1K tokens`** (`4K = 78 MiB`, `32K = 266 MiB`, `64K = 480 MiB`, `128K = 0.89 GiB`, `256K = 1.75 GiB`).
- **`DFlash-2` 5-Layer Drafter (100% SWA, FIXED KV — `0.00 MiB / 1K` growth)**: All 5 drafter layers use Sliding-Window Attention (`sliding_window = 2048`, ring `cap = 2600` = **`50.8 MiB` fixed FP16 KV** even at `256K`). Total fixed drafter footprint (weights + SWA KV + tap + scratch): **`1.42 GiB`** (`DFlash-2 VTQ_T3`) or **`1.83 GiB`** (`DFlash-2 NVFP4`). Combined KV growth remains **`6.70 MiB / 1K tokens`**.

*All Full-VRAM (`0%` offload) context limits below are verified against `bxd plan` preset budgets (`rtx5090-32g`: `30.41 GiB`; `rtx5060ti-16g-win` / `rtx5080-16g-win`: `14.22 GiB` WDDM / `rtx5060ti-16g` / `rtx5080-16g` Linux `14.98 GiB`; `rtx5070-12g-win`: `10.46 GiB` WDDM / `rtx5070-12g` Linux `11.08 GiB`). For extreme `256K–512K` contexts or multi-engine co-residency, set `BXD_MAX_BATCH=1024` (or `512`) to cap prefill activation workspace.*

| GPU / Preset | Base VRAM (`ctx=4K`) | Max Full-VRAM Context (`+ DFlash-2`) | Max Full-VRAM Context (`Pure AR`, no DFlash-2) |
|---|---:|---:|---:|
| **RTX 5090 32GB** — Pure `NVFP4` (`4.50 bpw`) | **`16.05 GiB`** *(+DF2)* / `14.23 GiB` *(AR)* | **`256K`** *(Full Native + 50L Vision `1.61 GiB` co-resident!)* | **`256K`** *(15.88 / 30.41 GiB)* |
| **16 GB GPU** — `Win16G` (`NVFP4+VTQ`, `3.85 bpw`) | **`13.53 GiB`** *(+DF2 `VTQ_T3`)* · **`13.94 GiB`** *(+DF2 `NVFP4`)* · `12.11 GiB` *(AR)* | **`100K`** Win (`14.17 / 14.22G` w/ DF2 `VTQ_T3`) · **`40K`** Win (`14.18 / 14.22G` w/ DF2 `NVFP4`) · **`208K`** Linux (`14.87 / 14.98G` w/ DF2 `VTQ_T3`) · **`148K`** Linux (`14.89 / 14.98G` w/ DF2 `NVFP4`) | **`256K`** *(13.76 / 14.22 GiB — fits Win 16GB WDDM!)* |
| **16 GB GPU (Linux)** — Pure `NVFP4` (`4.50 bpw`) | `14.23 GiB` *(AR)* | *(Use `Win16G` for Full-VRAM DFlash-2)* | **`116K`** *(14.96 / 14.98 GiB)* |
| **12 GB GPU** — `Win12G` High-Q (`3.22 bpw`, `VTQ_T3`+`T3P5`) | **`10.06 GiB`** *(AR)* | *(Use `Win12G-DFlash` for DFlash-2)* | **`64K`** *(Win WDDM `10.45 / 10.46G`)* / **`128K`** *(Linux `10.87 / 11.08G`)* |
| **12 GB GPU** — `Win12G-DFlash` (`2.94 bpw`, `VTQ_T3`/`T2P5`+`T3P5`) | `9.15 GiB` *(AR)* / **`10.57 GiB`** *(+DF2 `VTQ_T3`)* | **`64K`** *(Linux `10.97 / 11.08G` Full-VRAM w/ DF2 `VTQ_T3`)* · *(Win 12GB WDDM: auto PCIe DMA stream ~2–4%)* | **`192K`** *(Win WDDM `10.39 / 10.46G`)* / **`256K`** *(Linux `10.80 / 11.08G`)* |

---

## RTX 5090 32GB Benchmarks (Pure `NVFP4`)

Measured on **`1× NVIDIA GeForce RTX 5090 32GB`** (`170 SMs`, `600 W`, measured `1,534 GB/s` GDDR7, `T=0.0`, Best-of-3 excluding warmup, standard `sparkDash` EN + `sparkDash-KO` suites).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5090_en.png" alt="BlackwellXceed-Dense v0.1.0 RTX 5090 32GB Benchmark" width="760">
</p>

### 1. Pure Prefill (`2K – 64K`, Hardware-Adaptive Auto W4A4)

| Context Length | `bxd` `MODE=1` *(Default Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term)* |
|---:|---:|---:|
| **`2K`** (`2,048`) | **`15,044.8 tok/s`** | **`16,610.2 tok/s`** |
| **`4K`** (`4,096`) | **`14,310.3 tok/s`** | **`15,842.6 tok/s`** |
| **`8K`** (`8,192`) | **`13,715.6 tok/s`** | **`15,122.5 tok/s`** |
| **`16K`** (`16,384`) | **`12,867.4 tok/s`** | **`14,059.4 tok/s`** |
| **`32K`** (`32,768`) | **`11,491.7 tok/s`** | **`12,422.7 tok/s`** |
| **`64K`** (`65,536`) | **`9,501.5 tok/s`** | **`10,141.5 tok/s`** |

### 2. Pure AR & `DFlash-2` Speculative Decode (Pure `NVFP4`, `16.05 GiB` Full-VRAM, `T=0.0`)

- **Pure AR (`M=1`, `--drafter none`)**: Structured **`93.00`** · Code **`94.36`** · Prose **`92.92 tok/s`**.
- **50L Vision Encoder (`512×512`, Warm `--reps 3`)**: **`28.34 ms`** (`35.3 img/s`, `rms=0.999831`).

| Domain (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `256 tok`) | Auto Route | **Lossless `T=0.0`** (`E[τ]`) | **Adaptive Relax** (`E[τ]`, `rel`) | Speedup vs Pure AR |
|---|---|---:|---:|---:|
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`1,034.53 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`960.15 tok/s`** (`14.50`) | **`960.78 tok/s`** (`14.33`, `rel=1`) | **10.2×** |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`486.89 tok/s`** (`7.29`) | **`558.78 tok/s`** (`8.50`, `rel=5`) | **5.2× / 6.0×** |
| **`sparkDash` EN — `json_guided_c1`** *(Byte-Trie Schema)* | `to=user` | **`441.19 tok/s`** (`7.73`) | _(100% lossless grammar)_ | **4.7×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`301.56 tok/s`** (`4.55`) | **`312.60 tok/s`** (`4.81`, `rel=6`) | **3.2× / 3.4×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`1,031.75 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`744.27 tok/s`** (`11.09`) | **`778.21 tok/s`** (`11.59`, `rel=1`) | **7.9× / 8.2×** |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`527.64 tok/s`** (`7.97`) | **`553.18 tok/s`** (`8.50`, `rel=1`) | **5.7× / 5.9×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Byte-Trie Schema)* | `to=user` | **`474.61 tok/s`** (`8.50`) | _(100% lossless grammar)_ | **5.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`179.35 tok/s`** (`2.68`) | **`184.16 tok/s`** (`2.83`, `rel=16`) | **1.9× / 2.0×** |

---

## RTX 5060 Ti 16GB Benchmarks (Consumer 16 GB & 12 GB WDDM Tiers)

Measured on **`1× NVIDIA GeForce RTX 5060 Ti 16GB`** (`36 SMs`, `180 W`, `448 GB/s` GDDR7, `T=0.0`, Best-of-3).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5060ti_en.png" alt="BlackwellXceed-Dense v0.1.0 RTX 5060 Ti 16GB Benchmark" width="760">
</p>

### 1. Pure Prefill (`4K / 16K / 32K`) & Pure AR (`M=1`)

| Preset / Quantization | `4K` Prefill | `16K` Prefill | `32K` Prefill | Pure AR (`M=1`) | 50L Vision (`512×512`) |
|---|---:|---:|---:|---:|---:|
| **Pure `NVFP4` (`MODE=2` All 1-Term)** | **`3,689.2 tok/s`** | **`3,263.5 tok/s`** | **`2,913.7 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **Pure `NVFP4` (`MODE=1` Zero-KLD)** | **`3,285.3 tok/s`** | **`2,935.4 tok/s`** | **`2,642.1 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)** | **`1,699.0 tok/s`** | **`1,612.3 tok/s`** | **`1,529.6 tok/s`** | **`27.16 tok/s`** | **`203.36 ms`** |
| **`Win12G` High-Q (`3.22 bpw`, `10.43 GiB`)** | **`1,634.6 tok/s`** | **`1,549.6 tok/s`** | **`1,473.7 tok/s`** | **`33.80 tok/s`** | **`203.36 ms`** |

### 2. `DFlash-2` Speculative Decode — `Win16G` (`13.94 GiB`) & `Win12G-DFlash` (`10.57 GiB`)

| Domain (`T=0.0`, `256 tok`) | `Win16G` Lossless (`E[τ]`) | `Win16G` Relax (`E[τ]`) | `Win12G-DFlash` Lossless (`E[τ]`) | `Win12G-DFlash` Relax (`E[τ]`) |
|---|---:|---:|---:|---:|
| **EN `structured_c1`** | **`273.97 tok/s`** (`15.94`) | — | **`295.26 tok/s`** (`15.94`) | — |
| **EN `code_c1`** | **`253.31 tok/s`** (`14.50`) | **`253.90 tok/s`** (`14.33`) | **`159.55 tok/s`** (`8.50`) | **`201.18 tok/s`** (`10.62`) |
| **EN `json_c1` (Free)** | **`130.44 tok/s`** (`7.29`) | **`148.67 tok/s`** (`8.50`) | **`126.41 tok/s`** (`6.54`) | **`143.39 tok/s`** (`7.50`) |
| **EN `json_guided_c1`** *(Schema)* | **`133.53 tok/s`** (`7.73`) | _(lossless)_ | **`127.96 tok/s`** (`6.89`) | _(lossless)_ |
| **EN `prose_c1`** | **`70.91 tok/s`** (`3.81`) | **`89.04 tok/s`** (`5.10`) | **`72.59 tok/s`** (`3.49`) | **`101.05 tok/s`** (`5.20`) |
| **KO `structured_c1`** | **`271.24 tok/s`** (`15.94`) | — | **`293.08 tok/s`** (`15.94`) | — |
| **KO `code_c1`** | **`193.87 tok/s`** (`10.88`) | **`249.46 tok/s`** (`14.50`) | **`269.53 tok/s`** (`14.33`) | **`269.43 tok/s`** (`14.33`) |
| **KO `json_c1` (Free)** | **`157.04 tok/s`** (`9.11`) | **`150.44 tok/s`** (`8.79`) | **`153.63 tok/s`** (`7.97`) | **`154.79 tok/s`** (`8.23`) |
| **KO `json_guided_c1`** *(Schema)* | **`186.57 tok/s`** (`11.09`) | _(lossless)_ | **`146.80 tok/s`** (`7.97`) | _(lossless)_ |
| **KO `prose_c1`** | **`53.17 tok/s`** (`2.83`) | **`57.05 tok/s`** (`3.23`) | **`53.87 tok/s`** (`2.60`) | **`80.38 tok/s`** (`4.11`) |

---

## Multimodal Vision (50L QAT `MXFP8` + `NVFP4`)

`bxd` bundles a zero-dependency C++/CUDA 50-layer Vision Tower (`1.61 GiB`) repacked bit-exact from Meta's QAT `MXFP8` + `NVFP4` checkpoint, supporting `--image` in CLI and OpenAI `/v1/chat/completions` `image_url` (`data:image/...;base64,...`) with automatic `FULL-VRAM` / `HYBRID` / `RAM-STREAM` tiering (`--vision-mode auto|vram|hybrid|stream`).

```bash
# Set BXD=./bxd (Option A prebuilt) or BXD=./build-cuda/bxd (Option B Linux build)
# Benchmark 50-layer Vision encoder (Warm Best-of-3)
"$BXD" vision-check --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf --image sample.png --reps 3

# Run Vision + Text with DFlash-2
"$BXD" run --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --image sample.png --prompt "Describe this image in detail."
```

---

## Quick Start

### 1. Download Prebuilt Binary (`v0.1.1` Linux & Windows `sm_120a`) or Build from Source

```bash
# Option A (Linux): Prebuilt Linux x86_64 Blackwell sm_120a binary (CUDA 12.8+)
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.1.1/bxd-linux-x86_64-sm120a -o bxd
chmod +x bxd
export BXD=./bxd

# Option B (Linux): Build from source (CUDA 12.8+, GCC 13)
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda -j
export BXD=./build-cuda/bxd

# Verify host tests & Blackwell sm_120a kernel checks
./build-cuda/bxd-host-tests
"$BXD" kcheck --device 0
```

```powershell
# Option A (Windows): Prebuilt Windows x64 Blackwell sm_120a binary (CUDA 12.8+ runtime / driver)
curl.exe -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.1.1/bxd-win64-sm120a.exe -o bxd.exe

# Option B (Windows MSVC + CUDA 12.8+, PowerShell):
cmake -S . -B build-cuda -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda --config Release -j
.\build-cuda\Release\bxd-host-tests.exe
.\build-cuda\Release\bxd.exe kcheck --device 0
```

### 2. Get Weights (Pre-Quantized HF Bundles or 28-Second Pure `NVFP4` CPU Repack)

```bash
# Consumer 16GB Windows WDDM (RTX 5060 Ti / 5080 16GB):
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models_win16g

# Consumer 12GB Windows WDDM (RTX 5070 12GB):
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ --local-dir ./models_win12g

# RTX 5090 32GB (Pure Meta QAT NVFP4 — 100% bit-exact CPU repack in ~28s, zero GPU needed!):
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./hf_muse_nvfp4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./hf_dflash_nvfp4

python3 tools/blackwell/convert_hf_muse_glimmer_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf --preset nvfp4

python3 tools/blackwell/convert_hf_dflash_blackwell.py \
  ./hf_dflash_nvfp4 ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf --mode NVFP4

python3 tools/blackwell/convert_hf_mmproj_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf
```

### 3. Run Inference, Benchmarks & OpenAI Server

```bash
# Uses BXD=./bxd (Option A) or BXD=./build-cuda/bxd (Option B); on Windows use .\build-cuda\Release\bxd.exe
# Lossless DFlash-2 generation (T=0.0)
"$BXD" run --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "Implement binary search in Python."

# Adaptive Relax (faster prose & JSON)
"$BXD" run --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --relax 0.30 --relax-prose 0.10 \
  --prompt "Explain how a hash map resolves collisions."

# Pure Prefill benchmark (BXD_W4A4_MODE=1 default Zero-KLD | MODE=2 All 1-Term)
BXD_W4A4_MODE=2 "$BXD" run --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none --prefill-only 4096 --prefill-only 16384 --prefill-only 65536 --reps 3

# OpenAI-compatible HTTP/SSE server + built-in Web UI (Text + Vision)
"$BXD" serve --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --ctx 32768 --host 0.0.0.0 --port 8080
```

### Environment Variables (Advanced Tuning)

| Variable | Values | Description |
|---|---|---|
| `BXD_W4A4_MODE` | `1` *(default)* / `2` | `1`: Zero-KLD 2-Term Attention + 1-Term MLP; `2`: All 1-Term peak prefill throughput |
| `BXD_W4A4_TILE` | `auto` *(default)* / `compact` / `large` | Overrides live per-SKU W4A4 tile autotuner (`compact` 2-CTA/SM vs `large` 3-stage ring) |
| `BXD_W4A4_GM` | positive int *(default: auto)* | Overrides L2-adaptive 2D CTA swizzle group size (`group_m`) |
| `BXD_W4A4_VERBOSE` | `1` | Prints live per-SKU W4A4 autotuner timing measurements on first prefill |
| `BXD_MAX_BATCH` | `256`–`4096` *(default: auto)* | Caps prefill activation batch size (rounded to multiple of 64) to save VRAM on `256K–512K` contexts or multi-engine GPU co-residency |

---

## License

Apache License 2.0.
