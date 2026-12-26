# BlackwellXceed-Dense (`bxd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/tag/v0.4.0"><img src="https://img.shields.io/badge/release-v0.4.0-2563EB.svg" alt="Release v0.4.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Blackwell%20sm__120a%20%7C%20sm__121a-0D9488.svg" alt="CUDA Blackwell sm_120a / sm_121a" /></a>
  <a href="#multi-protocol-serving-claude-code--codex-cli--ollama--router-mode"><img src="https://img.shields.io/badge/APIs-OpenAI%20%7C%20Anthropic%20%7C%20Ollama-7C3AED.svg" alt="OpenAI Anthropic Ollama APIs" /></a>
  <a href="#pre-quantized-models-on-huggingface"><img src="https://img.shields.io/badge/Formats-NVFP4%20%7C%20VTQ%20%7C%2028%20GGUF-F59E0B.svg" alt="Quant Formats" /></a>
  <a href="#multi-request-continuous-batching-benchmarks-v031--muse-glimmer-15-30b"><img src="https://img.shields.io/badge/Multi--Req%20DFlash--2-10,104.4%20tok%2Fs%20Lossless-059669.svg" alt="Multi-Req DFlash-2 Lossless" /></a>
</p>

**BlackwellXceed-Dense (`bxd`)** is a native C++20/CUDA inference engine engineered exclusively for **NVIDIA Blackwell** (`sm_120a` & `sm_121a`) GPUs.

- **Target Hardware & Heterogeneous Multi-GPU (`v0.4.0`)**:
  - Consumer **12 GB / 16 GB Windows WDDM** (`RTX 5070`, `RTX 5060 Ti`, `RTX 5080`), **32 GB+** flagships (`RTX 5090`, `RTX PRO 6000`), and **NVIDIA DGX Spark** (`GB10`, `sm_121a` ARM64 `128 GB` Unified Memory).
  - **Heterogeneous Multi-GPU Asymmetric Split (`--devices 0,1 --tensor-split auto|75,25`)**: Pair mismatched GPUs (e.g., `RTX 5090 32GB + RTX 5060 Ti 16GB`) using bandwidth/VRAM-weighted **Asymmetric TP=2** or **VRAM-Proportional Pipeline Parallel (`--pp`)**.
- **Zero-Friction Daily Usability & Multi-Protocol Serving (`v0.4.0`)**:
  - One-line SHA-256-verified installers, built-in HuggingFace Hub (`bxd pull` / `bxd list` / `bxd rm`), auto-discovery of sibling `DFlash` drafters & `Vision` `mmproj`, `--ctx auto`, `.toml`/`.json` configs, and **Router Mode** (`--models-dir` on-demand VRAM hot-swap).
  - Native simultaneous serving for **OpenAI** (`/v1/chat/completions`, `/v1/responses` for **Codex CLI**), **Anthropic** (`/v1/messages` for **Claude Code** zero-proxy), **Ollama** (`/api/*`), modern zero-CDN **KO/EN WebUI**, and an interactive CJK-safe **`bxd chat`** terminal REPL.
- **Full-Stack Blackwell Acceleration**:
  - Continuous Batching + Paged Radix CoW `NVFP4+FWHT` KV (up to `c=128`), `NVFP4`, `VTQ`, `MXFP4`, `MXFP8`, lossless `DFlash`/`DFlash-2` speculative decoding, and native Vision & Tool Calling.
  - First-class support for **`Meta Muse-Glimmer-1.5-30B`** (**`10,104.4 tok/s`** lossless @ `c=128` on RTX 5090 · **`2,483.8 tok/s`** on DGX Spark) and **`Google Gemma 4 31B Dense`**.
- **Universal Dense GGUF Models & Zero-Dependency Portability**:
  - `Gemma 2/3/4`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`, `Phi-3/4`, `DeepSeek-R1-Distill`, and `EXAONE` across **all 28 standard GGML quant formats** (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`, `BF16`, ...).
  - Zero external driver-API/TMA dependencies on **Windows MSVC**, **Linux x86_64**, and **Linux ARM64 (`aarch64`)**.

**Jump to:** [Quick Start](#quick-start) · [Multi-Protocol Serving & Multi-GPU](#multi-protocol-serving-claude-code--codex-cli--ollama--router-mode) · [Pre-Quantized Models](#pre-quantized-models-on-huggingface) · [Key Architecture](#key-architecture-highlights) · [Multi-Request Benchmarks (`v0.3.1`)](#multi-request-continuous-batching-benchmarks-v031--muse-glimmer-15-30b) · [Gemma 4 31B Benchmarks (`v0.3.0`)](#gemma-4-31b-dense-benchmarks-v030) · [Muse-Glimmer & DGX Spark Benchmarks](#muse-glimmer-15-30b-vram-ledger--benchmarks) · [RTX 5070 Ti Benchmarks](#5-rtx-5070-ti-16gb-win16g) · [Multimodal Vision](#multimodal-vision-gemma-4-27l--muse-50l)

---

## Quick Start

### 1. One-Line Verified Install (`v0.4.0`), Direct Binary, or Build from Source

#### One-Line Installer (Auto-detects `sm_120a` / DGX Spark `sm_121a` + Verifies `SHA256SUMS.txt`)

```bash
# Linux (x86_64 RTX 50xx/PRO 6000 & ARM64 DGX Spark GB10)
curl -fsSL https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed-Dense/main/scripts/install.sh | bash
```

```powershell
# Windows x64 (PowerShell — installs to %LOCALAPPDATA%\BlackwellXceed and adds to User PATH)
irm https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed-Dense/main/scripts/install.ps1 | iex
```

#### Zero-Friction Pull, Chat & Serve (Auto-discovers DFlash + Vision + `--ctx auto`)

```bash
# Pull a pre-quantized Blackwell bundle directly from HuggingFace (with SHA-256 verification)
bxd pull hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ
bxd list

# Launch interactive terminal chat or multi-protocol server directly from the cached HF repo or any local folder
# (automatically discovers sibling DFlash drafter + Vision mmproj and picks safe --ctx auto!)
bxd chat hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ
bxd serve hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ --port 8080
```

#### Manual Binary Download (`v0.4.0`) or Build from Source

#### Linux (`x86_64`, RTX 50xx / PRO 6000 `sm_120a`, CUDA 12.8+, GCC 13)

```bash
# Option A: Prebuilt Blackwell sm_120a binary
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-linux-x86_64-sm120a \
  -o bxd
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
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-linux-aarch64-sm121a \
  -o bxd
chmod +x bxd
export BXD=./bxd

# Option B: Build from source (auto-detects aarch64 -> 121a-real on CUDA 12.9+)
cmake -S . -B build-spark -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_WERROR=ON
cmake --build build-spark -j
export BXD=./build-spark/bxd

# Multi-request continuous-batching server (auto-sizes concurrency + Paged Radix CoW NVFP4+FWHT KV)
"$BXD" serve ./out --parallel auto --kv-nvfp4 --ctx 65536 --port 8080
```

#### Windows (`x64`, RTX 50xx `sm_120a`, MSVC + CUDA 12.8+, PowerShell)

```powershell
# Option A: Prebuilt Windows x64 Blackwell sm_120a binary
curl.exe -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-win64-sm120a.exe `
  -o bxd.exe

# Option B: Build from source
cmake -S . -B build-cuda -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda --config Release -j

# Verify host tests & sm_120a kernels
.\build-cuda\Release\bxd-host-tests.exe
.\build-cuda\Release\bxd.exe kcheck --device 0
```

### 2. Convert & Prepare Models

#### A. Google Gemma 4 31B Dense (`v0.3.0` — Pre-Quantized 16G/12G Bundles or Pure `NVFP4` Conversion)

```bash
# Option 1: 16 GB / 12 GB Consumer GPUs (zero conversion needed; includes Main +
# DFlash NVFP4 & VTQ_T3 + 27L Vision F16):
hf download karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ --local-dir ./gemma4_win16g
#   -> ./gemma4_win16g/{gemma4-31b-win16g-dflash.gguf, gemma4-31b-dflash-nvfp4.gguf,
#                       gemma4-31b-dflash-vtq-t3.gguf, gemma4-vision-f16.gguf}
hf download karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ --local-dir ./gemma4_win12g
#   -> ./gemma4_win12g/{gemma4-31b-win12g-dflash.gguf, gemma4-31b-dflash-nvfp4.gguf,
#                       gemma4-31b-dflash-vtq-t3.gguf, gemma4-vision-f16.gguf}

# Option 2: 32 GB GPU / DGX Spark Pure NVFP4 (16.10 GiB; copies ModelOpt NVFP4 blocks
# bit-identically + quantizes BF16 Attn/Embd to NVFP4):
hf download nvidia/Gemma-4-31B-IT-NVFP4 --local-dir ./hf_gemma4_31b
hf download z-lab/gemma-4-31B-it-DFlash --local-dir ./hf_gemma4_dflash

python3 tools/blackwell/convert_hf_dense_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-31b-nvfp4.gguf --preset nvfp4
python3 tools/blackwell/convert_hf_dflash_blackwell.py \
  ./hf_gemma4_dflash ./out/gemma4-31b-dflash-nvfp4.gguf --mode NVFP4
python3 tools/blackwell/convert_hf_gemma4_mmproj_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-vision-f16.gguf --quant f16

# Optional: Custom local VTQ hybrid conversion (Option 1 already provides these pre-built;
# local VTQ encoding requires building CUDA `vtq_encoder`:
# `cmake --build build-cuda --config Release --target vtq_encoder`, or `--lib <vtq_encoder>`):
python3 tools/blackwell/convert_hf_dense_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-31b-win16g-dflash.gguf --preset win16g-dflash
```

#### B. Meta Muse-Glimmer-1.5-30B (Pre-Quantized 16G/12G Bundles or 28s CPU Repack)

```bash
# 16 GB / 12 GB consumer GPU bundles:
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models_win16g
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ --local-dir ./models_win12g

# 32 GB GPU (RTX 5090 — 100% bit-exact CPU repack in ~28s):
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

> On Windows, replace `"$BXD"` with `.\bxd.exe` (prebuilt) or `.\build-cuda\Release\bxd.exe` (source build).

```bash
# 1A. Gemma 4 31B on 16 GB Consumer GPU (Option 1 Win16G bundle)
#     For 12 GB use ./gemma4_win12g/gemma4-31b-win12g-dflash.gguf + gemma4-31b-dflash-vtq-t3.gguf
"$BXD" run \
  --model ./gemma4_win16g/gemma4-31b-win16g-dflash.gguf \
  --drafter ./gemma4_win16g/gemma4-31b-dflash-nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "Implement binary search in Python."

# 1B. Gemma 4 31B on 32 GB GPU / DGX Spark (Option 2 Pure NVFP4 -> ./out/)
"$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter ./out/gemma4-31b-dflash-nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "Implement binary search in Python."

# 2. Pure Prefill benchmark (BXD_W4A4_MODE=1 default Zero-KLD | MODE=2 All 1-Term)
BXD_W4A4_MODE=2 "$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter none --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 --reps 3

# 3A. OpenAI HTTP/SSE server + Web UI on 16 GB Consumer GPU (Text + Tool Calling + 27L Vision)
"$BXD" serve \
  --model ./gemma4_win16g/gemma4-31b-win16g-dflash.gguf \
  --drafter ./gemma4_win16g/gemma4-31b-dflash-vtq-t3.gguf \
  --mmproj ./gemma4_win16g/gemma4-vision-f16.gguf \
  --ctx 16384 --host 0.0.0.0 --port 8080

# 3B. OpenAI HTTP/SSE Continuous-Batching server + Web UI on 32 GB GPU / DGX Spark
#     (auto-scales concurrency + Paged Radix CoW NVFP4+FWHT KV)
"$BXD" serve \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --parallel auto --kv-nvfp4 --ctx 65536 --host 0.0.0.0 --port 8080

# 4. High-concurrency Batched DFlash-2 benchmark (c=64 default cap | c=128 via --unlock-concurrency)
BXD_W4A4_MODE=2 "$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --parallel 128 --unlock-concurrency --kv-nvfp4 --ctx 65536 --temp 0.0 --no-relax \
  --prompt "Implement binary search in Python."
```

### 4. Multi-Protocol Serving (Claude Code · Codex CLI · Ollama · Router Mode) & Heterogeneous Multi-GPU

One `bxd serve` process speaks **OpenAI**, **Anthropic**, and **Ollama** simultaneously on the same port—with a zero-CDN KO/EN WebUI at `http://127.0.0.1:8080/` and immediate `/health` readiness (`503 {"status":"loading"}` while loading → `200 {"status":"ok"}`):

```bash
# 1. Zero-proxy Claude Code (native Anthropic Messages API: /v1/messages & /v1/messages/count_tokens)
bxd serve ./gemma4_win16g --alias gemma4-31b --port 8080
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=bxd claude --model gemma4-31b

# 2. Codex CLI & OpenAI Responses API (/v1/responses + previous_response_id state store)
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=bxd codex -m gemma4-31b

# 3. Ollama clients (/api/tags, /api/ps, /api/show, /api/chat, /api/generate)
OLLAMA_HOST=http://127.0.0.1:8080

# 4. Router Mode: scan a folder of model bundles and hot-swap on demand (auto VRAM drain + reload)
bxd serve --models-dir ./models --parallel auto --kv-nvfp4 --port 8080
#   Manual control: POST /v1/models/load {"model":"<id>"} | POST /v1/models/unload

# 5. Heterogeneous Multi-GPU Asymmetric Split (e.g., RTX 5090 32GB + RTX 5060 Ti 16GB)
#    Asymmetric TP=2 (auto BW+VRAM-weighted GQA/FFN/vocab sharding, or explicit --tensor-split 75,25):
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --tensor-split auto --kv-nvfp4 --port 8080
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --tensor-split 75,25 --kv-nvfp4 --port 8080
#    VRAM-Proportional Pipeline Parallel across 2..N mismatched GPUs:
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --pp --tensor-split auto --port 8080
```

---

## Pre-Quantized Models on HuggingFace

- **12 GB / 16 GB Consumer `NVFP4+VTQ` Bundles**: Pre-converted on HuggingFace for **Google Gemma 4 31B Dense (`v0.3.0`)** and **Meta Muse-Glimmer 1.5 30B**.
  - Each bundle includes the main GGUF, `DFlash`/`DFlash-2` drafter, and Vision `mmproj`.
- **32 GB+ / DGX Spark `Pure NVFP4` Checkpoints**: Convert directly from HuggingFace in ~30s on CPU using `tools/blackwell/`.
  - Sources: `nvidia/Gemma-4-31B-IT-NVFP4` + `z-lab/gemma-4-31B-it-DFlash`, or `meta-models/Muse-Glimmer-1.5-30B-NVFP4`.

| Target GPU Tier | Weight Recipe | Source / HuggingFace Repository | Main Size | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **Gemma 4 31B — RTX 5090 32GB / Spark** *(24GB+)* | **Pure `NVFP4`** (`4.50 bpw`) | Convert [`nvidia/Gemma-4-31B-IT-NVFP4`](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4) (`--preset nvfp4`) | **`16.10 GiB`** | ModelOpt `NVFP4` copy + BF16 Attn/Embd → `NVFP4`; **`776.3 tok/s`** lossless, **`256K`** Full-VRAM |
| **Gemma 4 31B — 16 GB Consumer** *(Win WDDM / Linux)* ⭐ | **`Win16G-DFlash`** (`NVFP4+VTQ`, `3.34 bpw`) | [`karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) | **`11.95 GiB`** | 0% offload on 16GB (+DFlash `825`/`573 MiB` + 27L Vision `1.07 GiB`); **`261.0 tok/s`** |
| **Gemma 4 31B — 12 GB / 16 GB 64K** *(Win / Linux)* | **`Win12G-DFlash`** (`NVFP4+VTQ`, `2.87 bpw`) | [`karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | **`10.24 GiB`** | Includes DFlash `VTQ_T3` (`573 MiB`) + 27L Vision `F16` (`1.07 GiB`); **`228.4 tok/s`** |
| **Muse 30B — RTX 5090 32GB / DGX Spark** *(24GB+)* | **Pure `NVFP4`** (`4.50 bpw`) | CPU repack [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (~28s) | **`14.61 GiB`** | 100% bit-exact Meta QAT; **`1,034.5 tok/s`** (5090) · **`172.6 tok/s`** (Spark) |
| **Muse 30B — RTX 5060 Ti / 5080 16GB** *(Win WDDM)* ⭐ | **`Win16G`** (`NVFP4+VTQ`, `3.85 bpw`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | NVFP4 Attn/Head + `VTQ_T3P5` FFN (`18.93 dB`); **`13.94 GiB`** w/ DF2 |
| **Muse 30B — RTX 5070 12GB** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash`** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | `3.22 bpw` AR (`33.8 tok/s`) & `2.94 bpw` +DF2 `VTQ_T3` (`10.57 GiB`) |
| **Muse 30B — 16 GB Uncensored** *(Win WDDM)* | **`Win16G` Uncensored** (`NVFP4+VTQ`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.50 GiB`** | [`OpenUncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) via [`melkorvp`](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4); `o_proj 1.00%` + DF2 + 50L Vision |
| **Muse 30B — 12 GB Uncensored** *(Win WDDM / Linux)* | **`Win12G` Uncensored** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.44` / `9.54 GiB`** | Same uncensored base (`KL=0.017`, MMLU `87.7%`); includes DF2 `VTQ_T3` *(5090: repack `melkorvp --preset nvfp4`)* |

### Multi-Model Dense `NVFP4` & `NVFP4+VTQ` Suite (Official Original & Uncensored)

- **Bundled Assets**: Every repository below includes native Blackwell **`NVFP4` `DFlash` / `Companion`** speculative drafters and `SHA256SUMS.txt`.
- **`Llama-3.3-70B` Outlier Absorption**: Uses **Constant-RMS Norm Absorption** in `tools/blackwell/convert_hf_dense_blackwell.py`.
  - Pre-quantization FP32 equivalence folds `37.48×` pre-norm outliers while bypassing pre-quantized ModelOpt NVFP4 copies.
- **Single-32 GB RTX 5090 Full-VRAM**: Runs **70.6B `Win32G-NVFP4-VTQ` (`27.95 GiB`, `--preset nvfp4 --ffn-type VTQ_T3`) + `Llama-3.2-1B` (`671 MiB`)** at **100% Full-VRAM**.

| Model Family | Variant | HuggingFace Repository | Quantized Tiers & Bundled Drafter | Target Blackwell GPU Tier |
| :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | Official Original | [`karwin7664/BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | Pure `NVFP4` **`6.25 GiB`** + `DFlash NVFP4` `390 MiB` | **1× RTX 5070 12GB / 5060 Ti 16GB / 5080 / 5090** (100% Full-VRAM + DFlash) |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | Pure `NVFP4` **`6.25 GiB`** + `DFlash NVFP4` `390 MiB` | **1× RTX 5070 12GB / 5060 Ti 16GB / 5080 / 5090** (100% Full-VRAM + DFlash) |
| **Gemma 4 31B** | Official Original | [`karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | Pure `NVFP4` `16.10 GiB` · `Win16G` `13.98 GiB` + `DFlash NVFP4` `824 MiB` / `VTQ` `756 MiB` | **RTX 5090 32GB / DGX Spark** (`NVFP4`) & **RTX 5060 Ti / 5080 16GB** (`Win16G`) |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `16.10 GiB` · `Win16G` `13.98 GiB` + `DFlash NVFP4` `824 MiB` / `VTQ` `756 MiB` | **RTX 5090 32GB / DGX Spark** (`NVFP4`) & **RTX 5060 Ti / 5080 16GB** (`Win16G`) |
| **Qwen3-32B** | Official Original | [`karwin7664/BX-Qwen3-32B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) | Pure `NVFP4` `17.17 GiB` · `Win16G` **`13.14 GiB`** + `DFlash NVFP4` `1.35 GiB` + `0.6B` `326 MiB` | **RTX 5090 32GB** (`NVFP4`) & **RTX 5060 Ti / 5080 16GB** Full-VRAM (`Win16G`) |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `17.17 GiB` · `Win16G` **`13.14 GiB`** + `DFlash NVFP4` `1.35 GiB` + `0.6B` `326 MiB` | **RTX 5090 32GB** (`NVFP4`) & **RTX 5060 Ti / 5080 16GB** Full-VRAM (`Win16G`) |
| **Llama-3.3-70B** | Official Original | [`karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) | Pure `NVFP4` `36.97 GiB` · **`Win32G`** **`27.95 GiB`** + `Llama-3.2-1B NVFP4` `671 MiB` | **1× RTX 5090 32GB** 100% Full-VRAM (`Win32G`) · **RTX PRO 6000 96GB / DGX Spark** (`NVFP4`) |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `36.97 GiB` · **`Win32G`** **`27.95 GiB`** + `Llama-3.2-1B NVFP4` `671 MiB` | **1× RTX 5090 32GB** 100% Full-VRAM (`Win32G`) · **RTX PRO 6000 96GB / DGX Spark** (`NVFP4`) |

---

## Key Architecture Highlights

### 1. Zero-Friction Usability Suite, Multi-Protocol Serving & Heterogeneous Multi-GPU (`v0.4.0`)

- **Built-In Model Hub & Bundle Auto-Discovery**:
  - `bxd pull` / `bxd list` / `bxd rm` manage cached HuggingFace GGUF bundles with argv-safe `curl`, stdin `HF_TOKEN` auth (never exposed in process args), and pure C++20 FIPS 180-4 SHA-256 verification.
  - Positional paths (`bxd serve ./dir`, `bxd chat hf:org/repo`) auto-discover sibling `DFlash` drafters and `Vision` `mmproj` (`--no-drafter` / `--no-vision` to suppress), default to VRAM-safe `--ctx auto`, support `.toml`/`.json` `--config` files + `BXD_*` env vars, offer Levenshtein typo suggestions on unknown flags, and fall back gracefully to the zero-VRAM suffix drafter if drafter VRAM is tight.
- **Native Multi-Protocol Serving (Zero Proxy)**:
  - **Anthropic Messages API**: `/v1/messages` (streaming SSE `message_start`/`content_block_*`/`message_delta`/`message_stop`, `thinking` blocks, `tool_use`/`tool_result`, Vision base64) + `/v1/messages/count_tokens` + `x-api-key` auth for zero-proxy **Claude Code**.
  - **OpenAI Responses API**: `/v1/responses` + `GET/DELETE /v1/responses/{id}` with a bounded 256-entry `previous_response_id` state store, `reasoning: {effort}`, `function_call`/`function_call_output`, and streaming SSE for **Codex CLI**.
  - **Ollama Compatibility API**: `/api/tags`, `/api/ps`, `/api/version`, `/api/show`, `/api/chat`, and `/api/generate` (NDJSON streaming).
  - **Ops & Router Mode**: Early listening socket bind with `/health 503 {"status":"loading"}` → `200 {"status":"ok"}`, `/props`, configurable `--cors-origin`, `--models-dir` on-demand VRAM-draining model hot-swap (`/v1/models/load`, `/v1/models/unload`), dynamic `max_concurrent_clients = max(128, slots*2)`, and `<= 1s` graceful `Ctrl+C` shutdown.
- **Modern Zero-CDN KO/EN WebUI & CJK-Safe `bxd chat` Terminal REPL**:
  - Single-binary dark/light WebUI with KO/EN i18n, Korean/CJK IME Enter guard, multi-chat sidebar (`localStorage` + `.md`/`.json` export), Markdown + code Copy, collapsible Thinking timer, Stop/Regenerate/Edit, drag-and-drop & `Ctrl+V` Vision upload, and Router Mode model switcher.
  - `bxd chat` adds Windows `ReadConsoleW` UTF-8 CJK input, per-turn `Ctrl+C` generation cancel without losing chat history, multiline `\` / `"""` input, rolling context trimming, and full `/temp` `/top-p` `/top-k` `/min-p` `/repeat-penalty` `/max-tokens` `/thinking` `/retry` `/undo` `/save` `/load` `/image` `/context` `/stats` commands.
- **Heterogeneous Multi-GPU Asymmetric Split (`--devices 0,1 --tensor-split auto|75,25`)**:
  - **Asymmetric TP=2**: Automatically weights KV-head groups, FFN width (`ffn_align`-aligned), and vocabulary shards (8-aligned) across mismatched GPUs (e.g., `RTX 5090 32GB + RTX 5060 Ti 16GB`) by live GPU bandwidth & free VRAM (or explicit `--tensor-split 75,25`), eliminating the 50:50 bottleneck of the smaller/slower card while preserving exact integer GQA head grouping.
  - **VRAM-Proportional Pipeline Parallel (`--pp`)**: Partitions transformer layers by cumulative weight bytes proportional to each GPU's free VRAM (or explicit `--tensor-split`).

### 2. Continuous Batching, Paged Radix CoW KV & `NVFP4+FWHT` (`v0.3.1`)

- **64-Token Paged Copy-on-Write Radix KV Pool (`KvPagePool`)**:
  - Dynamically shares identical prompt/system prefixes across concurrent slots with zero-copy page references, hybrid SWA sub-slice snapshots, LRU eviction, and atomic pre-flight allocation rollback.
  - Cuts shared-prefix TTFT by **`2.44×`** (RTX 5090), **`6.34×`** (DGX Spark), and **`3.12×`** (RTX 5060 Ti) with `0` KV evictions.
- **`NVFP4+FWHT` KV Cache (`--kv-nvfp4`, `0.5625 B/elem`)**:
  - Fast Walsh-Hadamard rotated block-16 `E2M1×2 + UE4M3` KV cache reduces KV memory **`-44.6%`** vs `INT8`.
  - Fits `c=128 ctx=64K` (`6.55 GiB` KV) 100% Full-VRAM on a single 32 GB RTX 5090 (`27.86 / 30.61 GiB`) and unlocks multi-request `c=8`/`c=16` on consumer 16 GB GPUs.
- **Variable VRAM-Adaptive Concurrency (`--parallel auto` / `--unlock-concurrency`)**:
  - Automatically sizes maximum safe concurrent slots (`1..64`) for `0%` offload within the detected GPU/OS VRAM envelope, with `--unlock-concurrency` (`BXD_UNLOCK_CONCURRENCY=1`) unlocking up to **`c=128`**.
- **1-Pass Batched `DFlash-2` SpecTree & GPU-Native Verification**:
  - Packs all active slots into a single Blackwell `W4A4` Tensor Core pass (`M <= 2048`), verifies `T=0.0` and `T>0` SpecInfer trees directly on GPU (`k_specinfer_verify_sample_gpu`, zero host logit transfer), and accelerates `DFlash-2` TopK selection **`9.4×`** (`2.25 ms -> 0.24 ms`) via `k_topk_single_row_exact`.
- **Consumer 16 GB Live-VRAM Guard & Full OpenAI Serving Stack**:
  - Caps prefill `max_batch` against live `cudaMemGetInfo` + Windows WDDM NVML headroom (holding **`96.0%–96.4%`** VRAM with `0` OOM on RTX 5060 Ti `Win16G`/`Win12G-DFlash`).
  - Adds HTTP/1.1 Keep-Alive, `/v1/embeddings`, `/tokenize`, `/detokenize`, `/slots`, `/metrics`, `n > 1`, `logprobs`, mid-stream disconnect cancellation, multi-GPU TP=2 / PP, split GGUF, and LoRA adapters.

### 3. Gemma 4 31B Full-Stack & L2-Adaptive Blackwell Kernels (`v0.3.0`)

- **Native Gemma 4 Hybrid Attention (`50L SWA1024 d=256` + `10L Global d=512 K==V`)**:
  - Full `sm_120a` FlashPrefill and INT8-KV FlashDecode kernels for `d=256` and `d=512` (`k_eq_v` shared `W_k`, K-only partial RoPE + `v_norm`).
  - Native `per_layer_scale`, `GeGLU` activation, and tied `embed_tokens`/`lm_head`.
- **L2-Adaptive Head-Grouped FlashPrefill Grid**:
  - Queries `cudaDevAttrL2CacheSize` at launch (`96 MB` on RTX 5090, `32 MB` on RTX 5060 Ti).
  - Uses causal wave-balanced `grid(n_head_kv, n_q_tiles)` inside L2; switches to `grid(n_q_tiles, n_head_kv)` to pin one KV head per SM wave when KV exceeds L2.
  - Delivers **`+8.0%` at `32K` on RTX 5090**, reaching **`10,026 tok/s`** at `4K` and **`4,899 tok/s`** at `32K`.
- **`STS.128 + LDS.64 + LDSM.x4` Blackwell Decode**: Coalesced shared-memory dequantization across `NVFP4`, `VTQ`, and `FITQ` decode GEMVs.
- **Native Gemma 4 Thinking, Tool Calling & 27L Vision**:
  - Exact `<|think|>` reasoning extraction (`0%` leak in SSE/non-streaming) and `<|call:fn{...}<call|>` / `<|response:` multi-turn OpenAI/MCP tool calling.
  - Native 27-layer `gemma4_vision` encoder (`F16`, `MXFP8`, or `NVFP4`) with automatic `FULL-VRAM` / `RAM-STREAM` tiering.

### 4. Pure QAT `NVFP4` & Hardware-Adaptive W4A4 Prefill

- **Pure `NVFP4` (`4.50 bpw`, `NVFP4-SP`)**:
  - Bit-exact copy of pre-quantized Meta QAT / NVIDIA ModelOpt `NVFP4` weights (`weight` + `UE4M3` scales + `scale2`).
  - Quantizes any unquantized BF16 attention/shared tensors on ModelOpt checkpoints directly to `NVFP4`.
- **Live Per-SKU Micro-Autotuner**:
  - Queries `(SM count, L2, max SMEM)` and runs a one-time ~3 ms autotune on Layer 0.
  - Picks between **Compact 2-CTA/SM** (`128×128` 1-Term / `64×128` 2-Term) and **Large 1-CTA/SM 3-Stage Ring** (`128×256` 1-Term / `128×128` 2-Term, 512t).
- **Memory & Fusion Pipeline**:
  - L1 B-Cache (`cp.async.ca`) + L1-Bypass A (`cp.async.cg`), transposed 16B-coalesced `a_scales`.
  - 1-pass `48 KiB` SMEM `SwiGLU/GeGLU+Quant` and full-rate `f16_f16` FlashPrefill.
  - **`BXD_W4A4_MODE=1` (Default Zero-KLD)**: 2-Term Residual NVFP4 Attention + 1-Term NVFP4 MLP.
  - **`BXD_W4A4_MODE=2` (All 1-Term)**: Peak prefill throughput (`16,610 tok/s` Muse `2K`, `10,026 tok/s` Gemma 4 `4K` on RTX 5090).

### 5. `DFlash` / `DFlash-2` Speculative Decoding & Engine Optimizations

- **CUDA Graph SpecTree (`B=16`) & Strict Lossless Default (`relax=0.0`)**:
  - Batch-invariant verification (`spec_mm=0/16`), Byte-Trie JSON Schema grammar, and automatic domain routing (`--reasoning-effort auto`).
- **All-SWA DFlash Tail-Only Prefill Ingest (`TAIL`, `v0.3.0`)**:
  - For all-SWA drafters (e.g., Muse-Glimmer `DFlash-2`), skips tap extraction and ingest before `prompt_len - swa_ring_cap` (`+12–28%` long-context prefill).
  - Tracks `min_valid_pos` for exact prefix-cache rollback safety.
- **Zero-Offload Buffer Sharing (`SHARE`, `v0.3.0`)**: Aliases `d_ffn_accum` onto `d_proj_tmp` at `0%` CPU/DMA offload, saving **`84–104 MiB`** at `max_batch=4096`.
- **CUDA 12/13 Runtime ABI Guard & Serving Ergonomics (`v0.3.0`)**:
  - CMake pins `CUDA::cudart_static` to the active toolkit's canonical `libcudart_static.a`.
  - ABI-immune `cudaDeviceGetAttribute` probing prevents false Unified Memory classification on mixed CUDA 12/13 hosts.
  - Staggers Vision 4K transient pixel/scratch buffers (`-45–96 MiB` peak) and logs resolved `max_batch` at startup.
  - Raises OpenAI/Playground default `max_tokens` to **`4096`** (`BXD_DEFAULT_MAX_TOKENS`).

### 6. Universal Dense GGUF & NVIDIA DGX Spark (`GB10`, `sm_121a`) Unified-Memory Optimizations

- **All 28 Standard GGML Quant Formats**:
  - Direct Blackwell GPU execution (`k_ggml_gemv_sm120` decode + cuBLAS / `k_f16_tc_sm120` Tensor Core prefill) and CPU reference support.
  - Supports `F32`, `F16`, `BF16`, `Q4_0`–`Q8_K`, `IQ1_S`–`IQ4_XS`, `TQ1_0/2_0`, and mixed-quant GGUFs (`Q4_K_M`, `Q5_K_M`, `Q3_K_M`).
- **Universal Dense Transformer Architectures**:
  - Native GGUF loading for `Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`.
  - Also supports `Phi-3/4` (fused `attn_qkv`/`ffn_up`), `DeepSeek-R1-Distill`, and `EXAONE` (`Linear`/`Llama-3`/`YaRN` RoPE, `head_dim <= 512`).
- **DGX Spark (`GB10`, `sm_121a` ARM64, 128 GB LPDDR5X) Unified-Memory Architecture (`v0.3.0`)**:
  - **Single-Read `M = 17..32` (`NP = 4`) `NVFP4-SP` & Adaptive `M = 16/32` SpecTree**:
    - Evaluates up to 32 speculative tree nodes in one LPDDR5X weight stream (`M6/16/32 diff = 0.0e+00`).
    - Unlocks `M = 32` on branching Prose & long Grammar Jump-Forward chains while holding `M = 16` (`NP = 2`) on full 15-token linear chains.
    - EN gains: **`+20.9%`** Code (`155.4 tok/s`), **`+5.4%`** Free JSON (`83.9 tok/s`), **`+4.1%`** Prose (`52.0 tok/s`).
    - KO gains: **`+14.7%`** Code (`154.1 tok/s`), **`+8.0%`** Schema JSON (`84.1 tok/s`).
  - **Zero-Copy Mapped GPU Token Embedding Gather (`k_gather_dequant_nvfp4_embd_f32`)**:
    - Maps `embed_tokens` into `sm_121a` address space (`cudaHostRegisterMapped`) and fuses `NVFP4` dequant + input RMSNorm inside Target & DFlash CUDA Graphs.
    - Eliminates CPU gather/H2D/spin-wait (**`+9.3%`** short-prompt TTFT).
  - **24 MB L2-Adaptive Prefill Chunking (`1024` `< 24K` / `2048` `>= 24K`)**:
    - Keeps activations hot inside GB10's `24 MB` L2 at `< 24K`: **`3,549.2 tok/s`** (`+10.1%` @ `2K`), **`3,423.9 tok/s`** (`+8.5%` @ `4K`), **`3,079.7 tok/s`** (`+6.1%` @ `16K`).
    - Widens to `2048` at `>= 24K` to halve global KV LPDDR5X sweeps: **`2,743.9 tok/s`** @ `32K`, **`2,255.1 tok/s`** @ `64K`.

---

## Multi-Request Continuous Batching Benchmarks (`v0.3.1` — Muse-Glimmer 1.5 30B)

All multi-request measurements use the standard `sparkDash` EN + `sparkDash-KO` suite (`--no-relax` 100% lossless speculative verification, `T=0.0` & `T=0.7` separated, `NVFP4+FWHT` KV, `0%` CPU/PCIe offload, `0` KV evictions). See **[`docs/benchmarks_v0.3.1.md`](docs/benchmarks_v0.3.1.md)** for the full versioned archive including **`RTX 5060 Ti 16GB`** (`Win16G` `c=1..8` & `Win12G-DFlash` `c=1..16`, `96.0%–96.4%` VRAM with `0` OOM & zero `c=1` regression).

### 1. RTX 5090 32GB — Multi-Request Scaling (`10,104.4 tok/s` Lossless @ `c=128`)

Measured on **`1× NVIDIA GeForce RTX 5090 32GB`** (`sm_120a`, Stock `575W` FE, `170 SMs`, `3090 MHz`, `Muse-Glimmer 1.5 30B` Pure `NVFP4` + `DFlash-2 NVFP4`, `NVFP4+FWHT` KV, `0%` offload).

<p align="center">
  <img src="docs/bench_v0.3.1_multireq_rtx5090_en.png" alt="BlackwellXceed-Dense v0.3.1 RTX 5090 32GB Multi-Request Benchmark" width="760" />
</p>

- **Full-VRAM KV Capacity (`NVFP4+FWHT`, `0` Evictions)**:
  - `c=64 ctx=32K`: **`21.30 / 30.61 GiB`** (`2.64 GiB` KV, `9.31 GiB` free).
  - `c=128 ctx=64K`: **`27.86 / 30.61 GiB`** (`6.55 GiB` KV, `2.75 GiB` free).
- **Live `bxd serve --parallel auto --kv-nvfp4` (+ 50L Vision stream)**:
  - Concurrent HTTP/1.1 SSE Code: **`2,738.5 tok/s`** (`c=16`, `TTFT 108.0 ms`; `T=0.7`: `2,425.4`), **`3,495.6 tok/s`** (`c=32`, `135.7 ms`), **`4,686.5 tok/s`** (`c=64`, `261.8 ms`).
- **Shared-Prefix Radix CoW (`16` clients)**: Cold `352.4 ms` → Warm **`144.6 ms`** (**`2.44×` TTFT speedup**, `94,656` cached tokens).

| Concurrency (`T=0.0`, `--no-relax`, Lossless) | Mode | Structured (`per_slot`, `E[τ]`) | Code (`per_slot`, `E[τ]`) | Prose (`per_slot`, `E[τ]`) | Pure AR (`--drafter none`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`c = 1`** | `M1` | **`1,006.3`** (`1,006.3`, `15.94`) | **`928.6`** (`928.6`, `14.50`) | **`306.0`** (`306.0`, `4.81`) | `93.0` |
| **`c = 16`** *(KO: `2,617.0` Code / `1,332.4` Prose)* | `M1` | **`6,580.9`** (`411.3`, `15.94`) | **`2,847.8`** (`178.0`, `8.15`) | **`1,916.8`** (`119.8`, `3.56`) | `1,176.7` |
| **`c = 32`** | `M1` | **`7,843.1`** (`245.1`, `15.94`) | **`4,036.8`** (`126.2`, `7.43`) | **`2,920.4`** (`91.3`, `3.40`) | `1,860.3` |
| **`c = 64`** *(`INT8` KV: `8,688.8 / 5,261.0 / 4,033.4`)* | `M1` | **`8,580.0`** (`134.1`, `15.94`) | **`4,855.2`** (`75.9`, `6.97`) | **`4,078.0`** (`63.7`, `3.27`) | `3,281.2` |
| **`c = 64` (`MODE=2`)** | `M2` | **`9,517.1`** (`148.7`, `15.94`) | **`5,136.3`** (`80.3`, `7.11`) | **`4,109.3`** (`64.2`, `3.21`) | `3,281.2` |
| **`c = 128` (`ctx=64K`, `T=0.7`: `8,923.9 / 5,453.5 / 4,481.1`)** | `M1` | **`9,010.2`** (`70.4`, `15.00`) | **`5,777.5`** (`45.1`, `6.89`) | **`4,741.3`** (`37.0`, `3.12`) | `5,038.0` |
| **`c = 128` (`ctx=64K, MODE=2`)** | `M2` | **`10,104.4`** (`78.9`, `15.00`) | **`6,291.3`** (`49.2`, `6.85`) | **`5,156.9`** (`40.3`, `3.09`) | `5,038.0` |

### 2. NVIDIA DGX Spark (`GB10`, `sm_121a` ARM64, 128 GB Unified) — Multi-Request Scaling (`2,483.8 tok/s` Lossless)

Measured on **`1× NVIDIA GB10 (DGX Spark P4242, ARM64 / aarch64)`** (`sm_121a`, `48 SMs`, `2,535 MHz`, `128 GB` Unified LPDDR5X, `Muse-Glimmer 1.5 30B` Pure `NVFP4` + `DFlash-2 NVFP4`, `NVFP4+FWHT` KV, `0%` offload).

<p align="center">
  <img src="docs/bench_v0.3.1_multireq_dgx_spark_en.png" alt="BlackwellXceed-Dense v0.3.1 NVIDIA DGX Spark GB10 Multi-Request Benchmark" width="760" />
</p>

- **128 GB Unified Memory KV Headroom (`0` Evictions)**:
  - `c=64 ctx=64K`: **`22.12 GiB`** · `c=128 ctx=64K`: **`28.56 GiB`** (**`>84 GiB` free** out of `113+ GiB` usable unified LPDDR5X — scaling smoothly past `c=128` and `512K+` KV).
- **Pure Prefill (`NVFP4+FWHT`, Best-of-3)**:
  - `MODE=1`: `4K` **`3,319.1`** · `16K` **`3,033.1`** · `32K` **`2,711.1 tok/s`**.
  - `MODE=2`: `4K` **`3,457.5`** · `16K` **`3,137.6`** · `32K` **`2,818.2 tok/s`**.
- **Live `bxd serve --parallel auto --kv-nvfp4` (+ 50L Vision `FULL-VRAM`, `ctx=64K`)**:
  - Concurrent SSE Code: **`617.5 tok/s`** (`c=16`, `TTFT 337.4 ms`; `T=0.7`: `617.4`), **`954.1 tok/s`** (`c=32`, `725.8 ms`), **`1,365.0 tok/s`** (`c=64`, `946.3 ms`).
- **Shared-Prefix Radix CoW (`16` clients)**: Cold `1,113.0 ms` → Warm **`175.5 ms`** (**`6.34×` TTFT speedup**, `106,112` cached tokens).

| Concurrency (`T=0.0`, `--no-relax`, Lossless) | Mode | Structured (`per_slot`, `E[τ]`) | Code (`per_slot`, `E[τ]`) | Prose (`per_slot`, `E[τ]`) | Pure AR (`--drafter none`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`c = 1`** *(KO: `172.8` / `127.0` / `33.9`)* | `M1` | **`173.2`** (`173.2`, `15.94`) | **`156.3`** (`156.3`, `14.50`) | **`48.4`** (`48.4`, `4.55`) | `13.6` |
| **`c = 16`** *(KO: `665.8` Code / `301.4` Prose)* | `M1` | **`1,651.0`** (`103.2`, `15.94`) | **`691.6`** (`43.2`, `8.67`) | **`465.2`** (`29.1`, `3.89`) | `199.0` |
| **`c = 32`** | `M1` | **`2,197.3`** (`68.7`, `15.94`) | **`981.6`** (`30.7`, `8.22`) | **`784.4`** (`24.5`, `3.61`) | `362.8` |
| **`c = 64`** *(`INT8` KV: `2,264.6 / 1,370.9 / 1,088.9`)* | `M1` | **`2,253.8`** (`35.2`, `15.94`) | **`1,297.2`** (`20.3`, `7.20`) | **`1,091.0`** (`17.1`, `3.30`) | `593.4` |
| **`c = 64` (`MODE=2`)** | `M2` | **`2,483.8`** (`38.8`, `15.94`) | **`1,523.3`** (`23.8`, `7.80`) | **`1,129.1`** (`17.6`, `3.32`) | `593.4` |
| **`c = 128` (`ctx=64K`)** | `M1` | **`2,233.6`** (`17.5`, `15.00`) | **`1,572.6`** (`12.3`, `7.01`) | **`1,267.2`** (`9.9`, `3.00`) | **`1,012.3`** *(74.6× AR!)* |
| **`c = 128` (`ctx=64K, MODE=2`)** | `M2` | **`2,470.4`** (`19.3`, `15.00`) | **`1,682.1`** (`13.1`, `6.49`) | **`1,324.7`** (`10.4`, `3.09`) | **`1,012.3`** |

> **Consumer 16 GB / 12 GB (`RTX 5060 Ti 16GB`) `v0.3.1` Archive**: Verified in **[`docs/benchmarks_v0.3.1.md`](docs/benchmarks_v0.3.1.md)** — `Win16G + DF2 VTQ_T3` reaches **`553.7 / 240.9 / 149.8 tok/s`** at `c=8` (Live SSE **`256.7 tok/s`**, Radix CoW **`2.58×`**, `15,720 / 16,311 MiB` `96.4%` VRAM, `0` OOM) and `Win12G-DFlash + DF2 VTQ_T3` reaches **`700.2 / 286.3 / 202.2 tok/s`** at `c=16` (Live SSE **`271.7 tok/s`**, Radix CoW **`3.12×`**) with `+9.9%–13.4%` faster `c=1` Prose decode and `0%` offload.

---

## Gemma 4 31B Dense Benchmarks (`v0.3.0`)

### 1. Gemma 4 31B VRAM Ledger & Max INT8 KV Capacity (`0%` Offload)

Gemma 4 31B (`50` Local SWA `win=1024, d=256` + `10` Global `d=512, K==V`) quantizes KV to symmetric **`INT8`**:

- **Target 31B INT8 KV**: **`636.5 MiB`** fixed SWA + **`41.25 MiB / 1K tokens`** (saves **`209.1 GiB`** vs naive `220.0 GiB` FP16 KV at `256K`).
  - Scaling: `4K=802 MiB`, `16K=1.27 GiB`, `32K=1.91 GiB`, `64K=3.20 GiB`, `128K=5.78 GiB`, `256K=10.93 GiB`.
- **Gemma 4 DFlash Drafter (5L, `B=16`)**: `NVFP4` (`825 MiB` file → `1,013 MiB` @ `16K`, `1,045 MiB` @ `32K`, `1,240 MiB` @ `128K`) or `VTQ_T3` (`573 MiB` file → `761 MiB` @ `16K`, `+2.03 MiB / 1K`).
- **27L Vision Tower (`gemma4-vision-f16.gguf`, `1.07 GiB`)**: `FULL-VRAM` on 32 GB (`1,098 MiB`) or `RAM-STREAM` on 16 GB (`153 MiB` VRAM total).

| GPU / OS Preset | Weight Recipe | Base VRAM (`ctx=4K`) | Max Context (`+ DFlash`, `0%` Offload) | Max Context (`Pure AR`, `0%` Offload) |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** *(Linux / Win)* | Pure `NVFP4` (`4.50 bpw`, `16.10G`) | **`18.09G`** *(DF NVFP4)* / `17.13G` *(AR)* | **`128K`** (`23.3G`) – **`256K`** (`28.7G`, `MB=1024` rec.) | **`256K`** (`27.28 / 30.41G`, needle PASS!) |
| **DGX Spark 128GB** *(ARM64)* | Pure `NVFP4` (`4.50 bpw`, `16.10G`) | **`18.83G`** *(DF NVFP4)* / `17.86G` *(AR)* | **`256K`** (`29.48 / 116G`, +Vision Full-VRAM) | **`256K`** (`28.02 / 116G`) |
| **16 GB (Win WDDM)** | `Win16G-DFlash` (`3.34 bpw`, `11.95G`) | **`13.71G`** *(DF `T3`)* / `13.95G` *(DF `NVFP4`)* | **`16K`** *(DF `T3`)* · **`8K`** *(DF `NVFP4`)* | **`32K`** (`14.12 / 14.22G`) |
| **16 GB (Linux)** | `Win16G-DFlash` (`3.34 bpw`, `11.95G`) | **`13.71G`** *(DF `T3`)* / `13.95G` *(DF `NVFP4`)* | **`32K`** *(DF `T3`)* · **`24K`** *(DF `NVFP4`)* | **`48K`** (`14.76 / 14.98G`, 32K needle PASS!) |
| **16 GB (Linux / Win)** *(Long-Ctx)* | `Win12G-DFlash` (`2.87 bpw`, `10.24G`) | **`12.00G`** *(DF `T3`)* / `12.25G` *(DF `NVFP4`)* | **`64K`** Linux *(DF `NVFP4`)* · **`48K`** Win *(DF `T3`)* | **`64K`** Win / **`80K`** Linux |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.87 bpw`, `10.24G`) | `10.46G` *(Hybrid)* | 3-Way Hybrid (`75–85%` VRAM FFN + PCIe/AVX2) | 3-Way Hybrid (`86–96%` VRAM FFN) |

### 2. RTX 5090 32GB — Gemma 4 31B Pure `NVFP4` (`16.10 GiB` + `DFlash NVFP4` + `27L Vision Full-VRAM`)

Measured on **`1× NVIDIA GeForce RTX 5090 32GB`** (`170 SMs`, `575 W`, `1,534 GB/s` GDDR7, `T=0.0`, `--no-relax`, Best-of-3, `lossless=yes`, `0%` offload, `max_batch=4096`).

<p align="center">
  <img src="docs/bench_v0.3.0_gemma4_rtx5090_en.png" alt="BlackwellXceed-Dense v0.3.0 Gemma 4 31B RTX 5090 32GB Benchmark" width="760" />
</p>

- **Lossless DFlash `NVFP4` Peak**: **`776.32 tok/s`** EN (`9.7×` vs `79.90` AR) · **`771.24 tok/s`** KO (`9.7×` vs `79.24` AR) · **`576.35 tok/s`** KO Code (`7.4×`).
- **Pure Prefill (`L2-Adaptive FlashPrefill`, Best-of-3)**:
  - **`MODE=2` (All 1-Term Peak)**: `4K` **`10,026.2`** · `16K` **`7,068.3`** · `32K` **`4,899.2 tok/s`**.
  - **`MODE=1` (Default Zero-KLD)**: `4K` **`8,718.9`** · `16K` **`6,431.4`** · `32K` **`4,590.9 tok/s`**.
- **Long-Context Needles (`0%` Offload)**: `128K` (+DFlash `NVFP4`, `23.3 GiB`) `104,940 tok` @ **`1,844.1 tok/s` PASS** · `256K` (Pure AR, `27.3 GiB`) `204,489 tok` @ **`1,008.3 tok/s` PASS**.
- **27L Vision `FULL-VRAM` (`1.07 GiB`, `free_after=7.15 GiB`) + DFlash**: `640×480` → `266 soft tok` in **`105.4 ms`**, **`258.17 tok/s`** (`E[τ]=4.56`, `lossless=yes`).
- **Live `bxd serve` 5/5 OpenAI API E2E PASS**: Thinking `490.5 tok/s` (`0%` leak), 2-turn native Tool Calling, Vision Full-VRAM, Grammar JSON Schema, `default_max_tokens=4096`.

<details>
<summary><strong>Full 10-Domain sparkDash EN &amp; KO Breakdown — Gemma 4 31B RTX 5090 32GB</strong></summary>

| Domain (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `--no-relax`) | **Lossless DFlash `NVFP4`** (`E[τ]`) | Pure AR (`M=1`) | Speedup vs AR |
| :--- | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | **`776.32 tok/s`** (`13.42`) | `79.90 tok/s` | **9.7×** |
| **`sparkDash` EN — `code_c1`** | **`545.17 tok/s`** (`9.44`) | `78.48 tok/s` | **6.9×** |
| **`sparkDash` EN — `json_c1` (Free)** | **`378.20 tok/s`** (`6.54`) | `79.06 tok/s` | **4.8×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema, lossless)* | **`324.42 tok/s`** (`6.22`) | `74.30 tok/s` | **4.4×** |
| **`sparkDash` EN — `prose_c1`** | **`229.30 tok/s`** (`3.70`) | `79.65 tok/s` | **2.9×** |
| **`sparkDash-KO` — `structured_c1`** | **`771.24 tok/s`** (`13.42`) | `79.24 tok/s` | **9.7×** |
| **`sparkDash-KO` — `code_c1`** | **`576.35 tok/s`** (`10.20`) | `77.40 tok/s` | **7.4×** |
| **`sparkDash-KO` — `json_c1` (Free)** | **`402.41 tok/s`** (`7.08`) | `77.45 tok/s` | **5.2×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema, lossless)* | **`368.86 tok/s`** (`7.50`) | `73.32 tok/s` | **5.0×** |
| **`sparkDash-KO` — `prose_c1`** | **`150.09 tok/s`** (`2.52`) | `79.06 tok/s` | **1.9×** |

</details>

### 3. RTX 5060 Ti 16GB — Gemma 4 31B `Win16G-DFlash` (`11.95 GiB`) & `Win12G-DFlash` (`10.24 GiB`)

Measured on **`1× NVIDIA GeForce RTX 5060 Ti 16GB`** (`36 SMs`, `180 W`, `448 GB/s` GDDR7, `T=0.0`, `--no-relax`, Best-of-3, `lossless=yes`, `0%` offload).

<p align="center">
  <img src="docs/bench_v0.3.0_gemma4_rtx5060ti_en.png" alt="BlackwellXceed-Dense v0.3.0 Gemma 4 31B RTX 5060 Ti 16GB Benchmark" width="760" />
</p>

- **Lossless DFlash `NVFP4` Peak (`Win16G-DFlash`)**: **`249.41 tok/s`** EN (`9.3×`) · **`261.04 tok/s`** KO (`9.8×`) · **`188.17 tok/s`** KO Code (`7.1×`).
- **Pure Prefill (`Win16G-DFlash`, MXFP8 185T Strip, Best-of-3)**: `4K` **`1,134.8`** · `16K` **`875.5`** · `32K` **`678.4 tok/s`**.
- **Long-Context Needles (`0%` Offload)**: `16K` (+DF `NVFP4`) **`811.3 tok/s` PASS** · `24K` (+DF `VTQ_T3`) **`685.9 tok/s` PASS** · `32K` (Pure AR) **`733.4 tok/s` PASS**.
- **27L Vision `RAM-STREAM` (`153 MiB` VRAM, `free_after=254.7 MiB`) + DFlash**:
  - `640×480` → `266 soft tok` in **`225.0 ms`**, **`93.72 tok/s`** (`E[τ]=4.57`, `lossless=yes`), live `bxd serve` 5/5 E2E PASS (`15.66 GiB` peak).
- **`Win12G-DFlash` (`2.87 bpw`, `10.24 GiB` + DF `VTQ_T3` `573 MiB`)**: EN `structured` **`228.37`** (`E[τ]=11.59`) · `code` **`168.08`** (`8.23`) · `prose` **`78.75 tok/s`** (`3.54`, `lossless=yes`).

<details>
<summary><strong>Full 10-Domain sparkDash EN &amp; KO Breakdown — Gemma 4 31B RTX 5060 Ti 16GB</strong></summary>

| Domain (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `--no-relax`) | **`Win16G-DFlash` + DF `NVFP4`** (`E[τ]`) | Pure AR (`M=1`) | Speedup vs AR |
| :--- | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | **`249.41 tok/s`** (`13.42`) | `26.79 tok/s` | **9.3×** |
| **`sparkDash` EN — `code_c1`** | **`170.61 tok/s`** (`8.79`) | `26.62 tok/s` | **6.4×** |
| **`sparkDash` EN — `json_c1` (Free)** | **`116.46 tok/s`** (`6.22`) | `26.58 tok/s` | **4.4×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema, lossless)* | **`124.32 tok/s`** (`6.89`) | `26.16 tok/s` | **4.8×** |
| **`sparkDash` EN — `prose_c1`** | **`72.57 tok/s`** (`3.49`) | `26.63 tok/s` | **2.7×** |
| **`sparkDash-KO` — `structured_c1`** | **`261.04 tok/s`** (`14.17`) | `26.56 tok/s` | **9.8×** |
| **`sparkDash-KO` — `code_c1`** | **`188.17 tok/s`** (`10.20`) | `26.44 tok/s` | **7.1×** |
| **`sparkDash-KO` — `json_c1` (Free)** | **`127.53 tok/s`** (`6.89`) | `26.44 tok/s` | **4.8×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema, lossless)* | **`128.67 tok/s`** (`7.29`) | `26.03 tok/s` | **4.9×** |
| **`sparkDash-KO` — `prose_c1`** | **`51.77 tok/s`** (`2.50`) | `26.53 tok/s` | **2.0×** |

</details>

---

## Muse-Glimmer-1.5-30B VRAM Ledger & Benchmarks

Headline `Muse-Glimmer-1.5-30B` results on RTX 5090, RTX 5060 Ti 16GB, and DGX Spark (`GB10`, `sm_121a`). Expand any section below for full ledgers, charts, and tables:

- **RTX 5090 32GB (Pure `NVFP4`)**: **`16,610.2 tok/s`** (`2K`) / **`15,842.6 tok/s`** (`4K`) prefill, **`1,034.53 tok/s`** lossless `DFlash-2` (`11.1×`), **`94.36 tok/s`** AR, **`28.34 ms`** 50L Vision.
- **RTX 5060 Ti 16GB (`Win16G` / `Win12G-DFlash`)**: **`3,689.2 tok/s`** (`NVFP4` 4K) / **`1,699.0 tok/s`** (`Win16G` 4K), **`273.97–295.26 tok/s`** lossless `DFlash-2`.
- **DGX Spark 128GB (`GB10` ARM64, Pure `NVFP4`)**: **`3,549.2 tok/s`** (`2K`) / **`2,255.1 tok/s`** (`64K`) prefill, **`172.63 tok/s`** lossless `DFlash-2` (`12.7×`), **`512K+`** co-resident unified memory.

<details>
<summary><strong>1. Muse-Glimmer-1.5-30B VRAM Ledger &amp; Max INT8 KV Capacity (0% Offload)</strong></summary>

`bxd` keeps `embed_tokens` (`0.70 GiB`) in Host RAM (`0.00 GiB` VRAM, `O(1)` lookup) and quantizes target KV (`39` SWA `win=2048` + `13` Global layers) to symmetric **`INT8`**:

- **Target 30B INT8 KV**: `50.8 MiB` fixed SWA + **`6.70 MiB / 1K tokens`** (`4K=78 MiB`, `32K=266 MiB`, `64K=480 MiB`, `128K=0.89 GiB`, `256K=1.75 GiB`).
- **`DFlash-2` Drafter (Fixed KV — `0.00 MiB / 1K` growth)**: All 5 layers are SWA (`50.8 MiB` fixed FP16 KV even at `256K`).
  - Total fixed footprint: **`1.42 GiB`** (`VTQ_T3`) or **`1.83 GiB`** (`NVFP4`).

| GPU / OS Preset | Quantization | Base VRAM (`ctx=4K`) | Max Context (`+ DFlash-2`) | Max Context (`Pure AR`) |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** | Pure `NVFP4` (`4.50 bpw`) | **`16.05 GiB`** *(+DF2)* / `14.23` *(AR)* | **`256K`** *(+ 50L Vision `1.61 GiB` co-resident!)* | **`256K`** (`15.88 / 30.41G`) |
| **DGX Spark 128GB** *(ARM64)* | Pure `NVFP4` (`4.50 bpw`) | **`16.74 GiB`** *(+DF2)* / `14.91` *(AR)* | **`512K+`** (`21.68 / 113.3G` w/ DF2 + 50L Vision!) | **`512K+`** (`19.85 / 113.3G`) |
| **16 GB (Win WDDM)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`100K`** *(DF2 `T3`)* · **`40K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.22G`) |
| **16 GB (Linux)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`208K`** *(DF2 `T3`)* · **`148K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.98G`) |
| **16 GB (Linux)** | Pure `NVFP4` (`4.50 bpw`) | `14.23 GiB` *(AR)* | *(Use `Win16G` for Full-VRAM DF2)* | **`116K`** (`14.96 / 14.98G`) |
| **12 GB (Win / Linux)** | `Win12G` High-Q (`3.22 bpw`) | **`10.06 GiB`** *(AR)* | *(Use `Win12G-DFlash` for DF2)* | **`64K`** Win / **`128K`** Linux |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.94 bpw`) | `9.15` *(AR)* / **`10.57 GiB`** *(+DF2 `T3`)* | **`64K`** Linux *(Win: ~2–4% PCIe stream)* | **`192K`** Win / **`256K`** Linux |

- **Verified `bxd plan` Budgets**: `rtx5090-32g`: `30.41 GiB`; `16g` Win/Linux: `14.22 / 14.98 GiB`; `12g` Win/Linux: `10.46 / 11.08 GiB`.
- **Long-Context Workspace Cap**: For `256K–512K` or co-residency, cap activation workspace with `BXD_MAX_BATCH=1024` (or `512`).

</details>

<details>
<summary><strong>2. RTX 5090 32GB Benchmarks — Muse-Glimmer Pure NVFP4 (Prefill &amp; 10-Domain DFlash-2)</strong></summary>

Measured on **`1× NVIDIA GeForce RTX 5090 32GB`** (`170 SMs`, `600 W`, `1,534 GB/s` GDDR7, `T=0.0`, Best-of-3 excl. warmup, `sparkDash` EN + `sparkDash-KO`).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5090_en.png" alt="BlackwellXceed-Dense RTX 5090 32GB Muse-Glimmer Benchmark" width="760" />
</p>

| Context Length | `bxd` `MODE=1` *(Default Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term)* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`15,044.8 tok/s`** | **`16,610.2 tok/s`** |
| **`4K`** (`4,096`) | **`14,310.3 tok/s`** | **`15,842.6 tok/s`** |
| **`8K`** (`8,192`) | **`13,715.6 tok/s`** | **`15,122.5 tok/s`** |
| **`16K`** (`16,384`) | **`12,867.4 tok/s`** | **`14,059.4 tok/s`** |
| **`32K`** (`32,768`) | **`11,491.7 tok/s`** | **`12,422.7 tok/s`** |
| **`64K`** (`65,536`) | **`9,501.5 tok/s`** | **`10,141.5 tok/s`** |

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

</details>

<details>
<summary><strong>3. RTX 5060 Ti 16GB Benchmarks — Muse-Glimmer 16 GB &amp; 12 GB Tiers</strong></summary>

Measured on **`1× NVIDIA GeForce RTX 5060 Ti 16GB`** (`36 SMs`, `180 W`, `448 GB/s` GDDR7, `T=0.0`, Best-of-3).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5060ti_en.png" alt="BlackwellXceed-Dense RTX 5060 Ti 16GB Muse-Glimmer Benchmark" width="760" />
</p>

| Preset / Quantization | `4K` Prefill | `16K` Prefill | `32K` Prefill | Pure AR (`M=1`) | 50L Vision (`512×512`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Pure `NVFP4` (`MODE=2` All 1-Term)** | **`3,689.2 tok/s`** | **`3,263.5 tok/s`** | **`2,913.7 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **Pure `NVFP4` (`MODE=1` Zero-KLD)** | **`3,285.3 tok/s`** | **`2,935.4 tok/s`** | **`2,642.1 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)** | **`1,699.0 tok/s`** | **`1,612.3 tok/s`** | **`1,529.6 tok/s`** | **`27.16 tok/s`** | **`203.36 ms`** |
| **`Win12G` High-Q (`3.22 bpw`, `10.43 GiB`)** | **`1,634.6 tok/s`** | **`1,549.6 tok/s`** | **`1,473.7 tok/s`** | **`33.80 tok/s`** | **`203.36 ms`** |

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

</details>

<details>
<summary><strong>4. NVIDIA DGX Spark (GB10, sm_121a 128 GB Unified LPDDR5X) Benchmarks — Muse-Glimmer Pure NVFP4</strong></summary>

- **Hardware**: **`1× NVIDIA GB10 (DGX Spark, ARM64 / aarch64)`** (`48 SMs`, `24 MB` L2, `128 GB` Unified LPDDR5X @ `227 GB/s` probed).
- **Protocol**: `T=0.0`, `--no-relax`, Best-of-3, `lossless=yes`, `0%` offload, 100% Pure QAT `NVFP4` (`4.50 bpw`, zero PTQ degradation).

<p align="center">
  <img src="docs/bench_v0.3.0_dgx_spark_en.png" alt="BlackwellXceed-Dense v0.3.0 NVIDIA DGX Spark GB10 Muse-Glimmer Benchmark" width="760" />
</p>

| Context Length | `bxd` `MODE=1` *(Default Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term Peak)* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`3,189.8 tok/s`** | **`3,549.2 tok/s`** |
| **`4K`** (`4,096`) | **`3,091.2 tok/s`** | **`3,423.9 tok/s`** |
| **`16K`** (`16,384`) | **`2,796.3 tok/s`** | **`3,079.7 tok/s`** |
| **`32K`** (`32,768`) | **`2,516.0 tok/s`** | **`2,743.9 tok/s`** |
| **`64K`** (`65,536`) | **`2,102.0 tok/s`** | **`2,255.1 tok/s`** |

- **Pure AR (`M=1`, `--drafter none`)**: **`13.57 tok/s`** across Structured, Code & Prose (`~92%` of physical `227 GB/s` LPDDR5X bandwidth).
- **50L Vision `FULL-VRAM` (`1.61 GiB`) + `DFlash-2 NVFP4`**: `512×512` encode in **`143.73 ms`** (`rms=0.999909`), multimodal generation at **`70.92 tok/s`** (`E[τ]=7.11`, `lossless=yes`).
- **`256K` / `512K` Co-Resident Unified Memory (`0%` Offload)**:
  - `Muse NVFP4 (14.61G) + DFlash-2 NVFP4 (1.83G) + 50L Vision (1.61G)` uses **`20.00 / 113.3 GiB`** at `ctx=256K` (`64K` passkey needle **`2,248.7 tok/s` PASS**).
  - At `ctx=512K`, uses **`21.68 / 113.3 GiB`** (`>91 GiB` free, scaling past **`1M+`** tokens).
- **Live ARM64 `bxd serve` 3/3 OpenAI API E2E PASS**: Native ATEM Tool Calling, Base64 Vision `image_url`, and strict Byte-Trie JSON Schema `response_format`.

| Domain (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `--no-relax`) | Auto Route | **Lossless `DFlash-2 NVFP4`** (`E[τ]`) | Pure AR (`M=1`) | Speedup vs AR |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`172.63 tok/s`** (`15.94`) | `13.57 tok/s` | **12.7×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`155.38 tok/s`** (`14.50`) | `13.57 tok/s` | **11.4×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema, lossless)* | `to=user` | **`89.09 tok/s`** (`8.79`) | `13.57 tok/s` | **6.6×** |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`83.89 tok/s`** (`7.73`) | `13.57 tok/s` | **6.2×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`51.96 tok/s`** (`4.90`) | `13.57 tok/s` | **3.8×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`171.10 tok/s`** (`15.94`) | `13.57 tok/s` | **12.6×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`154.08 tok/s`** (`14.50`) | `13.57 tok/s` | **11.4×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema, lossless)* | `to=user` | **`84.09 tok/s`** (`8.23`) | `13.57 tok/s` | **6.2×** |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`83.30 tok/s`** (`7.73`) | `13.57 tok/s` | **6.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`30.16 tok/s`** (`2.87`) | `13.57 tok/s` | **2.2×** |

</details>

### 5. RTX 5070 Ti 16GB Win16G

Measured with BXD `v0.1.1` on one RTX 5070 Ti (300 W) with Muse Glimmer 1.5 Win16G and the NVFP4 DFlash-2 drafter. Each cell reports the best of three runs after warmup.

| 4K prefill | 16K prefill | 32K prefill | 50L vision encoder (512×512) |
| ---: | ---: | ---: | ---: |
| 3,375.9 tok/s | 3,189.7 tok/s | 2,992.9 tok/s | 56.13 ms |

Decode in tok/s with mean tokens per verification round in parentheses. C1, 4,096 context, INT8 KV, auto routing, T=0, up to 256 tokens. [Method and commands](docs/rtx5070ti-win16g.md)

| sparkDash | AR | M=8 strict | M=16 strict | M=16 relaxed |
| :--- | ---: | ---: | ---: | ---: |
| EN `structured_c1` | 51.93 | 292.54 (7.97) | 505.34 (15.94) | — |
| EN `code_c1` | 52.18 | 248.31 (6.69) | 462.78 (14.50) | 464.23 (14.33) |
| EN `json_c1` | 51.19 | 207.80 (5.54) | 244.44 (7.50) | 275.80 (8.50) |
| EN `json_guided_c1` | 50.03 | 202.48 (5.93) | 230.43 (7.73) | — |
| EN `prose_c1` | 51.55 | 127.93 (3.49) | 134.03 (3.86) | 163.55 (5.10) |
| KO `structured_c1` | 51.25 | 287.98 (7.97) | 498.62 (15.94) | — |
| KO `code_c1` | 51.81 | 247.07 (6.69) | 356.30 (10.88) | 459.99 (14.50) |
| KO `json_c1` | 50.83 | 250.03 (6.71) | 290.57 (9.11) | 279.58 (8.79) |
| KO `json_guided_c1` | 49.61 | 200.65 (5.93) | 239.72 (7.97) | — |
| KO `prose_c1` | 51.09 | 98.64 (2.71) | 107.85 (3.07) | 103.31 (3.19) |
---

## Multimodal Vision (Gemma 4 27L & Muse 50L)

`bxd` bundles zero-dependency C++/CUDA vision towers with automatic VRAM/RAM tiering (`--vision-mode auto|vram|hybrid|stream`):

- **Gemma 4 (`27L`, variable aspect-ratio grid)**: `F16` (`1.07 GiB`) / `MXFP8` (`687 MiB`) / `NVFP4` (`566 MiB`).
- **Muse-Glimmer (`50L` QAT)**: `MXFP8+NVFP4` (`1.61 GiB`).
- **Interfaces**: CLI `--image` and OpenAI `image_url` (`data:image/...;base64,...`).

```bash
# Benchmark Gemma 4 27L Vision encoder
"$BXD" vision-check --mmproj ./out/gemma4-vision-f16.gguf --image sample.png --reps 3

# Run Gemma 4 Vision + Text + DFlash
"$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter ./out/gemma4-31b-dflash-nvfp4.gguf \
  --mmproj ./out/gemma4-vision-f16.gguf \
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
| `BXD_KV_MODE` | `int8` *(default)* / `nvfp4_fwht` / `nvfp4` / `f16` | Default KV cache format when `--kv-*` is omitted (`nvfp4_fwht` cuts KV memory `-44.6%` vs `int8`) |
| `BXD_MAX_SLOTS` | `1`–`128` / `auto` *(default: `1` / `auto`)* | Continuous-batching concurrent slot limit (same as `--parallel`) |
| `BXD_UNLOCK_CONCURRENCY` | `0` *(default)* / `1` | Unlocks default safe concurrency ceiling (`64`) up to `128` (same as `--unlock-concurrency`) |
| `BXD_DEFAULT_MAX_TOKENS` | `1`–`1048576` *(default: `4096`)* | Default `max_tokens` for OpenAI/Anthropic/Ollama APIs and built-in WebUI when omitted |
| `BXD_CACHE_DIR` | directory path | Overrides default `bxd pull` cache (`%LOCALAPPDATA%\bxd\models` on Windows, `~/.cache/bxd/models` on Linux) |
| `BXD_CONFIG` | `.toml` / `.json` path | Default config file for `bxd serve` (CLI flags override env vars, which override config file) |
| `BXD_MODEL` / `BXD_MODELS_DIR` | path / dir / `hf:...` | Default model bundle or Router Mode models directory for `bxd serve` |
| `BXD_HOST` / `BXD_PORT` | addr / `1`–`65535` | Default listen host (`127.0.0.1`) and port (`8080`) for `bxd serve` |
| `BXD_API_KEY` / `BXD_CORS_ORIGIN` | string | Default Bearer/`x-api-key` auth secret and `Access-Control-Allow-Origin` header (`*`) |
| `BXD_CTX` | `auto` / `256`–`4194304` | Default context length for `bxd serve` / `bxd chat` (`auto` sizes up to `32768` within VRAM) |
| `HF_TOKEN` | HuggingFace token | Optional token for gated repos in `bxd pull` (passed via `curl` stdin config, never in argv) |
| `NO_COLOR` | any non-empty value | Disables ANSI color escape codes in `bxd chat` terminal REPL |

---

## License

Apache License 2.0.
