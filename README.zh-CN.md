# BlackwellXceed-Dense (`bxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/tag/v0.4.0"><img src="https://img.shields.io/badge/release-v0.4.0-2563EB.svg" alt="发行版 v0.4.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Blackwell%20sm__120a%20%7C%20sm__121a-0D9488.svg" alt="CUDA Blackwell sm_120a / sm_121a" /></a>
  <a href="#multi-protocol-serving-claude-code--codex-cli--ollama--router-mode"><img src="https://img.shields.io/badge/APIs-OpenAI%20%7C%20Anthropic%20%7C%20Ollama-7C3AED.svg" alt="OpenAI Anthropic Ollama API" /></a>
  <a href="#pre-quantized-models-on-huggingface"><img src="https://img.shields.io/badge/Formats-NVFP4%20%7C%20VTQ%20%7C%2028%20GGUF-F59E0B.svg" alt="量化格式" /></a>
  <a href="#multi-request-continuous-batching-benchmarks-v031--muse-glimmer-15-30b"><img src="https://img.shields.io/badge/Multi--Req%20DFlash--2-10,104.4%20tok%2Fs%20Lossless-059669.svg" alt="多请求 DFlash-2 无损吞吐" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 生态统一收敛（`BlackwellXceed-Dense` · `bxd` (+ unified `vx` alias)）** — 面向 NVIDIA Blackwell（`sm_120a` RTX 50xx / PRO 6000 与 `sm_121a` DGX Spark GB10 ARM64） 由 `CUDAXceed v1.0.0` SSOT 同步生成。
> - 由 **CUDAXceed v1.0.0 SSOT** 精简独立导出（共 `191` 个文件，**零 MoE 冗余**，含 `sm_120a` 与 ARM64 `sm_121a` CI 的独立 `CMakeLists.txt` v1.0.0 + `audit_ptxas_spills.py` 零溢出检查）。
> - 完整保留 Blackwell 优势（第 5 代 `NVFP4` / `W4A4` / `MXFP8` / `VTQ`、Pipeline Parallelism `pp_engine.cu`、`kv_page_pool`、`gguf_writer`、异构多卡非对称切分与 DGX Spark GB10 ARM64 `sm_121a`）。
> - 合入全生态 Dense v1.0.0 升级（**TP=2/TP=4 Extreme Collectives**、**Split-K Flash-Decoding**、`fitq1_tp2_backend.cu`、`lora_adapter`、**Hyper-W3** 策略、RAII `ScopedStreamCapture` 与统一三语 WebUI）。
> - 已通过 Linux GCC 13.3 `-Werror` **4/4 CTest PASS**（0 警告）；正式打标发布 `v1.0.0` 前将完成低显存/高显存 Vast.ai 实机基准测试。
<!-- XCEED_V1_CONVERGENCE_END -->

**BlackwellXceed-Dense (`bxd`)** 是一款专为 **NVIDIA Blackwell**（`sm_120a` 与 `sm_121a`）GPU 打造的原生 C++20/CUDA 推理引擎。

- **目标硬件与异构多 GPU（`v0.4.0`）**：
  - 全面支持消费级 **12 GB / 16 GB Windows WDDM**（`RTX 5070`、`RTX 5060 Ti`、`RTX 5080`）、**32 GB+** 旗舰级（`RTX 5090`、`RTX PRO 6000`）以及 **NVIDIA DGX Spark**（`GB10`，`sm_121a` ARM64 `128 GB` 统一内存）。
  - **异构多 GPU 非对称切分（`--devices 0,1 --tensor-split auto|75,25`）**：支持将不同规格的 GPU 组合运行（例如 `RTX 5090 32GB + RTX 5060 Ti 16GB`），提供按带宽/显存加权的**非对称 TP=2** 或**按显存比例划分的流水线并行（`--pp`）**。
- **零门槛日常可用性与多协议原生服务（`v0.4.0`）**：
  - 一行带 SHA-256 校验的安装脚本、内置 HuggingFace Hub（`bxd pull` / `bxd list` / `bxd rm`）、自动发现同目录 `DFlash` 草稿模型与 `Vision` `mmproj`、`--ctx auto`、`.toml`/`.json` 配置文件以及 **Router Mode**（`--models-dir` 按需显存热切换）。
  - 单进程同端口原生并发提供 **OpenAI**（`/v1/chat/completions`、面向 **Codex CLI** 的 `/v1/responses`）、**Anthropic**（面向 **Claude Code** 零代理直连的 `/v1/messages`）、**Ollama**（`/api/*`）、无外部 CDN 的现代 **韩/英双语 WebUI** 以及支持 CJK 输入的交互式 **`bxd chat`** 终端 REPL。
- **全栈 Blackwell 加速**：
  - 连续批处理（Continuous Batching）+ 分页 Radix 写时复制（CoW）`NVFP4+FWHT` KV 缓存（最高 `c=128`）、`NVFP4`、`VTQ`、`MXFP4`、`MXFP8`、无损 `DFlash`/`DFlash-2` 投机解码以及原生视觉与工具调用（Tool Calling）。
  - 为 **`Meta Muse-Glimmer-1.5-30B`**（RTX 5090 上 `c=128` 无损 **`10,104.4 tok/s`** · DGX Spark 上 **`2,483.8 tok/s`**）和 **`Google Gemma 4 31B Dense`** 提供一流全栈支持。
- **通用稠密 GGUF 模型与零依赖可移植性**：
  - 支持 `Gemma 2/3/4`、`Llama 3/3.1/3.2/3.3/4`、`Qwen 2/2.5/3`、`Mistral`/`Ministral`/`Devstral`/`Codestral`、`Phi-3/4`、`DeepSeek-R1-Distill` 和 `EXAONE`，覆盖**全部 28 种标准 GGML 量化格式**（`Q4_K_M`、`Q5_K_M`、`Q6_K`、`Q8_0`、`IQ4_XS`、`BF16` 等）。
  - 在 **Windows MSVC**、**Linux x86_64** 与 **Linux ARM64（`aarch64`）** 上无外部驱动 API/TMA 依赖。

**快速导航：** [快速开始](#quick-start) · [多协议服务与异构多 GPU](#multi-protocol-serving-claude-code--codex-cli--ollama--router-mode) · [预量化模型](#pre-quantized-models-on-huggingface) · [核心架构亮点](#key-architecture-highlights) · [多请求基准测试（`v0.3.1`）](#multi-request-continuous-batching-benchmarks-v031--muse-glimmer-15-30b) · [Gemma 4 31B 基准测试（`v0.3.0`）](#gemma-4-31b-dense-benchmarks-v030) · [Muse-Glimmer 与 DGX Spark 基准测试](#muse-glimmer-15-30b-vram-ledger--benchmarks) · [多模态视觉](#multimodal-vision-gemma-4-27l--muse-50l)

---

<a id="quick-start"></a>
## 快速开始

### 1. 一行校验安装（`v0.4.0`）、直接下载二进制或源码编译

#### 一行安装脚本（自动检测 `sm_120a` / DGX Spark `sm_121a` 并校验 `SHA256SUMS.txt`）

```bash
# Linux (x86_64 RTX 50xx/PRO 6000 & ARM64 DGX Spark GB10)
curl -fsSL https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed-Dense/main/scripts/install.sh | bash
```

```powershell
# Windows x64 (PowerShell — installs to %LOCALAPPDATA%\BlackwellXceed and adds to User PATH)
irm https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed-Dense/main/scripts/install.ps1 | iex
```

#### 零门槛拉取、对话与启动服务（自动发现 DFlash + Vision + `--ctx auto`）

```bash
# Pull a pre-quantized Blackwell bundle directly from HuggingFace (with SHA-256 verification)
bxd pull hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ
bxd list

# Launch interactive terminal chat or multi-protocol server directly from the cached HF repo or any local folder
# (automatically discovers sibling DFlash drafter + Vision mmproj and picks safe --ctx auto!)
bxd chat hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ
bxd serve hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ --port 8080
```

#### 手动下载二进制文件（`v0.4.0`）或从源码编译

#### Linux（`x86_64`，RTX 50xx / PRO 6000 `sm_120a`，CUDA 12.8+，GCC 13）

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

#### NVIDIA DGX Spark（`aarch64` / ARM64，GB10 `sm_121a` 128 GB 统一内存，CUDA 12.9+）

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

#### Windows（`x64`，RTX 50xx `sm_120a`，MSVC + CUDA 12.8+，PowerShell）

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

### 2. 转换与准备模型

#### A. Google Gemma 4 31B Dense（`v0.3.0` — 预量化 16G/12G 整合包或纯 `NVFP4` 转换）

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

#### B. Meta Muse-Glimmer-1.5-30B（预量化 16G/12G 整合包或 28 秒 CPU 重打包）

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

### 3. 运行推理、预填充基准测试与 OpenAI 服务

> 在 Windows 上，请将 `"$BXD"` 替换为 `.\bxd.exe`（预编译二进制）或 `.\build-cuda\Release\bxd.exe`（源码编译产物）。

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

<a id="multi-protocol-serving-claude-code--codex-cli--ollama--router-mode"></a>
### 4. 多协议服务（Claude Code · Codex CLI · Ollama · Router Mode）与异构多 GPU

单个 `bxd serve` 进程可在同一端口上同时提供 **OpenAI**、**Anthropic** 和 **Ollama** 协议，在 `http://127.0.0.1:8080/` 提供无外部 CDN 的韩/英双语 WebUI，并支持即时 `/health` 就绪探测（加载期间返回 `503 {"status":"loading"}` → 就绪后返回 `200 {"status":"ok"}`）：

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

<a id="pre-quantized-models-on-huggingface"></a>
## HuggingFace 预量化模型

- **12 GB / 16 GB 消费级 `NVFP4+VTQ` 整合包**：已在 HuggingFace 上为 **Google Gemma 4 31B Dense（`v0.3.0`）** 和 **Meta Muse-Glimmer 1.5 30B** 提供预转换版本。
  - 每个整合包均包含主模型 GGUF、`DFlash`/`DFlash-2` 草稿模型以及视觉 `mmproj`。
- **32 GB+ / DGX Spark `Pure NVFP4` 权重检查点**：可使用 `tools/blackwell/` 在 CPU 上约 30 秒直接从 HuggingFace 转换。
  - 来源：`nvidia/Gemma-4-31B-IT-NVFP4` + `z-lab/gemma-4-31B-it-DFlash`，或 `meta-models/Muse-Glimmer-1.5-30B-NVFP4`。

| 目标 GPU 档位 | 权重量化方案 | 来源 / HuggingFace 仓库 | 主模型体积 | 备注 |
| :--- | :--- | :--- | ---: | :--- |
| **Gemma 4 31B — RTX 5090 32GB / Spark** *(24GB+)* | **Pure `NVFP4`** (`4.50 bpw`) | 转换 [`nvidia/Gemma-4-31B-IT-NVFP4`](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4)（`--preset nvfp4`） | **`16.10 GiB`** | ModelOpt `NVFP4` 逐位拷贝 + BF16 Attn/Embd → `NVFP4`；无损 **`776.3 tok/s`**，**`256K`** 全显存 |
| **Gemma 4 31B — 16 GB 消费级** *(Win WDDM / Linux)* ⭐ | **`Win16G-DFlash`** (`NVFP4+VTQ`, `3.34 bpw`) | [`karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) | **`11.95 GiB`** | 16GB 下 0% 卸载（含 DFlash `825`/`573 MiB` + 27L Vision `1.07 GiB`）；**`261.0 tok/s`** |
| **Gemma 4 31B — 12 GB / 16 GB 64K** *(Win / Linux)* | **`Win12G-DFlash`** (`NVFP4+VTQ`, `2.87 bpw`) | [`karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | **`10.24 GiB`** | 包含 DFlash `VTQ_T3`（`573 MiB`）+ 27L Vision `F16`（`1.07 GiB`）；**`228.4 tok/s`** |
| **Muse 30B — RTX 5090 32GB / DGX Spark** *(24GB+)* | **Pure `NVFP4`** (`4.50 bpw`) | CPU 重打包 [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)（约 28 秒） | **`14.61 GiB`** | 100% 逐位无损 Meta QAT；**`1,034.5 tok/s`**（5090）· **`172.6 tok/s`**（Spark） |
| **Muse 30B — RTX 5060 Ti / 5080 16GB** *(Win WDDM)* ⭐ | **`Win16G`** (`NVFP4+VTQ`, `3.85 bpw`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | NVFP4 Attn/Head + `VTQ_T3P5` FFN（`18.93 dB`）；含 DF2 为 **`13.94 GiB`** |
| **Muse 30B — RTX 5070 12GB** *(Win WDDM / Linux)* | **`Win12G` 与 `Win12G-DFlash`** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | `3.22 bpw` AR（`33.8 tok/s`）与 `2.94 bpw` +DF2 `VTQ_T3`（`10.57 GiB`） |
| **Muse 30B — 16 GB 无审查版** *(Win WDDM)* | **`Win16G` Uncensored** (`NVFP4+VTQ`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.50 GiB`** | 源自 [`OpenUncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored)（经 [`melkorvp`](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4)）；`o_proj 1.00%` + DF2 + 50L Vision |
| **Muse 30B — 12 GB 无审查版** *(Win WDDM / Linux)* | **`Win12G` Uncensored** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.44` / `9.54 GiB`** | 同一无审查基座（`KL=0.017`，MMLU `87.7%`）；含 DF2 `VTQ_T3` *（5090：重打包 `melkorvp --preset nvfp4`）* |

### 多模型稠密 `NVFP4` 与 `NVFP4+VTQ` 套件（官方原版与无审查版）

- **配套资产**：以下每个仓库均包含原生 Blackwell **`NVFP4` `DFlash` / `Companion`** 投机解码草稿模型与 `SHA256SUMS.txt`。
- **`Llama-3.3-70B` 离群值吸收**：在 `tools/blackwell/convert_hf_dense_blackwell.py` 中启用了 **Constant-RMS Norm Absorption**（恒定 RMS 归一化吸收）。
  - 通过量化前 FP32 等价变换折叠 `37.48×` 归一化前离群值，同时跳过预量化 ModelOpt NVFP4 拷贝路径。
- **单卡 32 GB RTX 5090 全显存运行**：可在 **100% 全显存**下运行 **70.6B `Win32G-NVFP4-VTQ`（`27.95 GiB`，`--preset nvfp4 --ffn-type VTQ_T3`）+ `Llama-3.2-1B`（`671 MiB`）**。

| 模型家族 | 变体 | HuggingFace 仓库 | 量化档位与配套草稿模型 | 目标 Blackwell GPU 档位 |
| :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | 官方原版 | [`karwin7664/BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | Pure `NVFP4` **`6.25 GiB`** + `DFlash NVFP4` `390 MiB` | **1× RTX 5070 12GB / 5060 Ti 16GB / 5080 / 5090**（100% 全显存 + DFlash） |
| **Gemma 4 12B** | 无审查版（Heretic） | [`karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | Pure `NVFP4` **`6.25 GiB`** + `DFlash NVFP4` `390 MiB` | **1× RTX 5070 12GB / 5060 Ti 16GB / 5080 / 5090**（100% 全显存 + DFlash） |
| **Gemma 4 31B** | 官方原版 | [`karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | Pure `NVFP4` `16.10 GiB` · `Win16G` `13.98 GiB` + `DFlash NVFP4` `824 MiB` / `VTQ` `756 MiB` | **RTX 5090 32GB / DGX Spark**（`NVFP4`）与 **RTX 5060 Ti / 5080 16GB**（`Win16G`） |
| **Gemma 4 31B** | 无审查版（Heretic） | [`karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `16.10 GiB` · `Win16G` `13.98 GiB` + `DFlash NVFP4` `824 MiB` / `VTQ` `756 MiB` | **RTX 5090 32GB / DGX Spark**（`NVFP4`）与 **RTX 5060 Ti / 5080 16GB**（`Win16G`） |
| **Qwen3-32B** | 官方原版 | [`karwin7664/BX-Qwen3-32B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) | Pure `NVFP4` `17.17 GiB` · `Win16G` **`13.14 GiB`** + `DFlash NVFP4` `1.35 GiB` + `0.6B` `326 MiB` | **RTX 5090 32GB**（`NVFP4`）与 **RTX 5060 Ti / 5080 16GB** 全显存（`Win16G`） |
| **Qwen3-32B** | 无审查版（Abliterated） | [`karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `17.17 GiB` · `Win16G` **`13.14 GiB`** + `DFlash NVFP4` `1.35 GiB` + `0.6B` `326 MiB` | **RTX 5090 32GB**（`NVFP4`）与 **RTX 5060 Ti / 5080 16GB** 全显存（`Win16G`） |
| **Llama-3.3-70B** | 官方原版 | [`karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) | Pure `NVFP4` `36.97 GiB` · **`Win32G`** **`27.95 GiB`** + `Llama-3.2-1B NVFP4` `671 MiB` | **1× RTX 5090 32GB** 100% 全显存（`Win32G`）· **RTX PRO 6000 96GB / DGX Spark**（`NVFP4`） |
| **Llama-3.3-70B** | 无审查版（Abliterated） | [`karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `36.97 GiB` · **`Win32G`** **`27.95 GiB`** + `Llama-3.2-1B NVFP4` `671 MiB` | **1× RTX 5090 32GB** 100% 全显存（`Win32G`）· **RTX PRO 6000 96GB / DGX Spark**（`NVFP4`） |

---

<a id="key-architecture-highlights"></a>
## 核心架构亮点

### 1. 零门槛易用套件、多协议服务与异构多 GPU（`v0.4.0`）

- **内置模型仓库与整合包自动发现**：
  - `bxd pull` / `bxd list` / `bxd rm` 管理本地缓存的 HuggingFace GGUF 整合包，采用 argv 安全的 `curl`、通过标准输入传递 `HF_TOKEN` 鉴权（绝不暴露在进程命令行参数中）以及纯 C++20 FIPS 180-4 SHA-256 校验。
  - 位置参数路径（`bxd serve ./dir`、`bxd chat hf:org/repo`）会自动发现同目录的 `DFlash` 草稿模型与 `Vision` `mmproj`（可通过 `--no-drafter` / `--no-vision` 禁用），默认启用显存安全的 `--ctx auto`，支持 `.toml`/`.json` `--config` 配置文件与 `BXD_*` 环境变量，对未知参数提供 Levenshtein 拼写纠错建议，并在草稿模型显存吃紧时优雅回退至零显存占用后缀草稿器（suffix drafter）。
- **原生多协议服务（零代理）**：
  - **Anthropic Messages API**：支持 `/v1/messages`（流式 SSE `message_start`/`content_block_*`/`message_delta`/`message_stop`、`thinking` 思考块、`tool_use`/`tool_result`、Base64 视觉输入）+ `/v1/messages/count_tokens` + `x-api-key` 鉴权，实现 **Claude Code** 零代理直连。
  - **OpenAI Responses API**：支持 `/v1/responses` + `GET/DELETE /v1/responses/{id}`，内置有界 256 条 `previous_response_id` 状态存储、`reasoning: {effort}`、`function_call`/`function_call_output` 及流式 SSE，全面适配 **Codex CLI**。
  - **Ollama 兼容 API**：支持 `/api/tags`、`/api/ps`、`/api/version`、`/api/show`、`/api/chat` 与 `/api/generate`（NDJSON 流式传输）。
  - **运维能力与 Router Mode**：启动即绑定监听套接字并提供 `/health 503 {"status":"loading"}` → `200 {"status":"ok"}`、`/props`、可配置 `--cors-origin`、`--models-dir` 按需清空显存并热切换模型（`/v1/models/load`、`/v1/models/unload`）、动态 `max_concurrent_clients = max(128, slots*2)` 以及 `<= 1s` 的 `Ctrl+C` 优雅关机。
- **现代零 CDN 韩/英双语 WebUI 与 CJK 安全的 `bxd chat` 终端 REPL**：
  - 单文件内置暗/亮双主题 WebUI，支持韩/英国际化、韩文/CJK 输入法回车防护、多会话侧边栏（`localStorage` + `.md`/`.json` 导出）、Markdown 渲染与代码一键复制、可折叠思考耗时面板、停止/重新生成/编辑、拖拽及 `Ctrl+V` 视觉图片上传以及 Router Mode 模型切换器。
  - `bxd chat` 新增 Windows `ReadConsoleW` UTF-8 CJK 输入支持、单轮 `Ctrl+C` 中断生成而不丢失聊天历史、多行 `\` / `"""` 输入、滚动上下文裁剪，以及完整的 `/temp` `/top-p` `/top-k` `/min-p` `/repeat-penalty` `/max-tokens` `/thinking` `/retry` `/undo` `/save` `/load` `/image` `/context` `/stats` 命令集。
- **异构多 GPU 非对称切分（`--devices 0,1 --tensor-split auto|75,25`）**：
  - **非对称 TP=2**：根据实时 GPU 带宽与空闲显存（或显式 `--tensor-split 75,25`）在异构 GPU（如 `RTX 5090 32GB + RTX 5060 Ti 16GB`）间自动加权切分 KV 头组、FFN 宽度（按 `ffn_align` 对齐）与词表分片（按 8 对齐），在保持严格整数 GQA 头分组的同时彻底消除小显存/低带宽卡造成的 50:50 短板瓶颈。
  - **显存比例流水线并行（`--pp`）**：按各 GPU 空闲显存比例（或显式 `--tensor-split`）依据累计权重字节数划分 Transformer 层。

### 2. 连续批处理、分页 Radix CoW KV 与 `NVFP4+FWHT`（`v0.3.1`）

- **64-Token 分页写时复制 Radix KV 池（`KvPagePool`）**：
  - 通过零拷贝页面引用、混合 SWA 子切片快照、LRU 驱逐与原子预检分配回滚，在并发槽位间动态共享相同的提示词/系统前缀。
  - 将共享前缀 TTFT 降低 **`2.44×`**（RTX 5090）、**`6.34×`**（DGX Spark）与 **`3.12×`**（RTX 5060 Ti），且实现 `0` 次 KV 驱逐。
- **`NVFP4+FWHT` KV 缓存（`--kv-nvfp4`，`0.5625 B/elem`）**：
  - 经快速 Walsh-Hadamard 旋转的 16 元素分块 `E2M1×2 + UE4M3` KV 缓存，相比 `INT8` 减少 **`-44.6%`** KV 显存占用。
  - 在单张 32 GB RTX 5090 上以 100% 全显存容纳 `c=128 ctx=64K`（`6.55 GiB` KV，总计 `27.86 / 30.61 GiB`），并在消费级 16 GB GPU 上解锁多请求 `c=8`/`c=16`。
- **可变显存自适应并发（`--parallel auto` / `--unlock-concurrency`）**：
  - 在检测到的 GPU/OS 显存预算内自动估算 `0%` 卸载的最大安全并发槽位数（`1..64`），并可通过 `--unlock-concurrency`（`BXD_UNLOCK_CONCURRENCY=1`）解锁至最高 **`c=128`**。
- **单遍批处理 `DFlash-2` SpecTree 与 GPU 原生验证**：
  - 将全部活跃槽位打包至单次 Blackwell `W4A4` Tensor Core 通道（`M <= 2048`），直接在 GPU 上完成 `T=0.0` 与 `T>0` 的 SpecInfer 树验证（`k_specinfer_verify_sample_gpu`，零主机端 logits 传输），并通过 `k_topk_single_row_exact` 将 `DFlash-2` TopK 选择提速 **`9.4×`**（`2.25 ms -> 0.24 ms`）。
- **消费级 16 GB 实时显存守护与完整 OpenAI 服务栈**：
  - 结合实时 `cudaMemGetInfo` 与 Windows WDDM NVML 余量限制预填充 `max_batch`（在 RTX 5060 Ti `Win16G`/`Win12G-DFlash` 上将显存稳定维持在 **`96.0%–96.4%`** 且实现 `0` OOM）。
  - 补齐 HTTP/1.1 Keep-Alive、`/v1/embeddings`、`/tokenize`、`/detokenize`、`/slots`、`/metrics`、`n > 1`、`logprobs`、流式断连自动取消、多 GPU TP=2 / PP、分片 GGUF 与 LoRA 适配器。

### 3. Gemma 4 31B 全栈支持与 L2 自适应 Blackwell 内核（`v0.3.0`）

- **原生 Gemma 4 混合注意力（`50L SWA1024 d=256` + `10L Global d=512 K==V`）**：
  - 面向 `d=256` 与 `d=512` 的完整 `sm_120a` FlashPrefill 与 INT8-KV FlashDecode 内核（支持 `k_eq_v` 共享 `W_k`、仅 K 部分 RoPE 与 `v_norm`）。
  - 原生支持 `per_layer_scale`、`GeGLU` 激活以及绑定的 `embed_tokens`/`lm_head`。
- **L2 自适应按头分组 FlashPrefill 网格**：
  - 启动时查询 `cudaDevAttrL2CacheSize`（RTX 5090 为 `96 MB`，RTX 5060 Ti 为 `32 MB`）。
  - 当 KV 位于 L2 容量内时采用因果波次均衡的 `grid(n_head_kv, n_q_tiles)`；当 KV 超出 L2 时切换为 `grid(n_q_tiles, n_head_kv)`，使每个 SM 波次固定驻留单个 KV 头。
  - 在 RTX 5090 `32K` 上带来 **`+8.0%`** 提速，达成 `4K` **`10,026 tok/s`** 与 `32K` **`4,899 tok/s`**。
- **`STS.128 + LDS.64 + LDSM.x4` Blackwell 解码**：在 `NVFP4`、`VTQ` 与 `FITQ` 解码 GEMV 中实现合并共享内存反量化。
- **原生 Gemma 4 思考链、工具调用与 27L 视觉**：
  - 精确提取 `<|think|>` 推理段（SSE 与非流式均实现 `0%` 泄漏），原生支持 `<|call:fn{...}<call|>` / `<|response:` 多轮 OpenAI/MCP 工具调用。
  - 原生 27 层 `gemma4_vision` 编码器（支持 `F16`、`MXFP8` 或 `NVFP4`），具备自动 `FULL-VRAM` / `RAM-STREAM` 分层调度。

### 4. 纯 QAT `NVFP4` 与硬件自适应 W4A4 预填充

- **纯 `NVFP4`（`4.50 bpw`，`NVFP4-SP`）**：
  - 逐位无损复制预量化的 Meta QAT / NVIDIA ModelOpt `NVFP4` 权重（`weight` + `UE4M3` 缩放因子 + `scale2`）。
  - 将 ModelOpt 检查点中未量化的 BF16 注意力/共享张量直接量化为 `NVFP4`。
- **实时按 SKU 微调优器（Micro-Autotuner）**：
  - 查询 `(SM 数量, L2, 最大 SMEM)` 并在第 0 层执行一次性约 3 ms 自动调优。
  - 自动在**紧凑 2-CTA/SM**（`128×128` 1-Term / `64×128` 2-Term）与**大型 1-CTA/SM 3 级流水环**（`128×256` 1-Term / `128×128` 2-Term，512 线程）之间择优。
- **访存与算子融合流水线**：
  - L1 缓存 B（`cp.async.ca`）+ L1 旁路 A（`cp.async.cg`）以及转置 16B 合并的 `a_scales`。
  - 单遍 `48 KiB` SMEM `SwiGLU/GeGLU+Quant` 融合以及全速率 `f16_f16` FlashPrefill。
  - **`BXD_W4A4_MODE=1`（默认零 KLD）**：2-Term 残差 NVFP4 注意力 + 1-Term NVFP4 MLP。
  - **`BXD_W4A4_MODE=2`（全 1-Term）**：峰值预填充吞吐（RTX 5090 上 Muse `2K` 达 `16,610 tok/s`，Gemma 4 `4K` 达 `10,026 tok/s`）。

### 5. `DFlash` / `DFlash-2` 投机解码与引擎优化

- **CUDA Graph SpecTree（`B=16`）与严格无损默认设置（`relax=0.0`）**：
  - 批大小无关验证（`spec_mm=0/16`）、Byte-Trie JSON Schema 语法约束以及自动领域路由（`--reasoning-effort auto`）。
- **全 SWA DFlash 尾部仅预填充摄入（`TAIL`，`v0.3.0`）**：
  - 针对全 SWA 草稿模型（如 Muse-Glimmer `DFlash-2`），跳过 `prompt_len - swa_ring_cap` 之前的特征提取与摄入（长上下文预填充提速 `+12–28%`）。
  - 追踪 `min_valid_pos` 以确保前缀缓存回滚绝对安全。
- **零卸载缓冲区共享（`SHARE`，`v0.3.0`）**：在 `0%` CPU/DMA 卸载前提下将 `d_ffn_accum` 复用至 `d_proj_tmp`，在 `max_batch=4096` 时节省 **`84–104 MiB`** 显存。
- **CUDA 12/13 运行时 ABI 防护与服务体验改进（`v0.3.0`）**：
  - CMake 将 `CUDA::cudart_static` 锁定至当前活动工具包的规范 `libcudart_static.a`。
  - ABI 免疫的 `cudaDeviceGetAttribute` 探测可避免在 CUDA 12/13 混装主机上误判统一内存。
  - 错峰分配 Vision 4K 瞬态像素/暂存缓冲区（峰值降低 `-45–96 MiB`），并在启动时记录解析后的 `max_batch`。
  - 将 OpenAI/Playground 默认 `max_tokens` 提升至 **`4096`**（`BXD_DEFAULT_MAX_TOKENS`）。

### 6. 通用稠密 GGUF 与 NVIDIA DGX Spark（`GB10`，`sm_121a`）统一内存优化

- **全部 28 种标准 GGML 量化格式**：
  - 直接在 Blackwell GPU 上执行（`k_ggml_gemv_sm120` 解码 + cuBLAS / `k_f16_tc_sm120` Tensor Core 预填充），并提供 CPU 参考实现。
  - 支持 `F32`、`F16`、`BF16`、`Q4_0`–`Q8_K`、`IQ1_S`–`IQ4_XS`、`TQ1_0/2_0` 以及混合量化 GGUF（`Q4_K_M`、`Q5_K_M`、`Q3_K_M`）。
- **通用稠密 Transformer 架构**：
  - 原生 GGUF 加载支持 `Muse-Glimmer`、`Gemma 2/3/4`、`Llama 3/3.1/3.2/3.3/4`、`Qwen 2/2.5/3`、`Mistral`/`Ministral`/`Devstral`/`Codestral`。
  - 同时支持 `Phi-3/4`（融合 `attn_qkv`/`ffn_up`）、`DeepSeek-R1-Distill` 与 `EXAONE`（`Linear`/`Llama-3`/`YaRN` RoPE，`head_dim <= 512`）。
- **DGX Spark（`GB10`，`sm_121a` ARM64，128 GB LPDDR5X）统一内存架构优化（`v0.3.0`）**：
  - **单次读取 `M = 17..32`（`NP = 4`）`NVFP4-SP` 与自适应 `M = 16/32` SpecTree**：
    - 在单次 LPDDR5X 权重流读取中评估最多 32 个投机树节点（`M6/16/32 diff = 0.0e+00`）。
    - 在分支型散文（Prose）和长语法跳转前推链上解锁 `M = 32`，而在完整 15-token 线性链上保持 `M = 16`（`NP = 2`）。
    - 英文（EN）收益：Code **`+20.9%`**（`155.4 tok/s`）、自由 JSON **`+5.4%`**（`83.9 tok/s`）、Prose **`+4.1%`**（`52.0 tok/s`）。
    - 韩文（KO）收益：Code **`+14.7%`**（`154.1 tok/s`）、Schema JSON **`+8.0%`**（`84.1 tok/s`）。
  - **零拷贝映射 GPU Token 嵌入查表（`k_gather_dequant_nvfp4_embd_f32`）**：
    - 将 `embed_tokens` 映射至 `sm_121a` 地址空间（`cudaHostRegisterMapped`），并在 Target 与 DFlash CUDA Graph 内部融合 `NVFP4` 反量化与输入 RMSNorm。
    - 消除 CPU 查表/H2D/自旋等待开销（短提示词 TTFT 提升 **`+9.3%`**）。
  - **24 MB L2 自适应预填充切块（`< 24K` 时 `1024` / `>= 24K` 时 `2048`）**：
    - 在 `< 24K` 时使激活值保持在 GB10 的 `24 MB` L2 热区内：`2K` 达 **`3,549.2 tok/s`**（`+10.1%`）、`4K` 达 **`3,423.9 tok/s`**（`+8.5%`）、`16K` 达 **`3,079.7 tok/s`**（`+6.1%`）。
    - 在 `>= 24K` 时扩大至 `2048` 以将全局 KV 的 LPDDR5X 扫描次数减半：`32K` 达 **`2,743.9 tok/s`**，`64K` 达 **`2,255.1 tok/s`**。

---

<a id="multi-request-continuous-batching-benchmarks-v031--muse-glimmer-15-30b"></a>
## 多请求连续批处理基准测试（`v0.3.1` — Muse-Glimmer 1.5 30B）

所有多请求实测均采用标准 `sparkDash` EN + `sparkDash-KO` 测试集（`--no-relax` 100% 无损投机验证，区分 `T=0.0` 与 `T=0.7`，`NVFP4+FWHT` KV，`0%` CPU/PCIe 卸载，`0` 次 KV 驱逐）。包含 **`RTX 5060 Ti 16GB`**（`Win16G` `c=1..8` 与 `Win12G-DFlash` `c=1..16`，`96.0%–96.4%` 显存占用、`0` OOM 且 `c=1` 零回退）在内的完整版本化基准档案请参阅 **[`docs/benchmarks_v0.3.1.md`](docs/benchmarks_v0.3.1.md)**。

### 1. RTX 5090 32GB — 多请求并发扩展（`c=128` 无损 **`10,104.4 tok/s`**）

实测环境：**`1× NVIDIA GeForce RTX 5090 32GB`**（`sm_120a`，公版默认 `575W` FE，`170 SMs`，`3090 MHz`，`Muse-Glimmer 1.5 30B` Pure `NVFP4` + `DFlash-2 NVFP4`，`NVFP4+FWHT` KV，`0%` 卸载）。

<p align="center">
  <img src="docs/bench_v0.3.1_multireq_rtx5090_en.png" alt="BlackwellXceed-Dense v0.3.1 RTX 5090 32GB 多请求基准测试" width="760" />
</p>

- **全显存 KV 容量（`NVFP4+FWHT`，`0` 次驱逐）**：
  - `c=64 ctx=32K`：**`21.30 / 30.61 GiB`**（KV 占 `2.64 GiB`，剩余 `9.31 GiB`）。
  - `c=128 ctx=64K`：**`27.86 / 30.61 GiB`**（KV 占 `6.55 GiB`，剩余 `2.75 GiB`）。
- **在线 `bxd serve --parallel auto --kv-nvfp4`（含 50L Vision 流式）**：
  - 并发 HTTP/1.1 SSE Code：**`2,738.5 tok/s`**（`c=16`，`TTFT 108.0 ms`；`T=0.7`：`2,425.4`）、**`3,495.6 tok/s`**（`c=32`，`135.7 ms`）、**`4,686.5 tok/s`**（`c=64`，`261.8 ms`）。
- **共享前缀 Radix CoW（`16` 客户端）**：冷启动 `352.4 ms` → 热缓存 **`144.6 ms`**（**`2.44×` TTFT 加速**，已缓存 `94,656` 个 token）。

| 并发度（`T=0.0`，`--no-relax`，无损） | 模式 | Structured（`per_slot`，`E[τ]`） | Code（`per_slot`，`E[τ]`） | Prose（`per_slot`，`E[τ]`） | Pure AR（`--drafter none`） |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`c = 1`** | `M1` | **`1,006.3`** (`1,006.3`, `15.94`) | **`928.6`** (`928.6`, `14.50`) | **`306.0`** (`306.0`, `4.81`) | `93.0` |
| **`c = 16`** *(KO: `2,617.0` Code / `1,332.4` Prose)* | `M1` | **`6,580.9`** (`411.3`, `15.94`) | **`2,847.8`** (`178.0`, `8.15`) | **`1,916.8`** (`119.8`, `3.56`) | `1,176.7` |
| **`c = 32`** | `M1` | **`7,843.1`** (`245.1`, `15.94`) | **`4,036.8`** (`126.2`, `7.43`) | **`2,920.4`** (`91.3`, `3.40`) | `1,860.3` |
| **`c = 64`** *(`INT8` KV: `8,688.8 / 5,261.0 / 4,033.4`)* | `M1` | **`8,580.0`** (`134.1`, `15.94`) | **`4,855.2`** (`75.9`, `6.97`) | **`4,078.0`** (`63.7`, `3.27`) | `3,281.2` |
| **`c = 64` (`MODE=2`)** | `M2` | **`9,517.1`** (`148.7`, `15.94`) | **`5,136.3`** (`80.3`, `7.11`) | **`4,109.3`** (`64.2`, `3.21`) | `3,281.2` |
| **`c = 128` (`ctx=64K`, `T=0.7`: `8,923.9 / 5,453.5 / 4,481.1`)** | `M1` | **`9,010.2`** (`70.4`, `15.00`) | **`5,777.5`** (`45.1`, `6.89`) | **`4,741.3`** (`37.0`, `3.12`) | `5,038.0` |
| **`c = 128` (`ctx=64K, MODE=2`)** | `M2` | **`10,104.4`** (`78.9`, `15.00`) | **`6,291.3`** (`49.2`, `6.85`) | **`5,156.9`** (`40.3`, `3.09`) | `5,038.0` |

### 2. NVIDIA DGX Spark（`GB10`，`sm_121a` ARM64，128 GB 统一内存）— 多请求并发扩展（无损 **`2,483.8 tok/s`**）

实测环境：**`1× NVIDIA GB10 (DGX Spark P4242, ARM64 / aarch64)`**（`sm_121a`，`48 SMs`，`2,535 MHz`，`128 GB` 统一 LPDDR5X，`Muse-Glimmer 1.5 30B` Pure `NVFP4` + `DFlash-2 NVFP4`，`NVFP4+FWHT` KV，`0%` 卸载）。

<p align="center">
  <img src="docs/bench_v0.3.1_multireq_dgx_spark_en.png" alt="BlackwellXceed-Dense v0.3.1 NVIDIA DGX Spark GB10 多请求基准测试" width="760" />
</p>

- **128 GB 统一内存 KV 余量（`0` 次驱逐）**：
  - `c=64 ctx=64K`：**`22.12 GiB`** · `c=128 ctx=64K`：**`28.56 GiB`**（在 `113+ GiB` 可用统一 LPDDR5X 中仍剩余 **`>84 GiB`** — 可平滑扩展超越 `c=128` 与 `512K+` KV）。
- **纯预填充（`NVFP4+FWHT`，3 次取最佳）**：
  - `MODE=1`：`4K` **`3,319.1`** · `16K` **`3,033.1`** · `32K` **`2,711.1 tok/s`**。
  - `MODE=2`：`4K` **`3,457.5`** · `16K` **`3,137.6`** · `32K` **`2,818.2 tok/s`**。
- **在线 `bxd serve --parallel auto --kv-nvfp4`（含 50L Vision `FULL-VRAM`，`ctx=64K`）**：
  - 并发 SSE Code：**`617.5 tok/s`**（`c=16`，`TTFT 337.4 ms`；`T=0.7`：`617.4`）、**`954.1 tok/s`**（`c=32`，`725.8 ms`）、**`1,365.0 tok/s`**（`c=64`，`946.3 ms`）。
- **共享前缀 Radix CoW（`16` 客户端）**：冷启动 `1,113.0 ms` → 热缓存 **`175.5 ms`**（**`6.34×` TTFT 加速**，已缓存 `106,112` 个 token）。

| 并发度（`T=0.0`，`--no-relax`，无损） | 模式 | Structured（`per_slot`，`E[τ]`） | Code（`per_slot`，`E[τ]`） | Prose（`per_slot`，`E[τ]`） | Pure AR（`--drafter none`） |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`c = 1`** *(KO: `172.8` / `127.0` / `33.9`)* | `M1` | **`173.2`** (`173.2`, `15.94`) | **`156.3`** (`156.3`, `14.50`) | **`48.4`** (`48.4`, `4.55`) | `13.6` |
| **`c = 16`** *(KO: `665.8` Code / `301.4` Prose)* | `M1` | **`1,651.0`** (`103.2`, `15.94`) | **`691.6`** (`43.2`, `8.67`) | **`465.2`** (`29.1`, `3.89`) | `199.0` |
| **`c = 32`** | `M1` | **`2,197.3`** (`68.7`, `15.94`) | **`981.6`** (`30.7`, `8.22`) | **`784.4`** (`24.5`, `3.61`) | `362.8` |
| **`c = 64`** *(`INT8` KV: `2,264.6 / 1,370.9 / 1,088.9`)* | `M1` | **`2,253.8`** (`35.2`, `15.94`) | **`1,297.2`** (`20.3`, `7.20`) | **`1,091.0`** (`17.1`, `3.30`) | `593.4` |
| **`c = 64` (`MODE=2`)** | `M2` | **`2,483.8`** (`38.8`, `15.94`) | **`1,523.3`** (`23.8`, `7.80`) | **`1,129.1`** (`17.6`, `3.32`) | `593.4` |
| **`c = 128` (`ctx=64K`)** | `M1` | **`2,233.6`** (`17.5`, `15.00`) | **`1,572.6`** (`12.3`, `7.01`) | **`1,267.2`** (`9.9`, `3.00`) | **`1,012.3`** *(74.6× AR!)* |
| **`c = 128` (`ctx=64K, MODE=2`)** | `M2` | **`2,470.4`** (`19.3`, `15.00`) | **`1,682.1`** (`13.1`, `6.49`) | **`1,324.7`** (`10.4`, `3.09`) | **`1,012.3`** |

> **消费级 16 GB / 12 GB（`RTX 5060 Ti 16GB`）`v0.3.1` 基准档案**：完整验证见 **[`docs/benchmarks_v0.3.1.md`](docs/benchmarks_v0.3.1.md)** — `Win16G + DF2 VTQ_T3` 在 `c=8` 达到 **`553.7 / 240.9 / 149.8 tok/s`**（在线 SSE **`256.7 tok/s`**、Radix CoW **`2.58×`**、`15,720 / 16,311 MiB` 即 `96.4%` 显存、`0` OOM），`Win12G-DFlash + DF2 VTQ_T3` 在 `c=16` 达到 **`700.2 / 286.3 / 202.2 tok/s`**（在线 SSE **`271.7 tok/s`**、Radix CoW **`3.12×`**），同时 `c=1` Prose 解码提速 `+9.9%–13.4%` 且保持 `0%` 卸载。

---

<a id="gemma-4-31b-dense-benchmarks-v030"></a>
## Gemma 4 31B Dense 基准测试（`v0.3.0`）

### 1. Gemma 4 31B 显存账本与最大 INT8 KV 容量（`0%` 卸载）

Gemma 4 31B（`50` 层局部 SWA `win=1024, d=256` + `10` 层全局 `d=512, K==V`）将 KV 对称量化为 **`INT8`**：

- **目标 31B INT8 KV**：固定 SWA **`636.5 MiB`** + **`41.25 MiB / 1K tokens`**（在 `256K` 时相比朴素 `220.0 GiB` FP16 KV 节省 **`209.1 GiB`**）。
  - 随上下文扩展：`4K=802 MiB`、`16K=1.27 GiB`、`32K=1.91 GiB`、`64K=3.20 GiB`、`128K=5.78 GiB`、`256K=10.93 GiB`。
- **Gemma 4 DFlash 草稿模型（5L，`B=16`）**：`NVFP4`（文件 `825 MiB` → `16K` 占 `1,013 MiB`、`32K` 占 `1,045 MiB`、`128K` 占 `1,240 MiB`）或 `VTQ_T3`（文件 `573 MiB` → `16K` 占 `761 MiB`，每 `1K` 增加 `+2.03 MiB`）。
- **27L 视觉编码塔（`gemma4-vision-f16.gguf`，`1.07 GiB`）**：32 GB 显卡上运行 `FULL-VRAM`（`1,098 MiB`），16 GB 显卡上运行 `RAM-STREAM`（总显存仅占 `153 MiB`）。

| GPU / 操作系统预设 | 权重量化方案 | 基础显存（`ctx=4K`） | 最大上下文（`+ DFlash`，`0%` 卸载） | 最大上下文（`Pure AR`，`0%` 卸载） |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** *(Linux / Win)* | Pure `NVFP4` (`4.50 bpw`, `16.10G`) | **`18.09G`** *(DF NVFP4)* / `17.13G` *(AR)* | **`128K`** (`23.3G`) – **`256K`** (`28.7G`，建议 `MB=1024`) | **`256K`** (`27.28 / 30.41G`，大海捞针 PASS!) |
| **DGX Spark 128GB** *(ARM64)* | Pure `NVFP4` (`4.50 bpw`, `16.10G`) | **`18.83G`** *(DF NVFP4)* / `17.86G` *(AR)* | **`256K`** (`29.48 / 116G`，含 Vision Full-VRAM) | **`256K`** (`28.02 / 116G`) |
| **16 GB (Win WDDM)** | `Win16G-DFlash` (`3.34 bpw`, `11.95G`) | **`13.71G`** *(DF `T3`)* / `13.95G` *(DF `NVFP4`)* | **`16K`** *(DF `T3`)* · **`8K`** *(DF `NVFP4`)* | **`32K`** (`14.12 / 14.22G`) |
| **16 GB (Linux)** | `Win16G-DFlash` (`3.34 bpw`, `11.95G`) | **`13.71G`** *(DF `T3`)* / `13.95G` *(DF `NVFP4`)* | **`32K`** *(DF `T3`)* · **`24K`** *(DF `NVFP4`)* | **`48K`** (`14.76 / 14.98G`，32K 大海捞针 PASS!) |
| **16 GB (Linux / Win)** *（长上下文）* | `Win12G-DFlash` (`2.87 bpw`, `10.24G`) | **`12.00G`** *(DF `T3`)* / `12.25G` *(DF `NVFP4`)* | **`64K`** Linux *(DF `NVFP4`)* · **`48K`** Win *(DF `T3`)* | **`64K`** Win / **`80K`** Linux |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.87 bpw`, `10.24G`) | `10.46G` *（混合模式）* | 3 路混合（`75–85%` 显存 FFN + PCIe/AVX2） | 3 路混合（`86–96%` 显存 FFN） |

### 2. RTX 5090 32GB — Gemma 4 31B Pure `NVFP4`（`16.10 GiB` + `DFlash NVFP4` + `27L Vision Full-VRAM`）

实测环境：**`1× NVIDIA GeForce RTX 5090 32GB`**（`170 SMs`，`575 W`，`1,534 GB/s` GDDR7，`T=0.0`，`--no-relax`，3 次取最佳，`lossless=yes`，`0%` 卸载，`max_batch=4096`）。

<p align="center">
  <img src="docs/bench_v0.3.0_gemma4_rtx5090_en.png" alt="BlackwellXceed-Dense v0.3.0 Gemma 4 31B RTX 5090 32GB 基准测试" width="760" />
</p>

- **无损 DFlash `NVFP4` 峰值**：EN 达 **`776.32 tok/s`**（相比 `79.90` AR 提速 `9.7×`）· KO 达 **`771.24 tok/s`**（相比 `79.24` AR 提速 `9.7×`）· KO Code 达 **`576.35 tok/s`**（`7.4×`）。
- **纯预填充（`L2-Adaptive FlashPrefill`，3 次取最佳）**：
  - **`MODE=2`（全 1-Term 峰值）**：`4K` **`10,026.2`** · `16K` **`7,068.3`** · `32K` **`4,899.2 tok/s`**。
  - **`MODE=1`（默认零 KLD）**：`4K` **`8,718.9`** · `16K` **`6,431.4`** · `32K` **`4,590.9 tok/s`**。
- **长上下文大海捞针（`0%` 卸载）**：`128K`（+DFlash `NVFP4`，`23.3 GiB`）`104,940 tok` 达 **`1,844.1 tok/s` PASS** · `256K`（Pure AR，`27.3 GiB`）`204,489 tok` 达 **`1,008.3 tok/s` PASS**。
- **27L Vision `FULL-VRAM`（`1.07 GiB`，`free_after=7.15 GiB`）+ DFlash**：`640×480` → `266 soft tok` 仅需 **`105.4 ms`**，生成速度 **`258.17 tok/s`**（`E[τ]=4.56`，`lossless=yes`）。
- **在线 `bxd serve` 5/5 OpenAI API 端到端 PASS**：Thinking `490.5 tok/s`（`0%` 泄漏）、2 轮原生工具调用、Vision Full-VRAM、语法约束 JSON Schema、`default_max_tokens=4096`。

<details>
<summary><strong>完整 10 领域 sparkDash EN 与 KO 分项数据 — Gemma 4 31B RTX 5090 32GB</strong></summary>

| 领域（`sparkDash` EN + `sparkDash-KO`，`T=0.0`，`--no-relax`） | **无损 DFlash `NVFP4`**（`E[τ]`） | Pure AR（`M=1`） | 相对 AR 加速比 |
| :--- | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | **`776.32 tok/s`** (`13.42`) | `79.90 tok/s` | **9.7×** |
| **`sparkDash` EN — `code_c1`** | **`545.17 tok/s`** (`9.44`) | `78.48 tok/s` | **6.9×** |
| **`sparkDash` EN — `json_c1` (Free)** | **`378.20 tok/s`** (`6.54`) | `79.06 tok/s` | **4.8×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema，无损)* | **`324.42 tok/s`** (`6.22`) | `74.30 tok/s` | **4.4×** |
| **`sparkDash` EN — `prose_c1`** | **`229.30 tok/s`** (`3.70`) | `79.65 tok/s` | **2.9×** |
| **`sparkDash-KO` — `structured_c1`** | **`771.24 tok/s`** (`13.42`) | `79.24 tok/s` | **9.7×** |
| **`sparkDash-KO` — `code_c1`** | **`576.35 tok/s`** (`10.20`) | `77.40 tok/s` | **7.4×** |
| **`sparkDash-KO` — `json_c1` (Free)** | **`402.41 tok/s`** (`7.08`) | `77.45 tok/s` | **5.2×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema，无损)* | **`368.86 tok/s`** (`7.50`) | `73.32 tok/s` | **5.0×** |
| **`sparkDash-KO` — `prose_c1`** | **`150.09 tok/s`** (`2.52`) | `79.06 tok/s` | **1.9×** |

</details>

### 3. RTX 5060 Ti 16GB — Gemma 4 31B `Win16G-DFlash`（`11.95 GiB`）与 `Win12G-DFlash`（`10.24 GiB`）

实测环境：**`1× NVIDIA GeForce RTX 5060 Ti 16GB`**（`36 SMs`，`180 W`，`448 GB/s` GDDR7，`T=0.0`，`--no-relax`，3 次取最佳，`lossless=yes`，`0%` 卸载）。

<p align="center">
  <img src="docs/bench_v0.3.0_gemma4_rtx5060ti_en.png" alt="BlackwellXceed-Dense v0.3.0 Gemma 4 31B RTX 5060 Ti 16GB 基准测试" width="760" />
</p>

- **无损 DFlash `NVFP4` 峰值（`Win16G-DFlash`）**：EN 达 **`249.41 tok/s`**（`9.3×`）· KO 达 **`261.04 tok/s`**（`9.8×`）· KO Code 达 **`188.17 tok/s`**（`7.1×`）。
- **纯预填充（`Win16G-DFlash`，MXFP8 185T Strip，3 次取最佳）**：`4K` **`1,134.8`** · `16K` **`875.5`** · `32K` **`678.4 tok/s`**。
- **长上下文大海捞针（`0%` 卸载）**：`16K`（+DF `NVFP4`）**`811.3 tok/s` PASS** · `24K`（+DF `VTQ_T3`）**`685.9 tok/s` PASS** · `32K`（Pure AR）**`733.4 tok/s` PASS**。
- **27L Vision `RAM-STREAM`（`153 MiB` 显存，`free_after=254.7 MiB`）+ DFlash**：
  - `640×480` → `266 soft tok` 仅需 **`225.0 ms`**，生成速度 **`93.72 tok/s`**（`E[τ]=4.57`，`lossless=yes`），在线 `bxd serve` 5/5 端到端 PASS（峰值 `15.66 GiB`）。
- **`Win12G-DFlash`（`2.87 bpw`，`10.24 GiB` + DF `VTQ_T3` `573 MiB`）**：EN `structured` **`228.37`**（`E[τ]=11.59`）· `code` **`168.08`**（`8.23`）· `prose` **`78.75 tok/s`**（`3.54`，`lossless=yes`）。

<details>
<summary><strong>完整 10 领域 sparkDash EN 与 KO 分项数据 — Gemma 4 31B RTX 5060 Ti 16GB</strong></summary>

| 领域（`sparkDash` EN + `sparkDash-KO`，`T=0.0`，`--no-relax`） | **`Win16G-DFlash` + DF `NVFP4`**（`E[τ]`） | Pure AR（`M=1`） | 相对 AR 加速比 |
| :--- | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | **`249.41 tok/s`** (`13.42`) | `26.79 tok/s` | **9.3×** |
| **`sparkDash` EN — `code_c1`** | **`170.61 tok/s`** (`8.79`) | `26.62 tok/s` | **6.4×** |
| **`sparkDash` EN — `json_c1` (Free)** | **`116.46 tok/s`** (`6.22`) | `26.58 tok/s` | **4.4×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema，无损)* | **`124.32 tok/s`** (`6.89`) | `26.16 tok/s` | **4.8×** |
| **`sparkDash` EN — `prose_c1`** | **`72.57 tok/s`** (`3.49`) | `26.63 tok/s` | **2.7×** |
| **`sparkDash-KO` — `structured_c1`** | **`261.04 tok/s`** (`14.17`) | `26.56 tok/s` | **9.8×** |
| **`sparkDash-KO` — `code_c1`** | **`188.17 tok/s`** (`10.20`) | `26.44 tok/s` | **7.1×** |
| **`sparkDash-KO` — `json_c1` (Free)** | **`127.53 tok/s`** (`6.89`) | `26.44 tok/s` | **4.8×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema，无损)* | **`128.67 tok/s`** (`7.29`) | `26.03 tok/s` | **4.9×** |
| **`sparkDash-KO` — `prose_c1`** | **`51.77 tok/s`** (`2.50`) | `26.53 tok/s` | **2.0×** |

</details>

---

<a id="muse-glimmer-15-30b-vram-ledger--benchmarks"></a>
## Muse-Glimmer-1.5-30B 显存账本与基准测试

`Muse-Glimmer-1.5-30B` 在 RTX 5090、RTX 5060 Ti 16GB 与 DGX Spark（`GB10`，`sm_121a`）上的核心成绩摘要。展开下方任意折叠项查看完整显存账本、图表与数据表：

- **RTX 5090 32GB（Pure `NVFP4`）**：**`16,610.2 tok/s`**（`2K`）/ **`15,842.6 tok/s`**（`4K`）预填充，**`1,034.53 tok/s`** 无损 `DFlash-2`（`11.1×`），**`94.36 tok/s`** AR，**`28.34 ms`** 50L Vision。
- **RTX 5060 Ti 16GB（`Win16G` / `Win12G-DFlash`）**：**`3,689.2 tok/s`**（`NVFP4` 4K）/ **`1,699.0 tok/s`**（`Win16G` 4K），**`273.97–295.26 tok/s`** 无损 `DFlash-2`。
- **DGX Spark 128GB（`GB10` ARM64，Pure `NVFP4`）**：**`3,549.2 tok/s`**（`2K`）/ **`2,255.1 tok/s`**（`64K`）预填充，**`172.63 tok/s`** 无损 `DFlash-2`（`12.7×`），**`512K+`** 统一内存常驻共存。

<details>
<summary><strong>1. Muse-Glimmer-1.5-30B 显存账本与最大 INT8 KV 容量（0% 卸载）</strong></summary>

`bxd` 将 `embed_tokens`（`0.70 GiB`）驻留在主机 RAM（`0.00 GiB` 显存，`O(1)` 查表），并将目标模型 KV（`39` 层 SWA `win=2048` + `13` 层全局层）对称量化为 **`INT8`**：

- **目标 30B INT8 KV**：固定 SWA `50.8 MiB` + **`6.70 MiB / 1K tokens`**（`4K=78 MiB`、`32K=266 MiB`、`64K=480 MiB`、`128K=0.89 GiB`、`256K=1.75 GiB`）。
- **`DFlash-2` 草稿模型（固定 KV — `0.00 MiB / 1K` 增长）**：全部 5 层均为 SWA（即使在 `256K` 时也仅占 `50.8 MiB` 固定 FP16 KV）。
  - 总固定显存占用：**`1.42 GiB`**（`VTQ_T3`）或 **`1.83 GiB`**（`NVFP4`）。

| GPU / 操作系统预设 | 量化方案 | 基础显存（`ctx=4K`） | 最大上下文（`+ DFlash-2`） | 最大上下文（`Pure AR`） |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** | Pure `NVFP4` (`4.50 bpw`) | **`16.05 GiB`** *(+DF2)* / `14.23` *(AR)* | **`256K`** *（+ 50L Vision `1.61 GiB` 同时常驻！）* | **`256K`** (`15.88 / 30.41G`) |
| **DGX Spark 128GB** *(ARM64)* | Pure `NVFP4` (`4.50 bpw`) | **`16.74 GiB`** *(+DF2)* / `14.91` *(AR)* | **`512K+`**（含 DF2 + 50L Vision 仅占 `21.68 / 113.3G`！） | **`512K+`** (`19.85 / 113.3G`) |
| **16 GB (Win WDDM)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`100K`** *(DF2 `T3`)* · **`40K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.22G`) |
| **16 GB (Linux)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`208K`** *(DF2 `T3`)* · **`148K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.98G`) |
| **16 GB (Linux)** | Pure `NVFP4` (`4.50 bpw`) | `14.23 GiB` *(AR)* | *（全显存 DF2 请选用 `Win16G`）* | **`116K`** (`14.96 / 14.98G`) |
| **12 GB (Win / Linux)** | `Win12G` High-Q (`3.22 bpw`) | **`10.06 GiB`** *(AR)* | *（使用 DF2 请选用 `Win12G-DFlash`）* | **`64K`** Win / **`128K`** Linux |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.94 bpw`) | `9.15` *(AR)* / **`10.57 GiB`** *(+DF2 `T3`)* | **`64K`** Linux *（Win：约 2–4% PCIe 流式传输）* | **`192K`** Win / **`256K`** Linux |

- **已验证的 `bxd plan` 预算**：`rtx5090-32g`：`30.41 GiB`；`16g` Win/Linux：`14.22 / 14.98 GiB`；`12g` Win/Linux：`10.46 / 11.08 GiB`。
- **长上下文工作区上限**：在 `256K–512K` 或多组件常驻共存场景下，可通过 `BXD_MAX_BATCH=1024`（或 `512`）限制激活工作区显存。

</details>

<details>
<summary><strong>2. RTX 5090 32GB 基准测试 — Muse-Glimmer Pure NVFP4（预填充与 10 领域 DFlash-2）</strong></summary>

实测环境：**`1× NVIDIA GeForce RTX 5090 32GB`**（`170 SMs`，`600 W`，`1,534 GB/s` GDDR7，`T=0.0`，不含预热 3 次取最佳，`sparkDash` EN + `sparkDash-KO`）。

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5090_en.png" alt="BlackwellXceed-Dense RTX 5090 32GB Muse-Glimmer 基准测试" width="760" />
</p>

| 上下文长度 | `bxd` `MODE=1` *（默认零 KLD）* | `bxd` `MODE=2` *（全 1-Term）* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`15,044.8 tok/s`** | **`16,610.2 tok/s`** |
| **`4K`** (`4,096`) | **`14,310.3 tok/s`** | **`15,842.6 tok/s`** |
| **`8K`** (`8,192`) | **`13,715.6 tok/s`** | **`15,122.5 tok/s`** |
| **`16K`** (`16,384`) | **`12,867.4 tok/s`** | **`14,059.4 tok/s`** |
| **`32K`** (`32,768`) | **`11,491.7 tok/s`** | **`12,422.7 tok/s`** |
| **`64K`** (`65,536`) | **`9,501.5 tok/s`** | **`10,141.5 tok/s`** |

- **纯 AR（`M=1`，`--drafter none`）**：Structured **`93.00`** · Code **`94.36`** · Prose **`92.92 tok/s`**。
- **50L 视觉编码器（`512×512`，热启动 `--reps 3`）**：**`28.34 ms`**（`35.3 img/s`，`rms=0.999831`）。

| 领域（`sparkDash` EN + `sparkDash-KO`，`T=0.0`，`256 tok`） | 自动路由 | **无损 `T=0.0`**（`E[τ]`） | **自适应松弛**（`E[τ]`，`rel`） | 相对 AR 加速比 |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`1,034.53 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`960.15 tok/s`** (`14.50`) | **`960.78 tok/s`** (`14.33`, `rel=1`) | **10.2×** |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`486.89 tok/s`** (`7.29`) | **`558.78 tok/s`** (`8.50`, `rel=5`) | **5.2× / 6.0×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema)* | `to=user` | **`441.19 tok/s`** (`7.73`) | *（100% 无损语法）* | **4.7×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`301.56 tok/s`** (`4.55`) | **`312.60 tok/s`** (`4.81`, `rel=6`) | **3.2× / 3.4×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`1,031.75 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`744.27 tok/s`** (`11.09`) | **`778.21 tok/s`** (`11.59`, `rel=1`) | **7.9× / 8.2×** |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`527.64 tok/s`** (`7.97`) | **`553.18 tok/s`** (`8.50`, `rel=1`) | **5.7× / 5.9×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema)* | `to=user` | **`474.61 tok/s`** (`8.50`) | *（100% 无损语法）* | **5.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`179.35 tok/s`** (`2.68`) | **`184.16 tok/s`** (`2.83`, `rel=16`) | **1.9× / 2.0×** |

</details>

<details>
<summary><strong>3. RTX 5060 Ti 16GB 基准测试 — Muse-Glimmer 16 GB 与 12 GB 档位</strong></summary>

实测环境：**`1× NVIDIA GeForce RTX 5060 Ti 16GB`**（`36 SMs`，`180 W`，`448 GB/s` GDDR7，`T=0.0`，3 次取最佳）。

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5060ti_en.png" alt="BlackwellXceed-Dense RTX 5060 Ti 16GB Muse-Glimmer 基准测试" width="760" />
</p>

| 预设 / 量化方案 | `4K` 预填充 | `16K` 预填充 | `32K` 预填充 | Pure AR（`M=1`） | 50L Vision（`512×512`） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Pure `NVFP4`（`MODE=2` 全 1-Term）** | **`3,689.2 tok/s`** | **`3,263.5 tok/s`** | **`2,913.7 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **Pure `NVFP4`（`MODE=1` 零 KLD）** | **`3,285.3 tok/s`** | **`2,935.4 tok/s`** | **`2,642.1 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **`Win16G`（`NVFP4+VTQ`，`3.85 bpw`，`12.48 GiB`）** | **`1,699.0 tok/s`** | **`1,612.3 tok/s`** | **`1,529.6 tok/s`** | **`27.16 tok/s`** | **`203.36 ms`** |
| **`Win12G` High-Q（`3.22 bpw`，`10.43 GiB`）** | **`1,634.6 tok/s`** | **`1,549.6 tok/s`** | **`1,473.7 tok/s`** | **`33.80 tok/s`** | **`203.36 ms`** |

| 领域（`T=0.0`，`256 tok`） | `Win16G` 无损（`E[τ]`） | `Win16G` 松弛（`E[τ]`） | `Win12G-DFlash` 无损（`E[τ]`） | `Win12G-DFlash` 松弛（`E[τ]`） |
| :--- | ---: | ---: | ---: | ---: |
| **EN `structured_c1`** | **`273.97 tok/s`** (`15.94`) | — | **`295.26 tok/s`** (`15.94`) | — |
| **EN `code_c1`** | **`253.31 tok/s`** (`14.50`) | **`253.90 tok/s`** (`14.33`) | **`159.55 tok/s`** (`8.50`) | **`201.18 tok/s`** (`10.62`) |
| **EN `json_c1` (Free)** | **`130.44 tok/s`** (`7.29`) | **`148.67 tok/s`** (`8.50`) | **`126.41 tok/s`** (`6.54`) | **`143.39 tok/s`** (`7.50`) |
| **EN `json_guided_c1`** *(Schema)* | **`133.53 tok/s`** (`7.73`) | *（无损）* | **`127.96 tok/s`** (`6.89`) | *（无损）* |
| **EN `prose_c1`** | **`70.91 tok/s`** (`3.81`) | **`89.04 tok/s`** (`5.10`) | **`72.59 tok/s`** (`3.49`) | **`101.05 tok/s`** (`5.20`) |
| **KO `structured_c1`** | **`271.24 tok/s`** (`15.94`) | — | **`293.08 tok/s`** (`15.94`) | — |
| **KO `code_c1`** | **`193.87 tok/s`** (`10.88`) | **`249.46 tok/s`** (`14.50`) | **`269.53 tok/s`** (`14.33`) | **`269.43 tok/s`** (`14.33`) |
| **KO `json_c1` (Free)** | **`157.04 tok/s`** (`9.11`) | **`150.44 tok/s`** (`8.79`) | **`153.63 tok/s`** (`7.97`) | **`154.79 tok/s`** (`8.23`) |
| **KO `json_guided_c1`** *(Schema)* | **`186.57 tok/s`** (`11.09`) | *（无损）* | **`146.80 tok/s`** (`7.97`) | *（无损）* |
| **KO `prose_c1`** | **`53.17 tok/s`** (`2.83`) | **`57.05 tok/s`** (`3.23`) | **`53.87 tok/s`** (`2.60`) | **`80.38 tok/s`** (`4.11`) |

</details>

<details>
<summary><strong>4. NVIDIA DGX Spark（GB10，sm_121a 128 GB 统一 LPDDR5X）基准测试 — Muse-Glimmer Pure NVFP4</strong></summary>

- **硬件配置**：**`1× NVIDIA GB10 (DGX Spark, ARM64 / aarch64)`**（`48 SMs`，`24 MB` L2，`128 GB` 统一 LPDDR5X，实测带宽 `227 GB/s`）。
- **测试规约**：`T=0.0`，`--no-relax`，3 次取最佳，`lossless=yes`，`0%` 卸载，100% 纯 QAT `NVFP4`（`4.50 bpw`，零 PTQ 退化）。

<p align="center">
  <img src="docs/bench_v0.3.0_dgx_spark_en.png" alt="BlackwellXceed-Dense v0.3.0 NVIDIA DGX Spark GB10 Muse-Glimmer 基准测试" width="760" />
</p>

| 上下文长度 | `bxd` `MODE=1` *（默认零 KLD）* | `bxd` `MODE=2` *（全 1-Term 峰值）* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`3,189.8 tok/s`** | **`3,549.2 tok/s`** |
| **`4K`** (`4,096`) | **`3,091.2 tok/s`** | **`3,423.9 tok/s`** |
| **`16K`** (`16,384`) | **`2,796.3 tok/s`** | **`3,079.7 tok/s`** |
| **`32K`** (`32,768`) | **`2,516.0 tok/s`** | **`2,743.9 tok/s`** |
| **`64K`** (`65,536`) | **`2,102.0 tok/s`** | **`2,255.1 tok/s`** |

- **纯 AR（`M=1`，`--drafter none`）**：在 Structured、Code 与 Prose 上稳定达到 **`13.57 tok/s`**（约为 `227 GB/s` 物理 LPDDR5X 带宽的 `~92%`）。
- **50L Vision `FULL-VRAM`（`1.61 GiB`）+ `DFlash-2 NVFP4`**：`512×512` 图像编码仅需 **`143.73 ms`**（`rms=0.999909`），多模态生成达 **`70.92 tok/s`**（`E[τ]=7.11`，`lossless=yes`）。
- **`256K` / `512K` 统一内存常驻共存（`0%` 卸载）**：
  - `Muse NVFP4 (14.61G) + DFlash-2 NVFP4 (1.83G) + 50L Vision (1.61G)` 在 `ctx=256K` 仅占用 **`20.00 / 113.3 GiB`**（`64K` 密钥大海捞针 **`2,248.7 tok/s` PASS**）。
  - 在 `ctx=512K` 仅占用 **`21.68 / 113.3 GiB`**（剩余 `>91 GiB`，可扩展超越 **`1M+`** tokens）。
- **在线 ARM64 `bxd serve` 3/3 OpenAI API 端到端 PASS**：原生 ATEM 工具调用、Base64 Vision `image_url` 与严格 Byte-Trie JSON Schema `response_format`。

| 领域（`sparkDash` EN + `sparkDash-KO`，`T=0.0`，`--no-relax`） | 自动路由 | **无损 `DFlash-2 NVFP4`**（`E[τ]`） | Pure AR（`M=1`） | 相对 AR 加速比 |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`172.63 tok/s`** (`15.94`) | `13.57 tok/s` | **12.7×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`155.38 tok/s`** (`14.50`) | `13.57 tok/s` | **11.4×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema，无损)* | `to=user` | **`89.09 tok/s`** (`8.79`) | `13.57 tok/s` | **6.6×** |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`83.89 tok/s`** (`7.73`) | `13.57 tok/s` | **6.2×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`51.96 tok/s`** (`4.90`) | `13.57 tok/s` | **3.8×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`171.10 tok/s`** (`15.94`) | `13.57 tok/s` | **12.6×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`154.08 tok/s`** (`14.50`) | `13.57 tok/s` | **11.4×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema，无损)* | `to=user` | **`84.09 tok/s`** (`8.23`) | `13.57 tok/s` | **6.2×** |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`83.30 tok/s`** (`7.73`) | `13.57 tok/s` | **6.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`30.16 tok/s`** (`2.87`) | `13.57 tok/s` | **2.2×** |

</details>

---

<a id="multimodal-vision-gemma-4-27l--muse-50l"></a>
## 多模态视觉（Gemma 4 27L 与 Muse 50L）

`bxd` 内置零依赖 C++/CUDA 视觉编码塔，支持自动 VRAM/RAM 分层调度（`--vision-mode auto|vram|hybrid|stream`）：

- **Gemma 4（`27L`，可变宽高比网格）**：`F16`（`1.07 GiB`）/ `MXFP8`（`687 MiB`）/ `NVFP4`（`566 MiB`）。
- **Muse-Glimmer（`50L` QAT）**：`MXFP8+NVFP4`（`1.61 GiB`）。
- **调用接口**：CLI `--image` 与 OpenAI `image_url`（`data:image/...;base64,...`）。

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

## 环境变量（高级调优）

| 环境变量 | 可选值 | 说明 |
| :--- | :--- | :--- |
| `BXD_W4A4_MODE` | `1` *（默认）* / `2` | `1`：零 KLD 2-Term 注意力 + 1-Term MLP；`2`：全 1-Term 峰值预填充 |
| `BXD_W4A4_TILE` | `auto` *（默认）* / `compact` / `large` | 覆盖按 SKU 实时 W4A4 分块自动调优器（`compact` 2-CTA 与 `large` 3 级流水环） |
| `BXD_W4A4_GM` | 正整数 *（默认：auto）* | 覆盖 L2 自适应 2D CTA 交错分组大小（`group_m`） |
| `BXD_W4A4_VERBOSE` | `1` | 首次预填充时打印按 SKU 实时 W4A4 自动调优器耗时 |
| `BXD_MAX_BATCH` | `256`–`4096` *（默认：auto）* | 限制预填充激活批大小（64 的倍数），以在 `256K–512K` 或多组件常驻时节省显存 |
| `BXD_KV_MODE` | `int8` *（默认）* / `nvfp4_fwht` / `nvfp4` / `f16` | 未指定 `--kv-*` 时的默认 KV 缓存格式（`nvfp4_fwht` 相比 `int8` 节省 `-44.6%` KV 显存） |
| `BXD_MAX_SLOTS` | `1`–`128` / `auto` *（默认：`1` / `auto`）* | 连续批处理并发槽位上限（等同于 `--parallel`） |
| `BXD_UNLOCK_CONCURRENCY` | `0` *（默认）* / `1` | 将默认安全并发上限（`64`）解锁至 `128`（等同于 `--unlock-concurrency`） |
| `BXD_DEFAULT_MAX_TOKENS` | `1`–`1048576` *（默认：`4096`）* | OpenAI/Anthropic/Ollama API 与内置 WebUI 未指定时的默认 `max_tokens` |
| `BXD_CACHE_DIR` | 目录路径 | 覆盖默认 `bxd pull` 缓存目录（Windows 为 `%LOCALAPPDATA%\bxd\models`，Linux 为 `~/.cache/bxd/models`） |
| `BXD_CONFIG` | `.toml` / `.json` 路径 | `bxd serve` 默认配置文件（优先级：CLI 参数 > 环境变量 > 配置文件） |
| `BXD_MODEL` / `BXD_MODELS_DIR` | 路径 / 目录 / `hf:...` | `bxd serve` 的默认模型整合包或 Router Mode 模型目录 |
| `BXD_HOST` / `BXD_PORT` | 地址 / `1`–`65535` | `bxd serve` 的默认监听主机（`127.0.0.1`）与端口（`8080`） |
| `BXD_API_KEY` / `BXD_CORS_ORIGIN` | 字符串 | 默认 Bearer/`x-api-key` 鉴权密钥与 `Access-Control-Allow-Origin` 响应头（`*`） |
| `BXD_CTX` | `auto` / `256`–`4194304` | `bxd serve` / `bxd chat` 的默认上下文长度（`auto` 在显存预算内自动设至最高 `32768`） |
| `HF_TOKEN` | HuggingFace 令牌 | `bxd pull` 拉取受限仓库时的可选令牌（通过 `curl` 标准输入配置传入，绝不出现在 argv 中） |
| `NO_COLOR` | 任意非空值 | 在 `bxd chat` 终端 REPL 中禁用 ANSI 颜色转义序列 |

---

## 许可证

Apache License 2.0.
