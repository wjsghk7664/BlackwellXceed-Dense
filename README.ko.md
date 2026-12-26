# BlackwellXceed-Dense (`bxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/tag/v0.4.0"><img src="https://img.shields.io/badge/release-v0.4.0-2563EB.svg" alt="Release v0.4.0" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-Blackwell%20sm__120a%20%7C%20sm__121a-0D9488.svg" alt="CUDA Blackwell sm_120a / sm_121a" /></a>
  <a href="#멀티-프로토콜-서빙-claude-code--codex-cli--ollama--router-mode-및-이기종-멀티-gpu"><img src="https://img.shields.io/badge/APIs-OpenAI%20%7C%20Anthropic%20%7C%20Ollama-7C3AED.svg" alt="OpenAI Anthropic Ollama APIs" /></a>
  <a href="#huggingface-사전-양자화-및-변환-모델"><img src="https://img.shields.io/badge/Formats-NVFP4%20%7C%20VTQ%20%7C%2028%20GGUF-F59E0B.svg" alt="Quant Formats" /></a>
  <a href="#다중-요청-연속-배칭-실측-벤치마크-v031--muse-glimmer-15-30b"><img src="https://img.shields.io/badge/Multi--Req%20DFlash--2-10,104.4%20tok%2Fs%20무손실-059669.svg" alt="Multi-Req DFlash-2 무손실" /></a>
</p>

**BlackwellXceed-Dense (`bxd`)**는 **NVIDIA Blackwell** (`sm_120a` & `sm_121a`) GPU 전용 네이티브 C++20/CUDA 추론 엔진입니다.

- **대상 하드웨어 & 이기종 멀티 GPU (`v0.4.0`)**:
  - 소비자용 **12 GB / 16 GB Windows WDDM** (`RTX 5070`, `RTX 5060 Ti`, `RTX 5080`), 플래그십 **32 GB+** (`RTX 5090`, `RTX PRO 6000`), **NVIDIA DGX Spark** (`GB10`, `sm_121a` ARM64 `128 GB` 통합 메모리).
  - **이기종 멀티 GPU 비대칭 분할 (`--devices 0,1 --tensor-split auto|75,25`)**: 서로 다른 용량·대역폭 GPU 조합(예: `RTX 5090 32GB + RTX 5060 Ti 16GB`)에서 대역폭·VRAM 가중 **비대칭 TP=2** 및 **VRAM 비례 파이프라인 병렬(`--pp`)** 지원.
- **제로-마찰 실사용성 & 멀티 프로토콜 네이티브 서빙 (`v0.4.0`)**:
  - SHA-256 무결성 검증 1줄 설치 스크립트, 내장 HuggingFace Hub (`bxd pull` / `bxd list` / `bxd rm`), 형제 `DFlash`·`Vision` 자동 탐지, `--ctx auto`, `.toml`/`.json` 설정 파일, 온디맨드 **Router Mode** (`--models-dir` 자동 VRAM 비우기·핫스왑).
  - 단일 서버에서 **OpenAI** (`/v1/chat/completions`, **Codex CLI**용 `/v1/responses`), **Anthropic** (**Claude Code** 무프록시 직결 `/v1/messages`), **Ollama** (`/api/*`), 외부 CDN 없는 최신 **한/영 웹 UI**, 한글 IME 안전 **`bxd chat`** 터미널 REPL을 동시 제공합니다.
- **풀스택 Blackwell 가속**:
  - 연속 배칭 + Paged Radix CoW `NVFP4+FWHT` KV (최대 `c=128`), `NVFP4`, `VTQ`, `MXFP4`, `MXFP8`, 무손실 `DFlash`/`DFlash-2` 투기 디코딩, 네이티브 비전·툴콜링.
  - **`Meta Muse-Glimmer-1.5-30B`** (RTX 5090 무손실 **`10,104.4 tok/s`** · DGX Spark **`2,483.8 tok/s`**) 및 **`Google Gemma 4 31B Dense`** 풀스택 지원.
- **범용 Dense GGUF & 무의존성 이식성**:
  - `Gemma 2/3/4`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`, `Phi-3/4`, `DeepSeek-R1-Distill`, `EXAONE` 및 **28종 표준 GGML 양자화 포맷** (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`, `BF16` 등).
  - 외부 드라이버 API/TMA 의존성 없이 **Windows MSVC**, **Linux x86_64**, **Linux ARM64 (`aarch64`)**에서 실행합니다.

**빠른 이동:** [빠른 시작](#빠른-시작) · [멀티 프로토콜 · 이기종 멀티 GPU](#멀티-프로토콜-서빙-claude-code--codex-cli--ollama--router-mode-및-이기종-멀티-gpu) · [모델 준비](#huggingface-사전-양자화-및-변환-모델) · [핵심 아키텍처](#핵심-아키텍처) · [다중 요청 벤치마크 (`v0.3.1`)](#다중-요청-연속-배칭-실측-벤치마크-v031--muse-glimmer-15-30b) · [Gemma 4 31B 벤치마크 (`v0.3.0`)](#gemma-4-31b-dense-실측-벤치마크-v030) · [Muse-Glimmer · DGX Spark 벤치마크](#muse-glimmer-15-30b-vram-배치-및-실측-벤치마크) · [RTX 5070 Ti 실측 벤치마크](#5-rtx-5070-ti-16gb-win16g) · [멀티모달 비전](#멀티모달-비전-gemma-4-27l--muse-50l)

---

## 빠른 시작

### 1. 원라인 검증 설치 (`v0.4.0`), 직접 다운로드 또는 소스 빌드

#### 원라인 설치 스크립트 (`sm_120a` / DGX Spark `sm_121a` 자동 판별 + `SHA256SUMS.txt` 무결성 검증)

```bash
# Linux (x86_64 RTX 50xx/PRO 6000 및 ARM64 DGX Spark GB10)
curl -fsSL https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed-Dense/main/scripts/install.sh | bash
```

```powershell
# Windows x64 (PowerShell — %LOCALAPPDATA%\BlackwellXceed 설치 및 사용자 PATH 자동 등록)
irm https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed-Dense/main/scripts/install.ps1 | iex
```

#### 제로-마찰 다운로드 · 대화 · 서빙 (DFlash · 비전 자동 탐지 + `--ctx auto`)

```bash
# HuggingFace에서 Blackwell 사전 양자화 번들 직접 다운로드 (SHA-256 무결성 검증 포함)
bxd pull hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ
bxd list

# 캐시된 HF 저장소 또는 로컬 폴더만으로 대화형 터미널/멀티 프로토콜 서버 즉시 실행
# (형제 DFlash 드래프터 + Vision mmproj 자동 탐지 및 VRAM 맞춤 --ctx auto 자동 선택!)
bxd chat hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ
bxd serve hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ --port 8080
```

#### 수동 바이너리 다운로드 (`v0.4.0`) 또는 소스 빌드

#### Linux (`x86_64`, RTX 50xx / PRO 6000 `sm_120a`, CUDA 12.8+, GCC 13)

```bash
# 방법 A: Blackwell sm_120a 사전 빌드 바이너리
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-linux-x86_64-sm120a \
  -o bxd
chmod +x bxd
export BXD=./bxd

# 방법 B: 소스 빌드
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda -j
export BXD=./build-cuda/bxd

# 호스트 테스트 및 sm_120a 커널 검증
./build-cuda/bxd-host-tests
"$BXD" kcheck --device 0
```

#### NVIDIA DGX Spark (`aarch64` / ARM64, GB10 `sm_121a` 128 GB 통합 메모리, CUDA 12.9+)

```bash
# 방법 A: Blackwell sm_121a ARM64 사전 빌드 바이너리
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-linux-aarch64-sm121a \
  -o bxd
chmod +x bxd
export BXD=./bxd

# 방법 B: 소스 빌드 (CUDA 12.9+ ARM64 환경에서 121a-real 자동 선택)
cmake -S . -B build-spark -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_WERROR=ON
cmake --build build-spark -j
export BXD=./build-spark/bxd

# 다중 요청 연속 배칭 서버 (동시성 자동 최적화 + Paged Radix CoW NVFP4+FWHT KV)
"$BXD" serve ./out --parallel auto --kv-nvfp4 --ctx 65536 --port 8080
```

#### Windows (`x64`, RTX 50xx `sm_120a`, MSVC + CUDA 12.8+, PowerShell)

```powershell
# 방법 A: Windows x64 Blackwell sm_120a 사전 빌드 바이너리
curl.exe -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-win64-sm120a.exe `
  -o bxd.exe

# 방법 B: 소스 빌드
cmake -S . -B build-cuda -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda --config Release -j

# 호스트 테스트 및 sm_120a 커널 검증
.\build-cuda\Release\bxd-host-tests.exe
.\build-cuda\Release\bxd.exe kcheck --device 0
```

### 2. 모델 변환 및 준비

#### A. Google Gemma 4 31B Dense (`v0.3.0` — 사전 양자화 16G/12G 번들 또는 순수 `NVFP4` 변환)

```bash
# 방법 1: 16 GB / 12 GB 소비자 GPU (변환 없이 바로 실행; 메인 +
# DFlash NVFP4·VTQ_T3 + 27L 비전 F16 전체 포함):
hf download karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ --local-dir ./gemma4_win16g
#   -> ./gemma4_win16g/{gemma4-31b-win16g-dflash.gguf, gemma4-31b-dflash-nvfp4.gguf,
#                       gemma4-31b-dflash-vtq-t3.gguf, gemma4-vision-f16.gguf}
hf download karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ --local-dir ./gemma4_win12g
#   -> ./gemma4_win12g/{gemma4-31b-win12g-dflash.gguf, gemma4-31b-dflash-nvfp4.gguf,
#                       gemma4-31b-dflash-vtq-t3.gguf, gemma4-vision-f16.gguf}

# 방법 2: 32 GB GPU / DGX Spark 순수 NVFP4 직접 변환 (16.10 GiB; ModelOpt NVFP4
# 블록 비트 무손실 복사 + BF16 Attn/Embd → NVFP4 양자화):
hf download nvidia/Gemma-4-31B-IT-NVFP4 --local-dir ./hf_gemma4_31b
hf download z-lab/gemma-4-31B-it-DFlash --local-dir ./hf_gemma4_dflash

python3 tools/blackwell/convert_hf_dense_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-31b-nvfp4.gguf --preset nvfp4
python3 tools/blackwell/convert_hf_dflash_blackwell.py \
  ./hf_gemma4_dflash ./out/gemma4-31b-dflash-nvfp4.gguf --mode NVFP4
python3 tools/blackwell/convert_hf_gemma4_mmproj_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-vision-f16.gguf --quant f16

# 선택 사항: 로컬 VTQ 하이브리드 직접 변환 (방법 1에 사전 변환본이 이미 업로드되어 있으며,
# 직접 VTQ 인코딩 시 CUDA `vtq_encoder` 타겟 빌드:
# `cmake --build build-cuda --config Release --target vtq_encoder` 또는 `--lib <vtq_encoder>` 필요):
python3 tools/blackwell/convert_hf_dense_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-31b-win16g-dflash.gguf --preset win16g-dflash
```

#### B. Meta Muse-Glimmer-1.5-30B (사전 양자화 16G/12G 번들 또는 28초 CPU 변환)

```bash
# 16 GB / 12 GB 소비자 GPU 번들:
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models_win16g
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ --local-dir ./models_win12g

# 32 GB GPU (RTX 5090 — CPU에서 ~28초 비트 무손실 변환):
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./hf_muse_nvfp4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./hf_dflash_nvfp4
python3 tools/blackwell/convert_hf_muse_glimmer_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf --preset nvfp4
python3 tools/blackwell/convert_hf_dflash_blackwell.py \
  ./hf_dflash_nvfp4 ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf --mode NVFP4
python3 tools/blackwell/convert_hf_mmproj_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf
```

### 3. 추론 · 프리필 벤치마크 · OpenAI 서버 실행

> Windows에서는 `"$BXD"` 대신 `.\bxd.exe`(사전 빌드) 또는 `.\build-cuda\Release\bxd.exe`(소스 빌드)를 사용하세요.

```bash
# 1A. Gemma 4 31B 16 GB 소비자 GPU 실행 (방법 1 Win16G 번들)
#     12 GB는 ./gemma4_win12g/gemma4-31b-win12g-dflash.gguf + gemma4-31b-dflash-vtq-t3.gguf 사용
"$BXD" run \
  --model ./gemma4_win16g/gemma4-31b-win16g-dflash.gguf \
  --drafter ./gemma4_win16g/gemma4-31b-dflash-nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "파이썬으로 이진 탐색을 구현해 주세요."

# 1B. Gemma 4 31B 32 GB GPU / DGX Spark 실행 (방법 2 순수 NVFP4 -> ./out/)
"$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter ./out/gemma4-31b-dflash-nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "파이썬으로 이진 탐색을 구현해 주세요."

# 2. 순수 프리필 벤치마크 (BXD_W4A4_MODE=1 기본 Zero-KLD | MODE=2 All 1-Term)
BXD_W4A4_MODE=2 "$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter none --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 --reps 3

# 3A. 16 GB 소비자 GPU OpenAI HTTP/SSE 서버 + 내장 웹 UI (텍스트 + 툴콜링 + 27L 비전)
"$BXD" serve \
  --model ./gemma4_win16g/gemma4-31b-win16g-dflash.gguf \
  --drafter ./gemma4_win16g/gemma4-31b-dflash-vtq-t3.gguf \
  --mmproj ./gemma4_win16g/gemma4-vision-f16.gguf \
  --ctx 16384 --host 0.0.0.0 --port 8080

# 3B. 32 GB GPU / DGX Spark 다중 요청 연속 배칭 OpenAI 서버 + 내장 웹 UI
#     (동시성 자동 최적화 + Paged Radix CoW NVFP4+FWHT KV)
"$BXD" serve \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --parallel auto --kv-nvfp4 --ctx 65536 --host 0.0.0.0 --port 8080

# 4. 고동시성 Batched DFlash-2 벤치마크 (기본 안전 상한 c=64 | --unlock-concurrency로 최대 c=128)
BXD_W4A4_MODE=2 "$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --parallel 128 --unlock-concurrency --kv-nvfp4 --ctx 65536 --temp 0.0 --no-relax \
  --prompt "파이썬으로 이진 탐색을 구현해 주세요."
```

### 4. 멀티 프로토콜 서빙 (Claude Code · Codex CLI · Ollama · Router Mode) 및 이기종 멀티 GPU

단일 `bxd serve` 프로세스가 **OpenAI**, **Anthropic**, **Ollama** 프로토콜과 외부 CDN 없는 한/영 웹 UI(`http://127.0.0.1:8080/`)를 동일 포트에서 동시에 제공합니다. 소켓을 먼저 바인딩해 로딩 중에도 `/health`가 `503 {"status":"loading"}` → 준비 완료 시 `200 {"status":"ok"}`로 즉시 응답합니다.

```bash
# 1. Claude Code 무프록시 직결 (네이티브 Anthropic Messages API: /v1/messages, /v1/messages/count_tokens)
bxd serve ./gemma4_win16g --alias gemma4-31b --port 8080
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=bxd claude --model gemma4-31b

# 2. Codex CLI & OpenAI Responses API (/v1/responses + previous_response_id 대화 상태 저장소)
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=bxd codex -m gemma4-31b

# 3. Ollama 호환 클라이언트 직결 (/api/tags, /api/ps, /api/show, /api/chat, /api/generate)
OLLAMA_HOST=http://127.0.0.1:8080

# 4. Router Mode: 모델 디렉터리를 스캔하고 요청에 따라 VRAM 자동 비우기 + 온디맨드 핫스왑
bxd serve --models-dir ./models --parallel auto --kv-nvfp4 --port 8080
#   수동 제어: POST /v1/models/load {"model":"<id>"} | POST /v1/models/unload

# 5. 이기종 멀티 GPU 비대칭 분할 (예: RTX 5090 32GB + RTX 5060 Ti 16GB)
#    비대칭 TP=2 (대역폭·VRAM 자동 가중 GQA/FFN/Vocab 샤딩, 또는 수동 --tensor-split 75,25):
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --tensor-split auto --kv-nvfp4 --port 8080
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --tensor-split 75,25 --kv-nvfp4 --port 8080
#    VRAM 비례 파이프라인 병렬 (2..N대 이기종 GPU 자동 레이어 분배):
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --pp --tensor-split auto --port 8080
```

---

## HuggingFace 사전 양자화 및 변환 모델

- **12 GB / 16 GB 소비자 `NVFP4+VTQ` 번들**: **Google Gemma 4 31B Dense (`v0.3.0`)**와 **Meta Muse-Glimmer 1.5 30B** 사전 변환본을 HuggingFace에서 바로 받을 수 있습니다.
  - 각 번들에는 메인 GGUF, `DFlash`/`DFlash-2` 드래프터, 비전 `mmproj`가 함께 포함됩니다.
- **32 GB+ / DGX Spark 순수 `NVFP4` 체크포인트**: `tools/blackwell/` 스크립트로 HuggingFace 원본에서 CPU 약 30초 만에 직접 변환합니다.
  - 원본 저장소: `nvidia/Gemma-4-31B-IT-NVFP4` + `z-lab/gemma-4-31B-it-DFlash`, 또는 `meta-models/Muse-Glimmer-1.5-30B-NVFP4`.

| 대상 GPU 티어 | 가중치 구성 | 다운로드 / HuggingFace 저장소 | 메인 용량 | 비고 |
| :--- | :--- | :--- | ---: | :--- |
| **Gemma 4 31B — RTX 5090 32GB / Spark** *(24GB+)* | **순수 `NVFP4`** (`4.50 bpw`) | [`nvidia/Gemma-4-31B-IT-NVFP4`](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4) 변환 (`--preset nvfp4`) | **`16.10 GiB`** | ModelOpt `NVFP4` 복사 + BF16 Attn/Embd → `NVFP4` · **`776.3 tok/s`** 무손실 · **`256K`** Full-VRAM |
| **Gemma 4 31B — 16 GB 소비자** *(Win WDDM / Linux)* ⭐ | **`Win16G-DFlash`** (`NVFP4+VTQ`, `3.34 bpw`) | [`karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) | **`11.95 GiB`** | 16GB 0% 오프로딩 (+DFlash `825`/`573 MiB` + 27L 비전 `1.07 GiB`) · **`261.0 tok/s`** |
| **Gemma 4 31B — 12 GB / 16 GB 64K** *(Win / Linux)* | **`Win12G-DFlash`** (`NVFP4+VTQ`, `2.87 bpw`) | [`karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | **`10.24 GiB`** | DFlash `VTQ_T3`(`573 MiB`) + 27L 비전 `F16`(`1.07 GiB`) 포함 · **`228.4 tok/s`** |
| **Muse 30B — RTX 5090 32GB / DGX Spark** *(24GB+)* | **순수 `NVFP4`** (`4.50 bpw`) | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) CPU 28초 변환 | **`14.61 GiB`** | Meta QAT 100% 비트 일치 · **`1,034.5 tok/s`**(5090) · **`172.6 tok/s`**(Spark) |
| **Muse 30B — RTX 5060 Ti / 5080 16GB** *(Win WDDM)* ⭐ | **`Win16G`** (`NVFP4+VTQ`, `3.85 bpw`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | NVFP4 Attn/Head + `VTQ_T3P5` FFN (`18.93 dB`) · DF2 포함 **`13.94 GiB`** |
| **Muse 30B — RTX 5070 12GB** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash`** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | `3.22 bpw` AR (`33.8 tok/s`) · `2.94 bpw` +DF2 `VTQ_T3` (`10.57 GiB`) |
| **Muse 30B — 16 GB 무검열** *(Win WDDM)* | **`Win16G` 무검열** (`NVFP4+VTQ`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.50 GiB`** | [`OpenUncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored)([`melkorvp`](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4)) · `o_proj 1.00%` + DF2 + 50L 비전 |
| **Muse 30B — 12 GB 무검열** *(Win WDDM / Linux)* | **`Win12G` 무검열** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.44` / `9.54 GiB`** | 동일 무검열 베이스(`KL=0.017`, MMLU `87.7%`) · DF2 `VTQ_T3` 포함 *(5090: `melkorvp --preset nvfp4`)* |

### 멀티 모델 Dense `NVFP4` & `NVFP4+VTQ` 스위트 (공식 원본 & 비검열)

- **번들 구성**: 아래 모든 저장소에 Blackwell 네이티브 **`NVFP4` `DFlash` / `Companion`** 투기 드래프터와 `SHA256SUMS.txt`가 포함됩니다.
- **`Llama-3.3-70B` 아웃라이어 흡수**: `tools/blackwell/convert_hf_dense_blackwell.py`의 **Constant-RMS Norm Absorption**을 적용했습니다.
  - 양자화 전 FP32 수학적 동치로 `37.48×` 프리놈 아웃라이어를 흡수하며 사전 양자화 ModelOpt NVFP4 복사를 자동 우회합니다.
- **단일 32 GB RTX 5090 풀-VRAM**: **70.6B `Win32G-NVFP4-VTQ` (`27.95 GiB`, `--preset nvfp4 --ffn-type VTQ_T3`) + `Llama-3.2-1B` (`671 MiB`)**를 **100% 풀-VRAM**으로 실행합니다.

| 모델군 | 변형 | 허깅페이스 저장소 | 양자화 티어 및 번들 드래프터 | 대상 Blackwell GPU 티어 |
| :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | 공식 원본 | [`karwin7664/BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | 순수 `NVFP4` **`6.25 GiB`** + `DFlash NVFP4` `390 MiB` | **1× RTX 5070 12GB / 5060 Ti 16GB / 5080 / 5090** (100% 풀-VRAM + DFlash) |
| **Gemma 4 12B** | 비검열 (Heretic) | [`karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | 순수 `NVFP4` **`6.25 GiB`** + `DFlash NVFP4` `390 MiB` | **1× RTX 5070 12GB / 5060 Ti 16GB / 5080 / 5090** (100% 풀-VRAM + DFlash) |
| **Gemma 4 31B** | 공식 원본 | [`karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | 순수 `NVFP4` `16.10 GiB` · `Win16G` `13.98 GiB` + `DFlash NVFP4` `824 MiB` / `VTQ` `756 MiB` | **RTX 5090 32GB / DGX Spark** (`NVFP4`) & **RTX 5060 Ti / 5080 16GB** (`Win16G`) |
| **Gemma 4 31B** | 비검열 (Heretic) | [`karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | 순수 `NVFP4` `16.10 GiB` · `Win16G` `13.98 GiB` + `DFlash NVFP4` `824 MiB` / `VTQ` `756 MiB` | **RTX 5090 32GB / DGX Spark** (`NVFP4`) & **RTX 5060 Ti / 5080 16GB** (`Win16G`) |
| **Qwen3-32B** | 공식 원본 | [`karwin7664/BX-Qwen3-32B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) | 순수 `NVFP4` `17.17 GiB` · `Win16G` **`13.14 GiB`** + `DFlash NVFP4` `1.35 GiB` + `0.6B` `326 MiB` | **RTX 5090 32GB** (`NVFP4`) & **RTX 5060 Ti / 5080 16GB** 풀-VRAM (`Win16G`) |
| **Qwen3-32B** | 비검열 (Abliterated) | [`karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | 순수 `NVFP4` `17.17 GiB` · `Win16G` **`13.14 GiB`** + `DFlash NVFP4` `1.35 GiB` + `0.6B` `326 MiB` | **RTX 5090 32GB** (`NVFP4`) & **RTX 5060 Ti / 5080 16GB** 풀-VRAM (`Win16G`) |
| **Llama-3.3-70B** | 공식 원본 | [`karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) | 순수 `NVFP4` `36.97 GiB` · **`Win32G`** **`27.95 GiB`** + `Llama-3.2-1B NVFP4` `671 MiB` | **1× RTX 5090 32GB** 100% 풀-VRAM (`Win32G`) · **RTX PRO 6000 96GB / DGX Spark** (`NVFP4`) |
| **Llama-3.3-70B** | 비검열 (Abliterated) | [`karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | 순수 `NVFP4` `36.97 GiB` · **`Win32G`** **`27.95 GiB`** + `Llama-3.2-1B NVFP4` `671 MiB` | **1× RTX 5090 32GB** 100% 풀-VRAM (`Win32G`) · **RTX PRO 6000 96GB / DGX Spark** (`NVFP4`) |

---

## 핵심 아키텍처

### 1. 제로-마찰 실사용성 · 멀티 프로토콜 서빙 & 이기종 멀티 GPU (`v0.4.0`)

- **내장 모델 허브 & 번들 자동 탐지**:
  - `bxd pull` / `bxd list` / `bxd rm`으로 HuggingFace GGUF 번들을 직접 내려받고 관리합니다(argv 안전 `curl`, 프로세스 인자에 노출되지 않는 stdin `HF_TOKEN` 인증, 순수 C++20 FIPS 180-4 SHA-256 무결성 검증).
  - 위치 인자(`bxd serve ./dir`, `bxd chat hf:org/repo`)만으로 형제 `DFlash` 드래프터·`Vision` `mmproj`를 자동 탐지(`--no-drafter` / `--no-vision`으로 비활성화)하고 VRAM 맞춤 `--ctx auto`를 기본 적용합니다. `.toml`/`.json` `--config` 파일, 표준 `BXD_*` 환경 변수, 오타 플래그 Levenshtein 제안, VRAM 부족 시 제로-VRAM suffix 드래프터 자동 폴백을 지원합니다.
- **멀티 프로토콜 네이티브 서빙 (프록시 불필요)**:
  - **Anthropic Messages API**: `/v1/messages`(SSE 스트리밍 `message_start`/`content_block_*`/`message_delta`/`message_stop`, `thinking` 블록, `tool_use`/`tool_result`, Base64 비전) + `/v1/messages/count_tokens` + `x-api-key` 인증으로 **Claude Code**에 바로 연결합니다.
  - **OpenAI Responses API**: `/v1/responses` 및 `GET/DELETE /v1/responses/{id}`, 256개 LRU `previous_response_id` 상태 저장소, `reasoning: {effort}`, `function_call`/`function_call_output` 스트리밍으로 **Codex CLI**를 네이티브 지원합니다.
  - **Ollama 호환 API**: `/api/tags`, `/api/ps`, `/api/version`, `/api/show`, `/api/chat`, `/api/generate` (NDJSON 스트리밍).
  - **운영·Router Mode**: 조기 소켓 바인딩(`/health 503 {"status":"loading"}` → `200 {"status":"ok"}`), `/props`, `--cors-origin`, `--models-dir` 온디맨드 VRAM 비우기·핫스왑(`/v1/models/load`, `/v1/models/unload`), 동적 동시 연결 한도 `max(128, slots*2)`, `<= 1초` 즉시 안전 종료.
- **최신 무의존 한/영 웹 UI & 한글 IME 안전 `bxd chat` 터미널 REPL**:
  - 다크/라이트 테마, 한/영 i18n, 한글/CJK IME Enter 조합 보호, 다중 대화 사이드바(`localStorage` + `.md`/`.json` 내보내기), 마크다운·코드 복사, 접이식 Thinking 타이머, 중지/재생성/편집, 드래그 앤 드롭·`Ctrl+V` 비전 업로드, Router Mode 모델 전환기를 단일 바이너리에 내장했습니다.
  - `bxd chat`은 Windows `ReadConsoleW` UTF-8 한글 입력, 대화 기록 손실 없는 턴 단위 `Ctrl+C` 생성 취소, 멀티라인 `\` / `"""` 입력, 롤링 컨텍스트 자동 정리, 전체 슬래시 명령(`/temp` `/top-p` `/top-k` `/min-p` `/repeat-penalty` `/max-tokens` `/thinking` `/retry` `/undo` `/save` `/load` `/image` `/context` `/stats`)을 지원합니다.
- **이기종 멀티 GPU 비대칭 분할 (`--devices 0,1 --tensor-split auto|75,25`)**:
  - **비대칭 TP=2**: 서로 다른 용량·대역폭 GPU 조합(예: `RTX 5090 32GB + RTX 5060 Ti 16GB`)에서 실시간 대역폭·여유 VRAM 비율(또는 사용자 지정 `--tensor-split 75,25`)에 맞춰 정수 GQA 그룹을 보존한 KV 헤드, `ffn_align` 정렬 FFN, 8-정렬 Vocab을 비대칭 샤딩해 하위 GPU의 50:50 병목을 해소합니다.
  - **VRAM 비례 파이프라인 병렬 (`--pp`)**: 각 GPU의 여유 VRAM(또는 `--tensor-split`)에 비례해 누적 가중치 바이트 기준으로 레이어 스테이지를 자동 분할합니다.

### 2. 연속 배칭 · Paged Radix CoW KV & `NVFP4+FWHT` (`v0.3.1`)

- **64-토큰 Paged Copy-on-Write Radix KV 풀 (`KvPagePool`)**:
  - 다중 슬롯 간 동일한 시스템·접두사 프롬프트를 제로 카피 페이지 참조로 공유하고, 하이브리드 SWA 서브슬라이스 스냅샷·LRU 축출·원자적 사전 할당 롤백을 지원합니다.
  - 공유 접두사 TTFT를 **`2.44×`**(RTX 5090), **`6.34×`**(DGX Spark), **`3.12×`**(RTX 5060 Ti) 단축합니다(KV 축출 `0`회).
- **`NVFP4+FWHT` KV 캐시 (`--kv-nvfp4`, `0.5625 B/elem`)**:
  - 고속 월시-아다마르 변환(FWHT-128) 기반 블록-16 `E2M1×2 + UE4M3` KV 캐시로 `INT8` 대비 KV 메모리를 **`-44.6%`** 절감합니다.
  - 단일 32 GB RTX 5090에서 `c=128 ctx=64K`(`6.55 GiB` KV)를 `27.86 / 30.61 GiB` 100% 풀-VRAM 상주시키고 16 GB 소비자 GPU에서도 `c=8`/`c=16` 다중 요청을 안정 구동합니다.
- **가변형 VRAM 적응 동시성 (`--parallel auto` / `--unlock-concurrency`)**:
  - GPU·OS VRAM 예산에 맞춰 `0%` 오프로딩 안전 상한(`1..64`)을 자동 산출하며, `--unlock-concurrency`(`BXD_UNLOCK_CONCURRENCY=1`)로 최대 **`c=128`**까지 사용자가 직접 해제할 수 있습니다.
- **1-Pass 배칭 `DFlash-2` SpecTree & GPU 네이티브 검증**:
  - 모든 활성 슬롯을 단일 Blackwell `W4A4` 텐서 코어 패스(`M <= 2048`)로 묶어 처리하고, `T=0.0` 및 `T>0` SpecInfer 트리를 호스트 로짓 전송 없이 GPU에서 직접 검증(`k_specinfer_verify_sample_gpu`)합니다.
  - `k_topk_single_row_exact`로 `DFlash-2` TopK 선택을 **`9.4×`**(`2.25 ms → 0.24 ms`) 가속했습니다.
- **16 GB 소비자 실시간 VRAM 가드 & 풀 OpenAI 서빙 스택**:
  - 프리필 `max_batch` 승격 시 실시간 `cudaMemGetInfo` + Windows WDDM NVML 여유량을 교차 검증해 RTX 5060 Ti `Win16G`/`Win12G-DFlash`에서 **`96.0%–96.4%`** VRAM 실사용·`0` OOM·`0%` 오프로딩을 유지합니다.
  - HTTP/1.1 Keep-Alive, `/v1/embeddings`, `/tokenize`, `/detokenize`, `/slots`, `/metrics`, `n > 1`, `logprobs`, 스트림 중단 즉시 취소, 멀티 GPU TP=2 / PP, 분할 GGUF, LoRA 어댑터를 기본 제공합니다.

### 3. Gemma 4 31B 풀스택 & L2-가변형 Blackwell 커널 (`v0.3.0`)

- **네이티브 Gemma 4 하이브리드 어텐션 (`50L SWA1024 d=256` + `10L Global d=512 K==V`)**:
  - `d=256`/`d=512` 전용 `sm_120a` FlashPrefill 및 INT8-KV FlashDecode(`k_eq_v` 공유 `W_k` + K-전용 p-RoPE + `v_norm`).
  - `per_layer_scale`, `GeGLU` 활성화, 가중치 공유(`embed_tokens`/`lm_head`) 네이티브 지원.
- **L2-가변형 헤드 그룹 FlashPrefill 그리드**:
  - 실행 시 `cudaDevAttrL2CacheSize`를 조회합니다(`RTX 5090` 96 MB / `RTX 5060 Ti` 32 MB).
  - 글로벌 KV가 L2에 상주하면 인과 파동 균형 `grid(n_head_kv, n_q_tiles)`을, L2 초과 시 헤드 그룹 `grid(n_q_tiles, n_head_kv)`으로 전환해 동일 KV 헤드를 SM 웨이브에서 재사용합니다.
  - **RTX 5090 `32K`에서 `+8.0%`** 향상, `4K` **`10,026 tok/s`** · `32K` **`4,899 tok/s`** 달성.
- **`STS.128 + LDS.64 + LDSM.x4` Blackwell 디코드**: `NVFP4`, `VTQ`, `FITQ` 디코드 GEMV 전반에 128비트 병합 공유 메모리 파이프라인 적용.
- **네이티브 Gemma 4 추론 · 툴콜링 · 27L 비전**:
  - `<|think|>` 추론 분리(`0%` 누수) 및 `<|call:fn{...}<call|>` / `<|response:` 멀티턴 OpenAI/MCP 툴콜링.
  - `gemma4_vision` 27레이어 비전 인코더(`F16`/`MXFP8`/`NVFP4`)와 `FULL-VRAM` / `RAM-STREAM` 자동 티어링.

### 4. 순수 QAT `NVFP4` & 하드웨어 가변형 W4A4 프리필

- **순수 `NVFP4` (`4.50 bpw`, `NVFP4-SP`)**:
  - 사전 양자화된 Meta QAT / NVIDIA ModelOpt `NVFP4` 가중치(`weight` + `UE4M3` 스케일 + `scale2`)를 비트 손실 없이 리패킹합니다.
  - ModelOpt 체크포인트에서 BF16으로 남은 어텐션·공유 임베딩 텐서는 `NVFP4`로 직접 양자화합니다.
- **실기 SKU 마이크로 오토튜너**:
  - `(SM 수, L2, 최대 SMEM)` 감지 후 Layer 0에서 약 3 ms 실측을 수행합니다.
  - **Compact 2-CTA/SM** (`128×128` 1-Term / `64×128` 2-Term)과 **Large 1-CTA/SM 3-스테이지 링** (`128×256` 1-Term / `128×128` 2-Term, 512t) 중 더 빠른 타일을 자동 고정합니다.
- **메모리·퓨전 파이프라인**:
  - L1 B-캐시(`cp.async.ca`) + L1 우회 A(`cp.async.cg`), 전치 16B 스케일.
  - 1패스 `48 KiB` SMEM `SwiGLU/GeGLU+Quant`, 풀레이트 `f16_f16` FlashPrefill.
  - **`BXD_W4A4_MODE=1` (기본 Zero-KLD)**: 어텐션 2-Term Residual NVFP4 + MLP 1-Term NVFP4.
  - **`BXD_W4A4_MODE=2` (All 1-Term)**: 프리필 최대 속도 (RTX 5090 기준 Muse `2K` `16,610 tok/s`, Gemma 4 `4K` `10,026 tok/s`).

### 5. `DFlash` / `DFlash-2` 투기 디코딩 & 엔진 최적화

- **CUDA Graph SpecTree (`B=16`) & 기본 엄격 무손실 (`relax=0.0`)**:
  - 배치 불변 검증(`spec_mm=0/16`), Byte-Trie JSON 스키마 문법 강제, 자동 도메인 라우터(`--reasoning-effort auto`).
- **All-SWA DFlash 꼬리 전용 프리필 주입 (`TAIL`, `v0.3.0`)**:
  - 드래프터 전 층이 SWA일 때(예: Muse-Glimmer `DFlash-2`) `prompt_len - swa_ring_cap` 이전 접두사의 탭 추출·드래프터 주입을 생략합니다(`+12–28%` 장문 프리필).
  - `min_valid_pos` 추적으로 접두사 캐시 롤백 정합성을 보장합니다.
- **무오프로딩 활성화 버퍼 공유 (`SHARE`, `v0.3.0`)**: CPU/DMA 오프로딩이 `0%`일 때 `d_ffn_accum`과 `d_proj_tmp`를 공유해 `max_batch=4096` 기준 **`84–104 MiB`**를 절약합니다.
- **CUDA 12/13 ABI 가드 & 서빙 편의성 (`v0.3.0`)**:
  - CMake에서 활성 툴킷의 정규 `libcudart_static.a` (`CUDA::cudart_static`)를 고정 링크합니다.
  - ABI 독립형 `cudaDeviceGetAttribute`로 GPU를 감지해 CUDA 12/13 혼재 호스트의 통합 메모리 오인을 원천 차단합니다.
  - 4K 비전 임시 버퍼 순차 할당(`-45~96 MiB`) 및 시작 로그 `max_batch` 출력을 추가했습니다.
  - OpenAI/Playground 기본 `max_tokens`를 **`4096`**으로 상향했습니다(`BXD_DEFAULT_MAX_TOKENS`).

### 6. 범용 Dense GGUF & NVIDIA DGX Spark (`GB10`, `sm_121a`) 통합 메모리 최적화

- **28종 표준 GGML 양자화 포맷 전면 지원**:
  - Blackwell GPU 네이티브 커널(`k_ggml_gemv_sm120` 디코드 + cuBLAS / `k_f16_tc_sm120` 텐서 코어 프리필) 및 CPU 레퍼런스 지원.
  - `F32`, `F16`, `BF16`, `Q4_0`–`Q8_K`, `IQ1_S`–`IQ4_XS`, `TQ1_0/2_0` 및 텐서별 혼합 양자화(`Q4_K_M`, `Q5_K_M`, `Q3_K_M`) 지원.
- **범용 Dense 트랜스포머 모델**:
  - `Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`.
  - `Phi-3/4`(융합 `attn_qkv`·`ffn_up`), `DeepSeek-R1-Distill`, `EXAONE` 지원 (`Linear`/`Llama-3`/`YaRN` RoPE, `head_dim <= 512`).
- **DGX Spark (`GB10`, `sm_121a` ARM64, 128 GB LPDDR5X) 통합 메모리 아키텍처 (`v0.3.0`)**:
  - **단일 읽기 `M = 17..32` (`NP = 4`) `NVFP4-SP` & 적응형 `M = 16/32` SpecTree**:
    - 단일 LPDDR5X 가중치 스트림에서 최대 32개 투기 노드를 한 번에 검증합니다(`M6/16/32 diff = 0.0e+00`).
    - 분기가 많은 산문·장거리 문법 점프에서는 `M = 32`를 열고 15토큰 선형 구간에서는 `M = 16`(`NP = 2`)을 유지합니다.
    - 영문 향상: 코드 **`+20.9%`**(`155.4 tok/s`), 자유 JSON **`+5.4%`**(`83.9 tok/s`), 산문 **`+4.1%`**(`52.0 tok/s`).
    - 한국어 향상: 코드 **`+14.7%`**(`154.1 tok/s`), 스키마 JSON **`+8.0%`**(`84.1 tok/s`).
  - **Zero-Copy 매핑 GPU 토큰 임베딩 게더 (`k_gather_dequant_nvfp4_embd_f32`)**:
    - `embed_tokens`를 `sm_121a` 주소 공간에 직접 매핑(`cudaHostRegisterMapped`)하고 타깃·드래프터 CUDA Graph 내부에서 `NVFP4` 역양자화 + 입력 RMSNorm을 융합합니다.
    - CPU 게더·H2D·스핀 대기를 제거해 단문 TTFT를 **`+9.3%`** 단축했습니다.
  - **24 MB L2 적응형 프리필 청크 (`1024` `< 24K` / `2048` `>= 24K`)**:
    - 단중문 구간(`1024` 청크): `24 MB` L2 적중률 극대화 — `2K` **`3,549.2 tok/s`**(`+10.1%`), `4K` **`3,423.9 tok/s`**(`+8.5%`), `16K` **`3,079.7 tok/s`**(`+6.1%`).
    - 장문 구간(`>= 24K`, `2048` 청크): 전역 KV 스윕 횟수를 절반으로 절감 — `32K` **`2,743.9 tok/s`**, `64K` **`2,255.1 tok/s`**.

---

## 다중 요청 연속 배칭 실측 벤치마크 (`v0.3.1` — Muse-Glimmer 1.5 30B)

모든 다중 요청 측정은 표준 `sparkDash` EN + `sparkDash-KO` 규약(`--no-relax` 100% 무손실 투기 검증, `T=0.0`·`T=0.7` 분리, `NVFP4+FWHT` KV, `0%` CPU/PCIe 오프로딩, KV 축출 `0`회)으로 실측했습니다. **`RTX 5060 Ti 16GB`** 소비자 회귀·다중 요청 전체 실측(`Win16G` `c=1..8`, `Win12G-DFlash` `c=1..16`, `96.0%–96.4%` VRAM `0` OOM, `c=1` 회귀 없음)을 포함한 버전별 전체 아카이브는 **[`docs/benchmarks_v0.3.1.md`](docs/benchmarks_v0.3.1.md)**에서 확인할 수 있습니다.

### 1. RTX 5090 32GB — 다중 요청 스케일링 (`c=128` 무손실 `10,104.4 tok/s` 돌파)

측정 환경: **`1× NVIDIA GeForce RTX 5090 32GB`** (`sm_120a`, 순정 `575W` FE, `170 SMs`, `3090 MHz`, `Muse-Glimmer 1.5 30B` 순수 `NVFP4` + `DFlash-2 NVFP4`, `NVFP4+FWHT` KV, `0%` 오프로딩).

<p align="center">
  <img src="docs/bench_v0.3.1_multireq_rtx5090_ko.png" alt="BlackwellXceed-Dense v0.3.1 RTX 5090 32GB 다중 요청 실측 벤치마크" width="760" />
</p>

- **풀-VRAM KV 용량 (`NVFP4+FWHT`, 축출 `0`회)**:
  - `c=64 ctx=32K`: **`21.30 / 30.61 GiB`** (`NVFP4+FWHT KV 2.64 GiB`, 여유 `9.31 GiB`).
  - `c=128 ctx=64K`: **`27.86 / 30.61 GiB`** (`KV 6.55 GiB`, 여유 `2.75 GiB`).
- **라이브 `bxd serve --parallel auto --kv-nvfp4` (+ 50L 비전 stream)**:
  - 동시 HTTP/1.1 SSE 코드: **`2,738.5 tok/s`** (`c=16`, `TTFT 108.0 ms`; `T=0.7`: `2,425.4`), **`3,495.6 tok/s`** (`c=32`, `135.7 ms`), **`4,686.5 tok/s`** (`c=64`, `261.8 ms`).
- **공유 접두사 Radix CoW (`16` 클라이언트)**: Cold `352.4 ms` → Warm **`144.6 ms`** (**`2.44×` TTFT 가속**, `94,656` 캐시 토큰).

| 동시성 (`T=0.0`, `--no-relax`, 무손실) | 모드 | 구조화 (`슬롯당`, `E[τ]`) | 코드 (`슬롯당`, `E[τ]`) | 산문 (`슬롯당`, `E[τ]`) | 순수 AR (`--drafter none`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`c = 1`** | `M1` | **`1,006.3`** (`1,006.3`, `15.94`) | **`928.6`** (`928.6`, `14.50`) | **`306.0`** (`306.0`, `4.81`) | `93.0` |
| **`c = 16`** *(KO: 코드 `2,617.0` / 산문 `1,332.4`)* | `M1` | **`6,580.9`** (`411.3`, `15.94`) | **`2,847.8`** (`178.0`, `8.15`) | **`1,916.8`** (`119.8`, `3.56`) | `1,176.7` |
| **`c = 32`** | `M1` | **`7,843.1`** (`245.1`, `15.94`) | **`4,036.8`** (`126.2`, `7.43`) | **`2,920.4`** (`91.3`, `3.40`) | `1,860.3` |
| **`c = 64`** *(`INT8` KV: `8,688.8 / 5,261.0 / 4,033.4`)* | `M1` | **`8,580.0`** (`134.1`, `15.94`) | **`4,855.2`** (`75.9`, `6.97`) | **`4,078.0`** (`63.7`, `3.27`) | `3,281.2` |
| **`c = 64` (`MODE=2`)** | `M2` | **`9,517.1`** (`148.7`, `15.94`) | **`5,136.3`** (`80.3`, `7.11`) | **`4,109.3`** (`64.2`, `3.21`) | `3,281.2` |
| **`c = 128` (`ctx=64K`, `T=0.7`: `8,923.9 / 5,453.5 / 4,481.1`)** | `M1` | **`9,010.2`** (`70.4`, `15.00`) | **`5,777.5`** (`45.1`, `6.89`) | **`4,741.3`** (`37.0`, `3.12`) | `5,038.0` |
| **`c = 128` (`ctx=64K, MODE=2`)** | `M2` | **`10,104.4`** (`78.9`, `15.00`) | **`6,291.3`** (`49.2`, `6.85`) | **`5,156.9`** (`40.3`, `3.09`) | `5,038.0` |

### 2. NVIDIA DGX Spark (`GB10`, `sm_121a` ARM64, 128 GB 통합 메모리) — 다중 요청 스케일링 (`2,483.8 tok/s` 무손실)

측정 환경: **`1× NVIDIA GB10 (DGX Spark P4242, ARM64 / aarch64)`** (`sm_121a`, `48 SMs`, `2,535 MHz`, `128 GB` 통합 LPDDR5X, `Muse-Glimmer 1.5 30B` 순수 `NVFP4` + `DFlash-2 NVFP4`, `NVFP4+FWHT` KV, `0%` 오프로딩).

<p align="center">
  <img src="docs/bench_v0.3.1_multireq_dgx_spark_ko.png" alt="BlackwellXceed-Dense v0.3.1 NVIDIA DGX Spark GB10 다중 요청 실측 벤치마크" width="760" />
</p>

- **128 GB 통합 메모리 KV 여유량 (축출 `0`회)**:
  - `c=64 ctx=64K`: **`22.12 GiB`** · `c=128 ctx=64K`: **`28.56 GiB`** (가용 `113+ GiB` 중 **`84 GiB+` 여유** — `c=128` 및 `512K+` 초장문 KV까지 여유 상주).
- **순수 프리필 (`NVFP4+FWHT`, Best-of-3)**:
  - `MODE=1`: `4K` **`3,319.1`** · `16K` **`3,033.1`** · `32K` **`2,711.1 tok/s`**.
  - `MODE=2`: `4K` **`3,457.5`** · `16K` **`3,137.6`** · `32K` **`2,818.2 tok/s`**.
- **라이브 `bxd serve --parallel auto --kv-nvfp4` (+ 50L 비전 `FULL-VRAM`, `ctx=64K`)**:
  - 동시 SSE 코드: **`617.5 tok/s`** (`c=16`, `TTFT 337.4 ms`; `T=0.7`: `617.4`), **`954.1 tok/s`** (`c=32`, `725.8 ms`), **`1,365.0 tok/s`** (`c=64`, `946.3 ms`).
- **공유 접두사 Radix CoW (`16` 클라이언트)**: Cold `1,113.0 ms` → Warm **`175.5 ms`** (**`6.34×` TTFT 가속**, `106,112` 캐시 토큰).

| 동시성 (`T=0.0`, `--no-relax`, 무손실) | 모드 | 구조화 (`슬롯당`, `E[τ]`) | 코드 (`슬롯당`, `E[τ]`) | 산문 (`슬롯당`, `E[τ]`) | 순수 AR (`--drafter none`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`c = 1`** *(KO: `172.8` / `127.0` / `33.9`)* | `M1` | **`173.2`** (`173.2`, `15.94`) | **`156.3`** (`156.3`, `14.50`) | **`48.4`** (`48.4`, `4.55`) | `13.6` |
| **`c = 16`** *(KO: 코드 `665.8` / 산문 `301.4`)* | `M1` | **`1,651.0`** (`103.2`, `15.94`) | **`691.6`** (`43.2`, `8.67`) | **`465.2`** (`29.1`, `3.89`) | `199.0` |
| **`c = 32`** | `M1` | **`2,197.3`** (`68.7`, `15.94`) | **`981.6`** (`30.7`, `8.22`) | **`784.4`** (`24.5`, `3.61`) | `362.8` |
| **`c = 64`** *(`INT8` KV: `2,264.6 / 1,370.9 / 1,088.9`)* | `M1` | **`2,253.8`** (`35.2`, `15.94`) | **`1,297.2`** (`20.3`, `7.20`) | **`1,091.0`** (`17.1`, `3.30`) | `593.4` |
| **`c = 64` (`MODE=2`)** | `M2` | **`2,483.8`** (`38.8`, `15.94`) | **`1,523.3`** (`23.8`, `7.80`) | **`1,129.1`** (`17.6`, `3.32`) | `593.4` |
| **`c = 128` (`ctx=64K`)** | `M1` | **`2,233.6`** (`17.5`, `15.00`) | **`1,572.6`** (`12.3`, `7.01`) | **`1,267.2`** (`9.9`, `3.00`) | **`1,012.3`** *(74.6× AR!)* |
| **`c = 128` (`ctx=64K, MODE=2`)** | `M2` | **`2,470.4`** (`19.3`, `15.00`) | **`1,682.1`** (`13.1`, `6.49`) | **`1,324.7`** (`10.4`, `3.09`) | **`1,012.3`** |

> **소비자 16 GB / 12 GB (`RTX 5060 Ti 16GB`) `v0.3.1` 아카이브**: **[`docs/benchmarks_v0.3.1.md`](docs/benchmarks_v0.3.1.md)**에 전 항목 수록 — `Win16G + DF2 VTQ_T3` `c=8` **`553.7 / 240.9 / 149.8 tok/s`** (라이브 SSE **`256.7 tok/s`**, Radix CoW **`2.58×`**, `15,720 / 16,311 MiB` `96.4%` VRAM `0` OOM), `Win12G-DFlash + DF2 VTQ_T3` `c=16` **`700.2 / 286.3 / 202.2 tok/s`** (라이브 SSE **`271.7 tok/s`**, Radix CoW **`3.12×`**), `c=1` 산문 `+9.9%–13.4%` 향상 및 `0%` 오프로딩 검증 완료.

---

## Gemma 4 31B Dense 실측 벤치마크 (`v0.3.0`)

### 1. Gemma 4 31B VRAM 배치 및 최대 INT8 KV 용량 (`0%` 오프로딩)

Gemma 4 31B (`50` Local SWA `win=1024, d=256` + `10` Global `d=512, K==V`)는 대칭 **`INT8`** KV 캐시를 사용합니다.

- **타깃 31B INT8 KV**: 고정 SWA **`636.5 MiB`** + **`1K 토큰당 41.25 MiB`** (`256K`에서 순정 FP16 `220.0 GiB` 대비 **`209.1 GiB` 절감**).
  - 길이별 용량: `4K=802 MiB`, `16K=1.27 GiB`, `32K=1.91 GiB`, `64K=3.20 GiB`, `128K=5.78 GiB`, `256K=10.93 GiB`.
- **Gemma 4 DFlash 드래프터 (5L, `B=16`)**: `NVFP4` (`825 MiB` 파일 → `16K` `1,013 MiB`, `32K` `1,045 MiB`, `128K` `1,240 MiB`) 또는 `VTQ_T3` (`573 MiB` 파일 → `16K` `761 MiB`, `1K당 +2.03 MiB`).
- **27L 비전 타워 (`gemma4-vision-f16.gguf`, `1.07 GiB`)**: 32 GB `FULL-VRAM` (`1,098 MiB`) / 16 GB `RAM-STREAM` (`153 MiB` VRAM).

| GPU / OS 프리셋 | 양자화 구성 | 기본 VRAM (`ctx=4K`) | 최대 컨텍스트 (`+ DFlash`, `0%` 오프로딩) | 최대 컨텍스트 (`Pure AR`, `0%` 오프로딩) |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** *(Linux / Win)* | 순수 `NVFP4` (`4.50 bpw`, `16.10G`) | **`18.09G`** *(DF NVFP4)* / `17.13G` *(AR)* | **`128K`** (`23.3G`) ~ **`256K`** (`28.7G`, `MB=1024` 권장) | **`256K`** (`27.28 / 30.41G`, 바늘 PASS!) |
| **DGX Spark 128GB** *(ARM64)* | 순수 `NVFP4` (`4.50 bpw`, `16.10G`) | **`18.83G`** *(DF NVFP4)* / `17.86G` *(AR)* | **`256K`** (`29.48 / 116G`, +비전 Full-VRAM) | **`256K`** (`28.02 / 116G`) |
| **16 GB (Win WDDM)** | `Win16G-DFlash` (`3.34 bpw`, `11.95G`) | **`13.71G`** *(DF `T3`)* / `13.95G` *(DF `NVFP4`)* | **`16K`** *(DF `T3`)* · **`8K`** *(DF `NVFP4`)* | **`32K`** (`14.12 / 14.22G`) |
| **16 GB (Linux)** | `Win16G-DFlash` (`3.34 bpw`, `11.95G`) | **`13.71G`** *(DF `T3`)* / `13.95G` *(DF `NVFP4`)* | **`32K`** *(DF `T3`)* · **`24K`** *(DF `NVFP4`)* | **`48K`** (`14.76 / 14.98G`, 32K 바늘 PASS!) |
| **16 GB (Linux / Win)** *(초장문)* | `Win12G-DFlash` (`2.87 bpw`, `10.24G`) | **`12.00G`** *(DF `T3`)* / `12.25G` *(DF `NVFP4`)* | **`64K`** Linux *(DF `NVFP4`)* · **`48K`** Win *(DF `T3`)* | **`64K`** Win / **`80K`** Linux |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.87 bpw`, `10.24G`) | `10.46G` *(하이브리드)* | 3-Way 하이브리드 (`75~85%` VRAM FFN + PCIe/AVX2) | 3-Way 하이브리드 (`86~96%` VRAM FFN) |

### 2. RTX 5090 32GB — Gemma 4 31B 순수 `NVFP4` (`16.10 GiB` + `DFlash NVFP4` + `27L 비전 Full-VRAM`)

측정 환경: **`1× NVIDIA GeForce RTX 5090 32GB`** (`170 SMs`, `575 W`, 실측 `1,534 GB/s` GDDR7, `T=0.0`, `--no-relax`, Best-of-3, `lossless=yes`, `0%` 오프로딩, `max_batch=4096`).

<p align="center">
  <img src="docs/bench_v0.3.0_gemma4_rtx5090_ko.png" alt="BlackwellXceed-Dense v0.3.0 Gemma 4 31B RTX 5090 32GB 실측 벤치마크" width="760" />
</p>

- **무손실 DFlash `NVFP4` 피크**: **`776.32 tok/s`** EN (`9.7×`, AR `79.90`) · **`771.24 tok/s`** KO (`9.7×`, AR `79.24`) · **`576.35 tok/s`** KO 코드 (`7.4×`).
- **순수 프리필 (`L2-가변형 FlashPrefill`, Best-of-3)**:
  - **`MODE=2` (All 1-Term 최대 속도)**: `4K` **`10,026.2`** · `16K` **`7,068.3`** · `32K` **`4,899.2 tok/s`**.
  - **`MODE=1` (기본 Zero-KLD)**: `4K` **`8,718.9`** · `16K` **`6,431.4`** · `32K` **`4,590.9 tok/s`**.
- **초장문 바늘 검증 (`0%` 오프로딩)**: `128K` (+DFlash `NVFP4`, `23.3 GiB`) `104,940 tok` @ **`1,844.1 tok/s` PASS** · `256K` (Pure AR, `27.3 GiB`) `204,489 tok` @ **`1,008.3 tok/s` PASS**.
- **27L 비전 `FULL-VRAM` (`1.07 GiB`, `free_after=7.15 GiB`) + DFlash**: `640×480` → `266 soft tok` **`105.4 ms`**, **`258.17 tok/s`** (`E[τ]=4.56`, `lossless=yes`).
- **Live `bxd serve` 5/5 OpenAI API E2E PASS**: 추론 `490.5 tok/s` (`0%` 누수), 2턴 네이티브 툴콜링, 비전 Full-VRAM, JSON 스키마 문법, `default_max_tokens=4096`.

<details>
<summary><strong>전체 10-도메인 sparkDash EN &amp; KO 상세 결과 — Gemma 4 31B RTX 5090 32GB</strong></summary>

| 도메인 (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `--no-relax`) | **무손실 DFlash `NVFP4`** (`E[τ]`) | 순수 AR (`M=1`) | 순수 AR 대비 |
| :--- | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | **`776.32 tok/s`** (`13.42`) | `79.90 tok/s` | **9.7×** |
| **`sparkDash` EN — `code_c1`** | **`545.17 tok/s`** (`9.44`) | `78.48 tok/s` | **6.9×** |
| **`sparkDash` EN — `json_c1` (자유)** | **`378.20 tok/s`** (`6.54`) | `79.06 tok/s` | **4.8×** |
| **`sparkDash` EN — `json_guided_c1`** *(스키마, 무손실)* | **`324.42 tok/s`** (`6.22`) | `74.30 tok/s` | **4.4×** |
| **`sparkDash` EN — `prose_c1`** | **`229.30 tok/s`** (`3.70`) | `79.65 tok/s` | **2.9×** |
| **`sparkDash-KO` — `structured_c1`** | **`771.24 tok/s`** (`13.42`) | `79.24 tok/s` | **9.7×** |
| **`sparkDash-KO` — `code_c1`** | **`576.35 tok/s`** (`10.20`) | `77.40 tok/s` | **7.4×** |
| **`sparkDash-KO` — `json_c1` (자유)** | **`402.41 tok/s`** (`7.08`) | `77.45 tok/s` | **5.2×** |
| **`sparkDash-KO` — `json_guided_c1`** *(스키마, 무손실)* | **`368.86 tok/s`** (`7.50`) | `73.32 tok/s` | **5.0×** |
| **`sparkDash-KO` — `prose_c1`** | **`150.09 tok/s`** (`2.52`) | `79.06 tok/s` | **1.9×** |

</details>

### 3. RTX 5060 Ti 16GB — Gemma 4 31B `Win16G-DFlash` (`11.95 GiB`) & `Win12G-DFlash` (`10.24 GiB`)

측정 환경: **`1× NVIDIA GeForce RTX 5060 Ti 16GB`** (`36 SMs`, `180 W`, `448 GB/s` GDDR7, `T=0.0`, `--no-relax`, Best-of-3, `lossless=yes`, `0%` 오프로딩).

<p align="center">
  <img src="docs/bench_v0.3.0_gemma4_rtx5060ti_ko.png" alt="BlackwellXceed-Dense v0.3.0 Gemma 4 31B RTX 5060 Ti 16GB 실측 벤치마크" width="760" />
</p>

- **무손실 DFlash `NVFP4` 피크 (`Win16G-DFlash`)**: **`249.41 tok/s`** EN (`9.3×`) · **`261.04 tok/s`** KO (`9.8×`) · **`188.17 tok/s`** KO 코드 (`7.1×`).
- **순수 프리필 (`Win16G-DFlash`, MXFP8 185T 스트립, Best-of-3)**: `4K` **`1,134.8`** · `16K` **`875.5`** · `32K` **`678.4 tok/s`**.
- **장문 바늘 검증 (`0%` 오프로딩)**: `16K` (+DF `NVFP4`) **`811.3 tok/s` PASS** · `24K` (+DF `VTQ_T3`) **`685.9 tok/s` PASS** · `32K` (Pure AR) **`733.4 tok/s` PASS**.
- **27L 비전 `RAM-STREAM` (`153 MiB` VRAM, `free_after=254.7 MiB`) + DFlash**:
  - `640×480` → `266 soft tok` **`225.0 ms`**, **`93.72 tok/s`** (`E[τ]=4.57`, `lossless=yes`), Live `bxd serve` 5/5 E2E PASS (`15.66 GiB` 피크).
- **`Win12G-DFlash` (`2.87 bpw`, `10.24 GiB` + DF `VTQ_T3` `573 MiB`)**: EN `structured` **`228.37`** (`E[τ]=11.59`) · `code` **`168.08`** (`8.23`) · `prose` **`78.75 tok/s`** (`3.54`, `lossless=yes`).

<details>
<summary><strong>전체 10-도메인 sparkDash EN &amp; KO 상세 결과 — Gemma 4 31B RTX 5060 Ti 16GB</strong></summary>

| 도메인 (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `--no-relax`) | **`Win16G-DFlash` + DF `NVFP4`** (`E[τ]`) | 순수 AR (`M=1`) | 순수 AR 대비 |
| :--- | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | **`249.41 tok/s`** (`13.42`) | `26.79 tok/s` | **9.3×** |
| **`sparkDash` EN — `code_c1`** | **`170.61 tok/s`** (`8.79`) | `26.62 tok/s` | **6.4×** |
| **`sparkDash` EN — `json_c1` (자유)** | **`116.46 tok/s`** (`6.22`) | `26.58 tok/s` | **4.4×** |
| **`sparkDash` EN — `json_guided_c1`** *(스키마, 무손실)* | **`124.32 tok/s`** (`6.89`) | `26.16 tok/s` | **4.8×** |
| **`sparkDash` EN — `prose_c1`** | **`72.57 tok/s`** (`3.49`) | `26.63 tok/s` | **2.7×** |
| **`sparkDash-KO` — `structured_c1`** | **`261.04 tok/s`** (`14.17`) | `26.56 tok/s` | **9.8×** |
| **`sparkDash-KO` — `code_c1`** | **`188.17 tok/s`** (`10.20`) | `26.44 tok/s` | **7.1×** |
| **`sparkDash-KO` — `json_c1` (자유)** | **`127.53 tok/s`** (`6.89`) | `26.44 tok/s` | **4.8×** |
| **`sparkDash-KO` — `json_guided_c1`** *(스키마, 무손실)* | **`128.67 tok/s`** (`7.29`) | `26.03 tok/s` | **4.9×** |
| **`sparkDash-KO` — `prose_c1`** | **`51.77 tok/s`** (`2.50`) | `26.53 tok/s` | **2.0×** |

</details>

---

## Muse-Glimmer-1.5-30B VRAM 배치 및 실측 벤치마크

RTX 5090, RTX 5060 Ti 16GB 및 NVIDIA DGX Spark (`GB10`, `sm_121a`)의 `Muse-Glimmer-1.5-30B` 핵심 수치입니다. 상세 VRAM 배치, 차트, 10-도메인 결과는 아래 항목을 펼쳐 확인하세요.

- **RTX 5090 32GB (순수 `NVFP4`)**: **`16,610.2 tok/s`** (`2K`) / **`15,842.6 tok/s`** (`4K`) 프리필, **`1,034.53 tok/s`** 무손실 `DFlash-2` (`11.1×`), **`94.36 tok/s`** AR, **`28.34 ms`** 50L 비전.
- **RTX 5060 Ti 16GB (`Win16G` / `Win12G-DFlash`)**: **`3,689.2 tok/s`** (`NVFP4` 4K) / **`1,699.0 tok/s`** (`Win16G` 4K), **`273.97–295.26 tok/s`** 무손실 `DFlash-2`.
- **DGX Spark 128GB (`GB10` ARM64, 순수 `NVFP4`)**: **`3,549.2 tok/s`** (`2K`) / **`2,255.1 tok/s`** (`64K`) 프리필, **`172.63 tok/s`** 무손실 `DFlash-2` (`12.7×`), **`512K+`** 통합 메모리 동시 상주.

<details>
<summary><strong>1. Muse-Glimmer-1.5-30B VRAM 배치 및 최대 INT8 KV 용량 (0% 오프로딩)</strong></summary>

`bxd`는 `embed_tokens` (`0.70 GiB`)를 Host RAM에 배치(`0.00 GiB` VRAM, `O(1)` 조회)하고 타깃 KV(`39` SWA `win=2048` + `13` Global)를 대칭 **`INT8`**로 압축합니다.

- **타깃 30B INT8 KV**: 고정 SWA `50.8 MiB` + **`1K 토큰당 6.70 MiB`** (`4K=78 MiB`, `32K=266 MiB`, `64K=480 MiB`, `128K=0.89 GiB`, `256K=1.75 GiB`).
- **`DFlash-2` 드래프터 (고정 KV — `1K당 0.00 MiB` 증가)**: 5개 레이어 전부 SWA (`256K`에서도 `50.8 MiB` 고정 FP16 KV).
  - 총 고정 점유량: **`1.42 GiB`** (`VTQ_T3`) 또는 **`1.83 GiB`** (`NVFP4`).

| GPU / OS 프리셋 | 양자화 | 기본 VRAM (`ctx=4K`) | 최대 컨텍스트 (`+ DFlash-2`) | 최대 컨텍스트 (`Pure AR`) |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** | 순수 `NVFP4` (`4.50 bpw`) | **`16.05 GiB`** *(+DF2)* / `14.23` *(AR)* | **`256K`** *(+ 50L 비전 `1.61 GiB` 동시 상주!)* | **`256K`** (`15.88 / 30.41G`) |
| **DGX Spark 128GB** *(ARM64)* | 순수 `NVFP4` (`4.50 bpw`) | **`16.74 GiB`** *(+DF2)* / `14.91` *(AR)* | **`512K+`** (`21.68 / 113.3G`, DF2 + 50L 비전 동시 상주!) | **`512K+`** (`19.85 / 113.3G`) |
| **16 GB (Win WDDM)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`100K`** *(DF2 `T3`)* · **`40K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.22G`) |
| **16 GB (Linux)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`208K`** *(DF2 `T3`)* · **`148K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.98G`) |
| **16 GB (Linux)** | 순수 `NVFP4` (`4.50 bpw`) | `14.23 GiB` *(AR)* | *(Full-VRAM DF2는 `Win16G` 권장)* | **`116K`** (`14.96 / 14.98G`) |
| **12 GB (Win / Linux)** | `Win12G` 고품질 (`3.22 bpw`) | **`10.06 GiB`** *(AR)* | *(DF2 사용 시 `Win12G-DFlash` 권장)* | **`64K`** Win / **`128K`** Linux |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.94 bpw`) | `9.15` *(AR)* / **`10.57 GiB`** *(+DF2 `T3`)* | **`64K`** Linux *(Win: ~2~4% PCIe 스트림)* | **`192K`** Win / **`256K`** Linux |

- **`bxd plan` 가용 예산 기준**: `rtx5090-32g`: `30.41 GiB`, `16g` Win/Linux: `14.22 / 14.98 GiB`, `12g` Win/Linux: `10.46 / 11.08 GiB`.
- **초장문 워크스페이스 상한**: `256K–512K` 초장문 또는 다중 엔진 공존 시 `BXD_MAX_BATCH=1024`(또는 `512`)를 설정하세요.

</details>

<details>
<summary><strong>2. RTX 5090 32GB 실측 벤치마크 — Muse-Glimmer 순수 NVFP4 (프리필 및 10-도메인 DFlash-2)</strong></summary>

측정 환경: **`1× NVIDIA GeForce RTX 5090 32GB`** (`170 SMs`, `600 W`, 실측 `1,534 GB/s` GDDR7, `T=0.0`, 워밍업 제외 Best-of-3, `sparkDash` EN + `sparkDash-KO`).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5090_ko.png" alt="BlackwellXceed-Dense RTX 5090 32GB Muse-Glimmer 실측 벤치마크" width="760" />
</p>

| 컨텍스트 길이 | `bxd` `MODE=1` *(기본 Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term)* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`15,044.8 tok/s`** | **`16,610.2 tok/s`** |
| **`4K`** (`4,096`) | **`14,310.3 tok/s`** | **`15,842.6 tok/s`** |
| **`8K`** (`8,192`) | **`13,715.6 tok/s`** | **`15,122.5 tok/s`** |
| **`16K`** (`16,384`) | **`12,867.4 tok/s`** | **`14,059.4 tok/s`** |
| **`32K`** (`32,768`) | **`11,491.7 tok/s`** | **`12,422.7 tok/s`** |
| **`64K`** (`65,536`) | **`9,501.5 tok/s`** | **`10,141.5 tok/s`** |

- **순수 AR (`M=1`, `--drafter none`)**: 구조화 **`93.00`** · 코드 **`94.36`** · 산문 **`92.92 tok/s`**.
- **50L 비전 인코더 (`512×512`, Warm `--reps 3`)**: **`28.34 ms`** (`35.3 img/s`, `rms=0.999831`).

| 도메인 (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `256 tok`) | 자동 라우팅 | **무손실 `T=0.0`** (`E[τ]`) | **가변 완화** (`E[τ]`, `rel`) | 순수 AR 대비 |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`1,034.53 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`960.15 tok/s`** (`14.50`) | **`960.78 tok/s`** (`14.33`, `rel=1`) | **10.2×** |
| **`sparkDash` EN — `json_c1` (자유)** | `to=user` | **`486.89 tok/s`** (`7.29`) | **`558.78 tok/s`** (`8.50`, `rel=5`) | **5.2× / 6.0×** |
| **`sparkDash` EN — `json_guided_c1`** *(스키마)* | `to=user` | **`441.19 tok/s`** (`7.73`) | *(100% 무손실 문법)* | **4.7×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`301.56 tok/s`** (`4.55`) | **`312.60 tok/s`** (`4.81`, `rel=6`) | **3.2× / 3.4×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`1,031.75 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`744.27 tok/s`** (`11.09`) | **`778.21 tok/s`** (`11.59`, `rel=1`) | **7.9× / 8.2×** |
| **`sparkDash-KO` — `json_c1` (자유)** | `to=user` | **`527.64 tok/s`** (`7.97`) | **`553.18 tok/s`** (`8.50`, `rel=1`) | **5.7× / 5.9×** |
| **`sparkDash-KO` — `json_guided_c1`** *(스키마)* | `to=user` | **`474.61 tok/s`** (`8.50`) | *(100% 무손실 문법)* | **5.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`179.35 tok/s`** (`2.68`) | **`184.16 tok/s`** (`2.83`, `rel=16`) | **1.9× / 2.0×** |

</details>

<details>
<summary><strong>3. RTX 5060 Ti 16GB 실측 벤치마크 — Muse-Glimmer 16 GB &amp; 12 GB 티어</strong></summary>

측정 환경: **`1× NVIDIA GeForce RTX 5060 Ti 16GB`** (`36 SMs`, `180 W`, `448 GB/s` GDDR7, `T=0.0`, Best-of-3).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5060ti_ko.png" alt="BlackwellXceed-Dense RTX 5060 Ti 16GB Muse-Glimmer 실측 벤치마크" width="760" />
</p>

| 프리셋 / 양자화 | `4K` 프리필 | `16K` 프리필 | `32K` 프리필 | 순수 AR (`M=1`) | 50L 비전 (`512×512`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **순수 `NVFP4` (`MODE=2` All 1-Term)** | **`3,689.2 tok/s`** | **`3,263.5 tok/s`** | **`2,913.7 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **순수 `NVFP4` (`MODE=1` Zero-KLD)** | **`3,285.3 tok/s`** | **`2,935.4 tok/s`** | **`2,642.1 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)** | **`1,699.0 tok/s`** | **`1,612.3 tok/s`** | **`1,529.6 tok/s`** | **`27.16 tok/s`** | **`203.36 ms`** |
| **`Win12G` 고품질 (`3.22 bpw`, `10.43 GiB`)** | **`1,634.6 tok/s`** | **`1,549.6 tok/s`** | **`1,473.7 tok/s`** | **`33.80 tok/s`** | **`203.36 ms`** |

| 도메인 (`T=0.0`, `256 tok`) | `Win16G` 무손실 (`E[τ]`) | `Win16G` 완화 (`E[τ]`) | `Win12G-DFlash` 무손실 (`E[τ]`) | `Win12G-DFlash` 완화 (`E[τ]`) |
| :--- | ---: | ---: | ---: | ---: |
| **EN `structured_c1`** | **`273.97 tok/s`** (`15.94`) | — | **`295.26 tok/s`** (`15.94`) | — |
| **EN `code_c1`** | **`253.31 tok/s`** (`14.50`) | **`253.90 tok/s`** (`14.33`) | **`159.55 tok/s`** (`8.50`) | **`201.18 tok/s`** (`10.62`) |
| **EN `json_c1` (자유)** | **`130.44 tok/s`** (`7.29`) | **`148.67 tok/s`** (`8.50`) | **`126.41 tok/s`** (`6.54`) | **`143.39 tok/s`** (`7.50`) |
| **EN `json_guided_c1`** *(스키마)* | **`133.53 tok/s`** (`7.73`) | *(무손실)* | **`127.96 tok/s`** (`6.89`) | *(무손실)* |
| **EN `prose_c1`** | **`70.91 tok/s`** (`3.81`) | **`89.04 tok/s`** (`5.10`) | **`72.59 tok/s`** (`3.49`) | **`101.05 tok/s`** (`5.20`) |
| **KO `structured_c1`** | **`271.24 tok/s`** (`15.94`) | — | **`293.08 tok/s`** (`15.94`) | — |
| **KO `code_c1`** | **`193.87 tok/s`** (`10.88`) | **`249.46 tok/s`** (`14.50`) | **`269.53 tok/s`** (`14.33`) | **`269.43 tok/s`** (`14.33`) |
| **KO `json_c1` (자유)** | **`157.04 tok/s`** (`9.11`) | **`150.44 tok/s`** (`8.79`) | **`153.63 tok/s`** (`7.97`) | **`154.79 tok/s`** (`8.23`) |
| **KO `json_guided_c1`** *(스키마)* | **`186.57 tok/s`** (`11.09`) | *(무손실)* | **`146.80 tok/s`** (`7.97`) | *(무손실)* |
| **KO `prose_c1`** | **`53.17 tok/s`** (`2.83`) | **`57.05 tok/s`** (`3.23`) | **`53.87 tok/s`** (`2.60`) | **`80.38 tok/s`** (`4.11`) |

</details>

<details>
<summary><strong>4. NVIDIA DGX Spark (GB10, sm_121a 128 GB 통합 LPDDR5X) 실측 벤치마크 — Muse-Glimmer 순수 NVFP4</strong></summary>

- **측정 하드웨어**: **`1× NVIDIA GB10 (DGX Spark, ARM64 / aarch64)`** (`48 SMs`, `24 MB` L2, `128 GB` 통합 LPDDR5X 실측 `227 GB/s`).
- **측정 조건**: `T=0.0`, `--no-relax`, Best-of-3, `lossless=yes`, `0%` 오프로딩, PTQ 손실 없는 100% 순수 QAT `NVFP4` (`4.50 bpw`).

<p align="center">
  <img src="docs/bench_v0.3.0_dgx_spark_ko.png" alt="BlackwellXceed-Dense v0.3.0 NVIDIA DGX Spark GB10 Muse-Glimmer 실측 벤치마크" width="760" />
</p>

| 컨텍스트 길이 | `bxd` `MODE=1` *(기본 Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term 최대 속도)* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`3,189.8 tok/s`** | **`3,549.2 tok/s`** |
| **`4K`** (`4,096`) | **`3,091.2 tok/s`** | **`3,423.9 tok/s`** |
| **`16K`** (`16,384`) | **`2,796.3 tok/s`** | **`3,079.7 tok/s`** |
| **`32K`** (`32,768`) | **`2,516.0 tok/s`** | **`2,743.9 tok/s`** |
| **`64K`** (`65,536`) | **`2,102.0 tok/s`** | **`2,255.1 tok/s`** |

- **순수 AR (`M=1`, `--drafter none`)**: 구조화·코드·산문 전 구간 **`13.57 tok/s`** (물리 `227 GB/s` LPDDR5X 대역폭의 **`~92%`** 효율 달성).
- **50L 비전 `FULL-VRAM` (`1.61 GiB`) + `DFlash-2 NVFP4`**: `512×512` 인코딩 **`143.73 ms`** (`rms=0.999909`), 멀티모달 생성 **`70.92 tok/s`** (`E[τ]=7.11`, `lossless=yes`).
- **`256K` / `512K` 통합 메모리 완전 상주 (`0%` 오프로딩)**:
  - `Muse NVFP4 (14.61G) + DFlash-2 NVFP4 (1.83G) + 50L 비전 (1.61G)` 동시 상주 시 `ctx=256K`에서 **`20.00 / 113.3 GiB`** (`64K` 장문 바늘 **`2,248.7 tok/s` PASS**).
  - `ctx=512K`에서도 **`21.68 / 113.3 GiB`**만 사용해 **`91 GiB+`** 여유 메모리를 확보합니다(`1M+` 컨텍스트 확장 가능).
- **실기 ARM64 `bxd serve` OpenAI API 3/3 E2E PASS**: 네이티브 ATEM 툴콜링, Base64 비전 `image_url`, Byte-Trie JSON Schema `response_format` 전원 통과.

| 도메인 (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `--no-relax`) | 자동 라우팅 | **무손실 `DFlash-2 NVFP4`** (`E[τ]`) | 순수 AR (`M=1`) | 순수 AR 대비 |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`172.63 tok/s`** (`15.94`) | `13.57 tok/s` | **12.7×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`155.38 tok/s`** (`14.50`) | `13.57 tok/s` | **11.4×** |
| **`sparkDash` EN — `json_guided_c1`** *(스키마, 무손실)* | `to=user` | **`89.09 tok/s`** (`8.79`) | `13.57 tok/s` | **6.6×** |
| **`sparkDash` EN — `json_c1` (자유)** | `to=user` | **`83.89 tok/s`** (`7.73`) | `13.57 tok/s` | **6.2×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`51.96 tok/s`** (`4.90`) | `13.57 tok/s` | **3.8×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`171.10 tok/s`** (`15.94`) | `13.57 tok/s` | **12.6×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`154.08 tok/s`** (`14.50`) | `13.57 tok/s` | **11.4×** |
| **`sparkDash-KO` — `json_guided_c1`** *(스키마, 무손실)* | `to=user` | **`84.09 tok/s`** (`8.23`) | `13.57 tok/s` | **6.2×** |
| **`sparkDash-KO` — `json_c1` (자유)** | `to=user` | **`83.30 tok/s`** (`7.73`) | `13.57 tok/s` | **6.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`30.16 tok/s`** (`2.87`) | `13.57 tok/s` | **2.2×** |

</details>

### 5. RTX 5070 Ti 16GB Win16G

RTX 5070 Ti 한 장(300 W)으로 BXD `v0.1.1`에서 Muse Glimmer 1.5 Win16G와 NVFP4 DFlash-2의 성능을 측정했습니다. 각 항목은 예열 후 3회 중 최고 기록입니다.

| 4K 입력 | 16K 입력 | 32K 입력 | 50층 비전 인코더 (512×512) |
| ---: | ---: | ---: | ---: |
| 3,375.9 tok/s | 3,189.7 tok/s | 2,992.9 tok/s | 56.13 ms |

생성 속도는 tok/s 단위이며 괄호 안은 검증 회차당 평균 토큰 수입니다. 4,096 문맥, INT8 KV, 자동 라우팅, 온도 0, 최대 256토큰을 사용했습니다. [측정 방법과 명령어](docs/rtx5070ti-win16g.md)

| sparkDash | AR | M=8 기본 | M=16 기본 | M=16 완화 |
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

## 멀티모달 비전 (Gemma 4 27L & Muse 50L)

외부 의존성 없는 네이티브 C++/CUDA 비전 인코더와 자동 VRAM/RAM 티어링(`--vision-mode auto|vram|hybrid|stream`)을 내장하고 있습니다.

- **Gemma 4 (`27L`, 가변 종횡비 그리드)**: `F16` (`1.07 GiB`) / `MXFP8` (`687 MiB`) / `NVFP4` (`566 MiB`).
- **Muse-Glimmer (`50L` QAT)**: `MXFP8+NVFP4` (`1.61 GiB`).
- **인터페이스**: CLI `--image` 및 OpenAI `image_url` (`data:image/...;base64,...`).

```bash
# Gemma 4 27L 비전 인코더 벤치마크
"$BXD" vision-check --mmproj ./out/gemma4-vision-f16.gguf --image sample.png --reps 3

# Gemma 4 비전 + 텍스트 + DFlash 동시 추론
"$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter ./out/gemma4-31b-dflash-nvfp4.gguf \
  --mmproj ./out/gemma4-vision-f16.gguf \
  --image sample.png --prompt "이 이미지를 자세히 설명해 주세요."
```

---

## 환경 변수 (고급 튜닝)

| 환경 변수 | 설정값 | 설명 |
| :--- | :--- | :--- |
| `BXD_W4A4_MODE` | `1` *(기본)* / `2` | `1`: Zero-KLD 2-Term 어텐션 + 1-Term MLP, `2`: All 1-Term 프리필 최대 속도 |
| `BXD_W4A4_TILE` | `auto` *(기본)* / `compact` / `large` | 실기 마이크로 오토튜너 수동 오버라이드 (`compact` 2-CTA vs `large` 3-스테이지 링) |
| `BXD_W4A4_GM` | 양의 정수 *(기본: 자동)* | L2 가변형 2D CTA 스위즐 그룹 크기(`group_m`) 수동 지정 |
| `BXD_W4A4_VERBOSE` | `1` | 첫 프리필 시 실기 W4A4 오토튜너 측정 결과를 콘솔에 출력 |
| `BXD_MAX_BATCH` | `256`–`4096` *(기본: 자동)* | 프리필 활성화 배치 상한(64 배수); `256K–512K` 초장문·다중 엔진 공존 시 VRAM 절약 |
| `BXD_KV_MODE` | `int8` *(기본)* / `nvfp4_fwht` / `nvfp4` / `f16` | CLI `--kv-*` 미지정 시 기본 KV 포맷 (`nvfp4_fwht`는 `int8` 대비 KV `-44.6%` 절감) |
| `BXD_MAX_SLOTS` | `1`–`128` / `auto` *(기본: `1` / `auto`)* | 연속 배칭 동시 슬롯 수 지정 (`--parallel`과 동일) |
| `BXD_UNLOCK_CONCURRENCY` | `0` *(기본)* / `1` | 기본 안전 동시성 상한(`64`)을 최대 `128`까지 해제 (`--unlock-concurrency`와 동일) |
| `BXD_DEFAULT_MAX_TOKENS` | `1`–`1048576` *(기본: `4096`)* | OpenAI/Anthropic/Ollama API 및 내장 웹 UI의 `max_tokens` 생략 시 기본값 |
| `BXD_CACHE_DIR` | 디렉터리 경로 | `bxd pull` 모델 캐시 경로 변경 (기본: Windows `%LOCALAPPDATA%\bxd\models`, Linux `~/.cache/bxd/models`) |
| `BXD_CONFIG` | `.toml` / `.json` 경로 | `bxd serve` 기본 설정 파일 (우선순위: CLI 플래그 > 환경 변수 > 설정 파일) |
| `BXD_MODEL` / `BXD_MODELS_DIR` | 경로 / 폴더 / `hf:...` | `bxd serve` 기본 모델 번들 또는 Router Mode 모델 디렉터리 |
| `BXD_HOST` / `BXD_PORT` | 주소 / `1`–`65535` | `bxd serve` 기본 바인딩 호스트(`127.0.0.1`) 및 포트(`8080`) |
| `BXD_API_KEY` / `BXD_CORS_ORIGIN` | 문자열 | 기본 Bearer/`x-api-key` 인증 키 및 `Access-Control-Allow-Origin` 헤더(`*`) |
| `BXD_CTX` | `auto` / `256`–`4194304` | `bxd serve` / `bxd chat` 기본 컨텍스트 길이 (`auto`는 VRAM 내 최대 `32768` 자동 선택) |
| `HF_TOKEN` | HuggingFace 토큰 | `bxd pull` 게이트 저장소 인증용 (argv 대신 `curl` stdin으로 안전 전달) |
| `NO_COLOR` | 비어있지 않은 값 | `bxd chat` 터미널 REPL의 ANSI 컬러 출력 비활성화 |

---

## 라이선스

Apache License 2.0.
