# BlackwellXceed-Dense (`bxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/release-v0.2.0-2563EB.svg" alt="Release v0.2.0" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-Blackwell%20sm__120a%20%7C%20sm__121a-0D9488.svg" alt="CUDA Blackwell sm_120a / sm_121a" /></a>
  <a href="#huggingface-사전-양자화-모델"><img src="https://img.shields.io/badge/Formats-NVFP4%20%7C%20VTQ%20%7C%2028%20GGUF-F59E0B.svg" alt="Quant Formats" /></a>
  <a href="#멀티모달-비전-50l-qat-mxfp8--nvfp4"><img src="https://img.shields.io/badge/Vision-50L%20QAT%20MXFP8%20VLM-7C3AED.svg" alt="Vision" /></a>
  <a href="#rtx-5090-32gb-실측-벤치마크-순수-nvfp4"><img src="https://img.shields.io/badge/DFlash--2-1,034.5%20tok%2Fs%20무손실-059669.svg" alt="DFlash-2 1034.5 tok/s" /></a>
</p>

**BlackwellXceed-Dense (`bxd`)**는 **NVIDIA Blackwell (`sm_120a` & `sm_121a`)** GPU 전용 네이티브 C++20/CUDA 추론 엔진입니다.
소비자용 **12 GB / 16 GB Windows WDDM** 카드(`RTX 5070`, `RTX 5060 Ti`, `RTX 5080`), 플래그십 **32 GB+**(`RTX 5090`, `RTX PRO 6000`), 그리고 **NVIDIA DGX Spark (`GB10`, `sm_121a` ARM64 128 GB 통합 메모리)**까지 지원하며, **모든 표준 Dense 트랜스포머 GGUF 모델**(`Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`, `Phi-3/4`, `DeepSeek-R1-Distill`, `EXAONE`, `Cohere`)과 **28종 표준 GGML 양자화 포맷(`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`, `BF16` 등)** 및 Blackwell 특화 **`NVFP4`/`VTQ`/`MXFP4`/`MXFP8`** 고속 경로를 **Windows MSVC**, **Linux x86_64**, **Linux ARM64 (`aarch64`)**에서 외부 드라이버 API/TMA 의존성 없이 실행합니다.

**빠른 이동:** [빠른 시작](#빠른-시작) · [사전 양자화 모델](#huggingface-사전-양자화-모델) · [핵심 아키텍처](#핵심-아키텍처) · [VRAM · 컨텍스트 용량](#vram-배치-및-최대-int8-kv-용량-0-오프로딩) · [RTX 5090 벤치마크](#rtx-5090-32gb-실측-벤치마크-순수-nvfp4) · [RTX 5060 Ti 벤치마크](#rtx-5060-ti-16gb-실측-벤치마크-16-gb--12-gb-티어) · [비전](#멀티모달-비전-50l-qat-mxfp8--nvfp4)

---

## HuggingFace 사전 양자화 모델

소비자 12 GB / 16 GB **`NVFP4+VTQ`** 번들(메인 GGUF + `DFlash-2` 드래프터 + 50L `MXFP8+NVFP4` 비전 `mmproj`)을 바로 다운로드해 실행할 수 있습니다.
**24 GB / 32 GB+ GPU (RTX 5090)**에서는 Meta 공식 `NVFP4` 가중치를 CPU에서 **약 28초** 만에 무손실 변환합니다(GPU 불필요).

| 대상 GPU 티어 | 가중치 구성 | 다운로드 / HuggingFace 저장소 | 메인 용량 | 비고 |
| :--- | :--- | :--- | ---: | :--- |
| **RTX 5090 32GB** *(24GB+ / Linux 16GB AR)* | **순수 `NVFP4`** (`4.50 bpw`) | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) CPU 28초 변환 | **`14.61 GiB`** | Meta QAT 100% 비트 일치 · 무손실 **`1,034.5 tok/s`** |
| **RTX 5060 Ti / 5080 16GB** *(Win WDDM)* ⭐ | **`Win16G`** (`NVFP4+VTQ`, `3.85 bpw`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | NVFP4 Attn/Head + `VTQ_T3P5` FFN (`18.93 dB`) · DF2 포함 **`13.94 GiB`** |
| **RTX 5070 12GB** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash`** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | `3.22 bpw` AR (`33.8 tok/s`) · `2.94 bpw` +DF2 `VTQ_T3` (`10.57 GiB`) |
| **16 GB 무검열** *(Win WDDM)* | **`Win16G` 무검열** (`NVFP4+VTQ`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.50 GiB`** | [`OpenUncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored)([`melkorvp`](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4)) · `o_proj 1.00%` + DF2 + 50L 비전 |
| **12 GB 무검열** *(Win WDDM / Linux)* | **`Win12G` 무검열** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.44` / `9.54 GiB`** | 동일 무검열 베이스(`KL=0.017`, MMLU `87.7%`) · DF2 `VTQ_T3` 포함 *(5090: `melkorvp --preset nvfp4`)* |

---

## 빠른 시작

### 1. 사전 빌드 바이너리 (`v0.2.0`) 또는 소스 빌드

#### Linux (`x86_64`, RTX 50xx / PRO 6000 `sm_120a`, CUDA 12.8+, GCC 13)

```bash
# 방법 A: Blackwell sm_120a 사전 빌드 바이너리
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.2.0/bxd-linux-x86_64-sm120a -o bxd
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
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.2.0/bxd-linux-aarch64-sm121a -o bxd
chmod +x bxd
export BXD=./bxd

# 방법 B: 소스 빌드 (CUDA 12.9+ ARM64 환경에서 121a-real 자동 선택)
cmake -S . -B build-spark -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_WERROR=ON
cmake --build build-spark -j
export BXD=./build-spark/bxd

# 표준 Dense GGUF 실행 예시 (Llama 3.3 70B / Qwen3-32B Q4_K_M / Gemma 3 / Phi-4 등)
"$BXD" serve --model ./Llama-3.3-70B-Instruct-Q4_K_M.gguf --ctx 32768 --port 8080
```

#### Windows (`x64`, RTX 50xx `sm_120a`, MSVC + CUDA 12.8+, PowerShell)

```powershell
# 방법 A: Windows x64 Blackwell sm_120a 사전 빌드 바이너리
curl.exe -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.2.0/bxd-win64-sm120a.exe -o bxd.exe

# 방법 B: 소스 빌드
cmake -S . -B build-cuda -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda --config Release -j

# 호스트 테스트 및 sm_120a 커널 검증
.\build-cuda\Release\bxd-host-tests.exe
.\build-cuda\Release\bxd.exe kcheck --device 0
```

### 2. 모델 준비 (사전 양자화 번들 또는 28초 CPU 변환)

```bash
# 소비자 16 GB GPU (RTX 5060 Ti / 5080 16GB):
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models_win16g

# 소비자 12 GB GPU (RTX 5070 12GB):
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ --local-dir ./models_win12g

# 32 GB GPU (RTX 5090 — GPU 없이 CPU에서 ~28초 비트 무손실 변환):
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

> Windows에서는 `"$BXD"` 대신 `.\bxd.exe`(사전 빌드) 또는 `.\build-cuda\Release\bxd.exe`(소스 빌드)를 사용하세요. `Win16G`/`Win12G` 번들은 `./models_win16g/` 또는 `./models_win12g/` 내 `.gguf` 파일 경로를 지정하면 됩니다.

```bash
# 1. 무손실 DFlash-2 생성 (T=0.0)
"$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "파이썬으로 이진 탐색을 구현해 주세요."

# 2. 가변 완화 수락 (산문 및 자유 JSON 가속)
"$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --relax 0.30 --relax-prose 0.10 \
  --prompt "해시 맵의 충돌 해결 방식을 설명해 주세요."

# 3. 순수 프리필 벤치마크 (BXD_W4A4_MODE=1 기본 Zero-KLD | MODE=2 All 1-Term)
BXD_W4A4_MODE=2 "$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none --prefill-only 4096 --prefill-only 16384 --prefill-only 65536 --reps 3

# 4. OpenAI 호환 HTTP/SSE 서버 + 내장 웹 UI (텍스트 + 비전)
"$BXD" serve \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --ctx 32768 --host 0.0.0.0 --port 8080
```

---

## 핵심 아키텍처

### 1. 순수 QAT `NVFP4` & 하드웨어 가변형 W4A4 프리필
- **비트 무손실 `NVFP4` (`4.50 bpw`, `NVFP4-SP`)**: NVIDIA ModelOpt / Meta QAT `NVFP4` 가중치(`weight` + `UE4M3` 스케일 + `scale2`)를 CPU에서 약 28초 만에 무손실 리패킹.
- **실기 SKU 마이크로 오토튜너**: 실행 시 `(SM 수, L2, 최대 SMEM)`을 감지하고 Layer 0에서 약 3ms 실측 비교 후 **Compact 2-CTA/SM**(`128×128` 1-Term / `64×128` 2-Term)과 **Large 1-CTA/SM 3-스테이지 링**(`128×256` 1-Term / `128×128` 2-Term, 512t) 중 더 빠른 타일을 자동 고정.
- **메모리·퓨전 파이프라인**: L1 B-캐시(`cp.async.ca`) + L1 우회 A(`cp.async.cg`), 전치 16B 병합 `a_scales`, 1패스 `48 KiB` SMEM `SwiGLU+Quant`, 풀레이트 `f16_f16` FlashPrefill.
  - **`BXD_W4A4_MODE=1` (기본 Zero-KLD)**: 어텐션 2-Term Residual NVFP4 (`cos=0.999963`) + MLP 1-Term NVFP4.
  - **`BXD_W4A4_MODE=2` (All 1-Term)**: 프리필 최대 속도 — RTX 5090 기준 **`16,610 tok/s`** (`2K`), **`15,843 tok/s`** (`4K`), **`10,142 tok/s`** (`64K`).

### 2. 소비자 16 GB & 12 GB 티어 (Windows WDDM 안전)
- **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)**: 어텐션·`lm_head`는 비트 무손실 `NVFP4`, FFN은 `VTQ_T3P5`(`18.93 dB` SQNR)로 구성해 16 GB Windows에서 오프로딩 `0%` 실행.
- **`Win12G` / `Win12G-DFlash` (`3.22` / `2.94 bpw`)**: 어텐션·FFN에 `VTQ_T3`/`VTQ_T2P5`, `lm_head`에 `VTQ_T3P5`(`embed_tokens`는 Host RAM `NVFP4`)를 적용해 네이티브 `sm_120a` 텐서 코어(`185T` MXFP8 스트립 프리필 + FP16 누적 `m16n8k16` 디코드)로 최대 **`295.3 tok/s`** 무손실 달성.

### 3. `DFlash-2` 투기 디코딩 · 툴콜링 · 서빙
- **CUDA Graph SpecTree (`B=16`)**: 배치 불변 검증(`spec_mm=0/16`) 및 무장벽 `k_flash_tree_attention_d128`.
- **기본 엄격 무손실 (`relax=0.0`)**: 자동 도메인 라우터(`--reasoning-effort auto`), 옵트인 가변 완화(`--relax 0.30 --relax-prose 0.10`), Byte-Trie JSON 스키마 문법.
- **완전한 OpenAI / MCP 서빙**: Muse-Glimmer (`<atem:function_calls>`) 및 범용 Dense 모델(Hermes/Qwen `<tool_call>`) 툴콜링(`tools`, `tool_choice`, `tool_calls`, `role: "tool"`, SSE 스트리밍), `0%` 누수 다중 세그먼트·`<think>...</think>` 추론 분리, 전체 샘플링 필터(`top_p`/`top_k`/`min_p`/페널티).

### 4. 범용 Dense GGUF & DGX Spark (`sm_121a`) 지원 (`v0.2.0`)
- **28종 표준 GGML 양자화 포맷 전면 지원**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`를 Blackwell GPU 네이티브 커널(`k_ggml_gemv_sm120` 디코드 + cuBLAS FP16 스트립 텐서 코어 프리필) 및 CPU 레퍼런스로 직접 실행합니다. 텐서별 혼합 양자화(`Q4_K_M`, `Q5_K_M`, `Q3_K_M` 등)를 지원하며 기존 특화 `NVFP4`/`VTQ`/`MXFP` 고속 경로에는 일절 영향이 없습니다.
- **범용 Dense 트랜스포머 모델**: `Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`, `Phi-3/4`(융합 `attn_qkv`·`ffn_up` 지원), `DeepSeek-R1-Distill`, `EXAONE` 등을 바로 실행할 수 있으며 `Linear`/`Llama-3`/`YaRN` RoPE 스케일링(`rope_freqs.weight`·메타데이터) 및 임의의 `head_dim <= 512`를 지원합니다. *(Dense 전용 엔진으로 MoE, 순환형/SSM, 별도 `ffn_norm` 없는 병렬 어텐션 아키텍처(Cohere/Command-R 등)는 지원 대상에서 제외됩니다.)*
- **NVIDIA DGX Spark (`GB10`, `sm_121a` ARM64)**: Linux `aarch64` 네이티브 빌드 및 릴리즈 바이너리(`bxd-linux-aarch64-sm121a`), 통합 메모리 플래너(`dgx-spark-128g`, 페이지 캐시 회수 반영 및 2 GiB OS 여유 확보), 256원소 K/I-quant 정렬을 지원합니다.

---

## VRAM 배치 및 최대 INT8 KV 용량 (`0%` 오프로딩)

`bxd`는 `embed_tokens` (`0.70 GiB`)를 Host RAM에 배치(`0.00 GiB` VRAM, `O(1)` 조회)하고 타깃 KV(`39` SWA `win=2048` + `13` Global)를 대칭 **`INT8`**로 압축합니다.

- **타깃 30B INT8 KV**: 고정 SWA `50.8 MiB` + **`1K 토큰당 6.70 MiB`** (`4K=78 MiB`, `32K=266 MiB`, `64K=480 MiB`, `128K=0.89 GiB`, `256K=1.75 GiB`).
- **`DFlash-2` 드래프터 (고정 KV — `1K당 0.00 MiB` 증가)**: 5개 레이어 전부 SWA(`256K`에서도 `50.8 MiB` 고정 FP16 KV). 총 고정 점유량: **`1.42 GiB`** (`VTQ_T3`) 또는 **`1.83 GiB`** (`NVFP4`).

| GPU / OS 프리셋 | 양자화 | 기본 VRAM (`ctx=4K`) | 최대 컨텍스트 (`+ DFlash-2`) | 최대 컨텍스트 (`Pure AR`) |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** | 순수 `NVFP4` (`4.50 bpw`) | **`16.05 GiB`** *(+DF2)* / `14.23` *(AR)* | **`256K`** *(+ 50L 비전 `1.61 GiB` 동시 상주!)* | **`256K`** (`15.88 / 30.41G`) |
| **16 GB (Win WDDM)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`100K`** *(DF2 `T3`)* · **`40K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.22G`) |
| **16 GB (Linux)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`208K`** *(DF2 `T3`)* · **`148K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.98G`) |
| **16 GB (Linux)** | 순수 `NVFP4` (`4.50 bpw`) | `14.23 GiB` *(AR)* | *(Full-VRAM DF2는 `Win16G` 권장)* | **`116K`** (`14.96 / 14.98G`) |
| **12 GB (Win / Linux)** | `Win12G` 고품질 (`3.22 bpw`) | **`10.06 GiB`** *(AR)* | *(DF2 사용 시 `Win12G-DFlash` 권장)* | **`64K`** Win / **`128K`** Linux |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.94 bpw`) | `9.15` *(AR)* / **`10.57 GiB`** *(+DF2 `T3`)* | **`64K`** Linux *(Win: ~2~4% PCIe 스트림)* | **`192K`** Win / **`256K`** Linux |

> *`bxd plan` 가용 예산 기준(`rtx5090-32g`: `30.41 GiB`, `16g` Win/Linux: `14.22 / 14.98 GiB`, `12g` Win/Linux: `10.46 / 11.08 GiB`). `256K–512K` 초장문 또는 다중 엔진 공존 시 `BXD_MAX_BATCH=1024`(또는 `512`)를 설정하세요.*

---

## RTX 5090 32GB 실측 벤치마크 (순수 `NVFP4`)

측정 환경: **`1× NVIDIA GeForce RTX 5090 32GB`** (`170 SMs`, `600 W`, 실측 `1,534 GB/s` GDDR7, `T=0.0`, 워밍업 제외 Best-of-3, `sparkDash` EN + `sparkDash-KO`).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5090_ko.png" alt="BlackwellXceed-Dense v0.1.0 RTX 5090 32GB 실측 벤치마크" width="760" />
</p>

### 1. 순수 프리필 (`2K ~ 64K`, 하드웨어 가변형 Auto W4A4)

| 컨텍스트 길이 | `bxd` `MODE=1` *(기본 Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term)* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`15,044.8 tok/s`** | **`16,610.2 tok/s`** |
| **`4K`** (`4,096`) | **`14,310.3 tok/s`** | **`15,842.6 tok/s`** |
| **`8K`** (`8,192`) | **`13,715.6 tok/s`** | **`15,122.5 tok/s`** |
| **`16K`** (`16,384`) | **`12,867.4 tok/s`** | **`14,059.4 tok/s`** |
| **`32K`** (`32,768`) | **`11,491.7 tok/s`** | **`12,422.7 tok/s`** |
| **`64K`** (`65,536`) | **`9,501.5 tok/s`** | **`10,141.5 tok/s`** |

### 2. 순수 AR 및 `DFlash-2` 투기 디코딩 (순수 `NVFP4`, `16.05 GiB` Full-VRAM)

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

---

## RTX 5060 Ti 16GB 실측 벤치마크 (16 GB & 12 GB 티어)

측정 환경: **`1× NVIDIA GeForce RTX 5060 Ti 16GB`** (`36 SMs`, `180 W`, `448 GB/s` GDDR7, `T=0.0`, Best-of-3).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5060ti_ko.png" alt="BlackwellXceed-Dense v0.1.0 RTX 5060 Ti 16GB 실측 벤치마크" width="760" />
</p>

### 1. 순수 프리필 (`4K / 16K / 32K`) 및 순수 AR (`M=1`)

| 프리셋 / 양자화 | `4K` 프리필 | `16K` 프리필 | `32K` 프리필 | 순수 AR (`M=1`) | 50L 비전 (`512×512`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **순수 `NVFP4` (`MODE=2` All 1-Term)** | **`3,689.2 tok/s`** | **`3,263.5 tok/s`** | **`2,913.7 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **순수 `NVFP4` (`MODE=1` Zero-KLD)** | **`3,285.3 tok/s`** | **`2,935.4 tok/s`** | **`2,642.1 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)** | **`1,699.0 tok/s`** | **`1,612.3 tok/s`** | **`1,529.6 tok/s`** | **`27.16 tok/s`** | **`203.36 ms`** |
| **`Win12G` 고품질 (`3.22 bpw`, `10.43 GiB`)** | **`1,634.6 tok/s`** | **`1,549.6 tok/s`** | **`1,473.7 tok/s`** | **`33.80 tok/s`** | **`203.36 ms`** |

### 2. `DFlash-2` 투기 디코딩 — `Win16G` (`13.94 GiB`) & `Win12G-DFlash` (`10.57 GiB`)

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

---

## 멀티모달 비전 (50L QAT `MXFP8` + `NVFP4`)

Meta 공식 QAT `MXFP8` + `NVFP4` 체크포인트를 비트 무손실 리패킹한 제로 의존성 C++/CUDA 50레이어 비전 인코더(`1.61 GiB`)를 내장하고 있습니다.
오버플로우 안전 FP32 누적 `d=96` 양방향 FlashAttention(`512×512` 기준 RTX 5090 **`28.34 ms`**, RTX 5060 Ti **`203.36 ms`**)으로 CLI `--image` 및 OpenAI `image_url` (`data:image/...;base64,...`)을 지원하며 자동 티어링(`--vision-mode auto|vram|hybrid|stream`)이 동작합니다.

```bash
# 50레이어 비전 인코더 벤치마크 (Warm Best-of-3)
"$BXD" vision-check \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --image sample.png --reps 3

# 비전 + 텍스트 + DFlash-2 동시 추론
"$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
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

---

## 라이선스

Apache License 2.0.
