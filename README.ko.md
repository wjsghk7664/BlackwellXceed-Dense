# BlackwellXceed-Dense (`bxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong>
</p>

[![Release](https://img.shields.io/badge/release-v0.1.1-2563EB.svg)](https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/tag/v0.1.1)
[![Arch](https://img.shields.io/badge/CUDA-Blackwell%20sm__120a-0D9488.svg)](#빠른-시작)
[![HF Models](https://img.shields.io/badge/HuggingFace-Win16G%20%7C%20Win12G%20NVFP4%2BVTQ-F59E0B.svg)](#huggingface-사전-양자화-모델-및-순수-nvfp4-변환)
[![Vision](https://img.shields.io/badge/Vision-50L%20QAT%20MXFP8%20VLM-7C3AED.svg)](#멀티모달-비전-50l-qat-mxfp8--nvfp4)
[![SpecDecode](https://img.shields.io/badge/DFlash--2-1,034.5%20tok%2Fs%20무손실-059669.svg)](#rtx-5090-32gb-실측-벤치마크-순수-nvfp4)

**BlackwellXceed-Dense (`bxd`)**는 **NVIDIA Blackwell (`sm_120a`)** GPU 전용으로 설계된 네이티브 C++20 / CUDA 추론 엔진입니다. 소비자용 **12 GB / 16 GB Windows WDDM** 환경(`RTX 5070 12GB`, `RTX 5060 Ti 16GB`, `RTX 5080 16GB`)부터 플래그십 **32 GB+**(`RTX 5090 32GB`, `RTX PRO 6000`)까지 단일 엔진으로 **30B급 Dense VLM (`Muse-Glimmer-1.5-30B`) + 5레이어 `DFlash-2` 투기 디코딩 + 50레이어 비전**을 실행합니다. 외부 드라이버 API / TMA 의존성 없이 Windows MSVC와 Linux에서 동일하게 동작합니다.

---

## 핵심 아키텍처

- **순수 QAT `NVFP4` (`4.50 bpw`, `NVFP4-SP`)**: NVIDIA ModelOpt / Meta 공식 QAT `NVFP4` 가중치(`weight` + `UE4M3` 블록 스케일 + `scale2`)를 **비트 단위 100% 무손실**로 리패킹합니다(CPU만으로 약 28초 소요, GPU 불필요).
- **하드웨어 가변형 Blackwell W4A4 프리필**: 실행 시 GPU의 **SM 수 · L2 캐시 크기 · 최대 SMEM**을 자동 감지하고, 첫 프리필의 Layer 0에서 약 3ms 실기 마이크로 오토튜닝을 수행해 **Compact 2-CTA/SM (`128×128` 1-Term / `64×128` 2-Term)**과 **Large 1-CTA/SM 3-스테이지 1-배리어 링(`128×256` 1-Term / `128×128` 2-Term, 512t)** 중 해당 GPU·레이어 형상에 실제 더 빠른 타일을 자동 고정합니다. 여기에 **L1 B-캐시 (`cp.async.ca`) + L1 우회 A (`cp.async.cg`)**, 전치 16B 병합 `a_scales`, FP16 `GateUp` 출력 + 1패스 `48 KiB` SMEM `SwiGLU+Quant`, 풀레이트 `f16_f16` FlashPrefill을 결합했습니다.
  - **`BXD_W4A4_MODE=1` (기본 Zero-KLD)**: 어텐션 2-Term Residual NVFP4 (`cos=0.999963`) + MLP 1-Term NVFP4.
  - **`BXD_W4A4_MODE=2` (All 1-Term)**: 프리필 최대 처리량 모드(RTX 5090 기준 2K **`16,610 tok/s`**, 4K **`15,843 tok/s`**, 64K **`10,142 tok/s`**).
- **소비자 16 GB & 12 GB 티어 (`Win16G` `NVFP4+VTQ` / `Win12G` `VTQ`, Windows WDDM 안전)**: 순수 `4.50 bpw` NVFP4 (`14.6 GiB` + `1.87 GiB` DFlash-2)가 16 GB / 12 GB 데스크톱 VRAM을 초과하는 문제를 해결하기 위해, **`Win16G`**는 어텐션·`lm_head`에 비트 무손실 `NVFP4`를 유지하고 FFN을 `VTQ_T3P5` (`3.85 bpw`, `12.48 GiB`)로 구성하며, **`Win12G` / `Win12G-DFlash`**는 어텐션·FFN을 `VTQ_T3`/`VTQ_T2P5`, `lm_head`를 `VTQ_T3P5`(`embed_tokens`는 Host RAM `NVFP4`)로 구성해 네이티브 `sm_120a` 텐서 코어 커널(`185T` MXFP8 스트립 프리필 + 무손실 FP16 누적 `m16n8k16` 디코드)로 최대 **`295.3 tok/s`** 무손실을 달성합니다.
- **`DFlash-2` 무손실 투기 디코딩 · OpenAI 툴콜링 · Byte-Trie JSON 스키마**: 전체 CUDA Graph 캡처, `B=16` 배치 불변 SpecTree 검증(`spec_mm=0/16`), 무장벽 파이프라인 `k_flash_tree_attention_d128`, 자동 도메인 라우터(`--reasoning-effort auto`), 기본 무손실(`relax=0.0`, 가변 완화는 `--relax 0.30 --relax-prose 0.10` 옵트인), OpenAI/MCP 툴콜링(`tools`/`tool_choice`/`tool_calls`/`role: "tool"`, SSE 스트리밍), `0%` 누수 다중 세그먼트 추론 분리, 전체 샘플링 필터(`top_p`/`top_k`/`min_p`/페널티)를 지원합니다.
- **50레이어 QAT `MXFP8` + `NVFP4` 비전 인코더 (`1.61 GiB`)**: 오버플로우 안전 FP32 누적 `d=96` 양방향 FlashAttention을 탑재한 제로 의존성 C++/CUDA 비전 파이프라인(`512×512` 기준 RTX 5090 **`28.34 ms`**, RTX 5060 Ti **`203.36 ms`**)과 자동 `FULL-VRAM` / `HYBRID` / `RAM-STREAM` 배치를 지원합니다.

---

## HuggingFace 사전 양자화 모델 및 순수 `NVFP4` 변환

소비자 12 GB / 16 GB용 **`NVFP4+VTQ`** 모델은 HuggingFace에 즉시 실행 가능한 번들(메인 GGUF + `DFlash-2` 드래프터 + 50L `MXFP8+NVFP4` 비전 `mmproj`)로 업로드되어 있습니다. **RTX 5090 32GB 등 24 GB+ GPU**에서는 Meta 공식 `NVFP4` 가중치를 CPU에서 **약 28초** 만에 무손실 변환해 사용하세요.

| 대상 GPU 티어 | 가중치 구성 | 다운로드 / HuggingFace 저장소 | 메인 GGUF 크기 | 비고 |
|---|---|---|---:|---|
| **RTX 5090 32GB** *(24GB+ / Linux 16GB AR)* | **순수 `NVFP4`** (`4.50 bpw`) | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) CPU 28초 무손실 변환 | **`14.61 GiB`** | Meta QAT NVFP4 100% 비트 일치 · 무손실 **`1,034.5 tok/s`** |
| **RTX 5060 Ti / 5080 16GB** *(Win WDDM)* ⭐ | **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`)** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | QAT NVFP4 Attn/Head + `VTQ_T3P5` FFN (`18.93 dB`) · DFlash-2 포함 **`13.94 GiB`** Full-VRAM |
| **RTX 5070 12GB** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash`** (`VTQ_T3`/`T2P5` + `VTQ_T3P5` Head) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | `Win12G` (`3.22 bpw` AR `33.8 tok/s`) · `Win12G-DFlash` (`2.94 bpw`, AR `9.15 GiB` / +DF2 `VTQ_T3` `10.57 GiB`) |
| **16 GB 무검열** *(Win WDDM)* | **`Win16G` 무검열 (`NVFP4+VTQ`)** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.50 GiB`** | [`OpenUncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) ([`melkorvp` QAT NVFP4](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4) 기반) · `o_proj` 잔류율 `1.00%` · `DFlash-2` + `50L Vision` 포함 |
| **12 GB 무검열** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash` 무검열** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.44` / `9.54 GiB`** | 동일 무검열 베이스(`KL=0.017`, MMLU `87.7%`) · `DFlash-2 VTQ_T3` 포함 *(RTX 5090 순수 `NVFP4`는 `melkorvp`를 `--preset nvfp4`로 CPU 28초 변환)* |

---

## VRAM 배치 및 최대 INT8 KV 캐시 컨텍스트 용량 (`0%` 오프로딩 기준)

`bxd`는 `embed_tokens` (`0.70 GiB`)를 Host RAM에 배치(`O(1)` 조회, VRAM `0.00 GiB`)하고 타깃 30B의 KV 캐시(`39`개 SWA `win=2048` + `13`개 Global 레이어)를 대칭 **`INT8`**로 압축합니다.
- **타깃 30B INT8 KV 캐시**: 고정 SWA `50.8 MiB` (`2048` + 프리필/투기 링) + **`1K 토큰당 6.70 MiB`** (`4K = 78 MiB`, `32K = 266 MiB`, `64K = 480 MiB`, `128K = 0.89 GiB`, `256K = 1.75 GiB`).
- **`DFlash-2` 5레이어 드래프터 (전 층 SWA, 고정 KV — `1K당 0.00 MiB` 증가)**: `DFlash-2`의 5개 레이어는 전부 Sliding-Window Attention (`sliding_window = 2048`, 링 `cap = 2600` = **`50.8 MiB` 고정 FP16 KV**)이므로 `256K`에서도 KV가 증가하지 않습니다. 가중치·SWA KV·탭·스크래치 포함 고정 VRAM 총량은 **`1.42 GiB`** (`DFlash-2 VTQ_T3`) 또는 **`1.83 GiB`** (`DFlash-2 NVFP4`)이며, 컨텍스트 증가분은 타깃 KV인 **`1K 토큰당 6.70 MiB`**만 발생합니다.

*아래 Full-VRAM (`0%` 오프로딩) 최대 컨텍스트는 `bxd plan` 프리셋 가용 예산 기준입니다(`rtx5090-32g`: `30.41 GiB`, `rtx5060ti-16g-win` / `rtx5080-16g-win`: `14.22 GiB` WDDM / `rtx5060ti-16g` / `rtx5080-16g` Linux `14.98 GiB`, `rtx5070-12g-win`: `10.46 GiB` WDDM / `rtx5070-12g` Linux `11.08 GiB`). `256K–512K` 초장문 또는 다중 엔진 공존 시에는 `BXD_MAX_BATCH=1024`(또는 `512`)로 프리필 활성화 워크스페이스를 제한할 수 있습니다.*

| GPU / 프리셋 | 기본 VRAM (`ctx=4K`) | 최대 Full-VRAM 컨텍스트 (`+ DFlash-2`) | 최대 Full-VRAM 컨텍스트 (`Pure AR`, 드래프터 미사용) |
|---|---:|---:|---:|
| **RTX 5090 32GB** — 순수 `NVFP4` (`4.50 bpw`) | **`16.05 GiB`** *(+DF2)* / `14.23 GiB` *(AR)* | **`256K`** *(원본 최대 컨텍스트 + 50L 비전 `1.61 GiB` 동시 상주!)* | **`256K`** *(15.88 / 30.41 GiB)* |
| **16 GB GPU** — `Win16G` (`NVFP4+VTQ`, `3.85 bpw`) | **`13.53 GiB`** *(+DF2 `VTQ_T3`)* · **`13.94 GiB`** *(+DF2 `NVFP4`)* · `12.11 GiB` *(AR)* | **`100K`** Win (DF2 `VTQ_T3` `14.17 / 14.22G`) · **`40K`** Win (DF2 `NVFP4` `14.18 / 14.22G`) · **`208K`** Linux (DF2 `VTQ_T3` `14.87 / 14.98G`) · **`148K`** Linux (DF2 `NVFP4` `14.89 / 14.98G`) | **`256K`** *(13.76 / 14.22 GiB — Win 16GB WDDM에서도 256K 가능!)* |
| **16 GB GPU (Linux)** — 순수 `NVFP4` (`4.50 bpw`) | `14.23 GiB` *(AR)* | *(Full-VRAM DFlash-2는 `Win16G` 권장)* | **`116K`** *(14.96 / 14.98 GiB)* |
| **12 GB GPU** — `Win12G` 고품질 (`3.22 bpw`, `VTQ_T3`+`T3P5`) | **`10.06 GiB`** *(AR)* | *(DFlash-2 사용 시 `Win12G-DFlash` 권장)* | **`64K`** *(Win WDDM `10.45 / 10.46G`)* / **`128K`** *(Linux `10.87 / 11.08G`)* |
| **12 GB GPU** — `Win12G-DFlash` (`2.94 bpw`, `VTQ_T3`/`T2P5`+`T3P5`) | `9.15 GiB` *(AR)* / **`10.57 GiB`** *(+DF2 `VTQ_T3`)* | **`64K`** *(Linux `10.97 / 11.08G` Full-VRAM, DF2 `VTQ_T3`)* · *(Win 12GB WDDM: 자동 PCIe DMA ~2~4% 스트리밍)* | **`192K`** *(Win WDDM `10.39 / 10.46G`)* / **`256K`** *(Linux `10.80 / 11.08G`)* |

---

## RTX 5090 32GB 실측 벤치마크 (순수 `NVFP4`)

측정 환경: **`1× NVIDIA GeForce RTX 5090 32GB`** (`170 SMs`, `600 W`, 실측 `1,534 GB/s` GDDR7, `T=0.0`, 워밍업 제외 Best-of-3, 표준 `sparkDash` EN + `sparkDash-KO` 세트).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5090_ko.png" alt="BlackwellXceed-Dense v0.1.0 RTX 5090 32GB 실측 벤치마크" width="760">
</p>

### 1. 순수 프리필 (`2K ~ 64K`, 하드웨어 가변형 Auto W4A4)

| 컨텍스트 길이 | `bxd` `MODE=1` *(기본 Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term)* |
|---:|---:|---:|
| **`2K`** (`2,048`) | **`15,044.8 tok/s`** | **`16,610.2 tok/s`** |
| **`4K`** (`4,096`) | **`14,310.3 tok/s`** | **`15,842.6 tok/s`** |
| **`8K`** (`8,192`) | **`13,715.6 tok/s`** | **`15,122.5 tok/s`** |
| **`16K`** (`16,384`) | **`12,867.4 tok/s`** | **`14,059.4 tok/s`** |
| **`32K`** (`32,768`) | **`11,491.7 tok/s`** | **`12,422.7 tok/s`** |
| **`64K`** (`65,536`) | **`9,501.5 tok/s`** | **`10,141.5 tok/s`** |

### 2. 순수 AR 및 `DFlash-2` 투기 디코딩 (순수 `NVFP4`, `16.05 GiB` Full-VRAM, `T=0.0`)

- **순수 AR (`M=1`, `--drafter none`)**: 구조화 **`93.00`** · 코드 **`94.36`** · 산문 **`92.92 tok/s`**.
- **50L 비전 인코더 (`512×512`, Warm `--reps 3`)**: **`28.34 ms`** (`35.3 img/s`, `rms=0.999831`).

| 도메인 (`sparkDash` EN + `sparkDash-KO`, `T=0.0`, `256 tok`) | 자동 라우팅 | **무손실 `T=0.0`** (`E[τ]`) | **가변 완화** (`E[τ]`, `rel`) | 순수 AR 대비 가속 |
|---|---|---:|---:|---:|
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`1,034.53 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`960.15 tok/s`** (`14.50`) | **`960.78 tok/s`** (`14.33`, `rel=1`) | **10.2×** |
| **`sparkDash` EN — `json_c1` (자유)** | `to=user` | **`486.89 tok/s`** (`7.29`) | **`558.78 tok/s`** (`8.50`, `rel=5`) | **5.2× / 6.0×** |
| **`sparkDash` EN — `json_guided_c1`** *(스키마 강제)* | `to=user` | **`441.19 tok/s`** (`7.73`) | _(100% 무손실 문법)_ | **4.7×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`301.56 tok/s`** (`4.55`) | **`312.60 tok/s`** (`4.81`, `rel=6`) | **3.2× / 3.4×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`1,031.75 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`744.27 tok/s`** (`11.09`) | **`778.21 tok/s`** (`11.59`, `rel=1`) | **7.9× / 8.2×** |
| **`sparkDash-KO` — `json_c1` (자유)** | `to=user` | **`527.64 tok/s`** (`7.97`) | **`553.18 tok/s`** (`8.50`, `rel=1`) | **5.7× / 5.9×** |
| **`sparkDash-KO` — `json_guided_c1`** *(스키마 강제)* | `to=user` | **`474.61 tok/s`** (`8.50`) | _(100% 무손실 문법)_ | **5.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`179.35 tok/s`** (`2.68`) | **`184.16 tok/s`** (`2.83`, `rel=16`) | **1.9× / 2.0×** |

---

## RTX 5060 Ti 16GB 실측 벤치마크 (소비자 16 GB & 12 GB WDDM 티어)

측정 환경: **`1× NVIDIA GeForce RTX 5060 Ti 16GB`** (`36 SMs`, `180 W`, `448 GB/s` GDDR7, `T=0.0`, Best-of-3).

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5060ti_ko.png" alt="BlackwellXceed-Dense v0.1.0 RTX 5060 Ti 16GB 실측 벤치마크" width="760">
</p>

### 1. 순수 프리필 (`4K / 16K / 32K`) 및 순수 AR (`M=1`)

| 프리셋 / 양자화 | `4K` 프리필 | `16K` 프리필 | `32K` 프리필 | 순수 AR (`M=1`) | 50L 비전 (`512×512`) |
|---|---:|---:|---:|---:|---:|
| **순수 `NVFP4` (`MODE=2` All 1-Term)** | **`3,689.2 tok/s`** | **`3,263.5 tok/s`** | **`2,913.7 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **순수 `NVFP4` (`MODE=1` Zero-KLD)** | **`3,285.3 tok/s`** | **`2,935.4 tok/s`** | **`2,642.1 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)** | **`1,699.0 tok/s`** | **`1,612.3 tok/s`** | **`1,529.6 tok/s`** | **`27.16 tok/s`** | **`203.36 ms`** |
| **`Win12G` 고품질 (`3.22 bpw`, `10.43 GiB`)** | **`1,634.6 tok/s`** | **`1,549.6 tok/s`** | **`1,473.7 tok/s`** | **`33.80 tok/s`** | **`203.36 ms`** |

### 2. `DFlash-2` 투기 디코딩 — `Win16G` (`13.94 GiB`) & `Win12G-DFlash` (`10.57 GiB`)

| 도메인 (`T=0.0`, `256 tok`) | `Win16G` 무손실 (`E[τ]`) | `Win16G` 완화 (`E[τ]`) | `Win12G-DFlash` 무손실 (`E[τ]`) | `Win12G-DFlash` 완화 (`E[τ]`) |
|---|---:|---:|---:|---:|
| **EN `structured_c1`** | **`273.97 tok/s`** (`15.94`) | — | **`295.26 tok/s`** (`15.94`) | — |
| **EN `code_c1`** | **`253.31 tok/s`** (`14.50`) | **`253.90 tok/s`** (`14.33`) | **`159.55 tok/s`** (`8.50`) | **`201.18 tok/s`** (`10.62`) |
| **EN `json_c1` (자유)** | **`130.44 tok/s`** (`7.29`) | **`148.67 tok/s`** (`8.50`) | **`126.41 tok/s`** (`6.54`) | **`143.39 tok/s`** (`7.50`) |
| **EN `json_guided_c1`** *(스키마)* | **`133.53 tok/s`** (`7.73`) | _(무손실)_ | **`127.96 tok/s`** (`6.89`) | _(무손실)_ |
| **EN `prose_c1`** | **`70.91 tok/s`** (`3.81`) | **`89.04 tok/s`** (`5.10`) | **`72.59 tok/s`** (`3.49`) | **`101.05 tok/s`** (`5.20`) |
| **KO `structured_c1`** | **`271.24 tok/s`** (`15.94`) | — | **`293.08 tok/s`** (`15.94`) | — |
| **KO `code_c1`** | **`193.87 tok/s`** (`10.88`) | **`249.46 tok/s`** (`14.50`) | **`269.53 tok/s`** (`14.33`) | **`269.43 tok/s`** (`14.33`) |
| **KO `json_c1` (자유)** | **`157.04 tok/s`** (`9.11`) | **`150.44 tok/s`** (`8.79`) | **`153.63 tok/s`** (`7.97`) | **`154.79 tok/s`** (`8.23`) |
| **KO `json_guided_c1`** *(스키마)* | **`186.57 tok/s`** (`11.09`) | _(무손실)_ | **`146.80 tok/s`** (`7.97`) | _(무손실)_ |
| **KO `prose_c1`** | **`53.17 tok/s`** (`2.83`) | **`57.05 tok/s`** (`3.23`) | **`53.87 tok/s`** (`2.60`) | **`80.38 tok/s`** (`4.11`) |

---

## 멀티모달 비전 (50L QAT `MXFP8` + `NVFP4`)

Meta 공식 QAT `MXFP8` + `NVFP4` 체크포인트를 비트 무손실 리패킹한 50레이어 비전 인코더(`1.61 GiB`)를 내장하고 있습니다. CLI `--image` 옵션 및 OpenAI 호환 `/v1/chat/completions`의 `image_url` (`data:image/...;base64,...`)을 지원하며, 잔여 VRAM에 따라 `FULL-VRAM` / `HYBRID` / `RAM-STREAM`을 자동 선택합니다(`--vision-mode auto|vram|hybrid|stream`).

```bash
# 방법 A 사전 빌드 시 BXD=./bxd, 방법 B 리눅스 소스 빌드 시 BXD=./build-cuda/bxd 설정
# 50레이어 비전 인코더 벤치마크 (Warm Best-of-3)
"$BXD" vision-check --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf --image sample.png --reps 3

# 비전 + 텍스트 + DFlash-2 동시 추론
"$BXD" run --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --image sample.png --prompt "이 이미지를 자세히 설명해 주세요."
```

---

## 빠른 시작

### 1. 사전 빌드 바이너리 (`v0.1.1` Linux · Windows `sm_120a`) 또는 소스 빌드

```bash
# 방법 A (Linux): Linux x86_64 Blackwell sm_120a 사전 빌드 바이너리 (CUDA 12.8+)
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.1.1/bxd-linux-x86_64-sm120a -o bxd
chmod +x bxd
export BXD=./bxd

# 방법 B (Linux): 소스 빌드 (CUDA 12.8+, GCC 13)
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda -j
export BXD=./build-cuda/bxd

# 호스트 테스트 및 Blackwell sm_120a 커널 정합성 검증
./build-cuda/bxd-host-tests
"$BXD" kcheck --device 0
```

```powershell
# 방법 A (Windows): Windows x64 Blackwell sm_120a 사전 빌드 바이너리 (CUDA 12.8+ 드라이버)
curl.exe -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.1.1/bxd-win64-sm120a.exe -o bxd.exe

# 방법 B (Windows MSVC + CUDA 12.8+, PowerShell):
cmake -S . -B build-cuda -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda --config Release -j
.\build-cuda\Release\bxd-host-tests.exe
.\build-cuda\Release\bxd.exe kcheck --device 0
```

### 2. 모델 준비 (HuggingFace 사전 변환 모델 또는 28초 순수 `NVFP4` CPU 변환)

```bash
# 소비자 16GB Windows WDDM (RTX 5060 Ti / 5080 16GB):
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models_win16g

# 소비자 12GB Windows WDDM (RTX 5070 12GB):
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ --local-dir ./models_win12g

# RTX 5090 32GB (순수 Meta QAT NVFP4 — GPU 없이 CPU에서 ~28초 무손실 변환!):
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./hf_muse_nvfp4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./hf_dflash_nvfp4

python3 tools/blackwell/convert_hf_muse_glimmer_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf --preset nvfp4

python3 tools/blackwell/convert_hf_dflash_blackwell.py \
  ./hf_dflash_nvfp4 ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf --mode NVFP4

python3 tools/blackwell/convert_hf_mmproj_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf
```

### 3. 추론 · 벤치마크 · OpenAI 호환 서버 실행

```bash
# 위에서 지정한 BXD=./bxd 또는 BXD=./build-cuda/bxd 사용 (Windows는 .\build-cuda\Release\bxd.exe)
# 무손실 DFlash-2 생성 (T=0.0)
"$BXD" run --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "파이썬으로 이진 탐색을 구현해 주세요."

# 가변 완화 수락 (산문 및 자유 JSON 가속)
"$BXD" run --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --relax 0.30 --relax-prose 0.10 \
  --prompt "해시 맵의 충돌 해결 방식을 설명해 주세요."

# 순수 프리필 벤치마크 (BXD_W4A4_MODE=1 기본 Zero-KLD | MODE=2 All 1-Term)
BXD_W4A4_MODE=2 "$BXD" run --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none --prefill-only 4096 --prefill-only 16384 --prefill-only 65536 --reps 3

# OpenAI 호환 HTTP/SSE 서버 + 내장 웹 UI (텍스트 + 비전)
"$BXD" serve --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --ctx 32768 --host 0.0.0.0 --port 8080
```

### 환경 변수 (고급 튜닝)

| 환경 변수 | 설정값 | 설명 |
|---|---|---|
| `BXD_W4A4_MODE` | `1` *(기본)* / `2` | `1`: Zero-KLD 2-Term 어텐션 + 1-Term MLP, `2`: All 1-Term 프리필 최대 속도 |
| `BXD_W4A4_TILE` | `auto` *(기본)* / `compact` / `large` | 실기 마이크로 오토튜너 수동 오버라이드 (`compact` 2-CTA/SM vs `large` 3-스테이지 링) |
| `BXD_W4A4_GM` | 양의 정수 *(기본: 자동)* | L2 가변형 2D CTA 스위즐 그룹 크기(`group_m`) 수동 지정 |
| `BXD_W4A4_VERBOSE` | `1` | 첫 프리필 시 실기 W4A4 오토튜너 측정 결과를 콘솔에 출력 |
| `BXD_MAX_BATCH` | `256`–`4096` *(기본: 자동)* | 프리필 활성화 배치 상한 수동 제한(64 배수 내림); `256K–512K` 초장문이나 다중 엔진 동시 구동 시 VRAM 절약 |

---

## 라이선스

Apache License 2.0.
