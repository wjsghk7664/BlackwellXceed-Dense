# BlackwellXceed-Dense (`bxd`)

> [English README](README.md)

**BlackwellXceed-Dense (`bxd`)**는 **소비자용 NVIDIA Blackwell (`sm_120a`: RTX 5060 Ti 16GB / RTX 5070 12GB / RTX 5080 16GB / RTX 5090 32GB)** 환경의 **Windows WDDM** 및 **Linux** VRAM 예산에 맞춰 Dense LLM과 멀티모달 비전 모델(`Muse-Glimmer-1.5-30B` 등)을 구동하는 네이티브 CUDA 추론 엔진입니다.

## 주요 기능

- **Blackwell `sm_120a` 네이티브 양자화 커널**:
  - **`GGML_NVFP4` (`NVFP4-SP` 슈퍼타일, `4.50 bpw`)**: NVIDIA ModelOpt QAT `NVFP4` 체크포인트(`weight` + `weight_scale` UE4M3 + `weight_scale_2`)를 무손실 비트 일치로 로드하며, 1사이클 하드웨어 `cvt.rn.f16x2.e2m1x2` + `mma.sync.aligned.m16n8k16` SpecTree 검증 + 무손실 cuBLAS 스트립 언팩 프리필을 수행합니다.
  - **`VTQ 1.0` (`VTQ_T2..T5`, `2.625–5.125 bpw`)**: 순수 `4.50 bpw` NVFP4가 넘치는 **Windows 12GB / 16GB WDDM** 환경을 위한 가변 bpw 쿼드페어 트렐리스 양자화 및 `sm_120a` 네이티브 `mma_m16n8k16` 커널을 제공합니다.
  - **`MXFP4` & `MXFP8`**: 50층 QAT `MXFP8` + `NVFP4` 비전 타워(`~1.63 GiB`)를 비트 일치로 구동하며 VRAM 여유에 따라 Full-VRAM / Hybrid / Pinned-RAM 스트리밍을 자동 전환합니다.
- **DFlash-2 무손실 투기 디코딩**: QAT `NVFP4` 및 경량 `VTQ` 드래프터, CUDA Graph 캡처, `B=16` 배치 불변 SpecTree 검증, JSON Schema 문법 제약 생성을 지원합니다.
- **Windows WDDM 소비자용 프리셋**:
  - **12GB Windows (`RTX 5070 12GB`, ≤ 10.4 GiB)**: `win12g` (`3.19 bpw`, `9.86 GiB`) 및 `win12g-dflash` (`2.85 bpw`, `8.95 GiB` + DFlash-2).
  - **16GB Windows (`RTX 5060 Ti / 5080 16GB`, ≤ 14.0 GiB)**: `win16g` (`3.78 bpw`, QAT `NVFP4` Attn/Head + `VTQ_T3P5` FFN, `11.78 GiB` + DFlash-2 + 32K KV, WDDM 페이징 0%).
  - **24GB / 32GB+ (`RTX 5090 32GB` 및 Linux 16GB)**: `nvfp4` (`4.50 bpw`, Meta QAT `NVFP4` 원본 무손실, `13.89 GiB`).

## 빌드

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real
cmake --build build-cuda -j
./build-cuda/bxd-host-tests
./build-cuda/bxd kcheck
```

*RTX 5060 Ti 16GB (`sm_120a`) 실측 벤치마크는 `v0.1.0` 릴리즈에 반영됩니다.*
