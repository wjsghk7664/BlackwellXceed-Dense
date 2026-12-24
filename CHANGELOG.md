# Changelog

All notable changes to **BlackwellXceed-Dense** (NVIDIA Blackwell (`sm_120a` RTX 50xx / PRO 6000 & `sm_121a` DGX Spark GB10 ARM64)) are documented in this file.

---

## [1.0.0] - 2026-12-24 — Ecosystem Convergence Release (BlackwellXceed-Dense · SSOT Sync)

### English

- Lean standalone export from **CUDAXceed v1.0.0 SSOT** (`191` total files, **zero MoE dead weight**, standalone `CMakeLists.txt` v1.0.0 with `sm_120a` + ARM64 `sm_121a` CI + `audit_ptxas_spills.py` zero-spill gate).
- Preserves all Blackwell strengths (5th-gen `NVFP4` / `W4A4` / `MXFP8` / `VTQ`, Pipeline Parallelism `pp_engine.cu`, `kv_page_pool`, `gguf_writer`, heterogeneous multi-GPU asymmetric split, DGX Spark GB10 ARM64 `sm_121a`, and daily usability suite).
- Absorbs cross-repo Dense v1.0.0 upgrades (**TP=2/TP=4 Extreme Collectives**, **Split-K Flash-Decoding**, **82-SM / INT4 TC prefill**, `fitq1_tp2_backend.cu`, `lora_adapter`, **Hyper-W3** policies, RAII `ScopedStreamCapture`, unified `vx::KvInvalidatedError`, and clean 3-language WebUI).
- Verified on Linux GCC 13.3 `-Werror` (**4/4 CTest PASS**, 0 warnings). Pre-release low-VRAM & high-VRAM Vast.ai physical benchmarks are scheduled before tagging `v1.0.0`.

### 한국어

- **CUDAXceed v1.0.0 SSOT**에서 MoE 데드웨이트 없이 경량 독립 추출(`191` 파일, `sm_120a` + ARM64 `sm_121a` CI 포함 독립 `CMakeLists.txt` v1.0.0 + `audit_ptxas_spills.py` zero-spill 게이트)했습니다.
- 기존 Blackwell 강점(5세대 `NVFP4` / `W4A4` / `MXFP8` / `VTQ`, Pipeline Parallelism `pp_engine.cu`, `kv_page_pool`, `gguf_writer`, 이기종 멀티 GPU 비대칭 분할, DGX Spark GB10 ARM64 `sm_121a`, 실사용성 스위트)을 100% 보존했습니다.
- 생태계 통합 Dense v1.0.0 업그레이드(**TP=2/TP=4 Extreme Collectives**, **Split-K Flash-Decoding**, `fitq1_tp2_backend.cu`, `lora_adapter`, **Hyper-W3** 정책, RAII `ScopedStreamCapture`, 통합 `vx::KvInvalidatedError`, 통합 3개국어 WebUI)를 반영했습니다.
- Linux GCC 13.3 `-Werror` **4/4 CTest PASS**(경고 0건)를 통과했으며, 정식 `v1.0.0` 태그·배포 전 저용량/고용량 Vast.ai 실측 벤치마크를 진행할 예정입니다.

---

