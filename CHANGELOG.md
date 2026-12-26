# Changelog — BlackwellXceed-Dense

All notable changes to **BlackwellXceed-Dense** are documented in this file.

---

## [1.0.0] - 2026-12-26 — Major v1.0.0 GA Release (Synced from CUDAXceed v1.0.0 SSOT)

### English

- **Deterministic Sync from `CUDAXceed v1.0.0` SSOT**: Major `v1.0.0` release for **BlackwellXceed-Dense** (Blackwell `sm_120a / sm_121a`, Lean Standalone Universal Dense/VLM, `CX_ARCH_PACKS=blackwell;ampere;portable`, binary `bxd`).
- **Architecture Convergence & Quantization**: Ships verified 5th-Gen `NVFP4` (`mxf4nvf4`), `W4A4` / `MXFP8`, `VTQ 1.0`, `FITQ 1.0`, full 4-language READMEs (`README.md`, `README.ko.md`, `README.zh-CN.md`, `README.ja.md`), MIT `LICENSE`, and `THIRD_PARTY_NOTICES.md`.
- **Verified Quality Gate**: Upstream 6-arch Linux (`247/247` targets, `-DVX_WERROR=ON`) + Windows MSVC `/W4 /WX` (`236/236` targets), `30/30` CTest, `178/178` 3-Lane E2E QA (`0 failed`), and Codex PR Review Gate v2.1 (`gpt-6.3-astra`, `P0=0 / P1=0`).
- **Upcoming `v1.1` Roadmap**: Dedicated **`FITQ 2.0`** quantization format support is scheduled for the upcoming **`v1.1`** patch/minor release.

### 한국어

- **`CUDAXceed v1.0.0` SSOT 결정론적 동기화**: **BlackwellXceed-Dense**(Blackwell `sm_120a / sm_121a`, 경량 독립형 범용 Dense/VLM, `CX_ARCH_PACKS=blackwell;ampere;portable`, 바이너리 `bxd`) 정식 `v1.0.0` 메이저 릴리즈입니다.
- **아키텍처 수렴 및 양자화**: 검증된 5th-Gen `NVFP4` (`mxf4nvf4`), `W4A4` / `MXFP8`, `VTQ 1.0`, `FITQ 1.0`, 4개국어 README(`README.md`, `README.ko.md`, `README.zh-CN.md`, `README.ja.md`), MIT `LICENSE` 및 `THIRD_PARTY_NOTICES.md`를 완비했습니다.
- **검증 게이트 통과**: 업스트림 Linux 6-아키텍처(`247/247` 타깃, `-DVX_WERROR=ON`) + Windows MSVC `/W4 /WX`(`236/236` 타깃), `30/30` CTest, `178/178` 3-Lane E2E QA(`0 failed`), Codex PR 리뷰 게이트 v2.1(`gpt-6.3-astra`, `P0=0 / P1=0`)을 통과했습니다.
- **차기 `v1.1` 로드맵**: 전용 **`FITQ 2.0`** 양자화 포맷 지원은 차기 **`v1.1`** 패치/마이너 릴리즈에 반영될 예정입니다.

### 简体中文

- **与 `CUDAXceed v1.0.0` SSOT 确定性同步**：**BlackwellXceed-Dense**（Blackwell `sm_120a / sm_121a`，精简独立通用 Dense/VLM，`CX_ARCH_PACKS=blackwell;ampere;portable`，二进制 `bxd`）正式 `v1.0.0` 大版本发布。
- **架构收敛与量化支持**：交付经实测验证的 5th-Gen `NVFP4` (`mxf4nvf4`), `W4A4` / `MXFP8`, `VTQ 1.0`, `FITQ 1.0`、4 语种完整 README（`README.md`、`README.ko.md`、`README.zh-CN.md`、`README.ja.md`）、MIT `LICENSE` 与 `THIRD_PARTY_NOTICES.md`。
- **完整质量门禁验证**：通过上游 Linux 6 架构（`247/247` 目标，`-DVX_WERROR=ON`）与 Windows MSVC `/W4 /WX`（`236/236` 目标）、`30/30` CTest、`178/178` 3-Lane 端到端 QA（`0 failed`）及 Codex PR 审查门禁 v2.1（`gpt-6.3-astra`，`P0=0 / P1=0`）。
- **后续 `v1.1` 路线图**：专用 **`FITQ 2.0`** 量化格式支持已排期在即将发布的 **`v1.1`** 补丁/次版本中落地。

### 日本語

- **`CUDAXceed v1.0.0` SSOT との決定論的同期**：**BlackwellXceed-Dense**（Blackwell `sm_120a / sm_121a`、軽量スタンドアロン汎用 Dense/VLM、`CX_ARCH_PACKS=blackwell;ampere;portable`、バイナリ `bxd`）の正式 `v1.0.0` メジャーリリースです。
- **アーキテクチャ収束と量子化対応**：検証済みの 5th-Gen `NVFP4` (`mxf4nvf4`), `W4A4` / `MXFP8`, `VTQ 1.0`, `FITQ 1.0`、4 言語完全 README（`README.md`、`README.ko.md`、`README.zh-CN.md`、`README.ja.md`）、MIT `LICENSE`、および `THIRD_PARTY_NOTICES.md` を同梱します。
- **品質ゲート検証完了**：アップストリーム Linux 6 アーキテクチャ（`247/247` ターゲット、`-DVX_WERROR=ON`）および Windows MSVC `/W4 /WX`（`236/236` ターゲット）、`30/30` CTest、`178/178` 3-Lane E2E QA（`0 failed`）、Codex PR レビューゲート v2.1（`gpt-6.3-astra`、`P0=0 / P1=0`）を通過しました。
- **次期 `v1.1` ロードマップ**：専用 **`FITQ 2.0`** 量子化フォーマットサポートは次期 **`v1.1`** パッチ/マイナーリリースで導入予定です。
