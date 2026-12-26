# BlackwellXceed-Dense

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **統合ハブ `CUDAXceed v1.0.1` リリース：** 本アーキテクチャ特化フォークは 5 世代ネイティブ統合エンジン **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**（`sm_70..sm_121a` + `sm_61`）からビルドされています。**[統合ハブを Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · [インタラクティブセットアップハブ](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [スポンサー](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.0.0-10B981.svg" alt="Version: v1.0.0" />
  <img src="https://img.shields.io/badge/Arch-Blackwell%20(sm_120a%20%2F%20sm_121a)-76B900.svg" alt="Blackwell sm_120a / sm_121a" />
  <img src="https://img.shields.io/badge/Scope-Lean%20Dense%2FVLM-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.0.0-2563EB.svg" alt="Upstream CUDAXceed v1.0.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

アップストリーム **[CUDAXceed v1.0.0](https://github.com/wjsghk7664/CUDAXceed)** から決定論的にエクスポートされたアーキテクチャ特化派生リポジトリです（`CX_ARCH_PACKS=blackwell;ampere;portable`、`CX_MODEL_SCOPE=dense`）。

> [!NOTE]
> **次期 `v1.1` 量子化ロードマップ**：専用 **`FITQ 2.0`** 量子化フォーマットのサポートは、次期 **`v1.1`** パッチ/マイナーリリースにて `CUDAXceed` および全 10 アーキテクチャフォークへ導入予定です。`v1.0.0` では検証済みの 5th-Gen `NVFP4` (`mxf4nvf4`), `W4A4` / `MXFP8`, `VTQ 1.0`, `FITQ 1.0` を提供します。

---

## アーキテクチャ主要特長

- **軽量スタンドアロン Blackwell `sm_120a/sm_121a` Dense/VLM 専用エンジン**：MoE 翻訳単位を完全除外（約 178 ファイル）し、`bxd` と標準 `vx` エイリアスを出力、ARM64 DGX Spark `sm_121a` を自動検出。
- **第 5 世代 `NVFP4` Tensor Core 性能**：RTX 5090 32GB で `Gemma-4-31B` 4K プリフィル `8,084.9 tok/s`・ロスレス `DFlash2` `496.00 / 870.27 tok/s`・`C=16` `3,849.86 / 4,133.64 tok/s`、さらに `Llama-3.3-70B` を 32GB フル VRAM（RAW `47.01 tok/s`）で実行。
- **16GB コンシューマーから 128GB UMA まで対応**：RTX 5060 Ti 16GB で `Gemma-4-12B` `302.08 / 441.16 tok/s`（`C=16` `2,217.32 / 2,347.56 tok/s`）、`Muse-30B` フル VRAM `204.66 / 320.96 tok/s` を実証。

---

## リポジトリ仕様

| 項目 | 仕様 |
| :--- | :--- |
| **リリースバージョン** | **`v1.0.0`**（`CUDAXceed v1.0.0` SSOT 同期） |
| **対象アーキテクチャ** | **Blackwell（`sm_120a / sm_121a`）** — RTX 5090 / 5080 / 5070 / 5060 Ti, RTX PRO 6000 Blackwell, DGX Spark GB10 (ARM64 128GB UMA) |
| **モデル範囲** | **軽量スタンドアロン汎用 Dense/VLM 専用**（MoE 翻訳単位なし；`Muse-Glimmer`、`Gemma 2/3/4`、`Llama 3/3.3`、`Qwen 2.5/3`、`Phi-3/4`、`EXAONE`、Vision VLM） |
| **CMake 軸設定** | `CX_ARCH_PACKS=blackwell;ampere;portable` · `CX_MODEL_SCOPE=dense` |
| **出力バイナリ** | `bxd` + `vx` alias |
| **CUDA ツールキット** | CUDA 12.8 / 12.9 / 13.x (12.9+ for DGX Spark sm_121a) |
| **同一アーキテクチャ姉妹フォーク** | **BlackwellXceed** |
| **量子化コーデック（`v1.0.0`）** | 5th-Gen `NVFP4` (`mxf4nvf4`), `W4A4` / `MXFP8`, `VTQ 1.0`, `FITQ 1.0` *（`FITQ 2.0` は `v1.1` 対応予定）* |

---

## クイックスタート

### 1. ビルドとテスト

```bash
# CUDA build (sm_120a / sm_121a, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBXD_CUDA=ON -DBXD_CUDA_ARCH="120a-real" -DBXD_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=OFF -DBXD_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
# NVIDIA DGX Spark (ARM64 GB10 sm_121a 128 GB UMA, CUDA 12.9+)
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBXD_CUDA=ON -DBXD_CUDA_ARCH=121a-real -DBXD_WERROR=ON
cmake --build build-spark -j

```

### 2. 実行とサービング

```bash
# Synthetic GPU kernel self-check (0 failures expected)
./build-cuda/bxd kcheck

# OpenAI / Anthropic / Responses / Ollama HTTP server (lossless DFlash-2 + Vision + FP4 KV)
./build-cuda/bxd serve \
  --model ./models/model.fitq \
  --drafter ./models/drafter_dflash2.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode fp4 --no-relax \
  --host 127.0.0.1 --port 8080

# Canonical vx alias is also installed alongside bxd:
./build-cuda/vx serve ./models/model.fitq --drafter ./models/drafter_dflash2.gguf --port 8080
```

---

## 検証済み実機ベンチマーク（`v1.0.0`）

以下の全数値は凍結された `CUDAXceed v1.0.0` キャンペーンにおいてフル TDP の実機 **Blackwell（`sm_120a / sm_121a`）** ハードウェアで直接計測した原数値であり、TensorFold `sparkDash`（EN）+ `sparkDash-KO`（KO）、TTFT 分離 `vx-prefill`、ウォームアップ除外 Best-of-3（`--reps 4`）、厳密ロスレス検証（`--no-relax`）に基づきます。

### Blackwell (`sm_120a`) — 1x RTX 5060 Ti 16GB (180W, 386.6 GB/s GDDR7, PCIe 5.0 x8)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 4.50 bpw (6.24 GiB Full-VRAM) | 4K: `4,967.3` / 16K: `3,746.6` / 32K: `2,527.3` | mean `56.18` / max `56.56` (10p) | DFlash2 (Lossless): mean `302.08` / max `441.16`, E[τ] mean 7.45 / max 11.09 | C=16 agg `2,217.32` / pure `2,347.56` (E[τ]=9.09) | 4K PF `4,773.2→4,967.3` (1.04×) |
| **`Muse-Glimmer-1.5-30B`** | Win16G NVFP4/VTQ 3.85 bpw (12.48 GiB Full-VRAM) | 4K: `1,688.2` / 16K: `1,609.1` / 32K: `1,531.8` | mean `30.62` / max `30.65` (10p) | DFlash2 (Lossless): mean `204.66` / max `320.96`, E[τ] mean 10.32 / max 15.94 | C=16 agg `641.88` / pure `930.44` (E[τ]=15.94) | 4K PF `1,089.9→1,688.2` (1.55×); RAW `25.98→30.62` (1.18×); Spec `195.28→204.66` (1.05×) |
| **`Gemma-4-31B-IT`** | Win16G VTQ 3.34 bpw (11.95 GiB Full-VRAM) | 4K: `1,141.6` / 16K: `936.4` / 32K: `704.2` | mean `28.07` / max `28.24` (10p) | DFlash2 (Lossless): mean `159.91` / max `285.22`, E[τ] mean 8.32 / max 14.17 | — | 4K PF `851.1→1,141.6` (1.34×); RAW `20.87→28.07` (1.34×); Spec `153.52→159.91` (1.04×) |

### Blackwell (`sm_120a`) — 1x RTX 5090 32GB (600W, 1,525.6 GB/s GDDR7, 96 MiB L2)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-31B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `8,084.9` / 16K: `5,920.4` / 32K: `4,248.4` | mean `76.23` / max `76.79` (10p) | DFlash2 (Lossless): mean `496.00` / max `870.27`, E[τ] mean 8.47 / max 14.17 | C=16 agg `3,849.86` / pure `4,133.64` (E[τ]=12.79) | — |
| **`Muse-Glimmer-1.5-30B`** | Ada-NVFP4 (100% Full-VRAM) | 4K: `11,879.7` / 16K: `10,921.7` / 32K: `10,047.4` | mean `93.20` / max `93.45` (10p) | — | C=16 agg `1,143.33` / pure `1,212.86` (E[τ]=1.00) | — |
| **`Llama-3.3-70B-Instruct`** | Win32G NVFP4/VTQ (100% Full-VRAM) | 4K: `1,741.5` / 16K: `1,492.3` | mean `47.01` / max `47.10` (10p) | — | — | RAW `30.82→47.01` (1.53×) |

### コミュニティ実測ベンチマーク — 1x RTX 5070 Ti 16GB Win16G（300W、`@canyn-8` 氏提供）

`BlackwellXceed-Dense v0.1.1` 上で 1× RTX 5070 Ti 16GB（300 W、`Muse-Glimmer-1.5-30B` Win16G + NVFP4 DFlash-2、4,096 コンテキスト、INT8 KV、`T=0.0`、ウォームアップ後 3 回最良）にて実測：4K/16K/32K プリフィル `3,375.9 / 3,189.7 / 2,992.9 tok/s`、50 層ビジョンエンコーダ（`512×512`）`56.13 ms`、EN `structured_c1` AR `51.93 tok/s` → `M=16` 厳密 `505.34 tok/s`（`E[τ]=15.94`）、EN `code_c1` AR `52.18 tok/s` → `M=16` 厳密 `462.78 tok/s`（`E[τ]=14.50`）。再現手順と詳細コマンド：[docs/rtx5070ti-win16g.md](docs/rtx5070ti-win16g.md)。

---

## 検証・リリースゲート総括

| 検証ゲート | 検証結果 |
| :--- | :--- |
| **アップストリーム Linux 6 アーキテクチャ CUDA 12.9（`-DVX_WERROR=ON`）** | **247/247 ターゲット**、0 エラー、0 警告、**30/30 CTest**、`119,938` カーネル（64 KiB 超静的 SMEM `0` 件） |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 ターゲット**、0 エラー、0 警告、**30/30 CTest** |
| **3-Lane 実運用 E2E QA（`0 failed`）** | **178/178 合格**：Lane A Mock（`39/39`）、Lane B 実機 V100（`48/48` + `44/44`）、Lane C 実機 Win11 RTX 3060 WDDM（`47/47`） |
| **Codex PR レビューゲート v2.1（`gpt-6.3-astra`）** | 有界 3 ラウンド + 最終 P1 5 件クローズ & 自己監査 → **`P0=0 / P1=0`** |
| **ライセンス・帰属衛生** | **MIT ライセンス**（[LICENSE](LICENSE)）+ [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + 禁止ライセンス検査 **0 ヒット** |

---

<!-- XCEED_HF_MODELS_START -->
## 事前量子化 Hugging Face モデル（`karwin7664`）

**BlackwellXceed-Dense** は軽量 **汎用 Dense & VLM 専用** エンジンとして Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) の対応 Dense/VLM チェックポイント **48** 件（全 **48** 件公開済み）をサポートします（MoE モデルは除外 — MoE + Dense 統合は兄弟リポジトリ [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) を参照してください）。

| モデルファミリー | チェックポイント数 | 主要 / 推奨・対応チェックポイント（`karwin7664`） |
| :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | **18** (`18` 公開済み) | **標準**: ⭐ **[BX-Win12G NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ)** · ⭐ **[BX-Win16G NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ)** · [FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) · [FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) · [AX-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) · [VTQ 3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) · [VTQ 4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw)<br>**Uncensored**: ⭐ **[BX-Win12G NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ)** · ⭐ **[BX-Win16G NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ)** · [FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) · [FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) · [FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) · [AX-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) |
| **Gemma-4-31B-it** | **8** (`8` 公開済み) | **標準**: ⭐ **[BX-NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ)** · ⭐ **[BX-Win12G DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ)** · ⭐ **[BX-Win16G DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ)<br>**Uncensored**: ⭐ **[BX-NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) |
| **G4-MeroMero-31B** | **3** (`3` 公開済み) | **ファインチューン**: [v1 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw) · [v2 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) · [v2 FITQ 4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) |
| **Gemma-4-12B-it** | **7** (`7` 公開済み) | **標準**: ⭐ **[BX-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) · [FITQ sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ)<br>**Uncensored**: ⭐ **[BX-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) |
| **Llama-3.3-70B-Instruct** | **6** (`6` 公開済み) | **標準**: ⭐ **[BX-NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)<br>**Uncensored**: ⭐ **[BX-NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) |
| **Qwen3-32B** | **6** (`6` 公開済み) | **標準**: ⭐ **[BX-NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ)<br>**Uncensored**: ⭐ **[BX-NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) · [VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) |

- **4 言語完全モデルカタログ（`CUDAXceed`）**：**[docs/MODELS.ja.md](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ja.md)** · **[English](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.md)** · **[한국어](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ko.md)** · **[简体中文](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.zh-CN.md)**
- **コンパニオン量子化ツール・フル MoE 兄弟リポジトリ**：[**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed)
<!-- XCEED_HF_MODELS_END -->

---

## ライセンス

**MIT License** — [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
