# BlackwellXceed-Dense (`bxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/tag/v0.4.0"><img src="https://img.shields.io/badge/release-v0.4.0-2563EB.svg" alt="Release v0.4.0" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/CUDA-Blackwell%20sm__120a%20%7C%20sm__121a-0D9488.svg" alt="CUDA Blackwell sm_120a / sm_121a" /></a>
  <a href="#4-マルチプロトコルサービングclaude-code--codex-cli--ollama--ルーターモードおよび異種マルチ-gpu"><img src="https://img.shields.io/badge/APIs-OpenAI%20%7C%20Anthropic%20%7C%20Ollama-7C3AED.svg" alt="OpenAI Anthropic Ollama APIs" /></a>
  <a href="#huggingface-上の量子化済みモデル"><img src="https://img.shields.io/badge/Formats-NVFP4%20%7C%20VTQ%20%7C%2028%20GGUF-F59E0B.svg" alt="Quant Formats" /></a>
  <a href="#マルチリクエスト連続バッチングベンチマークv031--muse-glimmer-15-30b"><img src="https://img.shields.io/badge/Multi--Req%20DFlash--2-10,104.4%20tok%2Fs%20Lossless-059669.svg" alt="Multi-Req DFlash-2 Lossless" /></a>
</p>

**BlackwellXceed-Dense (`bxd`)** は、**NVIDIA Blackwell**（`sm_120a` & `sm_121a`）GPU 専用に設計されたネイティブ C++20/CUDA 推論エンジンです。

- **対応ハードウェアおよび異種マルチ GPU（`v0.4.0`）**:
  - コンシューマー向け **12 GB / 16 GB Windows WDDM**（`RTX 5070`、`RTX 5060 Ti`、`RTX 5080`）、**32 GB+** フラッグシップ（`RTX 5090`、`RTX PRO 6000`）、および **NVIDIA DGX Spark**（`GB10`、`sm_121a` ARM64 `128 GB` ユニファイドメモリ）に対応します。
  - **異種マルチ GPU 非対称分割（`--devices 0,1 --tensor-split auto|75,25`）**: 帯域幅と VRAM に応じて重み付けを行う**非対称 TP=2** または **VRAM 比例パイプライン並列（`--pp`）**により、スペックの異なる GPU（例: `RTX 5090 32GB + RTX 5060 Ti 16GB`）を組み合わせて運用できます。
- **手軽な日常運用とマルチプロトコルサービング（`v0.4.0`）**:
  - SHA-256 検証付きワンラインインストーラー、組み込み HuggingFace Hub（`bxd pull` / `bxd list` / `bxd rm`）、同ディレクトリ内の `DFlash` ドラフターおよび `Vision` `mmproj` の自動検出、`--ctx auto`、`.toml`/`.json` 設定ファイル、そして**ルーターモード**（`--models-dir` によるオンデマンド VRAM ホットスワップ）を備えています。
  - **OpenAI**（`/v1/chat/completions`、**Codex CLI** 向け `/v1/responses`）、**Anthropic**（プロキシ不要で **Claude Code** を動かせる `/v1/messages`）、**Ollama**（`/api/*`）を単一ポートで同時にネイティブ提供し、ゼロ CDN のモダンな **KO/EN WebUI** および CJK 対応の対話型 **`bxd chat`** ターミナル REPL も同梱しています。
- **フルスタック Blackwell アクセラレーション**:
  - 連続バッチング + Paged Radix CoW `NVFP4+FWHT` KV（最大 `c=128`）、`NVFP4`、`VTQ`、`MXFP4`、`MXFP8`、ロスレス `DFlash`/`DFlash-2` 投機的デコーディング、およびネイティブ Vision・ツール呼び出しに対応しています。
  - **`Meta Muse-Glimmer-1.5-30B`**（RTX 5090 で `c=128` 時 **`10,104.4 tok/s`** ロスレス · DGX Spark で **`2,483.8 tok/s`**）および **`Google Gemma 4 31B Dense`** をファーストクラスでサポートします。
- **汎用 Dense GGUF モデルとゼロ依存の移植性**:
  - `Gemma 2/3/4`、`Llama 3/3.1/3.2/3.3/4`、`Qwen 2/2.5/3`、`Mistral`/`Ministral`/`Devstral`/`Codestral`、`Phi-3/4`、`DeepSeek-R1-Distill`、`EXAONE` などのモデルを、**全 28 種類の標準 GGML 量子化フォーマット**（`Q4_K_M`、`Q5_K_M`、`Q6_K`、`Q8_0`、`IQ4_XS`、`BF16` など）で動作させられます。
  - **Windows MSVC**、**Linux x86_64**、**Linux ARM64（`aarch64`）**において、外部の Driver API や TMA 依存を一切必要としません。

**目次:** [クイックスタート](#クイックスタート) · [マルチプロトコルサービング & マルチ GPU](#4-マルチプロトコルサービングclaude-code--codex-cli--ollama--ルーターモードおよび異種マルチ-gpu) · [量子化済みモデル](#huggingface-上の量子化済みモデル) · [主要アーキテクチャ](#主要なアーキテクチャ上の特徴) · [マルチリクエストベンチマーク（`v0.3.1`）](#マルチリクエスト連続バッチングベンチマークv031--muse-glimmer-15-30b) · [Gemma 4 31B ベンチマーク（`v0.3.0`）](#gemma-4-31b-dense-ベンチマークv030) · [Muse-Glimmer & DGX Spark ベンチマーク](#muse-glimmer-15-30b-vram-内訳とベンチマーク) · [マルチモーダル Vision](#マルチモーダル-visiongemma-4-27l--muse-50l)

---

## クイックスタート

### 1. ワンライン検証済みインストール（`v0.4.0`）・バイナリ直接取得・ソースビルド

#### ワンラインインストーラー（`sm_120a` / DGX Spark `sm_121a` 自動検出 + `SHA256SUMS.txt` 検証）

```bash
# Linux（x86_64 RTX 50xx/PRO 6000 および ARM64 DGX Spark GB10）
curl -fsSL https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed-Dense/main/scripts/install.sh | bash
```

```powershell
# Windows x64（PowerShell — %LOCALAPPDATA%\BlackwellXceed にインストールし、ユーザー PATH に追加）
irm https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed-Dense/main/scripts/install.ps1 | iex
```

#### ゼロフリクション Pull・Chat・Serve（DFlash + Vision 自動検出・`--ctx auto` 対応）

```bash
# 量子化済み Blackwell バンドルを HuggingFace から直接取得（SHA-256 検証付き）
bxd pull hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ
bxd list

# キャッシュ済み HF リポジトリや任意のローカルフォルダから対話型チャットまたはマルチプロトコルサーバーを起動
# （同ディレクトリ内の DFlash ドラフターと Vision mmproj を自動検出し、安全な --ctx auto を自動選択します）
bxd chat hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ
bxd serve hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ --port 8080
```

#### 手動バイナリダウンロード（`v0.4.0`）またはソースビルド

#### Linux（`x86_64`、RTX 50xx / PRO 6000 `sm_120a`、CUDA 12.8+、GCC 13）

```bash
# 方法 A: ビルド済み Blackwell sm_120a バイナリ
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-linux-x86_64-sm120a \
  -o bxd
chmod +x bxd
export BXD=./bxd

# 方法 B: ソースからビルド
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda -j
export BXD=./build-cuda/bxd

# ホストテストおよび sm_120a カーネルの検証
./build-cuda/bxd-host-tests
"$BXD" kcheck --device 0
```

#### NVIDIA DGX Spark（`aarch64` / ARM64、GB10 `sm_121a` 128 GB ユニファイドメモリ、CUDA 12.9+）

```bash
# 方法 A: ビルド済み Blackwell sm_121a ARM64 バイナリ
curl -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-linux-aarch64-sm121a \
  -o bxd
chmod +x bxd
export BXD=./bxd

# 方法 B: ソースからビルド（CUDA 12.9+ 環境で aarch64 -> 121a-real を自動検出）
cmake -S . -B build-spark -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_WERROR=ON
cmake --build build-spark -j
export BXD=./build-spark/bxd

# マルチリクエスト連続バッチングサーバー（同時実行数の自動最適化 + Paged Radix CoW NVFP4+FWHT KV）
"$BXD" serve ./out --parallel auto --kv-nvfp4 --ctx 65536 --port 8080
```

#### Windows（`x64`、RTX 50xx `sm_120a`、MSVC + CUDA 12.8+、PowerShell）

```powershell
# 方法 A: ビルド済み Windows x64 Blackwell sm_120a バイナリ
curl.exe -fL https://github.com/wjsghk7664/BlackwellXceed-Dense/releases/download/v0.4.0/bxd-win64-sm120a.exe `
  -o bxd.exe

# 方法 B: ソースからビルド
cmake -S . -B build-cuda -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build-cuda --config Release -j

# ホストテストおよび sm_120a カーネルの検証
.\build-cuda\Release\bxd-host-tests.exe
.\build-cuda\Release\bxd.exe kcheck --device 0
```

### 2. モデルの変換と準備

#### A. Google Gemma 4 31B Dense（`v0.3.0` — 量子化済み 16G/12G バンドルまたは Pure `NVFP4` 変換）

```bash
# 方法 1: 16 GB / 12 GB コンシューマー GPU 向け（変換不要。Main +
# DFlash NVFP4 & VTQ_T3 + 27L Vision F16 を同梱）:
hf download karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ --local-dir ./gemma4_win16g
#   -> ./gemma4_win16g/{gemma4-31b-win16g-dflash.gguf, gemma4-31b-dflash-nvfp4.gguf,
#                       gemma4-31b-dflash-vtq-t3.gguf, gemma4-vision-f16.gguf}
hf download karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ --local-dir ./gemma4_win12g
#   -> ./gemma4_win12g/{gemma4-31b-win12g-dflash.gguf, gemma4-31b-dflash-nvfp4.gguf,
#                       gemma4-31b-dflash-vtq-t3.gguf, gemma4-vision-f16.gguf}

# 方法 2: 32 GB GPU / DGX Spark 向け Pure NVFP4（16.10 GiB。ModelOpt NVFP4 ブロックを
# ビット同一でコピーし、BF16 の Attn/Embd を NVFP4 へ量子化）:
hf download nvidia/Gemma-4-31B-IT-NVFP4 --local-dir ./hf_gemma4_31b
hf download z-lab/gemma-4-31B-it-DFlash --local-dir ./hf_gemma4_dflash

python3 tools/blackwell/convert_hf_dense_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-31b-nvfp4.gguf --preset nvfp4
python3 tools/blackwell/convert_hf_dflash_blackwell.py \
  ./hf_gemma4_dflash ./out/gemma4-31b-dflash-nvfp4.gguf --mode NVFP4
python3 tools/blackwell/convert_hf_gemma4_mmproj_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-vision-f16.gguf --quant f16

# オプション: ローカルでのカスタム VTQ ハイブリッド変換（方法 1 にビルド済みファイルが含まれています。
# ローカルで VTQ エンコードを行うには CUDA `vtq_encoder` のビルドが必要です:
# `cmake --build build-cuda --config Release --target vtq_encoder` または `--lib <vtq_encoder>`）:
python3 tools/blackwell/convert_hf_dense_blackwell.py \
  ./hf_gemma4_31b ./out/gemma4-31b-win16g-dflash.gguf --preset win16g-dflash
```

#### B. Meta Muse-Glimmer-1.5-30B（量子化済み 16G/12G バンドルまたは 28 秒 CPU リパック）

```bash
# 16 GB / 12 GB コンシューマー GPU バンドル:
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models_win16g
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ --local-dir ./models_win12g

# 32 GB GPU（RTX 5090 — 約 28 秒で 100% ビット同一の CPU リパック）:
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./hf_muse_nvfp4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./hf_dflash_nvfp4
python3 tools/blackwell/convert_hf_muse_glimmer_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf --preset nvfp4
python3 tools/blackwell/convert_hf_dflash_blackwell.py \
  ./hf_dflash_nvfp4 ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf --mode NVFP4
python3 tools/blackwell/convert_hf_mmproj_blackwell.py \
  ./hf_muse_nvfp4 ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf
```

### 3. 推論・プリフィルベンチマーク・OpenAI サーバーの実行

> Windows 環境では、以下の `"$BXD"` を `.\bxd.exe`（ビルド済みバイナリ）または `.\build-cuda\Release\bxd.exe`（ソースビルド）に読み替えてください。

```bash
# 1A. 16 GB コンシューマー GPU での Gemma 4 31B（方法 1 Win16G バンドル）
#     12 GB GPU の場合は ./gemma4_win12g/gemma4-31b-win12g-dflash.gguf + gemma4-31b-dflash-vtq-t3.gguf を指定
"$BXD" run \
  --model ./gemma4_win16g/gemma4-31b-win16g-dflash.gguf \
  --drafter ./gemma4_win16g/gemma4-31b-dflash-nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "Implement binary search in Python."

# 1B. 32 GB GPU / DGX Spark での Gemma 4 31B（方法 2 Pure NVFP4 -> ./out/）
"$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter ./out/gemma4-31b-dflash-nvfp4.gguf \
  --ctx 32768 --max-tokens 512 --temp 0.0 --no-relax \
  --prompt "Implement binary search in Python."

# 2. Pure Prefill ベンチマーク（BXD_W4A4_MODE=1 デフォルト Zero-KLD | MODE=2 All 1-Term）
BXD_W4A4_MODE=2 "$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter none --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 --reps 3

# 3A. 16 GB コンシューマー GPU での OpenAI HTTP/SSE サーバー + Web UI（テキスト + ツール呼び出し + 27L Vision）
"$BXD" serve \
  --model ./gemma4_win16g/gemma4-31b-win16g-dflash.gguf \
  --drafter ./gemma4_win16g/gemma4-31b-dflash-vtq-t3.gguf \
  --mmproj ./gemma4_win16g/gemma4-vision-f16.gguf \
  --ctx 16384 --host 0.0.0.0 --port 8080

# 3B. 32 GB GPU / DGX Spark での OpenAI HTTP/SSE 連続バッチングサーバー + Web UI
#     （同時実行数の自動スケーリング + Paged Radix CoW NVFP4+FWHT KV）
"$BXD" serve \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./out/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --parallel auto --kv-nvfp4 --ctx 65536 --host 0.0.0.0 --port 8080

# 4. 高並列バッチ DFlash-2 ベンチマーク（デフォルト上限 c=64 | --unlock-concurrency で c=128）
BXD_W4A4_MODE=2 "$BXD" run \
  --model ./out/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./out/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --parallel 128 --unlock-concurrency --kv-nvfp4 --ctx 65536 --temp 0.0 --no-relax \
  --prompt "Implement binary search in Python."
```

### 4. マルチプロトコルサービング（Claude Code · Codex CLI · Ollama · ルーターモード）および異種マルチ GPU

単一の `bxd serve` プロセスが、同一ポート上で **OpenAI**、**Anthropic**、**Ollama** の各プロトコルに同時対応します。`http://127.0.0.1:8080/` でゼロ CDN の KO/EN WebUI を利用できるほか、`/health` の即時レディネス応答（ロード中は `503 {"status":"loading"}` → 完了後に `200 {"status":"ok"}`）も備えています。

```bash
# 1. プロキシ不要の Claude Code（ネイティブ Anthropic Messages API: /v1/messages & /v1/messages/count_tokens）
bxd serve ./gemma4_win16g --alias gemma4-31b --port 8080
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=bxd claude --model gemma4-31b

# 2. Codex CLI & OpenAI Responses API（/v1/responses + previous_response_id ステートストア）
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=bxd codex -m gemma4-31b

# 3. Ollama クライアント（/api/tags, /api/ps, /api/show, /api/chat, /api/generate）
OLLAMA_HOST=http://127.0.0.1:8080

# 4. ルーターモード: モデルバンドル格納フォルダをスキャンし、オンデマンドでホットスワップ（自動 VRAM 解放 + 再ロード）
bxd serve --models-dir ./models --parallel auto --kv-nvfp4 --port 8080
#   手動制御: POST /v1/models/load {"model":"<id>"} | POST /v1/models/unload

# 5. 異種マルチ GPU 非対称分割（例: RTX 5090 32GB + RTX 5060 Ti 16GB）
#    非対称 TP=2（帯域幅+VRAM 自動重み付け GQA/FFN/語彙シャーディング、または明示的な --tensor-split 75,25）:
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --tensor-split auto --kv-nvfp4 --port 8080
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --tensor-split 75,25 --kv-nvfp4 --port 8080
#    スペックの異なる 2..N 基の GPU に対する VRAM 比例パイプライン並列:
bxd serve ./llama33_70b_nvfp4 --devices 0,1 --pp --tensor-split auto --port 8080
```

---

## HuggingFace 上の量子化済みモデル

- **12 GB / 16 GB コンシューマー向け `NVFP4+VTQ` バンドル**: **Google Gemma 4 31B Dense（`v0.3.0`）**および **Meta Muse-Glimmer 1.5 30B** の変換済みバンドルを HuggingFace で公開しています。
  - 各バンドルにはメイン GGUF、`DFlash`/`DFlash-2` ドラフター、および Vision `mmproj` がすべて含まれています。
- **32 GB+ / DGX Spark 向け `Pure NVFP4` チェックポイント**: `tools/blackwell/` を使用することで、HuggingFace の元チェックポイントから CPU 上で約 30 秒で直接変換できます。
  - 元リポジトリ: `nvidia/Gemma-4-31B-IT-NVFP4` + `z-lab/gemma-4-31B-it-DFlash`、または `meta-models/Muse-Glimmer-1.5-30B-NVFP4`。

| 対象 GPU ティア | 重みレシピ | ソース / HuggingFace リポジトリ | メインサイズ | 備考 |
| :--- | :--- | :--- | ---: | :--- |
| **Gemma 4 31B — RTX 5090 32GB / Spark** *(24GB+)* | **Pure `NVFP4`** (`4.50 bpw`) | [`nvidia/Gemma-4-31B-IT-NVFP4`](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4) を変換（`--preset nvfp4`） | **`16.10 GiB`** | ModelOpt `NVFP4` コピー + BF16 Attn/Embd → `NVFP4`。**`776.3 tok/s`** ロスレス、**`256K`** Full-VRAM |
| **Gemma 4 31B — 16 GB コンシューマー** *(Win WDDM / Linux)* ⭐ | **`Win16G-DFlash`** (`NVFP4+VTQ`, `3.34 bpw`) | [`karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) | **`11.95 GiB`** | 16GB でオフロード 0%（+DFlash `825`/`573 MiB` + 27L Vision `1.07 GiB`）。**`261.0 tok/s`** |
| **Gemma 4 31B — 12 GB / 16 GB 64K** *(Win / Linux)* | **`Win12G-DFlash`** (`NVFP4+VTQ`, `2.87 bpw`) | [`karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | **`10.24 GiB`** | DFlash `VTQ_T3`（`573 MiB`）+ 27L Vision `F16`（`1.07 GiB`）を同梱。**`228.4 tok/s`** |
| **Muse 30B — RTX 5090 32GB / DGX Spark** *(24GB+)* | **Pure `NVFP4`** (`4.50 bpw`) | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) を CPU リパック（約 28 秒） | **`14.61 GiB`** | 100% ビット同一 Meta QAT。**`1,034.5 tok/s`**（5090） · **`172.6 tok/s`**（Spark） |
| **Muse 30B — RTX 5060 Ti / 5080 16GB** *(Win WDDM)* ⭐ | **`Win16G`** (`NVFP4+VTQ`, `3.85 bpw`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | NVFP4 Attn/Head + `VTQ_T3P5` FFN（`18.93 dB`）。DF2 込み **`13.94 GiB`** |
| **Muse 30B — RTX 5070 12GB** *(Win WDDM / Linux)* | **`Win12G` & `Win12G-DFlash`** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | `3.22 bpw` AR（`33.8 tok/s`）および `2.94 bpw` +DF2 `VTQ_T3`（`10.57 GiB`） |
| **Muse 30B — 16 GB Uncensored** *(Win WDDM)* | **`Win16G` Uncensored** (`NVFP4+VTQ`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.50 GiB`** | [`melkorvp`](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4) 経由 [`OpenUncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored)。`o_proj 1.00%` + DF2 + 50L Vision |
| **Muse 30B — 12 GB Uncensored** *(Win WDDM / Linux)* | **`Win12G` Uncensored** | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.44` / `9.54 GiB`** | 同一 Uncensored ベース（`KL=0.017`、MMLU `87.7%`）。DF2 `VTQ_T3` 同梱 *(5090: `melkorvp --preset nvfp4` をリパック)* |

### マルチモデル Dense `NVFP4` & `NVFP4+VTQ` スイート（公式オリジナル & Uncensored）

- **同梱アセット**: 以下のすべてのリポジトリに、ネイティブ Blackwell **`NVFP4` `DFlash` / `Companion`** 投機的ドラフターおよび `SHA256SUMS.txt` が含まれています。
- **`Llama-3.3-70B` 外れ値吸収**: `tools/blackwell/convert_hf_dense_blackwell.py` にて **Constant-RMS Norm Absorption** を採用しています。
  - 事前量子化済み ModelOpt NVFP4 コピーをバイパスしつつ、量子化前の FP32 等価変換によって `37.48×` の正規化前外れ値を畳み込みます。
- **シングル 32 GB RTX 5090 での Full-VRAM 動作**: **70.6B `Win32G-NVFP4-VTQ`（`27.95 GiB`、`--preset nvfp4 --ffn-type VTQ_T3`）+ `Llama-3.2-1B`（`671 MiB`）** を **100% Full-VRAM** で実行できます。

| モデルファミリー | バリアント | HuggingFace リポジトリ | 量子化ティアおよび同梱ドラフター | 対象 Blackwell GPU ティア |
| :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | 公式オリジナル | [`karwin7664/BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | Pure `NVFP4` **`6.25 GiB`** + `DFlash NVFP4` `390 MiB` | **1× RTX 5070 12GB / 5060 Ti 16GB / 5080 / 5090**（100% Full-VRAM + DFlash） |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | Pure `NVFP4` **`6.25 GiB`** + `DFlash NVFP4` `390 MiB` | **1× RTX 5070 12GB / 5060 Ti 16GB / 5080 / 5090**（100% Full-VRAM + DFlash） |
| **Gemma 4 31B** | 公式オリジナル | [`karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | Pure `NVFP4` `16.10 GiB` · `Win16G` `13.98 GiB` + `DFlash NVFP4` `824 MiB` / `VTQ` `756 MiB` | **RTX 5090 32GB / DGX Spark**（`NVFP4`）および **RTX 5060 Ti / 5080 16GB**（`Win16G`） |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `16.10 GiB` · `Win16G` `13.98 GiB` + `DFlash NVFP4` `824 MiB` / `VTQ` `756 MiB` | **RTX 5090 32GB / DGX Spark**（`NVFP4`）および **RTX 5060 Ti / 5080 16GB**（`Win16G`） |
| **Qwen3-32B** | 公式オリジナル | [`karwin7664/BX-Qwen3-32B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) | Pure `NVFP4` `17.17 GiB` · `Win16G` **`13.14 GiB`** + `DFlash NVFP4` `1.35 GiB` + `0.6B` `326 MiB` | **RTX 5090 32GB**（`NVFP4`）および **RTX 5060 Ti / 5080 16GB** Full-VRAM（`Win16G`） |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `17.17 GiB` · `Win16G` **`13.14 GiB`** + `DFlash NVFP4` `1.35 GiB` + `0.6B` `326 MiB` | **RTX 5090 32GB**（`NVFP4`）および **RTX 5060 Ti / 5080 16GB** Full-VRAM（`Win16G`） |
| **Llama-3.3-70B** | 公式オリジナル | [`karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) | Pure `NVFP4` `36.97 GiB` · **`Win32G`** **`27.95 GiB`** + `Llama-3.2-1B NVFP4` `671 MiB` | **1× RTX 5090 32GB** 100% Full-VRAM（`Win32G`） · **RTX PRO 6000 96GB / DGX Spark**（`NVFP4`） |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | Pure `NVFP4` `36.97 GiB` · **`Win32G`** **`27.95 GiB`** + `Llama-3.2-1B NVFP4` `671 MiB` | **1× RTX 5090 32GB** 100% Full-VRAM（`Win32G`） · **RTX PRO 6000 96GB / DGX Spark**（`NVFP4`） |

---

## 主要なアーキテクチャ上の特徴

### 1. ゼロフリクション実用スイート・マルチプロトコルサービング・異種マルチ GPU（`v0.4.0`）

- **組み込みモデルハブとバンドル自動検出**:
  - `bxd pull` / `bxd list` / `bxd rm` により、argv セーフな `curl`、標準入力経由の `HF_TOKEN` 認証（プロセス引数に一切露出させない設計）、および純粋 C++20 FIPS 180-4 SHA-256 検証でキャッシュ済み HuggingFace GGUF バンドルを管理できます。
  - 位置引数パス（`bxd serve ./dir`、`bxd chat hf:org/repo`）で同ディレクトリ内の `DFlash` ドラフターや `Vision` `mmproj` を自動検出し（`--no-drafter` / `--no-vision` で無効化可能）、VRAM に安全な `--ctx auto` をデフォルト適用します。`.toml`/`.json` の `--config` ファイルおよび `BXD_*` 環境変数、未知フラグに対するレーベンシュタイン距離ベースのタイポ候補提示を備え、ドラフター用 VRAM が逼迫している場合は VRAM 消費ゼロのサフィックスドラフターへ安全にフォールバックします。
- **ネイティブ・マルチプロトコルサービング（プロキシ不要）**:
  - **Anthropic Messages API**: `/v1/messages`（ストリーミング SSE の `message_start`/`content_block_*`/`message_delta`/`message_stop`、`thinking` ブロック、`tool_use`/`tool_result`、Vision base64）+ `/v1/messages/count_tokens` + `x-api-key` 認証に対応し、プロキシなしで **Claude Code** を直接接続できます。
  - **OpenAI Responses API**: `/v1/responses` + `GET/DELETE /v1/responses/{id}` に加え、上限 256 エントリの `previous_response_id` ステートストア、`reasoning: {effort}`、`function_call`/`function_call_output`、ストリーミング SSE を備え、**Codex CLI** に対応します。
  - **Ollama 互換 API**: `/api/tags`、`/api/ps`、`/api/version`、`/api/show`、`/api/chat`、`/api/generate`（NDJSON ストリーミング）をサポートします。
  - **運用機能 & ルーターモード**: 起動直後のリスニングソケットバインドによる `/health 503 {"status":"loading"}` → `200 {"status":"ok"}` 応答、`/props`、設定可能な `--cors-origin`、`--models-dir` によるオンデマンド VRAM 解放型モデルホットスワップ（`/v1/models/load`、`/v1/models/unload`）、動的な `max_concurrent_clients = max(128, slots*2)`、および `<= 1s` のグレースフル `Ctrl+C` シャットダウンを実装しています。
- **モダンなゼロ CDN KO/EN WebUI と CJK 対応 `bxd chat` ターミナル REPL**:
  - 単一バイナリ内蔵のダーク/ライト対応 WebUI に、KO/EN 多言語 UI、韓国語/CJK IME の Enter 誤送信ガード、マルチチャットサイドバー（`localStorage` + `.md`/`.json` エクスポート）、Markdown + コードコピー、折りたたみ可能な Thinking タイマー、停止/再生成/編集、ドラッグ＆ドロップおよび `Ctrl+V` での Vision 画像アップロード、ルーターモードのモデルスイッチャーを搭載しています。
  - `bxd chat` には Windows `ReadConsoleW` による UTF-8 CJK 入力、チャット履歴を失わずターン単位で生成を中断できる `Ctrl+C` キャンセル、`\` / `"""` 複数行入力、ローリングコンテキストトリミング、および `/temp` `/top-p` `/top-k` `/min-p` `/repeat-penalty` `/max-tokens` `/thinking` `/retry` `/undo` `/save` `/load` `/image` `/context` `/stats` の全コマンドを備えています。
- **異種マルチ GPU 非対称分割（`--devices 0,1 --tensor-split auto|75,25`）**:
  - **非対称 TP=2**: 実測 GPU 帯域幅と空き VRAM（または明示的な `--tensor-split 75,25`）に基づき、スペックの異なる GPU 間（例: `RTX 5090 32GB + RTX 5060 Ti 16GB`）で KV ヘッドグループ、FFN 幅（`ffn_align` アラインメント済み）、語彙シャード（8 アラインメント済み）を自動重み付け分割します。整数単位の正確な GQA ヘッドグループ化を維持しながら、小容量・低速側カードによる 50:50 ボトルネックを解消します。
  - **VRAM 比例パイプライン並列（`--pp`）**: 各 GPU の空き VRAM（または明示的な `--tensor-split`）に比例して、累積重みバイト数ベースで Transformer レイヤーを分割します。

### 2. 連続バッチング・Paged Radix CoW KV・`NVFP4+FWHT`（`v0.3.1`）

- **64 トークン Paged Copy-on-Write Radix KV プール（`KvPagePool`）**:
  - 同一のプロンプト/システムプレフィックスを同時実行スロット間でゼロコピーのページ参照により動的に共有し、ハイブリッド SWA サブスライス・スナップショット、LRU エビクション、アトミックな事前確保ロールバックを備えています。
  - KV エビクション `0` 件のまま、共有プレフィックスの TTFT を **`2.44×`**（RTX 5090）、**`6.34×`**（DGX Spark）、**`3.12×`**（RTX 5060 Ti）短縮します。
- **`NVFP4+FWHT` KV キャッシュ（`--kv-nvfp4`、`0.5625 B/elem`）**:
  - 高速 Walsh-Hadamard 回転を施したブロック 16 の `E2M1×2 + UE4M3` KV キャッシュにより、KV メモリ消費量を `INT8` 比 **`-44.6%`** 削減します。
  - シングル 32 GB RTX 5090（`27.86 / 30.61 GiB`）上で `c=128 ctx=64K`（KV `6.55 GiB`）を 100% Full-VRAM に収め、コンシューマー 16 GB GPU でもマルチリクエスト `c=8`/`c=16` を実現します。
- **VRAM 適応型の可変同時実行数（`--parallel auto` / `--unlock-concurrency`）**:
  - 検出された GPU/OS の VRAM 上限内でオフロード `0%` を維持できる安全な最大同時スロット数（`1..64`）を自動決定し、`--unlock-concurrency`（`BXD_UNLOCK_CONCURRENCY=1`）で最大 **`c=128`** まで解放します。
- **1 パス・バッチ `DFlash-2` SpecTree と GPU ネイティブ検証**:
  - すべてのアクティブスロットを単一の Blackwell `W4A4` Tensor Core パス（`M <= 2048`）へパックし、`T=0.0` および `T>0` の SpecInfer ツリーを GPU 上で直接検証（`k_specinfer_verify_sample_gpu`、ホストへのロジット転送ゼロ）するとともに、`k_topk_single_row_exact` により `DFlash-2` の TopK 選択を **`9.4×`**（`2.25 ms -> 0.24 ms`）高速化します。
- **コンシューマー 16 GB ライブ VRAM ガードと完全 OpenAI サービングスタック**:
  - 実行時の `cudaMemGetInfo` と Windows WDDM NVML ヘッドルームに応じてプリフィルの `max_batch` に上限を設け（RTX 5060 Ti `Win16G`/`Win12G-DFlash` で OOM `0` 件のまま VRAM 使用率 **`96.0%–96.4%`** を安定維持）ます。
  - HTTP/1.1 Keep-Alive、`/v1/embeddings`、`/tokenize`、`/detokenize`、`/slots`、`/metrics`、`n > 1`、`logprobs`、ストリーム途中の切断キャンセル、マルチ GPU TP=2 / PP、分割 GGUF、および LoRA アダプターに対応します。

### 3. Gemma 4 31B フルスタックおよび L2 適応型 Blackwell カーネル（`v0.3.0`）

- **ネイティブ Gemma 4 ハイブリッドアテンション（`50L SWA1024 d=256` + `10L Global d=512 K==V`）**:
  - `d=256` および `d=512` 向けの完全な `sm_120a` FlashPrefill カーネルと INT8-KV FlashDecode カーネルを実装しています（`k_eq_v` 共有 `W_k`、K のみの部分 RoPE + `v_norm`）。
  - `per_layer_scale`、`GeGLU` 活性化関数、および重み共有 `embed_tokens`/`lm_head` にネイティブ対応します。
- **L2 適応型ヘッドグループ化 FlashPrefill グリッド**:
  - 起動時に `cudaDevAttrL2CacheSize` を照会します（RTX 5090 で `96 MB`、RTX 5060 Ti で `32 MB`）。
  - KV が L2 に収まる場合は因果ウェーブバランシングされた `grid(n_head_kv, n_q_tiles)` を使用し、KV が L2 を超える場合は `grid(n_q_tiles, n_head_kv)` に切り替えて SM ウェーブあたり 1 つの KV ヘッドをピン留めします。
  - **RTX 5090 の `32K` で `+8.0%`** の高速化を達成し、`4K` で **`10,026 tok/s`**、`32K` で **`4,899 tok/s`** に到達します。
- **`STS.128 + LDS.64 + LDSM.x4` Blackwell デコード**: `NVFP4`、`VTQ`、`FITQ` の各デコード GEMV にわたり、コアレス化された共有メモリ逆量子化を実行します。
- **ネイティブ Gemma 4 Thinking・ツール呼び出し・27L Vision**:
  - 正確な `<|think|>` 推論ブロック抽出（SSE/非ストリーミングともにリーク `0%`）と、`<|call:fn{...}<call|>` / `<|response:` によるマルチターン OpenAI/MCP ツール呼び出しをサポートします。
  - 自動 `FULL-VRAM` / `RAM-STREAM` 階層化を備えたネイティブ 27 層 `gemma4_vision` エンコーダー（`F16`、`MXFP8`、または `NVFP4`）を内蔵します。

### 4. Pure QAT `NVFP4` およびハードウェア適応型 W4A4 プリフィル

- **Pure `NVFP4`（`4.50 bpw`、`NVFP4-SP`）**:
  - 事前量子化済みの Meta QAT / NVIDIA ModelOpt `NVFP4` 重み（`weight` + `UE4M3` スケール + `scale2`）をビット同一でコピーします。
  - ModelOpt チェックポイント上の未量子化 BF16 アテンション/共有テンソルは直接 `NVFP4` へ量子化します。
- **ライブ SKU 別マイクロオートチューナー**:
  - `(SM 数, L2, 最大 SMEM)` を取得し、Layer 0 で初回のみ約 3 ms のオートチューンを実行します。
  - **Compact 2-CTA/SM**（`128×128` 1-Term / `64×128` 2-Term）と **Large 1-CTA/SM 3-Stage Ring**（`128×256` 1-Term / `128×128` 2-Term、512t）を自動選択します。
- **メモリ・フュージョンパイプライン**:
  - L1 B-Cache（`cp.async.ca`）+ L1-Bypass A（`cp.async.cg`）、および転置済み 16B コアレス `a_scales` を採用しています。
  - 1 パス `48 KiB` SMEM `SwiGLU/GeGLU+Quant` とフルレート `f16_f16` FlashPrefill を実行します。
  - **`BXD_W4A4_MODE=1`（デフォルト Zero-KLD）**: 2-Term Residual NVFP4 Attention + 1-Term NVFP4 MLP。
  - **`BXD_W4A4_MODE=2`（All 1-Term）**: 最高プリフィルスループット（RTX 5090 で Muse `2K` **`16,610 tok/s`**、Gemma 4 `4K` **`10,026 tok/s`**）。

### 5. `DFlash` / `DFlash-2` 投機的デコーディングとエンジン最適化

- **CUDA Graph SpecTree（`B=16`）および厳密ロスレス標準（`relax=0.0`）**:
  - バッチ不変検証（`spec_mm=0/16`）、Byte-Trie JSON Schema 文法制約、および自動ドメインルーティング（`--reasoning-effort auto`）を備えています。
- **All-SWA DFlash 末尾限定プリフィル取り込み（`TAIL`、`v0.3.0`）**:
  - 全層 SWA ドラフター（Muse-Glimmer `DFlash-2` など）では `prompt_len - swa_ring_cap` より前のタップ抽出・取り込みをスキップし、長文コンテキストのプリフィルを **`+12–28%`** 高速化します。
  - プレフィックスキャッシュの厳密なロールバック安全性を保つため `min_valid_pos` を追跡します。
- **オフロードゼロのバッファ共有（`SHARE`、`v0.3.0`）**: CPU/DMA オフロード `0%` のまま `d_ffn_accum` を `d_proj_tmp` にエイリアスし、`max_batch=4096` 時に **`84–104 MiB`** を節約します。
- **CUDA 12/13 ランタイム ABI ガードおよびサービング改善（`v0.3.0`）**:
  - CMake が `CUDA::cudart_static` をアクティブなツールキットの正規 `libcudart_static.a` に固定します。
  - ABI 非依存の `cudaDeviceGetAttribute` プローブにより、CUDA 12/13 混在ホストでのユニファイドメモリ誤判定を防止します。
  - Vision 4K の一時ピクセル/スクラッチバッファを段階確保（ピーク時 **`-45–96 MiB`**）し、起動時に解決済みの `max_batch` をログ出力します。
  - OpenAI/Playground のデフォルト `max_tokens` を **`4096`**（`BXD_DEFAULT_MAX_TOKENS`）に引き上げています。

### 6. 汎用 Dense GGUF および NVIDIA DGX Spark（`GB10`、`sm_121a`）ユニファイドメモリ最適化

- **全 28 種類の標準 GGML 量子化フォーマット**:
  - ネイティブ Blackwell GPU 実行（`k_ggml_gemv_sm120` デコード + cuBLAS / `k_f16_tc_sm120` Tensor Core プリフィル）と CPU リファレンスをサポートします。
  - `F32`、`F16`、`BF16`、`Q4_0`–`Q8_K`、`IQ1_S`–`IQ4_XS`、`TQ1_0/2_0`、および混合量子化 GGUF（`Q4_K_M`、`Q5_K_M`、`Q3_K_M`）に対応します。
- **汎用 Dense Transformer アーキテクチャ**:
  - `Muse-Glimmer`、`Gemma 2/3/4`、`Llama 3/3.1/3.2/3.3/4`、`Qwen 2/2.5/3`、`Mistral`/`Ministral`/`Devstral`/`Codestral` のネイティブ GGUF 読み込みをサポートします。
  - `Phi-3/4`（融合 `attn_qkv`/`ffn_up`）、`DeepSeek-R1-Distill`、`EXAONE`（`Linear`/`Llama-3`/`YaRN` RoPE、`head_dim <= 512`）にも対応します。
- **DGX Spark（`GB10`、`sm_121a` ARM64、128 GB LPDDR5X）ユニファイドメモリ・アーキテクチャ（`v0.3.0`）**:
  - **単一読み込み `M = 17..32`（`NP = 4`）`NVFP4-SP` & 適応型 `M = 16/32` SpecTree**:
    - 1 回の LPDDR5X 重みストリームで最大 32 個の投機ツリーノードを評価します（`M6/16/32 diff = 0.0e+00`）。
    - 分岐のある Prose や長い Grammar Jump-Forward チェーンでは `M = 32` を解放しつつ、15 トークン完全線形チェーンでは `M = 16`（`NP = 2`）を維持します。
    - EN での向上幅: Code **`+20.9%`**（`155.4 tok/s`）、Free JSON **`+5.4%`**（`83.9 tok/s`）、Prose **`+4.1%`**（`52.0 tok/s`）。
    - KO での向上幅: Code **`+14.7%`**（`154.1 tok/s`）、Schema JSON **`+8.0%`**（`84.1 tok/s`）。
  - **ゼロコピー・マップド GPU トークン埋め込みギャザー（`k_gather_dequant_nvfp4_embd_f32`）**:
    - `embed_tokens` を `sm_121a` アドレス空間へマッピング（`cudaHostRegisterMapped`）し、Target と DFlash の CUDA Graph 内部で `NVFP4` 逆量子化 + 入力 RMSNorm を融合実行します。
    - CPU 側のギャザー・H2D 転送・スピンウェイトを完全に排除します（短文プロンプト TTFT **`+9.3%`** 改善）。
  - **24 MB L2 適応型プリフィルチャンク分割（`< 24K` で `1024` / `>= 24K` で `2048`）**:
    - `< 24K` では GB10 の `24 MB` L2 内に活性化をホットに保持し、`2K` で **`3,549.2 tok/s`**（`+10.1%`）、`4K` で **`3,423.9 tok/s`**（`+8.5%`）、`16K` で **`3,079.7 tok/s`**（`+6.1%`）を達成します。
    - `>= 24K` ではチャンク幅を `2048` に拡大してグローバル KV の LPDDR5X スイープ回数を半減させ、`32K` で **`2,743.9 tok/s`**、`64K` で **`2,255.1 tok/s`** を記録します。

---

## マルチリクエスト連続バッチングベンチマーク（`v0.3.1` — Muse-Glimmer 1.5 30B）

すべてのマルチリクエスト測定は、標準の `sparkDash` EN + `sparkDash-KO` スイート（`--no-relax` 100% ロスレス投機検証、`T=0.0` と `T=0.7` を分離、`NVFP4+FWHT` KV、CPU/PCIe オフロード `0%`、KV エビクション `0` 件）で実施しています。**`RTX 5060 Ti 16GB`**（`Win16G` `c=1..8` および `Win12G-DFlash` `c=1..16`、OOM `0` 件・`c=1` 回帰ゼロで VRAM `96.0%–96.4%` 運用）を含むバージョン別フルアーカイブは **[`docs/benchmarks_v0.3.1.md`](docs/benchmarks_v0.3.1.md)** を参照してください。

### 1. RTX 5090 32GB — マルチリクエストスケーリング（`10,104.4 tok/s` ロスレス @ `c=128`）

測定環境: **`1× NVIDIA GeForce RTX 5090 32GB`**（`sm_120a`、定格 `575W` FE、`170 SMs`、`3090 MHz`、`Muse-Glimmer 1.5 30B` Pure `NVFP4` + `DFlash-2 NVFP4`、`NVFP4+FWHT` KV、オフロード `0%`）。

<p align="center">
  <img src="docs/bench_v0.3.1_multireq_rtx5090_en.png" alt="BlackwellXceed-Dense v0.3.1 RTX 5090 32GB Multi-Request Benchmark" width="760" />
</p>

- **Full-VRAM KV 容量（`NVFP4+FWHT`、エビクション `0` 件）**:
  - `c=64 ctx=32K`: **`21.30 / 30.61 GiB`**（KV `2.64 GiB`、空き `9.31 GiB`）。
  - `c=128 ctx=64K`: **`27.86 / 30.61 GiB`**（KV `6.55 GiB`、空き `2.75 GiB`）。
- **実測 `bxd serve --parallel auto --kv-nvfp4`（+ 50L Vision ストリーム）**:
  - 同時 HTTP/1.1 SSE Code: **`2,738.5 tok/s`**（`c=16`、`TTFT 108.0 ms`、`T=0.7`: `2,425.4`）、**`3,495.6 tok/s`**（`c=32`、`135.7 ms`）、**`4,686.5 tok/s`**（`c=64`、`261.8 ms`）。
- **共有プレフィックス Radix CoW（`16` クライアント）**: コールド `352.4 ms` → ウォーム **`144.6 ms`**（**TTFT `2.44×` 高速化**、`94,656` キャッシュ済みトークン）。

| 同時実行数（`T=0.0`、`--no-relax`、ロスレス） | モード | Structured（`per_slot`, `E[τ]`） | Code（`per_slot`, `E[τ]`） | Prose（`per_slot`, `E[τ]`） | Pure AR（`--drafter none`） |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`c = 1`** | `M1` | **`1,006.3`** (`1,006.3`, `15.94`) | **`928.6`** (`928.6`, `14.50`) | **`306.0`** (`306.0`, `4.81`) | `93.0` |
| **`c = 16`** *(KO: `2,617.0` Code / `1,332.4` Prose)* | `M1` | **`6,580.9`** (`411.3`, `15.94`) | **`2,847.8`** (`178.0`, `8.15`) | **`1,916.8`** (`119.8`, `3.56`) | `1,176.7` |
| **`c = 32`** | `M1` | **`7,843.1`** (`245.1`, `15.94`) | **`4,036.8`** (`126.2`, `7.43`) | **`2,920.4`** (`91.3`, `3.40`) | `1,860.3` |
| **`c = 64`** *(`INT8` KV: `8,688.8 / 5,261.0 / 4,033.4`)* | `M1` | **`8,580.0`** (`134.1`, `15.94`) | **`4,855.2`** (`75.9`, `6.97`) | **`4,078.0`** (`63.7`, `3.27`) | `3,281.2` |
| **`c = 64` (`MODE=2`)** | `M2` | **`9,517.1`** (`148.7`, `15.94`) | **`5,136.3`** (`80.3`, `7.11`) | **`4,109.3`** (`64.2`, `3.21`) | `3,281.2` |
| **`c = 128` (`ctx=64K`, `T=0.7`: `8,923.9 / 5,453.5 / 4,481.1`)** | `M1` | **`9,010.2`** (`70.4`, `15.00`) | **`5,777.5`** (`45.1`, `6.89`) | **`4,741.3`** (`37.0`, `3.12`) | `5,038.0` |
| **`c = 128` (`ctx=64K, MODE=2`)** | `M2` | **`10,104.4`** (`78.9`, `15.00`) | **`6,291.3`** (`49.2`, `6.85`) | **`5,156.9`** (`40.3`, `3.09`) | `5,038.0` |

### 2. NVIDIA DGX Spark（`GB10`、`sm_121a` ARM64、128 GB ユニファイド）— マルチリクエストスケーリング（`2,483.8 tok/s` ロスレス）

測定環境: **`1× NVIDIA GB10 (DGX Spark P4242, ARM64 / aarch64)`**（`sm_121a`、`48 SMs`、`2,535 MHz`、`128 GB` ユニファイド LPDDR5X、`Muse-Glimmer 1.5 30B` Pure `NVFP4` + `DFlash-2 NVFP4`、`NVFP4+FWHT` KV、オフロード `0%`）。

<p align="center">
  <img src="docs/bench_v0.3.1_multireq_dgx_spark_en.png" alt="BlackwellXceed-Dense v0.3.1 NVIDIA DGX Spark GB10 Multi-Request Benchmark" width="760" />
</p>

- **128 GB ユニファイドメモリ KV ヘッドルーム（エビクション `0` 件）**:
  - `c=64 ctx=64K`: **`22.12 GiB`** · `c=128 ctx=64K`: **`28.56 GiB`**（利用可能ユニファイド LPDDR5X `113+ GiB` のうち **`>84 GiB` 空き** — `c=128` および `512K+` KV を超えても余裕でスケール）。
- **Pure Prefill（`NVFP4+FWHT`、Best-of-3）**:
  - `MODE=1`: `4K` **`3,319.1`** · `16K` **`3,033.1`** · `32K` **`2,711.1 tok/s`**。
  - `MODE=2`: `4K` **`3,457.5`** · `16K` **`3,137.6`** · `32K` **`2,818.2 tok/s`**。
- **実測 `bxd serve --parallel auto --kv-nvfp4`（+ 50L Vision `FULL-VRAM`、`ctx=64K`）**:
  - 同時 SSE Code: **`617.5 tok/s`**（`c=16`、`TTFT 337.4 ms`、`T=0.7`: `617.4`）、**`954.1 tok/s`**（`c=32`、`725.8 ms`）、**`1,365.0 tok/s`**（`c=64`、`946.3 ms`）。
- **共有プレフィックス Radix CoW（`16` クライアント）**: コールド `1,113.0 ms` → ウォーム **`175.5 ms`**（**TTFT `6.34×` 高速化**、`106,112` キャッシュ済みトークン）。

| 同時実行数（`T=0.0`、`--no-relax`、ロスレス） | モード | Structured（`per_slot`, `E[τ]`） | Code（`per_slot`, `E[τ]`） | Prose（`per_slot`, `E[τ]`） | Pure AR（`--drafter none`） |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`c = 1`** *(KO: `172.8` / `127.0` / `33.9`)* | `M1` | **`173.2`** (`173.2`, `15.94`) | **`156.3`** (`156.3`, `14.50`) | **`48.4`** (`48.4`, `4.55`) | `13.6` |
| **`c = 16`** *(KO: `665.8` Code / `301.4` Prose)* | `M1` | **`1,651.0`** (`103.2`, `15.94`) | **`691.6`** (`43.2`, `8.67`) | **`465.2`** (`29.1`, `3.89`) | `199.0` |
| **`c = 32`** | `M1` | **`2,197.3`** (`68.7`, `15.94`) | **`981.6`** (`30.7`, `8.22`) | **`784.4`** (`24.5`, `3.61`) | `362.8` |
| **`c = 64`** *(`INT8` KV: `2,264.6 / 1,370.9 / 1,088.9`)* | `M1` | **`2,253.8`** (`35.2`, `15.94`) | **`1,297.2`** (`20.3`, `7.20`) | **`1,091.0`** (`17.1`, `3.30`) | `593.4` |
| **`c = 64` (`MODE=2`)** | `M2` | **`2,483.8`** (`38.8`, `15.94`) | **`1,523.3`** (`23.8`, `7.80`) | **`1,129.1`** (`17.6`, `3.32`) | `593.4` |
| **`c = 128` (`ctx=64K`)** | `M1` | **`2,233.6`** (`17.5`, `15.00`) | **`1,572.6`** (`12.3`, `7.01`) | **`1,267.2`** (`9.9`, `3.00`) | **`1,012.3`** *(AR 比 74.6×!)* |
| **`c = 128` (`ctx=64K, MODE=2`)** | `M2` | **`2,470.4`** (`19.3`, `15.00`) | **`1,682.1`** (`13.1`, `6.49`) | **`1,324.7`** (`10.4`, `3.09`) | **`1,012.3`** |

> **コンシューマー 16 GB / 12 GB（`RTX 5060 Ti 16GB`）`v0.3.1` アーカイブ**: **[`docs/benchmarks_v0.3.1.md`](docs/benchmarks_v0.3.1.md)** にて検証済み — `Win16G + DF2 VTQ_T3` は `c=8` で **`553.7 / 240.9 / 149.8 tok/s`**（ライブ SSE **`256.7 tok/s`**、Radix CoW **`2.58×`**、`15,720 / 16,311 MiB` VRAM `96.4%`、OOM `0` 件）、`Win12G-DFlash + DF2 VTQ_T3` は `c=16` で **`700.2 / 286.3 / 202.2 tok/s`**（ライブ SSE **`271.7 tok/s`**、Radix CoW **`3.12×`**）を記録し、`c=1` の Prose デコードも `+9.9%–13.4%` 高速化かつオフロード `0%` を達成しています。

---

## Gemma 4 31B Dense ベンチマーク（`v0.3.0`）

### 1. Gemma 4 31B VRAM 内訳および最大 INT8 KV 容量（オフロード `0%`）

Gemma 4 31B（`50` 層のローカル SWA `win=1024, d=256` + `10` 層のグローバル `d=512, K==V`）は、KV を対称 **`INT8`** に量子化します。

- **ターゲット 31B INT8 KV**: 固定 SWA **`636.5 MiB`** + **`41.25 MiB / 1K トークン`**（`256K` 時の単純 FP16 KV `220.0 GiB` と比較して **`209.1 GiB`** を削減）。
  - スケーリング: `4K=802 MiB`、`16K=1.27 GiB`、`32K=1.91 GiB`、`64K=3.20 GiB`、`128K=5.78 GiB`、`256K=10.93 GiB`。
- **Gemma 4 DFlash ドラフター（5L、`B=16`）**: `NVFP4`（ファイル `825 MiB` → `16K` 時 `1,013 MiB`、`32K` 時 `1,045 MiB`、`128K` 時 `1,240 MiB`）または `VTQ_T3`（ファイル `573 MiB` → `16K` 時 `761 MiB`、`+2.03 MiB / 1K`）。
- **27L Vision タワー（`gemma4-vision-f16.gguf`、`1.07 GiB`）**: 32 GB GPU では `FULL-VRAM`（`1,098 MiB`）、16 GB GPU では `RAM-STREAM`（VRAM 合計 `153 MiB`）。

| GPU / OS プリセット | 重みレシピ | ベース VRAM（`ctx=4K`） | 最大コンテキスト（`+ DFlash`、オフロード `0%`） | 最大コンテキスト（`Pure AR`、オフロード `0%`） |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** *(Linux / Win)* | Pure `NVFP4` (`4.50 bpw`, `16.10G`) | **`18.09G`** *(DF NVFP4)* / `17.13G` *(AR)* | **`128K`** (`23.3G`) – **`256K`** (`28.7G`, `MB=1024` 推奨) | **`256K`** (`27.28 / 30.41G`, Needle PASS!) |
| **DGX Spark 128GB** *(ARM64)* | Pure `NVFP4` (`4.50 bpw`, `16.10G`) | **`18.83G`** *(DF NVFP4)* / `17.86G` *(AR)* | **`256K`** (`29.48 / 116G`, +Vision Full-VRAM) | **`256K`** (`28.02 / 116G`) |
| **16 GB (Win WDDM)** | `Win16G-DFlash` (`3.34 bpw`, `11.95G`) | **`13.71G`** *(DF `T3`)* / `13.95G` *(DF `NVFP4`)* | **`16K`** *(DF `T3`)* · **`8K`** *(DF `NVFP4`)* | **`32K`** (`14.12 / 14.22G`) |
| **16 GB (Linux)** | `Win16G-DFlash` (`3.34 bpw`, `11.95G`) | **`13.71G`** *(DF `T3`)* / `13.95G` *(DF `NVFP4`)* | **`32K`** *(DF `T3`)* · **`24K`** *(DF `NVFP4`)* | **`48K`** (`14.76 / 14.98G`, 32K Needle PASS!) |
| **16 GB (Linux / Win)** *(長文コンテキスト)* | `Win12G-DFlash` (`2.87 bpw`, `10.24G`) | **`12.00G`** *(DF `T3`)* / `12.25G` *(DF `NVFP4`)* | Linux **`64K`** *(DF `NVFP4`)* · Win **`48K`** *(DF `T3`)* | Win **`64K`** / Linux **`80K`** |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.87 bpw`, `10.24G`) | `10.46G` *(ハイブリッド)* | 3-Way ハイブリッド（VRAM FFN `75–85%` + PCIe/AVX2） | 3-Way ハイブリッド（VRAM FFN `86–96%`） |

### 2. RTX 5090 32GB — Gemma 4 31B Pure `NVFP4`（`16.10 GiB` + `DFlash NVFP4` + `27L Vision Full-VRAM`）

測定環境: **`1× NVIDIA GeForce RTX 5090 32GB`**（`170 SMs`、`575 W`、`1,534 GB/s` GDDR7、`T=0.0`、`--no-relax`、Best-of-3、`lossless=yes`、オフロード `0%`、`max_batch=4096`）。

<p align="center">
  <img src="docs/bench_v0.3.0_gemma4_rtx5090_en.png" alt="BlackwellXceed-Dense v0.3.0 Gemma 4 31B RTX 5090 32GB Benchmark" width="760" />
</p>

- **ロスレス DFlash `NVFP4` ピーク**: EN **`776.32 tok/s`**（AR `79.90` 比 `9.7×`） · KO **`771.24 tok/s`**（AR `79.24` 比 `9.7×`） · KO Code **`576.35 tok/s`**（`7.4×`）。
- **Pure Prefill（`L2-Adaptive FlashPrefill`、Best-of-3）**:
  - **`MODE=2`（All 1-Term ピーク）**: `4K` **`10,026.2`** · `16K` **`7,068.3`** · `32K` **`4,899.2 tok/s`**。
  - **`MODE=1`（デフォルト Zero-KLD）**: `4K` **`8,718.9`** · `16K` **`6,431.4`** · `32K` **`4,590.9 tok/s`**。
- **長文コンテキスト Needle テスト（オフロード `0%`）**: `128K`（+DFlash `NVFP4`、`23.3 GiB`）`104,940 tok` @ **`1,844.1 tok/s` PASS** · `256K`（Pure AR、`27.3 GiB`）`204,489 tok` @ **`1,008.3 tok/s` PASS**。
- **27L Vision `FULL-VRAM`（`1.07 GiB`、`free_after=7.15 GiB`）+ DFlash**: `640×480` → `266 soft tok` を **`105.4 ms`** でエンコード、生成速度 **`258.17 tok/s`**（`E[τ]=4.56`、`lossless=yes`）。
- **ライブ `bxd serve` 5/5 OpenAI API E2E PASS**: Thinking `490.5 tok/s`（リーク `0%`）、2 ターンネイティブツール呼び出し、Vision Full-VRAM、Grammar JSON Schema、`default_max_tokens=4096`。

<details>
<summary><strong>全 10 ドメイン sparkDash EN &amp; KO 内訳 — Gemma 4 31B RTX 5090 32GB</strong></summary>

| ドメイン（`sparkDash` EN + `sparkDash-KO`、`T=0.0`、`--no-relax`） | **ロスレス DFlash `NVFP4`**（`E[τ]`） | Pure AR（`M=1`） | AR 比高速化 |
| :--- | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | **`776.32 tok/s`** (`13.42`) | `79.90 tok/s` | **9.7×** |
| **`sparkDash` EN — `code_c1`** | **`545.17 tok/s`** (`9.44`) | `78.48 tok/s` | **6.9×** |
| **`sparkDash` EN — `json_c1` (Free)** | **`378.20 tok/s`** (`6.54`) | `79.06 tok/s` | **4.8×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema、ロスレス)* | **`324.42 tok/s`** (`6.22`) | `74.30 tok/s` | **4.4×** |
| **`sparkDash` EN — `prose_c1`** | **`229.30 tok/s`** (`3.70`) | `79.65 tok/s` | **2.9×** |
| **`sparkDash-KO` — `structured_c1`** | **`771.24 tok/s`** (`13.42`) | `79.24 tok/s` | **9.7×** |
| **`sparkDash-KO` — `code_c1`** | **`576.35 tok/s`** (`10.20`) | `77.40 tok/s` | **7.4×** |
| **`sparkDash-KO` — `json_c1` (Free)** | **`402.41 tok/s`** (`7.08`) | `77.45 tok/s` | **5.2×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema、ロスレス)* | **`368.86 tok/s`** (`7.50`) | `73.32 tok/s` | **5.0×** |
| **`sparkDash-KO` — `prose_c1`** | **`150.09 tok/s`** (`2.52`) | `79.06 tok/s` | **1.9×** |

</details>

### 3. RTX 5060 Ti 16GB — Gemma 4 31B `Win16G-DFlash`（`11.95 GiB`）& `Win12G-DFlash`（`10.24 GiB`）

測定環境: **`1× NVIDIA GeForce RTX 5060 Ti 16GB`**（`36 SMs`、`180 W`、`448 GB/s` GDDR7、`T=0.0`、`--no-relax`、Best-of-3、`lossless=yes`、オフロード `0%`）。

<p align="center">
  <img src="docs/bench_v0.3.0_gemma4_rtx5060ti_en.png" alt="BlackwellXceed-Dense v0.3.0 Gemma 4 31B RTX 5060 Ti 16GB Benchmark" width="760" />
</p>

- **ロスレス DFlash `NVFP4` ピーク（`Win16G-DFlash`）**: EN **`249.41 tok/s`**（`9.3×`） · KO **`261.04 tok/s`**（`9.8×`） · KO Code **`188.17 tok/s`**（`7.1×`）。
- **Pure Prefill（`Win16G-DFlash`、MXFP8 185T Strip、Best-of-3）**: `4K` **`1,134.8`** · `16K` **`875.5`** · `32K` **`678.4 tok/s`**。
- **長文コンテキスト Needle テスト（オフロード `0%`）**: `16K`（+DF `NVFP4`）**`811.3 tok/s` PASS** · `24K`（+DF `VTQ_T3`）**`685.9 tok/s` PASS** · `32K`（Pure AR）**`733.4 tok/s` PASS**。
- **27L Vision `RAM-STREAM`（VRAM `153 MiB`、`free_after=254.7 MiB`）+ DFlash**:
  - `640×480` → `266 soft tok` を **`225.0 ms`** でエンコード、生成速度 **`93.72 tok/s`**（`E[τ]=4.57`、`lossless=yes`）、ライブ `bxd serve` 5/5 E2E PASS（ピーク `15.66 GiB`）。
- **`Win12G-DFlash`（`2.87 bpw`、`10.24 GiB` + DF `VTQ_T3` `573 MiB`）**: EN `structured` **`228.37`**（`E[τ]=11.59`） · `code` **`168.08`**（`8.23`） · `prose` **`78.75 tok/s`**（`3.54`、`lossless=yes`）。

<details>
<summary><strong>全 10 ドメイン sparkDash EN &amp; KO 内訳 — Gemma 4 31B RTX 5060 Ti 16GB</strong></summary>

| ドメイン（`sparkDash` EN + `sparkDash-KO`、`T=0.0`、`--no-relax`） | **`Win16G-DFlash` + DF `NVFP4`**（`E[τ]`） | Pure AR（`M=1`） | AR 比高速化 |
| :--- | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | **`249.41 tok/s`** (`13.42`) | `26.79 tok/s` | **9.3×** |
| **`sparkDash` EN — `code_c1`** | **`170.61 tok/s`** (`8.79`) | `26.62 tok/s` | **6.4×** |
| **`sparkDash` EN — `json_c1` (Free)** | **`116.46 tok/s`** (`6.22`) | `26.58 tok/s` | **4.4×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema、ロスレス)* | **`124.32 tok/s`** (`6.89`) | `26.16 tok/s` | **4.8×** |
| **`sparkDash` EN — `prose_c1`** | **`72.57 tok/s`** (`3.49`) | `26.63 tok/s` | **2.7×** |
| **`sparkDash-KO` — `structured_c1`** | **`261.04 tok/s`** (`14.17`) | `26.56 tok/s` | **9.8×** |
| **`sparkDash-KO` — `code_c1`** | **`188.17 tok/s`** (`10.20`) | `26.44 tok/s` | **7.1×** |
| **`sparkDash-KO` — `json_c1` (Free)** | **`127.53 tok/s`** (`6.89`) | `26.44 tok/s` | **4.8×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema、ロスレス)* | **`128.67 tok/s`** (`7.29`) | `26.03 tok/s` | **4.9×** |
| **`sparkDash-KO` — `prose_c1`** | **`51.77 tok/s`** (`2.50`) | `26.53 tok/s` | **2.0×** |

</details>

---

## Muse-Glimmer-1.5-30B VRAM 内訳とベンチマーク

RTX 5090、RTX 5060 Ti 16GB、および DGX Spark（`GB10`、`sm_121a`）における `Muse-Glimmer-1.5-30B` の主要測定結果です。詳細な内訳・グラフ・表は下記の各セクションを展開して確認できます。

- **RTX 5090 32GB（Pure `NVFP4`）**: プリフィル **`16,610.2 tok/s`**（`2K`） / **`15,842.6 tok/s`**（`4K`）、ロスレス `DFlash-2` **`1,034.53 tok/s`**（`11.1×`）、AR **`94.36 tok/s`**、50L Vision **`28.34 ms`**。
- **RTX 5060 Ti 16GB（`Win16G` / `Win12G-DFlash`）**: プリフィル **`3,689.2 tok/s`**（`NVFP4` 4K） / **`1,699.0 tok/s`**（`Win16G` 4K）、ロスレス `DFlash-2` **`273.97–295.26 tok/s`**。
- **DGX Spark 128GB（`GB10` ARM64、Pure `NVFP4`）**: プリフィル **`3,549.2 tok/s`**（`2K`） / **`2,255.1 tok/s`**（`64K`）、ロスレス `DFlash-2` **`172.63 tok/s`**（`12.7×`）、ユニファイドメモリ常駐 **`512K+`**。

<details>
<summary><strong>1. Muse-Glimmer-1.5-30B VRAM 内訳 &amp; 最大 INT8 KV 容量（オフロード 0%）</strong></summary>

`bxd` は `embed_tokens`（`0.70 GiB`）をホスト RAM 上に保持（VRAM `0.00 GiB`、`O(1)` ルックアップ）し、ターゲット KV（`39` 層 SWA `win=2048` + `13` 層グローバル）を対称 **`INT8`** に量子化します。

- **ターゲット 30B INT8 KV**: 固定 SWA `50.8 MiB` + **`6.70 MiB / 1K トークン`**（`4K=78 MiB`、`32K=266 MiB`、`64K=480 MiB`、`128K=0.89 GiB`、`256K=1.75 GiB`）。
- **`DFlash-2` ドラフター（固定 KV — 増加量 `0.00 MiB / 1K`）**: 全 5 層が SWA のため、`256K` 時でも FP16 KV は `50.8 MiB` 固定です。
  - 合計固定フットプリント: **`1.42 GiB`**（`VTQ_T3`）または **`1.83 GiB`**（`NVFP4`）。

| GPU / OS プリセット | 量子化 | ベース VRAM（`ctx=4K`） | 最大コンテキスト（`+ DFlash-2`） | 最大コンテキスト（`Pure AR`） |
| :--- | :--- | ---: | :--- | :--- |
| **RTX 5090 32GB** | Pure `NVFP4` (`4.50 bpw`) | **`16.05 GiB`** *(+DF2)* / `14.23` *(AR)* | **`256K`** *(+ 50L Vision `1.61 GiB` 同時常駐!)* | **`256K`** (`15.88 / 30.41G`) |
| **DGX Spark 128GB** *(ARM64)* | Pure `NVFP4` (`4.50 bpw`) | **`16.74 GiB`** *(+DF2)* / `14.91` *(AR)* | **`512K+`** (`21.68 / 113.3G` DF2 + 50L Vision 込み!) | **`512K+`** (`19.85 / 113.3G`) |
| **16 GB (Win WDDM)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`100K`** *(DF2 `T3`)* · **`40K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.22G`) |
| **16 GB (Linux)** | `Win16G` (`3.85 bpw`) | **`13.53`** *(DF2 `T3`)* / **`13.94`** *(DF2 `NVFP4`)* | **`208K`** *(DF2 `T3`)* · **`148K`** *(DF2 `NVFP4`)* | **`256K`** (`13.76 / 14.98G`) |
| **16 GB (Linux)** | Pure `NVFP4` (`4.50 bpw`) | `14.23 GiB` *(AR)* | *(Full-VRAM DF2 には `Win16G` を使用)* | **`116K`** (`14.96 / 14.98G`) |
| **12 GB (Win / Linux)** | `Win12G` High-Q (`3.22 bpw`) | **`10.06 GiB`** *(AR)* | *(DF2 には `Win12G-DFlash` を使用)* | Win **`64K`** / Linux **`128K`** |
| **12 GB (Win / Linux)** | `Win12G-DFlash` (`2.94 bpw`) | `9.15` *(AR)* / **`10.57 GiB`** *(+DF2 `T3`)* | Linux **`64K`** *(Win: 約 2–4% PCIe ストリーム)* | Win **`192K`** / Linux **`256K`** |

- **検証済み `bxd plan` 予算**: `rtx5090-32g`: `30.41 GiB`、`16g` Win/Linux: `14.22 / 14.98 GiB`、`12g` Win/Linux: `10.46 / 11.08 GiB`。
- **長文コンテキスト用ワークスペース上限**: `256K–512K` または複数モデル同時常駐時は、`BXD_MAX_BATCH=1024`（または `512`）で活性化ワークスペースに上限を設定してください。

</details>

<details>
<summary><strong>2. RTX 5090 32GB ベンチマーク — Muse-Glimmer Pure NVFP4（プリフィル &amp; 10 ドメイン DFlash-2）</strong></summary>

測定環境: **`1× NVIDIA GeForce RTX 5090 32GB`**（`170 SMs`、`600 W`、`1,534 GB/s` GDDR7、`T=0.0`、ウォームアップ除外 Best-of-3、`sparkDash` EN + `sparkDash-KO`）。

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5090_en.png" alt="BlackwellXceed-Dense RTX 5090 32GB Muse-Glimmer Benchmark" width="760" />
</p>

| コンテキスト長 | `bxd` `MODE=1` *(デフォルト Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term)* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`15,044.8 tok/s`** | **`16,610.2 tok/s`** |
| **`4K`** (`4,096`) | **`14,310.3 tok/s`** | **`15,842.6 tok/s`** |
| **`8K`** (`8,192`) | **`13,715.6 tok/s`** | **`15,122.5 tok/s`** |
| **`16K`** (`16,384`) | **`12,867.4 tok/s`** | **`14,059.4 tok/s`** |
| **`32K`** (`32,768`) | **`11,491.7 tok/s`** | **`12,422.7 tok/s`** |
| **`64K`** (`65,536`) | **`9,501.5 tok/s`** | **`10,141.5 tok/s`** |

- **Pure AR（`M=1`、`--drafter none`）**: Structured **`93.00`** · Code **`94.36`** · Prose **`92.92 tok/s`**。
- **50L Vision エンコーダー（`512×512`、ウォーム `--reps 3`）**: **`28.34 ms`**（`35.3 img/s`、`rms=0.999831`）。

| ドメイン（`sparkDash` EN + `sparkDash-KO`、`T=0.0`、`256 tok`） | 自動ルート | **ロスレス `T=0.0`**（`E[τ]`） | **適応型 Relax**（`E[τ]`, `rel`） | AR 比高速化 |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`1,034.53 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`960.15 tok/s`** (`14.50`) | **`960.78 tok/s`** (`14.33`, `rel=1`) | **10.2×** |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`486.89 tok/s`** (`7.29`) | **`558.78 tok/s`** (`8.50`, `rel=5`) | **5.2× / 6.0×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema)* | `to=user` | **`441.19 tok/s`** (`7.73`) | *(100% ロスレス文法)* | **4.7×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`301.56 tok/s`** (`4.55`) | **`312.60 tok/s`** (`4.81`, `rel=6`) | **3.2× / 3.4×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`1,031.75 tok/s`** (`15.94`) | — | **11.1×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`744.27 tok/s`** (`11.09`) | **`778.21 tok/s`** (`11.59`, `rel=1`) | **7.9× / 8.2×** |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`527.64 tok/s`** (`7.97`) | **`553.18 tok/s`** (`8.50`, `rel=1`) | **5.7× / 5.9×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema)* | `to=user` | **`474.61 tok/s`** (`8.50`) | *(100% ロスレス文法)* | **5.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`179.35 tok/s`** (`2.68`) | **`184.16 tok/s`** (`2.83`, `rel=16`) | **1.9× / 2.0×** |

</details>

<details>
<summary><strong>3. RTX 5060 Ti 16GB ベンチマーク — Muse-Glimmer 16 GB &amp; 12 GB ティア</strong></summary>

測定環境: **`1× NVIDIA GeForce RTX 5060 Ti 16GB`**（`36 SMs`、`180 W`、`448 GB/s` GDDR7、`T=0.0`、Best-of-3）。

<p align="center">
  <img src="docs/bench_v0.1.0_rtx5060ti_en.png" alt="BlackwellXceed-Dense RTX 5060 Ti 16GB Muse-Glimmer Benchmark" width="760" />
</p>

| プリセット / 量子化 | `4K` プリフィル | `16K` プリフィル | `32K` プリフィル | Pure AR（`M=1`） | 50L Vision（`512×512`） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Pure `NVFP4` (`MODE=2` All 1-Term)** | **`3,689.2 tok/s`** | **`3,263.5 tok/s`** | **`2,913.7 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **Pure `NVFP4` (`MODE=1` Zero-KLD)** | **`3,285.3 tok/s`** | **`2,935.4 tok/s`** | **`2,642.1 tok/s`** | `27.02 tok/s` | **`203.36 ms`** |
| **`Win16G` (`NVFP4+VTQ`, `3.85 bpw`, `12.48 GiB`)** | **`1,699.0 tok/s`** | **`1,612.3 tok/s`** | **`1,529.6 tok/s`** | **`27.16 tok/s`** | **`203.36 ms`** |
| **`Win12G` High-Q (`3.22 bpw`, `10.43 GiB`)** | **`1,634.6 tok/s`** | **`1,549.6 tok/s`** | **`1,473.7 tok/s`** | **`33.80 tok/s`** | **`203.36 ms`** |

| ドメイン（`T=0.0`、`256 tok`） | `Win16G` ロスレス（`E[τ]`） | `Win16G` Relax（`E[τ]`） | `Win12G-DFlash` ロスレス（`E[τ]`） | `Win12G-DFlash` Relax（`E[τ]`） |
| :--- | ---: | ---: | ---: | ---: |
| **EN `structured_c1`** | **`273.97 tok/s`** (`15.94`) | — | **`295.26 tok/s`** (`15.94`) | — |
| **EN `code_c1`** | **`253.31 tok/s`** (`14.50`) | **`253.90 tok/s`** (`14.33`) | **`159.55 tok/s`** (`8.50`) | **`201.18 tok/s`** (`10.62`) |
| **EN `json_c1` (Free)** | **`130.44 tok/s`** (`7.29`) | **`148.67 tok/s`** (`8.50`) | **`126.41 tok/s`** (`6.54`) | **`143.39 tok/s`** (`7.50`) |
| **EN `json_guided_c1`** *(Schema)* | **`133.53 tok/s`** (`7.73`) | *(ロスレス)* | **`127.96 tok/s`** (`6.89`) | *(ロスレス)* |
| **EN `prose_c1`** | **`70.91 tok/s`** (`3.81`) | **`89.04 tok/s`** (`5.10`) | **`72.59 tok/s`** (`3.49`) | **`101.05 tok/s`** (`5.20`) |
| **KO `structured_c1`** | **`271.24 tok/s`** (`15.94`) | — | **`293.08 tok/s`** (`15.94`) | — |
| **KO `code_c1`** | **`193.87 tok/s`** (`10.88`) | **`249.46 tok/s`** (`14.50`) | **`269.53 tok/s`** (`14.33`) | **`269.43 tok/s`** (`14.33`) |
| **KO `json_c1` (Free)** | **`157.04 tok/s`** (`9.11`) | **`150.44 tok/s`** (`8.79`) | **`153.63 tok/s`** (`7.97`) | **`154.79 tok/s`** (`8.23`) |
| **KO `json_guided_c1`** *(Schema)* | **`186.57 tok/s`** (`11.09`) | *(ロスレス)* | **`146.80 tok/s`** (`7.97`) | *(ロスレス)* |
| **KO `prose_c1`** | **`53.17 tok/s`** (`2.83`) | **`57.05 tok/s`** (`3.23`) | **`53.87 tok/s`** (`2.60`) | **`80.38 tok/s`** (`4.11`) |

</details>

<details>
<summary><strong>4. NVIDIA DGX Spark（GB10、sm_121a 128 GB ユニファイド LPDDR5X）ベンチマーク — Muse-Glimmer Pure NVFP4</strong></summary>

- **ハードウェア**: **`1× NVIDIA GB10 (DGX Spark, ARM64 / aarch64)`**（`48 SMs`、`24 MB` L2、実測 `227 GB/s` の `128 GB` ユニファイド LPDDR5X）。
- **測定規約**: `T=0.0`、`--no-relax`、Best-of-3、`lossless=yes`、オフロード `0%`、100% Pure QAT `NVFP4`（`4.50 bpw`、PTQ 劣化ゼロ）。

<p align="center">
  <img src="docs/bench_v0.3.0_dgx_spark_en.png" alt="BlackwellXceed-Dense v0.3.0 NVIDIA DGX Spark GB10 Muse-Glimmer Benchmark" width="760" />
</p>

| コンテキスト長 | `bxd` `MODE=1` *(デフォルト Zero-KLD)* | `bxd` `MODE=2` *(All 1-Term ピーク)* |
| ---: | ---: | ---: |
| **`2K`** (`2,048`) | **`3,189.8 tok/s`** | **`3,549.2 tok/s`** |
| **`4K`** (`4,096`) | **`3,091.2 tok/s`** | **`3,423.9 tok/s`** |
| **`16K`** (`16,384`) | **`2,796.3 tok/s`** | **`3,079.7 tok/s`** |
| **`32K`** (`32,768`) | **`2,516.0 tok/s`** | **`2,743.9 tok/s`** |
| **`64K`** (`65,536`) | **`2,102.0 tok/s`** | **`2,255.1 tok/s`** |

- **Pure AR（`M=1`、`--drafter none`）**: Structured・Code・Prose の全領域で **`13.57 tok/s`**（物理 `227 GB/s` LPDDR5X 帯域幅の約 `92%`）。
- **50L Vision `FULL-VRAM`（`1.61 GiB`）+ `DFlash-2 NVFP4`**: `512×512` を **`143.73 ms`** でエンコード（`rms=0.999909`）、マルチモーダル生成 **`70.92 tok/s`**（`E[τ]=7.11`、`lossless=yes`）。
- **`256K` / `512K` 同時常駐ユニファイドメモリ（オフロード `0%`）**:
  - `Muse NVFP4 (14.61G) + DFlash-2 NVFP4 (1.83G) + 50L Vision (1.61G)` の構成で `ctx=256K` 時の使用量は **`20.00 / 113.3 GiB`**（`64K` パスキー Needle テスト **`2,248.7 tok/s` PASS**）。
  - `ctx=512K` 時の使用量は **`21.68 / 113.3 GiB`**（空き `>91 GiB`、**`1M+`** トークン超までスケール可能）。
- **ライブ ARM64 `bxd serve` 3/3 OpenAI API E2E PASS**: ネイティブ ATEM ツール呼び出し、Base64 Vision `image_url`、厳密 Byte-Trie JSON Schema `response_format`。

| ドメイン（`sparkDash` EN + `sparkDash-KO`、`T=0.0`、`--no-relax`） | 自動ルート | **ロスレス `DFlash-2 NVFP4`**（`E[τ]`） | Pure AR（`M=1`） | AR 比高速化 |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`172.63 tok/s`** (`15.94`) | `13.57 tok/s` | **12.7×** |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`155.38 tok/s`** (`14.50`) | `13.57 tok/s` | **11.4×** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema、ロスレス)* | `to=user` | **`89.09 tok/s`** (`8.79`) | `13.57 tok/s` | **6.6×** |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`83.89 tok/s`** (`7.73`) | `13.57 tok/s` | **6.2×** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`51.96 tok/s`** (`4.90`) | `13.57 tok/s` | **3.8×** |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`171.10 tok/s`** (`15.94`) | `13.57 tok/s` | **12.6×** |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`154.08 tok/s`** (`14.50`) | `13.57 tok/s` | **11.4×** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema、ロスレス)* | `to=user` | **`84.09 tok/s`** (`8.23`) | `13.57 tok/s` | **6.2×** |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`83.30 tok/s`** (`7.73`) | `13.57 tok/s` | **6.1×** |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`30.16 tok/s`** (`2.87`) | `13.57 tok/s` | **2.2×** |

</details>

---

## マルチモーダル Vision（Gemma 4 27L & Muse 50L）

`bxd` には、自動 VRAM/RAM 階層化（`--vision-mode auto|vram|hybrid|stream`）を備えたゼロ依存の C++/CUDA Vision タワーが組み込まれています。

- **Gemma 4（`27L`、可変アスペクト比グリッド）**: `F16`（`1.07 GiB`） / `MXFP8`（`687 MiB`） / `NVFP4`（`566 MiB`）。
- **Muse-Glimmer（`50L` QAT）**: `MXFP8+NVFP4`（`1.61 GiB`）。
- **インターフェース**: CLI `--image` および OpenAI `image_url`（`data:image/...;base64,...`）。

```bash
# Gemma 4 27L Vision エンコーダーのベンチマーク
"$BXD" vision-check --mmproj ./out/gemma4-vision-f16.gguf --image sample.png --reps 3

# Gemma 4 Vision + テキスト + DFlash の実行
"$BXD" run \
  --model ./out/gemma4-31b-nvfp4.gguf \
  --drafter ./out/gemma4-31b-dflash-nvfp4.gguf \
  --mmproj ./out/gemma4-vision-f16.gguf \
  --image sample.png --prompt "Describe this image in detail."
```

---

## 環境変数（詳細チューニング）

| 変数名 | 設定値 | 説明 |
| :--- | :--- | :--- |
| `BXD_W4A4_MODE` | `1` *(デフォルト)* / `2` | `1`: Zero-KLD 2-Term Attn + 1-Term MLP、`2`: All 1-Term 最高速プリフィル |
| `BXD_W4A4_TILE` | `auto` *(デフォルト)* / `compact` / `large` | ライブ SKU 別 W4A4 タイルオートチューナーを上書き（`compact` 2-CTA vs `large` 3-stage ring） |
| `BXD_W4A4_GM` | 正の整数 *(デフォルト: auto)* | L2 適応型 2D CTA スウィズルグループサイズ（`group_m`）を上書き |
| `BXD_W4A4_VERBOSE` | `1` | 初回プリフィル時にライブ SKU 別 W4A4 オートチューナーの計測時間を出力 |
| `BXD_MAX_BATCH` | `256`–`4096` *(デフォルト: auto)* | `256K–512K` や同時常駐時に VRAM を節約するため、プリフィル活性化バッチに上限を設定（64 の倍数） |
| `BXD_KV_MODE` | `int8` *(デフォルト)* / `nvfp4_fwht` / `nvfp4` / `f16` | `--kv-*` 省略時のデフォルト KV キャッシュ形式（`nvfp4_fwht` は `int8` 比で KV メモリを `-44.6%` 削減） |
| `BXD_MAX_SLOTS` | `1`–`128` / `auto` *(デフォルト: `1` / `auto`)* | 連続バッチングの同時スロット数上限（`--parallel` と同等） |
| `BXD_UNLOCK_CONCURRENCY` | `0` *(デフォルト)* / `1` | デフォルトの安全同時実行上限（`64`）を `128` まで解放（`--unlock-concurrency` と同等） |
| `BXD_DEFAULT_MAX_TOKENS` | `1`–`1048576` *(デフォルト: `4096`)* | OpenAI/Anthropic/Ollama API および内蔵 WebUI で省略された場合のデフォルト `max_tokens` |
| `BXD_CACHE_DIR` | ディレクトリパス | `bxd pull` のデフォルトキャッシュ先を上書き（Windows: `%LOCALAPPDATA%\bxd\models`、Linux: `~/.cache/bxd/models`） |
| `BXD_CONFIG` | `.toml` / `.json` パス | `bxd serve` のデフォルト設定ファイル（優先順位: CLI フラグ > 環境変数 > 設定ファイル） |
| `BXD_MODEL` / `BXD_MODELS_DIR` | パス / ディレクトリ / `hf:...` | `bxd serve` のデフォルトモデルバンドルまたはルーターモード用モデルディレクトリ |
| `BXD_HOST` / `BXD_PORT` | アドレス / `1`–`65535` | `bxd serve` のデフォルトリッスンホスト（`127.0.0.1`）およびポート（`8080`） |
| `BXD_API_KEY` / `BXD_CORS_ORIGIN` | 文字列 | デフォルトの Bearer/`x-api-key` 認証シークレットおよび `Access-Control-Allow-Origin` ヘッダー（`*`） |
| `BXD_CTX` | `auto` / `256`–`4194304` | `bxd serve` / `bxd chat` のデフォルトコンテキスト長（`auto` は VRAM 内で最大 `32768` まで自動調整） |
| `HF_TOKEN` | HuggingFace トークン | `bxd pull` でゲート付きリポジトリにアクセスする際の任意トークン（`curl` の標準入力設定で渡し、argv には露出しない） |
| `NO_COLOR` | 任意の非空文字列 | `bxd chat` ターミナル REPL での ANSI カラーエスケープコードを無効化 |

---

## ライセンス

Apache License 2.0.
