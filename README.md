# BlackwellXceed-Dense (`bxd`)

> [한국어 README](README.ko.md)

**BlackwellXceed-Dense (`bxd`)** is a native CUDA inference engine built for **consumer NVIDIA Blackwell (`sm_120a`: RTX 5060 Ti 16GB / RTX 5070 12GB / RTX 5080 16GB / RTX 5090 32GB)** targeting dense LLMs and multimodal vision-language models (e.g. `Muse-Glimmer-1.5-30B`) under real-world **Windows WDDM** and **Linux** VRAM budgets.

## Key Capabilities

- **Native Blackwell `sm_120a` Quantized Formats**:
  - **`GGML_NVFP4` (`NVFP4-SP` Super-Tile, `4.50 bpw`)**: 100% bit-exact lossless loader for NVIDIA ModelOpt QAT `NVFP4` checkpoints (`weight` + `weight_scale` UE4M3 + `weight_scale_2`), 1-cycle hardware `cvt.rn.f16x2.e2m1x2` + `mma.sync.aligned.m16n8k16` Tensor Core SpecTree verify + bit-exact cuBLAS FP16 strip-unpack prefill.
  - **`VTQ 1.0` (`VTQ_T2..T5`, `2.625–5.125 bpw`)**: Variable-bpw Quadpair trellis quantization with native `sm_120a` `mma_m16n8k16` Tensor Core kernels for **12GB / 16GB Windows WDDM** VRAM tiers where pure `4.50 bpw` NVFP4 exceeds desktop VRAM.
  - **`MXFP4` & `MXFP8` (`32`-elem UE8M0 block-scaled)**: Native `sm_120a` kernels including 100% bit-exact **50-layer QAT `MXFP8` + `NVFP4` Vision Tower** (`~1.63 GiB`) with automatic Full-VRAM / Hybrid / Pinned-RAM streaming.
- **DFlash-2 Lossless Speculative Decoding**: Native QAT `NVFP4` and compact `VTQ` DFlash-2 drafters with CUDA Graph capture, `B=16` batch-invariant SpecTree verification, and byte-trie JSON Schema grammar-guided decoding.
- **Windows WDDM-Safe Consumer Presets**:
  - **12GB Windows (`RTX 5070 12GB`, ≤ 10.4 GiB WDDM)**: `win12g` (`3.19 bpw`, `9.86 GiB` VRAM) & `win12g-dflash` (`2.85 bpw`, `8.95 GiB` VRAM + DFlash-2).
  - **16GB Windows (`RTX 5060 Ti / 5080 16GB`, ≤ 14.0 GiB WDDM)**: `win16g` (`3.78 bpw`, QAT `NVFP4` Attn/Head + `VTQ_T3P5` FFN, `11.78 GiB` VRAM + DFlash-2 + 32K KV, 0% WDDM paging).
  - **24GB / 32GB+ (`RTX 5090 32GB` & Linux 16GB)**: `nvfp4` (`4.50 bpw`, 100% bit-exact Meta QAT `NVFP4`, `13.89 GiB` VRAM).

## Build

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real
cmake --build build-cuda -j
./build-cuda/bxd-host-tests
./build-cuda/bxd kcheck
```

*Silicon benchmarks on RTX 5060 Ti 16GB (`sm_120a`) coming in `v0.1.0`.*
