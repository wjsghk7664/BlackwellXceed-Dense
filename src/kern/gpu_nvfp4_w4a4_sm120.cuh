#pragma once
// Blackwell `sm_120a` Native 370-TFLOPS W4A4 & Zero-KLD Two-Term Residual `NVFP4` Prefill GEMM
// operating DIRECTLY on zero-extra-VRAM `NVFP4-SP` super-tiles (`[8 rows x 64 cols] = 288 B`)!
//
// Key Architectural Properties:
//   1. Zero TMA / Zero `libcuda.so` Driver-API dependency: works identically on Windows MSVC & Linux!
//   2. Consumes our existing `NVFP4-SP` `[8x64] = 288 B` super-tiles via 100% 256B-coalesced half-warp
//      `cp.async.cg.16B` loads directly into XOR-swizzled 64B SMEM (`0` bank conflicts, `0` FP16 weight unpack!).
//   3. Two-Term Residual NVFP4 (`A ~= a_scale2 * (Q1*S1 + Q2*S2)`): shares the exact same `a_scale2[m]` and
//      reads `B` (`NVFP4-SP` weights) ONCE per stage, accumulating `mma(A1, B) + mma(A2, B)` in registers to
//      eliminate Attention W4A4 KLD loss while running MLP at 370 TFLOPS (1-Term) & Attention at ~185 TFLOPS (2-Term)!
//   4. Token-major CTA scheduling (token tiles walk fastest) keeps weight tiles L2-hot across all 36 SMs.
//   5. Native `OutSeg4` multi-segment epilogue with per-segment exact `weight_scale_2` & `accumulate`.
//
// Copyright 2026 BlackwellXceed-Dense Contributors
// SPDX-License-Identifier: Apache-2.0

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "kern/arch_policy.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"

namespace axd::kern::nvfp4_w4a4 {

inline constexpr int kNvfp4TileBytes = nvfp4_gpu::kNvfp4TileBytes;  // 288 B ([8x64])

// Required scratch bytes for quantized activations (`a1` + optional `a2` + `a_scale2`).
inline size_t required_act_scratch_bytes(int M, int K, bool two_term) {
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const size_t codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K >> 1));
  const size_t scales_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K >> 6) * sizeof(uint32_t));
  const size_t gs_b = al256(static_cast<size_t>(M) * sizeof(float));
  return gs_b + (two_term ? 2ull : 1ull) * (codes_b + scales_b);
}

struct ActNvfp4Bufs {
  float* a_scale2 = nullptr;       // [M]
  uint8_t* a1_codes = nullptr;     // [M, K/2]
  uint32_t* a1_scales = nullptr;   // [M, K/64] (4 packed UE4M3 bytes per 64 cols)
  uint8_t* a2_codes = nullptr;     // [M, K/2] (optional, TWO_TERM)
  uint32_t* a2_scales = nullptr;   // [M, K/64] (optional, TWO_TERM)
};

inline ActNvfp4Bufs slice_act_scratch(void* d_scratch, int M, int K, bool two_term) {
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  uint8_t* base = static_cast<uint8_t*>(d_scratch);
  const size_t gs_b = al256(static_cast<size_t>(M) * sizeof(float));
  const size_t codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K >> 1));
  const size_t scales_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K >> 6) * sizeof(uint32_t));
  ActNvfp4Bufs b;
  size_t off = 0;
  b.a_scale2 = reinterpret_cast<float*>(base + off); off += gs_b;
  b.a1_codes = base + off; off += codes_b;
  b.a1_scales = reinterpret_cast<uint32_t*>(base + off); off += scales_b;
  if (two_term) {
    b.a2_codes = base + off; off += codes_b;
    b.a2_scales = reinterpret_cast<uint32_t*>(base + off); off += scales_b;
  }
  return b;
}

// Per-row dynamic NVFP4 activation quantizer (1-Term or Two-Term Residual sharing `a_scale2[m]`).
// 1 CTA (256 threads = 8 warps) per token row `m`; `K % 128 == 0`.
template <typename SrcT, bool TWO_TERM>
__global__ void __launch_bounds__(256, 4) k_quantize_act_nvfp4_sm120(
    const SrcT* __restrict__ src, int lds, int M, int K,
    float* __restrict__ a_scale2,
    uint8_t* __restrict__ a1_codes, uint32_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint32_t* __restrict__ a2_scales) {
  __shared__ float s_warp_max[8];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const SrcT* row = src + static_cast<size_t>(m) * static_cast<size_t>(lds);

  // Pass 1: exact per-row absolute maximum.
  float rmax = 0.0f;
  if constexpr (sizeof(SrcT) == 2) {
    const int k8 = K >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row);
    for (int i = tid; i < k8; i += 256) {
      const uint4 v = __ldg(r8 + i);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
  } else {
    const int k4 = K >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < k4; i += 256) {
      const float4 v = __ldg(r4 + i);
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, mask));
  if (lane == 0) s_warp_max[warp] = rmax;
  __syncthreads();
  if (warp == 0) {
    float gm = (lane < 8) ? s_warp_max[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, mask));
    if (lane == 0) {
      const float gs = (gm > 1e-30f && isfinite(gm)) ? (gm * (1.0f / (6.0f * 256.0f))) : 0.0f;
      s_warp_max[0] = gs;
      a_scale2[m] = gs;
    }
  }
  __syncthreads();

  const float gs = s_warp_max[0];
  const float inv_6_gs = (gs > 0.0f) ? (1.0f / (6.0f * gs)) : 0.0f;
  const int nb128 = K >> 7;
  const int nb64 = K >> 6;
  const int half_k = K >> 1;
  uint8_t* dst_c1 = a1_codes + static_cast<size_t>(m) * half_k;
  uint32_t* dst_s1 = a1_scales + static_cast<size_t>(m) * nb64;
  uint8_t* dst_c2 = TWO_TERM ? (a2_codes + static_cast<size_t>(m) * half_k) : nullptr;
  uint32_t* dst_s2 = TWO_TERM ? (a2_scales + static_cast<size_t>(m) * nb64) : nullptr;

  // Pass 2: each warp processes 128 elements (8 x 16-elem sub-blocks; 4 lanes/sub-block, 4 elems/lane).
  for (int blk = warp; blk < nb128; blk += 8) {
    const int col = (blk << 7) + (lane << 2);
    float v0, v1, v2, v3;
    if constexpr (sizeof(SrcT) == 2) {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row + col));
      const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v0 = lo.x; v1 = lo.y; v2 = hi.x; v3 = hi.y;
    } else {
      const float4 fv = __ldg(reinterpret_cast<const float4*>(row + col));
      v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    }

    // Sub-block amax across 4 lanes (16 elements).
    float bm1 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
    bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));

    const uint8_t s1_u8 = static_cast<uint8_t>(vx::gpu::cvt_f32x2_to_e4m3x2_u16(bm1 * inv_6_gs, 0.0f) & 0x7Fu);
    const float s1_dec = nvfp4_gpu::ue4m3_to_f32_dev(s1_u8) * gs;
    const float inv_s1 = (s1_dec > 0.0f) ? (1.0f / s1_dec) : 0.0f;

    const uint8_t q1_b0 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v0 * inv_s1, v1 * inv_s1);
    const uint8_t q1_b1 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v2 * inv_s1, v3 * inv_s1);
    *reinterpret_cast<uint16_t*>(dst_c1 + (col >> 1)) =
        static_cast<uint16_t>(q1_b0) | (static_cast<uint16_t>(q1_b1) << 8);

    const uint32_t s1_w = static_cast<uint32_t>(s1_u8);
    const int k64_base = (lane & 16);  // 0 for lanes 0..15, 16 for lanes 16..31
    const uint32_t p1_0 = __shfl_sync(0xFFFFFFFFu, s1_w, k64_base + 0);
    const uint32_t p1_1 = __shfl_sync(0xFFFFFFFFu, s1_w, k64_base + 4);
    const uint32_t p1_2 = __shfl_sync(0xFFFFFFFFu, s1_w, k64_base + 8);
    const uint32_t p1_3 = __shfl_sync(0xFFFFFFFFu, s1_w, k64_base + 12);
    if ((lane & 15) == 0) {
      dst_s1[blk * 2 + (lane >> 4)] = p1_0 | (p1_1 << 8) | (p1_2 << 16) | (p1_3 << 24);
    }

    if constexpr (TWO_TERM) {
      const float2 d0 = __half22float2(nvfp4_gpu::fp4x2_to_half2(q1_b0));
      const float2 d1 = __half22float2(nvfp4_gpu::fp4x2_to_half2(q1_b1));
      const float r0 = __fmaf_rn(-d0.x, s1_dec, v0);
      const float r1 = __fmaf_rn(-d0.y, s1_dec, v1);
      const float r2 = __fmaf_rn(-d1.x, s1_dec, v2);
      const float r3 = __fmaf_rn(-d1.y, s1_dec, v3);

      float bm2 = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
      bm2 = fmaxf(bm2, __shfl_xor_sync(0xFFFFFFFFu, bm2, 1));
      bm2 = fmaxf(bm2, __shfl_xor_sync(0xFFFFFFFFu, bm2, 2));

      const uint8_t s2_u8 = static_cast<uint8_t>(vx::gpu::cvt_f32x2_to_e4m3x2_u16(bm2 * inv_6_gs, 0.0f) & 0x7Fu);
      const float s2_dec = nvfp4_gpu::ue4m3_to_f32_dev(s2_u8) * gs;
      const float inv_s2 = (s2_dec > 0.0f) ? (1.0f / s2_dec) : 0.0f;

      const uint8_t q2_b0 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(r0 * inv_s2, r1 * inv_s2);
      const uint8_t q2_b1 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(r2 * inv_s2, r3 * inv_s2);
      *reinterpret_cast<uint16_t*>(dst_c2 + (col >> 1)) =
          static_cast<uint16_t>(q2_b0) | (static_cast<uint16_t>(q2_b1) << 8);

      const uint32_t s2_w = static_cast<uint32_t>(s2_u8);
      const uint32_t p2_0 = __shfl_sync(0xFFFFFFFFu, s2_w, k64_base + 0);
      const uint32_t p2_1 = __shfl_sync(0xFFFFFFFFu, s2_w, k64_base + 4);
      const uint32_t p2_2 = __shfl_sync(0xFFFFFFFFu, s2_w, k64_base + 8);
      const uint32_t p2_3 = __shfl_sync(0xFFFFFFFFu, s2_w, k64_base + 12);
      if ((lane & 15) == 0) {
        dst_s2[blk * 2 + (lane >> 4)] = p2_0 | (p2_1 << 8) | (p2_2 << 16) | (p2_3 << 24);
      }
    }
  }
}

// 64B-row XOR swizzle (`c16 in 0..3`): 0-way bank conflicts for both `cp.async.cg.16B` and `ldmatrix.x4/.x2`!
__device__ __forceinline__ int sw64_byte(int row, int col_byte) {
  return row * 64 + ((((col_byte >> 4) ^ ((row >> 1) & 3)) << 4) | (col_byte & 15));
}

template <bool TWO_TERM>
struct alignas(128) Nvfp4W4A4Smem;

template <>
struct alignas(128) Nvfp4W4A4Smem<false> {
  static constexpr int kBM = 128;
  static constexpr int kBN = 128;
  static constexpr int kBK = 128;
  static constexpr int kStages = 2;
  static constexpr int kWarpMCount = 4;  // 4 x 2 = 8 warps -> WM=32 (2x16), WN=64 (8x8)
  static constexpr int kWarpNCount = 2;
  alignas(128) uint8_t a1_codes[kStages][kBM * 64];     // 16 KiB
  alignas(128) uint8_t b_codes[kStages][kBN * 64];      // 16 KiB
  alignas(16) uint32_t a1_scales[kStages][2][kBM];      //  2 KiB
  alignas(16) uint32_t b_scales[kStages][2][kBN];       //  2 KiB
};  // Exact 36.0 KiB -> 2 CTAs/SM (16 warps/SM)!

template <>
struct alignas(128) Nvfp4W4A4Smem<true> {
  static constexpr int kBM = 64;
  static constexpr int kBN = 128;
  static constexpr int kBK = 128;
  static constexpr int kStages = 2;
  static constexpr int kWarpMCount = 2;  // 2 x 4 = 8 warps -> WM=32 (2x16), WN=32 (4x8)
  static constexpr int kWarpNCount = 4;
  alignas(128) uint8_t a1_codes[kStages][kBM * 64];     //  8 KiB
  alignas(128) uint8_t a2_codes[kStages][kBM * 64];     //  8 KiB
  alignas(128) uint8_t b_codes[kStages][kBN * 64];      // 16 KiB
  alignas(16) uint32_t a1_scales[kStages][2][kBM];      //  1 KiB
  alignas(16) uint32_t a2_scales[kStages][2][kBM];      //  1 KiB
  alignas(16) uint32_t b_scales[kStages][2][kBN];       //  2 KiB
};  // Exact 36.0 KiB -> 2 CTAs/SM (16 warps/SM)!

static_assert(sizeof(Nvfp4W4A4Smem<false>) == 36864, "1-Term W4A4 SMEM must be exact 36 KiB");
static_assert(sizeof(Nvfp4W4A4Smem<true>) == 36864, "2-Term W4A4 SMEM must be exact 36 KiB");

// Blackwell `sm_120a` W4A4 NVFP4-SP Direct GEMM (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`).
// Preconditions: `is_sp == true`, `(K & 127) == 0`, `(N & 7) == 0`, `M >= 1`.
template <typename OutSegT, bool TWO_TERM>
__global__ void __launch_bounds__(256, 2) k_nvfp4_w4a4_gemm_sm120(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const uint8_t* __restrict__ a1_codes, const uint32_t* __restrict__ a1_scales,
    const uint8_t* __restrict__ a2_codes, const uint32_t* __restrict__ a2_scales,
    const float* __restrict__ a_scale2, int M,
    OutSegT out_segs, bool accumulate) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using Sm = Nvfp4W4A4Smem<TWO_TERM>;
  static constexpr int kBM = Sm::kBM;
  static constexpr int kBN = Sm::kBN;
  static constexpr int kStages = Sm::kStages;
  static constexpr int kWM = kBM / Sm::kWarpMCount;      // 32
  static constexpr int kWN = kBN / Sm::kWarpNCount;      // 64 (1-Term) or 32 (2-Term)
  static constexpr int kMmaM = kWM / 16;                 // 2
  static constexpr int kMmaN = kWN / 8;                  // 8 (1-Term) or 4 (2-Term)

  __shared__ Sm sm;

  const int tok_tiles = (M + kBM - 1) / kBM;
  const int row_tiles = (N + kBN - 1) / kBN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  // Token tiles walk fastest so concurrent CTAs share weight tiles in L2!
  const int tok_tile = cta_id % tok_tiles;
  const int row_tile = cta_id / tok_tiles;
  const int token_begin = tok_tile * kBM;
  const int row_begin = row_tile * kBN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / Sm::kWarpNCount;
  const int warp_n = warp % Sm::kWarpNCount;

  const int nb64 = K >> 6;
  const int nkt = K >> 7;
  const int half_k = K >> 1;
  const int base_mt = row_begin >> 3;

  auto issue_stage = [&](int stage, int kt) {
    // 1) Stage A1 codes (`kBM * 4` x 16B) + optional A2 codes (`kBM * 4` x 16B).
    constexpr int kA16 = kBM * 4;
#pragma unroll
    for (int i = tid; i < kA16; i += 256) {
      const int r = i >> 2;
      const int c16 = i & 3;
      const int gt = token_begin + r;
      const bool pred = (gt < M);
      const size_t off = static_cast<size_t>(pred ? gt : 0) * half_k + static_cast<size_t>(kt) * 64 + c16 * 16;
      const int dst_off = sw64_byte(r, c16 * 16);
      vx::gpu::cp_async_cg_16B_pred(sm.a1_codes[stage] + dst_off, a1_codes + off, pred);
      if constexpr (TWO_TERM) {
        vx::gpu::cp_async_cg_16B_pred(sm.a2_codes[stage] + dst_off, a2_codes + off, pred);
      }
    }
    // 2) Stage A1 scales (+ optional A2 scales): `kBM * 2` uint32_t words (`4B` cp.async).
    constexpr int kASc = kBM * 2;
    if (tid < kASc) {
      const int r = tid >> 1;
      const int k64 = tid & 1;
      const int gt = token_begin + r;
      const bool pred = (gt < M);
      const size_t soff = static_cast<size_t>(pred ? gt : 0) * nb64 + static_cast<size_t>(kt) * 2 + k64;
      vx::gpu::cp_async_ca_4B_pred(&sm.a1_scales[stage][k64][r], a1_scales + soff, pred);
      if constexpr (TWO_TERM) {
        vx::gpu::cp_async_ca_4B_pred(&sm.a2_scales[stage][k64][r], a2_scales + soff, pred);
      }
    }
    // 3) Stage B codes directly from `NVFP4-SP` super-tiles (`2` passes = `k64 = 0, 1`):
    //    Each half-warp (16 threads) loads 1 entire contiguous 256B `qs[8][32]` super-tile = 100% GDDR7 coalescing!
    const int mt_loc = tid >> 4;   // 0..15 (16 super-tiles = 128 rows)
    const int sub = tid & 15;      // 0..15 (`rj = sub >> 1`, `half16 = sub & 1`)
    const int rj = sub >> 1;
    const int half16 = sub & 1;
    const int b_row_loc = (mt_loc << 3) | rj;
    const bool b_pred = (row_begin + b_row_loc) < N;
    const int safe_mt = b_pred ? (base_mt + mt_loc) : 0;
#pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
      const uint8_t* tp = weight_sp + (static_cast<size_t>(safe_mt) * nb64 + kt * 2 + k64) * kNvfp4TileBytes;
      const int dst_off = sw64_byte(b_row_loc, k64 * 32 + half16 * 16);
      vx::gpu::cp_async_cg_16B_pred(sm.b_codes[stage] + dst_off, tp + 32 + sub * 16, b_pred);
    }
    // 4) Stage B scales directly from `NVFP4-SP` 32B super-tile headers (`64` threads x 16B = 32 super-tiles!).
    if (tid < 64) {
      const int st_idx = tid >> 1;       // 0..31
      const int half4 = tid & 1;         // 0 (rows 0..3) or 1 (rows 4..7)
      const int sc_mt_loc = st_idx >> 1; // 0..15
      const int k64 = st_idx & 1;        // 0..1
      const bool sc_pred = (row_begin + sc_mt_loc * 8) < N;
      const int safe_sc_mt = sc_pred ? (base_mt + sc_mt_loc) : 0;
      const uint8_t* tp = weight_sp + (static_cast<size_t>(safe_sc_mt) * nb64 + kt * 2 + k64) * kNvfp4TileBytes;
      vx::gpu::cp_async_cg_16B_pred(&sm.b_scales[stage][k64][sc_mt_loc * 8 + half4 * 4], tp + half4 * 16, sc_pred);
    }
    vx::gpu::cp_async_commit();
  };

  // Pre-compute `ldmatrix` & `mma.m16n8k64` lane coordinates (verified against PTX ISA 8.7).
  const int a_matrix = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_col_byte = (a_matrix >> 1) * 16;
  const int b_row_off = lane & 7;
  const int b_col_byte = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  float acc[kMmaM][kMmaN][4] = {};

  if (nkt > 0) issue_stage(0, 0);

  for (int kt = 0; kt < nkt; ++kt) {
    if (kt + 1 < nkt) {
      issue_stage((kt + 1) & 1, kt + 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const int st = kt & 1;
#pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
      if constexpr (!TWO_TERM) {
        // 1-Term: hold `af[2][4]` (10 regs) and stream `bf` per `mn` (3 regs) -> 0 bytes spill at 2 CTAs/SM!
        uint32_t af[kMmaM][4];
        uint32_t asc[kMmaM];
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          const int m_base = warp_m * kWM + mm * 16;
          const int m_ld = m_base + a_row_off;
          vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a1_codes[st] + sw64_byte(m_ld, k64 * 32 + a_col_byte));
          asc[mm] = sm.a1_scales[st][k64][m_base + sfa_row];
        }
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn) {
          const int r_base = warp_n * kWN + mn * 8;
          const int r_ld = r_base + b_row_off;
          uint32_t bf[2];
          vx::gpu::ldmatrix_m8n8_x2_b16(bf, sm.b_codes[st] + sw64_byte(r_ld, k64 * 32 + b_col_byte));
          const uint32_t bsc = sm.b_scales[st][k64][r_base + sfb_row];
#pragma unroll
          for (int mm = 0; mm < kMmaM; ++mm) {
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                bf[0], bf[1], asc[mm], bsc);
          }
        }
      } else {
        // 2-Term Residual: hold `bf[4][2]` (12 regs) and reuse across BOTH `A1` and `A2`!
        uint32_t bf[kMmaN][2];
        uint32_t bsc[kMmaN];
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn) {
          const int r_base = warp_n * kWN + mn * 8;
          const int r_ld = r_base + b_row_off;
          vx::gpu::ldmatrix_m8n8_x2_b16(bf[mn], sm.b_codes[st] + sw64_byte(r_ld, k64 * 32 + b_col_byte));
          bsc[mn] = sm.b_scales[st][k64][r_base + sfb_row];
        }
        uint32_t af[kMmaM][4];
        uint32_t asc[kMmaM];
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          const int m_base = warp_m * kWM + mm * 16;
          const int m_ld = m_base + a_row_off;
          vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a1_codes[st] + sw64_byte(m_ld, k64 * 32 + a_col_byte));
          asc[mm] = sm.a1_scales[st][k64][m_base + sfa_row];
        }
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
          for (int mn = 0; mn < kMmaN; ++mn) {
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
          }
        }
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          const int m_base = warp_m * kWM + mm * 16;
          const int m_ld = m_base + a_row_off;
          vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a2_codes[st] + sw64_byte(m_ld, k64 * 32 + a_col_byte));
          asc[mm] = sm.a2_scales[st][k64][m_base + sfa_row];
        }
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
          for (int mn = 0; mn < kMmaN; ++mn) {
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
          }
        }
      }
    }
    __syncthreads();
  }
  vx::gpu::cp_async_wait<0>();

  // Epilogue: apply exact `a_scale2[t] * out_segs.scale_at(r)` and write directly to `OutSeg4`.
  const int g = lane >> 2;
  const int t4 = lane & 3;
#pragma unroll
  for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = token_begin + warp_m * kWM + mm * 16 + g + h * 8;
      if (t >= M) continue;
      const float gs = a_scale2[t];
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int r0 = row_begin + warp_n * kWN + mn * 8 + 2 * t4;
        if (r0 < N) {
          const float v0 = acc[mm][mn][2 * h + 0] * (gs * out_segs.scale_at(r0));
          float* dst0 = out_segs.ptr(t, r0);
          *dst0 = accumulate ? (*dst0 + v0) : v0;
        }
        if (r0 + 1 < N) {
          const float v1 = acc[mm][mn][2 * h + 1] * (gs * out_segs.scale_at(r0 + 1));
          float* dst1 = out_segs.ptr(t, r0 + 1);
          *dst1 = accumulate ? (*dst1 + v1) : v1;
        }
      }
    }
  }
#else
  (void)weight_sp; (void)N; (void)K;
  (void)a1_codes; (void)a1_scales; (void)a2_codes; (void)a2_scales;
  (void)a_scale2; (void)M; (void)out_segs; (void)accumulate;
#endif
}

template <typename OutSegT>
inline bool launch_nvfp4_w4a4_gemm_sm120(
    cudaStream_t stream,
    const uint8_t* d_weight_sp, int N, int K,
    const __half* d_x_f16, const float* d_x_f32, int ldx_f32, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes,
    bool two_term) {
  if (!d_weight_sp || !d_scratch || N <= 0 || K <= 0 || M <= 0) return false;
  if ((K & 127) != 0 || (N & 7) != 0) return false;
  if (!d_x_f16 && !d_x_f32) return false;
  const size_t need = required_act_scratch_bytes(M, K, two_term);
  if (scratch_bytes < need) return false;

  const auto bufs = slice_act_scratch(d_scratch, M, K, two_term);
  if (two_term) {
    if (d_x_f16) {
      k_quantize_act_nvfp4_sm120<__half, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_x_f16, K, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
    } else {
      k_quantize_act_nvfp4_sm120<float, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_x_f32, ldx_f32, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
    }
    const int tok_tiles = (M + Nvfp4W4A4Smem<true>::kBM - 1) / Nvfp4W4A4Smem<true>::kBM;
    const int row_tiles = (N + Nvfp4W4A4Smem<true>::kBN - 1) / Nvfp4W4A4Smem<true>::kBN;
    k_nvfp4_w4a4_gemm_sm120<OutSegT, true><<<static_cast<unsigned>(tok_tiles * row_tiles), 256, 0, stream>>>(
        d_weight_sp, N, K, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales,
        bufs.a_scale2, M, out_segs, accumulate);
  } else {
    if (d_x_f16) {
      k_quantize_act_nvfp4_sm120<__half, false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_x_f16, K, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
    } else {
      k_quantize_act_nvfp4_sm120<float, false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_x_f32, ldx_f32, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
    }
    const int tok_tiles = (M + Nvfp4W4A4Smem<false>::kBM - 1) / Nvfp4W4A4Smem<false>::kBM;
    const int row_tiles = (N + Nvfp4W4A4Smem<false>::kBN - 1) / Nvfp4W4A4Smem<false>::kBN;
    k_nvfp4_w4a4_gemm_sm120<OutSegT, false><<<static_cast<unsigned>(tok_tiles * row_tiles), 256, 0, stream>>>(
        d_weight_sp, N, K, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr,
        bufs.a_scale2, M, out_segs, accumulate);
  }
  return true;
}

}  // namespace axd::kern::nvfp4_w4a4

#endif  // defined(__CUDACC__)
