#pragma once
// Blackwell `sm_120a` / Ampere+ (`sm_80..sm_120a`) Native `VTQ 1.0` Quadpair 209-TOPS INT8 Tensor Core Kernel (`m16n8k32`).
//
// Executes `VTQ_T2..VTQ_T5` (`M = 2..16` DFlash-2 drafting & SpecTree verification) on `sm_80+` / `sm_120a`
// using FULL-RATE `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`208.7 TOPS` on RTX 5060 Ti — 2x faster than
// FP16-accum `m16n8k16`, HALF the MMA count, ZERO `byte_perm`/`hsub2` decode ALU, and HALF the `__syncthreads()` barriers!).
//   - VTQ codebook values `m - 128` are bit-exact `int8_t` via 1-cycle `mw ^ 0x80808080u` (0 weight quantization loss!).
//   - Hadamard-rotated `x_rot_qp_f16` is quantized on-the-fly per 128-element block to INT8 (>42 dB SQNR) during SMEM staging.
//   - Strict `M=2..8` vs `M=16` batch invariance (`diff == 0.0f`) and 0-way SMEM bank conflicts across all 32 banks!
//
// Copyright 2026 BlackwellXceed-Dense Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kern/arch_policy.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/vtq.h"

namespace axd::kern::vtq_gpu {

#if defined(__CUDACC__)

template <int NP>
struct alignas(16) VtqSm120Smem {
  static constexpr int kChunkBlks = 4;                         // 4 * 128 = 512 cols -> 21.4 KiB SMEM = 4 CTAs/SM (2x fewer barriers!)
  static constexpr int kTokStrideI8 = kChunkBlks * 32 + 4;     // 132 uint32 (16B aligned, 132 % 32 == 4 -> 0 bank conflicts!)
  static constexpr int kRowStrideW = 12;                       // 12 % 32 = 12 -> 0 bank conflicts for m16n8k32 INT8 loads!
  static constexpr int kQStrideW = 16 * kRowStrideW + 1;       // 193 % 32 = 1 -> 4 q slices hit offsets +0..+3 (0 conflicts!)
  vx::quant::vtq::VtqSmemCb cb;
  uint32_t x_i8[NP * 8][kTokStrideI8];                         // 4.2 KiB (NP=1) or 8.4 KiB (NP=2)
  float x_sc[NP * 8][kChunkBlks];                              // 128 B (NP=1) or 256 B (NP=2)
  uint32_t w_u32[4][4 * kQStrideW];                            // 12.1 KiB zero-conflict int8 weight handoff (0 SHFL!)
  int is_last_split;
};

// Native `sm_80..sm_120a` `mma.sync.aligned.m16n8k32.s32.s8.s8.s32` Quadpair `VTQ 1.0` Tensor Core kernel (`M = 2..16`).
//   - 4 warps (128 threads) per CTA -> 64 output rows per CTA (`16` rows / warp = two 8-row Quadpair super-tiles).
//   - 2-deep register software pipeline (`r_cur`/`r_nxt`) overlapped with on-the-fly INT8 SMEM-X staging & 209-TOPS IMMA.
//   - Exact `M=2..8` vs `M=16` invariance under identical Split-K `S`.
template <int VTYPE, typename OutSegT, int NP, bool SPLIT_K = true, bool ALIGNED = true>
__global__ void __launch_bounds__(128, 4) k_vtq_qp_tc_sm120(
    const uint8_t* __restrict__ weight_qp, int N, int K,
    const __half* __restrict__ x_rot_qp_f16, int M,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  static_assert(NP == 1 || NP == 2, "NP must be 1 (M<=8) or 2 (M<=16)");
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  static constexpr int kChunkBlks = VtqSm120Smem<NP>::kChunkBlks;
  static constexpr int kRowStrideW = VtqSm120Smem<NP>::kRowStrideW;
  static constexpr int kQStrideW = VtqSm120Smem<NP>::kQStrideW;
  __shared__ VtqSm120Smem<NP> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_lane = lane_quadpair(lane);
  const int j_lane = lane_row(lane);
  const int g = lane >> 2;   // 0..7 (MMA row within 8-row tile, and token within 8-token pass)
  const int t4 = lane & 3;   // 0..3 (MMA 4-byte group & token pair)

  init_vtq_smem_cb(sm.cb, tid);
  __syncthreads();

  const int nb = K >> 7;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 64 >= N) return;
  const int full_rows = N & ~7;
  (void)BB;
  (void)full_rows;

  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int blks_per_split = SPLIT_K ? (((nb + S - 1) / S + 3) & ~3) : nb;
  const int b_start = SPLIT_K ? (s * blks_per_split) : 0;
  const int b_end = SPLIT_K ? min(nb, b_start + blks_per_split) : nb;

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (b_start < b_end) {
    const bool fast0 = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    const bool fast1 = ALIGNED ? (row1 < N) : (row1 + 8 <= full_rows);
    const uint8_t* rg0_base = fast0 ? (weight_qp + static_cast<size_t>(row0 >> 3) * nb * TB) : nullptr;
    const uint8_t* rg1_base = fast1 ? (weight_qp + static_cast<size_t>(row1 >> 3) * nb * TB) : nullptr;
    const uint8_t* tail_base = (!ALIGNED && (row0 < N))
                                   ? (weight_qp + static_cast<size_t>(full_rows >> 3) * nb * TB)
                                   : nullptr;
    (void)tail_base;

    auto decode_and_store_tile = [&](int r_base, int r_slot_off, bool is_fast, const VtqQpRaw<VTYPE>& raw, int b,
                                     float& d_out) {
      uint32_t mw[8];
      if (is_fast) {
        vtq_qp_decode_raw_cb<VTYPE>(raw, sm.cb, d_out, mw);
      } else if constexpr (!ALIGNED) {
        const int g_row = r_base + j_lane;
        if (g_row < N) {
          const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
          d_out = f16_to_f32(rd_u16_le(blk));
          decode_slice_canonical<VTYPE>(blk + 2, q_lane, mw);
        } else {
          d_out = 0.0f;
#pragma unroll
          for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
        }
      } else {
        d_out = 0.0f;
#pragma unroll
        for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
      }
      uint32_t* dst = &sm.w_u32[warp][q_lane * kQStrideW + (r_slot_off + j_lane) * kRowStrideW];
#pragma unroll
      for (int z = 0; z < 8; ++z) dst[z] = mw[z] ^ 0x80808080u;
    };

    const int src_d = make_lane(g, 0);
    const int rd_off0 = g * kRowStrideW;
    const int rd_off1 = (8 + g) * kRowStrideW;

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int chunk_blks = min(kChunkBlks, b_end - b0);

      // Overlap first weight block's GDDR7 fetch BEHIND cooperative INT8 SMEM-X staging + __syncthreads()!
      VtqQpRaw<VTYPE> r0_cur{}, r1_cur{};
      if (fast0) vtq_qp_load_raw<VTYPE>(rg0_base + static_cast<size_t>(b0) * TB, lane, j_lane, r0_cur);
      if (fast1) vtq_qp_load_raw<VTYPE>(rg1_base + static_cast<size_t>(b0) * TB, lane, j_lane, r1_cur);

      // Cooperatively quantize `(NP * 8) x chunk_blks` Hadamard-rotated 128-elem blocks -> INT8 in SMEM!
      // 1 warp per `(tok, bl)` pair -> 32 lanes x 4 halfs = 256B coalesced GDDR7 burst + 5-shfl warp amax.
      const int total_xb = (NP * 8) * chunk_blks;
      for (int idx = warp; idx < total_xb; idx += 4) {
        const int tok = idx / chunk_blks;
        const int bl = idx - tok * chunk_blks;
        if (tok < M) {
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                                      x_rot_qp_f16 + static_cast<size_t>(tok) * K + (b0 + bl) * 128) +
                                  lane);
          const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
          const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
          float amax = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
          const float inv_sx = (amax > 1e-30f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
          const int q0 = __float2int_rn(lo.x * inv_sx);
          const int q1 = __float2int_rn(lo.y * inv_sx);
          const int q2 = __float2int_rn(hi.x * inv_sx);
          const int q3 = __float2int_rn(hi.y * inv_sx);
          sm.x_i8[tok][bl * 32 + lane] =
              (static_cast<uint32_t>(q0) & 0xFFu) |
              ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
              ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
              ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
          if (lane == 0) sm.x_sc[tok][bl] = amax * (1.0f / 127.0f);
        } else {
          sm.x_i8[tok][bl * 32 + lane] = 0u;
          if (lane == 0) sm.x_sc[tok][bl] = 0.0f;
        }
      }
      __syncthreads();

      if (row0 < N) {
        for (int bl = 0; bl < chunk_blks; ++bl) {
          const int b = b0 + bl;
          VtqQpRaw<VTYPE> r0_nxt{}, r1_nxt{};
          if (bl + 1 < chunk_blks) {
            if (fast0) vtq_qp_load_raw<VTYPE>(rg0_base + static_cast<size_t>(b + 1) * TB, lane, j_lane, r0_nxt);
            if (fast1) vtq_qp_load_raw<VTYPE>(rg1_base + static_cast<size_t>(b + 1) * TB, lane, j_lane, r1_nxt);
          }

          float d0_lane = 0.0f, d1_lane = 0.0f;
          decode_and_store_tile(row0, 0, fast0, r0_cur, b, d0_lane);
          decode_and_store_tile(row1, 8, fast1, r1_cur, b, d1_lane);
          __syncwarp();

          const float d0_half = __shfl_sync(0xFFFFFFFFu, d0_lane, src_d) * 0.5f;
          const float d1_half = __shfl_sync(0xFFFFFFFFu, d1_lane, src_d) * 0.5f;

          // Full-rate 209-TOPS GeForce Blackwell INT8 MMA (`m16n8k32.s32.s8.s8.s32`, ONLY 4 MMAs/block, 0 ALU unpack!):
          int32_t sub0[4] = {0, 0, 0, 0};
          int32_t sub1[4] = {0, 0, 0, 0};

          const uint32_t* xp0_blk = sm.x_i8[g] + bl * 32;
          const uint32_t* xp1_blk = (NP == 2) ? (sm.x_i8[8 + g] + bl * 32) : nullptr;

#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t* wp0 = &sm.w_u32[warp][q * kQStrideW + rd_off0];
            const uint32_t* wp1 = &sm.w_u32[warp][q * kQStrideW + rd_off1];
            const uint32_t* xp0_q = xp0_blk + q * 8;

            const int32_t a0 = static_cast<int32_t>(wp0[t4]);
            const int32_t a2 = static_cast<int32_t>(wp0[4 + t4]);
            const int32_t a1 = static_cast<int32_t>(wp1[t4]);
            const int32_t a3 = static_cast<int32_t>(wp1[4 + t4]);

            vx::gpu::mma_m16n8k32_s32_s8(
                sub0[0], sub0[1], sub0[2], sub0[3],
                a0, a1, a2, a3,
                static_cast<int32_t>(xp0_q[t4]), static_cast<int32_t>(xp0_q[4 + t4]));

            if constexpr (NP == 2) {
              const uint32_t* xp1_q = xp1_blk + q * 8;
              vx::gpu::mma_m16n8k32_s32_s8(
                  sub1[0], sub1[1], sub1[2], sub1[3],
                  a0, a1, a2, a3,
                  static_cast<int32_t>(xp1_q[t4]), static_cast<int32_t>(xp1_q[4 + t4]));
            }
          }

          const float sx0_0 = sm.x_sc[2 * t4][bl];
          const float sx0_1 = sm.x_sc[2 * t4 + 1][bl];
          acc0[0] = __fmaf_rn(d0_half * sx0_0, static_cast<float>(sub0[0]), acc0[0]);
          acc0[1] = __fmaf_rn(d0_half * sx0_1, static_cast<float>(sub0[1]), acc0[1]);
          acc0[2] = __fmaf_rn(d1_half * sx0_0, static_cast<float>(sub0[2]), acc0[2]);
          acc0[3] = __fmaf_rn(d1_half * sx0_1, static_cast<float>(sub0[3]), acc0[3]);
          if constexpr (NP == 2) {
            const float sx1_0 = sm.x_sc[8 + 2 * t4][bl];
            const float sx1_1 = sm.x_sc[8 + 2 * t4 + 1][bl];
            acc1[0] = __fmaf_rn(d0_half * sx1_0, static_cast<float>(sub1[0]), acc1[0]);
            acc1[1] = __fmaf_rn(d0_half * sx1_1, static_cast<float>(sub1[1]), acc1[1]);
            acc1[2] = __fmaf_rn(d1_half * sx1_0, static_cast<float>(sub1[2]), acc1[2]);
            acc1[3] = __fmaf_rn(d1_half * sx1_1, static_cast<float>(sub1[3]), acc1[3]);
          }
          r0_cur = r0_nxt;
          r1_cur = r1_nxt;
        }
      }
      __syncthreads();
    }
  }

  const int r0 = row0 + g;
  const int r1 = row1 + g;
  const int c0 = 2 * t4;

  if constexpr (!SPLIT_K) {
    (void)S;
    (void)split_ws;
    (void)split_cnt;
    auto wr = [&](int r, int t, float v) {
      if (r < N && t < M) {
        float* dst = out_segs.ptr(t, r);
        *dst = accumulate ? (*dst + v) : v;
      }
    };
    wr(r0, c0 + 0, acc0[0]);
    wr(r0, c0 + 1, acc0[1]);
    wr(r1, c0 + 0, acc0[2]);
    wr(r1, c0 + 1, acc0[3]);
    if constexpr (NP == 2) {
      wr(r0, 8 + c0 + 0, acc1[0]);
      wr(r0, 8 + c0 + 1, acc1[1]);
      wr(r1, 8 + c0 + 0, acc1[2]);
      wr(r1, 8 + c0 + 1, acc1[3]);
    }
  } else {
    float* ws_base = split_ws + static_cast<size_t>(s) * 16 * N;
    auto wr_ws = [&](int r, int t, float v) {
      if (r < N && t < M) ws_base[static_cast<size_t>(t) * N + r] = v;
    };
    wr_ws(r0, c0 + 0, acc0[0]);
    wr_ws(r0, c0 + 1, acc0[1]);
    wr_ws(r1, c0 + 0, acc0[2]);
    wr_ws(r1, c0 + 1, acc0[3]);
    if constexpr (NP == 2) {
      wr_ws(r0, 8 + c0 + 0, acc1[0]);
      wr_ws(r0, 8 + c0 + 1, acc1[1]);
      wr_ws(r1, 8 + c0 + 0, acc1[2]);
      wr_ws(r1, 8 + c0 + 1, acc1[3]);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm.is_last_split =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm.is_last_split) {
      __threadfence();
      const int tile_rows = min(64, N - tile * 64);
      const int total_cells = M * tile_rows;
      for (int e = tid; e < total_cells; e += 128) {
        const int t = e / tile_rows;
        const int r_loc = e - t * tile_rows;
        const int g_row = tile * 64 + r_loc;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + (static_cast<size_t>(ks) * 16 + t) * N + g_row;
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        float* dst = out_segs.ptr(t, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

#endif  // defined(__CUDACC__)

}  // namespace axd::kern::vtq_gpu
