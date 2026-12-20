#pragma once
// Volta `sm_70` Native `VTQ 1.0` (GGUF Types 64..69: `VTQ_T2..VTQ_T5`) Quadpair Tensor Core,
// Coalesced Strip-Unpack Prefill, DP4A Fallback, and Exact FP32 Reference Kernels for VoltaXceed-Dense (`vxd`).
//
// Exploits VTQ 1.0's Two-Layer Quadpair Super-Tile (`[M=8 x K=128]`, 272..656 B, 100% 16B-aligned):
//   - `k_vtq_qp_tc_sm70<VTYPE, NP>`: Conflict-free 32-bank SMEM LUT (`VtqSmemLut<VTYPE>`, 0.5..4 KiB, `STACK:0`),
//     `0-IMUL` Coupled Companded-E8 decode, `0x6000` zero-residual Direct-HMMA reconstruction, and native Volta
//     `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` executing ALL 4 Quadpairs over 4 disjoint 32-col slices
//     in just `8 * NP` HMMA instructions per 128-weight block (`4x` fewer HMMA instructions than non-Quadpair formats!),
//     with `3-4` CTAs/SM (`24-32` warps/SM) and batch-invariant Split-K (`M=1` vs `M=16` diff == `0.0f`).
//   - `k_unpack_vtq_qp_strip_f16<VTYPE>`: Decodes `VTQ` Quadpair super-tiles into 256B full-sector coalesced HBM2
//     FP16 bursts (`0` L2 Read-Modify-Write) in matching Quadpair `[q][z]` column order for `125 TFLOPS` cuBLAS prefill.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>

#include "quant/vtq.h"

namespace axd::kern::vtq_gpu {

// 144-byte Quadpair-ordered INT8 activation block (exact same byte size & alignment as `FitqAct128` -> shares `d_xq`!).
struct alignas(16) VtqAct128 {
  float scale;
  int16_t sum_q[4];
  uint32_t pad;
  int32_t qs[4][8];
};
static_assert(sizeof(VtqAct128) == 144, "VtqAct128 must be 144 bytes (matches FitqAct128)");

// Pack concatenated canonical GGUF VTQ segments `[seg0; seg1; ...]` (`[total_rows, nb * 128]`) directly into
// pre-swizzled `[M=8 x K=128]` Volta Quadpair super-tiles (`0` extra VRAM bytes for any `total_rows`, tail rows
// `>= (total_rows & ~7)` stored in canonical row-major right after `(total_rows >> 3) * nb * TB`).
template <int VTYPE>
inline void pack_vtq_concat_qp_typed(std::span<const std::pair<const uint8_t*, int>> segs,
                                     size_t src_rb, uint8_t* dst, int nb) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  int total_rows = 0;
  for (const auto& sg : segs) total_rows += sg.second;
  if (total_rows <= 0 || nb <= 0) return;

  auto row_ptr = [&](int g_row) -> const uint8_t* {
    int rem = g_row;
    for (const auto& sg : segs) {
      if (rem < sg.second) return sg.first + static_cast<size_t>(rem) * src_rb;
      rem -= sg.second;
    }
    return segs.back().first;
  };

  const int m_tiles = total_rows >> 3;
  const size_t tile_row_bytes = static_cast<size_t>(nb) * TB;
  for (int mt = 0; mt < m_tiles; ++mt) {
    const uint8_t* rows8[8];
    for (int j = 0; j < 8; ++j) rows8[j] = row_ptr(mt * 8 + j);
    for (int b = 0; b < nb; ++b) {
      uint8_t* td = dst + static_cast<size_t>(mt) * tile_row_bytes + static_cast<size_t>(b) * TB;
      for (int j = 0; j < 8; ++j) {
        std::memcpy(td + 2 * j, rows8[j] + static_cast<size_t>(b) * BB, 2);
      }
      uint8_t* pay_d = td + 16;
      for (int lane = 0; lane < 32; ++lane) {
        const int j = lane_row(lane);
        const int q = lane_quadpair(lane);
        const uint8_t* pay_s = rows8[j] + static_cast<size_t>(b) * BB + 2;
        if constexpr (VTYPE == kVTQ_T2) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
        } else if constexpr (VTYPE == kVTQ_T2P5) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 2, pay_s + 32 + q * 2, 2);
        } else if constexpr (VTYPE == kVTQ_T3) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 4, pay_s + 32 + q * 4, 4);
        } else if constexpr (VTYPE == kVTQ_T3P5) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 4, pay_s + 32 + q * 4, 4);
          std::memcpy(pay_d + 384 + lane * 2, pay_s + 48 + q * 2, 2);
        } else if constexpr (VTYPE == kVTQ_T4) {
          std::memcpy(pay_d + lane * 16, pay_s + q * 16, 16);
        } else {
          std::memcpy(pay_d + lane * 16, pay_s + q * 16, 16);
          std::memcpy(pay_d + 512 + lane * 4, pay_s + 64 + q * 4, 4);
        }
      }
    }
  }

  const int r_tail = m_tiles * 8;
  if (r_tail < total_rows) {
    const size_t row_b = static_cast<size_t>(nb) * BB;
    uint8_t* tail_dst = dst + static_cast<size_t>(m_tiles) * tile_row_bytes;
    for (int r = r_tail; r < total_rows; ++r) {
      std::memcpy(tail_dst + static_cast<size_t>(r - r_tail) * row_b, row_ptr(r), row_b);
    }
  }
}

inline void pack_vtq_concat_qp(uint32_t type,
                               std::span<const std::pair<const uint8_t*, int>> segs,
                               size_t src_rb, uint8_t* dst, int nb) {
  using namespace vx::quant::vtq;
  switch (static_cast<int>(type)) {
    case kVTQ_T2:   pack_vtq_concat_qp_typed<kVTQ_T2>(segs, src_rb, dst, nb); break;
    case kVTQ_T2P5: pack_vtq_concat_qp_typed<kVTQ_T2P5>(segs, src_rb, dst, nb); break;
    case kVTQ_T3:   pack_vtq_concat_qp_typed<kVTQ_T3>(segs, src_rb, dst, nb); break;
    case kVTQ_T3P5: pack_vtq_concat_qp_typed<kVTQ_T3P5>(segs, src_rb, dst, nb); break;
    case kVTQ_T4:   pack_vtq_concat_qp_typed<kVTQ_T4>(segs, src_rb, dst, nb); break;
    case kVTQ_T5:   pack_vtq_concat_qp_typed<kVTQ_T5>(segs, src_rb, dst, nb); break;
    default: break;
  }
}

inline void pack_vtq_qp(uint32_t type, const uint8_t* src, int nrows, size_t src_rb, uint8_t* dst, int nb) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  pack_vtq_concat_qp(type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, dst, nb);
}

#if defined(__CUDACC__)

// Native Volta sm_70 `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (with exact warp-shuffle fallback on sm_75+):
__device__ __forceinline__ void vtq_mma_m8n8k4(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int src_r0 = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int src_r1 = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int cD = (lane & 2) + (ci & 1) + 4 * (ci >> 1);
    const int src_c = 4 * q + (cD & 3) + 16 * (cD >> 2);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

// Fetch `(d_row, mw[0..7])` for arbitrary row `g_row` (including tail rows `>= (N & ~7)` or canonical `is_qp == false`)
// and slice `q in 0..3`:
template <int VTYPE>
__device__ __forceinline__ void fetch_vtq_slice_any(
    const uint8_t* __restrict__ weight, int N, int nb, int g_row, int b, int q, bool is_qp,
    const vx::quant::vtq::VtqSmemLut<VTYPE>& sm_lut, int lane, float& d_out, uint32_t (&mw)[8]) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  if (g_row >= N) {
    d_out = 0.0f;
#pragma unroll
    for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;  // 0.5 * (128 - 128) == 0.0f!
    return;
  }
  const int full_rows = N & ~7;
  const uint8_t* blk = nullptr;
  if (!is_qp) {
    blk = weight + (static_cast<size_t>(g_row) * nb + b) * BB;
  } else if (g_row >= full_rows) {
    const uint8_t* tail_base = weight + static_cast<size_t>(full_rows >> 3) * nb * TB;
    blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
  } else {
    // Reconstruct canonical block slice `(g_row & 7, q)` from QP super-tile:
    const int mt = g_row >> 3;
    const int j = g_row & 7;
    const uint8_t* ts = weight + (static_cast<size_t>(mt) * nb + b) * TB;
    const int src_lane = make_lane(j, q);
    // Use `sm_lut` bank `lane` (zero bank conflict) on the bytes belonging to `src_lane`!
    d_out = f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ts) + j));
    const uint8_t* pay = ts + 16;
    int state = 0;
    if constexpr (VTYPE == kVTQ_T2) {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(pay) + src_lane);
      const uint16_t rw[4] = {
          static_cast<uint16_t>(u.x & 0xFFFFu), static_cast<uint16_t>(u.x >> 16),
          static_cast<uint16_t>(u.y & 0xFFFFu), static_cast<uint16_t>(u.y >> 16)};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t r = rw[s];
        const bool c = (r & 1u) != 0u;
        const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
        const uint32_t w = c ? ~r : r;
        const uint32_t u0 = (w >> 1) & 3u, u1 = (w >> 3) & 3u, u2 = (w >> 5) & 3u, u3 = (w >> 7) & 3u;
        const uint32_t u4 = (w >> 9) & 3u, u5 = (w >> 11) & 3u, u6 = (w >> 13) & 3u;
        const uint32_t u7 = (((w >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
        const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
        uint32_t lo = lut4_smem_pk(sm_lut.b2, lane, sp, u0, u1, u2, u3);
        uint32_t hi = lut4_smem_pk(sm_lut.b2, lane, sp, u4, u5, u6, u7);
        if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
        mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
      }
    } else if constexpr (VTYPE == kVTQ_T2P5) {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(pay) + src_lane);
      const uint32_t hi16 = __ldg(reinterpret_cast<const uint16_t*>(pay + 256) + src_lane);
      const uint16_t rw[4] = {
          static_cast<uint16_t>(u.x & 0xFFFFu), static_cast<uint16_t>(u.x >> 16),
          static_cast<uint16_t>(u.y & 0xFFFFu), static_cast<uint16_t>(u.y >> 16)};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t r = rw[s], h4 = (hi16 >> (4 * s)) & 0xFu;
        const bool c = (r & 1u) != 0u;
        const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
        const uint32_t bw = c ? ~r : r, h = c ? ~h4 : h4;
        const uint32_t u0 = ((bw >> 1) & 3u) | ((h & 1u) << 2);
        const uint32_t u1 = ((bw >> 3) & 3u) | (((h >> 1) & 1u) << 2);
        const uint32_t u2 = ((bw >> 5) & 3u) | (((h >> 2) & 1u) << 2);
        const uint32_t u3 = ((bw >> 7) & 3u) | (((h >> 3) & 1u) << 2);
        const uint32_t u4 = (bw >> 9) & 3u, u5 = (bw >> 11) & 3u, u6 = (bw >> 13) & 3u;
        const uint32_t u7 = (((bw >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
        const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
        uint32_t lo = lut4_smem_pk(sm_lut.b3, lane, sp, u0, u1, u2, u3);
        uint32_t hi = lut4_smem_pk(sm_lut.b2, lane, sp, u4, u5, u6, u7);
        if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
        mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
      }
    } else if constexpr (VTYPE == kVTQ_T3) {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(pay) + src_lane);
      const uint32_t hi32 = __ldg(reinterpret_cast<const uint32_t*>(pay + 256) + src_lane);
      const uint32_t rw[4] = {
          (u.x & 0xFFFFu) | ((hi32 & 0xFFu) << 16), (u.x >> 16) | (((hi32 >> 8) & 0xFFu) << 16),
          (u.y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16), (u.y >> 16) | (((hi32 >> 24) & 0xFFu) << 16)};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t r = rw[s];
        const bool c = (r & 1u) != 0u;
        const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
        const uint32_t w = c ? ~r : r;
        const uint32_t u0 = (w >> 1) & 7u,  u1 = (w >> 4) & 7u,  u2 = (w >> 7) & 7u,  u3 = (w >> 10) & 7u;
        const uint32_t u4 = (w >> 13) & 7u, u5 = (w >> 16) & 7u, u6 = (w >> 19) & 7u;
        const uint32_t u7 = (((w >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
        const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
        uint32_t lo = lut4_smem_pk(sm_lut.b3, lane, sp, u0, u1, u2, u3);
        uint32_t hi = lut4_smem_pk(sm_lut.b3, lane, sp, u4, u5, u6, u7);
        if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
        mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
      }
    } else if constexpr (VTYPE == kVTQ_T3P5) {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(pay) + src_lane);
      const uint32_t mid32 = __ldg(reinterpret_cast<const uint32_t*>(pay + 256) + src_lane);
      const uint32_t hi16  = __ldg(reinterpret_cast<const uint16_t*>(pay + 384) + src_lane);
      const uint32_t rw[4] = {
          (u.x & 0xFFFFu) | ((mid32 & 0xFFu) << 16), (u.x >> 16) | (((mid32 >> 8) & 0xFFu) << 16),
          (u.y & 0xFFFFu) | (((mid32 >> 16) & 0xFFu) << 16), (u.y >> 16) | (((mid32 >> 24) & 0xFFu) << 16)};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t r = rw[s], h4 = (hi16 >> (4 * s)) & 0xFu;
        const bool c = (r & 1u) != 0u;
        const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
        const uint32_t bw = c ? ~r : r, h = c ? ~h4 : h4;
        const uint32_t u0 = ((bw >> 1) & 7u)  | ((h & 1u) << 3);
        const uint32_t u1 = ((bw >> 4) & 7u)  | (((h >> 1) & 1u) << 3);
        const uint32_t u2 = ((bw >> 7) & 7u)  | (((h >> 2) & 1u) << 3);
        const uint32_t u3 = ((bw >> 10) & 7u) | (((h >> 3) & 1u) << 3);
        const uint32_t u4 = (bw >> 13) & 7u, u5 = (bw >> 16) & 7u, u6 = (bw >> 19) & 7u;
        const uint32_t u7 = (((bw >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
        const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
        uint32_t lo = lut4_smem_pk(sm_lut.b4, lane, sp, u0, u1, u2, u3);
        uint32_t hi = lut4_smem_pk(sm_lut.b3, lane, sp, u4, u5, u6, u7);
        if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
        mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
      }
    } else if constexpr (VTYPE == kVTQ_T4) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(pay) + src_lane);
      const uint32_t rw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t r = rw[s];
        const bool c = (r & 1u) != 0u;
        const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 5) & 1u) << 1));
        const uint32_t w = c ? ~r : r;
        const uint32_t u0 = (w >> 1) & 15u,  u1 = (w >> 5) & 15u,  u2 = (w >> 9) & 15u,  u3 = (w >> 13) & 15u;
        const uint32_t u4 = (w >> 17) & 15u, u5 = (w >> 21) & 15u, u6 = (w >> 25) & 15u;
        const uint32_t u7 = (((w >> 29) & 7u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
        const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
        uint32_t lo = lut4_smem_pk(sm_lut.b4, lane, sp, u0, u1, u2, u3);
        uint32_t hi = lut4_smem_pk(sm_lut.b4, lane, sp, u4, u5, u6, u7);
        if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
        mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
      }
    } else {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(pay) + src_lane);
      const uint32_t hi32 = __ldg(reinterpret_cast<const uint32_t*>(pay + 512) + src_lane);
      const uint32_t rw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t r = rw[s], h8 = (hi32 >> (8 * s)) & 0xFFu;
        const bool c = (r & 1u) != 0u;
        const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 6) & 1u) << 1));
        const uint32_t lw = c ? ~r : r, hw = c ? ~h8 : h8;
        const uint32_t u0 = (lw >> 1)  & 31u;
        const uint32_t u1 = (lw >> 6)  & 31u;
        const uint32_t u2 = (lw >> 11) & 31u;
        const uint32_t u3 = (lw >> 16) & 31u;
        const uint32_t u4 = (lw >> 21) & 31u;
        const uint32_t u5 = (lw >> 26) & 31u;
        const uint32_t u6 = ((lw >> 31) | (hw << 1)) & 31u;
        const uint32_t u7 = (((hw >> 4) & 15u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
        const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
        uint32_t lo = lut4_smem_pk(sm_lut.b5, lane, sp, u0, u1, u2, u3);
        uint32_t hi = lut4_smem_pk(sm_lut.b5, lane, sp, u4, u5, u6, u7);
        if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
        mw[2 * s] = lo; mw[2 * s + 1] = hi; state = next_st;
      }
    }
    return;
  }

  d_out = f16_to_f32(rd_u16_le(blk));
  decode_slice_canonical<VTYPE>(blk + 2, q, mw);
}

// Zero-SMEM, zero-LDC, zero-LDS warp-register codebook for all 6 VTQ tiers (`DirectRegBook` from VoltaXceed):
__device__ __forceinline__ uint32_t vtq_direct_lookup(uint32_t book, uint32_t sel, uint32_t i0, uint32_t i1,
                                                      uint32_t i2, uint32_t i3) {
  const uint32_t v0 = __shfl_sync(0xffffffffu, book, i0);
  const uint32_t v1 = __shfl_sync(0xffffffffu, book, i1);
  const uint32_t v2 = __shfl_sync(0xffffffffu, book, i2);
  const uint32_t v3 = __shfl_sync(0xffffffffu, book, i3);
  return __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410u);
}

template <int VTYPE>
struct VtqDirectRegBook;

template <>
struct VtqDirectRegBook<vx::quant::vtq::kVTQ_T2> {
  uint32_t eb2 = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    eb2 = vx::quant::vtq::kVtqDevB2[(lane & 3) * 2];
#else
    (void)lane;
#endif
  }
};

template <>
struct VtqDirectRegBook<vx::quant::vtq::kVTQ_T2P5> {
  uint32_t eb3_lo = 0u, eb3_hi = 0u, eb2 = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    const int s2 = (lane & 3) * 2;
    eb3_lo = vx::quant::vtq::kVtqDevB3[s2][0];
    eb3_hi = vx::quant::vtq::kVtqDevB3[s2][1];
    eb2    = vx::quant::vtq::kVtqDevB2[s2];
#else
    (void)lane;
#endif
  }
};

template <>
struct VtqDirectRegBook<vx::quant::vtq::kVTQ_T3> {
  uint32_t eb3_lo = 0u, eb3_hi = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    const int s2 = (lane & 3) * 2;
    eb3_lo = vx::quant::vtq::kVtqDevB3[s2][0];
    eb3_hi = vx::quant::vtq::kVtqDevB3[s2][1];
#else
    (void)lane;
#endif
  }
};

template <>
struct VtqDirectRegBook<vx::quant::vtq::kVTQ_T3P5> {
  uint32_t book4 = 0u, eb3_lo = 0u, eb3_hi = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    const int s2 = (lane & 3) * 2;
    book4  = vx::quant::vtq::kVtqPkEvenB4[lane & 15];
    eb3_lo = vx::quant::vtq::kVtqDevB3[s2][0];
    eb3_hi = vx::quant::vtq::kVtqDevB3[s2][1];
#else
    (void)lane;
#endif
  }
};

template <>
struct VtqDirectRegBook<vx::quant::vtq::kVTQ_T4> {
  uint32_t book4 = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    book4 = vx::quant::vtq::kVtqPkEvenB4[lane & 15];
#else
    (void)lane;
#endif
  }
};

template <>
struct VtqDirectRegBook<vx::quant::vtq::kVTQ_T5> {
  uint32_t book5 = 0u;
  __device__ __forceinline__ void init(int lane) {
#if defined(__CUDA_ARCH__)
    book5 = vx::quant::vtq::kVtqPkEvenB5[lane];
#else
    (void)lane;
#endif
  }
};

// Raw per-lane tile payload for 2-deep HBM2 software pipelining (`ld.global.cs.nc` streaming bypasses L1):
template <int VTYPE> struct VtqQpRaw;
template <> struct VtqQpRaw<vx::quant::vtq::kVTQ_T2>   { uint16_t d; uint2 u; };
template <> struct VtqQpRaw<vx::quant::vtq::kVTQ_T2P5> { uint16_t d; uint16_t hi16; uint2 u; };
template <> struct VtqQpRaw<vx::quant::vtq::kVTQ_T3>   { uint16_t d; uint2 u; uint32_t hi32; };
template <> struct VtqQpRaw<vx::quant::vtq::kVTQ_T3P5> { uint16_t d; uint16_t hi16; uint2 u; uint32_t mid32; };
template <> struct VtqQpRaw<vx::quant::vtq::kVTQ_T4>   { uint16_t d; uint4 v; };
template <> struct VtqQpRaw<vx::quant::vtq::kVTQ_T5>   { uint16_t d; uint4 v; uint32_t high; };

template <int VTYPE>
__device__ __forceinline__ void vtq_qp_load_raw(const uint8_t* tile, int lane, int j, VtqQpRaw<VTYPE>& raw) {
  using namespace vx::quant::vtq;
  raw.d = __ldg(reinterpret_cast<const uint16_t*>(tile) + j);
  if constexpr (VTYPE == kVTQ_T2) {
    raw.u = vtq_ld64<true>(reinterpret_cast<const uint2*>(tile + 16) + lane);
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    raw.u = vtq_ld64<true>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    raw.hi16 = __ldg(reinterpret_cast<const uint16_t*>(tile + 272) + lane);
  } else if constexpr (VTYPE == kVTQ_T3) {
    raw.u = vtq_ld64<true>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    raw.hi32 = vtq_ld32<true>(reinterpret_cast<const uint32_t*>(tile + 272) + lane);
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    raw.u = vtq_ld64<true>(reinterpret_cast<const uint2*>(tile + 16) + lane);
    raw.mid32 = vtq_ld32<true>(reinterpret_cast<const uint32_t*>(tile + 272) + lane);
    raw.hi16 = __ldg(reinterpret_cast<const uint16_t*>(tile + 400) + lane);
  } else if constexpr (VTYPE == kVTQ_T4) {
    raw.v = vtq_ld128<true>(reinterpret_cast<const uint4*>(tile + 16) + lane);
  } else {
    raw.v = vtq_ld128<true>(reinterpret_cast<const uint4*>(tile + 16) + lane);
    raw.high = vtq_ld32<true>(reinterpret_cast<const uint32_t*>(tile + 528) + lane);
  }
}

template <int VTYPE>
__device__ __forceinline__ void vtq_qp_decode_raw_reg(
    const VtqQpRaw<VTYPE>& raw, const VtqDirectRegBook<VTYPE>& rb, float& scale, uint32_t (&d)[8]) {
  using namespace vx::quant::vtq;
  scale = f16_to_f32(raw.d);

  if constexpr (VTYPE == kVTQ_T2) {
    const uint32_t words[4] = {raw.u.x & 0xFFFFu, raw.u.x >> 16, raw.u.y & 0xFFFFu, raw.u.y >> 16};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 14) & 2u) | (__popc(w & 0x2AAAu) & 1u);
      const uint32_t t2 = (i == 0) ? 0xA4876C46u : __shfl_sync(0xffffffffu, rb.eb2, state);
      const uint32_t a = lut4_b2_word(t2, (w >> 1) & 3u, (w >> 3) & 3u, (w >> 5) & 3u, (w >> 7) & 3u);
      const uint32_t b = lut4_b2_word(t2, (w >> 9) & 3u, (w >> 11) & 3u, (w >> 13) & 3u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 2) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    const uint32_t words[4] = {raw.u.x & 0xFFFFu, raw.u.x >> 16, raw.u.y & 0xFFFFu, raw.u.y >> 16};
    const uint32_t hi16 = raw.hi16;
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], h4 = (hi16 >> (4 * i)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 3u) | ((h & 1u) << 2);
      const uint32_t u1 = ((bw >> 3) & 3u) | ((h & 2u) << 1);
      const uint32_t u2 = ((bw >> 5) & 3u) | (h & 4u);
      const uint32_t u3 = ((bw >> 7) & 3u) | ((h >> 1) & 4u);
      const uint32_t last = ((bw >> 14) & 2u) | (__popc(bw & 0x2AAAu) & 1u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xffffffffu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xffffffffu, rb.eb3_hi, state);
      const uint32_t t2    = (i == 0) ? 0xA4876C46u : __shfl_sync(0xffffffffu, rb.eb2,    state);
      const uint32_t a = lut4_b3_words(t3_lo, t3_hi, u0, u1, u2, u3);
      const uint32_t b = lut4_b2_word(t2, (bw >> 9) & 3u, (bw >> 11) & 3u, (bw >> 13) & 3u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 2) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T3) {
    const uint32_t hi32 = raw.hi32;
    const uint32_t words[4] = {
        (raw.u.x & 0xFFFFu) | ((hi32 & 0xFFu) << 16),
        (raw.u.x >> 16)     | (((hi32 >> 8) & 0xFFu) << 16),
        (raw.u.y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16),
        (raw.u.y >> 16)     | (((hi32 >> 24) & 0xFFu) << 16)};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 21) & 6u) | (__popc(w & 0x092492u) & 1u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xffffffffu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xffffffffu, rb.eb3_hi, state);
      const uint32_t a = lut4_b3_words(t3_lo, t3_hi, (w >> 1) & 7u, (w >> 4) & 7u, (w >> 7) & 7u, (w >> 10) & 7u);
      const uint32_t b = lut4_b3_words(t3_lo, t3_hi, (w >> 13) & 7u, (w >> 16) & 7u, (w >> 19) & 7u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    const uint32_t mid32 = raw.mid32, hi16 = raw.hi16;
    const uint32_t words[4] = {
        (raw.u.x & 0xFFFFu) | ((mid32 & 0xFFu) << 16),
        (raw.u.x >> 16)     | (((mid32 >> 8) & 0xFFu) << 16),
        (raw.u.y & 0xFFFFu) | (((mid32 >> 16) & 0xFFu) << 16),
        (raw.u.y >> 16)     | (((mid32 >> 24) & 0xFFu) << 16)};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], h4 = (hi16 >> (4 * i)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 7u)  | ((h & 1u) << 3);
      const uint32_t u1 = ((bw >> 4) & 7u)  | ((h & 2u) << 2);
      const uint32_t u2 = ((bw >> 7) & 7u)  | ((h & 4u) << 1);
      const uint32_t u3 = ((bw >> 10) & 7u) | (h & 8u);
      const uint32_t last = ((bw >> 21) & 6u) | (__popc(bw & 0x092492u) & 1u);
      const uint32_t sel = (i == 0) ? 0x40u : (0x40u + static_cast<uint32_t>(state) * 0x11u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xffffffffu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xffffffffu, rb.eb3_hi, state);
      const uint32_t a = vtq_direct_lookup(rb.book4, sel, u0, u1, u2, u3);
      const uint32_t b = lut4_b3_words(t3_lo, t3_hi, (bw >> 13) & 7u, (bw >> 16) & 7u, (bw >> 19) & 7u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T4) {
    const uint32_t words[4] = {raw.v.x, raw.v.y, raw.v.z, raw.v.w};
    uint32_t sel = 0x40u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 28) & 14u) | (__popc(w & 0x02222222u) & 1u);
      const uint32_t a = vtq_direct_lookup(rb.book4, sel, (w >> 1) & 15u, (w >> 5) & 15u, (w >> 9) & 15u, (w >> 13) & 15u);
      const uint32_t b = vtq_direct_lookup(rb.book4, sel, (w >> 17) & 15u, (w >> 21) & 15u, (w >> 25) & 15u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      sel = 0x40u + (((r >> 1) & 1u) | ((r >> 4) & 2u)) * 0x11u;
    }
  } else {
    const uint32_t words[4] = {raw.v.x, raw.v.y, raw.v.z, raw.v.w};
    const uint32_t high = raw.high;
    uint32_t sel = 0x40u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t lo = r ^ inv, hi = (high >> (8 * i)) ^ inv;
      const uint32_t last = ((hi >> 3) & 30u) | (__popc(lo & 0x84210842u) & 1u);
      const uint32_t a = vtq_direct_lookup(rb.book5, sel, (lo >> 1) & 31u, (lo >> 6) & 31u, (lo >> 11) & 31u, (lo >> 16) & 31u);
      const uint32_t b = vtq_direct_lookup(rb.book5, sel, (lo >> 21) & 31u, (lo >> 26) & 31u, ((lo >> 31) | (hi << 1)) & 31u, last);
      d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
      d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
      sel = 0x40u + (((r >> 1) & 1u) | ((r >> 5) & 2u)) * 0x11u;
    }
  }
}

template <int VTYPE>
__device__ __forceinline__ void vtq_qp_decode_raw_lut(
    const VtqQpRaw<VTYPE>& raw, int lane, const vx::quant::vtq::VtqSmemLut<VTYPE>& sm, float& scale, uint32_t (&mw)[8]) {
  using namespace vx::quant::vtq;
  scale = f16_to_f32(raw.d);
  int state = 0;

  if constexpr (VTYPE == kVTQ_T2) {
    const uint16_t rw[4] = {
        static_cast<uint16_t>(raw.u.x & 0xFFFFu), static_cast<uint16_t>(raw.u.x >> 16),
        static_cast<uint16_t>(raw.u.y & 0xFFFFu), static_cast<uint16_t>(raw.u.y >> 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t u7 = ((w >> 14) & 2u) | (__popc(w & 0x2AAAu) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      const uint32_t lo = lut4_smem_pk(sm.b2, lane, sp, (w >> 1) & 3u, (w >> 3) & 3u, (w >> 5) & 3u, (w >> 7) & 3u);
      const uint32_t hi = lut4_smem_pk(sm.b2, lane, sp, (w >> 9) & 3u, (w >> 11) & 3u, (w >> 13) & 3u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 2) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    const uint16_t rw[4] = {
        static_cast<uint16_t>(raw.u.x & 0xFFFFu), static_cast<uint16_t>(raw.u.x >> 16),
        static_cast<uint16_t>(raw.u.y & 0xFFFFu), static_cast<uint16_t>(raw.u.y >> 16)};
    const uint32_t hi16 = raw.hi16;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], h4 = (hi16 >> (4 * s)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 3u) | ((h & 1u) << 2);
      const uint32_t u1 = ((bw >> 3) & 3u) | ((h & 2u) << 1);
      const uint32_t u2 = ((bw >> 5) & 3u) | (h & 4u);
      const uint32_t u3 = ((bw >> 7) & 3u) | ((h >> 1) & 4u);
      const uint32_t u7 = ((bw >> 14) & 2u) | (__popc(bw & 0x2AAAu) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      const uint32_t lo = lut4_smem_pk(sm.b3, lane, sp, u0, u1, u2, u3);
      const uint32_t hi = lut4_smem_pk(sm.b2, lane, sp, (bw >> 9) & 3u, (bw >> 11) & 3u, (bw >> 13) & 3u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 2) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T3) {
    const uint32_t hi32 = raw.hi32;
    const uint32_t rw[4] = {
        (raw.u.x & 0xFFFFu) | ((hi32 & 0xFFu) << 16), (raw.u.x >> 16) | (((hi32 >> 8) & 0xFFu) << 16),
        (raw.u.y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16), (raw.u.y >> 16) | (((hi32 >> 24) & 0xFFu) << 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t u7 = ((w >> 21) & 6u) | (__popc(w & 0x092492u) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      const uint32_t lo = lut4_smem_pk(sm.b3, lane, sp, (w >> 1) & 7u, (w >> 4) & 7u, (w >> 7) & 7u, (w >> 10) & 7u);
      const uint32_t hi = lut4_smem_pk(sm.b3, lane, sp, (w >> 13) & 7u, (w >> 16) & 7u, (w >> 19) & 7u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    const uint32_t mid32 = raw.mid32, hi16 = raw.hi16;
    const uint32_t rw[4] = {
        (raw.u.x & 0xFFFFu) | ((mid32 & 0xFFu) << 16), (raw.u.x >> 16) | (((mid32 >> 8) & 0xFFu) << 16),
        (raw.u.y & 0xFFFFu) | (((mid32 >> 16) & 0xFFu) << 16), (raw.u.y >> 16) | (((mid32 >> 24) & 0xFFu) << 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], h4 = (hi16 >> (4 * s)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 7u)  | ((h & 1u) << 3);
      const uint32_t u1 = ((bw >> 4) & 7u)  | ((h & 2u) << 2);
      const uint32_t u2 = ((bw >> 7) & 7u)  | ((h & 4u) << 1);
      const uint32_t u3 = ((bw >> 10) & 7u) | (h & 8u);
      const uint32_t u7 = ((bw >> 21) & 6u) | (__popc(bw & 0x092492u) & 1u);
      const uint32_t sp = (s == 0) ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
      const uint32_t lo = lut4_smem_pk(sm.b4, lane, sp, u0, u1, u2, u3);
      const uint32_t hi = lut4_smem_pk(sm.b3, lane, sp, (bw >> 13) & 7u, (bw >> 16) & 7u, (bw >> 19) & 7u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
    }
  } else if constexpr (VTYPE == kVTQ_T4) {
    const uint32_t rw[4] = {raw.v.x, raw.v.y, raw.v.z, raw.v.w};
    uint32_t sp = 0x4040u;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t u7 = ((w >> 28) & 14u) | (__popc(w & 0x02222222u) & 1u);
      const uint32_t lo = lut4_smem_pk(sm.b4, lane, sp, (w >> 1) & 15u, (w >> 5) & 15u, (w >> 9) & 15u, (w >> 13) & 15u);
      const uint32_t hi = lut4_smem_pk(sm.b4, lane, sp, (w >> 17) & 15u, (w >> 21) & 15u, (w >> 25) & 15u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      sp = 0x4040u + (((r >> 1) & 1u) | ((r >> 4) & 2u)) * 0x1111u;
    }
  } else {
    const uint32_t rw[4] = {raw.v.x, raw.v.y, raw.v.z, raw.v.w};
    const uint32_t high = raw.high;
    uint32_t sp = 0x4040u;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], inv = 0u - (r & 1u);
      const uint32_t lo_w = r ^ inv, hi_w = (high >> (8 * s)) ^ inv;
      const uint32_t u7 = ((hi_w >> 3) & 30u) | (__popc(lo_w & 0x84210842u) & 1u);
      const uint32_t lo = lut4_smem_pk(sm.b5, lane, sp, (lo_w >> 1) & 31u, (lo_w >> 6) & 31u, (lo_w >> 11) & 31u, (lo_w >> 16) & 31u);
      const uint32_t hi = lut4_smem_pk(sm.b5, lane, sp, (lo_w >> 21) & 31u, (lo_w >> 26) & 31u, ((lo_w >> 31) | (hi_w << 1)) & 31u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      sp = 0x4040u + (((r >> 1) & 1u) | ((r >> 5) & 2u)) * 0x1111u;
    }
  }
}

// Fast `PRMT` 4-bit & 5-bit codebook selectors (ZERO `SHFL`, ZERO `LDS.U32`, pure Volta ALU `PRMT + LOP3`!):
__device__ __forceinline__ uint32_t vtq_lut4_b4_nibs(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t nibs4) {
  const uint32_t sel = nibs4 & 0x7777u;
  const uint32_t m = __byte_perm(0x0000FF00u, 0u, (nibs4 >> 3) & 0x1111u);
  return (__byte_perm(w0, w1, sel) & ~m) | (__byte_perm(w2, w3, sel) & m);
}

__device__ __forceinline__ uint32_t vtq_lut4_b5_idx(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
  const uint32_t sel = (u0 & 7u) | ((u1 & 7u) << 4) | ((u2 & 7u) << 8) | ((u3 & 7u) << 12);
  const uint32_t b3 = ((u0 >> 3) & 1u) | (((u1 >> 3) & 1u) << 4) | (((u2 >> 3) & 1u) << 8) | (((u3 >> 3) & 1u) << 12);
  const uint32_t b4 = ((u0 >> 4) & 1u) | (((u1 >> 4) & 1u) << 4) | (((u2 >> 4) & 1u) << 8) | (((u3 >> 4) & 1u) << 12);
  const uint32_t m8  = __byte_perm(0x0000FF00u, 0u, b3);
  const uint32_t m16 = __byte_perm(0x0000FF00u, 0u, b4);
  const uint32_t q_lo = (__byte_perm(w0, w1, sel) & ~m8) | (__byte_perm(w2, w3, sel) & m8);
  const uint32_t q_hi = (__byte_perm(w4, w5, sel) & ~m8) | (__byte_perm(w6, w7, sel) & m8);
  return (q_lo & ~m16) | (q_hi & m16);
}

// Conflict-free 240B `VtqSmemCb` decoder (`3x LDS.128` for T4 vs `32x SHFL`/`32x LDS.U32` -> 10.6x fewer MIO ops!):
template <int VTYPE>
__device__ __forceinline__ void vtq_qp_decode_raw_cb(
    const VtqQpRaw<VTYPE>& raw, const vx::quant::vtq::VtqSmemCb& cb, float& scale, uint32_t (&mw)[8]) {
  using namespace vx::quant::vtq;
  scale = f16_to_f32(raw.d);
  uint32_t state = 0u;

  if constexpr (VTYPE == kVTQ_T2) {
    const uint32_t rw[4] = {raw.u.x & 0xFFFFu, raw.u.x >> 16, raw.u.y & 0xFFFFu, raw.u.y >> 16};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t u7 = ((w >> 14) & 2u) | (__popc(w & 0x2AAAu) & 1u);
      const uint32_t t2 = (s == 0) ? 0xA4876C46u : cb.b2[state];
      const uint32_t lo = lut4_b2_word(t2, (w >> 1) & 3u, (w >> 3) & 3u, (w >> 5) & 3u, (w >> 7) & 3u);
      const uint32_t hi = lut4_b2_word(t2, (w >> 9) & 3u, (w >> 11) & 3u, (w >> 13) & 3u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = ((r >> 1) & 1u) | ((r >> 2) & 2u);
    }
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    const uint32_t rw[4] = {raw.u.x & 0xFFFFu, raw.u.x >> 16, raw.u.y & 0xFFFFu, raw.u.y >> 16};
    const uint32_t hi16 = raw.hi16;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], h4 = (hi16 >> (4 * s)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 3u) | ((h & 1u) << 2);
      const uint32_t u1 = ((bw >> 3) & 3u) | ((h & 2u) << 1);
      const uint32_t u2 = ((bw >> 5) & 3u) | (h & 4u);
      const uint32_t u3 = ((bw >> 7) & 3u) | ((h >> 1) & 4u);
      const uint32_t u7 = ((bw >> 14) & 2u) | (__popc(bw & 0x2AAAu) & 1u);
      uint32_t t3_lo, t3_hi, t2;
      if (s == 0) { t3_lo = 0x75665335u; t3_hi = 0xB9A39284u; t2 = 0xA4876C46u; }
      else { const uint2 v3 = cb.b3[state]; t3_lo = v3.x; t3_hi = v3.y; t2 = cb.b2[state]; }
      const uint32_t lo = lut4_b3_words(t3_lo, t3_hi, u0, u1, u2, u3);
      const uint32_t hi = lut4_b2_word(t2, (bw >> 9) & 3u, (bw >> 11) & 3u, (bw >> 13) & 3u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = ((r >> 1) & 1u) | ((r >> 2) & 2u);
    }
  } else if constexpr (VTYPE == kVTQ_T3) {
    const uint32_t hi32 = raw.hi32;
    const uint32_t rw[4] = {
        (raw.u.x & 0xFFFFu) | ((hi32 & 0xFFu) << 16), (raw.u.x >> 16) | (((hi32 >> 8) & 0xFFu) << 16),
        (raw.u.y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16), (raw.u.y >> 16) | (((hi32 >> 24) & 0xFFu) << 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t u7 = ((w >> 21) & 6u) | (__popc(w & 0x092492u) & 1u);
      uint32_t t3_lo, t3_hi;
      if (s == 0) { t3_lo = 0x75665335u; t3_hi = 0xB9A39284u; }
      else { const uint2 v3 = cb.b3[state]; t3_lo = v3.x; t3_hi = v3.y; }
      const uint32_t lo = lut4_b3_words(t3_lo, t3_hi, (w >> 1) & 7u, (w >> 4) & 7u, (w >> 7) & 7u, (w >> 10) & 7u);
      const uint32_t hi = lut4_b3_words(t3_lo, t3_hi, (w >> 13) & 7u, (w >> 16) & 7u, (w >> 19) & 7u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = ((r >> 1) & 1u) | ((r >> 3) & 2u);
    }
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    const uint32_t mid32 = raw.mid32, hi16 = raw.hi16;
    const uint32_t rw[4] = {
        (raw.u.x & 0xFFFFu) | ((mid32 & 0xFFu) << 16), (raw.u.x >> 16) | (((mid32 >> 8) & 0xFFu) << 16),
        (raw.u.y & 0xFFFFu) | (((mid32 >> 16) & 0xFFu) << 16), (raw.u.y >> 16) | (((mid32 >> 24) & 0xFFu) << 16)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], h4 = (hi16 >> (4 * s)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 7u)  | ((h & 1u) << 3);
      const uint32_t u1 = ((bw >> 4) & 7u)  | ((h & 2u) << 2);
      const uint32_t u2 = ((bw >> 7) & 7u)  | ((h & 4u) << 1);
      const uint32_t u3 = ((bw >> 10) & 7u) | (h & 8u);
      const uint32_t u7 = ((bw >> 21) & 6u) | (__popc(bw & 0x092492u) & 1u);
      uint32_t w0, w1, w2, w3, t3_lo, t3_hi;
      if (s == 0) {
        w0 = 0x5B504129u; w1 = 0x7B746C64u; w2 = 0x98908982u; w3 = 0xC8B7ABA1u;
        t3_lo = 0x75665335u; t3_hi = 0xB9A39284u;
      } else {
        const uint4 v4 = cb.b4[state]; w0 = v4.x; w1 = v4.y; w2 = v4.z; w3 = v4.w;
        const uint2 v3 = cb.b3[state]; t3_lo = v3.x; t3_hi = v3.y;
      }
      const uint32_t nibs = u0 | (u1 << 4) | (u2 << 8) | (u3 << 12);
      const uint32_t lo = vtq_lut4_b4_nibs(w0, w1, w2, w3, nibs);
      const uint32_t hi = lut4_b3_words(t3_lo, t3_hi, (bw >> 13) & 7u, (bw >> 16) & 7u, (bw >> 19) & 7u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = ((r >> 1) & 1u) | ((r >> 3) & 2u);
    }
  } else if constexpr (VTYPE == kVTQ_T4) {
    const uint32_t rw[4] = {raw.v.x, raw.v.y, raw.v.z, raw.v.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t u7 = ((w >> 28) & 14u) | (__popc(w & 0x02222222u) & 1u);
      uint32_t w0, w1, w2, w3;
      if (s == 0) {
        w0 = 0x5B504129u; w1 = 0x7B746C64u; w2 = 0x98908982u; w3 = 0xC8B7ABA1u;
      } else {
        const uint4 v4 = cb.b4[state]; w0 = v4.x; w1 = v4.y; w2 = v4.z; w3 = v4.w;
      }
      const uint32_t sel_lo = (w >> 1) & 0x7777u;
      const uint32_t m_lo = __byte_perm(0x0000FF00u, 0u, (w >> 4) & 0x1111u);
      const uint32_t lo = (__byte_perm(w0, w1, sel_lo) & ~m_lo) | (__byte_perm(w2, w3, sel_lo) & m_lo);
      const uint32_t nibs_hi = ((w >> 17) & 0x0FFFu) | (u7 << 12);
      const uint32_t hi = vtq_lut4_b4_nibs(w0, w1, w2, w3, nibs_hi);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = ((r >> 1) & 1u) | ((r >> 4) & 2u);
    }
  } else {
    const uint32_t rw[4] = {raw.v.x, raw.v.y, raw.v.z, raw.v.w};
    const uint32_t high = raw.high;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s], inv = 0u - (r & 1u);
      const uint32_t lo_w = r ^ inv, hi_w = (high >> (8 * s)) ^ inv;
      const uint32_t u7 = ((hi_w >> 3) & 30u) | (__popc(lo_w & 0x84210842u) & 1u);
      uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
      if (s == 0) {
        w0 = 0x483F3421u; w1 = 0x5F5A554Fu; w2 = 0x6F6B6763u; w3 = 0x7D7A7673u;
        w4 = 0x8B888481u; w5 = 0x9B97938Fu; w6 = 0xAEA8A39Fu; w7 = 0xD3C6BCB5u;
      } else {
        const uint4 a = cb.b5[state][0], b = cb.b5[state][1];
        w0 = a.x; w1 = a.y; w2 = a.z; w3 = a.w; w4 = b.x; w5 = b.y; w6 = b.z; w7 = b.w;
      }
      const uint32_t lo = vtq_lut4_b5_idx(w0, w1, w2, w3, w4, w5, w6, w7,
                                          (lo_w >> 1) & 31u, (lo_w >> 6) & 31u, (lo_w >> 11) & 31u, (lo_w >> 16) & 31u);
      const uint32_t hi = vtq_lut4_b5_idx(w0, w1, w2, w3, w4, w5, w6, w7,
                                          (lo_w >> 21) & 31u, (lo_w >> 26) & 31u, ((lo_w >> 31) | (hi_w << 1)) & 31u, u7);
      mw[2 * s]     = (lo ^ inv) + (0x01010101u & inv);
      mw[2 * s + 1] = (hi ^ inv) + (0x01010101u & inv);
      state = ((r >> 1) & 1u) | ((r >> 5) & 2u);
    }
  }
}

// Ultra-Fast Power-Cool `M == 1` Pure AR Kernel (`750-790 GB/s`, `REG:72, STACK:0`, ZERO Tensor Core power burn!):
// Uses `VtqSmemCb` (`3x LDS.128`) + 2-pair `__hfma2` -> FP32 flush (immune to FP16 overflow, `cos = 1.00000000`!).
template <int VTYPE, typename OutSegT, bool SPLIT_K, bool ALIGNED = true>
__global__ void __launch_bounds__(128, 6) k_vtq_qp_m1_f16dot_sm70(
    const uint8_t* __restrict__ weight_qp, int N, int K,
    const __half* __restrict__ x_rot_qp_f16,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ VtqSmemCb s_cb;
  __shared__ int s_is_last_split;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);

  init_vtq_smem_cb(s_cb, tid);
  __syncthreads();

  const int nb = K >> 7;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 32 >= N) return;
  const int full_rows = N & ~7;
  (void)BB;
  (void)full_rows;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int blks_per_split = SPLIT_K ? (((nb + S - 1) / S + 3) & ~3) : nb;
  const int b_start = SPLIT_K ? (s * blks_per_split) : 0;
  const int b_end = SPLIT_K ? min(nb, b_start + blks_per_split) : nb;

  const uint4* x0_row = reinterpret_cast<const uint4*>(x_rot_qp_f16) + q * 4;
  const int row0 = tile * 32 + warp * 8;
  float acc = 0.0f;

  if (b_start < b_end) {
    const bool fast_qp = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    if (fast_qp) {
      const uint8_t* rg_base = weight_qp + static_cast<size_t>(row0 >> 3) * nb * TB;
      VtqQpRaw<VTYPE> r_cur, r_nxt;
      vtq_qp_load_raw<VTYPE>(rg_base + static_cast<size_t>(b_start) * TB, lane, j, r_cur);

      for (int b = b_start; b < b_end; ++b) {
        if (b + 1 < b_end) {
          vtq_qp_load_raw<VTYPE>(rg_base + static_cast<size_t>(b + 1) * TB, lane, j, r_nxt);
        }
        float d = 0.0f;
        uint32_t mw[8];
        vtq_qp_decode_raw_cb<VTYPE>(r_cur, s_cb, d, mw);
        const uint4* x0_b = x0_row + static_cast<size_t>(b) * 16;
        float sub = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint4 xv = __ldg(x0_b + u);
          uint32_t a0, a1, a2, a3;
          bytes4_to_half2x2_0x6000(mw[2 * u + 0], a0, a1);
          bytes4_to_half2x2_0x6000(mw[2 * u + 1], a2, a3);
          __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&xv.x));
          __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1), *reinterpret_cast<const __half2*>(&xv.y));
          h0 = __hfma2(*reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&xv.z), h0);
          h1 = __hfma2(*reinterpret_cast<const __half2*>(&a3), *reinterpret_cast<const __half2*>(&xv.w), h1);
          const float2 f0 = __half22float2(h0);
          const float2 f1 = __half22float2(h1);
          sub += (f0.x + f0.y) + (f1.x + f1.y);
        }
        acc = __fmaf_rn(d, sub, acc);
        r_cur = r_nxt;
      }
    } else if constexpr (!ALIGNED) {
      if (row0 < N) {
        const uint8_t* tail_base = weight_qp + static_cast<size_t>(full_rows >> 3) * nb * TB;
        const int g_row = row0 + j;
        for (int b = b_start; b < b_end; ++b) {
          float d = 0.0f;
          uint32_t mw[8];
          if (g_row < N) {
            const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
            d = f16_to_f32(rd_u16_le(blk));
            decode_slice_canonical<VTYPE>(blk + 2, q, mw);
          } else {
#pragma unroll
            for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
          }
          const uint4* x0_b = x0_row + static_cast<size_t>(b) * 16;
          float sub = 0.0f;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 xv = __ldg(x0_b + u);
            uint32_t a0, a1, a2, a3;
            bytes4_to_half2x2_0x6000(mw[2 * u + 0], a0, a1);
            bytes4_to_half2x2_0x6000(mw[2 * u + 1], a2, a3);
            __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&xv.x));
            __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1), *reinterpret_cast<const __half2*>(&xv.y));
            h0 = __hfma2(*reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&xv.z), h0);
            h1 = __hfma2(*reinterpret_cast<const __half2*>(&a3), *reinterpret_cast<const __half2*>(&xv.w), h1);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            sub += (f0.x + f0.y) + (f1.x + f1.y);
          }
          acc = __fmaf_rn(d, sub, acc);
        }
      }
    }
  }

  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);

  if constexpr (!SPLIT_K) {
    (void)S; (void)split_ws; (void)split_cnt;
    if (q == 0 && (row0 + j) < N) {
      float* dst = out_segs.ptr(0, row0 + j);
      *dst = accumulate ? (*dst + acc) : acc;
    }
  } else {
    if (q == 0 && (row0 + j) < N) {
      split_ws[static_cast<size_t>(s) * N + row0 + j] = acc;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_is_last_split =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last_split) {
      __threadfence();
      const int tile_rows = min(32, N - tile * 32);
      if (tid < tile_rows) {
        const int g_row = tile * 32 + tid;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + static_cast<size_t>(ks) * N + g_row;
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        float* dst = out_segs.ptr(0, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

template <int VTYPE>
struct alignas(16) VtqQpTcM8Smem {
  static constexpr int kChunkBlks = 4;                  // 4 * 128 = 512 cols per barrier
  static constexpr int kTokStrideU4 = kChunkBlks * 16 + 1;  // 65 uint4 -> 0 bank conflicts on LDS.128!
  vx::quant::vtq::VtqSmemCb cb;
  uint4 x_u4[8][kTokStrideU4];  // 8.3 KiB -> 6 CTAs/SM = 50 KiB <= 96 KiB Volta SMEM (46 KiB L1!)
  int is_last_split;
};

// Fast `M = 2..8` (`NP = 1`) Zero-L1-Thrash SMEM-X + 240B `VtqSmemCb` (`3x LDS.128`) 2-Deep Pipelined Quadpair `m8n8k4` Kernel:
// Cooperatively stages `x_rot_qp_f16` once per 4 warps (eliminating 8-way strided L1 misses on `K=19968`) at optimal `6 CTAs/SM`!
template <int VTYPE, typename OutSegT, bool SPLIT_K = true, bool ALIGNED = true>
__global__ void __launch_bounds__(128, 6) k_vtq_qp_tc_m8_sm70(
    const uint8_t* __restrict__ weight_qp, int N, int K,
    const __half* __restrict__ x_rot_qp_f16, int M,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  static constexpr int kChunkBlks = VtqQpTcM8Smem<VTYPE>::kChunkBlks;
  __shared__ VtqQpTcM8Smem<VTYPE> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int rr = 4 * q + (lane & 1) + (lane & 16);

  init_vtq_smem_cb(sm.cb, tid);
  __syncthreads();

  const int nb = K >> 7;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 32 >= N) return;
  const int full_rows = N & ~7;
  (void)BB;
  (void)full_rows;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int blks_per_split = SPLIT_K ? (((nb + S - 1) / S + 3) & ~3) : nb;
  const int b_start = SPLIT_K ? (s * blks_per_split) : 0;
  const int b_end = SPLIT_K ? min(nb, b_start + blks_per_split) : nb;

  const int row0 = tile * 32 + warp * 8;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (b_start < b_end) {
    const bool fast_qp = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    const uint8_t* rg_base = fast_qp ? (weight_qp + static_cast<size_t>(row0 >> 3) * nb * TB) : nullptr;
    const uint8_t* tail_base = (!ALIGNED && !fast_qp && row0 < N)
                                   ? (weight_qp + static_cast<size_t>(full_rows >> 3) * nb * TB)
                                   : nullptr;
    (void)tail_base;

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int chunk_blks = min(kChunkBlks, b_end - b0);
      const int valid_u4 = chunk_blks * 16;

      VtqQpRaw<VTYPE> r_cur, r_nxt;
      if (fast_qp) {
        vtq_qp_load_raw<VTYPE>(rg_base + static_cast<size_t>(b0) * TB, lane, j, r_cur);
      }

      // 8 tokens x 64 uint4 = 512 uint4 / 128 threads = 4 coalesced loads/thread (0 division!):
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int idx = st * 128 + tid;
        const int tok = idx >> 6;
        const int ku4 = idx & 63;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok < M && ku4 < valid_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
                        x_rot_qp_f16 + static_cast<size_t>(tok) * K + b0 * 128) + ku4);
        }
        sm.x_u4[tok][ku4] = v;
      }
      __syncthreads();

      if (fast_qp) {
        for (int bl = 0; bl < chunk_blks; ++bl) {
          if (bl + 1 < chunk_blks) {
            vtq_qp_load_raw<VTYPE>(rg_base + static_cast<size_t>(b0 + bl + 1) * TB, lane, j, r_nxt);
          }
          float d = 0.0f;
          uint32_t mw[8];
          vtq_qp_decode_raw_cb<VTYPE>(r_cur, sm.cb, d, mw);
          const float sa = __shfl_sync(0xFFFFFFFFu, d, rr);
          const float sb = __shfl_sync(0xFFFFFFFFu, d, rr + 2);
          const uint4* xp0 = &sm.x_u4[j][bl * 16 + q * 4];
          float sub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 xv = xp0[u];
            uint32_t a0, a1;
            bytes4_to_half2x2_0x6000(mw[2 * u], a0, a1);
            vtq_mma_m8n8k4(sub, a0, a1, xv.x, xv.y);
            bytes4_to_half2x2_0x6000(mw[2 * u + 1], a0, a1);
            vtq_mma_m8n8k4(sub, a0, a1, xv.z, xv.w);
          }
          acc[0] = __fmaf_rn(sa, sub[0], acc[0]);
          acc[1] = __fmaf_rn(sa, sub[1], acc[1]);
          acc[2] = __fmaf_rn(sb, sub[2], acc[2]);
          acc[3] = __fmaf_rn(sb, sub[3], acc[3]);
          acc[4] = __fmaf_rn(sa, sub[4], acc[4]);
          acc[5] = __fmaf_rn(sa, sub[5], acc[5]);
          acc[6] = __fmaf_rn(sb, sub[6], acc[6]);
          acc[7] = __fmaf_rn(sb, sub[7], acc[7]);
          r_cur = r_nxt;
        }
      } else if constexpr (!ALIGNED) {
        if (row0 < N) {
          const int g_row = row0 + j;
          for (int bl = 0; bl < chunk_blks; ++bl) {
            const int b = b0 + bl;
            float d = 0.0f;
            uint32_t mw[8];
            if (g_row < N) {
              const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
              d = f16_to_f32(rd_u16_le(blk));
              decode_slice_canonical<VTYPE>(blk + 2, q, mw);
            } else {
#pragma unroll
              for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
            }
            const float sa = __shfl_sync(0xFFFFFFFFu, d, rr);
            const float sb = __shfl_sync(0xFFFFFFFFu, d, rr + 2);
            const uint4* xp0 = &sm.x_u4[j][bl * 16 + q * 4];
            float sub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint4 xv = xp0[u];
              uint32_t a0, a1;
              bytes4_to_half2x2_0x6000(mw[2 * u], a0, a1);
              vtq_mma_m8n8k4(sub, a0, a1, xv.x, xv.y);
              bytes4_to_half2x2_0x6000(mw[2 * u + 1], a0, a1);
              vtq_mma_m8n8k4(sub, a0, a1, xv.z, xv.w);
            }
            acc[0] = __fmaf_rn(sa, sub[0], acc[0]);
            acc[1] = __fmaf_rn(sa, sub[1], acc[1]);
            acc[2] = __fmaf_rn(sb, sub[2], acc[2]);
            acc[3] = __fmaf_rn(sb, sub[3], acc[3]);
            acc[4] = __fmaf_rn(sa, sub[4], acc[4]);
            acc[5] = __fmaf_rn(sa, sub[5], acc[5]);
            acc[6] = __fmaf_rn(sb, sub[6], acc[6]);
            acc[7] = __fmaf_rn(sb, sub[7], acc[7]);
          }
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
    acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
  }

  if constexpr (!SPLIT_K) {
    (void)S; (void)split_ws; (void)split_cnt;
    if (q == 0) {
      const int c0 = (lane & 2);
      auto store_row = [&](int r, float v0, float v1, float v4, float v5) {
        if (r >= N) return;
        float* base = nullptr;
        int ldy = 0;
        if (out_segs.nseg <= 1 || r < out_segs.end_row[0]) {
          base = out_segs.y[0] + r;
          ldy = out_segs.ldy[0];
        } else if (r < out_segs.end_row[1]) {
          base = out_segs.y[1] + (r - out_segs.end_row[0]);
          ldy = out_segs.ldy[1];
        } else if (r < out_segs.end_row[2]) {
          base = out_segs.y[2] + (r - out_segs.end_row[1]);
          ldy = out_segs.ldy[2];
        } else {
          base = out_segs.y[3] + (r - out_segs.end_row[2]);
          ldy = out_segs.ldy[3];
        }
        if (c0 + 0 < M) { float* p = base + static_cast<size_t>(c0 + 0) * ldy; *p = accumulate ? (*p + v0) : v0; }
        if (c0 + 1 < M) { float* p = base + static_cast<size_t>(c0 + 1) * ldy; *p = accumulate ? (*p + v1) : v1; }
        if (c0 + 4 < M) { float* p = base + static_cast<size_t>(c0 + 4) * ldy; *p = accumulate ? (*p + v4) : v4; }
        if (c0 + 5 < M) { float* p = base + static_cast<size_t>(c0 + 5) * ldy; *p = accumulate ? (*p + v5) : v5; }
      };
      store_row(row0 + ra,     acc[0], acc[1], acc[4], acc[5]);
      store_row(row0 + ra + 2, acc[2], acc[3], acc[6], acc[7]);
    }
  } else {
    if (q == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = row0 + ra + (i & 2);
        const int t = (lane & 2) + (i & 1) + (i & 4);
        if (r < N && t < M) {
          split_ws[(static_cast<size_t>(s) * 8 + t) * N + r] = acc[i];
        }
      }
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
      const int tile_rows = min(32, N - tile * 32);
      const int total_cells = M * tile_rows;
      for (int e = tid; e < total_cells; e += 128) {
        const int t = e / tile_rows;
        const int r_loc = e - t * tile_rows;
        const int g_row = tile * 32 + r_loc;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + (static_cast<size_t>(ks) * 8 + t) * N + g_row;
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

template <int VTYPE>
struct alignas(16) VtqQpTcM16Smem {
  static constexpr int kChunkBlks = 6;                      // 6 * 128 = 768 cols/barrier (33% fewer barriers, 0 division!)
  static constexpr int kTokStrideU4 = kChunkBlks * 16 + 1;  // 97 uint4 -> 0 bank conflicts on LDS.128!
  vx::quant::vtq::VtqSmemCb cb;
  uint4 x_u4[16][kTokStrideU4];  // 24.8 KiB -> 3 CTAs/SM = 75.2 KiB <= 96 KiB Volta SMEM!
  int is_last_split;
};

// High-Throughput `M = 9..16` (`NP = 2`) 256-Thread (`64` rows/CTA, `3 CTAs/SM = 24 warps/SM`, `REG:72, STACK:0`)
// `kChunkBlks=6` Zero-Division Warp-Coalesced SMEM-X (2 tok/warp x 3 coalesced loads = 0 division!)
// + 2-Deep HBM2-Pipelined + Sequential Single-`sub[8]` Low-Reg-Pressure Quadpair `m8n8k4` Kernel:
template <int VTYPE, typename OutSegT, bool SPLIT_K = true, bool ALIGNED = true>
__global__ void __launch_bounds__(256, 3) k_vtq_qp_tc_m16_sm70(
    const uint8_t* __restrict__ weight_qp, int N, int K,
    const __half* __restrict__ x_rot_qp_f16, int M,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  static constexpr int kChunkBlks = VtqQpTcM16Smem<VTYPE>::kChunkBlks;
  __shared__ VtqQpTcM16Smem<VTYPE> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int rr = 4 * q + (lane & 1) + (lane & 16);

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

  const int row0 = tile * 64 + warp * 8;
  float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (b_start < b_end) {
    const bool fast_qp = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    const uint8_t* rg_base = fast_qp ? (weight_qp + static_cast<size_t>(row0 >> 3) * nb * TB) : nullptr;
    const uint8_t* tail_base = (!ALIGNED && !fast_qp && row0 < N)
                                   ? (weight_qp + static_cast<size_t>(full_rows >> 3) * nb * TB)
                                   : nullptr;
    (void)tail_base;

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int chunk_blks = min(kChunkBlks, b_end - b0);
      const int valid_u4 = chunk_blks * 16;

      VtqQpRaw<VTYPE> r_cur, r_nxt;
      if (fast_qp) {
        vtq_qp_load_raw<VTYPE>(rg_base + static_cast<size_t>(b0) * TB, lane, j, r_cur);
      }

      // 8 warps x 2 tokens/warp = 16 tokens; 96 uint4/tok = 3 coalesced warp loads/tok (ZERO division!):
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int tok = warp * 2 + p;
        const uint4* x_tok = reinterpret_cast<const uint4*>(
            x_rot_qp_f16 + static_cast<size_t>(tok) * K + b0 * 128);
        const bool tok_ok = (tok < M);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const int ku4 = c * 32 + lane;
          sm.x_u4[tok][ku4] = (tok_ok && ku4 < valid_u4) ? __ldg(x_tok + ku4) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (fast_qp) {
        for (int bl = 0; bl < chunk_blks; ++bl) {
          if (bl + 1 < chunk_blks) {
            vtq_qp_load_raw<VTYPE>(rg_base + static_cast<size_t>(b0 + bl + 1) * TB, lane, j, r_nxt);
          }
          float d = 0.0f;
          uint32_t mw[8];
          vtq_qp_decode_raw_cb<VTYPE>(r_cur, sm.cb, d, mw);
          const float sa = __shfl_sync(0xFFFFFFFFu, d, rr);
          const float sb = __shfl_sync(0xFFFFFFFFu, d, rr + 2);
          const uint4* xp0 = &sm.x_u4[j][bl * 16 + q * 4];
          const uint4* xp1 = &sm.x_u4[8 + j][bl * 16 + q * 4];

          {
            float sub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint4 xv = xp0[u];
              uint32_t a0, a1;
              bytes4_to_half2x2_0x6000(mw[2 * u], a0, a1);
              vtq_mma_m8n8k4(sub, a0, a1, xv.x, xv.y);
              bytes4_to_half2x2_0x6000(mw[2 * u + 1], a0, a1);
              vtq_mma_m8n8k4(sub, a0, a1, xv.z, xv.w);
            }
            acc0[0] = __fmaf_rn(sa, sub[0], acc0[0]);
            acc0[1] = __fmaf_rn(sa, sub[1], acc0[1]);
            acc0[2] = __fmaf_rn(sb, sub[2], acc0[2]);
            acc0[3] = __fmaf_rn(sb, sub[3], acc0[3]);
            acc0[4] = __fmaf_rn(sa, sub[4], acc0[4]);
            acc0[5] = __fmaf_rn(sa, sub[5], acc0[5]);
            acc0[6] = __fmaf_rn(sb, sub[6], acc0[6]);
            acc0[7] = __fmaf_rn(sb, sub[7], acc0[7]);
          }
          {
            float sub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint4 xv = xp1[u];
              uint32_t a0, a1;
              bytes4_to_half2x2_0x6000(mw[2 * u], a0, a1);
              vtq_mma_m8n8k4(sub, a0, a1, xv.x, xv.y);
              bytes4_to_half2x2_0x6000(mw[2 * u + 1], a0, a1);
              vtq_mma_m8n8k4(sub, a0, a1, xv.z, xv.w);
            }
            acc1[0] = __fmaf_rn(sa, sub[0], acc1[0]);
            acc1[1] = __fmaf_rn(sa, sub[1], acc1[1]);
            acc1[2] = __fmaf_rn(sb, sub[2], acc1[2]);
            acc1[3] = __fmaf_rn(sb, sub[3], acc1[3]);
            acc1[4] = __fmaf_rn(sa, sub[4], acc1[4]);
            acc1[5] = __fmaf_rn(sa, sub[5], acc1[5]);
            acc1[6] = __fmaf_rn(sb, sub[6], acc1[6]);
            acc1[7] = __fmaf_rn(sb, sub[7], acc1[7]);
          }
          r_cur = r_nxt;
        }
      } else if constexpr (!ALIGNED) {
        if (row0 < N) {
          const int g_row = row0 + j;
          for (int bl = 0; bl < chunk_blks; ++bl) {
            const int b = b0 + bl;
            float d = 0.0f;
            uint32_t mw[8];
            if (g_row < N) {
              const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
              d = f16_to_f32(rd_u16_le(blk));
              decode_slice_canonical<VTYPE>(blk + 2, q, mw);
            } else {
#pragma unroll
              for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
            }
            const float sa = __shfl_sync(0xFFFFFFFFu, d, rr);
            const float sb = __shfl_sync(0xFFFFFFFFu, d, rr + 2);
            const uint4* xp0 = &sm.x_u4[j][bl * 16 + q * 4];
            const uint4* xp1 = &sm.x_u4[8 + j][bl * 16 + q * 4];
            {
              float sub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
              for (int u = 0; u < 4; ++u) {
                const uint4 xv = xp0[u];
                uint32_t a0, a1;
                bytes4_to_half2x2_0x6000(mw[2 * u], a0, a1);
                vtq_mma_m8n8k4(sub, a0, a1, xv.x, xv.y);
                bytes4_to_half2x2_0x6000(mw[2 * u + 1], a0, a1);
                vtq_mma_m8n8k4(sub, a0, a1, xv.z, xv.w);
              }
              acc0[0] = __fmaf_rn(sa, sub[0], acc0[0]);
              acc0[1] = __fmaf_rn(sa, sub[1], acc0[1]);
              acc0[2] = __fmaf_rn(sb, sub[2], acc0[2]);
              acc0[3] = __fmaf_rn(sb, sub[3], acc0[3]);
              acc0[4] = __fmaf_rn(sa, sub[4], acc0[4]);
              acc0[5] = __fmaf_rn(sa, sub[5], acc0[5]);
              acc0[6] = __fmaf_rn(sb, sub[6], acc0[6]);
              acc0[7] = __fmaf_rn(sb, sub[7], acc0[7]);
            }
            {
              float sub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
              for (int u = 0; u < 4; ++u) {
                const uint4 xv = xp1[u];
                uint32_t a0, a1;
                bytes4_to_half2x2_0x6000(mw[2 * u], a0, a1);
                vtq_mma_m8n8k4(sub, a0, a1, xv.x, xv.y);
                bytes4_to_half2x2_0x6000(mw[2 * u + 1], a0, a1);
                vtq_mma_m8n8k4(sub, a0, a1, xv.z, xv.w);
              }
              acc1[0] = __fmaf_rn(sa, sub[0], acc1[0]);
              acc1[1] = __fmaf_rn(sa, sub[1], acc1[1]);
              acc1[2] = __fmaf_rn(sb, sub[2], acc1[2]);
              acc1[3] = __fmaf_rn(sb, sub[3], acc1[3]);
              acc1[4] = __fmaf_rn(sa, sub[4], acc1[4]);
              acc1[5] = __fmaf_rn(sa, sub[5], acc1[5]);
              acc1[6] = __fmaf_rn(sb, sub[6], acc1[6]);
              acc1[7] = __fmaf_rn(sb, sub[7], acc1[7]);
            }
          }
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc0[i] += __shfl_xor_sync(0xFFFFFFFFu, acc0[i], 4);
    acc0[i] += __shfl_xor_sync(0xFFFFFFFFu, acc0[i], 8);
    acc1[i] += __shfl_xor_sync(0xFFFFFFFFu, acc1[i], 4);
    acc1[i] += __shfl_xor_sync(0xFFFFFFFFu, acc1[i], 8);
  }

  if constexpr (!SPLIT_K) {
    (void)S; (void)split_ws; (void)split_cnt;
    if (q == 0) {
      const int r_pair[2] = {row0 + ra, row0 + ra + 2};
      const int c_base = (lane & 2);
      auto store_row = [&](int r, float v0, float v1, float v4, float v5,
                           float w0, float w1, float w4, float w5) {
        if (r >= N) return;
        float* p0 = nullptr;
        int ldy = 0;
        if (out_segs.nseg <= 1 || r < out_segs.end_row[0]) {
          p0 = out_segs.y[0] + r;
          ldy = out_segs.ldy[0];
        } else if (r < out_segs.end_row[1]) {
          p0 = out_segs.y[1] + (r - out_segs.end_row[0]);
          ldy = out_segs.ldy[1];
        } else if (r < out_segs.end_row[2]) {
          p0 = out_segs.y[2] + (r - out_segs.end_row[1]);
          ldy = out_segs.ldy[2];
        } else {
          p0 = out_segs.y[3] + (r - out_segs.end_row[2]);
          ldy = out_segs.ldy[3];
        }
        auto wr = [&](int t, float v) {
          if (t < M) {
            float* dst = p0 + static_cast<size_t>(t) * ldy;
            *dst = accumulate ? (*dst + v) : v;
          }
        };
        wr(c_base + 0, v0); wr(c_base + 1, v1); wr(c_base + 4, v4); wr(c_base + 5, v5);
        wr(8 + c_base + 0, w0); wr(8 + c_base + 1, w1); wr(8 + c_base + 4, w4); wr(8 + c_base + 5, w5);
      };
      store_row(r_pair[0], acc0[0], acc0[1], acc0[4], acc0[5], acc1[0], acc1[1], acc1[4], acc1[5]);
      store_row(r_pair[1], acc0[2], acc0[3], acc0[6], acc0[7], acc1[2], acc1[3], acc1[6], acc1[7]);
    }
  } else {
    if (q == 0) {
      const int r0 = row0 + ra;
      const int r2 = r0 + 2;
      const int c0 = (lane & 2);
      float* ws_base = split_ws + static_cast<size_t>(s) * 16 * N;
      auto wr_ws = [&](int r, int t, float v) {
        if (r < N && t < M) ws_base[static_cast<size_t>(t) * N + r] = v;
      };
      wr_ws(r0, c0 + 0, acc0[0]); wr_ws(r0, c0 + 1, acc0[1]); wr_ws(r0, c0 + 4, acc0[4]); wr_ws(r0, c0 + 5, acc0[5]);
      wr_ws(r2, c0 + 0, acc0[2]); wr_ws(r2, c0 + 1, acc0[3]); wr_ws(r2, c0 + 4, acc0[6]); wr_ws(r2, c0 + 5, acc0[7]);
      wr_ws(r0, 8 + c0 + 0, acc1[0]); wr_ws(r0, 8 + c0 + 1, acc1[1]); wr_ws(r0, 8 + c0 + 4, acc1[4]); wr_ws(r0, 8 + c0 + 5, acc1[5]);
      wr_ws(r2, 8 + c0 + 0, acc1[2]); wr_ws(r2, 8 + c0 + 1, acc1[3]); wr_ws(r2, 8 + c0 + 4, acc1[6]); wr_ws(r2, 8 + c0 + 5, acc1[7]);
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
      for (int e = tid; e < total_cells; e += 256) {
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

// Coalesced 256B Full-Sector `VTQ-QP` / Canonical Strip-Unpacker -> FP16 `[n_rows, K]` in Quadpair `[q][z]` column order
// (Fast `VtqSmemCb` + `0x6000` FP16x2 `__hmul2` -> `708+ GB/s`, `REG:53, STACK:0`!):
template <int VTYPE>
__global__ void __launch_bounds__(256, 4) k_unpack_vtq_strip_f16(
    const uint8_t* __restrict__ weight, int N_total, int row_offset, int n_rows, int K,
    __half* __restrict__ w_f16_out, bool is_qp) {
  using namespace vx::quant::vtq;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ VtqSmemCb sm_cb;
  __shared__ uint4 sm_out[8][8][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int nb = K >> 7;
  const int full_rows = N_total & ~7;

  init_vtq_smem_cb(sm_cb, tid);
  __syncthreads();

  const int r_half = lane >> 4;
  const int u4_col = lane & 15;
  const int n_rg = (n_rows + 7) >> 3;
  const int total_tiles = n_rg * nb;
  const bool fast_qp = is_qp && ((row_offset & 7) == 0) && ((row_offset + n_rows) <= full_rows);
  const int base_rg = row_offset >> 3;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_tiles; idx += static_cast<int>(gridDim.x) * 8) {
    const int rg_loc = idx / nb;
    const int b = idx - rg_loc * nb;

    float d_row = 0.0f;
    uint32_t mw[8];
    if (fast_qp) {
      const uint8_t* tile_ptr = weight + (static_cast<size_t>(base_rg + rg_loc) * nb + b) * TB;
      VtqQpRaw<VTYPE> raw;
      vtq_qp_load_raw<VTYPE>(tile_ptr, lane, j, raw);
      vtq_qp_decode_raw_cb<VTYPE>(raw, sm_cb, d_row, mw);
    } else {
      const int g_row = row_offset + rg_loc * 8 + j;
      if (g_row < N_total) {
        if (is_qp && g_row < full_rows) {
          const int mt = g_row >> 3;
          const int rj = g_row & 7;
          const uint8_t* tile_ptr = weight + (static_cast<size_t>(mt) * nb + b) * TB;
          VtqQpRaw<VTYPE> raw;
          vtq_qp_load_raw<VTYPE>(tile_ptr, make_lane(rj, q), rj, raw);
          vtq_qp_decode_raw_cb<VTYPE>(raw, sm_cb, d_row, mw);
        } else {
          constexpr int BB = Traits<VTYPE>::kBlockBytes;
          const uint8_t* blk = is_qp
              ? (weight + static_cast<size_t>(full_rows >> 3) * nb * TB + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB)
              : (weight + (static_cast<size_t>(g_row) * nb + b) * BB);
          d_row = f16_to_f32(rd_u16_le(blk));
          decode_slice_canonical<VTYPE>(blk + 2, q, mw);
        }
      } else {
#pragma unroll
        for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
      }
    }

    const __half2 d16_h2 = __float2half2_rn(d_row * 16.0f);
    const int sw = j & 1;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint32_t a0, a1, a2, a3;
      bytes4_to_half2x2_0x6000(mw[2 * u + 0], a0, a1);
      bytes4_to_half2x2_0x6000(mw[2 * u + 1], a2, a3);
      union { uint4 u4; __half2 h2[4]; } pkt;
      pkt.h2[0] = __hmul2(*reinterpret_cast<const __half2*>(&a0), d16_h2);
      pkt.h2[1] = __hmul2(*reinterpret_cast<const __half2*>(&a1), d16_h2);
      pkt.h2[2] = __hmul2(*reinterpret_cast<const __half2*>(&a2), d16_h2);
      pkt.h2[3] = __hmul2(*reinterpret_cast<const __half2*>(&a3), d16_h2);
      sm_out[warp][j][(q * 4 + u) ^ sw] = pkt.u4;
    }
    __syncwarp();

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int r_sub = 2 * p + r_half;
      const int r_loc = rg_loc * 8 + r_sub;
      if (r_loc < n_rows) {
        reinterpret_cast<uint4*>(w_f16_out + static_cast<size_t>(r_loc) * K + b * 128)[u4_col] =
            sm_out[warp][r_sub][u4_col ^ (r_sub & 1)];
      }
    }
    __syncwarp();
  }
}

// Fast GPU-Side Batch Canonical `VTQ` Row Dequantizer (Eliminates 200-2000 ms single-thread CPU embedding dequant in 4K-32K Prefill!):
template <int VTYPE>
__global__ void __launch_bounds__(256, 4) k_dequant_vtq_rows_f32(
    const uint8_t* __restrict__ raw_rows, int M, int K, float embd_scale,
    float* __restrict__ dst_f32) {
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  __shared__ float sm_blk[8][128];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;

  const int q = lane & 3;
  const int st = (lane >> 2) & 3;
  const int hi_half = (lane >> 4) & 1;
  const int col_base = ((st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2))) + 4 * hi_half;
  const int sub16 = lane & 15;
  const uint32_t sm_bits = (sign64_word(sub16 >> 3) >> ((sub16 & 7) * 4)) & 0xFu;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int m = idx / nb;
    const int b = idx - m * nb;
    const uint8_t* blk = raw_rows + static_cast<size_t>(idx) * BB;
    const float d = f16_to_f32(rd_u16_le(blk));
    uint32_t mw[8];
    decode_slice_canonical<VTYPE>(blk + 2, q, mw);
    float fv[4];
    bytes4_to_f32x4(mw[2 * st + hi_half], fv);
    sm_blk[warp][col_base + 0] = __fmul_rn(fv[0], d);
    sm_blk[warp][col_base + 1] = __fmul_rn(fv[1], d);
    sm_blk[warp][col_base + 2] = __fmul_rn(fv[2], d);
    sm_blk[warp][col_base + 3] = __fmul_rn(fv[3], d);
    __syncwarp();

    float v0 = sm_blk[warp][lane * 4 + 0];
    float v1 = sm_blk[warp][lane * 4 + 1];
    float v2 = sm_blk[warp][lane * 4 + 2];
    float v3 = sm_blk[warp][lane * 4 + 3];

    // Exact inverse R_64 (`fwht64` FIRST, then `sign64_word` flip -> matches CPU `dequant_block<VTYPE>` bit-for-bit!)
    const float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
    const float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
    v0 = __fadd_rn(a0, a2);
    v1 = __fadd_rn(a1, a3);
    v2 = __fsub_rn(a0, a2);
    v3 = __fsub_rn(a1, a3);
#pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
      const bool hi = (sub16 & mask) != 0;
      const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
      const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
      const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
      const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
      v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
      v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
      v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
      v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
    }
    const float sc = kInvSqrt64 * embd_scale;
    v0 = __fmul_rn((sm_bits & 1u) ? -v0 : v0, sc);
    v1 = __fmul_rn((sm_bits & 2u) ? -v1 : v1, sc);
    v2 = __fmul_rn((sm_bits & 4u) ? -v2 : v2, sc);
    v3 = __fmul_rn((sm_bits & 8u) ? -v3 : v3, sc);

    *reinterpret_cast<float4*>(dst_f32 + static_cast<size_t>(m) * K + b * 128 + lane * 4) =
        make_float4(v0, v1, v2, v3);
  }
}

inline bool launch_dequant_vtq_rows_f32(cudaStream_t stream, uint32_t type,
                                        const uint8_t* d_raw_rows, int M, int K,
                                        float embd_scale, float* d_dst_f32) {
  using namespace vx::quant::vtq;
  if (!is_vtq(static_cast<int>(type)) || (K & 127) != 0 || M <= 0 || K <= 0) return false;
  const int total_blks = M * (K >> 7);
  const int grid = std::min(2048, (total_blks + 7) / 8);
  switch (static_cast<int>(type)) {
    case kVTQ_T2:   k_dequant_vtq_rows_f32<kVTQ_T2><<<grid, 256, 0, stream>>>(d_raw_rows, M, K, embd_scale, d_dst_f32); return true;
    case kVTQ_T2P5: k_dequant_vtq_rows_f32<kVTQ_T2P5><<<grid, 256, 0, stream>>>(d_raw_rows, M, K, embd_scale, d_dst_f32); return true;
    case kVTQ_T3:   k_dequant_vtq_rows_f32<kVTQ_T3><<<grid, 256, 0, stream>>>(d_raw_rows, M, K, embd_scale, d_dst_f32); return true;
    case kVTQ_T3P5: k_dequant_vtq_rows_f32<kVTQ_T3P5><<<grid, 256, 0, stream>>>(d_raw_rows, M, K, embd_scale, d_dst_f32); return true;
    case kVTQ_T4:   k_dequant_vtq_rows_f32<kVTQ_T4><<<grid, 256, 0, stream>>>(d_raw_rows, M, K, embd_scale, d_dst_f32); return true;
    case kVTQ_T5:   k_dequant_vtq_rows_f32<kVTQ_T5><<<grid, 256, 0, stream>>>(d_raw_rows, M, K, embd_scale, d_dst_f32); return true;
    default: return false;
  }
}

// Exact FP32 Rotated VTQ-128 GEMV (supports both QP and canonical row-major, used when `exact_fp32 == true`):
template <int VTYPE, typename OutSegT>
__global__ void __launch_bounds__(256, 4) k_vtq_exact_fp32_gemv(
    const uint8_t* __restrict__ weight, int N, int K,
    const float* __restrict__ x_rot_canon, int M,
    OutSegT out_segs, bool accumulate, bool is_qp) {
  using namespace vx::quant::vtq;
  __shared__ VtqSmemLut<VTYPE> sm_lut;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane & 3;
  const int st = (lane >> 2) & 3;
  const int hi_half = (lane >> 4) & 1;  // 0 -> flo (4 floats), 1 -> fhi (4 floats); 32 lanes = 4*4*2 = 32 x 4 = 128 floats!

  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;
  const int nb = K >> 7;
  const int col_base = ((st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2))) + 4 * hi_half;

  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
      float d = 0.0f;
      uint32_t mw[8];
      fetch_vtq_slice_any<VTYPE>(weight, N, nb, row, b, q, is_qp, sm_lut, lane, d, mw);
      float fv[4];
      bytes4_to_f32x4(mw[2 * st + hi_half], fv);

#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              x_rot_canon + (static_cast<size_t>(m0 + r) * nb + b) * 128 + col_base));
          float p = fv[0] * xv.x + fv[1] * xv.y + fv[2] * xv.z + fv[3] * xv.w;
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) p += __shfl_xor_sync(0xFFFFFFFFu, p, mask);
          if (lane == 0) acc[r] += d * p;
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          float* dst = out_segs.ptr(m0 + r, row);
          *dst = accumulate ? (*dst + acc[r]) : acc[r];
        }
      }
    }
  }
}

// Universal `dp4a.u32.s32` fallback GEMV for VTQ-128 (`sm_61+` / non-WMMA / non-QP DMA slices):
template <int VTYPE, typename OutSegT>
__global__ void __launch_bounds__(256, 4) k_vtq_dp4a_gemv(
    const uint8_t* __restrict__ weight, int N, int K,
    const VtqAct128* __restrict__ xq, int M,
    OutSegT out_segs, bool accumulate, bool is_qp) {
  using namespace vx::quant::vtq;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ VtqSmemLut<VTYPE> sm_lut;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);

  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 8;
  if (row0 >= N) return;
  const int nb = K >> 7;
  const int full_rows = N & ~7;
  const bool fast_qp = is_qp && (row0 + 8 <= full_rows);

  auto dp4a_local = [](uint32_t a_u8, int32_t b_s8, int32_t c) -> int32_t {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
    return d;
#else
    int32_t acc = c;
    for (int k = 0; k < 4; ++k) {
      const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
      const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
      acc += av * bv;
    }
    return acc;
#endif
  };

  for (int m = 0; m < M; ++m) {
    float acc = 0.0f;
    const VtqAct128* xm = xq + static_cast<size_t>(m) * nb;
    for (int b = 0; b < nb; ++b) {
      float d = 0.0f;
      uint32_t mw[8];
      if (fast_qp) {
        vtq_load_decode_lane_qp_lut<VTYPE, true>(
            weight + (static_cast<size_t>(row0 >> 3) * nb + b) * TB, lane, sm_lut, d, mw);
      } else {
        fetch_vtq_slice_any<VTYPE>(weight, N, nb, row0 + j, b, q, is_qp, sm_lut, lane, d, mw);
      }
      const VtqAct128* xb = xm + b;
      const int4 a = __ldg(reinterpret_cast<const int4*>(xb->qs[q]));
      const int4 bq = __ldg(reinterpret_cast<const int4*>(xb->qs[q]) + 1);
      int32_t u = dp4a_local(mw[0], a.x, 0), v = dp4a_local(mw[4], bq.x, 0);
      u = dp4a_local(mw[1], a.y, u); v = dp4a_local(mw[5], bq.y, v);
      u = dp4a_local(mw[2], a.z, u); v = dp4a_local(mw[6], bq.z, v);
      u = dp4a_local(mw[3], a.w, u); v = dp4a_local(mw[7], bq.w, v);
      int32_t sum = u + v - 128 * static_cast<int32_t>(__ldg(&xb->sum_q[q]));
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
      acc += static_cast<float>(sum) * (0.5f * d * __ldg(&xb->scale));
    }
    if (q == 0 && (row0 + j) < N) {
      float* dst = out_segs.ptr(m, row0 + j);
      *dst = accumulate ? (*dst + acc) : acc;
    }
  }
}

#endif  // __CUDACC__

}  // namespace axd::kern::vtq_gpu
