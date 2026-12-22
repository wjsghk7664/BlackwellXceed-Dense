#pragma once
// Cross-Architecture (`sm_70` / `sm_86` / `sm_120a`) Multi-GPU NVLink P2P, PCIe P2P, & Mapped-Host
// Tensor-Parallel (`world in {2, 3, 4}`) AllReduce & Top-64+LSE Collective Primitives.
//
// Two specialized communication regimes:
//   1. Decode & Speculative Tree Verify (`M <= 32`):
//      - System-Scope Release/Acquire 16-Byte NVLink LL16 (`st.relaxed.sys` payload -> `st.release.sys` seq /
//        `ld.acquire.sys` seq -> `ld.relaxed.sys` payload): packs 6x FP16 (`USE_BF16=true`, 50% traffic) or
//        3x FP32 (`USE_BF16=false`, exact) + 32-bit monotonic `seq` tag per 16B packet.
//      - Fused Single-Kernel `k_tp2_ll16_allreduce_fused_norm_rot128` / `k_tp_ll16_multi_cta_fused_norm_rot128`:
//        executes LL16 AllReduce -> PostNorm -> Residual Update -> Optional BF16 Tap -> Next RMSNorm -> FWHT-128
//        straight through SMEM, with general element-wise `k_tp_ll16_elem_allreduce` fallback for unaligned `D`.
//      - Tear-free 8-byte LL8 P2P (`CTA cap <= 8`) and mapped-host LL8 fallback (`uint2 {val, seq}`) on non-P2P links.
//   2. Bulk Chunked Prefill (`M > 32`):
//      - Row-Scaled FP16 (`2.0006 B/elem`, 10-bit mantissa + full FP32 exponent range) bidirectional NVLink DMA
//        overlapped on a dedicated `comm_stream` with Fused `AddPeer + PostNorm + Res + NextRMSNorm + FWHT`.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "kern/gpu_fitq_sm86.cuh"
#include "multi/collective_policy.h"
#include "multi/exec_topology.h"
#include "spec/topk_lse_policy.h"

namespace axd::kern::tp2 {

inline constexpr int kTp2Slots = 4;
inline constexpr int kTp2MaxLl16Rows = 32;
inline constexpr int kTp2BulkTileRows = 512;
inline constexpr int kTp2MaxFusedSmemDim = 16384;
inline constexpr int kTp2MaxRowCtas = 16;
inline constexpr int kTp2Ll16Fp32PktsPerBlk128 = 43;  // ceil(128 / 3)
inline constexpr int kTp2Ll16Bf16PktsPerBlk128 = 22;  // ceil(128 / 6)
inline constexpr unsigned long long kTp2WaitNs = 20ull * 1000 * 1000 * 1000;

struct alignas(16) Tp2RowBar {
  float partial_p[kTp2MaxRowCtas];
  float partial_n[kTp2MaxRowCtas];
  uint32_t cnt_p;
  uint32_t seq_p;
  float inv_p;
  uint32_t cnt_n;
  uint32_t seq_n;
  float inv_n;
  uint32_t pad[2];
};

__device__ __forceinline__ unsigned long long tp2_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__device__ __forceinline__ void tp2_nanosleep(unsigned int) { asm volatile("" ::: "memory"); }
#else
__device__ __forceinline__ void tp2_nanosleep(unsigned int ns) { __nanosleep(ns); }
#endif

// PTX 6.0+ (sm_70+) system-scope release/acquire primitives for cross-GPU LL16/LL8/TopK64 mailboxes.
// PTX vector ops (.v2/.v4) decompose into unordered element accesses, so payload words are always
// written with `st.relaxed.sys.global.u32` BEFORE publishing the sequence tag with
// `st.release.sys.global.u32`, and receivers spin on `ld.acquire.sys.global.u32(seq)` BEFORE
// reading payload words via `ld.relaxed.sys.global.u32`.
// Ring slot reuse invariant: `kTp2Slots = 4` (>= 2) guarantees that on ordered streams, every peer
// completes kernel `k` (consuming slot `k & 3`) before any rank can pass all-to-all barrier `k + 1`
// and reach kernel `k + 4` reusing the same slot (provided consecutive collectives advance `sync_id`
// and DirectPush producers are paired with their matching `POLL_ONLY=true` consumer).
__device__ __forceinline__ void tp2_st_u32_rlx_sys(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void tp2_st_u32_rel_sys(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  __threadfence_system();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ uint32_t tp2_ld_u32_rlx_sys(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}

__device__ __forceinline__ float tp2_ld_f32_rlx_sys(const float* p) {
  float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#endif
  return v;
}

__device__ __forceinline__ uint32_t tp2_ld_u32_acq_sys(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence_system();
#endif
  return v;
}

__device__ __forceinline__ void tp2_st_u32_rel_gpu(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  __threadfence();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ uint32_t tp2_ld_u32_acq_gpu(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence();
#endif
  return v;
}

__device__ __forceinline__ float tp2_ld_f32_rlx_gpu(const float* p) {
  float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#endif
  return v;
}

__device__ __forceinline__ void tp2_st_f32_rlx_gpu(float* p, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#else
  asm volatile("st.volatile.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#endif
}

__device__ __forceinline__ uint32_t tp2_atomic_add_u32_acq_rel_gpu(uint32_t* p, uint32_t inc) {
  uint32_t old_v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old_v) : "l"(p), "r"(inc) : "memory");
#else
  __threadfence();
  old_v = atomicAdd(p, inc);
  __threadfence();
#endif
  return old_v;
}

__device__ __forceinline__ void tp2_st_u4_rel(uint4* p, uint4 v) {
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
  tp2_st_u32_rlx_sys(u + 0, v.x);
  tp2_st_u32_rlx_sys(u + 1, v.y);
  tp2_st_u32_rlx_sys(u + 2, v.z);
  tp2_st_u32_rel_sys(u + 3, v.w);
}

__device__ __forceinline__ bool tp2_ld_u4_acq_ready(const uint4* p, uint32_t expected_seq, uint4& out) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
  const uint32_t s = tp2_ld_u32_acq_sys(u + 3);
  if (s != expected_seq) return false;
  out.x = tp2_ld_u32_rlx_sys(u + 0);
  out.y = tp2_ld_u32_rlx_sys(u + 1);
  out.z = tp2_ld_u32_rlx_sys(u + 2);
  out.w = s;
  return true;
}

__device__ __forceinline__ void tp2_st_u2_rel(uint2* p, uint2 v) {
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
  tp2_st_u32_rlx_sys(u + 0, v.x);
  tp2_st_u32_rel_sys(u + 1, v.y);
}

__device__ __forceinline__ bool tp2_ld_u2_acq_ready(const uint2* p, uint32_t expected_seq, uint2& out) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
  const uint32_t s = tp2_ld_u32_acq_sys(u + 1);
  if (s != expected_seq) return false;
  out.x = tp2_ld_u32_rlx_sys(u + 0);
  out.y = s;
  return true;
}

__device__ __forceinline__ void tp2_st_u2_rlx_sys(uint2* p, uint2 v) {
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
  tp2_st_u32_rlx_sys(u + 0, v.x);
  tp2_st_u32_rlx_sys(u + 1, v.y);
}

__device__ __forceinline__ uint2 tp2_ld_u2_rlx_sys(const uint2* p) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
  return make_uint2(tp2_ld_u32_rlx_sys(u + 0), tp2_ld_u32_rlx_sys(u + 1));
}

__device__ __forceinline__ uint32_t tp2_make_seq(uint32_t epoch, int sync_id) {
  // Never zero (`sync_id + 1 >= 1` for sync_id in [0, 1022]); supports up to 511 layers x 2 syncs/layer.
  return ((epoch & 0x3FFFFFu) << 10) | static_cast<uint32_t>((sync_id + 1) & 0x3FF);
}

__device__ __forceinline__ uint16_t tp2_f32_to_bf16_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  return ((u & 0x7FFFFFFFu) > 0x7F800000u)
             ? static_cast<uint16_t>((u >> 16) | 0x0040u)
             : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float tp2_bf16_to_f32(uint16_t h) {
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint32_t tp2_pack_bf16x2(float a, float b) {
  return static_cast<uint32_t>(tp2_f32_to_bf16_rne(a)) |
         (static_cast<uint32_t>(tp2_f32_to_bf16_rne(b)) << 16);
}

// Clamped native Volta FP16x2 pack (`10-bit` mantissa = 8x more precise than BF16, zero Inf/NaN overflow!).
__device__ __forceinline__ uint32_t tp2_pack_f16x2_sat(float a, float b) {
  const float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
  const float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
  const __half2 h = __floats2half2_rn(ca, cb);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float2 tp2_unpack_f16x2(uint32_t u) {
  return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

// 128-bit Zero-Fence NVLink LL16 Direct-PUSH AllReduce (2-GPU symmetric, bit-exact IEEE-754 commutative FP32).
// Push-All-Then-Poll-All blasts all packets across NVLink in a single RTT inside a wave-deadlock-free grid.
static __global__ void __launch_bounds__(256) k_tp2_ll16_allreduce_f32(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total,
    uint4* __restrict__ peer_ll16_slot,
    const uint4* __restrict__ my_ll16_slot,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int n_pkts = (total + 2) / 3;
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;

  // Phase 1: Blast all pushes back-to-back at full NVLink line rate.
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const int base = pkt_idx * 3;
    const float v0 = d_buf[base];
    const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
    const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
    const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
    tp2_st_u4_rel(peer_ll16_slot + pkt_idx, pkt);
  }

  // Phase 2: Poll all peer arrivals and write back (or fuse residual add).
  unsigned long long t_end = 0ull;
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const uint4* mp = my_ll16_slot + pkt_idx;
    uint4 rv;
    uint32_t spins = 0;
    while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
      if ((++spins & 16383u) == 0u) {
        if (t_end == 0ull) {
          t_end = tp2_gtime() + kTp2WaitNs;
        } else if (tp2_gtime() > t_end) {
          if (d_timeout_flag) *d_timeout_flag = 1u;
          return;
        }
      }
    }

    const int base = pkt_idx * 3;
    const float a0 = d_buf[base] + __uint_as_float(rv.x);
    const float a1 = (base + 1 < total) ? (d_buf[base + 1] + __uint_as_float(rv.y)) : 0.0f;
    const float a2 = (base + 2 < total) ? (d_buf[base + 2] + __uint_as_float(rv.z)) : 0.0f;

    if (d_res_x_opt != nullptr) {
      d_res_x_opt[base] += a0;
      if (base + 1 < total) d_res_x_opt[base + 1] += a1;
      if (base + 2 < total) d_res_x_opt[base + 2] += a2;
    } else {
      d_buf[base] = a0;
      if (base + 1 < total) d_buf[base + 1] = a1;
      if (base + 2 < total) d_buf[base + 2] = a2;
    }
  }
}

// 128-bit Half-Width NVLink LL16-F16 Direct-PUSH AllReduce (6 x FP16 + 32-bit `seq` per 16B packet = 2x less traffic!).
// Computes `f32(f16(local)) + f32(f16(peer))` via native Volta FP16x2 hardware -> 10-bit precision & 100% Rank0/Rank1 symmetry!
static __global__ void __launch_bounds__(256) k_tp2_ll16_allreduce_bf16(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total,
    uint4* __restrict__ peer_ll16_slot,
    const uint4* __restrict__ my_ll16_slot,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int n_pkts = (total + 5) / 6;
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;

  // Phase 1: Blast all 6x-FP16 packets at full NVLink line rate.
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const int base = pkt_idx * 6;
    const float v0 = d_buf[base];
    const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
    const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
    const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
    const float v4 = (base + 4 < total) ? d_buf[base + 4] : 0.0f;
    const float v5 = (base + 5 < total) ? d_buf[base + 5] : 0.0f;
    const uint4 pkt = make_uint4(
        tp2_pack_f16x2_sat(v0, v1),
        tp2_pack_f16x2_sat(v2, v3),
        tp2_pack_f16x2_sat(v4, v5),
        seq);
    tp2_st_u4_rel(peer_ll16_slot + pkt_idx, pkt);
  }

  // Phase 2: Poll all peer arrivals and write back symmetric `f32(f16(local)) + f32(f16(peer))`.
  unsigned long long t_end = 0ull;
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const uint4* mp = my_ll16_slot + pkt_idx;
    uint4 rv;
    uint32_t spins = 0;
    while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
      if ((++spins & 16383u) == 0u) {
        if (t_end == 0ull) {
          t_end = tp2_gtime() + kTp2WaitNs;
        } else if (tp2_gtime() > t_end) {
          if (d_timeout_flag) *d_timeout_flag = 1u;
          return;
        }
      }
    }

    const int base = pkt_idx * 6;
    const float v0 = d_buf[base];
    const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
    const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
    const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
    const float v4 = (base + 4 < total) ? d_buf[base + 4] : 0.0f;
    const float v5 = (base + 5 < total) ? d_buf[base + 5] : 0.0f;
    const float2 l01 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v0, v1));
    const float2 l23 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v2, v3));
    const float2 l45 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v4, v5));
    const float2 p01 = tp2_unpack_f16x2(rv.x);
    const float2 p23 = tp2_unpack_f16x2(rv.y);
    const float2 p45 = tp2_unpack_f16x2(rv.z);
    const float a0 = l01.x + p01.x;
    const float a1 = l01.y + p01.y;
    const float a2 = l23.x + p23.x;
    const float a3 = l23.y + p23.y;
    const float a4 = l45.x + p45.x;
    const float a5 = l45.y + p45.y;

    if (d_res_x_opt != nullptr) {
      d_res_x_opt[base] += a0;
      if (base + 1 < total) d_res_x_opt[base + 1] += a1;
      if (base + 2 < total) d_res_x_opt[base + 2] += a2;
      if (base + 3 < total) d_res_x_opt[base + 3] += a3;
      if (base + 4 < total) d_res_x_opt[base + 4] += a4;
      if (base + 5 < total) d_res_x_opt[base + 5] += a5;
    } else {
      d_buf[base] = a0;
      if (base + 1 < total) d_buf[base + 1] = a1;
      if (base + 2 < total) d_buf[base + 2] = a2;
      if (base + 3 < total) d_buf[base + 3] = a3;
      if (base + 4 < total) d_buf[base + 4] = a4;
      if (base + 5 < total) d_buf[base + 5] = a5;
    }
  }
}

// MULTI-CTA FUSED Decode/Verify Single-Kernel (`C` CTAs/row, `M * C <= min_clique_sm_count`):
//   - Each CTA owns a disjoint contiguous range `[b0, b1)` of 128-element blocks (`2..6.5 KB` SMEM -> max occupancy!).
//   - `USE_BF16=true`: 6x FP16/pkt (`50%` NVLink traffic, symmetric `f32(f16(a))+f32(f16(b))` bit-exact across both GPUs!).
//   - `USE_BF16=false`: 3x FP32/pkt (100% IEEE-754 FP32 exact!).
//   - Deterministic `Tp2RowBar` reduction with device-scope `atom.acq_rel.gpu` arrival + `st.release.gpu` / `ld.acquire.gpu`
//     broadcast (sums `partial[0..C-1]` in fixed order -> bit-exact across ranks when launched with consensus `C`!).
template <bool USE_BF16>
static __global__ void __launch_bounds__(128) k_tp2_ll16_multi_cta_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C,
    uint4* __restrict__ peer_ll16_slot,
    const uint4* __restrict__ my_ll16_slot,
    Tp2RowBar* __restrict__ d_row_bars,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr int kPktsPerBlk = USE_BF16 ? kTp2Ll16Bf16PktsPerBlk128 : kTp2Ll16Fp32PktsPerBlk128;
  extern __shared__ float s_buf[];  // `(b1 - b0) * 128` floats (typically 2..6.5 KB!)
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const int n_pkts = n_blk * kPktsPerBlk;
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* sub_cta = d_sub + static_cast<size_t>(m) * D + col0;

  // Phase 1A + 1B: Push-All-Then-Poll-All across NVLink using CTA-independent per-128-block
  // packet indexing (P0-3: heterogeneous SM counts NEVER mismatch packet addresses!).
  float sq_p = 0.0f;
  if constexpr (USE_BF16) {
    unsigned long long t_end = 0ull;
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 6;
      const int loc = (bl_loc << 7) + in_blk;
      const float v0 = sub_cta[loc];
      const float v1 = (in_blk + 1 < 128) ? sub_cta[loc + 1] : 0.0f;
      const float v2 = (in_blk + 2 < 128) ? sub_cta[loc + 2] : 0.0f;
      const float v3 = (in_blk + 3 < 128) ? sub_cta[loc + 3] : 0.0f;
      const float v4 = (in_blk + 4 < 128) ? sub_cta[loc + 4] : 0.0f;
      const float v5 = (in_blk + 5 < 128) ? sub_cta[loc + 5] : 0.0f;
      const uint32_t q01 = tp2_pack_f16x2_sat(v0, v1);
      const uint32_t q23 = tp2_pack_f16x2_sat(v2, v3);
      const uint32_t q45 = tp2_pack_f16x2_sat(v4, v5);
      const float2 f01 = tp2_unpack_f16x2(q01);
      const float2 f23 = tp2_unpack_f16x2(q23);
      const float2 f45 = tp2_unpack_f16x2(q45);
      s_buf[loc] = f01.x;
      if (in_blk + 1 < 128) s_buf[loc + 1] = f01.y;
      if (in_blk + 2 < 128) s_buf[loc + 2] = f23.x;
      if (in_blk + 3 < 128) s_buf[loc + 3] = f23.y;
      if (in_blk + 4 < 128) s_buf[loc + 4] = f45.x;
      if (in_blk + 5 < 128) s_buf[loc + 5] = f45.y;
      tp2_st_u4_rel(peer_ll16_slot + pkt_base + p, make_uint4(q01, q23, q45, seq));
    }
    for (int p = tid; p < n_pkts; p += kThreads) {
      const uint4* mp = my_ll16_slot + pkt_base + p;
      uint4 rv;
      uint32_t spins = 0;
      while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
        if ((++spins & 16383u) == 0u) {
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) *d_timeout_flag = 1u;
            return;
          }
        }
      }
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 6;
      const int loc = (bl_loc << 7) + in_blk;
      const float2 p01 = tp2_unpack_f16x2(rv.x);
      const float2 p23 = tp2_unpack_f16x2(rv.y);
      const float2 p45 = tp2_unpack_f16x2(rv.z);
      const float a0 = __fadd_rn(s_buf[loc], p01.x);
      s_buf[loc] = a0;
      if (post_w) sq_p += a0 * a0;
      if (in_blk + 1 < 128) {
        const float a1 = __fadd_rn(s_buf[loc + 1], p01.y);
        s_buf[loc + 1] = a1;
        if (post_w) sq_p += a1 * a1;
      }
      if (in_blk + 2 < 128) {
        const float a2 = __fadd_rn(s_buf[loc + 2], p23.x);
        s_buf[loc + 2] = a2;
        if (post_w) sq_p += a2 * a2;
      }
      if (in_blk + 3 < 128) {
        const float a3 = __fadd_rn(s_buf[loc + 3], p23.y);
        s_buf[loc + 3] = a3;
        if (post_w) sq_p += a3 * a3;
      }
      if (in_blk + 4 < 128) {
        const float a4 = __fadd_rn(s_buf[loc + 4], p45.x);
        s_buf[loc + 4] = a4;
        if (post_w) sq_p += a4 * a4;
      }
      if (in_blk + 5 < 128) {
        const float a5 = __fadd_rn(s_buf[loc + 5], p45.y);
        s_buf[loc + 5] = a5;
        if (post_w) sq_p += a5 * a5;
      }
    }
  } else {
    unsigned long long t_end = 0ull;
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 3;
      const int loc = (bl_loc << 7) + in_blk;
      const float v0 = sub_cta[loc];
      const float v1 = (in_blk + 1 < 128) ? sub_cta[loc + 1] : 0.0f;
      const float v2 = (in_blk + 2 < 128) ? sub_cta[loc + 2] : 0.0f;
      s_buf[loc] = v0;
      if (in_blk + 1 < 128) s_buf[loc + 1] = v1;
      if (in_blk + 2 < 128) s_buf[loc + 2] = v2;
      tp2_st_u4_rel(peer_ll16_slot + pkt_base + p,
                    make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq));
    }
    for (int p = tid; p < n_pkts; p += kThreads) {
      const uint4* mp = my_ll16_slot + pkt_base + p;
      uint4 rv;
      uint32_t spins = 0;
      while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
        if ((++spins & 16383u) == 0u) {
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) *d_timeout_flag = 1u;
            return;
          }
        }
      }
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 3;
      const int loc = (bl_loc << 7) + in_blk;
      const float a0 = __fadd_rn(s_buf[loc], __uint_as_float(rv.x));
      s_buf[loc] = a0;
      if (post_w) sq_p += a0 * a0;
      if (in_blk + 1 < 128) {
        const float a1 = __fadd_rn(s_buf[loc + 1], __uint_as_float(rv.y));
        s_buf[loc + 1] = a1;
        if (post_w) sq_p += a1 * a1;
      }
      if (in_blk + 2 < 128) {
        const float a2 = __fadd_rn(s_buf[loc + 2], __uint_as_float(rv.z));
        s_buf[loc + 2] = a2;
        if (post_w) sq_p += a2 * a2;
      }
    }
  }

  Tp2RowBar& bar = d_row_bars[m];
  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      if (C == 1) {
        s_inv_post = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        tp2_st_f32_rlx_gpu(&bar.partial_p[cta_id], cta_tot);
        const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          tp2_st_u32_rel_gpu(&bar.seq_p, seq);
          s_inv_post = ip;
        } else {
          unsigned long long t_end = 0ull;
          uint32_t spins = 0;
          while (tp2_ld_u32_acq_gpu(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) *d_timeout_flag = 1u;
                break;
              }
            }
          }
          s_inv_post = tp2_ld_f32_rlx_gpu(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    inv_post = s_inv_post;
  } else {
    __syncthreads();
  }

  // Phase 2: Coalesced float4 Residual Update + BF16 Tap + local `sq_n` on `[col0, col0 + elems_cta)`.
  float4* r4 = reinterpret_cast<float4*>(d_res + static_cast<size_t>(m) * D + col0);
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int e4 = elems_cta >> 2;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D + col0)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w + col0);
    for (int i = tid; i < e4; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  } else {
    for (int i = tid; i < e4; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    if (C == 1) {
      s_inv_next = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      tp2_st_f32_rlx_gpu(&bar.partial_n[cta_id], cta_tot);
      const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        tp2_st_u32_rel_gpu(&bar.seq_n, seq);
        s_inv_next = in_v;
      } else {
        unsigned long long t_end = 0ull;
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_gpu(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) *d_timeout_flag = 1u;
              break;
            }
          }
        }
        s_inv_next = tp2_ld_f32_rlx_gpu(&bar.inv_n);
      }
    }
  }
  __syncthreads();

  // Phase 3: Apply `next_w` + In-Register FWHT-128/2x64 for blocks `[b0, b1)` straight from SMEM!
  const float inv_next = s_inv_next;
  for (int bl = warp; bl < n_blk; bl += kWarps) {
    const int loc_base = bl * 128 + lane * 4;
    const int glob_b = b0 + bl;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + loc_base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + col0 + loc_base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, glob_b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// FUSED Decode/Verify Single-Kernel:
//   NVLink LL16 Push-All/Poll-All -> PostNorm (optional) -> Residual Update `d_res` (+ `layer_scalar`)
//   -> Optional BF16 Target Tap Capture -> Next Sublayer RMSNorm + In-Register FWHT-128/2x64 Rotation!
// Grid = `M` CTAs (`M <= 32 <= sm_count` -> 100% simultaneous residency, wave-deadlock-free).
// Zero writes to `d_sub`, zero second HBM2 reads of `d_sub` or `d_res` (`s_buf[D]` stays 100% in Volta SMEM!).
template <int THREADS>
static __global__ void __launch_bounds__(THREADS, 2) k_tp2_ll16_allreduce_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D,
    uint4* __restrict__ peer_ll16_slot,
    const uint4* __restrict__ my_ll16_slot,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kWarps = THREADS / 32;
  extern __shared__ float s_buf[];  // D + 4 floats
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int n_pkts_row = (D + 2) / 3;
  const size_t pkt_base = static_cast<size_t>(m) * static_cast<size_t>(n_pkts_row);
  uint4* const peer_row = peer_ll16_slot + pkt_base;
  const uint4* const my_row = my_ll16_slot + pkt_base;
  const float* sub_m = d_sub + static_cast<size_t>(m) * D;

  // Phase 1A: Stage local partial in SMEM & blast ALL LL16 pushes for row `m` without waiting.
  for (int pkt_loc = tid; pkt_loc < n_pkts_row; pkt_loc += THREADS) {
    const int base = pkt_loc * 3;
    const float v0 = sub_m[base];
    const float v1 = (base + 1 < D) ? sub_m[base + 1] : 0.0f;
    const float v2 = (base + 2 < D) ? sub_m[base + 2] : 0.0f;
    s_buf[base] = v0;
    if (base + 1 < D) s_buf[base + 1] = v1;
    if (base + 2 < D) s_buf[base + 2] = v2;
    const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
    tp2_st_u4_rel(peer_row + pkt_loc, pkt);
  }

  // Phase 1B: Poll ALL peer packets, sum into SMEM `s_buf`, and accumulate PostNorm `sq_p`.
  float sq_p = 0.0f;
  unsigned long long t_end = 0ull;
  for (int pkt_loc = tid; pkt_loc < n_pkts_row; pkt_loc += THREADS) {
    const uint4* mp = my_row + pkt_loc;
    uint4 rv;
    uint32_t spins = 0;
    while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
      if ((++spins & 16383u) == 0u) {
        if (t_end == 0ull) {
          t_end = tp2_gtime() + kTp2WaitNs;
        } else if (tp2_gtime() > t_end) {
          if (d_timeout_flag) *d_timeout_flag = 1u;
          return;
        }
      }
    }
    const int base = pkt_loc * 3;
    const float a0 = __fadd_rn(s_buf[base], __uint_as_float(rv.x));
    s_buf[base] = a0;
    if (post_w) sq_p += a0 * a0;
    if (base + 1 < D) {
      const float a1 = __fadd_rn(s_buf[base + 1], __uint_as_float(rv.y));
      s_buf[base + 1] = a1;
      if (post_w) sq_p += a1 * a1;
    }
    if (base + 2 < D) {
      const float a2 = __fadd_rn(s_buf[base + 2], __uint_as_float(rv.z));
      s_buf[base + 2] = a2;
      if (post_w) sq_p += a2 * a2;
    }
  }

  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < kWarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_inv_post = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = s_inv_post;
  } else {
    __syncthreads();
  }

  // Phase 2: Coalesced float4 Residual Update `d_res` + overwrite SMEM `s_buf` + optional BF16 tap + `sq_n`.
  float* res_m = d_res + static_cast<size_t>(m) * D;
  float4* r4 = reinterpret_cast<float4*>(res_m);
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int D4 = D >> 2;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < D4; i += THREADS) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        const uint32_t lo = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x0)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x2)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x3)) << 16);
        tap_u2[i] = make_uint2(lo, hi);
      }
    }
  } else {
    for (int i = tid; i < D4; i += THREADS) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        const uint32_t lo = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x0)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x2)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x3)) << 16);
        tap_u2[i] = make_uint2(lo, hi);
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < kWarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_inv_next = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  // Phase 3: Read SMEM `s_buf` (ZERO HBM2 read!) -> apply `next_w` + FWHT-128/2x64 -> `x_rot_f16` / `xq`!
  const float inv_next = s_inv_next;
  const int nb = D >> 7;
  for (int b = warp; b < nb; b += kWarps) {
    const int base = b * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// 64-bit Mapped-Host LL8 AllReduce fallback (for PCIe-only GPUs or `--tp-link host` ablation).
static __global__ void __launch_bounds__(256) k_tp2_ll8_host_allreduce_f32(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total,
    uint2* __restrict__ my_tx_slot,
    const uint2* __restrict__ peer_rx_slot,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;

  for (int idx = tid_g; idx < total; idx += grid_stride) {
    tp2_st_u2_rel(my_tx_slot + idx, make_uint2(__float_as_uint(d_buf[idx]), seq));
  }

  unsigned long long t_end = 0ull;
  for (int idx = tid_g; idx < total; idx += grid_stride) {
    const uint2* mp = peer_rx_slot + idx;
    uint2 rv;
    uint32_t spins = 0;
    while (!tp2_ld_u2_acq_ready(mp, seq, rv)) {
      tp2_nanosleep(32);
      if ((++spins & 16383u) == 0u) {
        if (t_end == 0ull) {
          t_end = tp2_gtime() + kTp2WaitNs;
        } else if (tp2_gtime() > t_end) {
          if (d_timeout_flag) *d_timeout_flag = 1u;
          return;
        }
      }
    }
    const float sum = d_buf[idx] + __uint_as_float(rv.x);
    if (d_res_x_opt != nullptr) {
      d_res_x_opt[idx] += sum;
    } else {
      d_buf[idx] = sum;
    }
  }
}

// Row-Scaled FP16 Bulk Prefill Pack (`[n_rows x D]` `__half` + `[n_rows]` `float` scales = 50% NVLink traffic!).
// Ordinary rows (`1e-2 <= amax <= 32768`) use `scale = 1.0f` for zero multiplicative rounding loss;
// extreme magnitudes auto-scale to `amax / 60000` for full FP32 exponent range (overflow-proof!).
static __global__ void __launch_bounds__(256) k_tp2_pack_row_fp16(
    const float* __restrict__ src_f32,
    int n_rows, int D,
    __half* __restrict__ dst_h16,
    float* __restrict__ dst_scales) {
  __shared__ float s_max[8];
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;
  const float4* src4 = reinterpret_cast<const float4*>(src_f32 + static_cast<size_t>(r) * D);

  float amax = 0.0f;
  for (int i = tid; i < D4; i += 256) {
    const float4 v = __ldg(src4 + i);
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float mx = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
    if (lane == 0) {
      const float sc = (mx > 32768.0f || (mx > 0.0f && mx < 1e-2f)) ? (mx * (1.0f / 60000.0f)) : 1.0f;
      s_max[0] = sc;
      dst_scales[r] = sc;
    }
  }
  __syncthreads();

  const float inv_sc = (s_max[0] == 1.0f) ? 1.0f : (1.0f / s_max[0]);
  uint2* dst2 = reinterpret_cast<uint2*>(dst_h16 + static_cast<size_t>(r) * D);
  if (inv_sc == 1.0f) {
    for (int i = tid; i < D4; i += 256) {
      const float4 v = __ldg(src4 + i);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 v = __ldg(src4 + i);
      const __half2 h0 = __floats2half2_rn(v.x * inv_sc, v.y * inv_sc);
      const __half2 h1 = __floats2half2_rn(v.z * inv_sc, v.w * inv_sc);
      dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
}

// FUSED Bulk Prefill Tile Consumer:
//   Unpack Local & Peer symmetrically (both Row-Scaled FP16 or both FP32 -> bit-exact across Rank 0 & Rank 1!)
//   -> PostNorm -> Residual Update `d_res` -> Optional BF16 Target Tap Capture -> Next Sublayer RMSNorm + FWHT!
// Runs overlapped on `compute_stream` while `comm_stream` pushes tile `t+1` over NVLink!
template <bool PEER_FP16>
static __global__ void __launch_bounds__(256) k_tp2_bulk_add_fused_norm_rot128(
    const void* __restrict__ d_local_tile,
    const float* __restrict__ d_local_scales,
    const void* __restrict__ d_peer_tile,
    const float* __restrict__ d_peer_scales,
    float* __restrict__ d_res_tile,
    int row0_global,
    int D,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  extern __shared__ float s_buf[];  // D floats
  __shared__ float warp_sums[8];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;

  const int m_loc = static_cast<int>(blockIdx.x);
  const int m_glob = row0_global + m_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;

  float4* s4 = reinterpret_cast<float4*>(s_buf);

  float sq_p = 0.0f;
  if constexpr (PEER_FP16) {
    // Symmetric Row-Scaled FP16 dequant + commutative FP32 add:
    //   `__fmul_rn(f_local, lsc) + __fmul_rn(f_peer, psc)` is strictly bit-identical on Rank 0 & Rank 1!
    const float lsc = d_local_scales[m_loc];
    const float psc = d_peer_scales[m_loc];
    const uint2* l2 = reinterpret_cast<const uint2*>(
        static_cast<const __half*>(d_local_tile) + static_cast<size_t>(m_loc) * D);
    const uint2* p2 = reinterpret_cast<const uint2*>(
        static_cast<const __half*>(d_peer_tile) + static_cast<size_t>(m_loc) * D);
    for (int i = tid; i < D4; i += 256) {
      const uint2 lu = __ldg(l2 + i);
      const uint2 pu = __ldg(p2 + i);
      const float2 lf0 = __half22float2(*reinterpret_cast<const __half2*>(&lu.x));
      const float2 lf1 = __half22float2(*reinterpret_cast<const __half2*>(&lu.y));
      const float2 pf0 = __half22float2(*reinterpret_cast<const __half2*>(&pu.x));
      const float2 pf1 = __half22float2(*reinterpret_cast<const __half2*>(&pu.y));
      const float a0 = __fadd_rn(__fmul_rn(lf0.x, lsc), __fmul_rn(pf0.x, psc));
      const float a1 = __fadd_rn(__fmul_rn(lf0.y, lsc), __fmul_rn(pf0.y, psc));
      const float a2 = __fadd_rn(__fmul_rn(lf1.x, lsc), __fmul_rn(pf1.x, psc));
      const float a3 = __fadd_rn(__fmul_rn(lf1.y, lsc), __fmul_rn(pf1.y, psc));
      s4[i] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  } else {
    (void)d_local_scales;
    (void)d_peer_scales;
    const float4* sub4 = reinterpret_cast<const float4*>(
        static_cast<const float*>(d_local_tile) + static_cast<size_t>(m_loc) * D);
    const float4* p4 = reinterpret_cast<const float4*>(
        static_cast<const float*>(d_peer_tile) + static_cast<size_t>(m_loc) * D);
    for (int i = tid; i < D4; i += 256) {
      const float4 lv = __ldg(sub4 + i);
      const float4 pv = __ldg(p4 + i);
      const float a0 = __fadd_rn(lv.x, pv.x);
      const float a1 = __fadd_rn(lv.y, pv.y);
      const float a2 = __fadd_rn(lv.z, pv.z);
      const float a3 = __fadd_rn(lv.w, pv.w);
      s4[i] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  }

  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_inv_post = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = s_inv_post;
  }

  float4* r4 = reinterpret_cast<float4*>(d_res_tile + static_cast<size_t>(m_loc) * D);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m_glob) * num_taps + tap_slot) * D)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        const uint32_t lo = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x0)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x2)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x3)) << 16);
        tap_u2[i] = make_uint2(lo, hi);
      }
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        const uint32_t lo = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x0)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x2)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x3)) << 16);
        tap_u2[i] = make_uint2(lo, hi);
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_inv_next = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  const float inv_next = s_inv_next;
  const int nb = D >> 7;
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m_glob, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// Coalesced float4 elementwise sum for Bulk Prefill P2P AllReduce fallback (`M > 32`).
// Explicitly evaluates `__fadd_rn(r, __fadd_rn(a, b))` so both ranks produce bit-identical FP32 sums (P0-2).
static __global__ void __launch_bounds__(256) k_tp2_vec_add_f32(
    float* __restrict__ d_local,
    const float* __restrict__ d_peer,
    float* __restrict__ d_res_x_opt,
    int total) {
  const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * 256;
  if ((total & 3) == 0) {
    const int n4 = total >> 2;
    float4* l4 = reinterpret_cast<float4*>(d_local);
    const float4* p4 = reinterpret_cast<const float4*>(d_peer);
    if (d_res_x_opt != nullptr) {
      float4* r4 = reinterpret_cast<float4*>(d_res_x_opt);
      for (int i = tid; i < n4; i += stride) {
        const float4 a = l4[i];
        const float4 b = __ldg(p4 + i);
        const float4 r = r4[i];
        r4[i] = make_float4(__fadd_rn(r.x, __fadd_rn(a.x, b.x)),
                            __fadd_rn(r.y, __fadd_rn(a.y, b.y)),
                            __fadd_rn(r.z, __fadd_rn(a.z, b.z)),
                            __fadd_rn(r.w, __fadd_rn(a.w, b.w)));
      }
    } else {
      for (int i = tid; i < n4; i += stride) {
        const float4 a = l4[i];
        const float4 b = __ldg(p4 + i);
        l4[i] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                            __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
      }
    }
    return;
  }
  if (d_res_x_opt != nullptr) {
    for (int i = tid; i < total; i += stride) {
      d_res_x_opt[i] = __fadd_rn(d_res_x_opt[i], __fadd_rn(d_local[i], d_peer[i]));
    }
  } else {
    for (int i = tid; i < total; i += stride) {
      d_local[i] = __fadd_rn(d_local[i], d_peer[i]);
    }
  }
}

inline int tp2_current_device_slot() {
  int dev = 0;
  (void)cudaGetDevice(&dev);
  return (dev >= 0 && dev < 32) ? dev : 0;
}

inline void ensure_tp2_fused_smem_attr(size_t smem_bytes) {
  static std::atomic<uint32_t> attr_mask{0};
  const uint32_t dev_bit = 1u << tp2_current_device_slot();
  if ((attr_mask.load(std::memory_order_acquire) & dev_bit) == 0u) {
    const int max_s = static_cast<int>(std::max<size_t>(smem_bytes, (kTp2MaxFusedSmemDim + 4) * sizeof(float)));
    (void)cudaFuncSetAttribute(k_tp2_ll16_allreduce_fused_norm_rot128<256>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_ll16_allreduce_fused_norm_rot128<512>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_ll16_multi_cta_fused_norm_rot128<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_ll16_multi_cta_fused_norm_rot128<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_bulk_add_fused_norm_rot128<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_bulk_add_fused_norm_rot128<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (max_s > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_tp2_ll16_allreduce_fused_norm_rot128<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_ll16_allreduce_fused_norm_rot128<512>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_ll16_multi_cta_fused_norm_rot128<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_ll16_multi_cta_fused_norm_rot128<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_bulk_add_fused_norm_rot128<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_bulk_add_fused_norm_rot128<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
    }
    attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
}

inline void launch_tp2_ll16_allreduce(cudaStream_t stream,
                                      float* d_buf,
                                      float* d_res_x_opt,
                                      int total,
                                      uint4* peer_ll16_base,
                                      const uint4* my_ll16_base,
                                      size_t slot_stride_u4,
                                      const uint32_t* d_epoch_ptr,
                                      int sync_id,
                                      int sm_count,
                                      uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int slot = sync_id & (kTp2Slots - 1);
  const int n_pkts = (total + 2) / 3;
  const int needed = (n_pkts + 255) / 256;
  const int grid = std::max(1, std::min(needed, std::max(1, sm_count)));
  k_tp2_ll16_allreduce_f32<<<grid, 256, 0, stream>>>(
      d_buf, d_res_x_opt, total,
      peer_ll16_base + static_cast<size_t>(slot) * slot_stride_u4,
      my_ll16_base + static_cast<size_t>(slot) * slot_stride_u4,
      d_epoch_ptr, sync_id, d_timeout_flag);
}

inline void launch_tp2_ll16_allreduce_bf16(cudaStream_t stream,
                                           float* d_buf,
                                           float* d_res_x_opt,
                                           int total,
                                           uint4* peer_ll16_base,
                                           const uint4* my_ll16_base,
                                           size_t slot_stride_u4,
                                           const uint32_t* d_epoch_ptr,
                                           int sync_id,
                                           int sm_count,
                                           uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int slot = sync_id & (kTp2Slots - 1);
  const int n_pkts = (total + 5) / 6;
  const int needed = (n_pkts + 255) / 256;
  const int grid = std::max(1, std::min(needed, std::max(1, sm_count)));
  k_tp2_ll16_allreduce_bf16<<<grid, 256, 0, stream>>>(
      d_buf, d_res_x_opt, total,
      peer_ll16_base + static_cast<size_t>(slot) * slot_stride_u4,
      my_ll16_base + static_cast<size_t>(slot) * slot_stride_u4,
      d_epoch_ptr, sync_id, d_timeout_flag);
}

// Legacy TP=2 Multi-CTA Fused LL16 Launcher (`D % 128 == 0` required; use `launch_tp_collective_fused` for unaligned `D`).
// `min_clique_sm_count` MUST be the rank-consensus clique minimum SM count (`topo.effective_collective_sm_count()`),
// or pass `explicit_row_ctas > 0` from `plan_dense_collective().row_ctas`, so heterogeneous-SM cliques always execute
// with identical CTA count `C` and bit-identical FP32 RMSNorm reduction order across ranks.
inline void launch_tp2_ll16_multi_cta_fused_norm_rot128(
    cudaStream_t stream, bool use_bf16,
    const float* d_sub, float* d_res,
    int M, int D, int min_clique_sm_count,
    uint4* peer_ll16_base, const uint4* my_ll16_base, size_t slot_stride_u4,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0,
    int explicit_row_ctas = 0) {
  if (M <= 0 || D <= 0) return;
  if ((D & 127) != 0 || D > kTp2MaxFusedSmemDim) {
    throw std::invalid_argument(
        "launch_tp2_ll16_multi_cta_fused_norm_rot128 requires D % 128 == 0 and D <= 16384; "
        "use launch_tp_collective_fused for unaligned/oversized D");
  }
  const int nb = D >> 7;
  axd::multi::ExecTopologyDesc cons_topo{};
  cons_topo.world = 2;
  cons_topo.link_kind = axd::multi::CommLinkKind::NvLinkMesh;
  cons_topo.sm_count = std::max(1, min_clique_sm_count);
  cons_topo.min_clique_sm_count = std::max(1, min_clique_sm_count);
  const int planned_c = (explicit_row_ctas > 0)
                            ? explicit_row_ctas
                            : axd::multi::compute_multi_cta_per_row(cons_topo, M, D);
  const int C = std::clamp(planned_c, 1, std::min(kTp2MaxRowCtas, std::max(1, nb)));
  const int max_blks_cta = (nb + C - 1) / C;
  const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
  if (smem_bytes > 48 * 1024) ensure_tp2_fused_smem_attr(smem_bytes);
  const int slot = sync_id & (kTp2Slots - 1);
  uint4* p_slot = peer_ll16_base + static_cast<size_t>(slot) * slot_stride_u4;
  const uint4* m_slot = my_ll16_base + static_cast<size_t>(slot) * slot_stride_u4;
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  if (use_bf16) {
    k_tp2_ll16_multi_cta_fused_norm_rot128<true><<<grid, 128, smem_bytes, stream>>>(
        d_sub, d_res, D, C, p_slot, m_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tp2_ll16_multi_cta_fused_norm_rot128<false><<<grid, 128, smem_bytes, stream>>>(
        d_sub, d_res, D, C, p_slot, m_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tp2_ll16_allreduce_fused_norm_rot128(
    cudaStream_t stream,
    const float* d_sub, float* d_res,
    int M, int D,
    uint4* peer_ll16_base, const uint4* my_ll16_base, size_t slot_stride_u4,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (M <= 0 || D <= 0) return;
  const size_t smem_bytes = static_cast<size_t>(D + 4) * sizeof(float);
  ensure_tp2_fused_smem_attr(smem_bytes);
  const int slot = sync_id & (kTp2Slots - 1);
  uint4* p_slot = peer_ll16_base + static_cast<size_t>(slot) * slot_stride_u4;
  const uint4* m_slot = my_ll16_base + static_cast<size_t>(slot) * slot_stride_u4;
  if (M <= 4) {
    k_tp2_ll16_allreduce_fused_norm_rot128<512><<<static_cast<unsigned>(M), 512, smem_bytes, stream>>>(
        d_sub, d_res, D, p_slot, m_slot, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tp2_ll16_allreduce_fused_norm_rot128<256><<<static_cast<unsigned>(M), 256, smem_bytes, stream>>>(
        d_sub, d_res, D, p_slot, m_slot, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tp2_pack_row_fp16(cudaStream_t stream, const float* d_src, int n_rows, int D,
                                     __half* d_dst_h16, float* d_dst_scales) {
  if (n_rows <= 0 || D <= 0) return;
  k_tp2_pack_row_fp16<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(d_src, n_rows, D, d_dst_h16, d_dst_scales);
}

inline void launch_tp2_bulk_add_fused_norm_rot128(
    cudaStream_t stream, bool peer_fp16,
    const void* d_local_tile, const float* d_local_scales,
    const void* d_peer_tile, const float* d_peer_scales,
    float* d_res_tile, int row0_global, int n_rows, int D,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (n_rows <= 0 || D <= 0) return;
  const size_t smem_bytes = static_cast<size_t>(D) * sizeof(float);
  ensure_tp2_fused_smem_attr(smem_bytes);
  if (peer_fp16) {
    k_tp2_bulk_add_fused_norm_rot128<true><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
        d_local_tile, d_local_scales, d_peer_tile, d_peer_scales, d_res_tile, row0_global, D,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tp2_bulk_add_fused_norm_rot128<false><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
        d_local_tile, nullptr, d_peer_tile, nullptr, d_res_tile, row0_global, D,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tp2_ll8_host_allreduce(cudaStream_t stream,
                                          float* d_buf,
                                          float* d_res_x_opt,
                                          int total,
                                          uint2* host_ll8_dev_ptr,
                                          size_t slot_stride_u2,
                                          int rank,
                                          const uint32_t* d_epoch_ptr,
                                          int sync_id,
                                          int sm_count,
                                          uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int slot = sync_id & (kTp2Slots - 1);
  const int peer = 1 - rank;
  uint2* my_tx = host_ll8_dev_ptr + (static_cast<size_t>(slot) * 2 + static_cast<size_t>(rank)) * slot_stride_u2;
  const uint2* peer_rx = host_ll8_dev_ptr + (static_cast<size_t>(slot) * 2 + static_cast<size_t>(peer)) * slot_stride_u2;
  const int needed = (total + 255) / 256;
  const int grid = std::max(1, std::min(needed, std::max(1, sm_count)));
  k_tp2_ll8_host_allreduce_f32<<<grid, 256, 0, stream>>>(
      d_buf, d_res_x_opt, total, my_tx, peer_rx, d_epoch_ptr, sync_id, d_timeout_flag);
}

inline void launch_tp2_vec_add_f32(cudaStream_t stream,
                                   float* d_local,
                                   const float* d_peer,
                                   float* d_res_x_opt,
                                   int total) {
  if (total <= 0) return;
  const int n_work = ((total & 3) == 0) ? (total >> 2) : total;
  const int grid = std::min(512, std::max(1, (n_work + 255) / 256));
  k_tp2_vec_add_f32<<<grid, 256, 0, stream>>>(d_local, d_peer, d_res_x_opt, total);
}

// ============================================================================================================
// Wave 3B (Pillar 2 & Pillar 3C): Generalized Multi-GPU (world in {2, 3, 4}) Topology-Adaptive Collectives
//   - NvLinkMesh: 16B LL16-F16/FP32 Multi-CTA Fused Norm+Rot128 + DirectPush Epilogue + Poll-Only Consumer
//   - PcieP2P:    Tear-free 8B uint2 LL8 AllReduce with CTA cap (<= 8 CTAs, zero root-complex thrash)
//   - HostMailbox: Generalized world in {2, 3, 4} mapped-host LL8 ring with __nanosleep(32)
//   - Pillar 3C:  Bounded Top-64 + Exact FP64 Online LSE Shard Push & Merge (~528 B/row vs 15.9 MB gather)
// ============================================================================================================
inline constexpr int kTpMaxWorld = 4;
inline constexpr int kTpMaxPeers = 3;

struct TpPeerPtrs4 {
  uint4* peer_ll16[kTpMaxPeers] = {nullptr, nullptr, nullptr};
  const uint4* my_ll16[kTpMaxPeers] = {nullptr, nullptr, nullptr};
  uint2* peer_ll8[kTpMaxPeers] = {nullptr, nullptr, nullptr};
  const uint2* my_ll8[kTpMaxPeers] = {nullptr, nullptr, nullptr};
  // Dedicated Top-64+LSE shard mailboxes (MUST be physically disjoint from `peer_ll8`/`my_ll8`
  // so Top-64 token IDs stored in `uint2.y` can never alias LL8 sequence tags!).
  uint2* peer_topk64[kTpMaxPeers] = {nullptr, nullptr, nullptr};
  const uint2* my_topk64[kTpMaxPeers] = {nullptr, nullptr, nullptr};
};

__device__ __forceinline__ bool tp_cand_better(float sa, int32_t ia, float sb, int32_t ib) {
  if (ia == 0x7FFFFFFF) return false;
  if (ib == 0x7FFFFFFF) return true;
  return (sa > sb) || (sa == sb && ia < ib);
}

// DirectPush LL16 Epilogue (world in {2, 3, 4}): blasts row-parallel GEMV/proj partials directly into
// peer LL16 inboxes using CTA-independent per-128-block packet indexing (safe across heterogeneous SM counts).
template <bool USE_BF16, int N_PEERS>
static __global__ void __launch_bounds__(128) k_tp_direct_push_ll16_epilogue(
    const float* __restrict__ d_sub,
    int D, int C,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id) {
  constexpr int kThreads = 128;
  constexpr int kPktsPerBlk = USE_BF16 ? kTp2Ll16Bf16PktsPerBlk128 : kTp2Ll16Fp32PktsPerBlk128;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  const int col0 = b0 << 7;
  const int n_pkts = n_blk * kPktsPerBlk;
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* sub_cta = d_sub + static_cast<size_t>(m) * D + col0;

  if constexpr (USE_BF16) {
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 6;
      const int loc = (bl_loc << 7) + in_blk;
      const float v0 = sub_cta[loc];
      const float v1 = (in_blk + 1 < 128) ? sub_cta[loc + 1] : 0.0f;
      const float v2 = (in_blk + 2 < 128) ? sub_cta[loc + 2] : 0.0f;
      const float v3 = (in_blk + 3 < 128) ? sub_cta[loc + 3] : 0.0f;
      const float v4 = (in_blk + 4 < 128) ? sub_cta[loc + 4] : 0.0f;
      const float v5 = (in_blk + 5 < 128) ? sub_cta[loc + 5] : 0.0f;
      const uint4 pkt = make_uint4(
          tp2_pack_f16x2_sat(v0, v1),
          tp2_pack_f16x2_sat(v2, v3),
          tp2_pack_f16x2_sat(v4, v5),
          seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u4_rel(peers.peer_ll16[peer] + pkt_base + p, pkt);
      }
    }
  } else {
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 3;
      const int loc = (bl_loc << 7) + in_blk;
      const float v0 = sub_cta[loc];
      const float v1 = (in_blk + 1 < 128) ? sub_cta[loc + 1] : 0.0f;
      const float v2 = (in_blk + 2 < 128) ? sub_cta[loc + 2] : 0.0f;
      const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u4_rel(peers.peer_ll16[peer] + pkt_base + p, pkt);
      }
    }
  }
}

// Generalized Multi-CTA Fused LL16 AllReduce + PostNorm + Residual + Tap + NextNorm + FWHT-128/2x64
// for world in {2, 3, 4} (`N_PEERS in {1, 2, 3}`) with optional `POLL_ONLY` (paired with DirectPush epilogue).
// Uses CTA-independent per-128-block packet indexing (P1-10) and canonical global rank reduction order (P1-11).
template <bool USE_BF16, int N_PEERS, bool POLL_ONLY = false>
static __global__ void __launch_bounds__(128, 4) k_tp_ll16_multi_cta_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C, int my_rank,
    TpPeerPtrs4 peers,
    Tp2RowBar* __restrict__ d_row_bars,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr int kPktsPerBlk = USE_BF16 ? kTp2Ll16Bf16PktsPerBlk128 : kTp2Ll16Fp32PktsPerBlk128;
  extern __shared__ float s_buf[];
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const int n_pkts = n_blk * kPktsPerBlk;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* sub_cta = d_sub + static_cast<size_t>(m) * D + col0;

  float sq_p = 0.0f;
  if constexpr (USE_BF16) {
    unsigned long long t_end = 0ull;
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 6;
      const int loc = (bl_loc << 7) + in_blk;
      const float v0 = sub_cta[loc];
      const float v1 = (in_blk + 1 < 128) ? sub_cta[loc + 1] : 0.0f;
      const float v2 = (in_blk + 2 < 128) ? sub_cta[loc + 2] : 0.0f;
      const float v3 = (in_blk + 3 < 128) ? sub_cta[loc + 3] : 0.0f;
      const float v4 = (in_blk + 4 < 128) ? sub_cta[loc + 4] : 0.0f;
      const float v5 = (in_blk + 5 < 128) ? sub_cta[loc + 5] : 0.0f;
      const uint32_t q01 = tp2_pack_f16x2_sat(v0, v1);
      const uint32_t q23 = tp2_pack_f16x2_sat(v2, v3);
      const uint32_t q45 = tp2_pack_f16x2_sat(v4, v5);
      const float2 f01 = tp2_unpack_f16x2(q01);
      const float2 f23 = tp2_unpack_f16x2(q23);
      const float2 f45 = tp2_unpack_f16x2(q45);
      s_buf[loc] = f01.x;
      if (in_blk + 1 < 128) s_buf[loc + 1] = f01.y;
      if (in_blk + 2 < 128) s_buf[loc + 2] = f23.x;
      if (in_blk + 3 < 128) s_buf[loc + 3] = f23.y;
      if (in_blk + 4 < 128) s_buf[loc + 4] = f45.x;
      if (in_blk + 5 < 128) s_buf[loc + 5] = f45.y;
      if constexpr (!POLL_ONLY) {
        const uint4 pkt = make_uint4(q01, q23, q45, seq);
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u4_rel(peers.peer_ll16[peer] + pkt_base + p, pkt);
        }
      }
    }
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 6;
      const int loc = (bl_loc << 7) + in_blk;
      float a0 = (r_me == 0) ? s_buf[loc] : 0.0f;
      float a1 = (r_me == 0 && in_blk + 1 < 128) ? s_buf[loc + 1] : 0.0f;
      float a2 = (r_me == 0 && in_blk + 2 < 128) ? s_buf[loc + 2] : 0.0f;
      float a3 = (r_me == 0 && in_blk + 3 < 128) ? s_buf[loc + 3] : 0.0f;
      float a4 = (r_me == 0 && in_blk + 4 < 128) ? s_buf[loc + 4] : 0.0f;
      float a5 = (r_me == 0 && in_blk + 5 < 128) ? s_buf[loc + 5] : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint4* mp = peers.my_ll16[peer] + pkt_base + p;
        uint4 rv;
        uint32_t spins = 0;
        while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
          if ((++spins & 16383u) == 0u) {
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) *d_timeout_flag = 1u;
              return;
            }
          }
        }
        const float2 p01 = tp2_unpack_f16x2(rv.x);
        const float2 p23 = tp2_unpack_f16x2(rv.y);
        const float2 p45 = tp2_unpack_f16x2(rv.z);
        if (peer == 0 && r_me > 0) {
          a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y; a4 = p45.x; a5 = p45.y;
        } else {
          a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
          a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
          a4 = __fadd_rn(a4, p45.x); a5 = __fadd_rn(a5, p45.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, s_buf[loc]);
          if (in_blk + 1 < 128) a1 = __fadd_rn(a1, s_buf[loc + 1]);
          if (in_blk + 2 < 128) a2 = __fadd_rn(a2, s_buf[loc + 2]);
          if (in_blk + 3 < 128) a3 = __fadd_rn(a3, s_buf[loc + 3]);
          if (in_blk + 4 < 128) a4 = __fadd_rn(a4, s_buf[loc + 4]);
          if (in_blk + 5 < 128) a5 = __fadd_rn(a5, s_buf[loc + 5]);
        }
      }
      s_buf[loc] = a0;
      if (post_w) sq_p += a0 * a0;
      if (in_blk + 1 < 128) { s_buf[loc + 1] = a1; if (post_w) sq_p += a1 * a1; }
      if (in_blk + 2 < 128) { s_buf[loc + 2] = a2; if (post_w) sq_p += a2 * a2; }
      if (in_blk + 3 < 128) { s_buf[loc + 3] = a3; if (post_w) sq_p += a3 * a3; }
      if (in_blk + 4 < 128) { s_buf[loc + 4] = a4; if (post_w) sq_p += a4 * a4; }
      if (in_blk + 5 < 128) { s_buf[loc + 5] = a5; if (post_w) sq_p += a5 * a5; }
    }
  } else {
    unsigned long long t_end = 0ull;
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 3;
      const int loc = (bl_loc << 7) + in_blk;
      const float v0 = sub_cta[loc];
      const float v1 = (in_blk + 1 < 128) ? sub_cta[loc + 1] : 0.0f;
      const float v2 = (in_blk + 2 < 128) ? sub_cta[loc + 2] : 0.0f;
      s_buf[loc] = v0;
      if (in_blk + 1 < 128) s_buf[loc + 1] = v1;
      if (in_blk + 2 < 128) s_buf[loc + 2] = v2;
      if constexpr (!POLL_ONLY) {
        const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u4_rel(peers.peer_ll16[peer] + pkt_base + p, pkt);
        }
      }
    }
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int in_blk = p_blk * 3;
      const int loc = (bl_loc << 7) + in_blk;
      float a0 = (r_me == 0) ? s_buf[loc] : 0.0f;
      float a1 = (r_me == 0 && in_blk + 1 < 128) ? s_buf[loc + 1] : 0.0f;
      float a2 = (r_me == 0 && in_blk + 2 < 128) ? s_buf[loc + 2] : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint4* mp = peers.my_ll16[peer] + pkt_base + p;
        uint4 rv;
        uint32_t spins = 0;
        while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
          if ((++spins & 16383u) == 0u) {
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) *d_timeout_flag = 1u;
              return;
            }
          }
        }
        const float px = __uint_as_float(rv.x);
        const float py = __uint_as_float(rv.y);
        const float pz = __uint_as_float(rv.z);
        if (peer == 0 && r_me > 0) {
          a0 = px; a1 = py; a2 = pz;
        } else {
          a0 = __fadd_rn(a0, px);
          a1 = __fadd_rn(a1, py);
          a2 = __fadd_rn(a2, pz);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, s_buf[loc]);
          if (in_blk + 1 < 128) a1 = __fadd_rn(a1, s_buf[loc + 1]);
          if (in_blk + 2 < 128) a2 = __fadd_rn(a2, s_buf[loc + 2]);
        }
      }
      s_buf[loc] = a0;
      if (post_w) sq_p += a0 * a0;
      if (in_blk + 1 < 128) { s_buf[loc + 1] = a1; if (post_w) sq_p += a1 * a1; }
      if (in_blk + 2 < 128) { s_buf[loc + 2] = a2; if (post_w) sq_p += a2 * a2; }
    }
  }

  Tp2RowBar& bar = d_row_bars[m];
  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      if (C == 1) {
        s_inv_post = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        tp2_st_f32_rlx_gpu(&bar.partial_p[cta_id], cta_tot);
        const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          tp2_st_u32_rel_gpu(&bar.seq_p, seq);
          s_inv_post = ip;
        } else {
          unsigned long long t_end = 0ull;
          uint32_t spins = 0;
          while (tp2_ld_u32_acq_gpu(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) *d_timeout_flag = 1u;
                break;
              }
            }
          }
          s_inv_post = tp2_ld_f32_rlx_gpu(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    inv_post = s_inv_post;
  } else {
    __syncthreads();
  }

  float4* r4 = reinterpret_cast<float4*>(d_res + static_cast<size_t>(m) * D + col0);
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int e4 = elems_cta >> 2;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D + col0)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w + col0);
    for (int i = tid; i < e4; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  } else {
    for (int i = tid; i < e4; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    if (C == 1) {
      s_inv_next = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      tp2_st_f32_rlx_gpu(&bar.partial_n[cta_id], cta_tot);
      const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        tp2_st_u32_rel_gpu(&bar.seq_n, seq);
        s_inv_next = in_v;
      } else {
        unsigned long long t_end = 0ull;
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_gpu(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) *d_timeout_flag = 1u;
              break;
            }
          }
        }
        s_inv_next = tp2_ld_f32_rlx_gpu(&bar.inv_n);
      }
    }
  }
  __syncthreads();

  const float inv_next = s_inv_next;
  for (int bl = warp; bl < n_blk; bl += kWarps) {
    const int loc_base = bl * 128 + lane * 4;
    const int glob_b = b0 + bl;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + loc_base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + col0 + loc_base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, glob_b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// Generalized Element-Wise NVLink LL16 AllReduce (`world in {2, 3, 4}`, arbitrary unaligned `D >= 1`).
// Used whenever `plan.use_fused_norm_rot == false` (e.g. `D % 128 != 0` such as `D=192`/`4544`, or `D > 16384`)
// so zero trailing columns are ever dropped. Canonical global rank order + PTX release/acquire ordering.
template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(256) k_tp_ll16_elem_allreduce(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total, int my_rank,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);

  if constexpr (USE_F16) {
    const int n_pkts = (total + 5) / 6;
    for (int p = tid_g; p < n_pkts; p += grid_stride) {
      const int base = p * 6;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
      const float v4 = (base + 4 < total) ? d_buf[base + 4] : 0.0f;
      const float v5 = (base + 5 < total) ? d_buf[base + 5] : 0.0f;
      const uint4 pkt = make_uint4(
          tp2_pack_f16x2_sat(v0, v1),
          tp2_pack_f16x2_sat(v2, v3),
          tp2_pack_f16x2_sat(v4, v5),
          seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u4_rel(peers.peer_ll16[peer] + p, pkt);
      }
    }
    unsigned long long t_end = 0ull;
    for (int p = tid_g; p < n_pkts; p += grid_stride) {
      const int base = p * 6;
      const float2 l01 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(d_buf[base], (base + 1 < total) ? d_buf[base + 1] : 0.0f));
      const float2 l23 = tp2_unpack_f16x2(tp2_pack_f16x2_sat((base + 2 < total) ? d_buf[base + 2] : 0.0f,
                                                             (base + 3 < total) ? d_buf[base + 3] : 0.0f));
      const float2 l45 = tp2_unpack_f16x2(tp2_pack_f16x2_sat((base + 4 < total) ? d_buf[base + 4] : 0.0f,
                                                             (base + 5 < total) ? d_buf[base + 5] : 0.0f));
      float a0 = (r_me == 0) ? l01.x : 0.0f;
      float a1 = (r_me == 0) ? l01.y : 0.0f;
      float a2 = (r_me == 0) ? l23.x : 0.0f;
      float a3 = (r_me == 0) ? l23.y : 0.0f;
      float a4 = (r_me == 0) ? l45.x : 0.0f;
      float a5 = (r_me == 0) ? l45.y : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint4* mp = peers.my_ll16[peer] + p;
        uint4 rv;
        uint32_t spins = 0;
        while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
          if ((++spins & 16383u) == 0u) {
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) *d_timeout_flag = 1u;
              return;
            }
          }
        }
        const float2 p01 = tp2_unpack_f16x2(rv.x);
        const float2 p23 = tp2_unpack_f16x2(rv.y);
        const float2 p45 = tp2_unpack_f16x2(rv.z);
        if (peer == 0 && r_me > 0) {
          a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y; a4 = p45.x; a5 = p45.y;
        } else {
          a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
          a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
          a4 = __fadd_rn(a4, p45.x); a5 = __fadd_rn(a5, p45.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l01.x); a1 = __fadd_rn(a1, l01.y);
          a2 = __fadd_rn(a2, l23.x); a3 = __fadd_rn(a3, l23.y);
          a4 = __fadd_rn(a4, l45.x); a5 = __fadd_rn(a5, l45.y);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
        if (base + 2 < total) d_res_x_opt[base + 2] = __fadd_rn(d_res_x_opt[base + 2], a2);
        if (base + 3 < total) d_res_x_opt[base + 3] = __fadd_rn(d_res_x_opt[base + 3], a3);
        if (base + 4 < total) d_res_x_opt[base + 4] = __fadd_rn(d_res_x_opt[base + 4], a4);
        if (base + 5 < total) d_res_x_opt[base + 5] = __fadd_rn(d_res_x_opt[base + 5], a5);
      } else {
        d_buf[base] = a0;
        if (base + 1 < total) d_buf[base + 1] = a1;
        if (base + 2 < total) d_buf[base + 2] = a2;
        if (base + 3 < total) d_buf[base + 3] = a3;
        if (base + 4 < total) d_buf[base + 4] = a4;
        if (base + 5 < total) d_buf[base + 5] = a5;
      }
    }
  } else {
    const int n_pkts = (total + 2) / 3;
    for (int p = tid_g; p < n_pkts; p += grid_stride) {
      const int base = p * 3;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u4_rel(peers.peer_ll16[peer] + p, pkt);
      }
    }
    unsigned long long t_end = 0ull;
    for (int p = tid_g; p < n_pkts; p += grid_stride) {
      const int base = p * 3;
      const float l0 = d_buf[base];
      const float l1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float l2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      float a0 = (r_me == 0) ? l0 : 0.0f;
      float a1 = (r_me == 0) ? l1 : 0.0f;
      float a2 = (r_me == 0) ? l2 : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint4* mp = peers.my_ll16[peer] + p;
        uint4 rv;
        uint32_t spins = 0;
        while (!tp2_ld_u4_acq_ready(mp, seq, rv)) {
          if ((++spins & 16383u) == 0u) {
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) *d_timeout_flag = 1u;
              return;
            }
          }
        }
        const float px = __uint_as_float(rv.x);
        const float py = __uint_as_float(rv.y);
        const float pz = __uint_as_float(rv.z);
        if (peer == 0 && r_me > 0) {
          a0 = px; a1 = py; a2 = pz;
        } else {
          a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py); a2 = __fadd_rn(a2, pz);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l0); a1 = __fadd_rn(a1, l1); a2 = __fadd_rn(a2, l2);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
        if (base + 2 < total) d_res_x_opt[base + 2] = __fadd_rn(d_res_x_opt[base + 2], a2);
      } else {
        d_buf[base] = a0;
        if (base + 1 < total) d_buf[base + 1] = a1;
        if (base + 2 < total) d_buf[base + 2] = a2;
      }
    }
  }
}

// Tear-Free 8-Byte PCIe P2P LL8 AllReduce (`world in {2, 3, 4}`, `CTA cap <= 8` enforced by launcher).
// Accumulates in canonical global rank order `0..N_PEERS` (P1-11) with PTX release/acquire ordering (P1-8).
template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(256) k_tp_ll8_p2p_allreduce(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total, int my_rank,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);

  if constexpr (USE_F16) {
    const int n_pkts = (total + 1) >> 1;
    for (int p = tid_g; p < n_pkts; p += grid_stride) {
      const int base = p << 1;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const uint2 pkt = make_uint2(tp2_pack_f16x2_sat(v0, v1), seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u2_rel(peers.peer_ll8[peer] + p, pkt);
      }
    }
    unsigned long long t_end = 0ull;
    for (int p = tid_g; p < n_pkts; p += grid_stride) {
      const int base = p << 1;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float2 loc = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v0, v1));
      float2 acc = (r_me == 0) ? loc : make_float2(0.0f, 0.0f);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint2* mp = peers.my_ll8[peer] + p;
        uint2 rv;
        uint32_t spins = 0;
        while (!tp2_ld_u2_acq_ready(mp, seq, rv)) {
          tp2_nanosleep(16);
          if ((++spins & 16383u) == 0u) {
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) *d_timeout_flag = 1u;
              return;
            }
          }
        }
        const float2 pf = tp2_unpack_f16x2(rv.x);
        if (peer == 0 && r_me > 0) {
          acc = pf;
        } else {
          acc.x = __fadd_rn(acc.x, pf.x);
          acc.y = __fadd_rn(acc.y, pf.y);
        }
        if (peer + 1 == r_me) {
          acc.x = __fadd_rn(acc.x, loc.x);
          acc.y = __fadd_rn(acc.y, loc.y);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], acc.x);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], acc.y);
      } else {
        d_buf[base] = acc.x;
        if (base + 1 < total) d_buf[base + 1] = acc.y;
      }
    }
  } else {
    for (int idx = tid_g; idx < total; idx += grid_stride) {
      const uint2 pkt = make_uint2(__float_as_uint(d_buf[idx]), seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u2_rel(peers.peer_ll8[peer] + idx, pkt);
      }
    }
    unsigned long long t_end = 0ull;
    for (int idx = tid_g; idx < total; idx += grid_stride) {
      const float loc = d_buf[idx];
      float sum = (r_me == 0) ? loc : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint2* mp = peers.my_ll8[peer] + idx;
        uint2 rv;
        uint32_t spins = 0;
        while (!tp2_ld_u2_acq_ready(mp, seq, rv)) {
          tp2_nanosleep(16);
          if ((++spins & 16383u) == 0u) {
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) *d_timeout_flag = 1u;
              return;
            }
          }
        }
        const float pv = __uint_as_float(rv.x);
        if (peer == 0 && r_me > 0) sum = pv;
        else sum = __fadd_rn(sum, pv);
        if (peer + 1 == r_me) sum = __fadd_rn(sum, loc);
      }
      if (d_res_x_opt != nullptr) d_res_x_opt[idx] = __fadd_rn(d_res_x_opt[idx], sum);
      else d_buf[idx] = sum;
    }
  }
}

// Generalized Mapped-Host LL8 AllReduce (`world in {2, 3, 4}`, non-P2P / IOMMU / cross-NUMA PCIe).
// Accumulates in canonical global rank order `0..N_PEERS` (P1-11) with PTX release/acquire ordering (P1-8).
template <int N_PEERS>
static __global__ void __launch_bounds__(256) k_tp_ll8_host_allreduce_f32(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total, int my_rank,
    uint2* __restrict__ my_tx_slot,
    TpPeerPtrs4 peer_rx,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);

  for (int idx = tid_g; idx < total; idx += grid_stride) {
    tp2_st_u2_rel(my_tx_slot + idx, make_uint2(__float_as_uint(d_buf[idx]), seq));
  }

  unsigned long long t_end = 0ull;
  for (int idx = tid_g; idx < total; idx += grid_stride) {
    const float loc = d_buf[idx];
    float sum = (r_me == 0) ? loc : 0.0f;
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      const uint2* mp = peer_rx.my_ll8[peer] + idx;
      uint2 rv;
      uint32_t spins = 0;
      while (!tp2_ld_u2_acq_ready(mp, seq, rv)) {
        tp2_nanosleep(32);
        if ((++spins & 16383u) == 0u) {
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) *d_timeout_flag = 1u;
            return;
          }
        }
      }
      const float pv = __uint_as_float(rv.x);
      if (peer == 0 && r_me > 0) sum = pv;
      else sum = __fadd_rn(sum, pv);
      if (peer + 1 == r_me) sum = __fadd_rn(sum, loc);
    }
    if (d_res_x_opt != nullptr) d_res_x_opt[idx] = __fadd_rn(d_res_x_opt[idx], sum);
    else d_buf[idx] = sum;
  }
}

// Zero-spill PostNorm + Residual + LayerScalar + BF16 Tap + NextNorm + FWHT-128/2x64 epilogue
// executed after PCIe/HostMailbox LL8 or unaligned NVLink LL16 AllReduce.
// Supports arbitrary `D >= 1` via scalar path when `D % 4 != 0` (P1-5) and dedicated `s_inv_post`/`s_inv_next` (P1-4).
static __global__ void __launch_bounds__(256) k_tp_postnorm_res_tap_next_rot128(
    float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool aligned4 = ((D & 3) == 0);
  const int e4 = D >> 2;
  const int nb = D >> 7;

  float* sub_row = d_sub + static_cast<size_t>(m) * D;
  float* res_row = d_res ? (d_res + static_cast<size_t>(m) * D) : nullptr;
  float* out_row = res_row ? res_row : sub_row;

  float inv_post = 1.0f;
  if (post_w) {
    float sq_p = 0.0f;
    if (aligned4) {
      const float4* sub4 = reinterpret_cast<const float4*>(sub_row);
      for (int i = tid; i < e4; i += kThreads) {
        const float4 gv = sub4[i];
        sq_p += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
      }
    } else {
      for (int i = tid; i < D; i += kThreads) {
        const float g = sub_row[i];
        sq_p += g * g;
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += warp_sums[w];
      s_inv_post = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = s_inv_post;
  }

  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  uint16_t* tap_u16 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                          ? (d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D)
                          : nullptr;

  float sq_n = 0.0f;
  if (aligned4) {
    const float4* sub4 = reinterpret_cast<const float4*>(sub_row);
    float4* out4 = reinterpret_cast<float4*>(out_row);
    uint2* tap_u2 = tap_u16 ? reinterpret_cast<uint2*>(tap_u16) : nullptr;
    if (post_w) {
      const float4* pw4 = reinterpret_cast<const float4*>(post_w);
      for (int i = tid; i < e4; i += kThreads) {
        const float4 rv = res_row ? out4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 gv = sub4[i];
        const float4 wv = __ldg(pw4 + i);
        const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
        const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
        const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
        const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
        const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
        const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
        const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
        const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
        const float4 xv = make_float4(x0, x1, x2, x3);
        out4[i] = xv;
        if (do_next_rot) sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    } else {
      for (int i = tid; i < e4; i += kThreads) {
        const float4 rv = res_row ? out4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 gv = sub4[i];
        const float x0 = (rv.x + gv.x) * l_scale;
        const float x1 = (rv.y + gv.y) * l_scale;
        const float x2 = (rv.z + gv.z) * l_scale;
        const float x3 = (rv.w + gv.w) * l_scale;
        const float4 xv = make_float4(x0, x1, x2, x3);
        out4[i] = xv;
        if (do_next_rot) sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  } else {
    if (post_w) {
      for (int i = tid; i < D; i += kThreads) {
        const float rv = res_row ? out_row[i] : 0.0f;
        const float gv = sub_row[i];
        const float wv = __ldg(post_w + i);
        const float nw = add_unit_offset ? (1.0f + wv) : wv;
        const float xv = (rv + gv * (inv_post * nw)) * l_scale;
        out_row[i] = xv;
        if (do_next_rot) sq_n += xv * xv;
        if (tap_u16) tap_u16[i] = tp2_f32_to_bf16_rne(xv);
      }
    } else {
      for (int i = tid; i < D; i += kThreads) {
        const float rv = res_row ? out_row[i] : 0.0f;
        const float gv = sub_row[i];
        const float xv = (rv + gv) * l_scale;
        out_row[i] = xv;
        if (do_next_rot) sq_n += xv * xv;
        if (tap_u16) tap_u16[i] = tp2_f32_to_bf16_rne(xv);
      }
    }
  }

  if (!do_next_rot || (D & 127) != 0) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += warp_sums[w];
    s_inv_next = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  const float inv_next = s_inv_next;
  for (int bl = warp; bl < nb; bl += kWarps) {
    const int base = bl * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(out_row + base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, bl, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// Pillar 3C: Push Top-64 + Online Exact FP64 LSE Shard (`66 * 8 B = 528 B/row`, `8,448 B` for R=16!).
// Packet layout per row (66 uint2s):
//   [0..63] = {score_bits_f32, global_tok_id},
//   [64]    = {sum_exp_f64_lo32, sum_exp_f64_hi32} (exact IEEE-754 double, P1-12),
//   [65]    = {seq, max_bits_f32} (release fence + exact shard max).
template <int N_PEERS>
static __global__ void __launch_bounds__(64) k_tp_push_topk64_lse_shard(
    const float* __restrict__ d_local_val,
    const int32_t* __restrict__ d_local_idx,
    const float* __restrict__ d_local_max,
    const double* __restrict__ d_local_sum_exp,
    int vocab_offset,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id) {
  constexpr int kK = axd::spec::ds::kTopK64MaxK;
  constexpr int kPktStride = axd::spec::ds::kTopK64ShardStrideU64;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t row_off = static_cast<size_t>(m) * kPktStride;

  const float sc = d_local_val[static_cast<size_t>(m) * kK + tid];
  const int32_t raw_id = d_local_idx[static_cast<size_t>(m) * kK + tid];
  const uint32_t gid = (raw_id >= 0 && raw_id != 0x7FFFFFFF)
                           ? static_cast<uint32_t>(raw_id + vocab_offset)
                           : 0x7FFFFFFFu;
  const uint2 entry = make_uint2(__float_as_uint(sc), gid);
#pragma unroll
  for (int peer = 0; peer < N_PEERS; ++peer) {
    tp2_st_u2_rlx_sys(peers.peer_topk64[peer] + row_off + tid, entry);
  }
  __syncthreads();
  if (tid == 0) {
    const unsigned long long sum_bits =
        static_cast<unsigned long long>(__double_as_longlong(d_local_sum_exp[m]));
    const uint2 sum_pkt = make_uint2(
        static_cast<uint32_t>(sum_bits & 0xFFFFFFFFull),
        static_cast<uint32_t>(sum_bits >> 32));
    const uint32_t max_bits = __float_as_uint(d_local_max[m]);
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      tp2_st_u2_rlx_sys(peers.peer_topk64[peer] + row_off + kK, sum_pkt);
      uint32_t* flag_u = reinterpret_cast<uint32_t*>(peers.peer_topk64[peer] + row_off + kK + 1);
      tp2_st_u32_rlx_sys(flag_u + 1, max_bits);
      tp2_st_u32_rel_sys(flag_u + 0, seq);
    }
  }
}

static __device__ __forceinline__ const uint2* tp_select_my_topk64(const TpPeerPtrs4& peers, int idx) {
  return (idx == 0) ? peers.my_topk64[0] : ((idx == 1) ? peers.my_topk64[1] : peers.my_topk64[2]);
}

// Pillar 3C: Exact Online FP64 LSE + Top-64 Shard Merger across world in {2, 3, 4} (`0 B` spill).
// Accumulates shard `(max, sum_exp)` in canonical global rank order `0..N_PEERS` so `g_sum`, `g_lse`,
// and `d_out_mass_ok` fallback decisions are bit-identical across every rank!
template <int N_PEERS>
static __global__ void __launch_bounds__(256) k_tp_merge_topk64_lse_shards(
    const float* __restrict__ d_local_val,
    const int32_t* __restrict__ d_local_idx,
    const float* __restrict__ d_local_max,
    const double* __restrict__ d_local_sum_exp,
    int vocab_offset,
    int my_rank,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    float min_required_mass,
    float min_p_threshold,
    float* __restrict__ d_out_val,
    int32_t* __restrict__ d_out_idx,
    double* __restrict__ d_out_lse,
    int32_t* __restrict__ d_out_argmax,
    float* __restrict__ d_out_mass,
    uint8_t* __restrict__ d_out_mass_ok,
    uint32_t* __restrict__ d_timeout_flag) {
  constexpr int kK = axd::spec::ds::kTopK64MaxK;
  constexpr int kPktStride = axd::spec::ds::kTopK64ShardStrideU64;
  __shared__ float s_sc[256];
  __shared__ int32_t s_id[256];
  __shared__ double sh_s_max[kTpMaxWorld];
  __shared__ double sh_s_sum[kTpMaxWorld];
  __shared__ double s_g_lse;
  __shared__ double s_mass_warp[2];
  __shared__ uint32_t s_timed_out;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t row_off = static_cast<size_t>(m) * kPktStride;

  if (tid == 0) s_timed_out = 0u;
  __syncthreads();

  if (tid < N_PEERS) {
    const uint32_t* flag_seq = reinterpret_cast<const uint32_t*>(tp_select_my_topk64(peers, tid) + row_off + kK + 1);
    unsigned long long t_end = 0ull;
    uint32_t spins = 0;
    while (tp2_ld_u32_acq_sys(flag_seq) != seq) {
      if ((++spins & 16383u) == 0u) {
        if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
        else if (tp2_gtime() > t_end) {
          s_timed_out = 1u;
          if (d_timeout_flag) *d_timeout_flag = 1u;
          break;
        }
      }
    }
  }
  __syncthreads();
  if (s_timed_out != 0u) return;

  const int shard = tid >> 6;  // 0 = local, 1..N_PEERS = peers
  const int k = tid & 63;
  if (shard == 0) {
    const int32_t raw_id = d_local_idx[static_cast<size_t>(m) * kK + k];
    const bool valid = (raw_id >= 0 && raw_id != 0x7FFFFFFF);
    s_sc[tid] = valid ? d_local_val[static_cast<size_t>(m) * kK + k] : -1e38f;
    s_id[tid] = valid ? (raw_id + vocab_offset) : 0x7FFFFFFF;
  } else if (shard <= N_PEERS) {
    const uint2 e = tp2_ld_u2_rlx_sys(tp_select_my_topk64(peers, shard - 1) + row_off + k);
    const int32_t gid = static_cast<int32_t>(e.y);
    const bool valid = (gid >= 0 && gid != 0x7FFFFFFF);
    s_sc[tid] = valid ? __uint_as_float(e.x) : -1e38f;
    s_id[tid] = valid ? gid : 0x7FFFFFFF;
  } else {
    s_sc[tid] = -1e38f;
    s_id[tid] = 0x7FFFFFFF;
  }

  if (tid == 0) {
    // Place local + peer shard stats into canonical global rank slots `0..N_PEERS` (assuming `peers.my_topk64`
    // is ordered in ascending global rank order excluding `my_rank`) so FP64 `g_sum` is rank-invariant!
    double g_max = static_cast<double>(d_local_max[m]);
    sh_s_max[r_me] = g_max;
    sh_s_sum[r_me] = d_local_sum_exp[m];
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      const int g_rank = (peer < r_me) ? peer : (peer + 1);
      const uint2 sp = tp2_ld_u2_rlx_sys(peers.my_topk64[peer] + row_off + kK);
      const uint32_t max_bits =
          tp2_ld_u32_rlx_sys(reinterpret_cast<const uint32_t*>(peers.my_topk64[peer] + row_off + kK + 1) + 1);
      const unsigned long long sum_bits =
          (static_cast<unsigned long long>(sp.y) << 32) | static_cast<unsigned long long>(sp.x);
      const double pm = static_cast<double>(__uint_as_float(max_bits));
      const double ps = __longlong_as_double(static_cast<long long>(sum_bits));
      sh_s_max[g_rank] = pm;
      sh_s_sum[g_rank] = ps;
      if (pm > g_max) g_max = pm;
    }
    double g_sum = 0.0;
#pragma unroll
    for (int g = 0; g <= N_PEERS; ++g) {
      if (sh_s_sum[g] > 0.0) {
        g_sum += sh_s_sum[g] * exp(sh_s_max[g] - g_max);
      }
    }
    s_g_lse = (g_sum > 0.0) ? (g_max + log(g_sum)) : g_max;
  }
  __syncthreads();

  // Exact 256-element descending bitonic sort in SMEM (0 register spills!).
  for (int size = 2; size <= 256; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int ixj = tid ^ stride;
      if (ixj > tid) {
        const bool desc = ((tid & size) == 0);
        const float sa = s_sc[tid];
        const int32_t ia = s_id[tid];
        const float sb = s_sc[ixj];
        const int32_t ib = s_id[ixj];
        const bool a_better = tp_cand_better(sa, ia, sb, ib);
        if (desc ? (!a_better) : a_better) {
          s_sc[tid] = sb; s_id[tid] = ib;
          s_sc[ixj] = sa; s_id[ixj] = ia;
        }
      }
      __syncthreads();
    }
  }

  if (tid < kK) {
    const float sc = s_sc[tid];
    const int32_t id = s_id[tid];
    d_out_val[static_cast<size_t>(m) * kK + tid] = sc;
    d_out_idx[static_cast<size_t>(m) * kK + tid] = (id == 0x7FFFFFFF) ? -1 : id;
    double p = (id != 0x7FFFFFFF) ? exp(static_cast<double>(sc) - s_g_lse) : 0.0;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) p += __shfl_xor_sync(0xFFFFFFFFu, p, mask);
    if ((tid & 31) == 0) s_mass_warp[tid >> 5] = p;
  }
  __syncthreads();

  if (tid == 0) {
    const double mass = s_mass_warp[0] + s_mass_warp[1];
    const double tail = (mass < 1.0) ? (1.0 - mass) : 0.0;
    const double p_top1 = (s_id[0] != 0x7FFFFFFF) ? exp(static_cast<double>(s_sc[0]) - s_g_lse) : 0.0;
    const bool ok_topp = (mass >= static_cast<double>(min_required_mass));
    const bool ok_minp = (min_p_threshold <= 0.0f) || (tail <= static_cast<double>(min_p_threshold) * p_top1);
    if (d_out_lse) d_out_lse[m] = s_g_lse;
    if (d_out_argmax) d_out_argmax[m] = (s_id[0] == 0x7FFFFFFF) ? 0 : s_id[0];
    if (d_out_mass) d_out_mass[m] = static_cast<float>(mass);
    if (d_out_mass_ok) d_out_mass_ok[m] = (ok_topp && ok_minp) ? 1u : 0u;
  }
}

inline void ensure_tp_general_smem_attr(size_t smem_bytes) {
  static std::atomic<uint32_t> attr_mask{0};
  const uint32_t dev_bit = 1u << tp2_current_device_slot();
  if ((attr_mask.load(std::memory_order_acquire) & dev_bit) == 0u) {
    const int max_s = static_cast<int>(std::max<size_t>(smem_bytes, (kTp2MaxFusedSmemDim + 4) * sizeof(float)));
    auto cfg = [&](auto fn) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (max_s > 48 * 1024) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      }
    };
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<true, 1, false>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<false, 1, false>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<true, 2, false>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<false, 2, false>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<true, 3, false>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<false, 3, false>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<true, 1, true>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<false, 1, true>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<true, 2, true>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<false, 2, true>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<true, 3, true>);
    cfg(k_tp_ll16_multi_cta_fused_norm_rot128<false, 3, true>);
    attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
}

inline void launch_tp_direct_push_ll16_epilogue(
    cudaStream_t stream, bool use_bf16, int world,
    const float* d_sub, int M, int D, int cta_per_row,
    const TpPeerPtrs4& peers_base, size_t slot_stride_u4,
    const uint32_t* d_epoch_ptr, int sync_id) {
  if (M <= 0 || D <= 0 || world < 2 || world > kTpMaxWorld) return;
  const int C = std::clamp(cta_per_row, 1, kTp2MaxRowCtas);
  const int slot = sync_id & (kTp2Slots - 1);
  TpPeerPtrs4 ps = peers_base;
  for (int p = 0; p < world - 1; ++p) {
    ps.peer_ll16[p] = peers_base.peer_ll16[p] + static_cast<size_t>(slot) * slot_stride_u4;
  }
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  if (world == 2) {
    if (use_bf16) k_tp_direct_push_ll16_epilogue<true, 1><<<grid, 128, 0, stream>>>(d_sub, D, C, ps, d_epoch_ptr, sync_id);
    else k_tp_direct_push_ll16_epilogue<false, 1><<<grid, 128, 0, stream>>>(d_sub, D, C, ps, d_epoch_ptr, sync_id);
  } else if (world == 3) {
    if (use_bf16) k_tp_direct_push_ll16_epilogue<true, 2><<<grid, 128, 0, stream>>>(d_sub, D, C, ps, d_epoch_ptr, sync_id);
    else k_tp_direct_push_ll16_epilogue<false, 2><<<grid, 128, 0, stream>>>(d_sub, D, C, ps, d_epoch_ptr, sync_id);
  } else {
    if (use_bf16) k_tp_direct_push_ll16_epilogue<true, 3><<<grid, 128, 0, stream>>>(d_sub, D, C, ps, d_epoch_ptr, sync_id);
    else k_tp_direct_push_ll16_epilogue<false, 3><<<grid, 128, 0, stream>>>(d_sub, D, C, ps, d_epoch_ptr, sync_id);
  }
}

// Unified Topology-Driven Collective Dispatcher (world in {1, 2, 3, 4}, NvLinkMesh / PcieP2P / HostMailbox / SingleGpu).
inline void launch_tp_collective_fused(
    cudaStream_t stream,
    const axd::multi::ExecTopologyDesc& topo,
    bool exact_fp32,
    bool poll_only_after_direct_push,
    float* d_sub, float* d_res,
    int M, int D,
    const TpPeerPtrs4& peers_base,
    size_t ll16_slot_stride_u4,
    uint2* my_host_tx_base,
    size_t ll8_slot_stride_u2,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (M <= 0 || D <= 0) return;
  if (do_next_rot && (D & 127) != 0) {
    throw std::invalid_argument("launch_tp_collective_fused: do_next_rot requires D % 128 == 0");
  }
  const auto plan = axd::multi::plan_dense_collective(
      topo, M, D, exact_fp32, /*require_batch_invariance=*/false, /*verify=*/false,
      /*env_ll16_on=*/true, /*env_ll16_f16_on=*/!exact_fp32, /*env_direct_push_on=*/poll_only_after_direct_push);
  if (plan.path == axd::multi::CollectivePath::BypassLocal ||
      plan.path == axd::multi::CollectivePath::PipelineLink || topo.world <= 1) {
    return;
  }
  const int world = std::clamp(topo.world, 2, kTpMaxWorld);
  const int my_rank = std::clamp(topo.rank, 0, world - 1);
  const int slot = sync_id & (kTp2Slots - 1);
  const bool need_post_op = (post_w != nullptr) || (layer_scalar != nullptr) || do_next_rot ||
                            (d_tap_bf16_opt != nullptr && tap_slot >= 0);

  if (plan.path == axd::multi::CollectivePath::NvLinkLl16MultiCta ||
      plan.path == axd::multi::CollectivePath::NvLinkLl16DirectPush) {
    TpPeerPtrs4 ps = peers_base;
    for (int p = 0; p < world - 1; ++p) {
      ps.peer_ll16[p] = peers_base.peer_ll16[p] + static_cast<size_t>(slot) * ll16_slot_stride_u4;
      ps.my_ll16[p] = peers_base.my_ll16[p] + static_cast<size_t>(slot) * ll16_slot_stride_u4;
    }
    if (plan.use_fused_norm_rot && (D & 127) == 0) {
      const int nb = D >> 7;
      const int C = std::clamp(plan.row_ctas, 1, std::min(kTp2MaxRowCtas, std::max(1, nb)));
      const int max_blks_cta = (nb + C - 1) / C;
      const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
      if (smem_bytes > 48 * 1024) ensure_tp_general_smem_attr(smem_bytes);
      const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
      auto dispatch_ll16 = [&](auto bf16_tag, auto poll_tag) {
        constexpr bool kBf = decltype(bf16_tag)::value;
        constexpr bool kPo = decltype(poll_tag)::value;
        if (world == 2) {
          k_tp_ll16_multi_cta_fused_norm_rot128<kBf, 1, kPo><<<grid, 128, smem_bytes, stream>>>(
              d_sub, d_res, D, C, my_rank, ps, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
              post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
              xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
        } else if (world == 3) {
          k_tp_ll16_multi_cta_fused_norm_rot128<kBf, 2, kPo><<<grid, 128, smem_bytes, stream>>>(
              d_sub, d_res, D, C, my_rank, ps, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
              post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
              xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
        } else {
          k_tp_ll16_multi_cta_fused_norm_rot128<kBf, 3, kPo><<<grid, 128, smem_bytes, stream>>>(
              d_sub, d_res, D, C, my_rank, ps, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
              post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
              xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
        }
      };
      if (plan.use_low_precision_wire) {
        if (poll_only_after_direct_push) dispatch_ll16(std::true_type{}, std::true_type{});
        else dispatch_ll16(std::true_type{}, std::false_type{});
      } else {
        if (poll_only_after_direct_push) dispatch_ll16(std::false_type{}, std::true_type{});
        else dispatch_ll16(std::false_type{}, std::false_type{});
      }
      return;
    }

    // General unaligned-D NVLink LL16 fallback (`D % 128 != 0`, `D > 16384`, or `M > sm_count`):
    // honors `plan.use_fused_norm_rot == false` without dropping trailing columns (P1-6 / P1-7).
    if (poll_only_after_direct_push) {
      throw std::invalid_argument(
          "launch_tp_collective_fused: poll_only_after_direct_push requires 128-aligned fused NVLink path");
    }
    const int total = M * D;
    const int n_pkts = plan.use_low_precision_wire ? ((total + 5) / 6) : ((total + 2) / 3);
    const int needed = (n_pkts + 255) / 256;
    const int grid = std::max(1, std::min(needed, std::max(1, topo.effective_collective_sm_count())));
    float* ll16_res_opt = need_post_op ? nullptr : d_res;
    if (world == 2) {
      if (plan.use_low_precision_wire) k_tp_ll16_elem_allreduce<true, 1><<<grid, 256, 0, stream>>>(d_sub, ll16_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
      else k_tp_ll16_elem_allreduce<false, 1><<<grid, 256, 0, stream>>>(d_sub, ll16_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    } else if (world == 3) {
      if (plan.use_low_precision_wire) k_tp_ll16_elem_allreduce<true, 2><<<grid, 256, 0, stream>>>(d_sub, ll16_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
      else k_tp_ll16_elem_allreduce<false, 2><<<grid, 256, 0, stream>>>(d_sub, ll16_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    } else {
      if (plan.use_low_precision_wire) k_tp_ll16_elem_allreduce<true, 3><<<grid, 256, 0, stream>>>(d_sub, ll16_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
      else k_tp_ll16_elem_allreduce<false, 3><<<grid, 256, 0, stream>>>(d_sub, ll16_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    }
    if (need_post_op) {
      k_tp_postnorm_res_tap_next_rot128<<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_sub, d_res, D, post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
          xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
    }
    return;
  }

  const int total = M * D;
  TpPeerPtrs4 ps = peers_base;
  for (int p = 0; p < world - 1; ++p) {
    if (peers_base.peer_ll8[p]) ps.peer_ll8[p] = peers_base.peer_ll8[p] + static_cast<size_t>(slot) * ll8_slot_stride_u2;
    if (peers_base.my_ll8[p]) ps.my_ll8[p] = peers_base.my_ll8[p] + static_cast<size_t>(slot) * ll8_slot_stride_u2;
  }
  const int needed = plan.use_low_precision_wire ? (((total + 1) / 2 + 255) / 256) : ((total + 255) / 256);
  const int grid = std::max(1, std::min(needed, std::max(1, plan.cta_cap)));
  float* ll8_res_opt = need_post_op ? nullptr : d_res;

  if (plan.path == axd::multi::CollectivePath::PcieP2pLl8) {
    if (world == 2) {
      if (plan.use_low_precision_wire) k_tp_ll8_p2p_allreduce<true, 1><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
      else k_tp_ll8_p2p_allreduce<false, 1><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    } else if (world == 3) {
      if (plan.use_low_precision_wire) k_tp_ll8_p2p_allreduce<true, 2><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
      else k_tp_ll8_p2p_allreduce<false, 2><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    } else {
      if (plan.use_low_precision_wire) k_tp_ll8_p2p_allreduce<true, 3><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
      else k_tp_ll8_p2p_allreduce<false, 3><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    }
  } else {
    // HostMailbox non-P2P LL8 fallback (`world in {2, 3, 4}`).
    uint2* my_tx = my_host_tx_base + static_cast<size_t>(slot) * ll8_slot_stride_u2;
    if (world == 2) {
      k_tp_ll8_host_allreduce_f32<1><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, my_tx, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    } else if (world == 3) {
      k_tp_ll8_host_allreduce_f32<2><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, my_tx, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    } else {
      k_tp_ll8_host_allreduce_f32<3><<<grid, 256, 0, stream>>>(d_sub, ll8_res_opt, total, my_rank, my_tx, ps, d_epoch_ptr, sync_id, d_timeout_flag);
    }
  }

  if (need_post_op) {
    k_tp_postnorm_res_tap_next_rot128<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_sub, d_res, D, post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tp_push_and_merge_topk64_lse(
    cudaStream_t stream, int world, int my_rank, int logit_rows, int vocab_offset,
    const float* d_local_val, const int32_t* d_local_idx,
    const float* d_local_max, const double* d_local_sum_exp,
    const TpPeerPtrs4& peers_base, size_t pkt_slot_stride_u2,
    const uint32_t* d_epoch_ptr, int sync_id,
    float min_required_mass, float min_p_threshold,
    float* d_out_val, int32_t* d_out_idx, double* d_out_lse,
    int32_t* d_out_argmax, float* d_out_mass, uint8_t* d_out_mass_ok,
    uint32_t* d_timeout_flag) {
  if (logit_rows <= 0 || world < 2 || world > kTpMaxWorld) return;
  const int r_me = std::clamp(my_rank, 0, world - 1);
  const int slot = sync_id & (kTp2Slots - 1);
  TpPeerPtrs4 ps = peers_base;
  const size_t min_stride_u2 =
      static_cast<size_t>(logit_rows) * static_cast<size_t>(axd::spec::ds::kTopK64ShardStrideU64);
  if (pkt_slot_stride_u2 < min_stride_u2) {
    throw std::invalid_argument(
        "launch_tp_push_and_merge_topk64_lse: pkt_slot_stride_u2 smaller than logit_rows * kTopK64ShardStrideU64");
  }
  for (int p = 0; p < world - 1; ++p) {
    if (!peers_base.peer_topk64[p] || !peers_base.my_topk64[p]) {
      throw std::invalid_argument(
          "launch_tp_push_and_merge_topk64_lse: active peer requires non-null peer_topk64 and my_topk64 mailboxes");
    }
    if (peers_base.peer_topk64[p] == peers_base.peer_ll8[p] ||
        peers_base.my_topk64[p] == peers_base.my_ll8[p]) {
      throw std::invalid_argument(
          "launch_tp_push_and_merge_topk64_lse: peer_topk64/my_topk64 MUST be physically disjoint from LL8 mailboxes");
    }
    ps.peer_topk64[p] = peers_base.peer_topk64[p] + static_cast<size_t>(slot) * pkt_slot_stride_u2;
    ps.my_topk64[p] = peers_base.my_topk64[p] + static_cast<size_t>(slot) * pkt_slot_stride_u2;
  }
  const unsigned rows = static_cast<unsigned>(logit_rows);
  if (world == 2) {
    k_tp_push_topk64_lse_shard<1><<<rows, 64, 0, stream>>>(
        d_local_val, d_local_idx, d_local_max, d_local_sum_exp, vocab_offset, ps, d_epoch_ptr, sync_id);
    k_tp_merge_topk64_lse_shards<1><<<rows, 256, 0, stream>>>(
        d_local_val, d_local_idx, d_local_max, d_local_sum_exp, vocab_offset, r_me, ps, d_epoch_ptr, sync_id,
        min_required_mass, min_p_threshold, d_out_val, d_out_idx, d_out_lse, d_out_argmax,
        d_out_mass, d_out_mass_ok, d_timeout_flag);
  } else if (world == 3) {
    k_tp_push_topk64_lse_shard<2><<<rows, 64, 0, stream>>>(
        d_local_val, d_local_idx, d_local_max, d_local_sum_exp, vocab_offset, ps, d_epoch_ptr, sync_id);
    k_tp_merge_topk64_lse_shards<2><<<rows, 256, 0, stream>>>(
        d_local_val, d_local_idx, d_local_max, d_local_sum_exp, vocab_offset, r_me, ps, d_epoch_ptr, sync_id,
        min_required_mass, min_p_threshold, d_out_val, d_out_idx, d_out_lse, d_out_argmax,
        d_out_mass, d_out_mass_ok, d_timeout_flag);
  } else {
    k_tp_push_topk64_lse_shard<3><<<rows, 64, 0, stream>>>(
        d_local_val, d_local_idx, d_local_max, d_local_sum_exp, vocab_offset, ps, d_epoch_ptr, sync_id);
    k_tp_merge_topk64_lse_shards<3><<<rows, 256, 0, stream>>>(
        d_local_val, d_local_idx, d_local_max, d_local_sum_exp, vocab_offset, r_me, ps, d_epoch_ptr, sync_id,
        min_required_mass, min_p_threshold, d_out_val, d_out_idx, d_out_lse, d_out_argmax,
        d_out_mass, d_out_mass_ok, d_timeout_flag);
  }
}

}  // namespace axd::kern::tp2
