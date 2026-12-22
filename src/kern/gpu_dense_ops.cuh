#pragma once
// Gemma 4 & Multi-Family Dense Transformer CUDA Operators for AmpereXceed-Dense (sm_86 / sm_80).
//
// Includes:
//   - Fused RMSNorm (standard `w`, Gemma `1 + w` unit offset, and weightless V-norm `w == nullptr`)
//   - Per-head QK-Norm + Standard / Proportional RoPE (p-RoPE, NeoX half-split & classic interleaved)
//   - Circular Ring-Buffer SWA KV Write + Global Unified `K == V` (`V = RMSNorm_noweight(K_raw)`) KV Write
//   - Parallel FlashDecoding Attention supporting:
//       * SWA Circular Ring-Buffer (`sliding_window > 0`, `head_dim <= 256`)
//       * Global Unified `K == V` or Standard GQA (`head_dim <= 512`)
//       * Attention logit softcapping (`cap * tanh(score / cap)`)
//       * Chunked Prefill causal masking AND Speculative Tree Ancestry Masking (`uint32_t tree_mask[M]`)!
//   - Fused GeGLU (`GELU_tanh(g) * u`) / SwiGLU (`SiLU(g) * u`)
//   - Fused 3-Way Hybrid Join (`y_gpu + y_cpu` -> optional Post-Norm -> optional `layer_scalar` -> `+ residual`)
//   - Final Logit Softcap + Fast Device Argmax
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/kv_mode.h"
#include "kern/arch_policy.cuh"
#include "model/dense_model.h"
#include "quant/nvfp4.h"

namespace axd::kern::gpu {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  return v;
}

__device__ __forceinline__ float dev_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return tanhf(x);
#endif
}

__device__ __forceinline__ float dev_gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + fast_tanhf(inner));
}

__device__ __forceinline__ __half clamp_to_f16(float v) {
  v = isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f;
  return __float2half_rn(v);
}

// ---- 0. Orthogonal Fast Walsh-Hadamard Transform (`FWHT-128`) & Block-16 `NVFP4` (`E2M1x2 + UE4M3`) KV Helpers ----
struct PagedKvParams {
  const int32_t* d_page_table = nullptr;       // [max_slots, page_table_stride] physical page IDs
  int page_table_stride = 0;
  const int32_t* d_row_req_slots = nullptr;    // [M] request slot index `0..max_slots-1` per query row
  const int32_t* d_slot_prefix_lens = nullptr; // [max_slots] committed prefix length per request slot
  const int32_t* d_row_seg_start = nullptr;    // [M] slot-local tree segment start row in `[0, M)` (optional)
  const int32_t* d_row_seg_len = nullptr;      // [M] slot-local tree segment length `<= 32` (optional)
  int swa_slot_stride = 0;                     // Per-slot SWA ring stride (`>= kv_ring_cap`) when `max_slots > 1`
  int prefill_req_slot = 0;                    // Active request slot during single-slot chunked prefill
  int num_segs = 0;                            // Number of distinct contiguous slot segments `B` (`<= 128`)
  int max_seg_len = 0;                         // Max segment length across the `B` segments
  const int32_t* d_seg_starts = nullptr;       // [num_segs] start row index in `[0, M)` of each slot segment
  const int32_t* d_seg_lens = nullptr;         // [num_segs] number of rows in each slot segment
};

__device__ __forceinline__ int resolve_prefill_kv_slot(
    int t, bool is_sliding, int kv_ring_cap, int swa_base_offset,
    const int32_t* __restrict__ slot_page_table) {
  if (is_sliding) return swa_base_offset + (t % kv_ring_cap);
  if (slot_page_table != nullptr) return (__ldg(&slot_page_table[t >> 6]) << 6) | (t & 63);
  return t;
}

__device__ __forceinline__ void dev_fwht128_warp_strided(
    float& v0, float& v1, float& v2, float& v3, int lane) {
  // 32 lanes hold `[v0, v1, v2, v3]` at `[lane, lane + 32, lane + 64, lane + 96]`.
  // Stages `h = 1, 2, 4, 8, 16` via warp XOR shuffles; stages `h = 32, 64` in registers (0 B SMEM!).
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    const bool hi = ((lane & mask) != 0);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  {
    const float a0 = v0, b0 = v1;
    const float a1 = v2, b1 = v3;
    v0 = a0 + b0; v1 = a0 - b0;
    v2 = a1 + b1; v3 = a1 - b1;
  }
  {
    const float a0 = v0, b0 = v2;
    const float a1 = v1, b1 = v3;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 = (a0 + b0) * kInvSqrt128;
    v2 = (a0 - b0) * kInvSqrt128;
    v1 = (a1 + b1) * kInvSqrt128;
    v3 = (a1 - b1) * kInvSqrt128;
  }
}

static __global__ void __launch_bounds__(256) k_fwht128_heads_inplace(
    float* __restrict__ data, int total_blocks128) {
  const int warp_global = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  for (int b = warp_global; b < total_blocks128; b += static_cast<int>(gridDim.x) * 8) {
    float* p = data + static_cast<size_t>(b) * 128;
    float v0 = p[lane];
    float v1 = p[lane + 32];
    float v2 = p[lane + 64];
    float v3 = p[lane + 96];
    dev_fwht128_warp_strided(v0, v1, v2, v3, lane);
    p[lane] = v0;
    p[lane + 32] = v1;
    p[lane + 64] = v2;
    p[lane + 96] = v3;
  }
}

inline void launch_fwht128_heads_inplace(cudaStream_t stream, float* d_data, int M, int total_dim) {
  if (!d_data || M <= 0 || total_dim <= 0 || (total_dim % 128) != 0) return;
  const int n_blks = M * (total_dim / 128);
  const int grid = std::min(2048, (n_blks + 7) / 8);
  k_fwht128_heads_inplace<<<grid, 256, 0, stream>>>(d_data, n_blks);
}

// Quantizes 2 adjacent 16-float sub-blocks held across a 32-lane warp (`lane 0..15` = block 0, `lane 16..31` = block 1)
// into 16 bytes of packed `E2M1x2` nibbles (`dst_q16`) + 2 `UE4M3` byte scales (`dst_sc2`).
__device__ __forceinline__ void dev_quant_nvfp4_32_warp(
    float val, int lane, uint8_t* __restrict__ dst_q16, uint8_t* __restrict__ dst_sc2) {
  float amax = fabsf(val);
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  const uint8_t sc_u8 = vx::quant::nvfp4::f32_to_ue4m3(amax * (1.0f / 6.0f));
  const float eff_d = vx::quant::nvfp4::ue4m3_to_f32(sc_u8);
  const float inv_d = (eff_d > 1e-30f) ? (1.0f / eff_d) : 0.0f;
  const uint32_t nib = vx::quant::nvfp4::f32_to_e2m1(val * inv_d);
  const uint32_t nib_hi = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
  if ((lane & 1) == 0) {
    dst_q16[lane >> 1] = static_cast<uint8_t>((nib & 0xFu) | ((nib_hi & 0xFu) << 4));
  }
  if ((lane & 15) == 0) {
    dst_sc2[lane >> 4] = sc_u8;
  }
}

__device__ __forceinline__ uint16_t fast_e2m1_to_f16_bits(uint32_t nib) {
  // Exact branch-free IEEE-754 FP16 bit pattern for E2M1 (`0, 0.5, 1, 1.5, 2, 3, 4, 6` + sign bit):
  constexpr uint64_t kMagHiLut = 0x464442403E3C3800ull;
  const uint32_t hi = static_cast<uint32_t>((kMagHiLut >> ((nib & 7u) * 8u)) & 0xFFu) << 8;
  return static_cast<uint16_t>(hi | ((nib & 8u) << 12));
}

__device__ __forceinline__ __half2 fast_e2m1x2_to_half2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  const uint32_t u = vx::gpu::cvt_e2m1x2_to_f16x2_u32(byte);
  return *reinterpret_cast<const __half2*>(&u);
#else
  const uint32_t u = static_cast<uint32_t>(fast_e2m1_to_f16_bits(byte & 0xFu)) |
                     (static_cast<uint32_t>(fast_e2m1_to_f16_bits((byte >> 4) & 0xFu)) << 16);
  return *reinterpret_cast<const __half2*>(&u);
#endif
}

__device__ __forceinline__ float fast_ue4m3_to_f32(uint8_t sc_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint32_t u = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sc_u8));
  return __low2float(*reinterpret_cast<const __half2*>(&u));
#else
  return vx::quant::nvfp4::ue4m3_to_f32(sc_u8);
#endif
}

// Unpacks 8 NVFP4 elements (`4` bytes = `uint32_t raw4`) with 1 `UE4M3` byte scale into `uint4` (`8 x __half`).
__device__ __forceinline__ uint4 nvfp4x8_to_half8_scaled(uint32_t raw4, uint8_t sc_u8) {
  const float sc = fast_ue4m3_to_f32(sc_u8);
  const __half2 sc2 = __floats2half2_rn(sc, sc);
  union { uint4 u4; __half2 h2[4]; } out;
  out.h2[0] = __hmul2(fast_e2m1x2_to_half2(static_cast<uint8_t>(raw4 & 0xFFu)), sc2);
  out.h2[1] = __hmul2(fast_e2m1x2_to_half2(static_cast<uint8_t>((raw4 >> 8) & 0xFFu)), sc2);
  out.h2[2] = __hmul2(fast_e2m1x2_to_half2(static_cast<uint8_t>((raw4 >> 16) & 0xFFu)), sc2);
  out.h2[3] = __hmul2(fast_e2m1x2_to_half2(static_cast<uint8_t>((raw4 >> 24) & 0xFFu)), sc2);
  return out.u4;
}

__device__ __forceinline__ float4 nvfp4x4_to_float4_scaled(uint16_t raw2, float sc) {
  const float2 f01 = __half22float2(fast_e2m1x2_to_half2(static_cast<uint8_t>(raw2 & 0xFFu)));
  const float2 f23 = __half22float2(fast_e2m1x2_to_half2(static_cast<uint8_t>((raw2 >> 8) & 0xFFu)));
  return make_float4(f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc);
}

// ---- 1. RMSNorm (`M` rows x `D` cols, with optional zero-copy mapped host mirror `y_mapped` & fused FP16 cast `y_f16`) ----
static __global__ void __launch_bounds__(256) k_rmsnorm_rows(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, int D, float eps, bool add_unit_offset,
    float* __restrict__ y, int ldy,
    float* __restrict__ y_mapped = nullptr, int ldm = 0,
    __half* __restrict__ y_f16 = nullptr) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y ? (y + static_cast<size_t>(m) * ldy) : nullptr;
  float* mm = y_mapped ? (y_mapped + static_cast<size_t>(m) * ldm) : nullptr;
  __half* yf = y_f16 ? (y_f16 + static_cast<size_t>(m) * D) : nullptr;

  float sq = 0.0f;
  const bool vec4 = (((D & 3) == 0) && ((ldx & 3) == 0));
  if (vec4) {
    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    for (int i = tid; i < D4; i += 256) {
      const float4 v4 = __ldg(x4 + i);
      sq += v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = xm[i];
      sq += v * v;
    }
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  if (vec4 && (!ym || ((ldy & 3) == 0)) && (!mm || ((ldm & 3) == 0))) {
    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
    float4* y4 = ym ? reinterpret_cast<float4*>(ym) : nullptr;
    float4* m4 = mm ? reinterpret_cast<float4*>(mm) : nullptr;
    uint2* yf4 = yf ? reinterpret_cast<uint2*>(yf) : nullptr;
    for (int i = tid; i < D4; i += 256) {
      const float4 xv = __ldg(x4 + i);
      float4 ov;
      if (w4) {
        const float4 wv = __ldg(w4 + i);
        ov.x = xv.x * (inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x));
        ov.y = xv.y * (inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y));
        ov.z = xv.z * (inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z));
        ov.w = xv.w * (inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w));
      } else {
        ov.x = xv.x * inv_rms;
        ov.y = xv.y * inv_rms;
        ov.z = xv.z * inv_rms;
        ov.w = xv.w * inv_rms;
      }
      if (y4) y4[i] = ov;
      if (m4) m4[i] = ov;
      if (yf4) {
        const __half2 h0 = __halves2half2(clamp_to_f16(ov.x), clamp_to_f16(ov.y));
        const __half2 h1 = __halves2half2(clamp_to_f16(ov.z), clamp_to_f16(ov.w));
        yf4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      }
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      float scale = inv_rms;
      if (w) {
        const float wi = w[i];
        scale *= (add_unit_offset ? (1.0f + wi) : wi);
      }
      const float out_v = xm[i] * scale;
      if (ym) ym[i] = out_v;
      if (mm) mm[i] = out_v;
      if (yf) yf[i] = clamp_to_f16(out_v);
    }
  }
}

// ---- 2. Fused Bias + QK-Norm + V-Norm + RoPE / p-RoPE + SWA Ring / Unified K==V Cache Write ----
// Supports arbitrary head_dim <= 512 (1 warp per head!) and BOTH FP16 (`KV_INT8=false`) and
// Unified RoPE frequency scaling: 0=None, 1=Linear, 2=Llama-3 smoothstep, 3=YaRN.
// Zero-overhead fast return when `scaling_type == 0 && factor <= 1.0f`.
static __device__ __forceinline__ float apply_rope_scaling(
    float inv_freq, int pair, int half_rope, float rope_denom, float rope_base,
    int scaling_type, float factor, float p0, float p1, int orig_ctx) {
  if (factor <= 1.0f || inv_freq <= 0.0f) return inv_freq;
  if (scaling_type == 1) {
    return inv_freq / factor;
  }
  constexpr float kTwoPi = 6.28318530717958647692f;
  if (scaling_type == 3) {
    if (orig_ctx <= 0 || rope_base <= 1.0f) return inv_freq;
    const float inv_2logb = 1.0f / (2.0f * logf(rope_base));
    const float low = fmaxf(0.0f, floorf(rope_denom * logf(static_cast<float>(orig_ctx) / (p0 * kTwoPi)) * inv_2logb));
    const float high = fminf(static_cast<float>(half_rope - 1),
                             ceilf(rope_denom * logf(static_cast<float>(orig_ctx) / (p1 * kTwoPi)) * inv_2logb));
    const float span = fmaxf(0.001f, high - low);
    const float ramp = fminf(1.0f, fmaxf(0.0f, (static_cast<float>(pair) - low) / span));
    return inv_freq * ((1.0f - ramp) + ramp / factor);
  }
  // Default / scaling_type == 2 (Llama-3 smoothstep)
  if (orig_ctx <= 0 || p1 <= p0) return inv_freq;
  const float f_orig = static_cast<float>(orig_ctx);
  const float wavelen = kTwoPi / inv_freq;
  const float low_freq_wavelen = f_orig / p0;
  const float high_freq_wavelen = f_orig / p1;
  if (wavelen > low_freq_wavelen) {
    return inv_freq / factor;
  }
  if (wavelen >= high_freq_wavelen) {
    const float smooth = (f_orig / wavelen - p0) / (p1 - p0);
    return (1.0f - smooth) * (inv_freq / factor) + smooth * inv_freq;
  }
  return inv_freq;
}

// symmetric per-head INT8 + FP16 scale (`KV_FMT=1`) or Block-16 NVFP4 E2M1x2 + UE4M3 scale (`KV_FMT=2`).
template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0), bool DO_FWHT = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_and_cache_write(
    float* __restrict__ q,                  // [M, n_head * head_dim] (modified in-place)
    const float* __restrict__ k_raw,        // [M, n_head_kv * head_dim]
    const float* __restrict__ v_raw,        // [M, n_head_kv * head_dim] (nullptr if k_eq_v)
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ q_norm_w,     // [head_dim] or nullptr
    const float* __restrict__ k_norm_w,     // [head_dim] or nullptr
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,  // [M] logical sequence position per row
    const int32_t* __restrict__ kv_slots,   // [M] physical slot in cache per row
    void* __restrict__ k_cache_raw,         // `__half*` (0), `int8_t*` (1), or `uint8_t*` packed E2M1x2 (2)
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,  // `__half*` (1) or `uint8_t*` UE4M3 (2)
    __half* __restrict__ v_scale_cache = nullptr,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192,
    int rope_scaling_type = 0,
    float rope_yarn_mscale = 1.0f,
    const float* __restrict__ rope_freqs = nullptr,
    int rope_freqs_len = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const int h = h_all;
      float* qh = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
      float vals[16];
      float sq = 0.0f;
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
        float v = qh[d] + (bq ? bq[h * head_dim + d] : 0.0f);
        vals[u] = v;
        sq += v * v;
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
          const float nw = norm_add_unit ? (1.0f + q_norm_w[d]) : q_norm_w[d];
          vals[u] *= inv * nw;
        }
      }
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) qh[d] = vals[u];
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      const float ms = (!(rope_freqs != nullptr && rope_freqs_len > 0) && rope_scaling_type == 3) ? rope_yarn_mscale : 1.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float base_inv_freq = exp2f(static_cast<float>(2 * pair) * neg_log2_base);
        float freq = base_inv_freq;
        if (rope_freqs != nullptr && rope_freqs_len > 0) {
          if (pair < rope_freqs_len) {
            const float rf = rope_freqs[pair];
            if (rf > 0.0f) freq = base_inv_freq / rf;
          }
        } else {
          freq = apply_rope_scaling(
              base_inv_freq,
              pair, half_rope, rope_denom, rope_base,
              rope_scaling_type, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
        }
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        c *= ms;
        s *= ms;
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = qh[i0], x1 = qh[i1];
        qh[i0] = x0 * c - x1 * s;
        qh[i1] = x1 * c + x0 * s;
      }
      if constexpr (DO_FWHT) {
        __syncwarp();
        if ((head_dim & 127) == 0) {
          for (int base = 0; base < head_dim; base += 128) {
            float v0 = qh[base + lane], v1 = qh[base + lane + 32];
            float v2 = qh[base + lane + 64], v3 = qh[base + lane + 96];
            dev_fwht128_warp_strided(v0, v1, v2, v3, lane);
            qh[base + lane] = v0; qh[base + lane + 32] = v1;
            qh[base + lane + 64] = v2; qh[base + lane + 96] = v3;
          }
        }
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      const float* vh_in = (!k_eq_v && v_raw) ? (v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim) : nullptr;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * head_dim;

      float kvals[16];
      float vvals[16];
      float sq = 0.0f;
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
        const float kv = kh_in[d] + (bk ? bk[hkv * head_dim + d] : 0.0f);
        kvals[u] = kv;
        sq += kv * kv;
      }
      sq = warp_reduce_sum(sq);
      const float inv_k_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);

      // Compute V (with weightless `v_norm` on ALL Gemma 4 layers or Global K==V!).
      if (k_eq_v) {
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) vvals[u] = kvals[u] * inv_k_rms;
      } else if (vh_in) {
        float vsq = 0.0f;
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
          const float vv = vh_in[d] + (bv ? bv[hkv * head_dim + d] : 0.0f);
          vvals[u] = vv;
          vsq += vv * vv;
        }
        if (has_v_norm) {
          vsq = warp_reduce_sum(vsq);
          const float inv_v_rms = rsqrtf(vsq / static_cast<float>(head_dim) + rms_eps);
          for (int u = 0, d = lane; d < head_dim; ++u, d += 32) vvals[u] *= inv_v_rms;
        }
      } else {
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) vvals[u] = 0.0f;
      }

      if constexpr (DO_FWHT) {
        if ((head_dim & 127) == 0) {
          for (int g = 0; g < head_dim / 128; ++g) {
            dev_fwht128_warp_strided(vvals[g * 4 + 0], vvals[g * 4 + 1], vvals[g * 4 + 2], vvals[g * 4 + 3], lane);
          }
        }
      }

      if constexpr (KV_FMT == 2) {
        uint8_t* vh_dst = static_cast<uint8_t*>(v_cache_raw) + (elem_off >> 1);
        uint8_t* vs_dst = reinterpret_cast<uint8_t*>(v_scale_cache) + (elem_off >> 4);
        for (int u = 0; u * 32 < head_dim; ++u) {
          dev_quant_nvfp4_32_warp(vvals[u], lane, vh_dst + u * 16, vs_dst + u * 2);
        }
      } else if constexpr (KV_FMT == 1) {
        int8_t* vh_dst = static_cast<int8_t*>(v_cache_raw) + elem_off;
        float vamax = 0.0f;
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) vamax = fmaxf(vamax, fabsf(vvals[u]));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax / 127.0f);
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
          const int qv = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, vvals[u] * v_inv)));
          vh_dst[d] = static_cast<int8_t>(qv);
        }
      } else {
        __half* vh_dst = static_cast<__half*>(v_cache_raw) + elem_off;
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) vh_dst[d] = __float2half_rn(vvals[u]);
      }

      if (k_norm_w) {
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
          const float nw = norm_add_unit ? (1.0f + k_norm_w[d]) : k_norm_w[d];
          kvals[u] *= inv_k_rms * nw;
        }
      }
      __shared__ float k_smem[8][512];
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) k_smem[warp][d] = kvals[u];
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      const float ms = (!(rope_freqs != nullptr && rope_freqs_len > 0) && rope_scaling_type == 3) ? rope_yarn_mscale : 1.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float base_inv_freq = exp2f(static_cast<float>(2 * pair) * neg_log2_base);
        float freq = base_inv_freq;
        if (rope_freqs != nullptr && rope_freqs_len > 0) {
          if (pair < rope_freqs_len) {
            const float rf = rope_freqs[pair];
            if (rf > 0.0f) freq = base_inv_freq / rf;
          }
        } else {
          freq = apply_rope_scaling(
              base_inv_freq,
              pair, half_rope, rope_denom, rope_base,
              rope_scaling_type, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
        }
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        c *= ms;
        s *= ms;
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = k_smem[warp][i0], x1 = k_smem[warp][i1];
        k_smem[warp][i0] = x0 * c - x1 * s;
        k_smem[warp][i1] = x1 * c + x0 * s;
      }
      __syncwarp();

      if constexpr (DO_FWHT) {
        if ((head_dim & 127) == 0) {
          for (int base = 0; base < head_dim; base += 128) {
            float kv0 = k_smem[warp][base + lane], kv1 = k_smem[warp][base + lane + 32];
            float kv2 = k_smem[warp][base + lane + 64], kv3 = k_smem[warp][base + lane + 96];
            dev_fwht128_warp_strided(kv0, kv1, kv2, kv3, lane);
            k_smem[warp][base + lane] = kv0; k_smem[warp][base + lane + 32] = kv1;
            k_smem[warp][base + lane + 64] = kv2; k_smem[warp][base + lane + 96] = kv3;
          }
          __syncwarp();
        }
      }

      if constexpr (KV_FMT == 2) {
        uint8_t* kh_dst = static_cast<uint8_t*>(k_cache_raw) + (elem_off >> 1);
        uint8_t* ks_dst = reinterpret_cast<uint8_t*>(k_scale_cache) + (elem_off >> 4);
        for (int u = 0; u * 32 < head_dim; ++u) {
          dev_quant_nvfp4_32_warp(k_smem[warp][u * 32 + lane], lane, kh_dst + u * 16, ks_dst + u * 2);
        }
      } else if constexpr (KV_FMT == 1) {
        int8_t* kh_dst = static_cast<int8_t*>(k_cache_raw) + elem_off;
        float kamax = 0.0f;
        for (int d = lane; d < head_dim; d += 32) kamax = fmaxf(kamax, fabsf(k_smem[warp][d]));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax / 127.0f);
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
          const int qk = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, k_smem[warp][d] * k_inv)));
          kh_dst[d] = static_cast<int8_t>(qk);
        }
      } else {
        __half* kh_dst = static_cast<__half*>(k_cache_raw) + elem_off;
        for (int d = lane; d < head_dim; d += 32) {
          kh_dst[d] = __float2half_rn(k_smem[warp][d]);
        }
      }
    }
  }
}

// Q-only Prep for Gemma 4 Edge (`E2B`/`E4B`) upper KV-shared layers (`kv_shared_from_layer >= 0`).
template <bool DO_FWHT = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_q_only(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ bq,
    const float* __restrict__ q_norm_w,
    int M, int n_head, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    const int32_t* __restrict__ positions,
    int ld_q_in = 0,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192,
    int rope_scaling_type = 0,
    float rope_yarn_mscale = 1.0f,
    const float* __restrict__ rope_freqs = nullptr,
    int rope_freqs_len = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int work_items = M * n_head;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * head_dim;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / n_head;
    const int h = item - m * n_head;
    const int pos = positions[m];
    const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h) * head_dim;
    float* qh = q_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    float vals[16];
    float sq = 0.0f;
    for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
      const float v = qh_in[d] + (bq ? bq[h * head_dim + d] : 0.0f);
      vals[u] = v;
      sq += v * v;
    }
    if (q_norm_w) {
      sq = warp_reduce_sum(sq);
      const float inv = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
        const float nw = norm_add_unit ? (1.0f + q_norm_w[d]) : q_norm_w[d];
        vals[u] *= inv * nw;
      }
    }
    for (int u = 0, d = lane; d < head_dim; ++u, d += 32) qh[d] = vals[u];
    __syncwarp();
    const int half_rope = rope_dim >> 1;
    const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
    const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
    const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
    const float ms = (!(rope_freqs != nullptr && rope_freqs_len > 0) && rope_scaling_type == 3) ? rope_yarn_mscale : 1.0f;
    for (int pair = lane; pair < half_rope; pair += 32) {
      const float base_inv_freq = exp2f(static_cast<float>(2 * pair) * neg_log2_base);
      float freq = base_inv_freq;
      if (rope_freqs != nullptr && rope_freqs_len > 0) {
        if (pair < rope_freqs_len) {
          const float rf = rope_freqs[pair];
          if (rf > 0.0f) freq = base_inv_freq / rf;
        }
      } else {
        freq = apply_rope_scaling(
            base_inv_freq, pair, half_rope, rope_denom, rope_base,
            rope_scaling_type, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
      }
      const float ang = static_cast<float>(pos) * freq;
      float s, c;
      __sincosf(ang, &s, &c);
      c *= ms;
      s *= ms;
      const int i0 = rope_neox ? pair : (2 * pair);
      const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
      const float x0 = qh[i0], x1 = qh[i1];
      qh[i0] = x0 * c - x1 * s;
      qh[i1] = x1 * c + x0 * s;
    }
    if constexpr (DO_FWHT) {
      __syncwarp();
      if ((head_dim & 127) == 0) {
        for (int base = 0; base < head_dim; base += 128) {
          float v0 = qh[base + lane], v1 = qh[base + lane + 32];
          float v2 = qh[base + lane + 64], v3 = qh[base + lane + 96];
          dev_fwht128_warp_strided(v0, v1, v2, v3, lane);
          qh[base + lane] = v0; qh[base + lane + 32] = v1;
          qh[base + lane + 64] = v2; qh[base + lane + 96] = v3;
        }
      }
    }
  }
}

inline void launch_qkv_prep_q_only(
    cudaStream_t stream, vx::KvMode kv_mode,
    float* q, const float* bq, const float* q_norm_w,
    int M, int n_head, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    const int32_t* positions,
    const float* q_in_override = nullptr, int ld_q_in = 0,
    float rope_llama3_factor = 1.0f, float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f, int rope_llama3_orig_ctx = 8192,
    int rope_scaling_type = 0, float rope_yarn_mscale = 1.0f,
    const float* rope_freqs = nullptr, int rope_freqs_len = 0) {
  const int items = M * n_head;
  if (items <= 0) return;
  const int grid = std::min(1024, (items + 7) / 8);
  const float* q_src = q_in_override ? q_in_override : q;
  if (vx::is_fwht_kv(kv_mode) && (head_dim % 128) == 0) {
    k_qkv_prep_q_only<true><<<grid, 256, 0, stream>>>(
        q_src, q, bq, q_norm_w, M, n_head, head_dim, rope_dim,
        rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
        positions, ld_q_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq,
        rope_llama3_orig_ctx, rope_scaling_type, rope_yarn_mscale, rope_freqs, rope_freqs_len);
  } else {
    k_qkv_prep_q_only<false><<<grid, 256, 0, stream>>>(
        q_src, q, bq, q_norm_w, M, n_head, head_dim, rope_dim,
        rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
        positions, ld_q_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq,
        rope_llama3_orig_ctx, rope_scaling_type, rope_yarn_mscale, rope_freqs, rope_freqs_len);
  }
}

// Fast Zero-SMEM Register-Only `head_dim == 128` QK-Norm + NeoX RoPE + KV Cache Write (`30` regs, `1.7x` faster!)
// Optional `q_in != q_out` + `ld_q_in`/`ld_kv_in` supports reading directly from a single contiguous `[M, Q+K+V+Gate]`
// prefill GEMM output buffer while writing compact `[M, n_head*128]` prepped Q for FlashPrefill.
template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0), bool DO_FWHT = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_d128_fast(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int M, int n_head, int n_head_kv, int rope_dim,
    float neg_log2_base_over_denom, float rms_eps, bool norm_add_unit,
    bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192,
    int rope_scaling_type = 0,
    float rope_base = 10000.0f,
    float rope_yarn_mscale = 1.0f,
    const float* __restrict__ rope_freqs = nullptr,
    int rope_freqs_len = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * 128;
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : static_cast<size_t>(n_head_kv) * 128;
  const float ms = (!(rope_freqs != nullptr && rope_freqs_len > 0) && rope_scaling_type == 3) ? rope_yarn_mscale : 1.0f;

  float f0 = 0.0f;
  float f1 = 0.0f;
  if (rope_dim > 0) {
    const float b0 = exp2f(static_cast<float>(2 * lane) * neg_log2_base_over_denom);
    const float b1 = exp2f(static_cast<float>(2 * (lane + 32)) * neg_log2_base_over_denom);
    if (rope_freqs != nullptr && rope_freqs_len > 0) {
      f0 = (lane < rope_freqs_len && rope_freqs[lane] > 0.0f) ? (b0 / rope_freqs[lane]) : b0;
      f1 = ((lane + 32) < rope_freqs_len && rope_freqs[lane + 32] > 0.0f) ? (b1 / rope_freqs[lane + 32]) : b1;
    } else {
      f0 = apply_rope_scaling(
          b0, lane, 64, 128.0f, rope_base,
          rope_scaling_type, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
      f1 = apply_rope_scaling(
          b1, lane + 32, 64, 128.0f, rope_base,
          rope_scaling_type, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
    }
  }

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h_all) * 128;
      float* qh_out = q_out + (static_cast<size_t>(m) * n_head + h_all) * 128;
      float v0 = qh_in[lane], v1 = qh_in[lane + 32], v2 = qh_in[lane + 64], v3 = qh_in[lane + 96];
      if (q_norm_w) {
        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
        const float nw0 = norm_add_unit ? (1.0f + q_norm_w[lane])      : q_norm_w[lane];
        const float nw1 = norm_add_unit ? (1.0f + q_norm_w[lane + 32]) : q_norm_w[lane + 32];
        const float nw2 = norm_add_unit ? (1.0f + q_norm_w[lane + 64]) : q_norm_w[lane + 64];
        const float nw3 = norm_add_unit ? (1.0f + q_norm_w[lane + 96]) : q_norm_w[lane + 96];
        v0 *= inv * nw0; v1 *= inv * nw1; v2 *= inv * nw2; v3 *= inv * nw3;
      }
      if (rope_dim == 128) {
        float s0, c0, s1, c1;
        __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
        __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
        c0 *= ms; s0 *= ms; c1 *= ms; s1 *= ms;
        const float r0 = v0 * c0 - v2 * s0, r2 = v2 * c0 + v0 * s0;
        const float r1 = v1 * c1 - v3 * s1, r3 = v3 * c1 + v1 * s1;
        v0 = r0; v1 = r1; v2 = r2; v3 = r3;
      }
      if constexpr (DO_FWHT) {
        dev_fwht128_warp_strided(v0, v1, v2, v3, lane);
      }
      qh_out[lane] = v0; qh_out[lane + 32] = v1; qh_out[lane + 64] = v2; qh_out[lane + 96] = v3;
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 128;
      const float* vh_in = v_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 128;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 128;

      float k0 = kh_in[lane], k1 = kh_in[lane + 32], k2 = kh_in[lane + 64], k3 = kh_in[lane + 96];
      float v0 = vh_in[lane], v1 = vh_in[lane + 32], v2 = vh_in[lane + 64], v3 = vh_in[lane + 96];
      if constexpr (DO_FWHT) {
        dev_fwht128_warp_strided(v0, v1, v2, v3, lane);
      }

      if constexpr (KV_FMT == 2) {
        uint8_t* vd = static_cast<uint8_t*>(v_cache_raw) + (elem_off >> 1);
        uint8_t* vs = reinterpret_cast<uint8_t*>(v_scale_cache) + (elem_off >> 4);
        dev_quant_nvfp4_32_warp(v0, lane, vd + 0,  vs + 0);
        dev_quant_nvfp4_32_warp(v1, lane, vd + 16, vs + 2);
        dev_quant_nvfp4_32_warp(v2, lane, vd + 32, vs + 4);
        dev_quant_nvfp4_32_warp(v3, lane, vd + 48, vs + 6);
      } else if constexpr (KV_FMT == 1) {
        float vamax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        int8_t* vd = static_cast<int8_t*>(v_cache_raw) + elem_off;
        vd[lane]      = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * v_inv))));
        vd[lane + 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * v_inv))));
        vd[lane + 64] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v2 * v_inv))));
        vd[lane + 96] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v3 * v_inv))));
      } else {
        __half* vd = static_cast<__half*>(v_cache_raw) + elem_off;
        vd[lane]      = __float2half_rn(v0);
        vd[lane + 32] = __float2half_rn(v1);
        vd[lane + 64] = __float2half_rn(v2);
        vd[lane + 96] = __float2half_rn(v3);
      }

      if (k_norm_w) {
        float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
        const float nw0 = norm_add_unit ? (1.0f + k_norm_w[lane])      : k_norm_w[lane];
        const float nw1 = norm_add_unit ? (1.0f + k_norm_w[lane + 32]) : k_norm_w[lane + 32];
        const float nw2 = norm_add_unit ? (1.0f + k_norm_w[lane + 64]) : k_norm_w[lane + 64];
        const float nw3 = norm_add_unit ? (1.0f + k_norm_w[lane + 96]) : k_norm_w[lane + 96];
        k0 *= inv * nw0; k1 *= inv * nw1; k2 *= inv * nw2; k3 *= inv * nw3;
      }
      if (rope_dim == 128) {
        float s0, c0, s1, c1;
        __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
        __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
        c0 *= ms; s0 *= ms; c1 *= ms; s1 *= ms;
        const float rk0 = k0 * c0 - k2 * s0, rk2 = k2 * c0 + k0 * s0;
        const float rk1 = k1 * c1 - k3 * s1, rk3 = k3 * c1 + k1 * s1;
        k0 = rk0; k1 = rk1; k2 = rk2; k3 = rk3;
      }
      if constexpr (DO_FWHT) {
        dev_fwht128_warp_strided(k0, k1, k2, k3, lane);
      }
      if constexpr (KV_FMT == 2) {
        uint8_t* kd = static_cast<uint8_t*>(k_cache_raw) + (elem_off >> 1);
        uint8_t* ks = reinterpret_cast<uint8_t*>(k_scale_cache) + (elem_off >> 4);
        dev_quant_nvfp4_32_warp(k0, lane, kd + 0,  ks + 0);
        dev_quant_nvfp4_32_warp(k1, lane, kd + 16, ks + 2);
        dev_quant_nvfp4_32_warp(k2, lane, kd + 32, ks + 4);
        dev_quant_nvfp4_32_warp(k3, lane, kd + 48, ks + 6);
      } else if constexpr (KV_FMT == 1) {
        float kamax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int8_t* kd = static_cast<int8_t*>(k_cache_raw) + elem_off;
        kd[lane]      = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k0 * k_inv))));
        kd[lane + 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k1 * k_inv))));
        kd[lane + 64] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k2 * k_inv))));
        kd[lane + 96] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k3 * k_inv))));
      } else {
        __half* kd = static_cast<__half*>(k_cache_raw) + elem_off;
        kd[lane]      = __float2half_rn(k0);
        kd[lane + 32] = __float2half_rn(k1);
        kd[lane + 64] = __float2half_rn(k2);
        kd[lane + 96] = __float2half_rn(k3);
      }
    }
  }
}

// Fast Zero-SMEM Register-Only Gemma 4 Local `head_dim == 256` QK-Norm + V-Norm + NeoX RoPE + KV Write (0 B SMEM!)
template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0), bool DO_FWHT = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_gemma4_d256_fast(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int M, int n_head, int n_head_kv,
    float neg_log2_base_over_256, float rms_eps, bool norm_add_unit,
    bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * 256;
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : static_cast<size_t>(n_head_kv) * 256;

  float freq[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    freq[u] = exp2f(static_cast<float>(2 * (lane + u * 32)) * neg_log2_base_over_256);
  }

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h_all) * 256;
      float* qh_out = q_out + (static_cast<size_t>(m) * n_head + h_all) * 256;
      float v[8];
      float sq = 0.0f;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float val = qh_in[lane + u * 32];
        v[u] = val;
        sq += val * val;
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 256.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const float nw = norm_add_unit ? (1.0f + q_norm_w[lane + u * 32]) : q_norm_w[lane + u * 32];
          v[u] *= inv * nw;
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float s, c;
        __sincosf(static_cast<float>(pos) * freq[u], &s, &c);
        const float x0 = v[u], x1 = v[u + 4];
        v[u]     = x0 * c - x1 * s;
        v[u + 4] = x1 * c + x0 * s;
      }
      if constexpr (DO_FWHT) {
        dev_fwht128_warp_strided(v[0], v[1], v[2], v[3], lane);
        dev_fwht128_warp_strided(v[4], v[5], v[6], v[7], lane);
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) qh_out[lane + u * 32] = v[u];
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 256;
      const float* vh_in = v_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 256;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 256;

      float vv[8];
      float vsq = 0.0f;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float val = vh_in[lane + u * 32];
        vv[u] = val;
        vsq += val * val;
      }
      if (has_v_norm) {
        vsq = warp_reduce_sum(vsq);
        const float inv_v = rsqrtf(vsq * (1.0f / 256.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 8; ++u) vv[u] *= inv_v;
      }
      if constexpr (DO_FWHT) {
        dev_fwht128_warp_strided(vv[0], vv[1], vv[2], vv[3], lane);
        dev_fwht128_warp_strided(vv[4], vv[5], vv[6], vv[7], lane);
      }
      if constexpr (KV_FMT == 2) {
        uint8_t* vd = static_cast<uint8_t*>(v_cache_raw) + (elem_off >> 1);
        uint8_t* vs = reinterpret_cast<uint8_t*>(v_scale_cache) + (elem_off >> 4);
#pragma unroll
        for (int u = 0; u < 8; ++u) dev_quant_nvfp4_32_warp(vv[u], lane, vd + u * 16, vs + u * 2);
      } else if constexpr (KV_FMT == 1) {
        float vamax = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) vamax = fmaxf(vamax, fabsf(vv[u]));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        int8_t* vd = static_cast<int8_t*>(v_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          vd[lane + u * 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, vv[u] * v_inv))));
        }
      } else {
        __half* vd = static_cast<__half*>(v_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 8; ++u) vd[lane + u * 32] = __float2half_rn(vv[u]);
      }

      float kv[8];
      float ksq = 0.0f;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float val = kh_in[lane + u * 32];
        kv[u] = val;
        ksq += val * val;
      }
      if (k_norm_w) {
        ksq = warp_reduce_sum(ksq);
        const float inv_k = rsqrtf(ksq * (1.0f / 256.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const float nw = norm_add_unit ? (1.0f + k_norm_w[lane + u * 32]) : k_norm_w[lane + u * 32];
          kv[u] *= inv_k * nw;
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float s, c;
        __sincosf(static_cast<float>(pos) * freq[u], &s, &c);
        const float x0 = kv[u], x1 = kv[u + 4];
        kv[u]     = x0 * c - x1 * s;
        kv[u + 4] = x1 * c + x0 * s;
      }
      if constexpr (DO_FWHT) {
        dev_fwht128_warp_strided(kv[0], kv[1], kv[2], kv[3], lane);
        dev_fwht128_warp_strided(kv[4], kv[5], kv[6], kv[7], lane);
      }
      if constexpr (KV_FMT == 2) {
        uint8_t* kd = static_cast<uint8_t*>(k_cache_raw) + (elem_off >> 1);
        uint8_t* ks = reinterpret_cast<uint8_t*>(k_scale_cache) + (elem_off >> 4);
#pragma unroll
        for (int u = 0; u < 8; ++u) dev_quant_nvfp4_32_warp(kv[u], lane, kd + u * 16, ks + u * 2);
      } else if constexpr (KV_FMT == 1) {
        float kamax = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) kamax = fmaxf(kamax, fabsf(kv[u]));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int8_t* kd = static_cast<int8_t*>(k_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          kd[lane + u * 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, kv[u] * k_inv))));
        }
      } else {
        __half* kd = static_cast<__half*>(k_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 8; ++u) kd[lane + u * 32] = __float2half_rn(kv[u]);
      }
    }
  }
}

// Fast Zero-SMEM Register-Only Gemma 4 Global `head_dim == 512`, `K == V`, `p-RoPE (rope_dim=128)` Prep + KV Write (0 B SMEM!)
// Only dims [0..63] paired with [256..319] rotate (`2` __sincosf calls/head); V = weightless RMSNorm(K_raw) directly in registers!
template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0), bool DO_FWHT = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_gemma4_d512_keqv_fast(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int M, int n_head, int n_head_kv,
    float neg_log2_base_over_512, float rms_eps, bool norm_add_unit,
    bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * 512;
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : static_cast<size_t>(n_head_kv) * 512;

  const float f0 = exp2f(static_cast<float>(2 * lane) * neg_log2_base_over_512);
  const float f1 = exp2f(static_cast<float>(2 * (lane + 32)) * neg_log2_base_over_512);

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h_all) * 512;
      float* qh_out = q_out + (static_cast<size_t>(m) * n_head + h_all) * 512;
      float v[16];
      float sq = 0.0f;
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const float val = qh_in[lane + u * 32];
        v[u] = val;
        sq += val * val;
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 512.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const float nw = norm_add_unit ? (1.0f + q_norm_w[lane + u * 32]) : q_norm_w[lane + u * 32];
          v[u] *= inv * nw;
        }
      }
      float s0, c0, s1, c1;
      __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
      __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
      const float r0 = v[0] * c0 - v[8] * s0, r8 = v[8] * c0 + v[0] * s0;
      const float r1 = v[1] * c1 - v[9] * s1, r9 = v[9] * c1 + v[1] * s1;
      v[0] = r0; v[8] = r8;
      v[1] = r1; v[9] = r9;
      if constexpr (DO_FWHT) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          dev_fwht128_warp_strided(v[g * 4 + 0], v[g * 4 + 1], v[g * 4 + 2], v[g * 4 + 3], lane);
        }
      }
#pragma unroll
      for (int u = 0; u < 16; ++u) qh_out[lane + u * 32] = v[u];
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 512;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 512;

      float kv[16];
      float ksq = 0.0f;
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const float val = kh_in[lane + u * 32];
        kv[u] = val;
        ksq += val * val;
      }
      ksq = warp_reduce_sum(ksq);
      const float inv_k = rsqrtf(ksq * (1.0f / 512.0f) + rms_eps);

      // Write V = weightless RMSNorm(K_raw) directly from `kv[u] * inv_k`!
      float vv[16];
#pragma unroll
      for (int u = 0; u < 16; ++u) vv[u] = kv[u] * inv_k;
      if constexpr (DO_FWHT) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          dev_fwht128_warp_strided(vv[g * 4 + 0], vv[g * 4 + 1], vv[g * 4 + 2], vv[g * 4 + 3], lane);
        }
      }
      if constexpr (KV_FMT == 2) {
        uint8_t* vd = static_cast<uint8_t*>(v_cache_raw) + (elem_off >> 1);
        uint8_t* vs = reinterpret_cast<uint8_t*>(v_scale_cache) + (elem_off >> 4);
#pragma unroll
        for (int u = 0; u < 16; ++u) dev_quant_nvfp4_32_warp(vv[u], lane, vd + u * 16, vs + u * 2);
      } else if constexpr (KV_FMT == 1) {
        float vamax = 0.0f;
#pragma unroll
        for (int u = 0; u < 16; ++u) vamax = fmaxf(vamax, fabsf(vv[u]));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        int8_t* vd = static_cast<int8_t*>(v_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          vd[lane + u * 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, vv[u] * v_inv))));
        }
      } else {
        __half* vd = static_cast<__half*>(v_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 16; ++u) vd[lane + u * 32] = __float2half_rn(vv[u]);
      }

      if (k_norm_w) {
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const float nw = norm_add_unit ? (1.0f + k_norm_w[lane + u * 32]) : k_norm_w[lane + u * 32];
          kv[u] *= inv_k * nw;
        }
      }
      float s0, c0, s1, c1;
      __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
      __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
      const float r0 = kv[0] * c0 - kv[8] * s0, r8 = kv[8] * c0 + kv[0] * s0;
      const float r1 = kv[1] * c1 - kv[9] * s1, r9 = kv[9] * c1 + kv[1] * s1;
      kv[0] = r0; kv[8] = r8;
      kv[1] = r1; kv[9] = r9;
      if constexpr (DO_FWHT) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          dev_fwht128_warp_strided(kv[g * 4 + 0], kv[g * 4 + 1], kv[g * 4 + 2], kv[g * 4 + 3], lane);
        }
      }

      if constexpr (KV_FMT == 2) {
        uint8_t* kd = static_cast<uint8_t*>(k_cache_raw) + (elem_off >> 1);
        uint8_t* ks = reinterpret_cast<uint8_t*>(k_scale_cache) + (elem_off >> 4);
#pragma unroll
        for (int u = 0; u < 16; ++u) dev_quant_nvfp4_32_warp(kv[u], lane, kd + u * 16, ks + u * 2);
      } else if constexpr (KV_FMT == 1) {
        float kamax = 0.0f;
#pragma unroll
        for (int u = 0; u < 16; ++u) kamax = fmaxf(kamax, fabsf(kv[u]));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int8_t* kd = static_cast<int8_t*>(k_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          kd[lane + u * 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, kv[u] * k_inv))));
        }
      } else {
        __half* kd = static_cast<__half*>(k_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 16; ++u) kd[lane + u * 32] = __float2half_rn(kv[u]);
      }
    }
  }
}

template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0), bool DO_FWHT = false>
inline void launch_qkv_prep_and_cache_write(
    cudaStream_t stream, int prep_grid,
    float* q, const float* k_raw, const float* v_raw,
    const float* bq, const float* bk, const float* bv,
    const float* q_norm_w, const float* k_norm_w,
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* positions, const int32_t* kv_slots,
    void* k_cache_raw, void* v_cache_raw,
    __half* k_scale_cache = nullptr, __half* v_scale_cache = nullptr,
    const float* q_in_override = nullptr, int ld_q_in = 0, int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f, float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f, int rope_llama3_orig_ctx = 8192,
    int rope_scaling_type = 0, float rope_yarn_mscale = 1.0f,
    const float* rope_freqs = nullptr, int rope_freqs_len = 0) {
  if (head_dim == 128 && (rope_dim == 0 || rope_dim == 128) && rope_neox && !rope_proportional &&
      !bq && !bk && !bv && !k_eq_v && !has_v_norm && v_raw != nullptr) {
    const float neg_log2 = (rope_dim > 0 && rope_base > 0.0f) ? (-std::log2(rope_base) / 128.0f) : 0.0f;
    k_qkv_prep_d128_fast<KV_INT8, KV_FMT, DO_FWHT><<<prep_grid, 256, 0, stream>>>(
        q_in_override ? q_in_override : q, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv, rope_dim,
        neg_log2, rms_eps, norm_add_unit, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
        rope_scaling_type, rope_base, rope_yarn_mscale, rope_freqs, rope_freqs_len);
    return;
  }
  const bool no_rope_scaling = (rope_scaling_type == 0) && (rope_freqs == nullptr || rope_freqs_len <= 0);
  if (head_dim == 256 && rope_dim == 256 && rope_base > 0.0f && rope_neox && !rope_proportional &&
      no_rope_scaling && !bq && !bk && !bv && !k_eq_v && v_raw != nullptr) {
    const float neg_log2 = -std::log2(rope_base) / 256.0f;
    k_qkv_prep_gemma4_d256_fast<KV_INT8, KV_FMT, DO_FWHT><<<prep_grid, 256, 0, stream>>>(
        q_in_override ? q_in_override : q, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv,
        neg_log2, rms_eps, norm_add_unit, has_v_norm, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in);
    return;
  }
  if (head_dim == 512 && rope_dim == 128 && rope_base > 0.0f && rope_neox && rope_proportional &&
      no_rope_scaling && !bq && !bk && !bv && k_eq_v) {
    const float neg_log2 = -std::log2(rope_base) / 512.0f;
    k_qkv_prep_gemma4_d512_keqv_fast<KV_INT8, KV_FMT, DO_FWHT><<<prep_grid, 256, 0, stream>>>(
        q_in_override ? q_in_override : q, q, k_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv,
        neg_log2, rms_eps, norm_add_unit, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in);
    return;
  }
  k_qkv_prep_and_cache_write<KV_INT8, KV_FMT, DO_FWHT><<<prep_grid, 256, 0, stream>>>(
      q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
      M, n_head, n_head_kv, head_dim, rope_dim,
      rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
      k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
      positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
      rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
      rope_scaling_type, rope_yarn_mscale, rope_freqs, rope_freqs_len);
}

inline void launch_qkv_prep_and_cache_write_mode(
    vx::KvMode kv_mode,
    cudaStream_t stream, int prep_grid,
    float* q, const float* k_raw, const float* v_raw,
    const float* bq, const float* bk, const float* bv,
    const float* q_norm_w, const float* k_norm_w,
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* positions, const int32_t* kv_slots,
    void* k_cache_raw, void* v_cache_raw,
    __half* k_scale_cache = nullptr, __half* v_scale_cache = nullptr,
    const float* q_in_override = nullptr, int ld_q_in = 0, int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f, float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f, int rope_llama3_orig_ctx = 8192,
    int rope_scaling_type = 0, float rope_yarn_mscale = 1.0f,
    const float* rope_freqs = nullptr, int rope_freqs_len = 0) {
  if (kv_mode == vx::KvMode::NvFp4Fwht && (head_dim % 32) == 0) {
    launch_qkv_prep_and_cache_write<false, 2, true>(
        stream, prep_grid, q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
        M, n_head, n_head_kv, head_dim, rope_dim,
        rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
        k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        q_in_override, ld_q_in, ld_kv_in,
        rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
        rope_scaling_type, rope_yarn_mscale, rope_freqs, rope_freqs_len);
    return;
  }
  if (vx::is_nvfp4_kv(kv_mode) && (head_dim % 32) == 0) {
    launch_qkv_prep_and_cache_write<false, 2, false>(
        stream, prep_grid, q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
        M, n_head, n_head_kv, head_dim, rope_dim,
        rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
        k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        q_in_override, ld_q_in, ld_kv_in,
        rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
        rope_scaling_type, rope_yarn_mscale, rope_freqs, rope_freqs_len);
    return;
  }
  if (kv_mode == vx::KvMode::Int8) {
    launch_qkv_prep_and_cache_write<true, 1, false>(
        stream, prep_grid, q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
        M, n_head, n_head_kv, head_dim, rope_dim,
        rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
        k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        q_in_override, ld_q_in, ld_kv_in,
        rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
        rope_scaling_type, rope_yarn_mscale, rope_freqs, rope_freqs_len);
    return;
  }
  launch_qkv_prep_and_cache_write<false, 0, false>(
      stream, prep_grid, q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
      M, n_head, n_head_kv, head_dim, rope_dim,
      rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
      k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
      positions, kv_slots, k_cache_raw, v_cache_raw, nullptr, nullptr,
      q_in_override, ld_q_in, ld_kv_in,
      rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
      rope_scaling_type, rope_yarn_mscale, rope_freqs, rope_freqs_len);
}

// Fast Specialized `head_dim == 128` Zero-Pre-Barrier Online-Softmax Multi-Warp FlashDecoding (`4.1 KiB` SMEM,
// `float4` conflict-free SMEM merge, pipelined K+V `__ldg` hiding V latency behind `__dp4a`+shfl+`__expf`, ZERO `%`!):
template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(256) k_flash_tree_attention_d128(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    PagedKvParams paged = {}) {
  constexpr int kWarps = 8;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ __align__(16) float s_out[kWarps][128];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * 128;
  const float4 qv = __ldg(reinterpret_cast<const float4*>(q_src) + lane);
  int32_t qp = 0;
  float q_attn_scale = attn_scale;
  if constexpr (KV_FMT == 1) {
    float qmax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
    qmax = warp_reduce_max(qmax);
    const float q_sc = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
    const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
    q_attn_scale = q_sc * attn_scale;
    const int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv.x * q_inv)));
    const int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv.y * q_inv)));
    const int q2 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv.z * q_inv)));
    const int q3 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv.w * q_inv)));
    const uint32_t qpk = (static_cast<uint32_t>(q0) & 0xFFu) |
                         ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                         ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                         ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    qp = static_cast<int32_t>(qpk);
  }

  const int req_slot = paged.d_row_req_slots ? paged.d_row_req_slots[m] : paged.prefill_req_slot;
  const int eff_prefix_len = paged.d_slot_prefix_lens
                                 ? paged.d_slot_prefix_lens[req_slot]
                                 : (prefix_len_ptr ? prefix_len_ptr[0] : prefix_len);
  const int swa_base = (paged.swa_slot_stride > 0) ? (req_slot * paged.swa_slot_stride) : 0;
  const int32_t* slot_pt = (paged.d_page_table != nullptr)
                               ? (paged.d_page_table + static_cast<size_t>(req_slot) * paged.page_table_stride)
                               : nullptr;
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);
  const bool has_softcap = (softcap > 0.0f);

  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * 128;
    if constexpr (KV_FMT == 2) {
      const uint8_t* kh_b = static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1);
      const uint8_t* vh_b = static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1);
      const uint8_t* ks_b = reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4);
      const uint8_t* vs_b = reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4);
      const uint16_t kr2 = __ldg(reinterpret_cast<const uint16_t*>(kh_b) + lane);
      const uint8_t ks_u8 = __ldg(&ks_b[lane >> 2]);
      const uint16_t vr2 = __ldg(reinterpret_cast<const uint16_t*>(vh_b) + lane);
      const uint8_t vs_u8 = __ldg(&vs_b[lane >> 2]);

      const float4 kv4 = nvfp4x4_to_float4_scaled(kr2, fast_ue4m3_to_f32(ks_u8));
      float dot = __fmaf_rn(qv.x, kv4.x, __fmaf_rn(qv.y, kv4.y, __fmaf_rn(qv.z, kv4.z, qv.w * kv4.w)));
      dot = warp_reduce_sum(dot) * attn_scale;
      if (has_softcap) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;

      const float4 vv4 = nvfp4x4_to_float4_scaled(vr2, beta * fast_ue4m3_to_f32(vs_u8));
      o_acc[0] = __fmaf_rn(o_acc[0], alpha, vv4.x);
      o_acc[1] = __fmaf_rn(o_acc[1], alpha, vv4.y);
      o_acc[2] = __fmaf_rn(o_acc[2], alpha, vv4.z);
      o_acc[3] = __fmaf_rn(o_acc[3], alpha, vv4.w);
      m_max = m_new;
    } else if constexpr (KV_FMT == 1) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      // Issue K, V, and both scales upfront so V latency is hidden behind `__dp4a` + shfl + `__expf`!
      const int32_t kw = __ldg(reinterpret_cast<const int32_t*>(kh) + lane);
      const __half ks_h = __ldg(&k_scale_cache[head_idx]);
      const int32_t vw = __ldg(reinterpret_cast<const int32_t*>(vh) + lane);
      const __half vs_h = __ldg(&v_scale_cache[head_idx]);

      int32_t qk_i32 = __dp4a(qp, kw, 0);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
      float dot = static_cast<float>(qk_i32) * (__half2float(ks_h) * q_attn_scale);
      if (has_softcap) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * __half2float(vs_h);
      l_sum = l_sum * alpha + beta;

      const char4 vb = *reinterpret_cast<const char4*>(&vw);
      o_acc[0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[0] * alpha);
      o_acc[1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[1] * alpha);
      o_acc[2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[2] * alpha);
      o_acc[3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[3] * alpha);
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      const uint2 kr = __ldg(reinterpret_cast<const uint2*>(kh) + lane);
      const uint2 vr = __ldg(reinterpret_cast<const uint2*>(vh) + lane);
      const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
      const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
      float dot = __fmaf_rn(qv.x, k01.x, __fmaf_rn(qv.y, k01.y, __fmaf_rn(qv.z, k23.x, qv.w * k23.y)));
      dot = warp_reduce_sum(dot) * attn_scale;
      if (has_softcap) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;

      const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
      const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
      o_acc[0] = __fmaf_rn(beta, v01.x, o_acc[0] * alpha);
      o_acc[1] = __fmaf_rn(beta, v01.y, o_acc[1] * alpha);
      o_acc[2] = __fmaf_rn(beta, v23.x, o_acc[2] * alpha);
      o_acc[3] = __fmaf_rn(beta, v23.y, o_acc[3] * alpha);
      m_max = m_new;
    }
  };

  const int ring_mod = kv_ring_cap;
  if (hist_begin + warp < hist_end) {
    if (!is_sliding && slot_pt != nullptr) {
      for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
        attend_slot((__ldg(&slot_pt[t >> 6]) << 6) | (t & 63));
      }
    } else {
      int slot = is_sliding ? ((hist_begin + warp) % ring_mod) : (hist_begin + warp);
      for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
        attend_slot(is_sliding ? (swa_base + slot) : slot);
        slot += kWarps;
        if (is_sliding && slot >= ring_mod) slot -= ring_mod;
      }
    }
  }

  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  const int seg_off = paged.d_row_seg_start ? paged.d_row_seg_start[m] : 0;
  const int seg_cnt = paged.d_row_seg_len ? paged.d_row_seg_len[m] : M;
  for (int lj = warp; lj < seg_cnt; lj += kWarps) {
    const int j = seg_off + lj;
    const bool visible = tree_mask ? (((mask_m >> lj) & 1u) != 0u) : (j <= m);
    if (visible && positions[j] >= min_pos) {
      const int slot = kv_slots
                           ? kv_slots[j]
                           : resolve_prefill_kv_slot(eff_prefix_len + j, is_sliding, ring_mod, swa_base, slot_pt);
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  reinterpret_cast<float4*>(s_out[warp])[lane] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float4 sv = reinterpret_cast<const float4*>(s_out[w])[lane];
      const float ws = w_scale[w];
      val.x = __fmaf_rn(sv.x, ws, val.x);
      val.y = __fmaf_rn(sv.y, ws, val.y);
      val.z = __fmaf_rn(sv.z, ws, val.z);
      val.w = __fmaf_rn(sv.w, ws, val.w);
    }
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
    *reinterpret_cast<float4*>(dst + lane * 4) =
        make_float4(val.x * inv_sum, val.y * inv_sum, val.z * inv_sum, val.w * inv_sum);
  }
}

// Fast Specialized Zero-Pre-Barrier Register-Pipelined FlashDecoding for Gemma 4 `HEAD_DIM == 256` & `HEAD_DIM == 512`
// (8 KiB SMEM merge, pipelined K+V `__ldg` hiding V latency behind `__dp4a`+shfl+`__expf`, ZERO `%` in SWA loop!).
template <bool KV_INT8, int HEAD_DIM, int WARPS = (HEAD_DIM == 512 ? 4 : 8), int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(WARPS * 32) k_flash_tree_attention_wide(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    PagedKvParams paged = {}) {
  static_assert(HEAD_DIM == 256 || HEAD_DIM == 512, "k_flash_tree_attention_wide requires HEAD_DIM 256 or 512");
  constexpr int kWarps = WARPS;
  constexpr int kN4 = HEAD_DIM / 128;  // 2 for d256, 4 for d512
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ __align__(16) float s_out[kWarps][HEAD_DIM];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float4* q_src4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(m) * n_head + h) * HEAD_DIM);
  float4 qv[kN4];
#pragma unroll
  for (int u = 0; u < kN4; ++u) qv[u] = __ldg(q_src4 + lane * kN4 + u);

  int32_t qp[kN4];
  float q_attn_scale = attn_scale;
  if constexpr (KV_FMT == 1) {
    float qmax = 0.0f;
#pragma unroll
    for (int u = 0; u < kN4; ++u) {
      qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(qv[u].x), fabsf(qv[u].y)), fmaxf(fabsf(qv[u].z), fabsf(qv[u].w))));
    }
    qmax = warp_reduce_max(qmax);
    const float q_sc = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
    const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
    q_attn_scale = q_sc * attn_scale;
#pragma unroll
    for (int u = 0; u < kN4; ++u) {
      const int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].x * q_inv)));
      const int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].y * q_inv)));
      const int q2 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].z * q_inv)));
      const int q3 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].w * q_inv)));
      const uint32_t pk = (static_cast<uint32_t>(q0) & 0xFFu) |
                          ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                          ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                          ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
      qp[u] = static_cast<int32_t>(pk);
    }
  }

  const int req_slot = paged.d_row_req_slots ? paged.d_row_req_slots[m] : paged.prefill_req_slot;
  const int eff_prefix_len = paged.d_slot_prefix_lens
                                 ? paged.d_slot_prefix_lens[req_slot]
                                 : (prefix_len_ptr ? prefix_len_ptr[0] : prefix_len);
  const int swa_base = (paged.swa_slot_stride > 0) ? (req_slot * paged.swa_slot_stride) : 0;
  const int32_t* slot_pt = (paged.d_page_table != nullptr)
                               ? (paged.d_page_table + static_cast<size_t>(req_slot) * paged.page_table_stride)
                               : nullptr;
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);
  const bool has_softcap = (softcap > 0.0f);

  float o_acc[kN4 * 4];
#pragma unroll
  for (int i = 0; i < kN4 * 4; ++i) o_acc[i] = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * HEAD_DIM;
    if constexpr (KV_FMT == 2) {
      const uint8_t* kh_b = static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1);
      const uint8_t* vh_b = static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1);
      const uint8_t* ks_b = reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4);
      const uint8_t* vs_b = reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4);
      uint16_t kr2[kN4], vr2[kN4];
      const int blk_idx = (HEAD_DIM == 512) ? lane : (lane >> 1);
      const uint8_t ks_u8 = __ldg(&ks_b[blk_idx]);
      const uint8_t vs_u8 = __ldg(&vs_b[blk_idx]);
      if constexpr (HEAD_DIM == 512) {
        const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(kh_b) + lane);
        const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(vh_b) + lane);
        kr2[0] = static_cast<uint16_t>(k2.x & 0xFFFFu);
        kr2[1] = static_cast<uint16_t>(k2.x >> 16);
        kr2[2] = static_cast<uint16_t>(k2.y & 0xFFFFu);
        kr2[3] = static_cast<uint16_t>(k2.y >> 16);
        vr2[0] = static_cast<uint16_t>(v2.x & 0xFFFFu);
        vr2[1] = static_cast<uint16_t>(v2.x >> 16);
        vr2[2] = static_cast<uint16_t>(v2.y & 0xFFFFu);
        vr2[3] = static_cast<uint16_t>(v2.y >> 16);
      } else {
        const uint32_t k1 = __ldg(reinterpret_cast<const uint32_t*>(kh_b) + lane);
        const uint32_t v1 = __ldg(reinterpret_cast<const uint32_t*>(vh_b) + lane);
        kr2[0] = static_cast<uint16_t>(k1 & 0xFFFFu);
        kr2[1] = static_cast<uint16_t>(k1 >> 16);
        vr2[0] = static_cast<uint16_t>(v1 & 0xFFFFu);
        vr2[1] = static_cast<uint16_t>(v1 >> 16);
      }
      const float ks_f = fast_ue4m3_to_f32(ks_u8);
      float dot = 0.0f;
#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const float4 kv4 = nvfp4x4_to_float4_scaled(kr2[u], ks_f);
        dot = __fmaf_rn(qv[u].x, kv4.x, __fmaf_rn(qv[u].y, kv4.y, __fmaf_rn(qv[u].z, kv4.z, __fmaf_rn(qv[u].w, kv4.w, dot))));
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (has_softcap) dot = softcap * fast_tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * fast_ue4m3_to_f32(vs_u8);
      l_sum = l_sum * alpha + beta;

#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const float4 vv4 = nvfp4x4_to_float4_scaled(vr2[u], beta_vs);
        o_acc[u * 4 + 0] = __fmaf_rn(o_acc[u * 4 + 0], alpha, vv4.x);
        o_acc[u * 4 + 1] = __fmaf_rn(o_acc[u * 4 + 1], alpha, vv4.y);
        o_acc[u * 4 + 2] = __fmaf_rn(o_acc[u * 4 + 2], alpha, vv4.z);
        o_acc[u * 4 + 3] = __fmaf_rn(o_acc[u * 4 + 3], alpha, vv4.w);
      }
      m_max = m_new;
    } else if constexpr (KV_FMT == 1) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      int32_t kw[kN4], vw[kN4];
      const __half ks_h = __ldg(&k_scale_cache[head_idx]);
      const __half vs_h = __ldg(&v_scale_cache[head_idx]);
      if constexpr (HEAD_DIM == 512) {
        const int4 k4 = __ldg(reinterpret_cast<const int4*>(kh) + lane);
        const int4 v4 = __ldg(reinterpret_cast<const int4*>(vh) + lane);
        kw[0] = k4.x; kw[1] = k4.y; kw[2] = k4.z; kw[3] = k4.w;
        vw[0] = v4.x; vw[1] = v4.y; vw[2] = v4.z; vw[3] = v4.w;
      } else {
        const int2 k2 = __ldg(reinterpret_cast<const int2*>(kh) + lane);
        const int2 v2 = __ldg(reinterpret_cast<const int2*>(vh) + lane);
        kw[0] = k2.x; kw[1] = k2.y;
        vw[0] = v2.x; vw[1] = v2.y;
      }
      int32_t qk_i32 = 0;
#pragma unroll
      for (int u = 0; u < kN4; ++u) qk_i32 = __dp4a(qp[u], kw[u], qk_i32);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
      float dot = static_cast<float>(qk_i32) * (__half2float(ks_h) * q_attn_scale);
      if (has_softcap) dot = softcap * fast_tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * __half2float(vs_h);
      l_sum = l_sum * alpha + beta;

#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const char4 vb = *reinterpret_cast<const char4*>(&vw[u]);
        o_acc[u * 4 + 0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[u * 4 + 0] * alpha);
        o_acc[u * 4 + 1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[u * 4 + 1] * alpha);
        o_acc[u * 4 + 2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[u * 4 + 2] * alpha);
        o_acc[u * 4 + 3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[u * 4 + 3] * alpha);
      }
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      uint4 kr[kN4 / 2], vr[kN4 / 2];
#pragma unroll
      for (int g = 0; g < kN4 / 2; ++g) {
        kr[g] = __ldg(reinterpret_cast<const uint4*>(kh) + lane * (kN4 / 2) + g);
        vr[g] = __ldg(reinterpret_cast<const uint4*>(vh) + lane * (kN4 / 2) + g);
      }
      float dot = 0.0f;
#pragma unroll
      for (int g = 0; g < kN4 / 2; ++g) {
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kr[g].x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kr[g].y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kr[g].z));
        const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kr[g].w));
        const float4 qa = qv[g * 2 + 0];
        const float4 qb = qv[g * 2 + 1];
        dot = __fmaf_rn(qa.x, k0.x, __fmaf_rn(qa.y, k0.y, __fmaf_rn(qa.z, k1.x, __fmaf_rn(qa.w, k1.y, dot))));
        dot = __fmaf_rn(qb.x, k2.x, __fmaf_rn(qb.y, k2.y, __fmaf_rn(qb.z, k3.x, __fmaf_rn(qb.w, k3.y, dot))));
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (has_softcap) dot = softcap * fast_tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;

#pragma unroll
      for (int g = 0; g < kN4 / 2; ++g) {
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vr[g].x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vr[g].y));
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vr[g].z));
        const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vr[g].w));
        const int b = g * 8;
        o_acc[b + 0] = __fmaf_rn(beta, v0.x, o_acc[b + 0] * alpha);
        o_acc[b + 1] = __fmaf_rn(beta, v0.y, o_acc[b + 1] * alpha);
        o_acc[b + 2] = __fmaf_rn(beta, v1.x, o_acc[b + 2] * alpha);
        o_acc[b + 3] = __fmaf_rn(beta, v1.y, o_acc[b + 3] * alpha);
        o_acc[b + 4] = __fmaf_rn(beta, v2.x, o_acc[b + 4] * alpha);
        o_acc[b + 5] = __fmaf_rn(beta, v2.y, o_acc[b + 5] * alpha);
        o_acc[b + 6] = __fmaf_rn(beta, v3.x, o_acc[b + 6] * alpha);
        o_acc[b + 7] = __fmaf_rn(beta, v3.y, o_acc[b + 7] * alpha);
      }
      m_max = m_new;
    }
  };

  const int ring_mod = kv_ring_cap;
  if (hist_begin + warp < hist_end) {
    if (!is_sliding && slot_pt != nullptr) {
      for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
        attend_slot((__ldg(&slot_pt[t >> 6]) << 6) | (t & 63));
      }
    } else {
      int slot = is_sliding ? ((hist_begin + warp) % ring_mod) : (hist_begin + warp);
      for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
        attend_slot(is_sliding ? (swa_base + slot) : slot);
        slot += kWarps;
        if (is_sliding && slot >= ring_mod) slot -= ring_mod;
      }
    }
  }

  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  const int seg_off = paged.d_row_seg_start ? paged.d_row_seg_start[m] : 0;
  const int seg_cnt = paged.d_row_seg_len ? paged.d_row_seg_len[m] : M;
  for (int lj = warp; lj < seg_cnt; lj += kWarps) {
    const int j = seg_off + lj;
    const bool visible = tree_mask ? (((mask_m >> lj) & 1u) != 0u) : (j <= m);
    if (visible && positions[j] >= min_pos) {
      const int slot = kv_slots
                           ? kv_slots[j]
                           : resolve_prefill_kv_slot(eff_prefix_len + j, is_sliding, ring_mod, swa_base, slot_pt);
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  float4* sout4 = reinterpret_cast<float4*>(s_out[warp]);
#pragma unroll
  for (int u = 0; u < kN4; ++u) {
    sout4[lane * kN4 + u] = make_float4(o_acc[u * 4 + 0], o_acc[u * 4 + 1], o_acc[u * 4 + 2], o_acc[u * 4 + 3]);
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float4* dst4 = reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(m) * n_head + h) * HEAD_DIM);
#pragma unroll
    for (int u = 0; u < kN4; ++u) {
      float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float4 sv = reinterpret_cast<const float4*>(s_out[w])[lane * kN4 + u];
        const float ws = w_scale[w];
        val.x = __fmaf_rn(sv.x, ws, val.x);
        val.y = __fmaf_rn(sv.y, ws, val.y);
        val.z = __fmaf_rn(sv.z, ws, val.z);
        val.w = __fmaf_rn(sv.w, ws, val.w);
      }
      dst4[lane * kN4 + u] = make_float4(val.x * inv_sum, val.y * inv_sum, val.z * inv_sum, val.w * inv_sum);
    }
  }
}

// Long-Context Split-KV FlashDecoding (`HEAD_DIM = 128, 256, 512`, CUDA-Graph safe via `prefix_len_ptr`!)
// Saturates all 84-170 SMs on RTX 5080/5090 even at `M=1` on Gemma 4's Global `head_dim=512` (`n_head=32`) layers!
template <bool KV_INT8, int HEAD_DIM, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(128) k_flash_decode_splitkv_stage1(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv, int num_splits,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ part_out,     // [M * n_head * num_splits, HEAD_DIM] (normalized per-split outputs)
    float2* __restrict__ part_ml,     // [M * n_head * num_splits] = {g_max, g_sum}
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    PagedKvParams paged = {}) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256 || HEAD_DIM == 512, "Split-KV supports HEAD_DIM 128/256/512");
  constexpr int kWarps = 4;
  constexpr int kN4 = HEAD_DIM / 128;  // 1, 2, or 4
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ __align__(16) float s_out[kWarps][HEAD_DIM];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int split_id = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const size_t part_idx = (static_cast<size_t>(m) * n_head + h) * num_splits + split_id;

  const int req_slot = paged.d_row_req_slots ? paged.d_row_req_slots[m] : paged.prefill_req_slot;
  const int eff_prefix_len = paged.d_slot_prefix_lens
                                 ? paged.d_slot_prefix_lens[req_slot]
                                 : (prefix_len_ptr ? prefix_len_ptr[0] : prefix_len);
  const int swa_base = (paged.swa_slot_stride > 0) ? (req_slot * paged.swa_slot_stride) : 0;
  const int32_t* slot_pt = (paged.d_page_table != nullptr)
                               ? (paged.d_page_table + static_cast<size_t>(req_slot) * paged.page_table_stride)
                               : nullptr;
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);
  const int total_hist = max(0, hist_end - hist_begin);
  const int chunk = (total_hist + num_splits - 1) / num_splits;
  const int s_begin = hist_begin + split_id * chunk;
  const int s_end = min(hist_end, s_begin + chunk);

  if (s_begin >= s_end && split_id != 0) {
    if (tid == 0) part_ml[part_idx] = make_float2(-1e30f, 0.0f);
    return;
  }

  const float4* q_src4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(m) * n_head + h) * HEAD_DIM);
  float4 qv[kN4];
#pragma unroll
  for (int u = 0; u < kN4; ++u) qv[u] = __ldg(q_src4 + lane * kN4 + u);

  int32_t qp[kN4];
  float q_attn_scale = attn_scale;
  if constexpr (KV_FMT == 1) {
    float qmax = 0.0f;
#pragma unroll
    for (int u = 0; u < kN4; ++u) {
      qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(qv[u].x), fabsf(qv[u].y)), fmaxf(fabsf(qv[u].z), fabsf(qv[u].w))));
    }
    qmax = warp_reduce_max(qmax);
    const float q_sc = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
    const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
    q_attn_scale = q_sc * attn_scale;
#pragma unroll
    for (int u = 0; u < kN4; ++u) {
      const int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].x * q_inv)));
      const int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].y * q_inv)));
      const int q2 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].z * q_inv)));
      const int q3 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].w * q_inv)));
      const uint32_t pk = (static_cast<uint32_t>(q0) & 0xFFu) |
                          ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                          ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                          ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
      qp[u] = static_cast<int32_t>(pk);
    }
  }

  const bool has_softcap = (softcap > 0.0f);
  float o_acc[kN4 * 4];
#pragma unroll
  for (int i = 0; i < kN4 * 4; ++i) o_acc[i] = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * HEAD_DIM;
    if constexpr (KV_FMT == 2) {
      const uint8_t* kh_b = static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1);
      const uint8_t* vh_b = static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1);
      const uint8_t* ks_b = reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4);
      const uint8_t* vs_b = reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4);
      uint16_t kr2[kN4], vr2[kN4];
      const int blk_idx = (lane * kN4) >> 2;
      const uint8_t ks_u8 = __ldg(&ks_b[blk_idx]);
      const uint8_t vs_u8 = __ldg(&vs_b[blk_idx]);
#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        kr2[u] = __ldg(reinterpret_cast<const uint16_t*>(kh_b) + lane * kN4 + u);
        vr2[u] = __ldg(reinterpret_cast<const uint16_t*>(vh_b) + lane * kN4 + u);
      }
      const float ks_f = fast_ue4m3_to_f32(ks_u8);
      float dot = 0.0f;
#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const float4 kv4 = nvfp4x4_to_float4_scaled(kr2[u], ks_f);
        dot = __fmaf_rn(qv[u].x, kv4.x, __fmaf_rn(qv[u].y, kv4.y, __fmaf_rn(qv[u].z, kv4.z, __fmaf_rn(qv[u].w, kv4.w, dot))));
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (has_softcap) dot = softcap * fast_tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * fast_ue4m3_to_f32(vs_u8);
      l_sum = l_sum * alpha + beta;

#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const float4 vv4 = nvfp4x4_to_float4_scaled(vr2[u], beta_vs);
        o_acc[u * 4 + 0] = __fmaf_rn(o_acc[u * 4 + 0], alpha, vv4.x);
        o_acc[u * 4 + 1] = __fmaf_rn(o_acc[u * 4 + 1], alpha, vv4.y);
        o_acc[u * 4 + 2] = __fmaf_rn(o_acc[u * 4 + 2], alpha, vv4.z);
        o_acc[u * 4 + 3] = __fmaf_rn(o_acc[u * 4 + 3], alpha, vv4.w);
      }
      m_max = m_new;
    } else if constexpr (KV_FMT == 1) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      int32_t kw[kN4], vw[kN4];
      const __half ks_h = __ldg(&k_scale_cache[head_idx]);
      const __half vs_h = __ldg(&v_scale_cache[head_idx]);
      if constexpr (HEAD_DIM == 512) {
        const int4 k4 = __ldg(reinterpret_cast<const int4*>(kh) + lane);
        const int4 v4 = __ldg(reinterpret_cast<const int4*>(vh) + lane);
        kw[0] = k4.x; kw[1] = k4.y; kw[2] = k4.z; kw[3] = k4.w;
        vw[0] = v4.x; vw[1] = v4.y; vw[2] = v4.z; vw[3] = v4.w;
      } else if constexpr (HEAD_DIM == 256) {
        const int2 k2 = __ldg(reinterpret_cast<const int2*>(kh) + lane);
        const int2 v2 = __ldg(reinterpret_cast<const int2*>(vh) + lane);
        kw[0] = k2.x; kw[1] = k2.y;
        vw[0] = v2.x; vw[1] = v2.y;
      } else {
        kw[0] = __ldg(reinterpret_cast<const int32_t*>(kh) + lane);
        vw[0] = __ldg(reinterpret_cast<const int32_t*>(vh) + lane);
      }
      int32_t qk_i32 = 0;
#pragma unroll
      for (int u = 0; u < kN4; ++u) qk_i32 = __dp4a(qp[u], kw[u], qk_i32);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
      float dot = static_cast<float>(qk_i32) * (__half2float(ks_h) * q_attn_scale);
      if (has_softcap) dot = softcap * fast_tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * __half2float(vs_h);
      l_sum = l_sum * alpha + beta;

#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const char4 vb = *reinterpret_cast<const char4*>(&vw[u]);
        o_acc[u * 4 + 0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[u * 4 + 0] * alpha);
        o_acc[u * 4 + 1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[u * 4 + 1] * alpha);
        o_acc[u * 4 + 2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[u * 4 + 2] * alpha);
        o_acc[u * 4 + 3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[u * 4 + 3] * alpha);
      }
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      uint2 kr[kN4], vr[kN4];
#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        kr[u] = __ldg(reinterpret_cast<const uint2*>(kh) + lane * kN4 + u);
        vr[u] = __ldg(reinterpret_cast<const uint2*>(vh) + lane * kN4 + u);
      }
      float dot = 0.0f;
#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kr[u].x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kr[u].y));
        dot = __fmaf_rn(qv[u].x, k0.x, __fmaf_rn(qv[u].y, k0.y, __fmaf_rn(qv[u].z, k1.x, __fmaf_rn(qv[u].w, k1.y, dot))));
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (has_softcap) dot = softcap * fast_tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;

#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vr[u].x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vr[u].y));
        o_acc[u * 4 + 0] = __fmaf_rn(beta, v0.x, o_acc[u * 4 + 0] * alpha);
        o_acc[u * 4 + 1] = __fmaf_rn(beta, v0.y, o_acc[u * 4 + 1] * alpha);
        o_acc[u * 4 + 2] = __fmaf_rn(beta, v1.x, o_acc[u * 4 + 2] * alpha);
        o_acc[u * 4 + 3] = __fmaf_rn(beta, v1.y, o_acc[u * 4 + 3] * alpha);
      }
      m_max = m_new;
    }
  };

  const int ring_mod = kv_ring_cap;
  if (s_begin + warp < s_end) {
    if (!is_sliding && slot_pt != nullptr) {
      for (int t = s_begin + warp; t < s_end; t += kWarps) {
        attend_slot((__ldg(&slot_pt[t >> 6]) << 6) | (t & 63));
      }
    } else {
      int slot = is_sliding ? ((s_begin + warp) % ring_mod) : (s_begin + warp);
      for (int t = s_begin + warp; t < s_end; t += kWarps) {
        attend_slot(is_sliding ? (swa_base + slot) : slot);
        slot += kWarps;
        if (is_sliding && slot >= ring_mod) slot -= ring_mod;
      }
    }
  }

  if (split_id == 0) {
    const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
    const int seg_off = paged.d_row_seg_start ? paged.d_row_seg_start[m] : 0;
    const int seg_cnt = paged.d_row_seg_len ? paged.d_row_seg_len[m] : M;
    for (int lj = warp; lj < seg_cnt; lj += kWarps) {
      const int j = seg_off + lj;
      const bool visible = tree_mask ? (((mask_m >> lj) & 1u) != 0u) : (j <= m);
      if (visible && positions[j] >= min_pos) {
        const int slot = kv_slots
                             ? kv_slots[j]
                             : resolve_prefill_kv_slot(eff_prefix_len + j, is_sliding, ring_mod, swa_base, slot_pt);
        attend_slot(slot);
      }
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  float4* sout4 = reinterpret_cast<float4*>(s_out[warp]);
#pragma unroll
  for (int u = 0; u < kN4; ++u) {
    sout4[lane * kN4 + u] = make_float4(o_acc[u * 4 + 0], o_acc[u * 4 + 1], o_acc[u * 4 + 2], o_acc[u * 4 + 3]);
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    if (lane == 0) part_ml[part_idx] = make_float2(g_max, g_sum);
    if (g_sum > 0.0f) {
      const float inv_sum = 1.0f / g_sum;
      float4* dst4 = reinterpret_cast<float4*>(part_out + part_idx * HEAD_DIM);
#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          const float4 sv = reinterpret_cast<const float4*>(s_out[w])[lane * kN4 + u];
          const float ws = w_scale[w];
          val.x = __fmaf_rn(sv.x, ws, val.x);
          val.y = __fmaf_rn(sv.y, ws, val.y);
          val.z = __fmaf_rn(sv.z, ws, val.z);
          val.w = __fmaf_rn(sv.w, ws, val.w);
        }
        dst4[lane * kN4 + u] = make_float4(val.x * inv_sum, val.y * inv_sum, val.z * inv_sum, val.w * inv_sum);
      }
    }
  }
}

template <int HEAD_DIM>
static __global__ void __launch_bounds__((HEAD_DIM <= 256) ? HEAD_DIM : 256) k_flash_decode_splitkv_reduce(
    const float* __restrict__ part_out,
    const float2* __restrict__ part_ml,
    int n_head, int num_splits,
    float* __restrict__ attn_out) {
  constexpr int kMaxSplits = 32;
  __shared__ float s_w[kMaxSplits];
  __shared__ float s_inv_sum;

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t base_idx = (static_cast<size_t>(m) * n_head + h) * num_splits;

  if (tid == 0) {
    float g_max = -1e30f;
    float2 ml[kMaxSplits];
    for (int s = 0; s < num_splits; ++s) {
      ml[s] = part_ml[base_idx + s];
      if (ml[s].y > 0.0f) g_max = fmaxf(g_max, ml[s].x);
    }
    float g_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float ws = (ml[s].y > 0.0f) ? (ml[s].y * __expf(ml[s].x - g_max)) : 0.0f;
      s_w[s] = ws;
      g_sum += ws;
    }
    s_inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
  }
  __syncthreads();

  const float inv_sum = s_inv_sum;
  float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * HEAD_DIM;
  for (int d = tid; d < HEAD_DIM; d += static_cast<int>(blockDim.x)) {
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float ws = s_w[s];
      if (ws > 0.0f) {
        acc = __fmaf_rn(ws, __ldg(part_out + (base_idx + s) * HEAD_DIM + d), acc);
      }
    }
    dst[d] = acc * inv_sum;
  }
}

// ---- 3. Online-Softmax Multi-Warp FlashDecoding with SWA Ring + Speculative Tree Ancestry Mask ----
template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(256) k_flash_tree_attention(
    const float* __restrict__ q,            // [M, n_head * head_dim]
    const void* __restrict__ k_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half`, `int8_t`, or `nvfp4`)
    const void* __restrict__ v_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half`, `int8_t`, or `nvfp4`)
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    PagedKvParams paged = {}) {
  constexpr int kWarps = 8;
  __shared__ float s_q[512];
  __shared__ int8_t s_q_i8[512];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  if constexpr (KV_FMT == 1) {
    if (warp == 0) {
      float qmax = 0.0f;
      for (int d = lane; d < head_dim; d += 32) qmax = fmaxf(qmax, fabsf(s_q[d]));
      qmax = warp_reduce_max(qmax);
      if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax / 127.0f) : 0.0f;
      const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
      for (int d = lane; d < head_dim; d += 32) {
        const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
        s_q_i8[d] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
  }

  const int req_slot = paged.d_row_req_slots ? paged.d_row_req_slots[m] : paged.prefill_req_slot;
  const int eff_prefix_len = paged.d_slot_prefix_lens
                                 ? paged.d_slot_prefix_lens[req_slot]
                                 : (prefix_len_ptr ? prefix_len_ptr[0] : prefix_len);
  const int swa_base = (paged.swa_slot_stride > 0) ? (req_slot * paged.swa_slot_stride) : 0;
  const int32_t* slot_pt = (paged.d_page_table != nullptr)
                               ? (paged.d_page_table + static_cast<size_t>(req_slot) * paged.page_table_stride)
                               : nullptr;
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  const int n_per_lane = head_dim >> 5;
  const bool vec_dp4a = (KV_FMT == 1) && (head_dim == 128 || head_dim == 256 || head_dim == 512);
  int4 qp4 = make_int4(0, 0, 0, 0);
  float q_attn_scale = attn_scale;
  if constexpr (KV_FMT == 1) {
    q_attn_scale = s_q_scale * attn_scale;
    if (head_dim == 512) {
      qp4 = reinterpret_cast<const int4*>(s_q_i8)[lane];
    } else if (head_dim == 256) {
      const int2 qp2 = reinterpret_cast<const int2*>(s_q_i8)[lane];
      qp4.x = qp2.x;
      qp4.y = qp2.y;
    } else if (head_dim == 128) {
      qp4.x = reinterpret_cast<const int32_t*>(s_q_i8)[lane];
    }
  }

  float o_acc[16] = {};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * head_dim;
    float dot = 0.0f;
    if constexpr (KV_FMT == 2) {
      const uint8_t* kh_b = static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1);
      const uint8_t* vh_b = static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1);
      const uint8_t* ks_b = reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4);
      const uint8_t* vs_b = reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4);
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
        const uint8_t kb = kh_b[d >> 1];
        const uint32_t knib = (d & 1) ? ((kb >> 4) & 0xFu) : (kb & 0xFu);
        const uint16_t kbits = fast_e2m1_to_f16_bits(knib);
        const float kf = __half2float(*reinterpret_cast<const __half*>(&kbits)) * fast_ue4m3_to_f32(ks_b[d >> 4]);
        dot += s_q[d] * kf;
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
        const uint8_t vb = vh_b[d >> 1];
        const uint32_t vnib = (d & 1) ? ((vb >> 4) & 0xFu) : (vb & 0xFu);
        const uint16_t vbits = fast_e2m1_to_f16_bits(vnib);
        const float vf = __half2float(*reinterpret_cast<const __half*>(&vbits)) * fast_ue4m3_to_f32(vs_b[d >> 4]);
        o_acc[u] = o_acc[u] * alpha + beta * vf;
      }
      m_max = m_new;
    } else if constexpr (KV_FMT == 1) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      if (vec_dp4a) {
        int32_t qk_i32 = 0;
        if (head_dim == 512) {
          const int4 kw = reinterpret_cast<const int4*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw.x, 0);
          qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
          qk_i32 = __dp4a(qp4.z, kw.z, qk_i32);
          qk_i32 = __dp4a(qp4.w, kw.w, qk_i32);
        } else if (head_dim == 256) {
          const int2 kw = reinterpret_cast<const int2*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw.x, 0);
          qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
        } else {
          const int32_t kw = reinterpret_cast<const int32_t*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw, 0);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
        }
        dot = static_cast<float>(qk_i32) * (__half2float(k_scale_cache[head_idx]) * q_attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;

        auto acc_v32 = [&](int base, int32_t vw) {
          const char4 vb = *reinterpret_cast<const char4*>(&vw);
          o_acc[base + 0] = o_acc[base + 0] * alpha + beta_vs * static_cast<float>(vb.x);
          o_acc[base + 1] = o_acc[base + 1] * alpha + beta_vs * static_cast<float>(vb.y);
          o_acc[base + 2] = o_acc[base + 2] * alpha + beta_vs * static_cast<float>(vb.z);
          o_acc[base + 3] = o_acc[base + 3] * alpha + beta_vs * static_cast<float>(vb.w);
        };
        if (head_dim == 512) {
          const int4 vw = reinterpret_cast<const int4*>(vh)[lane];
          acc_v32(0, vw.x);
          acc_v32(4, vw.y);
          acc_v32(8, vw.z);
          acc_v32(12, vw.w);
        } else if (head_dim == 256) {
          const int2 vw = reinterpret_cast<const int2*>(vh)[lane];
          acc_v32(0, vw.x);
          acc_v32(4, vw.y);
        } else {
          const int32_t vw = reinterpret_cast<const int32_t*>(vh)[lane];
          acc_v32(0, vw);
        }
        m_max = m_new;
      } else {
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
          dot += s_q[d] * static_cast<float>(kh[d]);
        }
        dot = warp_reduce_sum(dot) * (__half2float(k_scale_cache[head_idx]) * attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;
        for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
          o_acc[u] = o_acc[u] * alpha + beta_vs * static_cast<float>(vh[d]);
        }
        m_max = m_new;
      }
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
        dot += s_q[d] * __half2float(kh[d]);
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
        o_acc[u] = o_acc[u] * alpha + beta * __half2float(vh[d]);
      }
      m_max = m_new;
    }
  };

  // 1) Attend to committed prefix history `[hist_begin, hist_end)`.
  const int ring_mod = kv_ring_cap;
  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    const int slot = resolve_prefill_kv_slot(t, is_sliding, ring_mod, swa_base, slot_pt);
    attend_slot(slot);
  }

  // 2) Attend to in-window tokens `j in [seg_off, seg_off + seg_cnt)`.
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  const int seg_off = paged.d_row_seg_start ? paged.d_row_seg_start[m] : 0;
  const int seg_cnt = paged.d_row_seg_len ? paged.d_row_seg_len[m] : M;
  for (int lj = warp; lj < seg_cnt; lj += kWarps) {
    const int j = seg_off + lj;
    const bool visible = tree_mask ? (((mask_m >> lj) & 1u) != 0u) : (j <= m);
    if (visible && positions[j] >= min_pos) {
      const int slot = kv_slots
                           ? kv_slots[j]
                           : resolve_prefill_kv_slot(eff_prefix_len + j, is_sliding, ring_mod, swa_base, slot_pt);
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if (vec_dp4a) {
    for (int u = 0; u < n_per_lane; ++u) {
      s_out[warp][lane * n_per_lane + u] = o_acc[u];
    }
  } else {
    for (int u = 0, d = lane; d < head_dim; ++u, d += 32) {
      s_out[warp][d] = o_acc[u];
    }
  }
  __syncthreads();

  // Merge warps on Warp 0 via exact LogSumExp.
  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
      float val = 0.0f;
      for (int w = 0; w < kWarps; ++w) val += s_out[w][d] * w_scale[w];
      dst[d] = val * inv_sum;
    }
  }
}

// Fast 0x6400 PRMT + Fused HFMA2 vector INT8 -> scaled FP16x8 conversion (5 FP16x2 ops instead of 8!).
__device__ __forceinline__ uint4 int8x8_to_half8_scaled(uint2 raw8, __half2 sc_h2) {
  const uint32_t u0 = raw8.x ^ 0x80808080u;
  const uint32_t u1 = raw8.y ^ 0x80808080u;
  const uint32_t exp64 = 0x64006400u;
  const uint32_t nb_u = 0xE480E480u;  // FP16(-1152.0 = -(1024 + 128))
  const __half2 neg_bias_sc = __hmul2(*reinterpret_cast<const __half2*>(&nb_u), sc_h2);
  const uint32_t p0 = __byte_perm(u0, exp64, 0x5150u);
  const uint32_t p1 = __byte_perm(u0, exp64, 0x5352u);
  const uint32_t p2 = __byte_perm(u1, exp64, 0x5150u);
  const uint32_t p3 = __byte_perm(u1, exp64, 0x5352u);
  union { uint4 u4; __half2 h2[4]; } out;
  out.h2[0] = __hfma2(*reinterpret_cast<const __half2*>(&p0), sc_h2, neg_bias_sc);
  out.h2[1] = __hfma2(*reinterpret_cast<const __half2*>(&p1), sc_h2, neg_bias_sc);
  out.h2[2] = __hfma2(*reinterpret_cast<const __half2*>(&p2), sc_h2, neg_bias_sc);
  out.h2[3] = __hfma2(*reinterpret_cast<const __half2*>(&p3), sc_h2, neg_bias_sc);
  return out.u4;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void fa_mma_m8n8k4_rc(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fa_mma_m8n8k4_rr(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

// ---- 3a. Volta sm_70 Zero-Spill (`STACK:0`) XOR-Swizzled `m8n8k4` FlashPrefill GQA (`head_dim == 128`, `kBQ=128, kBK=32`, 8 warps) ----
// 8 warps x 16 Q rows/warp = 128 Q rows/CTA (2x less HBM2 KV traffic, 16 warps/SM occupancy!),
// Reverse causal tile scheduling (longest tiles launch first -> zero tail-wave idling),
// XOR-swizzled exact 48.0 KiB SMEM (0-way bank conflicts on Q, K, V, and P -> 2 CTAs/SM on Volta 96 KiB SMEM).
__device__ __forceinline__ int fa_sw128(int r) {
  return (r & 1) | (((r >> 3) & 3) << 1) | (((r >> 1) & 1) << 3);
}
__device__ __forceinline__ int fa_a128(int r, int k) {
  return r * 128 + ((((k >> 2) ^ fa_sw128(r)) << 2) | (k & 3));
}
__device__ __forceinline__ int fa_a32(int r, int k) {
  return r * 32 + ((((k >> 2) ^ ((r >> 1) & 1)) << 2) | (k & 3));
}
__device__ __forceinline__ uint2 fa_l128(const __half* base, int r, int k) {
  return *reinterpret_cast<const uint2*>(base + fa_a128(r, k));
}
__device__ __forceinline__ uint2 fa_l32(const __half* base, int r, int k) {
  return *reinterpret_cast<const uint2*>(base + fa_a32(r, k));
}

struct alignas(16) FlashPrefillSm70D128Smem {
  __half q[128 * 128];   // 32,768 B (fa_a128)
  __half kv[32 * 128];   //  8,192 B (fa_a128)
  __half p[128 * 32];    //  8,192 B (fa_a32)
};
static_assert(sizeof(FlashPrefillSm70D128Smem) == 49152, "FlashPrefillSm70D128Smem must be exact 48 KiB for 2 CTAs/SM");

template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(256, 2) k_flash_prefill_m8n8k4_d128_sm70(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ slot_page_table = nullptr,
    int swa_base_offset = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashPrefillSm70D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  // Reverse Y-block schedule: launch longest causal Q tiles first so short tiles fill the tail wave!
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Stage Q[128][128] into XOR-swizzled sm.q (16 iterations/thread, 0 bank conflicts).
  for (int idx = tid; idx < kBQ * (kD / 4); idx += 256) {
    const int rq = idx >> 5;
    const int d4 = (idx & 31) << 2;
    const int flat_q = base_flat_q + rq;
    uint2 dst_u2 = make_uint2(0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4 qv = __ldg(reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d4));
      __half2 h0 = __floats2half2_rn(qv.x, qv.y);
      __half2 h1 = __floats2half2_rn(qv.z, qv.w);
      dst_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    }
    *reinterpret_cast<uint2*>(sm.q + fa_a128(rq, d4)) = dst_u2;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  float o_acc[2][4][8];
#pragma unroll
  for (int qh = 0; qh < 2; ++qh)
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[qh][g][i] = 0.0f;

  float row_ma[2] = {-1e30f, -1e30f};
  float row_la[2] = {0.0f, 0.0f};
  float row_mb[2] = {-1e30f, -1e30f};
  float row_lb[2] = {0.0f, 0.0f};

  const int t_begin = (cta_t_start / kBK) * kBK;
  const bool no_softcap = (softcap <= 0.0f);

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    const int v_d8 = (tid & 15) << 3;
    // 1. Load K[32][128] into XOR-swizzled sm.kv (2 vectors/thread, 0 bank conflicts).
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t0 + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rk4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1)));
          const uint8_t ks_u8 = __ldg(reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4));
          kv4 = nvfp4x8_to_half8_scaled(rk4, ks_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8))     = make_uint2(kv4.x, kv4.y);
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8 + 4)) = make_uint2(kv4.z, kv4.w);
    }
    __syncthreads();

    // 2. Q * K^T (2x1 K-reuse across qh=0,1; 0 bank conflicts).
    const int qp = (lane >> 2) & 3;
    const int j_row = (lane & 3) + 4 * (lane >> 4);
    float s_acc[2][8] = {};
#pragma unroll 8
    for (int ks = 0; ks < kD / 4; ++ks) {
      const int kk = ks * 4;
      const uint2 kb  = fa_l128(sm.kv, qp * 8 + j_row, kk);
      const uint2 qa0 = fa_l128(sm.q, warp * 16 + j_row, kk);
      const uint2 qa1 = fa_l128(sm.q, warp * 16 + 8 + j_row, kk);
      fa_mma_m8n8k4_rc(s_acc[0], qa0.x, qa0.y, kb.x, kb.y);
      fa_mma_m8n8k4_rc(s_acc[1], qa1.x, qa1.y, kb.x, kb.y);
    }
    __syncthreads();

    // 3. Load V[32][128] into sm.kv right before softmax.
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t0 + k;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rv4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1)));
          const uint8_t vs_u8 = __ldg(reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4));
          vv4 = nvfp4x8_to_half8_scaled(rv4, vs_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8))     = make_uint2(vv4.x, vv4.y);
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8 + 4)) = make_uint2(vv4.z, vv4.w);
    }

    // 4. Online Softmax + write XOR-swizzled sm.p[128][32].
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    const int ra = (lane & 1) + 4 * (lane >> 4);
    const int p_c0 = qp * 8 + (lane & 2);
#pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      float sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3;
      float lma, lmb;
      if (all_in_win) {
        sa0 = s_acc[qh][0] * attn_scale; sa1 = s_acc[qh][1] * attn_scale;
        sa2 = s_acc[qh][4] * attn_scale; sa3 = s_acc[qh][5] * attn_scale;
        sb0 = s_acc[qh][2] * attn_scale; sb1 = s_acc[qh][3] * attn_scale;
        sb2 = s_acc[qh][6] * attn_scale; sb3 = s_acc[qh][7] * attn_scale;
        lma = fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3));
        lmb = fmaxf(fmaxf(sb0, sb1), fmaxf(sb2, sb3));
      } else {
        const int fqa = warp_flat_base + qh * 8 + ra;
        const int fqb = fqa + 2;
        const bool vqa = (fqa < total_q);
        const bool vqb = (fqb < total_q);
        const int pqa = vqa ? (prefix_len + (fqa / gqa)) : -1;
        const int pqb = vqb ? (prefix_len + (fqb / gqa)) : -1;
        const int mpa = is_sliding ? max(0, pqa - sliding_window + 1) : 0;
        const int mpb = is_sliding ? max(0, pqb - sliding_window + 1) : 0;
        const int c_base = t0 + p_c0;
        const int c_off[4] = {0, 1, 4, 5};
        float sa_t[4], sb_t[4];
        lma = -1e30f; lmb = -1e30f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int idx_a = (k < 2) ? k : (k + 2);
          const int t = c_base + c_off[k];
          if (vqa && t < cta_t_end && t >= mpa && t <= pqa) {
            float v = s_acc[qh][idx_a] * attn_scale;
            if (!no_softcap) v = softcap * tanhf(v / softcap);
            sa_t[k] = v; lma = fmaxf(lma, v);
          } else {
            sa_t[k] = -1e30f;
          }
          if (vqb && t < cta_t_end && t >= mpb && t <= pqb) {
            float v = s_acc[qh][idx_a + 2] * attn_scale;
            if (!no_softcap) v = softcap * tanhf(v / softcap);
            sb_t[k] = v; lmb = fmaxf(lmb, v);
          } else {
            sb_t[k] = -1e30f;
          }
        }
        sa0 = sa_t[0]; sa1 = sa_t[1]; sa2 = sa_t[2]; sa3 = sa_t[3];
        sb0 = sb_t[0]; sb1 = sb_t[1]; sb2 = sb_t[2]; sb3 = sb_t[3];
      }
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 4));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 8));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 4));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 8));

      const float new_ma = fmaxf(row_ma[qh], lma);
      const float new_mb = fmaxf(row_mb[qh], lmb);
      const float alpha_a = (new_ma > row_ma[qh] && row_la[qh] > 0.0f) ? __expf(row_ma[qh] - new_ma) : 1.0f;
      const float alpha_b = (new_mb > row_mb[qh] && row_lb[qh] > 0.0f) ? __expf(row_mb[qh] - new_mb) : 1.0f;
      if (alpha_a != 1.0f || alpha_b != 1.0f) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          o_acc[qh][g][0] *= alpha_a; o_acc[qh][g][1] *= alpha_a; o_acc[qh][g][4] *= alpha_a; o_acc[qh][g][5] *= alpha_a;
          o_acc[qh][g][2] *= alpha_b; o_acc[qh][g][3] *= alpha_b; o_acc[qh][g][6] *= alpha_b; o_acc[qh][g][7] *= alpha_b;
        }
      }
      float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
      if (all_in_win) {
        pa0 = __expf(sa0 - new_ma); pa1 = __expf(sa1 - new_ma);
        pa2 = __expf(sa2 - new_ma); pa3 = __expf(sa3 - new_ma);
        pb0 = __expf(sb0 - new_mb); pb1 = __expf(sb1 - new_mb);
        pb2 = __expf(sb2 - new_mb); pb3 = __expf(sb3 - new_mb);
      } else {
        pa0 = (sa0 > -1e29f && new_ma > -1e29f) ? __expf(sa0 - new_ma) : 0.0f;
        pa1 = (sa1 > -1e29f && new_ma > -1e29f) ? __expf(sa1 - new_ma) : 0.0f;
        pa2 = (sa2 > -1e29f && new_ma > -1e29f) ? __expf(sa2 - new_ma) : 0.0f;
        pa3 = (sa3 > -1e29f && new_ma > -1e29f) ? __expf(sa3 - new_ma) : 0.0f;
        pb0 = (sb0 > -1e29f && new_mb > -1e29f) ? __expf(sb0 - new_mb) : 0.0f;
        pb1 = (sb1 > -1e29f && new_mb > -1e29f) ? __expf(sb1 - new_mb) : 0.0f;
        pb2 = (sb2 > -1e29f && new_mb > -1e29f) ? __expf(sb2 - new_mb) : 0.0f;
        pb3 = (sb3 > -1e29f && new_mb > -1e29f) ? __expf(sb3 - new_mb) : 0.0f;
      }
      const int pr_a = warp * 16 + qh * 8 + ra;
      const int pr_b = pr_a + 2;
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0))     = __floats2half2_rn(pa0, pa1);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0 + 4)) = __floats2half2_rn(pa2, pa3);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0))     = __floats2half2_rn(pb0, pb1);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0 + 4)) = __floats2half2_rn(pb2, pb3);

      float pa_sum = (pa0 + pa1) + (pa2 + pa3);
      float pb_sum = (pb0 + pb1) + (pb2 + pb3);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 4);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 8);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 4);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 8);
      row_ma[qh] = new_ma; row_la[qh] = row_la[qh] * alpha_a + pa_sum;
      row_mb[qh] = new_mb; row_lb[qh] = row_lb[qh] * alpha_b + pb_sum;
    }
    __syncthreads();

    // 5. P * V (2x4 V-reuse across qh=0,1; 0 bank conflicts on both sm.p and sm.kv!).
    const int bk_row = lane & 3;
    const int bn_off = 4 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < kBK / 4; ++ks) {
      const int kk = ks * 4;
      const uint2 pa0 = fa_l32(sm.p, warp * 16 + j_row, kk);
      const uint2 pa1 = fa_l32(sm.p, warp * 16 + 8 + j_row, kk);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int d_col = g * 32 + qp * 8 + bn_off;
        const uint2 vb = fa_l128(sm.kv, kk + bk_row, d_col);
        fa_mma_m8n8k4_rr(o_acc[0][g], pa0.x, pa0.y, vb.x, vb.y);
        fa_mma_m8n8k4_rr(o_acc[1][g], pa1.x, pa1.y, vb.x, vb.y);
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize and store both Q-halves.
  const int qp_e = (lane >> 2) & 3;
  const int ra_e = (lane & 1) + 4 * (lane >> 4);
  const int pc0_e = qp_e * 8 + (lane & 2);
#pragma unroll
  for (int qh = 0; qh < 2; ++qh) {
    const float inv_la = (row_la[qh] > 0.0f) ? (1.0f / row_la[qh]) : 0.0f;
    const float inv_lb = (row_lb[qh] > 0.0f) ? (1.0f / row_lb[qh]) : 0.0f;
    const int fqa = warp_flat_base + qh * 8 + ra_e;
    const int fqb = fqa + 2;
    const bool vqa = (fqa < total_q);
    const bool vqb = (fqb < total_q);
    const int qa_m = vqa ? (fqa / gqa) : 0;
    const int qa_h = vqa ? (hkv * gqa + (fqa - qa_m * gqa)) : 0;
    const int qb_m = vqb ? (fqb / gqa) : 0;
    const int qb_h = vqb ? (hkv * gqa + (fqb - qb_m * gqa)) : 0;
    float* out_a = attn_out + (static_cast<size_t>(qa_m) * n_head + qa_h) * kD;
    float* out_b = attn_out + (static_cast<size_t>(qb_m) * n_head + qb_h) * kD;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int c0 = g * 32 + pc0_e;
      if (vqa) {
        out_a[c0 + 0] = o_acc[qh][g][0] * inv_la; out_a[c0 + 1] = o_acc[qh][g][1] * inv_la;
        out_a[c0 + 4] = o_acc[qh][g][4] * inv_la; out_a[c0 + 5] = o_acc[qh][g][5] * inv_la;
      }
      if (vqb) {
        out_b[c0 + 0] = o_acc[qh][g][2] * inv_lb; out_b[c0 + 1] = o_acc[qh][g][3] * inv_lb;
        out_b[c0 + 4] = o_acc[qh][g][6] * inv_lb; out_b[c0 + 5] = o_acc[qh][g][7] * inv_lb;
      }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)slot_page_table; (void)swa_base_offset;
#endif
}

// ---- 3a2. Ampere/Ada/Hopper/Blackwell (`sm_80..sm_120a`) Zero-Spill XOR-Swizzled `m16n8k16` FlashPrefill GQA (`head_dim == 128`) ----
// 8 warps x 16 Q rows/warp = 128 Q rows/CTA, `kBK=32`, reverse causal tile schedule, ZERO `sm.p` SMEM round-trip
// (the `D` accumulator layout of `Q*K^T` matches the `A` fragment layout of `P*V` bit-for-bit in registers!),
// `40.0 KiB` total SMEM (`sm.q` 32 KiB + `sm.kv` 8 KiB) -> guaranteed 2 CTAs/SM (16 warps/SM) with 0 bank conflicts!
__device__ __forceinline__ int fa80_off128(int row, int col_h) {
  return row * 128 + ((((col_h >> 3) ^ (row & 7)) << 3) | (col_h & 7));
}

struct alignas(16) FlashPrefillSm80D128Smem {
  __half q[128 * 128];   // 32,768 B (fa80_off128)
  __half kv[32 * 128];   //  8,192 B (fa80_off128)
};
static_assert(sizeof(FlashPrefillSm80D128Smem) == 40960, "FlashPrefillSm80D128Smem must be exact 40 KiB for 2 CTAs/SM");

template <bool KV_INT8 = false, bool IS_SLIDING = false, bool HAS_SOFTCAP = false, bool HEAD_GROUPED = false, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(256, 2) k_flash_prefill_m16n8k16_d128_sm80(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding_arg, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ slot_page_table = nullptr,
    int swa_base_offset = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  (void)is_sliding_arg;
  static constexpr bool is_sliding = IS_SLIDING;
  static constexpr bool no_softcap = !HAS_SOFTCAP;
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashPrefillSm80D128Smem sm;

  // L2-adaptive grid: `(n_head_kv, n_q_tiles)` when KV fits in L2 (optimal causal wave-tail balance);
  // `(n_q_tiles, n_head_kv)` when KV exceeds L2 (keeps 1 KV head L2-resident across all SMs!).
  const int hkv = static_cast<int>(HEAD_GROUPED ? blockIdx.y : blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_q = HEAD_GROUPED ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                                 : (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y));
  const int base_flat_q = rev_q * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7 (MMA row within 8-row half)
  const int t4 = lane & 3;   // 0..3 (MMA col pair)

  // Cooperatively stage Q[128][128] into XOR-swizzled `sm.q` (8 x `uint4` = 64 `__half` per thread, 0 bank conflicts).
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 256) {
    const int rq = idx >> 4;
    const int d8 = (idx & 15) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qp = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
      // Pre-scale Q by `attn_scale` on Ada/Blackwell so `QK^T` runs at 2x FULL-RATE `mma.m16n8k16.f16.f16`!
      dst.h2[0] = __floats2half2_rn(q0.x * attn_scale, q0.y * attn_scale);
      dst.h2[1] = __floats2half2_rn(q0.z * attn_scale, q0.w * attn_scale);
      dst.h2[2] = __floats2half2_rn(q1.x * attn_scale, q1.y * attn_scale);
      dst.h2[3] = __floats2half2_rn(q1.z * attn_scale, q1.w * attn_scale);
#else
      dst.h2[0] = __floats2half2_rn(q0.x, q0.y);
      dst.h2[1] = __floats2half2_rn(q0.z, q0.w);
      dst.h2[2] = __floats2half2_rn(q1.x, q1.y);
      dst.h2[3] = __floats2half2_rn(q1.z, q1.w);
#endif
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off128(rq, d8)) = dst.u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int pq0 = vq0 ? (prefix_len + (fq0 / gqa)) : -1;
  const int pq1 = vq1 ? (prefix_len + (fq1 / gqa)) : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;

  // Pre-compute `ldmatrix` lane offsets (`0` bank conflicts across all 32 lanes!).
  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;

  float o_acc[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int v_d8 = (tid & 15) << 3;
  const int k_base_tid = tid >> 4;

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    // 1. Load K[32][128] into XOR-swizzled `sm.kv` (2 `uint4` loads/thread, 0 bank conflicts).
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = k_base_tid + u * 16;
      const int t = t0 + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_t_start && t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rk4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1)));
          const uint8_t ks_u8 = __ldg(reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4));
          kv4 = nvfp4x8_to_half8_scaled(rk4, ks_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off128(k, v_d8)) = kv4;
    }
    __syncthreads();

    // 2. Q[16][128] * K[32][128]^T -> `s_acc[4][4]` (`4` x `m16n8k16` tiles, `0` bank conflicts).
    //    On Ada/Blackwell (`sm_89+`), `mma.m16n8k16.f16.f16` runs at 2x FULL-RATE (`104T` 5060 Ti / `419T` 5090)!
    float s_acc[4][4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t s_h2[4][2] = {};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off128(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off128(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(
            s_h2[nt][0], s_h2[nt][1],
            qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
      s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
      s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
    }
#else
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
    }
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off128(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off128(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
            qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#endif
    __syncthreads();

    // 3. Load V[32][128] into `sm.kv` immediately (overlapped with online softmax below before next sync!).
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = k_base_tid + u * 16;
      const int t = t0 + k;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_t_start && t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rv4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1)));
          const uint8_t vs_u8 = __ldg(reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4));
          vv4 = nvfp4x8_to_half8_scaled(rv4, vs_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off128(k, v_d8)) = vv4;
    }

    // 4. Pure-Register Online Softmax + Direct Register `pa[2][4]` Packing (ZERO `sm.p` SMEM round-trip!).
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    float lm0 = -1e30f, lm1 = -1e30f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr float kPostScale = 1.0f;  // `attn_scale` already baked into `sm.q`!
#else
    const float kPostScale = attn_scale;
#endif
    if (all_in_win) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        if (kPostScale != 1.0f) {
          s_acc[nt][0] *= kPostScale; s_acc[nt][1] *= kPostScale;
          s_acc[nt][2] *= kPostScale; s_acc[nt][3] *= kPostScale;
        }
        lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + nt * 8 + 2 * t4 + e;
          if (vq0 && t < cta_t_end && t >= mp0 && t <= pq0) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][e] * kPostScale) : s_acc[nt][e];
            if constexpr (HAS_SOFTCAP) v = softcap * fast_tanhf(v / softcap);
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          if (vq1 && t < cta_t_end && t >= mp1 && t <= pq1) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][2 + e] * kPostScale) : s_acc[nt][2 + e];
            if constexpr (HAS_SOFTCAP) v = softcap * fast_tanhf(v / softcap);
            s_acc[nt][2 + e] = v;
            lm1 = fmaxf(lm1, v);
          } else {
            s_acc[nt][2 + e] = -1e30f;
          }
        }
      }
    }
    // Only 2 shuffles reduce across all 4 lanes of the same Q row (`t4 = 0..3`)!
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

    const float new_m0 = fmaxf(row_m0, lm0);
    const float new_m1 = fmaxf(row_m1, lm1);
    const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? __expf(row_m0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? __expf(row_m1 - new_m1) : 1.0f;
    if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
        o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t pa[2][4];
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      float pv[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int nt = k16 * 2 + j;
        if (all_in_win) {
          pv[j][0] = __expf(s_acc[nt][0] - new_m0);
          pv[j][1] = __expf(s_acc[nt][1] - new_m0);
          pv[j][2] = __expf(s_acc[nt][2] - new_m1);
          pv[j][3] = __expf(s_acc[nt][3] - new_m1);
        } else {
          pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][0] - new_m0) : 0.0f;
          pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][1] - new_m0) : 0.0f;
          pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][2] - new_m1) : 0.0f;
          pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][3] - new_m1) : 0.0f;
        }
        p_sum0 += pv[j][0] + pv[j][1];
        p_sum1 += pv[j][2] + pv[j][3];
      }
      const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
      const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
      const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
      const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
      pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
      pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;

    __syncthreads();  // Wait for `sm.kv` V tile load to finish!

    // 5. P[16][32] * V[32][128] -> `o_acc[16][4]` via `ldmatrix.x4.trans` (`0` bank conflicts, `0` SMEM for P!).
    //    On Ada/Blackwell (`sm_89+`), accumulate each `kBK=32` tile at 2x FULL-RATE `mma.m16n8k16.f16.f16`,
    //    then promote directly into FP32 `o_acc` (0 overflow since P in [0,1], 0 long-context FP16 drift!).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
      uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        uint32_t vb[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off128(k16 * 16 + a_row_off, dg * 16 + a_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(
            ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(
            ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
      }
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
      o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
      o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
      o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
      o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
    }
#else
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
#pragma unroll
      for (int dg = 0; dg < 8; ++dg) {
        uint32_t vb[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off128(k16 * 16 + a_row_off, dg * 16 + a_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
            pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
            pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
      }
    }
#endif
    __syncthreads();
  }

  // Epilogue: normalize and store vectorized `float2` outputs directly from registers.
  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_m0 = fq0 / gqa;
    const int q_h0 = hkv * gqa + (fq0 - q_m0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_m1 = fq1 / gqa;
    const int q_h1 = hkv * gqa + (fq1 - q_m1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding_arg; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)slot_page_table; (void)swa_base_offset;
#endif
}

// ---- 3a2a. Ampere/Ada/Blackwell (`sm_80..sm_121a`) Slot-Grouped Tensor-Core Batched Tree & Ragged-Prefill FlashAttention (`head_dim == 128`) ----
// Groups all `(seg_len * gqa)` queries of each `(slot, hkv)` into `kBQ = 64` Tensor-Core tiles (4 warps = 128 threads, `24.1 KiB` SMEM -> 4 CTAs/SM!),
// loading & dequantizing each K/V 32-token tile EXACTLY ONCE instead of `32x-64x` per-row scalar repeats!
// Supports FP16 / INT8 / NVFP4+FWHT KV, SWA Ring & Paged Global KV, arbitrary Tree/Bidirectional Masks (`<= 32`), and Ragged Multi-Slot Prefill!
struct alignas(16) FlashBatchedTreeSm80D128Smem {
  __half q[64 * 128];     // 16,384 B (fa80_off128)
  __half kv[32 * 128];    //  8,192 B (fa80_off128)
  int32_t win_pos[32];    //    128 B
  int32_t meta_pos[2];    //      8 B ([0]=min_pq, [1]=max_pq)
};

template <bool KV_INT8 = false, bool IS_SLIDING = false, bool HAS_SOFTCAP = false, bool HAS_TREE_MASK = true, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(128, 4) k_flash_batched_tree_m16n8k16_d128_sm80(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ d_kv_slots,
    const uint32_t* __restrict__ d_tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    PagedKvParams paged) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr bool is_sliding = IS_SLIDING;
  static constexpr bool no_softcap = !HAS_SOFTCAP;
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  const int hkv = static_cast<int>(blockIdx.x);
  const int seg_id = static_cast<int>(blockIdx.y);
  const int qt = static_cast<int>(blockIdx.z);
  const int gqa = n_head / n_head_kv;
  const int seg_start = __ldg(&paged.d_seg_starts[seg_id]);
  const int seg_len = __ldg(&paged.d_seg_lens[seg_id]);
  const int total_q = seg_len * gqa;
  const int base_flat_q = qt * kBQ;
  if (seg_len <= 0 || base_flat_q >= total_q) return;

  __shared__ FlashBatchedTreeSm80D128Smem sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;    // 0..7
  const int t4 = lane & 3;    // 0..3

  // 1) Stage Q[64][128] into XOR-swizzled `sm.q` (8 x `uint4` per thread, 0 bank conflicts).
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 4;
    const int d8 = (idx & 15) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int lj = flat_q / gqa;
      const int q_m = seg_start + lj;
      const int q_h = hkv * gqa + (flat_q - lj * gqa);
      const float* qp = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
      dst.h2[0] = __floats2half2_rn(q0.x * attn_scale, q0.y * attn_scale);
      dst.h2[1] = __floats2half2_rn(q0.z * attn_scale, q0.w * attn_scale);
      dst.h2[2] = __floats2half2_rn(q1.x * attn_scale, q1.y * attn_scale);
      dst.h2[3] = __floats2half2_rn(q1.z * attn_scale, q1.w * attn_scale);
#else
      dst.h2[0] = __floats2half2_rn(q0.x, q0.y);
      dst.h2[1] = __floats2half2_rn(q0.z, q0.w);
      dst.h2[2] = __floats2half2_rn(q1.x, q1.y);
      dst.h2[3] = __floats2half2_rn(q1.z, q1.w);
#endif
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off128(rq, d8)) = dst.u4;
  }

  const int lj_lo = base_flat_q / gqa;
  const int lj_hi = min(seg_len - 1, (base_flat_q + kBQ - 1) / gqa);
  if (tid == 0) {
    int pmin = 0x7FFFFFFF;
    int pmax = -1;
    for (int lj = lj_lo; lj <= lj_hi; ++lj) {
      const int p = __ldg(&d_positions[seg_start + lj]);
      if (p < pmin) pmin = p;
      if (p > pmax) pmax = p;
    }
    sm.meta_pos[0] = pmin;
    sm.meta_pos[1] = pmax;
  }
  __syncthreads();

  const int min_pq = sm.meta_pos[0];
  const int max_pq = sm.meta_pos[1];
  const int req_slot = __ldg(&paged.d_row_req_slots[seg_start]);
  const int eff_prefix_len = __ldg(&paged.d_slot_prefix_lens[req_slot]);
  const int swa_base = (paged.swa_slot_stride > 0) ? (req_slot * paged.swa_slot_stride) : 0;
  const int32_t* slot_pt = (paged.d_page_table != nullptr)
                               ? (paged.d_page_table + static_cast<size_t>(req_slot) * paged.page_table_stride)
                               : nullptr;

  const int cta_hist_start = is_sliding ? max(0, min_pq - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_pq + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_pq - sliding_window + 1) : 0;

  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int lj0 = vq0 ? (fq0 / gqa) : 0;
  const int lj1 = vq1 ? (fq1 / gqa) : 0;
  const int m0 = seg_start + lj0;
  const int m1 = seg_start + lj1;
  const int pq0 = vq0 ? __ldg(&d_positions[m0]) : -1;
  const int pq1 = vq1 ? __ldg(&d_positions[m1]) : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;
  const uint32_t mask0 = (HAS_TREE_MASK && vq0 && d_tree_mask) ? __ldg(&d_tree_mask[m0]) : 0u;
  const uint32_t mask1 = (HAS_TREE_MASK && vq1 && d_tree_mask) ? __ldg(&d_tree_mask[m1]) : 0u;

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;
  const int v_d8 = (tid & 15) << 3;
  const int k_base_tid = tid >> 4;  // 0..7 for 128 threads

  float o_acc[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr float kPostScale = 1.0f;
#else
  const float kPostScale = attn_scale;
#endif

  auto load_kv8 = [&](const void* raw, const __half* sc, int slot) -> uint4 {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * kD + v_d8;
    if constexpr (KV_FMT == 2) {
      const uint32_t rk4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(raw) + (elem_off >> 1)));
      const uint8_t ks_u8 = __ldg(reinterpret_cast<const uint8_t*>(sc) + (elem_off >> 4));
      return nvfp4x8_to_half8_scaled(rk4, ks_u8);
    } else if constexpr (KV_FMT == 1) {
      const __half2 ks2 = __half2half2(__ldg(&sc[head_idx]));
      const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(raw) + elem_off));
      return int8x8_to_half8_scaled(rk, ks2);
    } else {
      return __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(raw) + elem_off));
    }
  };

  auto compute_qkt = [&](float (&s_acc)[4][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t s_h2[4][2] = {};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off128(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off128(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(s_h2[nt][0], s_h2[nt][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
      s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
      s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
    }
#else
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
    }
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off128(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off128(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
            qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#endif
  };

  auto compute_pv = [&](const uint32_t (&pa)[2][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
      uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        uint32_t vb[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off128(k16 * 16 + a_row_off, dg * 16 + a_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
      }
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
      o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
      o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
      o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
      o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
    }
#else
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
#pragma unroll
      for (int dg = 0; dg < 8; ++dg) {
        uint32_t vb[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off128(k16 * 16 + a_row_off, dg * 16 + a_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
            pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
            pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
      }
    }
#endif
  };

  auto softmax_pack = [&](const float (&s_acc)[4][4], float lm0, float lm1, bool fast_unmasked, uint32_t (&pa)[2][4]) {
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

    const float new_m0 = fmaxf(row_m0, lm0);
    const float new_m1 = fmaxf(row_m1, lm1);
    const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? __expf(row_m0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? __expf(row_m1 - new_m1) : 1.0f;
    if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
        o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
      }
    }
    float p_sum0 = 0.0f, p_sum1 = 0.0f;
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      float pv[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int nt = k16 * 2 + j;
        if (fast_unmasked) {
          pv[j][0] = __expf(s_acc[nt][0] - new_m0);
          pv[j][1] = __expf(s_acc[nt][1] - new_m0);
          pv[j][2] = __expf(s_acc[nt][2] - new_m1);
          pv[j][3] = __expf(s_acc[nt][3] - new_m1);
        } else {
          pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][0] - new_m0) : 0.0f;
          pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][1] - new_m0) : 0.0f;
          pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][2] - new_m1) : 0.0f;
          pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][3] - new_m1) : 0.0f;
        }
        p_sum0 += pv[j][0] + pv[j][1];
        p_sum1 += pv[j][2] + pv[j][3];
      }
      const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
      const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
      const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
      const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
      pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
      pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;
  };

  // Phase A: Attend to committed prefix history `[cta_hist_start, cta_hist_end)` in `kBK = 32` tiles.
  if (cta_hist_start < cta_hist_end) {
    const int t_begin = (cta_hist_start / kBK) * kBK;
    for (int t0 = t_begin; t0 < cta_hist_end; t0 += kBK) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int k = k_base_tid + u * 8;
        const int t = t0 + k;
        uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
        if (t >= cta_hist_start && t < cta_hist_end) {
          const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base, slot_pt);
          kv4 = load_kv8(k_cache_raw, k_scale_cache, slot);
        }
        *reinterpret_cast<uint4*>(sm.kv + fa80_off128(k, v_d8)) = kv4;
      }
      __syncthreads();

      float s_acc[4][4];
      compute_qkt(s_acc);
      __syncthreads();

#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int k = k_base_tid + u * 8;
        const int t = t0 + k;
        uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
        if (t >= cta_hist_start && t < cta_hist_end) {
          const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base, slot_pt);
          vv4 = load_kv8(v_cache_raw, v_scale_cache, slot);
        }
        *reinterpret_cast<uint4*>(sm.kv + fa80_off128(k, v_d8)) = vv4;
      }

      const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) &&
                              (t0 + kBK <= cta_hist_end) && (t0 + kBK <= min_pq + 1) && all_valid_warp;
      float lm0 = -1e30f, lm1 = -1e30f;
      if (all_in_win) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if (kPostScale != 1.0f) {
            s_acc[nt][0] *= kPostScale; s_acc[nt][1] *= kPostScale;
            s_acc[nt][2] *= kPostScale; s_acc[nt][3] *= kPostScale;
          }
          lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int t = t0 + nt * 8 + 2 * t4 + e;
            if (vq0 && t >= cta_hist_start && t < cta_hist_end && t >= mp0 && t <= pq0) {
              float v = (kPostScale != 1.0f) ? (s_acc[nt][e] * kPostScale) : s_acc[nt][e];
              if constexpr (HAS_SOFTCAP) v = softcap * fast_tanhf(v / softcap);
              s_acc[nt][e] = v;
              lm0 = fmaxf(lm0, v);
            } else {
              s_acc[nt][e] = -1e30f;
            }
            if (vq1 && t >= cta_hist_start && t < cta_hist_end && t >= mp1 && t <= pq1) {
              float v = (kPostScale != 1.0f) ? (s_acc[nt][2 + e] * kPostScale) : s_acc[nt][2 + e];
              if constexpr (HAS_SOFTCAP) v = softcap * fast_tanhf(v / softcap);
              s_acc[nt][2 + e] = v;
              lm1 = fmaxf(lm1, v);
            } else {
              s_acc[nt][2 + e] = -1e30f;
            }
          }
        }
      }
      uint32_t pa[2][4];
      softmax_pack(s_acc, lm0, lm1, all_in_win, pa);
      __syncthreads();
      compute_pv(pa);
      __syncthreads();
    }
  }

  // Phase B: Attend to in-window segment tokens `lj in [0, win_end)` (tree/bidir mask OR causal ragged prefill).
  const int win_end = HAS_TREE_MASK ? seg_len : min(seg_len, lj_hi + 1);
  for (int j0 = 0; j0 < win_end; j0 += kBK) {
    if (tid < kBK) {
      const int lj = j0 + tid;
      sm.win_pos[tid] = (lj < win_end) ? __ldg(&d_positions[seg_start + lj]) : -1;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = k_base_tid + u * 8;
      const int lj = j0 + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (lj < win_end) {
        const int j = seg_start + lj;
        const int slot = d_kv_slots
                             ? __ldg(&d_kv_slots[j])
                             : resolve_prefill_kv_slot(__ldg(&d_positions[j]), is_sliding, kv_ring_cap, swa_base, slot_pt);
        kv4 = load_kv8(k_cache_raw, k_scale_cache, slot);
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off128(k, v_d8)) = kv4;
    }
    __syncthreads();

    float s_acc[4][4];
    compute_qkt(s_acc);
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = k_base_tid + u * 8;
      const int lj = j0 + k;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (lj < win_end) {
        const int j = seg_start + lj;
        const int slot = d_kv_slots
                             ? __ldg(&d_kv_slots[j])
                             : resolve_prefill_kv_slot(__ldg(&d_positions[j]), is_sliding, kv_ring_cap, swa_base, slot_pt);
        vv4 = load_kv8(v_cache_raw, v_scale_cache, slot);
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off128(k, v_d8)) = vv4;
    }

    float lm0 = -1e30f, lm1 = -1e30f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int k = nt * 8 + 2 * t4 + e;
        const int lj = j0 + k;
        const int wpos = sm.win_pos[k];
        const bool vis0 = vq0 && (lj < win_end) && (wpos >= mp0) &&
                          (HAS_TREE_MASK ? (((mask0 >> lj) & 1u) != 0u) : (lj <= lj0));
        if (vis0) {
          float v = (kPostScale != 1.0f) ? (s_acc[nt][e] * kPostScale) : s_acc[nt][e];
          if constexpr (HAS_SOFTCAP) v = softcap * fast_tanhf(v / softcap);
          s_acc[nt][e] = v;
          lm0 = fmaxf(lm0, v);
        } else {
          s_acc[nt][e] = -1e30f;
        }
        const bool vis1 = vq1 && (lj < win_end) && (wpos >= mp1) &&
                          (HAS_TREE_MASK ? (((mask1 >> lj) & 1u) != 0u) : (lj <= lj1));
        if (vis1) {
          float v = (kPostScale != 1.0f) ? (s_acc[nt][2 + e] * kPostScale) : s_acc[nt][2 + e];
          if constexpr (HAS_SOFTCAP) v = softcap * fast_tanhf(v / softcap);
          s_acc[nt][2 + e] = v;
          lm1 = fmaxf(lm1, v);
        } else {
          s_acc[nt][2 + e] = -1e30f;
        }
      }
    }
    uint32_t pa[2][4];
    softmax_pack(s_acc, lm0, lm1, false, pa);
    __syncthreads();
    compute_pv(pa);
    __syncthreads();
  }

  // Epilogue: normalize and write vectorized `float2` outputs directly from registers.
  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_h0 = hkv * gqa + (fq0 - lj0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(m0) * n_head + q_h0) * kD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_h1 = hkv * gqa + (fq1 - lj1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(m1) * n_head + q_h1) * kD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)n_head; (void)n_head_kv;
  (void)attn_scale; (void)softcap; (void)sliding_window; (void)kv_ring_cap;
  (void)d_positions; (void)d_kv_slots; (void)d_tree_mask; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)paged;
#endif
}

// ---- 3a2b. Blackwell / Ampere+ (`sm_80..sm_121a`) 2x-Rate `m16n8k32` `INT8-QK^T + UINT8xINT8-PV` FlashPrefill (`head_dim == 128`, `KV_INT8`) ----
// Executes BOTH `Q*K^T` (`mma.m16n8k32.s32.s8.s8.s32`) AND `P*V` (`mma.m16n8k32.s32.u8.s8.s32`, absorbing `v_scale[t]` algebraically
// into non-negative `P_tilde[i,t] = exp(S[i,t] - m[i]) * v_scale[t]` quantized per-row to full 8-bit `uint8_t [0..255]`) at 2x
// Tensor Core throughput (~196 TOPS on GB10 vs ~98 TFLOPS FP16!), ZERO `int8->fp16` K/V unpacks, and only 22.75 KiB SMEM (`3 CTAs/SM`)!
__device__ __forceinline__ int fa120_off128_b8(int row, int col_b) {
  return row * 128 + ((((col_b >> 4) ^ (row & 7)) << 4) | (col_b & 15));
}

struct alignas(16) FlashPrefillSm120I8D128Smem {
  int8_t q_i8[128 * 128];         // 16,384 B (fa120_off128_b8, 0 bank conflicts)
  union {
    int8_t k_i8[32 * 128];        //  4,096 B (fa120_off128_b8, 0 bank conflicts)
    int8_t vt_i8[128][48];        //  6,144 B (stride 48B = 12 banks -> gcd(12,32)=4 -> 0 bank conflicts for ldmatrix.x4!)
  } u;
  float q_scale[128];             //    512 B (`(qmax / 127.0f) * attn_scale`)
  float k_scale[32];              //    128 B
  float v_scale[32];              //    128 B
};
static_assert(sizeof(FlashPrefillSm120I8D128Smem) == 23296, "FlashPrefillSm120I8D128Smem must be 23,296 B (3-4 CTAs/SM)");

template <bool IS_SLIDING = false, bool HAS_SOFTCAP = false, bool HEAD_GROUPED = false>
static __global__ void __launch_bounds__(256, 3) k_flash_prefill_m16n8k32_i8_d128_sm80(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding_arg, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    const int32_t* __restrict__ slot_page_table = nullptr,
    int swa_base_offset = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  (void)is_sliding_arg;
  static constexpr bool is_sliding = IS_SLIDING;
  static constexpr bool no_softcap = !HAS_SOFTCAP;
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashPrefillSm120I8D128Smem sm;

  const int hkv = static_cast<int>(HEAD_GROUPED ? blockIdx.y : blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_q = HEAD_GROUPED ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                                 : (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y));
  const int base_flat_q = rev_q * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7
  const int t4 = lane & 3;   // 0..3

  // 0. Quantize Q[128][128] ONCE per CTA to signed INT8 `sm.q_i8` + `sm.q_scale` (2 threads per Q row -> 1 shuffle!).
  {
    const int rq = tid >> 1;          // 0..127
    const int half_d = tid & 1;       // 0: cols 0..63, 1: cols 64..127
    const int flat_q = base_flat_q + rq;
    float4 qf[16];
    float qmax = 0.0f;
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4* qp4 = reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + half_d * 64);
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        qf[u] = __ldg(qp4 + u);
        qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(qf[u].x), fabsf(qf[u].y)),
                                 fmaxf(fabsf(qf[u].z), fabsf(qf[u].w))));
      }
    } else {
#pragma unroll
      for (int u = 0; u < 16; ++u) qf[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));
    const float q_sc = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
    const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
    if (half_d == 0) sm.q_scale[rq] = q_sc * attn_scale;

    auto pack_i8x4 = [&](const float4& v) -> uint32_t {
      const int b0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v.x * q_inv)));
      const int b1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v.y * q_inv)));
      const int b2 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v.z * q_inv)));
      const int b3 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v.w * q_inv)));
      return (static_cast<uint32_t>(b0) & 0xFFu) |
             ((static_cast<uint32_t>(b1) & 0xFFu) << 8) |
             ((static_cast<uint32_t>(b2) & 0xFFu) << 16) |
             ((static_cast<uint32_t>(b3) & 0xFFu) << 24);
    };
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
      const uint4 qpk = make_uint4(pack_i8x4(qf[g4 * 4 + 0]),
                                   pack_i8x4(qf[g4 * 4 + 1]),
                                   pack_i8x4(qf[g4 * 4 + 2]),
                                   pack_i8x4(qf[g4 * 4 + 3]));
      *reinterpret_cast<uint4*>(sm.q_i8 + fa120_off128_b8(rq, half_d * 64 + g4 * 16)) = qpk;
    }
  }
  __syncthreads();

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  const int rq0_loc = warp * 16 + g;
  const int rq1_loc = warp * 16 + 8 + g;
  const int fq0 = base_flat_q + rq0_loc;
  const int fq1 = base_flat_q + rq1_loc;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int pq0 = vq0 ? (prefix_len + (fq0 / gqa)) : -1;
  const int pq1 = vq1 ? (prefix_len + (fq1 / gqa)) : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;
  const float q_sc0 = sm.q_scale[rq0_loc];
  const float q_sc1 = sm.q_scale[rq1_loc];

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_b = (a_mat >> 1) * 16;
  const int b_row_off = lane & 7;
  const int b_col_b = ((lane >> 3) & 1) * 16;

  float o_acc[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int k_tok_tid = tid >> 3;       // 0..31 (1 uint4 = 16 int8 per thread!)
  const int k_d16 = (tid & 7) << 4;     // 0, 16, ..., 112
  const int vt_k4 = tid >> 5;           // 0..7 (4 tokens per warp!)
  const int vt_d4 = (tid & 31) << 2;    // 0, 4, ..., 124 (128B coalesced warp read!)

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    // 1. Load raw INT8 `K[32][128]` (1 single `uint4`/thread, ZERO unpack!) + `k_scale[32]` & `v_scale[32]`.
    {
      const int t = t0 + k_tok_tid;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_t_start && t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        kv4 = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const int8_t*>(k_cache_raw) + head_idx * kD + k_d16));
      }
      *reinterpret_cast<uint4*>(sm.u.k_i8 + fa120_off128_b8(k_tok_tid, k_d16)) = kv4;
      if (tid < 32) {
        const int ts = t0 + tid;
        if (ts >= cta_t_start && ts < cta_t_end) {
          const int slot = resolve_prefill_kv_slot(ts, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
          const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
          sm.k_scale[tid] = __half2float(__ldg(&k_scale_cache[head_idx]));
          sm.v_scale[tid] = __half2float(__ldg(&v_scale_cache[head_idx]));
        } else {
          sm.k_scale[tid] = 0.0f;
          sm.v_scale[tid] = 0.0f;
        }
      }
    }
    __syncthreads();

    // 2. `Q[16][128] * K[32][128]^T` at 2x-rate `mma_m16n8k32_s32_s8` (only 4 K-steps instead of 8!).
    int32_t s_i32[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < kD / 32; ++ks) {
      const int kd = ks * 32;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q_i8 + fa120_off128_b8(warp * 16 + a_row_off, kd + a_col_b));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.k_i8 + fa120_off128_b8(nt * 8 + b_row_off, kd + b_col_b));
        vx::gpu::mma_m16n8k32_s32_s8(
            s_i32[nt][0], s_i32[nt][1], s_i32[nt][2], s_i32[nt][3],
            static_cast<int32_t>(qa[0]), static_cast<int32_t>(qa[1]),
            static_cast<int32_t>(qa[2]), static_cast<int32_t>(qa[3]),
            static_cast<int32_t>(kb[0]), static_cast<int32_t>(kb[1]));
      }
    }
    float s_acc[4][4];
    float vs_col[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c_lo = nt * 8 + 2 * t4;
      const float ks0 = sm.k_scale[c_lo + 0];
      const float ks1 = sm.k_scale[c_lo + 1];
      vs_col[nt][0] = sm.v_scale[c_lo + 0];
      vs_col[nt][1] = sm.v_scale[c_lo + 1];
      s_acc[nt][0] = static_cast<float>(s_i32[nt][0]) * (q_sc0 * ks0);
      s_acc[nt][1] = static_cast<float>(s_i32[nt][1]) * (q_sc0 * ks1);
      s_acc[nt][2] = static_cast<float>(s_i32[nt][2]) * (q_sc1 * ks0);
      s_acc[nt][3] = static_cast<float>(s_i32[nt][3]) * (q_sc1 * ks1);
    }
    __syncthreads();

    // 3. Load raw INT8 `V[32][128]` coalesced and 4x4-byte transpose via `__byte_perm` into `sm.u.vt_i8[128][48]`
    //    (overlapped behind online softmax + register `pa` packing!).
    {
      uint32_t r[4] = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int t = t0 + vt_k4 * 4 + j;
        if (t >= cta_t_start && t < cta_t_end) {
          const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
          const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
          r[j] = __ldg(reinterpret_cast<const uint32_t*>(
              static_cast<const int8_t*>(v_cache_raw) + head_idx * kD + vt_d4));
        }
      }
      const uint32_t t01_lo = __byte_perm(r[0], r[1], 0x5140u);
      const uint32_t t23_lo = __byte_perm(r[2], r[3], 0x5140u);
      const uint32_t t01_hi = __byte_perm(r[0], r[1], 0x7362u);
      const uint32_t t23_hi = __byte_perm(r[2], r[3], 0x7362u);
      *reinterpret_cast<uint32_t*>(&sm.u.vt_i8[vt_d4 + 0][vt_k4 * 4]) = __byte_perm(t01_lo, t23_lo, 0x5410u);
      *reinterpret_cast<uint32_t*>(&sm.u.vt_i8[vt_d4 + 1][vt_k4 * 4]) = __byte_perm(t01_lo, t23_lo, 0x7632u);
      *reinterpret_cast<uint32_t*>(&sm.u.vt_i8[vt_d4 + 2][vt_k4 * 4]) = __byte_perm(t01_hi, t23_hi, 0x5410u);
      *reinterpret_cast<uint32_t*>(&sm.u.vt_i8[vt_d4 + 3][vt_k4 * 4]) = __byte_perm(t01_hi, t23_hi, 0x7632u);
    }

    // 4. Online Softmax + Absorbed `v_scale` + 8-bit `uint8_t [0..255]` Register `pa[4]` Packing (`0` SMEM for P!).
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    float lm0 = -1e30f, lm1 = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + nt * 8 + 2 * t4 + e;
          if (vq0 && t < cta_t_end && t >= mp0 && t <= pq0) {
            float v = s_acc[nt][e];
            if constexpr (HAS_SOFTCAP) v = softcap * fast_tanhf(v / softcap);
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          if (vq1 && t < cta_t_end && t >= mp1 && t <= pq1) {
            float v = s_acc[nt][2 + e];
            if constexpr (HAS_SOFTCAP) v = softcap * fast_tanhf(v / softcap);
            s_acc[nt][2 + e] = v;
            lm1 = fmaxf(lm1, v);
          } else {
            s_acc[nt][2 + e] = -1e30f;
          }
        }
      }
    }
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

    const float new_m0 = fmaxf(row_m0, lm0);
    const float new_m1 = fmaxf(row_m1, lm1);
    const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? __expf(row_m0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? __expf(row_m1 - new_m1) : 1.0f;
    if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
        o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    float pt0[4][2], pt1[4][2];
    float pm0 = 0.0f, pm1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float p00, p01, p10, p11;
      if (all_in_win) {
        p00 = __expf(s_acc[nt][0] - new_m0);
        p01 = __expf(s_acc[nt][1] - new_m0);
        p10 = __expf(s_acc[nt][2] - new_m1);
        p11 = __expf(s_acc[nt][3] - new_m1);
      } else {
        p00 = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][0] - new_m0) : 0.0f;
        p01 = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][1] - new_m0) : 0.0f;
        p10 = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][2] - new_m1) : 0.0f;
        p11 = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][3] - new_m1) : 0.0f;
      }
      p_sum0 += p00 + p01;
      p_sum1 += p10 + p11;
      pt0[nt][0] = p00 * vs_col[nt][0];
      pt0[nt][1] = p01 * vs_col[nt][1];
      pt1[nt][0] = p10 * vs_col[nt][0];
      pt1[nt][1] = p11 * vs_col[nt][1];
      pm0 = fmaxf(pm0, fmaxf(pt0[nt][0], pt0[nt][1]));
      pm1 = fmaxf(pm1, fmaxf(pt1[nt][0], pt1[nt][1]));
    }
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
    pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
    pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;

    const float p_sc0 = (pm0 > 1e-20f) ? (pm0 * (1.0f / 255.0f)) : 0.0f;
    const float p_inv0 = (pm0 > 1e-20f) ? (255.0f / pm0) : 0.0f;
    const float p_sc1 = (pm1 > 1e-20f) ? (pm1 * (1.0f / 255.0f)) : 0.0f;
    const float p_inv1 = (pm1 > 1e-20f) ? (255.0f / pm1) : 0.0f;

    auto q_u8x2 = [](float a, float b, float inv) -> uint16_t {
      const uint32_t u0 = static_cast<uint32_t>(__float2int_rn(fminf(255.0f, fmaxf(0.0f, a * inv))));
      const uint32_t u1 = static_cast<uint32_t>(__float2int_rn(fminf(255.0f, fmaxf(0.0f, b * inv))));
      return static_cast<uint16_t>((u0 & 0xFFu) | ((u1 & 0xFFu) << 8));
    };
    const int shf_lo = (g << 2) | ((t4 & 1) << 1);
    auto pack_a_half = [&](uint16_t p_a, uint16_t p_b) -> uint32_t {
      const uint32_t w = static_cast<uint32_t>(p_a) | (static_cast<uint32_t>(p_b) << 16);
      const uint32_t e = __shfl_sync(0xFFFFFFFFu, w, shf_lo);
      const uint32_t o = __shfl_sync(0xFFFFFFFFu, w, shf_lo + 1);
      return ((t4 & 2) == 0) ? ((e & 0xFFFFu) | (o << 16)) : ((e >> 16) | (o & 0xFFFF0000u));
    };
    const uint32_t pa0 = pack_a_half(q_u8x2(pt0[0][0], pt0[0][1], p_inv0), q_u8x2(pt0[1][0], pt0[1][1], p_inv0));
    const uint32_t pa1 = pack_a_half(q_u8x2(pt1[0][0], pt1[0][1], p_inv1), q_u8x2(pt1[1][0], pt1[1][1], p_inv1));
    const uint32_t pa2 = pack_a_half(q_u8x2(pt0[2][0], pt0[2][1], p_inv0), q_u8x2(pt0[3][0], pt0[3][1], p_inv0));
    const uint32_t pa3 = pack_a_half(q_u8x2(pt1[2][0], pt1[2][1], p_inv1), q_u8x2(pt1[3][0], pt1[3][1], p_inv1));

    __syncthreads();  // Wait for `sm.u.vt_i8` V tile load!

    // 5. `P_tilde[16][32] (u8) * V[32][128] (s8)` at 2x-rate `mma_m16n8k32_s32_u8_s8` (only 8 `ldmatrix.x4` + 16 MMAs!).
    const int vt_row_off = (lane & 7) + (((lane >> 4) & 1) << 3);
    const int vt_col_b = ((lane >> 3) & 1) << 4;
#pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
      uint32_t vb[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(vb, &sm.u.vt_i8[dg * 16 + vt_row_off][vt_col_b]);
      int32_t ot0[4] = {0, 0, 0, 0};
      int32_t ot1[4] = {0, 0, 0, 0};
      vx::gpu::mma_m16n8k32_s32_u8_s8(ot0[0], ot0[1], ot0[2], ot0[3], pa0, pa1, pa2, pa3,
                                      static_cast<int32_t>(vb[0]), static_cast<int32_t>(vb[1]));
      vx::gpu::mma_m16n8k32_s32_u8_s8(ot1[0], ot1[1], ot1[2], ot1[3], pa0, pa1, pa2, pa3,
                                      static_cast<int32_t>(vb[2]), static_cast<int32_t>(vb[3]));
      o_acc[dg * 2 + 0][0] = __fmaf_rn(static_cast<float>(ot0[0]), p_sc0, o_acc[dg * 2 + 0][0]);
      o_acc[dg * 2 + 0][1] = __fmaf_rn(static_cast<float>(ot0[1]), p_sc0, o_acc[dg * 2 + 0][1]);
      o_acc[dg * 2 + 0][2] = __fmaf_rn(static_cast<float>(ot0[2]), p_sc1, o_acc[dg * 2 + 0][2]);
      o_acc[dg * 2 + 0][3] = __fmaf_rn(static_cast<float>(ot0[3]), p_sc1, o_acc[dg * 2 + 0][3]);
      o_acc[dg * 2 + 1][0] = __fmaf_rn(static_cast<float>(ot1[0]), p_sc0, o_acc[dg * 2 + 1][0]);
      o_acc[dg * 2 + 1][1] = __fmaf_rn(static_cast<float>(ot1[1]), p_sc0, o_acc[dg * 2 + 1][1]);
      o_acc[dg * 2 + 1][2] = __fmaf_rn(static_cast<float>(ot1[2]), p_sc1, o_acc[dg * 2 + 1][2]);
      o_acc[dg * 2 + 1][3] = __fmaf_rn(static_cast<float>(ot1[3]), p_sc1, o_acc[dg * 2 + 1][3]);
    }
    __syncthreads();
  }

  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_m0 = fq0 / gqa;
    const int q_h0 = hkv * gqa + (fq0 - q_m0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_m1 = fq1 / gqa;
    const int q_h1 = hkv * gqa + (fq1 - q_m1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding_arg; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)slot_page_table; (void)swa_base_offset;
#endif
}

// ---- 3a3. Ampere/Ada/Hopper/Blackwell (`sm_80..sm_121a`) 2x Full-Rate `m16n8k16` FlashPrefill for Gemma 4 `head_dim == 256` ----
// 4 warps x 16 Q rows/warp = 64 Q rows/CTA, `kBK=32`, reverse causal schedule, ZERO `sm.p` SMEM round-trip,
// exact `48.0 KiB` XOR-swizzled dynamic SMEM (`2 CTAs/SM` on Blackwell 100 KiB SMEM!), optional Gemma 4 bidirectional vision blocks!
__device__ __forceinline__ int fa80_off256(int row, int col_h) {
  return row * 256 + ((col_h & 128) | ((((col_h & 127) >> 3) ^ (row & 7)) << 3) | (col_h & 7));
}

struct alignas(16) FlashPrefillSm80D256Smem {
  __half q[64 * 256];    // 32,768 B (fa80_off256)
  __half kv[32 * 256];   // 16,384 B (fa80_off256)
};
static_assert(sizeof(FlashPrefillSm80D256Smem) == 49152, "FlashPrefillSm80D256Smem must be exact 48 KiB");

template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(128, 2) k_flash_prefill_m16n8k16_d256_sm80(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ vision_block_id = nullptr,
    const int32_t* __restrict__ slot_page_table = nullptr,
    int swa_base_offset = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 256;

  extern __shared__ __align__(16) uint8_t raw_d256_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillSm80D256Smem*>(raw_d256_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  // Stage Q[64][256] into XOR-swizzled `sm.q` (16 `uint4` loads/thread, 0 bank conflicts).
  // Pre-scale Q by `0.5f * attn_scale` on sm_89+ for 2x FP16 range headroom at 2x full-rate `mma.f16.f16`.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const float q_pre_sc = 0.5f * attn_scale;
  constexpr float kPostScale = 2.0f;
#else
  constexpr float q_pre_sc = 1.0f;
  const float kPostScale = attn_scale;
#endif
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 5;
    const int d8 = (idx & 31) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qp = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst.h2[0] = __floats2half2_rn(q0.x * q_pre_sc, q0.y * q_pre_sc);
      dst.h2[1] = __floats2half2_rn(q0.z * q_pre_sc, q0.w * q_pre_sc);
      dst.h2[2] = __floats2half2_rn(q1.x * q_pre_sc, q1.y * q_pre_sc);
      dst.h2[3] = __floats2half2_rn(q1.z * q_pre_sc, q1.w * q_pre_sc);
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off256(rq, d8)) = dst.u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  int cta_t_end = min(prefix_len + M, last_pos + 1);
  if (vision_block_id != nullptr && last_pos >= prefix_len) {
    const int lb = vision_block_id[last_pos - prefix_len];
    if (lb >= 0) {
      const int win_end = is_sliding ? min(prefix_len + M, last_pos + sliding_window) : (prefix_len + M);
      while (cta_t_end < win_end && vision_block_id[cta_t_end - prefix_len] == lb) ++cta_t_end;
    }
  }
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const bool no_softcap = (softcap <= 0.0f);

  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int pq0 = vq0 ? (prefix_len + (fq0 / gqa)) : -1;
  const int pq1 = vq1 ? (prefix_len + (fq1 / gqa)) : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;
  const int vb0 = (vision_block_id != nullptr && vq0 && pq0 >= prefix_len) ? vision_block_id[pq0 - prefix_len] : -1;
  const int vb1 = (vision_block_id != nullptr && vq1 && pq1 >= prefix_len) ? vision_block_id[pq1 - prefix_len] : -1;

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;

  float o_acc[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int v_d8 = (tid & 31) << 3;
  const int k_base_tid = tid >> 5;

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    // 1. Load K[32][256] into XOR-swizzled `sm.kv` (8 `uint4` loads/thread, 0 bank conflicts).
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int t = t0 + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_t_start && t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rk4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1)));
          const uint8_t ks_u8 = __ldg(reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4));
          kv4 = nvfp4x8_to_half8_scaled(rk4, ks_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off256(k, v_d8)) = kv4;
    }
    __syncthreads();

    // 2. Q[16][256] * K[32][256]^T -> `s_acc[4][4]`.
    float s_acc[4][4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t s_h2[4][2] = {};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off256(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off256(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(
            s_h2[nt][0], s_h2[nt][1],
            qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
      s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
      s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
    }
#else
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
    }
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off256(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off256(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
            qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#endif
    __syncthreads();

    // 3. Load V[32][256] into `sm.kv` (overlapped with online softmax before next sync!).
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int t = t0 + k;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_t_start && t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rv4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1)));
          const uint8_t vs_u8 = __ldg(reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4));
          vv4 = nvfp4x8_to_half8_scaled(rv4, vs_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off256(k, v_d8)) = vv4;
    }

    // 4. Pure-Register Online Softmax + Direct Register `pa[2][4]` Packing (ZERO `sm.p` SMEM round-trip!).
    const bool all_in_win = (vision_block_id == nullptr) && no_softcap &&
                            (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    float lm0 = -1e30f, lm1 = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        if (kPostScale != 1.0f) {
          s_acc[nt][0] *= kPostScale; s_acc[nt][1] *= kPostScale;
          s_acc[nt][2] *= kPostScale; s_acc[nt][3] *= kPostScale;
        }
        lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + nt * 8 + 2 * t4 + e;
          const int tb = (vision_block_id != nullptr && t >= prefix_len && t < prefix_len + M)
                             ? vision_block_id[t - prefix_len]
                             : -1;
          const bool ok0 = vq0 && model::gemma4_flash_prefill_mask_allows(
                                      t, pq0, mp0, cta_t_end, vb0, tb, is_sliding, sliding_window);
          if (ok0) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][e] * kPostScale) : s_acc[nt][e];
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          const bool ok1 = vq1 && model::gemma4_flash_prefill_mask_allows(
                                      t, pq1, mp1, cta_t_end, vb1, tb, is_sliding, sliding_window);
          if (ok1) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][2 + e] * kPostScale) : s_acc[nt][2 + e];
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            s_acc[nt][2 + e] = v;
            lm1 = fmaxf(lm1, v);
          } else {
            s_acc[nt][2 + e] = -1e30f;
          }
        }
      }
    }
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

    const float new_m0 = fmaxf(row_m0, lm0);
    const float new_m1 = fmaxf(row_m1, lm1);
    const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? __expf(row_m0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? __expf(row_m1 - new_m1) : 1.0f;
    if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
        o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t pa[2][4];
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      float pv[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int nt = k16 * 2 + j;
        if (all_in_win) {
          pv[j][0] = __expf(s_acc[nt][0] - new_m0);
          pv[j][1] = __expf(s_acc[nt][1] - new_m0);
          pv[j][2] = __expf(s_acc[nt][2] - new_m1);
          pv[j][3] = __expf(s_acc[nt][3] - new_m1);
        } else {
          pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][0] - new_m0) : 0.0f;
          pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][1] - new_m0) : 0.0f;
          pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][2] - new_m1) : 0.0f;
          pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][3] - new_m1) : 0.0f;
        }
        p_sum0 += pv[j][0] + pv[j][1];
        p_sum1 += pv[j][2] + pv[j][3];
      }
      const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
      const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
      const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
      const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
      pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
      pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;

    __syncthreads();

    // 5. P[16][32] * V[32][256] -> `o_acc[32][4]` at 2x FULL-RATE `mma.f16.f16` promoted to FP32!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#pragma unroll
    for (int dg = 0; dg < 16; ++dg) {
      uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        uint32_t vb[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off256(k16 * 16 + a_row_off, dg * 16 + a_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(
            ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(
            ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
      }
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
      o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
      o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
      o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
      o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
    }
#else
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
#pragma unroll
      for (int dg = 0; dg < 16; ++dg) {
        uint32_t vb[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off256(k16 * 16 + a_row_off, dg * 16 + a_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
            pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
            pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
      }
    }
#endif
    __syncthreads();
  }

  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_m0 = fq0 / gqa;
    const int q_h0 = hkv * gqa + (fq0 - q_m0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_m1 = fq1 / gqa;
    const int q_h1 = hkv * gqa + (fq1 - q_m1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)vision_block_id; (void)slot_page_table; (void)swa_base_offset;
#endif
}

// ---- 3a4. Ampere/Ada/Hopper/Blackwell (`sm_80..sm_121a`) Split-D 2x Full-Rate `m16n8k16` FlashPrefill for Gemma 4 Global `head_dim == 512` ----
// 8 warps = 4 Q-warpgroups x 2 D-halves (`d=[0..255]` and `d=[256..511]`) -> 64 Q rows/CTA, `kBK=32`,
// `96 KiB` dynamic XOR-swizzled SMEM (unions `kv[32*512]` with `qk_half[4][2][32][16]`), ZERO register spills (`o_acc[32][4]`)!
__device__ __forceinline__ int fa80_off512(int row, int col_h) {
  return row * 512 + ((col_h & 384) | ((((col_h & 127) >> 3) ^ (row & 7)) << 3) | (col_h & 7));
}

struct alignas(16) FlashPrefillSm80D512Smem {
  __half q[64 * 512];              // 65,536 B (fa80_off512)
  union {
    __half kv[32 * 512];           // 32,768 B (fa80_off512; K or V tile)
    float qk_half[4][2][32][16];   // 16,384 B (Split-D QK partial sum exchange, live only between K and V!)
  } u;
};
static_assert(sizeof(FlashPrefillSm80D512Smem) == 98304, "FlashPrefillSm80D512Smem must be exact 96 KiB (<= 99 KiB sm_120 opt-in)");

template <bool KV_INT8 = false, bool HEAD_GROUPED = false, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(256, 1) k_flash_prefill_m16n8k16_d512_sm80(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ slot_page_table = nullptr,
    int swa_base_offset = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 512;

  extern __shared__ __align__(16) uint8_t raw_d512_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillSm80D512Smem*>(raw_d512_smem);

  const int hkv = static_cast<int>(HEAD_GROUPED ? blockIdx.y : blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_q = HEAD_GROUPED ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                                 : (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y));
  const int base_flat_q = rev_q * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;       // 0..7
  const int q_warp = warp >> 1;    // 0..3 (16 Q rows each -> 64 Q rows/CTA)
  const int d_half = warp & 1;     // 0: [0..255], 1: [256..511]
  const int d_base = d_half * 256;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  // Stage Q[64][512] into XOR-swizzled `sm.q` (16 `uint4` loads/thread, 0 bank conflicts).
  // Pre-scale Q by `0.25f * attn_scale` on sm_89+ for 4x FP16 range headroom across 256-dim half-dot.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const float q_pre_sc = 0.25f * attn_scale;
  constexpr float kPostScale = 4.0f;
#else
  constexpr float q_pre_sc = 1.0f;
  const float kPostScale = attn_scale;
#endif
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 256) {
    const int rq = idx >> 6;
    const int d8 = (idx & 63) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qp = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst.h2[0] = __floats2half2_rn(q0.x * q_pre_sc, q0.y * q_pre_sc);
      dst.h2[1] = __floats2half2_rn(q0.z * q_pre_sc, q0.w * q_pre_sc);
      dst.h2[2] = __floats2half2_rn(q1.x * q_pre_sc, q1.y * q_pre_sc);
      dst.h2[3] = __floats2half2_rn(q1.z * q_pre_sc, q1.w * q_pre_sc);
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off512(rq, d8)) = dst.u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + q_warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const bool no_softcap = (softcap <= 0.0f);

  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int pq0 = vq0 ? (prefix_len + (fq0 / gqa)) : -1;
  const int pq1 = vq1 ? (prefix_len + (fq1 / gqa)) : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;

  float o_acc[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int v_d8 = (tid & 63) << 3;
  const int k_base_tid = tid >> 6;

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    // 1. Load K[32][512] into XOR-swizzled `sm.u.kv` (8 `uint4` loads/thread, 0 bank conflicts).
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int t = t0 + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_t_start && t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rk4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1)));
          const uint8_t ks_u8 = __ldg(reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4));
          kv4 = nvfp4x8_to_half8_scaled(rk4, ks_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.u.kv + fa80_off512(k, v_d8)) = kv4;
    }
    __syncthreads();

    // 2. Each D-half warp computes its 256-dim partial `Q[16][256] * K[32][256]^T` -> `s_acc[4][4]`!
    float s_acc[4][4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t s_h2[4][2] = {};
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      const int kd = d_base + ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off512(q_warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.kv + fa80_off512(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(
            s_h2[nt][0], s_h2[nt][1],
            qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
      s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
      s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
    }
#else
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
    }
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      const int kd = d_base + ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off512(q_warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.kv + fa80_off512(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
            qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#endif
    // All warps finished reading `sm.u.kv` (K) -> reuse union slot for `qk_half` peer exchange!
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      *reinterpret_cast<float4*>(&sm.u.qk_half[q_warp][d_half][lane][nt * 4]) =
          make_float4(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
    }
    __syncthreads();

    // 3. Add peer D-half QK partial sum + Pure-Register Online Softmax + Pack `pa[2][4]` directly in registers!
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float4 p = *reinterpret_cast<const float4*>(&sm.u.qk_half[q_warp][1 - d_half][lane][nt * 4]);
      s_acc[nt][0] += p.x; s_acc[nt][1] += p.y; s_acc[nt][2] += p.z; s_acc[nt][3] += p.w;
    }
    __syncthreads();  // All warps finished reading `sm.u.qk_half` -> safe to load V into `sm.u.kv`!

    // 4. Load V[32][512] into `sm.u.kv` (8 `uint4` loads/thread, overlapped with online softmax before next sync!).
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int t = t0 + k;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_t_start && t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rv4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1)));
          const uint8_t vs_u8 = __ldg(reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4));
          vv4 = nvfp4x8_to_half8_scaled(rv4, vs_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.u.kv + fa80_off512(k, v_d8)) = vv4;
    }

    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    float lm0 = -1e30f, lm1 = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        if (kPostScale != 1.0f) {
          s_acc[nt][0] *= kPostScale; s_acc[nt][1] *= kPostScale;
          s_acc[nt][2] *= kPostScale; s_acc[nt][3] *= kPostScale;
        }
        lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + nt * 8 + 2 * t4 + e;
          if (vq0 && t < cta_t_end && t >= mp0 && t <= pq0) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][e] * kPostScale) : s_acc[nt][e];
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          if (vq1 && t < cta_t_end && t >= mp1 && t <= pq1) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][2 + e] * kPostScale) : s_acc[nt][2 + e];
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            s_acc[nt][2 + e] = v;
            lm1 = fmaxf(lm1, v);
          } else {
            s_acc[nt][2 + e] = -1e30f;
          }
        }
      }
    }
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

    const float new_m0 = fmaxf(row_m0, lm0);
    const float new_m1 = fmaxf(row_m1, lm1);
    const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? __expf(row_m0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? __expf(row_m1 - new_m1) : 1.0f;
    if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
        o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t pa[2][4];
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      float pv[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int nt = k16 * 2 + j;
        if (all_in_win) {
          pv[j][0] = __expf(s_acc[nt][0] - new_m0);
          pv[j][1] = __expf(s_acc[nt][1] - new_m0);
          pv[j][2] = __expf(s_acc[nt][2] - new_m1);
          pv[j][3] = __expf(s_acc[nt][3] - new_m1);
        } else {
          pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][0] - new_m0) : 0.0f;
          pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][1] - new_m0) : 0.0f;
          pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][2] - new_m1) : 0.0f;
          pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][3] - new_m1) : 0.0f;
        }
        p_sum0 += pv[j][0] + pv[j][1];
        p_sum1 += pv[j][2] + pv[j][3];
      }
      const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
      const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
      const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
      const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
      pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
      pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }

    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;

    __syncthreads();  // Wait for `sm.u.kv` V[32][512] tile load to finish!

    // 5. P[16][32] * V[32][256] (each warp computes its own 256-dim half `d_base + [0..255]`)!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#pragma unroll
    for (int dg = 0; dg < 16; ++dg) {
      uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        uint32_t vb[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.u.kv + fa80_off512(k16 * 16 + a_row_off, d_base + dg * 16 + a_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
      }
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
      o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
      o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
      o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
      o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
    }
#else
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
#pragma unroll
      for (int dg = 0; dg < 16; ++dg) {
        uint32_t vb[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.u.kv + fa80_off512(k16 * 16 + a_row_off, d_base + dg * 16 + a_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
            pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
            pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
      }
    }
#endif
    __syncthreads();
  }

  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_m0 = fq0 / gqa;
    const int q_h0 = hkv * gqa + (fq0 - q_m0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD + d_base;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_m1 = fq1 / gqa;
    const int q_h1 = hkv * gqa + (fq1 - q_m1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD + d_base;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)slot_page_table; (void)swa_base_offset;
#endif
}

// ---- 3b. Volta sm_70 / Ampere sm_86 Tensor-Core GQA FlashAttention-2 Prefill (`16x16x16` FP16->FP32 WMMA, 64x KV Reuse!) ----
struct alignas(16) FlashPrefillWmmaSmem {
  static constexpr int kBQ = 64;
  static constexpr int kBK = 16;
  static constexpr int kMaxD = 256;
  static constexpr int kPadD = kMaxD + 8;  // 264 `__half` (16B aligned, bank-conflict-free)

  __half q[kBQ][kPadD];
  __half kv[kBK][kPadD];
  float scores[4][16][16];
  __half p[4][16][16];
  float row_m[4][16];
  float row_l[4][16];
  float row_alpha[4][16];
};

template <bool KV_INT8 = false, int FIXED_CHUNKS = 0, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(128, (FIXED_CHUNKS == 16) ? 1 : 2) k_flash_prefill_wmma_gqa(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ slot_page_table = nullptr,
    int swa_base_offset = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  extern __shared__ __align__(16) uint8_t raw_fp_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillWmmaSmem*>(raw_fp_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = static_cast<int>(blockIdx.y) * FlashPrefillWmmaSmem::kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_chunks = (FIXED_CHUNKS > 0) ? FIXED_CHUNKS : (head_dim >> 4);  // <= 16

  // Cooperatively stage 64 `(query_token, gqa_head)` query vectors into `sm.q` in FP16 via 128-bit `float4` loads.
  const int q_vecs4 = head_dim >> 2;
  const int total_q_vecs4 = FlashPrefillWmmaSmem::kBQ * q_vecs4;
  for (int v_idx = tid; v_idx < total_q_vecs4; v_idx += 128) {
    const int rq = v_idx / q_vecs4;
    const int d4 = (v_idx - rq * q_vecs4) << 2;
    const int flat_q = base_flat_q + rq;
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4 qf = __ldg(reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * head_dim + d4));
      __half2* qdst = reinterpret_cast<__half2*>(&sm.q[rq][d4]);
      qdst[0] = __floats2half2_rn(qf.x, qf.y);
      qdst[1] = __floats2half2_rn(qf.z, qf.w);
    } else {
      *reinterpret_cast<uint2*>(&sm.q[rq][d4]) = make_uint2(0u, 0u);
    }
  }
  if (lane < 16) {
    sm.row_m[warp][lane] = -1e30f;
    sm.row_l[warp][lane] = 0.0f;
    sm.row_alpha[warp][lane] = 1.0f;
  }
  __syncthreads();

  const int first_qm = base_flat_q / gqa;
  const int last_qm = min(total_q - 1, base_flat_q + FlashPrefillWmmaSmem::kBQ - 1) / gqa;
  const int cta_pos_min = prefix_len + first_qm;
  const int cta_pos_max = prefix_len + last_qm;
  const int cta_t_begin = is_sliding ? max(0, cta_pos_min - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, cta_pos_max + 1);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[(FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16];
#pragma unroll
  for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
    if (FIXED_CHUNKS > 0 || c < n_chunks) wmma::fill_fragment(o_frag[c], 0.0f);
  }

  const int kv_vecs8 = head_dim >> 3;  // `head_dim % 16 == 0` -> multiple of 8 elements (`uint2` INT8 / `uint4` FP16)
  const int total_kv_vecs8 = FlashPrefillWmmaSmem::kBK * kv_vecs8;
  for (int t0 = cta_t_begin; t0 < cta_t_end; t0 += FlashPrefillWmmaSmem::kBK) {
    __syncthreads();
    for (int v_idx = tid; v_idx < total_kv_vecs8; v_idx += 128) {
      const int k = v_idx / kv_vecs8;
      const int d8 = (v_idx - k * kv_vecs8) << 3;
      const int t = t0 + k;
      uint4* kv_dst = reinterpret_cast<uint4*>(&sm.kv[k][d8]);
      if (t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rk4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + (elem_off >> 1)));
          const uint8_t ks_u8 = __ldg(reinterpret_cast<const uint8_t*>(k_scale_cache) + (elem_off >> 4));
          *kv_dst = nvfp4x8_to_half8_scaled(rk4, ks_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          *kv_dst = int8x8_to_half8_scaled(raw8, ks2);
        } else {
          *kv_dst = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      } else {
        *kv_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
    wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
    for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
      if (FIXED_CHUNKS > 0 || c < n_chunks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, &sm.q[warp * 16][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::load_matrix_sync(kb, &sm.kv[0][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::mma_sync(s_frag, qa, kb, s_frag);
      }
    }
    wmma::store_matrix_sync(&sm.scores[warp][0][0], s_frag, 16, wmma::mem_row_major);
    __syncwarp();

    bool need_row_rescale = false;
    if (lane < 16) {
      const int rq = warp * 16 + lane;
      const int flat_q = base_flat_q + rq;
      const bool valid_q = (flat_q < total_q);
      const int pos_q = valid_q ? (prefix_len + (flat_q / gqa)) : -1;
      const int min_p = is_sliding ? max(0, pos_q - sliding_window + 1) : 0;

      const float old_m = sm.row_m[warp][lane];
      const float old_l = sm.row_l[warp][lane];
      float new_m = old_m;
      float sc[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int t = t0 + k;
        if (valid_q && t < cta_t_end && t >= min_p && t <= pos_q) {
          float v = sm.scores[warp][lane][k] * attn_scale;
          if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
          sc[k] = v;
          new_m = fmaxf(new_m, v);
        } else {
          sc[k] = -1e30f;
        }
      }

      float alpha = 1.0f;
      if (new_m > old_m) {
        if (old_l > 0.0f) {
          alpha = expf(old_m - new_m);
          need_row_rescale = true;
        }
        sm.row_m[warp][lane] = new_m;
      }

      float p_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float pv = (sc[k] > -1e29f && new_m > -1e29f) ? expf(sc[k] - new_m) : 0.0f;
        p_sum += pv;
        sm.p[warp][lane][k] = __float2half_rn(pv);
      }
      sm.row_l[warp][lane] = old_l * alpha + p_sum;
      sm.row_alpha[warp][lane] = alpha;
    }
    const bool any_rescale = (__ballot_sync(0xFFFFFFFFu, need_row_rescale) != 0u);
    __syncwarp();

    if (any_rescale) {
#pragma unroll
      for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
        if (FIXED_CHUNKS > 0 || c < n_chunks) {
          wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
          __syncwarp();
          for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int col = idx & 15;
            sm.scores[warp][r][col] *= sm.row_alpha[warp][r];
          }
          __syncwarp();
          wmma::load_matrix_sync(o_frag[c], &sm.scores[warp][0][0], 16, wmma::mem_row_major);
          __syncwarp();
        }
      }
    }

    __syncthreads();
    for (int v_idx = tid; v_idx < total_kv_vecs8; v_idx += 128) {
      const int k = v_idx / kv_vecs8;
      const int d8 = (v_idx - k * kv_vecs8) << 3;
      const int t = t0 + k;
      uint4* kv_dst = reinterpret_cast<uint4*>(&sm.kv[k][d8]);
      if (t < cta_t_end) {
        const int slot = resolve_prefill_kv_slot(t, is_sliding, kv_ring_cap, swa_base_offset, slot_page_table);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_FMT == 2) {
          const uint32_t rv4 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + (elem_off >> 1)));
          const uint8_t vs_u8 = __ldg(reinterpret_cast<const uint8_t*>(v_scale_cache) + (elem_off >> 4));
          *kv_dst = nvfp4x8_to_half8_scaled(rv4, vs_u8);
        } else if constexpr (KV_FMT == 1) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          *kv_dst = int8x8_to_half8_scaled(raw8, vs2);
        } else {
          *kv_dst = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      } else {
        *kv_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
    wmma::load_matrix_sync(pa, &sm.p[warp][0][0], 16);
#pragma unroll
    for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
      if (FIXED_CHUNKS > 0 || c < n_chunks) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, &sm.kv[0][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::mma_sync(o_frag[c], pa, vb, o_frag[c]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
    if (FIXED_CHUNKS > 0 || c < n_chunks) {
      wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
      __syncwarp();
      for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int col = idx & 15;
        const int rq = warp * 16 + r;
        const int flat_q = base_flat_q + rq;
        if (flat_q < total_q) {
          const int q_m = flat_q / gqa;
          const int q_h = hkv * gqa + (flat_q - q_m * gqa);
          const float l_val = sm.row_l[warp][r];
          const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
          attn_out[(static_cast<size_t>(q_m) * n_head + q_h) * head_dim + c * 16 + col] =
              sm.scores[warp][r][col] * inv_l;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)head_dim; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)slot_page_table; (void)swa_base_offset;
#endif
}

template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0)>
inline void launch_flash_attention(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr,
    const int32_t* d_prefix_len_ptr = nullptr,
    float* d_splitkv_out = nullptr,
    float2* d_splitkv_ml = nullptr,
    int max_splitkv_slots = 0,
    int splitkv_prefix_hint = -1,
    const int32_t* d_vision_block_id = nullptr,
    PagedKvParams paged = {}) {
  static int cached_cc = 0;
  static int cached_cc_min = 0;
  static int cached_sm_count = 32;
  static int cached_max_smem = 49152;
  static size_t cached_l2_bytes = 32ull << 20;
  if (cached_cc == 0) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    int maj = 7, min_v = 0, sms = 32, max_smem = 49152, l2_b = 32 << 20;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
    if (cudaDeviceGetAttribute(&min_v, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || min_v < 0) min_v = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 32;
    if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || max_smem < 49152) {
      max_smem = 49152;
    }
    if (cudaDeviceGetAttribute(&l2_b, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2_b < (4 << 20)) {
      l2_b = 32 << 20;
    }
    cached_cc = maj;
    cached_cc_min = min_v;
    cached_sm_count = sms;
    cached_max_smem = max_smem;
    cached_l2_bytes = static_cast<size_t>(l2_b);
  }
  const bool prefill_eligible =
      ((M >= 16) || (M >= 1 && d_vision_block_id != nullptr)) &&
      d_tree_mask == nullptr && d_kv_slots == nullptr && d_prefix_len_ptr == nullptr &&
      paged.d_row_req_slots == nullptr && paged.d_slot_prefix_lens == nullptr &&
      (head_dim % 16 == 0) && n_head_kv > 0 && (n_head % n_head_kv == 0) && cached_cc >= 7;
  const int32_t* prefill_slot_pt = (paged.d_page_table != nullptr)
                                       ? (paged.d_page_table + static_cast<size_t>(paged.prefill_req_slot) * paged.page_table_stride)
                                       : nullptr;
  const int prefill_swa_base = (paged.swa_slot_stride > 0) ? (paged.prefill_req_slot * paged.swa_slot_stride) : 0;
  const int eff_kv_span = is_sliding ? std::min(prefix_len + M, sliding_window + M) : (prefix_len + M);
  const size_t elem_b_num = (KV_FMT == 2) ? 9ull : ((KV_FMT == 1) ? 16ull : 32ull);
  const size_t layer_kv_bytes = (static_cast<size_t>(eff_kv_span) * static_cast<size_t>(n_head_kv) *
                                 static_cast<size_t>(head_dim) * 2ull * elem_b_num) / 16ull;
  const bool use_head_grouped = (!is_sliding) && (n_head_kv > 1) && (layer_kv_bytes > cached_l2_bytes);
  if (prefill_eligible && cached_cc >= 8 && head_dim == 512 && d_vision_block_id == nullptr &&
      cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm80D512Smem))) {
    static bool d512_attr_set = false;
    if (!d512_attr_set) {
      (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d512_sm80<KV_INT8, false, KV_FMT>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d512_sm80<KV_INT8, false, KV_FMT>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(sizeof(FlashPrefillSm80D512Smem)));
      (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d512_sm80<KV_INT8, true, KV_FMT>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d512_sm80<KV_INT8, true, KV_FMT>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(sizeof(FlashPrefillSm80D512Smem)));
      d512_attr_set = true;
    }
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const unsigned n_qt = static_cast<unsigned>((total_q + 63) / 64);
    if (use_head_grouped) {
      const dim3 sm80_grid(n_qt, static_cast<unsigned>(n_head_kv));
      k_flash_prefill_m16n8k16_d512_sm80<KV_INT8, true, KV_FMT><<<sm80_grid, 256, sizeof(FlashPrefillSm80D512Smem), stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
    } else {
      const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
      k_flash_prefill_m16n8k16_d512_sm80<KV_INT8, false, KV_FMT><<<sm80_grid, 256, sizeof(FlashPrefillSm80D512Smem), stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
    }
    return;
  }
  if (prefill_eligible && cached_cc >= 8 && head_dim == 256 &&
      cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm80D256Smem))) {
    static bool d256_attr_set = false;
    if (!d256_attr_set) {
      (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d256_sm80<KV_INT8, KV_FMT>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d256_sm80<KV_INT8, KV_FMT>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(sizeof(FlashPrefillSm80D256Smem)));
      d256_attr_set = true;
    }
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const dim3 sm80_grid(static_cast<unsigned>(n_head_kv),
                         static_cast<unsigned>((total_q + 63) / 64));
    k_flash_prefill_m16n8k16_d256_sm80<KV_INT8, KV_FMT><<<sm80_grid, 128, sizeof(FlashPrefillSm80D256Smem), stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_attn_out, d_k_scale, d_v_scale, d_vision_block_id, prefill_slot_pt, prefill_swa_base);
    return;
  }
  if (prefill_eligible && head_dim <= FlashPrefillWmmaSmem::kMaxD && d_vision_block_id == nullptr) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const dim3 grid(static_cast<unsigned>(n_head_kv),
                    static_cast<unsigned>((total_q + FlashPrefillWmmaSmem::kBQ - 1) / FlashPrefillWmmaSmem::kBQ));
    if (cached_cc >= 8 && head_dim == 128) {
      const unsigned n_qt = static_cast<unsigned>((total_q + 127) / 128);
      const bool has_sc = (softcap > 0.0f);
      if constexpr (KV_FMT == 1) {
        static const bool use_imma_fa = []() {
          const char* e = std::getenv("BXD_FLASH_INT8_TC");
          return e && std::atoi(e) != 0;
        }();
        if (cached_cc >= 12 && use_imma_fa && d_k_scale != nullptr && d_v_scale != nullptr) {
          static bool sm120_i8_attr_set = false;
          if (!sm120_i8_attr_set) {
            (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k32_i8_d128_sm80<false, false, false>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k32_i8_d128_sm80<false, false, true>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k32_i8_d128_sm80<true, false, false>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k32_i8_d128_sm80<false, true, false>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k32_i8_d128_sm80<true, true, false>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            sm120_i8_attr_set = true;
          }
          if (!is_sliding && !has_sc && use_head_grouped) {
            const dim3 sm80_grid(n_qt, static_cast<unsigned>(n_head_kv));
            k_flash_prefill_m16n8k32_i8_d128_sm80<false, false, true><<<sm80_grid, 256, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
          } else if (!is_sliding && !has_sc) {
            const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
            k_flash_prefill_m16n8k32_i8_d128_sm80<false, false, false><<<sm80_grid, 256, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
          } else if (is_sliding && !has_sc) {
            const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
            k_flash_prefill_m16n8k32_i8_d128_sm80<true, false, false><<<sm80_grid, 256, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
          } else if (!is_sliding && has_sc) {
            const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
            k_flash_prefill_m16n8k32_i8_d128_sm80<false, true, false><<<sm80_grid, 256, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
          } else {
            const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
            k_flash_prefill_m16n8k32_i8_d128_sm80<true, true, false><<<sm80_grid, 256, 0, stream>>>(
                d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
          }
          return;
        }
      }
      static bool sm80_attr_set = false;
      if (!sm80_attr_set) {
        (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, false, false, false, KV_FMT>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, false, false, true, KV_FMT>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, true, false, false, KV_FMT>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, false, true, false, KV_FMT>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, true, true, false, KV_FMT>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        sm80_attr_set = true;
      }
      if (!is_sliding && !has_sc && use_head_grouped) {
        const dim3 sm80_grid(n_qt, static_cast<unsigned>(n_head_kv));
        k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, false, false, true, KV_FMT><<<sm80_grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
      } else if (!is_sliding && !has_sc) {
        const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
        k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, false, false, false, KV_FMT><<<sm80_grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
      } else if (is_sliding && !has_sc) {
        const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
        k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, true, false, false, KV_FMT><<<sm80_grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
      } else if (!is_sliding && has_sc) {
        const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
        k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, false, true, false, KV_FMT><<<sm80_grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
      } else {
        const dim3 sm80_grid(static_cast<unsigned>(n_head_kv), n_qt);
        k_flash_prefill_m16n8k16_d128_sm80<KV_INT8, true, true, false, KV_FMT><<<sm80_grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
      }
      return;
    }
    if (cached_cc == 7 && cached_cc_min == 0 && head_dim == 128) {
      static bool sm70_attr_set = false;
      if (!sm70_attr_set) {
        (void)cudaFuncSetAttribute(k_flash_prefill_m8n8k4_d128_sm70<KV_INT8, KV_FMT>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        sm70_attr_set = true;
      }
      const dim3 sm70_grid(static_cast<unsigned>(n_head_kv),
                           static_cast<unsigned>((total_q + 127) / 128));
      k_flash_prefill_m8n8k4_d128_sm70<KV_INT8, KV_FMT><<<sm70_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
      return;
    }
    constexpr size_t smem_bytes = sizeof(FlashPrefillWmmaSmem);
    static bool attr_set = false;
    if (!attr_set) {
      auto cfg_fn = [&](auto fn_ptr) {
        (void)cudaFuncSetAttribute(fn_ptr, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (smem_bytes >= 48 * 1024) {
          (void)cudaFuncSetAttribute(fn_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes));
        }
      };
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 0, KV_FMT>);
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 8, KV_FMT>);
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 16, KV_FMT>);
      attr_set = true;
    }
    if (head_dim == 128) {
      k_flash_prefill_wmma_gqa<KV_INT8, 8, KV_FMT><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
    } else if (head_dim == 256) {
      k_flash_prefill_wmma_gqa<KV_INT8, 16, KV_FMT><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
    } else {
      k_flash_prefill_wmma_gqa<KV_INT8, 0, KV_FMT><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, prefill_slot_pt, prefill_swa_base);
    }
    return;
  }

  // Slot-Grouped Tensor-Core Batched Tree & Ragged-Prefill FlashAttention (`sm_80..sm_121a`, `head_dim == 128`)!
  // Eliminates 32x-64x redundant KV cache reads & dequantization across GQA heads and tree tokens in multi-slot batches.
  static const bool batched_tc_attn_on = []() {
    const char* s = std::getenv("BXD_BATCHED_TC_ATTN");
    return !s || std::atoi(s) != 0;
  }();
  if (batched_tc_attn_on && cached_cc >= 8 && head_dim == 128 && d_prefix_len_ptr == nullptr &&
      d_positions != nullptr && paged.num_segs > 0 && paged.max_seg_len >= 2 &&
      paged.d_seg_starts != nullptr && paged.d_seg_lens != nullptr &&
      paged.d_row_req_slots != nullptr && paged.d_slot_prefix_lens != nullptr &&
      n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    const int gqa = n_head / n_head_kv;
    const int tiles_per_seg = (paged.max_seg_len * gqa + 63) / 64;
    const dim3 bt_grid(static_cast<unsigned>(n_head_kv),
                       static_cast<unsigned>(paged.num_segs),
                       static_cast<unsigned>(tiles_per_seg));
    const bool has_sc = (softcap > 0.0f);
    const bool has_tm = (d_tree_mask != nullptr);
    auto launch_bt = [&](auto tag_s, auto tag_sc, auto tag_tm) {
      constexpr bool kS = decltype(tag_s)::value;
      constexpr bool kSc = decltype(tag_sc)::value;
      constexpr bool kTm = decltype(tag_tm)::value;
      k_flash_batched_tree_m16n8k16_d128_sm80<KV_INT8, kS, kSc, kTm, KV_FMT><<<bt_grid, 128, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, n_head, n_head_kv,
          attn_scale, softcap, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, paged);
    };
    if (is_sliding) {
      if (has_sc) {
        if (has_tm) launch_bt(std::true_type{}, std::true_type{}, std::true_type{});
        else launch_bt(std::true_type{}, std::true_type{}, std::false_type{});
      } else {
        if (has_tm) launch_bt(std::true_type{}, std::false_type{}, std::true_type{});
        else launch_bt(std::true_type{}, std::false_type{}, std::false_type{});
      }
    } else {
      if (has_sc) {
        if (has_tm) launch_bt(std::false_type{}, std::true_type{}, std::true_type{});
        else launch_bt(std::false_type{}, std::true_type{}, std::false_type{});
      } else {
        if (has_tm) launch_bt(std::false_type{}, std::false_type{}, std::true_type{});
        else launch_bt(std::false_type{}, std::false_type{}, std::false_type{});
      }
    }
    return;
  }

  // Long-context Split-KV FlashDecoding on Global layers when `(n_head * M)` alone under-fills the GPU's SMs!
  const int eff_hint = (splitkv_prefix_hint >= 0) ? splitkv_prefix_hint : prefix_len;
  if (!is_sliding && M <= 32 && eff_hint >= 1024 &&
      d_splitkv_out != nullptr && d_splitkv_ml != nullptr && max_splitkv_slots > 0 &&
      (head_dim == 128 || head_dim == 256 || head_dim == 512)) {
    const int base_ctas = n_head * M;
    const int target_ctas = std::max(128, 3 * cached_sm_count);
    const int want_splits = (target_ctas + base_ctas - 1) / std::max(1, base_ctas);
    const int buf_cap = max_splitkv_slots / std::max(1, base_ctas);
    const int len_cap = eff_hint / 256;
    const int num_splits = std::min({want_splits, buf_cap, len_cap, 16});
    if (num_splits >= 2) {
      const dim3 s1_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M), static_cast<unsigned>(num_splits));
      const dim3 s2_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
      if (head_dim == 512) {
        k_flash_decode_splitkv_stage1<KV_INT8, 512, KV_FMT><<<s1_grid, 128, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, num_splits,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions, d_kv_slots, d_tree_mask, d_splitkv_out, d_splitkv_ml,
            d_k_scale, d_v_scale, d_prefix_len_ptr, paged);
        k_flash_decode_splitkv_reduce<512><<<s2_grid, 256, 0, stream>>>(
            d_splitkv_out, d_splitkv_ml, n_head, num_splits, d_attn_out);
      } else if (head_dim == 256) {
        k_flash_decode_splitkv_stage1<KV_INT8, 256, KV_FMT><<<s1_grid, 128, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, num_splits,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions, d_kv_slots, d_tree_mask, d_splitkv_out, d_splitkv_ml,
            d_k_scale, d_v_scale, d_prefix_len_ptr, paged);
        k_flash_decode_splitkv_reduce<256><<<s2_grid, 256, 0, stream>>>(
            d_splitkv_out, d_splitkv_ml, n_head, num_splits, d_attn_out);
      } else {
        k_flash_decode_splitkv_stage1<KV_INT8, 128, KV_FMT><<<s1_grid, 128, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, num_splits,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions, d_kv_slots, d_tree_mask, d_splitkv_out, d_splitkv_ml,
            d_k_scale, d_v_scale, d_prefix_len_ptr, paged);
        k_flash_decode_splitkv_reduce<128><<<s2_grid, 128, 0, stream>>>(
            d_splitkv_out, d_splitkv_ml, n_head, num_splits, d_attn_out);
      }
      return;
    }
  }

  const dim3 attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  if (head_dim == 128) {
    k_flash_tree_attention_d128<KV_INT8, KV_FMT><<<attn_grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, paged);
    return;
  }
  if (head_dim == 256) {
    if (M >= 4) {
      k_flash_tree_attention_wide<KV_INT8, 256, 4, KV_FMT><<<attn_grid, 128, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, paged);
    } else {
      k_flash_tree_attention_wide<KV_INT8, 256, 8, KV_FMT><<<attn_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, paged);
    }
    return;
  }
  if (head_dim == 512) {
    k_flash_tree_attention_wide<KV_INT8, 512, 4, KV_FMT><<<attn_grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, paged);
    return;
  }
  k_flash_tree_attention<KV_INT8, KV_FMT><<<attn_grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, paged);
}

inline void launch_flash_attention_mode(
    vx::KvMode kv_mode,
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr,
    const int32_t* d_prefix_len_ptr = nullptr,
    float* d_splitkv_out = nullptr,
    float2* d_splitkv_ml = nullptr,
    int max_splitkv_slots = 0,
    int splitkv_prefix_hint = -1,
    const int32_t* d_vision_block_id = nullptr,
    PagedKvParams paged = {}) {
  if (vx::is_nvfp4_kv(kv_mode) && (head_dim % 16) == 0) {
    launch_flash_attention<false, 2>(
        stream, d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_k_scale, d_v_scale, d_prefix_len_ptr,
        d_splitkv_out, d_splitkv_ml, max_splitkv_slots, splitkv_prefix_hint, d_vision_block_id, paged);
    if (vx::is_fwht_kv(kv_mode) && (head_dim % 128) == 0) {
      launch_fwht128_heads_inplace(stream, d_attn_out, M, n_head * head_dim);
    }
    return;
  }
  if (kv_mode == vx::KvMode::Int8) {
    launch_flash_attention<true, 1>(
        stream, d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_k_scale, d_v_scale, d_prefix_len_ptr,
        d_splitkv_out, d_splitkv_ml, max_splitkv_slots, splitkv_prefix_hint, d_vision_block_id, paged);
    return;
  }
  launch_flash_attention<false, 0>(
      stream, d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out,
      nullptr, nullptr, d_prefix_len_ptr,
      d_splitkv_out, d_splitkv_ml, max_splitkv_slots, splitkv_prefix_hint, d_vision_block_id, paged);
}

// ---- 4. Commit Accepted Speculative KV Slots & Universal Multi-Layer CoW / Ring KV Copier ----
template <bool KV_INT8 = false, int KV_FMT = (KV_INT8 ? 1 : 0)>
static __global__ void __launch_bounds__(256) k_commit_kv_slot(
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    int kv_dim, int n_head_kv, int src_slot, int dst_slot,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr) {
  if (src_slot == dst_slot) return;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if constexpr (KV_FMT == 2) {
    uint8_t* kc = static_cast<uint8_t*>(k_cache_raw);
    uint8_t* vc = static_cast<uint8_t*>(v_cache_raw);
    uint8_t* ks = reinterpret_cast<uint8_t*>(k_scale_cache);
    uint8_t* vs = reinterpret_cast<uint8_t*>(v_scale_cache);
    const int n_qbytes = kv_dim >> 1;
    const int n_sbytes = kv_dim >> 4;
    if (idx < n_qbytes) {
      kc[static_cast<size_t>(dst_slot) * n_qbytes + idx] = kc[static_cast<size_t>(src_slot) * n_qbytes + idx];
      vc[static_cast<size_t>(dst_slot) * n_qbytes + idx] = vc[static_cast<size_t>(src_slot) * n_qbytes + idx];
    }
    if (idx < n_sbytes) {
      ks[static_cast<size_t>(dst_slot) * n_sbytes + idx] = ks[static_cast<size_t>(src_slot) * n_sbytes + idx];
      vs[static_cast<size_t>(dst_slot) * n_sbytes + idx] = vs[static_cast<size_t>(src_slot) * n_sbytes + idx];
    }
  } else if constexpr (KV_FMT == 1) {
    int8_t* kc = static_cast<int8_t*>(k_cache_raw);
    int8_t* vc = static_cast<int8_t*>(v_cache_raw);
    if (idx < kv_dim) {
      kc[static_cast<size_t>(dst_slot) * kv_dim + idx] = kc[static_cast<size_t>(src_slot) * kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * kv_dim + idx] = vc[static_cast<size_t>(src_slot) * kv_dim + idx];
    }
    if (idx < n_head_kv) {
      k_scale_cache[static_cast<size_t>(dst_slot) * n_head_kv + idx] =
          k_scale_cache[static_cast<size_t>(src_slot) * n_head_kv + idx];
      v_scale_cache[static_cast<size_t>(dst_slot) * n_head_kv + idx] =
          v_scale_cache[static_cast<size_t>(src_slot) * n_head_kv + idx];
    }
  } else {
    __half* kc = static_cast<__half*>(k_cache_raw);
    __half* vc = static_cast<__half*>(v_cache_raw);
    if (idx < kv_dim) {
      kc[static_cast<size_t>(dst_slot) * kv_dim + idx] = kc[static_cast<size_t>(src_slot) * kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * kv_dim + idx] = vc[static_cast<size_t>(src_slot) * kv_dim + idx];
    }
  }
}

struct LayerKvPtrs {
  void* k_cache = nullptr;
  void* v_cache = nullptr;
  __half* k_scale = nullptr;
  __half* v_scale = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
};

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_copy_kv_pairs_all_layers(
    const LayerKvPtrs* __restrict__ layers,
    const int2* __restrict__ pairs,
    int n_pairs) {
  const int pair_idx = static_cast<int>(blockIdx.y);
  if (pair_idx >= n_pairs) return;
  const int2 pr = pairs[pair_idx];
  const int src_slot = pr.x;
  const int dst_slot = pr.y;
  if (src_slot == dst_slot) return;
  const LayerKvPtrs lv = layers[blockIdx.z];
  if (!lv.k_cache || !lv.v_cache || lv.kv_dim <= 0) return;

  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if constexpr (KV_FMT == 2) {
    uint8_t* kc = static_cast<uint8_t*>(lv.k_cache);
    uint8_t* vc = static_cast<uint8_t*>(lv.v_cache);
    uint8_t* ks = reinterpret_cast<uint8_t*>(lv.k_scale);
    uint8_t* vs = reinterpret_cast<uint8_t*>(lv.v_scale);
    const int n_qbytes = lv.kv_dim >> 1;
    const int n_sbytes = lv.kv_dim >> 4;
    if (idx < n_qbytes) {
      kc[static_cast<size_t>(dst_slot) * n_qbytes + idx] = kc[static_cast<size_t>(src_slot) * n_qbytes + idx];
      vc[static_cast<size_t>(dst_slot) * n_qbytes + idx] = vc[static_cast<size_t>(src_slot) * n_qbytes + idx];
    }
    if (idx < n_sbytes) {
      ks[static_cast<size_t>(dst_slot) * n_sbytes + idx] = ks[static_cast<size_t>(src_slot) * n_sbytes + idx];
      vs[static_cast<size_t>(dst_slot) * n_sbytes + idx] = vs[static_cast<size_t>(src_slot) * n_sbytes + idx];
    }
  } else if constexpr (KV_FMT == 1) {
    int8_t* kc = static_cast<int8_t*>(lv.k_cache);
    int8_t* vc = static_cast<int8_t*>(lv.v_cache);
    if (idx < lv.kv_dim) {
      kc[static_cast<size_t>(dst_slot) * lv.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * lv.kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * lv.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * lv.kv_dim + idx];
    }
    if (idx < lv.n_head_kv) {
      lv.k_scale[static_cast<size_t>(dst_slot) * lv.n_head_kv + idx] =
          lv.k_scale[static_cast<size_t>(src_slot) * lv.n_head_kv + idx];
      lv.v_scale[static_cast<size_t>(dst_slot) * lv.n_head_kv + idx] =
          lv.v_scale[static_cast<size_t>(src_slot) * lv.n_head_kv + idx];
    }
  } else {
    __half* kc = static_cast<__half*>(lv.k_cache);
    __half* vc = static_cast<__half*>(lv.v_cache);
    if (idx < lv.kv_dim) {
      kc[static_cast<size_t>(dst_slot) * lv.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * lv.kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * lv.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * lv.kv_dim + idx];
    }
  }
}

inline void launch_copy_kv_pairs_all_layers(
    vx::KvMode kv_mode, cudaStream_t stream,
    const LayerKvPtrs* d_layers, int n_layers, int max_kv_dim,
    const int2* d_pairs, int n_pairs) {
  if (!d_layers || !d_pairs || n_layers <= 0 || n_pairs <= 0 || max_kv_dim <= 0) return;
  const int work_elems = vx::is_nvfp4_kv(kv_mode) ? ((max_kv_dim + 1) >> 1) : max_kv_dim;
  const dim3 grid(static_cast<unsigned>((work_elems + 255) / 256),
                  static_cast<unsigned>(n_pairs),
                  static_cast<unsigned>(n_layers));
  if (vx::is_nvfp4_kv(kv_mode)) {
    k_copy_kv_pairs_all_layers<2><<<grid, 256, 0, stream>>>(d_layers, d_pairs, n_pairs);
  } else if (kv_mode == vx::KvMode::Int8) {
    k_copy_kv_pairs_all_layers<1><<<grid, 256, 0, stream>>>(d_layers, d_pairs, n_pairs);
  } else {
    k_copy_kv_pairs_all_layers<0><<<grid, 256, 0, stream>>>(d_layers, d_pairs, n_pairs);
  }
}

// ---- 5. Fused GeGLU / SwiGLU (`h[M, N_ff] = act(gate) * up`, + optional fused FP16 output `out_f16`) ----
static __global__ void __launch_bounds__(256) k_glu_activate(
    const float* gate,
    const float* __restrict__ up,
    int total_elems, bool is_geglu,
    float* out,
    __half* __restrict__ out_f16 = nullptr) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    const float u = up[idx];
    const float v = (is_geglu ? dev_gelu_tanh(g) : dev_silu(g)) * u;
    if (out) out[idx] = v;
    if (out_f16) out_f16[idx] = clamp_to_f16(v);
  }
}

static __global__ void __launch_bounds__(256) k_gate_only_activate(
    const float* __restrict__ gate,
    int total_elems, bool is_geglu,
    float* __restrict__ out_gate_act) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    out_gate_act[idx] = is_geglu ? dev_gelu_tanh(g) : dev_silu(g);
  }
}

// Multiplicative Sigmoid Attention Output Gate (`attn_out *= sigmoid(gate_proj(x_norm))`, + optional fused FP16 output!)
static __global__ void __launch_bounds__(256) k_sigmoid_gate_mul_inplace(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int total_elems,
    __half* __restrict__ out_f16 = nullptr) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    const float v = attn_out[idx] * (1.0f / (1.0f + expf(-g)));
    attn_out[idx] = v;
    if (out_f16) out_f16[idx] = clamp_to_f16(v);
  }
}

// ---- 6. Fused Sub-Layer Residual Join (`residual = (residual + OptionalPostNorm(sub + opt_cpu_add)) * opt_block_scalar`) ----
// Matches HuggingFace `Gemma4TextDecoderLayer`:
//   - Attention join passes `block_exit_scalar_ptr = nullptr` -> `h = h + post_attn_norm(attn_out)`
//   - FFN join passes `block_exit_scalar_ptr = d_layer_scalar` -> `h = (h + post_ffn_norm(ffn_gpu + ffn_cpu)) * layer_scalar`!
static __global__ void __launch_bounds__(256) k_sublayer_postnorm_residual(
    float* __restrict__ residual, int ldr,
    const float* __restrict__ sub_gpu, int lds,
    const float* __restrict__ sub_cpu, int ldc,  // Zero-copy mapped host pointer (or nullptr)
    const float* __restrict__ post_norm_w,       // [D] or nullptr (2-norm models like Llama/Qwen pass nullptr)
    const float* __restrict__ block_exit_scalar_ptr,  // [1] device pointer at FFN block exit, or nullptr
    int D, float eps, bool norm_add_unit) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* res_m = residual + static_cast<size_t>(m) * ldr;
  const float* gpu_m = sub_gpu + static_cast<size_t>(m) * lds;
  const float* cpu_m = sub_cpu ? (sub_cpu + static_cast<size_t>(m) * ldc) : nullptr;
  const float l_scale = block_exit_scalar_ptr ? block_exit_scalar_ptr[0] : 1.0f;

  if (!post_norm_w) {
    if (!cpu_m && ((D & 3) == 0) && ((ldr & 3) == 0) && ((lds & 3) == 0)) {
      const int D4 = D >> 2;
      float4* r4 = reinterpret_cast<float4*>(res_m);
      const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
      for (int i = tid; i < D4; i += 256) {
        const float4 rv = r4[i];
        const float4 gv = __ldg(g4 + i);
        r4[i] = make_float4((rv.x + gv.x) * l_scale, (rv.y + gv.y) * l_scale,
                            (rv.z + gv.z) * l_scale, (rv.w + gv.w) * l_scale);
      }
    } else {
      for (int i = tid; i < D; i += 256) {
        const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
        res_m[i] = (res_m[i] + v) * l_scale;
      }
    }
    return;
  }

  float sq = 0.0f;
  const bool vec4 = (!cpu_m && ((D & 3) == 0) && ((ldr & 3) == 0) && ((lds & 3) == 0));
  if (vec4) {
    const int D4 = D >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
    for (int i = tid; i < D4; i += 256) {
      const float4 gv = __ldg(g4 + i);
      sq += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      sq += v * v;
    }
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  if (vec4) {
    const int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res_m);
    const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
    const float4* w4 = reinterpret_cast<const float4*>(post_norm_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = __ldg(g4 + i);
      const float4 wv = __ldg(w4 + i);
      const float nx = norm_add_unit ? (1.0f + wv.x) : wv.x;
      const float ny = norm_add_unit ? (1.0f + wv.y) : wv.y;
      const float nz = norm_add_unit ? (1.0f + wv.z) : wv.z;
      const float nw = norm_add_unit ? (1.0f + wv.w) : wv.w;
      r4[i] = make_float4((rv.x + gv.x * (inv_rms * nx)) * l_scale,
                          (rv.y + gv.y * (inv_rms * ny)) * l_scale,
                          (rv.z + gv.z * (inv_rms * nz)) * l_scale,
                          (rv.w + gv.w * (inv_rms * nw)) * l_scale);
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      const float nw = norm_add_unit ? (1.0f + post_norm_w[i]) : post_norm_w[i];
      res_m[i] = (res_m[i] + v * (inv_rms * nw)) * l_scale;
    }
  }
}

// ---- 7. Final Logit Multiplier + Softcap + Fast Multi-CTA Device Argmax per Row ----
inline constexpr int kFastArgmaxChunks = 64;

static __global__ void __launch_bounds__(256) k_fast_argmax_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool write_scaled_logits,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0x7FFFFFFF;
  const bool modify_inplace = write_scaled_logits && ((output_multiplier != 1.0f) || (softcap > 0.0f));
  const int stride = kFastArgmaxChunks * 256;

  if (!modify_inplace && (n_vocab & 3) == 0) {
    // Pure read-only argmax fast path (softcap * tanh(v * mult / softcap) is strictly monotonic for mult > 0!):
    // Zero `tanhf()` calls, zero HBM2 stores, 128-bit coalesced `float4` loads across 64 CTAs/row!
    const int n4 = n_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = chunk_id * 256 + tid; i4 < n4; i4 += stride) {
      const float4 v4 = __ldg(row4 + i4);
      const int base = i4 << 2;
      if (v4.x > best_v || (v4.x == best_v && base + 0 < best_i)) { best_v = v4.x; best_i = base + 0; }
      if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
      if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
      if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
    }
  } else {
    for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
      float v = row[i] * output_multiplier;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      if (modify_inplace) row[i] = v;
      if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
      }
    }
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t idx = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      const size_t out_off = static_cast<size_t>(m) * kFastArgmaxChunks + chunk_id;
      part_val[out_off] = v;
      part_idx[out_off] = (idx == 0x7FFFFFFF) ? 0 : idx;
    }
  }
}

static __global__ void __launch_bounds__(64) k_fast_argmax_stage2(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ argmax_out) {
  __shared__ float s_val[2];
  __shared__ int32_t s_idx[2];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float v = part_val[static_cast<size_t>(m) * kFastArgmaxChunks + tid];
  int32_t idx = part_idx[static_cast<size_t>(m) * kFastArgmaxChunks + tid];
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
    if (ov > v || (ov == v && oi < idx)) {
      v = ov;
      idx = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = v;
    s_idx[warp] = idx;
  }
  __syncthreads();
  if (tid == 0 && argmax_out) {
    const float v0 = s_val[0], v1 = s_val[1];
    const int32_t i0 = s_idx[0], i1 = s_idx[1];
    argmax_out[m] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_and_argmax(
    float* __restrict__ logits, int n_vocab, float softcap,
    int32_t* __restrict__ argmax_out,
    float output_multiplier = 1.0f,
    bool write_scaled_logits = true) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0;
  const bool modify_inplace = write_scaled_logits && ((output_multiplier != 1.0f) || (softcap > 0.0f));

  for (int i = tid; i < n_vocab; i += 256) {
    float v = row[i] * output_multiplier;
    if (softcap > 0.0f) {
      v = softcap * tanhf(v / softcap);
    }
    if (modify_inplace) row[i] = v;
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t idx = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0 && argmax_out) argmax_out[m] = idx;
  }
}

inline void launch_logit_softcap_and_argmax(cudaStream_t stream,
                                            float* d_logits, int logit_rows, int n_vocab,
                                            float softcap, int32_t* d_argmax,
                                            float output_multiplier,
                                            bool need_scaled_logits,
                                            float* d_part_val = nullptr,
                                            int32_t* d_part_idx = nullptr) {
  if (logit_rows <= 0) return;
  if (d_part_val != nullptr && d_part_idx != nullptr && n_vocab >= 4096 && output_multiplier > 0.0f) {
    const dim3 g1(static_cast<unsigned>(kFastArgmaxChunks), static_cast<unsigned>(logit_rows));
    k_fast_argmax_stage1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits, d_part_val, d_part_idx);
    if (d_argmax != nullptr) {
      k_fast_argmax_stage2<<<static_cast<unsigned>(logit_rows), 64, 0, stream>>>(
          d_part_val, d_part_idx, d_argmax);
    }
    return;
  }
  k_logit_softcap_and_argmax<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_logits, n_vocab, softcap, d_argmax, output_multiplier, need_scaled_logits);
}

// ============================================================================================================
// GPU Zero-Full-Vocab-D2H Top-20 Extraction (Bit-Exact for VoltaXceed Adaptive Relaxed Acceptance `verify_relaxed`)
// ============================================================================================================
inline constexpr int kTopK20 = 20;
inline constexpr int kTopK20Chunks = 128;  // 128 * 256 * 16 = supports up to 524,288 vocab in registers

static __global__ void __launch_bounds__(256) k_logit_softcap_topk20_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool need_scaled_logits,
    float* __restrict__ s1_val, int32_t* __restrict__ s1_idx,
    float* __restrict__ s1_lse = nullptr) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;
  __shared__ float s_chunk_max;

  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  const bool modify = (output_multiplier != 1.0f) || (softcap > 0.0f);
  const int stride = kTopK20Chunks * 256;

  float my_v[16];
  int32_t my_i[16];
  float t_max = -1e38f;
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int i = chunk_id * 256 + tid + s * stride;
    if (i < n_vocab) {
      float v = row[i] * output_multiplier;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      if (need_scaled_logits && modify) row[i] = v;
      const bool fin = isfinite(v);
      my_v[s] = fin ? v : -1e38f;
      my_i[s] = fin ? i : 0x7FFFFFFF;
      if (fin) t_max = fmaxf(t_max, v);
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
  }

  if (s1_lse != nullptr) {
    float wm = warp_reduce_max(t_max);
    if (lane == 0) s_val[warp] = wm;
    __syncthreads();
    if (warp == 0) {
      float cm = (lane < 8) ? s_val[lane] : -1e38f;
      cm = warp_reduce_max(cm);
      if (lane == 0) s_chunk_max = cm;
    }
    __syncthreads();
    const float cm = s_chunk_max;
    float t_sum = 0.0f;
    if (cm > -1e37f) {
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        if (my_i[s] != 0x7FFFFFFF) t_sum += expf(my_v[s] - cm);
      }
    }
    t_sum = warp_reduce_sum(t_sum);
    if (lane == 0) s_val[warp] = t_sum;
    __syncthreads();
    if (warp == 0) {
      float cs = (lane < 8) ? s_val[lane] : 0.0f;
      cs = warp_reduce_sum(cs);
      if (lane == 0) {
        s1_lse[static_cast<size_t>(m) * kTopK20Chunks + chunk_id] =
            (cs > 0.0f && cm > -1e37f) ? (cm + logf(cs)) : -1e38f;
      }
    }
    __syncthreads();
  }

  const size_t out_base = (static_cast<size_t>(m) * kTopK20Chunks + chunk_id) * kTopK20;
  for (int pick = 0; pick < kTopK20; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int32_t idx = my_i[s];
      if (idx != 0x7FFFFFFF) {
        const float v = my_v[s];
        if (best_i == 0x7FFFFFFF || v > best_v || (v == best_v && idx < best_i)) {
          best_v = v;
          best_i = idx;
        }
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (oi != 0x7FFFFFFF && (wi == 0x7FFFFFFF || ov > wv || (ov == wv && oi < wi))) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (oi != 0x7FFFFFFF && (gi == 0x7FFFFFFF || ov > gv || (ov == gv && oi < gi))) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        s1_val[out_base + pick] = gv;
        s1_idx[out_base + pick] = gi;
      }
    }
    __syncthreads();

    const int32_t win_i = s_win_idx;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (my_i[s] == win_i) {
        my_v[s] = -1e38f;
        my_i[s] = 0x7FFFFFFF;
      }
    }
    __syncthreads();
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_topk20_stage2(
    const float* __restrict__ s1_val, const int32_t* __restrict__ s1_idx,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    int32_t* __restrict__ argmax_out,
    const float* __restrict__ s1_lse = nullptr,
    float* __restrict__ out_lse = nullptr) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;
  __shared__ float s_row_max;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (s1_lse != nullptr && out_lse != nullptr) {
    const float cl = (tid < kTopK20Chunks) ? s1_lse[static_cast<size_t>(m) * kTopK20Chunks + tid] : -1e38f;
    float wm = warp_reduce_max(cl);
    if (lane == 0) s_val[warp] = wm;
    __syncthreads();
    if (warp == 0) {
      float gm = (lane < 8) ? s_val[lane] : -1e38f;
      gm = warp_reduce_max(gm);
      if (lane == 0) s_row_max = gm;
    }
    __syncthreads();
    const float gm = s_row_max;
    const float ce = (tid < kTopK20Chunks && cl > -1e37f && gm > -1e37f) ? expf(cl - gm) : 0.0f;
    float ws = warp_reduce_sum(ce);
    if (lane == 0) s_val[warp] = ws;
    __syncthreads();
    if (warp == 0) {
      float gs = (lane < 8) ? s_val[lane] : 0.0f;
      gs = warp_reduce_sum(gs);
      if (lane == 0) out_lse[m] = (gs > 0.0f && gm > -1e37f) ? (gm + logf(gs)) : 0.0f;
    }
    __syncthreads();
  }

  constexpr int kTotalCands = kTopK20Chunks * kTopK20;  // 2560 = 10 per thread
  const size_t in_base = static_cast<size_t>(m) * kTotalCands;
  float my_v[10];
  int32_t my_i[10];
#pragma unroll
  for (int s = 0; s < 10; ++s) {
    const int c = s * 256 + tid;
    my_v[s] = s1_val[in_base + c];
    my_i[s] = s1_idx[in_base + c];
  }

  const size_t out_base = static_cast<size_t>(m) * kTopK20;
  for (int pick = 0; pick < kTopK20; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < 10; ++s) {
      const int32_t idx = my_i[s];
      if (idx == 0x7FFFFFFF) continue;
      const float v = my_v[s];
      if (best_i == 0x7FFFFFFF || v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
        best_slot = s;
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (oi != 0x7FFFFFFF && (wi == 0x7FFFFFFF || ov > wv || (ov == wv && oi < wi))) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (oi != 0x7FFFFFFF && (gi == 0x7FFFFFFF || ov > gv || (ov == gv && oi < gi))) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        out_val[out_base + pick] = gv;
        out_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? -1 : gi;
        if (pick == 0 && argmax_out) argmax_out[m] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (best_slot >= 0 && best_i == s_win_idx) {
      my_v[best_slot] = -1e38f;
      my_i[best_slot] = 0x7FFFFFFF;
    }
    __syncthreads();
  }
}

inline void launch_logit_softcap_and_topk20(cudaStream_t stream,
                                            float* d_logits, int logit_rows, int n_vocab,
                                            float softcap, float output_multiplier,
                                            bool need_scaled_logits,
                                            float* d_s1_val, int32_t* d_s1_idx,
                                            float* d_out_val, int32_t* d_out_idx,
                                            int32_t* d_argmax,
                                            float* d_s1_lse = nullptr,
                                            float* d_out_lse = nullptr) {
  if (logit_rows <= 0) return;
  const dim3 g1(static_cast<unsigned>(kTopK20Chunks), static_cast<unsigned>(logit_rows));
  k_logit_softcap_topk20_stage1<<<g1, 256, 0, stream>>>(
      d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits, d_s1_val, d_s1_idx, d_s1_lse);
  k_logit_softcap_topk20_stage2<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_s1_val, d_s1_idx, d_out_val, d_out_idx, d_argmax, d_s1_lse, d_out_lse);
}

// ============================================================================================================
// 8. Gemma 4 Edge (`E2B`/`E4B`) Per-Layer Embeddings (`PLE`) CUDA Kernels
// ============================================================================================================
static __global__ void __launch_bounds__(256) k_ple_scale_norm_combine(
    float* __restrict__ ple_proj,            // [M, n_layer * ple_dim] -> overwritten in-place with `ple_all`
    const float* __restrict__ ple_proj_norm, // [ple_dim] or nullptr
    const float* __restrict__ ple_tok,       // [M, n_layer * ple_dim] or nullptr
    int n_layer, int ple_dim,
    float proj_scale, float tok_scale,
    float rms_eps, bool norm_add_unit) {
  (void)n_layer;
  __shared__ float warp_sums[8];
  __shared__ float s_inv_rms;
  const int slice = static_cast<int>(blockIdx.x);  // 0 .. M * n_layer - 1
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* p = ple_proj + static_cast<size_t>(slice) * ple_dim;
  const float* t = ple_tok ? (ple_tok + static_cast<size_t>(slice) * ple_dim) : nullptr;

  float sq = 0.0f;
  for (int d = tid; d < ple_dim; d += 256) {
    const float v = p[d] * proj_scale;
    p[d] = v;
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_inv_rms = rsqrtf(tot / static_cast<float>(ple_dim) + rms_eps);
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  for (int d = tid; d < ple_dim; d += 256) {
    float nw = 1.0f;
    if (ple_proj_norm) {
      nw = norm_add_unit ? (1.0f + ple_proj_norm[d]) : ple_proj_norm[d];
    }
    float v = p[d] * (inv_rms * nw);
    if (t) {
      v = (v + t[d] * tok_scale) * kInvSqrt2;
    }
    p[d] = v;
  }
}

static __global__ void __launch_bounds__(256) k_ple_glu_mul(
    float* __restrict__ p_gate,              // [M, ple_dim]
    const float* __restrict__ ple_all,       // [M, packed_ple]
    int M, int ple_dim, int packed_ple, int layer_offset,
    bool is_geglu,
    __half* __restrict__ out_f16 = nullptr) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = M * ple_dim;
  if (idx >= total) return;
  const int m = idx / ple_dim;
  const int d = idx - m * ple_dim;
  const float g = p_gate[idx];
  const float u = ple_all[static_cast<size_t>(m) * packed_ple + layer_offset + d];
  const float v = (is_geglu ? dev_gelu_tanh(g) : dev_silu(g)) * u;
  p_gate[idx] = v;
  if (out_f16) out_f16[idx] = clamp_to_f16(v);
}

// ============================================================================================================
// 9. Runtime Low-Rank LoRA Sidecar Kernels (`y[M, out_dim] += scale * ((x[M, in_dim] @ A^T) @ B^T)`)
// ============================================================================================================
static __global__ void __launch_bounds__(256) k_lora_down_proj(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ lora_a,  // [rank, in_dim]
    int in_dim, int rank, float scale,
    float* __restrict__ tmp_r) {       // [M, rank]
  __shared__ float warp_sums[8];
  const int r = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  const float* ar = lora_a + static_cast<size_t>(r) * in_dim;
  float acc = 0.0f;
  if (((in_dim & 3) == 0) && ((ldx & 3) == 0)) {
    const int n4 = in_dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    const float4* a4 = reinterpret_cast<const float4*>(ar);
    for (int i = tid; i < n4; i += 256) {
      const float4 xv = __ldg(x4 + i);
      const float4 av = __ldg(a4 + i);
      acc = __fmaf_rn(xv.x, av.x, __fmaf_rn(xv.y, av.y, __fmaf_rn(xv.z, av.z, __fmaf_rn(xv.w, av.w, acc))));
    }
  } else {
    for (int i = tid; i < in_dim; i += 256) {
      acc = __fmaf_rn(xm[i], ar[i], acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) warp_sums[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) tmp_r[static_cast<size_t>(m) * rank + r] = tot * scale;
  }
}

static __global__ void __launch_bounds__(256) k_lora_up_add(
    const float* __restrict__ tmp_r,   // [M, rank]
    const float* __restrict__ lora_b,  // [out_dim, rank]
    int out_dim, int rank,
    float* __restrict__ y, int ldy) {  // [M, ldy]
  __shared__ float s_tmp[256];
  const int o = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const float* tm = tmp_r + static_cast<size_t>(m) * rank;
  if (rank <= 256) {
    if (tid < rank) s_tmp[tid] = tm[tid];
    __syncthreads();
    if (o < out_dim) {
      const float* bo = lora_b + static_cast<size_t>(o) * rank;
      float acc = 0.0f;
      for (int r = 0; r < rank; ++r) acc = __fmaf_rn(s_tmp[r], __ldg(bo + r), acc);
      y[static_cast<size_t>(m) * ldy + o] += acc;
    }
  } else if (o < out_dim) {
    const float* bo = lora_b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc = __fmaf_rn(__ldg(tm + r), __ldg(bo + r), acc);
    y[static_cast<size_t>(m) * ldy + o] += acc;
  }
}

inline void launch_lora_sidecar(
    cudaStream_t stream,
    const float* d_x, int ldx,
    const float* d_lora_a, const float* d_lora_b,
    int M, int in_dim, int out_dim, int rank, float scale,
    float* d_tmp_r,
    float* d_y, int ldy) {
  if (M <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0 || !d_x || !d_lora_a || !d_lora_b || !d_tmp_r || !d_y) return;
  const dim3 g_down(static_cast<unsigned>(rank), static_cast<unsigned>(M));
  k_lora_down_proj<<<g_down, 256, 0, stream>>>(d_x, ldx, d_lora_a, in_dim, rank, scale, d_tmp_r);
  const dim3 g_up(static_cast<unsigned>((out_dim + 255) / 256), static_cast<unsigned>(M));
  k_lora_up_add<<<g_up, 256, 0, stream>>>(d_tmp_r, d_lora_b, out_dim, rank, d_y, ldy);
}

// ============================================================================================================
// 10. 100% GPU-Resident Lossless SpecInfer Multi-Branch Tree Rejection Sampler (`T > 0`, 0 Full-Vocab D2H)
// ============================================================================================================
struct GpuSpecInferKernelReq {
  int32_t row_offset;
  int32_t node_count;
  int32_t max_accept_draft;
  int32_t early_reject_leaf;
  int32_t early_reject_step;
  int32_t sel_top_k;
  int32_t sparse_draft_offset;
  int32_t top_k;
  float temperature;
  float top_p;
  float min_p;
  int32_t num_stop_ids;
  int32_t stop_ids[16];
  int32_t tokens[32];
  int32_t parent[32];
  int32_t node_stoch_step[32];
  double u_draws[64];
};

struct GpuSpecInferKernelOut {
  int32_t accepted_len;
  int32_t accepted_nodes[32];
  int32_t bonus_tok;
  int32_t u_consumed;
};

static constexpr int kSpecInferMaxStatRows = 2048;
static constexpr int kSpecInferStatChunks = 16;

struct alignas(16) GpuSpecInferRowStats {
  int32_t row_req_idx[kSpecInferMaxStatRows];  // >= 0: owning req index for fast Stage-1 precompute; -1: skip
  float s1_max[kSpecInferMaxStatRows * kSpecInferStatChunks];
  int32_t s1_idx[kSpecInferMaxStatRows * kSpecInferStatChunks];
  double s1_z[kSpecInferMaxStatRows * kSpecInferStatChunks];
  float rmax[kSpecInferMaxStatRows];
  int32_t max_idx[kSpecInferMaxStatRows];
  double zsum[kSpecInferMaxStatRows];
  uint8_t valid[kSpecInferMaxStatRows];
};

// Stage 1A: Multi-CTA parallel row-max & partition-sum across all SMs (`16` CTAs per active logit row!).
// Saturates all 170 RTX 5090 SMs even at `c=1..8`, turning `16 * 202K` serial softmax scans into `~0.04 ms`!
static __global__ void __launch_bounds__(256) k_specinfer_row_stats_s1(
    const float* __restrict__ d_logits,
    int V,
    float softcap,
    float output_multiplier,
    bool logits_already_scaled,
    const GpuSpecInferKernelReq* __restrict__ reqs,
    GpuSpecInferRowStats* __restrict__ stats) {
  __shared__ float s_max[8];
  __shared__ int32_t s_idx[8];
  __shared__ double s_z[8];
  __shared__ float s_cmax;

  const int ch = static_cast<int>(blockIdx.x);
  const int row_g = static_cast<int>(blockIdx.y);
  const int b = stats->row_req_idx[row_g];
  if (b < 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float inv_t = 1.0f / fmaxf(1e-5f, reqs[b].temperature);
  const float eff_mult = logits_already_scaled ? 1.0f : output_multiplier;
  const float eff_cap = logits_already_scaled ? 0.0f : softcap;
  const float comb_scale = eff_mult * inv_t;

  const int c_begin = (V * ch) / kSpecInferStatChunks;
  const int c_end = (V * (ch + 1)) / kSpecInferStatChunks;
  const float* __restrict__ row = d_logits + static_cast<size_t>(row_g) * V;

  auto eval_sl = [&](int i) -> float {
    float l = __ldg(row + i);
    if (eff_cap > 0.0f) {
      l = eff_cap * tanhf((l * eff_mult) / eff_cap);
      return (isfinite(l) && l > -1e30f) ? (l * inv_t) : -1e38f;
    }
    l *= comb_scale;
    return (isfinite(l) && (l > -1e30f * inv_t)) ? l : -1e38f;
  };

  float best_v = -1e38f;
  int32_t best_i = 0x7FFFFFFF;
  if (eff_cap <= 0.0f && ((c_begin & 3) == 0) && ((c_end & 3) == 0)) {
    const int i4_b = c_begin >> 2;
    const int i4_e = c_end >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const float raw_floor = -1e30f;
    for (int i4 = i4_b + tid; i4 < i4_e; i4 += 256) {
      const float4 r4 = __ldg(row4 + i4);
      const int base = i4 << 2;
      const float v0 = (isfinite(r4.x) && r4.x > raw_floor) ? (r4.x * comb_scale) : -1e38f;
      const float v1 = (isfinite(r4.y) && r4.y > raw_floor) ? (r4.y * comb_scale) : -1e38f;
      const float v2 = (isfinite(r4.z) && r4.z > raw_floor) ? (r4.z * comb_scale) : -1e38f;
      const float v3 = (isfinite(r4.w) && r4.w > raw_floor) ? (r4.w * comb_scale) : -1e38f;
      if (v0 > best_v || (v0 == best_v && base + 0 < best_i)) { best_v = v0; best_i = base + 0; }
      if (v1 > best_v || (v1 == best_v && base + 1 < best_i)) { best_v = v1; best_i = base + 1; }
      if (v2 > best_v || (v2 == best_v && base + 2 < best_i)) { best_v = v2; best_i = base + 2; }
      if (v3 > best_v || (v3 == best_v && base + 3 < best_i)) { best_v = v3; best_i = base + 3; }
    }
  } else {
    for (int i = c_begin + tid; i < c_end; i += 256) {
      const float v = eval_sl(i);
      if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) {
    s_max[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float gv = (lane < 8) ? s_max[lane] : -1e38f;
    int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
      if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
    }
    if (lane == 0) {
      s_cmax = gv;
      stats->s1_max[row_g * kSpecInferStatChunks + ch] = gv;
      stats->s1_idx[row_g * kSpecInferStatChunks + ch] = gi;
    }
  }
  __syncthreads();

  const float cmax = s_cmax;
  double my_z = 0.0;
  if (cmax > -1e30f) {
    if (eff_cap <= 0.0f && ((c_begin & 3) == 0) && ((c_end & 3) == 0)) {
      const int i4_b = c_begin >> 2;
      const int i4_e = c_end >> 2;
      const float4* row4 = reinterpret_cast<const float4*>(row);
      const float raw_floor = -1e30f;
      for (int i4 = i4_b + tid; i4 < i4_e; i4 += 256) {
        const float4 r4 = __ldg(row4 + i4);
        if (isfinite(r4.x) && r4.x > raw_floor) my_z += static_cast<double>(expf(r4.x * comb_scale - cmax));
        if (isfinite(r4.y) && r4.y > raw_floor) my_z += static_cast<double>(expf(r4.y * comb_scale - cmax));
        if (isfinite(r4.z) && r4.z > raw_floor) my_z += static_cast<double>(expf(r4.z * comb_scale - cmax));
        if (isfinite(r4.w) && r4.w > raw_floor) my_z += static_cast<double>(expf(r4.w * comb_scale - cmax));
      }
    } else {
      for (int i = c_begin + tid; i < c_end; i += 256) {
        const float sl = eval_sl(i);
        if (sl > -1e30f) my_z += static_cast<double>(expf(sl - cmax));
      }
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    my_z += __shfl_xor_sync(0xFFFFFFFFu, my_z, mask);
  }
  if (lane == 0) s_z[warp] = my_z;
  __syncthreads();
  if (warp == 0) {
    double tz = (lane < 8) ? s_z[lane] : 0.0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      tz += __shfl_xor_sync(0xFFFFFFFFu, tz, mask);
    }
    if (lane == 0) {
      stats->s1_z[row_g * kSpecInferStatChunks + ch] = tz;
    }
  }
}

// Stage 1B: 1-warp reduction across the 16 chunks per row -> exact `(rmax, max_idx, zsum)`.
static __global__ void __launch_bounds__(32) k_specinfer_row_stats_s2(
    GpuSpecInferRowStats* __restrict__ stats) {
  const int row_g = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (stats->row_req_idx[row_g] < 0) {
    if (lane == 0) stats->valid[row_g] = 0;
    return;
  }
  float cm = (lane < kSpecInferStatChunks) ? stats->s1_max[row_g * kSpecInferStatChunks + lane] : -1e38f;
  int32_t ci = (lane < kSpecInferStatChunks) ? stats->s1_idx[row_g * kSpecInferStatChunks + lane] : 0x7FFFFFFF;
  const double cz = (lane < kSpecInferStatChunks) ? stats->s1_z[row_g * kSpecInferStatChunks + lane] : 0.0;

  float gm = cm;
  int32_t gi = ci;
#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
    if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
  }
  const float eff_gm = (gm <= -1e30f) ? 0.0f : gm;
  const int32_t eff_gi = (gi == 0x7FFFFFFF) ? 0 : gi;

  double scaled_z = (lane < kSpecInferStatChunks && cm > -1e30f && cz > 0.0)
                        ? (cz * exp(static_cast<double>(cm) - static_cast<double>(eff_gm)))
                        : 0.0;
#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    scaled_z += __shfl_xor_sync(0xFFFFFFFFu, scaled_z, mask);
  }
  if (lane == 0) {
    stats->rmax[row_g] = eff_gm;
    stats->max_idx[row_g] = eff_gi;
    stats->zsum[row_g] = fmax(1e-30, scaled_z);
    stats->valid[row_g] = 1;
  }
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

static __global__ void __launch_bounds__(512) k_specinfer_verify_sample_gpu(
    const float* __restrict__ d_logits,
    int V,
    float softcap,
    float output_multiplier,
    bool logits_already_scaled,
    const GpuSpecInferKernelReq* __restrict__ reqs,
    const int32_t* __restrict__ sparse_ids,
    const float* __restrict__ sparse_probs,
    GpuSpecInferKernelOut* __restrict__ outs,
    const GpuSpecInferRowStats* __restrict__ row_stats = nullptr) {
  __shared__ double s_dred[16];
  __shared__ float s_fred[16];
  __shared__ int32_t s_ired[16];
  __shared__ float s_row_max;
  __shared__ int32_t s_max_idx;
  __shared__ double s_z_filt;
  __shared__ float s_min_w_thresh;
  __shared__ bool s_use_min_p;
  __shared__ bool s_has_cut;
  __shared__ float s_tau_cut;
  __shared__ int32_t s_tie_idx_cut;

  __shared__ int32_t s_sp_ids[32];
  __shared__ float s_sp_probs[32];
  __shared__ int32_t s_sp_cnt;
  __shared__ int32_t s_zero_ids[32];
  __shared__ int32_t s_zero_cnt;
  __shared__ uint32_t s_mod_bloom;

  __shared__ int32_t s_det_children[32];
  __shared__ int32_t s_det_cnt;
  __shared__ int32_t s_ctrl;  // >= 0: next cur_node; -1: finished
  __shared__ int32_t s_acc_len;
  __shared__ bool s_resid_valid;
  __shared__ double s_r_sum;
  __shared__ double s_u_cat;
  __shared__ int32_t s_win_tok;
  __shared__ int32_t s_fallback_tok;

  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const GpuSpecInferKernelReq req = reqs[b];
  const int M = req.node_count;
  const float inv_t = 1.0f / fmaxf(1e-5f, req.temperature);
  const float eff_mult = logits_already_scaled ? 1.0f : output_multiplier;
  const float eff_cap = logits_already_scaled ? 0.0f : softcap;
  const float comb_scale = eff_mult * inv_t;

  if (tid == 0) {
    outs[b].accepted_len = 1;
    outs[b].accepted_nodes[0] = 0;
    outs[b].bonus_tok = 0;
    outs[b].u_consumed = 0;
    s_ctrl = (M > 0) ? 0 : -1;
  }
  __syncthreads();
  if (s_ctrl < 0 || V <= 0) return;

  auto block_sum_f64 = [&](double val) -> double {
    val = warp_reduce_sum_f64(val);
    if (lane == 0) s_dred[warp] = val;
    __syncthreads();
    if (warp == 0) {
      double tot = (lane < 16) ? s_dred[lane] : 0.0;
      tot = warp_reduce_sum_f64(tot);
      if (lane == 0) s_dred[0] = tot;
    }
    __syncthreads();
    return s_dred[0];
  };

  auto block_sum_i32_f64 = [&](int c, double w, int& out_c, double& out_w) {
    c = warp_reduce_sum_i32(c);
    w = warp_reduce_sum_f64(w);
    if (lane == 0) {
      s_ired[warp] = c;
      s_dred[warp] = w;
    }
    __syncthreads();
    if (warp == 0) {
      int tc = (lane < 16) ? s_ired[lane] : 0;
      double tw = (lane < 16) ? s_dred[lane] : 0.0;
      tc = warp_reduce_sum_i32(tc);
      tw = warp_reduce_sum_f64(tw);
      if (lane == 0) {
        s_ired[0] = tc;
        s_dred[0] = tw;
      }
    }
    __syncthreads();
    out_c = s_ired[0];
    out_w = s_dred[0];
  };

  int cur_node = 0;
  int u_cursor = 0;
  int acc_len = 1;

  while (true) {
    const float* __restrict__ row = d_logits + static_cast<size_t>(req.row_offset + cur_node) * V;
    auto eval_sl = [&](int i) -> float {
      float l = __ldg(row + i);
      if (eff_cap > 0.0f) {
        l = eff_cap * tanhf((l * eff_mult) / eff_cap);
        return (isfinite(l) && l > -1e30f) ? (l * inv_t) : -1e38f;
      }
      l *= comb_scale;
      return (isfinite(l) && (l > -1e30f * inv_t)) ? l : -1e38f;
    };

    // 1) Row-wide max scaled logit `(s_row_max, s_max_idx)` & `s_z_filt`:
    //    Fast O(1) lookup from Multi-CTA Stage-1 precompute when active (unfiltered temperature sampling),
    //    else exact full-vocab block reduction (handles `min_p` / `top_k` / `top_p` identically to CPU).
    const int g_row = req.row_offset + cur_node;
    const bool use_min_p_req = (req.min_p > 0.0f && req.min_p < 1.0f);
    const bool use_top_k = (req.top_k > 0 && req.top_k < V);
    const bool use_top_p = (req.top_p > 0.0f && req.top_p < 1.0f);
    const bool fast_precomp = (row_stats != nullptr) && (g_row >= 0) && (g_row < kSpecInferMaxStatRows) &&
                              (row_stats->valid[g_row] != 0) && !use_min_p_req && !use_top_k && !use_top_p;

    if (fast_precomp) {
      if (tid == 0) {
        s_row_max = row_stats->rmax[g_row];
        s_max_idx = row_stats->max_idx[g_row];
        s_z_filt = row_stats->zsum[g_row];
        s_use_min_p = false;
        s_min_w_thresh = 0.0f;
        s_has_cut = false;
        s_tau_cut = -1e38f;
        s_tie_idx_cut = V;
      }
      __syncthreads();
    } else {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    if (eff_cap <= 0.0f && (V & 3) == 0) {
      const int n4 = V >> 2;
      const float4* row4 = reinterpret_cast<const float4*>(row);
      const float raw_floor = -1e30f;
      for (int i4 = tid; i4 < n4; i4 += 512) {
        const float4 r4 = __ldg(row4 + i4);
        const int base = i4 << 2;
        const float v0 = (isfinite(r4.x) && r4.x > raw_floor) ? (r4.x * comb_scale) : -1e38f;
        const float v1 = (isfinite(r4.y) && r4.y > raw_floor) ? (r4.y * comb_scale) : -1e38f;
        const float v2 = (isfinite(r4.z) && r4.z > raw_floor) ? (r4.z * comb_scale) : -1e38f;
        const float v3 = (isfinite(r4.w) && r4.w > raw_floor) ? (r4.w * comb_scale) : -1e38f;
        if (v0 > best_v || (v0 == best_v && base + 0 < best_i)) { best_v = v0; best_i = base + 0; }
        if (v1 > best_v || (v1 == best_v && base + 1 < best_i)) { best_v = v1; best_i = base + 1; }
        if (v2 > best_v || (v2 == best_v && base + 2 < best_i)) { best_v = v2; best_i = base + 2; }
        if (v3 > best_v || (v3 == best_v && base + 3 < best_i)) { best_v = v3; best_i = base + 3; }
      }
    } else {
      for (int i = tid; i < V; i += 512) {
        const float v = eval_sl(i);
        if (v > best_v || (v == best_v && i < best_i)) {
          best_v = v;
          best_i = i;
        }
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_fred[warp] = best_v;
      s_ired[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
      float gv = (lane < 16) ? s_fred[lane] : -1e38f;
      int32_t gi = (lane < 16) ? s_ired[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (ov > gv || (ov == gv && oi < gi)) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_row_max = (gv <= -1e30f) ? 0.0f : gv;
        s_max_idx = (gi == 0x7FFFFFFF) ? 0 : gi;
        s_use_min_p = use_min_p_req;
        s_min_w_thresh = s_use_min_p ? req.min_p : 0.0f;
        s_has_cut = false;
        s_tau_cut = -1e38f;
        s_tie_idx_cut = V;
      }
    }
    __syncthreads();

    const float rmax_loc = s_row_max;
    const int32_t max_idx_loc = s_max_idx;
    const bool use_min_p_loc = s_use_min_p;
    const float min_w_loc = s_min_w_thresh;

    if (!use_min_p_loc && !use_top_k && !use_top_p) {
      double my_z = 0.0;
      if (eff_cap <= 0.0f && (V & 3) == 0) {
        const int n4 = V >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float raw_floor = -1e30f;
        for (int i4 = tid; i4 < n4; i4 += 512) {
          const float4 r4 = __ldg(row4 + i4);
          if (isfinite(r4.x) && r4.x > raw_floor) my_z += static_cast<double>(expf(r4.x * comb_scale - rmax_loc));
          if (isfinite(r4.y) && r4.y > raw_floor) my_z += static_cast<double>(expf(r4.y * comb_scale - rmax_loc));
          if (isfinite(r4.z) && r4.z > raw_floor) my_z += static_cast<double>(expf(r4.z * comb_scale - rmax_loc));
          if (isfinite(r4.w) && r4.w > raw_floor) my_z += static_cast<double>(expf(r4.w * comb_scale - rmax_loc));
        }
      } else {
        for (int i = tid; i < V; i += 512) {
          const float sl = eval_sl(i);
          if (sl > -1e30f) my_z += static_cast<double>(expf(sl - rmax_loc));
        }
      }
      const double z_tot = block_sum_f64(my_z);
      if (tid == 0) {
        s_z_filt = fmax(1e-30, z_tot);
      }
      __syncthreads();
    } else {
      // Filtered (`min_p` / `top_k` / `top_p`) exact threshold solver:
      const float rmax = rmax_loc;
      const int32_t max_idx = max_idx_loc;
      const bool use_min_p = use_min_p_loc;
      const float min_w = min_w_loc;
      double my_z_raw = 0.0;
      double my_z_mp = 0.0;
      int my_c_mp = 0;
      for (int i = tid; i < V; i += 512) {
        const float sl = eval_sl(i);
        if (sl > -1e30f) {
          const float w = expf(sl - rmax);
          my_z_raw += static_cast<double>(w);
          if (i == max_idx || !use_min_p || w >= min_w) {
            my_z_mp += static_cast<double>(w);
            my_c_mp += 1;
          }
        }
      }
      const double z_raw = fmax(1e-30, block_sum_f64(my_z_raw));
      int cnt_mp = 0;
      double z_mp = 0.0;
      block_sum_i32_f64(my_c_mp, my_z_mp, cnt_mp, z_mp);
      if (tid == 0) {
        s_z_filt = fmax(1e-30, z_mp);
      }
      __syncthreads();

      auto passes_mp = [&](int i, float sl, float w) -> bool {
        return (sl > -1e30f) && (i == max_idx || !use_min_p || w >= min_w);
      };

      float cur_tau = -1e38f;
      int32_t cur_tie_idx = V;
      bool active_cut = false;

      if (use_top_k && cnt_mp > req.top_k) {
        float lo = rmax - 90.0f;
        float hi = rmax;
        for (int it = 0; it < 32; ++it) {
          const float mid = 0.5f * (lo + hi);
          int my_gt = 0;
          double dummy = 0.0;
          for (int i = tid; i < V; i += 512) {
            const float sl = eval_sl(i);
            if (sl > mid) {
              const float w = expf(sl - rmax);
              if (passes_mp(i, sl, w)) my_gt += 1;
            }
          }
          int tot_gt = 0;
          block_sum_i32_f64(my_gt, 0.0, tot_gt, dummy);
          if (tot_gt >= req.top_k) lo = mid;
          else hi = mid;
        }
        cur_tau = lo;
        active_cut = true;
        int my_gt = 0, my_ge = 0;
        double d0 = 0.0, d1 = 0.0;
        for (int i = tid; i < V; i += 512) {
          const float sl = eval_sl(i);
          if (sl >= cur_tau) {
            const float w = expf(sl - rmax);
            if (passes_mp(i, sl, w)) {
              my_ge += 1;
              if (sl > cur_tau) my_gt += 1;
            }
          }
        }
        int tot_gt = 0, tot_ge = 0;
        block_sum_i32_f64(my_gt, 0.0, tot_gt, d0);
        block_sum_i32_f64(my_ge, 0.0, tot_ge, d1);
        const int need_eq = req.top_k - tot_gt;
        if (tot_ge > req.top_k && need_eq > 0) {
          int ilo = 0, ihi = V - 1;
          for (int it = 0; it < 19 && ilo < ihi; ++it) {
            const int imid = (ilo + ihi) >> 1;
            int my_eq = 0;
            for (int i = tid; i <= imid; i += 512) {
              const float sl = eval_sl(i);
              if (sl == cur_tau) {
                const float w = expf(sl - rmax);
                if (passes_mp(i, sl, w)) my_eq += 1;
              }
            }
            int tot_eq = 0;
            block_sum_i32_f64(my_eq, 0.0, tot_eq, d0);
            if (tot_eq >= need_eq) ihi = imid;
            else ilo = imid + 1;
          }
          cur_tie_idx = ilo;
        } else if (need_eq <= 0) {
          cur_tie_idx = -1;
        }
      }

      auto passes_topk = [&](int i, float sl, float w) -> bool {
        if (!passes_mp(i, sl, w)) return false;
        if (!active_cut) return true;
        return (sl > cur_tau) || (sl == cur_tau && i <= cur_tie_idx);
      };

      if (use_top_p) {
        double my_w_tk = 0.0;
        int my_c_tk = 0;
        for (int i = tid; i < V; i += 512) {
          const float sl = eval_sl(i);
          if (sl > -1e30f) {
            const float w = expf(sl - rmax);
            if (passes_topk(i, sl, w)) {
              my_w_tk += static_cast<double>(w);
              my_c_tk += 1;
            }
          }
        }
        int cnt_tk = 0;
        double z_tk = 0.0;
        block_sum_i32_f64(my_c_tk, my_w_tk, cnt_tk, z_tk);
        const double w_target = static_cast<double>(req.top_p) * z_raw;
        if (cnt_tk > 1 && z_tk > w_target) {
          float lo = active_cut ? fmaxf(cur_tau, rmax - 90.0f) : (rmax - 90.0f);
          float hi = rmax;
          for (int it = 0; it < 32; ++it) {
            const float mid = 0.5f * (lo + hi);
            double my_w = 0.0;
            for (int i = tid; i < V; i += 512) {
              const float sl = eval_sl(i);
              if (sl > mid) {
                const float w = expf(sl - rmax);
                if (passes_topk(i, sl, w)) my_w += static_cast<double>(w);
              }
            }
            const double tot_w = block_sum_f64(my_w);
            if (tot_w >= w_target) lo = mid;
            else hi = mid;
          }
          const float p_tau = lo;
          double my_w_gt = 0.0, my_w_ge = 0.0;
          int my_c_gt = 0;
          for (int i = tid; i < V; i += 512) {
            const float sl = eval_sl(i);
            if (sl >= p_tau) {
              const float w = expf(sl - rmax);
              if (passes_topk(i, sl, w)) {
                my_w_ge += static_cast<double>(w);
                if (sl > p_tau) {
                  my_w_gt += static_cast<double>(w);
                  my_c_gt += 1;
                }
              }
            }
          }
          int c_gt = 0;
          double w_gt = 0.0;
          block_sum_i32_f64(my_c_gt, my_w_gt, c_gt, w_gt);
          const double w_ge = block_sum_f64(my_w_ge);
          int32_t p_tie_idx = V;
          if (w_gt >= w_target && c_gt >= 1) {
            p_tie_idx = -1;
          } else if (w_ge > w_target) {
            const double rem_w = fmax(0.0, w_target - w_gt);
            int ilo = 0, ihi = V - 1;
            for (int it = 0; it < 19 && ilo < ihi; ++it) {
              const int imid = (ilo + ihi) >> 1;
              double my_eq_w = 0.0;
              for (int i = tid; i <= imid; i += 512) {
                const float sl = eval_sl(i);
                if (sl == p_tau) {
                  const float w = expf(sl - rmax);
                  if (passes_topk(i, sl, w)) my_eq_w += static_cast<double>(w);
                }
              }
              const double tot_eq_w = block_sum_f64(my_eq_w);
              if (tot_eq_w >= rem_w) ihi = imid;
              else ilo = imid + 1;
            }
            p_tie_idx = ilo;
          }
          cur_tau = p_tau;
          cur_tie_idx = p_tie_idx;
          active_cut = true;
        }
      }

      double my_zf = 0.0;
      for (int i = tid; i < V; i += 512) {
        const float sl = eval_sl(i);
        if (sl > -1e30f) {
          const float w = expf(sl - rmax);
          const bool ok = passes_mp(i, sl, w) &&
                          (!active_cut || sl > cur_tau || (sl == cur_tau && i <= cur_tie_idx));
          if (ok) my_zf += static_cast<double>(w);
        }
      }
      const double zf = block_sum_f64(my_zf);
      if (tid == 0) {
        s_has_cut = active_cut;
        s_tau_cut = cur_tau;
        s_tie_idx_cut = cur_tie_idx;
        s_z_filt = fmax(1e-30, zf);
      }
      __syncthreads();
    }
    }  // end !fast_precomp

    const float rmax = s_row_max;
    const int32_t max_idx = s_max_idx;
    const bool use_min_p = s_use_min_p;
    const float min_w = s_min_w_thresh;
    const double inv_z_filt = 1.0 / s_z_filt;
    const bool has_cut = s_has_cut;
    const float tau_cut = s_tau_cut;
    const int32_t tie_cut = s_tie_idx_cut;

    auto eval_p_orig = [&](int i) -> float {
      if (i < 0 || i >= V) return 0.0f;
      const float sl = eval_sl(i);
      if (sl <= -1e30f) return 0.0f;
      if (has_cut && !(sl > tau_cut || (sl == tau_cut && i <= tie_cut))) return 0.0f;
      const float w = expf(sl - rmax);
      if (use_min_p && i != max_idx && w < min_w) return 0.0f;
      return static_cast<float>(static_cast<double>(w) * inv_z_filt);
    };

    // 2) Thread 0 gathers children of `cur_node` & tests stochastic Stage 1:
    if (tid == 0) {
      s_sp_cnt = 0;
      s_zero_cnt = 0;
      s_mod_bloom = 0u;
      s_resid_valid = true;
      s_r_sum = 1.0;

      int stoch_c = -1;
      int det_n = 0;
      for (int c = cur_node + 1; c < M; ++c) {
        if (req.parent[c] != cur_node) continue;
        if (req.node_stoch_step[c] >= 0 && stoch_c < 0) {
          stoch_c = c;
        } else if (det_n < 32) {
          s_det_children[det_n++] = c;
        }
      }
      s_det_cnt = det_n;
      s_ctrl = -2;  // -2 = need residual check / rejection handling
      if (stoch_c >= 0) {
        const int step = req.node_stoch_step[stoch_c];
        const int32_t cand = req.tokens[stoch_c];
        const float pt = eval_p_orig(cand);
        float qd = 1.0f;
        const bool have_sp =
            (sparse_ids != nullptr && sparse_probs != nullptr && req.sel_top_k > 0 && req.sparse_draft_offset >= 0);
        if (have_sp) {
          qd = 0.0f;
          const size_t sb = static_cast<size_t>(req.sparse_draft_offset + step) * static_cast<size_t>(req.sel_top_k);
          const int k_lim = (req.sel_top_k <= 32) ? req.sel_top_k : 32;
          for (int j = 0; j < k_lim; ++j) {
            const int32_t cid = sparse_ids[sb + j];
            const float cp = sparse_probs[sb + j];
            s_sp_ids[j] = cid;
            s_sp_probs[j] = cp;
            if (cid == cand) qd += cp;
          }
          bool acc_s = false;
          if (qd <= 0.0f) {
            acc_s = (pt > 0.0f);
          } else {
            const double u = req.u_draws[u_cursor++];
            acc_s = (u * static_cast<double>(qd) < static_cast<double>(pt));
          }
          if (acc_s) {
            s_ctrl = stoch_c;  // Accepted stochastic child!
          } else {
            s_sp_cnt = k_lim;
            uint32_t bl = 0u;
            for (int j = 0; j < k_lim; ++j) {
              if (s_sp_ids[j] >= 0) bl |= (1u << (static_cast<uint32_t>(s_sp_ids[j]) & 31u));
            }
            s_mod_bloom = bl;
          }
        } else {
          const double u = req.u_draws[u_cursor++];
          if (u < static_cast<double>(pt)) {
            s_ctrl = stoch_c;
          } else {
            if (cand >= 0 && cand < V) {
              s_zero_ids[0] = cand;
              s_zero_cnt = 1;
              s_mod_bloom |= (1u << (static_cast<uint32_t>(cand) & 31u));
            }
          }
        }
      } else if (det_n == 0 &&
                 req.early_reject_leaf == cur_node &&
                 req.early_reject_step >= 0 &&
                 sparse_ids != nullptr &&
                 sparse_probs != nullptr &&
                 req.sel_top_k > 0 &&
                 req.sparse_draft_offset >= 0) {
        const size_t sb =
            static_cast<size_t>(req.sparse_draft_offset + req.early_reject_step) * static_cast<size_t>(req.sel_top_k);
        const int k_lim = (req.sel_top_k <= 32) ? req.sel_top_k : 32;
        uint32_t bl = 0u;
        for (int j = 0; j < k_lim; ++j) {
          s_sp_ids[j] = sparse_ids[sb + j];
          s_sp_probs[j] = sparse_probs[sb + j];
          if (s_sp_ids[j] >= 0) bl |= (1u << (static_cast<uint32_t>(s_sp_ids[j]) & 31u));
        }
        s_sp_cnt = k_lim;
        s_mod_bloom = bl;
      }
    }
    __syncthreads();

    auto eval_u_rem = [&](int i) -> float {
      float p = eval_p_orig(i);
      if (p <= 0.0f) return 0.0f;
      const uint32_t bl = s_mod_bloom;
      if (((bl >> (static_cast<uint32_t>(i) & 31u)) & 1u) == 0u) return p;
      const int zc = s_zero_cnt;
      for (int z = 0; z < zc; ++z) {
        if (s_zero_ids[z] == i) return 0.0f;
      }
      const int sc = s_sp_cnt;
      for (int j = 0; j < sc; ++j) {
        if (s_sp_ids[j] == i) p -= s_sp_probs[j];
      }
      return fmaxf(0.0f, p);
    };

    if (s_ctrl == -2) {
      // If Stage 1 (or early_reject_leaf) modified residual, compute normalized `s_r_sum`:
      if (s_sp_cnt > 0 || s_zero_cnt > 0) {
        double my_r = 0.0;
        for (int i = tid; i < V; i += 512) my_r += static_cast<double>(eval_u_rem(i));
        const double rtot = block_sum_f64(my_r);
        if (tid == 0) {
          s_r_sum = rtot;
          s_resid_valid = (rtot > 1e-12);
        }
        __syncthreads();
      }

      // Stage 2..B: test deterministic backup branches sequentially against normalized residual:
      for (int di = 0; di < s_det_cnt; ++di) {
        if (!s_resid_valid || s_ctrl >= 0) break;
        if (tid == 0) {
          const int dc = s_det_children[di];
          const int32_t cand = req.tokens[dc];
          const float ur = (cand >= 0 && cand < V) ? eval_u_rem(cand) : 0.0f;
          const float pr = (s_r_sum > 1e-12) ? static_cast<float>(static_cast<double>(ur) / s_r_sum) : 0.0f;
          if (pr > 0.0f) {
            const double u = req.u_draws[u_cursor++];
            if (u < static_cast<double>(pr)) {
              s_ctrl = dc;
            }
          }
          if (s_ctrl < 0 && cand >= 0 && cand < V && s_zero_cnt < 32) {
            s_zero_ids[s_zero_cnt++] = cand;
            s_mod_bloom |= (1u << (static_cast<uint32_t>(cand) & 31u));
          }
        }
        __syncthreads();
        if (s_ctrl < 0) {
          double my_r = 0.0;
          for (int i = tid; i < V; i += 512) my_r += static_cast<double>(eval_u_rem(i));
          const double rtot = block_sum_f64(my_r);
          if (tid == 0) {
            s_r_sum = rtot;
            s_resid_valid = (rtot > 1e-12);
          }
          __syncthreads();
        }
      }
    }

    // Did a child get accepted at `cur_node`?
    if (s_ctrl >= 0) {
      const int acc_child = s_ctrl;
      if (tid == 0) {
        const int32_t cand = req.tokens[acc_child];
        bool is_stop = false;
        for (int si = 0; si < req.num_stop_ids; ++si) {
          if (req.stop_ids[si] == cand) { is_stop = true; break; }
        }
        if (is_stop || acc_len > req.max_accept_draft) {
          outs[b].accepted_len = acc_len;
          outs[b].bonus_tok = cand;
          outs[b].u_consumed = u_cursor;
          s_ctrl = -1;
        } else {
          outs[b].accepted_nodes[acc_len++] = acc_child;
          outs[b].accepted_len = acc_len;
          s_acc_len = acc_len;
        }
      }
      __syncthreads();
      if (s_ctrl < 0) return;
      cur_node = acc_child;
      acc_len = s_acc_len;
      continue;
    }

    // Leaf or all children rejected at `cur_node`: exact left-to-right `double` prefix-sum categorical draw!
    if (tid == 0) {
      s_u_cat = req.u_draws[u_cursor++];
      s_win_tok = -1;
      s_fallback_tok = 0;
    }
    __syncthreads();

    const bool use_resid = s_resid_valid && (s_sp_cnt > 0 || s_zero_cnt > 0);
    const double inv_r = use_resid ? (1.0 / s_r_sum) : 1.0;
    const int chunk_sz = (V + 511) >> 9;
    const int c_begin = (tid * chunk_sz < V) ? (tid * chunk_sz) : V;
    const int c_end = (c_begin + chunk_sz < V) ? (c_begin + chunk_sz) : V;

    double my_mass = 0.0;
    int32_t my_last_nz = -1;
    for (int i = c_begin; i < c_end; ++i) {
      const float pr = use_resid ? static_cast<float>(static_cast<double>(eval_u_rem(i)) * inv_r) : eval_p_orig(i);
      if (pr > 0.0f) {
        my_mass += static_cast<double>(pr);
        my_last_nz = i;
      }
    }

    // Warp inclusive scan of `my_mass`:
    double w_incl = my_mass;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const double prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
      if (lane >= off) w_incl += prev;
    }
    if (lane == 31) s_dred[warp] = w_incl;
    __syncthreads();

    if (warp == 0) {
      double wp = (lane < 16) ? s_dred[lane] : 0.0;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        const double prev = __shfl_up_sync(0xFFFFFFFFu, wp, off);
        if (lane >= off) wp += prev;
      }
      if (lane < 16) s_dred[lane] = wp;
    }
    __syncthreads();

    const double warp_base = (warp > 0) ? s_dred[warp - 1] : 0.0;
    const double prefix_before = warp_base + (w_incl - my_mass);
    const double u_draw = s_u_cat;  // matches CPU `u01(rng)` tested directly against normalized cumulative mass!

    const bool hit_chunk =
        (my_mass > 0.0) &&
        ((u_draw <= 0.0) ? (prefix_before == 0.0)
                         : (prefix_before < u_draw && u_draw <= prefix_before + my_mass));
    if (hit_chunk) {
      double cur_c = prefix_before;
      int32_t picked = my_last_nz;
      for (int i = c_begin; i < c_end; ++i) {
        const float pr = use_resid ? static_cast<float>(static_cast<double>(eval_u_rem(i)) * inv_r) : eval_p_orig(i);
        if (pr > 0.0f) {
          cur_c += static_cast<double>(pr);
          if (u_draw <= cur_c) {
            picked = i;
            break;
          }
        }
      }
      s_win_tok = picked;
    }

    // Track global highest-index non-zero token as exact `sample_categorical` rounding fallback when `u_draw >= total_mass`:
    int32_t w_last = my_last_nz;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      w_last = max(w_last, __shfl_xor_sync(0xFFFFFFFFu, w_last, mask));
    }
    if (lane == 0) s_ired[warp] = w_last;
    __syncthreads();
    if (warp == 0) {
      int32_t gl = (lane < 16) ? s_ired[lane] : -1;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        gl = max(gl, __shfl_xor_sync(0xFFFFFFFFu, gl, mask));
      }
      if (lane == 0) {
        if (gl >= 0) s_fallback_tok = gl;
        outs[b].accepted_len = acc_len;
        outs[b].bonus_tok = (s_win_tok >= 0) ? s_win_tok : s_fallback_tok;
        outs[b].u_consumed = u_cursor;
      }
    }
    return;
  }
}

inline void launch_specinfer_verify_sample_gpu(
    cudaStream_t stream,
    const float* d_logits,
    int V,
    float softcap,
    float output_multiplier,
    bool logits_already_scaled,
    const GpuSpecInferKernelReq* d_reqs,
    int num_reqs,
    const int32_t* d_sparse_ids,
    const float* d_sparse_probs,
    GpuSpecInferKernelOut* d_outs,
    GpuSpecInferRowStats* d_row_stats = nullptr,
    int total_stat_rows = 0) {
  if (num_reqs <= 0 || V <= 0 || !d_logits || !d_reqs || !d_outs) return;
  const bool run_stage1 = (d_row_stats != nullptr && total_stat_rows > 0 && V >= 2048);
  if (run_stage1) {
    const int clamped_rows = (total_stat_rows <= kSpecInferMaxStatRows) ? total_stat_rows : kSpecInferMaxStatRows;
    const dim3 s1_grid(static_cast<unsigned>(kSpecInferStatChunks), static_cast<unsigned>(clamped_rows));
    k_specinfer_row_stats_s1<<<s1_grid, 256, 0, stream>>>(
        d_logits, V, softcap, output_multiplier, logits_already_scaled, d_reqs, d_row_stats);
    k_specinfer_row_stats_s2<<<static_cast<unsigned>(clamped_rows), 32, 0, stream>>>(d_row_stats);
  }
  k_specinfer_verify_sample_gpu<<<static_cast<unsigned>(num_reqs), 512, 0, stream>>>(
      d_logits, V, softcap, output_multiplier, logits_already_scaled,
      d_reqs, d_sparse_ids, d_sparse_probs, d_outs,
      run_stage1 ? d_row_stats : nullptr);
}

}  // namespace axd::kern::gpu
