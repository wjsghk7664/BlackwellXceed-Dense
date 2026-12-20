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

#include "kern/arch_policy.cuh"
#include "model/dense_model.h"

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

__device__ __forceinline__ float dev_gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ __half clamp_to_f16(float v) {
  v = isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f;
  return __float2half_rn(v);
}

// ---- 1. RMSNorm (`M` rows x `D` cols, with optional zero-copy mapped host mirror `y_mapped` & fused FP16 cast `y_f16`) ----
static __global__ void __launch_bounds__(256) k_rmsnorm_rows(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, int D, float eps, bool add_unit_offset,
    float* __restrict__ y, int ldy,
    float* __restrict__ y_mapped = nullptr, int ldm = 0,
    __half* __restrict__ y_f16 = nullptr) {
  __shared__ float warp_sums[8];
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
    if (lane == 0) warp_sums[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = warp_sums[0];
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
// symmetric per-head INT8 + FP16 scale (`KV_INT8=true`, cutting KV VRAM & KV GDDR bandwidth by ~2x!).
template <bool KV_INT8 = false>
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
    void* __restrict__ k_cache_raw,         // `__half*` if !KV_INT8 else `int8_t*`
    void* __restrict__ v_cache_raw,         // `__half*` if !KV_INT8 else `int8_t*`
    __half* __restrict__ k_scale_cache = nullptr,  // [kv_cap_tokens, n_head_kv] when KV_INT8
    __half* __restrict__ v_scale_cache = nullptr) {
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
      const int n_per_lane = head_dim >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        float v = qh[d] + (bq ? bq[h * head_dim + d] : 0.0f);
        vals[u] = v;
        sq += v * v;
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float nw = norm_add_unit ? (1.0f + q_norm_w[d]) : q_norm_w[d];
          vals[u] *= inv * nw;
        }
      }
      for (int u = 0; u < n_per_lane; ++u) qh[u * 32 + lane] = vals[u];
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = exp2f(static_cast<float>(2 * pair) * neg_log2_base);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = qh[i0], x1 = qh[i1];
        qh[i0] = x0 * c - x1 * s;
        qh[i1] = x1 * c + x0 * s;
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      const float* vh_in = (!k_eq_v && v_raw) ? (v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim) : nullptr;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * head_dim;

      float kvals[16];
      float vvals[16];
      const int n_per_lane = head_dim >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        const float kv = kh_in[d] + (bk ? bk[hkv * head_dim + d] : 0.0f);
        kvals[u] = kv;
        sq += kv * kv;
      }
      sq = warp_reduce_sum(sq);
      const float inv_k_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);

      // Compute V (with weightless `v_norm` on ALL Gemma 4 layers or Global K==V!).
      if (k_eq_v) {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = kvals[u] * inv_k_rms;
      } else if (vh_in) {
        float vsq = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float vv = vh_in[d] + (bv ? bv[hkv * head_dim + d] : 0.0f);
          vvals[u] = vv;
          vsq += vv * vv;
        }
        if (has_v_norm) {
          vsq = warp_reduce_sum(vsq);
          const float inv_v_rms = rsqrtf(vsq / static_cast<float>(head_dim) + rms_eps);
          for (int u = 0; u < n_per_lane; ++u) vvals[u] *= inv_v_rms;
        }
      } else {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = 0.0f;
      }

      if constexpr (KV_INT8) {
        int8_t* vh_dst = static_cast<int8_t*>(v_cache_raw) + elem_off;
        float vamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) vamax = fmaxf(vamax, fabsf(vvals[u]));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax / 127.0f);
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int qv = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, vvals[u] * v_inv)));
          vh_dst[u * 32 + lane] = static_cast<int8_t>(qv);
        }
      } else {
        __half* vh_dst = static_cast<__half*>(v_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) vh_dst[u * 32 + lane] = __float2half_rn(vvals[u]);
      }

      if (k_norm_w) {
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float nw = norm_add_unit ? (1.0f + k_norm_w[d]) : k_norm_w[d];
          kvals[u] *= inv_k_rms * nw;
        }
      }
      __shared__ float k_smem[8][512];
      for (int u = 0; u < n_per_lane; ++u) k_smem[warp][u * 32 + lane] = kvals[u];
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = exp2f(static_cast<float>(2 * pair) * neg_log2_base);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = k_smem[warp][i0], x1 = k_smem[warp][i1];
        k_smem[warp][i0] = x0 * c - x1 * s;
        k_smem[warp][i1] = x1 * c + x0 * s;
      }
      __syncwarp();

      if constexpr (KV_INT8) {
        int8_t* kh_dst = static_cast<int8_t*>(k_cache_raw) + elem_off;
        float kamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) kamax = fmaxf(kamax, fabsf(k_smem[warp][u * 32 + lane]));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax / 127.0f);
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const int qk = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, k_smem[warp][d] * k_inv)));
          kh_dst[d] = static_cast<int8_t>(qk);
        }
      } else {
        __half* kh_dst = static_cast<__half*>(k_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          kh_dst[d] = __float2half_rn(k_smem[warp][d]);
        }
      }
    }
  }
}

// Fast Zero-SMEM Register-Only `head_dim == 128` QK-Norm + NeoX RoPE + KV Cache Write (`30` regs, `1.7x` faster!)
// Optional `q_in != q_out` + `ld_q_in`/`ld_kv_in` supports reading directly from a single contiguous `[M, Q+K+V+Gate]`
// prefill GEMM output buffer while writing compact `[M, n_head*128]` prepped Q for FlashPrefill.
template <bool KV_INT8 = false>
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
    int ld_kv_in = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * 128;
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : static_cast<size_t>(n_head_kv) * 128;

  const float f0 = (rope_dim > 0) ? exp2f(static_cast<float>(2 * lane) * neg_log2_base_over_denom) : 0.0f;
  const float f1 = (rope_dim > 0) ? exp2f(static_cast<float>(2 * (lane + 32)) * neg_log2_base_over_denom) : 0.0f;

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
        qh_out[lane]      = v0 * c0 - v2 * s0;
        qh_out[lane + 64] = v2 * c0 + v0 * s0;
        qh_out[lane + 32] = v1 * c1 - v3 * s1;
        qh_out[lane + 96] = v3 * c1 + v1 * s1;
      } else {
        qh_out[lane] = v0; qh_out[lane + 32] = v1; qh_out[lane + 64] = v2; qh_out[lane + 96] = v3;
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 128;
      const float* vh_in = v_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 128;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 128;

      float k0 = kh_in[lane], k1 = kh_in[lane + 32], k2 = kh_in[lane + 64], k3 = kh_in[lane + 96];
      const float v0 = vh_in[lane], v1 = vh_in[lane + 32], v2 = vh_in[lane + 64], v3 = vh_in[lane + 96];

      if constexpr (KV_INT8) {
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
        const float rk0 = k0 * c0 - k2 * s0, rk2 = k2 * c0 + k0 * s0;
        const float rk1 = k1 * c1 - k3 * s1, rk3 = k3 * c1 + k1 * s1;
        k0 = rk0; k1 = rk1; k2 = rk2; k3 = rk3;
      }
      if constexpr (KV_INT8) {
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

template <bool KV_INT8 = false>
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
    const float* q_in_override = nullptr, int ld_q_in = 0, int ld_kv_in = 0) {
  if (head_dim == 128 && (rope_dim == 0 || rope_dim == 128) && rope_neox && !rope_proportional &&
      !bq && !bk && !bv && !k_eq_v && !has_v_norm && v_raw != nullptr) {
    const float neg_log2 = (rope_dim > 0 && rope_base > 0.0f) ? (-std::log2(rope_base) / 128.0f) : 0.0f;
    k_qkv_prep_d128_fast<KV_INT8><<<prep_grid, 256, 0, stream>>>(
        q_in_override ? q_in_override : q, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv, rope_dim,
        neg_log2, rms_eps, norm_add_unit, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in);
    return;
  }
  k_qkv_prep_and_cache_write<KV_INT8><<<prep_grid, 256, 0, stream>>>(
      q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
      M, n_head, n_head_kv, head_dim, rope_dim,
      rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
      k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
      positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache);
}

// Fast Specialized `head_dim == 128` Online-Softmax Multi-Warp FlashDecoding (`4.7 KiB` SMEM vs `18.5 KiB`,
// `o_acc[4]` vs `o_acc[16]`, `__expf` Volta SFU, ZERO integer `%` inside KV loop -> 2-3x faster Decode/Tree Attention!):
template <bool KV_INT8 = false>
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
    const int32_t* __restrict__ prefix_len_ptr = nullptr) {
  constexpr int kWarps = 8;
  __shared__ float s_q[128];
  __shared__ int8_t s_q_i8[128];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][128];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * 128;
  int32_t qp = 0;
  float q_reg[4];
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
    // Zero-barrier pure-register Q quantization (eliminates 2 CTA `__syncthreads()` & SMEM roundtrip per layer!):
    const float4 qv = __ldg(reinterpret_cast<const float4*>(q_src) + lane);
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
    (void)s_q;
    (void)s_q_i8;
    (void)s_q_scale;
  } else {
    if (tid < 128) s_q[tid] = __ldg(q_src + tid);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 4; ++u) q_reg[u] = s_q[u * 32 + lane];
  }

  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * 128;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      const int32_t kw = __ldg(reinterpret_cast<const int32_t*>(kh) + lane);
      int32_t qk_i32 = __dp4a(qp, kw, 0);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
      dot = static_cast<float>(qk_i32) * (__half2float(__ldg(&k_scale_cache[head_idx])) * q_attn_scale);
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * __half2float(__ldg(&v_scale_cache[head_idx]));
      l_sum = l_sum * alpha + beta;

      const int32_t vw = __ldg(reinterpret_cast<const int32_t*>(vh) + lane);
      const char4 vb = *reinterpret_cast<const char4*>(&vw);
      o_acc[0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[0] * alpha);
      o_acc[1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[1] * alpha);
      o_acc[2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[2] * alpha);
      o_acc[3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[3] * alpha);
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
#pragma unroll
      for (int u = 0; u < 4; ++u) dot = __fmaf_rn(q_reg[u], __half2float(__ldg(kh + u * 32 + lane)), dot);
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        o_acc[u] = __fmaf_rn(beta, __half2float(__ldg(vh + u * 32 + lane)), o_acc[u] * alpha);
      }
      m_max = m_new;
    }
  };

  const int ring_mod = kv_ring_cap;
  if (hist_begin + warp < hist_end) {
    int slot = is_sliding ? ((hist_begin + warp) % ring_mod) : (hist_begin + warp);
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      attend_slot(slot);
      slot += kWarps;
      if (is_sliding && slot >= ring_mod) slot -= ring_mod;
    }
  }

  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < M; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m);
    if (visible && positions[j] >= min_pos) {
      const int slot = kv_slots ? kv_slots[j] : (is_sliding ? ((eff_prefix_len + j) % ring_mod) : (eff_prefix_len + j));
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if constexpr (KV_INT8) {
#pragma unroll
    for (int u = 0; u < 4; ++u) s_out[warp][lane * 4 + u] = o_acc[u];
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) s_out[warp][u * 32 + lane] = o_acc[u];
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
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int d = u * 32 + lane;
      float val = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) val = __fmaf_rn(s_out[w][d], w_scale[w], val);
      dst[d] = val * inv_sum;
    }
  }
}

// ---- 3. Online-Softmax Multi-Warp FlashDecoding with SWA Ring + Speculative Tree Ancestry Mask ----
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_flash_tree_attention(
    const float* __restrict__ q,            // [M, n_head * head_dim]
    const void* __restrict__ k_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half` or `int8_t`)
    const void* __restrict__ v_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half` or `int8_t`)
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
    const int32_t* __restrict__ prefix_len_ptr = nullptr) {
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

  if constexpr (KV_INT8) {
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

  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  const int n_per_lane = head_dim >> 5;
  const bool vec_dp4a = KV_INT8 && (head_dim == 128 || head_dim == 256 || head_dim == 512);
  int4 qp4 = make_int4(0, 0, 0, 0);
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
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
    if constexpr (KV_INT8) {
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
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          dot += s_q[d] * static_cast<float>(kh[d]);
        }
        dot = warp_reduce_sum(dot) * (__half2float(k_scale_cache[head_idx]) * attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          o_acc[u] = o_acc[u] * alpha + beta_vs * static_cast<float>(vh[d]);
        }
        m_max = m_new;
      }
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        dot += s_q[d] * __half2float(kh[d]);
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        o_acc[u] = o_acc[u] * alpha + beta * __half2float(vh[d]);
      }
      m_max = m_new;
    }
  };

  // 1) Attend to committed prefix history `[hist_begin, hist_end)`.
  // Caution with SWA ring buffer: during speculative window M, slots for window rows are placed in dedicated
  // scratch slots `[sliding_window .. sliding_window + M)` when `is_sliding`, so committed history `[hist_begin, hist_end)`
  // at `t % sliding_window` is NEVER overwritten before commit!
  const int ring_mod = kv_ring_cap;
  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    const int slot = is_sliding ? (t % ring_mod) : t;
    attend_slot(slot);
  }

  // 2) Attend to in-window tokens `j in [0, M)`.
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < M; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m);
    if (visible && positions[j] >= min_pos) {
      const int slot = kv_slots ? kv_slots[j] : (is_sliding ? ((eff_prefix_len + j) % ring_mod) : (eff_prefix_len + j));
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
    for (int u = 0; u < n_per_lane; ++u) {
      s_out[warp][u * 32 + lane] = o_acc[u];
    }
  }
  __syncthreads();

  // Merge 4 warps on Warp 0 via exact LogSumExp.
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
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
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

template <bool KV_INT8 = false>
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
    const __half* __restrict__ v_scale_cache = nullptr) {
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
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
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
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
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
  (void)k_scale_cache; (void)v_scale_cache;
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

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256, 2) k_flash_prefill_m16n8k16_d128_sm80(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashPrefillSm80D128Smem sm;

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
  const bool no_softcap = (softcap <= 0.0f);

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
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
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
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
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
            if (!no_softcap) v = softcap * tanhf(v / softcap);
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          if (vq1 && t < cta_t_end && t >= mp1 && t <= pq1) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][2 + e] * kPostScale) : s_acc[nt][2 + e];
            if (!no_softcap) v = softcap * tanhf(v / softcap);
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
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache;
#endif
}

// ---- 3a-spec. Sprint D: GQA-Fused Full-Rate Tensor-Core Speculative Tree/Chain FlashAttention (`M = 2..16`, `d=128`) ----
// Fuses all `M * gqa` queries sharing a KV head (e.g. 16 tokens * 4 GQA heads = 64 queries) into ONE 4-warp CTA,
// eliminating 64x redundant KV cache loads and running QK^T & PV on 2x full-rate `mma.m16n8k16.f16.f16` (419T on 5090!).
// 100% CUDA-Graph compatible (`prefix_len_ptr`), handles both SWA ring staging (`kv_slots`) and arbitrary `tree_mask`.
struct alignas(16) FlashTreeGqaSm80D128Smem {
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;
  __half q[kBQ * kD];   // 16 KiB XOR-swizzled
  __half kv[kBK * kD];  // 8 KiB XOR-swizzled (24 KiB total -> 4 CTAs/SM!)
};

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(128, 4) k_flash_tree_gqa_tc_d128_sm80(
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
    const int32_t* __restrict__ prefix_len_ptr = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;
  __shared__ FlashTreeGqaSm80D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = static_cast<int>(blockIdx.y) * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  // Stage Q[64][128] into XOR-swizzled `sm.q` (pre-scaled by `attn_scale` on Ada/Blackwell for 2x `f16_f16` MMA!).
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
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

  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;
  int min_p = positions[0];
  int max_p = min_p;
  for (int mm = 1; mm < M; ++mm) {
    const int pm = positions[mm];
    min_p = min(min_p, pm);
    max_p = max(max_p, pm);
  }
  const int cta_hist_start = is_sliding ? max(0, min_p - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_p + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_p - sliding_window + 1) : 0;

  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const bool no_softcap = (softcap <= 0.0f);

  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int qm0 = vq0 ? (fq0 / gqa) : 0;
  const int qm1 = vq1 ? (fq1 / gqa) : 0;
  const int pq0 = vq0 ? positions[qm0] : -1;
  const int pq1 = vq1 ? positions[qm1] : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;
  const uint32_t mask0 = (vq0 && tree_mask) ? tree_mask[qm0] : 0u;
  const uint32_t mask1 = (vq1 && tree_mask) ? tree_mask[qm1] : 0u;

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

  const int v_d8 = (tid & 15) << 3;
  const int k_base_tid = tid >> 4;  // 0..7

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr float kPostScale = 1.0f;
#else
  const float kPostScale = attn_scale;
#endif

  // Phase A: Committed KV History `[cta_hist_start .. cta_hist_end)` in tiles of `kBK = 32`.
  const int t_begin = (cta_hist_start / kBK) * kBK;
  for (int t0 = t_begin; t0 < cta_hist_end; t0 += kBK) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = k_base_tid + u * 8;
      const int t = t0 + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_hist_start && t < cta_hist_end) {
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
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
    for (int nt = 0; nt < 4; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off128(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off128(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#endif
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = k_base_tid + u * 8;
      const int t = t0 + k;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t >= cta_hist_start && t < cta_hist_end) {
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off128(k, v_d8)) = vv4;
    }

    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= cta_hist_end) &&
                            (t0 + kBK <= min_p + 1) && all_valid_warp;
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
          if (vq0 && t < eff_prefix_len && t >= mp0 && t <= pq0) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][e] * kPostScale) : s_acc[nt][e];
            if (!no_softcap) v = softcap * tanhf(v / softcap);
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          if (vq1 && t < eff_prefix_len && t >= mp1 && t <= pq1) {
            float v = (kPostScale != 1.0f) ? (s_acc[nt][2 + e] * kPostScale) : s_acc[nt][2 + e];
            if (!no_softcap) v = softcap * tanhf(v / softcap);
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
    __syncthreads();
  }

  // Phase B: Speculative Tree / Chain Candidates (`M <= 16` -> SINGLE `16`-col tile!).
  if (tree_mask != nullptr && kv_slots != nullptr) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = k_base_tid + u * 8;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (k < M) {
        const int slot = kv_slots[k];
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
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

    float s_acc[2][4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t s_h2[2][2] = {};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off128(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off128(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f16_f16(s_h2[nt][0], s_h2[nt][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
      s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
      s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
    }
#else
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      const int kd = ks * 16;
      uint32_t qa[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off128(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t kb[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off128(nt * 8 + b_row_off, kd + b_col_h));
        vx::gpu::mma_m16n8k16_f32_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }
#endif
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = k_base_tid + u * 8;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (k < M) {
        const int slot = kv_slots[k];
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off128(k, v_d8)) = vv4;
    }

    float lm0 = -1e30f, lm1 = -1e30f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int c = nt * 8 + 2 * t4 + e;
        if (vq0 && c < M && ((mask0 >> c) & 1u)) {
          float v = (kPostScale != 1.0f) ? (s_acc[nt][e] * kPostScale) : s_acc[nt][e];
          if (!no_softcap) v = softcap * tanhf(v / softcap);
          s_acc[nt][e] = v;
          lm0 = fmaxf(lm0, v);
        } else {
          s_acc[nt][e] = -1e30f;
        }
        if (vq1 && c < M && ((mask1 >> c) & 1u)) {
          float v = (kPostScale != 1.0f) ? (s_acc[nt][2 + e] * kPostScale) : s_acc[nt][2 + e];
          if (!no_softcap) v = softcap * tanhf(v / softcap);
          s_acc[nt][2 + e] = v;
          lm1 = fmaxf(lm1, v);
        } else {
          s_acc[nt][2 + e] = -1e30f;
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
    float pv[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      pv[nt][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][0] - new_m0) : 0.0f;
      pv[nt][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? __expf(s_acc[nt][1] - new_m0) : 0.0f;
      pv[nt][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][2] - new_m1) : 0.0f;
      pv[nt][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? __expf(s_acc[nt][3] - new_m1) : 0.0f;
      p_sum0 += pv[nt][0] + pv[nt][1];
      p_sum1 += pv[nt][2] + pv[nt][3];
    }
    uint32_t pa0[4];
    const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
    const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
    const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
    const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
    pa0[0] = *reinterpret_cast<const uint32_t*>(&h0);
    pa0[1] = *reinterpret_cast<const uint32_t*>(&h1);
    pa0[2] = *reinterpret_cast<const uint32_t*>(&h2);
    pa0[3] = *reinterpret_cast<const uint32_t*>(&h3);

    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;

    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
      uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
      uint32_t vb[4];
      vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off128(a_row_off, dg * 16 + a_col_h));
      vx::gpu::mma_m16n8k16_f16_f16(ot0_0, ot0_1, pa0[0], pa0[1], pa0[2], pa0[3], vb[0], vb[1]);
      vx::gpu::mma_m16n8k16_f16_f16(ot1_0, ot1_1, pa0[0], pa0[1], pa0[2], pa0[3], vb[2], vb[3]);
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
    for (int dg = 0; dg < 8; ++dg) {
      uint32_t vb[4];
      vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off128(a_row_off, dg * 16 + a_col_h));
      vx::gpu::mma_m16n8k16_f32_f16(
          o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
          pa0[0], pa0[1], pa0[2], pa0[3], vb[0], vb[1]);
      vx::gpu::mma_m16n8k16_f32_f16(
          o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
          pa0[0], pa0[1], pa0[2], pa0[3], vb[2], vb[3]);
    }
#endif
  }

  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_h0 = hkv * gqa + (fq0 - qm0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(qm0) * n_head + q_h0) * kD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_h1 = hkv * gqa + (fq1 - qm1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(qm1) * n_head + q_h1) * kD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap;
  (void)positions; (void)kv_slots; (void)tree_mask; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)prefix_len_ptr;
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

template <bool KV_INT8 = false, int FIXED_CHUNKS = 0>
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
    const __half* __restrict__ v_scale_cache = nullptr) {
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
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_INT8) {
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
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_INT8) {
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
  (void)k_scale_cache; (void)v_scale_cache;
#endif
}

template <bool KV_INT8 = false>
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
    const int32_t* d_prefix_len_ptr = nullptr) {
  static int cached_cc = 0;
  static int cached_cc_min = 0;
  if (cached_cc == 0) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    int maj = 7, min_v = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
    if (cudaDeviceGetAttribute(&min_v, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || min_v < 0) min_v = 0;
    cached_cc = maj;
    cached_cc_min = min_v;
  }
  if (M >= 16 && d_tree_mask == nullptr && d_kv_slots == nullptr && d_prefix_len_ptr == nullptr &&
      head_dim <= FlashPrefillWmmaSmem::kMaxD && (head_dim % 16 == 0) &&
      n_head_kv > 0 && (n_head % n_head_kv == 0) && cached_cc >= 7) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const dim3 grid(static_cast<unsigned>(n_head_kv),
                    static_cast<unsigned>((total_q + FlashPrefillWmmaSmem::kBQ - 1) / FlashPrefillWmmaSmem::kBQ));
    if (cached_cc >= 8 && head_dim == 128) {
      static bool sm80_attr_set = false;
      if (!sm80_attr_set) {
        (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d128_sm80<KV_INT8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        sm80_attr_set = true;
      }
      const dim3 sm80_grid(static_cast<unsigned>(n_head_kv),
                           static_cast<unsigned>((total_q + 127) / 128));
      k_flash_prefill_m16n8k16_d128_sm80<KV_INT8><<<sm80_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
      return;
    }
    if (cached_cc == 7 && cached_cc_min == 0 && head_dim == 128) {
      static bool sm70_attr_set = false;
      if (!sm70_attr_set) {
        (void)cudaFuncSetAttribute(k_flash_prefill_m8n8k4_d128_sm70<KV_INT8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        sm70_attr_set = true;
      }
      const dim3 sm70_grid(static_cast<unsigned>(n_head_kv),
                           static_cast<unsigned>((total_q + 127) / 128));
      k_flash_prefill_m8n8k4_d128_sm70<KV_INT8><<<sm70_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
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
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 0>);
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 8>);
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 16>);
      attr_set = true;
    }
    if (head_dim == 128) {
      k_flash_prefill_wmma_gqa<KV_INT8, 8><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
    } else if (head_dim == 256) {
      k_flash_prefill_wmma_gqa<KV_INT8, 16><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
    } else {
      k_flash_prefill_wmma_gqa<KV_INT8, 0><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
    }
    return;
  }
  if (cached_cc >= 8 && head_dim == 128 && M >= 2 && M <= 16 &&
      d_positions != nullptr && d_kv_slots != nullptr && d_tree_mask != nullptr &&
      n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const dim3 tc_grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>((total_q + 63) / 64));
    k_flash_tree_gqa_tc_d128_sm80<KV_INT8><<<tc_grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr);
    return;
  }
  const dim3 attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  if (head_dim == 128) {
    k_flash_tree_attention_d128<KV_INT8><<<attn_grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr);
    return;
  }
  k_flash_tree_attention<KV_INT8><<<attn_grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr);
}

// ---- 4. Commit Accepted Speculative KV Slots into Canonical Ring / Global Positions ----
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_commit_kv_slot(
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    int kv_dim, int n_head_kv, int src_slot, int dst_slot,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr) {
  if (src_slot == dst_slot) return;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if constexpr (KV_INT8) {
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
    if (lane == 0) warp_sums[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = warp_sums[0];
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
    float output_multiplier = 1.0f) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0;
  const bool modify_inplace = (output_multiplier != 1.0f) || (softcap > 0.0f);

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
      d_logits, n_vocab, softcap, d_argmax, output_multiplier);
}

// ============================================================================================================
// GPU Zero-Full-Vocab-D2H Top-20 Extraction (Bit-Exact for VoltaXceed Adaptive Relaxed Acceptance `verify_relaxed`)
// ============================================================================================================
inline constexpr int kTopK20 = 20;
inline constexpr int kTopK20Chunks = 128;  // 128 * 256 * 16 = supports up to 524,288 vocab in registers

static __global__ void __launch_bounds__(256) k_logit_softcap_topk20_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool need_scaled_logits,
    float* __restrict__ s1_val, int32_t* __restrict__ s1_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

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
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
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
    int32_t* __restrict__ argmax_out) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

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
                                            int32_t* d_argmax) {
  if (logit_rows <= 0) return;
  const dim3 g1(static_cast<unsigned>(kTopK20Chunks), static_cast<unsigned>(logit_rows));
  k_logit_softcap_topk20_stage1<<<g1, 256, 0, stream>>>(
      d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits, d_s1_val, d_s1_idx);
  k_logit_softcap_topk20_stage2<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_s1_val, d_s1_idx, d_out_val, d_out_idx, d_argmax);
}

}  // namespace axd::kern::gpu
