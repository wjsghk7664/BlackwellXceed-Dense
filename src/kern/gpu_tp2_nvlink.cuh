#pragma once
// 2-GPU NVLink P2P, PCIe Mapped-Host LL8, & Single-GPU Lockstep Tensor-Parallel (`TP=2`) AllReduce Primitives
// for BlackwellXceed-Dense (`bxd`, `sm_86` / `sm_120a` / `sm_121a`).
//
// Communication regimes:
//   1. Multi-GPU P2P Decode & Batched Speculative Tree Verify (`M <= 32`, `dev0 != dev1`, `p2p_active`):
//      - Zero-Fence 128-bit NVLink/P2P LL16 Direct-PUSH (`st.volatile.global.v4.u32` / `ld.volatile.global.v4.u32`):
//        packs 3 IEEE-754 FP32 values + 32-bit monotonic `seq` tag per 16B transaction, using Push-All-Then-Poll-All
//        so all packets fly in a single RTT with 100% bit-exact commutative FP32 addition.
//   2. Multi-GPU Non-P2P Decode & Verify (`M <= 32`, `dev0 != dev1`, `!p2p_active`):
//      - 64-bit Mapped-Host LL8 (`uint2 {val, seq}` + `__nanosleep(32)`) over pinned host ring.
//   3. Bulk Chunked Prefill (`M > 32`) & Single-GPU `devices={d,d}` Lockstep Parity Mode:
//      - Row-Scaled FP16 (`2.0008 B/elem`, 10-bit mantissa + full FP32 exponent range) or exact FP32 peer DMA
//        with coalesced `float4` commutative reduction.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace axd::kern::tp2 {

inline constexpr int kTp2Slots = 4;
inline constexpr int kTp2MaxLl16Rows = 32;
inline constexpr int kTp2BulkTileRows = 512;
inline constexpr unsigned long long kTp2WaitNs = 20ull * 1000 * 1000 * 1000;

__device__ __forceinline__ unsigned long long tp2_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__device__ __forceinline__ void tp2_nanosleep(unsigned int) { asm volatile("" ::: "memory"); }
#else
__device__ __forceinline__ void tp2_nanosleep(unsigned int ns) { __nanosleep(ns); }
#endif

__device__ __forceinline__ void tp2_st_u4_vol(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 tp2_ld_u4_vol(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void tp2_st_u2_vol(uint2* p, uint2 v) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

__device__ __forceinline__ uint2 tp2_ld_u2_vol(const uint2* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t tp2_make_seq(uint32_t epoch, int sync_id) {
  // Never zero (`sync_id + 1 >= 1` for sync_id in [0, 1022]); supports up to 511 layers x 2 syncs/layer.
  return ((epoch & 0x3FFFFFu) << 10) | static_cast<uint32_t>((sync_id + 1) & 0x3FF);
}

// 128-bit Zero-Fence NVLink/P2P LL16 Direct-PUSH AllReduce (2-GPU symmetric, bit-exact IEEE-754 FP32).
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

  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const int base = pkt_idx * 3;
    const float v0 = d_buf[base];
    const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
    const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
    const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
    tp2_st_u4_vol(peer_ll16_slot + pkt_idx, pkt);
  }

  unsigned long long t_end = 0ull;
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const uint4* mp = my_ll16_slot + pkt_idx;
    uint4 rv;
    uint32_t spins = 0;
    while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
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

// 64-bit Mapped-Host LL8 AllReduce fallback (for PCIe non-P2P GPUs).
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
    tp2_st_u2_vol(my_tx_slot + idx, make_uint2(__float_as_uint(d_buf[idx]), seq));
  }

  unsigned long long t_end = 0ull;
  for (int idx = tid_g; idx < total; idx += grid_stride) {
    const uint2* mp = peer_rx_slot + idx;
    uint2 rv;
    uint32_t spins = 0;
    while ((rv = tp2_ld_u2_vol(mp)).y != seq) {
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

// Coalesced float4 elementwise sum for Bulk Prefill P2P AllReduce & Single-GPU Lockstep Parity Mode.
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
        r4[i] = make_float4(r.x + a.x + b.x, r.y + a.y + b.y, r.z + a.z + b.z, r.w + a.w + b.w);
      }
    } else {
      for (int i = tid; i < n4; i += stride) {
        const float4 a = l4[i];
        const float4 b = __ldg(p4 + i);
        l4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
      }
    }
    return;
  }
  if (d_res_x_opt != nullptr) {
    for (int i = tid; i < total; i += stride) {
      d_res_x_opt[i] += d_local[i] + d_peer[i];
    }
  } else {
    for (int i = tid; i < total; i += stride) {
      d_local[i] += d_peer[i];
    }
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

inline void launch_tp2_ll8_host_allreduce(cudaStream_t stream,
                                          float* d_buf,
                                          float* d_res_x_opt,
                                          int total,
                                          uint2* d_ll8_mapped_base,
                                          int rank,
                                          size_t slot_stride_u2,
                                          const uint32_t* d_epoch_ptr,
                                          int sync_id,
                                          int sm_count,
                                          uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int slot = sync_id & (kTp2Slots - 1);
  uint2* my_tx = d_ll8_mapped_base + static_cast<size_t>(slot * 2 + rank) * slot_stride_u2;
  const uint2* peer_rx = d_ll8_mapped_base + static_cast<size_t>(slot * 2 + (1 - rank)) * slot_stride_u2;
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
  const int work = ((total & 3) == 0) ? (total >> 2) : total;
  const int grid = std::max(1, std::min(1024, (work + 255) / 256));
  k_tp2_vec_add_f32<<<grid, 256, 0, stream>>>(d_local, d_peer, d_res_x_opt, total);
}

}  // namespace axd::kern::tp2
