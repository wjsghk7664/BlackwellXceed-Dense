#include "engine/hybrid_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "engine/pp_engine.h"
#include "engine/tp2_engine.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/fitq_encoder_128.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"

namespace axd::engine {

namespace {

#define AXD_CU_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),    \
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

inline void host_spin_wait_event(cudaEvent_t ev) {
  // User-space `cudaEventQuery` flushes WDDM command queues immediately and avoids 50-200 us Win32 kernel sleep jitter!
  for (int spin = 0; spin < 500000; ++spin) {
    const cudaError_t st = cudaEventQuery(ev);
    if (st == cudaSuccess) return;
    if (st != cudaErrorNotReady) AXD_CU_CK(st);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
  }
  AXD_CU_CK(cudaEventSynchronize(ev));
}

void* cuda_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_CU_CK(cudaMalloc(&p, nbytes + 64));
  AXD_CU_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* upload_fp32_vec(const std::vector<float>& v) {
  if (v.empty()) return nullptr;
  void* d = nullptr;
  AXD_CU_CK(cudaMalloc(&d, v.size() * sizeof(float)));
  AXD_CU_CK(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

uint8_t* upload_raw_rows(const uint8_t* src, size_t bytes) {
  if (!src || bytes == 0) return nullptr;
  uint8_t* d = static_cast<uint8_t*>(cuda_alloc_padded(bytes));
  AXD_CU_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
  return d;
}

inline constexpr bool is_vtq_type(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool is_trellis128_type(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) || vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool is_blackwell_fp_type(uint32_t t) {
  return vx::quant::nvfp4::is_blackwell_fp(static_cast<int>(t));
}

uint8_t* upload_fitq_sp_concat(uint32_t type,
                               std::span<const std::pair<const uint8_t*, int>> segs,
                               size_t src_rb,
                               int ncols,
                               bool& out_is_sp) {
  int total_rows = 0;
  for (const auto& sg : segs) total_rows += sg.second;
  if (total_rows <= 0 || src_rb == 0) {
    out_is_sp = false;
    return nullptr;
  }
  const size_t total_bytes = static_cast<size_t>(total_rows) * src_rb;
  std::vector<uint8_t> host_buf(total_bytes);
  if (vx::quant::fitq::is_fitq(static_cast<int>(type)) && (ncols % 128 == 0)) {
    kern::fitq_sp::pack_fitq_concat_sp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (is_vtq_type(type) && (ncols % 128 == 0)) {
    kern::vtq_gpu::pack_vtq_concat_qp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(type)) && (ncols % 64 == 0)) {
    kern::nvfp4_gpu::pack_nvfp4_concat_sp(segs, src_rb, host_buf.data(), ncols / 64);
    out_is_sp = true;
  } else {
    size_t off = 0;
    for (const auto& sg : segs) {
      if (sg.first && sg.second > 0) {
        const size_t nb = static_cast<size_t>(sg.second) * src_rb;
        std::memcpy(host_buf.data() + off, sg.first, nb);
        off += nb;
      }
    }
    out_is_sp = false;
  }
  return upload_raw_rows(host_buf.data(), total_bytes);
}

uint8_t* upload_fitq_sp_matrix(uint32_t type, const uint8_t* src, int nrows, size_t src_rb, int ncols, bool& out_is_sp) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  return upload_fitq_sp_concat(type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, ncols, out_is_sp);
}

bool pack_matrix_sp_host(uint32_t type,
                         const uint8_t* src,
                         int nrows,
                         size_t src_rb,
                         int ncols,
                         uint8_t* dst) {
  if (!src || !dst || nrows <= 0 || src_rb == 0) return false;
  const std::pair<const uint8_t*, int> one{src, nrows};
  const std::span<const std::pair<const uint8_t*, int>> segs(&one, 1);
  if (vx::quant::fitq::is_fitq(static_cast<int>(type)) && (ncols % 128 == 0)) {
    kern::fitq_sp::pack_fitq_concat_sp(type, segs, src_rb, dst, ncols / 128);
    return true;
  }
  if (is_vtq_type(type) && (ncols % 128 == 0)) {
    kern::vtq_gpu::pack_vtq_concat_qp(type, segs, src_rb, dst, ncols / 128);
    return true;
  }
  if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(type)) && (ncols % 64 == 0)) {
    kern::nvfp4_gpu::pack_nvfp4_concat_sp(segs, src_rb, dst, ncols / 64);
    return true;
  }
  std::memcpy(dst, src, static_cast<size_t>(nrows) * src_rb);
  return false;
}

bool env_flag_on(const char* bxd_name, const char* vxd_name) {
  if (const char* v = std::getenv(bxd_name); v && v[0] == '1') return true;
  if (const char* v = std::getenv(vxd_name); v && v[0] == '1') return true;
  return false;
}

struct alignas(16) DecodeStepMeta {
  int32_t prefix_before;
  int32_t pad[3];
  int32_t tokens[kMaxSpecWindow];
  int32_t positions[kMaxSpecWindow];
  int32_t slots_swa[kMaxSpecWindow];
  int32_t slots_glob[kMaxSpecWindow];
  uint32_t tree_mask[kMaxSpecWindow];
};

struct alignas(16) BatchedDecodeStepMeta {
  int32_t slot_prefix_lens[kMaxBatchedSlots];
  int32_t seg_starts[kMaxBatchedSlots];
  int32_t seg_lens[kMaxBatchedSlots];
  int32_t row_req_slots[kMaxBatchedSpecRows];
  int32_t row_seg_start[kMaxBatchedSpecRows];
  int32_t row_seg_len[kMaxBatchedSpecRows];
  int32_t tokens[kMaxBatchedSpecRows];
  int32_t positions[kMaxBatchedSpecRows];
  int32_t slots_swa[kMaxBatchedSpecRows];
  int32_t slots_glob[kMaxBatchedSpecRows];
  uint32_t tree_mask[kMaxBatchedSpecRows];
};

struct alignas(16) GpuSpecInferStageBuf {
  kern::gpu::GpuSpecInferKernelReq reqs[kMaxBatchedSlots];
  int32_t sparse_ids[kMaxBatchedSpecRows * 32];
  float sparse_probs[kMaxBatchedSpecRows * 32];
  kern::gpu::GpuSpecInferKernelOut outs[kMaxBatchedSlots];
  kern::gpu::GpuSpecInferRowStats row_stats;
};

static_assert(sizeof(GpuSpecInferSlotReq) == sizeof(kern::gpu::GpuSpecInferKernelReq),
              "GpuSpecInferSlotReq layout mismatch");
static_assert(sizeof(GpuSpecInferSlotOut) == sizeof(kern::gpu::GpuSpecInferKernelOut),
              "GpuSpecInferSlotOut layout mismatch");

struct DecodeGraphEntry {
  DecodeGraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

struct LayerKvCommitDesc {
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_ks = nullptr;
  __half* d_vs = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
  int swa_ring_cap = 0;
  int is_sliding = 0;
  int owns_kv = 1;
};

struct TreeCommitPlan32 {
  int32_t src_swa[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int seq_base = 0;
};

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_commit_kv_all_layers(
    const LayerKvCommitDesc* __restrict__ layers,
    TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const LayerKvCommitDesc d = layers[l];
  if (!d.owns_kv || !d.d_k || !d.d_v || d.kv_dim <= 0) return;

  // Sequential ascending step commit (`step = 0 .. K-1`) inside each thread eliminates the Global-KV
  // parallel read/write data race whenever a multi-branch backup path of length >= 2 is accepted.
  if constexpr (KV_FMT == 2) {
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    uint8_t* ks = reinterpret_cast<uint8_t*>(d.d_ks);
    uint8_t* vs = reinterpret_cast<uint8_t*>(d.d_vs);
    const int n_qbytes = d.kv_dim >> 1;
    const int n_sbytes = d.kv_dim >> 4;
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < n_qbytes) {
        kc[static_cast<size_t>(dst_slot) * n_qbytes + idx] = kc[static_cast<size_t>(src_slot) * n_qbytes + idx];
        vc[static_cast<size_t>(dst_slot) * n_qbytes + idx] = vc[static_cast<size_t>(src_slot) * n_qbytes + idx];
      }
      if (idx < n_sbytes) {
        ks[static_cast<size_t>(dst_slot) * n_sbytes + idx] = ks[static_cast<size_t>(src_slot) * n_sbytes + idx];
        vs[static_cast<size_t>(dst_slot) * n_sbytes + idx] = vs[static_cast<size_t>(src_slot) * n_sbytes + idx];
      }
    }
  } else if constexpr (KV_FMT == 1) {
    int8_t* kc = static_cast<int8_t*>(d.d_k);
    int8_t* vc = static_cast<int8_t*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_ks[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
        d.d_vs[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_vs[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
      }
    }
  } else {
    __half* kc = static_cast<__half*>(d.d_k);
    __half* vc = static_cast<__half*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_pack_layer_tap_bf16(
    const float* __restrict__ d_x, int n_embd, int M,
    int tap_slot, int num_taps, uint16_t* __restrict__ d_tap_bf16) {
  const int total = M * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int m = idx / n_embd;
    const int c = idx - m * n_embd;
    const uint32_t u = __float_as_uint(d_x[idx]);
    const uint16_t bf = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                            ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                            : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    const size_t dst_off = (static_cast<size_t>(m) * num_taps + tap_slot) * n_embd + c;
    d_tap_bf16[dst_off] = bf;
  }
}

static __global__ void __launch_bounds__(256) k_scale_f32_inplace(
    float* __restrict__ d_x, int total, float scale) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    d_x[idx] *= scale;
  }
}

static __global__ void __launch_bounds__(256) k_gather_rows_by_idx_f32(
    const float* __restrict__ d_src,
    const int32_t* __restrict__ row_indices,
    int n_rows, int n_cols,
    float* __restrict__ d_dst) {
  const int total = n_rows * n_cols;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / n_cols;
    const int c = idx - r * n_cols;
    d_dst[idx] = d_src[static_cast<size_t>(row_indices[r]) * n_cols + c];
  }
}

}  // namespace

struct HybridDenseEngine::Impl {
  struct NumaSlabAllocation {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    bool cuda_registered = false;
  };

  struct GpuLoraPair {
    float* d_a = nullptr;  // [rank, in_dim]
    float* d_b = nullptr;  // [out_dim, rank]
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float scale = 1.0f;
  };

  struct GpuLoraLayer {
    std::vector<GpuLoraPair> wq;
    std::vector<GpuLoraPair> wk;
    std::vector<GpuLoraPair> wv;
    std::vector<GpuLoraPair> wgate;
    std::vector<GpuLoraPair> wo;
    std::vector<GpuLoraPair> ffn_gate;
    std::vector<GpuLoraPair> ffn_up;
    std::vector<GpuLoraPair> ffn_down;
    std::vector<GpuLoraPair> ple_inp_gate;
    std::vector<GpuLoraPair> ple_proj;

    bool has_attn_in() const { return !wq.empty() || !wk.empty() || !wv.empty() || !wgate.empty(); }
    bool has_wo() const { return !wo.empty(); }
    bool has_ffn_gu() const { return !ffn_gate.empty() || !ffn_up.empty(); }
    bool has_ffn_down() const { return !ffn_down.empty(); }
  };

  struct LayerRuntime {
    // Norms & scalars (VRAM)
    float* d_attn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    float* d_post_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_post_ffn_norm = nullptr;
    float* d_layer_scalar = nullptr;
    float* d_bq = nullptr;
    float* d_bk = nullptr;
    float* d_bv = nullptr;

    // Attention weights (VRAM: fused `[wq; wk; wv; wgate]` when homogeneous, or separate per-tensor weights + `wo`)
    uint32_t attn_type = 0;
    uint32_t wq_type = 0;
    uint32_t wk_type = 0;
    uint32_t wv_type = 0;
    uint32_t wgate_type = 0;
    uint32_t wo_type = 0;
    bool qkvg_fused = true;
    size_t rb_qkv_in = 0;
    size_t rb_wq = 0;
    size_t rb_wk = 0;
    size_t rb_wv = 0;
    size_t rb_wgate = 0;
    size_t rb_wo_in = 0;
    int qkvg_rows = 0;
    bool qkvg_is_sp = false;
    bool wq_is_sp = false;
    bool wk_is_sp = false;
    bool wv_is_sp = false;
    bool wgate_is_sp = false;
    bool wo_is_sp = false;
    float qkvg_scale2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float wq_scale2 = 1.0f;
    float wk_scale2 = 1.0f;
    float wv_scale2 = 1.0f;
    float wgate_scale2 = 1.0f;
    float wo_scale2 = 1.0f;
    uint8_t* d_qkvg = nullptr;
    uint8_t* d_wq = nullptr;
    uint8_t* d_wk = nullptr;
    uint8_t* d_wv = nullptr;
    uint8_t* d_wgate = nullptr;
    uint8_t* d_wo = nullptr;

    // KV Cache (VRAM): FP16 (`__half*`), INT8 (`int8_t*` + `__half*`), or NVFP4 (`uint8_t*` + `uint8_t*` UE4M3)
    bool owns_kv_cache = true;
    bool use_swa_ring = false;
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;

    // Optional Gemma 4 Per-Layer Embedding (PLE) residual sub-block weights
    uint32_t ple_inp_gate_type = 0;
    uint32_t ple_proj_type = 0;
    size_t rb_ple_inp_gate = 0;
    size_t rb_ple_proj = 0;
    bool ple_inp_gate_is_sp = false;
    bool ple_proj_is_sp = false;
    float ple_inp_gate_scale2 = 1.0f;
    float ple_proj_scale2 = 1.0f;
    uint8_t* d_ple_inp_gate = nullptr;
    uint8_t* d_ple_proj = nullptr;
    float* d_ple_post_norm = nullptr;

    // 3-Way + VRAM-Gated GeGLU-Sparse Split FFN Weights (supports heterogeneous gate/up/down quant types):
    uint32_t ffn_type = 0;
    uint32_t ffn_gate_type = 0;
    uint32_t ffn_up_type = 0;
    uint32_t ffn_down_type = 0;
    bool gu_fused = true;
    int n_vram = 0;
    int n_dma = 0;
    int n_cpu = 0;
    size_t rb_gu = 0;
    size_t rb_gate = 0;
    size_t rb_up = 0;

    // (1) Static VRAM FFN slice (concatenated `[gate; up]` when homogeneous, or separate `d_gate_vram`/`d_up_vram`, + `down`)
    size_t rb_down_vram = 0;
    bool gu_vram_is_sp = false;
    bool gate_vram_is_sp = false;
    bool up_vram_is_sp = false;
    bool down_vram_is_sp = false;
    float gate_scale2 = 1.0f;
    float up_scale2 = 1.0f;
    float down_scale2 = 1.0f;
    uint8_t* d_gate_up_vram = nullptr;
    uint8_t* d_gate_vram = nullptr;
    uint8_t* d_up_vram = nullptr;
    uint8_t* d_down_vram = nullptr;

    // Optional VRAM GeGLU Gate Router for CPU-spilled neurons (`[n_cpu, n_embd]` in VRAM!)
    bool cpu_gate_in_vram = false;
    bool router_is_sp = false;
    uint8_t* d_gate_cpu_router = nullptr;

    // (2) Async PCIe H2D Ping-Pong DMA FFN slice (1 contiguous page-locked host slab: [gate | up | down])
    size_t rb_down_dma = 0;
    size_t dma_gate_off = 0;
    size_t dma_up_off = 0;
    size_t dma_down_off = 0;
    size_t dma_total_bytes = 0;
    bool dma_gu_is_sp = false;
    bool dma_gate_is_sp = false;
    bool dma_up_is_sp = false;
    bool dma_down_is_sp = false;
    uint8_t* h_dma_slab = nullptr;
    size_t h_dma_alloc_bytes = 0;
    bool h_dma_registered = false;
    bool h_dma_cuda_host = false;

    // (3) Dual-NUMA Memory-Controller Striped CPU FFN slice (`VirtualAllocExNuma` per active memory die!)
    size_t rb_down_cpu = 0;
    size_t pf_cpu_gate_off = 0;
    size_t pf_cpu_up_off = 0;
    size_t pf_cpu_down_off = 0;
    size_t pf_cpu_total_bytes = 0;
    uint8_t* h_pf_fitq_slab = nullptr;  // Zero-copy driver-pinned contiguous compressed FITQ slab for GPU Prefill!
    size_t h_pf_alloc_bytes = 0;
    bool h_pf_registered = false;
    bool h_pf_cuda_host = false;
    std::vector<NumaSlabAllocation> numa_allocs;
    std::vector<kern::cpu::CpuNumaStripe> cpu_stripes;
  };

  model::DenseModelSpec spec;
  plan::SplitPlan plan;
  EngineConfig cfg;
  EngineStats stats;
  vx::KvMode kv_mode = vx::KvMode::Int8;
  bool kv_int8 = true;
  bool use_wmma_fp16 = false;
  int seq_len = 0;
  int max_seq_since_reset = 0;

  // Dynamic 64-Token Paged KV + Radix CoW Shared-Prefix Cache & Multi-Slot State
  int num_slots = 1;
  bool use_paged_kv = false;
  int total_kv_pages = 0;
  int max_pages_per_slot = 0;
  int glob_scratch_base = 0;
  int max_swa_win = 0;
  int min_swa_win = 0;
  int uniform_swa_ring_cap = 0;
  int swa_snap_cap = 0;
  int num_swa_snaps = 0;
  int swa_snap_base = 0;
  int swa_scratch_base = 0;
  std::unique_ptr<KvPagePool> kv_pool;
  std::vector<int> slot_max_seq_since_reset;
  std::vector<int32_t> h_page_table_flat;
  int32_t* d_page_table = nullptr;
  int32_t* d_row_req_slots = nullptr;
  int32_t* d_row_seg_start = nullptr;
  int32_t* d_row_seg_len = nullptr;
  int32_t* d_slot_prefix_lens = nullptr;
  kern::gpu::LayerKvPtrs* d_glob_kv_ptrs = nullptr;
  kern::gpu::LayerKvPtrs* d_swa_kv_ptrs = nullptr;
  int n_glob_kv_layers = 0;
  int n_swa_kv_layers = 0;
  int max_glob_kv_dim = 0;
  int max_swa_kv_dim = 0;
  int2* d_kv_copy_pairs = nullptr;
  int max_kv_copy_pairs = 0;
  struct PendingSlotBatchEntry {
    int slot_id = 0;
    int row_offset = 0;
    int node_count = 0;
    std::vector<int32_t> tokens;
  };
  std::vector<PendingSlotBatchEntry> last_batched_entries;

  // Gemma 4 Per-Layer Embeddings (PLE) model-level state
  uint32_t ple_table_type = 0;
  size_t ple_table_rb = 0;
  float ple_table_scale2 = 1.0f;
  int ple_table_nrows = 0;
  std::vector<uint8_t> h_ple_table;
  uint32_t ple_model_proj_type = 0;
  size_t ple_model_proj_rb = 0;
  bool ple_model_proj_is_sp = false;
  float ple_model_proj_scale2 = 1.0f;
  uint8_t* d_ple_model_proj = nullptr;
  float* d_ple_proj_norm = nullptr;
  float* d_ple_all = nullptr;
  float* d_ple_tok = nullptr;
  float* d_ple_gate = nullptr;
  std::vector<float> h_ple_tok_stage;

  // Runtime GPU LoRA Sidecars
  std::vector<GpuLoraPair> gpu_lora_output_head;
  std::vector<GpuLoraPair> gpu_lora_ple_model_proj;
  std::vector<GpuLoraLayer> gpu_lora_layers;
  int max_lora_rank = 0;
  float* d_lora_tmp = nullptr;

  // Host embedding lookup copy (`[n_vocab, n_embd]`) + optional Unified-Memory zero-copy / Full-VRAM device view
  uint32_t embd_type = 0;
  size_t embd_rb = 0;
  float embd_scale2 = 1.0f;
  std::vector<uint8_t> h_token_embd;
  uint8_t* d_token_embd_table = nullptr;
  bool token_embd_host_registered = false;
  bool token_embd_device_alloc = false;

  float* d_output_norm = nullptr;
  float* d_rope_freqs = nullptr;
  int rope_freqs_len = 0;
  uint32_t head_type = 0;
  size_t head_rb = 0;
  bool head_is_sp = false;
  float head_scale2 = 1.0f;
  uint8_t* d_output_head = nullptr;

  std::vector<LayerRuntime> layers;
  LayerKvCommitDesc* d_kv_commit_descs = nullptr;
  bool has_offload_slices = false;
  bool any_non_sp_gpu_slice = false;
  bool any_fitq_weights = false;
  bool any_vtq_or_bfp_weights = false;
  bool any_ggml_std_weights = false;
  bool any_iq_weights = false;
  bool can_skip_f32_nvfp4 = false;
  bool l2_adaptive_pf_chunk = false;
  uint64_t max_batch_delta_vram = 0;

  // Streams & Events for 3-Way Hardware Overlap
  cudaStream_t compute_stream = nullptr;
  cudaStream_t dma_stream = nullptr;
  cudaEvent_t ev_x_ready = nullptr;
  cudaEvent_t ev_embd_raw_copied = nullptr;
  bool embd_raw_pending = false;
  cudaEvent_t ev_dma_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_dma_consumed[2] = {nullptr, nullptr};
  bool dma_pp_in_use[2] = {false, false};
  cudaEvent_t ev_pf_cpu_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_pf_cpu_consumed[2] = {nullptr, nullptr};
  bool pf_cpu_pp_in_use[2] = {false, false};

  // Ping-pong VRAM & Host Prefill staging buffers (2 slots)
  size_t max_dma_slab_bytes = 0;
  size_t max_cpu_slab_bytes = 0;
  uint8_t* d_dma_pingpong[2] = {nullptr, nullptr};
  uint8_t* d_pf_cpu_pingpong[2] = {nullptr, nullptr};
  uint8_t* h_pf_cpu_stage[2] = {nullptr, nullptr};
  size_t h_pf_stage_alloc_bytes = 0;
  bool h_pf_stage_registered[2] = {false, false};
  bool h_pf_stage_cuda_host[2] = {false, false};

  // Activation Workspace
  int max_batch = kPrefillChunkSize;
  int max_spec_rows = kMaxSpecWindow;
  int last_logits_rows = 0;
  bool last_logits_scaled_inplace = false;
  int max_q_dim = 0;
  int max_kv_dim = 0;
  int max_head_dim = 0;
  int max_n_ff = 0;
  int max_n_cpu = 0;
  int max_splitkv_slots = 0;
  float* d_splitkv_out = nullptr;
  float2* d_splitkv_ml = nullptr;
  int32_t* d_vision_block_id = nullptr;
  std::vector<int32_t> h_vision_block_id;

  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_gate = nullptr;
  float* d_attn_out = nullptr;
  float* d_proj_tmp = nullptr;
  float* d_gate_buf = nullptr;
  float* d_up_buf = nullptr;
  float* d_h_buf = nullptr;
  float* d_gate_router_act = nullptr;
  float* d_ffn_accum = nullptr;
  bool ffn_accum_aliased = false;
  float* d_logits = nullptr;
  int32_t* d_argmax = nullptr;
  float* d_argmax_pval = nullptr;
  int32_t* d_argmax_pidx = nullptr;
  float* d_top20_s1_val = nullptr;
  int32_t* d_top20_s1_idx = nullptr;
  float* d_top20_s1_lse = nullptr;
  float* d_top20_val = nullptr;
  int32_t* d_top20_idx = nullptr;
  float* d_top20_lse = nullptr;
  float* h_top20_val_pin = nullptr;
  int32_t* h_top20_idx_pin = nullptr;
  float* h_top20_lse_pin = nullptr;
  int32_t* d_positions = nullptr;
  int32_t* d_prefill_tokens = nullptr;
  int32_t* d_slots_swa = nullptr;
  int32_t* d_slots_glob = nullptr;
  uint32_t* d_tree_mask = nullptr;

  kern::gpu::FitqAct128* d_xq = nullptr;
  float* d_x_rot = nullptr;
  float* d_x_sum = nullptr;
  __half* d_x_rot_f16 = nullptr;
  void* d_w_full_f16 = nullptr;
  size_t w_full_f16_bytes = 0;
  size_t q_attn_slab_bytes = 0;
  size_t gate_up_slab_bytes = 0;

  // Zero-Copy Mapped Pinned Host Memory for CPU AVX2 Co-Execution (written directly by SM shaders over full-duplex PCIe,
  // avoiding ALL `cudaMemcpyAsync(D2H)` Copy-Engine contention behind H2D weight DMAs!)
  float* h_x_pin = nullptr;
  float* d_x_pin_mapped = nullptr;
  float* h_gate_act_pin = nullptr;
  float* d_gate_act_mapped = nullptr;
  float* h_y_cpu_mapped = nullptr;
  float* d_y_cpu_mapped = nullptr;
  std::vector<float> h_embd_stage;

  // Pinned staging + GPU VTQ embedding dequant + Full-VRAM CUDA Graph cache:
  uint8_t* h_embd_raw_pin = nullptr;
  uint8_t* d_embd_raw_stage = nullptr;
  float* h_embd_stage_pin = nullptr;
  int32_t* h_argmax_pin = nullptr;
  DecodeStepMeta* h_step_meta_pin = nullptr;
  DecodeStepMeta* d_step_meta = nullptr;
  BatchedDecodeStepMeta* h_batched_meta_pin = nullptr;
  BatchedDecodeStepMeta* d_batched_meta = nullptr;
  GpuSpecInferStageBuf* h_specinfer_pin = nullptr;
  GpuSpecInferStageBuf* d_specinfer_buf = nullptr;
  int32_t* h_gather_idx_pin = nullptr;
  int32_t* d_gather_idx = nullptr;
  bool cuda_graph_disabled = false;
  std::vector<DecodeGraphEntry> decode_graphs;

  int last_tree_m = 0;
  std::vector<int32_t> last_slots_swa;
  std::vector<int32_t> last_slots_glob;

  // Optional Multi-Layer Hidden-State Tap Capture (for DFlash Block-Diffusion Drafter)
  std::vector<int32_t> tap_layer_ids;
  uint16_t* d_tap_bf16 = nullptr;
  size_t d_tap_alloc_bytes = 0;
  PrefillTapCallback on_prefill_tap_chunk;
  int prefill_tap_min_pos = 0;

  std::unique_ptr<kern::cpu::CpuFfnPool> cpu_pool;

  bool pf_prof_enabled = false;
  bool dec_prof_enabled = false;
  double pf_prof_ms[15] = {};
  double dec_prof_ms[15] = {};
  int pf_prof_chunks = 0;
  int pf_prof_tokens = 0;
  int dec_prof_steps = 0;
  int dec_prof_last_m = 0;
  cudaEvent_t pf_ev0 = nullptr;
  cudaEvent_t pf_ev1 = nullptr;

  Impl(const ref::RawDenseWeights& rw, const plan::SplitPlan& sp, const EngineConfig& c)
      : spec(rw.spec), plan(sp), cfg(c) {
    try {
      init(rw);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init(const ref::RawDenseWeights& rw) {
    AXD_CU_CK(cudaSetDevice(cfg.device));
    unsigned int dev_flags = 0;
    if (cudaGetDeviceFlags(&dev_flags) == cudaSuccess && (dev_flags & cudaDeviceMapHost) == 0) {
      (void)cudaGetLastError();
    }

    if (static_cast<int>(plan.layers.size()) != spec.n_layer) {
      vx::fail("HybridDenseEngine: split plan layer count {} != model n_layer {}",
               plan.layers.size(), spec.n_layer);
    }
    if (plan.attn_layers_in_vram < spec.n_layer ||
        plan.pinned_head_vram_bytes < (spec.bytes_head + spec.bytes_norms)) {
      vx::fail("HybridDenseEngine: insufficient VRAM to keep output head and all {} attention layers resident "
               "(attn_in_vram={}/{}, head_vram={} MiB < {} MiB). Try smaller --ctx, --no-drafter, or higher compression.",
               spec.n_layer, plan.attn_layers_in_vram, spec.n_layer,
               plan.pinned_head_vram_bytes / (1024 * 1024),
               (spec.bytes_head + spec.bytes_norms) / (1024 * 1024));
    }

    int cc_major = 0;
    (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cfg.device);
    can_skip_f32_nvfp4 = (cc_major >= 8);

    if (cfg.explicit_kv_mode) {
      kv_mode = cfg.kv_mode;
    } else if (cfg.kv_int8_override == 0) {
      kv_mode = vx::KvMode::F16;
    } else if (cfg.kv_int8_override > 0) {
      kv_mode = vx::KvMode::Int8;
    } else if (cfg.exact_fp32_fitq) {
      kv_mode = vx::KvMode::F16;
    } else if (plan.opts.explicit_kv_mode) {
      kv_mode = plan.opts.kv_mode;
    } else {
      kv_mode = vx::resolve_bxd_env_kv_mode(plan.opts.kv_fp8_or_q8 ? vx::KvMode::Int8 : vx::KvMode::F16);
    }
    for (int l = 0; l < spec.n_layer; ++l) {
      const int hd = spec.layers[l].head_dim;
      if (vx::is_nvfp4_kv(kv_mode) && (hd % 32) != 0) kv_mode = vx::KvMode::Int8;
      if (kv_mode == vx::KvMode::NvFp4Fwht && (hd % 128) != 0) kv_mode = vx::KvMode::NvFp4;
    }
    kv_int8 = (kv_mode == vx::KvMode::Int8);
    num_slots = std::clamp(cfg.max_slots, 1, kMaxBatchedSlots);
    use_paged_kv = cfg.enable_paged_kv || (num_slots > 1);

    AXD_CU_CK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    AXD_CU_CK(cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking));
    AXD_CU_CK(cudaEventCreateWithFlags(&ev_x_ready, cudaEventDisableTiming));
    AXD_CU_CK(cudaEventCreateWithFlags(&ev_embd_raw_copied, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_dma_ready[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_dma_consumed[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_pf_cpu_ready[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_pf_cpu_consumed[i], cudaEventDisableTiming));
    }

    // Initialize NUMA-aware CPU worker pool FIRST so we know the exact memory-controller NUMA stripes!
    bool any_cpu_slice = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      if (plan.layers[l].cpu_neurons() > 0) {
        any_cpu_slice = true;
        break;
      }
    }
    if (any_cpu_slice) {
      const int workers = (cfg.cpu_threads > 0) ? cfg.cpu_threads : plan.hw.cpu_workers;
      cpu_pool = std::make_unique<kern::cpu::CpuFfnPool>(workers, plan.hw.active_numa_nodes, cfg.exact_fp32_fitq);
    }
    const int num_stripes = cpu_pool ? std::max(1, cpu_pool->num_stripes()) : 1;

    // Detect the physical NUMA memory die attached to the GPU's PCIe Root Complex
    // (e.g., on Threadripper X399, PCIe Bus >= 0x40 attaches directly to Die 2 / NUMA Node 2).
    int pci_bus_id = 0;
    (void)cudaDeviceGetAttribute(&pci_bus_id, cudaDevAttrPciBusId, cfg.device);
    int gpu_numa_node = -1;
    if (!plan.hw.active_numa_nodes.empty()) {
      if (pci_bus_id >= 0x40 &&
          std::find(plan.hw.active_numa_nodes.begin(), plan.hw.active_numa_nodes.end(), 2) !=
              plan.hw.active_numa_nodes.end()) {
        gpu_numa_node = 2;
      } else {
        gpu_numa_node = plan.hw.active_numa_nodes[0];
      }
    }

    if (env_flag_on("BXD_PROFILE_PREFILL", "VXD_PROFILE_PREFILL")) {
      pf_prof_enabled = true;
      AXD_CU_CK(cudaEventCreate(&pf_ev0));
      AXD_CU_CK(cudaEventCreate(&pf_ev1));
    }
    if (env_flag_on("BXD_PROFILE_DECODE", "VXD_PROFILE_DECODE")) {
      dec_prof_enabled = true;
      cuda_graph_disabled = true;
      if (!pf_ev0) AXD_CU_CK(cudaEventCreate(&pf_ev0));
      if (!pf_ev1) AXD_CU_CK(cudaEventCreate(&pf_ev1));
    }

    // Compute exact incremental VRAM for promoting `max_batch` above `kPrefillChunkSize` (512):
    // accounts for activations, SWA ring growth across all sliding layers, DFlash tap buffer, and unpack scratch!
    // Optional explicit ceiling `BXD_MAX_BATCH` (256..4096, rounded to multiple of 64) lets users cap prefill activation
    // VRAM on extreme 256K-512K contexts or multi-engine GPU co-residency.
    int env_max_batch_cap = 0;
    const char* mb_env = std::getenv("BXD_MAX_BATCH");
    if (!mb_env || !*mb_env) mb_env = std::getenv("VXD_MAX_BATCH");
    if (mb_env && *mb_env) {
      char* endp = nullptr;
      const long parsed = std::strtol(mb_env, &endp, 10);
      if (endp != mb_env && (*endp == '\0' || std::isspace(static_cast<unsigned char>(*endp))) && parsed > 0) {
        const int clamped = static_cast<int>(std::clamp<long>(parsed, 256l, 4096l));
        env_max_batch_cap = std::max(256, (clamped / 64) * 64);
        if (env_max_batch_cap < max_batch) {
          max_batch = env_max_batch_cap;
        }
      }
    }
    const uint64_t plan_reserved = plan.drafter_vram_bytes + plan.opts.vision_vram_bytes;
    const uint64_t extra_reserved = (cfg.reserved_vram_after_engine > plan_reserved)
                                        ? (cfg.reserved_vram_after_engine - plan_reserved)
                                        : 0ull;
    uint64_t eff_usable_vram = plan.usable_vram_budget;
    if (!plan.hw.is_unified) {
      size_t live_free_b = 0, live_total_b = 0;
      if (cudaMemGetInfo(&live_free_b, &live_total_b) == cudaSuccess && live_free_b > 0) {
        const uint64_t live_margin =
            plan.hw.is_wddm ? plan.opts.wddm_margin_bytes : (384ull << 20);
        const uint64_t live_usable = (live_free_b > live_margin) ? (live_free_b - live_margin) : 0ull;
        eff_usable_vram = std::min(eff_usable_vram, live_usable);
      } else {
        (void)cudaGetLastError();
      }
    }
    const uint64_t raw_spare = (eff_usable_vram > plan.total_vram_used_bytes)
                                   ? (eff_usable_vram - plan.total_vram_used_bytes)
                                   : 0ull;
    const uint64_t spare_vram = (raw_spare > extra_reserved) ? (raw_spare - extra_reserved) : 0ull;
    int l2_cache_bytes = 0;
    (void)cudaDeviceGetAttribute(&l2_cache_bytes, cudaDevAttrL2CacheSize, cfg.device);
    // On Unified-Memory Blackwell with <= 36 MiB L2 (e.g. DGX Spark GB10 24 MiB L2, 226 GB/s LPDDR5X),
    // allocate `max_batch = 2048` (saving ~650 MiB vs 4096) and dynamically step at `1024` for `seq_len < 24K`
    // (L2-hot activations: +3.3% at 4K/16K!) and `2048` for `seq_len >= 24K` (halves 32K..64K+ global KV sweeps!).
    const bool is_small_l2_unified = (plan.hw.is_unified && l2_cache_bytes > 0 && l2_cache_bytes <= (36 << 20));
    const int auto_mb_cap = is_small_l2_unified ? 2048 : 4096;
    const int promo_cap = (env_max_batch_cap > 0) ? env_max_batch_cap : auto_mb_cap;
    if (promo_cap > kPrefillChunkSize &&
        plan.host_pinned_dma_bytes == 0 && plan.host_avx2_ram_bytes == 0 && spare_vram > (384ull << 20)) {
      int est_max_q = 0, est_max_kv = 0, est_max_ff = 0;
      bool est_attn_gate = false;
      bool est_any_fitq = vx::quant::fitq::is_fitq(static_cast<int>(rw.output_head.type));
      bool est_any_vtq = is_vtq_type(rw.output_head.type);
      bool est_any_ggml_std = kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(rw.output_head.type);
      auto est_chk = [&](uint32_t t) {
        if (vx::quant::fitq::is_fitq(static_cast<int>(t))) est_any_fitq = true;
        if (is_vtq_type(t)) est_any_vtq = true;
        if (kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(t)) est_any_ggml_std = true;
      };
      uint64_t swa_kv_per_tok = 0;
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& lw = rw.layers[l];
        est_max_q = std::max(est_max_q, ls.q_dim());
        est_max_kv = std::max(est_max_kv, ls.kv_dim());
        est_max_ff = std::max(est_max_ff, ls.n_ff);
        if (ls.has_attn_gate) est_attn_gate = true;
        est_chk(lw.wq.type);
        if (ls.kv_shared_from_layer < 0) {
          est_chk(lw.wk.type);
          if (!ls.k_eq_v) est_chk(lw.wv.type);
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) est_chk(lw.wgate.type);
        est_chk(lw.wo.type);
        est_chk(lw.ffn_gate.type);
        est_chk(lw.ffn_up.type);
        est_chk(lw.ffn_down.type);
        if (num_slots <= 1 && ls.kv_shared_from_layer < 0 && ls.is_sliding && ls.sliding_window > 0 &&
            ls.sliding_window < cfg.max_context) {
          const double eb = vx::kv_elem_bytes(kv_mode);
          swa_kv_per_tok += static_cast<uint64_t>(std::ceil(2.0 * static_cast<double>(ls.kv_dim()) * eb));
        }
      }
      const int est_max_k = std::max({spec.n_embd, est_max_q, est_max_ff});
      const uint64_t est_nb128 = static_cast<uint64_t>((est_max_k + 127) / 128);
      const uint64_t act_per_tok =
          static_cast<uint64_t>(spec.n_embd) * 3ull * 4ull +
          static_cast<uint64_t>(est_max_q) * (est_attn_gate ? 3ull : 2ull) * 4ull +
          static_cast<uint64_t>(est_max_kv) * 2ull * 4ull +
          static_cast<uint64_t>(est_max_ff) * 2ull * 4ull +
          12ull +
          (est_any_fitq ? (est_nb128 * sizeof(kern::gpu::FitqAct128)) : 0ull) +
          (cfg.exact_fp32_fitq ? (est_nb128 * 129ull * 4ull) : 0ull) +
          est_nb128 * 128ull * 2ull +
          rw.token_embd.row_bytes() +
          ((plan.drafter_vram_bytes > 0) ? (8ull * static_cast<uint64_t>(spec.n_embd) * 2ull) : 0ull);
      const uint64_t base_scratch_b =
          (!est_any_fitq && !est_any_vtq && !est_any_ggml_std)
              ? std::max<uint64_t>(kern::nvfp4_w4a4::required_act_scratch_bytes(kPrefillChunkSize, est_max_k, true), 32ull << 20)
              : std::min<uint64_t>(static_cast<uint64_t>(est_max_ff) * spec.n_embd * sizeof(__half), 160ull << 20);
      std::vector<int> cands = {4096, 2048, 1024};
      if (env_max_batch_cap > kPrefillChunkSize &&
          std::find(cands.begin(), cands.end(), env_max_batch_cap) == cands.end()) {
        cands.push_back(env_max_batch_cap);
        std::sort(cands.begin(), cands.end(), std::greater<int>());
      }
      // Recover `planned_sr` already budgeted in `plan.workspace_vram_bytes` by `dense_planner.cpp` so we never
      // double-charge planned speculative logits against `spare_vram`, while still prioritizing unplanned spec rows!
      int planned_sr = kMaxSpecWindow;
      if (use_paged_kv && num_slots > 1 && plan.opts.parallel_slots >= num_slots && spec.n_vocab > 0) {
        const uint64_t fixed_ws = (264ull << 20) + plan.dma_pingpong_vram_bytes + plan.opts.vision_vram_bytes;
        if (plan.workspace_vram_bytes > fixed_ws) {
          const uint64_t logit_ws = plan.workspace_vram_bytes - fixed_ws;
          const uint64_t extra_rows = logit_ws / (static_cast<uint64_t>(spec.n_vocab) * sizeof(float));
          planned_sr = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(kMaxBatchedSpecRows), 32ull + extra_rows));
        }
      }
      uint64_t sr_priority_reserve = 0;
      if (use_paged_kv && num_slots > 1) {
        const int want_sr_pre = std::min(kMaxBatchedSpecRows, std::max(256, num_slots * 16));
        if (want_sr_pre > planned_sr) {
          const uint64_t per_row_b =
              static_cast<uint64_t>(spec.n_vocab) * sizeof(float) * (plan.drafter_vram_bytes > 0 ? 2ull : 1ull) +
              (256ull << 10);
          const uint64_t unbudgeted_sr_b = static_cast<uint64_t>(want_sr_pre - planned_sr) * per_row_b;
          if (unbudgeted_sr_b + (512ull << 20) <= spare_vram) {
            sr_priority_reserve = unbudgeted_sr_b;
          }
        }
      }
      const uint64_t mb_budget_vram = (spare_vram > sr_priority_reserve) ? (spare_vram - sr_priority_reserve) : 0ull;
      const uint64_t unbudgeted_base_scratch =
          (base_scratch_b > (64ull << 20)) ? (base_scratch_b - (64ull << 20)) : 0ull;
      const uint64_t promo_safety = (plan.drafter_vram_bytes > 0) ? (448ull << 20) : (384ull << 20);
      for (const int cand_mb : cands) {
        if (cand_mb <= kPrefillChunkSize || cand_mb > promo_cap) continue;
        const uint64_t delta_tok = static_cast<uint64_t>(cand_mb - kPrefillChunkSize);
        const uint64_t cand_scratch_b =
            (!est_any_fitq && !est_any_vtq && !est_any_ggml_std)
                ? std::max<uint64_t>(kern::nvfp4_w4a4::required_act_scratch_bytes(cand_mb, est_max_k, true), 32ull << 20)
                : (static_cast<uint64_t>(est_max_ff) * spec.n_embd * sizeof(__half));
        const uint64_t scratch_delta = (cand_scratch_b > base_scratch_b) ? (cand_scratch_b - base_scratch_b) : 0ull;
        const uint64_t delta_vram = delta_tok * (act_per_tok + swa_kv_per_tok) + scratch_delta + unbudgeted_base_scratch;
        if (delta_vram + promo_safety <= mb_budget_vram) {
          max_batch = cand_mb;
          max_batch_delta_vram = delta_tok * (act_per_tok + swa_kv_per_tok);
          break;
        }
      }
    }
    l2_adaptive_pf_chunk = (env_max_batch_cap == 0 && is_small_l2_unified && max_batch >= 2048);
    stats.max_batch = max_batch;

    max_spec_rows = kMaxSpecWindow;
    if (use_paged_kv && num_slots > 1 && plan.host_pinned_dma_bytes == 0 && plan.host_avx2_ram_bytes == 0) {
      int planned_sr = kMaxSpecWindow;
      if (plan.opts.parallel_slots >= num_slots && spec.n_vocab > 0) {
        const uint64_t fixed_ws = (264ull << 20) + plan.dma_pingpong_vram_bytes + plan.opts.vision_vram_bytes;
        if (plan.workspace_vram_bytes > fixed_ws) {
          const uint64_t logit_ws = plan.workspace_vram_bytes - fixed_ws;
          const uint64_t extra_rows = logit_ws / (static_cast<uint64_t>(spec.n_vocab) * sizeof(float));
          planned_sr = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(kMaxBatchedSpecRows), 32ull + extra_rows));
        }
      }
      int want_sr = std::min({kMaxBatchedSpecRows, std::max(256, num_slots * 16), max_batch});
      const uint64_t sr_spare = (spare_vram > max_batch_delta_vram) ? (spare_vram - max_batch_delta_vram) : 0ull;
      const int min_sr = std::min(max_batch, std::max(kMaxSpecWindow, num_slots));
      while (want_sr > min_sr) {
        if (want_sr <= planned_sr) break;
        const uint64_t unbudgeted_rows = static_cast<uint64_t>(want_sr - std::max(min_sr, planned_sr));
        const uint64_t extra_b =
            unbudgeted_rows *
            (static_cast<uint64_t>(spec.n_vocab) * sizeof(float) * (plan.drafter_vram_bytes > 0 ? 2ull : 1ull) +
             (256ull << 10));
        if (plan.opts.parallel_slots >= num_slots && extra_b + (256ull << 20) <= sr_spare) {
          break;
        }
        if (extra_b <= (64ull << 20) || extra_b + (512ull << 20) <= sr_spare) {
          break;
        }
        want_sr = std::max(min_sr, want_sr / 2);
      }
      max_spec_rows = std::max(min_sr, want_sr);
    }

    // Host token embedding table copy (+ Zero-Copy Mapped GPU View on Unified Memory!) + GPU output norm & head
    embd_type = rw.token_embd.type;
    embd_rb = rw.token_embd.row_bytes();
    embd_scale2 = rw.token_embd.scale2;
    const size_t embd_total = static_cast<size_t>(spec.n_vocab) * embd_rb;
    h_token_embd.resize(embd_total + 64);
    std::memcpy(h_token_embd.data(), rw.token_embd.ptr(), embd_total);
    std::memset(h_token_embd.data() + embd_total, 0, 64);
    if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) && (spec.n_embd % 64 == 0) && embd_total > 0) {
      if (plan.hw.is_unified) {
        if (cudaHostRegister(h_token_embd.data(), h_token_embd.size(), cudaHostRegisterMapped) == cudaSuccess) {
          token_embd_host_registered = true;
          if (cudaHostGetDevicePointer(&d_token_embd_table, h_token_embd.data(), 0) != cudaSuccess) {
            (void)cudaGetLastError();
            d_token_embd_table = nullptr;
          }
        } else {
          (void)cudaGetLastError();
        }
      } else if (!plan.hw.is_wddm && spare_vram > max_batch_delta_vram + embd_total + (4ull << 30)) {
        if (cudaMalloc(&d_token_embd_table, h_token_embd.size()) == cudaSuccess) {
          token_embd_device_alloc = true;
          AXD_CU_CK(cudaMemcpy(d_token_embd_table, h_token_embd.data(), h_token_embd.size(), cudaMemcpyHostToDevice));
        } else {
          (void)cudaGetLastError();
          d_token_embd_table = nullptr;
        }
      }
    }

    auto record_weight_type = [&](uint32_t t) {
      if (vx::quant::fitq::is_fitq(static_cast<int>(t))) any_fitq_weights = true;
      if (is_vtq_type(t) || is_blackwell_fp_type(t)) any_vtq_or_bfp_weights = true;
      if (kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(t)) any_ggml_std_weights = true;
      if (kern::gpu::ggml_gpu::needs_iq_tables(t)) any_iq_weights = true;
    };

    d_output_norm = upload_fp32_vec(rw.output_norm);
    d_rope_freqs = upload_fp32_vec(rw.rope_freqs);
    rope_freqs_len = static_cast<int>(rw.rope_freqs.size());
    head_type = rw.output_head.type;
    head_rb = rw.output_head.row_bytes();
    head_scale2 = rw.output_head.scale2;
    record_weight_type(head_type);
    d_output_head = upload_fitq_sp_matrix(
        head_type, rw.output_head.ptr(), spec.n_vocab, head_rb, spec.n_embd, head_is_sp);
    if (vx::quant:: fitq::is_fitq(static_cast<int>(head_type)) && !head_is_sp) {
      any_non_sp_gpu_slice = true;
    }

    if (spec.ple_dim > 0) {
      if (rw.ple_table.ptr() != nullptr && rw.ple_table.nrows > 0 && rw.ple_table.row_bytes() > 0) {
        ple_table_type = rw.ple_table.type;
        ple_table_rb = rw.ple_table.row_bytes();
        ple_table_scale2 = rw.ple_table.scale2;
        ple_table_nrows = rw.ple_table.nrows;
        const size_t pt_bytes = static_cast<size_t>(ple_table_nrows) * ple_table_rb;
        h_ple_table.resize(pt_bytes + 64, 0);
        std::memcpy(h_ple_table.data(), rw.ple_table.ptr(), pt_bytes);
      }
      if (rw.ple_model_proj.ptr() != nullptr) {
        ple_model_proj_type = rw.ple_model_proj.type;
        ple_model_proj_rb = rw.ple_model_proj.row_bytes();
        ple_model_proj_scale2 = rw.ple_model_proj.scale2;
        record_weight_type(ple_model_proj_type);
        d_ple_model_proj = upload_fitq_sp_matrix(
            ple_model_proj_type, rw.ple_model_proj.ptr(),
            spec.n_layer * spec.ple_dim, ple_model_proj_rb, spec.n_embd, ple_model_proj_is_sp);
      }
      d_ple_proj_norm = upload_fp32_vec(rw.ple_proj_norm);
    }

    max_swa_win = 0;
    min_swa_win = 0;
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      if (ls.kv_shared_from_layer < 0 && ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < cfg.max_context) {
        max_swa_win = std::max(max_swa_win, ls.sliding_window);
        min_swa_win = (min_swa_win == 0) ? ls.sliding_window : std::min(min_swa_win, ls.sliding_window);
      }
    }
    // Multi-slot SWA rings use a fixed per-slot prefill pad (`512`, or `1152` on Gemma 4 to fit full 1,120-tok vision blocks)
    // matching `dense_planner.cpp`, instead of multiplying `max_batch=4096` across all `64-128` slots (~5 GiB VRAM saved!).
    // Single-slot (`num_slots == 1`) retains full `max_batch` SWA pad for maximum single-stream 4K prefill throughput.
    const int swa_ring_pf_pad =
        (num_slots > 1)
            ? std::min(max_batch, (spec.family == model::Family::Gemma4) ? 1152 : kPrefillChunkSize)
            : max_batch;
    uniform_swa_ring_cap = (max_swa_win > 0) ? (max_swa_win + swa_ring_pf_pad) : 0;
    swa_snap_cap = (max_swa_win > 0) ? (max_swa_win + kKvSwaSnapLookbackMargin) : 0;
    total_kv_pages = ((cfg.max_context + 63) / 64) + num_slots;
    max_pages_per_slot = ((cfg.max_context + 63) / 64) + 2;
    glob_scratch_base = total_kv_pages * 64;
    num_swa_snaps = (use_paged_kv && num_slots > 1 && max_swa_win > 0) ? 4 : 0;
    swa_snap_base = num_slots * uniform_swa_ring_cap;
    swa_scratch_base = swa_snap_base + num_swa_snaps * swa_snap_cap;

    layers.resize(spec.n_layer);
    auto align64 = [](size_t x) { return (x + 63ull) & ~size_t(63); };

    // Scratch buffers if any layer enables VRAM-Gated GeGLU Sparse transposed W_down^T
    std::vector<float> down_f32_row;
    std::vector<float> down_T_f32;
    std::vector<uint8_t> down_T_fitq;
    const uint64_t avail_host_ram = (plan.hw.host_ram_avail_bytes > 0)
                                        ? plan.hw.host_ram_avail_bytes
                                        : vx::platform::memory_info().available;
    bool any_unregistered_pf = false;

    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      const auto& lp = plan.layers[l];
      auto& rt = layers[l];

      max_q_dim = std::max(max_q_dim, ls.q_dim());
      max_kv_dim = std::max(max_kv_dim, ls.kv_dim());
      max_head_dim = std::max(max_head_dim, ls.head_dim);
      max_n_ff = std::max(max_n_ff, ls.n_ff);

      rt.d_attn_norm = upload_fp32_vec(lw.attn_norm);
      rt.d_q_norm = upload_fp32_vec(lw.q_norm);
      rt.d_k_norm = upload_fp32_vec(lw.k_norm);
      rt.d_post_attn_norm = upload_fp32_vec(lw.post_attn_norm);
      rt.d_ffn_norm = upload_fp32_vec(lw.ffn_norm);
      rt.d_post_ffn_norm = upload_fp32_vec(lw.post_ffn_norm);
      if (lw.has_layer_scalar) {
        rt.d_layer_scalar = upload_fp32_vec({lw.layer_scalar});
      }
      rt.d_bq = upload_fp32_vec(lw.bq);
      rt.d_bk = upload_fp32_vec(lw.bk);
      rt.d_bv = upload_fp32_vec(lw.bv);

      const bool owns_kv = (ls.kv_shared_from_layer < 0);
      rt.owns_kv_cache = owns_kv;
      rt.wq_type = lw.wq.type;
      rt.wk_type = owns_kv ? lw.wk.type : lw.wq.type;
      rt.wv_type = (owns_kv && !ls.k_eq_v) ? lw.wv.type : rt.wk_type;
      rt.wgate_type = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.type : lw.wq.type;
      rt.wo_type = lw.wo.type;
      rt.attn_type = rt.wq_type;
      rt.rb_wq = lw.wq.row_bytes();
      rt.rb_wk = owns_kv ? lw.wk.row_bytes() : 0;
      rt.rb_wv = (owns_kv && !ls.k_eq_v) ? lw.wv.row_bytes() : rt.rb_wk;
      rt.rb_wgate = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.row_bytes() : rt.rb_wq;
      rt.rb_qkv_in = rt.rb_wq;
      rt.rb_wo_in = lw.wo.row_bytes();
      rt.wq_scale2 = lw.wq.scale2;
      rt.wk_scale2 = owns_kv ? lw.wk.scale2 : 1.0f;
      rt.wv_scale2 = (owns_kv && !ls.k_eq_v) ? lw.wv.scale2 : 1.0f;
      rt.wgate_scale2 = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.scale2 : 1.0f;
      record_weight_type(rt.wq_type);
      if (owns_kv) {
        record_weight_type(rt.wk_type);
        if (!ls.k_eq_v) record_weight_type(rt.wv_type);
      }
      if (ls.has_attn_gate && lw.wgate.ptr()) record_weight_type(rt.wgate_type);
      record_weight_type(rt.wo_type);
      rt.qkvg_fused = owns_kv &&
                      (rt.wk_type == rt.wq_type) &&
                      (ls.k_eq_v || rt.wv_type == rt.wq_type) &&
                      (!ls.has_attn_gate || !lw.wgate.ptr() || rt.wgate_type == rt.wq_type);
      rt.qkvg_rows = ls.q_dim() +
                     (owns_kv ? (ls.kv_dim() + (ls.k_eq_v ? 0 : ls.kv_dim())) : 0) +
                     ((ls.has_attn_gate && lw.wgate.ptr()) ? ls.q_dim() : 0);
      if (rt.qkvg_fused) {
        std::vector<std::pair<const uint8_t*, int>> qkvg_segs;
        int si = 0;
        qkvg_segs.emplace_back(lw.wq.ptr(), ls.q_dim());
        rt.qkvg_scale2[si++] = lw.wq.scale2;
        qkvg_segs.emplace_back(lw.wk.ptr(), ls.kv_dim());
        rt.qkvg_scale2[si++] = lw.wk.scale2;
        if (!ls.k_eq_v) {
          qkvg_segs.emplace_back(lw.wv.ptr(), ls.kv_dim());
          rt.qkvg_scale2[si++] = lw.wv.scale2;
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          qkvg_segs.emplace_back(lw.wgate.ptr(), ls.q_dim());
          rt.qkvg_scale2[si++] = lw.wgate.scale2;
        }
        rt.d_qkvg = upload_fitq_sp_concat(rt.attn_type, qkvg_segs, rt.rb_qkv_in, spec.n_embd, rt.qkvg_is_sp);
      } else {
        rt.d_wq = upload_fitq_sp_matrix(rt.wq_type, lw.wq.ptr(), ls.q_dim(), rt.rb_wq, spec.n_embd, rt.wq_is_sp);
        if (owns_kv) {
          rt.d_wk = upload_fitq_sp_matrix(rt.wk_type, lw.wk.ptr(), ls.kv_dim(), rt.rb_wk, spec.n_embd, rt.wk_is_sp);
          if (!ls.k_eq_v) {
            rt.d_wv = upload_fitq_sp_matrix(rt.wv_type, lw.wv.ptr(), ls.kv_dim(), rt.rb_wv, spec.n_embd, rt.wv_is_sp);
          }
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          rt.d_wgate = upload_fitq_sp_matrix(rt.wgate_type, lw.wgate.ptr(), ls.q_dim(), rt.rb_wgate, spec.n_embd, rt.wgate_is_sp);
        }
      }
      rt.wo_scale2 = lw.wo.scale2;
      rt.d_wo = upload_fitq_sp_matrix(rt.wo_type, lw.wo.ptr(), spec.n_embd, rt.rb_wo_in, ls.q_dim(), rt.wo_is_sp);

      if (ls.has_ple && spec.ple_dim > 0) {
        if (lw.ple_inp_gate.ptr() != nullptr) {
          rt.ple_inp_gate_type = lw.ple_inp_gate.type;
          rt.rb_ple_inp_gate = lw.ple_inp_gate.row_bytes();
          rt.ple_inp_gate_scale2 = lw.ple_inp_gate.scale2;
          record_weight_type(rt.ple_inp_gate_type);
          rt.d_ple_inp_gate = upload_fitq_sp_matrix(
              rt.ple_inp_gate_type, lw.ple_inp_gate.ptr(), spec.ple_dim, rt.rb_ple_inp_gate, spec.n_embd, rt.ple_inp_gate_is_sp);
        }
        if (lw.ple_proj.ptr() != nullptr) {
          rt.ple_proj_type = lw.ple_proj.type;
          rt.rb_ple_proj = lw.ple_proj.row_bytes();
          rt.ple_proj_scale2 = lw.ple_proj.scale2;
          record_weight_type(rt.ple_proj_type);
          rt.d_ple_proj = upload_fitq_sp_matrix(
              rt.ple_proj_type, lw.ple_proj.ptr(), spec.n_embd, rt.rb_ple_proj, spec.ple_dim, rt.ple_proj_is_sp);
        }
        rt.d_ple_post_norm = upload_fp32_vec(lw.ple_post_norm);
      }

      if (!owns_kv) {
        const int donor = ls.kv_shared_from_layer;
        if (donor < 0 || donor >= l || !layers[donor].d_k_cache) {
          vx::fail("HybridDenseEngine: invalid kv_shared_from_layer={} on layer {}", donor, l);
        }
        rt.use_swa_ring = layers[donor].use_swa_ring;
        rt.swa_ring_cap = layers[donor].swa_ring_cap;
        rt.kv_cap_tokens = layers[donor].kv_cap_tokens;
        rt.d_k_cache = layers[donor].d_k_cache;
        rt.d_v_cache = layers[donor].d_v_cache;
        rt.d_k_scale = layers[donor].d_k_scale;
        rt.d_v_scale = layers[donor].d_v_scale;
      } else {
        rt.use_swa_ring = ls.is_sliding && (ls.sliding_window > 0) && (ls.sliding_window < cfg.max_context);
        rt.swa_ring_cap = rt.use_swa_ring ? uniform_swa_ring_cap : 0;
        if (use_paged_kv) {
          rt.kv_cap_tokens = rt.use_swa_ring ? (swa_scratch_base + max_spec_rows + 8)
                                             : (glob_scratch_base + max_spec_rows + 8);
        } else {
          rt.kv_cap_tokens = rt.use_swa_ring ? (rt.swa_ring_cap + kMaxSpecWindow + 8)
                                             : (cfg.max_context + kMaxSpecWindow + 8);
        }
        if (vx::is_nvfp4_kv(kv_mode)) {
          const size_t kv_bytes = static_cast<size_t>(rt.kv_cap_tokens) * (static_cast<size_t>(ls.kv_dim()) >> 1);
          const size_t sc_bytes = static_cast<size_t>(rt.kv_cap_tokens) * (static_cast<size_t>(ls.kv_dim()) >> 4);
          AXD_CU_CK(cudaMalloc(&rt.d_k_cache, kv_bytes));
          AXD_CU_CK(cudaMalloc(&rt.d_v_cache, kv_bytes));
          AXD_CU_CK(cudaMalloc(&rt.d_k_scale, sc_bytes));
          AXD_CU_CK(cudaMalloc(&rt.d_v_scale, sc_bytes));
          AXD_CU_CK(cudaMemset(rt.d_k_cache, 0, kv_bytes));
          AXD_CU_CK(cudaMemset(rt.d_v_cache, 0, kv_bytes));
          AXD_CU_CK(cudaMemset(rt.d_k_scale, 0, sc_bytes));
          AXD_CU_CK(cudaMemset(rt.d_v_scale, 0, sc_bytes));
        } else if (kv_int8) {
          const size_t kv_bytes = static_cast<size_t>(rt.kv_cap_tokens) * ls.kv_dim() * sizeof(int8_t);
          const size_t sc_bytes = static_cast<size_t>(rt.kv_cap_tokens) * ls.n_head_kv * sizeof(__half);
          AXD_CU_CK(cudaMalloc(&rt.d_k_cache, kv_bytes));
          AXD_CU_CK(cudaMalloc(&rt.d_v_cache, kv_bytes));
          AXD_CU_CK(cudaMalloc(&rt.d_k_scale, sc_bytes));
          AXD_CU_CK(cudaMalloc(&rt.d_v_scale, sc_bytes));
          AXD_CU_CK(cudaMemset(rt.d_k_cache, 0, kv_bytes));
          AXD_CU_CK(cudaMemset(rt.d_v_cache, 0, kv_bytes));
          AXD_CU_CK(cudaMemset(rt.d_k_scale, 0, sc_bytes));
          AXD_CU_CK(cudaMemset(rt.d_v_scale, 0, sc_bytes));
        } else {
          const size_t kv_bytes = static_cast<size_t>(rt.kv_cap_tokens) * ls.kv_dim() * sizeof(__half);
          AXD_CU_CK(cudaMalloc(&rt.d_k_cache, kv_bytes));
          AXD_CU_CK(cudaMalloc(&rt.d_v_cache, kv_bytes));
          AXD_CU_CK(cudaMemset(rt.d_k_cache, 0, kv_bytes));
          AXD_CU_CK(cudaMemset(rt.d_v_cache, 0, kv_bytes));
        }
      }

      // 3-Way Contiguous Repacking of FFN (`[0, n_vram)`, `[n_vram, n_vram+n_dma)`, `[n_vram+n_dma, n_ff)`)
      rt.ffn_gate_type = lw.ffn_gate.type;
      rt.ffn_up_type = lw.ffn_up.type;
      rt.ffn_down_type = lw.ffn_down.type;
      rt.ffn_type = rt.ffn_gate_type;
      rt.gu_fused = (rt.ffn_gate_type == rt.ffn_up_type);
      rt.gate_scale2 = lw.ffn_gate.scale2;
      rt.up_scale2 = lw.ffn_up.scale2;
      rt.down_scale2 = lw.ffn_down.scale2;
      record_weight_type(rt.ffn_gate_type);
      record_weight_type(rt.ffn_up_type);
      record_weight_type(rt.ffn_down_type);
      rt.n_vram = lp.vram_neurons();
      rt.n_dma = lp.dma_neurons();
      rt.n_cpu = lp.cpu_neurons();
      max_n_cpu = std::max(max_n_cpu, rt.n_cpu);
      if (rt.n_vram + rt.n_dma + rt.n_cpu != ls.n_ff) {
        vx::fail("HybridDenseEngine: layer {} FFN slice mismatch ({} + {} + {} != {})",
                 l, rt.n_vram, rt.n_dma, rt.n_cpu, ls.n_ff);
      }
      rt.rb_gate = lw.ffn_gate.row_bytes();
      rt.rb_up = lw.ffn_up.row_bytes();
      rt.rb_gu = rt.rb_gate;
      const size_t full_down_rb = lw.ffn_down.row_bytes();

      // 1) Static VRAM Slice (fused `[gate; up]` when homogeneous, or separate gate/up, + `down`)
      if (rt.n_vram > 0) {
        rt.rb_down_vram = vx::quant::row_bytes(rt.ffn_down_type, rt.n_vram);
        if (rt.gu_fused) {
          const std::pair<const uint8_t*, int> gu_segs[2] = {
              {lw.ffn_gate.ptr(), rt.n_vram},
              {lw.ffn_up.ptr(), rt.n_vram},
          };
          rt.d_gate_up_vram = upload_fitq_sp_concat(
              rt.ffn_gate_type, std::span<const std::pair<const uint8_t*, int>>(gu_segs, 2),
              rt.rb_gate, spec.n_embd, rt.gu_vram_is_sp);
        } else {
          rt.d_gate_vram = upload_fitq_sp_matrix(
              rt.ffn_gate_type, lw.ffn_gate.ptr(), rt.n_vram, rt.rb_gate, spec.n_embd, rt.gate_vram_is_sp);
          rt.d_up_vram = upload_fitq_sp_matrix(
              rt.ffn_up_type, lw.ffn_up.ptr(), rt.n_vram, rt.rb_up, spec.n_embd, rt.up_vram_is_sp);
        }
        std::vector<uint8_t> down_tmp(static_cast<size_t>(spec.n_embd) * rt.rb_down_vram);
        for (int i = 0; i < spec.n_embd; ++i) {
          std::memcpy(down_tmp.data() + static_cast<size_t>(i) * rt.rb_down_vram,
                      lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb,
                      rt.rb_down_vram);
        }
        rt.d_down_vram = upload_fitq_sp_matrix(
            rt.ffn_down_type, down_tmp.data(), spec.n_embd, rt.rb_down_vram, rt.n_vram, rt.down_vram_is_sp);
      }
      if ((rt.qkvg_fused && vx::quant::fitq::is_fitq(static_cast<int>(rt.attn_type)) && !rt.qkvg_is_sp) ||
          (!rt.qkvg_fused && ((vx::quant::fitq::is_fitq(static_cast<int>(rt.wq_type)) && !rt.wq_is_sp) ||
                              (rt.owns_kv_cache && vx::quant::fitq::is_fitq(static_cast<int>(rt.wk_type)) && !rt.wk_is_sp) ||
                              (rt.owns_kv_cache && !ls.k_eq_v && vx::quant::fitq::is_fitq(static_cast<int>(rt.wv_type)) && !rt.wv_is_sp) ||
                              (ls.has_attn_gate && vx::quant::fitq::is_fitq(static_cast<int>(rt.wgate_type)) && !rt.wgate_is_sp))) ||
          (vx::quant::fitq::is_fitq(static_cast<int>(rt.wo_type)) && !rt.wo_is_sp)) {
        any_non_sp_gpu_slice = true;
      }
      if (rt.n_vram > 0 &&
          ((rt.gu_fused && vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_gate_type)) && !rt.gu_vram_is_sp) ||
           (!rt.gu_fused && ((vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_gate_type)) && !rt.gate_vram_is_sp) ||
                             (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_up_type)) && !rt.up_vram_is_sp))) ||
           (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_down_type)) && !rt.down_vram_is_sp))) {
        any_non_sp_gpu_slice = true;
      }
      if (rt.n_dma > 0 || rt.n_cpu > 0) {
        has_offload_slices = true;
      }
      if (rt.n_cpu > 0 &&
          (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_gate_type)) ||
           vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_up_type)) ||
           vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_down_type)))) {
        any_non_sp_gpu_slice = true;
      }

      // 2) Async PCIe DMA Slice (pinned contiguous slab, pre-packed into NVFP4-SP / VTQ-QP / FITQ-SP or raw standard GGUF)
      const size_t down_off_dma_col = (rt.n_vram > 0) ? vx::quant::row_bytes(rt.ffn_down_type, rt.n_vram) : 0;
      if (rt.n_dma > 0) {
        rt.rb_down_dma = vx::quant::row_bytes(rt.ffn_down_type, rt.n_dma);
        const size_t gate_bytes = static_cast<size_t>(rt.n_dma) * rt.rb_gate;
        const size_t up_bytes = static_cast<size_t>(rt.n_dma) * rt.rb_up;
        const size_t dn_bytes = static_cast<size_t>(spec.n_embd) * rt.rb_down_dma;
        rt.dma_gate_off = 0;
        rt.dma_up_off = align64(gate_bytes);
        rt.dma_down_off = align64(rt.dma_up_off + up_bytes);
        rt.dma_total_bytes = align64(rt.dma_down_off + dn_bytes);
        rt.h_dma_alloc_bytes = rt.dma_total_bytes + 64;
        rt.h_dma_slab = kern::cpu::alloc_numa_bytes(rt.h_dma_alloc_bytes, gpu_numa_node);
        if (cudaHostRegister(rt.h_dma_slab, rt.h_dma_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_dma_registered = true;
        } else {
          (void)cudaGetLastError();
          kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
          rt.h_dma_slab = nullptr;
          AXD_CU_CK(cudaMallocHost(&rt.h_dma_slab, rt.h_dma_alloc_bytes));
          std::memset(rt.h_dma_slab, 0, rt.h_dma_alloc_bytes);
          rt.h_dma_cuda_host = true;
        }
        rt.dma_gate_is_sp = pack_matrix_sp_host(
            rt.ffn_gate_type, lw.ffn_gate.ptr() + static_cast<size_t>(rt.n_vram) * rt.rb_gate,
            rt.n_dma, rt.rb_gate, spec.n_embd, rt.h_dma_slab + rt.dma_gate_off);
        rt.dma_up_is_sp = pack_matrix_sp_host(
            rt.ffn_up_type, lw.ffn_up.ptr() + static_cast<size_t>(rt.n_vram) * rt.rb_up,
            rt.n_dma, rt.rb_up, spec.n_embd, rt.h_dma_slab + rt.dma_up_off);
        rt.dma_gu_is_sp = rt.dma_gate_is_sp && rt.dma_up_is_sp;
        std::vector<uint8_t> dma_down_tmp(dn_bytes);
        for (int i = 0; i < spec.n_embd; ++i) {
          std::memcpy(dma_down_tmp.data() + static_cast<size_t>(i) * rt.rb_down_dma,
                      lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb + down_off_dma_col,
                      rt.rb_down_dma);
        }
        rt.dma_down_is_sp = pack_matrix_sp_host(
            rt.ffn_down_type, dma_down_tmp.data(), spec.n_embd, rt.rb_down_dma, rt.n_dma,
            rt.h_dma_slab + rt.dma_down_off);
        if ((vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_gate_type)) && !rt.dma_gate_is_sp) ||
            (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_up_type)) && !rt.dma_up_is_sp) ||
            (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_down_type)) && !rt.dma_down_is_sp)) {
          any_non_sp_gpu_slice = true;
        }
        max_dma_slab_bytes = std::max(max_dma_slab_bytes, rt.dma_total_bytes);
      }

      // 3) Dual-NUMA Memory-Controller Striped CPU Slice (+ Optional VRAM GeGLU Gate Router!)
      const size_t down_off_cpu_col = down_off_dma_col + ((rt.n_dma > 0) ? vx::quant::row_bytes(rt.ffn_down_type, rt.n_dma) : 0);
      if (rt.n_cpu > 0) {
        rt.rb_down_cpu = vx::quant::row_bytes(rt.ffn_down_type, rt.n_cpu);
        const size_t row_off_gate = static_cast<size_t>(rt.n_vram + rt.n_dma) * rt.rb_gate;
        const size_t row_off_up = static_cast<size_t>(rt.n_vram + rt.n_dma) * rt.rb_up;
        const bool ffn_homog_fitq = rt.gu_fused && (rt.ffn_down_type == rt.ffn_gate_type) &&
                                    vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_gate_type));

        rt.cpu_gate_in_vram = lp.cpu_gate_in_vram && ffn_homog_fitq && (spec.n_embd % 128 == 0);
        const bool unpack_cpu_i8 = !cfg.exact_fp32_fitq &&
                                   kern::cpu::host_has_avx2_fma() &&
                                   ffn_homog_fitq &&
                                   (spec.n_embd % 128 == 0) &&
                                   (rt.n_cpu % 128 == 0) &&
                                   (avail_host_ram > (16ull * 1024 * 1024 * 1024));

        if (rt.cpu_gate_in_vram) {
          // Upload `W_gate_cpu` (`[n_cpu, n_embd]`) directly to VRAM in FITQ-SP for GPU GeGLU gate routing!
          rt.d_gate_cpu_router = upload_fitq_sp_matrix(
              rt.ffn_gate_type, lw.ffn_gate.ptr() + row_off_gate, rt.n_cpu, rt.rb_gate, spec.n_embd, rt.router_is_sp);

          // Only Viterbi-re-encode `down_T_fitq` if NOT using direct rotated 8-bit `unpack_cpu_i8`!
          if (!unpack_cpu_i8) {
            down_T_fitq.resize(static_cast<size_t>(rt.n_cpu) * rt.rb_gate);
            if (cfg.fast_bench_init) {
              std::memcpy(down_T_fitq.data(), lw.ffn_up.ptr() + row_off_up, down_T_fitq.size());
            } else {
              down_f32_row.resize(static_cast<size_t>(rt.n_cpu));
              down_T_f32.resize(static_cast<size_t>(rt.n_cpu) * spec.n_embd);
              for (int i = 0; i < spec.n_embd; ++i) {
                vx::quant::dequant_row(rt.ffn_down_type,
                                       lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb + down_off_cpu_col,
                                       rt.n_cpu, down_f32_row.data());
                for (int j = 0; j < rt.n_cpu; ++j) {
                  down_T_f32[static_cast<size_t>(j) * spec.n_embd + i] = down_f32_row[static_cast<size_t>(j)];
                }
              }
              const int64_t n_blks = (static_cast<int64_t>(rt.n_cpu) * spec.n_embd) / 128;
              double sqnr = 0.0;
              const int rc = fitq128_encode_f32(cfg.device, static_cast<int>(rt.ffn_down_type),
                                                down_T_f32.data(), n_blks, down_T_fitq.data(), &sqnr);
              if (rc != 0) vx::fail("HybridDenseEngine: fitq128_encode_f32 failed transposing W_down_cpu on layer {}", l);
            }
          }
        }

        // Prefill contiguous compressed slab (`[gate (if !cpu_gate_in_vram) | up | down]`)
        const size_t gate_full = static_cast<size_t>(rt.n_cpu) * rt.rb_gate;
        const size_t up_full = static_cast<size_t>(rt.n_cpu) * rt.rb_up;
        const size_t dn_full = static_cast<size_t>(spec.n_embd) * rt.rb_down_cpu;
        rt.pf_cpu_gate_off = 0;
        rt.pf_cpu_up_off = rt.cpu_gate_in_vram ? 0 : align64(gate_full);
        rt.pf_cpu_down_off = align64(rt.pf_cpu_up_off + up_full);
        rt.pf_cpu_total_bytes = align64(rt.pf_cpu_down_off + dn_full);
        max_cpu_slab_bytes = std::max(max_cpu_slab_bytes, rt.pf_cpu_total_bytes);

        rt.h_pf_alloc_bytes = rt.pf_cpu_total_bytes + 64;
        const int pf_node = (!plan.hw.active_numa_nodes.empty())
                                ? plan.hw.active_numa_nodes[static_cast<size_t>(l) % plan.hw.active_numa_nodes.size()]
                                : -1;
        rt.h_pf_fitq_slab = kern::cpu::alloc_numa_bytes(rt.h_pf_alloc_bytes, pf_node);
        if (cudaHostRegister(rt.h_pf_fitq_slab, rt.h_pf_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_pf_registered = true;
        } else {
          (void)cudaGetLastError();
          rt.h_pf_registered = false;
          any_unregistered_pf = true;
        }
        rt.h_pf_cuda_host = false;
        std::memset(rt.h_pf_fitq_slab, 0, rt.h_pf_alloc_bytes);
        if (!rt.cpu_gate_in_vram) {
          std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_gate_off, lw.ffn_gate.ptr() + row_off_gate, gate_full);
        }
        std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_up_off, lw.ffn_up.ptr() + row_off_up, up_full);
        for (int i = 0; i < spec.n_embd; ++i) {
          std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_down_off + static_cast<size_t>(i) * rt.rb_down_cpu,
                      lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb + down_off_cpu_col,
                      rt.rb_down_cpu);
        }

        if (rt.h_pf_registered) ++stats.pf_pinned_layers;
        if (unpack_cpu_i8) ++stats.unpacked_i8_layers;
        if (unpack_cpu_i8 && rt.cpu_gate_in_vram && !cfg.fast_bench_init) {
          // Multi-threaded dequant of `W_down_cpu` (`[n_embd, n_cpu]`) once per layer (~3.5 ms) for L1-tiled 8-bit transpose!
          down_T_f32.resize(static_cast<size_t>(spec.n_embd) * rt.n_cpu);
          kern::cpu::dequant_fitq_matrix_mt(rt.ffn_type,
                                            rt.h_pf_fitq_slab + rt.pf_cpu_down_off,
                                            rt.rb_down_cpu, spec.n_embd, rt.n_cpu,
                                            down_T_f32.data(), 12);
        }
        const int nb_embd = spec.n_embd / 128;
        const int nb_cpu = rt.n_cpu / 128;

        rt.numa_allocs.resize(static_cast<size_t>(num_stripes));
        rt.cpu_stripes.resize(static_cast<size_t>(num_stripes));

        for (int s = 0; s < num_stripes; ++s) {
          const int node = cpu_pool ? cpu_pool->stripe_numa_node(s) : -1;
          const int p1_r0 = (rt.n_cpu * s) / num_stripes;
          const int p1_r1 = (rt.n_cpu * (s + 1)) / num_stripes;
          const int p1_len = p1_r1 - p1_r0;
          const int p2_r0 = (spec.n_embd * s) / num_stripes;
          const int p2_r1 = (spec.n_embd * (s + 1)) / num_stripes;
          const int p2_len = p2_r1 - p2_r0;

          auto& cs = rt.cpu_stripes[static_cast<size_t>(s)];
          cs.numa_node = node;
          cs.p1_r0 = p1_r0;
          cs.p1_r1 = p1_r1;
          cs.p2_r0 = p2_r0;
          cs.p2_r1 = p2_r1;

          if (unpack_cpu_i8) {
            // Allocate pre-unpacked zero-decode INT8 (`w_s8[128]` + `float w_d`) directly in NUMA-local physical DRAM!
            // Always unpack `down_s8` alongside `down_T_s8` so `M >= 3` (DFlash B=16 & SpecTree) runs 2-Phase
            // register-accumulated `vpmaddubsw` (0 L2 RMW thrash!) while `M <= 2` uses single-pass transposed `down_T_s8`!
            const size_t gate_q_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * spec.n_embd);
            const size_t gate_d_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * nb_embd * sizeof(float));
            const size_t up_q_b = static_cast<size_t>(p1_len) * spec.n_embd;
            const size_t up_d_b = static_cast<size_t>(p1_len) * nb_embd * sizeof(float);
            const size_t dn_q_b = static_cast<size_t>(p2_len) * rt.n_cpu;
            const size_t dn_d_b = static_cast<size_t>(p2_len) * nb_cpu * sizeof(float);
            const size_t dnT_q_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * spec.n_embd) : 0;
            const size_t dnT_d_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * nb_embd * sizeof(float)) : 0;

            const size_t off_gq = 0;
            const size_t off_gd = align64(off_gq + gate_q_b);
            const size_t off_uq = align64(off_gd + gate_d_b);
            const size_t off_ud = align64(off_uq + up_q_b);
            const size_t off_dq = align64(off_ud + up_d_b);
            const size_t off_dd = align64(off_dq + dn_q_b);
            const size_t off_tq = align64(off_dd + dn_d_b);
            const size_t off_td = align64(off_tq + dnT_q_b);
            const size_t total_u_bytes = align64(off_td + dnT_d_b) + 64;

            uint8_t* slab = kern::cpu::alloc_numa_bytes(total_u_bytes, node);
            rt.numa_allocs[static_cast<size_t>(s)] = NumaSlabAllocation{slab, total_u_bytes, false};

            if (!rt.cpu_gate_in_vram && p1_len > 0) {
              int8_t* gq = reinterpret_cast<int8_t*>(slab + off_gq);
              float* gd = reinterpret_cast<float*>(slab + off_gd);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                rt.h_pf_fitq_slab + rt.pf_cpu_gate_off + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                rt.rb_gu, p1_len, spec.n_embd, gq, gd);
              cs.gate_s8 = gq;
              cs.gate_d = gd;
            }
            if (p1_len > 0) {
              int8_t* uq = reinterpret_cast<int8_t*>(slab + off_uq);
              float* ud = reinterpret_cast<float*>(slab + off_ud);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                rt.h_pf_fitq_slab + rt.pf_cpu_up_off + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                rt.rb_gu, p1_len, spec.n_embd, uq, ud);
              cs.up_s8 = uq;
              cs.up_d = ud;
            }
            if (p2_len > 0) {
              int8_t* dq = reinterpret_cast<int8_t*>(slab + off_dq);
              float* dd = reinterpret_cast<float*>(slab + off_dd);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                rt.h_pf_fitq_slab + rt.pf_cpu_down_off + static_cast<size_t>(p2_r0) * rt.rb_down_cpu,
                                                rt.rb_down_cpu, p2_len, rt.n_cpu, dq, dd);
              cs.down_s8 = dq;
              cs.down_d = dd;
            }
            if (rt.cpu_gate_in_vram && p1_len > 0) {
              int8_t* tq = reinterpret_cast<int8_t*>(slab + off_tq);
              float* td = reinterpret_cast<float*>(slab + off_td);
              if (cfg.fast_bench_init) {
                kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                  rt.h_pf_fitq_slab + rt.pf_cpu_up_off + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                  rt.rb_gu, p1_len, spec.n_embd, tq, td);
              } else {
                kern::cpu::transpose_f32_to_rot_i8_mt(rt.ffn_type, down_T_f32.data(),
                                                      spec.n_embd, rt.n_cpu, p1_r0, p1_len,
                                                      tq, td, 8);
              }
              cs.down_T_s8 = tq;
              cs.down_T_d = td;
            }

            cs.gate = rt.cpu_gate_in_vram ? nullptr : (rt.h_pf_fitq_slab + rt.pf_cpu_gate_off + static_cast<size_t>(p1_r0) * rt.rb_gu);
            cs.up = rt.h_pf_fitq_slab + rt.pf_cpu_up_off + static_cast<size_t>(p1_r0) * rt.rb_gu;
            cs.down = rt.h_pf_fitq_slab + rt.pf_cpu_down_off + static_cast<size_t>(p2_r0) * rt.rb_down_cpu;
          } else {
            const size_t s_gate_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * rt.rb_gate);
            const size_t s_up_b = static_cast<size_t>(p1_len) * rt.rb_up;
            const size_t s_dn_b = static_cast<size_t>(p2_len) * rt.rb_down_cpu;
            const size_t s_dnT_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * rt.rb_gate) : 0;

            const size_t off_gate = 0;
            const size_t off_up = align64(off_gate + s_gate_b);
            const size_t off_dn = align64(off_up + s_up_b);
            const size_t off_dnT = align64(off_dn + s_dn_b);
            const size_t total_s_bytes = align64(off_dnT + s_dnT_b) + 64;

            uint8_t* slab = kern::cpu::alloc_numa_bytes(total_s_bytes, node);
            std::memset(slab, 0, total_s_bytes);

            if (!rt.cpu_gate_in_vram && s_gate_b > 0) {
              std::memcpy(slab + off_gate,
                          rt.h_pf_fitq_slab + rt.pf_cpu_gate_off + static_cast<size_t>(p1_r0) * rt.rb_gate,
                          s_gate_b);
            }
            if (s_up_b > 0) {
              std::memcpy(slab + off_up,
                          rt.h_pf_fitq_slab + rt.pf_cpu_up_off + static_cast<size_t>(p1_r0) * rt.rb_up,
                          s_up_b);
            }
            if (s_dn_b > 0) {
              std::memcpy(slab + off_dn,
                          rt.h_pf_fitq_slab + rt.pf_cpu_down_off + static_cast<size_t>(p2_r0) * rt.rb_down_cpu,
                          s_dn_b);
            }
            if (rt.cpu_gate_in_vram && s_dnT_b > 0) {
              std::memcpy(slab + off_dnT,
                          down_T_fitq.data() + static_cast<size_t>(p1_r0) * rt.rb_gate,
                          s_dnT_b);
            }

            rt.numa_allocs[static_cast<size_t>(s)] = NumaSlabAllocation{slab, total_s_bytes, false};
            cs.gate = rt.cpu_gate_in_vram ? nullptr : (slab + off_gate);
            cs.up = slab + off_up;
            cs.down = slab + off_dn;
            cs.down_transposed = rt.cpu_gate_in_vram ? (slab + off_dnT) : nullptr;
          }
        }
      }
    }

    if (max_dma_slab_bytes > 0) {
      for (int i = 0; i < 2; ++i) {
        d_dma_pingpong[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_dma_slab_bytes));
      }
    }
    if (max_cpu_slab_bytes > 0) {
      h_pf_stage_alloc_bytes = max_cpu_slab_bytes + 64;
      for (int i = 0; i < 2; ++i) {
        d_pf_cpu_pingpong[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_cpu_slab_bytes));
        if (any_unregistered_pf) {
          h_pf_cpu_stage[i] = kern::cpu::alloc_numa_bytes(h_pf_stage_alloc_bytes, gpu_numa_node);
          if (cudaHostRegister(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
            h_pf_stage_registered[i] = true;
          } else {
            (void)cudaGetLastError();
            kern::cpu::free_numa_bytes(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes);
            h_pf_cpu_stage[i] = nullptr;
            AXD_CU_CK(cudaMallocHost(&h_pf_cpu_stage[i], h_pf_stage_alloc_bytes));
            h_pf_stage_cuda_host[i] = true;
          }
        }
      }
    }

    bool any_attn_gate = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      if (spec.layers[l].has_attn_gate) { any_attn_gate = true; break; }
    }
    const int max_k_dim = std::max({spec.n_embd, max_q_dim, max_n_ff});
    const size_t mb = static_cast<size_t>(max_batch);
    AXD_CU_CK(cudaMalloc(&d_x, mb * spec.n_embd * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_x_norm, mb * spec.n_embd * sizeof(float)));
    q_attn_slab_bytes = 2ull * mb * max_q_dim * sizeof(float);
    AXD_CU_CK(cudaMalloc(&d_q, q_attn_slab_bytes));
    d_attn_out = d_q + mb * max_q_dim;
    AXD_CU_CK(cudaMalloc(&d_k_raw, mb * max_kv_dim * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_v_raw, mb * max_kv_dim * sizeof(float)));
    if (any_attn_gate) {
      AXD_CU_CK(cudaMalloc(&d_attn_gate, mb * max_q_dim * sizeof(float)));
    }
    AXD_CU_CK(cudaMalloc(&d_proj_tmp, mb * spec.n_embd * sizeof(float)));
    gate_up_slab_bytes = 2ull * mb * max_n_ff * sizeof(float);
    AXD_CU_CK(cudaMalloc(&d_gate_buf, gate_up_slab_bytes));
    d_up_buf = d_gate_buf + mb * max_n_ff;
    d_h_buf = d_gate_buf;  // Alias in-place inside `k_glu_activate` (saves 42 MiB VRAM at mb=512!)
    const size_t msr = static_cast<size_t>(max_spec_rows);
    if (max_n_cpu > 0) {
      AXD_CU_CK(cudaMalloc(&d_gate_router_act, msr * max_n_cpu * sizeof(float)));
      AXD_CU_CK(cudaHostAlloc(&h_gate_act_pin, msr * max_n_cpu * sizeof(float),
                              cudaHostAllocMapped));
      AXD_CU_CK(cudaHostGetDevicePointer(&d_gate_act_mapped, h_gate_act_pin, 0));
    }
    if (max_n_cpu == 0 && max_dma_slab_bytes == 0) {
      // Zero-offload Full-VRAM path: `d_proj_tmp` (Attention) and `d_ffn_accum` (FFN) have strictly disjoint lifetimes
      // on `compute_stream` -> share buffer (saves 84-104 MiB VRAM at max_batch=4096!).
      d_ffn_accum = d_proj_tmp;
      ffn_accum_aliased = true;
    } else {
      AXD_CU_CK(cudaMalloc(&d_ffn_accum, mb * spec.n_embd * sizeof(float)));
      ffn_accum_aliased = false;
    }
    AXD_CU_CK(cudaMalloc(&d_logits, msr * spec.n_vocab * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_argmax, msr * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_argmax_pval,
                         msr * kern::gpu::kFastArgmaxChunks * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_argmax_pidx,
                         msr * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_top20_s1_val,
                         msr * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_top20_s1_idx,
                         msr * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_top20_s1_lse,
                         msr * kern::gpu::kTopK20Chunks * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_top20_val, msr * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_top20_idx, msr * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_top20_lse, msr * sizeof(float)));
    AXD_CU_CK(cudaMallocHost(&h_top20_val_pin, msr * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMallocHost(&h_top20_idx_pin, msr * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_top20_lse_pin, msr * sizeof(float)));

    if (spec.ple_dim > 0) {
      const size_t packed_ple = static_cast<size_t>(spec.n_layer) * static_cast<size_t>(spec.ple_dim);
      AXD_CU_CK(cudaMalloc(&d_ple_all, mb * packed_ple * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_ple_gate, mb * static_cast<size_t>(spec.ple_dim) * sizeof(float)));
      if (!h_ple_table.empty()) {
        AXD_CU_CK(cudaMalloc(&d_ple_tok, mb * packed_ple * sizeof(float)));
        h_ple_tok_stage.resize(mb * packed_ple, 0.0f);
      }
    }

    if (cfg.lora != nullptr && !cfg.lora->empty()) {
      auto upload_lora_vec = [&](const std::vector<model::LoraLinearAdapter>& src) {
        std::vector<GpuLoraPair> out;
        out.reserve(src.size());
        for (const auto& ad : src) {
          if (ad.rank <= 0 || ad.in_dim <= 0 || ad.out_dim <= 0) continue;
          GpuLoraPair gp;
          gp.rank = ad.rank;
          gp.in_dim = ad.in_dim;
          gp.out_dim = ad.out_dim;
          gp.scale = ad.scale;
          gp.d_a = upload_fp32_vec(ad.a_f32);
          gp.d_b = upload_fp32_vec(ad.b_f32);
          max_lora_rank = std::max(max_lora_rank, ad.rank);
          out.push_back(gp);
        }
        return out;
      };
      gpu_lora_output_head = upload_lora_vec(cfg.lora->output_head);
      gpu_lora_ple_model_proj = upload_lora_vec(cfg.lora->ple_model_proj);
      gpu_lora_layers.resize(static_cast<size_t>(spec.n_layer));
      for (int l = 0; l < spec.n_layer && static_cast<size_t>(l) < cfg.lora->layers.size(); ++l) {
        const auto& sl = cfg.lora->layers[static_cast<size_t>(l)];
        auto& dl = gpu_lora_layers[static_cast<size_t>(l)];
        if ((!sl.ffn_gate.empty() || !sl.ffn_up.empty() || !sl.ffn_down.empty()) &&
            layers[l].n_vram != spec.layers[l].n_ff) {
          vx::fail("HybridDenseEngine: runtime FFN LoRA on layer {} requires full-VRAM FFN residency (n_vram={} != n_ff={})",
                   l, layers[l].n_vram, spec.layers[l].n_ff);
        }
        dl.wq = upload_lora_vec(sl.wq);
        dl.wk = upload_lora_vec(sl.wk);
        dl.wv = upload_lora_vec(sl.wv);
        dl.wgate = upload_lora_vec(sl.wgate);
        dl.wo = upload_lora_vec(sl.wo);
        dl.ffn_gate = upload_lora_vec(sl.ffn_gate);
        dl.ffn_up = upload_lora_vec(sl.ffn_up);
        dl.ffn_down = upload_lora_vec(sl.ffn_down);
        dl.ple_inp_gate = upload_lora_vec(sl.ple_inp_gate);
        dl.ple_proj = upload_lora_vec(sl.ple_proj);
      }
      if (max_lora_rank > 0) {
        AXD_CU_CK(cudaMalloc(&d_lora_tmp, mb * static_cast<size_t>(max_lora_rank) * sizeof(float)));
      }
    }

    {
      std::vector<LayerKvCommitDesc> h_kvd(static_cast<size_t>(spec.n_layer));
      std::vector<kern::gpu::LayerKvPtrs> h_glob_ptrs;
      std::vector<kern::gpu::LayerKvPtrs> h_swa_ptrs;
      for (int l = 0; l < spec.n_layer; ++l) {
        h_kvd[static_cast<size_t>(l)].d_k = layers[l].d_k_cache;
        h_kvd[static_cast<size_t>(l)].d_v = layers[l].d_v_cache;
        h_kvd[static_cast<size_t>(l)].d_ks = layers[l].d_k_scale;
        h_kvd[static_cast<size_t>(l)].d_vs = layers[l].d_v_scale;
        h_kvd[static_cast<size_t>(l)].kv_dim = spec.layers[l].kv_dim();
        h_kvd[static_cast<size_t>(l)].n_head_kv = spec.layers[l].n_head_kv;
        h_kvd[static_cast<size_t>(l)].swa_ring_cap = layers[l].swa_ring_cap;
        h_kvd[static_cast<size_t>(l)].is_sliding = layers[l].use_swa_ring ? 1 : 0;
        h_kvd[static_cast<size_t>(l)].owns_kv = layers[l].owns_kv_cache ? 1 : 0;
        if (layers[l].owns_kv_cache) {
          kern::gpu::LayerKvPtrs kp;
          kp.k_cache = layers[l].d_k_cache;
          kp.v_cache = layers[l].d_v_cache;
          kp.k_scale = layers[l].d_k_scale;
          kp.v_scale = layers[l].d_v_scale;
          kp.kv_dim = spec.layers[l].kv_dim();
          kp.n_head_kv = spec.layers[l].n_head_kv;
          if (layers[l].use_swa_ring) {
            h_swa_ptrs.push_back(kp);
            max_swa_kv_dim = std::max(max_swa_kv_dim, kp.kv_dim);
          } else {
            h_glob_ptrs.push_back(kp);
            max_glob_kv_dim = std::max(max_glob_kv_dim, kp.kv_dim);
          }
        }
      }
      AXD_CU_CK(cudaMalloc(&d_kv_commit_descs, h_kvd.size() * sizeof(LayerKvCommitDesc)));
      AXD_CU_CK(cudaMemcpy(d_kv_commit_descs, h_kvd.data(),
                           h_kvd.size() * sizeof(LayerKvCommitDesc), cudaMemcpyHostToDevice));
      n_glob_kv_layers = static_cast<int>(h_glob_ptrs.size());
      if (n_glob_kv_layers > 0) {
        AXD_CU_CK(cudaMalloc(&d_glob_kv_ptrs, h_glob_ptrs.size() * sizeof(kern::gpu::LayerKvPtrs)));
        AXD_CU_CK(cudaMemcpy(d_glob_kv_ptrs, h_glob_ptrs.data(),
                             h_glob_ptrs.size() * sizeof(kern::gpu::LayerKvPtrs), cudaMemcpyHostToDevice));
      }
      n_swa_kv_layers = static_cast<int>(h_swa_ptrs.size());
      if (n_swa_kv_layers > 0) {
        AXD_CU_CK(cudaMalloc(&d_swa_kv_ptrs, h_swa_ptrs.size() * sizeof(kern::gpu::LayerKvPtrs)));
        AXD_CU_CK(cudaMemcpy(d_swa_kv_ptrs, h_swa_ptrs.data(),
                             h_swa_ptrs.size() * sizeof(kern::gpu::LayerKvPtrs), cudaMemcpyHostToDevice));
      }
    }
    if (use_paged_kv) {
      kv_pool = std::make_unique<KvPagePool>(
          num_slots, total_kv_pages, max_pages_per_slot, (n_swa_kv_layers > 0), num_swa_snaps, max_swa_win, swa_snap_cap);
      slot_max_seq_since_reset.assign(static_cast<size_t>(num_slots), 0);
      AXD_CU_CK(cudaMalloc(&d_page_table,
                           static_cast<size_t>(num_slots) * static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t)));
      const size_t req_meta_rows = std::max(mb, msr);
      AXD_CU_CK(cudaMalloc(&d_row_req_slots, req_meta_rows * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_row_seg_start, req_meta_rows * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_row_seg_len, req_meta_rows * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_slot_prefix_lens, static_cast<size_t>(num_slots) * sizeof(int32_t)));
      max_kv_copy_pairs = std::max({max_spec_rows * 2, std::max(uniform_swa_ring_cap, swa_snap_cap) + 64, 512});
      AXD_CU_CK(cudaMalloc(&d_kv_copy_pairs, static_cast<size_t>(max_kv_copy_pairs) * sizeof(int2)));
      AXD_CU_CK(cudaMallocHost(&h_batched_meta_pin, sizeof(BatchedDecodeStepMeta)));
      AXD_CU_CK(cudaMalloc(&d_batched_meta, sizeof(BatchedDecodeStepMeta)));
      AXD_CU_CK(cudaMallocHost(&h_gather_idx_pin, kMaxBatchedSlots * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_gather_idx, kMaxBatchedSlots * sizeof(int32_t)));
    }
    AXD_CU_CK(cudaMalloc(&d_positions, mb * sizeof(int32_t)));
    if (d_token_embd_table != nullptr) {
      AXD_CU_CK(cudaMalloc(&d_prefill_tokens, mb * sizeof(int32_t)));
    }
    AXD_CU_CK(cudaMalloc(&d_slots_swa, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_slots_glob, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_tree_mask, msr * sizeof(uint32_t)));
    if (max_head_dim == 128 || max_head_dim == 256 || max_head_dim == 512) {
      max_splitkv_slots = 2048;
      if (cudaMalloc(&d_splitkv_out, static_cast<size_t>(max_splitkv_slots) * max_head_dim * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_splitkv_ml, static_cast<size_t>(max_splitkv_slots) * sizeof(float2)) == cudaSuccess) {
        // Ready for long-context Split-KV FlashDecoding (<= 4 MiB scratch).
      } else {
        (void)cudaGetLastError();
        if (d_splitkv_out) { (void)cudaFree(d_splitkv_out); d_splitkv_out = nullptr; }
        if (d_splitkv_ml) { (void)cudaFree(d_splitkv_ml); d_splitkv_ml = nullptr; }
        max_splitkv_slots = 0;
      }
    }
    if (spec.family == model::Family::Gemma4) {
      AXD_CU_CK(cudaMalloc(&d_vision_block_id, mb * sizeof(int32_t)));
      h_vision_block_id.resize(mb, -1);
    }

    if (any_iq_weights) {
      // Pre-upload IQ LUT symbols to device BEFORE any CUDA Graph capture can start.
      if (!kern::gpu::ggml_gpu::ensure_ggml_tables_uploaded(cfg.device)) {
        vx::fail("HybridDenseEngine: failed to upload GGML IQ lookup tables to device {}", cfg.device);
      }
    }

    bool any_vtq_layer = is_vtq_type(head_type);
    for (const auto& rt : layers) {
      if (is_vtq_type(rt.wq_type) || is_vtq_type(rt.wk_type) || is_vtq_type(rt.wv_type) ||
          is_vtq_type(rt.wgate_type) || is_vtq_type(rt.wo_type) ||
          is_vtq_type(rt.ffn_gate_type) || is_vtq_type(rt.ffn_up_type) || is_vtq_type(rt.ffn_down_type)) {
        any_vtq_layer = true;
        break;
      }
    }

    use_wmma_fp16 = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                    (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16() ||
                     any_vtq_or_bfp_weights || any_ggml_std_weights);
    const int max_nb128 = (max_k_dim + 127) / 128;
    if ((any_fitq_weights || any_vtq_layer) && !skip_int8_xq_for_sp()) {
      AXD_CU_CK(cudaMalloc(&d_xq, mb * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    }
    if (cfg.exact_fp32_fitq) {
      AXD_CU_CK(cudaMalloc(&d_x_rot, mb * max_nb128 * 128 * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_x_sum, mb * max_nb128 * sizeof(float)));
    }
    if (use_wmma_fp16) {
      AXD_CU_CK(cudaMalloc(&d_x_rot_f16, mb * max_nb128 * 128 * sizeof(__half)));
      if (max_n_ff > 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
          const bool pure_nvfp4_w4a4 = (!any_fitq_weights) && (!any_vtq_layer) && (!any_ggml_std_weights) &&
                                       kern::gpu::device_supports_sm120a_fp4(compute_stream) &&
                                       (kern::gpu::bxd_w4a4_mode() != 0);
          const size_t full_b = static_cast<size_t>(max_n_ff) * spec.n_embd * sizeof(__half);
          const size_t w4a4_need = kern::nvfp4_w4a4::required_act_scratch_bytes(max_batch, max_k_dim, true);
          const size_t want_b = pure_nvfp4_w4a4
                                    ? std::max<size_t>(w4a4_need, 32ull << 20)
                                    : ((max_batch >= 1024) ? full_b : std::min<size_t>(full_b, 160ull << 20));
          const uint64_t post_reserve =
              std::max<uint64_t>(plan.drafter_vram_bytes + plan.opts.vision_vram_bytes, cfg.reserved_vram_after_engine) +
              (plan.drafter_vram_bytes > 0 ? (96ull << 20) : 0ull) +
              (plan.hw.is_wddm ? plan.opts.wddm_margin_bytes : (96ull << 20));
          uint64_t avail_for_scratch = (free_b > post_reserve) ? (free_b - post_reserve) : 0ull;
          if (plan.hw.is_unified) {
            const uint64_t unified_spare =
                (spare_vram > max_batch_delta_vram + (128ull << 20))
                    ? (spare_vram - max_batch_delta_vram - (128ull << 20))
                    : 0ull;
            // Strictly respect the planner's unified-memory budget (which accounts for host_embd + OS headroom + page cache).
            avail_for_scratch = unified_spare;
          } else if (plan.hw.is_wddm) {
            const uint64_t plan_spare_after_mb =
                (spare_vram > max_batch_delta_vram) ? (spare_vram - max_batch_delta_vram) : 0ull;
            const uint64_t wddm_cap =
                (plan_spare_after_mb > (64ull << 20)) ? (plan_spare_after_mb - (64ull << 20)) : 0ull;
            avail_for_scratch = std::min(avail_for_scratch, wddm_cap);
          }
          size_t alloc_b = 0;
          if (avail_for_scratch >= want_b) {
            alloc_b = want_b;
          } else if (pure_nvfp4_w4a4 && avail_for_scratch >= w4a4_need) {
            alloc_b = w4a4_need;
          } else if (!pure_nvfp4_w4a4 && avail_for_scratch >= (32ull << 20)) {
            alloc_b = static_cast<size_t>(avail_for_scratch & ~((1ull << 20) - 1));
          }
          if (alloc_b > 0) {
            if (cudaMalloc(&d_w_full_f16, alloc_b) == cudaSuccess) {
              w_full_f16_bytes = alloc_b;
            } else {
              (void)cudaGetLastError();
              d_w_full_f16 = nullptr;
              w_full_f16_bytes = 0;
            }
          }
        }
      }
    }

    AXD_CU_CK(cudaHostAlloc(&h_x_pin, msr * spec.n_embd * sizeof(float),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_x_pin_mapped, h_x_pin, 0));
    AXD_CU_CK(cudaHostAlloc(&h_y_cpu_mapped, msr * spec.n_embd * sizeof(float),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_y_cpu_mapped, h_y_cpu_mapped, 0));
    h_embd_stage.resize(mb * spec.n_embd);

    AXD_CU_CK(cudaMallocHost(&h_embd_stage_pin, msr * spec.n_embd * sizeof(float)));
    AXD_CU_CK(cudaMallocHost(&h_argmax_pin, msr * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_step_meta_pin, sizeof(DecodeStepMeta)));
    AXD_CU_CK(cudaMalloc(&d_step_meta, sizeof(DecodeStepMeta)));
    AXD_CU_CK(cudaMallocHost(&h_specinfer_pin, sizeof(GpuSpecInferStageBuf)));
    AXD_CU_CK(cudaMalloc(&d_specinfer_buf, sizeof(GpuSpecInferStageBuf)));
    const bool gpu_embd_ok =
        ((is_vtq_type(embd_type) && (spec.n_embd % 128 == 0)) ||
         (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) && (spec.n_embd % 64 == 0))) &&
        embd_rb > 0;
    if (gpu_embd_ok) {
      const size_t raw_stage_b = mb * embd_rb;
      AXD_CU_CK(cudaMallocHost(&h_embd_raw_pin, raw_stage_b));
      AXD_CU_CK(cudaMalloc(&d_embd_raw_stage, raw_stage_b + 64));
    }
    if (env_flag_on("BXD_DISABLE_CUDA_GRAPH", "VXD_DISABLE_CUDA_GRAPH")) {
      cuda_graph_disabled = true;
    }
  }

  void clear_decode_graphs() {
    for (auto& g : decode_graphs) {
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
    }
    decode_graphs.clear();
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(cfg.device);
    if (compute_stream) (void)cudaStreamSynchronize(compute_stream);
    if (dma_stream) (void)cudaStreamSynchronize(dma_stream);
    kern::gpu::sync_prefill_overlap_stream(cfg.device);
    clear_decode_graphs();
    if (cpu_pool) {
      cpu_pool->wait();
      cpu_pool.reset();
    }
    auto cf = [](auto*& p) {
      if (p) {
        (void)cudaFree(p);
        p = nullptr;
      }
    };
    auto chf = [](auto*& p) {
      if (p) {
        (void)cudaFreeHost(p);
        p = nullptr;
      }
    };
    auto cev = [](cudaEvent_t& ev) {
      if (ev) {
        (void)cudaEventDestroy(ev);
        ev = nullptr;
      }
    };
    auto cst = [](cudaStream_t& st) {
      if (st) {
        (void)cudaStreamDestroy(st);
        st = nullptr;
      }
    };

    for (auto& rt : layers) {
      cf(rt.d_attn_norm); cf(rt.d_q_norm); cf(rt.d_k_norm);
      cf(rt.d_post_attn_norm); cf(rt.d_ffn_norm); cf(rt.d_post_ffn_norm);
      cf(rt.d_layer_scalar); cf(rt.d_bq); cf(rt.d_bk); cf(rt.d_bv);
      cf(rt.d_qkvg); cf(rt.d_wq); cf(rt.d_wk); cf(rt.d_wv); cf(rt.d_wgate); cf(rt.d_wo);
      if (rt.owns_kv_cache) {
        cf(rt.d_k_cache); cf(rt.d_v_cache); cf(rt.d_k_scale); cf(rt.d_v_scale);
      } else {
        rt.d_k_cache = nullptr; rt.d_v_cache = nullptr; rt.d_k_scale = nullptr; rt.d_v_scale = nullptr;
      }
      cf(rt.d_ple_inp_gate); cf(rt.d_ple_proj); cf(rt.d_ple_post_norm);
      cf(rt.d_gate_up_vram); cf(rt.d_gate_vram); cf(rt.d_up_vram); cf(rt.d_down_vram);
      cf(rt.d_gate_cpu_router);
      if (rt.h_dma_cuda_host) {
        chf(rt.h_dma_slab);
      } else {
        if (rt.h_dma_registered && rt.h_dma_slab) (void)cudaHostUnregister(rt.h_dma_slab);
        if (rt.h_dma_slab) kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
        rt.h_dma_slab = nullptr;
      }
      if (rt.h_pf_cuda_host) {
        chf(rt.h_pf_fitq_slab);
      } else {
        if (rt.h_pf_registered && rt.h_pf_fitq_slab) (void)cudaHostUnregister(rt.h_pf_fitq_slab);
        if (rt.h_pf_fitq_slab) kern::cpu::free_numa_bytes(rt.h_pf_fitq_slab, rt.h_pf_alloc_bytes);
        rt.h_pf_fitq_slab = nullptr;
      }
      for (auto& na : rt.numa_allocs) {
        if (na.cuda_registered && na.ptr) (void)cudaHostUnregister(na.ptr);
        if (na.ptr) kern::cpu::free_numa_bytes(na.ptr, na.bytes);
        na.ptr = nullptr;
      }
      rt.numa_allocs.clear();
    }
    layers.clear();
    cf(d_output_norm); cf(d_rope_freqs); rope_freqs_len = 0; cf(d_output_head);
    for (int i = 0; i < 2; ++i) {
      cf(d_dma_pingpong[i]);
      cf(d_pf_cpu_pingpong[i]);
      if (h_pf_stage_cuda_host[i]) {
        chf(h_pf_cpu_stage[i]);
      } else {
        if (h_pf_stage_registered[i] && h_pf_cpu_stage[i]) (void)cudaHostUnregister(h_pf_cpu_stage[i]);
        if (h_pf_cpu_stage[i]) kern::cpu::free_numa_bytes(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes);
        h_pf_cpu_stage[i] = nullptr;
      }
      cev(ev_dma_ready[i]);
      cev(ev_dma_consumed[i]);
      cev(ev_pf_cpu_ready[i]);
      cev(ev_pf_cpu_consumed[i]);
    }
    cev(ev_x_ready);
    cev(ev_embd_raw_copied);
    embd_raw_pending = false;
    cf(d_x); cf(d_x_norm); cf(d_q); d_attn_out = nullptr;
    cf(d_k_raw); cf(d_v_raw); cf(d_attn_gate);
    cf(d_proj_tmp); cf(d_gate_buf); d_up_buf = nullptr; d_h_buf = nullptr;
    cf(d_gate_router_act);
    if (ffn_accum_aliased) {
      d_ffn_accum = nullptr;
      ffn_accum_aliased = false;
    } else {
      cf(d_ffn_accum);
    }
    cf(d_logits); cf(d_argmax);
    cf(d_argmax_pval); cf(d_argmax_pidx);
    cf(d_top20_s1_val); cf(d_top20_s1_idx); cf(d_top20_s1_lse);
    cf(d_top20_val); cf(d_top20_idx); cf(d_top20_lse);
    chf(h_top20_val_pin); chf(h_top20_idx_pin); chf(h_top20_lse_pin);
    cf(d_kv_commit_descs);
    cf(d_glob_kv_ptrs); cf(d_swa_kv_ptrs); cf(d_kv_copy_pairs);
    cf(d_page_table); cf(d_row_req_slots); cf(d_row_seg_start); cf(d_row_seg_len); cf(d_slot_prefix_lens);
    cf(d_ple_model_proj); cf(d_ple_proj_norm); cf(d_ple_all); cf(d_ple_tok); cf(d_ple_gate);
    auto free_lora_list = [&](std::vector<GpuLoraPair>& lst) {
      for (auto& gp : lst) {
        cf(gp.d_a);
        cf(gp.d_b);
      }
      lst.clear();
    };
    free_lora_list(gpu_lora_output_head);
    free_lora_list(gpu_lora_ple_model_proj);
    for (auto& gl : gpu_lora_layers) {
      free_lora_list(gl.wq); free_lora_list(gl.wk); free_lora_list(gl.wv); free_lora_list(gl.wgate);
      free_lora_list(gl.wo); free_lora_list(gl.ffn_gate); free_lora_list(gl.ffn_up); free_lora_list(gl.ffn_down);
      free_lora_list(gl.ple_inp_gate); free_lora_list(gl.ple_proj);
    }
    gpu_lora_layers.clear();
    cf(d_lora_tmp);
    cf(d_positions); cf(d_prefill_tokens); cf(d_slots_swa); cf(d_slots_glob); cf(d_tree_mask);
    if (token_embd_device_alloc) {
      cf(d_token_embd_table);
      token_embd_device_alloc = false;
    } else {
      if (token_embd_host_registered && !h_token_embd.empty()) {
        (void)cudaHostUnregister(h_token_embd.data());
      }
      token_embd_host_registered = false;
      d_token_embd_table = nullptr;
    }
    cf(d_splitkv_out); cf(d_splitkv_ml); max_splitkv_slots = 0;
    cf(d_vision_block_id); h_vision_block_id.clear();
    cf(d_xq); cf(d_x_rot); cf(d_x_sum); cf(d_x_rot_f16); cf(d_w_full_f16);
    cf(d_tap_bf16); d_tap_alloc_bytes = 0;
    cf(d_embd_raw_stage);
    cf(d_step_meta);
    cf(d_batched_meta);
    cf(d_specinfer_buf);
    cf(d_gather_idx);
    chf(h_embd_raw_pin);
    chf(h_embd_stage_pin);
    chf(h_argmax_pin);
    chf(h_step_meta_pin);
    chf(h_batched_meta_pin);
    chf(h_specinfer_pin);
    chf(h_gather_idx_pin);
    chf(h_x_pin); d_x_pin_mapped = nullptr;
    chf(h_gate_act_pin); d_gate_act_mapped = nullptr;
    chf(h_y_cpu_mapped); d_y_cpu_mapped = nullptr;
    cev(pf_ev0);
    cev(pf_ev1);
    cst(compute_stream);
    cst(dma_stream);
  }

  ~Impl() {
    if (compute_stream) (void)cudaStreamSynchronize(compute_stream);
    if (dec_prof_enabled && dec_prof_steps > 0) {
      const char* names[15] = {
          "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
          "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
          "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin", "SwiGLU+Rot",
          "Down_Lin", "LMHead_Lin", "Argmax/Top20"};
      double sum_ms = 0.0;
      for (int i = 0; i < 15; ++i) sum_ms += dec_prof_ms[i];
      std::fprintf(stderr, "[DEC-PROF] steps=%d last_M=%d avg=%.3f ms/step (sum=%.1f ms):\n",
                   dec_prof_steps, dec_prof_last_m, sum_ms / dec_prof_steps, sum_ms);
      for (int i = 0; i < 15; ++i) {
        std::fprintf(stderr, "  %-15s %7.3f ms/step (%5.1f%%)\n", names[i],
                     dec_prof_ms[i] / dec_prof_steps,
                     sum_ms > 0.0 ? (100.0 * dec_prof_ms[i] / sum_ms) : 0.0);
      }
    }
    cleanup();
  }

  bool has_token_embd_lora() const {
    return cfg.lora != nullptr && !cfg.lora->token_embd.empty();
  }

  void apply_gpu_lora_list(const std::vector<GpuLoraPair>& lst,
                           const float* d_in, int ldx, int M,
                           float* d_out, int ldy) {
    if (lst.empty() || !d_lora_tmp) return;
    for (const auto& gp : lst) {
      kern::gpu::launch_lora_sidecar(
          compute_stream, d_in, ldx, gp.d_a, gp.d_b,
          M, gp.in_dim, gp.out_dim, gp.rank, gp.scale,
          d_lora_tmp, d_out, ldy);
    }
  }

  void sync_page_table_h2d_if_dirty() {
    if (!use_paged_kv || !kv_pool || !d_page_table) return;
    if (!kv_pool->page_table_dirty()) return;
    kv_pool->export_flat_page_table(h_page_table_flat, max_pages_per_slot);
    AXD_CU_CK(cudaMemcpyAsync(d_page_table, h_page_table_flat.data(),
                              h_page_table_flat.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice, compute_stream));
    kv_pool->clear_page_table_dirty();
  }

  void execute_kv_pair_copies(bool is_swa, std::span<const int2> pairs) {
    if (pairs.empty() || !d_kv_copy_pairs) return;
    const kern::gpu::LayerKvPtrs* d_ptrs = is_swa ? d_swa_kv_ptrs : d_glob_kv_ptrs;
    const int n_ly = is_swa ? n_swa_kv_layers : n_glob_kv_layers;
    const int max_dim = is_swa ? max_swa_kv_dim : max_glob_kv_dim;
    if (!d_ptrs || n_ly <= 0 || max_dim <= 0) return;
    const size_t total = pairs.size();
    for (size_t off = 0; off < total; off += static_cast<size_t>(max_kv_copy_pairs)) {
      const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_kv_copy_pairs), total - off));
      AXD_CU_CK(cudaMemcpyAsync(d_kv_copy_pairs, pairs.data() + off,
                                static_cast<size_t>(chunk) * sizeof(int2),
                                cudaMemcpyHostToDevice, compute_stream));
      kern::gpu::launch_copy_kv_pairs_all_layers(
          kv_mode, compute_stream, d_ptrs, n_ly, max_dim, d_kv_copy_pairs, chunk);
    }
  }

  void execute_cow_page_ops(std::span<const KvPageCopyOp> ops) {
    if (ops.empty() || n_glob_kv_layers <= 0) return;
    std::vector<int2> pairs;
    pairs.reserve(ops.size() * kKvPageTokens);
    for (const auto& op : ops) {
      if (op.src_page < 0 || op.dst_page < 0 || op.src_page == op.dst_page || op.num_tokens <= 0) continue;
      const int cnt = std::min(op.num_tokens, kKvPageTokens);
      for (int i = 0; i < cnt; ++i) {
        pairs.push_back(make_int2(op.src_page * kKvPageTokens + i, op.dst_page * kKvPageTokens + i));
      }
    }
    execute_kv_pair_copies(/*is_swa=*/false, pairs);
  }

  bool can_gpu_gather_nvfp4_embd() const {
    return !has_token_embd_lora() &&
           d_token_embd_table != nullptr &&
           vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) &&
           (spec.n_embd % 64 == 0);
  }

  bool can_gpu_dequant_vtq_embd() const {
    return !has_token_embd_lora() &&
           ((is_vtq_type(embd_type) && (spec.n_embd % 128 == 0)) ||
            (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) && (spec.n_embd % 64 == 0))) &&
           h_embd_raw_pin != nullptr && d_embd_raw_stage != nullptr;
  }

  void stage_embeddings_h2d_only(const int32_t* tokens, int M, bool use_step_meta_tokens, bool& out_gpu_vtq_deq) {
    if (can_gpu_gather_nvfp4_embd() && (use_step_meta_tokens || d_prefill_tokens != nullptr)) {
      for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
      }
      if (!use_step_meta_tokens) {
        AXD_CU_CK(cudaMemcpyAsync(d_prefill_tokens, tokens, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      out_gpu_vtq_deq = true;
      return;
    }
    if (embd_raw_pending && ev_embd_raw_copied) {
      host_spin_wait_event(ev_embd_raw_copied);
      embd_raw_pending = false;
    }
    out_gpu_vtq_deq = can_gpu_dequant_vtq_embd();
    if (out_gpu_vtq_deq) {
      for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
        std::memcpy(h_embd_raw_pin + static_cast<size_t>(m) * embd_rb,
                    h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                    embd_rb);
      }
      AXD_CU_CK(cudaMemcpyAsync(d_embd_raw_stage, h_embd_raw_pin,
                                static_cast<size_t>(M) * embd_rb,
                                cudaMemcpyHostToDevice, compute_stream));
      AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
      embd_raw_pending = true;
      return;
    }
    const bool use_pinned = (M <= max_spec_rows && h_embd_stage_pin != nullptr);
    float* dst_base = use_pinned ? h_embd_stage_pin : h_embd_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
      float* dst = dst_base + static_cast<size_t>(m) * spec.n_embd;
      vx::quant::dequant_row_scaled(embd_type, h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                                    spec.n_embd, embd_scale2, dst);
      if (has_token_embd_lora()) {
        model::apply_lora_token_embd_cpu(cfg.lora->token_embd, tid, dst);
      }
      if (!spec.has_embed_norm && spec.embd_scale != 1.0f) {
        for (int i = 0; i < spec.n_embd; ++i) dst[i] *= spec.embd_scale;
      }
    }
    AXD_CU_CK(cudaMemcpyAsync(d_x, dst_base,
                              static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                              cudaMemcpyHostToDevice, compute_stream));
    if (use_pinned) {
      AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
      embd_raw_pending = true;
    }
  }

  void run_embedding_gpu_ops(int M, bool gpu_vtq_deq, const int32_t* d_gather_toks = nullptr) {
    if (gpu_vtq_deq && d_gather_toks != nullptr && can_gpu_gather_nvfp4_embd()) {
      (void)kern::nvfp4_gpu::launch_gather_dequant_nvfp4_embd_f32(
          compute_stream, d_token_embd_table, spec.n_vocab, d_gather_toks, M, spec.n_embd,
          embd_scale2, spec.embd_scale, spec.has_embed_norm, spec.rms_eps, d_x);
      return;
    }
    if (gpu_vtq_deq) {
      const float pre_sc = spec.has_embed_norm ? 1.0f : spec.embd_scale;
      if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type))) {
        (void)kern::nvfp4_gpu::launch_dequant_nvfp4_rows_f32(
            compute_stream, d_embd_raw_stage, M, spec.n_embd, embd_scale2, pre_sc, d_x);
      } else {
        (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(
            compute_stream, embd_type, d_embd_raw_stage, M, spec.n_embd, pre_sc, d_x);
      }
    }
    if (spec.has_embed_norm) {
      // MuseGlimmerTextNormedEmbedding: weightless RMSNorm on input embeddings (`eps = rms_eps`), then optional `embd_scale`.
      const float sc_val = spec.embd_scale;
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
          d_x, spec.n_embd, nullptr, spec.n_embd, spec.rms_eps, /*add_unit_offset=*/false,
          d_x, spec.n_embd);
      if (sc_val != 1.0f) {
        const int tot = M * spec.n_embd;
        k_scale_f32_inplace<<<(tot + 255) / 256, 256, 0, compute_stream>>>(d_x, tot, sc_val);
      }
    }
  }

  bool need_wmma_f16_rot(int /*M*/) const {
    return use_wmma_fp16;
  }

  bool skip_int8_xq_for_sp() const {
    const bool fitq_uses_wmma = cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16();
    return use_wmma_fp16 && !cfg.exact_fp32_fitq && !any_non_sp_gpu_slice && (!any_fitq_weights || fitq_uses_wmma);
  }

  void quant_fitq_act(const float* d_in, int ld, int M, int K, bool force_need_xq = false, bool vtq_r64 = false) {
    const bool f16_rot = need_wmma_f16_rot(M);
    const bool fitq_uses_wmma = cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16();
    const bool skip_i8_act = (!force_need_xq && skip_int8_xq_for_sp()) ||
                             (!vtq_r64 && fitq_uses_wmma && f16_rot && (M >= 64) && ((spec.n_embd & 15) == 0) &&
                              ((max_q_dim & 15) == 0) && ((max_kv_dim & 15) == 0) &&
                              ((max_n_ff & 15) == 0) && ((spec.n_vocab & 15) == 0));
    kern::gpu::launch_quantize_fitq_act(compute_stream, d_in, ld, M, K,
                                        skip_i8_act ? nullptr : d_xq,
                                        cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                                        cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                                        f16_rot ? d_x_rot_f16 : nullptr,
                                        vtq_r64);
  }

  void resolve_unpack_scratch(bool in_ffn_phase, void*& scratch_ptr, size_t& scratch_b) const {
    scratch_ptr = nullptr;
    scratch_b = 0;
    if (!cfg.exact_fp32_fitq && cfg.allow_imma) {
      if (d_w_full_f16 != nullptr && w_full_f16_bytes > 0) {
        scratch_ptr = d_w_full_f16;
        scratch_b = w_full_f16_bytes;
      } else {
        scratch_ptr = in_ffn_phase ? static_cast<void*>(d_q) : static_cast<void*>(d_gate_buf);
        scratch_b = in_ffn_phase ? q_attn_slab_bytes : gate_up_slab_bytes;
      }
    }
  }

  bool can_fuse_nvfp4_w4a4(uint32_t type, bool is_sp, int N, int K, int M, bool in_ffn_phase,
                           bool& two_term_out, bool is_prefill_chunk = true) const {
    two_term_out = false;
    if (cfg.exact_fp32_fitq || !cfg.allow_imma || !is_sp) return false;
    if (!vx::quant::nvfp4::is_nvfp4(static_cast<int>(type))) return false;
    if (M <= 32 || (K & 127) != 0 || (N & 7) != 0) return false;
    if (d_w_full_f16 == nullptr || w_full_f16_bytes == 0) return false;
    if (!kern::gpu::device_supports_sm120a_fp4(compute_stream)) return false;
    const int mode = kern::gpu::bxd_w4a4_mode();
    if (mode == 0) return false;
    static const int decode_1t_ffn_cfg = []() {
      if (const char* s = std::getenv("BXD_W4A4_DECODE_2T_FFN"); s && std::atoi(s) != 0) return 0;
      if (const char* s = std::getenv("BXD_W4A4_DECODE_1T_FFN"); s && *s) return (std::atoi(s) != 0) ? 2 : 0;
      if (const char* s = std::getenv("VXD_W4A4_DECODE_1T_FFN"); s && *s) return (std::atoi(s) != 0) ? 2 : 0;
      return 1;
    }();
    const bool use_1t_ffn = (decode_1t_ffn_cfg == 2) || (decode_1t_ffn_cfg == 1 && M > 64);
    two_term_out = (mode == 3) || (mode == 1 && (!in_ffn_phase || (!is_prefill_chunk && !use_1t_ffn)));
    return w_full_f16_bytes >= kern::nvfp4_w4a4::required_act_scratch_bytes(M, K, two_term_out);
  }

  void linear_gpu_segs(uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                       const float* d_in, int ld, int M, const kern::gpu::OutSeg4& out_segs,
                       bool accumulate, bool in_ffn_phase, bool fitq_sp, bool pre_cast_f16 = false,
                       bool pre_quant_nvfp4 = false, bool is_prefill_chunk = true) {
    void* scratch_ptr = nullptr;
    size_t scratch_b = 0;
    resolve_unpack_scratch(in_ffn_phase, scratch_ptr, scratch_b);
    const __half* act_f16 = need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr;
    const bool needs_raw_f16 = is_blackwell_fp_type(type) ||
                               (type == static_cast<uint32_t>(vx::GgmlType::F16)) ||
                               (kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(type) && M >= 16);
    if (needs_raw_f16 && act_f16 != nullptr && !cfg.exact_fp32_fitq && cfg.allow_imma &&
        !pre_cast_f16 && !pre_quant_nvfp4) {
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(compute_stream, d_in, ld, M, K, d_x_rot_f16);
    }
    static const int decode_1t_ffn_cfg = []() {
      if (const char* s = std::getenv("BXD_W4A4_DECODE_2T_FFN"); s && std::atoi(s) != 0) return 0;
      if (const char* s = std::getenv("BXD_W4A4_DECODE_1T_FFN"); s && *s) return (std::atoi(s) != 0) ? 2 : 0;
      if (const char* s = std::getenv("VXD_W4A4_DECODE_1T_FFN"); s && *s) return (std::atoi(s) != 0) ? 2 : 0;
      return 1;
    }();
    const bool use_1t_ffn = (decode_1t_ffn_cfg == 2) || (decode_1t_ffn_cfg == 1 && M > 64);
    kern::gpu::launch_dense_linear_segs_cuda(
        compute_stream, type, d_w, rb, N, K,
        d_in, ld, d_xq, d_x_rot, d_x_sum, M, out_segs,
        accumulate, cfg.exact_fp32_fitq, cfg.allow_imma,
        act_f16,
        cfg.force_wmma_fp16, scratch_ptr, scratch_b, fitq_sp,
        /*prefer_two_term=*/((!is_prefill_chunk) && (!in_ffn_phase || !use_1t_ffn)) || (!in_ffn_phase), pre_quant_nvfp4);
  }

  void linear_gpu(uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                  const float* d_in, int ld, int M, float* d_out, int ldy, bool accumulate,
                  bool in_ffn_phase = false, bool fitq_sp = false, float out_scale = 1.0f,
                  bool pre_cast_f16 = false, bool pre_quant_nvfp4 = false, bool is_prefill_chunk = true) {
    linear_gpu_segs(type, d_w, rb, N, K, d_in, ld, M, kern::gpu::OutSeg4::single(d_out, N, ldy, out_scale),
                    accumulate, in_ffn_phase, fitq_sp, pre_cast_f16, pre_quant_nvfp4, is_prefill_chunk);
  }

  void maybe_prefetch_vtq_strip0(uint32_t type, const uint8_t* d_w, int N_total, int K,
                                 int first_seg_rows, bool is_qp, bool is_prefill_chunk, int M) {
    if (!is_prefill_chunk || M < 32 || !use_wmma_fp16 || cfg.exact_fp32_fitq || !cfg.allow_imma) return;
    if (d_w_full_f16 == nullptr || w_full_f16_bytes == 0) return;
    if (is_vtq_type(type)) {
      kern::gpu::prefetch_vtq_strip0_cuda(compute_stream, type, d_w, N_total, K, first_seg_rows,
                                          d_w_full_f16, w_full_f16_bytes, is_qp);
    } else if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(type))) {
      kern::gpu::prefetch_nvfp4_strip0_cuda(compute_stream, d_w, N_total, K, first_seg_rows,
                                            d_w_full_f16, w_full_f16_bytes, is_qp);
    }
  }

  void run_gpu_ffn_vram_slice(const LayerRuntime& rt, int M, bool pre_rotated, bool is_prefill_chunk = false,
                              float* d_down_out_override = nullptr, bool down_accumulate = false,
                              bool pre_cast_f16 = false, bool pre_quant_nvfp4 = false,
                              const GpuLoraLayer* ll_lora = nullptr) {
    const bool has_gu_lora = (ll_lora != nullptr && ll_lora->has_ffn_gu());
    const bool has_dn_lora = (ll_lora != nullptr && ll_lora->has_ffn_down());
    const bool gu_fq = rt.gu_fused && is_trellis128_type(rt.ffn_gate_type);
    const bool gu_vtq = rt.gu_fused && is_vtq_type(rt.ffn_gate_type);
    const bool down_fq = is_trellis128_type(rt.ffn_down_type);
    const bool down_vtq = is_vtq_type(rt.ffn_down_type);
    bool gu_wrote_f16 = false;
    bool dn_two_term = false;
    if (rt.gu_fused) {
      if (gu_fq && !pre_rotated) {
        quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/false, gu_vtq);
      }
      bool gu_two_term = false;
      const bool use_f16_gu_nvfp4 =
          (!gu_fq) && (!has_gu_lora) && (!has_dn_lora) &&
          can_fuse_nvfp4_w4a4(rt.ffn_gate_type, rt.gu_vram_is_sp, 2 * rt.n_vram, spec.n_embd, M, true, gu_two_term, is_prefill_chunk) &&
          can_fuse_nvfp4_w4a4(rt.ffn_down_type, rt.down_vram_is_sp, spec.n_embd, rt.n_vram, M, true, dn_two_term, is_prefill_chunk);
      if (use_f16_gu_nvfp4) {
        kern::nvfp4_w4a4::OutSeg2F16 gu_f16;
        gu_f16.y[0] = reinterpret_cast<__half*>(d_gate_buf);
        gu_f16.end_row[0] = rt.n_vram;
        gu_f16.ldy[0] = rt.n_vram;
        gu_f16.scale[0] = rt.gate_scale2;
        gu_f16.y[1] = reinterpret_cast<__half*>(d_up_buf);
        gu_f16.end_row[1] = 2 * rt.n_vram;
        gu_f16.ldy[1] = rt.n_vram;
        gu_f16.scale[1] = rt.up_scale2;
        gu_f16.nseg = 2;
        gu_wrote_f16 = kern::nvfp4_w4a4::launch_nvfp4_w4a4_gemm_sm120(
            compute_stream, rt.d_gate_up_vram, 2 * rt.n_vram, spec.n_embd,
            pre_cast_f16 ? d_x_rot_f16 : nullptr, d_x_norm, spec.n_embd, M,
            gu_f16, false, d_w_full_f16, w_full_f16_bytes, gu_two_term, pre_quant_nvfp4);
      }
      if (!gu_wrote_f16) {
        kern::gpu::OutSeg4 gu_segs;
        gu_segs.y[0] = d_gate_buf;
        gu_segs.end_row[0] = rt.n_vram;
        gu_segs.ldy[0] = rt.n_vram;
        gu_segs.scale[0] = rt.gate_scale2;
        gu_segs.y[1] = d_up_buf;
        gu_segs.end_row[1] = 2 * rt.n_vram;
        gu_segs.ldy[1] = rt.n_vram;
        gu_segs.scale[1] = rt.up_scale2;
        gu_segs.nseg = 2;
        linear_gpu_segs(rt.ffn_gate_type, rt.d_gate_up_vram, rt.rb_gate, 2 * rt.n_vram, spec.n_embd,
                        d_x_norm, spec.n_embd, M, gu_segs, false, true, rt.gu_vram_is_sp,
                        pre_cast_f16, pre_quant_nvfp4, is_prefill_chunk);
      }
    } else {
      if (is_trellis128_type(rt.ffn_gate_type) && (spec.n_embd % 128 == 0)) {
        quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/!rt.gate_vram_is_sp,
                       is_vtq_type(rt.ffn_gate_type));
      }
      linear_gpu(rt.ffn_gate_type, rt.d_gate_vram, rt.rb_gate, rt.n_vram, spec.n_embd,
                 d_x_norm, spec.n_embd, M, d_gate_buf, rt.n_vram, false, true, rt.gate_vram_is_sp, rt.gate_scale2);
      if (is_trellis128_type(rt.ffn_up_type) && (spec.n_embd % 128 == 0)) {
        quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/!rt.up_vram_is_sp,
                       is_vtq_type(rt.ffn_up_type));
      }
      linear_gpu(rt.ffn_up_type, rt.d_up_vram, rt.rb_up, rt.n_vram, spec.n_embd,
                 d_x_norm, spec.n_embd, M, d_up_buf, rt.n_vram, false, true, rt.up_vram_is_sp, rt.up_scale2);
    }
    if (has_gu_lora) {
      apply_gpu_lora_list(ll_lora->ffn_gate, d_x_norm, spec.n_embd, M, d_gate_buf, rt.n_vram);
      apply_gpu_lora_list(ll_lora->ffn_up, d_x_norm, spec.n_embd, M, d_up_buf, rt.n_vram);
    }

    // Overlap Down strip-0 unpack on unpack_stream behind SwiGLU+Rot on compute_stream!
    maybe_prefetch_vtq_strip0(rt.ffn_down_type, rt.d_down_vram, spec.n_embd, rt.n_vram,
                              spec.n_embd, rt.down_vram_is_sp, is_prefill_chunk, M);

    const bool down_f16_cast = (!has_dn_lora) && can_skip_f32_nvfp4 &&
                               vx::quant::nvfp4::is_nvfp4(static_cast<int>(rt.ffn_down_type)) && rt.down_vram_is_sp &&
                               need_wmma_f16_rot(M) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((rt.n_vram & 63) == 0);
    bool down_pre_nvfp4 = false;
    if (down_fq && (rt.n_vram % 128 == 0)) {
      const bool need_xq = !skip_int8_xq_for_sp();
      kern::gpu::launch_glu_and_fitq_act(
          compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU,
          has_dn_lora ? d_h_buf : nullptr, need_xq ? d_xq : nullptr,
          cfg.exact_fp32_fitq ? d_x_rot : nullptr,
          cfg.exact_fp32_fitq ? d_x_sum : nullptr,
          need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
          down_vtq);
    } else if (gu_wrote_f16) {
      if (!kern::nvfp4_w4a4::launch_glu_quant_nvfp4_f16_sm120(
              compute_stream, reinterpret_cast<const __half*>(d_gate_buf),
              reinterpret_cast<const __half*>(d_up_buf), M, rt.n_vram, spec.act == model::ActKind::GeGLU,
              d_w_full_f16, w_full_f16_bytes, dn_two_term)) {
        vx::fail("HybridDenseEngine: launch_glu_quant_nvfp4_f16_sm120 failed after FP16 gate/up output (M={}, n_vram={})",
                 M, rt.n_vram);
      }
      down_pre_nvfp4 = true;
    } else if (!has_dn_lora &&
               can_fuse_nvfp4_w4a4(rt.ffn_down_type, rt.down_vram_is_sp, spec.n_embd, rt.n_vram, M, true, dn_two_term, is_prefill_chunk) &&
               kern::nvfp4_w4a4::launch_glu_quant_nvfp4_sm120(
                   compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU,
                   d_w_full_f16, w_full_f16_bytes, dn_two_term)) {
      down_pre_nvfp4 = true;
    } else {
      const int tot = M * rt.n_vram;
      kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, compute_stream>>>(
          d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU,
          down_f16_cast ? nullptr : d_h_buf,
          down_f16_cast ? d_x_rot_f16 : nullptr);
      if (down_fq) quant_fitq_act(d_h_buf, rt.n_vram, M, rt.n_vram, /*force_need_xq=*/false, down_vtq);
    }
    float* const down_dst = d_down_out_override ? d_down_out_override : d_ffn_accum;
    linear_gpu(rt.ffn_down_type, rt.d_down_vram, rt.rb_down_vram, spec.n_embd, rt.n_vram,
               d_h_buf, rt.n_vram, M, down_dst,
               spec.n_embd, down_accumulate, true, rt.down_vram_is_sp, rt.down_scale2,
               down_f16_cast && !down_pre_nvfp4, down_pre_nvfp4, is_prefill_chunk);
    if (has_dn_lora) {
      apply_gpu_lora_list(ll_lora->ffn_down, d_h_buf, rt.n_vram, M, down_dst, spec.n_embd);
    }
  }

  void run_gpu_ffn_slice(uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                         const uint8_t* d_gate, const uint8_t* d_up, const uint8_t* d_down,
                         size_t rb_gate, size_t rb_up, size_t rb_down, int n_slice, int M, bool accumulate,
                         bool gate_is_sp = false, bool up_is_sp = false, bool down_is_sp = false,
                         float gate_scale2 = 1.0f, float up_scale2 = 1.0f, float down_scale2 = 1.0f) {
    const bool gate_fq = is_trellis128_type(gate_type);
    const bool up_fq = is_trellis128_type(up_type);
    const bool down_fq = is_trellis128_type(down_type);
    if (gate_fq && (spec.n_embd % 128 == 0)) {
      quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd,
                     /*force_need_xq=*/!(gate_is_sp && up_is_sp), is_vtq_type(gate_type));
    }
    linear_gpu(gate_type, d_gate, rb_gate, n_slice, spec.n_embd, d_x_norm, spec.n_embd, M, d_gate_buf, n_slice, false, true, gate_is_sp, gate_scale2);
    if (up_fq && (spec.n_embd % 128 == 0) && (!gate_fq || is_vtq_type(up_type) != is_vtq_type(gate_type))) {
      quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/!up_is_sp, is_vtq_type(up_type));
    }
    linear_gpu(up_type, d_up, rb_up, n_slice, spec.n_embd, d_x_norm, spec.n_embd, M, d_up_buf, n_slice, false, true, up_is_sp, up_scale2);

    const int tot = M * n_slice;
    kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, compute_stream>>>(
        d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU, d_h_buf);

    if (down_fq && (n_slice % 128 == 0)) {
      quant_fitq_act(d_h_buf, n_slice, M, n_slice, /*force_need_xq=*/!down_is_sp, is_vtq_type(down_type));
    }
    linear_gpu(down_type, d_down, rb_down, spec.n_embd, n_slice, d_h_buf, n_slice, M, d_ffn_accum, spec.n_embd, accumulate, true, down_is_sp, down_scale2);
  }

  void stage_cpu_stripes_for_prefill(const LayerRuntime& rt, int pp) {
    uint8_t* dst = h_pf_cpu_stage[pp];
    for (const auto& cs : rt.cpu_stripes) {
      const int p1_len = cs.p1_r1 - cs.p1_r0;
      const int p2_len = cs.p2_r1 - cs.p2_r0;
      if (!rt.cpu_gate_in_vram && cs.gate && p1_len > 0) {
        std::memcpy(dst + rt.pf_cpu_gate_off + static_cast<size_t>(cs.p1_r0) * rt.rb_gate,
                    cs.gate, static_cast<size_t>(p1_len) * rt.rb_gate);
      }
      if (cs.up && p1_len > 0) {
        std::memcpy(dst + rt.pf_cpu_up_off + static_cast<size_t>(cs.p1_r0) * rt.rb_up,
                    cs.up, static_cast<size_t>(p1_len) * rt.rb_up);
      }
      if (cs.down && p2_len > 0) {
        std::memcpy(dst + rt.pf_cpu_down_off + static_cast<size_t>(cs.p2_r0) * rt.rb_down_cpu,
                    cs.down, static_cast<size_t>(p2_len) * rt.rb_down_cpu);
      }
    }
  }

  // Core 3-Way + GeGLU-Sparse Overlapped Forward Window (`M` tokens), with automatic Full-VRAM CUDA Graph capture!
  void forward_body(const int32_t* tokens, int M, int prefix_before,
                    const int32_t* h_positions,
                    const int32_t* h_slots_swa,
                    const int32_t* h_slots_glob,
                    const uint32_t* h_tree_mask,
                    bool is_prefill_chunk,
                    bool last_token_logits_only,
                    bool need_host_logits = true,
                    bool want_top20 = false,
                    bool skip_lm_head = false,
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans = {},
                    bool want_lse = false,
                    kern::gpu::PagedKvParams paged_kv = {},
                    int splitkv_override = -1,
                    bool pre_staged_batched_meta = false) {
    const bool using_paged_args =
        use_paged_kv || paged_kv.d_page_table != nullptr || paged_kv.d_row_req_slots != nullptr ||
        paged_kv.d_slot_prefix_lens != nullptr;
    const bool full_vram_decode = (!using_paged_args) && h_ple_table.empty() &&
                                  can_use_full_vram_decode_graph(
                                      is_prefill_chunk, skip_lm_head, has_offload_slices,
                                      !chunk_mm_spans.empty(), M, (h_step_meta_pin != nullptr && d_step_meta != nullptr));
    bool gpu_vtq_deq = false;
    stage_embeddings_h2d_only(tokens, M, full_vram_decode || pre_staged_batched_meta, gpu_vtq_deq);

    if (spec.ple_dim > 0 && !h_ple_table.empty() && d_ple_tok != nullptr) {
      const int packed_ple = spec.n_layer * spec.ple_dim;
      const int pvocab = (spec.ple_vocab_size > 0) ? std::min(spec.ple_vocab_size, ple_table_nrows) : ple_table_nrows;
      const int32_t pad_id = std::clamp(spec.ple_pad_id, 0, std::max(0, pvocab - 1));
      std::vector<uint8_t> is_mm(static_cast<size_t>(M), 0);
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr && sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          std::fill_n(is_mm.data() + sp.token_offset, sp.num_tokens, uint8_t(1));
        }
      }
      for (int m = 0; m < M; ++m) {
        const int32_t raw_id = tokens[m];
        const int32_t ple_id = (is_mm[static_cast<size_t>(m)] || raw_id < 0 || raw_id >= pvocab) ? pad_id : raw_id;
        vx::quant::dequant_row_scaled(ple_table_type,
                                      h_ple_table.data() + static_cast<size_t>(ple_id) * ple_table_rb,
                                      packed_ple, ple_table_scale2,
                                      h_ple_tok_stage.data() + static_cast<size_t>(m) * packed_ple);
      }
      AXD_CU_CK(cudaMemcpyAsync(d_ple_tok, h_ple_tok_stage.data(),
                                static_cast<size_t>(M) * packed_ple * sizeof(float),
                                cudaMemcpyHostToDevice, compute_stream));
    }

    const int32_t* eff_d_gather_toks =
        can_gpu_gather_nvfp4_embd()
            ? (full_vram_decode ? d_step_meta->tokens
                                : (pre_staged_batched_meta ? d_batched_meta->tokens : d_prefill_tokens))
            : nullptr;
    const int32_t* eff_d_positions = pre_staged_batched_meta ? d_batched_meta->positions : d_positions;
    const int32_t* eff_d_slots_swa =
        h_slots_swa ? (pre_staged_batched_meta ? d_batched_meta->slots_swa : d_slots_swa) : nullptr;
    const int32_t* eff_d_slots_glob =
        h_slots_glob ? (pre_staged_batched_meta ? d_batched_meta->slots_glob : d_slots_glob) : nullptr;
    const uint32_t* eff_d_tree_mask =
        h_tree_mask ? (pre_staged_batched_meta ? d_batched_meta->tree_mask : d_tree_mask) : nullptr;
    const int32_t* eff_d_prefix_ptr = nullptr;

    if (full_vram_decode) {
      h_step_meta_pin->prefix_before = prefix_before;
      std::memcpy(h_step_meta_pin->tokens, tokens, static_cast<size_t>(M) * sizeof(int32_t));
      std::memcpy(h_step_meta_pin->positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
      if (h_slots_swa) std::memcpy(h_step_meta_pin->slots_swa, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t));
      if (h_slots_glob) std::memcpy(h_step_meta_pin->slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t));
      if (h_tree_mask) std::memcpy(h_step_meta_pin->tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t));
      AXD_CU_CK(cudaMemcpyAsync(d_step_meta, h_step_meta_pin, sizeof(DecodeStepMeta),
                                cudaMemcpyHostToDevice, compute_stream));
      eff_d_positions = d_step_meta->positions;
      eff_d_slots_swa = h_slots_swa ? d_step_meta->slots_swa : nullptr;
      eff_d_slots_glob = h_slots_glob ? d_step_meta->slots_glob : nullptr;
      eff_d_tree_mask = h_tree_mask ? d_step_meta->tree_mask : nullptr;
      eff_d_prefix_ptr = &d_step_meta->prefix_before;
    } else if (!pre_staged_batched_meta) {
      AXD_CU_CK(cudaMemcpyAsync(d_positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream));
      if (h_slots_swa) {
        AXD_CU_CK(cudaMemcpyAsync(d_slots_swa, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (h_slots_glob) {
        AXD_CU_CK(cudaMemcpyAsync(d_slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (h_tree_mask) {
        AXD_CU_CK(cudaMemcpyAsync(d_tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
    }

    const int eff_hint_src = (splitkv_override >= 0) ? splitkv_override : prefix_before;
    const uint8_t kv_split_bucket =
        (eff_hint_src >= 4096) ? 2 : ((eff_hint_src >= 1024) ? 1 : 0);
    const int splitkv_hint =
        full_vram_decode
            ? ((kv_split_bucket == 2) ? 8192 : ((kv_split_bucket == 1) ? 2048 : 0))
            : eff_hint_src;
    const int32_t* eff_d_vision_block_id = nullptr;
    if (M >= 1 && spec.family == model::Family::Gemma4 && !chunk_mm_spans.empty() &&
        d_vision_block_id != nullptr && M <= static_cast<int>(h_vision_block_id.size())) {
      std::fill_n(h_vision_block_id.data(), M, -1);
      int next_bid = 0;
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
            sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          std::fill_n(h_vision_block_id.data() + sp.token_offset, sp.num_tokens, next_bid++);
        }
      }
      if (next_bid > 0) {
        AXD_CU_CK(cudaMemcpyAsync(d_vision_block_id, h_vision_block_id.data(),
                                  static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
        eff_d_vision_block_id = d_vision_block_id;
      }
    }

    auto emit_gpu_forward = [&]() {
      const bool prof_now = (pf_prof_enabled && is_prefill_chunk) || (dec_prof_enabled && !is_prefill_chunk);
      auto pt0 = [&]() {
        if (prof_now) AXD_CU_CK(cudaEventRecord(pf_ev0, compute_stream));
      };
      auto pt1 = [&](int bucket) {
        if (prof_now) {
          AXD_CU_CK(cudaEventRecord(pf_ev1, compute_stream));
          AXD_CU_CK(cudaEventSynchronize(pf_ev1));
          float dt = 0.0f;
          (void)cudaEventElapsedTime(&dt, pf_ev0, pf_ev1);
          if (is_prefill_chunk) pf_prof_ms[bucket] += static_cast<double>(dt);
          else dec_prof_ms[bucket] += static_cast<double>(dt);
        }
      };

      pt0();
      run_embedding_gpu_ops(M, gpu_vtq_deq, eff_d_gather_toks);
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
            sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          AXD_CU_CK(cudaMemcpyAsync(
              d_x + static_cast<size_t>(sp.token_offset) * spec.n_embd,
              sp.embeds_f32,
              static_cast<size_t>(sp.num_tokens) * spec.n_embd * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream));
        }
      }
      pt1(0);  // Embed + RMSNorm + Multimodal scatter

      if (spec.ple_dim > 0 && d_ple_all != nullptr && d_ple_model_proj != nullptr) {
        const int packed_ple = spec.n_layer * spec.ple_dim;
        if (is_trellis128_type(ple_model_proj_type) && (spec.n_embd % 128 == 0)) {
          quant_fitq_act(d_x, spec.n_embd, M, spec.n_embd, !ple_model_proj_is_sp, is_vtq_type(ple_model_proj_type));
        }
        linear_gpu(ple_model_proj_type, d_ple_model_proj, ple_model_proj_rb, packed_ple, spec.n_embd,
                   d_x, spec.n_embd, M, d_ple_all, packed_ple, false, false, ple_model_proj_is_sp, ple_model_proj_scale2);
        apply_gpu_lora_list(gpu_lora_ple_model_proj, d_x, spec.n_embd, M, d_ple_all, packed_ple);
        kern::gpu::k_ple_scale_norm_combine<<<M * spec.n_layer, 256, 0, compute_stream>>>(
            d_ple_all, d_ple_proj_norm, (!h_ple_table.empty() ? d_ple_tok : nullptr),
            spec.n_layer, spec.ple_dim,
            1.0f / std::sqrt(static_cast<float>(spec.n_embd)),
            std::sqrt(static_cast<float>(spec.ple_dim)),
            spec.rms_eps, spec.norm_add_unit_offset);
      }

      auto enqueue_h2d_prefetch = [&](int l) {
        if (l < 0 || l >= spec.n_layer) return;
        const auto& rt = layers[l];
        const int pp = l & 1;
        if (rt.n_dma > 0) {
          if (dma_pp_in_use[pp]) {
            AXD_CU_CK(cudaStreamWaitEvent(dma_stream, ev_dma_consumed[pp], 0));
          }
          AXD_CU_CK(cudaMemcpyAsync(d_dma_pingpong[pp], rt.h_dma_slab, rt.dma_total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream));
          AXD_CU_CK(cudaEventRecord(ev_dma_ready[pp], dma_stream));
        }
        if (is_prefill_chunk && rt.n_cpu > 0 && rt.h_pf_fitq_slab) {
          if (pf_cpu_pp_in_use[pp]) {
            if (rt.h_pf_registered) {
              AXD_CU_CK(cudaStreamWaitEvent(dma_stream, ev_pf_cpu_consumed[pp], 0));
            } else {
              host_spin_wait_event(ev_pf_cpu_consumed[pp]);
            }
          }
          if (rt.h_pf_registered) {
            AXD_CU_CK(cudaMemcpyAsync(d_pf_cpu_pingpong[pp], rt.h_pf_fitq_slab, rt.pf_cpu_total_bytes,
                                      cudaMemcpyHostToDevice, dma_stream));
          } else {
            std::memcpy(h_pf_cpu_stage[pp], rt.h_pf_fitq_slab, rt.pf_cpu_total_bytes);
            AXD_CU_CK(cudaMemcpyAsync(d_pf_cpu_pingpong[pp], h_pf_cpu_stage[pp], rt.pf_cpu_total_bytes,
                                      cudaMemcpyHostToDevice, dma_stream));
          }
          AXD_CU_CK(cudaEventRecord(ev_pf_cpu_ready[pp], dma_stream));
        }
      };

      enqueue_h2d_prefetch(0);
      double step_cpu_ms = 0.0;
      double step_xw_ms = 0.0;
      bool next_attn_pre_rotated = false;
      bool next_attn_pre_nvfp4 = false;
      bool next_attn_pre_cast_f16 = false;
      bool final_pre_rotated = false;
      bool final_pre_cast_f16 = false;

      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& rt = layers[l];
        const int pp = l & 1;

        enqueue_h2d_prefetch(l + 1);

        const GpuLoraLayer* ll_lora =
            (static_cast<size_t>(l) < gpu_lora_layers.size()) ? &gpu_lora_layers[static_cast<size_t>(l)] : nullptr;
        const bool has_attn_in_lora = (ll_lora != nullptr && ll_lora->has_attn_in());
        const bool has_wo_lora = (ll_lora != nullptr && ll_lora->has_wo());
        const bool has_ffn_gu_lora = (ll_lora != nullptr && ll_lora->has_ffn_gu());
        const bool has_ffn_dn_lora = (ll_lora != nullptr && ll_lora->has_ffn_down());

        // ---- 1. Attention Sub-Layer ----
        // Contiguous packed QKV+Gate single cuBLAS GEMM during prefill (disabled for NVFP4, LoRA, & heterogeneous QKV).
        const bool fast_prep_d128 =
            !ls.k_eq_v && ls.head_dim == 128 && (ls.rope_dim == 0 || ls.rope_dim == 128) &&
            spec.rope_neox && !ls.rope_proportional && !ls.has_v_norm;
        const bool fast_prep_g4 =
            (ls.rope_scaling_type == model::RopeScalingType::None) &&
            !(model::layer_uses_rope_freqs(spec, ls) && d_rope_freqs != nullptr && rope_freqs_len > 0) &&
            ls.rope_base > 0.0f && spec.rope_neox &&
            ((!ls.k_eq_v && ls.head_dim == 256 && ls.rope_dim == 256 && !ls.rope_proportional) ||
             (ls.k_eq_v && ls.head_dim == 512 && ls.rope_dim == 128 && ls.rope_proportional));
        const bool packed_qkvg = (!has_attn_in_lora) && rt.qkvg_fused && is_prefill_chunk && (M >= 32) &&
                                 (d_w_full_f16 != nullptr) && (d_gate_buf != nullptr) &&
                                 (rt.qkvg_rows <= 2 * max_n_ff) &&
                                 !is_blackwell_fp_type(rt.attn_type) &&
                                 !rt.d_bq && !rt.d_bk && !rt.d_bv &&
                                 (fast_prep_d128 || fast_prep_g4) &&
                                 (!ls.has_attn_gate || (is_trellis128_type(rt.wo_type) && (ls.q_dim() % 128 == 0)));
        if (l == 0 && rt.qkvg_fused) {
          maybe_prefetch_vtq_strip0(rt.attn_type, rt.d_qkvg, rt.qkvg_rows, spec.n_embd,
                                    packed_qkvg ? rt.qkvg_rows : ls.q_dim(),
                                    rt.qkvg_is_sp, is_prefill_chunk, M);
        }
        const bool attn_fq = rt.qkvg_fused && is_trellis128_type(rt.attn_type);
        const bool attn_vtq = rt.qkvg_fused && is_vtq_type(rt.attn_type);
        const bool attn_f16_cast = (!has_attn_in_lora) && rt.qkvg_fused && can_skip_f32_nvfp4 &&
                                   vx::quant::nvfp4::is_nvfp4(static_cast<int>(rt.attn_type)) && rt.qkvg_is_sp &&
                                   need_wmma_f16_rot(M) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0);
        bool qkv_pre_nvfp4 = next_attn_pre_nvfp4;
        if (!next_attn_pre_rotated && !next_attn_pre_nvfp4 && !next_attn_pre_cast_f16) {
          pt0();
          bool qkv_two_term = false;
          if (attn_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, M,
                spec.rms_eps, spec.norm_add_unit_offset,
                has_attn_in_lora ? d_x_norm : nullptr, spec.n_embd, nullptr, 0,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                attn_vtq);
          } else if (!has_attn_in_lora && rt.qkvg_fused && !packed_qkvg &&
                     can_fuse_nvfp4_w4a4(rt.attn_type, rt.qkvg_is_sp, rt.qkvg_rows, spec.n_embd, M, false, qkv_two_term) &&
                     kern::nvfp4_w4a4::launch_rmsnorm_quant_nvfp4_sm120(
                         compute_stream, d_x, spec.n_embd, rt.d_attn_norm, M, spec.n_embd,
                         spec.rms_eps, spec.norm_add_unit_offset,
                         d_w_full_f16, w_full_f16_bytes, qkv_two_term)) {
            qkv_pre_nvfp4 = true;
          } else {
            kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                attn_f16_cast ? nullptr : d_x_norm, spec.n_embd, nullptr, 0,
                attn_f16_cast ? d_x_rot_f16 : nullptr);
            if (attn_fq) quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/false, attn_vtq);
          }
          pt1(1);  // AttnNorm+Rot
        }
        const bool qkv_pre_cast = next_attn_pre_cast_f16 || ((!next_attn_pre_rotated) && (!qkv_pre_nvfp4) && attn_f16_cast);
        next_attn_pre_rotated = false;
        next_attn_pre_nvfp4 = false;
        next_attn_pre_cast_f16 = false;

        pt0();
        if (!rt.qkvg_fused) {
          auto run_proj = [&](uint32_t ptype, const uint8_t* dw, size_t rb, int nrows, float* dout, bool is_sp, float sc2) {
            if (is_trellis128_type(ptype) && (spec.n_embd % 128 == 0)) {
              quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/!is_sp, is_vtq_type(ptype));
            }
            linear_gpu(ptype, dw, rb, nrows, spec.n_embd, d_x_norm, spec.n_embd, M, dout, nrows, false, false, is_sp, sc2);
          };
          run_proj(rt.wq_type, rt.d_wq, rt.rb_wq, ls.q_dim(), d_q, rt.wq_is_sp, rt.wq_scale2);
          if (rt.owns_kv_cache) {
            run_proj(rt.wk_type, rt.d_wk, rt.rb_wk, ls.kv_dim(), d_k_raw, rt.wk_is_sp, rt.wk_scale2);
            if (!ls.k_eq_v) {
              run_proj(rt.wv_type, rt.d_wv, rt.rb_wv, ls.kv_dim(), d_v_raw, rt.wv_is_sp, rt.wv_scale2);
            }
          }
          if (ls.has_attn_gate && rt.d_wgate) {
            run_proj(rt.wgate_type, rt.d_wgate, rt.rb_wgate, ls.q_dim(), d_attn_gate, rt.wgate_is_sp, rt.wgate_scale2);
          }
        } else if (packed_qkvg) {
          linear_gpu(rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows, spec.n_embd,
                     d_x_norm, spec.n_embd, M, d_gate_buf, rt.qkvg_rows, false, false, rt.qkvg_is_sp, 1.0f, qkv_pre_cast);
        } else {
          kern::gpu::OutSeg4 qkvg_segs;
          int cur_end = 0;
          int si = 0;
          qkvg_segs.y[si] = d_q;
          cur_end += ls.q_dim();
          qkvg_segs.end_row[si] = cur_end;
          qkvg_segs.ldy[si] = ls.q_dim();
          qkvg_segs.scale[si] = rt.qkvg_scale2[si];
          ++si;

          qkvg_segs.y[si] = d_k_raw;
          cur_end += ls.kv_dim();
          qkvg_segs.end_row[si] = cur_end;
          qkvg_segs.ldy[si] = ls.kv_dim();
          qkvg_segs.scale[si] = rt.qkvg_scale2[si];
          ++si;

          if (!ls.k_eq_v) {
            qkvg_segs.y[si] = d_v_raw;
            cur_end += ls.kv_dim();
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = ls.kv_dim();
            qkvg_segs.scale[si] = rt.qkvg_scale2[si];
            ++si;
          }
          if (ls.has_attn_gate) {
            qkvg_segs.y[si] = d_attn_gate;
            cur_end += ls.q_dim();
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = ls.q_dim();
            qkvg_segs.scale[si] = rt.qkvg_scale2[si];
            ++si;
          }
          qkvg_segs.nseg = si;
          linear_gpu_segs(rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows, spec.n_embd,
                          d_x_norm, spec.n_embd, M, qkvg_segs, false, false, rt.qkvg_is_sp,
                          qkv_pre_cast, qkv_pre_nvfp4);
        }
        if (has_attn_in_lora) {
          apply_gpu_lora_list(ll_lora->wq, d_x_norm, spec.n_embd, M, d_q, ls.q_dim());
          if (rt.owns_kv_cache) {
            apply_gpu_lora_list(ll_lora->wk, d_x_norm, spec.n_embd, M, d_k_raw, ls.kv_dim());
            if (!ls.k_eq_v) apply_gpu_lora_list(ll_lora->wv, d_x_norm, spec.n_embd, M, d_v_raw, ls.kv_dim());
          }
          if (ls.has_attn_gate && d_attn_gate) {
            apply_gpu_lora_list(ll_lora->wgate, d_x_norm, spec.n_embd, M, d_attn_gate, ls.q_dim());
          }
        }
        pt1(2);  // QKV+Gate Linear

        // Prefetch Wo on unpack_stream behind QKVPrep + FlashAttn + AttnGate+Rot (0.0 ms exposed Wo unpack!).
        maybe_prefetch_vtq_strip0(rt.wo_type, rt.d_wo, spec.n_embd, ls.q_dim(),
                                  spec.n_embd, rt.wo_is_sp, is_prefill_chunk, M);

        const float* q_prep_in = packed_qkvg ? d_gate_buf : nullptr;
        const float* k_prep_in = packed_qkvg ? (d_gate_buf + ls.q_dim()) : d_k_raw;
        const float* v_prep_in = ls.k_eq_v ? nullptr
                                           : (packed_qkvg ? (d_gate_buf + ls.q_dim() + ls.kv_dim()) : d_v_raw);
        const int ld_qkv_in = packed_qkvg ? rt.qkvg_rows : 0;

        const bool use_swa = rt.use_swa_ring;
        const int32_t* d_layer_slots = use_swa ? eff_d_slots_swa : eff_d_slots_glob;
        // During paged chunked prefill (`is_prefill_chunk || paged_kv.d_row_req_slots == nullptr` with `d_page_table`),
        // `QKV-Prep` writes via `d_layer_slots`, while `FlashPrefill` / `FlashDecode` resolves slots via `paged_kv`
        // (so `d_kv_slots` passed to `launch_flash_attention_mode` is `nullptr` during prefill!).
        const bool is_paged_prefill_call =
            (paged_kv.d_page_table != nullptr && paged_kv.d_row_req_slots == nullptr);
        const int32_t* d_attn_kv_slots = is_paged_prefill_call ? nullptr : d_layer_slots;
        const int ring_or_cap = use_swa ? rt.swa_ring_cap : rt.kv_cap_tokens;
        const int prep_items = M * (ls.n_head + ls.n_head_kv);
        const int prep_grid = std::min(1024, (prep_items + 7) / 8);
        const float rope_p0 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                  ? ls.rope_yarn_beta_fast
                                  : ls.rope_llama3_low_freq;
        const float rope_p1 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                  ? ls.rope_yarn_beta_slow
                                  : ls.rope_llama3_high_freq;
        const bool use_layer_rf = model::layer_uses_rope_freqs(spec, ls) && (d_rope_freqs != nullptr && rope_freqs_len > 0);
        const float* layer_rf_ptr = use_layer_rf ? d_rope_freqs : nullptr;
        const int layer_rf_len = use_layer_rf ? rope_freqs_len : 0;

        pt0();
        if (!rt.owns_kv_cache) {
          kern::gpu::launch_qkv_prep_q_only(
              compute_stream, kv_mode, d_q, rt.d_bq, rt.d_q_norm,
              M, ls.n_head, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              eff_d_positions, q_prep_in, ld_qkv_in,
              ls.rope_llama3_factor, rope_p0, rope_p1, ls.rope_llama3_orig_ctx,
              static_cast<int>(ls.rope_scaling_type), ls.rope_yarn_mscale,
              layer_rf_ptr, layer_rf_len);
        } else {
          kern::gpu::launch_qkv_prep_and_cache_write_mode(
              kv_mode, compute_stream, prep_grid,
              d_q, k_prep_in, v_prep_in,
              rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, use_swa, ring_or_cap,
              eff_d_positions, d_layer_slots, rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
              q_prep_in, ld_qkv_in, ld_qkv_in,
              ls.rope_llama3_factor, rope_p0, rope_p1, ls.rope_llama3_orig_ctx,
              static_cast<int>(ls.rope_scaling_type), ls.rope_yarn_mscale,
              layer_rf_ptr, layer_rf_len);
        }
        pt1(3);  // QKVPrep+KVWrite

        pt0();
        kern::gpu::launch_flash_attention_mode(
            kv_mode, compute_stream, d_q, rt.d_k_cache, rt.d_v_cache,
            M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, use_swa, ls.sliding_window, ring_or_cap,
            eff_d_positions, d_attn_kv_slots, eff_d_tree_mask,
            d_attn_out, rt.d_k_scale, rt.d_v_scale, eff_d_prefix_ptr,
            d_splitkv_out, d_splitkv_ml, max_splitkv_slots, splitkv_hint,
            ls.is_sliding ? eff_d_vision_block_id : nullptr, paged_kv);
        pt1(use_swa ? 4 : 5);  // FlashAttn SWA(4) vs Global(5)

        const bool wo_fq = is_trellis128_type(rt.wo_type);
        const bool wo_vtq = is_vtq_type(rt.wo_type);
        const bool wo_f16_cast = (!has_wo_lora) && can_skip_f32_nvfp4 &&
                                 vx::quant::nvfp4::is_nvfp4(static_cast<int>(rt.wo_type)) && rt.wo_is_sp &&
                                 need_wmma_f16_rot(M) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((ls.q_dim() & 63) == 0);
        bool wo_pre_cast = false;
        bool wo_pre_nvfp4 = false;
        pt0();
        if (ls.has_attn_gate) {
          const float* gate_src = packed_qkvg ? (d_gate_buf + ls.q_dim() + 2 * ls.kv_dim()) : d_attn_gate;
          const int gate_ld = packed_qkvg ? rt.qkvg_rows : 0;
          bool wo_two_term = false;
          if (wo_fq && (ls.q_dim() % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_sigmoid_gate_and_fitq_act(
                compute_stream, d_attn_out, gate_src, M, ls.q_dim(), /*write_attn_out=*/has_wo_lora,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                wo_vtq, gate_ld);
          } else if (!has_wo_lora && !packed_qkvg &&
                     can_fuse_nvfp4_w4a4(rt.wo_type, rt.wo_is_sp, spec.n_embd, ls.q_dim(), M, false, wo_two_term) &&
                     kern::nvfp4_w4a4::launch_sigmoid_gate_quant_nvfp4_sm120(
                         compute_stream, d_attn_out, d_attn_gate, M, ls.q_dim(),
                         d_w_full_f16, w_full_f16_bytes, wo_two_term)) {
            wo_pre_nvfp4 = true;
          } else {
            const int gtot = M * ls.q_dim();
            kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, compute_stream>>>(
                d_attn_out, d_attn_gate, gtot, wo_f16_cast ? d_x_rot_f16 : nullptr);
            wo_pre_cast = wo_f16_cast;
            if (wo_fq) quant_fitq_act(d_attn_out, ls.q_dim(), M, ls.q_dim(), /*force_need_xq=*/false, wo_vtq);
          }
        } else if (wo_fq) {
          quant_fitq_act(d_attn_out, ls.q_dim(), M, ls.q_dim(), /*force_need_xq=*/false, wo_vtq);
        }
        pt1(6);  // AttnGate+Rot

        // When `!has_post_attn_norm` (e.g. Muse-Glimmer), fuse residual add directly into `Wo_Lin` (`accumulate=true`)!
        const bool fuse_wo_res = !ls.has_post_attn_norm;
        float* const wo_dst = fuse_wo_res ? d_x : d_proj_tmp;
        pt0();
        linear_gpu(rt.wo_type, rt.d_wo, rt.rb_wo_in, spec.n_embd, ls.q_dim(),
                   d_attn_out, ls.q_dim(), M, wo_dst, spec.n_embd,
                   fuse_wo_res, false, rt.wo_is_sp, rt.wo_scale2, wo_pre_cast, wo_pre_nvfp4);
        if (has_wo_lora) {
          apply_gpu_lora_list(ll_lora->wo, d_attn_out, ls.q_dim(), M, wo_dst, spec.n_embd);
        }
        pt1(7);  // Wo Linear

        // Prefetch Gate+Up strip-0 on unpack_stream behind PostAttnNorm + FFNNorm+Rot!
        if (rt.n_vram > 0 && rt.gu_fused) {
          maybe_prefetch_vtq_strip0(rt.ffn_gate_type, rt.d_gate_up_vram, 2 * rt.n_vram, spec.n_embd,
                                    rt.n_vram, rt.gu_vram_is_sp, is_prefill_chunk, M);
        }

        const float post_eps = spec.effective_post_rms_eps();
        const bool run_cpu_avx2 = (!is_prefill_chunk && rt.n_cpu > 0 && cpu_pool != nullptr);
        const bool ffn_fq = rt.gu_fused && is_trellis128_type(rt.ffn_gate_type);
        const bool ffn_vtq = rt.gu_fused && is_vtq_type(rt.ffn_gate_type);
        const bool ffn_f16_cast = (!has_ffn_gu_lora) && rt.gu_fused && can_skip_f32_nvfp4 &&
                                  vx::quant::nvfp4::is_nvfp4(static_cast<int>(rt.ffn_gate_type)) && rt.gu_vram_is_sp &&
                                  (!rt.cpu_gate_in_vram || rt.router_is_sp) && need_wmma_f16_rot(M) &&
                                  !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0);
        const bool has_extra_ffn_slices = (rt.n_dma > 0) || (is_prefill_chunk && rt.n_cpu > 0) || has_ffn_gu_lora;
        bool ffn_pre_rotated = false;
        bool ffn_pre_cast_f16 = false;
        bool ffn_pre_nvfp4 = false;
        bool gu_two_term = false;
        const bool ffn_can_fuse_nvfp4 =
            (!has_ffn_gu_lora) && (!has_ffn_dn_lora) &&
            rt.gu_fused && (!run_cpu_avx2) && (!has_extra_ffn_slices) && (rt.n_vram > 0) &&
            can_fuse_nvfp4_w4a4(rt.ffn_gate_type, rt.gu_vram_is_sp, 2 * rt.n_vram, spec.n_embd, M, true, gu_two_term, is_prefill_chunk);

        // Fuse PostAttnNorm+Res + FFNNorm+Rot/Quant into 1 SMEM-hot kernel launch!
        if (!fuse_wo_res && ffn_fq && (spec.n_embd % 128 == 0) && !run_cpu_avx2) {
          pt0();
          const bool need_xq = !skip_int8_xq_for_sp() || has_extra_ffn_slices;
          kern::gpu::launch_postnorm_res_and_fitq_act(
              compute_stream, d_x, spec.n_embd, d_proj_tmp, spec.n_embd,
              rt.d_post_attn_norm, post_eps, /*d_layer_scalar=*/nullptr,
              rt.d_ffn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
              has_extra_ffn_slices ? d_x_norm : nullptr, spec.n_embd,
              need_xq ? d_xq : nullptr,
              cfg.exact_fp32_fitq ? d_x_rot : nullptr,
              cfg.exact_fp32_fitq ? d_x_sum : nullptr,
              need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
              ffn_vtq);
          ffn_pre_rotated = true;
          pt1(9);  // Fused PostAttnNorm+Res+FFNNorm+Rot
        } else if (!fuse_wo_res && ffn_can_fuse_nvfp4) {
          pt0();
          if (kern::nvfp4_w4a4::launch_postnorm_res_rmsnorm_quant_nvfp4_sm120(
                  compute_stream, d_x, spec.n_embd, d_proj_tmp, spec.n_embd,
                  rt.d_post_attn_norm, post_eps, /*d_layer_scalar=*/nullptr,
                  rt.d_ffn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                  d_w_full_f16, w_full_f16_bytes, gu_two_term)) {
            ffn_pre_nvfp4 = true;
          } else {
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_post_attn_norm, nullptr, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                ffn_f16_cast ? nullptr : d_x_norm, spec.n_embd, nullptr, 0,
                ffn_f16_cast ? d_x_rot_f16 : nullptr);
            ffn_pre_cast_f16 = ffn_f16_cast;
          }
          pt1(9);  // Fused PostAttnNorm+Res+FFNNorm+QuantNVFP4
        } else if (!fuse_wo_res && (!ffn_fq) && (!run_cpu_avx2) && (!has_extra_ffn_slices) &&
                   ffn_f16_cast && (d_x_rot_f16 != nullptr) && (spec.n_embd * sizeof(float) <= 49152ull)) {
          pt0();
          if (kern::nvfp4_w4a4::launch_postnorm_res_rmsnorm_f16_sm120(
                  compute_stream, d_x, spec.n_embd, d_proj_tmp, spec.n_embd,
                  rt.d_post_attn_norm, post_eps, /*d_layer_scalar=*/nullptr,
                  rt.d_ffn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                  d_x_rot_f16)) {
            ffn_pre_cast_f16 = true;
          } else {
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_post_attn_norm, nullptr, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                nullptr, spec.n_embd, nullptr, 0, d_x_rot_f16);
            ffn_pre_cast_f16 = true;
          }
          pt1(9);  // Fused PostAttnNorm+Res+FFNNorm+F16
        } else {
          if (!fuse_wo_res) {
            pt0();
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_post_attn_norm,
                /*block_exit_scalar_ptr=*/nullptr,
                spec.n_embd, post_eps, spec.norm_add_unit_offset);
            pt1(8);  // PostNorm+Res
          }

          // ---- 2. FFN Sub-Layer ----
          pt0();
          if (ffn_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp() || has_extra_ffn_slices;
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, M,
                spec.rms_eps, spec.norm_add_unit_offset,
                has_extra_ffn_slices ? d_x_norm : nullptr, spec.n_embd,
                run_cpu_avx2 ? d_x_pin_mapped : nullptr, spec.n_embd,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                ffn_vtq);
            ffn_pre_rotated = true;
          } else if (ffn_can_fuse_nvfp4 &&
                     kern::nvfp4_w4a4::launch_rmsnorm_quant_nvfp4_sm120(
                         compute_stream, d_x, spec.n_embd, rt.d_ffn_norm, M, spec.n_embd,
                         spec.rms_eps, spec.norm_add_unit_offset,
                         d_w_full_f16, w_full_f16_bytes, gu_two_term)) {
            ffn_pre_nvfp4 = true;
          } else {
            kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                (ffn_f16_cast && !has_extra_ffn_slices) ? nullptr : d_x_norm, spec.n_embd,
                run_cpu_avx2 ? d_x_pin_mapped : nullptr, spec.n_embd,
                ffn_f16_cast ? d_x_rot_f16 : nullptr);
            ffn_pre_cast_f16 = ffn_f16_cast;
          }
          pt1(9);  // FFNNorm+Rot
        }

        if (run_cpu_avx2) {
          if (rt.cpu_gate_in_vram) {
            if (ffn_fq && !ffn_pre_rotated) {
              quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/false, ffn_vtq);
              ffn_pre_rotated = true;
            }
            linear_gpu(rt.ffn_type, rt.d_gate_cpu_router, rt.rb_gu,
                       rt.n_cpu, spec.n_embd, d_x_norm, spec.n_embd,
                       M, d_gate_router_act, rt.n_cpu, false, false, rt.router_is_sp, rt.gate_scale2, ffn_pre_cast_f16);
            const int gtot = M * rt.n_cpu;
            kern::gpu::k_gate_only_activate<<<(gtot + 255) / 256, 256, 0, compute_stream>>>(
                d_gate_router_act, gtot, spec.act == model::ActKind::GeGLU, d_gate_act_mapped);
          }
          AXD_CU_CK(cudaEventRecord(ev_x_ready, compute_stream));
        }

        const bool layer_has_ple = ls.has_ple && spec.ple_dim > 0 && rt.d_ple_inp_gate != nullptr && d_ple_all != nullptr;
        bool gpu_accum_initialized = false;
        const bool fuse_down_res = (!layer_has_ple) && (rt.n_vram > 0) && (rt.n_dma == 0) && (!run_cpu_avx2) &&
                                   (!(is_prefill_chunk && rt.n_cpu > 0)) &&
                                   (!ls.has_post_ffn_norm) && (rt.d_layer_scalar == nullptr);
        if (rt.n_vram > 0) {
          if (prof_now && !has_ffn_gu_lora && !has_ffn_dn_lora) {
            const bool gu_fq = rt.gu_fused && is_trellis128_type(rt.ffn_gate_type);
            const bool gu_vtq = rt.gu_fused && is_vtq_type(rt.ffn_gate_type);
            const bool down_fq = is_trellis128_type(rt.ffn_down_type);
            const bool down_vtq = is_vtq_type(rt.ffn_down_type);
            if (gu_fq && !ffn_pre_rotated) {
              quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, false, gu_vtq);
            }
            pt0();
            bool gu_p_two_term = false, dn_two_term = false;
            bool gu_wrote_f16 = false;
            if (rt.gu_fused) {
              const bool use_f16_gu_nvfp4 =
                  (!gu_fq) &&
                  can_fuse_nvfp4_w4a4(rt.ffn_gate_type, rt.gu_vram_is_sp, 2 * rt.n_vram, spec.n_embd, M, true, gu_p_two_term, is_prefill_chunk) &&
                  can_fuse_nvfp4_w4a4(rt.ffn_down_type, rt.down_vram_is_sp, spec.n_embd, rt.n_vram, M, true, dn_two_term, is_prefill_chunk);
              if (use_f16_gu_nvfp4) {
                kern::nvfp4_w4a4::OutSeg2F16 gu_f16;
                gu_f16.y[0] = reinterpret_cast<__half*>(d_gate_buf); gu_f16.end_row[0] = rt.n_vram; gu_f16.ldy[0] = rt.n_vram; gu_f16.scale[0] = rt.gate_scale2;
                gu_f16.y[1] = reinterpret_cast<__half*>(d_up_buf);   gu_f16.end_row[1] = 2 * rt.n_vram; gu_f16.ldy[1] = rt.n_vram; gu_f16.scale[1] = rt.up_scale2;
                gu_f16.nseg = 2;
                gu_wrote_f16 = kern::nvfp4_w4a4::launch_nvfp4_w4a4_gemm_sm120(
                    compute_stream, rt.d_gate_up_vram, 2 * rt.n_vram, spec.n_embd,
                    ffn_pre_cast_f16 ? d_x_rot_f16 : nullptr, d_x_norm, spec.n_embd, M,
                    gu_f16, false, d_w_full_f16, w_full_f16_bytes, gu_p_two_term, ffn_pre_nvfp4);
              }
              if (!gu_wrote_f16) {
                kern::gpu::OutSeg4 gu_segs;
                gu_segs.y[0] = d_gate_buf; gu_segs.end_row[0] = rt.n_vram; gu_segs.ldy[0] = rt.n_vram; gu_segs.scale[0] = rt.gate_scale2;
                gu_segs.y[1] = d_up_buf;   gu_segs.end_row[1] = 2 * rt.n_vram; gu_segs.ldy[1] = rt.n_vram; gu_segs.scale[1] = rt.up_scale2;
                gu_segs.nseg = 2;
                linear_gpu_segs(rt.ffn_gate_type, rt.d_gate_up_vram, rt.rb_gate, 2 * rt.n_vram, spec.n_embd,
                                d_x_norm, spec.n_embd, M, gu_segs, false, true, rt.gu_vram_is_sp,
                                ffn_pre_cast_f16, ffn_pre_nvfp4, is_prefill_chunk);
              }
            } else {
              if (is_trellis128_type(rt.ffn_gate_type) && (spec.n_embd % 128 == 0)) {
                quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, !rt.gate_vram_is_sp, is_vtq_type(rt.ffn_gate_type));
              }
              linear_gpu(rt.ffn_gate_type, rt.d_gate_vram, rt.rb_gate, rt.n_vram, spec.n_embd,
                         d_x_norm, spec.n_embd, M, d_gate_buf, rt.n_vram, false, true, rt.gate_vram_is_sp, rt.gate_scale2);
              if (is_trellis128_type(rt.ffn_up_type) && (spec.n_embd % 128 == 0)) {
                quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, !rt.up_vram_is_sp, is_vtq_type(rt.ffn_up_type));
              }
              linear_gpu(rt.ffn_up_type, rt.d_up_vram, rt.rb_up, rt.n_vram, spec.n_embd,
                         d_x_norm, spec.n_embd, M, d_up_buf, rt.n_vram, false, true, rt.up_vram_is_sp, rt.up_scale2);
            }
            pt1(10);  // Gate+Up Linear
            maybe_prefetch_vtq_strip0(rt.ffn_down_type, rt.d_down_vram, spec.n_embd, rt.n_vram,
                                      spec.n_embd, rt.down_vram_is_sp, is_prefill_chunk, M);
            pt0();
            const bool down_f16_cast = can_skip_f32_nvfp4 &&
                                       vx::quant::nvfp4::is_nvfp4(static_cast<int>(rt.ffn_down_type)) && rt.down_vram_is_sp &&
                                       need_wmma_f16_rot(M) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((rt.n_vram & 63) == 0);
            bool down_pre_nvfp4 = false;
            if (down_fq && (rt.n_vram % 128 == 0)) {
              const bool need_xq = !skip_int8_xq_for_sp();
              kern::gpu::launch_glu_and_fitq_act(
                  compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU,
                  nullptr, need_xq ? d_xq : nullptr,
                  cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                  cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                  need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                  down_vtq);
            } else if (gu_wrote_f16) {
              if (!kern::nvfp4_w4a4::launch_glu_quant_nvfp4_f16_sm120(
                      compute_stream, reinterpret_cast<const __half*>(d_gate_buf),
                      reinterpret_cast<const __half*>(d_up_buf), M, rt.n_vram, spec.act == model::ActKind::GeGLU,
                      d_w_full_f16, w_full_f16_bytes, dn_two_term)) {
                vx::fail("HybridDenseEngine: launch_glu_quant_nvfp4_f16_sm120 failed after FP16 gate/up output (M={}, n_vram={})",
                         M, rt.n_vram);
              }
              down_pre_nvfp4 = true;
            } else if (can_fuse_nvfp4_w4a4(rt.ffn_down_type, rt.down_vram_is_sp, spec.n_embd, rt.n_vram, M, true, dn_two_term, is_prefill_chunk) &&
                       kern::nvfp4_w4a4::launch_glu_quant_nvfp4_sm120(
                           compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU,
                           d_w_full_f16, w_full_f16_bytes, dn_two_term)) {
              down_pre_nvfp4 = true;
            } else {
              const int tot = M * rt.n_vram;
              kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, compute_stream>>>(
                  d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU,
                  down_f16_cast ? nullptr : d_h_buf,
                  down_f16_cast ? d_x_rot_f16 : nullptr);
              if (down_fq) quant_fitq_act(d_h_buf, rt.n_vram, M, rt.n_vram, false, down_vtq);
            }
            pt1(11);  // SwiGLU+Rot
            pt0();
            linear_gpu(rt.ffn_down_type, rt.d_down_vram, rt.rb_down_vram, spec.n_embd, rt.n_vram,
                       d_h_buf, rt.n_vram, M, fuse_down_res ? d_x : d_ffn_accum, spec.n_embd,
                       fuse_down_res, true, rt.down_vram_is_sp, rt.down_scale2,
                       down_f16_cast && !down_pre_nvfp4, down_pre_nvfp4, is_prefill_chunk);
            pt1(12);  // Down Linear
          } else {
            run_gpu_ffn_vram_slice(rt, M, ffn_pre_rotated, is_prefill_chunk,
                                   fuse_down_res ? d_x : nullptr, fuse_down_res,
                                   ffn_pre_cast_f16, ffn_pre_nvfp4, ll_lora);
          }
          gpu_accum_initialized = true;
        }

        if (rt.n_dma > 0) {
          AXD_CU_CK(cudaStreamWaitEvent(compute_stream, ev_dma_ready[pp], 0));
          uint8_t* base = d_dma_pingpong[pp];
          run_gpu_ffn_slice(rt.ffn_gate_type, rt.ffn_up_type, rt.ffn_down_type,
                            base + rt.dma_gate_off, base + rt.dma_up_off, base + rt.dma_down_off,
                            rt.rb_gate, rt.rb_up, rt.rb_down_dma, rt.n_dma, M, gpu_accum_initialized,
                            rt.dma_gate_is_sp, rt.dma_up_is_sp, rt.dma_down_is_sp,
                            rt.gate_scale2, rt.up_scale2, rt.down_scale2);
          AXD_CU_CK(cudaEventRecord(ev_dma_consumed[pp], compute_stream));
          dma_pp_in_use[pp] = true;
          gpu_accum_initialized = true;
        }

        if (is_prefill_chunk && rt.n_cpu > 0) {
          AXD_CU_CK(cudaStreamWaitEvent(compute_stream, ev_pf_cpu_ready[pp], 0));
          uint8_t* base = d_pf_cpu_pingpong[pp];
          const uint8_t* pf_gate = rt.cpu_gate_in_vram ? rt.d_gate_cpu_router : (base + rt.pf_cpu_gate_off);
          run_gpu_ffn_slice(rt.ffn_gate_type, rt.ffn_up_type, rt.ffn_down_type,
                            pf_gate, base + rt.pf_cpu_up_off, base + rt.pf_cpu_down_off,
                            rt.rb_gate, rt.rb_up, rt.rb_down_cpu, rt.n_cpu, M, gpu_accum_initialized,
                            rt.cpu_gate_in_vram ? rt.router_is_sp : false, false, false,
                            rt.gate_scale2, rt.up_scale2, rt.down_scale2);
          AXD_CU_CK(cudaEventRecord(ev_pf_cpu_consumed[pp], compute_stream));
          pf_cpu_pp_in_use[pp] = true;
          gpu_accum_initialized = true;
        }

        if (!gpu_accum_initialized) {
          AXD_CU_CK(cudaMemsetAsync(d_ffn_accum, 0, static_cast<size_t>(M) * spec.n_embd * sizeof(float), compute_stream));
        }

        if (run_cpu_avx2 || (plan.hw.is_wddm && has_offload_slices && (l & 3) == 0)) {
          (void)cudaStreamQuery(dma_stream);
          (void)cudaStreamQuery(compute_stream);
        }

        if (run_cpu_avx2) {
          const auto tx0 = std::chrono::steady_clock::now();
          host_spin_wait_event(ev_x_ready);
          const auto tx1 = std::chrono::steady_clock::now();
          kern::cpu::CpuFfnSlice csl;
          csl.type = rt.ffn_gate_type;
          csl.up_type = rt.ffn_up_type;
          csl.down_type = rt.ffn_down_type;
          csl.n_embd = spec.n_embd;
          csl.n_cpu = rt.n_cpu;
          csl.rb_gu = rt.rb_gate;
          csl.rb_up = rt.rb_up;
          csl.rb_down = rt.rb_down_cpu;
          csl.stripes = rt.cpu_stripes.data();
          csl.num_stripes = static_cast<int>(rt.cpu_stripes.size());
          csl.gate_scale2 = rt.gate_scale2;
          csl.up_scale2 = rt.up_scale2;
          csl.down_scale2 = rt.down_scale2;
          if (rt.cpu_gate_in_vram) {
            csl.gate_act_in = h_gate_act_pin;
            csl.skip_ratio = static_cast<float>(plan.opts.cpu_geglu_skip_ratio);
          }
          cpu_pool->launch_async(spec.act, csl, h_x_pin, spec.n_embd, M, h_y_cpu_mapped, spec.n_embd);
          cpu_pool->wait();
          const auto tx2 = std::chrono::steady_clock::now();
          step_xw_ms += std::chrono::duration<double, std::milli>(tx1 - tx0).count();
          step_cpu_ms += std::chrono::duration<double, std::milli>(tx2 - tx1).count();
        }

        // Prefetch next layer's QKV+Gate on unpack_stream behind PostFFNNorm + next AttnNorm+Rot!
        if (l + 1 < spec.n_layer && layers[l + 1].qkvg_fused) {
          const auto& nxt = layers[l + 1];
          const auto& nls = spec.layers[l + 1];
          const bool nxt_d128 =
              !nls.k_eq_v && nls.head_dim == 128 && (nls.rope_dim == 0 || nls.rope_dim == 128) &&
              spec.rope_neox && !nls.rope_proportional && !nls.has_v_norm;
          const bool nxt_g4 =
              (nls.rope_scaling_type == model::RopeScalingType::None) &&
              !(model::layer_uses_rope_freqs(spec, nls) && d_rope_freqs != nullptr && rope_freqs_len > 0) &&
              nls.rope_base > 0.0f && spec.rope_neox &&
              ((!nls.k_eq_v && nls.head_dim == 256 && nls.rope_dim == 256 && !nls.rope_proportional) ||
               (nls.k_eq_v && nls.head_dim == 512 && nls.rope_dim == 128 && nls.rope_proportional));
          const bool nxt_packed = is_prefill_chunk && (M >= 32) && (d_w_full_f16 != nullptr) &&
                                  (d_gate_buf != nullptr) && (nxt.qkvg_rows <= 2 * max_n_ff) &&
                                  !is_blackwell_fp_type(nxt.attn_type) &&
                                  !nxt.d_bq && !nxt.d_bk && !nxt.d_bv &&
                                  (nxt_d128 || nxt_g4) &&
                                  (!nls.has_attn_gate || (is_trellis128_type(nxt.wo_type) && (nls.q_dim() % 128 == 0)));
          maybe_prefetch_vtq_strip0(nxt.attn_type, nxt.d_qkvg, nxt.qkvg_rows, spec.n_embd,
                                    nxt_packed ? nxt.qkvg_rows : nls.q_dim(),
                                    nxt.qkvg_is_sp, is_prefill_chunk, M);
        }

        if (!fuse_down_res) {
          const bool nxt_has_attn_lora =
              (l + 1 < spec.n_layer) && (static_cast<size_t>(l + 1) < gpu_lora_layers.size()) &&
              gpu_lora_layers[static_cast<size_t>(l + 1)].has_attn_in();
          const bool has_head_lora = !gpu_lora_output_head.empty();
          const bool can_fuse_next_attn =
              (!layer_has_ple) && (!nxt_has_attn_lora) && (!run_cpu_avx2) && (l + 1 < spec.n_layer) &&
              layers[l + 1].qkvg_fused && is_trellis128_type(layers[l + 1].attn_type) && (spec.n_embd % 128 == 0);
          bool nxt_two_term = false;
          const bool can_fuse_next_attn_nvfp4 =
              (!layer_has_ple) && (!nxt_has_attn_lora) && (!run_cpu_avx2) && (l + 1 < spec.n_layer) &&
              layers[l + 1].qkvg_fused &&
              can_fuse_nvfp4_w4a4(layers[l + 1].attn_type, layers[l + 1].qkvg_is_sp,
                                  layers[l + 1].qkvg_rows, spec.n_embd, M, false, nxt_two_term);
          const bool can_fuse_final =
              (!layer_has_ple) && (!has_head_lora) && (!run_cpu_avx2) && (l + 1 == spec.n_layer) &&
              (!skip_lm_head) && (!last_token_logits_only) &&
              is_trellis128_type(head_type) && (spec.n_embd % 128 == 0);
          const bool can_fuse_next_attn_f16 =
              (!layer_has_ple) && (!nxt_has_attn_lora) &&
              can_skip_f32_nvfp4 && (!run_cpu_avx2) && (l + 1 < spec.n_layer) && layers[l + 1].qkvg_fused &&
              vx::quant::nvfp4::is_nvfp4(static_cast<int>(layers[l + 1].attn_type)) && layers[l + 1].qkvg_is_sp &&
              need_wmma_f16_rot(M) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0) &&
              (d_x_rot_f16 != nullptr);
          const bool can_fuse_final_f16 =
              (!layer_has_ple) && (!has_head_lora) &&
              can_skip_f32_nvfp4 && (!run_cpu_avx2) && (l + 1 == spec.n_layer) && (!skip_lm_head) && (!last_token_logits_only) &&
              vx::quant::nvfp4::is_nvfp4(static_cast<int>(head_type)) && head_is_sp &&
              need_wmma_f16_rot(M) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0) &&
              (d_x_rot_f16 != nullptr);
          if (layer_has_ple) {
            pt0();
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd,
                d_ffn_accum, spec.n_embd,
                run_cpu_avx2 ? d_y_cpu_mapped : nullptr, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                /*block_exit_scalar_ptr=*/nullptr,
                spec.n_embd, post_eps, spec.norm_add_unit_offset);

            if (is_trellis128_type(rt.ple_inp_gate_type) && (spec.n_embd % 128 == 0)) {
              quant_fitq_act(d_x, spec.n_embd, M, spec.n_embd, !rt.ple_inp_gate_is_sp, is_vtq_type(rt.ple_inp_gate_type));
            }
            linear_gpu(rt.ple_inp_gate_type, rt.d_ple_inp_gate, rt.rb_ple_inp_gate, spec.ple_dim, spec.n_embd,
                       d_x, spec.n_embd, M, d_ple_gate, spec.ple_dim, false, false, rt.ple_inp_gate_is_sp, rt.ple_inp_gate_scale2);
            if (ll_lora != nullptr && !ll_lora->ple_inp_gate.empty()) {
              apply_gpu_lora_list(ll_lora->ple_inp_gate, d_x, spec.n_embd, M, d_ple_gate, spec.ple_dim);
            }
            const int ptot = M * spec.ple_dim;
            kern::gpu::k_ple_glu_mul<<<(ptot + 255) / 256, 256, 0, compute_stream>>>(
                d_ple_gate, d_ple_all, M, spec.ple_dim, spec.n_layer * spec.ple_dim, l * spec.ple_dim,
                spec.act == model::ActKind::GeGLU);
            if (is_trellis128_type(rt.ple_proj_type) && (spec.ple_dim % 128 == 0)) {
              quant_fitq_act(d_ple_gate, spec.ple_dim, M, spec.ple_dim, !rt.ple_proj_is_sp, is_vtq_type(rt.ple_proj_type));
            }
            linear_gpu(rt.ple_proj_type, rt.d_ple_proj, rt.rb_ple_proj, spec.n_embd, spec.ple_dim,
                       d_ple_gate, spec.ple_dim, M, d_proj_tmp, spec.n_embd, false, false, rt.ple_proj_is_sp, rt.ple_proj_scale2);
            if (ll_lora != nullptr && !ll_lora->ple_proj.empty()) {
              apply_gpu_lora_list(ll_lora->ple_proj, d_ple_gate, spec.ple_dim, M, d_proj_tmp, spec.n_embd);
            }
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd,
                d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_ple_post_norm,
                rt.d_layer_scalar, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset);
            pt1(8);
          } else if (can_fuse_next_attn) {
            pt0();
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_postnorm_res_and_fitq_act(
                compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                layers[l + 1].d_attn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                nullptr, spec.n_embd,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                is_vtq_type(layers[l + 1].attn_type));
            next_attn_pre_rotated = true;
            pt1(1);  // Fused PostFFNNorm+Res+NextAttnNorm+Rot
          } else if (can_fuse_next_attn_nvfp4) {
            pt0();
            if (kern::nvfp4_w4a4::launch_postnorm_res_rmsnorm_quant_nvfp4_sm120(
                    compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                    layers[l + 1].d_attn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                    d_w_full_f16, w_full_f16_bytes, nxt_two_term)) {
              next_attn_pre_nvfp4 = true;
            } else {
              kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                  d_x, spec.n_embd, d_ffn_accum, spec.n_embd, nullptr, 0,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                  rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            }
            pt1(1);  // Fused PostFFNNorm+Res+NextAttnNorm+QuantNVFP4
          } else if (can_fuse_final) {
            pt0();
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_postnorm_res_and_fitq_act(
                compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                d_output_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                nullptr, spec.n_embd,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                is_vtq_type(head_type));
            final_pre_rotated = true;
            pt1(8);  // Fused PostFFNNorm+Res+FinalNorm+Rot
          } else if (can_fuse_next_attn_f16 && (spec.n_embd * sizeof(float) <= 49152ull)) {
            pt0();
            if (kern::nvfp4_w4a4::launch_postnorm_res_rmsnorm_f16_sm120(
                    compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                    layers[l + 1].d_attn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                    d_x_rot_f16)) {
              next_attn_pre_cast_f16 = true;
            } else {
              kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                  d_x, spec.n_embd, d_ffn_accum, spec.n_embd, nullptr, 0,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                  rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            }
            pt1(1);  // Fused PostFFNNorm+Res+NextAttnNorm+F16
          } else if (can_fuse_final_f16 && (spec.n_embd * sizeof(float) <= 49152ull)) {
            pt0();
            if (kern::nvfp4_w4a4::launch_postnorm_res_rmsnorm_f16_sm120(
                    compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                    d_output_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                    d_x_rot_f16)) {
              final_pre_cast_f16 = true;
            } else {
              kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                  d_x, spec.n_embd, d_ffn_accum, spec.n_embd, nullptr, 0,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                  rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            }
            pt1(8);  // Fused PostFFNNorm+Res+FinalNorm+F16
          } else {
            pt0();
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd,
                d_ffn_accum, spec.n_embd,
                run_cpu_avx2 ? d_y_cpu_mapped : nullptr, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            pt1(8);  // PostNorm+Res
          }
        }

        if (d_tap_bf16 != nullptr && !tap_layer_ids.empty() &&
            (!is_prefill_chunk || prefill_tap_min_pos <= 0 || (prefix_before + M > prefill_tap_min_pos))) {
          const int num_taps = static_cast<int>(tap_layer_ids.size());
          const int tap_tot = M * spec.n_embd;
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
              k_pack_layer_tap_bf16<<<(tap_tot + 255) / 256, 256, 0, compute_stream>>>(
                  d_x, spec.n_embd, M, ts, num_taps, d_tap_bf16);
            }
          }
        }
      }

      pt0();
      // ---- 3. Final Norm + LM Head ----
      if (!skip_lm_head) {
        const int logit_rows = last_token_logits_only ? 1 : M;
        const float* d_final_in = last_token_logits_only ? (d_x + static_cast<size_t>(M - 1) * spec.n_embd) : d_x;
        const bool head_fq = is_trellis128_type(head_type);
        const bool head_vtq = is_vtq_type(head_type);
        const bool has_head_lora = !gpu_lora_output_head.empty();
        const bool head_f16_cast = (!has_head_lora) && can_skip_f32_nvfp4 &&
                                   vx::quant::nvfp4::is_nvfp4(static_cast<int>(head_type)) && head_is_sp &&
                                   need_wmma_f16_rot(logit_rows) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0);
        if (!final_pre_rotated && !final_pre_cast_f16) {
          if (head_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_final_in, spec.n_embd, d_output_norm, spec.n_embd, logit_rows,
                spec.rms_eps, spec.norm_add_unit_offset,
                has_head_lora ? d_x_norm : nullptr, spec.n_embd, nullptr, 0,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(logit_rows) ? d_x_rot_f16 : nullptr,
                head_vtq);
          } else {
            kern::gpu::k_rmsnorm_rows<<<logit_rows, 256, 0, compute_stream>>>(
                d_final_in, spec.n_embd, d_output_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                head_f16_cast ? nullptr : d_x_norm, spec.n_embd, nullptr, 0,
                head_f16_cast ? d_x_rot_f16 : nullptr);
            if (head_fq) quant_fitq_act(d_x_norm, spec.n_embd, logit_rows, spec.n_embd, /*force_need_xq=*/false, head_vtq);
          }
        }
        linear_gpu(head_type, d_output_head, head_rb, spec.n_vocab, spec.n_embd,
                   d_x_norm, spec.n_embd, logit_rows, d_logits, spec.n_vocab, false, false, head_is_sp, head_scale2,
                   final_pre_cast_f16 || ((!final_pre_rotated) && head_f16_cast));
        if (has_head_lora) {
          apply_gpu_lora_list(gpu_lora_output_head, d_x_norm, spec.n_embd, logit_rows, d_logits, spec.n_vocab);
        }
        pt1(13);  // FinalNorm+LMHead_Lin
        pt0();
        if (want_top20 || want_lse) {
          kern::gpu::launch_logit_softcap_and_topk20(
              compute_stream, d_logits, logit_rows, spec.n_vocab,
              spec.final_logit_softcap, spec.output_multiplier,
              need_host_logits, d_top20_s1_val, d_top20_s1_idx,
              d_top20_val, d_top20_idx, d_argmax,
              want_lse ? d_top20_s1_lse : nullptr,
              want_lse ? d_top20_lse : nullptr);
        } else {
          kern::gpu::launch_logit_softcap_and_argmax(
              compute_stream, d_logits, logit_rows, spec.n_vocab,
              spec.final_logit_softcap, d_argmax, spec.output_multiplier,
              need_host_logits, d_argmax_pval, d_argmax_pidx);
        }
        pt1(14);  // Argmax/Top20
        last_logits_rows = logit_rows;
        last_logits_scaled_inplace = need_host_logits;
      } else {
        pt1(13);
        last_logits_rows = 0;
        last_logits_scaled_inplace = false;
      }
      if (!is_prefill_chunk) {
        if (prof_now) {
          dec_prof_steps += 1;
          dec_prof_last_m = M;
        }
        stats.last_step_cpu_ms = step_cpu_ms;
        stats.last_step_xwait_ms = step_xw_ms;
      } else {
        if (prof_now) {
          pf_prof_chunks += 1;
          pf_prof_tokens += M;
        }
      }
    };

    // Update logit metadata BEFORE the CUDA Graph replay fast-path so `verify_specinfer_trees_gpu`
    // sees the exact row count & in-place scaling state even when `entry->exec` replays without
    // invoking `emit_gpu_forward()`.
    const int expected_logit_rows = skip_lm_head ? 0 : (last_token_logits_only ? 1 : M);
    last_logits_rows = expected_logit_rows;
    last_logits_scaled_inplace = (!skip_lm_head) && need_host_logits;

    if (full_vram_decode && !cuda_graph_disabled) {
      const DecodeGraphKey key = make_decode_graph_key(
          M, h_slots_swa != nullptr, h_slots_glob != nullptr, h_tree_mask != nullptr,
          last_token_logits_only, need_host_logits, want_top20,
          (d_tap_bf16 != nullptr && !tap_layer_ids.empty()), gpu_vtq_deq,
          kv_split_bucket, skip_lm_head, (eff_d_vision_block_id != nullptr), want_lse);

      DecodeGraphEntry* entry = nullptr;
      for (auto& g : decode_graphs) {
        if (g.key == key) { entry = &g; break; }
      }
      if (!entry && decode_graphs.size() < 48) {
        decode_graphs.push_back(DecodeGraphEntry{key, 0, nullptr});
        entry = &decode_graphs.back();
      }
      if (entry) {
        if (entry->exec) {
          AXD_CU_CK(cudaGraphLaunch(entry->exec, compute_stream));
          stats.last_step_cpu_ms = 0.0;
          stats.last_step_xwait_ms = 0.0;
          return;
        }
        if (entry->seen == 0) {
          // Run 1st call eagerly so all lazy static allocations / cudaFuncSetAttribute complete BEFORE capture!
          entry->seen = 1;
          emit_gpu_forward();
          return;
        }
        // Capture on 2nd call for this shape:
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          emit_gpu_forward();
          if (cudaStreamEndCapture(compute_stream, &graph) == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
              entry->exec = exec;
              (void)cudaGraphDestroy(graph);
              AXD_CU_CK(cudaGraphLaunch(entry->exec, compute_stream));
              stats.last_step_cpu_ms = 0.0;
              stats.last_step_xwait_ms = 0.0;
              return;
            }
            (void)cudaGraphDestroy(graph);
          }
        }
        (void)cudaGetLastError();
        cuda_graph_disabled = true;
      }
    }

    emit_gpu_forward();
  }
};

HybridDenseEngine::HybridDenseEngine(const ref::RawDenseWeights& weights,
                                     const plan::SplitPlan& split_plan,
                                     const EngineConfig& cfg) {
  if (cfg.devices.size() == 2 && !cfg.pipeline_parallel) {
    tp2_ = std::make_unique<Tp2Impl>(weights, split_plan, cfg);
  } else if (cfg.devices.size() >= 2) {
    pp_ = std::make_unique<PpImpl>(weights, split_plan, cfg);
  } else {
    EngineConfig scfg = cfg;
    if (!scfg.devices.empty()) scfg.device = scfg.devices[0];
    impl_ = std::make_unique<Impl>(weights, split_plan, scfg);
  }
}

HybridDenseEngine::~HybridDenseEngine() = default;

void HybridDenseEngine::reset_kv() {
  if (tp2_) { tp2_->reset_kv(); return; }
  if (pp_) { pp_->reset_kv(); return; }
  if (impl_->use_paged_kv && impl_->kv_pool) {
    impl_->kv_pool->reset_all();
    std::fill(impl_->slot_max_seq_since_reset.begin(), impl_->slot_max_seq_since_reset.end(), 0);
    impl_->last_batched_entries.clear();
  }
  impl_->seq_len = 0;
  impl_->max_seq_since_reset = 0;
  impl_->last_tree_m = 0;
}

void HybridDenseEngine::truncate_kv(int new_seq_len) {
  if (tp2_) { tp2_->truncate_kv(new_seq_len); return; }
  if (pp_) { pp_->truncate_kv(new_seq_len); return; }
  if (impl_->use_paged_kv && impl_->kv_pool) {
    truncate_slot(0, new_seq_len);
    return;
  }
  impl_->seq_len = std::clamp(new_seq_len, 0, impl_->seq_len);
  impl_->last_tree_m = 0;
}

bool HybridDenseEngine::can_reuse_kv_prefix(int prefix_len) const {
  if (tp2_) return tp2_->can_reuse_kv_prefix(prefix_len);
  if (pp_) return pp_->can_reuse_kv_prefix(prefix_len);
  const int cur_seq = (impl_->use_paged_kv && impl_->kv_pool) ? impl_->kv_pool->slot_seq_len(0) : impl_->seq_len;
  const int max_since = (impl_->use_paged_kv && !impl_->slot_max_seq_since_reset.empty())
                            ? impl_->slot_max_seq_since_reset[0]
                            : impl_->max_seq_since_reset;
  if (prefix_len <= 0 || prefix_len > cur_seq || prefix_len >= impl_->cfg.max_context) {
    return false;
  }
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& ls = impl_->spec.layers[l];
    const auto& rt = impl_->layers[l];
    if (!rt.use_swa_ring) continue;
    const int overwritten_end = std::max(0, max_since - rt.swa_ring_cap);
    const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
    if (overwritten_end > oldest_needed) return false;
  }
  return true;
}

int HybridDenseEngine::seq_len() const {
  if (tp2_) return tp2_->seq_len();
  if (pp_) return pp_->seq_len();
  if (impl_->use_paged_kv && impl_->kv_pool) return impl_->kv_pool->slot_seq_len(0);
  return impl_->seq_len;
}
int HybridDenseEngine::device() const {
  if (tp2_) return tp2_->device();
  if (pp_) return pp_->device();
  return impl_->cfg.device;
}
bool HybridDenseEngine::uses_int8_kv() const {
  if (tp2_) return tp2_->uses_int8_kv();
  if (pp_) return pp_->uses_int8_kv();
  return impl_->kv_int8;
}
vx::KvMode HybridDenseEngine::kv_mode() const {
  if (tp2_) return tp2_->kv_mode();
  if (pp_) return pp_->kv_mode();
  return impl_->kv_mode;
}
int HybridDenseEngine::max_slots() const {
  if (tp2_) return tp2_->max_slots();
  if (pp_) return pp_->max_slots();
  return impl_->num_slots;
}
int HybridDenseEngine::max_batched_spec_rows() const {
  if (tp2_ || pp_) return kMaxSpecWindow;
  return impl_->max_spec_rows;
}
int HybridDenseEngine::max_per_slot_prefill_chunk() const {
  if (tp2_ || pp_) return kPrefillChunkSize;
  if (impl_->n_swa_kv_layers > 0 && impl_->uniform_swa_ring_cap > impl_->max_swa_win) {
    return std::min(impl_->max_batch, impl_->uniform_swa_ring_cap - impl_->max_swa_win);
  }
  return impl_->max_batch;
}
bool HybridDenseEngine::supports_gpu_specinfer() const {
  return (tp2_ == nullptr) && (pp_ == nullptr) &&
         (impl_ != nullptr && impl_->h_specinfer_pin != nullptr && impl_->d_specinfer_buf != nullptr);
}
bool HybridDenseEngine::can_batched_prefill_slots() const {
  return (tp2_ == nullptr) && (pp_ == nullptr) &&
         (impl_ != nullptr && impl_->use_paged_kv && impl_->kv_pool != nullptr &&
          impl_->d_row_seg_start != nullptr && impl_->d_row_seg_len != nullptr);
}
bool HybridDenseEngine::uses_paged_kv() const {
  if (tp2_) return tp2_->uses_paged_kv();
  if (pp_) return pp_->uses_paged_kv();
  return impl_->use_paged_kv;
}
bool HybridDenseEngine::is_tp2() const { return tp2_ != nullptr; }
bool HybridDenseEngine::is_pipeline_parallel() const { return pp_ != nullptr; }
int HybridDenseEngine::num_devices() const {
  if (tp2_) return 2;
  if (pp_) return pp_->num_stages();
  return 1;
}
DualRankExecutor* HybridDenseEngine::tp2_executor() const {
  return tp2_ ? tp2_->executor() : nullptr;
}
const KvPagePool* HybridDenseEngine::kv_pool() const {
  if (tp2_) return tp2_->kv_pool();
  if (pp_) return pp_->kv_pool();
  return impl_->kv_pool.get();
}
KvPoolStats HybridDenseEngine::kv_pool_stats() const {
  if (tp2_) return tp2_->kv_pool_stats();
  if (pp_) return pp_->kv_pool_stats();
  return impl_->kv_pool ? impl_->kv_pool->stats() : KvPoolStats{};
}
const model::DenseModelSpec& HybridDenseEngine::spec() const {
  if (tp2_) return tp2_->spec();
  if (pp_) return pp_->spec();
  return impl_->spec;
}
const plan::SplitPlan& HybridDenseEngine::split_plan() const {
  if (tp2_) return tp2_->split_plan();
  if (pp_) return pp_->split_plan();
  return impl_->plan;
}
const EngineStats& HybridDenseEngine::stats() const {
  if (tp2_) return tp2_->stats();
  if (pp_) return pp_->stats();
  return impl_->stats;
}

int32_t HybridDenseEngine::prefill(std::span<const int32_t> prompt_tokens,
                                   float* last_logits_out,
                                   std::span<const MultimodalEmbedSpan> mm_spans,
                                   Top20Row* last_top20_out,
                                   bool want_lse) {
  if (tp2_) return tp2_->prefill(prompt_tokens, last_logits_out, mm_spans, last_top20_out, want_lse);
  if (pp_) return pp_->prefill(prompt_tokens, last_logits_out, mm_spans, last_top20_out, want_lse);
  if (impl_->use_paged_kv) {
    return prefill_slot(0, prompt_tokens, last_logits_out, mm_spans, last_top20_out, want_lse);
  }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  if (prompt_tokens.empty()) vx::fail("HybridDenseEngine::prefill: empty prompt");
  if (static_cast<int64_t>(impl_->seq_len) + static_cast<int64_t>(prompt_tokens.size()) >
      static_cast<int64_t>(impl_->cfg.max_context)) {
    vx::fail("HybridDenseEngine::prefill: prompt length {} + seq_len {} exceeds max_context {}",
             prompt_tokens.size(), impl_->seq_len, impl_->cfg.max_context);
  }
  const size_t pf_chunk_cap = static_cast<size_t>(impl_->max_batch);
  validate_prefill_mm_spans(impl_->spec.family, impl_->spec.n_embd, prompt_tokens.size(), pf_chunk_cap, mm_spans);
  const auto t0 = std::chrono::steady_clock::now();
  if (impl_->pf_prof_enabled) {
    for (int i = 0; i < 15; ++i) impl_->pf_prof_ms[i] = 0.0;
    impl_->pf_prof_chunks = 0;
    impl_->pf_prof_tokens = 0;
  }

  int32_t next_tok = 0;
  const size_t total = prompt_tokens.size();
  const bool want_t20 = (last_top20_out != nullptr);
  std::vector<MultimodalEmbedSpan> chunk_spans;
  for (size_t off = 0; off < total; ) {
    const size_t chunk_sz = plan_prefill_chunk_size(
        impl_->spec.family, off, total, impl_->seq_len, pf_chunk_cap, impl_->l2_adaptive_pf_chunk, mm_spans);
    const int chunk = static_cast<int>(chunk_sz);
    const bool is_last = (off + chunk_sz == total);
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = impl_->seq_len + i;

    chunk_spans.clear();
    const int c_lo = static_cast<int>(off);
    const int c_hi = c_lo + chunk;
    for (const auto& sp : mm_spans) {
      if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
      const int s_lo = std::max(c_lo, sp.token_offset);
      const int s_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
      if (s_lo < s_hi) {
        const size_t row_skip = static_cast<size_t>(s_lo - sp.token_offset);
        chunk_spans.push_back(MultimodalEmbedSpan{
            s_lo - c_lo,
            s_hi - s_lo,
            sp.embeds_f32 + row_skip * static_cast<size_t>(impl_->spec.n_embd),
            impl_->spec.n_embd,
            static_cast<size_t>(s_hi - s_lo) * static_cast<size_t>(impl_->spec.n_embd),
        });
      }
    }

    const int chunk_start_pos = impl_->seq_len;
    impl_->forward_body(prompt_tokens.data() + off, chunk, impl_->seq_len,
                        pos.data(), nullptr, nullptr, nullptr,
                        /*is_prefill_chunk=*/(chunk > 16),
                        /*last_token_logits_only=*/true,
                        /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                        /*want_top20=*/(is_last && want_t20),
                        /*skip_lm_head=*/(!is_last),
                        chunk_spans,
                        /*want_lse=*/(is_last && want_lse));
    impl_->seq_len += chunk;
    impl_->max_seq_since_reset = std::max(impl_->max_seq_since_reset, impl_->seq_len);
    if (impl_->on_prefill_tap_chunk && impl_->d_tap_bf16 != nullptr &&
        (impl_->prefill_tap_min_pos <= 0 || (chunk_start_pos + chunk > impl_->prefill_tap_min_pos))) {
      AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
      const size_t tap_row_elems = impl_->tap_layer_ids.size() * static_cast<size_t>(impl_->spec.n_embd);
      const int start_sub = (impl_->prefill_tap_min_pos > chunk_start_pos)
                                ? (impl_->prefill_tap_min_pos - chunk_start_pos)
                                : 0;
      for (int sub = start_sub; sub < chunk; sub += kPrefillChunkSize) {
        const int n_sub = std::min(kPrefillChunkSize, chunk - sub);
        impl_->on_prefill_tap_chunk(impl_->d_tap_bf16 + static_cast<size_t>(sub) * tap_row_elems,
                                    chunk_start_pos + sub, n_sub);
      }
    }
    if (is_last) {
      AXD_CU_CK(cudaMemcpyAsync(&next_tok, impl_->d_argmax, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
      if (want_t20) {
        AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                                  Top20Row::kK * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
        AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                                  Top20Row::kK * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
        if (want_lse) {
          AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_lse_pin, impl_->d_top20_lse,
                                    sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
        }
      }
      if (last_logits_out) {
        AXD_CU_CK(cudaMemcpyAsync(last_logits_out, impl_->d_logits,
                                  static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
      }
    }
    off += chunk_sz;
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  if (last_top20_out) {
    std::memcpy(last_top20_out->vals, impl_->h_top20_val_pin, Top20Row::kK * sizeof(float));
    std::memcpy(last_top20_out->ids, impl_->h_top20_idx_pin, Top20Row::kK * sizeof(int32_t));
    last_top20_out->lse = want_lse ? impl_->h_top20_lse_pin[0] : 0.0f;
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->stats.prefill_tokens += total;
  impl_->stats.prefill_ms += wall_ms;
  if (impl_->pf_prof_enabled && impl_->pf_prof_chunks > 0) {
    const char* names[15] = {
        "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
        "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
        "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin", "SwiGLU+Rot",
        "Down_Lin", "LMHead_Lin", "Argmax/Top20"};
    double sum_ms = 0.0;
    for (int i = 0; i < 15; ++i) sum_ms += impl_->pf_prof_ms[i];
    std::printf("[PF-PROF] total=%zu tok (%d chunks, max_batch=%d, scratch=%.1f MiB) wall=%.1f ms (%.1f tok/s) sum=%.1f ms:\n",
                total, impl_->pf_prof_chunks, impl_->max_batch, impl_->w_full_f16_bytes / 1048576.0,
                wall_ms, total * 1000.0 / wall_ms, sum_ms);
    for (int i = 0; i < 15; ++i) {
      std::printf("  %-15s %8.2f ms (%5.1f%%)\n", names[i], impl_->pf_prof_ms[i],
                  sum_ms > 0.0 ? (100.0 * impl_->pf_prof_ms[i] / sum_ms) : 0.0);
    }
  }
  return next_tok;
}

void HybridDenseEngine::release_slot(int slot_id) {
  if (tp2_) { tp2_->release_slot(slot_id); return; }
  if (pp_) { pp_->release_slot(slot_id); return; }
  if (!impl_->use_paged_kv || !impl_->kv_pool) {
    if (slot_id == 0) reset_kv();
    return;
  }
  impl_->kv_pool->release_slot(slot_id);
  if (slot_id >= 0 && static_cast<size_t>(slot_id) < impl_->slot_max_seq_since_reset.size()) {
    impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
  }
}

void HybridDenseEngine::truncate_slot(int slot_id, int new_seq_len) {
  if (tp2_) { tp2_->truncate_slot(slot_id, new_seq_len); return; }
  if (pp_) { pp_->truncate_slot(slot_id, new_seq_len); return; }
  if (!impl_->use_paged_kv || !impl_->kv_pool) {
    if (slot_id == 0) truncate_kv(new_seq_len);
    return;
  }
  impl_->kv_pool->truncate_slot(slot_id, new_seq_len);
  if (new_seq_len <= 0 && slot_id >= 0 && static_cast<size_t>(slot_id) < impl_->slot_max_seq_since_reset.size()) {
    impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
  }
}

int HybridDenseEngine::slot_seq_len(int slot_id) const {
  if (tp2_) return tp2_->slot_seq_len(slot_id);
  if (pp_) return pp_->slot_seq_len(slot_id);
  if (!impl_->use_paged_kv || !impl_->kv_pool) {
    return (slot_id == 0) ? impl_->seq_len : 0;
  }
  return impl_->kv_pool->slot_seq_len(slot_id);
}

bool HybridDenseEngine::fork_slot(int src_slot, int dst_slot) {
  if (tp2_) return tp2_->fork_slot(src_slot, dst_slot);
  if (pp_) return pp_->fork_slot(src_slot, dst_slot);
  if (!impl_->use_paged_kv || !impl_->kv_pool) return false;
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  std::vector<KvPageCopyOp> cow_ops;
  if (!impl_->kv_pool->fork_slot(src_slot, dst_slot, &cow_ops)) return false;
  impl_->execute_cow_page_ops(cow_ops);
  const int cur_len = impl_->kv_pool->slot_seq_len(src_slot);
  if (impl_->n_swa_kv_layers > 0 && cur_len > 0 && impl_->uniform_swa_ring_cap > 0) {
    const int t0 = std::max(0, cur_len - impl_->max_swa_win);
    std::vector<int2> swa_pairs;
    swa_pairs.reserve(static_cast<size_t>(cur_len - t0));
    const int src_base = src_slot * impl_->uniform_swa_ring_cap;
    const int dst_base = dst_slot * impl_->uniform_swa_ring_cap;
    for (int t = t0; t < cur_len; ++t) {
      const int off = t % impl_->uniform_swa_ring_cap;
      swa_pairs.push_back(make_int2(src_base + off, dst_base + off));
    }
    impl_->execute_kv_pair_copies(/*is_swa=*/true, swa_pairs);
  }
  impl_->slot_max_seq_since_reset[static_cast<size_t>(dst_slot)] = cur_len;
  return true;
}

void HybridDenseEngine::cache_slot_swa_snapshot(int slot_id) {
  if (tp2_) { tp2_->cache_slot_swa_snapshot(slot_id); return; }
  if (pp_) { pp_->cache_slot_swa_snapshot(slot_id); return; }
  if (!impl_->use_paged_kv || !impl_->kv_pool || impl_->num_swa_snaps <= 0 || impl_->n_swa_kv_layers <= 0) return;
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const int cur_len = impl_->kv_pool->slot_seq_len(slot_id);
  if (cur_len <= 0) return;
  const int snap_idx = impl_->kv_pool->allocate_or_update_swa_snapshot(slot_id);
  if (snap_idx < 0 || snap_idx >= impl_->num_swa_snaps) return;
  const int t0 = std::max(0, cur_len - impl_->swa_snap_cap);
  const int src_base = slot_id * impl_->uniform_swa_ring_cap;
  const int dst_base = impl_->swa_snap_base + snap_idx * impl_->swa_snap_cap;
  std::vector<int2> pairs;
  pairs.reserve(static_cast<size_t>(cur_len - t0));
  for (int t = t0; t < cur_len; ++t) {
    pairs.push_back(make_int2(src_base + (t % impl_->uniform_swa_ring_cap), dst_base + (t - t0)));
  }
  impl_->execute_kv_pair_copies(/*is_swa=*/true, pairs);
}

KvPrefixMatch HybridDenseEngine::match_and_bind_slot_prefix(int slot_id,
                                                            std::span<const int32_t> prompt_tokens,
                                                            std::span<const uint64_t> pos_mm_hashes,
                                                            int max_match_cap) {
  if (tp2_) return tp2_->match_and_bind_slot_prefix(slot_id, prompt_tokens, pos_mm_hashes, max_match_cap);
  if (pp_) return pp_->match_and_bind_slot_prefix(slot_id, prompt_tokens, pos_mm_hashes, max_match_cap);
  if (!impl_->use_paged_kv || !impl_->kv_pool) return {};
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));

  // Before attempting an in-place slot hit on hybrid SWA models, verify that `slot_id`'s circular SWA ring
  // has not wrapped past the oldest token needed by the matched prefix.
  if (impl_->n_swa_kv_layers > 0 && impl_->kv_pool->slot_seq_len(slot_id) > 0 && impl_->min_swa_win > 0) {
    const auto old_toks = impl_->kv_pool->slot_tokens(slot_id);
    const int cap = (max_match_cap >= 0)
                        ? std::min(static_cast<int>(prompt_tokens.size()), max_match_cap)
                        : static_cast<int>(prompt_tokens.size());
    int lcp = 0;
    const int lim = std::min(cap, static_cast<int>(old_toks.size()));
    while (lcp < lim && old_toks[static_cast<size_t>(lcp)] == prompt_tokens[static_cast<size_t>(lcp)]) ++lcp;
    const int max_since = impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)];
    const int overwritten_end = std::max(0, max_since - impl_->uniform_swa_ring_cap);
    const int oldest_needed = std::max(0, lcp - impl_->min_swa_win + 1);
    if (lcp > 0 && overwritten_end > oldest_needed) {
      impl_->kv_pool->release_slot(slot_id);
      impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
    }
  }

  const KvPrefixMatch m = impl_->kv_pool->match_and_bind_prefix(slot_id, prompt_tokens, pos_mm_hashes, max_match_cap);
  if (!m.in_place_slot_hit) {
    impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = m.matched_tokens;
    if (m.matched_tokens > 0 && m.swa_snapshot_idx >= 0 && impl_->n_swa_kv_layers > 0) {
      const int t0 = std::max(0, m.matched_tokens - impl_->max_swa_win);
      const int src_base = impl_->swa_snap_base + m.swa_snapshot_idx * impl_->swa_snap_cap + m.swa_snapshot_src_offset;
      const int dst_base = slot_id * impl_->uniform_swa_ring_cap;
      std::vector<int2> pairs;
      pairs.reserve(static_cast<size_t>(m.matched_tokens - t0));
      for (int t = t0; t < m.matched_tokens; ++t) {
        pairs.push_back(make_int2(src_base + (t - t0), dst_base + (t % impl_->uniform_swa_ring_cap)));
      }
      impl_->execute_kv_pair_copies(/*is_swa=*/true, pairs);
    }
  }
  return m;
}

int32_t HybridDenseEngine::prefill_slot_chunk(int slot_id,
                                              std::span<const int32_t> chunk_tokens,
                                              bool compute_last_logits,
                                              float* last_logits_out,
                                              Top20Row* last_top20_out,
                                              bool want_lse,
                                              std::span<const MultimodalEmbedSpan> chunk_mm_spans,
                                              std::span<const uint64_t> chunk_mm_hashes) {
  if (tp2_) {
    return tp2_->prefill_slot_chunk(slot_id, chunk_tokens, compute_last_logits, last_logits_out,
                                    last_top20_out, want_lse, chunk_mm_spans, chunk_mm_hashes);
  }
  if (pp_) {
    return pp_->prefill_slot_chunk(slot_id, chunk_tokens, compute_last_logits, last_logits_out,
                                   last_top20_out, want_lse, chunk_mm_spans, chunk_mm_hashes);
  }
  if (!impl_->use_paged_kv || !impl_->kv_pool) {
    if (slot_id != 0) vx::fail("HybridDenseEngine::prefill_slot_chunk: paged KV not enabled");
    return prefill(chunk_tokens, last_logits_out, chunk_mm_spans, last_top20_out, want_lse);
  }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  if (chunk_tokens.empty()) vx::fail("HybridDenseEngine::prefill_slot_chunk: empty chunk");
  const int base_seq = impl_->kv_pool->slot_seq_len(slot_id);
  if (static_cast<int64_t>(base_seq) + static_cast<int64_t>(chunk_tokens.size()) >
      static_cast<int64_t>(impl_->cfg.max_context)) {
    vx::fail("HybridDenseEngine::prefill_slot_chunk: slot {} seq_len {} + {} exceeds max_context {}",
             slot_id, base_seq, chunk_tokens.size(), impl_->cfg.max_context);
  }

  const size_t pf_chunk_cap = static_cast<size_t>(std::max(1, max_per_slot_prefill_chunk()));
  validate_prefill_mm_spans(impl_->spec.family, impl_->spec.n_embd, chunk_tokens.size(), pf_chunk_cap, chunk_mm_spans);

  std::vector<KvPageCopyOp> cow_ops;
  if (!impl_->kv_pool->ensure_capacity(slot_id, base_seq + static_cast<int>(chunk_tokens.size()), &cow_ops)) {
    vx::fail("HybridDenseEngine::prefill_slot_chunk: Paged KV pool out of physical pages on slot {}", slot_id);
  }
  impl_->execute_cow_page_ops(cow_ops);
  impl_->sync_page_table_h2d_if_dirty();

  const auto t0 = std::chrono::steady_clock::now();
  int32_t next_tok = 0;
  const size_t total = chunk_tokens.size();
  const bool want_t20 = (last_top20_out != nullptr);
  int cur_seq = base_seq;
  std::vector<MultimodalEmbedSpan> sub_spans;
  std::vector<int32_t> pos;
  std::vector<int32_t> glob_slots;
  std::vector<int32_t> swa_slots;

  kern::gpu::PagedKvParams paged{};
  paged.d_page_table = impl_->d_page_table;
  paged.page_table_stride = impl_->max_pages_per_slot;
  paged.swa_slot_stride = impl_->uniform_swa_ring_cap;
  paged.prefill_req_slot = slot_id;

  for (size_t off = 0; off < total; ) {
    const size_t sub_sz = plan_prefill_chunk_size(
        impl_->spec.family, off, total, cur_seq, pf_chunk_cap, impl_->l2_adaptive_pf_chunk, chunk_mm_spans);
    const int sub = static_cast<int>(sub_sz);
    const bool is_last = (off + sub_sz == total);
    const bool run_head = is_last && compute_last_logits;

    pos.resize(static_cast<size_t>(sub));
    glob_slots.resize(static_cast<size_t>(sub));
    if (impl_->n_swa_kv_layers > 0) swa_slots.resize(static_cast<size_t>(sub));
    const int swa_base = slot_id * impl_->uniform_swa_ring_cap;
    for (int i = 0; i < sub; ++i) {
      const int lp = cur_seq + i;
      pos[static_cast<size_t>(i)] = lp;
      glob_slots[static_cast<size_t>(i)] = impl_->kv_pool->translate_logical_pos(slot_id, lp);
      if (impl_->n_swa_kv_layers > 0) {
        swa_slots[static_cast<size_t>(i)] = swa_base + (lp % impl_->uniform_swa_ring_cap);
      }
    }

    sub_spans.clear();
    const int c_lo = static_cast<int>(off);
    const int c_hi = c_lo + sub;
    for (const auto& sp : chunk_mm_spans) {
      if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
      const int s_lo = std::max(c_lo, sp.token_offset);
      const int s_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
      if (s_lo < s_hi) {
        const size_t row_skip = static_cast<size_t>(s_lo - sp.token_offset);
        sub_spans.push_back(MultimodalEmbedSpan{
            s_lo - c_lo,
            s_hi - s_lo,
            sp.embeds_f32 + row_skip * static_cast<size_t>(impl_->spec.n_embd),
            impl_->spec.n_embd,
            static_cast<size_t>(s_hi - s_lo) * static_cast<size_t>(impl_->spec.n_embd),
        });
      }
    }

    impl_->forward_body(chunk_tokens.data() + off, sub, cur_seq,
                        pos.data(),
                        (impl_->n_swa_kv_layers > 0) ? swa_slots.data() : nullptr,
                        glob_slots.data(),
                        /*h_tree_mask=*/nullptr,
                        /*is_prefill_chunk=*/(sub > 16),
                        /*last_token_logits_only=*/true,
                        /*need_host_logits=*/(run_head && last_logits_out != nullptr),
                        /*want_top20=*/(run_head && want_t20),
                        /*skip_lm_head=*/(!run_head),
                        sub_spans,
                        /*want_lse=*/(run_head && want_lse),
                        paged);

    const std::span<const uint64_t> sub_mm_h =
        (off < chunk_mm_hashes.size())
            ? chunk_mm_hashes.subspan(off, std::min<size_t>(sub_sz, chunk_mm_hashes.size() - off))
            : std::span<const uint64_t>{};
    impl_->kv_pool->commit_tokens(slot_id, chunk_tokens.subspan(off, sub_sz), sub_mm_h);

    if (impl_->on_prefill_tap_chunk && impl_->d_tap_bf16 != nullptr &&
        (impl_->prefill_tap_min_pos <= 0 || (cur_seq + sub > impl_->prefill_tap_min_pos))) {
      AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
      const size_t tap_row_elems = impl_->tap_layer_ids.size() * static_cast<size_t>(impl_->spec.n_embd);
      const int start_sub = (impl_->prefill_tap_min_pos > cur_seq)
                                ? (impl_->prefill_tap_min_pos - cur_seq)
                                : 0;
      for (int s2 = start_sub; s2 < sub; s2 += kPrefillChunkSize) {
        const int n_sub = std::min(kPrefillChunkSize, sub - s2);
        impl_->on_prefill_tap_chunk(impl_->d_tap_bf16 + static_cast<size_t>(s2) * tap_row_elems,
                                    cur_seq + s2, n_sub);
      }
    }

    cur_seq += sub;
    impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] =
        std::max(impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)], cur_seq);

    if (run_head) {
      AXD_CU_CK(cudaMemcpyAsync(&next_tok, impl_->d_argmax, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
      if (want_t20) {
        AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                                  Top20Row::kK * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
        AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                                  Top20Row::kK * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
        if (want_lse) {
          AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_lse_pin, impl_->d_top20_lse,
                                    sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
        }
      }
      if (last_logits_out) {
        AXD_CU_CK(cudaMemcpyAsync(last_logits_out, impl_->d_logits,
                                  static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
      }
    }
    off += sub_sz;
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  if (compute_last_logits && last_top20_out) {
    std::memcpy(last_top20_out->vals, impl_->h_top20_val_pin, Top20Row::kK * sizeof(float));
    std::memcpy(last_top20_out->ids, impl_->h_top20_idx_pin, Top20Row::kK * sizeof(int32_t));
    last_top20_out->lse = want_lse ? impl_->h_top20_lse_pin[0] : 0.0f;
  }

  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.prefill_tokens += total;
  impl_->stats.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  return next_tok;
}

void HybridDenseEngine::prefill_batched_slot_chunks(std::span<const BatchedPrefillSlotChunk> chunks,
                                                    BatchedPrefillSlotResult* results_out,
                                                    float* packed_last_logits_out,
                                                    bool want_top20,
                                                    bool want_lse,
                                                    int* chunk_row_offsets_out) {
  if (chunks.empty()) return;
  if (!can_batched_prefill_slots()) {
    vx::fail("HybridDenseEngine::prefill_batched_slot_chunks: requires single-GPU Paged KV pool");
  }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const auto t0 = std::chrono::steady_clock::now();

  const int B = static_cast<int>(chunks.size());
  int M_tot = 0;
  int K_fin = 0;
  bool any_host_logits = false;
  for (int b = 0; b < B; ++b) {
    const auto& ch = chunks[static_cast<size_t>(b)];
    if (ch.slot_id < 0 || ch.slot_id >= impl_->num_slots) {
      vx::fail("prefill_batched_slot_chunks: invalid slot_id={}", ch.slot_id);
    }
    const int sub = static_cast<int>(ch.tokens.size());
    if (sub <= 0) vx::fail("prefill_batched_slot_chunks: empty chunk on slot {}", ch.slot_id);
    const int per_slot_cap = std::max(1, max_per_slot_prefill_chunk());
    if (sub > per_slot_cap) {
      vx::fail("prefill_batched_slot_chunks: slot {} chunk {} exceeds per-slot SWA/batch cap {}",
               ch.slot_id, sub, per_slot_cap);
    }
    if (chunk_row_offsets_out) chunk_row_offsets_out[b] = M_tot;
    M_tot += sub;
    if (ch.compute_last_logits) {
      ++K_fin;
      if (ch.need_host_logits && packed_last_logits_out != nullptr) any_host_logits = true;
    }
    if (results_out) {
      results_out[b] = BatchedPrefillSlotResult{};
    }
  }
  if (chunk_row_offsets_out) chunk_row_offsets_out[B] = M_tot;
  if (M_tot > impl_->max_batch) {
    vx::fail("prefill_batched_slot_chunks: M_tot={} exceeds max_batch={}", M_tot, impl_->max_batch);
  }
  if (K_fin > impl_->max_spec_rows || K_fin > kMaxBatchedSlots) {
    vx::fail("prefill_batched_slot_chunks: K_fin={} exceeds capacity", K_fin);
  }

  // 1) Ensure Paged KV capacity across all participating slots + execute any CoW page splits:
  std::vector<KvPageCopyOp> all_cow_ops;
  int32_t slot_prefix_lens[kMaxBatchedSlots] = {};
  for (int s = 0; s < impl_->num_slots && s < kMaxBatchedSlots; ++s) {
    slot_prefix_lens[s] = impl_->kv_pool->slot_seq_len(s);
  }
  for (int b = 0; b < B; ++b) {
    const auto& ch = chunks[static_cast<size_t>(b)];
    const int cur_seq = slot_prefix_lens[ch.slot_id];
    const int sub = static_cast<int>(ch.tokens.size());
    if (cur_seq + sub > impl_->cfg.max_context) {
      vx::fail("prefill_batched_slot_chunks: slot {} seq {} + {} > max_context {}",
               ch.slot_id, cur_seq, sub, impl_->cfg.max_context);
    }
    std::vector<KvPageCopyOp> cow_ops;
    if (!impl_->kv_pool->ensure_capacity(ch.slot_id, cur_seq + sub, &cow_ops)) {
      vx::fail("prefill_batched_slot_chunks: Paged KV pool exhausted on slot {}", ch.slot_id);
    }
    all_cow_ops.insert(all_cow_ops.end(), cow_ops.begin(), cow_ops.end());
  }
  impl_->execute_cow_page_ops(all_cow_ops);
  impl_->sync_page_table_h2d_if_dirty();

  // 2) Pack ragged tokens, positions, Paged Global KV & SWA Ring write slots, and segment bounds:
  std::vector<int32_t> flat_tokens(static_cast<size_t>(M_tot));
  std::vector<int32_t> flat_pos(static_cast<size_t>(M_tot));
  std::vector<int32_t> flat_glob_slots(static_cast<size_t>(M_tot));
  std::vector<int32_t> flat_swa_slots(impl_->n_swa_kv_layers > 0 ? static_cast<size_t>(M_tot) : 0);
  std::vector<int32_t> flat_req_slots(static_cast<size_t>(M_tot));
  std::vector<int32_t> flat_seg_start(static_cast<size_t>(M_tot));
  std::vector<int32_t> flat_seg_len(static_cast<size_t>(M_tot));

  int max_active_prefix = 0;
  int max_seg_len = 0;
  int cursor = 0;
  int fin_cursor = 0;
  for (int b = 0; b < B; ++b) {
    const auto& ch = chunks[static_cast<size_t>(b)];
    const int sid = ch.slot_id;
    const int sub = static_cast<int>(ch.tokens.size());
    const int cur_seq = slot_prefix_lens[sid];
    max_active_prefix = std::max(max_active_prefix, cur_seq);
    max_seg_len = std::max(max_seg_len, sub);
    const int swa_base = sid * impl_->uniform_swa_ring_cap;
    if (b < kMaxBatchedSlots) {
      impl_->h_batched_meta_pin->seg_starts[b] = cursor;
      impl_->h_batched_meta_pin->seg_lens[b] = sub;
    }

    for (int i = 0; i < sub; ++i) {
      const int g = cursor + i;
      const int lp = cur_seq + i;
      flat_tokens[static_cast<size_t>(g)] = ch.tokens[static_cast<size_t>(i)];
      flat_pos[static_cast<size_t>(g)] = lp;
      flat_glob_slots[static_cast<size_t>(g)] = impl_->kv_pool->translate_logical_pos(sid, lp);
      if (impl_->n_swa_kv_layers > 0) {
        flat_swa_slots[static_cast<size_t>(g)] = swa_base + (lp % impl_->uniform_swa_ring_cap);
      }
      flat_req_slots[static_cast<size_t>(g)] = sid;
      flat_seg_start[static_cast<size_t>(g)] = cursor;
      flat_seg_len[static_cast<size_t>(g)] = sub;
    }
    if (ch.compute_last_logits) {
      impl_->h_gather_idx_pin[fin_cursor] = cursor + sub - 1;
      if (results_out) results_out[b].logit_row_index = fin_cursor;
      ++fin_cursor;
    }
    cursor += sub;
  }

  AXD_CU_CK(cudaMemcpyAsync(impl_->d_row_req_slots, flat_req_slots.data(),
                            static_cast<size_t>(M_tot) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->compute_stream));
  AXD_CU_CK(cudaMemcpyAsync(impl_->d_row_seg_start, flat_seg_start.data(),
                            static_cast<size_t>(M_tot) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->compute_stream));
  AXD_CU_CK(cudaMemcpyAsync(impl_->d_row_seg_len, flat_seg_len.data(),
                            static_cast<size_t>(M_tot) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->compute_stream));
  AXD_CU_CK(cudaMemcpyAsync(impl_->d_slot_prefix_lens, slot_prefix_lens,
                            static_cast<size_t>(impl_->num_slots) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->compute_stream));
  const int n_segs = std::min(B, kMaxBatchedSlots);
  AXD_CU_CK(cudaMemcpyAsync(impl_->d_batched_meta->seg_starts, impl_->h_batched_meta_pin->seg_starts,
                            static_cast<size_t>(n_segs) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->compute_stream));
  AXD_CU_CK(cudaMemcpyAsync(impl_->d_batched_meta->seg_lens, impl_->h_batched_meta_pin->seg_lens,
                            static_cast<size_t>(n_segs) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->compute_stream));

  kern::gpu::PagedKvParams paged{};
  paged.d_page_table = impl_->d_page_table;
  paged.page_table_stride = impl_->max_pages_per_slot;
  paged.d_row_req_slots = impl_->d_row_req_slots;
  paged.d_slot_prefix_lens = impl_->d_slot_prefix_lens;
  paged.d_row_seg_start = impl_->d_row_seg_start;
  paged.d_row_seg_len = impl_->d_row_seg_len;
  paged.swa_slot_stride = impl_->uniform_swa_ring_cap;
  if (B <= kMaxBatchedSlots) {
    paged.num_segs = B;
    paged.max_seg_len = max_seg_len;
    paged.d_seg_starts = impl_->d_batched_meta->seg_starts;
    paged.d_seg_lens = impl_->d_batched_meta->seg_lens;
  }

  // 3) Run 1 single packed prefill pass (`skip_lm_head=true` so we don't evaluate LMHead on non-final prompt tokens!):
  impl_->forward_body(flat_tokens.data(), M_tot, max_active_prefix,
                      flat_pos.data(),
                      (impl_->n_swa_kv_layers > 0) ? flat_swa_slots.data() : nullptr,
                      flat_glob_slots.data(),
                      /*h_tree_mask=*/nullptr,
                      /*is_prefill_chunk=*/(M_tot > 16),
                      /*last_token_logits_only=*/false,
                      /*need_host_logits=*/false,
                      /*want_top20=*/false,
                      /*skip_lm_head=*/true,
                      {},
                      /*want_lse=*/false,
                      paged,
                      max_active_prefix);

  // 4) Gather ONLY the `K_fin <= 16` final rows & run FinalNorm + LMHead + Argmax/Top20 ONCE:
  if (K_fin > 0) {
    const int D = impl_->spec.n_embd;
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_gather_idx, impl_->h_gather_idx_pin,
                              static_cast<size_t>(K_fin) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, impl_->compute_stream));
    const int g_tot = K_fin * D;
    k_gather_rows_by_idx_f32<<<(g_tot + 255) / 256, 256, 0, impl_->compute_stream>>>(
        impl_->d_x, impl_->d_gather_idx, K_fin, D, impl_->d_proj_tmp);

    const bool head_fq = is_trellis128_type(impl_->head_type);
    const bool head_vtq = is_vtq_type(impl_->head_type);
    const bool has_head_lora = !impl_->gpu_lora_output_head.empty();
    const bool head_f16_cast =
        (!has_head_lora) && impl_->can_skip_f32_nvfp4 &&
        vx::quant::nvfp4::is_nvfp4(static_cast<int>(impl_->head_type)) && impl_->head_is_sp &&
        impl_->need_wmma_f16_rot(K_fin) && !impl_->cfg.exact_fp32_fitq &&
        impl_->cfg.allow_imma && ((D & 63) == 0);
    if (head_fq && (D % 128 == 0)) {
      const bool need_xq = !impl_->skip_int8_xq_for_sp();
      kern::gpu::launch_rmsnorm_and_fitq_act(
          impl_->compute_stream, impl_->d_proj_tmp, D, impl_->d_output_norm, D, K_fin,
          impl_->spec.rms_eps, impl_->spec.norm_add_unit_offset,
          has_head_lora ? impl_->d_x_norm : nullptr, D, nullptr, 0,
          need_xq ? impl_->d_xq : nullptr,
          impl_->cfg.exact_fp32_fitq ? impl_->d_x_rot : nullptr,
          impl_->cfg.exact_fp32_fitq ? impl_->d_x_sum : nullptr,
          impl_->need_wmma_f16_rot(K_fin) ? impl_->d_x_rot_f16 : nullptr,
          head_vtq);
    } else {
      kern::gpu::k_rmsnorm_rows<<<K_fin, 256, 0, impl_->compute_stream>>>(
          impl_->d_proj_tmp, D, impl_->d_output_norm, D,
          impl_->spec.rms_eps, impl_->spec.norm_add_unit_offset,
          head_f16_cast ? nullptr : impl_->d_x_norm, D, nullptr, 0,
          head_f16_cast ? impl_->d_x_rot_f16 : nullptr);
      if (head_fq) impl_->quant_fitq_act(impl_->d_x_norm, D, K_fin, D, false, head_vtq);
    }
    impl_->linear_gpu(impl_->head_type, impl_->d_output_head, impl_->head_rb,
                      impl_->spec.n_vocab, D, impl_->d_x_norm, D, K_fin,
                      impl_->d_logits, impl_->spec.n_vocab, false, false,
                      impl_->head_is_sp, impl_->head_scale2, head_f16_cast);
    if (has_head_lora) {
      impl_->apply_gpu_lora_list(impl_->gpu_lora_output_head, impl_->d_x_norm, D, K_fin,
                                 impl_->d_logits, impl_->spec.n_vocab);
    }
    const bool want_t20 = want_top20 || want_lse;
    if (want_t20) {
      kern::gpu::launch_logit_softcap_and_topk20(
          impl_->compute_stream, impl_->d_logits, K_fin, impl_->spec.n_vocab,
          impl_->spec.final_logit_softcap, impl_->spec.output_multiplier,
          any_host_logits, impl_->d_top20_s1_val, impl_->d_top20_s1_idx,
          impl_->d_top20_val, impl_->d_top20_idx, impl_->d_argmax,
          want_lse ? impl_->d_top20_s1_lse : nullptr,
          want_lse ? impl_->d_top20_lse : nullptr);
    } else {
      kern::gpu::launch_logit_softcap_and_argmax(
          impl_->compute_stream, impl_->d_logits, K_fin, impl_->spec.n_vocab,
          impl_->spec.final_logit_softcap, impl_->d_argmax, impl_->spec.output_multiplier,
          any_host_logits, impl_->d_argmax_pval, impl_->d_argmax_pidx);
    }
    impl_->last_logits_rows = K_fin;
    impl_->last_logits_scaled_inplace = any_host_logits;

    AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                              static_cast<size_t>(K_fin) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
    if (want_t20) {
      const size_t k_cnt = static_cast<size_t>(K_fin) * Top20Row::kK;
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                                k_cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                                k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
      if (want_lse) {
        AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_lse_pin, impl_->d_top20_lse,
                                  static_cast<size_t>(K_fin) * sizeof(float),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
      }
    }
    if (any_host_logits && packed_last_logits_out) {
      for (int b = 0; b < B; ++b) {
        const auto& ch = chunks[static_cast<size_t>(b)];
        if (ch.compute_last_logits && ch.need_host_logits && results_out) {
          const int fi = results_out[b].logit_row_index;
          if (fi >= 0) {
            AXD_CU_CK(cudaMemcpyAsync(
                packed_last_logits_out + static_cast<size_t>(fi) * impl_->spec.n_vocab,
                impl_->d_logits + static_cast<size_t>(fi) * impl_->spec.n_vocab,
                static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                cudaMemcpyDeviceToHost, impl_->compute_stream));
          }
        }
      }
    }
  } else {
    impl_->last_logits_rows = 0;
    impl_->last_logits_scaled_inplace = false;
  }

  for (int b = 0; b < B; ++b) {
    const auto& ch = chunks[static_cast<size_t>(b)];
    const int sid = ch.slot_id;
    const int sub = static_cast<int>(ch.tokens.size());
    impl_->kv_pool->commit_tokens(sid, ch.tokens, ch.mm_hashes);
    impl_->slot_max_seq_since_reset[static_cast<size_t>(sid)] =
        std::max(impl_->slot_max_seq_since_reset[static_cast<size_t>(sid)], slot_prefix_lens[sid] + sub);
  }

  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  if (K_fin > 0 && results_out) {
    const bool want_t20 = want_top20 || want_lse;
    for (int b = 0; b < B; ++b) {
      const int fi = results_out[b].logit_row_index;
      if (fi >= 0 && fi < K_fin) {
        results_out[b].argmax_token = impl_->h_argmax_pin[fi];
        if (want_t20) {
          std::memcpy(results_out[b].top20.vals,
                      impl_->h_top20_val_pin + static_cast<size_t>(fi) * Top20Row::kK,
                      Top20Row::kK * sizeof(float));
          std::memcpy(results_out[b].top20.ids,
                      impl_->h_top20_idx_pin + static_cast<size_t>(fi) * Top20Row::kK,
                      Top20Row::kK * sizeof(int32_t));
          results_out[b].top20.lse = want_lse ? impl_->h_top20_lse_pin[fi] : 0.0f;
        }
      }
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.prefill_tokens += static_cast<uint64_t>(M_tot);
  impl_->stats.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int32_t HybridDenseEngine::prefill_slot(int slot_id,
                                        std::span<const int32_t> prompt_tokens,
                                        float* last_logits_out,
                                        std::span<const MultimodalEmbedSpan> mm_spans,
                                        Top20Row* last_top20_out,
                                        bool want_lse) {
  if (tp2_) return tp2_->prefill_slot(slot_id, prompt_tokens, last_logits_out, mm_spans, last_top20_out, want_lse);
  if (pp_) return pp_->prefill_slot(slot_id, prompt_tokens, last_logits_out, mm_spans, last_top20_out, want_lse);
  if (!impl_->use_paged_kv || !impl_->kv_pool) {
    if (slot_id != 0) vx::fail("HybridDenseEngine::prefill_slot: paged KV not enabled");
    return prefill(prompt_tokens, last_logits_out, mm_spans, last_top20_out, want_lse);
  }
  // When starting a fresh prompt >= 64 tokens on a hybrid-SWA multi-slot pool (without multimodal spans),
  // automatically snapshot SWA at the aligned 64-token prefix boundary so peer slots get cross-slot Radix hits!
  const size_t total = prompt_tokens.size();
  if (impl_->num_swa_snaps > 0 && impl_->n_swa_kv_layers > 0 && mm_spans.empty() &&
      impl_->kv_pool->slot_seq_len(slot_id) == 0 && total >= kKvPageTokens) {
    const size_t aligned = (total / kKvPageTokens) * kKvPageTokens;
    if (aligned < total) {
      (void)prefill_slot_chunk(slot_id, prompt_tokens.subspan(0, aligned), /*compute_last_logits=*/false);
      cache_slot_swa_snapshot(slot_id);
      return prefill_slot_chunk(slot_id, prompt_tokens.subspan(aligned), /*compute_last_logits=*/true,
                                last_logits_out, last_top20_out, want_lse);
    }
    const int32_t tok = prefill_slot_chunk(slot_id, prompt_tokens, /*compute_last_logits=*/true,
                                           last_logits_out, last_top20_out, want_lse);
    cache_slot_swa_snapshot(slot_id);
    return tok;
  }
  return prefill_slot_chunk(slot_id, prompt_tokens, /*compute_last_logits=*/true,
                            last_logits_out, last_top20_out, want_lse, mm_spans);
}

int32_t HybridDenseEngine::decode_one(int32_t token_id, float* logits_out) {
  if (tp2_) return tp2_->decode_one(token_id, logits_out);
  if (pp_) return pp_->decode_one(token_id, logits_out);
  if (impl_->use_paged_kv) {
    BatchedSlotTree bst;
    bst.slot_id = 0;
    bst.tree.tokens = {token_id};
    bst.tree.parent = {-1};
    int32_t next_tok = 0;
    evaluate_batched_trees(std::span<const BatchedSlotTree>(&bst, 1), &next_tok, logits_out, nullptr, false);
    const int32_t keep0 = 0;
    BatchedSlotCommit bsc{0, std::span<const int32_t>(&keep0, 1)};
    if (!commit_batched_trees(std::span<const BatchedSlotCommit>(&bsc, 1))) {
      vx::fail("HybridDenseEngine::decode_one: Paged KV pool exhausted on slot 0");
    }
    return next_tok;
  }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  if (impl_->seq_len >= impl_->cfg.max_context) {
    vx::fail("HybridDenseEngine::decode_one: seq_len {} reached max_context {}",
             impl_->seq_len, impl_->cfg.max_context);
  }
  const auto t0 = std::chrono::steady_clock::now();
  const int32_t pos = impl_->seq_len;
  impl_->forward_body(&token_id, 1, impl_->seq_len, &pos, nullptr, nullptr, nullptr,
                      /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr));
  AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, impl_->compute_stream));
  if (logits_out) {
    AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  const int32_t next_tok = impl_->h_argmax_pin[0];
  impl_->seq_len += 1;
  impl_->max_seq_since_reset = std::max(impl_->max_seq_since_reset, impl_->seq_len);

  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_steps += 1;
  impl_->stats.decode_tokens += 1;
  impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  return next_tok;
}

void HybridDenseEngine::evaluate_tree(const TreeWindow& tree,
                                      int32_t* argmax_per_node,
                                      float* logits_out,
                                      Top20Row* top20_out,
                                      bool want_lse) {
  if (tp2_) { tp2_->evaluate_tree(tree, argmax_per_node, logits_out, top20_out, want_lse); return; }
  if (pp_) { pp_->evaluate_tree(tree, argmax_per_node, logits_out, top20_out, want_lse); return; }
  if (impl_->use_paged_kv) {
    BatchedSlotTree bst{0, tree};
    evaluate_batched_trees(std::span<const BatchedSlotTree>(&bst, 1), argmax_per_node, logits_out, top20_out, want_lse);
    return;
  }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const int M = static_cast<int>(tree.tokens.size());
  if (M <= 0 || M > kMaxSpecWindow) {
    vx::fail("HybridDenseEngine::evaluate_tree: M={} out of [1, {}]", M, kMaxSpecWindow);
  }
  if (static_cast<int>(tree.parent.size()) != M) {
    vx::fail("HybridDenseEngine::evaluate_tree: parent.size() != tokens.size()");
  }
  if (impl_->seq_len >= impl_->cfg.max_context) {
    vx::fail("HybridDenseEngine::evaluate_tree: seq_len {} reached max_context {}",
             impl_->seq_len, impl_->cfg.max_context);
  }
  if (static_cast<int64_t>(impl_->seq_len) + M >
      static_cast<int64_t>(impl_->cfg.max_context) + kMaxSpecWindow) {
    vx::fail("HybridDenseEngine::evaluate_tree: seq_len {} + M {} exceeds KV buffer capacity",
             impl_->seq_len, M);
  }

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> depth(static_cast<size_t>(M), 0);
  std::vector<int32_t> pos(static_cast<size_t>(M), 0);
  std::vector<uint32_t> mask(static_cast<size_t>(M), 0u);
  impl_->last_slots_swa.resize(static_cast<size_t>(M));
  impl_->last_slots_glob.resize(static_cast<size_t>(M));

  int swa_ring = std::max(1024, kPrefillChunkSize);
  for (size_t l = 0; l < impl_->spec.layers.size(); ++l) {
    if (impl_->layers[l].use_swa_ring && impl_->layers[l].swa_ring_cap > 0) {
      swa_ring = impl_->layers[l].swa_ring_cap;
      break;
    }
  }

  for (int m = 0; m < M; ++m) {
    if (m == 0) {
      depth[0] = 0;
      mask[0] = 1u;
    } else {
      const int p = tree.parent[static_cast<size_t>(m)];
      if (p < 0 || p >= m) vx::fail("evaluate_tree: invalid parent[{}] = {}", m, p);
      depth[static_cast<size_t>(m)] = depth[static_cast<size_t>(p)] + 1;
      mask[static_cast<size_t>(m)] = mask[static_cast<size_t>(p)] | (1u << m);
    }
    pos[static_cast<size_t>(m)] = impl_->seq_len + depth[static_cast<size_t>(m)];
    impl_->last_slots_swa[static_cast<size_t>(m)] = swa_ring + m;
    impl_->last_slots_glob[static_cast<size_t>(m)] = impl_->seq_len + m;
  }
  impl_->last_tree_m = M;

  const bool want_top20 = (top20_out != nullptr);
  impl_->forward_body(tree.tokens.data(), M, impl_->seq_len,
                      pos.data(), impl_->last_slots_swa.data(), impl_->last_slots_glob.data(),
                      mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr),
                      want_top20, /*skip_lm_head=*/false, {}, want_lse);

  if (argmax_per_node) {
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                              static_cast<size_t>(M) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  if (want_top20) {
    const size_t k_cnt = static_cast<size_t>(M) * kern::gpu::kTopK20;
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                              k_cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                              k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
    if (want_lse) {
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_lse_pin, impl_->d_top20_lse,
                                static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
  }
  if (logits_out) {
    AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(M) * impl_->spec.n_vocab * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  if (argmax_per_node) {
    std::memcpy(argmax_per_node, impl_->h_argmax_pin, static_cast<size_t>(M) * sizeof(int32_t));
  }
  if (want_top20) {
    for (int m = 0; m < M; ++m) {
      std::memcpy(top20_out[m].vals, impl_->h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK,
                  Top20Row::kK * sizeof(float));
      std::memcpy(top20_out[m].ids, impl_->h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK,
                  Top20Row::kK * sizeof(int32_t));
      top20_out[m].lse = want_lse ? impl_->h_top20_lse_pin[m] : 0.0f;
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_steps += 1;
  impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::commit_tree_path(std::span<const int32_t> accepted_nodes) {
  if (tp2_) { tp2_->commit_tree_path(accepted_nodes); return; }
  if (pp_) { pp_->commit_tree_path(accepted_nodes); return; }
  if (accepted_nodes.empty()) return;
  if (impl_->use_paged_kv) {
    BatchedSlotCommit bsc{0, accepted_nodes};
    if (!commit_batched_trees(std::span<const BatchedSlotCommit>(&bsc, 1))) {
      vx::fail("HybridDenseEngine::commit_tree_path: Paged KV pool exhausted on slot 0");
    }
    return;
  }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const int K = static_cast<int>(accepted_nodes.size());
  if (K > kMaxSpecWindow) vx::fail("commit_tree_path: accepted_nodes.size() {} > {}", K, kMaxSpecWindow);
  if (impl_->seq_len + K > impl_->cfg.max_context) {
    vx::fail("commit_tree_path: seq_len {} + K {} exceeds max_context {}",
             impl_->seq_len, K, impl_->cfg.max_context);
  }
  TreeCommitPlan32 cplan{};
  cplan.seq_base = impl_->seq_len;
  for (int step = 0; step < K; ++step) {
    const int node = accepted_nodes[static_cast<size_t>(step)];
    if (node < 0 || node >= impl_->last_tree_m) vx::fail("commit_tree_path: node {} out of range", node);
    cplan.src_swa[step] = impl_->last_slots_swa[static_cast<size_t>(node)];
    cplan.src_glob[step] = impl_->last_slots_glob[static_cast<size_t>(node)];
  }
  const int work_elems = vx::is_nvfp4_kv(impl_->kv_mode) ? ((impl_->max_kv_dim + 1) >> 1) : impl_->max_kv_dim;
  const int max_kv_blocks = (work_elems + 255) / 256;
  const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                  static_cast<unsigned>(impl_->spec.n_layer));
  if (vx::is_nvfp4_kv(impl_->kv_mode)) {
    k_commit_kv_all_layers<2><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
  } else if (impl_->kv_int8) {
    k_commit_kv_all_layers<1><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
  } else {
    k_commit_kv_all_layers<0><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
  }
  impl_->seq_len += K;
  impl_->max_seq_since_reset = std::max(impl_->max_seq_since_reset, impl_->seq_len);
  impl_->stats.decode_tokens += accepted_nodes.size();
}

void HybridDenseEngine::evaluate_batched_trees(std::span<const BatchedSlotTree> slot_trees,
                                               int32_t* argmax_out,
                                               float* logits_out,
                                               Top20Row* top20_out,
                                               bool want_lse) {
  if (tp2_) { tp2_->evaluate_batched_trees(slot_trees, argmax_out, logits_out, top20_out, want_lse); return; }
  if (pp_) { pp_->evaluate_batched_trees(slot_trees, argmax_out, logits_out, top20_out, want_lse); return; }
  if (slot_trees.empty()) return;
  if (!impl_->use_paged_kv || !impl_->kv_pool) {
    if (slot_trees.size() == 1 && slot_trees[0].slot_id == 0) {
      evaluate_tree(slot_trees[0].tree, argmax_out, logits_out, top20_out, want_lse);
      return;
    }
    vx::fail("HybridDenseEngine::evaluate_batched_trees: requires enable_paged_kv or max_slots > 1");
  }

  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  int M_total = 0;
  for (const auto& st : slot_trees) {
    if (st.slot_id < 0 || st.slot_id >= impl_->num_slots) {
      vx::fail("evaluate_batched_trees: invalid slot_id={} (max_slots={})", st.slot_id, impl_->num_slots);
    }
    const int mb = static_cast<int>(st.tree.tokens.size());
    if (mb <= 0 || mb > kMaxSpecWindow || static_cast<int>(st.tree.parent.size()) != mb) {
      vx::fail("evaluate_batched_trees: invalid tree (mb={}) on slot {}", mb, st.slot_id);
    }
    M_total += mb;
  }
  if (M_total <= 0 || M_total > impl_->max_spec_rows) {
    vx::fail("evaluate_batched_trees: M_total={} out of [1, {}]", M_total, impl_->max_spec_rows);
  }

  const auto t0 = std::chrono::steady_clock::now();
  impl_->sync_page_table_h2d_if_dirty();

  BatchedDecodeStepMeta* const meta = impl_->h_batched_meta_pin;
  impl_->last_slots_glob.resize(static_cast<size_t>(M_total));
  impl_->last_slots_swa.resize(static_cast<size_t>(M_total));
  impl_->last_batched_entries.clear();
  impl_->last_batched_entries.reserve(slot_trees.size());

  for (int s = 0; s < kMaxBatchedSlots; ++s) {
    meta->slot_prefix_lens[s] = (s < impl_->num_slots) ? impl_->kv_pool->slot_seq_len(s) : 0;
  }
  int max_active_prefix = 0;
  int max_seg_len = 0;
  int row_off = 0;
  int seg_idx = 0;
  int32_t local_depth[kMaxSpecWindow] = {};
  for (const auto& st : slot_trees) {
    const int sid = st.slot_id;
    const int s_pref = meta->slot_prefix_lens[sid];
    max_active_prefix = std::max(max_active_prefix, s_pref);
    const int mb = static_cast<int>(st.tree.tokens.size());
    max_seg_len = std::max(max_seg_len, mb);
    if (seg_idx < kMaxBatchedSlots) {
      meta->seg_starts[seg_idx] = row_off;
      meta->seg_lens[seg_idx] = mb;
      ++seg_idx;
    }
    for (int m = 0; m < mb; ++m) {
      const int g = row_off + m;
      meta->tokens[g] = st.tree.tokens[static_cast<size_t>(m)];
      meta->row_req_slots[g] = sid;
      meta->row_seg_start[g] = row_off;
      meta->row_seg_len[g] = mb;
      if (m == 0) {
        local_depth[0] = 0;
        meta->tree_mask[g] = 1u;
      } else {
        const int p = st.tree.parent[static_cast<size_t>(m)];
        if (p < 0 || p >= m) vx::fail("evaluate_batched_trees: invalid parent[{}]={} on slot {}", m, p, sid);
        local_depth[m] = local_depth[p] + 1;
        meta->tree_mask[g] = meta->tree_mask[row_off + p] | (1u << m);
      }
      meta->positions[g] = s_pref + local_depth[m];
      const int32_t g_slot = impl_->glob_scratch_base + g;
      const int32_t s_slot = impl_->swa_scratch_base + g;
      meta->slots_glob[g] = g_slot;
      meta->slots_swa[g] = s_slot;
      impl_->last_slots_glob[static_cast<size_t>(g)] = g_slot;
      impl_->last_slots_swa[static_cast<size_t>(g)] = s_slot;
    }
    impl_->last_batched_entries.push_back(
        Impl::PendingSlotBatchEntry{sid, row_off, mb, st.tree.tokens});
    row_off += mb;
  }
  impl_->last_tree_m = M_total;

  AXD_CU_CK(cudaMemcpyAsync(impl_->d_batched_meta, meta,
                            sizeof(BatchedDecodeStepMeta),
                            cudaMemcpyHostToDevice, impl_->compute_stream));

  kern::gpu::PagedKvParams paged{};
  paged.d_page_table = impl_->d_page_table;
  paged.page_table_stride = impl_->max_pages_per_slot;
  paged.d_row_req_slots = impl_->d_batched_meta->row_req_slots;
  paged.d_slot_prefix_lens = impl_->d_batched_meta->slot_prefix_lens;
  paged.d_row_seg_start = impl_->d_batched_meta->row_seg_start;
  paged.d_row_seg_len = impl_->d_batched_meta->row_seg_len;
  paged.swa_slot_stride = impl_->uniform_swa_ring_cap;
  paged.num_segs = seg_idx;
  paged.max_seg_len = max_seg_len;
  paged.d_seg_starts = impl_->d_batched_meta->seg_starts;
  paged.d_seg_lens = impl_->d_batched_meta->seg_lens;

  const bool want_top20 = (top20_out != nullptr);
  impl_->forward_body(meta->tokens, M_total, max_active_prefix,
                      meta->positions,
                      (impl_->n_swa_kv_layers > 0) ? meta->slots_swa : nullptr,
                      meta->slots_glob,
                      meta->tree_mask,
                      /*is_prefill_chunk=*/false,
                      /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr),
                      want_top20,
                      /*skip_lm_head=*/false,
                      {},
                      want_lse,
                      paged,
                      max_active_prefix,
                      /*pre_staged_batched_meta=*/true);

  if (argmax_out) {
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                              static_cast<size_t>(M_total) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  if (want_top20) {
    const size_t k_cnt = static_cast<size_t>(M_total) * kern::gpu::kTopK20;
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                              k_cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                              k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
    if (want_lse) {
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_lse_pin, impl_->d_top20_lse,
                                static_cast<size_t>(M_total) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
  }
  if (logits_out) {
    AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(M_total) * impl_->spec.n_vocab * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  if (argmax_out) {
    std::memcpy(argmax_out, impl_->h_argmax_pin, static_cast<size_t>(M_total) * sizeof(int32_t));
  }
  if (want_top20) {
    for (int m = 0; m < M_total; ++m) {
      std::memcpy(top20_out[m].vals, impl_->h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK,
                  Top20Row::kK * sizeof(float));
      std::memcpy(top20_out[m].ids, impl_->h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK,
                  Top20Row::kK * sizeof(int32_t));
      top20_out[m].lse = want_lse ? impl_->h_top20_lse_pin[m] : 0.0f;
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_steps += 1;
  impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool HybridDenseEngine::verify_specinfer_trees_gpu(std::span<const GpuSpecInferSlotReq> reqs,
                                                   std::span<const int32_t> sparse_ids,
                                                   std::span<const float> sparse_probs,
                                                   GpuSpecInferSlotOut* out) {
  if (reqs.empty()) return true;
  if (!supports_gpu_specinfer() || out == nullptr) return false;
  const int B = static_cast<int>(reqs.size());
  if (B > kMaxBatchedSlots) return false;
  if (sparse_ids.size() != sparse_probs.size() || sparse_ids.size() > static_cast<size_t>(kMaxBatchedSpecRows * 32)) {
    return false;
  }
  int max_stat_row = 0;
  bool any_stage1_elig = false;
  for (int b = 0; b < B; ++b) {
    const auto& r = reqs[static_cast<size_t>(b)];
    if (r.node_count <= 0 || r.node_count > kMaxSpecWindow || r.row_offset < 0 ||
        r.row_offset + r.node_count > impl_->last_logits_rows) {
      return false;
    }
    const bool filt = (r.min_p > 0.0f && r.min_p < 1.0f) ||
                      (r.top_k > 0 && r.top_k < impl_->spec.n_vocab) ||
                      (r.top_p > 0.0f && r.top_p < 1.0f);
    if (!filt && r.row_offset + r.node_count <= kern::gpu::kSpecInferMaxStatRows) {
      any_stage1_elig = true;
      max_stat_row = std::max(max_stat_row, r.row_offset + r.node_count);
    }
  }

  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  std::memcpy(impl_->h_specinfer_pin->reqs, reqs.data(), static_cast<size_t>(B) * sizeof(GpuSpecInferSlotReq));
  const bool have_sp = !sparse_ids.empty();
  if (have_sp) {
    std::memcpy(impl_->h_specinfer_pin->sparse_ids, sparse_ids.data(), sparse_ids.size() * sizeof(int32_t));
    std::memcpy(impl_->h_specinfer_pin->sparse_probs, sparse_probs.data(), sparse_probs.size() * sizeof(float));
  }
  const bool use_stage1 = any_stage1_elig && (max_stat_row > 0) && (impl_->spec.n_vocab >= 2048);
  if (use_stage1) {
    std::fill_n(impl_->h_specinfer_pin->row_stats.row_req_idx, max_stat_row, -1);
    for (int b = 0; b < B; ++b) {
      const auto& r = reqs[static_cast<size_t>(b)];
      const bool filt = (r.min_p > 0.0f && r.min_p < 1.0f) ||
                        (r.top_k > 0 && r.top_k < impl_->spec.n_vocab) ||
                        (r.top_p > 0.0f && r.top_p < 1.0f);
      if (!filt && r.row_offset + r.node_count <= max_stat_row) {
        for (int j = 0; j < r.node_count; ++j) {
          impl_->h_specinfer_pin->row_stats.row_req_idx[r.row_offset + j] = b;
        }
      }
    }
  }

  AXD_CU_CK(cudaMemcpyAsync(impl_->d_specinfer_buf->reqs, impl_->h_specinfer_pin->reqs,
                            static_cast<size_t>(B) * sizeof(kern::gpu::GpuSpecInferKernelReq),
                            cudaMemcpyHostToDevice, impl_->compute_stream));
  if (use_stage1) {
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_specinfer_buf->row_stats.row_req_idx,
                              impl_->h_specinfer_pin->row_stats.row_req_idx,
                              static_cast<size_t>(max_stat_row) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, impl_->compute_stream));
  }
  if (have_sp) {
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_specinfer_buf->sparse_ids, impl_->h_specinfer_pin->sparse_ids,
                              sparse_ids.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_specinfer_buf->sparse_probs, impl_->h_specinfer_pin->sparse_probs,
                              sparse_probs.size() * sizeof(float),
                              cudaMemcpyHostToDevice, impl_->compute_stream));
  }

  kern::gpu::launch_specinfer_verify_sample_gpu(
      impl_->compute_stream,
      impl_->d_logits,
      impl_->spec.n_vocab,
      impl_->spec.final_logit_softcap,
      impl_->spec.output_multiplier,
      impl_->last_logits_scaled_inplace,
      impl_->d_specinfer_buf->reqs,
      B,
      have_sp ? impl_->d_specinfer_buf->sparse_ids : nullptr,
      have_sp ? impl_->d_specinfer_buf->sparse_probs : nullptr,
      impl_->d_specinfer_buf->outs,
      use_stage1 ? &impl_->d_specinfer_buf->row_stats : nullptr,
      use_stage1 ? max_stat_row : 0);

  AXD_CU_CK(cudaMemcpyAsync(impl_->h_specinfer_pin->outs, impl_->d_specinfer_buf->outs,
                            static_cast<size_t>(B) * sizeof(kern::gpu::GpuSpecInferKernelOut),
                            cudaMemcpyDeviceToHost, impl_->compute_stream));
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  std::memcpy(out, impl_->h_specinfer_pin->outs, static_cast<size_t>(B) * sizeof(GpuSpecInferSlotOut));
  return true;
}

bool HybridDenseEngine::commit_batched_trees(std::span<const BatchedSlotCommit> commits) {
  if (tp2_) return tp2_->commit_batched_trees(commits);
  if (pp_) return pp_->commit_batched_trees(commits);
  if (commits.empty()) return true;
  if (!impl_->use_paged_kv || !impl_->kv_pool) {
    if (commits.size() == 1 && commits[0].slot_id == 0) {
      commit_tree_path(commits[0].accepted_local_nodes);
      return true;
    }
    return false;
  }

  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  std::vector<KvPageCopyOp> all_cow_ops;
  std::vector<int2> glob_pairs;
  std::vector<int2> swa_pairs;
  glob_pairs.reserve(static_cast<size_t>(impl_->max_spec_rows));
  swa_pairs.reserve(static_cast<size_t>(impl_->max_spec_rows));
  uint64_t total_accepted = 0;

  // Phase 1 (Read-Only Atomic Pre-Flight): validate every slot and verify total physical KV pages fit
  // BEFORE mutating ANY slot's page table or `seq_len` (prevents partial-commit KV desync on pool exhaustion!).
  int batch_pages_needed = 0;
  for (const auto& cm : commits) {
    if (cm.accepted_local_nodes.empty()) continue;
    const Impl::PendingSlotBatchEntry* ent = nullptr;
    for (const auto& e : impl_->last_batched_entries) {
      if (e.slot_id == cm.slot_id) { ent = &e; break; }
    }
    if (!ent) vx::fail("commit_batched_trees: slot {} was not in last evaluate_batched_trees", cm.slot_id);
    const int K = static_cast<int>(cm.accepted_local_nodes.size());
    const int old_len = impl_->kv_pool->slot_seq_len(cm.slot_id);
    if (old_len + K > impl_->cfg.max_context) {
      vx::fail("commit_batched_trees: slot {} seq_len {} + {} exceeds max_context {}",
               cm.slot_id, old_len, K, impl_->cfg.max_context);
    }
    for (int step = 0; step < K; ++step) {
      const int loc = cm.accepted_local_nodes[static_cast<size_t>(step)];
      if (loc < 0 || loc >= ent->node_count) {
        vx::fail("commit_batched_trees: local node {} out of [0, {}) on slot {}", loc, ent->node_count, cm.slot_id);
      }
    }
    const int need = impl_->kv_pool->pages_needed_for_capacity(cm.slot_id, old_len + K);
    if (need < 0) return false;
    batch_pages_needed += need;
  }
  if (batch_pages_needed > impl_->kv_pool->available_allocatable_pages()) {
    return false;
  }

  // Phase 2 (Atomic Commit): guaranteed sufficient pages for all slots.
  for (const auto& cm : commits) {
    if (cm.accepted_local_nodes.empty()) continue;
    const Impl::PendingSlotBatchEntry* ent = nullptr;
    for (const auto& e : impl_->last_batched_entries) {
      if (e.slot_id == cm.slot_id) { ent = &e; break; }
    }
    const int K = static_cast<int>(cm.accepted_local_nodes.size());
    const int old_len = impl_->kv_pool->slot_seq_len(cm.slot_id);
    std::vector<KvPageCopyOp> cow_ops;
    if (!impl_->kv_pool->ensure_capacity(cm.slot_id, old_len + K, &cow_ops)) {
      vx::fail("commit_batched_trees: unexpected KV pool exhaustion after atomic pre-flight on slot {}", cm.slot_id);
    }
    all_cow_ops.insert(all_cow_ops.end(), cow_ops.begin(), cow_ops.end());

    std::vector<int32_t> acc_toks(static_cast<size_t>(K));
    const int swa_base = cm.slot_id * impl_->uniform_swa_ring_cap;
    for (int step = 0; step < K; ++step) {
      const int loc = cm.accepted_local_nodes[static_cast<size_t>(step)];
      const int g = ent->row_offset + loc;
      acc_toks[static_cast<size_t>(step)] = ent->tokens[static_cast<size_t>(loc)];
      const int lp = old_len + step;
      glob_pairs.push_back(make_int2(impl_->last_slots_glob[static_cast<size_t>(g)],
                                     impl_->kv_pool->translate_logical_pos(cm.slot_id, lp)));
      if (impl_->n_swa_kv_layers > 0) {
        swa_pairs.push_back(make_int2(impl_->last_slots_swa[static_cast<size_t>(g)],
                                      swa_base + (lp % impl_->uniform_swa_ring_cap)));
      }
    }
    impl_->kv_pool->commit_tokens(cm.slot_id, acc_toks);
    impl_->slot_max_seq_since_reset[static_cast<size_t>(cm.slot_id)] =
        std::max(impl_->slot_max_seq_since_reset[static_cast<size_t>(cm.slot_id)], old_len + K);
    total_accepted += static_cast<uint64_t>(K);
  }

  // Execute any partial-page CoW copies BEFORE writing newly accepted tokens into those tail pages!
  impl_->execute_cow_page_ops(all_cow_ops);
  impl_->execute_kv_pair_copies(/*is_swa=*/false, glob_pairs);
  if (impl_->n_swa_kv_layers > 0) {
    impl_->execute_kv_pair_copies(/*is_swa=*/true, swa_pairs);
  }
  impl_->stats.decode_tokens += total_accepted;
  return true;
}

std::vector<float> HybridDenseEngine::extract_embeddings(std::span<const int32_t> tokens,
                                                         EmbeddingPoolMode pool_mode,
                                                         bool l2_normalize,
                                                         int slot_id) {
  if (tp2_) return tp2_->extract_embeddings(tokens, pool_mode, l2_normalize, slot_id);
  if (pp_) return pp_->extract_embeddings(tokens, pool_mode, l2_normalize, slot_id);
  if (tokens.empty()) vx::fail("HybridDenseEngine::extract_embeddings: empty token sequence");
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));

  if (impl_->use_paged_kv && impl_->kv_pool) {
    release_slot(slot_id);
  } else {
    reset_kv();
  }
  if (static_cast<int>(tokens.size()) > impl_->cfg.max_context) {
    vx::fail("HybridDenseEngine::extract_embeddings: length {} exceeds max_context {}",
             tokens.size(), impl_->cfg.max_context);
  }

  const size_t pf_chunk_cap = static_cast<size_t>(impl_->max_batch);
  const size_t total = tokens.size();
  const int D = impl_->spec.n_embd;
  std::vector<double> accum(static_cast<size_t>(D), 0.0);
  std::vector<float> host_normed;
  std::vector<int32_t> pos;
  std::vector<int32_t> glob_slots;
  std::vector<int32_t> swa_slots;

  kern::gpu::PagedKvParams paged{};
  if (impl_->use_paged_kv && impl_->kv_pool) {
    std::vector<KvPageCopyOp> cow_ops;
    if (!impl_->kv_pool->ensure_capacity(slot_id, static_cast<int>(total), &cow_ops)) {
      vx::fail("HybridDenseEngine::extract_embeddings: Paged KV pool exhausted on slot {}", slot_id);
    }
    impl_->execute_cow_page_ops(cow_ops);
    impl_->sync_page_table_h2d_if_dirty();
    paged.d_page_table = impl_->d_page_table;
    paged.page_table_stride = impl_->max_pages_per_slot;
    paged.swa_slot_stride = impl_->uniform_swa_ring_cap;
    paged.prefill_req_slot = slot_id;
  }

  int cur_seq = 0;
  for (size_t off = 0; off < total; ) {
    const size_t sub_sz = std::min<size_t>(pf_chunk_cap, total - off);
    const int sub = static_cast<int>(sub_sz);
    const bool is_last = (off + sub_sz == total);

    pos.resize(static_cast<size_t>(sub));
    const int32_t* p_glob = nullptr;
    const int32_t* p_swa = nullptr;
    if (impl_->use_paged_kv && impl_->kv_pool) {
      glob_slots.resize(static_cast<size_t>(sub));
      if (impl_->n_swa_kv_layers > 0) swa_slots.resize(static_cast<size_t>(sub));
      const int swa_base = slot_id * impl_->uniform_swa_ring_cap;
      for (int i = 0; i < sub; ++i) {
        const int lp = cur_seq + i;
        pos[static_cast<size_t>(i)] = lp;
        glob_slots[static_cast<size_t>(i)] = impl_->kv_pool->translate_logical_pos(slot_id, lp);
        if (impl_->n_swa_kv_layers > 0) {
          swa_slots[static_cast<size_t>(i)] = swa_base + (lp % impl_->uniform_swa_ring_cap);
        }
      }
      p_glob = glob_slots.data();
      p_swa = (impl_->n_swa_kv_layers > 0) ? swa_slots.data() : nullptr;
    } else {
      for (int i = 0; i < sub; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;
    }

    impl_->forward_body(tokens.data() + off, sub, cur_seq,
                        pos.data(), p_swa, p_glob, nullptr,
                        /*is_prefill_chunk=*/(sub > 16),
                        /*last_token_logits_only=*/true,
                        /*need_host_logits=*/false,
                        /*want_top20=*/false,
                        /*skip_lm_head=*/true,
                        {},
                        /*want_lse=*/false,
                        paged);

    if (pool_mode == EmbeddingPoolMode::Mean) {
      kern::gpu::k_rmsnorm_rows<<<sub, 256, 0, impl_->compute_stream>>>(
          impl_->d_x, D, impl_->d_output_norm, D, impl_->spec.rms_eps, impl_->spec.norm_add_unit_offset,
          impl_->d_x_norm, D);
      host_normed.resize(static_cast<size_t>(sub) * static_cast<size_t>(D));
      AXD_CU_CK(cudaMemcpyAsync(host_normed.data(), impl_->d_x_norm,
                                host_normed.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
      AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
      for (int r = 0; r < sub; ++r) {
        const float* row = host_normed.data() + static_cast<size_t>(r) * D;
        for (int d = 0; d < D; ++d) accum[static_cast<size_t>(d)] += static_cast<double>(row[d]);
      }
    } else if (is_last) {
      const float* d_last = impl_->d_x + static_cast<size_t>(sub - 1) * static_cast<size_t>(D);
      kern::gpu::k_rmsnorm_rows<<<1, 256, 0, impl_->compute_stream>>>(
          d_last, D, impl_->d_output_norm, D, impl_->spec.rms_eps, impl_->spec.norm_add_unit_offset,
          impl_->d_x_norm, D);
      host_normed.resize(static_cast<size_t>(D));
      AXD_CU_CK(cudaMemcpyAsync(host_normed.data(), impl_->d_x_norm,
                                static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
      AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
    }

    if (impl_->use_paged_kv && impl_->kv_pool) {
      impl_->kv_pool->commit_tokens(slot_id, tokens.subspan(off, sub_sz));
    } else {
      impl_->seq_len += sub;
      impl_->max_seq_since_reset = std::max(impl_->max_seq_since_reset, impl_->seq_len);
    }
    cur_seq += sub;
    off += sub_sz;
  }

  std::vector<float> out(static_cast<size_t>(D), 0.0f);
  if (pool_mode == EmbeddingPoolMode::Mean) {
    const double inv_n = 1.0 / static_cast<double>(total);
    for (int d = 0; d < D; ++d) out[static_cast<size_t>(d)] = static_cast<float>(accum[static_cast<size_t>(d)] * inv_n);
  } else {
    out = std::move(host_normed);
  }
  if (l2_normalize) {
    double sq = 0.0;
    for (float v : out) sq += static_cast<double>(v) * static_cast<double>(v);
    const float inv_norm = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
    for (float& v : out) v *= inv_norm;
  }
  if (impl_->use_paged_kv && impl_->kv_pool) {
    release_slot(slot_id);
  } else {
    reset_kv();
  }
  return out;
}

void HybridDenseEngine::configure_target_taps(std::span<const int32_t> layer_ids,
                                              PrefillTapCallback on_prefill_chunk,
                                              int min_prefill_tap_pos) {
  if (tp2_) { tp2_->configure_target_taps(layer_ids, std::move(on_prefill_chunk), min_prefill_tap_pos); return; }
  if (pp_) { pp_->configure_target_taps(layer_ids, std::move(on_prefill_chunk), min_prefill_tap_pos); return; }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const bool same_layers =
      (layer_ids.size() == impl_->tap_layer_ids.size()) &&
      std::equal(layer_ids.begin(), layer_ids.end(), impl_->tap_layer_ids.begin());
  impl_->on_prefill_tap_chunk = std::move(on_prefill_chunk);
  impl_->prefill_tap_min_pos = std::max(0, min_prefill_tap_pos);
  if (same_layers && (layer_ids.empty() || impl_->d_tap_bf16 != nullptr)) {
    return;
  }
  impl_->clear_decode_graphs();
  impl_->tap_layer_ids.assign(layer_ids.begin(), layer_ids.end());
  if (impl_->tap_layer_ids.empty()) return;

  for (int32_t lid : impl_->tap_layer_ids) {
    if (lid < 0 || lid >= impl_->spec.n_layer) {
      vx::fail("HybridDenseEngine::configure_target_taps: layer_id {} out of [0, {})", lid, impl_->spec.n_layer);
    }
  }
  const size_t need_bytes = static_cast<size_t>(impl_->max_batch) *
                            impl_->tap_layer_ids.size() *
                            static_cast<size_t>(impl_->spec.n_embd) *
                            sizeof(uint16_t);
  if (need_bytes > impl_->d_tap_alloc_bytes) {
    if (impl_->d_tap_bf16) AXD_CU_CK(cudaFree(impl_->d_tap_bf16));
    impl_->d_tap_bf16 = nullptr;
    AXD_CU_CK(cudaMalloc(&impl_->d_tap_bf16, need_bytes));
    impl_->d_tap_alloc_bytes = need_bytes;
  }
}

const uint16_t* HybridDenseEngine::tap_buffer_bf16() const {
  if (tp2_) return tp2_->tap_buffer_bf16();
  if (pp_) return pp_->tap_buffer_bf16();
  return impl_->d_tap_bf16;
}

const uint16_t* HybridDenseEngine::tap_buffer_bf16_rank(int rank) const {
  if (tp2_) return tp2_->tap_buffer_bf16_rank(rank);
  return tap_buffer_bf16();
}

int HybridDenseEngine::tap_concat_dim() const {
  if (tp2_) return tp2_->tap_concat_dim();
  if (pp_) return pp_->tap_concat_dim();
  return static_cast<int>(impl_->tap_layer_ids.size()) * impl_->spec.n_embd;
}

SharedHeadView HybridDenseEngine::shared_output_head() const {
  if (tp2_) return tp2_->shared_output_head();
  if (pp_) return pp_->shared_output_head();
  SharedHeadView v;
  v.d_weight = impl_->d_output_head;
  v.type = impl_->head_type;
  v.row_bytes = impl_->head_rb;
  v.n_vocab = impl_->spec.n_vocab;
  v.n_embd = impl_->spec.n_embd;
  v.fitq_sp = impl_->head_is_sp;
  v.scale2 = impl_->head_scale2;
  return v;
}

SharedHeadView HybridDenseEngine::shared_output_head_shard(int rank) const {
  if (tp2_) return tp2_->shared_output_head_shard(rank);
  return shared_output_head();
}

SharedHeadView HybridDenseEngine::shared_token_embedding() const {
  if (tp2_) return tp2_->shared_token_embedding();
  if (pp_) return pp_->shared_token_embedding();
  SharedHeadView v;
  v.d_weight = impl_->d_token_embd_table;
  v.type = impl_->embd_type;
  v.row_bytes = impl_->embd_rb;
  v.n_vocab = impl_->spec.n_vocab;
  v.n_embd = impl_->spec.n_embd;
  v.fitq_sp = false;
  v.scale2 = impl_->embd_scale2;
  return v;
}

void HybridDenseEngine::dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const {
  if (tp2_) { tp2_->dequant_token_embedding(token_id, out_f32, scale); return; }
  if (pp_) { pp_->dequant_token_embedding(token_id, out_f32, scale); return; }
  if (token_id < 0 || token_id >= impl_->spec.n_vocab) {
    vx::fail("HybridDenseEngine::dequant_token_embedding: token_id {} out of [0, {})", token_id, impl_->spec.n_vocab);
  }
  vx::quant::dequant_row_scaled(impl_->embd_type,
                                impl_->h_token_embd.data() + static_cast<size_t>(token_id) * impl_->embd_rb,
                                impl_->spec.n_embd, impl_->embd_scale2, out_f32);
  if (scale != 1.0f) {
    for (int i = 0; i < impl_->spec.n_embd; ++i) out_f32[i] *= scale;
  }
}

}  // namespace axd::engine
