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

struct DecodeGraphKey {
  int M = 0;
  uint8_t has_slots_swa = 0;
  uint8_t has_slots_glob = 0;
  uint8_t has_tree_mask = 0;
  uint8_t last_token_logits_only = 0;
  uint8_t need_host_logits = 0;
  uint8_t want_top20 = 0;
  uint8_t has_taps = 0;
  uint8_t vtq_gpu_embd = 0;
  uint8_t kv_split_bucket = 0;
  bool operator==(const DecodeGraphKey& o) const = default;
};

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
};

struct TreeCommitPlan32 {
  int32_t src_swa[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int seq_base = 0;
};

template <bool KV_INT8>
static __global__ void __launch_bounds__(256) k_commit_kv_all_layers(
    const LayerKvCommitDesc* __restrict__ layers,
    TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const LayerKvCommitDesc d = layers[l];

  // Sequential ascending step commit (`step = 0 .. K-1`) inside each thread eliminates the Global-KV
  // parallel read/write data race whenever a multi-branch backup path of length >= 2 is accepted
  // (e.g., `accepted_nodes = [0, 2, 3]` -> `dst[1] = base+1 <- src[1] = base+2`, then `dst[2] = base+2 <- src[2] = base+3`).
  // Because `accepted_nodes` is strictly increasing, `dst_glob[step] <= src_glob[step]` and
  // `dst_glob[step] < src_glob[step']` for all `step' > step`, so ascending order is 100% race-free with zero extra VRAM.
  if constexpr (KV_INT8) {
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

}  // namespace

struct HybridDenseEngine::Impl {
  struct NumaSlabAllocation {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    bool cuda_registered = false;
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

    // KV Cache (VRAM): FP16 (`__half*`) or INT8 (`int8_t*` + `__half*` per-head scale)
    bool use_swa_ring = false;
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;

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
  bool kv_int8 = true;
  bool use_wmma_fp16 = false;
  int seq_len = 0;
  int max_seq_since_reset = 0;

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
  float* d_top20_val = nullptr;
  int32_t* d_top20_idx = nullptr;
  float* h_top20_val_pin = nullptr;
  int32_t* h_top20_idx_pin = nullptr;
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

    if (cfg.kv_int8_override >= 0) {
      kv_int8 = (cfg.kv_int8_override != 0);
    } else {
      kv_int8 = (!cfg.exact_fp32_fitq) && plan.opts.kv_fp8_or_q8;
    }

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
    const uint64_t raw_spare = (plan.usable_vram_budget > plan.total_vram_used_bytes)
                                   ? (plan.usable_vram_budget - plan.total_vram_used_bytes)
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
        est_chk(lw.wk.type);
        if (!ls.k_eq_v) est_chk(lw.wv.type);
        if (ls.has_attn_gate && lw.wgate.ptr()) est_chk(lw.wgate.type);
        est_chk(lw.wo.type);
        est_chk(lw.ffn_gate.type);
        est_chk(lw.ffn_up.type);
        est_chk(lw.ffn_down.type);
        if (ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < cfg.max_context) {
          swa_kv_per_tok += static_cast<uint64_t>(ls.kv_dim()) * 2ull * (kv_int8 ? 1ull : 2ull) +
                            (kv_int8 ? static_cast<uint64_t>(ls.n_head_kv) * 2ull * 2ull : 0ull);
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
      for (const int cand_mb : cands) {
        if (cand_mb <= kPrefillChunkSize || cand_mb > promo_cap) continue;
        const uint64_t delta_tok = static_cast<uint64_t>(cand_mb - kPrefillChunkSize);
        const uint64_t cand_scratch_b =
            (!est_any_fitq && !est_any_vtq && !est_any_ggml_std)
                ? std::max<uint64_t>(kern::nvfp4_w4a4::required_act_scratch_bytes(cand_mb, est_max_k, true), 32ull << 20)
                : (static_cast<uint64_t>(est_max_ff) * spec.n_embd * sizeof(__half));
        const uint64_t scratch_delta = (cand_scratch_b > base_scratch_b) ? (cand_scratch_b - base_scratch_b) : 0ull;
        const uint64_t delta_vram = delta_tok * (act_per_tok + swa_kv_per_tok) + scratch_delta;
        if (delta_vram + (384ull << 20) <= spare_vram) {
          max_batch = cand_mb;
          max_batch_delta_vram = delta_tok * (act_per_tok + swa_kv_per_tok);
          break;
        }
      }
    }
    l2_adaptive_pf_chunk = (env_max_batch_cap == 0 && is_small_l2_unified && max_batch >= 2048);
    stats.max_batch = max_batch;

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
    if (vx::quant::fitq::is_fitq(static_cast<int>(head_type)) && !head_is_sp) {
      any_non_sp_gpu_slice = true;
    }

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

      rt.wq_type = lw.wq.type;
      rt.wk_type = lw.wk.type;
      rt.wv_type = (!ls.k_eq_v) ? lw.wv.type : lw.wk.type;
      rt.wgate_type = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.type : lw.wq.type;
      rt.wo_type = lw.wo.type;
      rt.attn_type = rt.wq_type;
      rt.rb_wq = lw.wq.row_bytes();
      rt.rb_wk = lw.wk.row_bytes();
      rt.rb_wv = (!ls.k_eq_v) ? lw.wv.row_bytes() : rt.rb_wk;
      rt.rb_wgate = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.row_bytes() : rt.rb_wq;
      rt.rb_qkv_in = rt.rb_wq;
      rt.rb_wo_in = lw.wo.row_bytes();
      rt.wq_scale2 = lw.wq.scale2;
      rt.wk_scale2 = lw.wk.scale2;
      rt.wv_scale2 = (!ls.k_eq_v) ? lw.wv.scale2 : 1.0f;
      rt.wgate_scale2 = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.scale2 : 1.0f;
      record_weight_type(rt.wq_type);
      record_weight_type(rt.wk_type);
      if (!ls.k_eq_v) record_weight_type(rt.wv_type);
      if (ls.has_attn_gate && lw.wgate.ptr()) record_weight_type(rt.wgate_type);
      record_weight_type(rt.wo_type);
      rt.qkvg_fused = (rt.wk_type == rt.wq_type) &&
                      (ls.k_eq_v || rt.wv_type == rt.wq_type) &&
                      (!ls.has_attn_gate || !lw.wgate.ptr() || rt.wgate_type == rt.wq_type);
      rt.qkvg_rows = ls.q_dim() + ls.kv_dim() + (ls.k_eq_v ? 0 : ls.kv_dim()) +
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
        rt.d_wk = upload_fitq_sp_matrix(rt.wk_type, lw.wk.ptr(), ls.kv_dim(), rt.rb_wk, spec.n_embd, rt.wk_is_sp);
        if (!ls.k_eq_v) {
          rt.d_wv = upload_fitq_sp_matrix(rt.wv_type, lw.wv.ptr(), ls.kv_dim(), rt.rb_wv, spec.n_embd, rt.wv_is_sp);
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          rt.d_wgate = upload_fitq_sp_matrix(rt.wgate_type, lw.wgate.ptr(), ls.q_dim(), rt.rb_wgate, spec.n_embd, rt.wgate_is_sp);
        }
      }
      rt.wo_scale2 = lw.wo.scale2;
      rt.d_wo = upload_fitq_sp_matrix(rt.wo_type, lw.wo.ptr(), spec.n_embd, rt.rb_wo_in, ls.q_dim(), rt.wo_is_sp);

      // Allocate `sliding_window + max_batch` slots in SWA ring only when `sliding_window < cfg.max_context`;
      // when `sliding_window >= cfg.max_context`, a linear `cfg.max_context` buffer is strictly smaller and exact.
      rt.use_swa_ring = ls.is_sliding && (ls.sliding_window > 0) && (ls.sliding_window < cfg.max_context);
      rt.swa_ring_cap = rt.use_swa_ring ? (ls.sliding_window + max_batch) : 0;
      rt.kv_cap_tokens = rt.use_swa_ring ? (rt.swa_ring_cap + kMaxSpecWindow + 8)
                                         : (cfg.max_context + kMaxSpecWindow + 8);
      if (kv_int8) {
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
                              (vx::quant::fitq::is_fitq(static_cast<int>(rt.wk_type)) && !rt.wk_is_sp) ||
                              (!ls.k_eq_v && vx::quant::fitq::is_fitq(static_cast<int>(rt.wv_type)) && !rt.wv_is_sp) ||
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
    if (max_n_cpu > 0) {
      AXD_CU_CK(cudaMalloc(&d_gate_router_act, static_cast<size_t>(kMaxSpecWindow) * max_n_cpu * sizeof(float)));
      AXD_CU_CK(cudaHostAlloc(&h_gate_act_pin, static_cast<size_t>(kMaxSpecWindow) * max_n_cpu * sizeof(float),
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
    AXD_CU_CK(cudaMalloc(&d_logits, static_cast<size_t>(kMaxSpecWindow) * spec.n_vocab * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_argmax, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_argmax_pval,
                         static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_argmax_pidx,
                         static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_top20_s1_val,
                         static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_top20_s1_idx,
                         static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_top20_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_top20_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_top20_val_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMallocHost(&h_top20_idx_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    {
      std::vector<LayerKvCommitDesc> h_kvd(static_cast<size_t>(spec.n_layer));
      for (int l = 0; l < spec.n_layer; ++l) {
        h_kvd[static_cast<size_t>(l)].d_k = layers[l].d_k_cache;
        h_kvd[static_cast<size_t>(l)].d_v = layers[l].d_v_cache;
        h_kvd[static_cast<size_t>(l)].d_ks = layers[l].d_k_scale;
        h_kvd[static_cast<size_t>(l)].d_vs = layers[l].d_v_scale;
        h_kvd[static_cast<size_t>(l)].kv_dim = spec.layers[l].kv_dim();
        h_kvd[static_cast<size_t>(l)].n_head_kv = spec.layers[l].n_head_kv;
        h_kvd[static_cast<size_t>(l)].swa_ring_cap = layers[l].swa_ring_cap;
        h_kvd[static_cast<size_t>(l)].is_sliding = layers[l].use_swa_ring ? 1 : 0;
      }
      AXD_CU_CK(cudaMalloc(&d_kv_commit_descs, h_kvd.size() * sizeof(LayerKvCommitDesc)));
      AXD_CU_CK(cudaMemcpy(d_kv_commit_descs, h_kvd.data(),
                           h_kvd.size() * sizeof(LayerKvCommitDesc), cudaMemcpyHostToDevice));
    }
    AXD_CU_CK(cudaMalloc(&d_positions, mb * sizeof(int32_t)));
    if (d_token_embd_table != nullptr) {
      AXD_CU_CK(cudaMalloc(&d_prefill_tokens, mb * sizeof(int32_t)));
    }
    AXD_CU_CK(cudaMalloc(&d_slots_swa, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_slots_glob, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_tree_mask, static_cast<size_t>(kMaxSpecWindow) * sizeof(uint32_t)));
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

    AXD_CU_CK(cudaHostAlloc(&h_x_pin, static_cast<size_t>(kMaxSpecWindow) * spec.n_embd * sizeof(float),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_x_pin_mapped, h_x_pin, 0));
    AXD_CU_CK(cudaHostAlloc(&h_y_cpu_mapped, static_cast<size_t>(kMaxSpecWindow) * spec.n_embd * sizeof(float),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_y_cpu_mapped, h_y_cpu_mapped, 0));
    h_embd_stage.resize(mb * spec.n_embd);

    AXD_CU_CK(cudaMallocHost(&h_embd_stage_pin, static_cast<size_t>(kMaxSpecWindow) * spec.n_embd * sizeof(float)));
    AXD_CU_CK(cudaMallocHost(&h_argmax_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_step_meta_pin, sizeof(DecodeStepMeta)));
    AXD_CU_CK(cudaMalloc(&d_step_meta, sizeof(DecodeStepMeta)));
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
      cf(rt.d_k_cache); cf(rt.d_v_cache); cf(rt.d_k_scale); cf(rt.d_v_scale);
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
    cf(d_top20_s1_val); cf(d_top20_s1_idx); cf(d_top20_val); cf(d_top20_idx);
    chf(h_top20_val_pin); chf(h_top20_idx_pin);
    cf(d_kv_commit_descs);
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
    chf(h_embd_raw_pin);
    chf(h_embd_stage_pin);
    chf(h_argmax_pin);
    chf(h_step_meta_pin);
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

  bool can_gpu_gather_nvfp4_embd() const {
    return d_token_embd_table != nullptr &&
           vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) &&
           (spec.n_embd % 64 == 0);
  }

  bool can_gpu_dequant_vtq_embd() const {
    return ((is_vtq_type(embd_type) && (spec.n_embd % 128 == 0)) ||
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
    const bool use_pinned = (M <= kMaxSpecWindow && h_embd_stage_pin != nullptr);
    float* dst_base = use_pinned ? h_embd_stage_pin : h_embd_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
      float* dst = dst_base + static_cast<size_t>(m) * spec.n_embd;
      vx::quant::dequant_row_scaled(embd_type, h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                                    spec.n_embd, embd_scale2, dst);
      if (spec.embd_scale != 1.0f) {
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
      if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type))) {
        (void)kern::nvfp4_gpu::launch_dequant_nvfp4_rows_f32(
            compute_stream, d_embd_raw_stage, M, spec.n_embd, embd_scale2, spec.embd_scale, d_x);
      } else {
        (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(
            compute_stream, embd_type, d_embd_raw_stage, M, spec.n_embd, spec.embd_scale, d_x);
      }
    }
    if (spec.has_embed_norm) {
      // MuseGlimmerTextNormedEmbedding: weightless RMSNorm on input embeddings (`eps = rms_eps`).
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
          d_x, spec.n_embd, nullptr, spec.n_embd, spec.rms_eps, /*add_unit_offset=*/false,
          d_x, spec.n_embd);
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
                           bool& two_term_out) const {
    two_term_out = false;
    if (cfg.exact_fp32_fitq || !cfg.allow_imma || !is_sp) return false;
    if (!vx::quant::nvfp4::is_nvfp4(static_cast<int>(type))) return false;
    if (M <= 32 || (K & 127) != 0 || (N & 7) != 0) return false;
    if (d_w_full_f16 == nullptr || w_full_f16_bytes == 0) return false;
    if (!kern::gpu::device_supports_sm120a_fp4(compute_stream)) return false;
    const int mode = kern::gpu::bxd_w4a4_mode();
    if (mode == 0) return false;
    two_term_out = (mode == 3) || (mode == 1 && !in_ffn_phase);
    return w_full_f16_bytes >= kern::nvfp4_w4a4::required_act_scratch_bytes(M, K, two_term_out);
  }

  void linear_gpu_segs(uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                       const float* d_in, int ld, int M, const kern::gpu::OutSeg4& out_segs,
                       bool accumulate, bool in_ffn_phase, bool fitq_sp, bool pre_cast_f16 = false,
                       bool pre_quant_nvfp4 = false) {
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
    kern::gpu::launch_dense_linear_segs_cuda(
        compute_stream, type, d_w, rb, N, K,
        d_in, ld, d_xq, d_x_rot, d_x_sum, M, out_segs,
        accumulate, cfg.exact_fp32_fitq, cfg.allow_imma,
        act_f16,
        cfg.force_wmma_fp16, scratch_ptr, scratch_b, fitq_sp,
        /*prefer_two_term=*/!in_ffn_phase, pre_quant_nvfp4);
  }

  void linear_gpu(uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                  const float* d_in, int ld, int M, float* d_out, int ldy, bool accumulate,
                  bool in_ffn_phase = false, bool fitq_sp = false, float out_scale = 1.0f,
                  bool pre_cast_f16 = false, bool pre_quant_nvfp4 = false) {
    linear_gpu_segs(type, d_w, rb, N, K, d_in, ld, M, kern::gpu::OutSeg4::single(d_out, N, ldy, out_scale),
                    accumulate, in_ffn_phase, fitq_sp, pre_cast_f16, pre_quant_nvfp4);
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
                              bool pre_cast_f16 = false, bool pre_quant_nvfp4 = false) {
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
          (!gu_fq) &&
          can_fuse_nvfp4_w4a4(rt.ffn_gate_type, rt.gu_vram_is_sp, 2 * rt.n_vram, spec.n_embd, M, true, gu_two_term) &&
          can_fuse_nvfp4_w4a4(rt.ffn_down_type, rt.down_vram_is_sp, spec.n_embd, rt.n_vram, M, true, dn_two_term);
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
                        pre_cast_f16, pre_quant_nvfp4);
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

    // Overlap Down strip-0 unpack on unpack_stream behind SwiGLU+Rot on compute_stream!
    maybe_prefetch_vtq_strip0(rt.ffn_down_type, rt.d_down_vram, spec.n_embd, rt.n_vram,
                              spec.n_embd, rt.down_vram_is_sp, is_prefill_chunk, M);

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
    } else if (can_fuse_nvfp4_w4a4(rt.ffn_down_type, rt.down_vram_is_sp, spec.n_embd, rt.n_vram, M, true, dn_two_term) &&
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
    linear_gpu(rt.ffn_down_type, rt.d_down_vram, rt.rb_down_vram, spec.n_embd, rt.n_vram,
               d_h_buf, rt.n_vram, M, d_down_out_override ? d_down_out_override : d_ffn_accum,
               spec.n_embd, down_accumulate, true, rt.down_vram_is_sp, rt.down_scale2,
               down_f16_cast && !down_pre_nvfp4, down_pre_nvfp4);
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
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans = {}) {
    const bool full_vram_decode = (!is_prefill_chunk) && (!has_offload_slices) &&
                                  chunk_mm_spans.empty() &&
                                  (M >= 1 && M <= kMaxSpecWindow) &&
                                  (h_step_meta_pin != nullptr && d_step_meta != nullptr);
    bool gpu_vtq_deq = false;
    stage_embeddings_h2d_only(tokens, M, full_vram_decode, gpu_vtq_deq);

    const int32_t* eff_d_gather_toks = can_gpu_gather_nvfp4_embd()
                                           ? (full_vram_decode ? d_step_meta->tokens : d_prefill_tokens)
                                           : nullptr;
    const int32_t* eff_d_positions = d_positions;
    const int32_t* eff_d_slots_swa = h_slots_swa ? d_slots_swa : nullptr;
    const int32_t* eff_d_slots_glob = h_slots_glob ? d_slots_glob : nullptr;
    const uint32_t* eff_d_tree_mask = h_tree_mask ? d_tree_mask : nullptr;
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
    } else {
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

    const uint8_t kv_split_bucket =
        (prefix_before >= 4096) ? 2 : ((prefix_before >= 1024) ? 1 : 0);
    const int splitkv_hint =
        full_vram_decode
            ? ((kv_split_bucket == 2) ? 8192 : ((kv_split_bucket == 1) ? 2048 : 0))
            : prefix_before;
    const int32_t* eff_d_vision_block_id = nullptr;
    if (M >= 16 && spec.family == model::Family::Gemma4 && !chunk_mm_spans.empty() &&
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

        // ---- 1. Attention Sub-Layer ----
        // Contiguous packed QKV+Gate single cuBLAS GEMM during prefill (disabled for NVFP4 & heterogeneous QKV).
        const bool fast_prep_d128 =
            !ls.k_eq_v && ls.head_dim == 128 && (ls.rope_dim == 0 || ls.rope_dim == 128) &&
            spec.rope_neox && !ls.rope_proportional && !ls.has_v_norm;
        const bool fast_prep_g4 =
            (ls.rope_scaling_type == model::RopeScalingType::None) &&
            !(model::layer_uses_rope_freqs(spec, ls) && d_rope_freqs != nullptr && rope_freqs_len > 0) &&
            ls.rope_base > 0.0f && spec.rope_neox &&
            ((!ls.k_eq_v && ls.head_dim == 256 && ls.rope_dim == 256 && !ls.rope_proportional) ||
             (ls.k_eq_v && ls.head_dim == 512 && ls.rope_dim == 128 && ls.rope_proportional));
        const bool packed_qkvg = rt.qkvg_fused && is_prefill_chunk && (M >= 32) && (d_w_full_f16 != nullptr) &&
                                 (d_gate_buf != nullptr) && (rt.qkvg_rows <= 2 * max_n_ff) &&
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
        const bool attn_f16_cast = rt.qkvg_fused && can_skip_f32_nvfp4 &&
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
                nullptr, spec.n_embd, nullptr, 0,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                attn_vtq);
          } else if (rt.qkvg_fused && !packed_qkvg &&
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
          run_proj(rt.wk_type, rt.d_wk, rt.rb_wk, ls.kv_dim(), d_k_raw, rt.wk_is_sp, rt.wk_scale2);
          if (!ls.k_eq_v) {
            run_proj(rt.wv_type, rt.d_wv, rt.rb_wv, ls.kv_dim(), d_v_raw, rt.wv_is_sp, rt.wv_scale2);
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
        if (kv_int8) {
          pt0();
          kern::gpu::launch_qkv_prep_and_cache_write<true>(
              compute_stream, prep_grid,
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
          pt1(3);  // QKVPrep+KVWrite

          pt0();
          kern::gpu::launch_flash_attention<true>(
              compute_stream, d_q, rt.d_k_cache, rt.d_v_cache,
              M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
              ls.attn_scale, ls.attn_softcap, use_swa, ls.sliding_window, ring_or_cap,
              eff_d_positions, d_layer_slots, eff_d_tree_mask,
              d_attn_out, rt.d_k_scale, rt.d_v_scale, eff_d_prefix_ptr,
              d_splitkv_out, d_splitkv_ml, max_splitkv_slots, splitkv_hint,
              ls.is_sliding ? eff_d_vision_block_id : nullptr);
          pt1(use_swa ? 4 : 5);  // FlashAttn SWA(4) vs Global(5)
        } else {
          pt0();
          kern::gpu::launch_qkv_prep_and_cache_write<false>(
              compute_stream, prep_grid,
              d_q, k_prep_in, v_prep_in,
              rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, use_swa, ring_or_cap,
              eff_d_positions, d_layer_slots, rt.d_k_cache, rt.d_v_cache,
              nullptr, nullptr, q_prep_in, ld_qkv_in, ld_qkv_in,
              ls.rope_llama3_factor, rope_p0, rope_p1, ls.rope_llama3_orig_ctx,
              static_cast<int>(ls.rope_scaling_type), ls.rope_yarn_mscale,
              layer_rf_ptr, layer_rf_len);
          pt1(3);

          pt0();
          kern::gpu::launch_flash_attention<false>(
              compute_stream, d_q, rt.d_k_cache, rt.d_v_cache,
              M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
              ls.attn_scale, ls.attn_softcap, use_swa, ls.sliding_window, ring_or_cap,
              eff_d_positions, d_layer_slots, eff_d_tree_mask,
              d_attn_out, nullptr, nullptr, eff_d_prefix_ptr,
              d_splitkv_out, d_splitkv_ml, max_splitkv_slots, splitkv_hint,
              ls.is_sliding ? eff_d_vision_block_id : nullptr);
          pt1(use_swa ? 4 : 5);
        }

        const bool wo_fq = is_trellis128_type(rt.wo_type);
        const bool wo_vtq = is_vtq_type(rt.wo_type);
        const bool wo_f16_cast = can_skip_f32_nvfp4 &&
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
                compute_stream, d_attn_out, gate_src, M, ls.q_dim(), /*write_attn_out=*/false,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                wo_vtq, gate_ld);
          } else if (!packed_qkvg &&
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
        pt0();
        linear_gpu(rt.wo_type, rt.d_wo, rt.rb_wo_in, spec.n_embd, ls.q_dim(),
                   d_attn_out, ls.q_dim(), M, fuse_wo_res ? d_x : d_proj_tmp, spec.n_embd,
                   fuse_wo_res, false, rt.wo_is_sp, rt.wo_scale2, wo_pre_cast, wo_pre_nvfp4);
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
        const bool ffn_f16_cast = rt.gu_fused && can_skip_f32_nvfp4 &&
                                  vx::quant::nvfp4::is_nvfp4(static_cast<int>(rt.ffn_gate_type)) && rt.gu_vram_is_sp &&
                                  (!rt.cpu_gate_in_vram || rt.router_is_sp) && need_wmma_f16_rot(M) &&
                                  !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0);
        const bool has_extra_ffn_slices = (rt.n_dma > 0) || (is_prefill_chunk && rt.n_cpu > 0);
        bool ffn_pre_rotated = false;
        bool ffn_pre_cast_f16 = false;
        bool ffn_pre_nvfp4 = false;
        bool gu_two_term = false;
        const bool ffn_can_fuse_nvfp4 =
            rt.gu_fused && (!run_cpu_avx2) && (!has_extra_ffn_slices) && (rt.n_vram > 0) &&
            can_fuse_nvfp4_w4a4(rt.ffn_gate_type, rt.gu_vram_is_sp, 2 * rt.n_vram, spec.n_embd, M, true, gu_two_term);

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

        bool gpu_accum_initialized = false;
        const bool fuse_down_res = (rt.n_vram > 0) && (rt.n_dma == 0) && (!run_cpu_avx2) &&
                                   (!(is_prefill_chunk && rt.n_cpu > 0)) &&
                                   (!ls.has_post_ffn_norm) && (rt.d_layer_scalar == nullptr);
        if (rt.n_vram > 0) {
          if (prof_now) {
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
                  can_fuse_nvfp4_w4a4(rt.ffn_gate_type, rt.gu_vram_is_sp, 2 * rt.n_vram, spec.n_embd, M, true, gu_p_two_term) &&
                  can_fuse_nvfp4_w4a4(rt.ffn_down_type, rt.down_vram_is_sp, spec.n_embd, rt.n_vram, M, true, dn_two_term);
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
                                ffn_pre_cast_f16, ffn_pre_nvfp4);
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
            } else if (can_fuse_nvfp4_w4a4(rt.ffn_down_type, rt.down_vram_is_sp, spec.n_embd, rt.n_vram, M, true, dn_two_term) &&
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
                       down_f16_cast && !down_pre_nvfp4, down_pre_nvfp4);
            pt1(12);  // Down Linear
          } else {
            run_gpu_ffn_vram_slice(rt, M, ffn_pre_rotated, is_prefill_chunk,
                                   fuse_down_res ? d_x : nullptr, fuse_down_res,
                                   ffn_pre_cast_f16, ffn_pre_nvfp4);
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
          const bool can_fuse_next_attn =
              (!run_cpu_avx2) && (l + 1 < spec.n_layer) && layers[l + 1].qkvg_fused &&
              is_trellis128_type(layers[l + 1].attn_type) && (spec.n_embd % 128 == 0);
          bool nxt_two_term = false;
          const bool can_fuse_next_attn_nvfp4 =
              (!run_cpu_avx2) && (l + 1 < spec.n_layer) && layers[l + 1].qkvg_fused &&
              can_fuse_nvfp4_w4a4(layers[l + 1].attn_type, layers[l + 1].qkvg_is_sp,
                                  layers[l + 1].qkvg_rows, spec.n_embd, M, false, nxt_two_term);
          const bool can_fuse_final =
              (!run_cpu_avx2) && (l + 1 == spec.n_layer) && (!skip_lm_head) && (!last_token_logits_only) &&
              is_trellis128_type(head_type) && (spec.n_embd % 128 == 0);
          const bool can_fuse_next_attn_f16 =
              can_skip_f32_nvfp4 && (!run_cpu_avx2) && (l + 1 < spec.n_layer) && layers[l + 1].qkvg_fused &&
              vx::quant::nvfp4::is_nvfp4(static_cast<int>(layers[l + 1].attn_type)) && layers[l + 1].qkvg_is_sp &&
              need_wmma_f16_rot(M) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0) &&
              (d_x_rot_f16 != nullptr);
          const bool can_fuse_final_f16 =
              can_skip_f32_nvfp4 && (!run_cpu_avx2) && (l + 1 == spec.n_layer) && (!skip_lm_head) && (!last_token_logits_only) &&
              vx::quant::nvfp4::is_nvfp4(static_cast<int>(head_type)) && head_is_sp &&
              need_wmma_f16_rot(M) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0) &&
              (d_x_rot_f16 != nullptr);
          if (can_fuse_next_attn) {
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
        const bool head_f16_cast = can_skip_f32_nvfp4 &&
                                   vx::quant::nvfp4::is_nvfp4(static_cast<int>(head_type)) && head_is_sp &&
                                   need_wmma_f16_rot(logit_rows) && !cfg.exact_fp32_fitq && cfg.allow_imma && ((spec.n_embd & 63) == 0);
        if (!final_pre_rotated && !final_pre_cast_f16) {
          if (head_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_final_in, spec.n_embd, d_output_norm, spec.n_embd, logit_rows,
                spec.rms_eps, spec.norm_add_unit_offset,
                nullptr, spec.n_embd, nullptr, 0,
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
        pt1(13);  // FinalNorm+LMHead_Lin
        pt0();
        if (want_top20) {
          kern::gpu::launch_logit_softcap_and_topk20(
              compute_stream, d_logits, logit_rows, spec.n_vocab,
              spec.final_logit_softcap, spec.output_multiplier,
              need_host_logits, d_top20_s1_val, d_top20_s1_idx,
              d_top20_val, d_top20_idx, d_argmax);
        } else {
          kern::gpu::launch_logit_softcap_and_argmax(
              compute_stream, d_logits, logit_rows, spec.n_vocab,
              spec.final_logit_softcap, d_argmax, spec.output_multiplier,
              need_host_logits, d_argmax_pval, d_argmax_pidx);
        }
        pt1(14);  // Argmax/Top20
      } else {
        pt1(13);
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

    if (full_vram_decode && !cuda_graph_disabled) {
      DecodeGraphKey key{};
      key.M = M;
      key.has_slots_swa = h_slots_swa ? 1 : 0;
      key.has_slots_glob = h_slots_glob ? 1 : 0;
      key.has_tree_mask = h_tree_mask ? 1 : 0;
      key.last_token_logits_only = last_token_logits_only ? 1 : 0;
      key.need_host_logits = need_host_logits ? 1 : 0;
      key.want_top20 = want_top20 ? 1 : 0;
      key.has_taps = (d_tap_bf16 != nullptr && !tap_layer_ids.empty()) ? 1 : 0;
      key.vtq_gpu_embd = gpu_vtq_deq ? 1 : 0;
      key.kv_split_bucket = kv_split_bucket;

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
                                     const EngineConfig& cfg)
    : impl_(std::make_unique<Impl>(weights, split_plan, cfg)) {}

HybridDenseEngine::~HybridDenseEngine() = default;

void HybridDenseEngine::reset_kv() {
  impl_->seq_len = 0;
  impl_->max_seq_since_reset = 0;
  impl_->last_tree_m = 0;
}

void HybridDenseEngine::truncate_kv(int new_seq_len) {
  impl_->seq_len = std::clamp(new_seq_len, 0, impl_->seq_len);
  impl_->last_tree_m = 0;
}

bool HybridDenseEngine::can_reuse_kv_prefix(int prefix_len) const {
  if (prefix_len <= 0 || prefix_len > impl_->seq_len || prefix_len >= impl_->cfg.max_context) {
    return false;
  }
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& ls = impl_->spec.layers[l];
    const auto& rt = impl_->layers[l];
    if (!rt.use_swa_ring) continue;
    const int overwritten_end = std::max(0, impl_->max_seq_since_reset - rt.swa_ring_cap);
    const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
    if (overwritten_end > oldest_needed) return false;
  }
  return true;
}

int HybridDenseEngine::seq_len() const { return impl_->seq_len; }
int HybridDenseEngine::device() const { return impl_->cfg.device; }
bool HybridDenseEngine::uses_int8_kv() const { return impl_->kv_int8; }
const model::DenseModelSpec& HybridDenseEngine::spec() const { return impl_->spec; }
const plan::SplitPlan& HybridDenseEngine::split_plan() const { return impl_->plan; }
const EngineStats& HybridDenseEngine::stats() const { return impl_->stats; }

int32_t HybridDenseEngine::prefill(std::span<const int32_t> prompt_tokens,
                                   float* last_logits_out,
                                   std::span<const MultimodalEmbedSpan> mm_spans) {
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  if (prompt_tokens.empty()) vx::fail("HybridDenseEngine::prefill: empty prompt");
  if (static_cast<int64_t>(impl_->seq_len) + static_cast<int64_t>(prompt_tokens.size()) >
      static_cast<int64_t>(impl_->cfg.max_context)) {
    vx::fail("HybridDenseEngine::prefill: prompt length {} + seq_len {} exceeds max_context {}",
             prompt_tokens.size(), impl_->seq_len, impl_->cfg.max_context);
  }
  for (const auto& sp : mm_spans) {
    if (sp.num_tokens <= 0) continue;
    if (!sp.embeds_f32) vx::fail("HybridDenseEngine::prefill: null multimodal embeds_f32 span");
    if (sp.hidden_size > 0 && sp.hidden_size != impl_->spec.n_embd) {
      vx::fail("HybridDenseEngine::prefill: vision hidden_size {} != target n_embd {}",
               sp.hidden_size, impl_->spec.n_embd);
    }
    const size_t need_elems = static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(impl_->spec.n_embd);
    if (sp.num_elems > 0 && sp.num_elems < need_elems) {
      vx::fail("HybridDenseEngine::prefill: multimodal embeds buffer too small ({} < {})",
               sp.num_elems, need_elems);
    }
    if (sp.token_offset < 0 || static_cast<size_t>(sp.token_offset) + static_cast<size_t>(sp.num_tokens) > prompt_tokens.size()) {
      vx::fail("HybridDenseEngine::prefill: multimodal span [{}, {}) out of prompt bounds ({})",
               sp.token_offset, sp.token_offset + sp.num_tokens, prompt_tokens.size());
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (impl_->pf_prof_enabled) {
    for (int i = 0; i < 15; ++i) impl_->pf_prof_ms[i] = 0.0;
    impl_->pf_prof_chunks = 0;
    impl_->pf_prof_tokens = 0;
  }

  int32_t next_tok = 0;
  const size_t total = prompt_tokens.size();
  const size_t pf_chunk_cap = static_cast<size_t>(impl_->max_batch);
  std::vector<MultimodalEmbedSpan> chunk_spans;
  for (size_t off = 0; off < total; ) {
    const size_t step_cap =
        (impl_->l2_adaptive_pf_chunk && impl_->seq_len < 24576) ? std::min<size_t>(1024, pf_chunk_cap) : pf_chunk_cap;
    size_t chunk_sz = std::min<size_t>(step_cap, total - off);
    if (impl_->spec.family == model::Family::Gemma4 && !mm_spans.empty()) {
      const size_t c_end = off + chunk_sz;
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0) continue;
        const size_t s_lo = static_cast<size_t>(sp.token_offset);
        const size_t s_hi = s_lo + static_cast<size_t>(sp.num_tokens);
        // Never split a contiguous Gemma 4 vision block across two prefill chunks when it fits inside one chunk.
        if (s_lo > off && s_lo < c_end && s_hi > c_end && static_cast<size_t>(sp.num_tokens) <= pf_chunk_cap) {
          chunk_sz = std::min(chunk_sz, s_lo - off);
        }
      }
    }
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
                        /*want_top20=*/false,
                        /*skip_lm_head=*/(!is_last),
                        chunk_spans);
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
      if (last_logits_out) {
        AXD_CU_CK(cudaMemcpyAsync(last_logits_out, impl_->d_logits,
                                  static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
      }
    }
    off += chunk_sz;
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));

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

int32_t HybridDenseEngine::decode_one(int32_t token_id, float* logits_out) {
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
                                      Top20Row* top20_out) {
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
                      want_top20);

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
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_steps += 1;
  impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::commit_tree_path(std::span<const int32_t> accepted_nodes) {
  if (accepted_nodes.empty()) return;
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
  const int max_kv_blocks = (impl_->max_kv_dim + 255) / 256;
  const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                  static_cast<unsigned>(impl_->spec.n_layer));
  if (impl_->kv_int8) {
    k_commit_kv_all_layers<true><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
  } else {
    k_commit_kv_all_layers<false><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
  }
  impl_->seq_len += K;
  impl_->max_seq_since_reset = std::max(impl_->max_seq_since_reset, impl_->seq_len);
  impl_->stats.decode_tokens += accepted_nodes.size();
}

void HybridDenseEngine::configure_target_taps(std::span<const int32_t> layer_ids,
                                              PrefillTapCallback on_prefill_chunk,
                                              int min_prefill_tap_pos) {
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
  return impl_->d_tap_bf16;
}

int HybridDenseEngine::tap_concat_dim() const {
  return static_cast<int>(impl_->tap_layer_ids.size()) * impl_->spec.n_embd;
}

SharedHeadView HybridDenseEngine::shared_output_head() const {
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

SharedHeadView HybridDenseEngine::shared_token_embedding() const {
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
