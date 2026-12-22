#include "engine/pp_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#include "core/error.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace axd::engine {

namespace {

#define AXD_PP_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("PP CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__), \
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

inline constexpr bool pp_is_vtq(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool pp_is_trellis128(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) || vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool pp_is_bfp(uint32_t t) {
  return vx::quant::nvfp4::is_blackwell_fp(static_cast<int>(t));
}

void* pp_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_PP_CK(cudaMalloc(&p, nbytes + 64));
  AXD_PP_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* pp_upload_f32_span(std::span<const float> v) {
  if (v.empty()) return nullptr;
  void* d = nullptr;
  AXD_PP_CK(cudaMalloc(&d, v.size() * sizeof(float)));
  AXD_PP_CK(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

uint8_t* pp_upload_raw(const uint8_t* src, size_t bytes) {
  if (!src || bytes == 0) return nullptr;
  uint8_t* d = static_cast<uint8_t*>(pp_alloc_padded(bytes));
  AXD_PP_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
  return d;
}

uint8_t* pp_upload_sp_concat(uint32_t type,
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
  } else if (pp_is_vtq(type) && (ncols % 128 == 0)) {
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
  return pp_upload_raw(host_buf.data(), total_bytes);
}

uint8_t* pp_upload_sp_matrix(uint32_t type,
                             const uint8_t* src,
                             int nrows,
                             size_t src_rb,
                             int ncols,
                             bool& out_is_sp) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  return pp_upload_sp_concat(type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, ncols, out_is_sp);
}

static __global__ void __launch_bounds__(256) k_pp_pack_tap_bf16(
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

static __global__ void __launch_bounds__(256) k_pp_scale_f32_inplace(
    float* __restrict__ d_x, int total, float scale) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) d_x[idx] *= scale;
}

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_pp_commit_kv_single_slot(
    const kern::gpu::LayerKvPtrs* __restrict__ swa_layers,
    int n_swa_layers,
    int swa_ring_cap,
    const kern::gpu::LayerKvPtrs* __restrict__ glob_layers,
    int n_glob_layers,
    const int32_t* __restrict__ src_swa,
    const int32_t* __restrict__ src_glob,
    int seq_base,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int lid = static_cast<int>(blockIdx.y);
  const bool is_swa = (lid < n_swa_layers);
  const kern::gpu::LayerKvPtrs d = is_swa ? swa_layers[lid] : glob_layers[lid - n_swa_layers];
  if (!d.k_cache || !d.v_cache || d.kv_dim <= 0) return;

  if constexpr (KV_FMT == 2) {
    uint8_t* kc = static_cast<uint8_t*>(d.k_cache);
    uint8_t* vc = static_cast<uint8_t*>(d.v_cache);
    uint8_t* ks = reinterpret_cast<uint8_t*>(d.k_scale);
    uint8_t* vs = reinterpret_cast<uint8_t*>(d.v_scale);
    const int n_qbytes = d.kv_dim >> 1;
    const int n_sbytes = d.kv_dim >> 4;
    for (int step = 0; step < K; ++step) {
      const int src_slot = is_swa ? src_swa[step] : src_glob[step];
      const int dst_slot = is_swa ? ((seq_base + step) % swa_ring_cap) : (seq_base + step);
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
    int8_t* kc = static_cast<int8_t*>(d.k_cache);
    int8_t* vc = static_cast<int8_t*>(d.v_cache);
    for (int step = 0; step < K; ++step) {
      const int src_slot = is_swa ? src_swa[step] : src_glob[step];
      const int dst_slot = is_swa ? ((seq_base + step) % swa_ring_cap) : (seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
      if (idx < d.n_head_kv) {
        d.k_scale[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] = d.k_scale[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
        d.v_scale[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] = d.v_scale[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
      }
    }
  } else {
    __half* kc = static_cast<__half*>(d.k_cache);
    __half* vc = static_cast<__half*>(d.v_cache);
    for (int step = 0; step < K; ++step) {
      const int src_slot = is_swa ? src_swa[step] : src_glob[step];
      const int dst_slot = is_swa ? ((seq_base + step) % swa_ring_cap) : (seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
    }
  }
}

struct GpuLoraPairPp {
  float* d_a = nullptr;
  float* d_b = nullptr;
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;
};

struct GpuLoraLayerPp {
  std::vector<GpuLoraPairPp> wq;
  std::vector<GpuLoraPairPp> wk;
  std::vector<GpuLoraPairPp> wv;
  std::vector<GpuLoraPairPp> wgate;
  std::vector<GpuLoraPairPp> wo;
  std::vector<GpuLoraPairPp> ffn_gate;
  std::vector<GpuLoraPairPp> ffn_up;
  std::vector<GpuLoraPairPp> ffn_down;
  std::vector<GpuLoraPairPp> ple_inp_gate;
  std::vector<GpuLoraPairPp> ple_proj;

  bool has_attn_in() const { return !wq.empty() || !wk.empty() || !wv.empty() || !wgate.empty(); }
  bool has_wo() const { return !wo.empty(); }
  bool has_ffn_gu() const { return !ffn_gate.empty() || !ffn_up.empty(); }
  bool has_ffn_down() const { return !ffn_down.empty(); }
};

std::vector<GpuLoraPairPp> pp_upload_lora_vec(const std::vector<model::LoraLinearAdapter>& src, int& max_rank_io) {
  std::vector<GpuLoraPairPp> out;
  for (const auto& ad : src) {
    if (ad.rank <= 0 || ad.in_dim <= 0 || ad.out_dim <= 0) continue;
    GpuLoraPairPp gp;
    gp.rank = ad.rank;
    gp.in_dim = ad.in_dim;
    gp.out_dim = ad.out_dim;
    gp.scale = ad.scale;
    gp.d_a = pp_upload_f32_span(ad.a_f32);
    gp.d_b = pp_upload_f32_span(ad.b_f32);
    max_rank_io = std::max(max_rank_io, ad.rank);
    out.push_back(gp);
  }
  return out;
}

void pp_free_lora_vec(std::vector<GpuLoraPairPp>& v) {
  for (auto& gp : v) {
    if (gp.d_a) { (void)cudaFree(gp.d_a); gp.d_a = nullptr; }
    if (gp.d_b) { (void)cudaFree(gp.d_b); gp.d_b = nullptr; }
  }
  v.clear();
}

}  // namespace

struct HybridDenseEngine::PpImpl::State {
  struct LayerStageRt {
    int global_layer_idx = 0;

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

    uint32_t attn_type = 0;
    uint32_t wq_type = 0;
    uint32_t wk_type = 0;
    uint32_t wv_type = 0;
    uint32_t wgate_type = 0;
    uint32_t wo_type = 0;
    bool qkvg_fused = false;
    int qkvg_rows = 0;
    size_t rb_qkvg = 0;
    size_t rb_wq = 0;
    size_t rb_wk = 0;
    size_t rb_wv = 0;
    size_t rb_wgate = 0;
    size_t rb_wo = 0;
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

    bool owns_kv_cache = true;
    int cross_stage_donor_global = -1;  // >= 0 only if donor lives on an earlier PP stage
    bool is_cross_stage_donor = false;
    bool use_swa_ring = false;
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;

    uint32_t ffn_gate_type = 0;
    uint32_t ffn_up_type = 0;
    uint32_t ffn_down_type = 0;
    bool gu_fused = false;
    size_t rb_gate = 0;
    size_t rb_up = 0;
    size_t rb_down = 0;
    bool gu_is_sp = false;
    bool gate_is_sp = false;
    bool up_is_sp = false;
    bool down_is_sp = false;
    float gate_scale2 = 1.0f;
    float up_scale2 = 1.0f;
    float down_scale2 = 1.0f;
    uint8_t* d_gate_up = nullptr;
    uint8_t* d_gate = nullptr;
    uint8_t* d_up = nullptr;
    uint8_t* d_down = nullptr;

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
  };

  struct CrossStageKvMirror {
    int donor_global_layer = -1;
    bool use_swa_ring = false;
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;
  };

  struct StageCtx {
    int stage_idx = 0;
    int dev = 0;
    int l_begin = 0;
    int l_end = 0;
    bool use_wmma_fp16 = false;
    bool any_iq_weights = false;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_stage_done = nullptr;

    float* d_rope_freqs = nullptr;

    // Stage 0 PLE model projection:
    uint32_t ple_model_proj_type = 0;
    size_t ple_model_proj_rb = 0;
    bool ple_model_proj_is_sp = false;
    float ple_model_proj_scale2 = 1.0f;
    uint8_t* d_ple_model_proj = nullptr;
    float* d_ple_proj_norm = nullptr;
    float* d_ple_all = nullptr;
    float* d_ple_tok = nullptr;
    float* d_ple_gate = nullptr;

    // Final stage (`S - 1`) output norm + LM head:
    float* d_output_norm = nullptr;
    uint32_t head_type = 0;
    size_t head_rb = 0;
    bool head_is_sp = false;
    float head_scale2 = 1.0f;
    uint8_t* d_output_head = nullptr;

    std::vector<GpuLoraPairPp> lora_output_head;
    std::vector<GpuLoraPairPp> lora_ple_model_proj;
    std::vector<GpuLoraLayerPp> lora_layers;  // indexed by local `l - l_begin`
    int max_lora_rank = 0;
    float* d_lora_tmp = nullptr;

    std::vector<LayerStageRt> layers;  // indexed by `l - l_begin`
    std::vector<CrossStageKvMirror> kv_mirrors;

    int max_q_dim = 1;
    int max_kv_dim = 1;
    int max_head_dim = 1;
    int max_n_ff = 1;
    int max_splitkv_slots = 1;

    float* d_splitkv_out = nullptr;
    float2* d_splitkv_ml = nullptr;
    int32_t* d_vision_block_id = nullptr;

    float* d_x = nullptr;
    float* d_x_norm = nullptr;
    float* d_q = nullptr;
    float* d_attn_out = nullptr;
    float* d_k_raw = nullptr;
    float* d_v_raw = nullptr;
    float* d_attn_gate = nullptr;
    float* d_proj_tmp = nullptr;
    float* d_ffn_accum = nullptr;
    float* d_gate_buf = nullptr;
    float* d_up_buf = nullptr;
    float* d_h_buf = nullptr;

    kern::gpu::FitqAct128* d_xq = nullptr;
    float* d_x_rot = nullptr;
    float* d_x_sum = nullptr;
    __half* d_x_rot_f16 = nullptr;
    void* d_w_full_f16 = nullptr;
    size_t w_full_f16_bytes = 0;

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
    int32_t* h_argmax_pin = nullptr;

    int32_t* d_positions = nullptr;
    int32_t* d_slots_swa = nullptr;
    int32_t* d_slots_glob = nullptr;
    uint32_t* d_tree_mask = nullptr;
    int32_t* d_commit_src_swa = nullptr;
    int32_t* d_commit_src_glob = nullptr;

    int32_t* d_page_table = nullptr;
    int32_t* d_row_req_slots = nullptr;
    int32_t* d_slot_prefix_lens = nullptr;
    kern::gpu::LayerKvPtrs* d_glob_kv_ptrs = nullptr;
    kern::gpu::LayerKvPtrs* d_swa_kv_ptrs = nullptr;
    int n_glob_kv_layers = 0;
    int n_swa_kv_layers = 0;
    int max_glob_kv_dim = 0;
    int max_swa_kv_dim = 0;
    int2* d_kv_copy_pairs = nullptr;
    int max_kv_copy_pairs = 0;

    uint16_t* d_tap_stage_bf16 = nullptr;
    size_t d_tap_alloc_bytes = 0;
  };

  model::DenseModelSpec spec;
  plan::SplitPlan plan;
  EngineConfig cfg;
  EngineStats stats;
  std::vector<int> stage_devs;
  int S = 0;
  std::vector<std::vector<uint8_t>> p2p_matrix;
  vx::KvMode kv_mode = vx::KvMode::Int8;
  bool kv_int8 = true;
  int max_batch = kPrefillChunkSize;

  int seq_len = 0;
  int max_seq_since_reset = 0;
  int last_tree_m = 0;
  std::vector<int32_t> last_slots_swa;
  std::vector<int32_t> last_slots_glob;

  int num_slots = 1;
  bool use_paged_kv = false;
  int total_kv_pages = 0;
  int max_pages_per_slot = 0;
  int glob_scratch_base = 0;
  int max_swa_win = 0;
  int uniform_swa_ring_cap = 0;
  int swa_snap_cap = 0;
  int num_swa_snaps = 0;
  int swa_snap_base = 0;
  int swa_scratch_base = 0;
  bool any_swa_layers = false;
  std::unique_ptr<KvPagePool> kv_pool;
  std::vector<int> slot_max_seq_since_reset;
  std::vector<int32_t> h_page_table_flat;

  std::vector<PendingSlotBatchEntry> last_batched_entries;

  uint32_t embd_type = 0;
  size_t embd_rb = 0;
  float embd_scale2 = 1.0f;
  std::vector<uint8_t> h_token_embd;
  std::vector<float> h_embd_stage;
  float* h_handoff_pin = nullptr;
  float* h_ple_handoff_pin = nullptr;

  struct CrossDonorCacheHost {
    int donor_layer = -1;
    bool is_sliding = false;
    int kv_dim = 0;
    bool k_eq_v = false;
    bool has_v_norm = false;
    int n_head_kv = 0;
    int head_dim = 0;
    int rope_dim = 0;
    float rope_base = 10000.0f;
    bool rope_prop = false;
    model::RopeScalingType rope_scale_type = model::RopeScalingType::None;
    float rope_factor = 1.0f;
    float rope_p0 = 1.0f;
    float rope_p1 = 4.0f;
    int rope_orig_ctx = 8192;
    float rope_mscale = 1.0f;
    std::vector<float> bk;
    std::vector<float> bv;
    std::vector<float> k_norm;
    std::vector<float> h_k_raw;
    std::vector<float> h_v_raw;
  };
  std::vector<CrossDonorCacheHost> cross_donors;

  uint32_t ple_table_type = 0;
  size_t ple_table_rb = 0;
  float ple_table_scale2 = 1.0f;
  int ple_table_nrows = 0;
  std::vector<uint8_t> h_ple_table;
  std::vector<float> h_ple_tok_stage;
  int rope_freqs_len = 0;

  mutable std::mutex lazy_head_mu;
  std::vector<uint8_t> h_full_head_raw;
  uint32_t full_head_type = 0;
  size_t full_head_rb = 0;
  float full_head_scale2 = 1.0f;
  mutable bool stage0_head_is_sp = false;
  mutable uint8_t* d_stage0_head_mirror = nullptr;

  std::vector<int32_t> tap_layer_ids;
  PrefillTapCallback on_prefill_tap_chunk;
  int prefill_tap_min_pos = 0;
  std::vector<uint16_t> h_tap_bounce;

  std::vector<StageCtx> stages;
  std::vector<int> layer_to_stage;

  State(const ref::RawDenseWeights& rw, const plan::SplitPlan& sp, const EngineConfig& c)
      : spec(rw.spec), plan(sp), cfg(c) {
    if (cfg.devices.size() < 2 || cfg.devices.size() > 8) {
      vx::fail("HybridDenseEngine::PpImpl requires 2..8 devices (got {})", cfg.devices.size());
    }
    stage_devs = cfg.devices;
    S = static_cast<int>(stage_devs.size());
    try {
      init(rw);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~State() { cleanup(); }

  void cleanup() {
    for (auto& stg : stages) {
      if (cudaSetDevice(stg.dev) != cudaSuccess) continue;
      if (stg.stream) (void)cudaStreamSynchronize(stg.stream);
      auto cf = [](auto*& p) {
        if (p) { (void)cudaFree(p); p = nullptr; }
      };
      auto ch = [](auto*& p) {
        if (p) { (void)cudaFreeHost(p); p = nullptr; }
      };
      for (auto& ly : stg.layers) {
        cf(ly.d_attn_norm); cf(ly.d_q_norm); cf(ly.d_k_norm); cf(ly.d_post_attn_norm);
        cf(ly.d_ffn_norm); cf(ly.d_post_ffn_norm); cf(ly.d_layer_scalar);
        cf(ly.d_bq); cf(ly.d_bk); cf(ly.d_bv);
        cf(ly.d_qkvg); cf(ly.d_wq); cf(ly.d_wk); cf(ly.d_wv); cf(ly.d_wgate); cf(ly.d_wo);
        if (ly.owns_kv_cache) {
          cf(ly.d_k_cache); cf(ly.d_v_cache); cf(ly.d_k_scale); cf(ly.d_v_scale);
        } else {
          ly.d_k_cache = nullptr; ly.d_v_cache = nullptr;
          ly.d_k_scale = nullptr; ly.d_v_scale = nullptr;
        }
        cf(ly.d_gate_up); cf(ly.d_gate); cf(ly.d_up); cf(ly.d_down);
        cf(ly.d_ple_inp_gate); cf(ly.d_ple_proj); cf(ly.d_ple_post_norm);
      }
      for (auto& mir : stg.kv_mirrors) {
        cf(mir.d_k_cache); cf(mir.d_v_cache); cf(mir.d_k_scale); cf(mir.d_v_scale);
      }
      stg.layers.clear();
      stg.kv_mirrors.clear();
      pp_free_lora_vec(stg.lora_output_head);
      pp_free_lora_vec(stg.lora_ple_model_proj);
      for (auto& ll : stg.lora_layers) {
        pp_free_lora_vec(ll.wq); pp_free_lora_vec(ll.wk); pp_free_lora_vec(ll.wv);
        pp_free_lora_vec(ll.wgate); pp_free_lora_vec(ll.wo);
        pp_free_lora_vec(ll.ffn_gate); pp_free_lora_vec(ll.ffn_up); pp_free_lora_vec(ll.ffn_down);
        pp_free_lora_vec(ll.ple_inp_gate); pp_free_lora_vec(ll.ple_proj);
      }
      stg.lora_layers.clear();
      cf(stg.d_lora_tmp);
      cf(stg.d_rope_freqs);
      cf(stg.d_ple_model_proj); cf(stg.d_ple_proj_norm); cf(stg.d_ple_all); cf(stg.d_ple_tok); cf(stg.d_ple_gate);
      cf(stg.d_output_norm); cf(stg.d_output_head);
      cf(stg.d_splitkv_out); cf(stg.d_splitkv_ml); cf(stg.d_vision_block_id);
      cf(stg.d_x); cf(stg.d_x_norm); cf(stg.d_q); cf(stg.d_k_raw); cf(stg.d_v_raw); cf(stg.d_attn_gate);
      cf(stg.d_proj_tmp); cf(stg.d_gate_buf);
      stg.d_attn_out = nullptr; stg.d_ffn_accum = nullptr; stg.d_up_buf = nullptr; stg.d_h_buf = nullptr;
      cf(stg.d_xq); cf(stg.d_x_rot); cf(stg.d_x_sum); cf(stg.d_x_rot_f16); cf(stg.d_w_full_f16);
      cf(stg.d_logits); cf(stg.d_argmax); cf(stg.d_argmax_pval); cf(stg.d_argmax_pidx);
      cf(stg.d_top20_s1_val); cf(stg.d_top20_s1_idx); cf(stg.d_top20_s1_lse);
      cf(stg.d_top20_val); cf(stg.d_top20_idx); cf(stg.d_top20_lse);
      ch(stg.h_top20_val_pin); ch(stg.h_top20_idx_pin); ch(stg.h_top20_lse_pin); ch(stg.h_argmax_pin);
      cf(stg.d_positions); cf(stg.d_slots_swa); cf(stg.d_slots_glob); cf(stg.d_tree_mask);
      cf(stg.d_commit_src_swa); cf(stg.d_commit_src_glob);
      cf(stg.d_page_table); cf(stg.d_row_req_slots); cf(stg.d_slot_prefix_lens);
      cf(stg.d_glob_kv_ptrs); cf(stg.d_swa_kv_ptrs); cf(stg.d_kv_copy_pairs);
      cf(stg.d_tap_stage_bf16);
      if (stg.ev_stage_done) { (void)cudaEventDestroy(stg.ev_stage_done); stg.ev_stage_done = nullptr; }
      if (stg.stream) { (void)cudaStreamDestroy(stg.stream); stg.stream = nullptr; }
    }
    stages.clear();
    if (d_stage0_head_mirror && !stage_devs.empty()) {
      if (cudaSetDevice(stage_devs[0]) == cudaSuccess) (void)cudaFree(d_stage0_head_mirror);
      d_stage0_head_mirror = nullptr;
    }
    if (h_handoff_pin) { (void)cudaFreeHost(h_handoff_pin); h_handoff_pin = nullptr; }
    if (h_ple_handoff_pin) { (void)cudaFreeHost(h_ple_handoff_pin); h_ple_handoff_pin = nullptr; }
  }

  void init(const ref::RawDenseWeights& rw) {
    if (spec.n_layer < S) {
      vx::fail("PP: model n_layer={} < num_stages={}", spec.n_layer, S);
    }

    p2p_matrix.assign(static_cast<size_t>(S), std::vector<uint8_t>(static_cast<size_t>(S), 0));
    for (int i = 0; i < S; ++i) {
      for (int j = 0; j < S; ++j) {
        if (stage_devs[i] == stage_devs[j]) {
          p2p_matrix[i][j] = 1;
          continue;
        }
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, stage_devs[i], stage_devs[j]) == cudaSuccess && can) {
          AXD_PP_CK(cudaSetDevice(stage_devs[i]));
          cudaError_t e = cudaDeviceEnablePeerAccess(stage_devs[j], 0);
          if (e == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); e = cudaSuccess; }
          if (e == cudaSuccess) p2p_matrix[i][j] = 1;
        }
      }
    }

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
    stats.max_batch = max_batch;

    embd_type = rw.token_embd.type;
    embd_rb = rw.token_embd.row_bytes();
    embd_scale2 = rw.token_embd.scale2;
    const size_t embd_bytes = static_cast<size_t>(spec.n_vocab) * embd_rb;
    h_token_embd.resize(embd_bytes + 64, 0);
    std::memcpy(h_token_embd.data(), rw.token_embd.ptr(), embd_bytes);
    h_embd_stage.resize(static_cast<size_t>(max_batch) * static_cast<size_t>(spec.n_embd), 0.0f);

    full_head_type = rw.output_head.type;
    full_head_rb = rw.output_head.row_bytes();
    full_head_scale2 = rw.output_head.scale2;
    const size_t full_head_bytes = static_cast<size_t>(spec.n_vocab) * full_head_rb;
    if (rw.output_head.ptr() && full_head_bytes > 0) {
      h_full_head_raw.resize(full_head_bytes);
      std::memcpy(h_full_head_raw.data(), rw.output_head.ptr(), full_head_bytes);
    }

    if (spec.ple_dim > 0 && rw.ple_table.ptr() != nullptr && rw.ple_table.nrows > 0 && rw.ple_table.row_bytes() > 0) {
      ple_table_type = rw.ple_table.type;
      ple_table_rb = rw.ple_table.row_bytes();
      ple_table_scale2 = rw.ple_table.scale2;
      ple_table_nrows = rw.ple_table.nrows;
      const size_t pt_bytes = static_cast<size_t>(ple_table_nrows) * ple_table_rb;
      h_ple_table.resize(pt_bytes + 64, 0);
      std::memcpy(h_ple_table.data(), rw.ple_table.ptr(), pt_bytes);
      h_ple_tok_stage.resize(static_cast<size_t>(max_batch) * spec.n_layer * spec.ple_dim, 0.0f);
    }
    rope_freqs_len = static_cast<int>(rw.rope_freqs.size());

    max_swa_win = 0;
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      if (ls.kv_shared_from_layer < 0 && ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < cfg.max_context) {
        max_swa_win = std::max(max_swa_win, ls.sliding_window);
        any_swa_layers = true;
      }
    }
    uniform_swa_ring_cap = (max_swa_win > 0) ? (max_swa_win + max_batch) : 0;
    swa_snap_cap = (max_swa_win > 0) ? (max_swa_win + kKvSwaSnapLookbackMargin) : 0;
    total_kv_pages = ((cfg.max_context + 63) / 64) + num_slots;
    max_pages_per_slot = ((cfg.max_context + 63) / 64) + 2;
    glob_scratch_base = total_kv_pages * 64;
    num_swa_snaps = (use_paged_kv && num_slots > 1 && max_swa_win > 0) ? 4 : 0;
    swa_snap_base = num_slots * uniform_swa_ring_cap;
    swa_scratch_base = swa_snap_base + num_swa_snaps * swa_snap_cap;

    if (use_paged_kv) {
      kv_pool = std::make_unique<KvPagePool>(
          num_slots, total_kv_pages, max_pages_per_slot, /*has_swa_layers=*/(max_swa_win > 0), num_swa_snaps,
          max_swa_win, swa_snap_cap);
      slot_max_seq_since_reset.assign(static_cast<size_t>(num_slots), 0);
    }

    AXD_PP_CK(cudaSetDevice(stage_devs[0]));
    AXD_PP_CK(cudaHostAlloc(&h_handoff_pin,
                            static_cast<size_t>(max_batch) * spec.n_embd * sizeof(float),
                            cudaHostAllocPortable));
    if (spec.ple_dim > 0) {
      AXD_PP_CK(cudaHostAlloc(&h_ple_handoff_pin,
                              static_cast<size_t>(max_batch) * spec.n_layer * spec.ple_dim * sizeof(float),
                              cudaHostAllocPortable));
    }

    // Partition `[0, n_layer)` into `S` contiguous stages balanced by layer weight bytes,
    // preferring cut points that keep `kv_shared_from_layer` donor-borrower groups together when possible:
    int min_shared_donor = spec.n_layer;
    for (int l = 0; l < spec.n_layer; ++l) {
      if (spec.layers[l].kv_shared_from_layer >= 0) {
        min_shared_donor = std::min(min_shared_donor, spec.layers[l].kv_shared_from_layer);
      }
    }
    std::vector<uint64_t> prefix_bytes(static_cast<size_t>(spec.n_layer + 1), 0);
    for (int l = 0; l < spec.n_layer; ++l) {
      const uint64_t lb = ((static_cast<size_t>(l) < spec.layer_attn_bytes.size()) ? spec.layer_attn_bytes[l] : 1ull) +
                          ((static_cast<size_t>(l) < spec.layer_ffn_bytes.size()) ? spec.layer_ffn_bytes[l] : 1ull);
      prefix_bytes[static_cast<size_t>(l + 1)] = prefix_bytes[static_cast<size_t>(l)] + std::max<uint64_t>(1ull, lb);
    }
    // Account for LM head weight bytes on Stage `S - 1`:
    const uint64_t total_w = prefix_bytes[static_cast<size_t>(spec.n_layer)] + spec.bytes_head;

    // Compute per-stage VRAM-proportional (or user `--tensor-split`) target weight ratios:
    std::vector<double> stage_weights(static_cast<size_t>(S), 1.0);
    bool explicit_split = false;
    if (!cfg.tensor_split.empty()) {
      if (cfg.tensor_split.size() != static_cast<size_t>(S)) {
        vx::fail("PP: --tensor-split count ({}) must match --devices count ({})", cfg.tensor_split.size(), S);
      }
      double wsum = 0.0;
      for (int s = 0; s < S; ++s) {
        const double w = static_cast<double>(cfg.tensor_split[static_cast<size_t>(s)]);
        if (w <= 0.0 || !std::isfinite(w)) {
          vx::fail("PP: --tensor-split weights must be positive finite numbers");
        }
        stage_weights[static_cast<size_t>(s)] = w;
        wsum += w;
      }
      for (double& w : stage_weights) w /= wsum;
      explicit_split = true;
    } else {
      bool all_same_dev = true;
      for (int s = 1; s < S; ++s) {
        if (stage_devs[static_cast<size_t>(s)] != stage_devs[0]) { all_same_dev = false; break; }
      }
      double vsum = 0.0;
      if (!all_same_dev) {
        for (int s = 0; s < S; ++s) {
          size_t fb = 0, tb = 0;
          if (cudaSetDevice(stage_devs[static_cast<size_t>(s)]) == cudaSuccess &&
              cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > 0) {
            stage_weights[static_cast<size_t>(s)] = static_cast<double>(fb);
          } else {
            stage_weights[static_cast<size_t>(s)] = 1.0;
          }
          vsum += stage_weights[static_cast<size_t>(s)];
        }
        (void)cudaGetLastError();
      }
      if (vsum > 0.0 && !all_same_dev) {
        for (double& w : stage_weights) w /= vsum;
      } else {
        for (double& w : stage_weights) w = 1.0 / static_cast<double>(S);
      }
    }

    std::vector<int> cuts(static_cast<size_t>(S + 1), 0);
    cuts[0] = 0;
    cuts[static_cast<size_t>(S)] = spec.n_layer;
    double cum_ratio = 0.0;
    for (int s = 1; s < S; ++s) {
      cum_ratio += stage_weights[static_cast<size_t>(s - 1)];
      const uint64_t target_b = static_cast<uint64_t>(std::llround(static_cast<double>(total_w) * cum_ratio));
      int best_l = cuts[static_cast<size_t>(s - 1)] + 1;
      const int max_l = spec.n_layer - (S - s);
      uint64_t best_diff = UINT64_MAX;
      for (int cand = best_l; cand <= max_l; ++cand) {
        if (min_shared_donor >= (S - 1) && cand > min_shared_donor) continue;
        const uint64_t diff = (prefix_bytes[static_cast<size_t>(cand)] >= target_b)
                                  ? (prefix_bytes[static_cast<size_t>(cand)] - target_b)
                                  : (target_b - prefix_bytes[static_cast<size_t>(cand)]);
        if (diff < best_diff) {
          best_diff = diff;
          best_l = cand;
        }
      }
      cuts[static_cast<size_t>(s)] = std::clamp(best_l, cuts[static_cast<size_t>(s - 1)] + 1, max_l);
    }
    if (explicit_split || S >= 2) {
      std::printf("[PP=%d] Stage layer partition (%s):", S, explicit_split ? "--tensor-split" : "auto VRAM-proportional");
      for (int s = 0; s < S; ++s) {
        std::printf(" GPU%d=[%d..%d)(%.0f%%)", stage_devs[static_cast<size_t>(s)],
                    cuts[static_cast<size_t>(s)], cuts[static_cast<size_t>(s + 1)],
                    stage_weights[static_cast<size_t>(s)] * 100.0);
      }
      std::printf("\n");
    }

    layer_to_stage.assign(static_cast<size_t>(spec.n_layer), 0);
    stages.resize(static_cast<size_t>(S));
    for (int s = 0; s < S; ++s) {
      stages[static_cast<size_t>(s)].stage_idx = s;
      stages[static_cast<size_t>(s)].dev = stage_devs[static_cast<size_t>(s)];
      stages[static_cast<size_t>(s)].l_begin = cuts[static_cast<size_t>(s)];
      stages[static_cast<size_t>(s)].l_end = cuts[static_cast<size_t>(s + 1)];
      for (int l = cuts[static_cast<size_t>(s)]; l < cuts[static_cast<size_t>(s + 1)]; ++l) {
        layer_to_stage[static_cast<size_t>(l)] = s;
      }
    }

    // Identify any cross-stage KV-shared donors (e.g. tiny 4-layer unit test on PP=2):
    for (int l = 0; l < spec.n_layer; ++l) {
      const int d = spec.layers[l].kv_shared_from_layer;
      if (d >= 0 && layer_to_stage[static_cast<size_t>(d)] != layer_to_stage[static_cast<size_t>(l)]) {
        bool exists = false;
        for (const auto& cd : cross_donors) {
          if (cd.donor_layer == d) { exists = true; break; }
        }
        if (!exists) {
          const auto& dls = spec.layers[d];
          const auto& dlw = rw.layers[d];
          CrossDonorCacheHost cd;
          cd.donor_layer = d;
          cd.is_sliding = (dls.is_sliding && dls.sliding_window > 0 && dls.sliding_window < cfg.max_context);
          cd.kv_dim = dls.kv_dim();
          cd.k_eq_v = dls.k_eq_v;
          cd.has_v_norm = dls.has_v_norm;
          cd.n_head_kv = dls.n_head_kv;
          cd.head_dim = dls.head_dim;
          cd.rope_dim = dls.rope_dim;
          cd.rope_base = dls.rope_base;
          cd.rope_prop = dls.rope_proportional;
          cd.rope_scale_type = dls.rope_scaling_type;
          cd.rope_factor = dls.rope_llama3_factor;
          cd.rope_p0 = (dls.rope_scaling_type == model::RopeScalingType::Yarn) ? dls.rope_yarn_beta_fast : dls.rope_llama3_low_freq;
          cd.rope_p1 = (dls.rope_scaling_type == model::RopeScalingType::Yarn) ? dls.rope_yarn_beta_slow : dls.rope_llama3_high_freq;
          cd.rope_orig_ctx = dls.rope_llama3_orig_ctx;
          cd.rope_mscale = dls.rope_yarn_mscale;
          cd.bk = dlw.bk;
          cd.bv = dlw.bv;
          cd.k_norm = dlw.k_norm;
          cd.h_k_raw.resize(static_cast<size_t>(max_batch) * cd.kv_dim, 0.0f);
          if (!cd.k_eq_v) cd.h_v_raw.resize(static_cast<size_t>(max_batch) * cd.kv_dim, 0.0f);
          cross_donors.push_back(std::move(cd));
        }
      }
    }

    for (int s = 0; s < S; ++s) {
      init_stage(s, rw);
    }
  }

  void alloc_kv_buffers(bool use_swa, int swa_win, int kv_dim, int n_head_kv,
                        int& out_swa_cap, int& out_kv_cap,
                        void*& d_k, void*& d_v, __half*& d_ks, __half*& d_vs) {
    if (use_paged_kv) {
      out_swa_cap = use_swa ? uniform_swa_ring_cap : 0;
      out_kv_cap = use_swa ? (swa_scratch_base + kMaxSpecWindow + 8)
                           : (glob_scratch_base + kMaxSpecWindow + 8);
    } else {
      out_swa_cap = use_swa ? (swa_win + max_batch) : 0;
      out_kv_cap = use_swa ? (out_swa_cap + kMaxSpecWindow + 8)
                           : (cfg.max_context + kMaxSpecWindow + 8);
    }
    if (vx::is_nvfp4_kv(kv_mode)) {
      const size_t qb = static_cast<size_t>(out_kv_cap) * static_cast<size_t>(kv_dim / 2);
      const size_t sb = static_cast<size_t>(out_kv_cap) * static_cast<size_t>(kv_dim / 16);
      AXD_PP_CK(cudaMalloc(&d_k, qb));
      AXD_PP_CK(cudaMalloc(&d_v, qb));
      AXD_PP_CK(cudaMalloc(reinterpret_cast<void**>(&d_ks), sb));
      AXD_PP_CK(cudaMalloc(reinterpret_cast<void**>(&d_vs), sb));
      AXD_PP_CK(cudaMemset(d_k, 0, qb));
      AXD_PP_CK(cudaMemset(d_v, 0, qb));
      AXD_PP_CK(cudaMemset(d_ks, 0, sb));
      AXD_PP_CK(cudaMemset(d_vs, 0, sb));
    } else if (kv_int8) {
      const size_t qb = static_cast<size_t>(out_kv_cap) * kv_dim * sizeof(int8_t);
      const size_t sb = static_cast<size_t>(out_kv_cap) * n_head_kv * sizeof(__half);
      AXD_PP_CK(cudaMalloc(&d_k, qb));
      AXD_PP_CK(cudaMalloc(&d_v, qb));
      AXD_PP_CK(cudaMalloc(&d_ks, sb));
      AXD_PP_CK(cudaMalloc(&d_vs, sb));
      AXD_PP_CK(cudaMemset(d_k, 0, qb));
      AXD_PP_CK(cudaMemset(d_v, 0, qb));
      AXD_PP_CK(cudaMemset(d_ks, 0, sb));
      AXD_PP_CK(cudaMemset(d_vs, 0, sb));
    } else {
      const size_t qb = static_cast<size_t>(out_kv_cap) * kv_dim * sizeof(__half);
      AXD_PP_CK(cudaMalloc(&d_k, qb));
      AXD_PP_CK(cudaMalloc(&d_v, qb));
      AXD_PP_CK(cudaMemset(d_k, 0, qb));
      AXD_PP_CK(cudaMemset(d_v, 0, qb));
    }
  }

  void init_stage(int s, const ref::RawDenseWeights& rw) {
    StageCtx& stg = stages[static_cast<size_t>(s)];
    AXD_PP_CK(cudaSetDevice(stg.dev));
    AXD_PP_CK(cudaStreamCreateWithFlags(&stg.stream, cudaStreamNonBlocking));
    AXD_PP_CK(cudaEventCreateWithFlags(&stg.ev_stage_done, cudaEventDisableTiming));

    int cc_major = 0;
    (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, stg.dev);
    stg.use_wmma_fp16 = (cc_major >= 7) && !cfg.exact_fp32_fitq && cfg.allow_imma;

    auto rec_type = [&](uint32_t t) {
      if (kern::gpu::ggml_gpu::needs_iq_tables(t)) stg.any_iq_weights = true;
    };

    stg.d_rope_freqs = pp_upload_f32_span(rw.rope_freqs);
    if (s == 0 && spec.ple_dim > 0) {
      if (rw.ple_model_proj.ptr() != nullptr) {
        stg.ple_model_proj_type = rw.ple_model_proj.type;
        stg.ple_model_proj_rb = rw.ple_model_proj.row_bytes();
        stg.ple_model_proj_scale2 = rw.ple_model_proj.scale2;
        rec_type(stg.ple_model_proj_type);
        stg.d_ple_model_proj = pp_upload_sp_matrix(
            stg.ple_model_proj_type, rw.ple_model_proj.ptr(),
            spec.n_layer * spec.ple_dim, stg.ple_model_proj_rb, spec.n_embd, stg.ple_model_proj_is_sp);
      }
      stg.d_ple_proj_norm = pp_upload_f32_span(rw.ple_proj_norm);
    }

    if (s == S - 1) {
      stg.d_output_norm = pp_upload_f32_span(rw.output_norm);
      stg.head_type = rw.output_head.type;
      stg.head_rb = rw.output_head.row_bytes();
      stg.head_scale2 = rw.output_head.scale2;
      rec_type(stg.head_type);
      stg.d_output_head = pp_upload_sp_matrix(
          stg.head_type, rw.output_head.ptr(), spec.n_vocab, stg.head_rb, spec.n_embd, stg.head_is_sp);
    }

    const int n_local = stg.l_end - stg.l_begin;
    stg.layers.resize(static_cast<size_t>(n_local));
    bool any_attn_gate = false;
    int max_q_heads = 1;
    std::vector<kern::gpu::LayerKvPtrs> glob_ptrs_h;
    std::vector<kern::gpu::LayerKvPtrs> swa_ptrs_h;

    for (int loc = 0; loc < n_local; ++loc) {
      const int l = stg.l_begin + loc;
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      auto& ly = stg.layers[static_cast<size_t>(loc)];
      ly.global_layer_idx = l;

      stg.max_q_dim = std::max(stg.max_q_dim, ls.q_dim());
      stg.max_kv_dim = std::max(stg.max_kv_dim, ls.kv_dim());
      stg.max_head_dim = std::max(stg.max_head_dim, ls.head_dim);
      stg.max_n_ff = std::max(stg.max_n_ff, ls.n_ff);
      max_q_heads = std::max(max_q_heads, ls.n_head);
      if (ls.has_attn_gate) any_attn_gate = true;

      for (const auto& cd : cross_donors) {
        if (cd.donor_layer == l) ly.is_cross_stage_donor = true;
      }

      ly.d_attn_norm = pp_upload_f32_span(lw.attn_norm);
      ly.d_q_norm = pp_upload_f32_span(lw.q_norm);
      ly.d_k_norm = pp_upload_f32_span(lw.k_norm);
      ly.d_post_attn_norm = pp_upload_f32_span(lw.post_attn_norm);
      ly.d_ffn_norm = pp_upload_f32_span(lw.ffn_norm);
      ly.d_post_ffn_norm = pp_upload_f32_span(lw.post_ffn_norm);
      if (lw.has_layer_scalar) {
        const float sc_arr[1] = {lw.layer_scalar};
        ly.d_layer_scalar = pp_upload_f32_span(sc_arr);
      }
      ly.d_bq = pp_upload_f32_span(lw.bq);
      ly.d_bk = pp_upload_f32_span(lw.bk);
      ly.d_bv = pp_upload_f32_span(lw.bv);

      const bool owns_kv = (ls.kv_shared_from_layer < 0);
      ly.owns_kv_cache = owns_kv;
      ly.wq_type = lw.wq.type;
      ly.wk_type = owns_kv ? lw.wk.type : lw.wq.type;
      ly.wv_type = (owns_kv && !ls.k_eq_v) ? lw.wv.type : ly.wk_type;
      ly.wgate_type = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.type : lw.wq.type;
      ly.wo_type = lw.wo.type;
      ly.attn_type = ly.wq_type;
      ly.rb_wq = lw.wq.row_bytes();
      ly.rb_wk = owns_kv ? lw.wk.row_bytes() : 0;
      ly.rb_wv = (owns_kv && !ls.k_eq_v) ? lw.wv.row_bytes() : ly.rb_wk;
      ly.rb_wgate = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.row_bytes() : ly.rb_wq;
      ly.rb_qkvg = ly.rb_wq;
      ly.rb_wo = lw.wo.row_bytes();
      ly.wq_scale2 = lw.wq.scale2;
      ly.wk_scale2 = owns_kv ? lw.wk.scale2 : 1.0f;
      ly.wv_scale2 = (owns_kv && !ls.k_eq_v) ? lw.wv.scale2 : 1.0f;
      ly.wgate_scale2 = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.scale2 : 1.0f;
      ly.wo_scale2 = lw.wo.scale2;
      rec_type(ly.wq_type);
      if (owns_kv) {
        rec_type(ly.wk_type);
        if (!ls.k_eq_v) rec_type(ly.wv_type);
      }
      if (ls.has_attn_gate && lw.wgate.ptr()) rec_type(ly.wgate_type);
      rec_type(ly.wo_type);

      ly.qkvg_fused = owns_kv &&
                      (ly.wk_type == ly.wq_type) &&
                      (ls.k_eq_v || ly.wv_type == ly.wq_type) &&
                      (!ls.has_attn_gate || !lw.wgate.ptr() || ly.wgate_type == ly.wq_type);
      ly.qkvg_rows = ls.q_dim() +
                     (owns_kv ? (ls.kv_dim() + (ls.k_eq_v ? 0 : ls.kv_dim())) : 0) +
                     ((ls.has_attn_gate && lw.wgate.ptr()) ? ls.q_dim() : 0);
      if (ly.qkvg_fused) {
        std::vector<std::pair<const uint8_t*, int>> segs;
        int si = 0;
        segs.emplace_back(lw.wq.ptr(), ls.q_dim());
        ly.qkvg_scale2[si++] = ly.wq_scale2;
        segs.emplace_back(lw.wk.ptr(), ls.kv_dim());
        ly.qkvg_scale2[si++] = ly.wk_scale2;
        if (!ls.k_eq_v) {
          segs.emplace_back(lw.wv.ptr(), ls.kv_dim());
          ly.qkvg_scale2[si++] = ly.wv_scale2;
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          segs.emplace_back(lw.wgate.ptr(), ls.q_dim());
          ly.qkvg_scale2[si++] = ly.wgate_scale2;
        }
        ly.d_qkvg = pp_upload_sp_concat(ly.attn_type, segs, ly.rb_qkvg, spec.n_embd, ly.qkvg_is_sp);
      } else {
        ly.d_wq = pp_upload_sp_matrix(ly.wq_type, lw.wq.ptr(), ls.q_dim(), ly.rb_wq, spec.n_embd, ly.wq_is_sp);
        if (owns_kv) {
          ly.d_wk = pp_upload_sp_matrix(ly.wk_type, lw.wk.ptr(), ls.kv_dim(), ly.rb_wk, spec.n_embd, ly.wk_is_sp);
          if (!ls.k_eq_v) {
            ly.d_wv = pp_upload_sp_matrix(ly.wv_type, lw.wv.ptr(), ls.kv_dim(), ly.rb_wv, spec.n_embd, ly.wv_is_sp);
          }
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          ly.d_wgate = pp_upload_sp_matrix(ly.wgate_type, lw.wgate.ptr(), ls.q_dim(), ly.rb_wgate, spec.n_embd, ly.wgate_is_sp);
        }
      }
      ly.d_wo = pp_upload_sp_matrix(ly.wo_type, lw.wo.ptr(), spec.n_embd, ly.rb_wo, ls.q_dim(), ly.wo_is_sp);

      ly.ffn_gate_type = lw.ffn_gate.type;
      ly.ffn_up_type = lw.ffn_up.type;
      ly.ffn_down_type = lw.ffn_down.type;
      ly.rb_gate = lw.ffn_gate.row_bytes();
      ly.rb_up = lw.ffn_up.row_bytes();
      ly.rb_down = lw.ffn_down.row_bytes();
      ly.gate_scale2 = lw.ffn_gate.scale2;
      ly.up_scale2 = lw.ffn_up.scale2;
      ly.down_scale2 = lw.ffn_down.scale2;
      rec_type(ly.ffn_gate_type);
      rec_type(ly.ffn_up_type);
      rec_type(ly.ffn_down_type);
      ly.gu_fused = (ly.ffn_gate_type == ly.ffn_up_type);
      if (ly.gu_fused) {
        const std::pair<const uint8_t*, int> gu_segs[2] = {
            {lw.ffn_gate.ptr(), ls.n_ff},
            {lw.ffn_up.ptr(), ls.n_ff},
        };
        ly.d_gate_up = pp_upload_sp_concat(ly.ffn_gate_type, gu_segs, ly.rb_gate, spec.n_embd, ly.gu_is_sp);
      } else {
        ly.d_gate = pp_upload_sp_matrix(ly.ffn_gate_type, lw.ffn_gate.ptr(), ls.n_ff, ly.rb_gate, spec.n_embd, ly.gate_is_sp);
        ly.d_up = pp_upload_sp_matrix(ly.ffn_up_type, lw.ffn_up.ptr(), ls.n_ff, ly.rb_up, spec.n_embd, ly.up_is_sp);
      }
      ly.d_down = pp_upload_sp_matrix(ly.ffn_down_type, lw.ffn_down.ptr(), spec.n_embd, ly.rb_down, ls.n_ff, ly.down_is_sp);

      if (ls.has_ple && spec.ple_dim > 0 && lw.ple_inp_gate.ptr() && lw.ple_proj.ptr()) {
        ly.ple_inp_gate_type = lw.ple_inp_gate.type;
        ly.ple_proj_type = lw.ple_proj.type;
        ly.rb_ple_inp_gate = lw.ple_inp_gate.row_bytes();
        ly.rb_ple_proj = lw.ple_proj.row_bytes();
        ly.ple_inp_gate_scale2 = lw.ple_inp_gate.scale2;
        ly.ple_proj_scale2 = lw.ple_proj.scale2;
        rec_type(ly.ple_inp_gate_type);
        rec_type(ly.ple_proj_type);
        ly.d_ple_inp_gate = pp_upload_sp_matrix(
            ly.ple_inp_gate_type, lw.ple_inp_gate.ptr(), spec.ple_dim, ly.rb_ple_inp_gate, spec.n_embd, ly.ple_inp_gate_is_sp);
        ly.d_ple_proj = pp_upload_sp_matrix(
            ly.ple_proj_type, lw.ple_proj.ptr(), spec.n_embd, ly.rb_ple_proj, spec.ple_dim, ly.ple_proj_is_sp);
        ly.d_ple_post_norm = pp_upload_f32_span(lw.ple_post_norm);
      }

      if (owns_kv) {
        ly.use_swa_ring = (ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < cfg.max_context);
        alloc_kv_buffers(ly.use_swa_ring, ls.sliding_window, ls.kv_dim(), ls.n_head_kv,
                         ly.swa_ring_cap, ly.kv_cap_tokens,
                         ly.d_k_cache, ly.d_v_cache, ly.d_k_scale, ly.d_v_scale);
        kern::gpu::LayerKvPtrs kp{ly.d_k_cache, ly.d_v_cache, ly.d_k_scale, ly.d_v_scale, ls.kv_dim(), ls.n_head_kv};
        if (ly.use_swa_ring) {
          swa_ptrs_h.push_back(kp);
          stg.max_swa_kv_dim = std::max(stg.max_swa_kv_dim, ls.kv_dim());
        } else {
          glob_ptrs_h.push_back(kp);
          stg.max_glob_kv_dim = std::max(stg.max_glob_kv_dim, ls.kv_dim());
        }
      }
    }

    // Bind intra-stage or cross-stage `kv_shared_from_layer >= 0` borrowers:
    for (int loc = 0; loc < n_local; ++loc) {
      const int l = stg.l_begin + loc;
      const auto& ls = spec.layers[l];
      if (ls.kv_shared_from_layer < 0) continue;
      const int d = ls.kv_shared_from_layer;
      auto& ly = stg.layers[static_cast<size_t>(loc)];
      if (d >= stg.l_begin && d < stg.l_end) {
        const auto& donor = stg.layers[static_cast<size_t>(d - stg.l_begin)];
        ly.use_swa_ring = donor.use_swa_ring;
        ly.swa_ring_cap = donor.swa_ring_cap;
        ly.kv_cap_tokens = donor.kv_cap_tokens;
        ly.d_k_cache = donor.d_k_cache;
        ly.d_v_cache = donor.d_v_cache;
        ly.d_k_scale = donor.d_k_scale;
        ly.d_v_scale = donor.d_v_scale;
      } else {
        ly.cross_stage_donor_global = d;
        CrossStageKvMirror* found = nullptr;
        for (auto& mir : stg.kv_mirrors) {
          if (mir.donor_global_layer == d) { found = &mir; break; }
        }
        if (!found) {
          const auto& dls = spec.layers[d];
          stg.max_kv_dim = std::max(stg.max_kv_dim, dls.kv_dim());
          CrossStageKvMirror mir;
          mir.donor_global_layer = d;
          mir.use_swa_ring = (dls.is_sliding && dls.sliding_window > 0 && dls.sliding_window < cfg.max_context);
          alloc_kv_buffers(mir.use_swa_ring, dls.sliding_window, dls.kv_dim(), dls.n_head_kv,
                           mir.swa_ring_cap, mir.kv_cap_tokens,
                           mir.d_k_cache, mir.d_v_cache, mir.d_k_scale, mir.d_v_scale);
          kern::gpu::LayerKvPtrs kp{mir.d_k_cache, mir.d_v_cache, mir.d_k_scale, mir.d_v_scale, dls.kv_dim(), dls.n_head_kv};
          if (mir.use_swa_ring) {
            swa_ptrs_h.push_back(kp);
            stg.max_swa_kv_dim = std::max(stg.max_swa_kv_dim, dls.kv_dim());
          } else {
            glob_ptrs_h.push_back(kp);
            stg.max_glob_kv_dim = std::max(stg.max_glob_kv_dim, dls.kv_dim());
          }
          stg.kv_mirrors.push_back(mir);
          found = &stg.kv_mirrors.back();
        }
        ly.use_swa_ring = found->use_swa_ring;
        ly.swa_ring_cap = found->swa_ring_cap;
        ly.kv_cap_tokens = found->kv_cap_tokens;
        ly.d_k_cache = found->d_k_cache;
        ly.d_v_cache = found->d_v_cache;
        ly.d_k_scale = found->d_k_scale;
        ly.d_v_scale = found->d_v_scale;
      }
    }

    stg.n_glob_kv_layers = static_cast<int>(glob_ptrs_h.size());
    stg.n_swa_kv_layers = static_cast<int>(swa_ptrs_h.size());
    if (stg.n_glob_kv_layers > 0) {
      AXD_PP_CK(cudaMalloc(&stg.d_glob_kv_ptrs, glob_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs)));
      AXD_PP_CK(cudaMemcpy(stg.d_glob_kv_ptrs, glob_ptrs_h.data(),
                           glob_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs), cudaMemcpyHostToDevice));
    }
    if (stg.n_swa_kv_layers > 0) {
      AXD_PP_CK(cudaMalloc(&stg.d_swa_kv_ptrs, swa_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs)));
      AXD_PP_CK(cudaMemcpy(stg.d_swa_kv_ptrs, swa_ptrs_h.data(),
                           swa_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs), cudaMemcpyHostToDevice));
    }
    stg.max_kv_copy_pairs = std::max(1024, max_swa_win + 256);
    AXD_PP_CK(cudaMalloc(&stg.d_kv_copy_pairs, static_cast<size_t>(stg.max_kv_copy_pairs) * sizeof(int2)));
    if (use_paged_kv) {
      AXD_PP_CK(cudaMalloc(&stg.d_page_table,
                           static_cast<size_t>(num_slots * max_pages_per_slot) * sizeof(int32_t)));
      AXD_PP_CK(cudaMemset(stg.d_page_table, 0,
                           static_cast<size_t>(num_slots * max_pages_per_slot) * sizeof(int32_t)));
      AXD_PP_CK(cudaMalloc(&stg.d_row_req_slots, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
      AXD_PP_CK(cudaMalloc(&stg.d_slot_prefix_lens, static_cast<size_t>(kMaxBatchedSlots) * sizeof(int32_t)));
    }

    const size_t mb = static_cast<size_t>(max_batch);
    const int max_k_dim = std::max({spec.n_embd, stg.max_q_dim, stg.max_n_ff, std::max(1, spec.ple_dim)});
    const size_t max_nb128 = static_cast<size_t>((max_k_dim + 127) / 128);
    AXD_PP_CK(cudaMalloc(&stg.d_x, mb * spec.n_embd * sizeof(float)));
    AXD_PP_CK(cudaMalloc(&stg.d_x_norm, mb * spec.n_embd * sizeof(float)));
    AXD_PP_CK(cudaMalloc(&stg.d_q, 2ull * mb * stg.max_q_dim * sizeof(float)));
    stg.d_attn_out = stg.d_q + mb * stg.max_q_dim;
    AXD_PP_CK(cudaMalloc(&stg.d_k_raw, mb * stg.max_kv_dim * sizeof(float)));
    AXD_PP_CK(cudaMalloc(&stg.d_v_raw, mb * stg.max_kv_dim * sizeof(float)));
    if (any_attn_gate) {
      AXD_PP_CK(cudaMalloc(&stg.d_attn_gate, mb * stg.max_q_dim * sizeof(float)));
    }
    AXD_PP_CK(cudaMalloc(&stg.d_proj_tmp, mb * spec.n_embd * sizeof(float)));
    stg.d_ffn_accum = stg.d_proj_tmp;
    AXD_PP_CK(cudaMalloc(&stg.d_gate_buf, 2ull * mb * stg.max_n_ff * sizeof(float)));
    stg.d_up_buf = stg.d_gate_buf + mb * stg.max_n_ff;
    stg.d_h_buf = stg.d_gate_buf;

    AXD_PP_CK(cudaMalloc(&stg.d_xq, mb * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    if (cfg.exact_fp32_fitq) {
      AXD_PP_CK(cudaMalloc(&stg.d_x_rot, mb * max_nb128 * 128 * sizeof(float)));
      AXD_PP_CK(cudaMalloc(&stg.d_x_sum, mb * max_nb128 * sizeof(float)));
    }
    if (stg.use_wmma_fp16) {
      AXD_PP_CK(cudaMalloc(&stg.d_x_rot_f16, mb * max_nb128 * 128 * sizeof(__half)));
      const int max_n_mat = std::max({2 * stg.max_n_ff, stg.max_q_dim * 2 + 2 * stg.max_kv_dim, (s == S - 1) ? spec.n_vocab : 0});
      stg.w_full_f16_bytes = std::min<size_t>(
          static_cast<size_t>(max_n_mat) * static_cast<size_t>(max_k_dim) * sizeof(__half),
          64ull << 20);
      stg.w_full_f16_bytes = std::max<size_t>(stg.w_full_f16_bytes, 16ull << 20);
      AXD_PP_CK(cudaMalloc(&stg.d_w_full_f16, stg.w_full_f16_bytes));
    }

    stg.max_splitkv_slots = std::max(2048, kMaxSpecWindow * max_q_heads * 16);
    AXD_PP_CK(cudaMalloc(&stg.d_splitkv_out,
                         static_cast<size_t>(stg.max_splitkv_slots) * stg.max_head_dim * sizeof(float)));
    AXD_PP_CK(cudaMalloc(&stg.d_splitkv_ml, static_cast<size_t>(stg.max_splitkv_slots) * sizeof(float2)));
    if (spec.family == model::Family::Gemma4) {
      AXD_PP_CK(cudaMalloc(&stg.d_vision_block_id, mb * sizeof(int32_t)));
    }

    AXD_PP_CK(cudaMalloc(&stg.d_positions, mb * sizeof(int32_t)));
    AXD_PP_CK(cudaMalloc(&stg.d_slots_swa, mb * sizeof(int32_t)));
    AXD_PP_CK(cudaMalloc(&stg.d_slots_glob, mb * sizeof(int32_t)));
    AXD_PP_CK(cudaMalloc(&stg.d_tree_mask, static_cast<size_t>(kMaxSpecWindow) * sizeof(uint32_t)));
    AXD_PP_CK(cudaMalloc(&stg.d_commit_src_swa, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_PP_CK(cudaMalloc(&stg.d_commit_src_glob, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));

    if (spec.ple_dim > 0) {
      const size_t packed_ple = static_cast<size_t>(spec.n_layer) * static_cast<size_t>(spec.ple_dim);
      AXD_PP_CK(cudaMalloc(&stg.d_ple_all, mb * packed_ple * sizeof(float)));
      AXD_PP_CK(cudaMalloc(&stg.d_ple_gate, mb * static_cast<size_t>(spec.ple_dim) * sizeof(float)));
      if (s == 0 && !h_ple_table.empty()) {
        AXD_PP_CK(cudaMalloc(&stg.d_ple_tok, mb * packed_ple * sizeof(float)));
      }
    }

    if (s == S - 1) {
      AXD_PP_CK(cudaMalloc(&stg.d_logits, static_cast<size_t>(kMaxSpecWindow) * spec.n_vocab * sizeof(float)));
      AXD_PP_CK(cudaMalloc(&stg.d_argmax, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
      AXD_PP_CK(cudaMalloc(&stg.d_argmax_pval,
                           static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(float)));
      AXD_PP_CK(cudaMalloc(&stg.d_argmax_pidx,
                           static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
      AXD_PP_CK(cudaMalloc(&stg.d_top20_s1_val,
                           static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
      AXD_PP_CK(cudaMalloc(&stg.d_top20_s1_idx,
                           static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_PP_CK(cudaMalloc(&stg.d_top20_s1_lse,
                           static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * sizeof(float)));
      AXD_PP_CK(cudaMalloc(&stg.d_top20_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_PP_CK(cudaMalloc(&stg.d_top20_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_PP_CK(cudaMalloc(&stg.d_top20_lse, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));
      AXD_PP_CK(cudaMallocHost(&stg.h_top20_val_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_PP_CK(cudaMallocHost(&stg.h_top20_idx_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_PP_CK(cudaMallocHost(&stg.h_top20_lse_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));
      AXD_PP_CK(cudaMallocHost(&stg.h_argmax_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    }

    if (cfg.lora != nullptr && !cfg.lora->empty()) {
      if (s == 0 && spec.ple_dim > 0) {
        stg.lora_ple_model_proj = pp_upload_lora_vec(cfg.lora->ple_model_proj, stg.max_lora_rank);
      }
      if (s == S - 1) {
        stg.lora_output_head = pp_upload_lora_vec(cfg.lora->output_head, stg.max_lora_rank);
      }
      stg.lora_layers.resize(static_cast<size_t>(n_local));
      for (int loc = 0; loc < n_local; ++loc) {
        const int l = stg.l_begin + loc;
        if (static_cast<size_t>(l) >= cfg.lora->layers.size()) break;
        const auto& src = cfg.lora->layers[static_cast<size_t>(l)];
        auto& dst = stg.lora_layers[static_cast<size_t>(loc)];
        dst.wq = pp_upload_lora_vec(src.wq, stg.max_lora_rank);
        dst.wk = pp_upload_lora_vec(src.wk, stg.max_lora_rank);
        dst.wv = pp_upload_lora_vec(src.wv, stg.max_lora_rank);
        dst.wgate = pp_upload_lora_vec(src.wgate, stg.max_lora_rank);
        dst.wo = pp_upload_lora_vec(src.wo, stg.max_lora_rank);
        dst.ffn_gate = pp_upload_lora_vec(src.ffn_gate, stg.max_lora_rank);
        dst.ffn_up = pp_upload_lora_vec(src.ffn_up, stg.max_lora_rank);
        dst.ffn_down = pp_upload_lora_vec(src.ffn_down, stg.max_lora_rank);
        dst.ple_inp_gate = pp_upload_lora_vec(src.ple_inp_gate, stg.max_lora_rank);
        dst.ple_proj = pp_upload_lora_vec(src.ple_proj, stg.max_lora_rank);
      }
      if (stg.max_lora_rank > 0) {
        AXD_PP_CK(cudaMalloc(&stg.d_lora_tmp, mb * static_cast<size_t>(stg.max_lora_rank) * sizeof(float)));
      }
    }

    if (stg.any_iq_weights) {
      if (!kern::gpu::ggml_gpu::ensure_ggml_tables_uploaded(stg.dev)) {
        vx::fail("PP: failed to upload GGML IQ lookup tables to device {}", stg.dev);
      }
    }
    AXD_PP_CK(cudaStreamSynchronize(stg.stream));
  }

  bool has_token_embd_lora() const {
    return cfg.lora != nullptr && !cfg.lora->token_embd.empty();
  }

  void apply_lora_stage(StageCtx& stg,
                        const std::vector<GpuLoraPairPp>& lst,
                        const float* d_in,
                        int ldx,
                        int M,
                        float* d_out,
                        int ldy) {
    if (lst.empty() || !stg.d_lora_tmp) return;
    for (const auto& gp : lst) {
      kern::gpu::launch_lora_sidecar(
          stg.stream, d_in, ldx, gp.d_a, gp.d_b,
          M, gp.in_dim, gp.out_dim, gp.rank, gp.scale,
          stg.d_lora_tmp, d_out, ldy);
    }
  }

  void linear_segs_stage(StageCtx& stg,
                         uint32_t type,
                         const uint8_t* d_w,
                         size_t rb,
                         int N,
                         int K,
                         const float* d_in,
                         int ld,
                         int M,
                         const kern::gpu::OutSeg4& segs,
                         bool accumulate,
                         bool in_ffn,
                         bool is_sp) {
    if (!d_w || N <= 0 || K <= 0 || M <= 0) return;
    if (pp_is_trellis128(type) && (K % 128 == 0)) {
      kern::gpu::launch_quantize_fitq_act(
          stg.stream, d_in, ld, M, K,
          stg.d_xq,
          cfg.exact_fp32_fitq ? stg.d_x_rot : nullptr,
          cfg.exact_fp32_fitq ? stg.d_x_sum : nullptr,
          stg.use_wmma_fp16 ? stg.d_x_rot_f16 : nullptr,
          pp_is_vtq(type));
    } else if (stg.use_wmma_fp16 && stg.d_x_rot_f16 != nullptr &&
               (pp_is_bfp(type) ||
                type == static_cast<uint32_t>(vx::GgmlType::F16) ||
                (kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(type) && M >= 16))) {
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(stg.stream, d_in, ld, M, K, stg.d_x_rot_f16);
    }
    kern::gpu::launch_dense_linear_segs_cuda(
        stg.stream, type, d_w, rb, N, K,
        d_in, ld, stg.d_xq, stg.d_x_rot, stg.d_x_sum, M, segs,
        accumulate, cfg.exact_fp32_fitq, cfg.allow_imma,
        stg.use_wmma_fp16 ? stg.d_x_rot_f16 : nullptr,
        cfg.force_wmma_fp16, stg.d_w_full_f16, stg.w_full_f16_bytes, is_sp,
        !in_ffn, false);
  }

  void linear_stage(StageCtx& stg,
                    uint32_t type,
                    const uint8_t* d_w,
                    size_t rb,
                    int N,
                    int K,
                    const float* d_in,
                    int ld,
                    int M,
                    float* d_out,
                    int ldy,
                    bool accumulate,
                    bool in_ffn,
                    bool is_sp,
                    float scale2 = 1.0f) {
    linear_segs_stage(stg, type, d_w, rb, N, K, d_in, ld, M,
                      kern::gpu::OutSeg4::single(d_out, N, ldy, scale2),
                      accumulate, in_ffn, is_sp);
  }

  void handoff_device_f32(int src_s, const float* d_src, int dst_s, float* d_dst, size_t elems, float* h_pin) {
    if (elems == 0) return;
    StageCtx& a = stages[static_cast<size_t>(src_s)];
    StageCtx& b = stages[static_cast<size_t>(dst_s)];
    const size_t bytes = elems * sizeof(float);
    if (a.dev == b.dev) {
      AXD_PP_CK(cudaSetDevice(a.dev));
      AXD_PP_CK(cudaEventRecord(a.ev_stage_done, a.stream));
      AXD_PP_CK(cudaStreamWaitEvent(b.stream, a.ev_stage_done, 0));
      AXD_PP_CK(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, b.stream));
    } else if (p2p_matrix[src_s][dst_s]) {
      AXD_PP_CK(cudaSetDevice(a.dev));
      AXD_PP_CK(cudaEventRecord(a.ev_stage_done, a.stream));
      AXD_PP_CK(cudaSetDevice(b.dev));
      AXD_PP_CK(cudaStreamWaitEvent(b.stream, a.ev_stage_done, 0));
      AXD_PP_CK(cudaMemcpyPeerAsync(d_dst, b.dev, d_src, a.dev, bytes, b.stream));
    } else {
      AXD_PP_CK(cudaSetDevice(a.dev));
      AXD_PP_CK(cudaMemcpyAsync(h_pin, d_src, bytes, cudaMemcpyDeviceToHost, a.stream));
      AXD_PP_CK(cudaStreamSynchronize(a.stream));
      AXD_PP_CK(cudaSetDevice(b.dev));
      AXD_PP_CK(cudaMemcpyAsync(d_dst, h_pin, bytes, cudaMemcpyHostToDevice, b.stream));
    }
  }

  void sync_page_table_all_if_dirty() {
    if (!use_paged_kv || !kv_pool || !kv_pool->page_table_dirty()) return;
    kv_pool->export_flat_page_table(h_page_table_flat, max_pages_per_slot);
    kv_pool->clear_page_table_dirty();
    for (auto& stg : stages) {
      AXD_PP_CK(cudaSetDevice(stg.dev));
      AXD_PP_CK(cudaMemcpyAsync(stg.d_page_table, h_page_table_flat.data(),
                                h_page_table_flat.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stg.stream));
    }
  }

  void execute_kv_pair_copies_all(bool is_swa, std::span<const int2> pairs) {
    if (pairs.empty()) return;
    for (auto& stg : stages) {
      const kern::gpu::LayerKvPtrs* d_ptrs = is_swa ? stg.d_swa_kv_ptrs : stg.d_glob_kv_ptrs;
      const int n_ly = is_swa ? stg.n_swa_kv_layers : stg.n_glob_kv_layers;
      const int max_dim = is_swa ? stg.max_swa_kv_dim : stg.max_glob_kv_dim;
      if (!d_ptrs || n_ly <= 0 || max_dim <= 0) continue;
      AXD_PP_CK(cudaSetDevice(stg.dev));
      for (size_t off = 0; off < pairs.size(); off += static_cast<size_t>(stg.max_kv_copy_pairs)) {
        const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(stg.max_kv_copy_pairs), pairs.size() - off));
        AXD_PP_CK(cudaMemcpyAsync(stg.d_kv_copy_pairs, pairs.data() + off,
                                  static_cast<size_t>(chunk) * sizeof(int2),
                                  cudaMemcpyHostToDevice, stg.stream));
        kern::gpu::launch_copy_kv_pairs_all_layers(
            kv_mode, stg.stream, d_ptrs, n_ly, max_dim, stg.d_kv_copy_pairs, chunk);
      }
      AXD_PP_CK(cudaStreamSynchronize(stg.stream));
    }
  }

  void execute_cow_page_ops_all(std::span<const KvPageCopyOp> ops) {
    if (ops.empty()) return;
    std::vector<int2> pairs;
    pairs.reserve(ops.size() * kKvPageTokens);
    for (const auto& op : ops) {
      if (op.src_page < 0 || op.dst_page < 0 || op.src_page == op.dst_page || op.num_tokens <= 0) continue;
      const int cnt = std::min(op.num_tokens, kKvPageTokens);
      for (int i = 0; i < cnt; ++i) {
        pairs.push_back(make_int2(op.src_page * kKvPageTokens + i, op.dst_page * kKvPageTokens + i));
      }
    }
    execute_kv_pair_copies_all(/*is_swa=*/false, pairs);
  }

  void forward_body(const int32_t* tokens,
                    int M,
                    int prefix_before,
                    const int32_t* h_positions,
                    const int32_t* h_slots_swa,
                    const int32_t* h_slots_glob,
                    const uint32_t* h_tree_mask,
                    bool is_prefill_chunk,
                    bool last_token_logits_only,
                    bool need_host_logits,
                    bool want_top20,
                    bool skip_lm_head,
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans,
                    bool want_lse,
                    bool paged_active,
                    int paged_prefill_slot,
                    const int32_t* h_row_req_slots,
                    const int32_t* h_slot_prefix_lens,
                    int splitkv_override,
                    int32_t* argmax_out,
                    float* logits_out,
                    Top20Row* top20_out) {
    if (M <= 0) return;

    // 1. Host token embedding (+ optional token_embd LoRA & PLE lookup)
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      if (tid < 0 || tid >= spec.n_vocab) vx::fail("PP: token_id {} out of [0, {})", tid, spec.n_vocab);
      float* dst = h_embd_stage.data() + static_cast<size_t>(m) * spec.n_embd;
      vx::quant::dequant_row_scaled(embd_type, h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                                    spec.n_embd, embd_scale2, dst);
      if (has_token_embd_lora()) model::apply_lora_token_embd_cpu(cfg.lora->token_embd, tid, dst);
      if (!spec.has_embed_norm && spec.embd_scale != 1.0f) {
        for (int i = 0; i < spec.n_embd; ++i) dst[i] *= spec.embd_scale;
      }
    }

    if (spec.ple_dim > 0 && !h_ple_table.empty()) {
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
    }

    std::vector<int32_t> h_vis_bid;
    if (spec.family == model::Family::Gemma4 && !chunk_mm_spans.empty()) {
      h_vis_bid.assign(static_cast<size_t>(M), -1);
      int next_bid = 0;
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr && sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          std::fill_n(h_vis_bid.data() + sp.token_offset, sp.num_tokens, next_bid++);
        }
      }
      if (next_bid == 0) h_vis_bid.clear();
    }

    // 2. Stage 0 input staging & PLE projection
    {
      StageCtx& stg0 = stages[0];
      AXD_PP_CK(cudaSetDevice(stg0.dev));
      AXD_PP_CK(cudaMemcpyAsync(stg0.d_x, h_embd_stage.data(),
                                static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, stg0.stream));
      if (spec.has_embed_norm) {
        kern::gpu::k_rmsnorm_rows<<<M, 256, 0, stg0.stream>>>(
            stg0.d_x, spec.n_embd, nullptr, spec.n_embd, spec.rms_eps, false,
            stg0.d_x, spec.n_embd);
        if (spec.embd_scale != 1.0f) {
          const int tot = M * spec.n_embd;
          k_pp_scale_f32_inplace<<<(tot + 255) / 256, 256, 0, stg0.stream>>>(stg0.d_x, tot, spec.embd_scale);
        }
      }
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr && sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          AXD_PP_CK(cudaMemcpyAsync(
              stg0.d_x + static_cast<size_t>(sp.token_offset) * spec.n_embd,
              sp.embeds_f32,
              static_cast<size_t>(sp.num_tokens) * spec.n_embd * sizeof(float),
              cudaMemcpyHostToDevice, stg0.stream));
        }
      }
      if (spec.ple_dim > 0 && stg0.d_ple_all != nullptr && stg0.d_ple_model_proj != nullptr) {
        const int packed_ple = spec.n_layer * spec.ple_dim;
        if (!h_ple_table.empty() && stg0.d_ple_tok != nullptr) {
          AXD_PP_CK(cudaMemcpyAsync(stg0.d_ple_tok, h_ple_tok_stage.data(),
                                    static_cast<size_t>(M) * packed_ple * sizeof(float),
                                    cudaMemcpyHostToDevice, stg0.stream));
        }
        linear_stage(stg0, stg0.ple_model_proj_type, stg0.d_ple_model_proj, stg0.ple_model_proj_rb,
                     packed_ple, spec.n_embd, stg0.d_x, spec.n_embd, M, stg0.d_ple_all, packed_ple,
                     false, false, stg0.ple_model_proj_is_sp, stg0.ple_model_proj_scale2);
        apply_lora_stage(stg0, stg0.lora_ple_model_proj, stg0.d_x, spec.n_embd, M, stg0.d_ple_all, packed_ple);
        kern::gpu::k_ple_scale_norm_combine<<<M * spec.n_layer, 256, 0, stg0.stream>>>(
            stg0.d_ple_all, stg0.d_ple_proj_norm, (!h_ple_table.empty() ? stg0.d_ple_tok : nullptr),
            spec.n_layer, spec.ple_dim,
            1.0f / std::sqrt(static_cast<float>(spec.n_embd)),
            std::sqrt(static_cast<float>(spec.ple_dim)),
            spec.rms_eps, spec.norm_add_unit_offset);
      }
    }

    const int splitkv_hint = (splitkv_override >= 0) ? splitkv_override : prefix_before;
    const float post_eps = spec.effective_post_rms_eps();
    const bool capture_taps_now =
        !tap_layer_ids.empty() && stages[0].d_tap_stage_bf16 != nullptr &&
        (!is_prefill_chunk || prefill_tap_min_pos <= 0 || (prefix_before + M > prefill_tap_min_pos));

    // 3. Execute Pipeline Stages `s = 0 .. S - 1`
    for (int s = 0; s < S; ++s) {
      StageCtx& stg = stages[static_cast<size_t>(s)];
      if (s > 0) {
        handoff_device_f32(s - 1, stages[static_cast<size_t>(s - 1)].d_x,
                           s, stg.d_x,
                           static_cast<size_t>(M) * spec.n_embd, h_handoff_pin);
        if (spec.ple_dim > 0 && stg.d_ple_all != nullptr && stages[0].d_ple_all != nullptr) {
          handoff_device_f32(s - 1, stages[static_cast<size_t>(s - 1)].d_ple_all,
                             s, stg.d_ple_all,
                             static_cast<size_t>(M) * spec.n_layer * spec.ple_dim, h_ple_handoff_pin);
        }
      }

      AXD_PP_CK(cudaSetDevice(stg.dev));
      AXD_PP_CK(cudaMemcpyAsync(stg.d_positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stg.stream));
      if (h_slots_swa) {
        AXD_PP_CK(cudaMemcpyAsync(stg.d_slots_swa, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stg.stream));
      }
      if (h_slots_glob) {
        AXD_PP_CK(cudaMemcpyAsync(stg.d_slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stg.stream));
      }
      if (h_tree_mask) {
        AXD_PP_CK(cudaMemcpyAsync(stg.d_tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, stg.stream));
      }
      const int32_t* eff_vis_bid = nullptr;
      if (!h_vis_bid.empty() && stg.d_vision_block_id != nullptr) {
        AXD_PP_CK(cudaMemcpyAsync(stg.d_vision_block_id, h_vis_bid.data(),
                                  static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stg.stream));
        eff_vis_bid = stg.d_vision_block_id;
      }

      // Populate any cross-stage KV mirrors needed by this stage:
      for (auto& mir : stg.kv_mirrors) {
        for (const auto& cd : cross_donors) {
          if (cd.donor_layer != mir.donor_global_layer) continue;
          AXD_PP_CK(cudaMemcpyAsync(stg.d_k_raw, cd.h_k_raw.data(),
                                    static_cast<size_t>(M) * cd.kv_dim * sizeof(float),
                                    cudaMemcpyHostToDevice, stg.stream));
          if (!cd.k_eq_v) {
            AXD_PP_CK(cudaMemcpyAsync(stg.d_v_raw, cd.h_v_raw.data(),
                                      static_cast<size_t>(M) * cd.kv_dim * sizeof(float),
                                      cudaMemcpyHostToDevice, stg.stream));
          }
          float* d_tmp_bk = pp_upload_f32_span(cd.bk);
          float* d_tmp_bv = pp_upload_f32_span(cd.bv);
          float* d_tmp_kn = pp_upload_f32_span(cd.k_norm);
          const int32_t* d_mslots = mir.use_swa_ring ? (h_slots_swa ? stg.d_slots_swa : nullptr)
                                                     : (h_slots_glob ? stg.d_slots_glob : nullptr);
          const int ring_or_cap = mir.use_swa_ring ? mir.swa_ring_cap : mir.kv_cap_tokens;
          const bool use_rf = model::layer_uses_rope_freqs(spec, spec.layers[cd.donor_layer]) &&
                              (stg.d_rope_freqs != nullptr && rope_freqs_len > 0);
          const int prep_grid = std::min(1024, (M * (cd.n_head_kv * 2) + 7) / 8);
          kern::gpu::launch_qkv_prep_and_cache_write_mode(
              kv_mode, stg.stream, std::max(1, prep_grid),
              stg.d_q, stg.d_k_raw, cd.k_eq_v ? nullptr : stg.d_v_raw,
              nullptr, d_tmp_bk, d_tmp_bv, nullptr, d_tmp_kn,
              M, /*n_head=*/0, cd.n_head_kv, cd.head_dim, cd.rope_dim,
              cd.rope_base, spec.rope_neox, cd.rope_prop, spec.rms_eps, spec.norm_add_unit_offset,
              cd.k_eq_v, cd.has_v_norm, mir.use_swa_ring, ring_or_cap,
              stg.d_positions, d_mslots, mir.d_k_cache, mir.d_v_cache, mir.d_k_scale, mir.d_v_scale,
              nullptr, 0, 0,
              cd.rope_factor, cd.rope_p0, cd.rope_p1, cd.rope_orig_ctx,
              static_cast<int>(cd.rope_scale_type), cd.rope_mscale,
              use_rf ? stg.d_rope_freqs : nullptr, use_rf ? rope_freqs_len : 0);
          AXD_PP_CK(cudaStreamSynchronize(stg.stream));
          if (d_tmp_bk) (void)cudaFree(d_tmp_bk);
          if (d_tmp_bv) (void)cudaFree(d_tmp_bv);
          if (d_tmp_kn) (void)cudaFree(d_tmp_kn);
        }
      }

      kern::gpu::PagedKvParams paged{};
      if (paged_active && stg.d_page_table != nullptr) {
        paged.d_page_table = stg.d_page_table;
        paged.page_table_stride = max_pages_per_slot;
        paged.swa_slot_stride = uniform_swa_ring_cap;
        paged.prefill_req_slot = paged_prefill_slot;
        if (h_row_req_slots) {
          AXD_PP_CK(cudaMemcpyAsync(stg.d_row_req_slots, h_row_req_slots,
                                    static_cast<size_t>(M) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stg.stream));
          paged.d_row_req_slots = stg.d_row_req_slots;
        }
        if (h_slot_prefix_lens) {
          AXD_PP_CK(cudaMemcpyAsync(stg.d_slot_prefix_lens, h_slot_prefix_lens,
                                    static_cast<size_t>(kMaxBatchedSlots) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stg.stream));
          paged.d_slot_prefix_lens = stg.d_slot_prefix_lens;
        }
      }

      const int n_local = stg.l_end - stg.l_begin;
      bool stage_wrote_tap = false;
      for (int loc = 0; loc < n_local; ++loc) {
        const int l = stg.l_begin + loc;
        const auto& ls = spec.layers[l];
        const auto& ly = stg.layers[static_cast<size_t>(loc)];
        const GpuLoraLayerPp* ll_lora =
            (static_cast<size_t>(loc) < stg.lora_layers.size()) ? &stg.lora_layers[static_cast<size_t>(loc)] : nullptr;

        kern::gpu::k_rmsnorm_rows<<<M, 256, 0, stg.stream>>>(
            stg.d_x, spec.n_embd, ly.d_attn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
            stg.d_x_norm, spec.n_embd);

        if (ly.qkvg_fused) {
          kern::gpu::OutSeg4 segs;
          int cur_end = 0;
          int si = 0;
          segs.y[si] = stg.d_q; cur_end += ls.q_dim(); segs.end_row[si] = cur_end; segs.ldy[si] = ls.q_dim(); segs.scale[si] = ly.qkvg_scale2[si]; ++si;
          segs.y[si] = stg.d_k_raw; cur_end += ls.kv_dim(); segs.end_row[si] = cur_end; segs.ldy[si] = ls.kv_dim(); segs.scale[si] = ly.qkvg_scale2[si]; ++si;
          if (!ls.k_eq_v) {
            segs.y[si] = stg.d_v_raw; cur_end += ls.kv_dim(); segs.end_row[si] = cur_end; segs.ldy[si] = ls.kv_dim(); segs.scale[si] = ly.qkvg_scale2[si]; ++si;
          }
          if (ls.has_attn_gate && stg.d_attn_gate) {
            segs.y[si] = stg.d_attn_gate; cur_end += ls.q_dim(); segs.end_row[si] = cur_end; segs.ldy[si] = ls.q_dim(); segs.scale[si] = ly.qkvg_scale2[si]; ++si;
          }
          segs.nseg = si;
          linear_segs_stage(stg, ly.attn_type, ly.d_qkvg, ly.rb_qkvg, ly.qkvg_rows, spec.n_embd,
                            stg.d_x_norm, spec.n_embd, M, segs, false, false, ly.qkvg_is_sp);
        } else {
          linear_stage(stg, ly.wq_type, ly.d_wq, ly.rb_wq, ls.q_dim(), spec.n_embd,
                       stg.d_x_norm, spec.n_embd, M, stg.d_q, ls.q_dim(), false, false, ly.wq_is_sp, ly.wq_scale2);
          if (ly.owns_kv_cache) {
            linear_stage(stg, ly.wk_type, ly.d_wk, ly.rb_wk, ls.kv_dim(), spec.n_embd,
                         stg.d_x_norm, spec.n_embd, M, stg.d_k_raw, ls.kv_dim(), false, false, ly.wk_is_sp, ly.wk_scale2);
            if (!ls.k_eq_v) {
              linear_stage(stg, ly.wv_type, ly.d_wv, ly.rb_wv, ls.kv_dim(), spec.n_embd,
                           stg.d_x_norm, spec.n_embd, M, stg.d_v_raw, ls.kv_dim(), false, false, ly.wv_is_sp, ly.wv_scale2);
            }
          }
          if (ls.has_attn_gate && ly.d_wgate && stg.d_attn_gate) {
            linear_stage(stg, ly.wgate_type, ly.d_wgate, ly.rb_wgate, ls.q_dim(), spec.n_embd,
                         stg.d_x_norm, spec.n_embd, M, stg.d_attn_gate, ls.q_dim(), false, false, ly.wgate_is_sp, ly.wgate_scale2);
          }
        }
        if (ll_lora && ll_lora->has_attn_in()) {
          apply_lora_stage(stg, ll_lora->wq, stg.d_x_norm, spec.n_embd, M, stg.d_q, ls.q_dim());
          if (ly.owns_kv_cache) {
            apply_lora_stage(stg, ll_lora->wk, stg.d_x_norm, spec.n_embd, M, stg.d_k_raw, ls.kv_dim());
            if (!ls.k_eq_v) apply_lora_stage(stg, ll_lora->wv, stg.d_x_norm, spec.n_embd, M, stg.d_v_raw, ls.kv_dim());
          }
          if (ls.has_attn_gate && stg.d_attn_gate) {
            apply_lora_stage(stg, ll_lora->wgate, stg.d_x_norm, spec.n_embd, M, stg.d_attn_gate, ls.q_dim());
          }
        }

        if (ly.is_cross_stage_donor) {
          for (auto& cd : cross_donors) {
            if (cd.donor_layer == l) {
              AXD_PP_CK(cudaMemcpyAsync(cd.h_k_raw.data(), stg.d_k_raw,
                                        static_cast<size_t>(M) * ls.kv_dim() * sizeof(float),
                                        cudaMemcpyDeviceToHost, stg.stream));
              if (!ls.k_eq_v) {
                AXD_PP_CK(cudaMemcpyAsync(cd.h_v_raw.data(), stg.d_v_raw,
                                          static_cast<size_t>(M) * ls.kv_dim() * sizeof(float),
                                          cudaMemcpyDeviceToHost, stg.stream));
              }
              AXD_PP_CK(cudaStreamSynchronize(stg.stream));
            }
          }
        }

        const bool use_swa = ly.use_swa_ring;
        const int32_t* d_layer_slots = use_swa ? (h_slots_swa ? stg.d_slots_swa : nullptr)
                                               : (h_slots_glob ? stg.d_slots_glob : nullptr);
        const bool is_paged_prefill_call = (paged.d_page_table != nullptr && paged.d_row_req_slots == nullptr);
        const int32_t* d_attn_kv_slots = is_paged_prefill_call ? nullptr : d_layer_slots;
        const int ring_or_cap = use_swa ? ly.swa_ring_cap : ly.kv_cap_tokens;
        const int prep_grid = std::min(1024, (M * (ls.n_head + ls.n_head_kv) + 7) / 8);
        const float rope_p0 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                  ? ls.rope_yarn_beta_fast
                                  : ls.rope_llama3_low_freq;
        const float rope_p1 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                  ? ls.rope_yarn_beta_slow
                                  : ls.rope_llama3_high_freq;
        const bool use_rf = model::layer_uses_rope_freqs(spec, ls) && (stg.d_rope_freqs != nullptr && rope_freqs_len > 0);

        if (!ly.owns_kv_cache) {
          kern::gpu::launch_qkv_prep_q_only(
              stg.stream, kv_mode, stg.d_q, ly.d_bq, ly.d_q_norm,
              M, ls.n_head, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              stg.d_positions, nullptr, 0,
              ls.rope_llama3_factor, rope_p0, rope_p1, ls.rope_llama3_orig_ctx,
              static_cast<int>(ls.rope_scaling_type), ls.rope_yarn_mscale,
              use_rf ? stg.d_rope_freqs : nullptr, use_rf ? rope_freqs_len : 0);
        } else {
          kern::gpu::launch_qkv_prep_and_cache_write_mode(
              kv_mode, stg.stream, prep_grid,
              stg.d_q, stg.d_k_raw, ls.k_eq_v ? nullptr : stg.d_v_raw,
              ly.d_bq, ly.d_bk, ly.d_bv, ly.d_q_norm, ly.d_k_norm,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, use_swa, ring_or_cap,
              stg.d_positions, d_layer_slots, ly.d_k_cache, ly.d_v_cache, ly.d_k_scale, ly.d_v_scale,
              nullptr, 0, 0,
              ls.rope_llama3_factor, rope_p0, rope_p1, ls.rope_llama3_orig_ctx,
              static_cast<int>(ls.rope_scaling_type), ls.rope_yarn_mscale,
              use_rf ? stg.d_rope_freqs : nullptr, use_rf ? rope_freqs_len : 0);
        }

        kern::gpu::launch_flash_attention_mode(
            kv_mode, stg.stream, stg.d_q, ly.d_k_cache, ly.d_v_cache,
            M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, use_swa, ls.sliding_window, ring_or_cap,
            stg.d_positions, d_attn_kv_slots, h_tree_mask ? stg.d_tree_mask : nullptr,
            stg.d_attn_out, ly.d_k_scale, ly.d_v_scale, nullptr,
            stg.d_splitkv_out, stg.d_splitkv_ml, stg.max_splitkv_slots, splitkv_hint,
            ls.is_sliding ? eff_vis_bid : nullptr, paged);

        if (ls.has_attn_gate && stg.d_attn_gate) {
          const int gtot = M * ls.q_dim();
          kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, stg.stream>>>(
              stg.d_attn_out, stg.d_attn_gate, gtot, nullptr);
        }

        const bool fuse_wo_res = !ls.has_post_attn_norm;
        float* const wo_dst = fuse_wo_res ? stg.d_x : stg.d_proj_tmp;
        linear_stage(stg, ly.wo_type, ly.d_wo, ly.rb_wo, spec.n_embd, ls.q_dim(),
                     stg.d_attn_out, ls.q_dim(), M, wo_dst, spec.n_embd,
                     fuse_wo_res, false, ly.wo_is_sp, ly.wo_scale2);
        if (ll_lora && ll_lora->has_wo()) {
          apply_lora_stage(stg, ll_lora->wo, stg.d_attn_out, ls.q_dim(), M, wo_dst, spec.n_embd);
        }
        if (!fuse_wo_res) {
          kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, stg.stream>>>(
              stg.d_x, spec.n_embd, stg.d_proj_tmp, spec.n_embd, nullptr, 0,
              ly.d_post_attn_norm, nullptr, spec.n_embd, post_eps, spec.norm_add_unit_offset);
        }

        kern::gpu::k_rmsnorm_rows<<<M, 256, 0, stg.stream>>>(
            stg.d_x, spec.n_embd, ly.d_ffn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
            stg.d_x_norm, spec.n_embd);

        if (ly.gu_fused) {
          kern::gpu::OutSeg4 gu_segs;
          gu_segs.y[0] = stg.d_gate_buf; gu_segs.end_row[0] = ls.n_ff; gu_segs.ldy[0] = ls.n_ff; gu_segs.scale[0] = ly.gate_scale2;
          gu_segs.y[1] = stg.d_up_buf;   gu_segs.end_row[1] = 2 * ls.n_ff; gu_segs.ldy[1] = ls.n_ff; gu_segs.scale[1] = ly.up_scale2;
          gu_segs.nseg = 2;
          linear_segs_stage(stg, ly.ffn_gate_type, ly.d_gate_up, ly.rb_gate, 2 * ls.n_ff, spec.n_embd,
                            stg.d_x_norm, spec.n_embd, M, gu_segs, false, true, ly.gu_is_sp);
        } else {
          linear_stage(stg, ly.ffn_gate_type, ly.d_gate, ly.rb_gate, ls.n_ff, spec.n_embd,
                       stg.d_x_norm, spec.n_embd, M, stg.d_gate_buf, ls.n_ff, false, true, ly.gate_is_sp, ly.gate_scale2);
          linear_stage(stg, ly.ffn_up_type, ly.d_up, ly.rb_up, ls.n_ff, spec.n_embd,
                       stg.d_x_norm, spec.n_embd, M, stg.d_up_buf, ls.n_ff, false, true, ly.up_is_sp, ly.up_scale2);
        }
        if (ll_lora && ll_lora->has_ffn_gu()) {
          apply_lora_stage(stg, ll_lora->ffn_gate, stg.d_x_norm, spec.n_embd, M, stg.d_gate_buf, ls.n_ff);
          apply_lora_stage(stg, ll_lora->ffn_up, stg.d_x_norm, spec.n_embd, M, stg.d_up_buf, ls.n_ff);
        }

        const int ffn_tot = M * ls.n_ff;
        kern::gpu::k_glu_activate<<<(ffn_tot + 255) / 256, 256, 0, stg.stream>>>(
            stg.d_gate_buf, stg.d_up_buf, ffn_tot, spec.act == model::ActKind::GeGLU, stg.d_h_buf);

        const bool layer_has_ple =
            ls.has_ple && spec.ple_dim > 0 && ly.d_ple_inp_gate != nullptr && stg.d_ple_all != nullptr;
        const bool fuse_down_res = (!layer_has_ple) && (!ls.has_post_ffn_norm) && (ly.d_layer_scalar == nullptr);
        float* const down_dst = fuse_down_res ? stg.d_x : stg.d_ffn_accum;
        linear_stage(stg, ly.ffn_down_type, ly.d_down, ly.rb_down, spec.n_embd, ls.n_ff,
                     stg.d_h_buf, ls.n_ff, M, down_dst, spec.n_embd,
                     fuse_down_res, true, ly.down_is_sp, ly.down_scale2);
        if (ll_lora && ll_lora->has_ffn_down()) {
          apply_lora_stage(stg, ll_lora->ffn_down, stg.d_h_buf, ls.n_ff, M, down_dst, spec.n_embd);
        }

        if (!fuse_down_res) {
          kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, stg.stream>>>(
              stg.d_x, spec.n_embd, stg.d_ffn_accum, spec.n_embd, nullptr, 0,
              ls.has_post_ffn_norm ? ly.d_post_ffn_norm : nullptr,
              layer_has_ple ? nullptr : ly.d_layer_scalar,
              spec.n_embd, post_eps, spec.norm_add_unit_offset);

          if (layer_has_ple) {
            linear_stage(stg, ly.ple_inp_gate_type, ly.d_ple_inp_gate, ly.rb_ple_inp_gate,
                         spec.ple_dim, spec.n_embd, stg.d_x, spec.n_embd, M, stg.d_ple_gate, spec.ple_dim,
                         false, false, ly.ple_inp_gate_is_sp, ly.ple_inp_gate_scale2);
            if (ll_lora && !ll_lora->ple_inp_gate.empty()) {
              apply_lora_stage(stg, ll_lora->ple_inp_gate, stg.d_x, spec.n_embd, M, stg.d_ple_gate, spec.ple_dim);
            }
            const int ptot = M * spec.ple_dim;
            kern::gpu::k_ple_glu_mul<<<(ptot + 255) / 256, 256, 0, stg.stream>>>(
                stg.d_ple_gate, stg.d_ple_all, M, spec.ple_dim, spec.n_layer * spec.ple_dim, l * spec.ple_dim,
                spec.act == model::ActKind::GeGLU);
            linear_stage(stg, ly.ple_proj_type, ly.d_ple_proj, ly.rb_ple_proj,
                         spec.n_embd, spec.ple_dim, stg.d_ple_gate, spec.ple_dim, M, stg.d_proj_tmp, spec.n_embd,
                         false, false, ly.ple_proj_is_sp, ly.ple_proj_scale2);
            if (ll_lora && !ll_lora->ple_proj.empty()) {
              apply_lora_stage(stg, ll_lora->ple_proj, stg.d_ple_gate, spec.ple_dim, M, stg.d_proj_tmp, spec.n_embd);
            }
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, stg.stream>>>(
                stg.d_x, spec.n_embd, stg.d_proj_tmp, spec.n_embd, nullptr, 0,
                ly.d_ple_post_norm, ly.d_layer_scalar, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset);
          }
        }

        if (capture_taps_now && stg.d_tap_stage_bf16 != nullptr) {
          const int num_taps = static_cast<int>(tap_layer_ids.size());
          const int tap_tot = M * spec.n_embd;
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
              k_pp_pack_tap_bf16<<<(tap_tot + 255) / 256, 256, 0, stg.stream>>>(
                  stg.d_x, spec.n_embd, M, ts, num_taps, stg.d_tap_stage_bf16);
              stage_wrote_tap = true;
            }
          }
        }
      }

      // Gather BF16 taps from Stage `s > 0` back into Stage `0`'s `d_tap_stage_bf16` for `DFlashDrafter` on `devices[0]`:
      if (capture_taps_now && s > 0 && stage_wrote_tap) {
        const int num_taps = static_cast<int>(tap_layer_ids.size());
        const size_t pitch_b = static_cast<size_t>(num_taps) * spec.n_embd * sizeof(uint16_t);
        const size_t width_b = static_cast<size_t>(spec.n_embd) * sizeof(uint16_t);
        AXD_PP_CK(cudaStreamSynchronize(stg.stream));
        h_tap_bounce.resize(static_cast<size_t>(M) * num_taps * spec.n_embd);
        AXD_PP_CK(cudaMemcpy(h_tap_bounce.data(), stg.d_tap_stage_bf16,
                             h_tap_bounce.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        AXD_PP_CK(cudaSetDevice(stages[0].dev));
        for (int ts = 0; ts < num_taps; ++ts) {
          const int lid = tap_layer_ids[static_cast<size_t>(ts)];
          if (lid >= stg.l_begin && lid < stg.l_end) {
            AXD_PP_CK(cudaMemcpy2DAsync(
                stages[0].d_tap_stage_bf16 + static_cast<size_t>(ts) * spec.n_embd, pitch_b,
                h_tap_bounce.data() + static_cast<size_t>(ts) * spec.n_embd, pitch_b,
                width_b, static_cast<size_t>(M),
                cudaMemcpyHostToDevice, stages[0].stream));
          }
        }
        AXD_PP_CK(cudaStreamSynchronize(stages[0].stream));
        AXD_PP_CK(cudaSetDevice(stg.dev));
      }
    }

    // 4. Final Stage (`S - 1`) Output Norm + LM Head + Top-20 / LSE / Argmax
    StageCtx& last = stages[static_cast<size_t>(S - 1)];
    AXD_PP_CK(cudaSetDevice(last.dev));
    if (!skip_lm_head) {
      const int logit_rows = last_token_logits_only ? 1 : M;
      const float* d_final_in = last_token_logits_only ? (last.d_x + static_cast<size_t>(M - 1) * spec.n_embd) : last.d_x;
      kern::gpu::k_rmsnorm_rows<<<logit_rows, 256, 0, last.stream>>>(
          d_final_in, spec.n_embd, last.d_output_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
          last.d_x_norm, spec.n_embd);
      linear_stage(last, last.head_type, last.d_output_head, last.head_rb, spec.n_vocab, spec.n_embd,
                   last.d_x_norm, spec.n_embd, logit_rows, last.d_logits, spec.n_vocab,
                   false, false, last.head_is_sp, last.head_scale2);
      if (!last.lora_output_head.empty()) {
        apply_lora_stage(last, last.lora_output_head, last.d_x_norm, spec.n_embd, logit_rows, last.d_logits, spec.n_vocab);
      }

      if (want_top20 || want_lse) {
        kern::gpu::launch_logit_softcap_and_topk20(
            last.stream, last.d_logits, logit_rows, spec.n_vocab,
            spec.final_logit_softcap, spec.output_multiplier,
            need_host_logits, last.d_top20_s1_val, last.d_top20_s1_idx,
            last.d_top20_val, last.d_top20_idx, last.d_argmax,
            want_lse ? last.d_top20_s1_lse : nullptr,
            want_lse ? last.d_top20_lse : nullptr);
      } else {
        kern::gpu::launch_logit_softcap_and_argmax(
            last.stream, last.d_logits, logit_rows, spec.n_vocab,
            spec.final_logit_softcap, last.d_argmax, spec.output_multiplier,
            need_host_logits, last.d_argmax_pval, last.d_argmax_pidx);
      }

      if (argmax_out != nullptr) {
        AXD_PP_CK(cudaMemcpyAsync(last.h_argmax_pin, last.d_argmax,
                                  static_cast<size_t>(logit_rows) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, last.stream));
      }
      if (top20_out != nullptr) {
        const size_t k_cnt = static_cast<size_t>(logit_rows) * Top20Row::kK;
        AXD_PP_CK(cudaMemcpyAsync(last.h_top20_val_pin, last.d_top20_val,
                                  k_cnt * sizeof(float), cudaMemcpyDeviceToHost, last.stream));
        AXD_PP_CK(cudaMemcpyAsync(last.h_top20_idx_pin, last.d_top20_idx,
                                  k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, last.stream));
        if (want_lse) {
          AXD_PP_CK(cudaMemcpyAsync(last.h_top20_lse_pin, last.d_top20_lse,
                                    static_cast<size_t>(logit_rows) * sizeof(float),
                                    cudaMemcpyDeviceToHost, last.stream));
        }
      }
      if (need_host_logits && logits_out != nullptr) {
        AXD_PP_CK(cudaMemcpyAsync(logits_out, last.d_logits,
                                  static_cast<size_t>(logit_rows) * spec.n_vocab * sizeof(float),
                                  cudaMemcpyDeviceToHost, last.stream));
      }
      AXD_PP_CK(cudaStreamSynchronize(last.stream));
      if (argmax_out != nullptr) {
        std::memcpy(argmax_out, last.h_argmax_pin, static_cast<size_t>(logit_rows) * sizeof(int32_t));
      }
      if (top20_out != nullptr) {
        for (int m = 0; m < logit_rows; ++m) {
          std::memcpy(top20_out[m].vals, last.h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK,
                      Top20Row::kK * sizeof(float));
          std::memcpy(top20_out[m].ids, last.h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK,
                      Top20Row::kK * sizeof(int32_t));
          top20_out[m].lse = want_lse ? last.h_top20_lse_pin[m] : 0.0f;
        }
      }
    } else {
      AXD_PP_CK(cudaStreamSynchronize(last.stream));
    }
  }
};

HybridDenseEngine::PpImpl::PpImpl(const ref::RawDenseWeights& weights,
                                  const plan::SplitPlan& split_plan,
                                  const EngineConfig& cfg)
    : st(std::make_unique<State>(weights, split_plan, cfg)) {}

HybridDenseEngine::PpImpl::~PpImpl() = default;

void HybridDenseEngine::PpImpl::reset_kv() {
  if (st->use_paged_kv && st->kv_pool) {
    st->kv_pool->reset_all();
    std::fill(st->slot_max_seq_since_reset.begin(), st->slot_max_seq_since_reset.end(), 0);
    st->last_batched_entries.clear();
  }
  st->seq_len = 0;
  st->max_seq_since_reset = 0;
  st->last_tree_m = 0;
}

void HybridDenseEngine::PpImpl::truncate_kv(int new_seq_len) {
  if (st->use_paged_kv && st->kv_pool) {
    truncate_slot(0, new_seq_len);
    return;
  }
  st->seq_len = std::clamp(new_seq_len, 0, st->seq_len);
  st->last_tree_m = 0;
}

bool HybridDenseEngine::PpImpl::can_reuse_kv_prefix(int prefix_len) const {
  const int cur_seq = (st->use_paged_kv && st->kv_pool) ? st->kv_pool->slot_seq_len(0) : st->seq_len;
  const int max_since = (st->use_paged_kv && !st->slot_max_seq_since_reset.empty())
                            ? st->slot_max_seq_since_reset[0]
                            : st->max_seq_since_reset;
  if (prefix_len <= 0 || prefix_len > cur_seq || prefix_len >= st->cfg.max_context) return false;
  for (const auto& stg : st->stages) {
    for (const auto& ly : stg.layers) {
      if (!ly.use_swa_ring) continue;
      const auto& ls = st->spec.layers[ly.global_layer_idx];
      const int overwritten_end = std::max(0, max_since - ly.swa_ring_cap);
      const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
      if (overwritten_end > oldest_needed) return false;
    }
  }
  return true;
}

int HybridDenseEngine::PpImpl::seq_len() const {
  return (st->use_paged_kv && st->kv_pool) ? st->kv_pool->slot_seq_len(0) : st->seq_len;
}
int HybridDenseEngine::PpImpl::device() const { return st->stage_devs[0]; }
int HybridDenseEngine::PpImpl::num_stages() const { return st->S; }
bool HybridDenseEngine::PpImpl::uses_int8_kv() const { return st->kv_int8; }
vx::KvMode HybridDenseEngine::PpImpl::kv_mode() const { return st->kv_mode; }
int HybridDenseEngine::PpImpl::max_slots() const { return st->num_slots; }
bool HybridDenseEngine::PpImpl::uses_paged_kv() const { return st->use_paged_kv; }
const KvPagePool* HybridDenseEngine::PpImpl::kv_pool() const { return st->kv_pool.get(); }
KvPoolStats HybridDenseEngine::PpImpl::kv_pool_stats() const {
  return st->kv_pool ? st->kv_pool->stats() : KvPoolStats{};
}
const model::DenseModelSpec& HybridDenseEngine::PpImpl::spec() const { return st->spec; }
const plan::SplitPlan& HybridDenseEngine::PpImpl::split_plan() const { return st->plan; }
const EngineStats& HybridDenseEngine::PpImpl::stats() const { return st->stats; }

void HybridDenseEngine::PpImpl::release_slot(int slot_id) {
  if (!st->use_paged_kv || !st->kv_pool) {
    if (slot_id == 0) reset_kv();
    return;
  }
  if (slot_id < 0 || slot_id >= st->num_slots) return;
  st->kv_pool->release_slot(slot_id);
  st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
}

void HybridDenseEngine::PpImpl::truncate_slot(int slot_id, int new_seq_len) {
  if (!st->use_paged_kv || !st->kv_pool) {
    if (slot_id == 0) truncate_kv(new_seq_len);
    return;
  }
  if (slot_id < 0 || slot_id >= st->num_slots) return;
  st->kv_pool->truncate_slot(slot_id, new_seq_len);
}

int HybridDenseEngine::PpImpl::slot_seq_len(int slot_id) const {
  if (!st->use_paged_kv || !st->kv_pool) return (slot_id == 0) ? st->seq_len : 0;
  return st->kv_pool->slot_seq_len(slot_id);
}

bool HybridDenseEngine::PpImpl::fork_slot(int src_slot, int dst_slot) {
  if (!st->use_paged_kv || !st->kv_pool) return false;
  if (src_slot < 0 || src_slot >= st->num_slots || dst_slot < 0 || dst_slot >= st->num_slots || src_slot == dst_slot) {
    return false;
  }
  std::vector<KvPageCopyOp> cow_ops;
  if (!st->kv_pool->fork_slot(src_slot, dst_slot, &cow_ops)) return false;
  st->execute_cow_page_ops_all(cow_ops);
  st->sync_page_table_all_if_dirty();

  const int len = st->kv_pool->slot_seq_len(src_slot);
  st->slot_max_seq_since_reset[static_cast<size_t>(dst_slot)] = len;
  if (st->any_swa_layers && len > 0 && st->uniform_swa_ring_cap > 0) {
    const int n_keep = std::min(len, st->max_swa_win);
    const int start_pos = len - n_keep;
    std::vector<int2> swa_pairs;
    swa_pairs.reserve(static_cast<size_t>(n_keep));
    for (int i = 0; i < n_keep; ++i) {
      const int r_idx = (start_pos + i) % st->uniform_swa_ring_cap;
      swa_pairs.push_back(make_int2(src_slot * st->uniform_swa_ring_cap + r_idx,
                                    dst_slot * st->uniform_swa_ring_cap + r_idx));
    }
    st->execute_kv_pair_copies_all(/*is_swa=*/true, swa_pairs);
  }
  return true;
}

void HybridDenseEngine::PpImpl::cache_slot_swa_snapshot(int slot_id) {
  if (!st->use_paged_kv || !st->kv_pool || !st->any_swa_layers || st->num_swa_snaps <= 0) return;
  const int snap_idx = st->kv_pool->allocate_or_update_swa_snapshot(slot_id);
  if (snap_idx < 0) return;
  const int len = st->kv_pool->slot_seq_len(slot_id);
  const int n_keep = std::min(len, st->swa_snap_cap);
  if (n_keep <= 0) return;
  const int start_pos = len - n_keep;
  const int snap_dst_base = st->swa_snap_base + snap_idx * st->swa_snap_cap;
  std::vector<int2> pairs;
  pairs.reserve(static_cast<size_t>(n_keep));
  for (int i = 0; i < n_keep; ++i) {
    const int r_idx = (start_pos + i) % st->uniform_swa_ring_cap;
    pairs.push_back(make_int2(slot_id * st->uniform_swa_ring_cap + r_idx, snap_dst_base + i));
  }
  st->execute_kv_pair_copies_all(/*is_swa=*/true, pairs);
}

KvPrefixMatch HybridDenseEngine::PpImpl::match_and_bind_slot_prefix(int slot_id,
                                                                    std::span<const int32_t> prompt_tokens,
                                                                    std::span<const uint64_t> pos_mm_hashes,
                                                                    int max_match_cap) {
  if (!st->use_paged_kv || !st->kv_pool || slot_id < 0 || slot_id >= st->num_slots) return {};
  const int cur_len = st->kv_pool->slot_seq_len(slot_id);
  const int max_since = st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)];
  if (st->any_swa_layers && cur_len > 0 && max_since > cur_len && st->uniform_swa_ring_cap > 0) {
    if (max_since - st->uniform_swa_ring_cap > 0) {
      st->kv_pool->release_slot(slot_id);
      st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
    }
  }
  KvPrefixMatch m = st->kv_pool->match_and_bind_prefix(slot_id, prompt_tokens, pos_mm_hashes, max_match_cap);
  st->sync_page_table_all_if_dirty();
  if (!m.in_place_slot_hit) {
    st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = m.matched_tokens;
    if (m.swa_snapshot_idx >= 0 && st->any_swa_layers && m.matched_tokens > 0) {
      const int n_keep = std::min(m.matched_tokens, st->max_swa_win);
      const int start_pos = m.matched_tokens - n_keep;
      const int snap_src_base = st->swa_snap_base + m.swa_snapshot_idx * st->swa_snap_cap + m.swa_snapshot_src_offset;
      std::vector<int2> pairs;
      pairs.reserve(static_cast<size_t>(n_keep));
      for (int i = 0; i < n_keep; ++i) {
        const int r_idx = (start_pos + i) % st->uniform_swa_ring_cap;
        pairs.push_back(make_int2(snap_src_base + i, slot_id * st->uniform_swa_ring_cap + r_idx));
      }
      st->execute_kv_pair_copies_all(/*is_swa=*/true, pairs);
    }
  }
  return m;
}

int32_t HybridDenseEngine::PpImpl::prefill_slot_chunk(int slot_id,
                                                      std::span<const int32_t> chunk_tokens,
                                                      bool compute_last_logits,
                                                      float* last_logits_out,
                                                      Top20Row* last_top20_out,
                                                      bool want_lse,
                                                      std::span<const MultimodalEmbedSpan> chunk_mm_spans,
                                                      std::span<const uint64_t> chunk_mm_hashes) {
  if (chunk_tokens.empty()) return 0;
  if (!st->use_paged_kv || !st->kv_pool) {
    if (slot_id != 0) vx::fail("PP prefill_slot_chunk: slot_id {} requires paged KV", slot_id);
    return prefill(chunk_tokens, last_logits_out, chunk_mm_spans, last_top20_out, want_lse);
  }
  if (slot_id < 0 || slot_id >= st->num_slots) vx::fail("PP prefill_slot_chunk: invalid slot {}", slot_id);

  const auto t0 = std::chrono::steady_clock::now();
  const int swa_safe_cap =
      (st->any_swa_layers && st->uniform_swa_ring_cap > st->max_swa_win)
          ? std::min(st->max_batch, st->uniform_swa_ring_cap - st->max_swa_win)
          : st->max_batch;
  const size_t pf_cap = static_cast<size_t>(std::max(1, swa_safe_cap));
  validate_prefill_mm_spans(st->spec.family, st->spec.n_embd, chunk_tokens.size(), pf_cap, chunk_mm_spans);

  const int base_seq = st->kv_pool->slot_seq_len(slot_id);
  const int total_after = base_seq + static_cast<int>(chunk_tokens.size());
  if (total_after > st->cfg.max_context) {
    vx::fail("PP prefill_slot_chunk: slot {} seq {} + {} > max_context {}",
             slot_id, base_seq, chunk_tokens.size(), st->cfg.max_context);
  }

  std::vector<KvPageCopyOp> cow_ops;
  if (!st->kv_pool->ensure_capacity(slot_id, total_after, &cow_ops)) {
    vx::fail("PP prefill_slot_chunk: Paged KV pool exhausted on slot {}", slot_id);
  }
  st->execute_cow_page_ops_all(cow_ops);
  st->sync_page_table_all_if_dirty();

  int32_t next_tok = 0;
  std::vector<int32_t> pos;
  std::vector<int32_t> glob_slots;
  std::vector<int32_t> swa_slots;
  std::vector<MultimodalEmbedSpan> sub_mm;
  const size_t total = chunk_tokens.size();

  for (size_t off = 0; off < total; ) {
    const int cur_seq = st->kv_pool->slot_seq_len(slot_id);
    const size_t sub_sz = plan_prefill_chunk_size(
        st->spec.family, off, total, cur_seq, pf_cap, false, chunk_mm_spans);
    const int sub = static_cast<int>(sub_sz);
    const bool is_last = (off + sub_sz == total);
    const bool do_logits = is_last && compute_last_logits;

    pos.resize(static_cast<size_t>(sub));
    glob_slots.resize(static_cast<size_t>(sub));
    if (st->any_swa_layers) swa_slots.resize(static_cast<size_t>(sub));
    const int swa_base = slot_id * st->uniform_swa_ring_cap;
    for (int i = 0; i < sub; ++i) {
      const int lp = cur_seq + i;
      pos[static_cast<size_t>(i)] = lp;
      glob_slots[static_cast<size_t>(i)] = st->kv_pool->translate_logical_pos(slot_id, lp);
      if (st->any_swa_layers) swa_slots[static_cast<size_t>(i)] = swa_base + (lp % st->uniform_swa_ring_cap);
    }

    sub_mm.clear();
    const int c_lo = static_cast<int>(off);
    const int c_hi = static_cast<int>(off + sub_sz);
    for (const auto& sp : chunk_mm_spans) {
      if (sp.num_tokens <= 0) continue;
      const int o_lo = std::max(c_lo, sp.token_offset);
      const int o_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
      if (o_lo < o_hi) {
        MultimodalEmbedSpan s{};
        s.token_offset = o_lo - c_lo;
        s.num_tokens = o_hi - o_lo;
        s.embeds_f32 = sp.embeds_f32 + static_cast<size_t>(o_lo - sp.token_offset) * st->spec.n_embd;
        s.hidden_size = sp.hidden_size;
        sub_mm.push_back(s);
      }
    }

    const bool want_t20 = do_logits && (last_top20_out != nullptr);
    st->forward_body(chunk_tokens.data() + off, sub, cur_seq,
                     pos.data(),
                     st->any_swa_layers ? swa_slots.data() : nullptr,
                     glob_slots.data(),
                     nullptr,
                     sub > 16, true, do_logits && (last_logits_out != nullptr),
                     want_t20, !do_logits, sub_mm, do_logits && want_lse,
                     true, slot_id, nullptr, nullptr, -1,
                     do_logits ? &next_tok : nullptr,
                     do_logits ? last_logits_out : nullptr,
                     want_t20 ? last_top20_out : nullptr);

    if (st->on_prefill_tap_chunk && st->stages[0].d_tap_stage_bf16 != nullptr && !st->tap_layer_ids.empty()) {
      const int chunk_end = cur_seq + sub;
      if (st->prefill_tap_min_pos <= 0 || chunk_end > st->prefill_tap_min_pos) {
        const int skip_tok = std::max(0, st->prefill_tap_min_pos - cur_seq);
        const size_t tap_stride = st->tap_layer_ids.size() * static_cast<size_t>(st->spec.n_embd);
        st->on_prefill_tap_chunk(
            st->stages[0].d_tap_stage_bf16 + static_cast<size_t>(skip_tok) * tap_stride,
            cur_seq + skip_tok,
            sub - skip_tok);
      }
    }

    const std::span<const uint64_t> sub_hashes =
        (chunk_mm_hashes.size() >= off + sub_sz) ? chunk_mm_hashes.subspan(off, sub_sz) : std::span<const uint64_t>{};
    st->kv_pool->commit_tokens(slot_id, chunk_tokens.subspan(off, sub_sz), sub_hashes);
    st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] =
        std::max(st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)], cur_seq + sub);
    off += sub_sz;
  }

  const auto t1 = std::chrono::steady_clock::now();
  st->stats.prefill_tokens += chunk_tokens.size();
  st->stats.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  return next_tok;
}

int32_t HybridDenseEngine::PpImpl::prefill_slot(int slot_id,
                                                std::span<const int32_t> prompt_tokens,
                                                float* last_logits_out,
                                                std::span<const MultimodalEmbedSpan> mm_spans,
                                                Top20Row* last_top20_out,
                                                bool want_lse) {
  return prefill_slot_chunk(slot_id, prompt_tokens, true, last_logits_out, last_top20_out, want_lse, mm_spans, {});
}

int32_t HybridDenseEngine::PpImpl::prefill(std::span<const int32_t> prompt_tokens,
                                           float* last_logits_out,
                                           std::span<const MultimodalEmbedSpan> mm_spans,
                                           Top20Row* last_top20_out,
                                           bool want_lse) {
  if (prompt_tokens.empty()) vx::fail("PP prefill: empty prompt");
  if (st->use_paged_kv && st->kv_pool) {
    return prefill_slot_chunk(0, prompt_tokens, true, last_logits_out, last_top20_out, want_lse, mm_spans, {});
  }
  if (st->seq_len + static_cast<int>(prompt_tokens.size()) > st->cfg.max_context) {
    vx::fail("PP prefill: seq_len {} + {} > max_context {}", st->seq_len, prompt_tokens.size(), st->cfg.max_context);
  }
  const int swa_safe_cap =
      (st->any_swa_layers && st->uniform_swa_ring_cap > st->max_swa_win)
          ? std::min(st->max_batch, st->uniform_swa_ring_cap - st->max_swa_win)
          : st->max_batch;
  const size_t pf_cap = static_cast<size_t>(std::max(1, swa_safe_cap));
  validate_prefill_mm_spans(st->spec.family, st->spec.n_embd, prompt_tokens.size(), pf_cap, mm_spans);

  const auto t0 = std::chrono::steady_clock::now();
  int32_t next_tok = 0;
  std::vector<int32_t> pos;
  std::vector<MultimodalEmbedSpan> sub_mm;
  const size_t total = prompt_tokens.size();

  for (size_t off = 0; off < total; ) {
    const size_t chunk_sz = plan_prefill_chunk_size(
        st->spec.family, off, total, st->seq_len, pf_cap, false, mm_spans);
    const int chunk = static_cast<int>(chunk_sz);
    const bool is_last = (off + chunk_sz == total);
    pos.resize(static_cast<size_t>(chunk));
    for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = st->seq_len + i;

    sub_mm.clear();
    const int c_lo = static_cast<int>(off);
    const int c_hi = static_cast<int>(off + chunk_sz);
    for (const auto& sp : mm_spans) {
      if (sp.num_tokens <= 0) continue;
      const int o_lo = std::max(c_lo, sp.token_offset);
      const int o_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
      if (o_lo < o_hi) {
        MultimodalEmbedSpan s{};
        s.token_offset = o_lo - c_lo;
        s.num_tokens = o_hi - o_lo;
        s.embeds_f32 = sp.embeds_f32 + static_cast<size_t>(o_lo - sp.token_offset) * st->spec.n_embd;
        s.hidden_size = sp.hidden_size;
        sub_mm.push_back(s);
      }
    }

    const bool want_t20 = is_last && (last_top20_out != nullptr);
    st->forward_body(prompt_tokens.data() + off, chunk, st->seq_len,
                     pos.data(), nullptr, nullptr, nullptr,
                     chunk > 16, true, is_last && (last_logits_out != nullptr),
                     want_t20, !is_last, sub_mm, is_last && want_lse,
                     false, 0, nullptr, nullptr, -1,
                     is_last ? &next_tok : nullptr,
                     is_last ? last_logits_out : nullptr,
                     want_t20 ? last_top20_out : nullptr);

    if (st->on_prefill_tap_chunk && st->stages[0].d_tap_stage_bf16 != nullptr && !st->tap_layer_ids.empty()) {
      const int chunk_end = st->seq_len + chunk;
      if (st->prefill_tap_min_pos <= 0 || chunk_end > st->prefill_tap_min_pos) {
        const int skip_tok = std::max(0, st->prefill_tap_min_pos - st->seq_len);
        const size_t tap_stride = st->tap_layer_ids.size() * static_cast<size_t>(st->spec.n_embd);
        st->on_prefill_tap_chunk(
            st->stages[0].d_tap_stage_bf16 + static_cast<size_t>(skip_tok) * tap_stride,
            st->seq_len + skip_tok,
            chunk - skip_tok);
      }
    }

    st->seq_len += chunk;
    st->max_seq_since_reset = std::max(st->max_seq_since_reset, st->seq_len);
    off += chunk_sz;
  }

  const auto t1 = std::chrono::steady_clock::now();
  st->stats.prefill_tokens += prompt_tokens.size();
  st->stats.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  return next_tok;
}

int32_t HybridDenseEngine::PpImpl::decode_one(int32_t token_id, float* logits_out) {
  if (st->use_paged_kv && st->kv_pool) {
    TreeWindow tw;
    tw.tokens = {token_id};
    tw.parent = {-1};
    int32_t next_tok = 0;
    evaluate_tree(tw, &next_tok, logits_out, nullptr, false);
    const int32_t acc[1] = {0};
    commit_tree_path(acc);
    return next_tok;
  }
  if (st->seq_len + 1 > st->cfg.max_context) {
    vx::fail("PP decode_one: seq_len {} exceeds max_context {}", st->seq_len + 1, st->cfg.max_context);
  }
  const auto t0 = std::chrono::steady_clock::now();
  const int32_t pos = st->seq_len;
  int32_t next_tok = 0;
  st->forward_body(&token_id, 1, st->seq_len,
                   &pos, nullptr, nullptr, nullptr,
                   false, false, logits_out != nullptr, false, false, {}, false,
                   false, 0, nullptr, nullptr, -1,
                   &next_tok, logits_out, nullptr);
  st->seq_len += 1;
  st->max_seq_since_reset = std::max(st->max_seq_since_reset, st->seq_len);
  const auto t1 = std::chrono::steady_clock::now();
  st->stats.decode_steps += 1;
  st->stats.decode_tokens += 1;
  st->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  return next_tok;
}

void HybridDenseEngine::PpImpl::evaluate_tree(const TreeWindow& tree,
                                              int32_t* argmax_per_node,
                                              float* logits_out,
                                              Top20Row* top20_out,
                                              bool want_lse) {
  if (st->use_paged_kv && st->kv_pool) {
    BatchedSlotTree bst;
    bst.slot_id = 0;
    bst.tree = tree;
    evaluate_batched_trees(std::span<const BatchedSlotTree>(&bst, 1), argmax_per_node, logits_out, top20_out, want_lse);
    return;
  }
  const int M = static_cast<int>(tree.tokens.size());
  if (M <= 0 || M > kMaxSpecWindow || static_cast<int>(tree.parent.size()) != M) {
    vx::fail("PP evaluate_tree: invalid tree size M={}", M);
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> depth(static_cast<size_t>(M), 0);
  std::vector<uint32_t> mask(static_cast<size_t>(M), 0);
  std::vector<int32_t> pos(static_cast<size_t>(M), 0);
  st->last_slots_swa.resize(static_cast<size_t>(M));
  st->last_slots_glob.resize(static_cast<size_t>(M));

  int swa_cap = 0;
  for (const auto& stg : st->stages) {
    for (const auto& ly : stg.layers) {
      if (ly.use_swa_ring) { swa_cap = ly.swa_ring_cap; break; }
    }
    if (swa_cap > 0) break;
  }

  for (int m = 0; m < M; ++m) {
    if (m == 0) {
      depth[0] = 0;
      mask[0] = 1u;
    } else {
      const int p = tree.parent[static_cast<size_t>(m)];
      if (p < 0 || p >= m) vx::fail("PP evaluate_tree: invalid parent[{}]={}", m, p);
      depth[static_cast<size_t>(m)] = depth[static_cast<size_t>(p)] + 1;
      mask[static_cast<size_t>(m)] = mask[static_cast<size_t>(p)] | (1u << m);
    }
    pos[static_cast<size_t>(m)] = st->seq_len + depth[static_cast<size_t>(m)];
    st->last_slots_glob[static_cast<size_t>(m)] = st->seq_len + m;
    st->last_slots_swa[static_cast<size_t>(m)] = swa_cap + m;
  }
  st->last_tree_m = M;

  st->forward_body(tree.tokens.data(), M, st->seq_len,
                   pos.data(),
                   (swa_cap > 0) ? st->last_slots_swa.data() : nullptr,
                   st->last_slots_glob.data(),
                   mask.data(),
                   false, false, logits_out != nullptr, top20_out != nullptr, false, {}, want_lse,
                   false, 0, nullptr, nullptr, -1,
                   argmax_per_node, logits_out, top20_out);

  const auto t1 = std::chrono::steady_clock::now();
  st->stats.decode_steps += 1;
  st->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::PpImpl::commit_tree_path(std::span<const int32_t> accepted_nodes) {
  if (st->use_paged_kv && st->kv_pool) {
    BatchedSlotCommit cm{0, accepted_nodes};
    if (!commit_batched_trees(std::span<const BatchedSlotCommit>(&cm, 1))) {
      vx::fail("PP commit_tree_path: Paged KV pool exhausted on slot 0");
    }
    return;
  }
  const int K = static_cast<int>(accepted_nodes.size());
  if (K <= 0) return;
  if (st->last_tree_m <= 0 || K > st->last_tree_m) vx::fail("PP commit_tree_path: invalid K={}", K);

  std::vector<int32_t> src_swa(static_cast<size_t>(K), 0);
  std::vector<int32_t> src_glob(static_cast<size_t>(K), 0);
  for (int i = 0; i < K; ++i) {
    const int n = accepted_nodes[static_cast<size_t>(i)];
    if (n < 0 || n >= st->last_tree_m) vx::fail("PP commit_tree_path: node {} out of bounds", n);
    src_swa[static_cast<size_t>(i)] = st->last_slots_swa[static_cast<size_t>(n)];
    src_glob[static_cast<size_t>(i)] = st->last_slots_glob[static_cast<size_t>(n)];
  }
  int swa_cap = 1;
  for (const auto& stg : st->stages) {
    for (const auto& ly : stg.layers) {
      if (ly.use_swa_ring) { swa_cap = ly.swa_ring_cap; break; }
    }
    if (swa_cap > 1) break;
  }
  const int seq_base = st->seq_len;
  for (auto& stg : st->stages) {
    const int total_ly = stg.n_swa_kv_layers + stg.n_glob_kv_layers;
    if (total_ly <= 0) continue;
    AXD_PP_CK(cudaSetDevice(stg.dev));
    AXD_PP_CK(cudaMemcpyAsync(stg.d_commit_src_swa, src_swa.data(), static_cast<size_t>(K) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stg.stream));
    AXD_PP_CK(cudaMemcpyAsync(stg.d_commit_src_glob, src_glob.data(), static_cast<size_t>(K) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stg.stream));
    const dim3 grid(static_cast<unsigned>((stg.max_kv_dim + 255) / 256), static_cast<unsigned>(total_ly));
    if (vx::is_nvfp4_kv(st->kv_mode)) {
      k_pp_commit_kv_single_slot<2><<<grid, 256, 0, stg.stream>>>(
          stg.d_swa_kv_ptrs, stg.n_swa_kv_layers, swa_cap,
          stg.d_glob_kv_ptrs, stg.n_glob_kv_layers,
          stg.d_commit_src_swa, stg.d_commit_src_glob, seq_base, K);
    } else if (st->kv_int8) {
      k_pp_commit_kv_single_slot<1><<<grid, 256, 0, stg.stream>>>(
          stg.d_swa_kv_ptrs, stg.n_swa_kv_layers, swa_cap,
          stg.d_glob_kv_ptrs, stg.n_glob_kv_layers,
          stg.d_commit_src_swa, stg.d_commit_src_glob, seq_base, K);
    } else {
      k_pp_commit_kv_single_slot<0><<<grid, 256, 0, stg.stream>>>(
          stg.d_swa_kv_ptrs, stg.n_swa_kv_layers, swa_cap,
          stg.d_glob_kv_ptrs, stg.n_glob_kv_layers,
          stg.d_commit_src_swa, stg.d_commit_src_glob, seq_base, K);
    }
    AXD_PP_CK(cudaStreamSynchronize(stg.stream));
  }

  st->seq_len += K;
  st->max_seq_since_reset = std::max(st->max_seq_since_reset, st->seq_len);
  st->last_tree_m = 0;
  st->stats.decode_tokens += static_cast<uint64_t>(K);
}

void HybridDenseEngine::PpImpl::evaluate_batched_trees(std::span<const BatchedSlotTree> slot_trees,
                                                       int32_t* argmax_out,
                                                       float* logits_out,
                                                       Top20Row* top20_out,
                                                       bool want_lse) {
  if (slot_trees.empty()) return;
  if (!st->use_paged_kv || !st->kv_pool) {
    if (slot_trees.size() == 1 && slot_trees[0].slot_id == 0) {
      evaluate_tree(slot_trees[0].tree, argmax_out, logits_out, top20_out, want_lse);
      return;
    }
    vx::fail("PP evaluate_batched_trees requires paged KV");
  }

  const auto t0 = std::chrono::steady_clock::now();
  st->sync_page_table_all_if_dirty();

  int M_total = 0;
  for (const auto& bt : slot_trees) {
    const int mb = static_cast<int>(bt.tree.tokens.size());
    if (bt.slot_id < 0 || bt.slot_id >= st->num_slots) vx::fail("PP evaluate_batched_trees: invalid slot");
    if (mb <= 0 || static_cast<int>(bt.tree.parent.size()) != mb) vx::fail("PP evaluate_batched_trees: bad tree");
    M_total += mb;
  }
  if (M_total <= 0 || M_total > kMaxSpecWindow) {
    vx::fail("PP evaluate_batched_trees: M_total={} out of [1, {}]", M_total, kMaxSpecWindow);
  }

  std::vector<int32_t> flat_tokens(static_cast<size_t>(M_total));
  std::vector<int32_t> flat_pos(static_cast<size_t>(M_total));
  std::vector<uint32_t> flat_mask(static_cast<size_t>(M_total), 0);
  std::vector<int32_t> flat_req_slots(static_cast<size_t>(M_total), 0);
  int32_t h_prefix_lens[kMaxBatchedSlots] = {};
  for (int s = 0; s < st->num_slots && s < kMaxBatchedSlots; ++s) h_prefix_lens[s] = st->kv_pool->slot_seq_len(s);

  st->last_slots_glob.resize(static_cast<size_t>(M_total));
  st->last_slots_swa.resize(static_cast<size_t>(M_total));
  st->last_batched_entries.clear();

  int max_active_prefix = 0;
  int cursor = 0;
  for (const auto& bt : slot_trees) {
    const int sid = bt.slot_id;
    const int mb = static_cast<int>(bt.tree.tokens.size());
    const int pfx = st->kv_pool->slot_seq_len(sid);
    max_active_prefix = std::max(max_active_prefix, pfx);
    std::vector<int32_t> depth(static_cast<size_t>(mb), 0);
    for (int i = 0; i < mb; ++i) {
      const int g = cursor + i;
      flat_tokens[static_cast<size_t>(g)] = bt.tree.tokens[static_cast<size_t>(i)];
      flat_req_slots[static_cast<size_t>(g)] = sid;
      if (i == 0) {
        depth[0] = 0;
        flat_mask[static_cast<size_t>(g)] = (1u << g);
      } else {
        const int p = bt.tree.parent[static_cast<size_t>(i)];
        if (p < 0 || p >= i) vx::fail("PP evaluate_batched_trees: invalid parent");
        depth[static_cast<size_t>(i)] = depth[static_cast<size_t>(p)] + 1;
        flat_mask[static_cast<size_t>(g)] = flat_mask[static_cast<size_t>(cursor + p)] | (1u << g);
      }
      flat_pos[static_cast<size_t>(g)] = pfx + depth[static_cast<size_t>(i)];
      st->last_slots_glob[static_cast<size_t>(g)] = st->glob_scratch_base + g;
      st->last_slots_swa[static_cast<size_t>(g)] = st->swa_scratch_base + g;
    }
    PendingSlotBatchEntry ent;
    ent.slot_id = sid;
    ent.row_offset = cursor;
    ent.node_count = mb;
    ent.tokens = bt.tree.tokens;
    st->last_batched_entries.push_back(std::move(ent));
    cursor += mb;
  }

  st->forward_body(flat_tokens.data(), M_total, max_active_prefix,
                   flat_pos.data(),
                   st->any_swa_layers ? st->last_slots_swa.data() : nullptr,
                   st->last_slots_glob.data(),
                   flat_mask.data(),
                   false, false, logits_out != nullptr, top20_out != nullptr, false, {}, want_lse,
                   true, 0, flat_req_slots.data(), h_prefix_lens, max_active_prefix,
                   argmax_out, logits_out, top20_out);

  const auto t1 = std::chrono::steady_clock::now();
  st->stats.decode_steps += 1;
  st->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool HybridDenseEngine::PpImpl::commit_batched_trees(std::span<const BatchedSlotCommit> commits) {
  if (commits.empty()) return true;
  if (!st->use_paged_kv || !st->kv_pool) {
    if (commits.size() == 1 && commits[0].slot_id == 0) {
      commit_tree_path(commits[0].accepted_local_nodes);
      return true;
    }
    return false;
  }

  BatchedCommitPlan plan;
  if (!prepare_atomic_batched_commit(
          *st->kv_pool, st->last_batched_entries, commits, st->cfg.max_context,
          "PP commit_batched_trees", plan)) {
    return false;
  }

  std::vector<KvPageCopyOp> all_cow_ops;
  std::vector<int2> glob_pairs;
  std::vector<int2> swa_pairs;
  uint64_t total_accepted = 0;

  for (const auto& item : plan.items) {
    const int K = static_cast<int>(item.accepted_local_nodes.size());
    const int old_len = item.old_len;
    std::vector<KvPageCopyOp> cow_ops;
    if (!st->kv_pool->ensure_capacity(item.slot_id, old_len + K, &cow_ops)) {
      vx::fail("PP commit_batched_trees: unexpected KV pool exhaustion after atomic pre-flight on slot {}",
               item.slot_id);
    }
    all_cow_ops.insert(all_cow_ops.end(), cow_ops.begin(), cow_ops.end());

    std::vector<int32_t> acc_toks(static_cast<size_t>(K));
    const int swa_base = item.slot_id * st->uniform_swa_ring_cap;
    for (int step = 0; step < K; ++step) {
      const int loc = item.accepted_local_nodes[static_cast<size_t>(step)];
      const int g = item.entry->row_offset + loc;
      acc_toks[static_cast<size_t>(step)] = item.entry->tokens[static_cast<size_t>(loc)];
      const int lp = old_len + step;
      glob_pairs.push_back(make_int2(st->last_slots_glob[static_cast<size_t>(g)],
                                     st->kv_pool->translate_logical_pos(item.slot_id, lp)));
      if (st->any_swa_layers) {
        swa_pairs.push_back(make_int2(st->last_slots_swa[static_cast<size_t>(g)],
                                      swa_base + (lp % st->uniform_swa_ring_cap)));
      }
    }
    st->kv_pool->commit_tokens(item.slot_id, acc_toks);
    st->slot_max_seq_since_reset[static_cast<size_t>(item.slot_id)] =
        std::max(st->slot_max_seq_since_reset[static_cast<size_t>(item.slot_id)], old_len + K);
    total_accepted += static_cast<uint64_t>(K);
  }

  st->execute_cow_page_ops_all(all_cow_ops);
  st->execute_kv_pair_copies_all(/*is_swa=*/false, glob_pairs);
  if (st->any_swa_layers) {
    st->execute_kv_pair_copies_all(/*is_swa=*/true, swa_pairs);
  }
  st->stats.decode_tokens += total_accepted;
  return true;
}

std::vector<float> HybridDenseEngine::PpImpl::extract_embeddings(std::span<const int32_t> tokens,
                                                                 EmbeddingPoolMode pool_mode,
                                                                 bool l2_normalize,
                                                                 int slot_id) {
  if (tokens.empty()) vx::fail("PP extract_embeddings: empty tokens");
  if (static_cast<int>(tokens.size()) > st->cfg.max_context) {
    vx::fail("PP extract_embeddings: len {} > max_context {}", tokens.size(), st->cfg.max_context);
  }
  if (st->use_paged_kv && st->kv_pool) release_slot(slot_id);
  else reset_kv();

  if (st->use_paged_kv && st->kv_pool) {
    std::vector<KvPageCopyOp> cow_ops;
    if (!st->kv_pool->ensure_capacity(slot_id, static_cast<int>(tokens.size()), &cow_ops)) {
      vx::fail("PP extract_embeddings: Paged KV pool exhausted");
    }
    st->execute_cow_page_ops_all(cow_ops);
    st->sync_page_table_all_if_dirty();
  }

  const int swa_safe_cap =
      (st->any_swa_layers && st->uniform_swa_ring_cap > st->max_swa_win)
          ? std::min(st->max_batch, st->uniform_swa_ring_cap - st->max_swa_win)
          : st->max_batch;
  const size_t pf_cap = static_cast<size_t>(std::max(1, swa_safe_cap));
  const size_t total = tokens.size();
  const int D = st->spec.n_embd;
  std::vector<double> accum(static_cast<size_t>(D), 0.0);
  std::vector<float> host_normed;
  std::vector<int32_t> pos;
  std::vector<int32_t> glob_slots;
  std::vector<int32_t> swa_slots;

  int cur_seq = 0;
  for (size_t off = 0; off < total; ) {
    const size_t sub_sz = std::min<size_t>(pf_cap, total - off);
    const int sub = static_cast<int>(sub_sz);
    const bool is_last = (off + sub_sz == total);
    pos.resize(static_cast<size_t>(sub));

    const int32_t* p_glob = nullptr;
    const int32_t* p_swa = nullptr;
    if (st->use_paged_kv && st->kv_pool) {
      glob_slots.resize(static_cast<size_t>(sub));
      if (st->any_swa_layers) swa_slots.resize(static_cast<size_t>(sub));
      const int swa_base = slot_id * st->uniform_swa_ring_cap;
      for (int i = 0; i < sub; ++i) {
        const int lp = cur_seq + i;
        pos[static_cast<size_t>(i)] = lp;
        glob_slots[static_cast<size_t>(i)] = st->kv_pool->translate_logical_pos(slot_id, lp);
        if (st->any_swa_layers) swa_slots[static_cast<size_t>(i)] = swa_base + (lp % st->uniform_swa_ring_cap);
      }
      p_glob = glob_slots.data();
      p_swa = st->any_swa_layers ? swa_slots.data() : nullptr;
    } else {
      for (int i = 0; i < sub; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;
    }

    st->forward_body(tokens.data() + off, sub, cur_seq,
                     pos.data(), p_swa, p_glob, nullptr,
                     sub > 16, true, false, false, /*skip_lm_head=*/true, {}, false,
                     st->use_paged_kv, slot_id, nullptr, nullptr, -1,
                     nullptr, nullptr, nullptr);

    auto& last = st->stages[static_cast<size_t>(st->S - 1)];
    AXD_PP_CK(cudaSetDevice(last.dev));
    if (pool_mode == EmbeddingPoolMode::Mean) {
      kern::gpu::k_rmsnorm_rows<<<sub, 256, 0, last.stream>>>(
          last.d_x, D, last.d_output_norm, D, st->spec.rms_eps, st->spec.norm_add_unit_offset,
          last.d_x_norm, D);
      host_normed.resize(static_cast<size_t>(sub) * static_cast<size_t>(D));
      AXD_PP_CK(cudaMemcpyAsync(host_normed.data(), last.d_x_norm,
                                host_normed.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, last.stream));
      AXD_PP_CK(cudaStreamSynchronize(last.stream));
      for (int r = 0; r < sub; ++r) {
        const float* row = host_normed.data() + static_cast<size_t>(r) * D;
        for (int d = 0; d < D; ++d) accum[static_cast<size_t>(d)] += static_cast<double>(row[d]);
      }
    } else if (is_last) {
      const float* d_last = last.d_x + static_cast<size_t>(sub - 1) * static_cast<size_t>(D);
      kern::gpu::k_rmsnorm_rows<<<1, 256, 0, last.stream>>>(
          d_last, D, last.d_output_norm, D, st->spec.rms_eps, st->spec.norm_add_unit_offset,
          last.d_x_norm, D);
      host_normed.resize(static_cast<size_t>(D));
      AXD_PP_CK(cudaMemcpyAsync(host_normed.data(), last.d_x_norm,
                                static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyDeviceToHost, last.stream));
      AXD_PP_CK(cudaStreamSynchronize(last.stream));
    }

    if (st->use_paged_kv && st->kv_pool) st->kv_pool->commit_tokens(slot_id, tokens.subspan(off, sub_sz));
    else st->seq_len += sub;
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
    const float inv = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
    for (float& v : out) v *= inv;
  }
  if (st->use_paged_kv && st->kv_pool) release_slot(slot_id);
  else reset_kv();
  return out;
}

void HybridDenseEngine::PpImpl::configure_target_taps(std::span<const int32_t> layer_ids,
                                                      PrefillTapCallback on_prefill_chunk,
                                                      int min_prefill_tap_pos) {
  st->on_prefill_tap_chunk = std::move(on_prefill_chunk);
  st->prefill_tap_min_pos = std::max(0, min_prefill_tap_pos);
  st->tap_layer_ids.assign(layer_ids.begin(), layer_ids.end());
  if (st->tap_layer_ids.empty()) return;
  for (int32_t lid : st->tap_layer_ids) {
    if (lid < 0 || lid >= st->spec.n_layer) vx::fail("PP configure_target_taps: invalid layer {}", lid);
  }
  const size_t need_bytes = static_cast<size_t>(st->max_batch) *
                            st->tap_layer_ids.size() *
                            static_cast<size_t>(st->spec.n_embd) * sizeof(uint16_t);
  for (auto& stg : st->stages) {
    AXD_PP_CK(cudaSetDevice(stg.dev));
    if (need_bytes > stg.d_tap_alloc_bytes) {
      if (stg.d_tap_stage_bf16) AXD_PP_CK(cudaFree(stg.d_tap_stage_bf16));
      AXD_PP_CK(cudaMalloc(&stg.d_tap_stage_bf16, need_bytes));
      stg.d_tap_alloc_bytes = need_bytes;
    }
  }
}

const uint16_t* HybridDenseEngine::PpImpl::tap_buffer_bf16() const {
  return st->stages[0].d_tap_stage_bf16;
}

int HybridDenseEngine::PpImpl::tap_concat_dim() const {
  return static_cast<int>(st->tap_layer_ids.size()) * st->spec.n_embd;
}

SharedHeadView HybridDenseEngine::PpImpl::shared_output_head() const {
  if (st->stage_devs.front() == st->stage_devs.back()) {
    const auto& last = st->stages.back();
    SharedHeadView v;
    v.d_weight = last.d_output_head;
    v.type = last.head_type;
    v.row_bytes = last.head_rb;
    v.n_vocab = st->spec.n_vocab;
    v.n_embd = st->spec.n_embd;
    v.fitq_sp = last.head_is_sp;
    v.scale2 = last.head_scale2;
    return v;
  }
  std::lock_guard<std::mutex> lk(st->lazy_head_mu);
  if (!st->d_stage0_head_mirror && !st->h_full_head_raw.empty()) {
    AXD_PP_CK(cudaSetDevice(st->stage_devs[0]));
    st->d_stage0_head_mirror = pp_upload_sp_matrix(
        st->full_head_type, st->h_full_head_raw.data(),
        st->spec.n_vocab, st->full_head_rb, st->spec.n_embd, st->stage0_head_is_sp);
  }
  SharedHeadView v;
  v.d_weight = st->d_stage0_head_mirror;
  v.type = st->full_head_type;
  v.row_bytes = st->full_head_rb;
  v.n_vocab = st->spec.n_vocab;
  v.n_embd = st->spec.n_embd;
  v.fitq_sp = st->stage0_head_is_sp;
  v.scale2 = st->full_head_scale2;
  return v;
}

SharedHeadView HybridDenseEngine::PpImpl::shared_token_embedding() const {
  SharedHeadView v;
  v.d_weight = nullptr;
  v.type = st->embd_type;
  v.row_bytes = st->embd_rb;
  v.n_vocab = st->spec.n_vocab;
  v.n_embd = st->spec.n_embd;
  v.fitq_sp = false;
  v.scale2 = st->embd_scale2;
  return v;
}

void HybridDenseEngine::PpImpl::dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const {
  if (token_id < 0 || token_id >= st->spec.n_vocab) {
    vx::fail("PP dequant_token_embedding: token_id {} out of [0, {})", token_id, st->spec.n_vocab);
  }
  vx::quant::dequant_row_scaled(st->embd_type,
                                st->h_token_embd.data() + static_cast<size_t>(token_id) * st->embd_rb,
                                st->spec.n_embd, st->embd_scale2, out_f32);
  if (scale != 1.0f) {
    for (int i = 0; i < st->spec.n_embd; ++i) out_f32[i] *= scale;
  }
}

}  // namespace axd::engine
