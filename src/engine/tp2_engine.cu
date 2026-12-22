#include "engine/tp2_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

#include "core/error.h"
#include "engine/tp2_executor.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_tp2_nvlink.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace axd::engine {

namespace {

#define AXD_TP2_CK(call)                                                                          \
  do {                                                                                            \
    cudaError_t err__ = (call);                                                                   \
    if (err__ != cudaSuccess) {                                                                   \
      vx::fail("TP2 CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__), \
               static_cast<int>(err__));                                                          \
    }                                                                                             \
  } while (0)

inline constexpr bool tp2_is_vtq(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool tp2_is_trellis128(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) || vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool tp2_is_bfp(uint32_t t) {
  return vx::quant::nvfp4::is_blackwell_fp(static_cast<int>(t));
}

int tp2_quant_block_cols(uint32_t type) {
  if (tp2_is_trellis128(type)) return 128;
  if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(type))) return 64;
  if (vx::quant::nvfp4::is_mxfp4(static_cast<int>(type)) ||
      vx::quant::nvfp4::is_mxfp8(static_cast<int>(type))) {
    return 32;
  }
  const auto ti = vx::ggml_type_info(type);
  return ti ? std::max(1, static_cast<int>(ti->block_elems)) : 1;
}

void* tp2_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_TP2_CK(cudaMalloc(&p, nbytes + 64));
  AXD_TP2_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* tp2_upload_f32_span(std::span<const float> v) {
  if (v.empty()) return nullptr;
  void* d = nullptr;
  AXD_TP2_CK(cudaMalloc(&d, v.size() * sizeof(float)));
  AXD_TP2_CK(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

float* tp2_upload_f32_slice(const std::vector<float>& v, int off, int cnt) {
  if (v.empty() || cnt <= 0) return nullptr;
  if (static_cast<int>(v.size()) == cnt && off == 0) {
    return tp2_upload_f32_span(v);
  }
  if (off < 0 || off + cnt > static_cast<int>(v.size())) {
    vx::fail("TP2: bias/vector slice [{}, {}) out of bounds ({})", off, off + cnt, v.size());
  }
  return tp2_upload_f32_span(std::span<const float>(v.data() + off, static_cast<size_t>(cnt)));
}

uint8_t* tp2_upload_raw(const uint8_t* src, size_t bytes) {
  if (!src || bytes == 0) return nullptr;
  uint8_t* d = static_cast<uint8_t*>(tp2_alloc_padded(bytes));
  AXD_TP2_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
  return d;
}

uint8_t* tp2_upload_sp_concat(uint32_t type,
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
  } else if (tp2_is_vtq(type) && (ncols % 128 == 0)) {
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
  return tp2_upload_raw(host_buf.data(), total_bytes);
}

uint8_t* tp2_upload_sp_matrix(uint32_t type,
                              const uint8_t* src,
                              int nrows,
                              size_t src_rb,
                              int ncols,
                              bool& out_is_sp) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  return tp2_upload_sp_concat(type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, ncols, out_is_sp);
}

// Column-slices `[nrows, ncols]` RawTensor into `[nrows, ncols_sub]` starting at `col0`.
// Preserves exact compressed format when `col0` and `ncols_sub` align to the quant block size;
// seamlessly falls back to F16 (or F32 when `exact_fp32`) for sub-block synthetic test dimensions.
uint8_t* tp2_upload_col_slice(const ref::RawTensor& t,
                              int col0,
                              int ncols_sub,
                              bool exact_fp32,
                              uint32_t& out_type,
                              size_t& out_rb,
                              bool& out_is_sp,
                              float& out_scale2) {
  if (!t.ptr() || t.nrows <= 0 || ncols_sub <= 0) {
    out_type = t.type;
    out_rb = 0;
    out_is_sp = false;
    out_scale2 = 1.0f;
    return nullptr;
  }
  const int bs = tp2_quant_block_cols(t.type);
  if ((col0 % bs) == 0 && (ncols_sub % bs) == 0) {
    const size_t block_b = vx::quant::row_bytes(t.type, bs);
    const size_t src_rb = t.row_bytes();
    const size_t dst_rb = static_cast<size_t>(ncols_sub / bs) * block_b;
    const size_t byte_off = static_cast<size_t>(col0 / bs) * block_b;
    std::vector<uint8_t> sliced(static_cast<size_t>(t.nrows) * dst_rb);
    for (int r = 0; r < t.nrows; ++r) {
      std::memcpy(sliced.data() + static_cast<size_t>(r) * dst_rb,
                  t.ptr() + static_cast<size_t>(r) * src_rb + byte_off,
                  dst_rb);
    }
    out_type = t.type;
    out_rb = dst_rb;
    out_scale2 = t.scale2;
    return tp2_upload_sp_matrix(out_type, sliced.data(), t.nrows, dst_rb, ncols_sub, out_is_sp);
  }

  // Sub-block fallback (e.g. tiny synthetic unit test with `q_dim = 128` -> `ncols_sub = 64` on FITQ-128):
  std::vector<float> full_row(static_cast<size_t>(t.ncols));
  out_is_sp = false;
  out_scale2 = 1.0f;
  const size_t src_rb = t.row_bytes();
  if (exact_fp32) {
    out_type = static_cast<uint32_t>(vx::GgmlType::F32);
    out_rb = static_cast<size_t>(ncols_sub) * sizeof(float);
    std::vector<float> sub_f32(static_cast<size_t>(t.nrows) * static_cast<size_t>(ncols_sub));
    for (int r = 0; r < t.nrows; ++r) {
      vx::quant::dequant_row_scaled(t.type, t.ptr() + static_cast<size_t>(r) * src_rb, t.ncols, t.scale2, full_row.data());
      std::memcpy(sub_f32.data() + static_cast<size_t>(r) * ncols_sub,
                  full_row.data() + col0,
                  static_cast<size_t>(ncols_sub) * sizeof(float));
    }
    return tp2_upload_raw(reinterpret_cast<const uint8_t*>(sub_f32.data()), sub_f32.size() * sizeof(float));
  }
  out_type = static_cast<uint32_t>(vx::GgmlType::F16);
  out_rb = static_cast<size_t>(ncols_sub) * sizeof(uint16_t);
  std::vector<uint16_t> sub_f16(static_cast<size_t>(t.nrows) * static_cast<size_t>(ncols_sub));
  for (int r = 0; r < t.nrows; ++r) {
    vx::quant::dequant_row_scaled(t.type, t.ptr() + static_cast<size_t>(r) * src_rb, t.ncols, t.scale2, full_row.data());
    uint16_t* dst = sub_f16.data() + static_cast<size_t>(r) * ncols_sub;
    for (int c = 0; c < ncols_sub; ++c) {
      dst[c] = vx::quant::fp32_to_fp16(full_row[static_cast<size_t>(col0 + c)]);
    }
  }
  return tp2_upload_raw(reinterpret_cast<const uint8_t*>(sub_f16.data()), sub_f16.size() * sizeof(uint16_t));
}

static __global__ void __launch_bounds__(256) k_tp2_pack_tap_bf16(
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

static __global__ void __launch_bounds__(256) k_tp2_scale_f32_inplace(
    float* __restrict__ d_x, int total, float scale) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) d_x[idx] *= scale;
}

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_tp2_commit_kv_single_slot(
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

struct GpuLoraPairTp {
  float* d_a = nullptr;  // [rank, in_dim]
  float* d_b = nullptr;  // [out_dim, rank]
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;
};

struct GpuLoraLayerTp {
  std::vector<GpuLoraPairTp> wq;
  std::vector<GpuLoraPairTp> wk;
  std::vector<GpuLoraPairTp> wv;
  std::vector<GpuLoraPairTp> wgate;
  std::vector<GpuLoraPairTp> wo;
  std::vector<GpuLoraPairTp> ffn_gate;
  std::vector<GpuLoraPairTp> ffn_up;
  std::vector<GpuLoraPairTp> ffn_down;
  std::vector<GpuLoraPairTp> ple_inp_gate;
  std::vector<GpuLoraPairTp> ple_proj;

  bool has_attn_in() const { return !wq.empty() || !wk.empty() || !wv.empty() || !wgate.empty(); }
  bool has_wo() const { return !wo.empty(); }
  bool has_ffn_gu() const { return !ffn_gate.empty() || !ffn_up.empty(); }
  bool has_ffn_down() const { return !ffn_down.empty(); }
};

std::vector<GpuLoraPairTp> tp2_upload_lora_row_sharded(const std::vector<model::LoraLinearAdapter>& src,
                                                       int row0,
                                                       int nrows_local,
                                                       int& max_rank_io) {
  std::vector<GpuLoraPairTp> out;
  if (nrows_local <= 0) return out;
  for (const auto& ad : src) {
    if (ad.rank <= 0 || ad.in_dim <= 0 || ad.out_dim <= 0) continue;
    if (row0 < 0 || row0 + nrows_local > ad.out_dim) {
      vx::fail("TP2 LoRA row shard [{}, {}) exceeds out_dim {}", row0, row0 + nrows_local, ad.out_dim);
    }
    GpuLoraPairTp gp;
    gp.rank = ad.rank;
    gp.in_dim = ad.in_dim;
    gp.out_dim = nrows_local;
    gp.scale = ad.scale;
    gp.d_a = tp2_upload_f32_span(ad.a_f32);
    gp.d_b = tp2_upload_f32_span(std::span<const float>(
        ad.b_f32.data() + static_cast<size_t>(row0) * ad.rank,
        static_cast<size_t>(nrows_local) * ad.rank));
    max_rank_io = std::max(max_rank_io, ad.rank);
    out.push_back(gp);
  }
  return out;
}

std::vector<GpuLoraPairTp> tp2_upload_lora_col_sharded(const std::vector<model::LoraLinearAdapter>& src,
                                                       int col0,
                                                       int ncols_local,
                                                       int& max_rank_io) {
  std::vector<GpuLoraPairTp> out;
  if (ncols_local <= 0) return out;
  for (const auto& ad : src) {
    if (ad.rank <= 0 || ad.in_dim <= 0 || ad.out_dim <= 0) continue;
    if (col0 < 0 || col0 + ncols_local > ad.in_dim) {
      vx::fail("TP2 LoRA col shard [{}, {}) exceeds in_dim {}", col0, col0 + ncols_local, ad.in_dim);
    }
    std::vector<float> a_sub(static_cast<size_t>(ad.rank) * static_cast<size_t>(ncols_local));
    for (int r = 0; r < ad.rank; ++r) {
      std::memcpy(a_sub.data() + static_cast<size_t>(r) * ncols_local,
                  ad.a_f32.data() + static_cast<size_t>(r) * ad.in_dim + col0,
                  static_cast<size_t>(ncols_local) * sizeof(float));
    }
    GpuLoraPairTp gp;
    gp.rank = ad.rank;
    gp.in_dim = ncols_local;
    gp.out_dim = ad.out_dim;
    gp.scale = ad.scale;
    gp.d_a = tp2_upload_f32_span(a_sub);
    gp.d_b = tp2_upload_f32_span(ad.b_f32);
    max_rank_io = std::max(max_rank_io, ad.rank);
    out.push_back(gp);
  }
  return out;
}

void tp2_free_lora_vec(std::vector<GpuLoraPairTp>& v) {
  for (auto& gp : v) {
    if (gp.d_a) { (void)cudaFree(gp.d_a); gp.d_a = nullptr; }
    if (gp.d_b) { (void)cudaFree(gp.d_b); gp.d_b = nullptr; }
  }
  v.clear();
}

}  // namespace

struct HybridDenseEngine::Tp2Impl::State {
  struct LayerShard {
    int n_head_local = 0;
    int n_head_kv_local = 0;
    int q_dim_local = 0;
    int kv_dim_local = 0;
    int q_off = 0;
    int kv_off = 0;
    int n_ff_local = 0;
    int ff_off = 0;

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

  struct RankCtx {
    int rank = 0;
    int dev = 0;
    int sm_count = 32;
    bool use_wmma_fp16 = false;
    bool any_fitq_weights = false;
    bool any_iq_weights = false;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_ar_tx_ready = nullptr;
    cudaEvent_t ev_ar_rx_done = nullptr;

    int vocab_start = 0;
    int vocab_count = 0;

    float* d_output_norm = nullptr;
    float* d_rope_freqs = nullptr;
    uint32_t head_type = 0;
    size_t head_rb = 0;
    bool head_is_sp = false;
    float head_scale2 = 1.0f;
    uint8_t* d_output_head = nullptr;

    uint32_t ple_model_proj_type = 0;
    size_t ple_model_proj_rb = 0;
    bool ple_model_proj_is_sp = false;
    float ple_model_proj_scale2 = 1.0f;
    uint8_t* d_ple_model_proj = nullptr;
    float* d_ple_proj_norm = nullptr;
    float* d_ple_all = nullptr;
    float* d_ple_tok = nullptr;
    float* d_ple_gate = nullptr;

    std::vector<GpuLoraPairTp> lora_output_head;
    std::vector<GpuLoraPairTp> lora_ple_model_proj;
    std::vector<GpuLoraLayerTp> lora_layers;
    int max_lora_rank = 0;
    float* d_lora_tmp = nullptr;

    std::vector<LayerShard> layers;

    int max_q_dim = 0;
    int max_kv_dim = 0;
    int max_head_dim = 0;
    int max_n_ff = 0;
    int max_splitkv_slots = 0;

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

    // TP=2 Communication Buffers:
    uint4* d_ll16_buf = nullptr;       // [kTp2Slots * ll16_slot_stride_u4]
    uint2* d_ll8_mapped = nullptr;     // Mapped device view into `State::h_ll8_pin`
    uint32_t* d_ll_epoch = nullptr;
    uint32_t* d_ll_timeout = nullptr;
    float* d_ar_peer_tmp = nullptr;    // [max_batch * n_embd] bulk peer staging
    float* d_ar_stage[2] = {nullptr, nullptr};  // Double-buffered lockstep stage when `dev0 == dev1`
    int ar_parity = 0;

    uint16_t* d_tap_bf16 = nullptr;
    size_t d_tap_alloc_bytes = 0;
  };

  model::DenseModelSpec spec;
  plan::SplitPlan plan;
  EngineConfig cfg;
  EngineStats stats;
  int dev0 = 0;
  int dev1 = 0;
  bool same_device = false;
  bool p2p_enabled = false;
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
  std::unique_ptr<KvPagePool> kv_pool;
  std::vector<int> slot_max_seq_since_reset;
  std::vector<int32_t> h_page_table_flat;

  std::vector<PendingSlotBatchEntry> last_batched_entries;

  uint32_t embd_type = 0;
  size_t embd_rb = 0;
  float embd_scale2 = 1.0f;
  std::vector<uint8_t> h_token_embd;
  std::vector<float> h_embd_stage;

  uint32_t ple_table_type = 0;
  size_t ple_table_rb = 0;
  float ple_table_scale2 = 1.0f;
  int ple_table_nrows = 0;
  std::vector<uint8_t> h_ple_table;
  std::vector<float> h_ple_tok_stage;
  int rope_freqs_len = 0;

  // Lazy full `[n_vocab, n_embd]` output head on `dev0` ONLY if `shared_output_head()` is requested by DFlashDrafter:
  mutable std::mutex lazy_head_mu;
  std::vector<uint8_t> h_full_head_raw;
  uint32_t full_head_type = 0;
  size_t full_head_rb = 0;
  float full_head_scale2 = 1.0f;
  mutable bool full_head_is_sp = false;
  mutable uint8_t* d_full_head_rank0 = nullptr;

  std::vector<int32_t> tap_layer_ids;
  PrefillTapCallback on_prefill_tap_chunk;
  int prefill_tap_min_pos = 0;

  size_t ll16_slot_stride_u4 = 0;
  size_t ll8_slot_stride_u2 = 0;
  uint2* h_ll8_pin = nullptr;
  float* h_bulk_pin[2] = {nullptr, nullptr};
  uint32_t ll_epoch_counter = 1;

  std::unique_ptr<DualRankExecutor> exec;
  RankCtx ranks[2];

  State(const ref::RawDenseWeights& rw, const plan::SplitPlan& sp, const EngineConfig& c)
      : spec(rw.spec), plan(sp), cfg(c) {
    if (cfg.devices.size() != 2) {
      vx::fail("HybridDenseEngine::Tp2Impl requires exactly 2 devices (got {})", cfg.devices.size());
    }
    dev0 = cfg.devices[0];
    dev1 = cfg.devices[1];
    same_device = (dev0 == dev1);
    try {
      init(rw);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~State() { cleanup(); }

  void cleanup() {
    if (exec) {
      try {
        exec->run_both([&](int r) { cleanup_rank(ranks[r]); });
      } catch (...) {
      }
      exec.reset();
    } else {
      for (int r = 0; r < 2; ++r) {
        if (cudaSetDevice(ranks[r].dev) == cudaSuccess) cleanup_rank(ranks[r]);
      }
    }
    if (d_full_head_rank0) {
      if (cudaSetDevice(dev0) == cudaSuccess) (void)cudaFree(d_full_head_rank0);
      d_full_head_rank0 = nullptr;
    }
    if (h_ll8_pin) { (void)cudaFreeHost(h_ll8_pin); h_ll8_pin = nullptr; }
    for (int r = 0; r < 2; ++r) {
      if (h_bulk_pin[r]) { (void)cudaFreeHost(h_bulk_pin[r]); h_bulk_pin[r] = nullptr; }
    }
  }

  void cleanup_rank(RankCtx& rk) {
    if (rk.stream) (void)cudaStreamSynchronize(rk.stream);
    auto cf = [](auto*& p) {
      if (p) { (void)cudaFree(p); p = nullptr; }
    };
    auto ch = [](auto*& p) {
      if (p) { (void)cudaFreeHost(p); p = nullptr; }
    };
    for (auto& ly : rk.layers) {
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
    rk.layers.clear();
    tp2_free_lora_vec(rk.lora_output_head);
    tp2_free_lora_vec(rk.lora_ple_model_proj);
    for (auto& ll : rk.lora_layers) {
      tp2_free_lora_vec(ll.wq); tp2_free_lora_vec(ll.wk); tp2_free_lora_vec(ll.wv);
      tp2_free_lora_vec(ll.wgate); tp2_free_lora_vec(ll.wo);
      tp2_free_lora_vec(ll.ffn_gate); tp2_free_lora_vec(ll.ffn_up); tp2_free_lora_vec(ll.ffn_down);
      tp2_free_lora_vec(ll.ple_inp_gate); tp2_free_lora_vec(ll.ple_proj);
    }
    rk.lora_layers.clear();
    cf(rk.d_lora_tmp);
    cf(rk.d_output_norm); cf(rk.d_rope_freqs); cf(rk.d_output_head);
    cf(rk.d_ple_model_proj); cf(rk.d_ple_proj_norm); cf(rk.d_ple_all); cf(rk.d_ple_tok); cf(rk.d_ple_gate);
    cf(rk.d_splitkv_out); cf(rk.d_splitkv_ml); cf(rk.d_vision_block_id);
    cf(rk.d_x); cf(rk.d_x_norm); cf(rk.d_q); cf(rk.d_k_raw); cf(rk.d_v_raw); cf(rk.d_attn_gate);
    cf(rk.d_proj_tmp); cf(rk.d_gate_buf);
    rk.d_attn_out = nullptr; rk.d_ffn_accum = nullptr; rk.d_up_buf = nullptr; rk.d_h_buf = nullptr;
    cf(rk.d_xq); cf(rk.d_x_rot); cf(rk.d_x_sum); cf(rk.d_x_rot_f16); cf(rk.d_w_full_f16);
    cf(rk.d_logits); cf(rk.d_argmax);
    cf(rk.d_top20_s1_val); cf(rk.d_top20_s1_idx); cf(rk.d_top20_s1_lse);
    cf(rk.d_top20_val); cf(rk.d_top20_idx); cf(rk.d_top20_lse);
    ch(rk.h_top20_val_pin); ch(rk.h_top20_idx_pin); ch(rk.h_top20_lse_pin);
    cf(rk.d_positions); cf(rk.d_slots_swa); cf(rk.d_slots_glob); cf(rk.d_tree_mask);
    cf(rk.d_commit_src_swa); cf(rk.d_commit_src_glob);
    cf(rk.d_page_table); cf(rk.d_row_req_slots); cf(rk.d_slot_prefix_lens);
    cf(rk.d_glob_kv_ptrs); cf(rk.d_swa_kv_ptrs); cf(rk.d_kv_copy_pairs);
    cf(rk.d_ll16_buf); cf(rk.d_ll_epoch); cf(rk.d_ll_timeout);
    cf(rk.d_ar_peer_tmp); cf(rk.d_ar_stage[0]); cf(rk.d_ar_stage[1]);
    cf(rk.d_tap_bf16);
    if (rk.ev_ar_tx_ready) { (void)cudaEventDestroy(rk.ev_ar_tx_ready); rk.ev_ar_tx_ready = nullptr; }
    if (rk.ev_ar_rx_done) { (void)cudaEventDestroy(rk.ev_ar_rx_done); rk.ev_ar_rx_done = nullptr; }
    if (rk.stream) { (void)cudaStreamDestroy(rk.stream); rk.stream = nullptr; }
  }

  float split_r0 = 0.5f;

  static float resolve_tp2_split_ratio(int d0,
                                       int d1,
                                       bool same_dev,
                                       const std::vector<float>& user_split,
                                       uint64_t total_model_bytes) {
    if (!user_split.empty()) {
      if (user_split.size() != 2) {
        vx::fail("TP2: --tensor-split expects exactly 2 weights for 2 GPUs (got {})", user_split.size());
      }
      const double w0 = static_cast<double>(user_split[0]);
      const double w1 = static_cast<double>(user_split[1]);
      if (w0 <= 0.0 || w1 <= 0.0 || !std::isfinite(w0) || !std::isfinite(w1)) {
        vx::fail("TP2: --tensor-split weights must be positive finite numbers");
      }
      return static_cast<float>(std::clamp(w0 / (w0 + w1), 0.10, 0.90));
    }
    if (same_dev) return 0.5f;

    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    int clk0 = 0, bus0 = 0, clk1 = 0, bus1 = 0;
    if (cudaSetDevice(d0) == cudaSuccess) {
      (void)cudaMemGetInfo(&free0, &tot0);
      (void)cudaDeviceGetAttribute(&clk0, cudaDevAttrMemoryClockRate, d0);
      (void)cudaDeviceGetAttribute(&bus0, cudaDevAttrGlobalMemoryBusWidth, d0);
    }
    if (cudaSetDevice(d1) == cudaSuccess) {
      (void)cudaMemGetInfo(&free1, &tot1);
      (void)cudaDeviceGetAttribute(&clk1, cudaDevAttrMemoryClockRate, d1);
      (void)cudaDeviceGetAttribute(&bus1, cudaDevAttrGlobalMemoryBusWidth, d1);
    }
    (void)cudaGetLastError();

    const double bw0 = (clk0 > 0 && bus0 > 0) ? (static_cast<double>(clk0) * static_cast<double>(bus0)) : 0.0;
    const double bw1 = (clk1 > 0 && bus1 > 0) ? (static_cast<double>(clk1) * static_cast<double>(bus1)) : 0.0;
    const double r_vram = (free0 + free1 > 0)
                              ? (static_cast<double>(free0) / static_cast<double>(free0 + free1))
                              : 0.5;
    const double r_bw = (bw0 > 0.0 && bw1 > 0.0) ? (bw0 / (bw0 + bw1)) : r_vram;
    if (std::abs(r_bw - 0.5) <= 0.05 && std::abs(r_vram - 0.5) <= 0.05) {
      return 0.5f;
    }
    double r = r_bw;
    if (total_model_bytes > 0 && free0 > 0 && free1 > 0) {
      const double margin = static_cast<double>(512ull << 20);
      const double usable0 = std::max(static_cast<double>(256ull << 20), static_cast<double>(free0) - margin);
      const double usable1 = std::max(static_cast<double>(256ull << 20), static_cast<double>(free1) - margin);
      const double denom = static_cast<double>(total_model_bytes);
      const double max_r0 = std::min(0.85, usable0 / denom);
      const double min_r0 = std::max(0.15, 1.0 - (usable1 / denom));
      if (min_r0 <= max_r0) {
        r = std::clamp(r, min_r0, max_r0);
      } else {
        r = std::clamp(r_vram, 0.15, 0.85);
      }
    }
    return static_cast<float>(std::clamp(r, 0.15, 0.85));
  }

  void init(const ref::RawDenseWeights& rw) {
    ranks[0].rank = 0; ranks[0].dev = dev0;
    ranks[1].rank = 1; ranks[1].dev = dev1;

    if (!same_device) {
      int can01 = 0, can10 = 0;
      AXD_TP2_CK(cudaDeviceCanAccessPeer(&can01, dev0, dev1));
      AXD_TP2_CK(cudaDeviceCanAccessPeer(&can10, dev1, dev0));
      if (can01 && can10) {
        AXD_TP2_CK(cudaSetDevice(dev0));
        cudaError_t e0 = cudaDeviceEnablePeerAccess(dev1, 0);
        if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); e0 = cudaSuccess; }
        AXD_TP2_CK(cudaSetDevice(dev1));
        cudaError_t e1 = cudaDeviceEnablePeerAccess(dev0, 0);
        if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); e1 = cudaSuccess; }
        p2p_enabled = (e0 == cudaSuccess && e1 == cudaSuccess);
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
      const auto& ls = spec.layers[l];
      if (ls.n_head < 2) {
        vx::fail("TP2: layer {} n_head={} must be >= 2", l, ls.n_head);
      }
      if (ls.n_head_kv > 1 && (ls.n_head % ls.n_head_kv) != 0) {
        vx::fail("TP2: layer {} n_head={} must be divisible by n_head_kv={}", l, ls.n_head, ls.n_head_kv);
      }
      const int hd = ls.head_dim;
      if (vx::is_nvfp4_kv(kv_mode) && (hd % 32) != 0) kv_mode = vx::KvMode::Int8;
      if (kv_mode == vx::KvMode::NvFp4Fwht && (hd % 128) != 0) kv_mode = vx::KvMode::NvFp4;
    }
    const uint64_t est_model_bytes =
        spec.bytes_attn_total + spec.bytes_ffn_total + spec.bytes_head + spec.bytes_norms + spec.bytes_ple_vram;
    split_r0 = resolve_tp2_split_ratio(dev0, dev1, same_device, cfg.tensor_split, est_model_bytes);
    if (std::abs(split_r0 - 0.5f) > 0.005f || !cfg.tensor_split.empty()) {
      std::printf("[TP2] Asymmetric heterogeneous split: GPU%d=%.1f%% / GPU%d=%.1f%% (%s)\n",
                  dev0, static_cast<double>(split_r0) * 100.0,
                  dev1, static_cast<double>(1.0f - split_r0) * 100.0,
                  cfg.tensor_split.empty() ? "auto BW+VRAM" : "explicit --tensor-split");
    }
    kv_int8 = (kv_mode == vx::KvMode::Int8);
    num_slots = std::clamp(cfg.max_slots, 1, kMaxBatchedSlots);
    use_paged_kv = cfg.enable_paged_kv || (num_slots > 1);
    stats.max_batch = max_batch;

    // Host token embedding + optional PLE table + lazy full head copy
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

    const size_t max_ll_elems = static_cast<size_t>(kern::tp2::kTp2MaxLl16Rows) * static_cast<size_t>(spec.n_embd);
    ll16_slot_stride_u4 = ((max_ll_elems + 2) / 3 + 15) & ~size_t(15);
    ll8_slot_stride_u2 = (max_ll_elems + 15) & ~size_t(15);
    if (!same_device && !p2p_enabled) {
      AXD_TP2_CK(cudaSetDevice(dev0));
      AXD_TP2_CK(cudaHostAlloc(&h_ll8_pin,
                               static_cast<size_t>(kern::tp2::kTp2Slots * 2) * ll8_slot_stride_u2 * sizeof(uint2),
                               cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(h_ll8_pin, 0, static_cast<size_t>(kern::tp2::kTp2Slots * 2) * ll8_slot_stride_u2 * sizeof(uint2));
      for (int r = 0; r < 2; ++r) {
        AXD_TP2_CK(cudaHostAlloc(&h_bulk_pin[r],
                                 static_cast<size_t>(max_batch) * spec.n_embd * sizeof(float),
                                 cudaHostAllocPortable));
      }
    }

    exec = std::make_unique<DualRankExecutor>(dev0, dev1);
    exec->run_both([&](int r) { init_rank(r, rw); });
  }

  void init_rank(int r, const ref::RawDenseWeights& rw) {
    RankCtx& rk = ranks[r];
    AXD_TP2_CK(cudaSetDevice(rk.dev));
    AXD_TP2_CK(cudaStreamCreateWithFlags(&rk.stream, cudaStreamNonBlocking));
    AXD_TP2_CK(cudaEventCreateWithFlags(&rk.ev_ar_tx_ready, cudaEventDisableTiming));
    AXD_TP2_CK(cudaEventCreateWithFlags(&rk.ev_ar_rx_done, cudaEventDisableTiming));

    int cc_major = 0;
    (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, rk.dev);
    (void)cudaDeviceGetAttribute(&rk.sm_count, cudaDevAttrMultiProcessorCount, rk.dev);
    rk.use_wmma_fp16 = (cc_major >= 7) && !cfg.exact_fp32_fitq && cfg.allow_imma;

    auto rec_type = [&](uint32_t t) {
      if (vx::quant::fitq::is_fitq(static_cast<int>(t))) rk.any_fitq_weights = true;
      if (kern::gpu::ggml_gpu::needs_iq_tables(t)) rk.any_iq_weights = true;
    };

    int v0 = spec.n_vocab;
    if (spec.n_vocab > 1) {
      const int raw_v0 = static_cast<int>(std::lround(spec.n_vocab * static_cast<double>(split_r0)));
      const int aligned_v0 = ((raw_v0 + 4) / 8) * 8;
      v0 = (spec.n_vocab >= 16) ? std::clamp(aligned_v0, 8, spec.n_vocab - 8)
                                : std::clamp(raw_v0, 1, spec.n_vocab - 1);
    }
    rk.vocab_start = (r == 0) ? 0 : v0;
    rk.vocab_count = (r == 0) ? v0 : (spec.n_vocab - v0);

    rk.d_output_norm = tp2_upload_f32_span(rw.output_norm);
    rk.d_rope_freqs = tp2_upload_f32_span(rw.rope_freqs);
    rk.head_type = rw.output_head.type;
    rk.head_rb = rw.output_head.row_bytes();
    rk.head_scale2 = rw.output_head.scale2;
    rec_type(rk.head_type);
    if (rk.vocab_count > 0 && rw.output_head.ptr() != nullptr) {
      rk.d_output_head = tp2_upload_sp_matrix(
          rk.head_type,
          rw.output_head.ptr() + static_cast<size_t>(rk.vocab_start) * rk.head_rb,
          rk.vocab_count, rk.head_rb, spec.n_embd, rk.head_is_sp);
    }

    if (spec.ple_dim > 0) {
      if (rw.ple_model_proj.ptr() != nullptr) {
        rk.ple_model_proj_type = rw.ple_model_proj.type;
        rk.ple_model_proj_rb = rw.ple_model_proj.row_bytes();
        rk.ple_model_proj_scale2 = rw.ple_model_proj.scale2;
        rec_type(rk.ple_model_proj_type);
        rk.d_ple_model_proj = tp2_upload_sp_matrix(
            rk.ple_model_proj_type, rw.ple_model_proj.ptr(),
            spec.n_layer * spec.ple_dim, rk.ple_model_proj_rb, spec.n_embd, rk.ple_model_proj_is_sp);
      }
      rk.d_ple_proj_norm = tp2_upload_f32_span(rw.ple_proj_norm);
    }

    rk.layers.resize(static_cast<size_t>(spec.n_layer));
    bool any_attn_gate = false;
    std::vector<kern::gpu::LayerKvPtrs> glob_ptrs_h;
    std::vector<kern::gpu::LayerKvPtrs> swa_ptrs_h;

    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      auto& ly = rk.layers[static_cast<size_t>(l)];

      if (ls.n_head_kv >= 2) {
        const int gqa_group = ls.n_head / ls.n_head_kv;
        const int kv0 = std::clamp(static_cast<int>(std::lround(ls.n_head_kv * static_cast<double>(split_r0))),
                                   1, ls.n_head_kv - 1);
        const int h0 = kv0 * gqa_group;
        ly.n_head_local = (r == 0) ? h0 : (ls.n_head - h0);
        ly.n_head_kv_local = (r == 0) ? kv0 : (ls.n_head_kv - kv0);
        ly.q_off = (r == 0) ? 0 : (h0 * ls.head_dim);
        ly.kv_off = (r == 0) ? 0 : (kv0 * ls.head_dim);
      } else {
        const int h0 = std::clamp(static_cast<int>(std::lround(ls.n_head * static_cast<double>(split_r0))),
                                  1, ls.n_head - 1);
        ly.n_head_local = (r == 0) ? h0 : (ls.n_head - h0);
        ly.n_head_kv_local = 1;
        ly.q_off = (r == 0) ? 0 : (h0 * ls.head_dim);
        ly.kv_off = 0;
      }
      ly.q_dim_local = ly.n_head_local * ls.head_dim;
      ly.kv_dim_local = ly.n_head_kv_local * ls.head_dim;

      const int align_g = tp2_quant_block_cols(lw.ffn_gate.type);
      const int align_u = tp2_quant_block_cols(lw.ffn_up.type);
      const int align_d = tp2_quant_block_cols(lw.ffn_down.type);
      const int ffn_align = std::lcm(std::lcm(align_g, align_u), align_d);
      int n_ff0 = static_cast<int>(std::lround((ls.n_ff * static_cast<double>(split_r0)) / ffn_align)) * ffn_align;
      if (ls.n_ff >= 2 * ffn_align) {
        n_ff0 = std::clamp(n_ff0, ffn_align, ls.n_ff - ffn_align);
      } else {
        n_ff0 = std::clamp(static_cast<int>(std::lround(ls.n_ff * static_cast<double>(split_r0))), 1, ls.n_ff - 1);
      }
      ly.n_ff_local = (r == 0) ? n_ff0 : (ls.n_ff - n_ff0);
      ly.ff_off = (r == 0) ? 0 : n_ff0;

      rk.max_q_dim = std::max(rk.max_q_dim, ly.q_dim_local);
      rk.max_kv_dim = std::max(rk.max_kv_dim, ly.kv_dim_local);
      rk.max_head_dim = std::max(rk.max_head_dim, ls.head_dim);
      rk.max_n_ff = std::max(rk.max_n_ff, ly.n_ff_local);
      if (ls.has_attn_gate) any_attn_gate = true;

      ly.d_attn_norm = tp2_upload_f32_span(lw.attn_norm);
      ly.d_q_norm = tp2_upload_f32_span(lw.q_norm);
      ly.d_k_norm = tp2_upload_f32_span(lw.k_norm);
      ly.d_post_attn_norm = tp2_upload_f32_span(lw.post_attn_norm);
      ly.d_ffn_norm = tp2_upload_f32_span(lw.ffn_norm);
      ly.d_post_ffn_norm = tp2_upload_f32_span(lw.post_ffn_norm);
      if (lw.has_layer_scalar) {
        const float sc_arr[1] = {lw.layer_scalar};
        ly.d_layer_scalar = tp2_upload_f32_span(sc_arr);
      }
      ly.d_bq = tp2_upload_f32_slice(lw.bq, ly.q_off, ly.q_dim_local);
      ly.d_bk = tp2_upload_f32_slice(lw.bk, ly.kv_off, ly.kv_dim_local);
      ly.d_bv = tp2_upload_f32_slice(lw.bv, ly.kv_off, ly.kv_dim_local);

      const bool owns_kv = (ls.kv_shared_from_layer < 0);
      ly.owns_kv_cache = owns_kv;
      ly.wq_type = lw.wq.type;
      ly.wk_type = owns_kv ? lw.wk.type : lw.wq.type;
      ly.wv_type = (owns_kv && !ls.k_eq_v) ? lw.wv.type : ly.wk_type;
      ly.wgate_type = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.type : lw.wq.type;
      ly.attn_type = ly.wq_type;
      ly.rb_wq = lw.wq.row_bytes();
      ly.rb_wk = owns_kv ? lw.wk.row_bytes() : 0;
      ly.rb_wv = (owns_kv && !ls.k_eq_v) ? lw.wv.row_bytes() : ly.rb_wk;
      ly.rb_wgate = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.row_bytes() : ly.rb_wq;
      ly.rb_qkvg = ly.rb_wq;
      ly.wq_scale2 = lw.wq.scale2;
      ly.wk_scale2 = owns_kv ? lw.wk.scale2 : 1.0f;
      ly.wv_scale2 = (owns_kv && !ls.k_eq_v) ? lw.wv.scale2 : 1.0f;
      ly.wgate_scale2 = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.scale2 : 1.0f;

      rec_type(ly.wq_type);
      if (owns_kv) {
        rec_type(ly.wk_type);
        if (!ls.k_eq_v) rec_type(ly.wv_type);
      }
      if (ls.has_attn_gate && lw.wgate.ptr()) rec_type(ly.wgate_type);

      ly.qkvg_fused = owns_kv &&
                      (ly.wk_type == ly.wq_type) &&
                      (ls.k_eq_v || ly.wv_type == ly.wq_type) &&
                      (!ls.has_attn_gate || !lw.wgate.ptr() || ly.wgate_type == ly.wq_type);
      ly.qkvg_rows = ly.q_dim_local +
                     (owns_kv ? (ly.kv_dim_local + (ls.k_eq_v ? 0 : ly.kv_dim_local)) : 0) +
                     ((ls.has_attn_gate && lw.wgate.ptr()) ? ly.q_dim_local : 0);
      if (ly.qkvg_fused) {
        std::vector<std::pair<const uint8_t*, int>> segs;
        int si = 0;
        segs.emplace_back(lw.wq.ptr() + static_cast<size_t>(ly.q_off) * ly.rb_wq, ly.q_dim_local);
        ly.qkvg_scale2[si++] = ly.wq_scale2;
        segs.emplace_back(lw.wk.ptr() + static_cast<size_t>(ly.kv_off) * ly.rb_wk, ly.kv_dim_local);
        ly.qkvg_scale2[si++] = ly.wk_scale2;
        if (!ls.k_eq_v) {
          segs.emplace_back(lw.wv.ptr() + static_cast<size_t>(ly.kv_off) * ly.rb_wv, ly.kv_dim_local);
          ly.qkvg_scale2[si++] = ly.wv_scale2;
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          segs.emplace_back(lw.wgate.ptr() + static_cast<size_t>(ly.q_off) * ly.rb_wgate, ly.q_dim_local);
          ly.qkvg_scale2[si++] = ly.wgate_scale2;
        }
        ly.d_qkvg = tp2_upload_sp_concat(ly.attn_type, segs, ly.rb_qkvg, spec.n_embd, ly.qkvg_is_sp);
      } else {
        ly.d_wq = tp2_upload_sp_matrix(
            ly.wq_type, lw.wq.ptr() + static_cast<size_t>(ly.q_off) * ly.rb_wq,
            ly.q_dim_local, ly.rb_wq, spec.n_embd, ly.wq_is_sp);
        if (owns_kv) {
          ly.d_wk = tp2_upload_sp_matrix(
              ly.wk_type, lw.wk.ptr() + static_cast<size_t>(ly.kv_off) * ly.rb_wk,
              ly.kv_dim_local, ly.rb_wk, spec.n_embd, ly.wk_is_sp);
          if (!ls.k_eq_v) {
            ly.d_wv = tp2_upload_sp_matrix(
                ly.wv_type, lw.wv.ptr() + static_cast<size_t>(ly.kv_off) * ly.rb_wv,
                ly.kv_dim_local, ly.rb_wv, spec.n_embd, ly.wv_is_sp);
          }
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          ly.d_wgate = tp2_upload_sp_matrix(
              ly.wgate_type, lw.wgate.ptr() + static_cast<size_t>(ly.q_off) * ly.rb_wgate,
              ly.q_dim_local, ly.rb_wgate, spec.n_embd, ly.wgate_is_sp);
        }
      }

      ly.d_wo = tp2_upload_col_slice(
          lw.wo, ly.q_off, ly.q_dim_local, cfg.exact_fp32_fitq,
          ly.wo_type, ly.rb_wo, ly.wo_is_sp, ly.wo_scale2);
      rec_type(ly.wo_type);

      // FFN column-parallel Gate/Up + row-parallel Down:
      ly.ffn_gate_type = lw.ffn_gate.type;
      ly.ffn_up_type = lw.ffn_up.type;
      ly.rb_gate = lw.ffn_gate.row_bytes();
      ly.rb_up = lw.ffn_up.row_bytes();
      ly.gate_scale2 = lw.ffn_gate.scale2;
      ly.up_scale2 = lw.ffn_up.scale2;
      rec_type(ly.ffn_gate_type);
      rec_type(ly.ffn_up_type);
      ly.gu_fused = (ly.ffn_gate_type == ly.ffn_up_type);
      if (ly.gu_fused) {
        const std::pair<const uint8_t*, int> gu_segs[2] = {
            {lw.ffn_gate.ptr() + static_cast<size_t>(ly.ff_off) * ly.rb_gate, ly.n_ff_local},
            {lw.ffn_up.ptr() + static_cast<size_t>(ly.ff_off) * ly.rb_up, ly.n_ff_local},
        };
        ly.d_gate_up = tp2_upload_sp_concat(ly.ffn_gate_type, gu_segs, ly.rb_gate, spec.n_embd, ly.gu_is_sp);
      } else {
        ly.d_gate = tp2_upload_sp_matrix(
            ly.ffn_gate_type, lw.ffn_gate.ptr() + static_cast<size_t>(ly.ff_off) * ly.rb_gate,
            ly.n_ff_local, ly.rb_gate, spec.n_embd, ly.gate_is_sp);
        ly.d_up = tp2_upload_sp_matrix(
            ly.ffn_up_type, lw.ffn_up.ptr() + static_cast<size_t>(ly.ff_off) * ly.rb_up,
            ly.n_ff_local, ly.rb_up, spec.n_embd, ly.up_is_sp);
      }
      ly.d_down = tp2_upload_col_slice(
          lw.ffn_down, ly.ff_off, ly.n_ff_local, cfg.exact_fp32_fitq,
          ly.ffn_down_type, ly.rb_down, ly.down_is_sp, ly.down_scale2);
      rec_type(ly.ffn_down_type);

      if (ls.has_ple && spec.ple_dim > 0 && lw.ple_inp_gate.ptr() && lw.ple_proj.ptr()) {
        ly.ple_inp_gate_type = lw.ple_inp_gate.type;
        ly.ple_proj_type = lw.ple_proj.type;
        ly.rb_ple_inp_gate = lw.ple_inp_gate.row_bytes();
        ly.rb_ple_proj = lw.ple_proj.row_bytes();
        ly.ple_inp_gate_scale2 = lw.ple_inp_gate.scale2;
        ly.ple_proj_scale2 = lw.ple_proj.scale2;
        rec_type(ly.ple_inp_gate_type);
        rec_type(ly.ple_proj_type);
        ly.d_ple_inp_gate = tp2_upload_sp_matrix(
            ly.ple_inp_gate_type, lw.ple_inp_gate.ptr(),
            spec.ple_dim, ly.rb_ple_inp_gate, spec.n_embd, ly.ple_inp_gate_is_sp);
        ly.d_ple_proj = tp2_upload_sp_matrix(
            ly.ple_proj_type, lw.ple_proj.ptr(),
            spec.n_embd, ly.rb_ple_proj, spec.ple_dim, ly.ple_proj_is_sp);
        ly.d_ple_post_norm = tp2_upload_f32_span(lw.ple_post_norm);
      }

      // KV cache allocation (sharded 50% per GPU whenever `n_head_kv >= 2`!):
      if (owns_kv) {
        ly.use_swa_ring = (ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < cfg.max_context);
        if (use_paged_kv) {
          ly.swa_ring_cap = ly.use_swa_ring ? uniform_swa_ring_cap : 0;
          ly.kv_cap_tokens = ly.use_swa_ring ? (swa_scratch_base + kMaxSpecWindow + 8)
                                             : (glob_scratch_base + kMaxSpecWindow + 8);
        } else {
          ly.swa_ring_cap = ly.use_swa_ring ? (ls.sliding_window + max_batch) : 0;
          ly.kv_cap_tokens = ly.use_swa_ring ? (ly.swa_ring_cap + kMaxSpecWindow + 8)
                                             : (cfg.max_context + kMaxSpecWindow + 8);
        }
        if (vx::is_nvfp4_kv(kv_mode)) {
          const size_t qb = static_cast<size_t>(ly.kv_cap_tokens) * static_cast<size_t>(ly.kv_dim_local / 2);
          const size_t sb = static_cast<size_t>(ly.kv_cap_tokens) * static_cast<size_t>(ly.kv_dim_local / 16);
          AXD_TP2_CK(cudaMalloc(&ly.d_k_cache, qb));
          AXD_TP2_CK(cudaMalloc(&ly.d_v_cache, qb));
          AXD_TP2_CK(cudaMalloc(reinterpret_cast<void**>(&ly.d_k_scale), sb));
          AXD_TP2_CK(cudaMalloc(reinterpret_cast<void**>(&ly.d_v_scale), sb));
          AXD_TP2_CK(cudaMemset(ly.d_k_cache, 0, qb));
          AXD_TP2_CK(cudaMemset(ly.d_v_cache, 0, qb));
          AXD_TP2_CK(cudaMemset(ly.d_k_scale, 0, sb));
          AXD_TP2_CK(cudaMemset(ly.d_v_scale, 0, sb));
        } else if (kv_int8) {
          const size_t qb = static_cast<size_t>(ly.kv_cap_tokens) * ly.kv_dim_local * sizeof(int8_t);
          const size_t sb = static_cast<size_t>(ly.kv_cap_tokens) * ly.n_head_kv_local * sizeof(__half);
          AXD_TP2_CK(cudaMalloc(&ly.d_k_cache, qb));
          AXD_TP2_CK(cudaMalloc(&ly.d_v_cache, qb));
          AXD_TP2_CK(cudaMalloc(&ly.d_k_scale, sb));
          AXD_TP2_CK(cudaMalloc(&ly.d_v_scale, sb));
          AXD_TP2_CK(cudaMemset(ly.d_k_cache, 0, qb));
          AXD_TP2_CK(cudaMemset(ly.d_v_cache, 0, qb));
          AXD_TP2_CK(cudaMemset(ly.d_k_scale, 0, sb));
          AXD_TP2_CK(cudaMemset(ly.d_v_scale, 0, sb));
        } else {
          const size_t qb = static_cast<size_t>(ly.kv_cap_tokens) * ly.kv_dim_local * sizeof(__half);
          AXD_TP2_CK(cudaMalloc(&ly.d_k_cache, qb));
          AXD_TP2_CK(cudaMalloc(&ly.d_v_cache, qb));
          AXD_TP2_CK(cudaMemset(ly.d_k_cache, 0, qb));
          AXD_TP2_CK(cudaMemset(ly.d_v_cache, 0, qb));
        }

        kern::gpu::LayerKvPtrs kp{};
        kp.k_cache = ly.d_k_cache;
        kp.v_cache = ly.d_v_cache;
        kp.k_scale = ly.d_k_scale;
        kp.v_scale = ly.d_v_scale;
        kp.kv_dim = ly.kv_dim_local;
        kp.n_head_kv = ly.n_head_kv_local;
        if (ly.use_swa_ring) {
          swa_ptrs_h.push_back(kp);
          rk.max_swa_kv_dim = std::max(rk.max_swa_kv_dim, ly.kv_dim_local);
        } else {
          glob_ptrs_h.push_back(kp);
          rk.max_glob_kv_dim = std::max(rk.max_glob_kv_dim, ly.kv_dim_local);
        }
      }
    }

    // Bind `kv_shared_from_layer >= 0` borrowers to their donor layer on this rank:
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      if (ls.kv_shared_from_layer >= 0) {
        if (ls.kv_shared_from_layer >= l || !rk.layers[static_cast<size_t>(ls.kv_shared_from_layer)].owns_kv_cache) {
          vx::fail("TP2: invalid kv_shared_from_layer={} at layer {}", ls.kv_shared_from_layer, l);
        }
        const auto& donor = rk.layers[static_cast<size_t>(ls.kv_shared_from_layer)];
        auto& ly = rk.layers[static_cast<size_t>(l)];
        ly.use_swa_ring = donor.use_swa_ring;
        ly.swa_ring_cap = donor.swa_ring_cap;
        ly.kv_cap_tokens = donor.kv_cap_tokens;
        ly.d_k_cache = donor.d_k_cache;
        ly.d_v_cache = donor.d_v_cache;
        ly.d_k_scale = donor.d_k_scale;
        ly.d_v_scale = donor.d_v_scale;
      }
    }

    rk.n_glob_kv_layers = static_cast<int>(glob_ptrs_h.size());
    rk.n_swa_kv_layers = static_cast<int>(swa_ptrs_h.size());
    if (rk.n_glob_kv_layers > 0) {
      AXD_TP2_CK(cudaMalloc(&rk.d_glob_kv_ptrs, glob_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs)));
      AXD_TP2_CK(cudaMemcpy(rk.d_glob_kv_ptrs, glob_ptrs_h.data(),
                            glob_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs), cudaMemcpyHostToDevice));
    }
    if (rk.n_swa_kv_layers > 0) {
      AXD_TP2_CK(cudaMalloc(&rk.d_swa_kv_ptrs, swa_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs)));
      AXD_TP2_CK(cudaMemcpy(rk.d_swa_kv_ptrs, swa_ptrs_h.data(),
                            swa_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs), cudaMemcpyHostToDevice));
    }
    rk.max_kv_copy_pairs = std::max(1024, max_swa_win + 256);
    AXD_TP2_CK(cudaMalloc(&rk.d_kv_copy_pairs, static_cast<size_t>(rk.max_kv_copy_pairs) * sizeof(int2)));
    if (use_paged_kv) {
      AXD_TP2_CK(cudaMalloc(&rk.d_page_table,
                            static_cast<size_t>(num_slots * max_pages_per_slot) * sizeof(int32_t)));
      AXD_TP2_CK(cudaMemset(rk.d_page_table, 0,
                            static_cast<size_t>(num_slots * max_pages_per_slot) * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rk.d_row_req_slots, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rk.d_slot_prefix_lens, static_cast<size_t>(kMaxBatchedSlots) * sizeof(int32_t)));
    }

    // Activation & scratch workspaces:
    const size_t mb = static_cast<size_t>(max_batch);
    const int max_k_dim = std::max({spec.n_embd, rk.max_q_dim, rk.max_n_ff, std::max(1, spec.ple_dim)});
    const size_t max_nb128 = static_cast<size_t>((max_k_dim + 127) / 128);
    AXD_TP2_CK(cudaMalloc(&rk.d_x, mb * spec.n_embd * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rk.d_x_norm, mb * spec.n_embd * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rk.d_q, 2ull * mb * rk.max_q_dim * sizeof(float)));
    rk.d_attn_out = rk.d_q + mb * rk.max_q_dim;
    AXD_TP2_CK(cudaMalloc(&rk.d_k_raw, mb * std::max(1, rk.max_kv_dim) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rk.d_v_raw, mb * std::max(1, rk.max_kv_dim) * sizeof(float)));
    if (any_attn_gate) {
      AXD_TP2_CK(cudaMalloc(&rk.d_attn_gate, mb * rk.max_q_dim * sizeof(float)));
    }
    AXD_TP2_CK(cudaMalloc(&rk.d_proj_tmp, mb * spec.n_embd * sizeof(float)));
    rk.d_ffn_accum = rk.d_proj_tmp;
    AXD_TP2_CK(cudaMalloc(&rk.d_gate_buf, 2ull * mb * rk.max_n_ff * sizeof(float)));
    rk.d_up_buf = rk.d_gate_buf + mb * rk.max_n_ff;
    rk.d_h_buf = rk.d_gate_buf;

    AXD_TP2_CK(cudaMalloc(&rk.d_xq, mb * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    if (cfg.exact_fp32_fitq) {
      AXD_TP2_CK(cudaMalloc(&rk.d_x_rot, mb * max_nb128 * 128 * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rk.d_x_sum, mb * max_nb128 * sizeof(float)));
    }
    if (rk.use_wmma_fp16) {
      AXD_TP2_CK(cudaMalloc(&rk.d_x_rot_f16, mb * max_nb128 * 128 * sizeof(__half)));
      const int max_n_mat = std::max({2 * rk.max_n_ff, rk.max_q_dim * 2 + 2 * rk.max_kv_dim, std::max(1, rk.vocab_count)});
      rk.w_full_f16_bytes = std::min<size_t>(
          static_cast<size_t>(max_n_mat) * static_cast<size_t>(max_k_dim) * sizeof(__half),
          64ull << 20);
      rk.w_full_f16_bytes = std::max<size_t>(rk.w_full_f16_bytes, 16ull << 20);
      AXD_TP2_CK(cudaMalloc(&rk.d_w_full_f16, rk.w_full_f16_bytes));
    }

    int max_q_heads_local = 1;
    for (const auto& ly : rk.layers) max_q_heads_local = std::max(max_q_heads_local, ly.n_head_local);
    rk.max_splitkv_slots = std::max(2048, kMaxSpecWindow * max_q_heads_local * 16);
    AXD_TP2_CK(cudaMalloc(&rk.d_splitkv_out,
                          static_cast<size_t>(rk.max_splitkv_slots) * std::max(1, rk.max_head_dim) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rk.d_splitkv_ml, static_cast<size_t>(rk.max_splitkv_slots) * sizeof(float2)));
    if (spec.family == model::Family::Gemma4) {
      AXD_TP2_CK(cudaMalloc(&rk.d_vision_block_id, mb * sizeof(int32_t)));
    }

    const int alloc_vocab = std::max(1, rk.vocab_count);
    AXD_TP2_CK(cudaMalloc(&rk.d_logits, static_cast<size_t>(kMaxSpecWindow) * alloc_vocab * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rk.d_argmax, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rk.d_top20_s1_val,
                          static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rk.d_top20_s1_idx,
                          static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rk.d_top20_s1_lse,
                          static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rk.d_top20_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rk.d_top20_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rk.d_top20_lse, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));
    AXD_TP2_CK(cudaMallocHost(&rk.h_top20_val_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_TP2_CK(cudaMallocHost(&rk.h_top20_idx_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rk.h_top20_lse_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));

    AXD_TP2_CK(cudaMalloc(&rk.d_positions, mb * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rk.d_slots_swa, mb * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rk.d_slots_glob, mb * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rk.d_tree_mask, static_cast<size_t>(kMaxSpecWindow) * sizeof(uint32_t)));
    AXD_TP2_CK(cudaMalloc(&rk.d_commit_src_swa, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rk.d_commit_src_glob, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));

    if (spec.ple_dim > 0) {
      const size_t packed_ple = static_cast<size_t>(spec.n_layer) * static_cast<size_t>(spec.ple_dim);
      AXD_TP2_CK(cudaMalloc(&rk.d_ple_all, mb * packed_ple * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rk.d_ple_gate, mb * static_cast<size_t>(spec.ple_dim) * sizeof(float)));
      if (!h_ple_table.empty()) {
        AXD_TP2_CK(cudaMalloc(&rk.d_ple_tok, mb * packed_ple * sizeof(float)));
      }
    }

    if (cfg.lora != nullptr && !cfg.lora->empty()) {
      if (rk.vocab_count > 0) {
        rk.lora_output_head = tp2_upload_lora_row_sharded(
            cfg.lora->output_head, rk.vocab_start, rk.vocab_count, rk.max_lora_rank);
      }
      if (spec.ple_dim > 0) {
        rk.lora_ple_model_proj = tp2_upload_lora_row_sharded(
            cfg.lora->ple_model_proj, 0, spec.n_layer * spec.ple_dim, rk.max_lora_rank);
      }
      rk.lora_layers.resize(cfg.lora->layers.size());
      for (size_t l = 0; l < cfg.lora->layers.size() && l < rk.layers.size(); ++l) {
        const auto& src = cfg.lora->layers[l];
        const auto& ly = rk.layers[l];
        auto& dst = rk.lora_layers[l];
        dst.wq = tp2_upload_lora_row_sharded(src.wq, ly.q_off, ly.q_dim_local, rk.max_lora_rank);
        if (ly.owns_kv_cache) {
          dst.wk = tp2_upload_lora_row_sharded(src.wk, ly.kv_off, ly.kv_dim_local, rk.max_lora_rank);
          if (!spec.layers[l].k_eq_v) {
            dst.wv = tp2_upload_lora_row_sharded(src.wv, ly.kv_off, ly.kv_dim_local, rk.max_lora_rank);
          }
        }
        if (spec.layers[l].has_attn_gate) {
          dst.wgate = tp2_upload_lora_row_sharded(src.wgate, ly.q_off, ly.q_dim_local, rk.max_lora_rank);
        }
        dst.wo = tp2_upload_lora_col_sharded(src.wo, ly.q_off, ly.q_dim_local, rk.max_lora_rank);
        dst.ffn_gate = tp2_upload_lora_row_sharded(src.ffn_gate, ly.ff_off, ly.n_ff_local, rk.max_lora_rank);
        dst.ffn_up = tp2_upload_lora_row_sharded(src.ffn_up, ly.ff_off, ly.n_ff_local, rk.max_lora_rank);
        dst.ffn_down = tp2_upload_lora_col_sharded(src.ffn_down, ly.ff_off, ly.n_ff_local, rk.max_lora_rank);
        if (spec.ple_dim > 0) {
          dst.ple_inp_gate = tp2_upload_lora_row_sharded(src.ple_inp_gate, 0, spec.ple_dim, rk.max_lora_rank);
          dst.ple_proj = tp2_upload_lora_row_sharded(src.ple_proj, 0, spec.n_embd, rk.max_lora_rank);
        }
      }
      if (rk.max_lora_rank > 0) {
        AXD_TP2_CK(cudaMalloc(&rk.d_lora_tmp, mb * static_cast<size_t>(rk.max_lora_rank) * sizeof(float)));
      }
    }

    if (same_device) {
      for (int p = 0; p < 2; ++p) {
        AXD_TP2_CK(cudaMalloc(&rk.d_ar_stage[p], mb * spec.n_embd * sizeof(float)));
      }
    } else {
      AXD_TP2_CK(cudaMalloc(&rk.d_ar_peer_tmp, mb * spec.n_embd * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rk.d_ll_epoch, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMalloc(&rk.d_ll_timeout, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMemset(rk.d_ll_timeout, 0, sizeof(uint32_t)));
      if (p2p_enabled) {
        const size_t ll16_bytes = static_cast<size_t>(kern::tp2::kTp2Slots) * ll16_slot_stride_u4 * sizeof(uint4);
        AXD_TP2_CK(cudaMalloc(&rk.d_ll16_buf, ll16_bytes));
        AXD_TP2_CK(cudaMemset(rk.d_ll16_buf, 0, ll16_bytes));
      } else {
        AXD_TP2_CK(cudaHostGetDevicePointer(&rk.d_ll8_mapped, h_ll8_pin, 0));
      }
    }

    if (rk.any_iq_weights) {
      if (!kern::gpu::ggml_gpu::ensure_ggml_tables_uploaded(rk.dev)) {
        vx::fail("TP2: failed to upload GGML IQ lookup tables to device {}", rk.dev);
      }
    }
    AXD_TP2_CK(cudaStreamSynchronize(rk.stream));
  }

  bool has_token_embd_lora() const {
    return cfg.lora != nullptr && !cfg.lora->token_embd.empty();
  }

  void apply_lora_rank(RankCtx& rk,
                       const std::vector<GpuLoraPairTp>& lst,
                       const float* d_in,
                       int ldx,
                       int M,
                       float* d_out,
                       int ldy) {
    if (lst.empty() || !rk.d_lora_tmp) return;
    for (const auto& gp : lst) {
      kern::gpu::launch_lora_sidecar(
          rk.stream, d_in, ldx, gp.d_a, gp.d_b,
          M, gp.in_dim, gp.out_dim, gp.rank, gp.scale,
          rk.d_lora_tmp, d_out, ldy);
    }
  }

  void quant_fitq_act_rank(RankCtx& rk, const float* d_in, int ld, int M, int K, bool vtq_r64) {
    kern::gpu::launch_quantize_fitq_act(
        rk.stream, d_in, ld, M, K,
        rk.d_xq,
        cfg.exact_fp32_fitq ? rk.d_x_rot : nullptr,
        cfg.exact_fp32_fitq ? rk.d_x_sum : nullptr,
        rk.use_wmma_fp16 ? rk.d_x_rot_f16 : nullptr,
        vtq_r64);
  }

  void linear_segs_rank(RankCtx& rk,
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
    if (tp2_is_trellis128(type) && (K % 128 == 0)) {
      quant_fitq_act_rank(rk, d_in, ld, M, K, tp2_is_vtq(type));
    } else if (rk.use_wmma_fp16 && rk.d_x_rot_f16 != nullptr &&
               (tp2_is_bfp(type) ||
                type == static_cast<uint32_t>(vx::GgmlType::F16) ||
                (kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(type) && M >= 16))) {
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(rk.stream, d_in, ld, M, K, rk.d_x_rot_f16);
    }
    kern::gpu::launch_dense_linear_segs_cuda(
        rk.stream, type, d_w, rb, N, K,
        d_in, ld, rk.d_xq, rk.d_x_rot, rk.d_x_sum, M, segs,
        accumulate, cfg.exact_fp32_fitq, cfg.allow_imma,
        rk.use_wmma_fp16 ? rk.d_x_rot_f16 : nullptr,
        cfg.force_wmma_fp16, rk.d_w_full_f16, rk.w_full_f16_bytes, is_sp,
        /*prefer_two_term=*/!in_ffn, /*pre_quant_nvfp4=*/false);
  }

  void linear_rank(RankCtx& rk,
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
    linear_segs_rank(rk, type, d_w, rb, N, K, d_in, ld, M,
                     kern::gpu::OutSeg4::single(d_out, N, ldy, scale2),
                     accumulate, in_ffn, is_sp);
  }

  void allreduce_rank(int r, float* d_buf, float* d_res_x_opt, int M, int D, int& sync_id) {
    const int total = M * D;
    if (total <= 0) return;
    RankCtx& rk = ranks[r];
    RankCtx& peer = ranks[1 - r];
    if (same_device) {
      const int p = rk.ar_parity & 1;
      rk.ar_parity ^= 1;
      AXD_TP2_CK(cudaMemcpyAsync(rk.d_ar_stage[p], d_buf,
                                 static_cast<size_t>(total) * sizeof(float),
                                 cudaMemcpyDeviceToDevice, rk.stream));
      AXD_TP2_CK(cudaStreamSynchronize(rk.stream));
      exec->host_barrier(r);
      kern::tp2::launch_tp2_vec_add_f32(rk.stream, d_buf, peer.d_ar_stage[p], d_res_x_opt, total);
      return;
    }

    if (M <= kern::tp2::kTp2MaxLl16Rows && sync_id < 1020) {
      if (p2p_enabled) {
        kern::tp2::launch_tp2_ll16_allreduce(
            rk.stream, d_buf, d_res_x_opt, total,
            peer.d_ll16_buf, rk.d_ll16_buf, ll16_slot_stride_u4,
            rk.d_ll_epoch, sync_id, rk.sm_count, rk.d_ll_timeout);
      } else {
        kern::tp2::launch_tp2_ll8_host_allreduce(
            rk.stream, d_buf, d_res_x_opt, total,
            rk.d_ll8_mapped, r, ll8_slot_stride_u2,
            rk.d_ll_epoch, sync_id, rk.sm_count, rk.d_ll_timeout);
      }
      ++sync_id;
      return;
    }

    // Bulk prefill AllReduce (`M > 32`):
    const size_t bytes = static_cast<size_t>(total) * sizeof(float);
    const float* peer_buf = (d_buf == rk.d_proj_tmp) ? peer.d_proj_tmp : peer.d_ffn_accum;
    if (p2p_enabled) {
      AXD_TP2_CK(cudaEventRecord(rk.ev_ar_tx_ready, rk.stream));
      exec->host_barrier(r);
      AXD_TP2_CK(cudaStreamWaitEvent(rk.stream, peer.ev_ar_tx_ready, 0));
      AXD_TP2_CK(cudaMemcpyPeerAsync(rk.d_ar_peer_tmp, rk.dev, peer_buf, peer.dev, bytes, rk.stream));
      kern::tp2::launch_tp2_vec_add_f32(rk.stream, d_buf, rk.d_ar_peer_tmp, d_res_x_opt, total);
      AXD_TP2_CK(cudaEventRecord(rk.ev_ar_rx_done, rk.stream));
      exec->host_barrier(r);
      AXD_TP2_CK(cudaStreamWaitEvent(rk.stream, peer.ev_ar_rx_done, 0));
    } else {
      AXD_TP2_CK(cudaMemcpyAsync(h_bulk_pin[r], d_buf, bytes, cudaMemcpyDeviceToHost, rk.stream));
      AXD_TP2_CK(cudaStreamSynchronize(rk.stream));
      exec->host_barrier(r);
      AXD_TP2_CK(cudaMemcpyAsync(rk.d_ar_peer_tmp, h_bulk_pin[1 - r], bytes, cudaMemcpyHostToDevice, rk.stream));
      kern::tp2::launch_tp2_vec_add_f32(rk.stream, d_buf, rk.d_ar_peer_tmp, d_res_x_opt, total);
      AXD_TP2_CK(cudaStreamSynchronize(rk.stream));
      exec->host_barrier(r);
    }
  }

  void sync_page_table_both_if_dirty() {
    if (!use_paged_kv || !kv_pool || !kv_pool->page_table_dirty()) return;
    kv_pool->export_flat_page_table(h_page_table_flat, max_pages_per_slot);
    kv_pool->clear_page_table_dirty();
    exec->run_both([&](int r) {
      RankCtx& rk = ranks[r];
      AXD_TP2_CK(cudaMemcpyAsync(rk.d_page_table, h_page_table_flat.data(),
                                 h_page_table_flat.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, rk.stream));
    });
  }

  void execute_kv_pair_copies_both(bool is_swa, std::span<const int2> pairs) {
    if (pairs.empty()) return;
    exec->run_both([&](int r) {
      RankCtx& rk = ranks[r];
      const kern::gpu::LayerKvPtrs* d_ptrs = is_swa ? rk.d_swa_kv_ptrs : rk.d_glob_kv_ptrs;
      const int n_ly = is_swa ? rk.n_swa_kv_layers : rk.n_glob_kv_layers;
      const int max_dim = is_swa ? rk.max_swa_kv_dim : rk.max_glob_kv_dim;
      if (!d_ptrs || n_ly <= 0 || max_dim <= 0) return;
      for (size_t off = 0; off < pairs.size(); off += static_cast<size_t>(rk.max_kv_copy_pairs)) {
        const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(rk.max_kv_copy_pairs), pairs.size() - off));
        AXD_TP2_CK(cudaMemcpyAsync(rk.d_kv_copy_pairs, pairs.data() + off,
                                   static_cast<size_t>(chunk) * sizeof(int2),
                                   cudaMemcpyHostToDevice, rk.stream));
        kern::gpu::launch_copy_kv_pairs_all_layers(
            kv_mode, rk.stream, d_ptrs, n_ly, max_dim, rk.d_kv_copy_pairs, chunk);
      }
      AXD_TP2_CK(cudaStreamSynchronize(rk.stream));
    });
  }

  void execute_cow_page_ops_both(std::span<const KvPageCopyOp> ops) {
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
    execute_kv_pair_copies_both(/*is_swa=*/false, pairs);
  }

  void prepare_host_embeddings_and_ple(const int32_t* tokens,
                                       int M,
                                       std::span<const MultimodalEmbedSpan> chunk_mm_spans) {
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      if (tid < 0 || tid >= spec.n_vocab) {
        vx::fail("TP2: token_id {} out of range [0, {})", tid, spec.n_vocab);
      }
      float* dst = h_embd_stage.data() + static_cast<size_t>(m) * spec.n_embd;
      vx::quant::dequant_row_scaled(embd_type, h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                                    spec.n_embd, embd_scale2, dst);
      if (has_token_embd_lora()) {
        model::apply_lora_token_embd_cpu(cfg.lora->token_embd, tid, dst);
      }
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
    prepare_host_embeddings_and_ple(tokens, M, chunk_mm_spans);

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

    const uint32_t cur_epoch = ++ll_epoch_counter;
    const int logit_rows = skip_lm_head ? 0 : (last_token_logits_only ? 1 : M);
    const bool compute_top20_on_ranks = !skip_lm_head && (want_top20 || want_lse || argmax_out != nullptr);

    exec->run_both([&](int r) {
      RankCtx& rk = ranks[r];
      if (!same_device) {
        AXD_TP2_CK(cudaMemcpyAsync(rk.d_ll_epoch, &cur_epoch, sizeof(uint32_t), cudaMemcpyHostToDevice, rk.stream));
      }
      AXD_TP2_CK(cudaMemcpyAsync(rk.d_x, h_embd_stage.data(),
                                 static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                                 cudaMemcpyHostToDevice, rk.stream));
      if (spec.has_embed_norm) {
        kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rk.stream>>>(
            rk.d_x, spec.n_embd, nullptr, spec.n_embd, spec.rms_eps, /*add_unit_offset=*/false,
            rk.d_x, spec.n_embd);
        if (spec.embd_scale != 1.0f) {
          const int tot = M * spec.n_embd;
          k_tp2_scale_f32_inplace<<<(tot + 255) / 256, 256, 0, rk.stream>>>(rk.d_x, tot, spec.embd_scale);
        }
      }
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr && sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          AXD_TP2_CK(cudaMemcpyAsync(
              rk.d_x + static_cast<size_t>(sp.token_offset) * spec.n_embd,
              sp.embeds_f32,
              static_cast<size_t>(sp.num_tokens) * spec.n_embd * sizeof(float),
              cudaMemcpyHostToDevice, rk.stream));
        }
      }

      if (spec.ple_dim > 0 && rk.d_ple_all != nullptr && rk.d_ple_model_proj != nullptr) {
        const int packed_ple = spec.n_layer * spec.ple_dim;
        if (!h_ple_table.empty() && rk.d_ple_tok != nullptr) {
          AXD_TP2_CK(cudaMemcpyAsync(rk.d_ple_tok, h_ple_tok_stage.data(),
                                     static_cast<size_t>(M) * packed_ple * sizeof(float),
                                     cudaMemcpyHostToDevice, rk.stream));
        }
        linear_rank(rk, rk.ple_model_proj_type, rk.d_ple_model_proj, rk.ple_model_proj_rb,
                    packed_ple, spec.n_embd, rk.d_x, spec.n_embd, M, rk.d_ple_all, packed_ple,
                    false, false, rk.ple_model_proj_is_sp, rk.ple_model_proj_scale2);
        apply_lora_rank(rk, rk.lora_ple_model_proj, rk.d_x, spec.n_embd, M, rk.d_ple_all, packed_ple);
        kern::gpu::k_ple_scale_norm_combine<<<M * spec.n_layer, 256, 0, rk.stream>>>(
            rk.d_ple_all, rk.d_ple_proj_norm, (!h_ple_table.empty() ? rk.d_ple_tok : nullptr),
            spec.n_layer, spec.ple_dim,
            1.0f / std::sqrt(static_cast<float>(spec.n_embd)),
            std::sqrt(static_cast<float>(spec.ple_dim)),
            spec.rms_eps, spec.norm_add_unit_offset);
      }

      AXD_TP2_CK(cudaMemcpyAsync(rk.d_positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, rk.stream));
      if (h_slots_swa) {
        AXD_TP2_CK(cudaMemcpyAsync(rk.d_slots_swa, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rk.stream));
      }
      if (h_slots_glob) {
        AXD_TP2_CK(cudaMemcpyAsync(rk.d_slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rk.stream));
      }
      if (h_tree_mask) {
        AXD_TP2_CK(cudaMemcpyAsync(rk.d_tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, rk.stream));
      }
      const int32_t* eff_vis_bid = nullptr;
      if (!h_vis_bid.empty() && rk.d_vision_block_id != nullptr) {
        AXD_TP2_CK(cudaMemcpyAsync(rk.d_vision_block_id, h_vis_bid.data(),
                                   static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rk.stream));
        eff_vis_bid = rk.d_vision_block_id;
      }

      kern::gpu::PagedKvParams paged{};
      if (paged_active && rk.d_page_table != nullptr) {
        paged.d_page_table = rk.d_page_table;
        paged.page_table_stride = max_pages_per_slot;
        paged.swa_slot_stride = uniform_swa_ring_cap;
        paged.prefill_req_slot = paged_prefill_slot;
        if (h_row_req_slots) {
          AXD_TP2_CK(cudaMemcpyAsync(rk.d_row_req_slots, h_row_req_slots,
                                     static_cast<size_t>(M) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, rk.stream));
          paged.d_row_req_slots = rk.d_row_req_slots;
        }
        if (h_slot_prefix_lens) {
          AXD_TP2_CK(cudaMemcpyAsync(rk.d_slot_prefix_lens, h_slot_prefix_lens,
                                     static_cast<size_t>(kMaxBatchedSlots) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, rk.stream));
          paged.d_slot_prefix_lens = rk.d_slot_prefix_lens;
        }
      }

      const int splitkv_hint = (splitkv_override >= 0) ? splitkv_override : prefix_before;
      const float post_eps = spec.effective_post_rms_eps();
      int sync_id = 0;

      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& ly = rk.layers[static_cast<size_t>(l)];
        const GpuLoraLayerTp* ll_lora =
            (static_cast<size_t>(l) < rk.lora_layers.size()) ? &rk.lora_layers[static_cast<size_t>(l)] : nullptr;

        // 1. Attention Norm + Column-Parallel QKV (+ Gate)
        kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rk.stream>>>(
            rk.d_x, spec.n_embd, ly.d_attn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
            rk.d_x_norm, spec.n_embd);

        if (ly.qkvg_fused) {
          kern::gpu::OutSeg4 segs;
          int cur_end = 0;
          int si = 0;
          segs.y[si] = rk.d_q;
          cur_end += ly.q_dim_local;
          segs.end_row[si] = cur_end;
          segs.ldy[si] = ly.q_dim_local;
          segs.scale[si] = ly.qkvg_scale2[si];
          ++si;

          segs.y[si] = rk.d_k_raw;
          cur_end += ly.kv_dim_local;
          segs.end_row[si] = cur_end;
          segs.ldy[si] = ly.kv_dim_local;
          segs.scale[si] = ly.qkvg_scale2[si];
          ++si;

          if (!ls.k_eq_v) {
            segs.y[si] = rk.d_v_raw;
            cur_end += ly.kv_dim_local;
            segs.end_row[si] = cur_end;
            segs.ldy[si] = ly.kv_dim_local;
            segs.scale[si] = ly.qkvg_scale2[si];
            ++si;
          }
          if (ls.has_attn_gate && rk.d_attn_gate) {
            segs.y[si] = rk.d_attn_gate;
            cur_end += ly.q_dim_local;
            segs.end_row[si] = cur_end;
            segs.ldy[si] = ly.q_dim_local;
            segs.scale[si] = ly.qkvg_scale2[si];
            ++si;
          }
          segs.nseg = si;
          linear_segs_rank(rk, ly.attn_type, ly.d_qkvg, ly.rb_qkvg, ly.qkvg_rows, spec.n_embd,
                           rk.d_x_norm, spec.n_embd, M, segs, false, false, ly.qkvg_is_sp);
        } else {
          linear_rank(rk, ly.wq_type, ly.d_wq, ly.rb_wq, ly.q_dim_local, spec.n_embd,
                      rk.d_x_norm, spec.n_embd, M, rk.d_q, ly.q_dim_local, false, false, ly.wq_is_sp, ly.wq_scale2);
          if (ly.owns_kv_cache) {
            linear_rank(rk, ly.wk_type, ly.d_wk, ly.rb_wk, ly.kv_dim_local, spec.n_embd,
                        rk.d_x_norm, spec.n_embd, M, rk.d_k_raw, ly.kv_dim_local, false, false, ly.wk_is_sp, ly.wk_scale2);
            if (!ls.k_eq_v) {
              linear_rank(rk, ly.wv_type, ly.d_wv, ly.rb_wv, ly.kv_dim_local, spec.n_embd,
                          rk.d_x_norm, spec.n_embd, M, rk.d_v_raw, ly.kv_dim_local, false, false, ly.wv_is_sp, ly.wv_scale2);
            }
          }
          if (ls.has_attn_gate && ly.d_wgate && rk.d_attn_gate) {
            linear_rank(rk, ly.wgate_type, ly.d_wgate, ly.rb_wgate, ly.q_dim_local, spec.n_embd,
                        rk.d_x_norm, spec.n_embd, M, rk.d_attn_gate, ly.q_dim_local, false, false, ly.wgate_is_sp, ly.wgate_scale2);
          }
        }
        if (ll_lora && ll_lora->has_attn_in()) {
          apply_lora_rank(rk, ll_lora->wq, rk.d_x_norm, spec.n_embd, M, rk.d_q, ly.q_dim_local);
          if (ly.owns_kv_cache) {
            apply_lora_rank(rk, ll_lora->wk, rk.d_x_norm, spec.n_embd, M, rk.d_k_raw, ly.kv_dim_local);
            if (!ls.k_eq_v) apply_lora_rank(rk, ll_lora->wv, rk.d_x_norm, spec.n_embd, M, rk.d_v_raw, ly.kv_dim_local);
          }
          if (ls.has_attn_gate && rk.d_attn_gate) {
            apply_lora_rank(rk, ll_lora->wgate, rk.d_x_norm, spec.n_embd, M, rk.d_attn_gate, ly.q_dim_local);
          }
        }

        // 2. Local QKV Prep + Sharded KV Write + Local FlashAttention
        const bool use_swa = ly.use_swa_ring;
        const int32_t* d_layer_slots = use_swa ? (h_slots_swa ? rk.d_slots_swa : nullptr)
                                               : (h_slots_glob ? rk.d_slots_glob : nullptr);
        const bool is_paged_prefill_call = (paged.d_page_table != nullptr && paged.d_row_req_slots == nullptr);
        const int32_t* d_attn_kv_slots = is_paged_prefill_call ? nullptr : d_layer_slots;
        const int ring_or_cap = use_swa ? ly.swa_ring_cap : ly.kv_cap_tokens;
        const int prep_items = M * (ly.n_head_local + ly.n_head_kv_local);
        const int prep_grid = std::min(1024, (prep_items + 7) / 8);
        const float rope_p0 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                  ? ls.rope_yarn_beta_fast
                                  : ls.rope_llama3_low_freq;
        const float rope_p1 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                  ? ls.rope_yarn_beta_slow
                                  : ls.rope_llama3_high_freq;
        const bool use_rf = model::layer_uses_rope_freqs(spec, ls) && (rk.d_rope_freqs != nullptr && rope_freqs_len > 0);

        if (!ly.owns_kv_cache) {
          kern::gpu::launch_qkv_prep_q_only(
              rk.stream, kv_mode, rk.d_q, ly.d_bq, ly.d_q_norm,
              M, ly.n_head_local, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              rk.d_positions, nullptr, 0,
              ls.rope_llama3_factor, rope_p0, rope_p1, ls.rope_llama3_orig_ctx,
              static_cast<int>(ls.rope_scaling_type), ls.rope_yarn_mscale,
              use_rf ? rk.d_rope_freqs : nullptr, use_rf ? rope_freqs_len : 0);
        } else {
          kern::gpu::launch_qkv_prep_and_cache_write_mode(
              kv_mode, rk.stream, prep_grid,
              rk.d_q, rk.d_k_raw, ls.k_eq_v ? nullptr : rk.d_v_raw,
              ly.d_bq, ly.d_bk, ly.d_bv, ly.d_q_norm, ly.d_k_norm,
              M, ly.n_head_local, ly.n_head_kv_local, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, use_swa, ring_or_cap,
              rk.d_positions, d_layer_slots, ly.d_k_cache, ly.d_v_cache, ly.d_k_scale, ly.d_v_scale,
              nullptr, 0, 0,
              ls.rope_llama3_factor, rope_p0, rope_p1, ls.rope_llama3_orig_ctx,
              static_cast<int>(ls.rope_scaling_type), ls.rope_yarn_mscale,
              use_rf ? rk.d_rope_freqs : nullptr, use_rf ? rope_freqs_len : 0);
        }

        kern::gpu::launch_flash_attention_mode(
            kv_mode, rk.stream, rk.d_q, ly.d_k_cache, ly.d_v_cache,
            M, prefix_before, ly.n_head_local, ly.n_head_kv_local, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, use_swa, ls.sliding_window, ring_or_cap,
            rk.d_positions, d_attn_kv_slots, h_tree_mask ? rk.d_tree_mask : nullptr,
            rk.d_attn_out, ly.d_k_scale, ly.d_v_scale, nullptr,
            rk.d_splitkv_out, rk.d_splitkv_ml, rk.max_splitkv_slots, splitkv_hint,
            ls.is_sliding ? eff_vis_bid : nullptr, paged);

        if (ls.has_attn_gate && rk.d_attn_gate) {
          const int gtot = M * ly.q_dim_local;
          kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, rk.stream>>>(
              rk.d_attn_out, rk.d_attn_gate, gtot, nullptr);
        }

        // 3. Row-Parallel Wo + TP=2 AllReduce #1
        linear_rank(rk, ly.wo_type, ly.d_wo, ly.rb_wo, spec.n_embd, ly.q_dim_local,
                    rk.d_attn_out, ly.q_dim_local, M, rk.d_proj_tmp, spec.n_embd,
                    false, false, ly.wo_is_sp, ly.wo_scale2);
        if (ll_lora && ll_lora->has_wo()) {
          apply_lora_rank(rk, ll_lora->wo, rk.d_attn_out, ly.q_dim_local, M, rk.d_proj_tmp, spec.n_embd);
        }

        const bool fuse_wo_res = !ls.has_post_attn_norm;
        allreduce_rank(r, rk.d_proj_tmp, fuse_wo_res ? rk.d_x : nullptr, M, spec.n_embd, sync_id);
        if (!fuse_wo_res) {
          kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rk.stream>>>(
              rk.d_x, spec.n_embd, rk.d_proj_tmp, spec.n_embd, nullptr, 0,
              ly.d_post_attn_norm, nullptr, spec.n_embd, post_eps, spec.norm_add_unit_offset);
        }

        // 4. FFN Norm + Column-Parallel Gate/Up + GLU + Row-Parallel Down + TP=2 AllReduce #2
        kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rk.stream>>>(
            rk.d_x, spec.n_embd, ly.d_ffn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
            rk.d_x_norm, spec.n_embd);

        if (ly.gu_fused) {
          kern::gpu::OutSeg4 gu_segs;
          gu_segs.y[0] = rk.d_gate_buf;
          gu_segs.end_row[0] = ly.n_ff_local;
          gu_segs.ldy[0] = ly.n_ff_local;
          gu_segs.scale[0] = ly.gate_scale2;
          gu_segs.y[1] = rk.d_up_buf;
          gu_segs.end_row[1] = 2 * ly.n_ff_local;
          gu_segs.ldy[1] = ly.n_ff_local;
          gu_segs.scale[1] = ly.up_scale2;
          gu_segs.nseg = 2;
          linear_segs_rank(rk, ly.ffn_gate_type, ly.d_gate_up, ly.rb_gate, 2 * ly.n_ff_local, spec.n_embd,
                           rk.d_x_norm, spec.n_embd, M, gu_segs, false, true, ly.gu_is_sp);
        } else {
          linear_rank(rk, ly.ffn_gate_type, ly.d_gate, ly.rb_gate, ly.n_ff_local, spec.n_embd,
                      rk.d_x_norm, spec.n_embd, M, rk.d_gate_buf, ly.n_ff_local, false, true, ly.gate_is_sp, ly.gate_scale2);
          linear_rank(rk, ly.ffn_up_type, ly.d_up, ly.rb_up, ly.n_ff_local, spec.n_embd,
                      rk.d_x_norm, spec.n_embd, M, rk.d_up_buf, ly.n_ff_local, false, true, ly.up_is_sp, ly.up_scale2);
        }
        if (ll_lora && ll_lora->has_ffn_gu()) {
          apply_lora_rank(rk, ll_lora->ffn_gate, rk.d_x_norm, spec.n_embd, M, rk.d_gate_buf, ly.n_ff_local);
          apply_lora_rank(rk, ll_lora->ffn_up, rk.d_x_norm, spec.n_embd, M, rk.d_up_buf, ly.n_ff_local);
        }

        const int ffn_tot = M * ly.n_ff_local;
        kern::gpu::k_glu_activate<<<(ffn_tot + 255) / 256, 256, 0, rk.stream>>>(
            rk.d_gate_buf, rk.d_up_buf, ffn_tot, spec.act == model::ActKind::GeGLU, rk.d_h_buf);

        linear_rank(rk, ly.ffn_down_type, ly.d_down, ly.rb_down, spec.n_embd, ly.n_ff_local,
                    rk.d_h_buf, ly.n_ff_local, M, rk.d_ffn_accum, spec.n_embd,
                    false, true, ly.down_is_sp, ly.down_scale2);
        if (ll_lora && ll_lora->has_ffn_down()) {
          apply_lora_rank(rk, ll_lora->ffn_down, rk.d_h_buf, ly.n_ff_local, M, rk.d_ffn_accum, spec.n_embd);
        }

        const bool layer_has_ple =
            ls.has_ple && spec.ple_dim > 0 && ly.d_ple_inp_gate != nullptr && rk.d_ple_all != nullptr;
        const bool fuse_down_res =
            (!layer_has_ple) && (!ls.has_post_ffn_norm) && (ly.d_layer_scalar == nullptr);
        allreduce_rank(r, rk.d_ffn_accum, fuse_down_res ? rk.d_x : nullptr, M, spec.n_embd, sync_id);

        if (!fuse_down_res) {
          kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rk.stream>>>(
              rk.d_x, spec.n_embd, rk.d_ffn_accum, spec.n_embd, nullptr, 0,
              ls.has_post_ffn_norm ? ly.d_post_ffn_norm : nullptr,
              layer_has_ple ? nullptr : ly.d_layer_scalar,
              spec.n_embd, post_eps, spec.norm_add_unit_offset);

          if (layer_has_ple) {
            linear_rank(rk, ly.ple_inp_gate_type, ly.d_ple_inp_gate, ly.rb_ple_inp_gate,
                        spec.ple_dim, spec.n_embd, rk.d_x, spec.n_embd, M, rk.d_ple_gate, spec.ple_dim,
                        false, false, ly.ple_inp_gate_is_sp, ly.ple_inp_gate_scale2);
            if (ll_lora && !ll_lora->ple_inp_gate.empty()) {
              apply_lora_rank(rk, ll_lora->ple_inp_gate, rk.d_x, spec.n_embd, M, rk.d_ple_gate, spec.ple_dim);
            }
            const int ptot = M * spec.ple_dim;
            kern::gpu::k_ple_glu_mul<<<(ptot + 255) / 256, 256, 0, rk.stream>>>(
                rk.d_ple_gate, rk.d_ple_all, M, spec.ple_dim, spec.n_layer * spec.ple_dim, l * spec.ple_dim,
                spec.act == model::ActKind::GeGLU);
            linear_rank(rk, ly.ple_proj_type, ly.d_ple_proj, ly.rb_ple_proj,
                        spec.n_embd, spec.ple_dim, rk.d_ple_gate, spec.ple_dim, M, rk.d_proj_tmp, spec.n_embd,
                        false, false, ly.ple_proj_is_sp, ly.ple_proj_scale2);
            if (ll_lora && !ll_lora->ple_proj.empty()) {
              apply_lora_rank(rk, ll_lora->ple_proj, rk.d_ple_gate, spec.ple_dim, M, rk.d_proj_tmp, spec.n_embd);
            }
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rk.stream>>>(
                rk.d_x, spec.n_embd, rk.d_proj_tmp, spec.n_embd, nullptr, 0,
                ly.d_ple_post_norm, ly.d_layer_scalar, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset);
          }
        }

        if (rk.d_tap_bf16 != nullptr && !tap_layer_ids.empty() &&
            (!is_prefill_chunk || prefill_tap_min_pos <= 0 || (prefix_before + M > prefill_tap_min_pos))) {
          const int num_taps = static_cast<int>(tap_layer_ids.size());
          const int tap_tot = M * spec.n_embd;
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
              k_tp2_pack_tap_bf16<<<(tap_tot + 255) / 256, 256, 0, rk.stream>>>(
                  rk.d_x, spec.n_embd, M, ts, num_taps, rk.d_tap_bf16);
            }
          }
        }
      }

      // 5. Final Output Norm + Vocabulary-Sharded LM Head
      if (!skip_lm_head && rk.vocab_count > 0) {
        const float* d_final_in = last_token_logits_only ? (rk.d_x + static_cast<size_t>(M - 1) * spec.n_embd) : rk.d_x;
        kern::gpu::k_rmsnorm_rows<<<logit_rows, 256, 0, rk.stream>>>(
            d_final_in, spec.n_embd, rk.d_output_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
            rk.d_x_norm, spec.n_embd);
        linear_rank(rk, rk.head_type, rk.d_output_head, rk.head_rb, rk.vocab_count, spec.n_embd,
                    rk.d_x_norm, spec.n_embd, logit_rows, rk.d_logits, rk.vocab_count,
                    false, false, rk.head_is_sp, rk.head_scale2);
        if (!rk.lora_output_head.empty()) {
          apply_lora_rank(rk, rk.lora_output_head, rk.d_x_norm, spec.n_embd, logit_rows, rk.d_logits, rk.vocab_count);
        }

        if (compute_top20_on_ranks || need_host_logits) {
          kern::gpu::launch_logit_softcap_and_topk20(
              rk.stream, rk.d_logits, logit_rows, rk.vocab_count,
              spec.final_logit_softcap, spec.output_multiplier,
              need_host_logits, rk.d_top20_s1_val, rk.d_top20_s1_idx,
              rk.d_top20_val, rk.d_top20_idx, rk.d_argmax,
              want_lse ? rk.d_top20_s1_lse : nullptr,
              want_lse ? rk.d_top20_lse : nullptr);
        }
        if (compute_top20_on_ranks) {
          const size_t k_cnt = static_cast<size_t>(logit_rows) * Top20Row::kK;
          AXD_TP2_CK(cudaMemcpyAsync(rk.h_top20_val_pin, rk.d_top20_val,
                                     k_cnt * sizeof(float), cudaMemcpyDeviceToHost, rk.stream));
          AXD_TP2_CK(cudaMemcpyAsync(rk.h_top20_idx_pin, rk.d_top20_idx,
                                     k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, rk.stream));
          if (want_lse) {
            AXD_TP2_CK(cudaMemcpyAsync(rk.h_top20_lse_pin, rk.d_top20_lse,
                                       static_cast<size_t>(logit_rows) * sizeof(float),
                                       cudaMemcpyDeviceToHost, rk.stream));
          }
        }
        if (need_host_logits && logits_out != nullptr) {
          AXD_TP2_CK(cudaMemcpy2DAsync(
              logits_out + rk.vocab_start,
              static_cast<size_t>(spec.n_vocab) * sizeof(float),
              rk.d_logits,
              static_cast<size_t>(rk.vocab_count) * sizeof(float),
              static_cast<size_t>(rk.vocab_count) * sizeof(float),
              static_cast<size_t>(logit_rows),
              cudaMemcpyDeviceToHost, rk.stream));
        }
      }
      AXD_TP2_CK(cudaStreamSynchronize(rk.stream));
    });

    // Cross-Rank Merge of Top-20 + Exact LogSumExp + Argmax:
    if (!skip_lm_head && compute_top20_on_ranks) {
      const RankCtx& r0 = ranks[0];
      const RankCtx& r1 = ranks[1];
      for (int m = 0; m < logit_rows; ++m) {
        const float* v0 = r0.h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK;
        const int32_t* i0 = r0.h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK;
        const float* v1 = r1.h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK;
        const int32_t* i1 = r1.h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK;

        Top20Row merged{};
        int p0 = 0, p1 = 0;
        for (int k = 0; k < Top20Row::kK; ++k) {
          const bool ok0 = (r0.vocab_count > 0) && (p0 < Top20Row::kK) && (i0[p0] >= 0) && (i0[p0] < r0.vocab_count);
          const bool ok1 = (r1.vocab_count > 0) && (p1 < Top20Row::kK) && (i1[p1] >= 0) && (i1[p1] < r1.vocab_count);
          if (ok0 && ok1) {
            const float val0 = v0[p0];
            const int32_t id0 = r0.vocab_start + i0[p0];
            const float val1 = v1[p1];
            const int32_t id1 = r1.vocab_start + i1[p1];
            if (val0 > val1 || (val0 == val1 && id0 < id1)) {
              merged.vals[k] = val0;
              merged.ids[k] = id0;
              ++p0;
            } else {
              merged.vals[k] = val1;
              merged.ids[k] = id1;
              ++p1;
            }
          } else if (ok0) {
            merged.vals[k] = v0[p0];
            merged.ids[k] = r0.vocab_start + i0[p0];
            ++p0;
          } else if (ok1) {
            merged.vals[k] = v1[p1];
            merged.ids[k] = r1.vocab_start + i1[p1];
            ++p1;
          } else {
            merged.vals[k] = -1e38f;
            merged.ids[k] = -1;
          }
        }
        if (want_lse) {
          if (r0.vocab_count > 0 && r1.vocab_count > 0) {
            const float l0 = r0.h_top20_lse_pin[m];
            const float l1 = r1.h_top20_lse_pin[m];
            const float mx = std::max(l0, l1);
            merged.lse = mx + std::log(std::exp(l0 - mx) + std::exp(l1 - mx));
          } else if (r0.vocab_count > 0) {
            merged.lse = r0.h_top20_lse_pin[m];
          } else {
            merged.lse = r1.h_top20_lse_pin[m];
          }
        }
        if (argmax_out != nullptr) {
          argmax_out[m] = (merged.ids[0] >= 0) ? merged.ids[0] : 0;
        }
        if (top20_out != nullptr) {
          top20_out[m] = merged;
        }
      }
    }
  }
};

HybridDenseEngine::Tp2Impl::Tp2Impl(const ref::RawDenseWeights& weights,
                                    const plan::SplitPlan& split_plan,
                                    const EngineConfig& cfg)
    : st(std::make_unique<State>(weights, split_plan, cfg)) {}

HybridDenseEngine::Tp2Impl::~Tp2Impl() = default;

void HybridDenseEngine::Tp2Impl::reset_kv() {
  if (st->use_paged_kv && st->kv_pool) {
    st->kv_pool->reset_all();
    std::fill(st->slot_max_seq_since_reset.begin(), st->slot_max_seq_since_reset.end(), 0);
    st->last_batched_entries.clear();
  }
  st->seq_len = 0;
  st->max_seq_since_reset = 0;
  st->last_tree_m = 0;
}

void HybridDenseEngine::Tp2Impl::truncate_kv(int new_seq_len) {
  if (st->use_paged_kv && st->kv_pool) {
    truncate_slot(0, new_seq_len);
    return;
  }
  st->seq_len = std::clamp(new_seq_len, 0, st->seq_len);
  st->last_tree_m = 0;
}

bool HybridDenseEngine::Tp2Impl::can_reuse_kv_prefix(int prefix_len) const {
  const int cur_seq = (st->use_paged_kv && st->kv_pool) ? st->kv_pool->slot_seq_len(0) : st->seq_len;
  const int max_since = (st->use_paged_kv && !st->slot_max_seq_since_reset.empty())
                            ? st->slot_max_seq_since_reset[0]
                            : st->max_seq_since_reset;
  if (prefix_len <= 0 || prefix_len > cur_seq || prefix_len >= st->cfg.max_context) return false;
  for (int l = 0; l < st->spec.n_layer; ++l) {
    const auto& ls = st->spec.layers[l];
    const auto& ly = st->ranks[0].layers[static_cast<size_t>(l)];
    if (!ly.use_swa_ring) continue;
    const int overwritten_end = std::max(0, max_since - ly.swa_ring_cap);
    const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
    if (overwritten_end > oldest_needed) return false;
  }
  return true;
}

int HybridDenseEngine::Tp2Impl::seq_len() const {
  return (st->use_paged_kv && st->kv_pool) ? st->kv_pool->slot_seq_len(0) : st->seq_len;
}
int HybridDenseEngine::Tp2Impl::device() const { return st->dev0; }
int HybridDenseEngine::Tp2Impl::peer_device() const { return st->dev1; }
bool HybridDenseEngine::Tp2Impl::p2p_active() const { return st->p2p_enabled; }
DualRankExecutor* HybridDenseEngine::Tp2Impl::executor() const { return st->exec.get(); }
bool HybridDenseEngine::Tp2Impl::uses_int8_kv() const { return st->kv_int8; }
vx::KvMode HybridDenseEngine::Tp2Impl::kv_mode() const { return st->kv_mode; }
int HybridDenseEngine::Tp2Impl::max_slots() const { return st->num_slots; }
bool HybridDenseEngine::Tp2Impl::uses_paged_kv() const { return st->use_paged_kv; }
const KvPagePool* HybridDenseEngine::Tp2Impl::kv_pool() const { return st->kv_pool.get(); }
KvPoolStats HybridDenseEngine::Tp2Impl::kv_pool_stats() const {
  return st->kv_pool ? st->kv_pool->stats() : KvPoolStats{};
}
const model::DenseModelSpec& HybridDenseEngine::Tp2Impl::spec() const { return st->spec; }
const plan::SplitPlan& HybridDenseEngine::Tp2Impl::split_plan() const { return st->plan; }
const EngineStats& HybridDenseEngine::Tp2Impl::stats() const { return st->stats; }

void HybridDenseEngine::Tp2Impl::release_slot(int slot_id) {
  if (!st->use_paged_kv || !st->kv_pool) {
    if (slot_id == 0) reset_kv();
    return;
  }
  if (slot_id < 0 || slot_id >= st->num_slots) return;
  st->kv_pool->release_slot(slot_id);
  st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
}

void HybridDenseEngine::Tp2Impl::truncate_slot(int slot_id, int new_seq_len) {
  if (!st->use_paged_kv || !st->kv_pool) {
    if (slot_id == 0) truncate_kv(new_seq_len);
    return;
  }
  if (slot_id < 0 || slot_id >= st->num_slots) return;
  st->kv_pool->truncate_slot(slot_id, new_seq_len);
}

int HybridDenseEngine::Tp2Impl::slot_seq_len(int slot_id) const {
  if (!st->use_paged_kv || !st->kv_pool) return (slot_id == 0) ? st->seq_len : 0;
  return st->kv_pool->slot_seq_len(slot_id);
}

bool HybridDenseEngine::Tp2Impl::fork_slot(int src_slot, int dst_slot) {
  if (!st->use_paged_kv || !st->kv_pool) return false;
  if (src_slot < 0 || src_slot >= st->num_slots || dst_slot < 0 || dst_slot >= st->num_slots || src_slot == dst_slot) {
    return false;
  }
  std::vector<KvPageCopyOp> cow_ops;
  if (!st->kv_pool->fork_slot(src_slot, dst_slot, &cow_ops)) return false;
  st->execute_cow_page_ops_both(cow_ops);
  st->sync_page_table_both_if_dirty();

  const int len = st->kv_pool->slot_seq_len(src_slot);
  st->slot_max_seq_since_reset[static_cast<size_t>(dst_slot)] = len;
  if (st->ranks[0].n_swa_kv_layers > 0 && len > 0 && st->uniform_swa_ring_cap > 0) {
    const int n_keep = std::min(len, st->max_swa_win);
    const int start_pos = len - n_keep;
    std::vector<int2> swa_pairs;
    swa_pairs.reserve(static_cast<size_t>(n_keep));
    for (int i = 0; i < n_keep; ++i) {
      const int r_idx = (start_pos + i) % st->uniform_swa_ring_cap;
      swa_pairs.push_back(make_int2(src_slot * st->uniform_swa_ring_cap + r_idx,
                                    dst_slot * st->uniform_swa_ring_cap + r_idx));
    }
    st->execute_kv_pair_copies_both(/*is_swa=*/true, swa_pairs);
  }
  return true;
}

void HybridDenseEngine::Tp2Impl::cache_slot_swa_snapshot(int slot_id) {
  if (!st->use_paged_kv || !st->kv_pool || st->ranks[0].n_swa_kv_layers <= 0 || st->num_swa_snaps <= 0) return;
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
  st->execute_kv_pair_copies_both(/*is_swa=*/true, pairs);
}

KvPrefixMatch HybridDenseEngine::Tp2Impl::match_and_bind_slot_prefix(int slot_id,
                                                                     std::span<const int32_t> prompt_tokens,
                                                                     std::span<const uint64_t> pos_mm_hashes,
                                                                     int max_match_cap) {
  if (!st->use_paged_kv || !st->kv_pool || slot_id < 0 || slot_id >= st->num_slots) return {};
  int eff_cap = max_match_cap;
  const int cur_len = st->kv_pool->slot_seq_len(slot_id);
  const int max_since = st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)];
  if (st->ranks[0].n_swa_kv_layers > 0 && cur_len > 0 && max_since > cur_len) {
    for (int l = 0; l < st->spec.n_layer; ++l) {
      const auto& ls = st->spec.layers[l];
      const auto& ly = st->ranks[0].layers[static_cast<size_t>(l)];
      if (!ly.use_swa_ring) continue;
      const int overwritten_end = std::max(0, max_since - ly.swa_ring_cap);
      if (overwritten_end > 0) {
        st->kv_pool->release_slot(slot_id);
        st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
        break;
      }
    }
  }
  KvPrefixMatch m = st->kv_pool->match_and_bind_prefix(slot_id, prompt_tokens, pos_mm_hashes, eff_cap);
  st->sync_page_table_both_if_dirty();
  if (!m.in_place_slot_hit) {
    st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = m.matched_tokens;
    if (m.swa_snapshot_idx >= 0 && st->ranks[0].n_swa_kv_layers > 0 && m.matched_tokens > 0) {
      const int n_keep = std::min(m.matched_tokens, st->max_swa_win);
      const int start_pos = m.matched_tokens - n_keep;
      const int snap_src_base = st->swa_snap_base + m.swa_snapshot_idx * st->swa_snap_cap + m.swa_snapshot_src_offset;
      std::vector<int2> pairs;
      pairs.reserve(static_cast<size_t>(n_keep));
      for (int i = 0; i < n_keep; ++i) {
        const int r_idx = (start_pos + i) % st->uniform_swa_ring_cap;
        pairs.push_back(make_int2(snap_src_base + i, slot_id * st->uniform_swa_ring_cap + r_idx));
      }
      st->execute_kv_pair_copies_both(/*is_swa=*/true, pairs);
    }
  }
  return m;
}

int32_t HybridDenseEngine::Tp2Impl::prefill_slot_chunk(int slot_id,
                                                       std::span<const int32_t> chunk_tokens,
                                                       bool compute_last_logits,
                                                       float* last_logits_out,
                                                       Top20Row* last_top20_out,
                                                       bool want_lse,
                                                       std::span<const MultimodalEmbedSpan> chunk_mm_spans,
                                                       std::span<const uint64_t> chunk_mm_hashes) {
  if (chunk_tokens.empty()) return 0;
  if (!st->use_paged_kv || !st->kv_pool) {
    if (slot_id != 0) vx::fail("TP2 prefill_slot_chunk: slot_id {} requires paged KV", slot_id);
    return prefill(chunk_tokens, last_logits_out, chunk_mm_spans, last_top20_out, want_lse);
  }
  if (slot_id < 0 || slot_id >= st->num_slots) vx::fail("TP2 prefill_slot_chunk: invalid slot {}", slot_id);

  const auto t0 = std::chrono::steady_clock::now();
  const int swa_safe_cap =
      (st->ranks[0].n_swa_kv_layers > 0 && st->uniform_swa_ring_cap > st->max_swa_win)
          ? std::min(st->max_batch, st->uniform_swa_ring_cap - st->max_swa_win)
          : st->max_batch;
  const size_t pf_cap = static_cast<size_t>(std::max(1, swa_safe_cap));
  validate_prefill_mm_spans(st->spec.family, st->spec.n_embd, chunk_tokens.size(), pf_cap, chunk_mm_spans);

  const int base_seq = st->kv_pool->slot_seq_len(slot_id);
  const int total_after = base_seq + static_cast<int>(chunk_tokens.size());
  if (total_after > st->cfg.max_context) {
    vx::fail("TP2 prefill_slot_chunk: slot {} seq {} + {} > max_context {}",
             slot_id, base_seq, chunk_tokens.size(), st->cfg.max_context);
  }

  std::vector<KvPageCopyOp> cow_ops;
  if (!st->kv_pool->ensure_capacity(slot_id, total_after, &cow_ops)) {
    vx::fail("TP2 prefill_slot_chunk: Paged KV pool exhausted on slot {}", slot_id);
  }
  st->execute_cow_page_ops_both(cow_ops);
  st->sync_page_table_both_if_dirty();

  int32_t next_tok = 0;
  std::vector<int32_t> pos;
  std::vector<int32_t> glob_slots;
  std::vector<int32_t> swa_slots;
  std::vector<MultimodalEmbedSpan> sub_mm;
  const size_t total = chunk_tokens.size();

  for (size_t off = 0; off < total; ) {
    const int cur_seq = st->kv_pool->slot_seq_len(slot_id);
    const size_t sub_sz = plan_prefill_chunk_size(
        st->spec.family, off, total, cur_seq, pf_cap, /*l2_adaptive=*/false, chunk_mm_spans);
    const int sub = static_cast<int>(sub_sz);
    const bool is_last = (off + sub_sz == total);
    const bool do_logits = is_last && compute_last_logits;

    pos.resize(static_cast<size_t>(sub));
    glob_slots.resize(static_cast<size_t>(sub));
    if (st->ranks[0].n_swa_kv_layers > 0) swa_slots.resize(static_cast<size_t>(sub));
    const int swa_base = slot_id * st->uniform_swa_ring_cap;
    for (int i = 0; i < sub; ++i) {
      const int lp = cur_seq + i;
      pos[static_cast<size_t>(i)] = lp;
      glob_slots[static_cast<size_t>(i)] = st->kv_pool->translate_logical_pos(slot_id, lp);
      if (st->ranks[0].n_swa_kv_layers > 0) {
        swa_slots[static_cast<size_t>(i)] = swa_base + (lp % st->uniform_swa_ring_cap);
      }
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
                     (st->ranks[0].n_swa_kv_layers > 0) ? swa_slots.data() : nullptr,
                     glob_slots.data(),
                     nullptr,
                     /*is_prefill_chunk=*/(sub > 16),
                     /*last_token_logits_only=*/true,
                     /*need_host_logits=*/(do_logits && last_logits_out != nullptr),
                     want_t20,
                     /*skip_lm_head=*/!do_logits,
                     sub_mm,
                     do_logits && want_lse,
                     /*paged_active=*/true,
                     /*paged_prefill_slot=*/slot_id,
                     nullptr, nullptr, -1,
                     do_logits ? &next_tok : nullptr,
                     do_logits ? last_logits_out : nullptr,
                     want_t20 ? last_top20_out : nullptr);

    if (st->on_prefill_tap_chunk && st->ranks[0].d_tap_bf16 != nullptr && !st->tap_layer_ids.empty()) {
      const int chunk_end = cur_seq + sub;
      if (st->prefill_tap_min_pos <= 0 || chunk_end > st->prefill_tap_min_pos) {
        const int skip_tok = std::max(0, st->prefill_tap_min_pos - cur_seq);
        const size_t tap_stride = st->tap_layer_ids.size() * static_cast<size_t>(st->spec.n_embd);
        st->on_prefill_tap_chunk(
            st->ranks[0].d_tap_bf16 + static_cast<size_t>(skip_tok) * tap_stride,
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

int32_t HybridDenseEngine::Tp2Impl::prefill_slot(int slot_id,
                                                 std::span<const int32_t> prompt_tokens,
                                                 float* last_logits_out,
                                                 std::span<const MultimodalEmbedSpan> mm_spans,
                                                 Top20Row* last_top20_out,
                                                 bool want_lse) {
  return prefill_slot_chunk(slot_id, prompt_tokens, true, last_logits_out, last_top20_out, want_lse, mm_spans, {});
}

int32_t HybridDenseEngine::Tp2Impl::prefill(std::span<const int32_t> prompt_tokens,
                                            float* last_logits_out,
                                            std::span<const MultimodalEmbedSpan> mm_spans,
                                            Top20Row* last_top20_out,
                                            bool want_lse) {
  if (prompt_tokens.empty()) vx::fail("TP2 prefill: empty prompt");
  if (st->use_paged_kv && st->kv_pool) {
    return prefill_slot_chunk(0, prompt_tokens, true, last_logits_out, last_top20_out, want_lse, mm_spans, {});
  }
  if (st->seq_len + static_cast<int>(prompt_tokens.size()) > st->cfg.max_context) {
    vx::fail("TP2 prefill: seq_len {} + {} > max_context {}", st->seq_len, prompt_tokens.size(), st->cfg.max_context);
  }
  const int swa_safe_cap =
      (st->ranks[0].n_swa_kv_layers > 0 && st->uniform_swa_ring_cap > st->max_swa_win)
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
                     /*is_prefill_chunk=*/(chunk > 16),
                     /*last_token_logits_only=*/true,
                     /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                     want_t20,
                     /*skip_lm_head=*/!is_last,
                     sub_mm,
                     is_last && want_lse,
                     /*paged_active=*/false, 0, nullptr, nullptr, -1,
                     is_last ? &next_tok : nullptr,
                     is_last ? last_logits_out : nullptr,
                     want_t20 ? last_top20_out : nullptr);

    if (st->on_prefill_tap_chunk && st->ranks[0].d_tap_bf16 != nullptr && !st->tap_layer_ids.empty()) {
      const int chunk_end = st->seq_len + chunk;
      if (st->prefill_tap_min_pos <= 0 || chunk_end > st->prefill_tap_min_pos) {
        const int skip_tok = std::max(0, st->prefill_tap_min_pos - st->seq_len);
        const size_t tap_stride = st->tap_layer_ids.size() * static_cast<size_t>(st->spec.n_embd);
        st->on_prefill_tap_chunk(
            st->ranks[0].d_tap_bf16 + static_cast<size_t>(skip_tok) * tap_stride,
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

int32_t HybridDenseEngine::Tp2Impl::decode_one(int32_t token_id, float* logits_out) {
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
    vx::fail("TP2 decode_one: seq_len {} exceeds max_context {}", st->seq_len + 1, st->cfg.max_context);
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

void HybridDenseEngine::Tp2Impl::evaluate_tree(const TreeWindow& tree,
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
    vx::fail("TP2 evaluate_tree: invalid tree size M={}", M);
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> depth(static_cast<size_t>(M), 0);
  std::vector<uint32_t> mask(static_cast<size_t>(M), 0);
  std::vector<int32_t> pos(static_cast<size_t>(M), 0);
  st->last_slots_swa.resize(static_cast<size_t>(M));
  st->last_slots_glob.resize(static_cast<size_t>(M));

  int swa_cap = 0;
  for (const auto& ly : st->ranks[0].layers) {
    if (ly.use_swa_ring) { swa_cap = ly.swa_ring_cap; break; }
  }

  for (int m = 0; m < M; ++m) {
    if (m == 0) {
      depth[0] = 0;
      mask[0] = 1u;
    } else {
      const int p = tree.parent[static_cast<size_t>(m)];
      if (p < 0 || p >= m) vx::fail("TP2 evaluate_tree: invalid parent[{}]={}", m, p);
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

void HybridDenseEngine::Tp2Impl::commit_tree_path(std::span<const int32_t> accepted_nodes) {
  if (st->use_paged_kv && st->kv_pool) {
    BatchedSlotCommit cm{0, accepted_nodes};
    if (!commit_batched_trees(std::span<const BatchedSlotCommit>(&cm, 1))) {
      vx::fail("TP2 commit_tree_path: Paged KV pool exhausted on slot 0");
    }
    return;
  }
  const int K = static_cast<int>(accepted_nodes.size());
  if (K <= 0) return;
  if (st->last_tree_m <= 0 || K > st->last_tree_m) vx::fail("TP2 commit_tree_path: invalid K={}", K);

  std::vector<int32_t> src_swa(static_cast<size_t>(K), 0);
  std::vector<int32_t> src_glob(static_cast<size_t>(K), 0);
  for (int i = 0; i < K; ++i) {
    const int n = accepted_nodes[static_cast<size_t>(i)];
    if (n < 0 || n >= st->last_tree_m) vx::fail("TP2 commit_tree_path: node {} out of bounds", n);
    src_swa[static_cast<size_t>(i)] = st->last_slots_swa[static_cast<size_t>(n)];
    src_glob[static_cast<size_t>(i)] = st->last_slots_glob[static_cast<size_t>(n)];
  }
  int swa_cap = 1;
  for (const auto& ly : st->ranks[0].layers) {
    if (ly.use_swa_ring) { swa_cap = ly.swa_ring_cap; break; }
  }
  const int seq_base = st->seq_len;
  st->exec->run_both([&](int r) {
    auto& rk = st->ranks[r];
    const int total_ly = rk.n_swa_kv_layers + rk.n_glob_kv_layers;
    if (total_ly <= 0) return;
    AXD_TP2_CK(cudaMemcpyAsync(rk.d_commit_src_swa, src_swa.data(), static_cast<size_t>(K) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rk.stream));
    AXD_TP2_CK(cudaMemcpyAsync(rk.d_commit_src_glob, src_glob.data(), static_cast<size_t>(K) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rk.stream));
    const dim3 grid(static_cast<unsigned>(( std::max(1, rk.max_kv_dim) + 255) / 256),
                    static_cast<unsigned>(total_ly));
    if (vx::is_nvfp4_kv(st->kv_mode)) {
      k_tp2_commit_kv_single_slot<2><<<grid, 256, 0, rk.stream>>>(
          rk.d_swa_kv_ptrs, rk.n_swa_kv_layers, swa_cap,
          rk.d_glob_kv_ptrs, rk.n_glob_kv_layers,
          rk.d_commit_src_swa, rk.d_commit_src_glob, seq_base, K);
    } else if (st->kv_int8) {
      k_tp2_commit_kv_single_slot<1><<<grid, 256, 0, rk.stream>>>(
          rk.d_swa_kv_ptrs, rk.n_swa_kv_layers, swa_cap,
          rk.d_glob_kv_ptrs, rk.n_glob_kv_layers,
          rk.d_commit_src_swa, rk.d_commit_src_glob, seq_base, K);
    } else {
      k_tp2_commit_kv_single_slot<0><<<grid, 256, 0, rk.stream>>>(
          rk.d_swa_kv_ptrs, rk.n_swa_kv_layers, swa_cap,
          rk.d_glob_kv_ptrs, rk.n_glob_kv_layers,
          rk.d_commit_src_swa, rk.d_commit_src_glob, seq_base, K);
    }
    AXD_TP2_CK(cudaStreamSynchronize(rk.stream));
  });

  st->seq_len += K;
  st->max_seq_since_reset = std::max(st->max_seq_since_reset, st->seq_len);
  st->last_tree_m = 0;
  st->stats.decode_tokens += static_cast<uint64_t>(K);
}

void HybridDenseEngine::Tp2Impl::evaluate_batched_trees(std::span<const BatchedSlotTree> slot_trees,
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
    vx::fail("TP2 evaluate_batched_trees requires paged KV");
  }

  const auto t0 = std::chrono::steady_clock::now();
  st->sync_page_table_both_if_dirty();

  int M_total = 0;
  for (const auto& st_in : slot_trees) {
    const int mb = static_cast<int>(st_in.tree.tokens.size());
    if (st_in.slot_id < 0 || st_in.slot_id >= st->num_slots) vx::fail("TP2 evaluate_batched_trees: invalid slot");
    if (mb <= 0 || static_cast<int>(st_in.tree.parent.size()) != mb) vx::fail("TP2 evaluate_batched_trees: bad tree");
    M_total += mb;
  }
  if (M_total <= 0 || M_total > kMaxSpecWindow) {
    vx::fail("TP2 evaluate_batched_trees: M_total={} out of [1, {}]", M_total, kMaxSpecWindow);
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
        if (p < 0 || p >= i) vx::fail("TP2 evaluate_batched_trees: invalid parent");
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
                   (st->ranks[0].n_swa_kv_layers > 0) ? st->last_slots_swa.data() : nullptr,
                   st->last_slots_glob.data(),
                   flat_mask.data(),
                   false, false, logits_out != nullptr, top20_out != nullptr, false, {}, want_lse,
                   /*paged_active=*/true, 0, flat_req_slots.data(), h_prefix_lens, max_active_prefix,
                   argmax_out, logits_out, top20_out);

  const auto t1 = std::chrono::steady_clock::now();
  st->stats.decode_steps += 1;
  st->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool HybridDenseEngine::Tp2Impl::commit_batched_trees(std::span<const BatchedSlotCommit> commits) {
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
          "TP2 commit_batched_trees", plan)) {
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
      vx::fail("TP2 commit_batched_trees: unexpected KV pool exhaustion after atomic pre-flight on slot {}",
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
      if (st->ranks[0].n_swa_kv_layers > 0) {
        swa_pairs.push_back(make_int2(st->last_slots_swa[static_cast<size_t>(g)],
                                      swa_base + (lp % st->uniform_swa_ring_cap)));
      }
    }
    st->kv_pool->commit_tokens(item.slot_id, acc_toks);
    st->slot_max_seq_since_reset[static_cast<size_t>(item.slot_id)] =
        std::max(st->slot_max_seq_since_reset[static_cast<size_t>(item.slot_id)], old_len + K);
    total_accepted += static_cast<uint64_t>(K);
  }

  st->execute_cow_page_ops_both(all_cow_ops);
  st->execute_kv_pair_copies_both(/*is_swa=*/false, glob_pairs);
  if (st->ranks[0].n_swa_kv_layers > 0) {
    st->execute_kv_pair_copies_both(/*is_swa=*/true, swa_pairs);
  }
  st->stats.decode_tokens += total_accepted;
  return true;
}

std::vector<float> HybridDenseEngine::Tp2Impl::extract_embeddings(std::span<const int32_t> tokens,
                                                                  EmbeddingPoolMode pool_mode,
                                                                  bool l2_normalize,
                                                                  int slot_id) {
  if (tokens.empty()) vx::fail("TP2 extract_embeddings: empty tokens");
  if (static_cast<int>(tokens.size()) > st->cfg.max_context) {
    vx::fail("TP2 extract_embeddings: len {} > max_context {}", tokens.size(), st->cfg.max_context);
  }
  if (st->use_paged_kv && st->kv_pool) release_slot(slot_id);
  else reset_kv();

  if (st->use_paged_kv && st->kv_pool) {
    std::vector<KvPageCopyOp> cow_ops;
    if (!st->kv_pool->ensure_capacity(slot_id, static_cast<int>(tokens.size()), &cow_ops)) {
      vx::fail("TP2 extract_embeddings: Paged KV pool exhausted");
    }
    st->execute_cow_page_ops_both(cow_ops);
    st->sync_page_table_both_if_dirty();
  }

  const int swa_safe_cap =
      (st->ranks[0].n_swa_kv_layers > 0 && st->uniform_swa_ring_cap > st->max_swa_win)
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
      if (st->ranks[0].n_swa_kv_layers > 0) swa_slots.resize(static_cast<size_t>(sub));
      const int swa_base = slot_id * st->uniform_swa_ring_cap;
      for (int i = 0; i < sub; ++i) {
        const int lp = cur_seq + i;
        pos[static_cast<size_t>(i)] = lp;
        glob_slots[static_cast<size_t>(i)] = st->kv_pool->translate_logical_pos(slot_id, lp);
        if (st->ranks[0].n_swa_kv_layers > 0) {
          swa_slots[static_cast<size_t>(i)] = swa_base + (lp % st->uniform_swa_ring_cap);
        }
      }
      p_glob = glob_slots.data();
      p_swa = (st->ranks[0].n_swa_kv_layers > 0) ? swa_slots.data() : nullptr;
    } else {
      for (int i = 0; i < sub; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;
    }

    st->forward_body(tokens.data() + off, sub, cur_seq,
                     pos.data(), p_swa, p_glob, nullptr,
                     sub > 16, true, false, false, /*skip_lm_head=*/true, {}, false,
                     st->use_paged_kv, slot_id, nullptr, nullptr, -1,
                     nullptr, nullptr, nullptr);

    // Rank 0 holds the exact AllReduced `d_x` after the final layer!
    auto& r0 = st->ranks[0];
    AXD_TP2_CK(cudaSetDevice(r0.dev));
    if (pool_mode == EmbeddingPoolMode::Mean) {
      kern::gpu::k_rmsnorm_rows<<<sub, 256, 0, r0.stream>>>(
          r0.d_x, D, r0.d_output_norm, D, st->spec.rms_eps, st->spec.norm_add_unit_offset,
          r0.d_x_norm, D);
      host_normed.resize(static_cast<size_t>(sub) * static_cast<size_t>(D));
      AXD_TP2_CK(cudaMemcpyAsync(host_normed.data(), r0.d_x_norm,
                                 host_normed.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost, r0.stream));
      AXD_TP2_CK(cudaStreamSynchronize(r0.stream));
      for (int r = 0; r < sub; ++r) {
        const float* row = host_normed.data() + static_cast<size_t>(r) * D;
        for (int d = 0; d < D; ++d) accum[static_cast<size_t>(d)] += static_cast<double>(row[d]);
      }
    } else if (is_last) {
      const float* d_last = r0.d_x + static_cast<size_t>(sub - 1) * static_cast<size_t>(D);
      kern::gpu::k_rmsnorm_rows<<<1, 256, 0, r0.stream>>>(
          d_last, D, r0.d_output_norm, D, st->spec.rms_eps, st->spec.norm_add_unit_offset,
          r0.d_x_norm, D);
      host_normed.resize(static_cast<size_t>(D));
      AXD_TP2_CK(cudaMemcpyAsync(host_normed.data(), r0.d_x_norm,
                                 static_cast<size_t>(D) * sizeof(float),
                                 cudaMemcpyDeviceToHost, r0.stream));
      AXD_TP2_CK(cudaStreamSynchronize(r0.stream));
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

void HybridDenseEngine::Tp2Impl::configure_target_taps(std::span<const int32_t> layer_ids,
                                                       PrefillTapCallback on_prefill_chunk,
                                                       int min_prefill_tap_pos) {
  st->on_prefill_tap_chunk = std::move(on_prefill_chunk);
  st->prefill_tap_min_pos = std::max(0, min_prefill_tap_pos);
  st->tap_layer_ids.assign(layer_ids.begin(), layer_ids.end());
  if (st->tap_layer_ids.empty()) return;
  for (int32_t lid : st->tap_layer_ids) {
    if (lid < 0 || lid >= st->spec.n_layer) vx::fail("TP2 configure_target_taps: invalid layer {}", lid);
  }
  const size_t need_bytes = static_cast<size_t>(st->max_batch) *
                            st->tap_layer_ids.size() *
                            static_cast<size_t>(st->spec.n_embd) * sizeof(uint16_t);
  st->exec->run_both([&](int r) {
    auto& rk = st->ranks[r];
    if (need_bytes > rk.d_tap_alloc_bytes) {
      if (rk.d_tap_bf16) AXD_TP2_CK(cudaFree(rk.d_tap_bf16));
      AXD_TP2_CK(cudaMalloc(&rk.d_tap_bf16, need_bytes));
      rk.d_tap_alloc_bytes = need_bytes;
    }
  });
}

const uint16_t* HybridDenseEngine::Tp2Impl::tap_buffer_bf16() const {
  return st->ranks[0].d_tap_bf16;
}

const uint16_t* HybridDenseEngine::Tp2Impl::tap_buffer_bf16_rank(int rank) const {
  return st->ranks[rank & 1].d_tap_bf16;
}

int HybridDenseEngine::Tp2Impl::tap_concat_dim() const {
  return static_cast<int>(st->tap_layer_ids.size()) * st->spec.n_embd;
}

SharedHeadView HybridDenseEngine::Tp2Impl::shared_output_head() const {
  std::lock_guard<std::mutex> lk(st->lazy_head_mu);
  if (!st->d_full_head_rank0 && !st->h_full_head_raw.empty()) {
    AXD_TP2_CK(cudaSetDevice(st->dev0));
    st->d_full_head_rank0 = tp2_upload_sp_matrix(
        st->full_head_type, st->h_full_head_raw.data(),
        st->spec.n_vocab, st->full_head_rb, st->spec.n_embd, st->full_head_is_sp);
  }
  SharedHeadView v;
  v.d_weight = st->d_full_head_rank0;
  v.type = st->full_head_type;
  v.row_bytes = st->full_head_rb;
  v.n_vocab = st->spec.n_vocab;
  v.n_embd = st->spec.n_embd;
  v.fitq_sp = st->full_head_is_sp;
  v.scale2 = st->full_head_scale2;
  return v;
}

SharedHeadView HybridDenseEngine::Tp2Impl::shared_output_head_shard(int rank) const {
  const auto& rk = st->ranks[rank & 1];
  SharedHeadView v;
  v.d_weight = rk.d_output_head;
  v.type = rk.head_type;
  v.row_bytes = rk.head_rb;
  v.n_vocab = rk.vocab_count;
  v.n_embd = st->spec.n_embd;
  v.fitq_sp = rk.head_is_sp;
  v.scale2 = rk.head_scale2;
  return v;
}

SharedHeadView HybridDenseEngine::Tp2Impl::shared_token_embedding() const {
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

void HybridDenseEngine::Tp2Impl::dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const {
  if (token_id < 0 || token_id >= st->spec.n_vocab) {
    vx::fail("TP2 dequant_token_embedding: token_id {} out of [0, {})", token_id, st->spec.n_vocab);
  }
  vx::quant::dequant_row_scaled(st->embd_type,
                                st->h_token_embd.data() + static_cast<size_t>(token_id) * st->embd_rb,
                                st->spec.n_embd, st->embd_scale2, out_f32);
  if (scale != 1.0f) {
    for (int i = 0; i < st->spec.n_embd; ++i) out_f32[i] *= scale;
  }
}

}  // namespace axd::engine
