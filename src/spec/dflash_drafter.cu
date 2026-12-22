#include "spec/dflash_drafter.h"
#include "spec/dflash_act_state.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "core/error.h"
#include "kern/fitq_sp.cuh"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace axd::spec {

namespace {

#define AXD_DF_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("DFlash CUDA error at {}:{}: {} ({})", __FILE__, __LINE__,                        \
               cudaGetErrorString(err__), static_cast<int>(err__));                              \
    }                                                                                            \
  } while (0)

constexpr int kIngestChunk = 2048;
constexpr int kTopKChunks = 128;  // 128 * 256 * 16 = supports up to 524,288 vocab in <= 16 reg/thread!
constexpr int kMaxSelTopK = 32;

void* df_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_DF_CK(cudaMalloc(&p, nbytes + 64));
  AXD_DF_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* df_upload_f32_tensor(const vx::gguf::ModelFiles& mf, std::string_view name, int expected_len) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("DFlash GGUF missing required float tensor '{}'", name);
  if (static_cast<int>(ti->n_elems) != expected_len) {
    vx::fail("DFlash tensor '{}' elems {} != expected {}", name, ti->n_elems, expected_len);
  }
  std::vector<float> host(static_cast<size_t>(expected_len));
  const int ncols = static_cast<int>(ti->shape[0]);
  const int nrows = static_cast<int>(expected_len / std::max(1, ncols));
  const size_t rb = vx::quant::row_bytes(ti->type, ncols);
  const uint8_t* src = mf.tensor_data(*ti);
  for (int r = 0; r < nrows; ++r) {
    vx::quant::dequant_row(ti->type, src + static_cast<size_t>(r) * rb, ncols,
                           host.data() + static_cast<size_t>(r) * ncols);
  }
  float* d = nullptr;
  AXD_DF_CK(cudaMalloc(&d, static_cast<size_t>(expected_len) * sizeof(float)));
  AXD_DF_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected_len) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

struct DeviceWeight2D {
  uint8_t* d_ptr = nullptr;
  uint32_t type = 0;
  size_t row_bytes = 0;
  int nrows = 0;
  int ncols = 0;
  bool fitq_sp = false;
  bool split_q8_256 = false;
  float scale2 = 1.0f;
  float scale2_seg1 = 1.0f;
  float scale2_seg2 = 1.0f;
};

inline constexpr bool df_is_vtq(uint32_t t) {
  return df_type_is_vtq(t);
}

inline constexpr bool df_is_trellis128(uint32_t t) {
  return df_type_is_trellis128(t);
}

inline constexpr bool df_needs_f16_act(uint32_t t) {
  return df_type_needs_raw_f16(t);
}

inline constexpr bool df_is_nvfp4_sp(const DeviceWeight2D& w) {
  return vx::quant::nvfp4::is_nvfp4(static_cast<int>(w.type)) && w.fitq_sp;
}

float df_load_scale2(const vx::gguf::ModelFiles& mf, std::string_view name) {
  const std::string key = std::string(name) + ".scale2";
  const auto* ti = mf.tensor(key);
  if (!ti || ti->n_elems == 0) return 1.0f;
  float v = 1.0f;
  vx::quant::dequant_row(ti->type, mf.tensor_data(*ti), 1, &v);
  return (std::isfinite(v) && v != 0.0f) ? v : 1.0f;
}

DeviceWeight2D df_upload_2d_tensor(const vx::gguf::ModelFiles& mf,
                                   std::string_view name,
                                   int expected_rows,
                                   int expected_cols,
                                   bool allow_fitq_sp = true,
                                   bool allow_split_q8_256 = false) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("DFlash GGUF missing required weight tensor '{}'", name);
  if (ti->shape.size() != 2 ||
      static_cast<int>(ti->shape[0]) != expected_cols ||
      static_cast<int>(ti->shape[1]) != expected_rows) {
    vx::fail("DFlash tensor '{}' shape mismatch (expected [{}, {}])", name, expected_cols, expected_rows);
  }
  DeviceWeight2D w;
  w.type = ti->type;
  w.nrows = expected_rows;
  w.ncols = expected_cols;
  w.row_bytes = vx::quant::row_bytes(w.type, w.ncols);
  w.scale2 = df_load_scale2(mf, name);
  const size_t total_b = static_cast<size_t>(w.nrows) * w.row_bytes;
  w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  const uint8_t* src = mf.tensor_data(*ti);

  if (allow_fitq_sp && vx::quant::fitq::is_fitq(static_cast<int>(w.type)) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> sp_buf(total_b);
    kern::fitq_sp::pack_fitq_matrix_sp(w.type, src, w.row_bytes, sp_buf.data(), w.nrows, w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_fitq_sp && df_is_vtq(w.type) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> qp_buf(total_b);
    kern::vtq_gpu::pack_vtq_qp(w.type, src, w.nrows, w.row_bytes, qp_buf.data(), w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, qp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_fitq_sp && vx::quant::nvfp4::is_nvfp4(static_cast<int>(w.type)) && (w.ncols % 64 == 0)) {
    std::vector<uint8_t> sp_buf(total_b);
    kern::nvfp4_gpu::pack_nvfp4_sp(src, w.nrows, w.row_bytes, sp_buf.data(), w.ncols / 64);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_split_q8_256 &&
             w.type == static_cast<uint32_t>(vx::GgmlType::Q8_0) &&
             w.ncols == 256 &&
             w.row_bytes == 272) {
    // Repack each 272-byte Q8_0 row (8 x [2B fp16 scale + 32B int8]) in-place into 16B-aligned
    // [256B int8 qs][16B 8x fp16 scales] (`0` extra VRAM, 64-bit coalesced warp reads in CandidateSelector!).
    std::vector<uint8_t> q8_buf(total_b);
    for (int r = 0; r < w.nrows; ++r) {
      const uint8_t* srow = src + static_cast<size_t>(r) * 272;
      uint8_t* drow = q8_buf.data() + static_cast<size_t>(r) * 272;
      uint8_t* dst_qs = drow;
      uint8_t* dst_d = drow + 256;
      for (int b = 0; b < 8; ++b) {
        const uint8_t* sb = srow + static_cast<size_t>(b) * 34;
        std::memcpy(dst_d + static_cast<size_t>(b) * 2, sb, 2);
        std::memcpy(dst_qs + static_cast<size_t>(b) * 32, sb + 2, 32);
      }
    }
    AXD_DF_CK(cudaMemcpy(w.d_ptr, q8_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.split_q8_256 = true;
  } else {
    AXD_DF_CK(cudaMemcpy(w.d_ptr, src, total_b, cudaMemcpyHostToDevice));
  }
  return w;
}

bool df_try_upload_concat2_fitq_sp(const vx::gguf::ModelFiles& mf,
                                   std::string_view name0, int rows0,
                                   std::string_view name1, int rows1,
                                   int ncols,
                                   DeviceWeight2D& out_w) {
  const auto* t0 = mf.tensor(name0);
  const auto* t1 = mf.tensor(name1);
  if (!t0 || !t1) return false;
  const bool is_nvfp4 = vx::quant::nvfp4::is_nvfp4(static_cast<int>(t0->type));
  if (t0->type != t1->type) return false;
  if (is_nvfp4) {
    if ((ncols % 64) != 0) return false;
  } else if (!df_is_trellis128(t0->type) || (ncols % 128 != 0)) {
    return false;
  }
  if (t0->shape.size() != 2 || t1->shape.size() != 2 ||
      static_cast<int>(t0->shape[0]) != ncols || static_cast<int>(t0->shape[1]) != rows0 ||
      static_cast<int>(t1->shape[0]) != ncols || static_cast<int>(t1->shape[1]) != rows1) {
    return false;
  }
  out_w.type = t0->type;
  out_w.nrows = rows0 + rows1;
  out_w.ncols = ncols;
  out_w.row_bytes = vx::quant::row_bytes(out_w.type, ncols);
  out_w.fitq_sp = true;
  out_w.scale2 = df_load_scale2(mf, name0);
  out_w.scale2_seg1 = df_load_scale2(mf, name1);
  const size_t total_b = static_cast<size_t>(out_w.nrows) * out_w.row_bytes;
  std::vector<uint8_t> sp_buf(total_b);
  const std::array<std::pair<const uint8_t*, int>, 2> segs = {{
      {mf.tensor_data(*t0), rows0},
      {mf.tensor_data(*t1), rows1},
  }};
  if (is_nvfp4) {
    kern::nvfp4_gpu::pack_nvfp4_concat_sp(segs, out_w.row_bytes, sp_buf.data(), ncols / 64);
  } else if (df_is_vtq(out_w.type)) {
    kern::vtq_gpu::pack_vtq_concat_qp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  } else {
    kern::fitq_sp::pack_fitq_concat_sp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  }
  out_w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  AXD_DF_CK(cudaMemcpy(out_w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
  return true;
}

bool df_try_upload_concat3_fitq_sp(const vx::gguf::ModelFiles& mf,
                                   std::string_view name0, int rows0,
                                   std::string_view name1, int rows1,
                                   std::string_view name2, int rows2,
                                   int ncols,
                                   DeviceWeight2D& out_w) {
  // Require `(rows0 + rows1) % 8 == 0` so `[0 .. rows0 + rows1)` is an exact prefix of 8-row super-tiles
  // (allowing `ingest_chunk_internal` to execute `[wk; wv]` directly on the first `rows0 + rows1` rows!).
  if (((rows0 + rows1) & 7) != 0) return false;
  const auto* t0 = mf.tensor(name0);
  const auto* t1 = mf.tensor(name1);
  const auto* t2 = mf.tensor(name2);
  if (!t0 || !t1 || !t2) return false;
  const bool is_nvfp4 = vx::quant::nvfp4::is_nvfp4(static_cast<int>(t0->type));
  if (t0->type != t1->type || t0->type != t2->type) return false;
  if (is_nvfp4) {
    if ((ncols % 64) != 0) return false;
  } else if (!df_is_trellis128(t0->type) || (ncols % 128 != 0)) {
    return false;
  }
  if (t0->shape.size() != 2 || t1->shape.size() != 2 || t2->shape.size() != 2 ||
      static_cast<int>(t0->shape[0]) != ncols || static_cast<int>(t0->shape[1]) != rows0 ||
      static_cast<int>(t1->shape[0]) != ncols || static_cast<int>(t1->shape[1]) != rows1 ||
      static_cast<int>(t2->shape[0]) != ncols || static_cast<int>(t2->shape[1]) != rows2) {
    return false;
  }
  out_w.type = t0->type;
  out_w.nrows = rows0 + rows1 + rows2;
  out_w.ncols = ncols;
  out_w.row_bytes = vx::quant::row_bytes(out_w.type, ncols);
  out_w.fitq_sp = true;
  out_w.scale2 = df_load_scale2(mf, name0);
  out_w.scale2_seg1 = df_load_scale2(mf, name1);
  out_w.scale2_seg2 = df_load_scale2(mf, name2);
  const size_t total_b = static_cast<size_t>(out_w.nrows) * out_w.row_bytes;
  std::vector<uint8_t> sp_buf(total_b);
  const std::array<std::pair<const uint8_t*, int>, 3> segs = {{
      {mf.tensor_data(*t0), rows0},
      {mf.tensor_data(*t1), rows1},
      {mf.tensor_data(*t2), rows2},
  }};
  if (is_nvfp4) {
    kern::nvfp4_gpu::pack_nvfp4_concat_sp(segs, out_w.row_bytes, sp_buf.data(), ncols / 64);
  } else if (df_is_vtq(out_w.type)) {
    kern::vtq_gpu::pack_vtq_concat_qp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  } else {
    kern::fitq_sp::pack_fitq_concat_sp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  }
  out_w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  AXD_DF_CK(cudaMemcpy(out_w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
  return true;
}

DFlashSpec parse_dflash_spec(const vx::gguf::ModelFiles& mf) {
  DFlashSpec s;
  auto u32_or = [&](std::string_view k, int def) -> int {
    const auto* v = mf.kv(k);
    return v ? static_cast<int>(v->as_int()) : def;
  };
  auto f32_or = [&](std::string_view k, float def) -> float {
    const auto* v = mf.kv(k);
    return v ? static_cast<float>(v->as_float()) : def;
  };

  if (const auto* nm = mf.kv("general.name")) s.name = nm->s;
  s.n_layer = u32_or("dflash.block_count", 5);
  s.n_embd = u32_or("dflash.embedding_length", 6656);
  s.n_ff = u32_or("dflash.feed_forward_length", 19968);
  s.n_head = u32_or("dflash.attention.head_count", 32);
  s.n_head_kv = u32_or("dflash.attention.head_count_kv", 8);
  s.head_dim = u32_or("dflash.attention.key_length", s.n_embd / std::max(1, s.n_head));
  s.block_size = std::clamp(u32_or("dflash.block_size", 16), 2, engine::kMaxSpecWindow);
  s.mask_token_id = static_cast<int32_t>(u32_or("dflash.mask_token_id", 4));
  s.rms_eps = f32_or("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
  s.rope_base = f32_or("dflash.rope.freq_base", 1000000.0f);
  s.sliding_window = u32_or("dflash.attention.sliding_window", 2048);
  s.final_logit_softcap = f32_or("dflash.final_logit_softcapping", 0.0f);
  s.input_embedding_scale = f32_or("dflash.input_embedding_scale", 0.0f);
  s.output_multiplier = f32_or("dflash.output_multiplier", 1.0f);

  s.conv_kernel_size = u32_or("dflash.conv_kernel_size", 0);
  s.conv_group_size = u32_or("dflash.conv_group_size", 0);
  s.selector_rank = u32_or("dflash.selector_rank", 0);
  s.selector_top_k = u32_or("dflash.selector_top_k", 0);
  s.is_dflash2 = (s.conv_kernel_size > 0 && s.conv_group_size > 0) ||
                 (s.selector_rank > 0 && s.selector_top_k > 0) ||
                 (mf.tensor("selector_hidden.weight") != nullptr);

  const auto* tids = mf.kv("dflash.target_layer_ids");
  if (!tids || tids->ints.empty()) vx::fail("DFlash GGUF missing 'dflash.target_layer_ids'");
  for (int64_t id : tids->ints) s.target_layer_ids.push_back(static_cast<int32_t>(id));

  s.layer_is_sliding.assign(static_cast<size_t>(s.n_layer), false);
  if (const auto* lt = mf.kv("dflash.layer_types"); lt && !lt->strings.empty()) {
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < lt->strings.size(); ++l) {
      s.layer_is_sliding[static_cast<size_t>(l)] = (lt->strings[static_cast<size_t>(l)] == "sliding_attention");
    }
  }

  const auto* causal_kv = mf.kv("dflash.attention.causal");
  s.layer_is_causal.resize(static_cast<size_t>(s.n_layer));
  for (int l = 0; l < s.n_layer; ++l) {
    if (causal_kv) {
      s.layer_is_causal[static_cast<size_t>(l)] = (causal_kv->as_int() != 0);
    } else {
      s.layer_is_causal[static_cast<size_t>(l)] = s.layer_is_sliding[static_cast<size_t>(l)];
    }
  }
  return s;
}

static __global__ void __launch_bounds__(256) k_unpack_bf16_taps(
    const uint16_t* __restrict__ src_bf16,
    const int32_t* __restrict__ row_indices,
    int row_offset, int count, int D,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16 = nullptr) {
  const int total = count * D;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / D;
    const int c = idx - r * D;
    const int src_row = row_indices ? row_indices[r] : (row_offset + r);
    const uint32_t bits = static_cast<uint32_t>(src_bf16[static_cast<size_t>(src_row) * D + c]) << 16;
    const float v = __uint_as_float(bits);
    if (dst_f32) dst_f32[idx] = v;
    if (dst_f16) dst_f16[idx] = __float2half_rn(v);
  }
}

static __global__ void __launch_bounds__(256) k_fill_mask_embeddings(
    const float* __restrict__ d_mask_embd, int n_embd, int num_mask_rows,
    float* __restrict__ d_x_after_root) {
  const int total = num_mask_rows * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    d_x_after_root[idx] = d_mask_embd[idx % n_embd];
  }
}

static __global__ void __launch_bounds__(256) k_scatter_roots_and_fill_masks(
    const float* __restrict__ d_roots_in,
    const float* __restrict__ d_mask_embd,
    const int32_t* __restrict__ row_root_idx,
    int M_tot, int n_embd,
    float* __restrict__ d_x_out) {
  const int total = M_tot * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / n_embd;
    const int c = idx - r * n_embd;
    const int ri = row_root_idx[r];
    d_x_out[idx] = (ri >= 0) ? d_roots_in[static_cast<size_t>(ri) * n_embd + c] : d_mask_embd[c];
  }
}

static __global__ void __launch_bounds__(256) k_gather_rows_f32(
    const float* __restrict__ d_src,
    const int32_t* __restrict__ row_map,
    int n_rows, int n_cols,
    float* __restrict__ d_dst) {
  const int total = n_rows * n_cols;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / n_cols;
    const int c = idx - r * n_cols;
    const int sr = row_map[r];
    d_dst[idx] = d_src[static_cast<size_t>(sr) * n_cols + c];
  }
}

// Exact `GroupedDynamicCausalConv` (`_grouped_dynamic_convolve`, out-of-place `x_in -> x_out`):
static __global__ void __launch_bounds__(256) k_grouped_dynamic_causal_conv(
    const float* __restrict__ x_in,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    int q_len, int H, int kernel_size, int group_size, int stage,
    float* __restrict__ x_out,
    __half* __restrict__ x_out_f16 = nullptr,
    const int32_t* __restrict__ row_seg_start = nullptr) {
  const int total = q_len * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int t = idx / H;
  const int c = idx - t * H;
  const int groups = H / group_size;
  const int g = c / group_size;
  const int seg0 = row_seg_start ? row_seg_start[t] : 0;
  const int local_t = t - seg0;

  float acc = 0.0f;
  const int lim = (kernel_size < (local_t + 1)) ? kernel_size : (local_t + 1);
  for (int off = 0; off < lim; ++off) {
    const float val = x_in[static_cast<size_t>(t - off) * H + c];
    const float bk = base_kernel[static_cast<size_t>(stage * kernel_size + off) * H + c];
    const float dk = dynamic[static_cast<size_t>((t * 2 + stage) * kernel_size + off) * groups + g];
    acc = __fmaf_rn(bk + dk, val, acc);
  }
  if (x_out) x_out[idx] = acc;
  if (x_out_f16) x_out_f16[idx] = __float2half_rn(acc);
}

// Two-stage exact Top-K (`top_k <= 32`) + Full-Vocab Log-Sum-Exp (`stage1_lse -> out_row_mass = Z_topK / Z_full`)
// over `[n_draft, n_vocab]` logits in VRAM: fuses `output_multiplier` + `final_logit_softcap` directly in registers
// so `d_logits` is read ONCE (eliminating a separate 31+ MB read/write pass on Gemma 4 262K vocab)!
static __global__ void __launch_bounds__(256) k_topk_stage1(
    float* __restrict__ logits, int n_vocab, int top_k,
    float output_multiplier, float softcap, bool write_scaled_logits,
    float* __restrict__ stage1_val, int32_t* __restrict__ stage1_idx,
    float* __restrict__ stage1_lse) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int chunk_id = static_cast<int>(blockIdx.x);
  const int pos = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(pos) * n_vocab;
  const bool do_scale = (output_multiplier != 1.0f);
  const bool do_cap = (softcap > 0.0f);
  const float inv_cap = do_cap ? (1.0f / softcap) : 0.0f;
  const bool do_store = write_scaled_logits && (do_scale || do_cap);
  float my_v[16];
  int32_t my_i[16];
  float loc_max = -1e38f;
  const int stride = kTopKChunks * 256;
  const int i_base = chunk_id * 256 + tid;
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int i = i_base + s * stride;
    if (i < n_vocab) {
      float v = row[i];
      if (do_scale) v *= output_multiplier;
      if (do_cap) v = softcap * kern::gpu::fast_tanhf(v * inv_cap);
      if (do_store) row[i] = v;
      my_v[s] = v;
      my_i[s] = i;
      if (v > loc_max) loc_max = v;
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
  }

  // Compute chunk-level log-sum-exp from the registers we just loaded (`0` extra HBM2 reads!):
  float wmax = loc_max;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, mask));
  if (lane == 0) s_val[warp] = wmax;
  __syncthreads();
  if (warp == 0) {
    float gmax = (lane < 8) ? s_val[lane] : -1e38f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, mask));
    if (lane == 0) s_val[0] = gmax;
  }
  __syncthreads();
  const float cmax = s_val[0];
  float esum = 0.0f;
  if (cmax > -1e30f) {
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (my_i[s] != 0x7FFFFFFF) esum += __expf(my_v[s] - cmax);
    }
  }
  esum = kern::gpu::warp_reduce_sum(esum);
  if (lane == 0) s_val[warp] = esum;
  __syncthreads();
  if (warp == 0) {
    float tot_e = (lane < 8) ? s_val[lane] : 0.0f;
    tot_e = kern::gpu::warp_reduce_sum(tot_e);
    if (lane == 0 && stage1_lse) {
      stage1_lse[static_cast<size_t>(pos) * kTopKChunks + chunk_id] =
          (cmax > -1e30f && tot_e > 0.0f) ? (cmax + __logf(tot_e)) : -1e38f;
    }
  }
  __syncthreads();

  const size_t out_base = (static_cast<size_t>(pos) * kTopKChunks + chunk_id) * top_k;
  for (int pick = 0; pick < top_k; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const float v = my_v[s];
      const int32_t idx = my_i[s];
      if (v > best_v || (v == best_v && idx < best_i)) {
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
      if (ov > wv || (ov == wv && oi < wi)) {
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
        if (ov > gv || (ov == gv && oi < gi)) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        stage1_val[out_base + pick] = gv;
        stage1_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (best_slot >= 0 && best_i == s_win_idx) {
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        if (s == best_slot) my_v[s] = -1e38f;
      }
    }
    __syncthreads();
  }
}

static __global__ void __launch_bounds__(256) k_topk_stage2(
    const float* __restrict__ stage1_val, const int32_t* __restrict__ stage1_idx,
    const float* __restrict__ stage1_lse,
    int top_k, float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    float* __restrict__ out_row_mass) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int pos = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int total_cands = kTopKChunks * top_k;
  const size_t in_base = static_cast<size_t>(pos) * total_cands;
  float my_v[16];
  int32_t my_i[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int c = tid + s * 256;
    if (c < total_cands) {
      my_v[s] = stage1_val[in_base + c];
      my_i[s] = stage1_idx[in_base + c];
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
  }

  const size_t out_base = static_cast<size_t>(pos) * top_k;
  for (int pick = 0; pick < top_k; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const float v = my_v[s];
      const int32_t idx = my_i[s];
      if (v > best_v || (v == best_v && idx < best_i)) {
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
      if (ov > wv || (ov == wv && oi < wi)) {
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
        if (ov > gv || (ov == gv && oi < gi)) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        out_val[out_base + pick] = gv;
        out_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (best_slot >= 0 && best_i == s_win_idx) {
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        if (s == best_slot) my_v[s] = -1e38f;
      }
    }
    __syncthreads();
  }

  if (out_row_mass && stage1_lse) {
    const float cl = (tid < kTopKChunks) ? stage1_lse[static_cast<size_t>(pos) * kTopKChunks + tid] : -1e38f;
    float wmax = cl;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, mask));
    if (lane == 0) s_val[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
      float gmax = (lane < 8) ? s_val[lane] : -1e38f;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, mask));
      if (lane == 0) s_val[0] = gmax;
    }
    __syncthreads();
    const float lmax = s_val[0];
    float psum = (tid < kTopKChunks && cl > -1e30f && lmax > -1e30f) ? __expf(cl - lmax) : 0.0f;
    psum = kern::gpu::warp_reduce_sum(psum);
    if (lane == 0) s_val[warp] = psum;
    __syncthreads();
    if (warp == 0) {
      float tot_p = (lane < 8) ? s_val[lane] : 0.0f;
      tot_p = kern::gpu::warp_reduce_sum(tot_p);
      const float l_full = (lmax > -1e30f && tot_p > 0.0f) ? (lmax + __logf(tot_p)) : -1e38f;
      const float top0 = out_val[out_base];
      float top_e = (lane < top_k && top0 > -1e30f) ? __expf(out_val[out_base + lane] - top0) : 0.0f;
      top_e = kern::gpu::warp_reduce_sum(top_e);
      if (lane == 0) {
        const float l_top = (top0 > -1e30f && top_e > 0.0f) ? (top0 + __logf(top_e)) : -1e38f;
        const float mass = (l_full > -1e30f && l_top > -1e30f)
                               ? fminf(1.0f, fmaxf(0.0f, __expf(l_top - l_full)))
                               : 1.0f;
        out_row_mass[pos] = mass;
      }
    }
  }
}

// Single-pass 1-CTA-per-row exact Top-K (`top_k <= 16`) + exact online full-vocab LSE kernel for high-batch DFlash
// (`N_draft_tot >= 64`): replaces 128-chunk Stage-1/Stage-2 (`122,880–245,760` CTAs & 15–30 MB intermediate DRAM!)
// with 1 coalesced `float4` scan per row, 0 intermediate DRAM traffic, and 100% bit-exact tie-breaking via
// per-thread sorted Top-4 register heap + exact refill fallback if any single thread contributes >= 4 winners!
static __global__ void __launch_bounds__(256) k_topk_single_row_exact(
    float* __restrict__ logits, int n_vocab, int top_k,
    float output_multiplier, float softcap, bool write_scaled_logits,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    float* __restrict__ out_row_mass) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ float s_sum[8];
  __shared__ float s_win_val;
  __shared__ int32_t s_win_idx;

  const int pos = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(pos) * n_vocab;
  const bool do_scale = (output_multiplier != 1.0f);
  const bool do_cap = (softcap > 0.0f);
  const float inv_cap = do_cap ? (1.0f / softcap) : 0.0f;
  const bool do_store = write_scaled_logits && (do_scale || do_cap);
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

  auto xf = [&](float v) -> float {
    if (do_scale) v *= output_multiplier;
    if (do_cap) v = softcap * kern::gpu::fast_tanhf(v * inv_cap);
    return v;
  };
  auto is_better = [](float va, int32_t ia, float vb, int32_t ib) -> bool {
    return (va > vb) || (va == vb && ia < ib);
  };

  float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
  int32_t ti[4] = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};
  auto insert_top4 = [&](float v, int32_t idx) {
    if (!is_better(v, idx, tv[3], ti[3])) return;
    tv[3] = v; ti[3] = idx;
    if (is_better(tv[3], ti[3], tv[2], ti[2])) {
      float t = tv[2]; tv[2] = tv[3]; tv[3] = t;
      int32_t j = ti[2]; ti[2] = ti[3]; ti[3] = j;
    }
    if (is_better(tv[2], ti[2], tv[1], ti[1])) {
      float t = tv[1]; tv[1] = tv[2]; tv[2] = t;
      int32_t j = ti[1]; ti[1] = ti[2]; ti[2] = j;
    }
    if (is_better(tv[1], ti[1], tv[0], ti[0])) {
      float t = tv[0]; tv[0] = tv[1]; tv[1] = t;
      int32_t j = ti[0]; ti[0] = ti[1]; ti[1] = j;
    }
  };

  float t_max = -1e38f;
  float t_sum = 0.0f;
  auto accum_lse = [&](float v) {
    if (out_row_mass) {
      if (v > t_max) {
        t_sum = (t_max > -1e30f) ? (t_sum * __expf(t_max - v) + 1.0f) : 1.0f;
        t_max = v;
      } else if (t_max > -1e30f) {
        t_sum += __expf(v - t_max);
      }
    }
  };

  const int n4 = aligned4 ? (n_vocab >> 2) : 0;
  for (int q = tid; q < n4; q += 256) {
    float4 f4 = __ldg(reinterpret_cast<const float4*>(row) + q);
    const int base_i = q << 2;
    f4.x = xf(f4.x); f4.y = xf(f4.y); f4.z = xf(f4.z); f4.w = xf(f4.w);
    if (do_store) reinterpret_cast<float4*>(row)[q] = f4;
    accum_lse(f4.x); insert_top4(f4.x, base_i + 0);
    accum_lse(f4.y); insert_top4(f4.y, base_i + 1);
    accum_lse(f4.z); insert_top4(f4.z, base_i + 2);
    accum_lse(f4.w); insert_top4(f4.w, base_i + 3);
  }
  for (int i = (n4 << 2) + tid; i < n_vocab; i += 256) {
    float v = xf(row[i]);
    if (do_store) row[i] = v;
    accum_lse(v);
    insert_top4(v, i);
  }

  // Exact block-level LSE reduction from per-thread `(t_max, t_sum)`:
  float l_full = -1e38f;
  if (out_row_mass) {
    float wmax = t_max;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, mask));
    if (lane == 0) s_val[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
      float gmax = (lane < 8) ? s_val[lane] : -1e38f;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, mask));
      if (lane == 0) s_val[0] = gmax;
    }
    __syncthreads();
    const float rmax = s_val[0];
    float adj_s = (t_max > -1e30f && rmax > -1e30f) ? (t_sum * __expf(t_max - rmax)) : 0.0f;
    adj_s = kern::gpu::warp_reduce_sum(adj_s);
    if (lane == 0) s_sum[warp] = adj_s;
    __syncthreads();
    if (warp == 0) {
      float tot_s = (lane < 8) ? s_sum[lane] : 0.0f;
      tot_s = kern::gpu::warp_reduce_sum(tot_s);
      if (lane == 0) s_sum[0] = (rmax > -1e30f && tot_s > 0.0f) ? (rmax + __logf(tot_s)) : -1e38f;
    }
    __syncthreads();
    l_full = s_sum[0];
  }

  // Exact Top-K extraction (`<= 16` block max reductions; exact refill if any thread exhausts its 4-element buffer):
  const size_t out_base = static_cast<size_t>(pos) * top_k;
  int head = 0;
  for (int pick = 0; pick < top_k; ++pick) {
    const float cv = (head < 4) ? tv[head] : -1e38f;
    const int32_t ci = (head < 4) ? ti[head] : 0x7FFFFFFF;
    float wv = cv;
    int32_t wi = ci;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (is_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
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
        if (is_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
      }
      if (lane == 0) {
        s_win_val = gv;
        s_win_idx = gi;
        out_val[out_base + pick] = gv;
        out_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (head < 4 && ti[head] == s_win_idx) ++head;
    if (pick + 1 < top_k && __syncthreads_or(head >= 4)) {
      if (head >= 4) {
        const float cut_v = s_win_val;
        const int32_t cut_i = s_win_idx;
        tv[0] = tv[1] = tv[2] = tv[3] = -1e38f;
        ti[0] = ti[1] = ti[2] = ti[3] = 0x7FFFFFFF;
        auto try_add = [&](float v, int32_t idx) {
          if (is_better(cut_v, cut_i, v, idx)) insert_top4(v, idx);
        };
        for (int q = tid; q < n4; q += 256) {
          float4 f4 = __ldg(reinterpret_cast<const float4*>(row) + q);
          const int base_i = q << 2;
          if (!do_store) { f4.x = xf(f4.x); f4.y = xf(f4.y); f4.z = xf(f4.z); f4.w = xf(f4.w); }
          try_add(f4.x, base_i + 0); try_add(f4.y, base_i + 1);
          try_add(f4.z, base_i + 2); try_add(f4.w, base_i + 3);
        }
        for (int i = (n4 << 2) + tid; i < n_vocab; i += 256) {
          float v = do_store ? row[i] : xf(row[i]);
          try_add(v, i);
        }
        head = 0;
      }
      __syncthreads();
    }
  }

  if (out_row_mass && warp == 0) {
    const float top0 = out_val[out_base];
    float top_e = (lane < top_k && top0 > -1e30f) ? __expf(out_val[out_base + lane] - top0) : 0.0f;
    top_e = kern::gpu::warp_reduce_sum(top_e);
    if (lane == 0) {
      const float l_top = (top0 > -1e30f && top_e > 0.0f) ? (top0 + __logf(top_e)) : -1e38f;
      const float mass = (l_full > -1e30f && l_top > -1e30f)
                             ? fminf(1.0f, fmaxf(0.0f, __expf(l_top - l_full)))
                             : 1.0f;
      out_row_mass[pos] = mass;
    }
  }
}

__device__ __forceinline__ float dequant_cb_elem(const uint8_t* cb_base, uint32_t cb_type, size_t cb_rb,
                                                 bool split_q8_256, int32_t tok_id, int r) {
  const uint8_t* row = cb_base + static_cast<size_t>(tok_id) * cb_rb;
  if (split_q8_256) {
    const int8_t q = reinterpret_cast<const int8_t*>(row)[r];
    const float d = vx::quant::fitq::f16_to_f32(reinterpret_cast<const uint16_t*>(row + 256)[r >> 5]);
    return static_cast<float>(q) * d;
  }
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
    const uint8_t* blk = row + static_cast<size_t>(r >> 5) * 34;
    const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[r & 31];
    return static_cast<float>(q) * d;
  }
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::F16)) {
    return __half2float(reinterpret_cast<const __half*>(row)[r]);
  }
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
    const uint16_t u = reinterpret_cast<const uint16_t*>(row)[r];
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
  }
  return reinterpret_cast<const float*>(row)[r];
}

__device__ __forceinline__ double splitmix64_u01(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31);
  return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

struct DFlashStepMeta {
  int32_t prefix_len = 0;
  int32_t root_token = 0;
  float temperature = 0.0f;
  uint64_t rng_seed = 0;
  int32_t prefix_tokens[engine::kMaxSpecWindow] = {};
};

struct BatchedSelectorSlotMeta {
  int32_t draft_offset = 0;
  int32_t n_draft = 0;
  int32_t root_token = 0;
  float temperature = 0.0f;
  uint64_t rng_seed = 0;
};

struct alignas(16) BatchedDFlashStepMeta {
  int32_t root_tokens[engine::kMaxBatchedSlots];
  int32_t slot_prefix_lens[engine::kMaxBatchedSlots];
  int32_t seg_starts[engine::kMaxBatchedSlots];
  int32_t seg_lens[engine::kMaxBatchedSlots];
  int32_t positions[engine::kMaxBatchedSpecRows];
  int32_t slots_swa[engine::kMaxBatchedSpecRows];
  int32_t slots_glob[engine::kMaxBatchedSpecRows];
  int32_t row_req_slots[engine::kMaxBatchedSpecRows];
  int32_t row_seg_start[engine::kMaxBatchedSpecRows];
  int32_t row_seg_len[engine::kMaxBatchedSpecRows];
  int32_t row_root_idx[engine::kMaxBatchedSpecRows];
  int32_t draft_row_map[engine::kMaxBatchedSpecRows];
  uint32_t bidir_mask[engine::kMaxBatchedSpecRows];
  uint32_t causal_mask[engine::kMaxBatchedSpecRows];
  BatchedSelectorSlotMeta sel_meta[engine::kMaxBatchedSlots];
};

struct DFlashGraphKey {
  int q_len = 0;
  int k_pfx = 1;
  int n_draft_head = 0;
  uint8_t stochastic = 0;
  uint8_t want_proposal = 0;
  uint8_t want_logits = 0;
  uint8_t want_sparse = 0;
  uint8_t gpu_embd_gather = 0;
  uint8_t slot_id = 0;
  bool operator==(const DFlashGraphKey& o) const {
    return q_len == o.q_len && k_pfx == o.k_pfx && n_draft_head == o.n_draft_head &&
           stochastic == o.stochastic && want_proposal == o.want_proposal &&
           want_logits == o.want_logits && want_sparse == o.want_sparse &&
           gpu_embd_gather == o.gpu_embd_gather && slot_id == o.slot_id;
  }
};

struct DFlashGraphEntry {
  DFlashGraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

// 512-thread (`16`-warp = 1 warp/candidate) Parallel DFlash-2 `CandidateSelector`:
//   - Scores all `top_k` (`16`) candidates at each position simultaneously in ONE barrier (`16x` fewer barriers!)
//   - Uses 64-bit coalesced Split-Q8 vector loads (`uint2` + `float4`) when `rank == 256`
//   - Computes `Z_full`-calibrated probabilities (`row_mass` + `sel_pcap = 1.35f`)
//   - Walks Rank-2 continuations (`alt_cont1`, `alt_cont2`) & Root Rank-3 continuation (`root_r3_cont1`)
static __global__ void __launch_bounds__(512) k_dflash2_selector_parallel(
    const float* __restrict__ cand_unary,      // [n_draft, top_k]
    const int32_t* __restrict__ cand_ids,      // [n_draft, top_k]
    const float* __restrict__ row_mass,        // [n_draft]
    const float* __restrict__ sel_hidden,      // [n_draft, rank]
    const uint8_t* __restrict__ pred_cb, uint32_t pred_type, size_t pred_rb, bool pred_split_q8,
    const uint8_t* __restrict__ succ_cb, uint32_t succ_type, size_t succ_rb, bool succ_split_q8,
    int n_vocab, int n_draft, int rank, int top_k,
    int32_t root_token, float temperature, uint64_t rng_seed,
    int32_t* __restrict__ draft_tokens_out,    // [n_draft]
    float* __restrict__ cand_probs_out,        // [n_draft, top_k] (when temperature > 0)
    DFlashProposal* __restrict__ prop_out,
    const DFlashStepMeta* __restrict__ meta_ptr = nullptr,
    const BatchedSelectorSlotMeta* __restrict__ batch_meta = nullptr) {
  __shared__ alignas(16) float s_ph[512];
  __shared__ float s_scores[kMaxSelTopK];
  __shared__ float s_qloc[kMaxSelTopK];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_branch_pred;
  __shared__ float s_branch_prob;

  if (batch_meta != nullptr) {
    const BatchedSelectorSlotMeta bm = batch_meta[blockIdx.x];
    if (bm.n_draft <= 0) return;
    const size_t doff = static_cast<size_t>(bm.draft_offset);
    cand_unary += doff * top_k;
    cand_ids += doff * top_k;
    if (row_mass) row_mass += doff;
    sel_hidden += doff * rank;
    if (draft_tokens_out) draft_tokens_out += doff;
    if (cand_probs_out) cand_probs_out += doff * top_k;
    if (prop_out) prop_out += blockIdx.x;
    n_draft = bm.n_draft;
    root_token = bm.root_token;
    temperature = bm.temperature;
    rng_seed = bm.rng_seed;
  } else if (meta_ptr != nullptr) {
    root_token = meta_ptr->root_token;
    temperature = meta_ptr->temperature;
    rng_seed = meta_ptr->rng_seed;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..15
  const int lane = tid & 31;   // 0..31

  if (tid == 0) {
    s_pred = (root_token >= 0 && root_token < n_vocab) ? root_token : 0;
    if (prop_out) {
      prop_out->n_draft = n_draft;
      for (int i = 0; i < DFlashProposal::kRootTopK; ++i) {
        prop_out->root_rank_tok[i] = -1;
        prop_out->root_rank_prob[i] = 0.0f;
      }
      for (int i = 0; i < 12; ++i) {
        prop_out->root_rank_cont1[i] = -1;
        prop_out->root_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < 8; ++i) {
        prop_out->root_rank_cont2[i] = -1;
        prop_out->root_rank_cont2_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep1TopK; ++i) {
        prop_out->step1_rank_tok[i] = -1;
        prop_out->step1_rank_prob[i] = 0.0f;
        prop_out->step1_rank_cont1[i] = -1;
        prop_out->step1_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep2TopK; ++i) {
        prop_out->step2_rank_tok[i] = -1;
        prop_out->step2_rank_prob[i] = 0.0f;
        prop_out->step2_rank_cont1[i] = -1;
        prop_out->step2_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep3TopK; ++i) {
        prop_out->step3_rank_tok[i] = -1;
        prop_out->step3_rank_prob[i] = 0.0f;
      }
      for (int i = 0; i < 12; ++i) {
        prop_out->alt2_cont1[i] = -1;
        prop_out->alt2_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kMaxDraft; ++i) {
        prop_out->toks[i] = 0;
        prop_out->probs[i] = 0.0f;
        prop_out->alt_tok[i] = -1;
        prop_out->alt_prob[i] = 0.0f;
        prop_out->alt_cont1[i] = -1;
        prop_out->alt_cont1_prob[i] = 0.0f;
        prop_out->alt_cont2[i] = -1;
        prop_out->alt_cont2_prob[i] = 0.0f;
        prop_out->alt2_tok[i] = -1;
        prop_out->alt2_prob[i] = 0.0f;
        prop_out->alt3_tok[i] = -1;
        prop_out->alt3_prob[i] = 0.0f;
      }
    }
  }
  __syncthreads();

  auto eval_step_16warps = [&](int pos, int32_t pred_tok) {
    const int32_t pred = (pred_tok >= 0 && pred_tok < n_vocab) ? pred_tok : 0;
    if (tid < rank) {
      s_ph[tid] = dequant_cb_elem(pred_cb, pred_type, pred_rb, pred_split_q8, pred, tid) *
                  sel_hidden[static_cast<size_t>(pos) * rank + tid];
    }
    __syncthreads();

    for (int k = warp; k < top_k; k += 16) {
      const int32_t raw_cid = cand_ids[static_cast<size_t>(pos) * top_k + k];
      const float u_val = cand_unary[static_cast<size_t>(pos) * top_k + k];
      const int32_t cid = (raw_cid >= 0 && raw_cid < n_vocab) ? raw_cid : 0;
      float acc = 0.0f;
      if (succ_split_q8 && rank == 256) {
        const uint8_t* srow = succ_cb + static_cast<size_t>(cid) * 272;
        const int r0 = lane * 8;
        const uint2 sq = *reinterpret_cast<const uint2*>(srow + r0);
        const float d_s = vx::quant::fitq::f16_to_f32(
            reinterpret_cast<const uint16_t*>(srow + 256)[lane >> 2]);
        const float4 ph0 = *reinterpret_cast<const float4*>(s_ph + r0);
        const float4 ph1 = *reinterpret_cast<const float4*>(s_ph + r0 + 4);
        const float dot8 =
            ph0.x * static_cast<float>(static_cast<int8_t>(sq.x & 0xFFu)) +
            ph0.y * static_cast<float>(static_cast<int8_t>((sq.x >> 8) & 0xFFu)) +
            ph0.z * static_cast<float>(static_cast<int8_t>((sq.x >> 16) & 0xFFu)) +
            ph0.w * static_cast<float>(static_cast<int8_t>((sq.x >> 24) & 0xFFu)) +
            ph1.x * static_cast<float>(static_cast<int8_t>(sq.y & 0xFFu)) +
            ph1.y * static_cast<float>(static_cast<int8_t>((sq.y >> 8) & 0xFFu)) +
            ph1.z * static_cast<float>(static_cast<int8_t>((sq.y >> 16) & 0xFFu)) +
            ph1.w * static_cast<float>(static_cast<int8_t>((sq.y >> 24) & 0xFFu));
        acc = dot8 * d_s;
      } else {
        for (int r = lane; r < rank; r += 32) {
          acc = __fmaf_rn(s_ph[r], dequant_cb_elem(succ_cb, succ_type, succ_rb, succ_split_q8, cid, r), acc);
        }
      }
      acc = kern::gpu::warp_reduce_sum(acc);
      if (lane == 0) s_scores[k] = u_val + acc;
    }
    __syncthreads();
  };

  auto pick_greedy_best_and_prob = [&](int pos, int32_t& out_tok, float& out_prob) {
    int best_k = 0;
    float best_s = s_scores[0];
    for (int k = 1; k < top_k; ++k) {
      if (s_scores[k] > best_s) {
        best_s = s_scores[k];
        best_k = k;
      }
    }
    float esum = 0.0f;
    float max_u = -1e38f;
    for (int k = 0; k < top_k; ++k) {
      esum += __expf(s_scores[k] - best_s);
      const float uv = cand_unary[static_cast<size_t>(pos) * top_k + k];
      if (uv > max_u) max_u = uv;
    }
    float eu = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      eu += __expf(cand_unary[static_cast<size_t>(pos) * top_k + k] - max_u);
    }
    const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
    float p1 = (esum > 0.0f) ? (mass / esum) : 0.0f;
    if (eu > 0.0f) {
      const float p1_u = mass / eu;
      p1 = fminf(p1, fminf(mass, p1_u * 1.35f));
    }
    const int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + best_k];
    out_tok = (cid >= 0 && cid < n_vocab) ? cid : 0;
    out_prob = p1;
  };

  // 1) Primary sequential trilinear walk (`pos = 0 .. n_draft - 1`):
  for (int pos = 0; pos < n_draft; ++pos) {
    eval_step_16warps(pos, s_pred);

    if (tid == 0) {
      int best_g_k = 0;
      float best_g_s = s_scores[0];
      for (int k = 1; k < top_k; ++k) {
        if (s_scores[k] > best_g_s) {
          best_g_s = s_scores[k];
          best_g_k = k;
        }
      }
      float esum = 0.0f;
      float max_u = -1e38f;
      for (int k = 0; k < top_k; ++k) {
        esum += __expf(s_scores[k] - best_g_s);
        const float uv = cand_unary[static_cast<size_t>(pos) * top_k + k];
        if (uv > max_u) max_u = uv;
      }
      float eu = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        eu += __expf(cand_unary[static_cast<size_t>(pos) * top_k + k] - max_u);
      }
      const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
      float p_best_cal = (esum > 0.0f) ? (mass / esum) : 0.0f;
      if (eu > 0.0f) {
        const float p1_u = mass / eu;
        p_best_cal = fminf(p_best_cal, fminf(mass, p1_u * 1.35f));
      }

      int chosen_k = best_g_k;
      float chosen_cal_prob = p_best_cal;
      if (temperature > 0.0f) {
        const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
        float mx = -1e38f;
        for (int k = 0; k < top_k; ++k) mx = fmaxf(mx, s_scores[k] * inv_t);
        double qsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          const float e = expf(s_scores[k] * inv_t - mx);
          s_qloc[k] = e;
          qsum += static_cast<double>(e);
        }
        const float inv_q = static_cast<float>(1.0 / fmax(1e-30, qsum));
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k] * inv_q;
          s_qloc[k] = qv;
          if (cand_probs_out) cand_probs_out[static_cast<size_t>(pos) * top_k + k] = qv;
        }
        double r_u = splitmix64_u01(rng_seed + static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
        int last_nz = 0;
        chosen_k = -1;
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k];
          if (qv > 0.0f) last_nz = k;
          r_u -= static_cast<double>(qv);
          if (r_u <= 0.0 && qv > 0.0f) {
            chosen_k = k;
            break;
          }
        }
        if (chosen_k < 0) chosen_k = last_nz;
        // At T > 0, acceptance probability across Top-16 is bounded by `mass` (not penalized to a single point mass!)
        chosen_cal_prob = fmaxf(p_best_cal * __expf(s_scores[chosen_k] - best_g_s), fminf(mass, 0.85f * mass));
      }

      const int32_t next_pred = cand_ids[static_cast<size_t>(pos) * top_k + chosen_k];
      s_pred = (next_pred >= 0 && next_pred < n_vocab) ? next_pred : 0;
      if (draft_tokens_out) draft_tokens_out[pos] = s_pred;

      if (prop_out) {
        prop_out->toks[pos] = s_pred;
        prop_out->probs[pos] = chosen_cal_prob;

        int sec_k = -1, thd_k = -1, fth_k = -1;
        float sec_s = -1e38f, thd_s = -1e38f, fth_s = -1e38f;
        for (int k = 0; k < top_k; ++k) {
          if (k == chosen_k) continue;
          const float sv = s_scores[k];
          if (sv > sec_s) {
            fth_s = thd_s; fth_k = thd_k;
            thd_s = sec_s; thd_k = sec_k;
            sec_s = sv;    sec_k = k;
          } else if (sv > thd_s) {
            fth_s = thd_s; fth_k = thd_k;
            thd_s = sv;    thd_k = k;
          } else if (sv > fth_s) {
            fth_s = sv;    fth_k = k;
          }
        }
        if (sec_k >= 0) {
          const int32_t alt_id = cand_ids[static_cast<size_t>(pos) * top_k + sec_k];
          if (alt_id >= 0 && alt_id < n_vocab && alt_id != s_pred) {
            prop_out->alt_tok[pos] = alt_id;
            prop_out->alt_prob[pos] = p_best_cal * __expf(sec_s - best_g_s);
          }
        }
        if (thd_k >= 0) {
          const int32_t alt2_id = cand_ids[static_cast<size_t>(pos) * top_k + thd_k];
          if (alt2_id >= 0 && alt2_id < n_vocab && alt2_id != s_pred && alt2_id != prop_out->alt_tok[pos]) {
            prop_out->alt2_tok[pos] = alt2_id;
            prop_out->alt2_prob[pos] = p_best_cal * __expf(thd_s - best_g_s);
          }
        }
        if (fth_k >= 0) {
          const int32_t alt3_id = cand_ids[static_cast<size_t>(pos) * top_k + fth_k];
          if (alt3_id >= 0 && alt3_id < n_vocab && alt3_id != s_pred &&
              alt3_id != prop_out->alt_tok[pos] && alt3_id != prop_out->alt2_tok[pos]) {
            prop_out->alt3_tok[pos] = alt3_id;
            prop_out->alt3_prob[pos] = p_best_cal * __expf(fth_s - best_g_s);
          }
        }
        if (pos <= 3) {
          // Sort all `top_k` candidates by trilinear score descending (`chosen_k` pinned at rank 0).
          int ord[kMaxSelTopK];
          ord[0] = chosen_k;
          int n_ord = 1;
          for (int k = 0; k < top_k; ++k) {
            if (k == chosen_k) continue;
            int ins = n_ord;
            while (ins > 1 && s_scores[k] > s_scores[ord[ins - 1]]) {
              ord[ins] = ord[ins - 1];
              --ins;
            }
            ord[ins] = k;
            ++n_ord;
          }
          const int lim = (pos == 0) ? ((n_ord < DFlashProposal::kRootTopK) ? n_ord : DFlashProposal::kRootTopK)
                        : (pos == 1) ? ((n_ord < DFlashProposal::kStep1TopK) ? n_ord : DFlashProposal::kStep1TopK)
                        : (pos == 2) ? ((n_ord < DFlashProposal::kStep2TopK) ? n_ord : DFlashProposal::kStep2TopK)
                                     : ((n_ord < DFlashProposal::kStep3TopK) ? n_ord : DFlashProposal::kStep3TopK);
          int out_idx = 0;
          for (int j = 0; j < n_ord && out_idx < lim; ++j) {
            const int kk = ord[j];
            const int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + kk];
            if (cid < 0 || cid >= n_vocab) continue;
            bool dup = false;
            for (int u = 0; u < out_idx; ++u) {
              const int32_t prev_id = (pos == 0) ? prop_out->root_rank_tok[u]
                                    : (pos == 1) ? prop_out->step1_rank_tok[u]
                                    : (pos == 2) ? prop_out->step2_rank_tok[u]
                                                 : prop_out->step3_rank_tok[u];
              if (prev_id == cid) { dup = true; break; }
            }
            if (dup) continue;
            const float pr = (j == 0) ? chosen_cal_prob : (p_best_cal * __expf(s_scores[kk] - best_g_s));
            if (pos == 0) {
              prop_out->root_rank_tok[out_idx] = cid;
              prop_out->root_rank_prob[out_idx] = pr;
            } else if (pos == 1) {
              prop_out->step1_rank_tok[out_idx] = cid;
              prop_out->step1_rank_prob[out_idx] = pr;
            } else if (pos == 2) {
              prop_out->step2_rank_tok[out_idx] = cid;
              prop_out->step2_rank_prob[out_idx] = pr;
            } else {
              prop_out->step3_rank_tok[out_idx] = cid;
              prop_out->step3_rank_prob[out_idx] = pr;
            }
            ++out_idx;
          }
        }
      }
    }
    __syncthreads();
  }

  // 2) Parallel trilinear continuations for Rank-2 (`pos = 0..13`), Root Rank-3..11 (+ depth-3 for Rank-2..7),
  //    & Step-1 Rank-3..7 (unlocking wide `M = 32` single-read SpecTree verification!).
  //    Every loop iteration snapshots shared `s_branch_pred`/`s_branch_prob` into per-thread registers and executes
  //    an unconditional CTA-wide `__syncthreads()` at the end of the iteration so `tid == 0` can never overwrite
  //    shared state while lagging warps are still evaluating the previous iteration's branch condition.
  if (prop_out) {
    const int fork_lim = (n_draft - 1 < 14) ? (n_draft - 1) : 14;
    for (int f = 0; f < fork_lim; ++f) {
      if (tid == 0) s_branch_pred = prop_out->alt_tok[f];
      __syncthreads();
      const int32_t pred1 = s_branch_pred;
      if (pred1 >= 0) {
        eval_step_16warps(f + 1, pred1);
        if (tid == 0) {
          int32_t c1_tok = 0;
          float c1_prob = 0.0f;
          pick_greedy_best_and_prob(f + 1, c1_tok, c1_prob);
          prop_out->alt_cont1[f] = c1_tok;
          prop_out->alt_cont1_prob[f] = c1_prob;
          if (f == 0) {
            prop_out->root_rank_cont1[1] = c1_tok;
            prop_out->root_rank_cont1_prob[1] = c1_prob;
          } else if (f == 1) {
            prop_out->step1_rank_cont1[1] = c1_tok;
            prop_out->step1_rank_cont1_prob[1] = c1_prob;
          } else if (f == 2) {
            prop_out->step2_rank_cont1[1] = c1_tok;
            prop_out->step2_rank_cont1_prob[1] = c1_prob;
          }
          s_branch_pred = (f < 8 && (f + 2) < n_draft) ? c1_tok : -1;
          s_branch_prob = c1_prob;
        }
        __syncthreads();
        const int32_t pred2 = s_branch_pred;
        const float prob2 = s_branch_prob;
        if (pred2 >= 0 && prob2 > 0.03f) {
          eval_step_16warps(f + 2, pred2);
          if (tid == 0) {
            int32_t c2_tok = 0;
            float c2_prob = 0.0f;
            pick_greedy_best_and_prob(f + 2, c2_tok, c2_prob);
            prop_out->alt_cont2[f] = c2_tok;
            prop_out->alt_cont2_prob[f] = c2_prob;
            if (f == 0) {
              prop_out->root_rank_cont2[1] = c2_tok;
              prop_out->root_rank_cont2_prob[1] = c2_prob;
            }
          }
        }
      }
      __syncthreads();
    }

    if (n_draft >= 2) {
      for (int rk = 2; rk < 12; ++rk) {
        if (tid == 0) s_branch_pred = prop_out->root_rank_tok[rk];
        __syncthreads();
        const int32_t pred1 = s_branch_pred;
        if (pred1 >= 0) {
          eval_step_16warps(1, pred1);
          if (tid == 0) {
            int32_t rc1 = 0;
            float rp1 = 0.0f;
            pick_greedy_best_and_prob(1, rc1, rp1);
            prop_out->root_rank_cont1[rk] = rc1;
            prop_out->root_rank_cont1_prob[rk] = rp1;
            s_branch_pred = (rk < 8 && n_draft >= 3) ? rc1 : -1;
            s_branch_prob = rp1;
          }
          __syncthreads();
          const int32_t pred2 = s_branch_pred;
          const float prob2 = s_branch_prob;
          if (pred2 >= 0 && prob2 > 0.03f) {
            eval_step_16warps(2, pred2);
            if (tid == 0) {
              int32_t rc2 = 0;
              float rp2 = 0.0f;
              pick_greedy_best_and_prob(2, rc2, rp2);
              prop_out->root_rank_cont2[rk] = rc2;
              prop_out->root_rank_cont2_prob[rk] = rp2;
            }
          }
        }
        __syncthreads();
      }
    }

    if (n_draft >= 3) {
      for (int rk = 2; rk < DFlashProposal::kStep1TopK; ++rk) {
        if (tid == 0) s_branch_pred = prop_out->step1_rank_tok[rk];
        __syncthreads();
        const int32_t pred1 = s_branch_pred;
        if (pred1 >= 0) {
          eval_step_16warps(2, pred1);
          if (tid == 0) {
            int32_t sc1 = 0;
            float sp1 = 0.0f;
            pick_greedy_best_and_prob(2, sc1, sp1);
            prop_out->step1_rank_cont1[rk] = sc1;
            prop_out->step1_rank_cont1_prob[rk] = sp1;
          }
        }
        __syncthreads();
      }
    }
  }
}

// Lightweight DFlash-1 Top-K Calibrated Proposal Builder (`1` CTA, `< 3 us`!):
// Unlocks multi-branch Tree Speculation, Z_full-calibrated EV tree pruning, Top-16 grammar rescue, and
// zero-full-vocab-D2H lossless SpecInfer sampling at T > 0 for `z-lab/gemma-4-31B-it-DFlash`!
static __global__ void __launch_bounds__(32) k_dflash1_build_proposal(
    const float* __restrict__ cand_unary,      // [n_draft, top_k] (sorted descending)
    const int32_t* __restrict__ cand_ids,      // [n_draft, top_k]
    const float* __restrict__ row_mass,        // [n_draft]
    int n_vocab, int n_draft, int top_k,
    float temperature, uint64_t rng_seed,
    int32_t* __restrict__ draft_tokens_out,    // [n_draft]
    float* __restrict__ cand_probs_out,        // [n_draft, top_k] (when temperature > 0)
    DFlashProposal* __restrict__ prop_out,
    const DFlashStepMeta* __restrict__ meta_ptr = nullptr,
    const BatchedSelectorSlotMeta* __restrict__ batch_meta = nullptr) {
  if (threadIdx.x != 0) return;
  if (batch_meta != nullptr) {
    const BatchedSelectorSlotMeta bm = batch_meta[blockIdx.x];
    if (bm.n_draft <= 0) return;
    const size_t doff = static_cast<size_t>(bm.draft_offset);
    cand_unary += doff * top_k;
    cand_ids += doff * top_k;
    if (row_mass) row_mass += doff;
    if (draft_tokens_out) draft_tokens_out += doff;
    if (cand_probs_out) cand_probs_out += doff * top_k;
    if (prop_out) prop_out += blockIdx.x;
    n_draft = bm.n_draft;
    temperature = bm.temperature;
    rng_seed = bm.rng_seed;
  } else if (meta_ptr != nullptr) {
    temperature = meta_ptr->temperature;
    rng_seed = meta_ptr->rng_seed;
  }
  if (prop_out) {
    prop_out->n_draft = n_draft;
    for (int i = 0; i < DFlashProposal::kRootTopK; ++i) {
      prop_out->root_rank_tok[i] = -1;
      prop_out->root_rank_prob[i] = 0.0f;
    }
    for (int i = 0; i < 12; ++i) {
      prop_out->root_rank_cont1[i] = -1;
      prop_out->root_rank_cont1_prob[i] = 0.0f;
    }
    for (int i = 0; i < 8; ++i) {
      prop_out->root_rank_cont2[i] = -1;
      prop_out->root_rank_cont2_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kStep1TopK; ++i) {
      prop_out->step1_rank_tok[i] = -1;
      prop_out->step1_rank_prob[i] = 0.0f;
      prop_out->step1_rank_cont1[i] = -1;
      prop_out->step1_rank_cont1_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kStep2TopK; ++i) {
      prop_out->step2_rank_tok[i] = -1;
      prop_out->step2_rank_prob[i] = 0.0f;
      prop_out->step2_rank_cont1[i] = -1;
      prop_out->step2_rank_cont1_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kStep3TopK; ++i) {
      prop_out->step3_rank_tok[i] = -1;
      prop_out->step3_rank_prob[i] = 0.0f;
    }
    for (int i = 0; i < 12; ++i) {
      prop_out->alt2_cont1[i] = -1;
      prop_out->alt2_cont1_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kMaxDraft; ++i) {
      prop_out->toks[i] = 0;
      prop_out->probs[i] = 0.0f;
      prop_out->alt_tok[i] = -1;
      prop_out->alt_prob[i] = 0.0f;
      prop_out->alt_cont1[i] = -1;
      prop_out->alt_cont1_prob[i] = 0.0f;
      prop_out->alt_cont2[i] = -1;
      prop_out->alt_cont2_prob[i] = 0.0f;
      prop_out->alt2_tok[i] = -1;
      prop_out->alt2_prob[i] = 0.0f;
      prop_out->alt3_tok[i] = -1;
      prop_out->alt3_prob[i] = 0.0f;
    }
  }

  float qloc[kMaxSelTopK];
  for (int pos = 0; pos < n_draft; ++pos) {
    const size_t base = static_cast<size_t>(pos) * top_k;
    const float u0 = cand_unary[base];
    float esum = 0.0f;
    for (int k = 0; k < top_k; ++k) esum += __expf(cand_unary[base + k] - u0);
    const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
    const float p_best_cal = (esum > 0.0f) ? (mass / esum) : 0.0f;

    int chosen_k = 0;
    float chosen_cal_prob = p_best_cal;
    if (temperature > 0.0f) {
      const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
      const float mx = u0 * inv_t;
      double qsum = 0.0;
      for (int k = 0; k < top_k; ++k) {
        const float e = expf(cand_unary[base + k] * inv_t - mx);
        qloc[k] = e;
        qsum += static_cast<double>(e);
      }
      const float inv_q = static_cast<float>(1.0 / fmax(1e-30, qsum));
      for (int k = 0; k < top_k; ++k) {
        const float qv = qloc[k] * inv_q;
        qloc[k] = qv;
        if (cand_probs_out) cand_probs_out[base + k] = qv;
      }
      double r_u = splitmix64_u01(rng_seed + static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
      int last_nz = 0;
      chosen_k = -1;
      for (int k = 0; k < top_k; ++k) {
        const float qv = qloc[k];
        if (qv > 0.0f) last_nz = k;
        r_u -= static_cast<double>(qv);
        if (r_u <= 0.0 && qv > 0.0f) {
          chosen_k = k;
          break;
        }
      }
      if (chosen_k < 0) chosen_k = last_nz;
      chosen_cal_prob = fmaxf(p_best_cal * __expf(cand_unary[base + chosen_k] - u0), fminf(mass, 0.85f * mass));
    }

    const int32_t raw_tok = cand_ids[base + chosen_k];
    const int32_t chosen_tok = (raw_tok >= 0 && raw_tok < n_vocab) ? raw_tok : 0;
    if (draft_tokens_out) draft_tokens_out[pos] = chosen_tok;

    if (prop_out) {
      prop_out->toks[pos] = chosen_tok;
      prop_out->probs[pos] = chosen_cal_prob;
      const int sec_k = (chosen_k == 0) ? ((top_k > 1) ? 1 : -1) : 0;
      if (sec_k >= 0) {
        const int32_t alt_id = cand_ids[base + sec_k];
        if (alt_id >= 0 && alt_id < n_vocab && alt_id != chosen_tok) {
          prop_out->alt_tok[pos] = alt_id;
          prop_out->alt_prob[pos] = p_best_cal * __expf(cand_unary[base + sec_k] - u0);
        }
      }
      if (pos <= 2) {
        const int lim = (pos == 0) ? ((top_k < DFlashProposal::kRootTopK) ? top_k : DFlashProposal::kRootTopK)
                      : (pos == 1) ? ((top_k < DFlashProposal::kStep1TopK) ? top_k : DFlashProposal::kStep1TopK)
                                   : ((top_k < DFlashProposal::kStep2TopK) ? top_k : DFlashProposal::kStep2TopK);
        int out_idx = 0;
        for (int j = 0; j < top_k && out_idx < lim; ++j) {
          const int kk = (j == 0) ? chosen_k : ((j <= chosen_k) ? (j - 1) : j);
          const int32_t cid = cand_ids[base + kk];
          if (cid < 0 || cid >= n_vocab) continue;
          bool dup = false;
          for (int u = 0; u < out_idx; ++u) {
            const int32_t prev_id = (pos == 0) ? prop_out->root_rank_tok[u]
                                  : (pos == 1) ? prop_out->step1_rank_tok[u]
                                               : prop_out->step2_rank_tok[u];
            if (prev_id == cid) { dup = true; break; }
          }
          if (dup) continue;
          const float pr = (j == 0) ? chosen_cal_prob : (p_best_cal * __expf(cand_unary[base + kk] - u0));
          if (pos == 0) {
            prop_out->root_rank_tok[out_idx] = cid;
            prop_out->root_rank_prob[out_idx] = pr;
          } else if (pos == 1) {
            prop_out->step1_rank_tok[out_idx] = cid;
            prop_out->step1_rank_prob[out_idx] = pr;
          } else {
            prop_out->step2_rank_tok[out_idx] = cid;
            prop_out->step2_rank_prob[out_idx] = pr;
          }
          ++out_idx;
        }
      }
    }
  }
}

template <int KV_FMT = 0, bool DO_FWHT = false>
static __global__ void __launch_bounds__(256) k_ctx_kv_prep_and_cache_write(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm_w,
    int M, int n_head_kv, int head_dim,
    float rope_base, float rms_eps,
    bool is_sliding, int kv_cap_tokens, int start_pos, int swa_base,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr) {
  __shared__ float k_smem[8][256];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int work_items = M * n_head_kv;
  const float neg_log2_base = -log2f(rope_base) / static_cast<float>(head_dim);

  if (head_dim == 128) {
    const float f0 = exp2f(neg_log2_base * static_cast<float>(2 * lane));
    const float f1 = exp2f(neg_log2_base * static_cast<float>(2 * (lane + 32)));
    for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
      const int m = item / n_head_kv;
      const int hkv = item - m * n_head_kv;
      const int pos = positions ? positions[m] : (start_pos + m);
      const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (swa_base + (pos % kv_cap_tokens)) : pos);
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 128;

      const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * 128;
      const float* vh_in = v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * 128;
      float k0 = kh_in[lane], k1 = kh_in[lane + 32], k2 = kh_in[lane + 64], k3 = kh_in[lane + 96];
      float v0 = vh_in[lane], v1 = vh_in[lane + 32], v2 = vh_in[lane + 64], v3 = vh_in[lane + 96];
      if constexpr (DO_FWHT) {
        kern::gpu::dev_fwht128_warp_strided(v0, v1, v2, v3, lane);
      }

      if constexpr (KV_FMT == 2) {
        uint8_t* vd = static_cast<uint8_t*>(v_cache_raw) + (elem_off >> 1);
        uint8_t* vs = reinterpret_cast<uint8_t*>(v_scale_cache) + (elem_off >> 4);
        kern::gpu::dev_quant_nvfp4_32_warp(v0, lane, vd + 0,  vs + 0);
        kern::gpu::dev_quant_nvfp4_32_warp(v1, lane, vd + 16, vs + 2);
        kern::gpu::dev_quant_nvfp4_32_warp(v2, lane, vd + 32, vs + 4);
        kern::gpu::dev_quant_nvfp4_32_warp(v3, lane, vd + 48, vs + 6);
      } else if constexpr (KV_FMT == 1) {
        float vamax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        vamax = kern::gpu::warp_reduce_max(vamax);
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

      float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      sq = kern::gpu::warp_reduce_sum(sq);
      const float inv = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
      k0 *= inv * k_norm_w[lane];
      k1 *= inv * k_norm_w[lane + 32];
      k2 *= inv * k_norm_w[lane + 64];
      k3 *= inv * k_norm_w[lane + 96];

      float s0, c0, s1, c1;
      __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
      __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
      float rk0 = k0 * c0 - k2 * s0, rk2 = k2 * c0 + k0 * s0;
      float rk1 = k1 * c1 - k3 * s1, rk3 = k3 * c1 + k1 * s1;
      if constexpr (DO_FWHT) {
        kern::gpu::dev_fwht128_warp_strided(rk0, rk1, rk2, rk3, lane);
      }

      if constexpr (KV_FMT == 2) {
        uint8_t* kd = static_cast<uint8_t*>(k_cache_raw) + (elem_off >> 1);
        uint8_t* ks = reinterpret_cast<uint8_t*>(k_scale_cache) + (elem_off >> 4);
        kern::gpu::dev_quant_nvfp4_32_warp(rk0, lane, kd + 0,  ks + 0);
        kern::gpu::dev_quant_nvfp4_32_warp(rk1, lane, kd + 16, ks + 2);
        kern::gpu::dev_quant_nvfp4_32_warp(rk2, lane, kd + 32, ks + 4);
        kern::gpu::dev_quant_nvfp4_32_warp(rk3, lane, kd + 48, ks + 6);
      } else if constexpr (KV_FMT == 1) {
        float kamax = fmaxf(fmaxf(fabsf(rk0), fabsf(rk1)), fmaxf(fabsf(rk2), fabsf(rk3)));
        kamax = kern::gpu::warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int8_t* kd = static_cast<int8_t*>(k_cache_raw) + elem_off;
        kd[lane]      = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, rk0 * k_inv))));
        kd[lane + 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, rk1 * k_inv))));
        kd[lane + 64] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, rk2 * k_inv))));
        kd[lane + 96] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, rk3 * k_inv))));
      } else {
        __half* kd = static_cast<__half*>(k_cache_raw) + elem_off;
        kd[lane]      = __float2half_rn(rk0);
        kd[lane + 32] = __float2half_rn(rk1);
        kd[lane + 64] = __float2half_rn(rk2);
        kd[lane + 96] = __float2half_rn(rk3);
      }
    }
    return;
  }

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / n_head_kv;
    const int hkv = item - m * n_head_kv;
    const int pos = positions ? positions[m] : (start_pos + m);
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (swa_base + (pos % kv_cap_tokens)) : pos);
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * head_dim;

    const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
    const float* vh_in = v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;

    const int n_per_lane = head_dim >> 5;
    float kvals[8];
    float vvals[8];
    float sq = 0.0f;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      const float kv = kh_in[d];
      kvals[u] = kv;
      vvals[u] = vh_in[d];
      sq += kv * kv;
    }
    if constexpr (DO_FWHT) {
      for (int g = 0; g * 4 + 3 < n_per_lane; ++g) {
        kern::gpu::dev_fwht128_warp_strided(vvals[g * 4 + 0], vvals[g * 4 + 1], vvals[g * 4 + 2], vvals[g * 4 + 3], lane);
      }
    }
    if constexpr (KV_FMT == 2) {
      uint8_t* vh_dst = static_cast<uint8_t*>(v_cache_raw) + (elem_off >> 1);
      uint8_t* vs_dst = reinterpret_cast<uint8_t*>(v_scale_cache) + (elem_off >> 4);
      for (int u = 0; u < n_per_lane; ++u) {
        kern::gpu::dev_quant_nvfp4_32_warp(vvals[u], lane, vh_dst + u * 16, vs_dst + u * 2);
      }
    } else if constexpr (KV_FMT == 1) {
      float vamax = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) vamax = fmaxf(vamax, fabsf(vvals[u]));
      vamax = kern::gpu::warp_reduce_max(vamax);
      if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
      const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
      int8_t* vh_dst = static_cast<int8_t*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        vh_dst[u * 32 + lane] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, vvals[u] * v_inv))));
      }
    } else {
      __half* vh_dst = static_cast<__half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) vh_dst[u * 32 + lane] = __float2half_rn(vvals[u]);
    }
    sq = kern::gpu::warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      k_smem[warp][d] = kvals[u] * (inv_rms * k_norm_w[d]);
    }
    __syncwarp();

    const int half_dim = head_dim >> 1;
    for (int pair = lane; pair < half_dim; pair += 32) {
      const float freq = exp2f(neg_log2_base * static_cast<float>(2 * pair));
      const float ang = static_cast<float>(pos) * freq;
      float s, c;
      __sincosf(ang, &s, &c);
      const float x0 = k_smem[warp][pair];
      const float x1 = k_smem[warp][pair + half_dim];
      k_smem[warp][pair] = x0 * c - x1 * s;
      k_smem[warp][pair + half_dim] = x1 * c + x0 * s;
    }
    __syncwarp();

    float rk[8];
    for (int u = 0; u < n_per_lane; ++u) rk[u] = k_smem[warp][u * 32 + lane];
    if constexpr (DO_FWHT) {
      for (int g = 0; g * 4 + 3 < n_per_lane; ++g) {
        kern::gpu::dev_fwht128_warp_strided(rk[g * 4 + 0], rk[g * 4 + 1], rk[g * 4 + 2], rk[g * 4 + 3], lane);
      }
    }
    if constexpr (KV_FMT == 2) {
      uint8_t* kh_dst = static_cast<uint8_t*>(k_cache_raw) + (elem_off >> 1);
      uint8_t* ks_dst = reinterpret_cast<uint8_t*>(k_scale_cache) + (elem_off >> 4);
      for (int u = 0; u < n_per_lane; ++u) {
        kern::gpu::dev_quant_nvfp4_32_warp(rk[u], lane, kh_dst + u * 16, ks_dst + u * 2);
      }
    } else if constexpr (KV_FMT == 1) {
      float kamax = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) kamax = fmaxf(kamax, fabsf(rk[u]));
      kamax = kern::gpu::warp_reduce_max(kamax);
      if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
      const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
      int8_t* kh_dst = static_cast<int8_t*>(k_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        kh_dst[u * 32 + lane] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, rk[u] * k_inv))));
      }
    } else {
      __half* kh_dst = static_cast<__half*>(k_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        kh_dst[u * 32 + lane] = __float2half_rn(rk[u]);
      }
    }
  }
}

inline void launch_ctx_kv_prep_mode(
    vx::KvMode kv_mode, cudaStream_t stream, int kv_grid,
    const float* d_k_raw, const float* d_v_raw, const float* d_k_norm,
    int M, int n_head_kv, int head_dim, float rope_base, float rms_eps,
    bool is_sliding, int ring_or_cap, int start_pos, int swa_base,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    void* d_k_cache, void* d_v_cache, __half* d_k_scale, __half* d_v_scale) {
  if (kv_mode == vx::KvMode::NvFp4Fwht && (head_dim % 128) == 0) {
    k_ctx_kv_prep_and_cache_write<2, true><<<kv_grid, 256, 0, stream>>>(
        d_k_raw, d_v_raw, d_k_norm, M, n_head_kv, head_dim, rope_base, rms_eps,
        is_sliding, ring_or_cap, start_pos, swa_base, d_positions, d_kv_slots,
        d_k_cache, d_v_cache, d_k_scale, d_v_scale);
  } else if (vx::is_nvfp4_kv(kv_mode) && (head_dim % 32) == 0) {
    k_ctx_kv_prep_and_cache_write<2, false><<<kv_grid, 256, 0, stream>>>(
        d_k_raw, d_v_raw, d_k_norm, M, n_head_kv, head_dim, rope_base, rms_eps,
        is_sliding, ring_or_cap, start_pos, swa_base, d_positions, d_kv_slots,
        d_k_cache, d_v_cache, d_k_scale, d_v_scale);
  } else if (kv_mode == vx::KvMode::Int8) {
    k_ctx_kv_prep_and_cache_write<1, false><<<kv_grid, 256, 0, stream>>>(
        d_k_raw, d_v_raw, d_k_norm, M, n_head_kv, head_dim, rope_base, rms_eps,
        is_sliding, ring_or_cap, start_pos, swa_base, d_positions, d_kv_slots,
        d_k_cache, d_v_cache, d_k_scale, d_v_scale);
  } else {
    k_ctx_kv_prep_and_cache_write<0, false><<<kv_grid, 256, 0, stream>>>(
        d_k_raw, d_v_raw, d_k_norm, M, n_head_kv, head_dim, rope_base, rms_eps,
        is_sliding, ring_or_cap, start_pos, swa_base, d_positions, d_kv_slots,
        d_k_cache, d_v_cache, nullptr, nullptr);
  }
}

}  // namespace

bool is_dflash_gguf(const vx::gguf::ModelFiles& mf) {
  const auto* arch = mf.kv("general.architecture");
  return arch != nullptr && (arch->s == "dflash" || arch->s == "dflash2");
}

uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf,
                                    int max_context,
                                    vx::KvMode kv_mode,
                                    int max_slots) {
  const auto s = parse_dflash_spec(mf);
  uint64_t weight_b = 0;
  for (const auto* ti : mf.tensors()) {
    // 1D norms & conv_base tensors are promoted to FP32 on device by df_upload_f32_tensor.
    const bool promoted_f32 =
        ti->name.ends_with("norm.weight") || ti->name.ends_with("conv_base.weight");
    const uint64_t dev_bytes =
        promoted_f32 ? std::max<uint64_t>(ti->nbytes, ti->n_elems * sizeof(float)) : ti->nbytes;
    weight_b += dev_bytes + 64;
  }

  const int eff_slots = std::clamp(max_slots, 1, engine::kMaxBatchedSlots);
  const int spec_win =
      (eff_slots > 1)
          ? std::min({engine::kMaxBatchedSpecRows, std::max(256, eff_slots * s.block_size), eff_slots * s.block_size})
          : std::max(engine::kMaxSpecWindow, s.block_size);
  const int paged_glob_cap =
      (eff_slots > 1)
          ? (std::max(eff_slots * 2, (max_context + eff_slots * 64 + 63) / 64) * 64 + spec_win + 8)
          : (max_context + spec_win + 8);
  auto kv_bytes_for_tokens = [](vx::KvMode m, uint64_t tokens, int kv_dim, int n_head_kv) -> uint64_t {
    switch (m) {
      case vx::KvMode::F16: return 2ull * tokens * static_cast<uint64_t>(kv_dim) * 2ull;
      case vx::KvMode::K32V16: return tokens * static_cast<uint64_t>(kv_dim) * 6ull;
      case vx::KvMode::F32: return 2ull * tokens * static_cast<uint64_t>(kv_dim) * 4ull;
      case vx::KvMode::Int8:
        return 2ull * tokens * static_cast<uint64_t>(kv_dim) +
               2ull * tokens * static_cast<uint64_t>(n_head_kv) * 2ull;
      case vx::KvMode::NvFp4:
      case vx::KvMode::NvFp4Fwht:
        return 2ull * tokens * static_cast<uint64_t>((kv_dim / 2) + ((kv_dim + 15) / 16));
    }
    return 2ull * tokens * static_cast<uint64_t>(kv_dim) * 2ull;
  };
  uint64_t kv_b = 0;
  for (int l = 0; l < s.n_layer; ++l) {
    const bool swa = s.layer_is_sliding[static_cast<size_t>(l)] && s.sliding_window > 0;
    const int swa_ring = s.sliding_window + engine::kPrefillChunkSize;
    const int swa_snaps = (eff_slots > 1 && swa) ? (4 * swa_ring) : 0;
    const int cap = swa ? (eff_slots * swa_ring + spec_win + 8 + swa_snaps) : paged_glob_cap;
    kv_b += kv_bytes_for_tokens(kv_mode, static_cast<uint64_t>(cap), s.kv_dim(), s.n_head_kv);
  }
  const uint64_t tap_b = static_cast<uint64_t>(engine::kPrefillChunkSize) * s.concat_tap_dim() * sizeof(uint16_t);
  const int max_k = std::max({s.concat_tap_dim(), s.n_embd, s.q_dim(), s.n_ff});
  const uint64_t unpack_b = 128ull * static_cast<uint64_t>(max_k) * sizeof(__half);
  const uint64_t extra_batch_b =
      (eff_slots > 1 && spec_win > engine::kMaxSpecWindow)
          ? (static_cast<uint64_t>(spec_win - engine::kMaxSpecWindow) * 262144ull * sizeof(float) + (64ull << 20))
          : 0ull;
  const uint64_t scratch_b = 96ull * 1024 * 1024 + unpack_b + extra_batch_b;
  return weight_b + kv_b + tap_b + scratch_b;
}

uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf, int max_context, bool kv_int8) {
  return estimate_dflash_vram_bytes(mf, max_context, kv_int8 ? vx::KvMode::Int8 : vx::KvMode::F16, 1);
}

struct DFlashDrafter::Impl {
  struct LayerGpu {
    bool is_sliding = false;
    bool is_causal = true;
    int swa_ring_cap = 0;
    int scratch_base = 0;
    int snap_base = 0;
    int kv_cap_tokens = 0;

    float* d_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;

    DeviceWeight2D wqkv;      // Concatenated `[wk; wv; wq]` in SP/QP (1-launch QKV + zero-copy `[wk; wv]` ingest!)
    DeviceWeight2D wq;        // Fallback when `wqkv` not fused
    DeviceWeight2D wkv;       // Fallback concatenated `[wk; wv]`
    DeviceWeight2D wk;        // Non-SP fallback
    DeviceWeight2D wv;        // Non-SP fallback
    DeviceWeight2D wo;
    DeviceWeight2D w_gate_up; // Concatenated `[ffn_gate; ffn_up]` in FITQ-SP (`0` extra VRAM!)
    DeviceWeight2D ffn_gate;  // Non-FITQ fallback
    DeviceWeight2D ffn_up;    // Non-FITQ fallback
    DeviceWeight2D ffn_down;

    // Optional DFlash-2 `GroupedDynamicCausalConv`
    bool has_attn_conv = false;
    float* d_attn_conv_base = nullptr;      // [2 * kernel_size * n_embd]
    DeviceWeight2D w_attn_conv_proj;        // [2 * kernel_size * groups, n_embd]
    bool has_ffn_conv = false;
    float* d_ffn_conv_base = nullptr;       // [2 * kernel_size * n_embd]
    DeviceWeight2D w_ffn_conv_proj;         // [2 * kernel_size * groups, n_embd]

    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;
  };

  DFlashSpec spec;
  engine::HybridDenseEngine& target;
  int device = 0;
  int max_context = 4096;
  int max_slots = 1;
  int max_spec_rows = engine::kMaxSpecWindow;
  vx::KvMode kv_mode = vx::KvMode::Int8;
  bool kv_int8 = true;
  int proposal_top_k_val = 16;
  static constexpr int kNumDfSwaSnaps = 4;
  struct DfSwaSnapshot {
    bool valid = false;
    uint64_t last_use = 0;
    std::vector<int32_t> prefix_tokens;
    int snap_start_pos = 0;
    int snap_len = 0;
  };
  std::array<DfSwaSnapshot, kNumDfSwaSnaps> swa_snaps{};
  uint64_t swa_snap_clock = 0;

  std::vector<int> slot_len;
  std::vector<int> slot_max_since_reset;
  std::vector<int> slot_min_valid_pos;
  std::unique_ptr<engine::KvPagePool> kv_pool;
  int page_table_stride = 0;
  int32_t* d_page_table = nullptr;
  int32_t* h_page_table_pin = nullptr;
  kern::gpu::LayerKvPtrs* d_swa_layer_ptrs = nullptr;
  kern::gpu::LayerKvPtrs* d_glob_layer_ptrs = nullptr;
  int n_swa_layers_dev = 0;
  int n_glob_layers_dev = 0;
  int copy_pairs_cap = 0;
  int2* d_copy_pairs = nullptr;
  int2* h_copy_pairs_pin = nullptr;
  float eff_embd_scale = 1.0f;
  bool use_wmma_fp16 = false;
  bool fitq_uses_wmma = false;
  bool can_skip_f32_nvfp4 = false;

  double total_ms = 0.0;
  double last_prop_ms = 0.0;
  uint64_t calls = 0;

  cudaStream_t stream = nullptr;

  DeviceWeight2D w_fc;
  float* d_hidden_norm = nullptr;
  float* d_output_norm = nullptr;
  std::vector<LayerGpu> layers;

  // Optional DFlash-2 `CandidateSelector`
  bool has_selector = false;
  DeviceWeight2D w_sel_hidden;  // [selector_rank, n_embd] (FITQ-SP)
  DeviceWeight2D w_sel_pred;    // [n_vocab, selector_rank] (Split-Q8 / F16 / F32)
  DeviceWeight2D w_sel_succ;    // [n_vocab, selector_rank] (Split-Q8 / F16 / F32)

  float* d_mask_embd = nullptr;
  float* h_root_embd_pin = nullptr;

  // Scratch workspace
  float* d_tap_f32 = nullptr;
  float* d_fc_out = nullptr;
  float* d_ctx_feat = nullptr;
  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_conv_tmp = nullptr;     // [kMaxSpecWindow, n_embd]
  float* d_conv_dyn = nullptr;     // [kMaxSpecWindow, conv_proj_dim]
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_out = nullptr;
  float* d_proj_tmp = nullptr;
  float* d_gate_buf = nullptr;
  float* d_up_buf = nullptr;
  float* d_logits = nullptr;
  int32_t* d_argmax = nullptr;
  float* d_argmax_pval = nullptr;
  int32_t* d_argmax_pidx = nullptr;
  int32_t* d_row_idx = nullptr;
  int32_t* d_positions = nullptr;
  int32_t* d_slots_swa = nullptr;
  int32_t* d_slots_glob = nullptr;
  uint32_t* d_bidir_mask = nullptr;
  uint32_t* d_causal_mask = nullptr;
  int32_t* d_ing_pos = nullptr;
  int32_t* d_ing_slots_swa = nullptr;
  int32_t* d_ing_slots_glob = nullptr;
  int32_t* d_row_req_slots = nullptr;
  int32_t* d_row_seg_start = nullptr;
  int32_t* d_row_root_idx = nullptr;
  int32_t* d_draft_row_map = nullptr;
  int32_t* d_slot_prefix_lens = nullptr;
  BatchedSelectorSlotMeta* d_batch_sel_meta = nullptr;
  DFlashProposal* d_batch_proposals = nullptr;
  kern::gpu::FitqAct128* d_xq = nullptr;
  __half* d_x_rot_f16 = nullptr;
  void* d_w_unpack_scratch = nullptr;
  size_t unpack_scratch_bytes = 0;

  // DFlash-2 `CandidateSelector` scratch
  float* d_topk_s1_val = nullptr;   // [kMaxSpecWindow * kTopKChunks * kMaxSelTopK]
  int32_t* d_topk_s1_idx = nullptr; // [kMaxSpecWindow * kTopKChunks * kMaxSelTopK]
  float* d_topk_s1_lse = nullptr;   // [kMaxSpecWindow * kTopKChunks]
  float* d_cand_unary = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  int32_t* d_cand_ids = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_row_mass = nullptr;      // [kMaxSpecWindow]
  float* d_cand_probs = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_sel_hidden = nullptr;    // [kMaxSpecWindow * selector_rank]
  DFlashProposal* d_proposal = nullptr;
  DFlashProposal* h_proposal_pin = nullptr;
  DFlashProposal* h_batch_proposals_pin = nullptr;

  // CUDA Graph step metadata & pinned staging for zero-overhead async propose_block & ingest_indexed_taps
  DFlashStepMeta* h_step_meta_pin = nullptr;
  DFlashStepMeta* d_step_meta = nullptr;
  BatchedDFlashStepMeta* h_batched_meta_pin = nullptr;
  BatchedDFlashStepMeta* d_batched_meta = nullptr;
  int32_t* h_pos_pin = nullptr;
  int32_t* h_swa_slots_pin = nullptr;
  int32_t* h_glob_slots_pin = nullptr;
  uint32_t* h_bidir_pin = nullptr;
  uint32_t* h_causal_pin = nullptr;
  int32_t* h_row_idx_pin = nullptr;
  int32_t* h_ing_pos_pin = nullptr;
  int32_t* h_ing_swa_pin = nullptr;
  int32_t* h_ing_glob_pin = nullptr;
  int32_t* h_row_req_slots_pin = nullptr;
  int32_t* h_row_seg_start_pin = nullptr;
  int32_t* h_row_root_idx_pin = nullptr;
  int32_t* h_draft_row_map_pin = nullptr;
  int32_t* h_slot_prefix_lens_pin = nullptr;
  BatchedSelectorSlotMeta* h_batch_sel_meta_pin = nullptr;
  cudaEvent_t ev_row_idx_done = nullptr;
  bool row_idx_event_pending = false;
  bool cuda_graph_disabled = false;
  bool raw_logits_mode = false;
  bool prof_enabled = false;
  cudaEvent_t prof_ev0 = nullptr;
  cudaEvent_t prof_ev1 = nullptr;
  std::array<double, 14> prof_ms = {};
  uint64_t prof_prop_calls = 0;
  uint64_t prof_ing_calls = 0;
  std::vector<DFlashGraphEntry> propose_graphs;

  void clear_propose_graphs() {
    for (auto& g : propose_graphs) {
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
    propose_graphs.clear();
  }

  Impl(const vx::gguf::ModelFiles& mf,
       engine::HybridDenseEngine& tgt,
       int dev,
       int max_ctx)
      : spec(parse_dflash_spec(mf)), target(tgt), device(dev), max_context(max_ctx) {
    try {
      init(mf);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init(const vx::gguf::ModelFiles& mf) {
    if (spec.n_embd != target.spec().n_embd) {
      vx::fail("DFlash n_embd ({}) != target n_embd ({})", spec.n_embd, target.spec().n_embd);
    }
    if (spec.head_dim > 256 || (spec.head_dim % 32) != 0) {
      vx::fail("DFlash head_dim {} unsupported (expected multiple of 32 <= 256)", spec.head_dim);
    }

    AXD_DF_CK(cudaSetDevice(device));
    AXD_DF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    max_slots = std::clamp(target.max_slots(), 1, engine::kMaxBatchedSlots);
    max_spec_rows = (max_slots > 1)
                        ? std::clamp(target.max_batched_spec_rows(),
                                     std::max(engine::kMaxSpecWindow, max_slots),
                                     std::min(engine::kMaxBatchedSpecRows, max_slots * spec.block_size))
                        : engine::kMaxSpecWindow;
    kv_mode = target.kv_mode();
    if (kv_mode == vx::KvMode::NvFp4Fwht && (spec.head_dim % 128) != 0) {
      kv_mode = vx::KvMode::NvFp4;
    }
    if (vx::is_nvfp4_kv(kv_mode) && (spec.head_dim % 32) != 0) {
      kv_mode = vx::KvMode::Int8;
    }
    kv_int8 = (kv_mode == vx::KvMode::Int8);
    slot_len.assign(static_cast<size_t>(max_slots), 0);
    slot_max_since_reset.assign(static_cast<size_t>(max_slots), 0);
    slot_min_valid_pos.assign(static_cast<size_t>(max_slots), 0);
    fitq_uses_wmma = kern::gpu::device_prefers_wmma_fp16();
    use_wmma_fp16 = fitq_uses_wmma;
    can_skip_f32_nvfp4 = (kern::gpu::current_device_cc_major() >= 8);

    eff_embd_scale = (spec.input_embedding_scale > 0.0f) ? spec.input_embedding_scale : 1.0f;
    if (const char* env_sc = std::getenv("AXD_DFLASH_EMBD_SCALE"); env_sc && env_sc[0] != '\0') {
      if (std::strcmp(env_sc, "target") == 0) {
        eff_embd_scale = target.spec().embd_scale;
      } else {
        eff_embd_scale = std::strtof(env_sc, nullptr);
      }
    }

    w_fc = df_upload_2d_tensor(mf, "fc.weight", spec.n_embd, spec.concat_tap_dim());
    d_hidden_norm = df_upload_f32_tensor(mf, "hidden_norm.weight", spec.n_embd);
    d_output_norm = df_upload_f32_tensor(mf, "output_norm.weight", spec.n_embd);

    const int n_vocab = target.spec().n_vocab;
    if (mf.tensor("selector_hidden.weight") != nullptr) {
      if (spec.selector_rank <= 0) spec.selector_rank = static_cast<int>(mf.tensor("selector_hidden.weight")->shape[1]);
      if (spec.selector_top_k <= 0) spec.selector_top_k = 16;
      if (spec.selector_rank > 512) vx::fail("DFlash-2 selector_rank={} > 512 unsupported", spec.selector_rank);
      if (spec.selector_top_k > kMaxSelTopK) {
        vx::fail("DFlash-2 selector_top_k={} > {} unsupported", spec.selector_top_k, kMaxSelTopK);
      }
      w_sel_hidden = df_upload_2d_tensor(mf, "selector_hidden.weight", spec.selector_rank, spec.n_embd);
      w_sel_pred = df_upload_2d_tensor(mf, "selector_predecessor.weight", n_vocab, spec.selector_rank,
                                       /*allow_fitq_sp=*/false, /*allow_split_q8_256=*/true);
      w_sel_succ = df_upload_2d_tensor(mf, "selector_successor.weight", n_vocab, spec.selector_rank,
                                       /*allow_fitq_sp=*/false, /*allow_split_q8_256=*/true);
      has_selector = true;
      spec.is_dflash2 = true;
      proposal_top_k_val = spec.selector_top_k;
    } else {
      proposal_top_k_val = 16;
    }

    bool any_global = false;
    int max_swa_ring_cap = 0;
    for (int l = 0; l < spec.n_layer; ++l) {
      const bool swa = spec.layer_is_sliding[static_cast<size_t>(l)] && (spec.sliding_window > 0);
      if (swa) {
        max_swa_ring_cap = std::max(max_swa_ring_cap, spec.sliding_window + engine::kPrefillChunkSize);
      } else {
        any_global = true;
      }
    }
    if (max_slots > 1 && any_global) {
      const int max_pages_slot = std::max(2, (max_context + engine::kKvPageTokens - 1) / engine::kKvPageTokens + 2);
      const int num_pages = std::max(max_slots * 2, (max_context + max_slots * engine::kKvPageTokens + engine::kKvPageTokens - 1) / engine::kKvPageTokens);
      kv_pool = std::make_unique<engine::KvPagePool>(
          max_slots, num_pages, max_pages_slot, /*has_swa_layers=*/(max_swa_ring_cap > 0), /*num_swa_snapshots=*/0);
      page_table_stride = max_pages_slot;
      AXD_DF_CK(cudaMalloc(&d_page_table,
                           static_cast<size_t>(max_slots * page_table_stride) * sizeof(int32_t)));
      AXD_DF_CK(cudaMemset(d_page_table, 0,
                           static_cast<size_t>(max_slots * page_table_stride) * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&h_page_table_pin,
                               static_cast<size_t>(max_slots * page_table_stride) * sizeof(int32_t)));
    }

    layers.resize(static_cast<size_t>(spec.n_layer));
    bool any_conv = false;
    std::vector<kern::gpu::LayerKvPtrs> swa_ptrs_h;
    std::vector<kern::gpu::LayerKvPtrs> glob_ptrs_h;
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p = "blk." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && (spec.sliding_window > 0);
      lg.is_causal = spec.layer_is_causal[static_cast<size_t>(l)];
      lg.swa_ring_cap = lg.is_sliding ? (spec.sliding_window + engine::kPrefillChunkSize) : 0;
      if (lg.is_sliding) {
        lg.scratch_base = max_slots * lg.swa_ring_cap;
        lg.snap_base = lg.scratch_base + max_spec_rows + 8;
        lg.kv_cap_tokens = lg.snap_base + ((max_slots > 1) ? (kNumDfSwaSnaps * lg.swa_ring_cap) : 0);
      } else {
        lg.scratch_base = kv_pool ? (kv_pool->total_pages() * engine::kKvPageTokens) : max_context;
        lg.snap_base = lg.scratch_base + max_spec_rows + 8;
        lg.kv_cap_tokens = lg.snap_base;
      }

      lg.d_attn_norm = df_upload_f32_tensor(mf, p + "attn_norm.weight", spec.n_embd);
      lg.d_ffn_norm = df_upload_f32_tensor(mf, p + "ffn_norm.weight", spec.n_embd);
      lg.d_q_norm = df_upload_f32_tensor(mf, p + "attn_q_norm.weight", spec.head_dim);
      lg.d_k_norm = df_upload_f32_tensor(mf, p + "attn_k_norm.weight", spec.head_dim);

      if (!df_try_upload_concat3_fitq_sp(mf, p + "attn_k.weight", spec.kv_dim(),
                                         p + "attn_v.weight", spec.kv_dim(),
                                         p + "attn_q.weight", spec.q_dim(),
                                         spec.n_embd, lg.wqkv)) {
        lg.wq = df_upload_2d_tensor(mf, p + "attn_q.weight", spec.q_dim(), spec.n_embd);
        if (!df_try_upload_concat2_fitq_sp(mf, p + "attn_k.weight", spec.kv_dim(),
                                           p + "attn_v.weight", spec.kv_dim(),
                                           spec.n_embd, lg.wkv)) {
          lg.wk = df_upload_2d_tensor(mf, p + "attn_k.weight", spec.kv_dim(), spec.n_embd);
          lg.wv = df_upload_2d_tensor(mf, p + "attn_v.weight", spec.kv_dim(), spec.n_embd);
        }
      }
      lg.wo = df_upload_2d_tensor(mf, p + "attn_output.weight", spec.n_embd, spec.q_dim());
      if (!df_try_upload_concat2_fitq_sp(mf, p + "ffn_gate.weight", spec.n_ff,
                                         p + "ffn_up.weight", spec.n_ff,
                                         spec.n_embd, lg.w_gate_up)) {
        lg.ffn_gate = df_upload_2d_tensor(mf, p + "ffn_gate.weight", spec.n_ff, spec.n_embd);
        lg.ffn_up = df_upload_2d_tensor(mf, p + "ffn_up.weight", spec.n_ff, spec.n_embd);
      }
      lg.ffn_down = df_upload_2d_tensor(mf, p + "ffn_down.weight", spec.n_embd, spec.n_ff);

      if (mf.tensor(p + "attn_conv_base.weight") != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_attn_conv_base = df_upload_f32_tensor(mf, p + "attn_conv_base.weight", base_elems);
        lg.w_attn_conv_proj = df_upload_2d_tensor(mf, p + "attn_conv_proj.weight", spec.conv_proj_dim(), spec.n_embd);
        lg.has_attn_conv = true;
        any_conv = true;
      }
      if (mf.tensor(p + "ffn_conv_base.weight") != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_ffn_conv_base = df_upload_f32_tensor(mf, p + "ffn_conv_base.weight", base_elems);
        lg.w_ffn_conv_proj = df_upload_2d_tensor(mf, p + "ffn_conv_proj.weight", spec.conv_proj_dim(), spec.n_embd);
        lg.has_ffn_conv = true;
        any_conv = true;
      }

      if (vx::is_nvfp4_kv(kv_mode)) {
        const size_t kv_bytes = static_cast<size_t>(lg.kv_cap_tokens) * static_cast<size_t>(spec.kv_dim() / 2);
        const size_t sc_bytes = static_cast<size_t>(lg.kv_cap_tokens) * static_cast<size_t>(spec.kv_dim() / 16);
        AXD_DF_CK(cudaMalloc(&lg.d_k_cache, kv_bytes));
        AXD_DF_CK(cudaMalloc(&lg.d_v_cache, kv_bytes));
        AXD_DF_CK(cudaMalloc(reinterpret_cast<void**>(&lg.d_k_scale), sc_bytes));
        AXD_DF_CK(cudaMalloc(reinterpret_cast<void**>(&lg.d_v_scale), sc_bytes));
        AXD_DF_CK(cudaMemset(lg.d_k_cache, 0, kv_bytes));
        AXD_DF_CK(cudaMemset(lg.d_v_cache, 0, kv_bytes));
        AXD_DF_CK(cudaMemset(lg.d_k_scale, 0, sc_bytes));
        AXD_DF_CK(cudaMemset(lg.d_v_scale, 0, sc_bytes));
      } else if (kv_int8) {
        const size_t kv_bytes = static_cast<size_t>(lg.kv_cap_tokens) * spec.kv_dim() * sizeof(int8_t);
        const size_t sc_bytes = static_cast<size_t>(lg.kv_cap_tokens) * spec.n_head_kv * sizeof(__half);
        AXD_DF_CK(cudaMalloc(&lg.d_k_cache, kv_bytes));
        AXD_DF_CK(cudaMalloc(&lg.d_v_cache, kv_bytes));
        AXD_DF_CK(cudaMalloc(&lg.d_k_scale, sc_bytes));
        AXD_DF_CK(cudaMalloc(&lg.d_v_scale, sc_bytes));
        AXD_DF_CK(cudaMemset(lg.d_k_cache, 0, kv_bytes));
        AXD_DF_CK(cudaMemset(lg.d_v_cache, 0, kv_bytes));
        AXD_DF_CK(cudaMemset(lg.d_k_scale, 0, sc_bytes));
        AXD_DF_CK(cudaMemset(lg.d_v_scale, 0, sc_bytes));
      } else {
        const size_t kv_bytes = static_cast<size_t>(lg.kv_cap_tokens) * spec.kv_dim() * sizeof(__half);
        AXD_DF_CK(cudaMalloc(&lg.d_k_cache, kv_bytes));
        AXD_DF_CK(cudaMalloc(&lg.d_v_cache, kv_bytes));
        AXD_DF_CK(cudaMemset(lg.d_k_cache, 0, kv_bytes));
        AXD_DF_CK(cudaMemset(lg.d_v_cache, 0, kv_bytes));
      }

      kern::gpu::LayerKvPtrs lp{lg.d_k_cache, lg.d_v_cache, lg.d_k_scale, lg.d_v_scale, spec.kv_dim(), spec.n_head_kv};
      if (lg.is_sliding) swa_ptrs_h.push_back(lp);
      else glob_ptrs_h.push_back(lp);
    }

    if (max_slots > 1) {
      n_swa_layers_dev = static_cast<int>(swa_ptrs_h.size());
      n_glob_layers_dev = static_cast<int>(glob_ptrs_h.size());
      if (n_swa_layers_dev > 0) {
        AXD_DF_CK(cudaMalloc(&d_swa_layer_ptrs, swa_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs)));
        AXD_DF_CK(cudaMemcpy(d_swa_layer_ptrs, swa_ptrs_h.data(),
                             swa_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs), cudaMemcpyHostToDevice));
      }
      if (n_glob_layers_dev > 0) {
        AXD_DF_CK(cudaMalloc(&d_glob_layer_ptrs, glob_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs)));
        AXD_DF_CK(cudaMemcpy(d_glob_layer_ptrs, glob_ptrs_h.data(),
                             glob_ptrs_h.size() * sizeof(kern::gpu::LayerKvPtrs), cudaMemcpyHostToDevice));
      }
      copy_pairs_cap = std::max(4096, max_swa_ring_cap + 64);
      AXD_DF_CK(cudaMalloc(&d_copy_pairs, static_cast<size_t>(copy_pairs_cap) * sizeof(int2)));
      AXD_DF_CK(cudaMallocHost(&h_copy_pairs_pin, static_cast<size_t>(copy_pairs_cap) * sizeof(int2)));
    }

    AXD_DF_CK(cudaMallocHost(&h_root_embd_pin,
                             static_cast<size_t>(std::max(engine::kMaxSpecWindow, engine::kMaxBatchedSlots)) *
                                 spec.n_embd * sizeof(float)));
    target.dequant_token_embedding(spec.mask_token_id, h_root_embd_pin, eff_embd_scale);
    AXD_DF_CK(cudaMalloc(&d_mask_embd, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    AXD_DF_CK(cudaMemcpy(d_mask_embd, h_root_embd_pin,
                         static_cast<size_t>(spec.n_embd) * sizeof(float), cudaMemcpyHostToDevice));

    const size_t ic = static_cast<size_t>(kIngestChunk);
    const size_t mw = static_cast<size_t>(max_spec_rows);
    const size_t act_rows = std::max(ic, mw);

    AXD_DF_CK(cudaMalloc(&d_tap_f32, ic * spec.concat_tap_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_fc_out, ic * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_ctx_feat, ic * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_x, mw * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_x_norm, mw * spec.n_embd * sizeof(float)));
    if (any_conv) {
      AXD_DF_CK(cudaMalloc(&d_conv_tmp, mw * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_conv_dyn, mw * spec.conv_proj_dim() * sizeof(float)));
    }
    AXD_DF_CK(cudaMalloc(&d_q, mw * spec.q_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_k_raw, act_rows * spec.kv_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_v_raw, act_rows * spec.kv_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_attn_out, mw * spec.q_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_proj_tmp, mw * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_gate_buf, mw * spec.n_ff * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_up_buf, mw * spec.n_ff * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_logits, mw * n_vocab * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_argmax, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_argmax_pval, mw * kern::gpu::kFastArgmaxChunks * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_argmax_pidx, mw * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_row_idx, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_positions, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_slots_swa, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_slots_glob, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_bidir_mask, mw * sizeof(uint32_t)));
    AXD_DF_CK(cudaMalloc(&d_causal_mask, mw * sizeof(uint32_t)));
    AXD_DF_CK(cudaMalloc(&d_ing_pos, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_ing_slots_swa, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_ing_slots_glob, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_row_req_slots, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_row_seg_start, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_row_root_idx, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_draft_row_map, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_slot_prefix_lens, engine::kMaxBatchedSlots * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_batch_sel_meta, engine::kMaxBatchedSlots * sizeof(BatchedSelectorSlotMeta)));
    AXD_DF_CK(cudaMalloc(&d_batch_proposals, engine::kMaxBatchedSlots * sizeof(DFlashProposal)));
    AXD_DF_CK(cudaMalloc(&d_step_meta, sizeof(DFlashStepMeta)));
    AXD_DF_CK(cudaMallocHost(&h_step_meta_pin, sizeof(DFlashStepMeta)));
    AXD_DF_CK(cudaMalloc(&d_batched_meta, sizeof(BatchedDFlashStepMeta)));
    AXD_DF_CK(cudaMallocHost(&h_batched_meta_pin, sizeof(BatchedDFlashStepMeta)));
    AXD_DF_CK(cudaMallocHost(&h_pos_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_swa_slots_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_glob_slots_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_bidir_pin, mw * sizeof(uint32_t)));
    AXD_DF_CK(cudaMallocHost(&h_causal_pin, mw * sizeof(uint32_t)));
    AXD_DF_CK(cudaMallocHost(&h_row_idx_pin, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_ing_pos_pin, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_ing_swa_pin, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_ing_glob_pin, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_row_req_slots_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_row_seg_start_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_row_root_idx_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_draft_row_map_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_slot_prefix_lens_pin, engine::kMaxBatchedSlots * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_batch_sel_meta_pin, engine::kMaxBatchedSlots * sizeof(BatchedSelectorSlotMeta)));
    AXD_DF_CK(cudaMallocHost(&h_batch_proposals_pin, engine::kMaxBatchedSlots * sizeof(DFlashProposal)));
    AXD_DF_CK(cudaEventCreateWithFlags(&ev_row_idx_done, cudaEventDisableTiming));
    if (const char* cg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); cg && *cg && std::atoi(cg) != 0) {
      cuda_graph_disabled = true;
    }
    if (const char* rl = std::getenv("BXD_DFLASH_RAW_LOGITS"); rl && *rl && std::atoi(rl) != 0) {
      raw_logits_mode = true;
    }
    if (const char* pr = std::getenv("BXD_PROFILE_DFLASH"); pr && *pr && std::atoi(pr) != 0) {
      prof_enabled = true;
      cuda_graph_disabled = true;
      AXD_DF_CK(cudaEventCreate(&prof_ev0));
      AXD_DF_CK(cudaEventCreate(&prof_ev1));
    }

    // Allocate Top-K + DFlashProposal buffers for BOTH DFlash-2 and DFlash-1 (< 2.5 MiB total!)
    {
      const size_t s1_elems = mw * kTopKChunks * kMaxSelTopK;
      const size_t ck_elems = mw * kMaxSelTopK;
      AXD_DF_CK(cudaMalloc(&d_topk_s1_val, s1_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_topk_s1_idx, s1_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_topk_s1_lse, mw * kTopKChunks * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_unary, ck_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_ids, ck_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_row_mass, mw * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_probs, ck_elems * sizeof(float)));
      if (has_selector) {
        AXD_DF_CK(cudaMalloc(&d_sel_hidden, mw * spec.selector_rank * sizeof(float)));
      }
      AXD_DF_CK(cudaMalloc(&d_proposal, sizeof(DFlashProposal)));
      AXD_DF_CK(cudaMallocHost(&h_proposal_pin, sizeof(DFlashProposal)));
    }

    const int max_k = std::max({spec.concat_tap_dim(), spec.n_embd, spec.q_dim(), spec.n_ff});
    const int max_nb128 = (max_k + 127) / 128;
    bool any_fitq = false;
    bool any_vtq_or_bfp = false;
    bool any_iq = false;
    auto scan_type = [&](uint32_t t) {
      if (vx::quant::fitq::is_fitq(static_cast<int>(t))) any_fitq = true;
      if (df_is_vtq(t) || df_needs_f16_act(t)) any_vtq_or_bfp = true;
      if (kern::gpu::ggml_gpu::needs_iq_tables(t)) any_iq = true;
    };
    scan_type(w_fc.type);
    scan_type(target.shared_output_head().type);
    if (has_selector) scan_type(w_sel_hidden.type);
    for (const auto& lg : layers) {
      if (lg.wqkv.d_ptr) {
        scan_type(lg.wqkv.type);
      } else {
        scan_type(lg.wq.type);
        if (lg.wkv.d_ptr) {
          scan_type(lg.wkv.type);
        } else {
          scan_type(lg.wk.type);
          scan_type(lg.wv.type);
        }
      }
      scan_type(lg.wo.type);
      if (lg.w_gate_up.d_ptr) {
        scan_type(lg.w_gate_up.type);
      } else {
        scan_type(lg.ffn_gate.type);
        scan_type(lg.ffn_up.type);
      }
      scan_type(lg.ffn_down.type);
      if (lg.has_attn_conv) scan_type(lg.w_attn_conv_proj.type);
      if (lg.has_ffn_conv) scan_type(lg.w_ffn_conv_proj.type);
    }
    if (any_iq) {
      if (!kern::gpu::ggml_gpu::ensure_ggml_tables_uploaded(device)) {
        vx::fail("DFlashDrafter: failed to upload GGML IQ lookup tables to device {}", device);
      }
    }
    fitq_uses_wmma = kern::gpu::device_prefers_wmma_fp16();
    use_wmma_fp16 = fitq_uses_wmma || any_vtq_or_bfp;
    can_skip_f32_nvfp4 = use_wmma_fp16 && (kern::gpu::current_device_cc_major() >= 8);
    if (any_fitq && !fitq_uses_wmma) {
      AXD_DF_CK(cudaMalloc(&d_xq, act_rows * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    }
    if (use_wmma_fp16) {
      AXD_DF_CK(cudaMalloc(&d_x_rot_f16, act_rows * max_nb128 * 128 * sizeof(__half)));
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        // Only warm up cuBLAS eagerly for batched multi-slot serving when generous VRAM headroom exists;
        // single-slot DFlash decode uses zero-cuBLAS native kernels, and cublasCreate can consume ~400-800 MiB on 16GB GPUs.
        if (max_slots > 1 && free_b > (1024ull << 20)) {
          (void)kern::gpu::dynamic_cublas().warmup(device);
          (void)cudaMemGetInfo(&free_b, &total_b);
        }
        const size_t w4a4_b = kern::nvfp4_w4a4::required_act_scratch_bytes(static_cast<int>(act_rows), max_k, true);
        const size_t want_b = std::max<size_t>({static_cast<size_t>(1024) * static_cast<size_t>(spec.n_embd) * sizeof(__half),
                                                static_cast<size_t>(256) * static_cast<size_t>(max_k) * sizeof(__half), w4a4_b});
        if (free_b > want_b + (128ull << 20)) {
          if (cudaMalloc(&d_w_unpack_scratch, want_b) == cudaSuccess) {
            unpack_scratch_bytes = want_b;
          } else {
            (void)cudaGetLastError();
          }
        }
      }
    }
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(device);
    if (stream) (void)cudaStreamSynchronize(stream);
    if (prof_ev0) { (void)cudaEventDestroy(prof_ev0); prof_ev0 = nullptr; }
    if (prof_ev1) { (void)cudaEventDestroy(prof_ev1); prof_ev1 = nullptr; }
    clear_propose_graphs();
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto chf = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    for (auto& lg : layers) {
      cf(lg.d_attn_norm); cf(lg.d_ffn_norm); cf(lg.d_q_norm); cf(lg.d_k_norm);
      cf(lg.wqkv.d_ptr); cf(lg.wq.d_ptr); cf(lg.wkv.d_ptr); cf(lg.wk.d_ptr); cf(lg.wv.d_ptr); cf(lg.wo.d_ptr);
      cf(lg.w_gate_up.d_ptr); cf(lg.ffn_gate.d_ptr); cf(lg.ffn_up.d_ptr); cf(lg.ffn_down.d_ptr);
      cf(lg.d_attn_conv_base); cf(lg.w_attn_conv_proj.d_ptr);
      cf(lg.d_ffn_conv_base); cf(lg.w_ffn_conv_proj.d_ptr);
      cf(lg.d_k_cache); cf(lg.d_v_cache); cf(lg.d_k_scale); cf(lg.d_v_scale);
    }
    cf(w_fc.d_ptr); cf(d_hidden_norm); cf(d_output_norm);
    cf(w_sel_hidden.d_ptr); cf(w_sel_pred.d_ptr); cf(w_sel_succ.d_ptr);
    cf(d_mask_embd);
    chf(h_root_embd_pin);
    chf(h_proposal_pin);
    chf(h_batch_proposals_pin);
    chf(h_step_meta_pin);
    chf(h_batched_meta_pin);
    chf(h_pos_pin);
    chf(h_swa_slots_pin);
    chf(h_glob_slots_pin);
    chf(h_bidir_pin);
    chf(h_causal_pin);
    chf(h_row_idx_pin);
    chf(h_ing_pos_pin);
    chf(h_ing_swa_pin);
    chf(h_ing_glob_pin);
    chf(h_row_req_slots_pin);
    chf(h_row_seg_start_pin);
    chf(h_row_root_idx_pin);
    chf(h_draft_row_map_pin);
    chf(h_slot_prefix_lens_pin);
    chf(h_batch_sel_meta_pin);
    chf(h_page_table_pin);
    chf(h_copy_pairs_pin);
    if (ev_row_idx_done) { (void)cudaEventDestroy(ev_row_idx_done); ev_row_idx_done = nullptr; }
    cf(d_step_meta);
    cf(d_batched_meta);
    cf(d_page_table);
    cf(d_swa_layer_ptrs); cf(d_glob_layer_ptrs); cf(d_copy_pairs);
    cf(d_tap_f32); cf(d_fc_out); cf(d_ctx_feat); cf(d_x); cf(d_x_norm);
    cf(d_conv_tmp); cf(d_conv_dyn);
    cf(d_q); cf(d_k_raw); cf(d_v_raw); cf(d_attn_out); cf(d_proj_tmp);
    cf(d_gate_buf); cf(d_up_buf); cf(d_logits); cf(d_argmax);
    cf(d_argmax_pval); cf(d_argmax_pidx);
    cf(d_row_idx); cf(d_positions); cf(d_slots_swa); cf(d_slots_glob);
    cf(d_bidir_mask); cf(d_causal_mask);
    cf(d_ing_pos); cf(d_ing_slots_swa); cf(d_ing_slots_glob);
    cf(d_row_req_slots); cf(d_row_seg_start); cf(d_row_root_idx);
    cf(d_draft_row_map); cf(d_slot_prefix_lens);
    cf(d_batch_sel_meta); cf(d_batch_proposals);
    cf(d_topk_s1_val); cf(d_topk_s1_idx); cf(d_topk_s1_lse);
    cf(d_cand_unary); cf(d_cand_ids); cf(d_row_mass);
    cf(d_cand_probs); cf(d_sel_hidden); cf(d_proposal);
    cf(d_xq); cf(d_x_rot_f16); cf(d_w_unpack_scratch);
    if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
  }

  ~Impl() {
    if (prof_enabled && (prof_prop_calls > 0 || prof_ing_calls > 0)) {
      const char* names[14] = {
          "Ingest_FC", "Ingest_KV", "MaskFill", "Conv_Proj",
          "Conv_Op", "QKV_Lin", "Attn", "Wo_Lin",
          "FFN_GateUp", "FFN_Down", "LMHead", "SelHidden",
          "TopK", "Selector"};
      const double denom = static_cast<double>(std::max<uint64_t>(1, prof_prop_calls));
      double prop_sum = 0.0;
      for (int i = 2; i < 14; ++i) prop_sum += prof_ms[i];
      std::printf("[DF-PROF] propose_calls=%llu ingest_calls=%llu | avg_propose=%.2f ms/rnd (avg_ingest=%.2f ms/call):\n",
                  static_cast<unsigned long long>(prof_prop_calls),
                  static_cast<unsigned long long>(prof_ing_calls),
                  prop_sum / denom,
                  (prof_ms[0] + prof_ms[1]) / static_cast<double>(std::max<uint64_t>(1, prof_ing_calls)));
      for (int i = 0; i < 14; ++i) {
        const double d = (i < 2) ? static_cast<double>(std::max<uint64_t>(1, prof_ing_calls)) : denom;
        const double pct = (i < 2) ? 0.0 : (prop_sum > 0.0 ? 100.0 * prof_ms[i] / prop_sum : 0.0);
        std::printf("  %-12s %7.3f ms (%5.1f%%)\n", names[i], prof_ms[i] / d, pct);
      }
    }
    cleanup();
  }

  kern::gpu::FitqAct128* fitq_xq_dst(bool vtq_r64) const {
    return (!vtq_r64 && !fitq_uses_wmma) ? d_xq : nullptr;
  }

  __half* rot_f16_dst(bool vtq_r64) const {
    return (use_wmma_fp16 && (vtq_r64 || fitq_uses_wmma)) ? d_x_rot_f16 : nullptr;
  }

  void quant_act(const float* d_in, int ncols, int M, bool vtq_r64 = false) {
    kern::gpu::launch_quantize_fitq_act(stream, d_in, ncols, M, ncols,
                                        fitq_xq_dst(vtq_r64),
                                        nullptr, nullptr,
                                        rot_f16_dst(vtq_r64),
                                        vtq_r64);
  }

  void df_pt0() {
    if (prof_enabled) (void)cudaEventRecord(prof_ev0, stream);
  }
  void df_pt1(int bucket) {
    if (prof_enabled) {
      (void)cudaEventRecord(prof_ev1, stream);
      (void)cudaEventSynchronize(prof_ev1);
      float ms = 0.0f;
      (void)cudaEventElapsedTime(&ms, prof_ev0, prof_ev1);
      prof_ms[static_cast<size_t>(bucket)] += static_cast<double>(ms);
    }
  }

  DFlashSharedActState rmsnorm_and_quant(const float* d_in, const float* d_norm_w, int D, int M, float* d_out,
                                         bool need_fitq_act, bool vtq_r64 = false,
                                         bool want_f16_act = false, bool write_f32 = true) {
    DFlashSharedActState st;
    if (need_fitq_act && (D % 128 == 0)) {
      kern::gpu::FitqAct128* xq_dst = fitq_xq_dst(vtq_r64);
      __half* f16_dst = rot_f16_dst(vtq_r64);
      kern::gpu::launch_rmsnorm_and_fitq_act(stream, d_in, D, d_norm_w, D, M, spec.rms_eps,
                                             /*add_unit_offset=*/false, write_f32 ? d_out : nullptr, D, nullptr, 0,
                                             xq_dst,
                                             nullptr, nullptr,
                                             f16_dst,
                                             vtq_r64);
      st.xq_fitq = (xq_dst != nullptr);
      if (f16_dst != nullptr) {
        st.f16 = vtq_r64 ? DFlashActF16Kind::VtqRot64 : DFlashActF16Kind::FitqRot128;
      }
    } else {
      const bool emit_f32 = write_f32 || need_fitq_act;
      const bool emit_raw_f16 = want_f16_act && use_wmma_fp16;
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, stream>>>(
          d_in, D, d_norm_w, D, spec.rms_eps, /*add_unit_offset=*/false,
          emit_f32 ? d_out : nullptr, D, nullptr, 0,
          emit_raw_f16 ? d_x_rot_f16 : nullptr);
      if (emit_raw_f16) st.f16 = DFlashActF16Kind::RawF16;
      if (need_fitq_act) {
        quant_act(d_out, D, M, vtq_r64);
        if (fitq_xq_dst(vtq_r64) != nullptr) st.xq_fitq = true;
        if (rot_f16_dst(vtq_r64) != nullptr) {
          st.f16 = vtq_r64 ? DFlashActF16Kind::VtqRot64 : DFlashActF16Kind::FitqRot128;
        }
      }
    }
    return st;
  }

  void prepare_shared_act(uint32_t weight_type, const float* d_in, int ncols, int M, DFlashSharedActState& st) {
    const DFlashActPrepPlan plan =
        plan_dflash_shared_act(weight_type, use_wmma_fp16, fitq_uses_wmma, d_xq != nullptr, st);
    if (plan.run_quant_act) {
      quant_act(d_in, ncols, M, plan.quant_vtq_r64);
    } else if (plan.run_cast_raw_f16) {
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(stream, d_in, ncols, M, ncols, d_x_rot_f16);
    }
  }

  void linear_prequant(const DeviceWeight2D& w, const float* d_in, int M, float* d_out,
                       bool pre_cast_f16 = false, bool prefer_two_term = true) {
    if (df_needs_f16_act(w.type) && use_wmma_fp16 && !pre_cast_f16) {
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(stream, d_in, w.ncols, M, w.ncols, d_x_rot_f16);
    }
    kern::gpu::launch_dense_linear_segs_cuda(
        stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
        d_in, w.ncols, d_xq, nullptr, nullptr, M,
        kern::gpu::OutSeg4::single(d_out, w.nrows, w.nrows, w.scale2),
        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
        use_wmma_fp16 ? d_x_rot_f16 : nullptr, /*force_wmma_fp16=*/false,
        d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp,
        prefer_two_term);
  }

  void linear_prequant_2seg(const DeviceWeight2D& w, const float* d_in, int M,
                            float* d_out0, int rows0,
                            float* d_out1, int rows1,
                            bool pre_cast_f16 = false, bool prefer_two_term = true) {
    if (df_needs_f16_act(w.type) && use_wmma_fp16 && !pre_cast_f16) {
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(stream, d_in, w.ncols, M, w.ncols, d_x_rot_f16);
    }
    const int eff_rows = rows0 + rows1;
    kern::gpu::OutSeg4 segs;
    segs.y[0] = d_out0; segs.end_row[0] = rows0;    segs.ldy[0] = rows0; segs.scale[0] = w.scale2;
    segs.y[1] = d_out1; segs.end_row[1] = eff_rows; segs.ldy[1] = rows1; segs.scale[1] = w.scale2_seg1;
    segs.nseg = 2;
    kern::gpu::launch_dense_linear_segs_cuda(stream, w.type, w.d_ptr, w.row_bytes, eff_rows, w.ncols,
                                             d_in, w.ncols,
                                             d_xq,
                                             nullptr, nullptr, M, segs,
                                             /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                             use_wmma_fp16 ? d_x_rot_f16 : nullptr, /*force_wmma_fp16=*/false,
                                             d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp,
                                             prefer_two_term);
  }

  void linear_prequant_3seg(const DeviceWeight2D& w, const float* d_in, int M,
                            float* d_out0, int rows0,
                            float* d_out1, int rows1,
                            float* d_out2, int rows2,
                            bool pre_cast_f16 = false, bool prefer_two_term = true) {
    if (df_needs_f16_act(w.type) && use_wmma_fp16 && !pre_cast_f16) {
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(stream, d_in, w.ncols, M, w.ncols, d_x_rot_f16);
    }
    const int eff_rows = rows0 + rows1 + rows2;
    kern::gpu::OutSeg4 segs;
    segs.y[0] = d_out0; segs.end_row[0] = rows0;         segs.ldy[0] = rows0; segs.scale[0] = w.scale2;
    segs.y[1] = d_out1; segs.end_row[1] = rows0 + rows1; segs.ldy[1] = rows1; segs.scale[1] = w.scale2_seg1;
    segs.y[2] = d_out2; segs.end_row[2] = eff_rows;      segs.ldy[2] = rows2; segs.scale[2] = w.scale2_seg2;
    segs.nseg = 3;
    kern::gpu::launch_dense_linear_segs_cuda(stream, w.type, w.d_ptr, w.row_bytes, eff_rows, w.ncols,
                                             d_in, w.ncols,
                                             d_xq,
                                             nullptr, nullptr, M, segs,
                                             /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                             use_wmma_fp16 ? d_x_rot_f16 : nullptr, /*force_wmma_fp16=*/false,
                                             d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp,
                                             prefer_two_term);
  }

  void linear_shared(const DeviceWeight2D& w, const float* d_in, int M, float* d_out, DFlashSharedActState& st,
                     bool prefer_two_term = true) {
    prepare_shared_act(w.type, d_in, w.ncols, M, st);
    linear_prequant(w, d_in, M, d_out, /*pre_cast_f16=*/true, prefer_two_term);
  }

  void linear_shared_2seg(const DeviceWeight2D& w, const float* d_in, int M,
                          float* d_out0, int rows0,
                          float* d_out1, int rows1,
                          DFlashSharedActState& st, bool prefer_two_term = true) {
    prepare_shared_act(w.type, d_in, w.ncols, M, st);
    linear_prequant_2seg(w, d_in, M, d_out0, rows0, d_out1, rows1, /*pre_cast_f16=*/true, prefer_two_term);
  }

  void linear_shared_3seg(const DeviceWeight2D& w, const float* d_in, int M,
                          float* d_out0, int rows0,
                          float* d_out1, int rows1,
                          float* d_out2, int rows2,
                          DFlashSharedActState& st, bool prefer_two_term = true) {
    prepare_shared_act(w.type, d_in, w.ncols, M, st);
    linear_prequant_3seg(w, d_in, M, d_out0, rows0, d_out1, rows1, d_out2, rows2, /*pre_cast_f16=*/true, prefer_two_term);
  }

  void linear_proj(const DeviceWeight2D& w, const float* d_in, int M, float* d_out,
                   bool pre_cast_f16 = false, bool prefer_two_term = true) {
    if (df_is_trellis128(w.type)) {
      quant_act(d_in, w.ncols, M, df_is_vtq(w.type));
    }
    linear_prequant(w, d_in, M, d_out, pre_cast_f16, prefer_two_term);
  }

  void sync_slot_page_table_h2d(int slot_id) {
    if (!kv_pool || !d_page_table || !h_page_table_pin) return;
    const auto pt = kv_pool->slot_page_table(slot_id);
    int32_t* dst = h_page_table_pin + static_cast<size_t>(slot_id) * page_table_stride;
    const size_t n = std::min<size_t>(pt.size(), static_cast<size_t>(page_table_stride));
    if (n > 0) std::memcpy(dst, pt.data(), n * sizeof(int32_t));
    if (n < static_cast<size_t>(page_table_stride)) {
      std::memset(dst + n, 0, (static_cast<size_t>(page_table_stride) - n) * sizeof(int32_t));
    }
    AXD_DF_CK(cudaMemcpyAsync(d_page_table + static_cast<size_t>(slot_id) * page_table_stride,
                              dst, static_cast<size_t>(page_table_stride) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
  }

  void execute_glob_page_copies(std::span<const engine::KvPageCopyOp> copies) {
    if (copies.empty() || !d_glob_layer_ptrs || n_glob_layers_dev <= 0) return;
    size_t idx = 0;
    while (idx < copies.size()) {
      int n_pairs = 0;
      while (idx < copies.size()) {
        const auto& op = copies[idx];
        const int cnt = std::clamp(op.num_tokens, 0, engine::kKvPageTokens);
        if (n_pairs + cnt > copy_pairs_cap) break;
        const int src_base = op.src_page * engine::kKvPageTokens;
        const int dst_base = op.dst_page * engine::kKvPageTokens;
        for (int t = 0; t < cnt; ++t) {
          h_copy_pairs_pin[n_pairs++] = make_int2(src_base + t, dst_base + t);
        }
        ++idx;
      }
      if (n_pairs > 0) {
        AXD_DF_CK(cudaMemcpyAsync(d_copy_pairs, h_copy_pairs_pin,
                                  static_cast<size_t>(n_pairs) * sizeof(int2),
                                  cudaMemcpyHostToDevice, stream));
        kern::gpu::launch_copy_kv_pairs_all_layers(
            kv_mode, stream, d_glob_layer_ptrs, n_glob_layers_dev, spec.kv_dim(), d_copy_pairs, n_pairs);
        AXD_DF_CK(cudaStreamSynchronize(stream));
      }
    }
  }

  void ingest_chunk_internal(const uint16_t* d_taps_bf16,
                             const int32_t* h_indices_or_null,
                             int row_offset,
                             int start_pos,
                             int chunk,
                             int slot_id = 0,
                             const int32_t* h_positions_or_null = nullptr,
                             const int32_t* h_swa_slots_or_null = nullptr,
                             const int32_t* h_glob_slots_or_null = nullptr) {
    if (chunk <= 0) return;
    const int concat_d = spec.concat_tap_dim();
    if (h_indices_or_null || h_positions_or_null || h_swa_slots_or_null || h_glob_slots_or_null) {
      if (row_idx_event_pending) {
        AXD_DF_CK(cudaEventSynchronize(ev_row_idx_done));
        row_idx_event_pending = false;
      }
      if (h_indices_or_null) {
        std::memcpy(h_row_idx_pin, h_indices_or_null, static_cast<size_t>(chunk) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(d_row_idx, h_row_idx_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream));
      }
      if (h_positions_or_null) {
        std::memcpy(h_ing_pos_pin, h_positions_or_null, static_cast<size_t>(chunk) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(d_ing_pos, h_ing_pos_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream));
      }
      if (h_swa_slots_or_null) {
        std::memcpy(h_ing_swa_pin, h_swa_slots_or_null, static_cast<size_t>(chunk) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(d_ing_slots_swa, h_ing_swa_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream));
      }
      if (h_glob_slots_or_null) {
        std::memcpy(h_ing_glob_pin, h_glob_slots_or_null, static_cast<size_t>(chunk) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(d_ing_slots_glob, h_ing_glob_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream));
      }
      AXD_DF_CK(cudaEventRecord(ev_row_idx_done, stream));
      row_idx_event_pending = true;
    }
    df_pt0();
    const bool fc_f16 = df_needs_f16_act(w_fc.type) && use_wmma_fp16;
    const bool fc_skip_f32 = df_is_nvfp4_sp(w_fc) && can_skip_f32_nvfp4;
    const int tot = chunk * concat_d;
    k_unpack_bf16_taps<<<(tot + 255) / 256, 256, 0, stream>>>(
        d_taps_bf16, h_indices_or_null ? d_row_idx : nullptr, row_offset, chunk, concat_d,
        fc_skip_f32 ? nullptr : d_tap_f32, fc_f16 ? d_x_rot_f16 : nullptr);

    linear_proj(w_fc, d_tap_f32, chunk, d_fc_out, /*pre_cast_f16=*/fc_f16, /*prefer_two_term=*/(chunk <= 32));
    df_pt1(0);  // Ingest_FC

    df_pt0();
    const uint32_t kv_t = layers[0].wqkv.d_ptr
                              ? layers[0].wqkv.type
                              : (layers[0].wkv.d_ptr ? layers[0].wkv.type : layers[0].wk.type);
    const bool kv_is_tr = df_is_trellis128(kv_t);
    const bool kv_is_f16 = df_needs_f16_act(kv_t) && use_wmma_fp16;
    DFlashSharedActState kv_st = rmsnorm_and_quant(d_fc_out, d_hidden_norm, spec.n_embd, chunk, d_ctx_feat,
                                                   kv_is_tr, df_is_vtq(kv_t),
                                                   /*want_f16_act=*/kv_is_f16, /*write_f32=*/true);

    const int kv_items = chunk * spec.n_head_kv;
    const int kv_grid = std::min(1024, (kv_items + 7) / 8);

    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      if (!h_positions_or_null && !lg.is_sliding && !kv_pool && start_pos + chunk > lg.kv_cap_tokens) {
        vx::fail("DFlashDrafter: context overflow at pos {} (cap={})", start_pos + chunk, lg.kv_cap_tokens);
      }
      const bool ing_kv_2t = (chunk <= 32);
      if (lg.wqkv.d_ptr != nullptr) {
        linear_shared_2seg(lg.wqkv, d_ctx_feat, chunk, d_k_raw, spec.kv_dim(), d_v_raw, spec.kv_dim(), kv_st, ing_kv_2t);
      } else if (lg.wkv.d_ptr != nullptr) {
        linear_shared_2seg(lg.wkv, d_ctx_feat, chunk, d_k_raw, spec.kv_dim(), d_v_raw, spec.kv_dim(), kv_st, ing_kv_2t);
      } else {
        linear_shared(lg.wk, d_ctx_feat, chunk, d_k_raw, kv_st, ing_kv_2t);
        linear_shared(lg.wv, d_ctx_feat, chunk, d_v_raw, kv_st, ing_kv_2t);
      }

      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      const int swa_base = lg.is_sliding ? (slot_id * lg.swa_ring_cap) : 0;
      const int32_t* d_pos_arg = h_positions_or_null ? d_ing_pos : nullptr;
      const int32_t* d_slot_arg = lg.is_sliding ? (h_swa_slots_or_null ? d_ing_slots_swa : nullptr)
                                                : (h_glob_slots_or_null ? d_ing_slots_glob : nullptr);
      launch_ctx_kv_prep_mode(
          kv_mode, stream, kv_grid,
          d_k_raw, d_v_raw, lg.d_k_norm,
          chunk, spec.n_head_kv, spec.head_dim, spec.rope_base, spec.rms_eps,
          lg.is_sliding, ring_or_cap, start_pos, swa_base,
          d_pos_arg, d_slot_arg,
          lg.d_k_cache, lg.d_v_cache, lg.d_k_scale, lg.d_v_scale);
    }
    df_pt1(1);  // Ingest_KV
    if (prof_enabled) ++prof_ing_calls;
  }
};

DFlashDrafter::DFlashDrafter(const vx::gguf::ModelFiles& mf,
                             engine::HybridDenseEngine& target,
                             int device,
                             int max_context)
    : impl_(std::make_unique<Impl>(mf, target, device, max_context)) {}

DFlashDrafter::~DFlashDrafter() = default;

const DFlashSpec& DFlashDrafter::spec() const { return impl_->spec; }
int DFlashDrafter::block_size() const { return impl_->spec.block_size; }
bool DFlashDrafter::has_candidate_selector() const { return impl_->has_selector; }
int DFlashDrafter::selector_top_k() const { return impl_->spec.selector_top_k; }
bool DFlashDrafter::supports_sparse_proposal() const { return true; }
int DFlashDrafter::proposal_top_k() const { return impl_->proposal_top_k_val; }
int DFlashDrafter::max_slots() const { return impl_->max_slots; }
int DFlashDrafter::max_batched_rows() const { return impl_->max_spec_rows; }
const engine::KvPagePool* DFlashDrafter::kv_pool() const { return impl_->kv_pool.get(); }
vx::KvMode DFlashDrafter::kv_mode() const { return impl_->kv_mode; }
int DFlashDrafter::committed_len() const { return slot_committed_len(0); }
int DFlashDrafter::slot_committed_len(int slot_id) const {
  if (slot_id < 0 || slot_id >= impl_->max_slots) return 0;
  return impl_->slot_len[static_cast<size_t>(slot_id)];
}
double DFlashDrafter::total_draft_ms() const { return impl_->total_ms; }
double DFlashDrafter::last_propose_ms() const { return impl_->last_prop_ms; }
uint64_t DFlashDrafter::draft_calls() const { return impl_->calls; }

void DFlashDrafter::reset_slot(int slot_id) {
  if (slot_id < 0 || slot_id >= impl_->max_slots) return;
  const size_t s = static_cast<size_t>(slot_id);
  const bool had_data = (impl_->slot_max_since_reset[s] > 0);
  impl_->slot_len[s] = 0;
  impl_->slot_max_since_reset[s] = 0;
  impl_->slot_min_valid_pos[s] = 0;
  if (impl_->kv_pool) {
    impl_->kv_pool->release_slot(slot_id);
  }
  if (had_data && impl_->max_slots > 1) {
    AXD_DF_CK(cudaSetDevice(impl_->device));
    for (auto& lg : impl_->layers) {
      if (!lg.is_sliding || lg.swa_ring_cap <= 0) continue;
      const size_t tok_off = static_cast<size_t>(slot_id * lg.swa_ring_cap);
      const size_t n_tok = static_cast<size_t>(lg.swa_ring_cap);
      if (vx::is_nvfp4_kv(impl_->kv_mode)) {
        const size_t qb = static_cast<size_t>(impl_->spec.kv_dim() / 2);
        const size_t sb = static_cast<size_t>(impl_->spec.kv_dim() / 16);
        AXD_DF_CK(cudaMemsetAsync(static_cast<uint8_t*>(lg.d_k_cache) + tok_off * qb, 0, n_tok * qb, impl_->stream));
        AXD_DF_CK(cudaMemsetAsync(static_cast<uint8_t*>(lg.d_v_cache) + tok_off * qb, 0, n_tok * qb, impl_->stream));
        AXD_DF_CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(lg.d_k_scale) + tok_off * sb, 0, n_tok * sb, impl_->stream));
        AXD_DF_CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(lg.d_v_scale) + tok_off * sb, 0, n_tok * sb, impl_->stream));
      } else if (impl_->kv_int8) {
        const size_t qb = static_cast<size_t>(impl_->spec.kv_dim()) * sizeof(int8_t);
        const size_t sb = static_cast<size_t>(impl_->spec.n_head_kv) * sizeof(__half);
        AXD_DF_CK(cudaMemsetAsync(static_cast<uint8_t*>(lg.d_k_cache) + tok_off * qb, 0, n_tok * qb, impl_->stream));
        AXD_DF_CK(cudaMemsetAsync(static_cast<uint8_t*>(lg.d_v_cache) + tok_off * qb, 0, n_tok * qb, impl_->stream));
        AXD_DF_CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(lg.d_k_scale) + tok_off * sb, 0, n_tok * sb, impl_->stream));
        AXD_DF_CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(lg.d_v_scale) + tok_off * sb, 0, n_tok * sb, impl_->stream));
      } else {
        const size_t qb = static_cast<size_t>(impl_->spec.kv_dim()) * sizeof(__half);
        AXD_DF_CK(cudaMemsetAsync(static_cast<uint8_t*>(lg.d_k_cache) + tok_off * qb, 0, n_tok * qb, impl_->stream));
        AXD_DF_CK(cudaMemsetAsync(static_cast<uint8_t*>(lg.d_v_cache) + tok_off * qb, 0, n_tok * qb, impl_->stream));
      }
    }
  }
}

void DFlashDrafter::reset_kv() {
  for (int s = 0; s < impl_->max_slots; ++s) reset_slot(s);
  for (auto& sn : impl_->swa_snaps) {
    sn.valid = false;
    sn.prefix_tokens.clear();
    sn.snap_start_pos = 0;
    sn.snap_len = 0;
  }
}

void DFlashDrafter::truncate_slot(int slot_id, int new_len) {
  if (slot_id < 0 || slot_id >= impl_->max_slots) return;
  const size_t s = static_cast<size_t>(slot_id);
  impl_->slot_len[s] = std::clamp(new_len, 0, impl_->slot_len[s]);
  if (impl_->kv_pool) {
    AXD_DF_CK(cudaSetDevice(impl_->device));
    impl_->kv_pool->truncate_slot(slot_id, impl_->slot_len[s]);
    impl_->sync_slot_page_table_h2d(slot_id);
  }
}

void DFlashDrafter::truncate_kv(int new_len) {
  truncate_slot(0, new_len);
}

bool DFlashDrafter::fork_slot(int src_slot, int dst_slot) {
  if (src_slot < 0 || src_slot >= impl_->max_slots ||
      dst_slot < 0 || dst_slot >= impl_->max_slots || src_slot == dst_slot) {
    return false;
  }
  AXD_DF_CK(cudaSetDevice(impl_->device));
  if (impl_->kv_pool) {
    std::vector<engine::KvPageCopyOp> fcopies;
    if (!impl_->kv_pool->fork_slot(src_slot, dst_slot, &fcopies)) return false;
    impl_->execute_glob_page_copies(fcopies);
    impl_->sync_slot_page_table_h2d(dst_slot);
  }
  const size_t src = static_cast<size_t>(src_slot);
  const size_t dst = static_cast<size_t>(dst_slot);
  impl_->slot_len[dst] = impl_->slot_len[src];
  impl_->slot_max_since_reset[dst] = impl_->slot_max_since_reset[src];
  impl_->slot_min_valid_pos[dst] = impl_->slot_min_valid_pos[src];

  if (impl_->d_swa_layer_ptrs && impl_->n_swa_layers_dev > 0) {
    int swa_ring = 0;
    for (const auto& lg : impl_->layers) {
      if (lg.is_sliding) { swa_ring = lg.swa_ring_cap; break; }
    }
    const int n_valid = std::min(impl_->slot_len[src], swa_ring);
    if (n_valid > 0 && n_valid <= impl_->copy_pairs_cap) {
      const int start_p = impl_->slot_len[src] - n_valid;
      for (int i = 0; i < n_valid; ++i) {
        const int r = (start_p + i) % swa_ring;
        impl_->h_copy_pairs_pin[i] = make_int2(src_slot * swa_ring + r, dst_slot * swa_ring + r);
      }
      AXD_DF_CK(cudaMemcpyAsync(impl_->d_copy_pairs, impl_->h_copy_pairs_pin,
                                static_cast<size_t>(n_valid) * sizeof(int2),
                                cudaMemcpyHostToDevice, impl_->stream));
      kern::gpu::launch_copy_kv_pairs_all_layers(
          impl_->kv_mode, impl_->stream, impl_->d_swa_layer_ptrs,
          impl_->n_swa_layers_dev, impl_->spec.kv_dim(), impl_->d_copy_pairs, n_valid);
      AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
    }
  }
  return true;
}

void DFlashDrafter::cache_slot_swa_snapshot(int slot_id, std::span<const int32_t> prefix_tokens) {
  if (impl_->max_slots <= 1 || !all_layers_swa() || !impl_->d_swa_layer_ptrs || impl_->n_swa_layers_dev <= 0) return;
  if (slot_id < 0 || slot_id >= impl_->max_slots) return;
  const int end_pos = static_cast<int>(prefix_tokens.size());
  if (end_pos < engine::kKvPageTokens || impl_->slot_len[static_cast<size_t>(slot_id)] != end_pos) return;

  const int swa_ring = impl_->layers[0].swa_ring_cap;
  const int snap_base = impl_->layers[0].snap_base;
  if (swa_ring <= 0 || snap_base <= 0) return;

  const int valid_from = std::max(0, impl_->slot_min_valid_pos[static_cast<size_t>(slot_id)]);
  const int snap_start = std::max(valid_from, end_pos - swa_ring);
  const int snap_len = end_pos - snap_start;
  if (snap_len <= 0 || snap_len > swa_ring || snap_len > impl_->copy_pairs_cap) return;

  int target_idx = -1;
  for (int i = 0; i < Impl::kNumDfSwaSnaps; ++i) {
    const auto& sn = impl_->swa_snaps[static_cast<size_t>(i)];
    if (sn.valid && static_cast<int>(sn.prefix_tokens.size()) == end_pos &&
        std::memcmp(sn.prefix_tokens.data(), prefix_tokens.data(), static_cast<size_t>(end_pos) * sizeof(int32_t)) == 0) {
      target_idx = i;
      break;
    }
  }
  if (target_idx < 0) {
    for (int i = 0; i < Impl::kNumDfSwaSnaps; ++i) {
      if (!impl_->swa_snaps[static_cast<size_t>(i)].valid) {
        target_idx = i;
        break;
      }
    }
  }
  if (target_idx < 0) {
    target_idx = 0;
    for (int i = 1; i < Impl::kNumDfSwaSnaps; ++i) {
      if (impl_->swa_snaps[static_cast<size_t>(i)].last_use <
          impl_->swa_snaps[static_cast<size_t>(target_idx)].last_use) {
        target_idx = i;
      }
    }
  }

  AXD_DF_CK(cudaSetDevice(impl_->device));
  const int dst_off = snap_base + target_idx * swa_ring;
  for (int i = 0; i < snap_len; ++i) {
    const int r = (snap_start + i) % swa_ring;
    impl_->h_copy_pairs_pin[i] = make_int2(slot_id * swa_ring + r, dst_off + i);
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_copy_pairs, impl_->h_copy_pairs_pin,
                            static_cast<size_t>(snap_len) * sizeof(int2),
                            cudaMemcpyHostToDevice, impl_->stream));
  kern::gpu::launch_copy_kv_pairs_all_layers(
      impl_->kv_mode, impl_->stream, impl_->d_swa_layer_ptrs,
      impl_->n_swa_layers_dev, impl_->spec.kv_dim(), impl_->d_copy_pairs, snap_len);
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));

  auto& sn = impl_->swa_snaps[static_cast<size_t>(target_idx)];
  sn.valid = true;
  sn.last_use = ++impl_->swa_snap_clock;
  sn.prefix_tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
  sn.snap_start_pos = snap_start;
  sn.snap_len = snap_len;
}

bool DFlashDrafter::restore_slot_swa_snapshot(int slot_id, std::span<const int32_t> matched_prefix) {
  if (impl_->max_slots <= 1 || !all_layers_swa() || !impl_->d_swa_layer_ptrs || impl_->n_swa_layers_dev <= 0) {
    return false;
  }
  if (slot_id < 0 || slot_id >= impl_->max_slots || matched_prefix.empty()) return false;
  const int want_end = static_cast<int>(matched_prefix.size());
  const int swa_ring = impl_->layers[0].swa_ring_cap;
  const int snap_base = impl_->layers[0].snap_base;
  if (swa_ring <= 0 || snap_base <= 0) return false;

  const int need_start = std::max(0, want_end - impl_->spec.sliding_window);
  int best_idx = -1;
  int best_slack = 0x7FFFFFFF;
  for (int i = 0; i < Impl::kNumDfSwaSnaps; ++i) {
    const auto& sn = impl_->swa_snaps[static_cast<size_t>(i)];
    if (!sn.valid || static_cast<int>(sn.prefix_tokens.size()) < want_end) continue;
    if (sn.snap_start_pos > need_start || (sn.snap_start_pos + sn.snap_len) < want_end) continue;
    if (std::memcmp(sn.prefix_tokens.data(), matched_prefix.data(),
                    static_cast<size_t>(want_end) * sizeof(int32_t)) != 0) {
      continue;
    }
    const int slack = static_cast<int>(sn.prefix_tokens.size()) - want_end;
    if (slack < best_slack) {
      best_slack = slack;
      best_idx = i;
      if (slack == 0) break;
    }
  }
  if (best_idx < 0) return false;

  auto& sn = impl_->swa_snaps[static_cast<size_t>(best_idx)];
  const int copy_start = std::max(sn.snap_start_pos, want_end - swa_ring);
  const int copy_len = want_end - copy_start;
  if (copy_len <= 0 || copy_len > impl_->copy_pairs_cap) return false;

  AXD_DF_CK(cudaSetDevice(impl_->device));
  const int src_off = snap_base + best_idx * swa_ring + (copy_start - sn.snap_start_pos);
  for (int i = 0; i < copy_len; ++i) {
    const int r = (copy_start + i) % swa_ring;
    impl_->h_copy_pairs_pin[i] = make_int2(src_off + i, slot_id * swa_ring + r);
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_copy_pairs, impl_->h_copy_pairs_pin,
                            static_cast<size_t>(copy_len) * sizeof(int2),
                            cudaMemcpyHostToDevice, impl_->stream));
  kern::gpu::launch_copy_kv_pairs_all_layers(
      impl_->kv_mode, impl_->stream, impl_->d_swa_layer_ptrs,
      impl_->n_swa_layers_dev, impl_->spec.kv_dim(), impl_->d_copy_pairs, copy_len);
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));

  sn.last_use = ++impl_->swa_snap_clock;
  const size_t s = static_cast<size_t>(slot_id);
  impl_->slot_len[s] = want_end;
  impl_->slot_min_valid_pos[s] = copy_start;
  impl_->slot_max_since_reset[s] = std::max(impl_->slot_max_since_reset[s], want_end);
  return true;
}

bool DFlashDrafter::all_layers_swa() const {
  if (impl_->layers.empty()) return false;
  for (const auto& lg : impl_->layers) {
    if (!lg.is_sliding || lg.swa_ring_cap <= 0) return false;
  }
  return true;
}

int DFlashDrafter::swa_tail_keep_tokens() const {
  if (!all_layers_swa()) return 0;
  int cap = impl_->layers[0].swa_ring_cap;
  for (const auto& lg : impl_->layers) {
    cap = std::min(cap, lg.swa_ring_cap);
  }
  return std::max(cap, impl_->spec.sliding_window);
}

bool DFlashDrafter::can_reuse_slot_prefix(int slot_id, int prefix_len) const {
  if (slot_id < 0 || slot_id >= impl_->max_slots) return false;
  const size_t s = static_cast<size_t>(slot_id);
  if (prefix_len <= 0 || prefix_len > impl_->slot_len[s] || prefix_len >= impl_->max_context) {
    return false;
  }
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (!lg.is_sliding) {
      if (impl_->slot_min_valid_pos[s] > 0) return false;
      continue;
    }
    const int overwritten_end = std::max(impl_->slot_min_valid_pos[s],
                                         std::max(0, impl_->slot_max_since_reset[s] - lg.swa_ring_cap));
    const int oldest_needed = std::max(0, prefix_len - impl_->spec.sliding_window + 1);
    if (overwritten_end > oldest_needed) return false;
  }
  return true;
}

bool DFlashDrafter::can_reuse_kv_prefix(int prefix_len) const {
  return can_reuse_slot_prefix(0, prefix_len);
}

void DFlashDrafter::ingest_slot_contiguous_taps(int slot_id,
                                                const uint16_t* d_taps_bf16,
                                                int start_pos,
                                                int num_tokens) {
  if (!d_taps_bf16 || num_tokens <= 0 || slot_id < 0 || slot_id >= impl_->max_slots) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));
  const size_t s = static_cast<size_t>(slot_id);

  if (start_pos > impl_->slot_len[s]) {
    impl_->slot_min_valid_pos[s] = std::max(impl_->slot_min_valid_pos[s], start_pos);
  }
  std::vector<int32_t> glob_slots;
  if (impl_->kv_pool) {
    if (start_pos < impl_->kv_pool->slot_seq_len(slot_id)) {
      impl_->kv_pool->truncate_slot(slot_id, start_pos);
    }
    const int cur_pool_len = impl_->kv_pool->slot_seq_len(slot_id);
    std::vector<engine::KvPageCopyOp> copies;
    if (!impl_->kv_pool->ensure_capacity(slot_id, start_pos + num_tokens, &copies)) {
      vx::fail("DFlashDrafter: paged KV pool out of pages on slot {}", slot_id);
    }
    const int commit_cnt = (start_pos + num_tokens) - cur_pool_len;
    if (commit_cnt > 0) {
      std::vector<int32_t> dummy_toks(static_cast<size_t>(commit_cnt), 0);
      impl_->kv_pool->commit_tokens(slot_id, dummy_toks);
    }
    impl_->execute_glob_page_copies(copies);
    impl_->sync_slot_page_table_h2d(slot_id);
    const auto pt = impl_->kv_pool->slot_page_table(slot_id);
    glob_slots.resize(static_cast<size_t>(num_tokens));
    for (int i = 0; i < num_tokens; ++i) {
      const int pos = start_pos + i;
      glob_slots[static_cast<size_t>(i)] =
          pt[static_cast<size_t>(pos >> engine::kKvPageShift)] * engine::kKvPageTokens + (pos & engine::kKvPageMask);
    }
  }
  for (int off = 0; off < num_tokens; off += kIngestChunk) {
    const int chunk = std::min(kIngestChunk, num_tokens - off);
    impl_->ingest_chunk_internal(d_taps_bf16, nullptr, off, start_pos + off, chunk, slot_id,
                                 nullptr, nullptr,
                                 glob_slots.empty() ? nullptr : (glob_slots.data() + off));
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;
  impl_->slot_len[s] = start_pos + num_tokens;
  impl_->slot_max_since_reset[s] = std::max(impl_->slot_max_since_reset[s], impl_->slot_len[s]);
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_contiguous_taps(const uint16_t* d_taps_bf16, int start_pos, int num_tokens) {
  ingest_slot_contiguous_taps(0, d_taps_bf16, start_pos, num_tokens);
}

void DFlashDrafter::ingest_slot_indexed_taps(int slot_id,
                                             const uint16_t* d_taps_bf16,
                                             std::span<const int32_t> row_indices,
                                             int start_pos,
                                             bool sync_after) {
  if (!d_taps_bf16 || row_indices.empty() || slot_id < 0 || slot_id >= impl_->max_slots) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));
  const size_t s = static_cast<size_t>(slot_id);
  const int total = static_cast<int>(row_indices.size());

  std::vector<int32_t> glob_slots;
  if (impl_->kv_pool) {
    if (start_pos < impl_->kv_pool->slot_seq_len(slot_id)) {
      impl_->kv_pool->truncate_slot(slot_id, start_pos);
    }
    const int cur_pool_len = impl_->kv_pool->slot_seq_len(slot_id);
    std::vector<engine::KvPageCopyOp> copies;
    if (!impl_->kv_pool->ensure_capacity(slot_id, start_pos + total, &copies)) {
      vx::fail("DFlashDrafter: paged KV pool out of pages on slot {}", slot_id);
    }
    const int commit_cnt = (start_pos + total) - cur_pool_len;
    if (commit_cnt > 0) {
      std::vector<int32_t> dummy_toks(static_cast<size_t>(commit_cnt), 0);
      impl_->kv_pool->commit_tokens(slot_id, dummy_toks);
    }
    impl_->execute_glob_page_copies(copies);
    impl_->sync_slot_page_table_h2d(slot_id);
    const auto pt = impl_->kv_pool->slot_page_table(slot_id);
    glob_slots.resize(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) {
      const int pos = start_pos + i;
      glob_slots[static_cast<size_t>(i)] =
          pt[static_cast<size_t>(pos >> engine::kKvPageShift)] * engine::kKvPageTokens + (pos & engine::kKvPageMask);
    }
  }
  for (int off = 0; off < total; off += kIngestChunk) {
    const int chunk = std::min(kIngestChunk, total - off);
    impl_->ingest_chunk_internal(d_taps_bf16, row_indices.data() + off, 0, start_pos + off, chunk, slot_id,
                                 nullptr, nullptr,
                                 glob_slots.empty() ? nullptr : (glob_slots.data() + off));
  }
  if (sync_after) {
    AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
    impl_->row_idx_event_pending = false;
  }
  impl_->slot_len[s] = start_pos + total;
  impl_->slot_max_since_reset[s] = std::max(impl_->slot_max_since_reset[s], impl_->slot_len[s]);
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_indexed_taps(const uint16_t* d_taps_bf16,
                                        std::span<const int32_t> row_indices,
                                        int start_pos,
                                        bool sync_after) {
  ingest_slot_indexed_taps(0, d_taps_bf16, row_indices, start_pos, sync_after);
}

void DFlashDrafter::ingest_batched_taps(const uint16_t* d_taps_bf16,
                                        std::span<const BatchedDFlashTapSpan> spans,
                                        bool sync_after) {
  if (!d_taps_bf16 || spans.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  int swa_ring = 0;
  for (const auto& lg : impl_->layers) {
    if (lg.is_sliding) { swa_ring = lg.swa_ring_cap; break; }
  }

  std::vector<int32_t> flat_rows;
  std::vector<int32_t> flat_pos;
  std::vector<int32_t> flat_swa;
  std::vector<int32_t> flat_glob;
  flat_rows.reserve(64);
  flat_pos.reserve(64);
  if (swa_ring > 0) flat_swa.reserve(64);
  if (impl_->kv_pool) flat_glob.reserve(64);

  std::vector<engine::KvPageCopyOp> all_copies;
  std::vector<int> touched_slots;
  for (const auto& sp : spans) {
    if (sp.row_indices.empty() || sp.slot_id < 0 || sp.slot_id >= impl_->max_slots) continue;
    const int n = static_cast<int>(sp.row_indices.size());
    if (impl_->kv_pool) {
      if (sp.start_pos < impl_->kv_pool->slot_seq_len(sp.slot_id)) {
        impl_->kv_pool->truncate_slot(sp.slot_id, sp.start_pos);
      }
      const int cur_pool_len = impl_->kv_pool->slot_seq_len(sp.slot_id);
      std::vector<engine::KvPageCopyOp> slot_copies;
      if (!impl_->kv_pool->ensure_capacity(sp.slot_id, sp.start_pos + n, &slot_copies)) {
        vx::fail("DFlashDrafter::ingest_batched_taps: out of KV pages on slot {}", sp.slot_id);
      }
      all_copies.insert(all_copies.end(), slot_copies.begin(), slot_copies.end());
      const int commit_cnt = (sp.start_pos + n) - cur_pool_len;
      if (commit_cnt > 0) {
        std::vector<int32_t> dummy_toks(static_cast<size_t>(commit_cnt), 0);
        impl_->kv_pool->commit_tokens(sp.slot_id, dummy_toks);
      }
      touched_slots.push_back(sp.slot_id);
    }
  }
  if (!all_copies.empty()) {
    impl_->execute_glob_page_copies(all_copies);
  }
  for (int sid : touched_slots) {
    impl_->sync_slot_page_table_h2d(sid);
  }

  for (const auto& sp : spans) {
    if (sp.row_indices.empty() || sp.slot_id < 0 || sp.slot_id >= impl_->max_slots) continue;
    const size_t s = static_cast<size_t>(sp.slot_id);
    const int n = static_cast<int>(sp.row_indices.size());
    if (sp.start_pos > impl_->slot_len[s]) {
      impl_->slot_min_valid_pos[s] = std::max(impl_->slot_min_valid_pos[s], sp.start_pos);
    }
    const auto pt = impl_->kv_pool ? impl_->kv_pool->slot_page_table(sp.slot_id) : std::span<const int32_t>{};
    for (int i = 0; i < n; ++i) {
      const int pos = sp.start_pos + i;
      flat_rows.push_back(sp.row_indices[static_cast<size_t>(i)]);
      flat_pos.push_back(pos);
      if (swa_ring > 0) {
        flat_swa.push_back(sp.slot_id * swa_ring + (pos % swa_ring));
      }
      if (impl_->kv_pool) {
        flat_glob.push_back(
            pt[static_cast<size_t>(pos >> engine::kKvPageShift)] * engine::kKvPageTokens +
            (pos & engine::kKvPageMask));
      }
    }
    impl_->slot_len[s] = sp.start_pos + n;
    impl_->slot_max_since_reset[s] = std::max(impl_->slot_max_since_reset[s], impl_->slot_len[s]);
  }

  const int total = static_cast<int>(flat_rows.size());
  for (int off = 0; off < total; off += kIngestChunk) {
    const int chunk = std::min(kIngestChunk, total - off);
    impl_->ingest_chunk_internal(
        d_taps_bf16,
        flat_rows.data() + off,
        0,
        0,
        chunk,
        0,
        flat_pos.data() + off,
        flat_swa.empty() ? nullptr : (flat_swa.data() + off),
        flat_glob.empty() ? nullptr : (flat_glob.data() + off));
  }
  if (sync_after) {
    AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
    impl_->row_idx_event_pending = false;
  }
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::sync_stream() const {
  AXD_DF_CK(cudaSetDevice(impl_->device));
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;
}

void DFlashDrafter::propose_block(int32_t root_token,
                                  int verify_size,
                                  int32_t* draft_tokens_out,
                                  float* logits_out,
                                  float temperature,
                                  uint64_t rng_seed,
                                  int32_t* sparse_cand_ids_out,
                                  float* sparse_cand_probs_out,
                                  DFlashProposal* proposal_out,
                                  int max_draft_out,
                                  int slot_id) {
  if (verify_size <= 1) return;
  if (slot_id < 0 || slot_id >= impl_->max_slots) {
    vx::fail("DFlashDrafter::propose_block: slot_id {} out of [0, {})", slot_id, impl_->max_slots);
  }
  const int q_len = std::min(verify_size, impl_->spec.block_size);
  const int k_pfx = 1;
  const int n_draft_body = q_len - k_pfx;
  const int n_draft = (max_draft_out > 0 && max_draft_out < n_draft_body) ? max_draft_out : n_draft_body;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const auto& s = impl_->spec;
  const int start = impl_->slot_len[static_cast<size_t>(slot_id)];
  int swa_scratch_base = -1;
  int glob_scratch_base = -1;
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (lg.is_sliding) {
      if (swa_scratch_base < 0) swa_scratch_base = lg.scratch_base;
      if (lg.scratch_base + q_len > lg.kv_cap_tokens) {
        vx::fail("DFlashDrafter: sliding draft scratch overflow at layer {} (scratch={} + q_len={} > cap={})",
                 l, lg.scratch_base, q_len, lg.kv_cap_tokens);
      }
    } else {
      if (glob_scratch_base < 0) glob_scratch_base = lg.scratch_base;
      if (!impl_->kv_pool && (start < 0 || start + q_len > lg.kv_cap_tokens)) {
        vx::fail("DFlashDrafter: propose_block context overflow at layer {} (start={} + q_len={} > kv_cap={})",
                 l, start, q_len, lg.kv_cap_tokens);
      }
    }
  }
  if (swa_scratch_base < 0) swa_scratch_base = std::max(s.sliding_window, 512);
  if (glob_scratch_base < 0) glob_scratch_base = impl_->max_context;

  // 1) Stage root token embedding (zero-copy GPU gather when shared NVFP4 table is mapped!) & dynamic step metadata:
  const auto shared_embd = impl_->target.shared_token_embedding();
  const bool gpu_embd_gather =
      (shared_embd.d_weight != nullptr) &&
      (shared_embd.n_embd == s.n_embd) &&
      vx::quant::nvfp4::is_nvfp4(static_cast<int>(shared_embd.type)) &&
      ((s.n_embd & 63) == 0);
  if (gpu_embd_gather) {
    if (root_token < 0 || root_token >= shared_embd.n_vocab) {
      vx::fail("DFlashDrafter::propose_block: root_token {} out of [0, {})", root_token, shared_embd.n_vocab);
    }
  } else {
    impl_->target.dequant_token_embedding(root_token, impl_->h_root_embd_pin, impl_->eff_embd_scale);
    AXD_DF_CK(cudaMemcpyAsync(impl_->d_x, impl_->h_root_embd_pin,
                              static_cast<size_t>(s.n_embd) * sizeof(float),
                              cudaMemcpyHostToDevice, impl_->stream));
  }
  const uint32_t full_mask = (q_len >= 32) ? 0xFFFFFFFFu : ((1u << q_len) - 1u);
  for (int m = 0; m < q_len; ++m) {
    impl_->h_pos_pin[m] = start + m;
    impl_->h_swa_slots_pin[m] = swa_scratch_base + m;
    impl_->h_glob_slots_pin[m] = glob_scratch_base + m;
    impl_->h_bidir_pin[m] = full_mask;
  }
  impl_->h_step_meta_pin->prefix_len = start;
  impl_->h_step_meta_pin->root_token = root_token;
  impl_->h_step_meta_pin->temperature = temperature;
  impl_->h_step_meta_pin->rng_seed = rng_seed;
  impl_->h_step_meta_pin->prefix_tokens[0] = root_token;

  AXD_DF_CK(cudaMemcpyAsync(impl_->d_positions, impl_->h_pos_pin, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_slots_swa, impl_->h_swa_slots_pin, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  if (impl_->kv_pool) {
    AXD_DF_CK(cudaMemcpyAsync(impl_->d_slots_glob, impl_->h_glob_slots_pin, q_len * sizeof(int32_t),
                              cudaMemcpyHostToDevice, impl_->stream));
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_bidir_mask, impl_->h_bidir_pin, q_len * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_step_meta, impl_->h_step_meta_pin, sizeof(DFlashStepMeta),
                            cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const int conv_blocks = (q_len * s.n_embd + 255) / 256;
  const bool stochastic = (temperature > 0.0f);
  const bool want_prop = (proposal_out != nullptr);
  const bool want_logits = (logits_out != nullptr);
  const auto head = impl_->target.shared_output_head();

  auto emit_propose_gpu = [&]() {
    impl_->df_pt0();
    if (gpu_embd_gather) {
      (void)kern::nvfp4_gpu::launch_gather_dequant_nvfp4_embd_f32(
          impl_->stream, shared_embd.d_weight, shared_embd.n_vocab,
          impl_->d_step_meta->prefix_tokens, k_pfx, s.n_embd,
          shared_embd.scale2, impl_->eff_embd_scale,
          /*fuse_weightless_rmsnorm=*/false, 0.0f, impl_->d_x);
    }
    const int mask_elems = n_draft_body * s.n_embd;
    k_fill_mask_embeddings<<<(mask_elems + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->d_mask_embd, s.n_embd, n_draft_body, impl_->d_x + static_cast<size_t>(k_pfx) * s.n_embd);
    impl_->df_pt1(2);  // MaskFill

    // 2) Run 5 DFlash / DFlash-2 Decoder Layers
    for (int l = 0; l < s.n_layer; ++l) {
      auto& lg = impl_->layers[static_cast<size_t>(l)];

      // ---- Attention Sub-Layer (+ optional DFlash-2 `attention_conv` prepare/finish) ----
      const float* d_attn_in = impl_->d_x_norm;
      const uint32_t q_type = lg.wqkv.d_ptr ? lg.wqkv.type : lg.wq.type;
      const bool q_is_tr = df_is_trellis128(q_type);
      const bool q_is_vtq = df_is_vtq(q_type);
      const bool q_is_f16 = df_needs_f16_act(q_type) && impl_->use_wmma_fp16;
      const bool qkv_skip_f32 =
          (lg.wqkv.d_ptr ? df_is_nvfp4_sp(lg.wqkv)
                         : (df_is_nvfp4_sp(lg.wq) &&
                            (lg.wkv.d_ptr ? df_is_nvfp4_sp(lg.wkv) : (df_is_nvfp4_sp(lg.wk) && df_is_nvfp4_sp(lg.wv))))) &&
          impl_->can_skip_f32_nvfp4;
      DFlashSharedActState attn_st;
      if (lg.has_attn_conv) {
        const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
        const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
        const bool cproj_f16 = df_needs_f16_act(lg.w_attn_conv_proj.type) && impl_->use_wmma_fp16;
        impl_->df_pt0();
        DFlashSharedActState cproj_st = impl_->rmsnorm_and_quant(
            impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm,
            cproj_tr, cproj_vtq, /*want_f16_act=*/cproj_f16, /*write_f32=*/true);
        impl_->linear_shared(lg.w_attn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn, cproj_st);
        impl_->df_pt1(3);  // Conv_Proj
        impl_->df_pt0();
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            qkv_skip_f32 ? nullptr : impl_->d_conv_tmp,
            q_is_f16 ? impl_->d_x_rot_f16 : nullptr);
        d_attn_in = impl_->d_conv_tmp;
        if (q_is_f16) attn_st.f16 = DFlashActF16Kind::RawF16;
        impl_->df_pt1(4);  // Conv_Op
      } else {
        impl_->df_pt0();
        attn_st = impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                           q_is_tr, q_is_vtq, /*want_f16_act=*/q_is_f16, /*write_f32=*/!qkv_skip_f32);
        impl_->df_pt1(4);
      }

      impl_->df_pt0();
      if (lg.wqkv.d_ptr != nullptr) {
        impl_->linear_shared_3seg(lg.wqkv, d_attn_in, q_len,
                                  impl_->d_k_raw, s.kv_dim(),
                                  impl_->d_v_raw, s.kv_dim(),
                                  impl_->d_q, s.q_dim(),
                                  attn_st);
      } else {
        impl_->linear_shared(lg.wq, d_attn_in, q_len, impl_->d_q, attn_st);
        if (lg.wkv.d_ptr != nullptr) {
          impl_->linear_shared_2seg(lg.wkv, d_attn_in, q_len, impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim(), attn_st);
        } else {
          impl_->linear_shared(lg.wk, d_attn_in, q_len, impl_->d_k_raw, attn_st);
          impl_->linear_shared(lg.wv, d_attn_in, q_len, impl_->d_v_raw, attn_st);
        }
      }
      impl_->df_pt1(5);  // QKV_Lin

      const int32_t* d_slots = lg.is_sliding ? impl_->d_slots_swa
                                             : (impl_->kv_pool ? impl_->d_slots_glob : nullptr);
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      kern::gpu::PagedKvParams paged{};
      paged.prefill_req_slot = slot_id;
      paged.swa_slot_stride = lg.is_sliding ? lg.swa_ring_cap : 0;
      paged.d_page_table = (!lg.is_sliding && impl_->kv_pool) ? impl_->d_page_table : nullptr;
      paged.page_table_stride = impl_->page_table_stride;

      impl_->df_pt0();
      const int prep_items = q_len * (s.n_head + s.n_head_kv);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);
      kern::gpu::launch_qkv_prep_and_cache_write_mode(
          impl_->kv_mode, impl_->stream, prep_grid,
          impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
          nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
          q_len, s.n_head, s.n_head_kv, s.head_dim, /*rope_dim=*/s.head_dim,
          s.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, s.rms_eps, /*norm_add_unit=*/false,
          /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
          impl_->d_positions, d_slots, lg.d_k_cache, lg.d_v_cache, lg.d_k_scale, lg.d_v_scale);

      kern::gpu::launch_flash_attention_mode(
          impl_->kv_mode, impl_->stream,
          impl_->d_q, lg.d_k_cache, lg.d_v_cache,
          q_len, /*prefix_len=*/0, s.n_head, s.n_head_kv, s.head_dim,
          attn_scale, /*softcap=*/0.0f,
          lg.is_sliding, lg.is_sliding ? s.sliding_window : 0, ring_or_cap,
          impl_->d_positions, d_slots,
          lg.is_causal ? nullptr : impl_->d_bidir_mask,
          impl_->d_attn_out,
          lg.d_k_scale, lg.d_v_scale,
          &impl_->d_step_meta->prefix_len,
          nullptr, nullptr, 0, -1, nullptr, paged);
      impl_->df_pt1(6);  // Attn

      impl_->df_pt0();
      impl_->linear_proj(lg.wo, impl_->d_attn_out, q_len, impl_->d_proj_tmp);
      impl_->df_pt1(7);  // Wo_Lin

      impl_->df_pt0();
      const float* d_attn_res = impl_->d_proj_tmp;
      if (lg.has_attn_conv) {
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
            impl_->d_conv_tmp);
        d_attn_res = impl_->d_conv_tmp;
      }
      kern::gpu::k_sublayer_postnorm_residual<<<q_len, 256, 0, impl_->stream>>>(
          impl_->d_x, s.n_embd, d_attn_res, s.n_embd, nullptr, 0,
          nullptr, nullptr, s.n_embd, s.rms_eps, false);
      impl_->df_pt1(4);  // Conv_Op

      // ---- SwiGLU MLP Sub-Layer (+ optional DFlash-2 `mlp_conv` prepare/finish) ----
      const float* d_ffn_in = impl_->d_x_norm;
      const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
      const bool gu_is_tr = df_is_trellis128(gu_t);
      const bool gu_is_vtq = df_is_vtq(gu_t);
      const bool gu_is_f16 = df_needs_f16_act(gu_t) && impl_->use_wmma_fp16;
      const bool gu_skip_f32 = (lg.w_gate_up.d_ptr ? df_is_nvfp4_sp(lg.w_gate_up)
                                                   : (df_is_nvfp4_sp(lg.ffn_gate) && df_is_nvfp4_sp(lg.ffn_up))) &&
                               impl_->can_skip_f32_nvfp4;
      DFlashSharedActState ffn_st;
      if (lg.has_ffn_conv) {
        const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
        const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
        const bool fproj_f16 = df_needs_f16_act(lg.w_ffn_conv_proj.type) && impl_->use_wmma_fp16;
        impl_->df_pt0();
        DFlashSharedActState fproj_st = impl_->rmsnorm_and_quant(
            impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm,
            fproj_tr, fproj_vtq, /*want_f16_act=*/fproj_f16, /*write_f32=*/true);
        impl_->linear_shared(lg.w_ffn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn, fproj_st);
        impl_->df_pt1(3);  // Conv_Proj
        impl_->df_pt0();
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            gu_skip_f32 ? nullptr : impl_->d_conv_tmp,
            gu_is_f16 ? impl_->d_x_rot_f16 : nullptr);
        d_ffn_in = impl_->d_conv_tmp;
        if (gu_is_f16) ffn_st.f16 = DFlashActF16Kind::RawF16;
        impl_->df_pt1(4);  // Conv_Op
      } else {
        impl_->df_pt0();
        ffn_st = impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                          gu_is_tr, gu_is_vtq, /*want_f16_act=*/gu_is_f16, /*write_f32=*/!gu_skip_f32);
        impl_->df_pt1(4);
      }

      impl_->df_pt0();
      if (lg.w_gate_up.d_ptr != nullptr) {
        impl_->linear_shared_2seg(lg.w_gate_up, d_ffn_in, q_len, impl_->d_gate_buf, s.n_ff, impl_->d_up_buf, s.n_ff, ffn_st);
      } else {
        impl_->linear_shared(lg.ffn_gate, d_ffn_in, q_len, impl_->d_gate_buf, ffn_st);
        impl_->linear_shared(lg.ffn_up, d_ffn_in, q_len, impl_->d_up_buf, ffn_st);
      }
      impl_->df_pt1(8);  // FFN_GateUp

      impl_->df_pt0();
      const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
      const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
      const bool down_is_f16 = df_needs_f16_act(lg.ffn_down.type) && impl_->use_wmma_fp16;
      const bool down_skip_f32 = df_is_nvfp4_sp(lg.ffn_down) && impl_->can_skip_f32_nvfp4;
      if (down_is_tr && (s.n_ff % 128 == 0)) {
        kern::gpu::launch_glu_and_fitq_act(impl_->stream, impl_->d_gate_buf, impl_->d_up_buf,
                                           q_len, s.n_ff, /*is_geglu=*/false,
                                           /*d_h_opt=*/nullptr,
                                           impl_->fitq_xq_dst(down_is_vtq),
                                           nullptr, nullptr,
                                           impl_->rot_f16_dst(down_is_vtq),
                                           down_is_vtq);
        impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
      } else {
        const int glu_tot = q_len * s.n_ff;
        kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, impl_->stream>>>(
            impl_->d_gate_buf, impl_->d_up_buf, glu_tot, /*is_geglu=*/false,
            down_skip_f32 ? nullptr : impl_->d_gate_buf,
            down_is_f16 ? impl_->d_x_rot_f16 : nullptr);
        impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp, /*pre_cast_f16=*/down_is_f16);
      }
      impl_->df_pt1(9);  // FFN_Down

      impl_->df_pt0();
      const float* d_ffn_res = impl_->d_proj_tmp;
      if (lg.has_ffn_conv) {
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
            impl_->d_conv_tmp);
        d_ffn_res = impl_->d_conv_tmp;
      }
      kern::gpu::k_sublayer_postnorm_residual<<<q_len, 256, 0, impl_->stream>>>(
          impl_->d_x, s.n_embd, d_ffn_res, s.n_embd, nullptr, 0,
          nullptr, nullptr, s.n_embd, s.rms_eps, false);
      impl_->df_pt1(4);  // Conv_Op
    }

    // 3) Final `dflash.norm` + FWHT128/2x64 (or fused FP16 cast) on rows `1 .. q_len - 1` -> Shared Target LM Head (+ `w_sel_hidden`)
    impl_->df_pt0();
    const bool head_tr = df_is_trellis128(head.type);
    const bool head_vtq = df_is_vtq(head.type);
    const bool head_f16 = df_needs_f16_act(head.type) && impl_->use_wmma_fp16;
    const bool sel_tr = impl_->has_selector && df_is_trellis128(impl_->w_sel_hidden.type);
    const bool sel_vtq = impl_->has_selector && df_is_vtq(impl_->w_sel_hidden.type);
    const bool sel_f16 = impl_->has_selector && df_needs_f16_act(impl_->w_sel_hidden.type) && impl_->use_wmma_fp16;
    const bool norm_fused_f16 = (!head_tr && !sel_tr) && (head_f16 || sel_f16);
    DFlashSharedActState out_st = impl_->rmsnorm_and_quant(
        impl_->d_x + s.n_embd, impl_->d_output_norm, s.n_embd, n_draft,
        impl_->d_x_norm, head_tr || sel_tr, head_tr ? head_vtq : sel_vtq,
        /*want_f16_act=*/norm_fused_f16, /*write_f32=*/true);

    impl_->prepare_shared_act(head.type, impl_->d_x_norm, s.n_embd, n_draft, out_st);
    kern::gpu::launch_dense_linear_cuda(impl_->stream, head.type, head.d_weight, head.row_bytes,
                                        head.n_vocab, s.n_embd, impl_->d_x_norm, s.n_embd,
                                        impl_->d_xq,
                                        nullptr, nullptr, n_draft, impl_->d_logits, head.n_vocab,
                                        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                        impl_->use_wmma_fp16 ? impl_->d_x_rot_f16 : nullptr,
                                        /*force_wmma_fp16=*/false,
                                        impl_->d_w_unpack_scratch, impl_->unpack_scratch_bytes,
                                        head.fitq_sp, head.scale2);
    impl_->df_pt1(10);  // LMHead

    const float eff_out_mult = impl_->raw_logits_mode ? 1.0f : s.output_multiplier;
    const float eff_softcap = impl_->raw_logits_mode ? 0.0f : s.final_logit_softcap;
    const bool want_sparse_out = (sparse_cand_ids_out != nullptr) || (sparse_cand_probs_out != nullptr && stochastic);

    if (impl_->has_selector) {
      impl_->df_pt0();
      impl_->linear_shared(impl_->w_sel_hidden, impl_->d_x_norm, n_draft, impl_->d_sel_hidden, out_st);
      impl_->df_pt1(11);  // SelHidden

      impl_->df_pt0();
      const int top_k = s.selector_top_k;
      const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
      k_topk_stage1<<<s1_grid, 256, 0, impl_->stream>>>(
          impl_->d_logits, head.n_vocab, top_k,
          eff_out_mult, eff_softcap, /*write_scaled_logits=*/want_logits,
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
      k_topk_stage2<<<n_draft, 256, 0, impl_->stream>>>(
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
          top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
      impl_->df_pt1(12);  // TopK

      impl_->df_pt0();
      k_dflash2_selector_parallel<<<1, 512, 0, impl_->stream>>>(
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_sel_hidden,
          impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
          impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
          head.n_vocab, n_draft, s.selector_rank, top_k,
          0, 0.0f, 0ULL,
          impl_->d_argmax,
          stochastic ? impl_->d_cand_probs : nullptr,
          want_prop ? impl_->d_proposal : nullptr,
          impl_->d_step_meta);
      impl_->df_pt1(13);  // Selector
    } else if (want_prop || stochastic || want_sparse_out) {
      impl_->df_pt0();
      const int top_k = impl_->proposal_top_k_val;
      const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
      k_topk_stage1<<<s1_grid, 256, 0, impl_->stream>>>(
          impl_->d_logits, head.n_vocab, top_k,
          eff_out_mult, eff_softcap, /*write_scaled_logits=*/want_logits,
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
      k_topk_stage2<<<n_draft, 256, 0, impl_->stream>>>(
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
          top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
      impl_->df_pt1(12);  // TopK

      impl_->df_pt0();
      k_dflash1_build_proposal<<<1, 32, 0, impl_->stream>>>(
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass,
          head.n_vocab, n_draft, top_k,
          0.0f, 0ULL,
          impl_->d_argmax,
          stochastic ? impl_->d_cand_probs : nullptr,
          want_prop ? impl_->d_proposal : nullptr,
          impl_->d_step_meta);
      impl_->df_pt1(13);  // Proposal
    } else {
      impl_->df_pt0();
      kern::gpu::launch_logit_softcap_and_argmax(impl_->stream, impl_->d_logits, n_draft, head.n_vocab,
                                                 eff_softcap, impl_->d_argmax, eff_out_mult,
                                                 /*need_scaled_logits=*/want_logits,
                                                 impl_->d_argmax_pval, impl_->d_argmax_pidx);
      impl_->df_pt1(12);  // Argmax (64-CTA fast path!)
    }
    if (impl_->prof_enabled) ++impl_->prof_prop_calls;
  };

  bool launched_graph = false;
  if (!impl_->cuda_graph_disabled) {
    const bool want_sparse_key = (sparse_cand_ids_out != nullptr) || (sparse_cand_probs_out != nullptr && stochastic);
    DFlashGraphKey key{q_len, k_pfx, n_draft, static_cast<uint8_t>(stochastic ? 1 : 0),
                       static_cast<uint8_t>(want_prop ? 1 : 0),
                       static_cast<uint8_t>(want_logits ? 1 : 0),
                       static_cast<uint8_t>(want_sparse_key ? 1 : 0),
                       static_cast<uint8_t>(gpu_embd_gather ? 1 : 0),
                       static_cast<uint8_t>(slot_id)};
    DFlashGraphEntry* entry = nullptr;
    for (auto& g : impl_->propose_graphs) {
      if (g.key == key) { entry = &g; break; }
    }
    if (!entry && impl_->propose_graphs.size() < 16) {
      impl_->propose_graphs.push_back(DFlashGraphEntry{key, 0, nullptr});
      entry = &impl_->propose_graphs.back();
    }
    if (entry) {
      if (entry->exec) {
        if (cudaGraphLaunch(entry->exec, impl_->stream) == cudaSuccess) {
          launched_graph = true;
        } else {
          (void)cudaGraphExecDestroy(entry->exec);
          entry->exec = nullptr;
          (void)cudaGetLastError();
          impl_->cuda_graph_disabled = true;
        }
      } else if (entry->seen == 0) {
        entry->seen = 1;
        emit_propose_gpu();
        launched_graph = true;
      } else {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          emit_propose_gpu();
          if (cudaStreamEndCapture(impl_->stream, &graph) == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
              (void)cudaGraphDestroy(graph);
              if (cudaGraphLaunch(exec, impl_->stream) == cudaSuccess) {
                entry->exec = exec;
                launched_graph = true;
              } else {
                (void)cudaGraphExecDestroy(exec);
              }
            } else {
              (void)cudaGraphDestroy(graph);
            }
          }
        }
        if (!launched_graph) {
          (void)cudaGetLastError();
          impl_->cuda_graph_disabled = true;
        }
      }
    }
  }
  if (!launched_graph) emit_propose_gpu();

  {
    const int top_k = impl_->proposal_top_k_val;
    if (proposal_out) {
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_proposal_pin, impl_->d_proposal,
                                sizeof(DFlashProposal), cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (sparse_cand_ids_out) {
      AXD_DF_CK(cudaMemcpyAsync(sparse_cand_ids_out, impl_->d_cand_ids,
                                static_cast<size_t>(n_draft * top_k) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (sparse_cand_probs_out && stochastic) {
      AXD_DF_CK(cudaMemcpyAsync(sparse_cand_probs_out, impl_->d_cand_probs,
                                static_cast<size_t>(n_draft * top_k) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
  }

  if (draft_tokens_out && !proposal_out) {
    AXD_DF_CK(cudaMemcpyAsync(draft_tokens_out, impl_->d_argmax,
                              static_cast<size_t>(n_draft) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  if (logits_out) {
    AXD_DF_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(n_draft) * head.n_vocab * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;

  if (proposal_out) {
    *proposal_out = *impl_->h_proposal_pin;
    if (draft_tokens_out) {
      std::memcpy(draft_tokens_out, proposal_out->toks, static_cast<size_t>(n_draft) * sizeof(int32_t));
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->last_prop_ms = ms;
  impl_->total_ms += ms;
  impl_->calls += 1;
}

void DFlashDrafter::propose_chained_continuation(int32_t root_token,
                                                 std::span<const int32_t> prefix_draft_tokens,
                                                 int tail_draft_count,
                                                 int32_t* tail_tokens_out,
                                                 DFlashProposal* tail_proposal_out) {
  if (tail_draft_count <= 0 || prefix_draft_tokens.empty()) return;
  const int k_pfx = 1 + static_cast<int>(prefix_draft_tokens.size());
  if (k_pfx >= engine::kMaxSpecWindow) return;
  const int n_draft = std::min({tail_draft_count, impl_->spec.block_size - 1, engine::kMaxSpecWindow - k_pfx});
  if (n_draft <= 0) return;
  const int q_len = k_pfx + n_draft;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const auto& s = impl_->spec;
  const int start = impl_->slot_len[0];
  int swa_scratch_base = -1;
  int glob_scratch_base = -1;
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (lg.is_sliding) {
      if (swa_scratch_base < 0) swa_scratch_base = lg.scratch_base;
      if (lg.scratch_base + q_len > lg.kv_cap_tokens) return;
    } else {
      if (glob_scratch_base < 0) glob_scratch_base = lg.scratch_base;
      if (!impl_->kv_pool && (start < 0 || start + q_len > lg.kv_cap_tokens)) return;
    }
  }
  if (swa_scratch_base < 0) swa_scratch_base = std::max(s.sliding_window, 512);
  if (glob_scratch_base < 0) glob_scratch_base = impl_->max_context;

  const auto shared_embd = impl_->target.shared_token_embedding();
  const bool gpu_embd_gather =
      (shared_embd.d_weight != nullptr) &&
      (shared_embd.n_embd == s.n_embd) &&
      vx::quant::nvfp4::is_nvfp4(static_cast<int>(shared_embd.type)) &&
      ((s.n_embd & 63) == 0);

  impl_->h_step_meta_pin->prefix_len = start;
  impl_->h_step_meta_pin->root_token = prefix_draft_tokens.back();
  impl_->h_step_meta_pin->temperature = 0.0f;
  impl_->h_step_meta_pin->rng_seed = 0ULL;
  impl_->h_step_meta_pin->prefix_tokens[0] = root_token;
  for (size_t i = 0; i < prefix_draft_tokens.size(); ++i) {
    impl_->h_step_meta_pin->prefix_tokens[1 + i] = prefix_draft_tokens[i];
  }
  if (gpu_embd_gather) {
    for (int m = 0; m < k_pfx; ++m) {
      const int32_t tid = impl_->h_step_meta_pin->prefix_tokens[m];
      if (tid < 0 || tid >= shared_embd.n_vocab) {
        vx::fail("DFlashDrafter::propose_chained_continuation: token_id {} out of [0, {})", tid, shared_embd.n_vocab);
      }
    }
  } else {
    for (int m = 0; m < k_pfx; ++m) {
      impl_->target.dequant_token_embedding(
          impl_->h_step_meta_pin->prefix_tokens[m],
          impl_->h_root_embd_pin + static_cast<size_t>(m) * s.n_embd,
          impl_->eff_embd_scale);
    }
    AXD_DF_CK(cudaMemcpyAsync(impl_->d_x, impl_->h_root_embd_pin,
                              static_cast<size_t>(k_pfx) * s.n_embd * sizeof(float),
                              cudaMemcpyHostToDevice, impl_->stream));
  }

  // Clean in-context prefix mask (`0 .. k_pfx - 2` attend only to KV + concrete prefix `0 .. k_pfx - 1`, zero [MASK] pollution!),
  // while Block 2 (`[prefix.back(), mask x n_draft]` at `k_pfx - 1 .. q_len - 1`) forms an exact bidirectional diffusion window!
  const uint32_t pfx_mask = (k_pfx >= 32) ? 0xFFFFFFFFu : ((1u << k_pfx) - 1u);
  const uint32_t full_mask = (q_len >= 32) ? 0xFFFFFFFFu : ((1u << q_len) - 1u);
  for (int m = 0; m < q_len; ++m) {
    impl_->h_pos_pin[m] = start + m;
    impl_->h_swa_slots_pin[m] = swa_scratch_base + m;
    impl_->h_glob_slots_pin[m] = glob_scratch_base + m;
    impl_->h_bidir_pin[m] = (m < k_pfx - 1) ? pfx_mask : full_mask;
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_positions, impl_->h_pos_pin, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_slots_swa, impl_->h_swa_slots_pin, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  if (impl_->kv_pool) {
    AXD_DF_CK(cudaMemcpyAsync(impl_->d_slots_glob, impl_->h_glob_slots_pin, q_len * sizeof(int32_t),
                              cudaMemcpyHostToDevice, impl_->stream));
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_bidir_mask, impl_->h_bidir_pin, q_len * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_step_meta, impl_->h_step_meta_pin, sizeof(DFlashStepMeta),
                            cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const int conv_blocks = (q_len * s.n_embd + 255) / 256;
  const bool want_prop = (tail_proposal_out != nullptr);
  const auto head = impl_->target.shared_output_head();

  auto emit_chain_gpu = [&]() {
    impl_->df_pt0();
    if (gpu_embd_gather) {
      (void)kern::nvfp4_gpu::launch_gather_dequant_nvfp4_embd_f32(
          impl_->stream, shared_embd.d_weight, shared_embd.n_vocab,
          impl_->d_step_meta->prefix_tokens, k_pfx, s.n_embd,
          shared_embd.scale2, impl_->eff_embd_scale,
          /*fuse_weightless_rmsnorm=*/false, 0.0f, impl_->d_x);
    }
    const int mask_elems = n_draft * s.n_embd;
    k_fill_mask_embeddings<<<(mask_elems + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->d_mask_embd, s.n_embd, n_draft, impl_->d_x + static_cast<size_t>(k_pfx) * s.n_embd);
    impl_->df_pt1(2);

    for (int l = 0; l < s.n_layer; ++l) {
      auto& lg = impl_->layers[static_cast<size_t>(l)];
      const float* d_attn_in = impl_->d_x_norm;
      const uint32_t q_type = lg.wqkv.d_ptr ? lg.wqkv.type : lg.wq.type;
      const bool q_is_tr = df_is_trellis128(q_type);
      const bool q_is_vtq = df_is_vtq(q_type);
      const bool q_is_f16 = df_needs_f16_act(q_type) && impl_->use_wmma_fp16;
      const bool qkv_skip_f32 =
          (lg.wqkv.d_ptr ? df_is_nvfp4_sp(lg.wqkv)
                         : (df_is_nvfp4_sp(lg.wq) &&
                            (lg.wkv.d_ptr ? df_is_nvfp4_sp(lg.wkv) : (df_is_nvfp4_sp(lg.wk) && df_is_nvfp4_sp(lg.wv))))) &&
          impl_->can_skip_f32_nvfp4;
      DFlashSharedActState attn_st;
      if (lg.has_attn_conv) {
        const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
        const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
        const bool cproj_f16 = df_needs_f16_act(lg.w_attn_conv_proj.type) && impl_->use_wmma_fp16;
        impl_->df_pt0();
        DFlashSharedActState cproj_st = impl_->rmsnorm_and_quant(
            impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm,
            cproj_tr, cproj_vtq, cproj_f16, true);
        impl_->linear_shared(lg.w_attn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn, cproj_st);
        impl_->df_pt1(3);
        impl_->df_pt0();
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, 0,
            qkv_skip_f32 ? nullptr : impl_->d_conv_tmp,
            q_is_f16 ? impl_->d_x_rot_f16 : nullptr);
        d_attn_in = impl_->d_conv_tmp;
        if (q_is_f16) attn_st.f16 = DFlashActF16Kind::RawF16;
        impl_->df_pt1(4);
      } else {
        impl_->df_pt0();
        attn_st = impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                           q_is_tr, q_is_vtq, q_is_f16, !qkv_skip_f32);
        impl_->df_pt1(4);
      }

      impl_->df_pt0();
      if (lg.wqkv.d_ptr != nullptr) {
        impl_->linear_shared_3seg(lg.wqkv, d_attn_in, q_len,
                                  impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim(), impl_->d_q, s.q_dim(), attn_st);
      } else {
        impl_->linear_shared(lg.wq, d_attn_in, q_len, impl_->d_q, attn_st);
        if (lg.wkv.d_ptr != nullptr) {
          impl_->linear_shared_2seg(lg.wkv, d_attn_in, q_len, impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim(), attn_st);
        } else {
          impl_->linear_shared(lg.wk, d_attn_in, q_len, impl_->d_k_raw, attn_st);
          impl_->linear_shared(lg.wv, d_attn_in, q_len, impl_->d_v_raw, attn_st);
        }
      }
      impl_->df_pt1(5);

      const int32_t* d_slots = lg.is_sliding ? impl_->d_slots_swa
                                             : (impl_->kv_pool ? impl_->d_slots_glob : nullptr);
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      kern::gpu::PagedKvParams paged{};
      paged.prefill_req_slot = 0;
      paged.swa_slot_stride = lg.is_sliding ? lg.swa_ring_cap : 0;
      paged.d_page_table = (!lg.is_sliding && impl_->kv_pool) ? impl_->d_page_table : nullptr;
      paged.page_table_stride = impl_->page_table_stride;
      impl_->df_pt0();
      const int prep_items = q_len * (s.n_head + s.n_head_kv);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);
      kern::gpu::launch_qkv_prep_and_cache_write_mode(
          impl_->kv_mode, impl_->stream, prep_grid, impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
          nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
          q_len, s.n_head, s.n_head_kv, s.head_dim, s.head_dim,
          s.rope_base, true, false, s.rms_eps, false, false, false,
          lg.is_sliding, ring_or_cap, impl_->d_positions, d_slots,
          lg.d_k_cache, lg.d_v_cache, lg.d_k_scale, lg.d_v_scale);
      kern::gpu::launch_flash_attention_mode(
          impl_->kv_mode, impl_->stream,
          impl_->d_q, lg.d_k_cache, lg.d_v_cache, q_len, 0, s.n_head, s.n_head_kv, s.head_dim,
          attn_scale, 0.0f, lg.is_sliding, lg.is_sliding ? s.sliding_window : 0, ring_or_cap,
          impl_->d_positions, d_slots, lg.is_causal ? nullptr : impl_->d_bidir_mask,
          impl_->d_attn_out, lg.d_k_scale, lg.d_v_scale, &impl_->d_step_meta->prefix_len,
          nullptr, nullptr, 0, -1, nullptr, paged);
      impl_->df_pt1(6);

      impl_->df_pt0();
      impl_->linear_proj(lg.wo, impl_->d_attn_out, q_len, impl_->d_proj_tmp);
      impl_->df_pt1(7);

      impl_->df_pt0();
      const float* d_attn_res = impl_->d_proj_tmp;
      if (lg.has_attn_conv) {
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, 1, impl_->d_conv_tmp);
        d_attn_res = impl_->d_conv_tmp;
      }
      kern::gpu::k_sublayer_postnorm_residual<<<q_len, 256, 0, impl_->stream>>>(
          impl_->d_x, s.n_embd, d_attn_res, s.n_embd, nullptr, 0, nullptr, nullptr, s.n_embd, s.rms_eps, false);
      impl_->df_pt1(4);

      const float* d_ffn_in = impl_->d_x_norm;
      const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
      const bool gu_is_tr = df_is_trellis128(gu_t);
      const bool gu_is_vtq = df_is_vtq(gu_t);
      const bool gu_is_f16 = df_needs_f16_act(gu_t) && impl_->use_wmma_fp16;
      const bool gu_skip_f32 = (lg.w_gate_up.d_ptr ? df_is_nvfp4_sp(lg.w_gate_up)
                                                   : (df_is_nvfp4_sp(lg.ffn_gate) && df_is_nvfp4_sp(lg.ffn_up))) &&
                               impl_->can_skip_f32_nvfp4;
      DFlashSharedActState ffn_st;
      if (lg.has_ffn_conv) {
        const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
        const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
        const bool fproj_f16 = df_needs_f16_act(lg.w_ffn_conv_proj.type) && impl_->use_wmma_fp16;
        impl_->df_pt0();
        DFlashSharedActState fproj_st = impl_->rmsnorm_and_quant(
            impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm,
            fproj_tr, fproj_vtq, fproj_f16, true);
        impl_->linear_shared(lg.w_ffn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn, fproj_st);
        impl_->df_pt1(3);
        impl_->df_pt0();
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, 0,
            gu_skip_f32 ? nullptr : impl_->d_conv_tmp,
            gu_is_f16 ? impl_->d_x_rot_f16 : nullptr);
        d_ffn_in = impl_->d_conv_tmp;
        if (gu_is_f16) ffn_st.f16 = DFlashActF16Kind::RawF16;
        impl_->df_pt1(4);
      } else {
        impl_->df_pt0();
        ffn_st = impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                          gu_is_tr, gu_is_vtq, gu_is_f16, !gu_skip_f32);
        impl_->df_pt1(4);
      }

      impl_->df_pt0();
      if (lg.w_gate_up.d_ptr != nullptr) {
        impl_->linear_shared_2seg(lg.w_gate_up, d_ffn_in, q_len, impl_->d_gate_buf, s.n_ff, impl_->d_up_buf, s.n_ff, ffn_st);
      } else {
        impl_->linear_shared(lg.ffn_gate, d_ffn_in, q_len, impl_->d_gate_buf, ffn_st);
        impl_->linear_shared(lg.ffn_up, d_ffn_in, q_len, impl_->d_up_buf, ffn_st);
      }
      impl_->df_pt1(8);

      impl_->df_pt0();
      const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
      const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
      const bool down_is_f16 = df_needs_f16_act(lg.ffn_down.type) && impl_->use_wmma_fp16;
      const bool down_skip_f32 = df_is_nvfp4_sp(lg.ffn_down) && impl_->can_skip_f32_nvfp4;
      if (down_is_tr && (s.n_ff % 128 == 0)) {
        kern::gpu::launch_glu_and_fitq_act(impl_->stream, impl_->d_gate_buf, impl_->d_up_buf,
                                           q_len, s.n_ff, false, nullptr,
                                           impl_->fitq_xq_dst(down_is_vtq), nullptr, nullptr,
                                           impl_->rot_f16_dst(down_is_vtq), down_is_vtq);
        impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
      } else {
        const int glu_tot = q_len * s.n_ff;
        kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, impl_->stream>>>(
            impl_->d_gate_buf, impl_->d_up_buf, glu_tot, false,
            down_skip_f32 ? nullptr : impl_->d_gate_buf,
            down_is_f16 ? impl_->d_x_rot_f16 : nullptr);
        impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp, down_is_f16);
      }
      impl_->df_pt1(9);

      impl_->df_pt0();
      const float* d_ffn_res = impl_->d_proj_tmp;
      if (lg.has_ffn_conv) {
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, 1, impl_->d_conv_tmp);
        d_ffn_res = impl_->d_conv_tmp;
      }
      kern::gpu::k_sublayer_postnorm_residual<<<q_len, 256, 0, impl_->stream>>>(
          impl_->d_x, s.n_embd, d_ffn_res, s.n_embd, nullptr, 0, nullptr, nullptr, s.n_embd, s.rms_eps, false);
      impl_->df_pt1(4);
    }

    // Evaluate `dflash.norm + LMHead + SelHidden + TopK + Selector` ONLY on the `n_draft` new tail rows `k_pfx .. q_len - 1`!
    impl_->df_pt0();
    const bool head_tr = df_is_trellis128(head.type);
    const bool head_vtq = df_is_vtq(head.type);
    const bool head_f16 = df_needs_f16_act(head.type) && impl_->use_wmma_fp16;
    const bool sel_tr = impl_->has_selector && df_is_trellis128(impl_->w_sel_hidden.type);
    const bool sel_vtq = impl_->has_selector && df_is_vtq(impl_->w_sel_hidden.type);
    const bool sel_f16 = impl_->has_selector && df_needs_f16_act(impl_->w_sel_hidden.type) && impl_->use_wmma_fp16;
    const bool norm_fused_f16 = (!head_tr && !sel_tr) && (head_f16 || sel_f16);
    DFlashSharedActState out_st = impl_->rmsnorm_and_quant(
        impl_->d_x + static_cast<size_t>(k_pfx) * s.n_embd, impl_->d_output_norm, s.n_embd, n_draft,
        impl_->d_x_norm, head_tr || sel_tr, head_tr ? head_vtq : sel_vtq,
        norm_fused_f16, true);
    impl_->prepare_shared_act(head.type, impl_->d_x_norm, s.n_embd, n_draft, out_st);
    kern::gpu::launch_dense_linear_cuda(impl_->stream, head.type, head.d_weight, head.row_bytes,
                                        head.n_vocab, s.n_embd, impl_->d_x_norm, s.n_embd,
                                        impl_->d_xq, nullptr, nullptr, n_draft, impl_->d_logits, head.n_vocab,
                                        false, false, true,
                                        impl_->use_wmma_fp16 ? impl_->d_x_rot_f16 : nullptr,
                                        false, impl_->d_w_unpack_scratch, impl_->unpack_scratch_bytes,
                                        head.fitq_sp, head.scale2);
    impl_->df_pt1(10);

    const float eff_out_mult = impl_->raw_logits_mode ? 1.0f : s.output_multiplier;
    const float eff_softcap = impl_->raw_logits_mode ? 0.0f : s.final_logit_softcap;
    if (impl_->has_selector) {
      impl_->df_pt0();
      impl_->linear_shared(impl_->w_sel_hidden, impl_->d_x_norm, n_draft, impl_->d_sel_hidden, out_st);
      impl_->df_pt1(11);
      impl_->df_pt0();
      const int top_k = s.selector_top_k;
      const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
      k_topk_stage1<<<s1_grid, 256, 0, impl_->stream>>>(
          impl_->d_logits, head.n_vocab, top_k, eff_out_mult, eff_softcap, false,
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
      k_topk_stage2<<<n_draft, 256, 0, impl_->stream>>>(
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
          top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
      impl_->df_pt1(12);
      impl_->df_pt0();
      k_dflash2_selector_parallel<<<1, 512, 0, impl_->stream>>>(
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_sel_hidden,
          impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
          impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
          head.n_vocab, n_draft, s.selector_rank, top_k,
          0, 0.0f, 0ULL, impl_->d_argmax, nullptr,
          want_prop ? impl_->d_proposal : nullptr, impl_->d_step_meta);
      impl_->df_pt1(13);
    } else {
      impl_->df_pt0();
      const int top_k = impl_->proposal_top_k_val;
      const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
      k_topk_stage1<<<s1_grid, 256, 0, impl_->stream>>>(
          impl_->d_logits, head.n_vocab, top_k, eff_out_mult, eff_softcap, false,
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
      k_topk_stage2<<<n_draft, 256, 0, impl_->stream>>>(
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
          top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
      impl_->df_pt1(12);
      impl_->df_pt0();
      k_dflash1_build_proposal<<<1, 32, 0, impl_->stream>>>(
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass,
          head.n_vocab, n_draft, top_k, 0.0f, 0ULL, impl_->d_argmax, nullptr,
          want_prop ? impl_->d_proposal : nullptr, impl_->d_step_meta);
      impl_->df_pt1(13);
    }
    if (impl_->prof_enabled) ++impl_->prof_prop_calls;
  };

  bool launched_graph = false;
  if (!impl_->cuda_graph_disabled) {
    DFlashGraphKey key{q_len, k_pfx, n_draft, 0,
                       static_cast<uint8_t>(want_prop ? 1 : 0), 0, 0,
                       static_cast<uint8_t>(gpu_embd_gather ? 1 : 0), 0};
    DFlashGraphEntry* entry = nullptr;
    for (auto& g : impl_->propose_graphs) {
      if (g.key == key) { entry = &g; break; }
    }
    if (!entry && impl_->propose_graphs.size() < 24) {
      impl_->propose_graphs.push_back(DFlashGraphEntry{key, 0, nullptr});
      entry = &impl_->propose_graphs.back();
    }
    if (entry) {
      if (entry->exec) {
        if (cudaGraphLaunch(entry->exec, impl_->stream) == cudaSuccess) {
          launched_graph = true;
        } else {
          (void)cudaGraphExecDestroy(entry->exec);
          entry->exec = nullptr;
          (void)cudaGetLastError();
          impl_->cuda_graph_disabled = true;
        }
      } else if (entry->seen == 0) {
        entry->seen = 1;
        emit_chain_gpu();
        launched_graph = true;
      } else {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          emit_chain_gpu();
          if (cudaStreamEndCapture(impl_->stream, &graph) == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
              (void)cudaGraphDestroy(graph);
              if (cudaGraphLaunch(exec, impl_->stream) == cudaSuccess) {
                entry->exec = exec;
                launched_graph = true;
              } else {
                (void)cudaGraphExecDestroy(exec);
              }
            } else {
              (void)cudaGraphDestroy(graph);
            }
          }
        }
        if (!launched_graph) {
          (void)cudaGetLastError();
          impl_->cuda_graph_disabled = true;
        }
      }
    }
  }
  if (!launched_graph) emit_chain_gpu();

  if (tail_proposal_out) {
    AXD_DF_CK(cudaMemcpyAsync(impl_->h_proposal_pin, impl_->d_proposal,
                              sizeof(DFlashProposal), cudaMemcpyDeviceToHost, impl_->stream));
  } else if (tail_tokens_out) {
    AXD_DF_CK(cudaMemcpyAsync(tail_tokens_out, impl_->d_argmax,
                              static_cast<size_t>(n_draft) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;

  if (tail_proposal_out) {
    *tail_proposal_out = *impl_->h_proposal_pin;
    if (tail_tokens_out) {
      std::memcpy(tail_tokens_out, tail_proposal_out->toks, static_cast<size_t>(n_draft) * sizeof(int32_t));
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->last_prop_ms += ms;
  impl_->total_ms += ms;
  impl_->calls += 1;
}

void DFlashDrafter::propose_batched_blocks(std::span<const BatchedDFlashReq> reqs,
                                           DFlashProposal* proposals_out,
                                           int32_t* sparse_cand_ids_out,
                                           float* sparse_cand_probs_out) {
  if (reqs.empty() || !proposals_out) return;
  if (reqs.size() == 1) {
    const auto& r0 = reqs[0];
    proposals_out[0] = DFlashProposal{};
    if (r0.verify_size <= 1) return;
    propose_block(r0.root_token, r0.verify_size, nullptr, nullptr, r0.temperature, r0.rng_seed,
                  sparse_cand_ids_out, sparse_cand_probs_out, &proposals_out[0], 0, r0.slot_id);
    return;
  }

  const auto& s = impl_->spec;
  const int B = static_cast<int>(reqs.size());
  if (B > engine::kMaxBatchedSlots) {
    vx::fail("DFlashDrafter::propose_batched_blocks: B={} > {} unsupported", B, engine::kMaxBatchedSlots);
  }

  int M_tot = 0;
  int N_draft_tot = 0;
  bool any_stoch = false;
  for (int b = 0; b < B; ++b) {
    if (reqs[static_cast<size_t>(b)].slot_id < 0 || reqs[static_cast<size_t>(b)].slot_id >= impl_->max_slots) {
      vx::fail("DFlashDrafter::propose_batched_blocks: slot_id {} out of [0, {})",
               reqs[static_cast<size_t>(b)].slot_id, impl_->max_slots);
    }
    const int qb = std::clamp(reqs[static_cast<size_t>(b)].verify_size, 2, s.block_size);
    M_tot += qb;
    N_draft_tot += (qb - 1);
    if (reqs[static_cast<size_t>(b)].temperature > 0.0f) any_stoch = true;
  }
  if (M_tot > impl_->max_spec_rows) {
    vx::fail("DFlashDrafter::propose_batched_blocks: total rows {} > max_spec_rows ({})",
             M_tot, impl_->max_spec_rows);
  }

  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  int swa_scratch_base = -1;
  int glob_scratch_base = -1;
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (lg.is_sliding) {
      if (swa_scratch_base < 0) swa_scratch_base = lg.scratch_base;
    } else {
      if (glob_scratch_base < 0) glob_scratch_base = lg.scratch_base;
    }
  }
  if (swa_scratch_base < 0) swa_scratch_base = std::max(s.sliding_window, 512);
  if (glob_scratch_base < 0) glob_scratch_base = impl_->max_context;

  BatchedDFlashStepMeta* const meta = impl_->h_batched_meta_pin;
  for (int sid = 0; sid < engine::kMaxBatchedSlots; ++sid) {
    meta->slot_prefix_lens[sid] =
        (sid < impl_->max_slots) ? impl_->slot_len[static_cast<size_t>(sid)] : 0;
  }

  const auto shared_embd = impl_->target.shared_token_embedding();
  const bool gpu_embd_gather =
      (shared_embd.d_weight != nullptr) &&
      (shared_embd.n_embd == s.n_embd) &&
      vx::quant::nvfp4::is_nvfp4(static_cast<int>(shared_embd.type)) &&
      ((s.n_embd & 63) == 0);

  int row_cursor = 0;
  int draft_cursor = 0;
  int max_qb = 0;
  for (int b = 0; b < B; ++b) {
    const auto& rq = reqs[static_cast<size_t>(b)];
    const int qb = std::clamp(rq.verify_size, 2, s.block_size);
    const int nb = qb - 1;
    const int start_pos = impl_->slot_len[static_cast<size_t>(rq.slot_id)];
    max_qb = std::max(max_qb, qb);
    meta->seg_starts[b] = row_cursor;
    meta->seg_lens[b] = qb;

    meta->root_tokens[b] = rq.root_token;
    if (gpu_embd_gather) {
      if (rq.root_token < 0 || rq.root_token >= shared_embd.n_vocab) {
        vx::fail("DFlashDrafter::propose_batched_blocks: root_token {} out of [0, {})",
                 rq.root_token, shared_embd.n_vocab);
      }
    } else {
      impl_->target.dequant_token_embedding(
          rq.root_token,
          impl_->h_root_embd_pin + static_cast<size_t>(b) * s.n_embd,
          impl_->eff_embd_scale);
    }

    const uint32_t bidir_m = (qb >= 32) ? 0xFFFFFFFFu : ((1u << qb) - 1u);
    for (int j = 0; j < qb; ++j) {
      const int m = row_cursor + j;
      meta->positions[m] = start_pos + j;
      meta->slots_swa[m] = swa_scratch_base + m;
      meta->slots_glob[m] = glob_scratch_base + m;
      meta->row_req_slots[m] = rq.slot_id;
      meta->row_seg_start[m] = row_cursor;
      meta->row_seg_len[m] = qb;
      meta->row_root_idx[m] = (j == 0) ? b : -1;
      meta->bidir_mask[m] = bidir_m;
      meta->causal_mask[m] = ((j + 1) >= 32) ? 0xFFFFFFFFu : ((1u << (j + 1)) - 1u);
      if (j > 0) {
        meta->draft_row_map[draft_cursor + (j - 1)] = m;
      }
    }

    BatchedSelectorSlotMeta sm{};
    sm.draft_offset = draft_cursor;
    sm.n_draft = nb;
    sm.root_token = rq.root_token;
    sm.temperature = rq.temperature;
    sm.rng_seed = rq.rng_seed;
    meta->sel_meta[b] = sm;

    row_cursor += qb;
    draft_cursor += nb;
  }

  AXD_DF_CK(cudaMemcpyAsync(impl_->d_batched_meta, meta, sizeof(BatchedDFlashStepMeta),
                            cudaMemcpyHostToDevice, impl_->stream));
  if (!gpu_embd_gather) {
    AXD_DF_CK(cudaMemcpyAsync(impl_->d_x_norm, impl_->h_root_embd_pin,
                              static_cast<size_t>(B) * s.n_embd * sizeof(float),
                              cudaMemcpyHostToDevice, impl_->stream));
  }

  impl_->df_pt0();
  if (gpu_embd_gather) {
    (void)kern::nvfp4_gpu::launch_gather_dequant_nvfp4_embd_f32(
        impl_->stream, shared_embd.d_weight, shared_embd.n_vocab,
        impl_->d_batched_meta->root_tokens, B, s.n_embd,
        shared_embd.scale2, impl_->eff_embd_scale,
        /*fuse_weightless_rmsnorm=*/false, 0.0f, impl_->d_x_norm);
  }
  const int tot_in_elems = M_tot * s.n_embd;
  k_scatter_roots_and_fill_masks<<<(tot_in_elems + 255) / 256, 256, 0, impl_->stream>>>(
      impl_->d_x_norm, impl_->d_mask_embd, impl_->d_batched_meta->row_root_idx, M_tot, s.n_embd, impl_->d_x);
  impl_->df_pt1(2);  // MaskFill

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const int conv_blocks = (M_tot * s.n_embd + 255) / 256;
  const auto head = impl_->target.shared_output_head();

  for (int l = 0; l < s.n_layer; ++l) {
    auto& lg = impl_->layers[static_cast<size_t>(l)];
    const float* d_attn_in = impl_->d_x_norm;
    const uint32_t q_type = lg.wqkv.d_ptr ? lg.wqkv.type : lg.wq.type;
    const bool q_is_tr = df_is_trellis128(q_type);
    const bool q_is_vtq = df_is_vtq(q_type);
    const bool q_is_f16 = df_needs_f16_act(q_type) && impl_->use_wmma_fp16;
    const bool qkv_skip_f32 =
        (lg.wqkv.d_ptr ? df_is_nvfp4_sp(lg.wqkv)
                       : (df_is_nvfp4_sp(lg.wq) &&
                          (lg.wkv.d_ptr ? df_is_nvfp4_sp(lg.wkv) : (df_is_nvfp4_sp(lg.wk) && df_is_nvfp4_sp(lg.wv))))) &&
        impl_->can_skip_f32_nvfp4;
    DFlashSharedActState attn_st;
    if (lg.has_attn_conv) {
      impl_->df_pt0();
      const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
      const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
      const bool cproj_f16 = df_needs_f16_act(lg.w_attn_conv_proj.type) && impl_->use_wmma_fp16;
      DFlashSharedActState cproj_st = impl_->rmsnorm_and_quant(
          impl_->d_x, lg.d_attn_norm, s.n_embd, M_tot, impl_->d_x_norm,
          cproj_tr, cproj_vtq, cproj_f16, true);
      impl_->linear_shared(lg.w_attn_conv_proj, impl_->d_x_norm, M_tot, impl_->d_conv_dyn, cproj_st, (M_tot <= 32));
      impl_->df_pt1(3);  // Conv_Proj
      impl_->df_pt0();
      k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
          impl_->d_x_norm, impl_->d_conv_dyn, lg.d_attn_conv_base,
          M_tot, s.n_embd, s.conv_kernel_size, s.conv_group_size, 0,
          qkv_skip_f32 ? nullptr : impl_->d_conv_tmp,
          q_is_f16 ? impl_->d_x_rot_f16 : nullptr,
          impl_->d_batched_meta->row_seg_start);
      impl_->df_pt1(4);  // Conv_Op
      d_attn_in = impl_->d_conv_tmp;
      if (q_is_f16) attn_st.f16 = DFlashActF16Kind::RawF16;
    } else {
      attn_st = impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, M_tot, impl_->d_x_norm,
                                         q_is_tr, q_is_vtq, q_is_f16, !qkv_skip_f32);
    }

    impl_->df_pt0();
    // Target verifies every draft token 100% losslessly; 1-Term W4A4 for M > 32 accelerates batched DFlash QKV/Wo/LMHead!
    const bool df_lin_2t = (M_tot <= 32);
    if (lg.wqkv.d_ptr != nullptr) {
      impl_->linear_shared_3seg(lg.wqkv, d_attn_in, M_tot,
                                impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim(), impl_->d_q, s.q_dim(),
                                attn_st, df_lin_2t);
    } else {
      impl_->linear_shared(lg.wq, d_attn_in, M_tot, impl_->d_q, attn_st, df_lin_2t);
      if (lg.wkv.d_ptr != nullptr) {
        impl_->linear_shared_2seg(lg.wkv, d_attn_in, M_tot, impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim(),
                                  attn_st, df_lin_2t);
      } else {
        impl_->linear_shared(lg.wk, d_attn_in, M_tot, impl_->d_k_raw, attn_st, df_lin_2t);
        impl_->linear_shared(lg.wv, d_attn_in, M_tot, impl_->d_v_raw, attn_st, df_lin_2t);
      }
    }
    impl_->df_pt1(5);  // QKV_Lin

    impl_->df_pt0();
    const int32_t* d_slots = lg.is_sliding ? impl_->d_batched_meta->slots_swa : impl_->d_batched_meta->slots_glob;
    const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
    kern::gpu::PagedKvParams paged{};
    paged.d_row_req_slots = impl_->d_batched_meta->row_req_slots;
    paged.d_slot_prefix_lens = impl_->d_batched_meta->slot_prefix_lens;
    paged.d_row_seg_start = impl_->d_batched_meta->row_seg_start;
    paged.d_row_seg_len = impl_->d_batched_meta->row_seg_len;
    paged.swa_slot_stride = lg.is_sliding ? lg.swa_ring_cap : 0;
    paged.d_page_table = (!lg.is_sliding && impl_->kv_pool) ? impl_->d_page_table : nullptr;
    paged.page_table_stride = impl_->page_table_stride;
    paged.num_segs = B;
    paged.max_seg_len = max_qb;
    paged.d_seg_starts = impl_->d_batched_meta->seg_starts;
    paged.d_seg_lens = impl_->d_batched_meta->seg_lens;

    const int prep_items = M_tot * (s.n_head + s.n_head_kv);
    const int prep_grid = std::min(1024, (prep_items + 7) / 8);
    kern::gpu::launch_qkv_prep_and_cache_write_mode(
        impl_->kv_mode, impl_->stream, prep_grid,
        impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
        nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
        M_tot, s.n_head, s.n_head_kv, s.head_dim, s.head_dim,
        s.rope_base, true, false, s.rms_eps, false, false, false,
        lg.is_sliding, ring_or_cap, impl_->d_batched_meta->positions, d_slots,
        lg.d_k_cache, lg.d_v_cache, lg.d_k_scale, lg.d_v_scale);

    kern::gpu::launch_flash_attention_mode(
        impl_->kv_mode, impl_->stream,
        impl_->d_q, lg.d_k_cache, lg.d_v_cache,
        M_tot, 0, s.n_head, s.n_head_kv, s.head_dim,
        attn_scale, 0.0f, lg.is_sliding, lg.is_sliding ? s.sliding_window : 0, ring_or_cap,
        impl_->d_batched_meta->positions, d_slots,
        lg.is_causal ? impl_->d_batched_meta->causal_mask : impl_->d_batched_meta->bidir_mask,
        impl_->d_attn_out, lg.d_k_scale, lg.d_v_scale, nullptr,
        nullptr, nullptr, 0, -1, nullptr, paged);
    impl_->df_pt1(6);  // Attn

    impl_->df_pt0();
    impl_->linear_proj(lg.wo, impl_->d_attn_out, M_tot, impl_->d_proj_tmp, false, df_lin_2t);
    impl_->df_pt1(7);  // Wo_Lin

    const float* d_attn_res = impl_->d_proj_tmp;
    if (lg.has_attn_conv) {
      impl_->df_pt0();
      k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
          impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_attn_conv_base,
          M_tot, s.n_embd, s.conv_kernel_size, s.conv_group_size, 1,
          impl_->d_conv_tmp, nullptr, impl_->d_batched_meta->row_seg_start);
      impl_->df_pt1(4);  // Conv_Op
      d_attn_res = impl_->d_conv_tmp;
    }
    kern::gpu::k_sublayer_postnorm_residual<<<M_tot, 256, 0, impl_->stream>>>(
        impl_->d_x, s.n_embd, d_attn_res, s.n_embd, nullptr, 0, nullptr, nullptr, s.n_embd, s.rms_eps, false);

    const float* d_ffn_in = impl_->d_x_norm;
    const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
    const bool gu_is_tr = df_is_trellis128(gu_t);
    const bool gu_is_vtq = df_is_vtq(gu_t);
    const bool gu_is_f16 = df_needs_f16_act(gu_t) && impl_->use_wmma_fp16;
    const bool gu_skip_f32 = (lg.w_gate_up.d_ptr ? df_is_nvfp4_sp(lg.w_gate_up)
                                                 : (df_is_nvfp4_sp(lg.ffn_gate) && df_is_nvfp4_sp(lg.ffn_up))) &&
                             impl_->can_skip_f32_nvfp4;
    DFlashSharedActState ffn_st;
    if (lg.has_ffn_conv) {
      impl_->df_pt0();
      const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
      const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
      const bool fproj_f16 = df_needs_f16_act(lg.w_ffn_conv_proj.type) && impl_->use_wmma_fp16;
      DFlashSharedActState fproj_st = impl_->rmsnorm_and_quant(
          impl_->d_x, lg.d_ffn_norm, s.n_embd, M_tot, impl_->d_x_norm,
          fproj_tr, fproj_vtq, fproj_f16, true);
      impl_->linear_shared(lg.w_ffn_conv_proj, impl_->d_x_norm, M_tot, impl_->d_conv_dyn, fproj_st, (M_tot <= 32));
      impl_->df_pt1(3);  // Conv_Proj
      impl_->df_pt0();
      k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
          impl_->d_x_norm, impl_->d_conv_dyn, lg.d_ffn_conv_base,
          M_tot, s.n_embd, s.conv_kernel_size, s.conv_group_size, 0,
          gu_skip_f32 ? nullptr : impl_->d_conv_tmp,
          gu_is_f16 ? impl_->d_x_rot_f16 : nullptr,
          impl_->d_batched_meta->row_seg_start);
      impl_->df_pt1(4);  // Conv_Op
      d_ffn_in = impl_->d_conv_tmp;
      if (gu_is_f16) ffn_st.f16 = DFlashActF16Kind::RawF16;
    } else {
      ffn_st = impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, M_tot, impl_->d_x_norm,
                                        gu_is_tr, gu_is_vtq, gu_is_f16, !gu_skip_f32);
    }

    impl_->df_pt0();
    const bool df_ffn_2t = (M_tot <= 32);
    if (lg.w_gate_up.d_ptr != nullptr) {
      impl_->linear_shared_2seg(lg.w_gate_up, d_ffn_in, M_tot, impl_->d_gate_buf, s.n_ff, impl_->d_up_buf, s.n_ff, ffn_st, df_ffn_2t);
    } else {
      impl_->linear_shared(lg.ffn_gate, d_ffn_in, M_tot, impl_->d_gate_buf, ffn_st, df_ffn_2t);
      impl_->linear_shared(lg.ffn_up, d_ffn_in, M_tot, impl_->d_up_buf, ffn_st, df_ffn_2t);
    }
    impl_->df_pt1(8);  // FFN_GateUp

    impl_->df_pt0();
    const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
    const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
    const bool down_is_f16 = df_needs_f16_act(lg.ffn_down.type) && impl_->use_wmma_fp16;
    const bool down_skip_f32 = df_is_nvfp4_sp(lg.ffn_down) && impl_->can_skip_f32_nvfp4;
    if (down_is_tr && (s.n_ff % 128 == 0)) {
      kern::gpu::launch_glu_and_fitq_act(impl_->stream, impl_->d_gate_buf, impl_->d_up_buf,
                                         M_tot, s.n_ff, false, nullptr,
                                         impl_->fitq_xq_dst(down_is_vtq), nullptr, nullptr,
                                         impl_->rot_f16_dst(down_is_vtq), down_is_vtq);
      impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, M_tot, impl_->d_proj_tmp, false, df_ffn_2t);
    } else {
      const int glu_tot = M_tot * s.n_ff;
      kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, impl_->stream>>>(
          impl_->d_gate_buf, impl_->d_up_buf, glu_tot, false,
          down_skip_f32 ? nullptr : impl_->d_gate_buf,
          down_is_f16 ? impl_->d_x_rot_f16 : nullptr);
      impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, M_tot, impl_->d_proj_tmp, down_is_f16, df_ffn_2t);
    }
    impl_->df_pt1(9);  // FFN_Down

    const float* d_ffn_res = impl_->d_proj_tmp;
    if (lg.has_ffn_conv) {
      impl_->df_pt0();
      k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
          impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_ffn_conv_base,
          M_tot, s.n_embd, s.conv_kernel_size, s.conv_group_size, 1,
          impl_->d_conv_tmp, nullptr, impl_->d_batched_meta->row_seg_start);
      impl_->df_pt1(4);  // Conv_Op
      d_ffn_res = impl_->d_conv_tmp;
    }
    kern::gpu::k_sublayer_postnorm_residual<<<M_tot, 256, 0, impl_->stream>>>(
        impl_->d_x, s.n_embd, d_ffn_res, s.n_embd, nullptr, 0, nullptr, nullptr, s.n_embd, s.rms_eps, false);
  }

  // Gather the `N_draft_tot = M_tot - B` non-root rows contiguously into `d_proj_tmp`, then evaluate LMHead + Selector ONCE!
  impl_->df_pt0();
  const int gather_elems = N_draft_tot * s.n_embd;
  k_gather_rows_f32<<<(gather_elems + 255) / 256, 256, 0, impl_->stream>>>(
      impl_->d_x, impl_->d_batched_meta->draft_row_map, N_draft_tot, s.n_embd, impl_->d_proj_tmp);

  const bool head_tr = df_is_trellis128(head.type);
  const bool head_vtq = df_is_vtq(head.type);
  const bool head_f16 = df_needs_f16_act(head.type) && impl_->use_wmma_fp16;
  const bool sel_tr = impl_->has_selector && df_is_trellis128(impl_->w_sel_hidden.type);
  const bool sel_vtq = impl_->has_selector && df_is_vtq(impl_->w_sel_hidden.type);
  const bool sel_f16 = impl_->has_selector && df_needs_f16_act(impl_->w_sel_hidden.type) && impl_->use_wmma_fp16;
  const bool norm_fused_f16 = (!head_tr && !sel_tr) && (head_f16 || sel_f16);
  DFlashSharedActState out_st = impl_->rmsnorm_and_quant(
      impl_->d_proj_tmp, impl_->d_output_norm, s.n_embd, N_draft_tot,
      impl_->d_x_norm, head_tr || sel_tr, head_tr ? head_vtq : sel_vtq,
      norm_fused_f16, true);
  impl_->prepare_shared_act(head.type, impl_->d_x_norm, s.n_embd, N_draft_tot, out_st);
  kern::gpu::launch_dense_linear_segs_cuda(
      impl_->stream, head.type, head.d_weight, head.row_bytes,
      head.n_vocab, s.n_embd, impl_->d_x_norm, s.n_embd,
      impl_->d_xq, nullptr, nullptr, N_draft_tot,
      kern::gpu::OutSeg4::single(impl_->d_logits, head.n_vocab, head.n_vocab, head.scale2),
      /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
      impl_->use_wmma_fp16 ? impl_->d_x_rot_f16 : nullptr,
      /*force_wmma_fp16=*/false, impl_->d_w_unpack_scratch, impl_->unpack_scratch_bytes,
      head.fitq_sp, /*prefer_two_term=*/(N_draft_tot <= 32));
  impl_->df_pt1(10);  // LMHead

  impl_->df_pt0();
  const float eff_out_mult = impl_->raw_logits_mode ? 1.0f : s.output_multiplier;
  const float eff_softcap = impl_->raw_logits_mode ? 0.0f : s.final_logit_softcap;
  const int top_k = impl_->proposal_top_k_val;
  if (N_draft_tot >= 64) {
    k_topk_single_row_exact<<<N_draft_tot, 256, 0, impl_->stream>>>(
        impl_->d_logits, head.n_vocab, top_k, eff_out_mult, eff_softcap, false,
        impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
  } else {
    const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(N_draft_tot));
    k_topk_stage1<<<s1_grid, 256, 0, impl_->stream>>>(
        impl_->d_logits, head.n_vocab, top_k, eff_out_mult, eff_softcap, false,
        impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
    k_topk_stage2<<<N_draft_tot, 256, 0, impl_->stream>>>(
        impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
        top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
  }
  impl_->df_pt1(12);  // TopK

  if (impl_->has_selector) {
    impl_->df_pt0();
    impl_->linear_shared(impl_->w_sel_hidden, impl_->d_x_norm, N_draft_tot, impl_->d_sel_hidden, out_st);
    impl_->df_pt1(11);  // SelHidden
    impl_->df_pt0();
    k_dflash2_selector_parallel<<<B, 512, 0, impl_->stream>>>(
        impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_sel_hidden,
        impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
        impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
        head.n_vocab, 0, s.selector_rank, top_k,
        0, 0.0f, 0ULL,
        impl_->d_argmax,
        any_stoch ? impl_->d_cand_probs : nullptr,
        impl_->d_batch_proposals,
        nullptr,
        impl_->d_batched_meta->sel_meta);
    impl_->df_pt1(13);  // Selector
  } else {
    impl_->df_pt0();
    k_dflash1_build_proposal<<<B, 32, 0, impl_->stream>>>(
        impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass,
        head.n_vocab, 0, top_k, 0.0f, 0ULL,
        impl_->d_argmax,
        any_stoch ? impl_->d_cand_probs : nullptr,
        impl_->d_batch_proposals,
        nullptr,
        impl_->d_batched_meta->sel_meta);
    impl_->df_pt1(13);  // Selector
  }
  if (impl_->prof_enabled) ++impl_->prof_prop_calls;

  AXD_DF_CK(cudaMemcpyAsync(impl_->h_batch_proposals_pin, impl_->d_batch_proposals,
                            static_cast<size_t>(B) * sizeof(DFlashProposal),
                            cudaMemcpyDeviceToHost, impl_->stream));
  if (sparse_cand_ids_out) {
    AXD_DF_CK(cudaMemcpyAsync(sparse_cand_ids_out, impl_->d_cand_ids,
                              static_cast<size_t>(N_draft_tot * top_k) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  if (sparse_cand_probs_out && any_stoch) {
    AXD_DF_CK(cudaMemcpyAsync(sparse_cand_probs_out, impl_->d_cand_probs,
                              static_cast<size_t>(N_draft_tot * top_k) * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;

  std::memcpy(proposals_out, impl_->h_batch_proposals_pin, static_cast<size_t>(B) * sizeof(DFlashProposal));

  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->last_prop_ms = ms;
  impl_->total_ms += ms;
  impl_->calls += 1;
}

}  // namespace axd::spec
