#include "spec/dflash_drafter.h"
#include "spec/dflash_act_state.h"
#include "spec/dflash_policy.h"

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

__host__ __device__ static __forceinline__ int df_ring_wrap(int pos, int ring) {
  return ((ring & (ring - 1)) == 0) ? (pos & (ring - 1)) : (pos % ring);
}

#define AXD_DF_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("DFlash CUDA error at {}:{}: {} ({})", __FILE__, __LINE__,                        \
               cudaGetErrorString(err__), static_cast<int>(err__));                              \
    }                                                                                            \
  } while (0)

constexpr int kIngestChunk = 64;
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

// Exact `GroupedDynamicCausalConv` (`_grouped_dynamic_convolve`, out-of-place `x_in -> x_out`):
static __global__ void __launch_bounds__(256) k_grouped_dynamic_causal_conv(
    const float* __restrict__ x_in,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    int q_len, int H, int kernel_size, int group_size, int stage,
    float* __restrict__ x_out,
    __half* __restrict__ x_out_f16 = nullptr) {
  const int total = q_len * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int t = idx / H;
  const int c = idx - t * H;
  const int groups = H / group_size;
  const int g = c / group_size;

  float acc = 0.0f;
  const int lim = (kernel_size < (t + 1)) ? kernel_size : (t + 1);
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

struct DFlashGraphKey {
  int q_len = 0;
  int k_pfx = 1;
  int n_draft_head = 0;
  uint8_t stochastic = 0;
  uint8_t want_proposal = 0;
  uint8_t want_logits = 0;
  uint8_t want_sparse = 0;
  uint8_t gpu_embd_gather = 0;
  bool operator==(const DFlashGraphKey& o) const {
    return q_len == o.q_len && k_pfx == o.k_pfx && n_draft_head == o.n_draft_head &&
           stochastic == o.stochastic && want_proposal == o.want_proposal &&
           want_logits == o.want_logits && want_sparse == o.want_sparse &&
           gpu_embd_gather == o.gpu_embd_gather;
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
    const DFlashStepMeta* __restrict__ meta_ptr = nullptr) {
  __shared__ alignas(16) float s_ph[512];
  __shared__ float s_scores[kMaxSelTopK];
  __shared__ float s_qloc[kMaxSelTopK];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_branch_pred;
  __shared__ float s_branch_prob;

  if (meta_ptr != nullptr) {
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
      draft_tokens_out[pos] = s_pred;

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
    const DFlashStepMeta* __restrict__ meta_ptr = nullptr) {
  if (threadIdx.x != 0) return;
  if (meta_ptr != nullptr) {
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

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_ctx_kv_prep_and_cache_write(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm_w,
    int M, int n_head_kv, int head_dim,
    float rope_base, float rms_eps,
    bool is_sliding, int kv_cap_tokens, int start_pos,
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
      const int pos = start_pos + m;
      const int slot = is_sliding ? df_ring_wrap(pos, kv_cap_tokens) : pos;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 128;

      const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * 128;
      const float* vh_in = v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * 128;
      float k0 = kh_in[lane], k1 = kh_in[lane + 32], k2 = kh_in[lane + 64], k3 = kh_in[lane + 96];
      const float v0 = vh_in[lane], v1 = vh_in[lane + 32], v2 = vh_in[lane + 64], v3 = vh_in[lane + 96];

      if constexpr (KV_INT8) {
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
      const float rk0 = k0 * c0 - k2 * s0, rk2 = k2 * c0 + k0 * s0;
      const float rk1 = k1 * c1 - k3 * s1, rk3 = k3 * c1 + k1 * s1;

      if constexpr (KV_INT8) {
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
    const int pos = start_pos + m;
    const int slot = is_sliding ? df_ring_wrap(pos, kv_cap_tokens) : pos;
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * head_dim;

    const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
    const float* vh_in = v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;

    const int n_per_lane = head_dim >> 5;
    float sq = 0.0f;
    if constexpr (KV_INT8) {
      float vamax = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        const float kv = kh_in[d];
        k_smem[warp][d] = kv;
        sq += kv * kv;
        vamax = fmaxf(vamax, fabsf(vh_in[d]));
      }
      vamax = kern::gpu::warp_reduce_max(vamax);
      if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
      const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
      int8_t* vh_dst = static_cast<int8_t*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        vh_dst[d] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, vh_in[d] * v_inv))));
      }
    } else {
      __half* vh_dst = static_cast<__half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        const float kv = kh_in[d];
        k_smem[warp][d] = kv;
        sq += kv * kv;
        vh_dst[d] = __float2half_rn(vh_in[d]);
      }
    }
    sq = kern::gpu::warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      k_smem[warp][d] *= (inv_rms * k_norm_w[d]);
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

    if constexpr (KV_INT8) {
      float kamax = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) kamax = fmaxf(kamax, fabsf(k_smem[warp][u * 32 + lane]));
      kamax = kern::gpu::warp_reduce_max(kamax);
      if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
      const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
      int8_t* kh_dst = static_cast<int8_t*>(k_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        kh_dst[d] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k_smem[warp][d] * k_inv))));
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

}  // namespace

bool is_dflash_gguf(const vx::gguf::ModelFiles& mf) {
  const auto* arch = mf.kv("general.architecture");
  return arch != nullptr && (arch->s == "dflash" || arch->s == "dflash2");
}

uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf, int max_context, bool kv_int8) {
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

  const int spec_win = std::max(engine::kMaxSpecWindow, s.block_size);
  uint64_t kv_b = 0;
  for (int l = 0; l < s.n_layer; ++l) {
    const bool swa = s.layer_is_sliding[static_cast<size_t>(l)] && s.sliding_window > 0;
    const int cap = swa ? dflash2::kv_ring_capacity(max_context + spec_win, s.sliding_window)
                        : (max_context + spec_win + 8);
    if (kv_int8) {
      kv_b += static_cast<uint64_t>(cap) * 2ull * s.kv_dim() * sizeof(int8_t) +
              static_cast<uint64_t>(cap) * 2ull * s.n_head_kv * sizeof(__half);
    } else {
      kv_b += static_cast<uint64_t>(cap) * 2ull * s.kv_dim() * sizeof(__half);
    }
  }
  const uint64_t tap_b = static_cast<uint64_t>(engine::kPrefillChunkSize) * s.concat_tap_dim() * sizeof(uint16_t);
  const int max_k = std::max({s.concat_tap_dim(), s.n_embd, s.q_dim(), s.n_ff});
  const uint64_t unpack_b = 128ull * static_cast<uint64_t>(max_k) * sizeof(__half);
  const uint64_t scratch_b = 96ull * 1024 * 1024 + unpack_b;
  return weight_b + kv_b + tap_b + scratch_b;
}

struct DFlashDrafter::Impl {
  struct LayerGpu {
    bool is_sliding = false;
    bool is_causal = true;
    int swa_ring_cap = 0;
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
  bool kv_int8 = true;
  int proposal_top_k_val = 16;
  int committed_len = 0;
  int max_committed_since_reset = 0;
  int max_written_end_since_reset = 0;
  int min_swa_ring_cap = 0;
  int min_valid_pos = 0;
  float eff_embd_scale = 1.0f;
  bool use_wmma_fp16 = false;
  bool fitq_uses_wmma = false;
  bool can_skip_f32_nvfp4 = false;

  double total_ms = 0.0;
  double last_prop_ms = 0.0;
  uint64_t calls = 0;
  uint64_t reset_gen = 0;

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
  uint32_t* d_bidir_mask = nullptr;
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

  // CUDA Graph step metadata & pinned staging for zero-overhead async propose_block & ingest_indexed_taps
  DFlashStepMeta* h_step_meta_pin = nullptr;
  DFlashStepMeta* d_step_meta = nullptr;
  int32_t* h_pos_pin = nullptr;
  int32_t* h_swa_slots_pin = nullptr;
  uint32_t* h_bidir_pin = nullptr;
  int32_t* h_row_idx_pin = nullptr;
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
    kv_int8 = target.uses_int8_kv();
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

    layers.resize(static_cast<size_t>(spec.n_layer));
    bool any_conv = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p = "blk." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && (spec.sliding_window > 0);
      lg.is_causal = spec.layer_is_causal[static_cast<size_t>(l)];
      lg.swa_ring_cap = lg.is_sliding
                            ? dflash2::kv_ring_capacity(max_context + engine::kMaxSpecWindow, spec.sliding_window)
                            : 0;
      lg.kv_cap_tokens = lg.is_sliding ? lg.swa_ring_cap
                                       : (max_context + engine::kMaxSpecWindow + 8);
      if (lg.is_sliding && lg.swa_ring_cap > 0) {
        min_swa_ring_cap = (min_swa_ring_cap == 0) ? lg.swa_ring_cap : std::min(min_swa_ring_cap, lg.swa_ring_cap);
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

      if (kv_int8) {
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
    }

    AXD_DF_CK(cudaMallocHost(&h_root_embd_pin, static_cast<size_t>(engine::kMaxSpecWindow) * spec.n_embd * sizeof(float)));
    target.dequant_token_embedding(spec.mask_token_id, h_root_embd_pin, eff_embd_scale);
    AXD_DF_CK(cudaMalloc(&d_mask_embd, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    AXD_DF_CK(cudaMemcpy(d_mask_embd, h_root_embd_pin,
                         static_cast<size_t>(spec.n_embd) * sizeof(float), cudaMemcpyHostToDevice));

    const size_t ic = static_cast<size_t>(kIngestChunk);
    const size_t mw = static_cast<size_t>(engine::kMaxSpecWindow);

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
    AXD_DF_CK(cudaMalloc(&d_k_raw, ic * spec.kv_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_v_raw, ic * spec.kv_dim() * sizeof(float)));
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
    AXD_DF_CK(cudaMalloc(&d_bidir_mask, mw * sizeof(uint32_t)));
    AXD_DF_CK(cudaMalloc(&d_step_meta, sizeof(DFlashStepMeta)));
    AXD_DF_CK(cudaMallocHost(&h_step_meta_pin, sizeof(DFlashStepMeta)));
    AXD_DF_CK(cudaMallocHost(&h_pos_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_swa_slots_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_bidir_pin, mw * sizeof(uint32_t)));
    AXD_DF_CK(cudaMallocHost(&h_row_idx_pin, ic * sizeof(int32_t)));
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
      AXD_DF_CK(cudaMalloc(&d_xq, ic * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    }
    if (use_wmma_fp16) {
      AXD_DF_CK(cudaMalloc(&d_x_rot_f16, ic * max_nb128 * 128 * sizeof(__half)));
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const size_t want_b = 128ull * static_cast<size_t>(max_k) * sizeof(__half);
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
    chf(h_step_meta_pin);
    chf(h_pos_pin);
    chf(h_swa_slots_pin);
    chf(h_bidir_pin);
    chf(h_row_idx_pin);
    if (ev_row_idx_done) { (void)cudaEventDestroy(ev_row_idx_done); ev_row_idx_done = nullptr; }
    cf(d_step_meta);
    cf(d_tap_f32); cf(d_fc_out); cf(d_ctx_feat); cf(d_x); cf(d_x_norm);
    cf(d_conv_tmp); cf(d_conv_dyn);
    cf(d_q); cf(d_k_raw); cf(d_v_raw); cf(d_attn_out); cf(d_proj_tmp);
    cf(d_gate_buf); cf(d_up_buf); cf(d_logits); cf(d_argmax);
    cf(d_argmax_pval); cf(d_argmax_pidx);
    cf(d_row_idx); cf(d_positions); cf(d_slots_swa); cf(d_bidir_mask);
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
                       bool pre_cast_f16 = false) {
    if (df_needs_f16_act(w.type) && use_wmma_fp16 && !pre_cast_f16) {
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(stream, d_in, w.ncols, M, w.ncols, d_x_rot_f16);
    }
    kern::gpu::launch_dense_linear_cuda(stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
                                        d_in, w.ncols,
                                        d_xq,
                                        nullptr, nullptr, M, d_out, w.nrows,
                                        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                        use_wmma_fp16 ? d_x_rot_f16 : nullptr, /*force_wmma_fp16=*/false,
                                        d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp, w.scale2);
  }

  void linear_prequant_2seg(const DeviceWeight2D& w, const float* d_in, int M,
                            float* d_out0, int rows0,
                            float* d_out1, int rows1,
                            bool pre_cast_f16 = false) {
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
                                             d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp);
  }

  void linear_prequant_3seg(const DeviceWeight2D& w, const float* d_in, int M,
                            float* d_out0, int rows0,
                            float* d_out1, int rows1,
                            float* d_out2, int rows2,
                            bool pre_cast_f16 = false) {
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
                                             d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp);
  }

  void linear_shared(const DeviceWeight2D& w, const float* d_in, int M, float* d_out, DFlashSharedActState& st) {
    prepare_shared_act(w.type, d_in, w.ncols, M, st);
    linear_prequant(w, d_in, M, d_out, /*pre_cast_f16=*/true);
  }

  void linear_shared_2seg(const DeviceWeight2D& w, const float* d_in, int M,
                          float* d_out0, int rows0,
                          float* d_out1, int rows1,
                          DFlashSharedActState& st) {
    prepare_shared_act(w.type, d_in, w.ncols, M, st);
    linear_prequant_2seg(w, d_in, M, d_out0, rows0, d_out1, rows1, /*pre_cast_f16=*/true);
  }

  void linear_shared_3seg(const DeviceWeight2D& w, const float* d_in, int M,
                          float* d_out0, int rows0,
                          float* d_out1, int rows1,
                          float* d_out2, int rows2,
                          DFlashSharedActState& st) {
    prepare_shared_act(w.type, d_in, w.ncols, M, st);
    linear_prequant_3seg(w, d_in, M, d_out0, rows0, d_out1, rows1, d_out2, rows2, /*pre_cast_f16=*/true);
  }

  void linear_proj(const DeviceWeight2D& w, const float* d_in, int M, float* d_out,
                   bool pre_cast_f16 = false) {
    if (df_is_trellis128(w.type)) {
      quant_act(d_in, w.ncols, M, df_is_vtq(w.type));
    }
    linear_prequant(w, d_in, M, d_out, pre_cast_f16);
  }

  void ingest_chunk_internal(const uint16_t* d_taps_bf16,
                             const int32_t* h_indices_or_null,
                             int row_offset,
                             int start_pos,
                             int chunk) {
    if (chunk <= 0) return;
    const int concat_d = spec.concat_tap_dim();
    if (h_indices_or_null) {
      if (row_idx_event_pending) {
        AXD_DF_CK(cudaEventSynchronize(ev_row_idx_done));
        row_idx_event_pending = false;
      }
      std::memcpy(h_row_idx_pin, h_indices_or_null, static_cast<size_t>(chunk) * sizeof(int32_t));
      AXD_DF_CK(cudaMemcpyAsync(d_row_idx, h_row_idx_pin,
                                static_cast<size_t>(chunk) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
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

    linear_proj(w_fc, d_tap_f32, chunk, d_fc_out, /*pre_cast_f16=*/fc_f16);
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
      if (start_pos + chunk > (lg.is_sliding ? (max_context + 65536) : lg.kv_cap_tokens)) {
        vx::fail("DFlashDrafter: context overflow at pos {} (cap={})", start_pos + chunk, lg.kv_cap_tokens);
      }
      if (lg.wqkv.d_ptr != nullptr) {
        linear_shared_2seg(lg.wqkv, d_ctx_feat, chunk, d_k_raw, spec.kv_dim(), d_v_raw, spec.kv_dim(), kv_st);
      } else if (lg.wkv.d_ptr != nullptr) {
        linear_shared_2seg(lg.wkv, d_ctx_feat, chunk, d_k_raw, spec.kv_dim(), d_v_raw, spec.kv_dim(), kv_st);
      } else {
        linear_shared(lg.wk, d_ctx_feat, chunk, d_k_raw, kv_st);
        linear_shared(lg.wv, d_ctx_feat, chunk, d_v_raw, kv_st);
      }

      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      if (kv_int8) {
        k_ctx_kv_prep_and_cache_write<true><<<kv_grid, 256, 0, stream>>>(
            d_k_raw, d_v_raw, lg.d_k_norm,
            chunk, spec.n_head_kv, spec.head_dim,
            spec.rope_base, spec.rms_eps,
            lg.is_sliding, ring_or_cap, start_pos,
            lg.d_k_cache, lg.d_v_cache, lg.d_k_scale, lg.d_v_scale);
      } else {
        k_ctx_kv_prep_and_cache_write<false><<<kv_grid, 256, 0, stream>>>(
            d_k_raw, d_v_raw, lg.d_k_norm,
            chunk, spec.n_head_kv, spec.head_dim,
            spec.rope_base, spec.rms_eps,
            lg.is_sliding, ring_or_cap, start_pos,
            lg.d_k_cache, lg.d_v_cache);
      }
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
int DFlashDrafter::committed_len() const { return impl_->committed_len; }
double DFlashDrafter::total_draft_ms() const { return impl_->total_ms; }
double DFlashDrafter::last_propose_ms() const { return impl_->last_prop_ms; }
uint64_t DFlashDrafter::draft_calls() const { return impl_->calls; }
uint64_t DFlashDrafter::reset_generation() const { return impl_->reset_gen; }

void DFlashDrafter::reset_kv() {
  impl_->committed_len = 0;
  impl_->max_committed_since_reset = 0;
  impl_->max_written_end_since_reset = 0;
  impl_->min_valid_pos = 0;
  ++impl_->reset_gen;
}

void DFlashDrafter::truncate_kv(int new_len) {
  impl_->committed_len = std::clamp(new_len, 0, impl_->committed_len);
  if (impl_->min_valid_pos > impl_->committed_len) {
    impl_->min_valid_pos = impl_->committed_len;
  }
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

bool DFlashDrafter::can_reuse_kv_prefix(int prefix_len, int first_draft_pos) const {
  if (prefix_len <= 0 || prefix_len > impl_->committed_len || prefix_len >= impl_->max_context) {
    return false;
  }
  const int spec_margin = dflash2::kv_max_proposal_margin(
      impl_->spec.block_size, /*supports_chain2=*/true, engine::kMaxSpecWindow);
  const int check_pos = (first_draft_pos > prefix_len) ? first_draft_pos : prefix_len;
  const int eff_min_valid_pos = std::min(impl_->min_valid_pos, prefix_len);
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (!lg.is_sliding) {
      if (impl_->min_valid_pos > 0) return false;
      continue;
    }
    const int eff_w = dflash2::kv_effective_sliding_window(
        impl_->spec.sliding_window, lg.swa_ring_cap, impl_->max_context + engine::kMaxSpecWindow, spec_margin);
    const int oldest_needed = std::max(0, check_pos - (eff_w - 1));
    if (eff_min_valid_pos > oldest_needed) return false;
    const int mw = std::max(impl_->max_committed_since_reset, impl_->max_written_end_since_reset);
    if (!dflash2::kv_ring_covers_bounds(prefix_len, mw,
                                        eff_w, lg.swa_ring_cap, lg.swa_ring_cap - 1, first_draft_pos)) {
      return false;
    }
  }
  return true;
}

void DFlashDrafter::ingest_contiguous_taps(const uint16_t* d_taps_bf16, int start_pos, int num_tokens) {
  if (!d_taps_bf16 || num_tokens <= 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  if (start_pos > impl_->committed_len) {
    // All-SWA tail-only prefill skipped positions `[committed_len, start_pos)`: record exact valid floor
    // so subsequent prefix-cache checks never reuse a truncated prefix whose SWA window reads skipped slots!
    impl_->min_valid_pos = std::max(impl_->min_valid_pos, start_pos);
  }
  const int safe_cap = (impl_->min_swa_ring_cap > 0) ? std::min(kIngestChunk, impl_->min_swa_ring_cap) : kIngestChunk;
  for (int off = 0; off < num_tokens; off += safe_cap) {
    const int chunk = std::min(safe_cap, num_tokens - off);
    impl_->ingest_chunk_internal(d_taps_bf16, nullptr, off, start_pos + off, chunk);
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->committed_len = start_pos + num_tokens;
  impl_->max_committed_since_reset = std::max(impl_->max_committed_since_reset, impl_->committed_len);
  impl_->max_written_end_since_reset = std::max(impl_->max_written_end_since_reset, start_pos + num_tokens);
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_indexed_taps(const uint16_t* d_taps_bf16,
                                        std::span<const int32_t> row_indices,
                                        int start_pos,
                                        bool sync_after) {
  if (!d_taps_bf16 || row_indices.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const int total = static_cast<int>(row_indices.size());
  const int safe_cap = (impl_->min_swa_ring_cap > 0) ? std::min(kIngestChunk, impl_->min_swa_ring_cap) : kIngestChunk;
  for (int off = 0; off < total; off += safe_cap) {
    const int chunk = std::min(safe_cap, total - off);
    impl_->ingest_chunk_internal(d_taps_bf16, row_indices.data() + off, 0, start_pos + off, chunk);
  }
  if (sync_after) {
    AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
    impl_->row_idx_event_pending = false;
  }
  impl_->committed_len = start_pos + total;
  impl_->max_committed_since_reset = std::max(impl_->max_committed_since_reset, impl_->committed_len);
  impl_->max_written_end_since_reset = std::max(impl_->max_written_end_since_reset, start_pos + total);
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
                                  int max_draft_out) {
  if (verify_size <= 1) return;
  const int q_len = std::min(verify_size, impl_->spec.block_size);
  const int k_pfx = 1;
  const int n_draft_body = q_len - k_pfx;
  const int n_draft = (max_draft_out > 0 && max_draft_out < n_draft_body) ? max_draft_out : n_draft_body;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const auto& s = impl_->spec;
  const int spec_margin = dflash2::kv_max_proposal_margin(
      s.block_size, /*supports_chain2=*/true, engine::kMaxSpecWindow);
  if (q_len > spec_margin) {
    vx::fail("DFlashDrafter: propose_block q_len {} exceeds max_proposal_margin {}", q_len, spec_margin);
  }
  const int start = impl_->committed_len;
  int swa_ring = -1;
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (lg.is_sliding) {
      if (swa_ring < 0) swa_ring = lg.swa_ring_cap;
      if (lg.swa_ring_cap != swa_ring) {
        vx::fail("DFlashDrafter: inconsistent sliding ring cap at layer {} ({} vs {})", l, lg.swa_ring_cap, swa_ring);
      }
      if (lg.swa_ring_cap < q_len) {
        vx::fail("DFlashDrafter: sliding ring cap {} < q_len {} at layer {}",
                 lg.swa_ring_cap, q_len, l);
      }
    } else if (start < 0 || start + q_len > lg.kv_cap_tokens) {
      vx::fail("DFlashDrafter: propose_block context overflow at layer {} (start={} + q_len={} > kv_cap={})",
               l, start, q_len, lg.kv_cap_tokens);
    }
  }
  impl_->max_written_end_since_reset = std::max(impl_->max_written_end_since_reset, start + q_len);
  if (swa_ring < 0) swa_ring = std::max(s.sliding_window, 512);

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
    impl_->h_swa_slots_pin[m] = df_ring_wrap(start + m, swa_ring);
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
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_bidir_mask, impl_->h_bidir_pin, q_len * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_step_meta, impl_->h_step_meta_pin, sizeof(DFlashStepMeta),
                            cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const dim3 attn_grid(static_cast<unsigned>(s.n_head), static_cast<unsigned>(q_len));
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

      const int32_t* d_slots = lg.is_sliding ? impl_->d_slots_swa : nullptr;
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      const int eff_swa_win = lg.is_sliding
                                  ? dflash2::kv_effective_sliding_window(
                                        s.sliding_window, lg.swa_ring_cap, impl_->max_context + engine::kMaxSpecWindow,
                                        spec_margin)
                                  : 0;

      impl_->df_pt0();
      const int prep_items = q_len * (s.n_head + s.n_head_kv);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);
      if (impl_->kv_int8) {
        kern::gpu::launch_qkv_prep_and_cache_write<true>(
            impl_->stream, prep_grid,
            impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
            nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
            q_len, s.n_head, s.n_head_kv, s.head_dim, /*rope_dim=*/s.head_dim,
            s.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, s.rms_eps, /*norm_add_unit=*/false,
            /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
            impl_->d_positions, d_slots, lg.d_k_cache, lg.d_v_cache, lg.d_k_scale, lg.d_v_scale);

        if (s.head_dim == 128) {
          kern::gpu::k_flash_tree_attention_d128<true><<<attn_grid, 256, 0, impl_->stream>>>(
              impl_->d_q, lg.d_k_cache, lg.d_v_cache,
              q_len, /*prefix_len=*/0, s.n_head, s.n_head_kv,
              attn_scale, /*softcap=*/0.0f,
              lg.is_sliding, eff_swa_win, ring_or_cap,
              impl_->d_positions, d_slots,
              lg.is_causal ? nullptr : impl_->d_bidir_mask,
              impl_->d_attn_out,
              lg.d_k_scale, lg.d_v_scale,
              &impl_->d_step_meta->prefix_len);
        } else {
          kern::gpu::k_flash_tree_attention<true><<<attn_grid, 256, 0, impl_->stream>>>(
              impl_->d_q, lg.d_k_cache, lg.d_v_cache,
              q_len, /*prefix_len=*/0, s.n_head, s.n_head_kv, s.head_dim,
              attn_scale, /*softcap=*/0.0f,
              lg.is_sliding, eff_swa_win, ring_or_cap,
              impl_->d_positions, d_slots,
              lg.is_causal ? nullptr : impl_->d_bidir_mask,
              impl_->d_attn_out,
              lg.d_k_scale, lg.d_v_scale,
              &impl_->d_step_meta->prefix_len);
        }
      } else {
        kern::gpu::launch_qkv_prep_and_cache_write<false>(
            impl_->stream, prep_grid,
            impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
            nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
            q_len, s.n_head, s.n_head_kv, s.head_dim, /*rope_dim=*/s.head_dim,
            s.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, s.rms_eps, /*norm_add_unit=*/false,
            /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
            impl_->d_positions, d_slots, lg.d_k_cache, lg.d_v_cache);

        if (s.head_dim == 128) {
          kern::gpu::k_flash_tree_attention_d128<false><<<attn_grid, 256, 0, impl_->stream>>>(
              impl_->d_q, lg.d_k_cache, lg.d_v_cache,
              q_len, /*prefix_len=*/0, s.n_head, s.n_head_kv,
              attn_scale, /*softcap=*/0.0f,
              lg.is_sliding, eff_swa_win, ring_or_cap,
              impl_->d_positions, d_slots,
              lg.is_causal ? nullptr : impl_->d_bidir_mask,
              impl_->d_attn_out,
              nullptr, nullptr,
              &impl_->d_step_meta->prefix_len);
        } else {
          kern::gpu::k_flash_tree_attention<false><<<attn_grid, 256, 0, impl_->stream>>>(
              impl_->d_q, lg.d_k_cache, lg.d_v_cache,
              q_len, /*prefix_len=*/0, s.n_head, s.n_head_kv, s.head_dim,
              attn_scale, /*softcap=*/0.0f,
              lg.is_sliding, eff_swa_win, ring_or_cap,
              impl_->d_positions, d_slots,
              lg.is_causal ? nullptr : impl_->d_bidir_mask,
              impl_->d_attn_out,
              nullptr, nullptr,
              &impl_->d_step_meta->prefix_len);
        }
      }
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
                       static_cast<uint8_t>(gpu_embd_gather ? 1 : 0)};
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
  const int spec_margin = dflash2::kv_max_proposal_margin(
      s.block_size, /*supports_chain2=*/true, engine::kMaxSpecWindow);
  if (q_len > spec_margin) return;
  const int start = impl_->committed_len;
  int swa_ring = -1;
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (lg.is_sliding) {
      if (swa_ring < 0) swa_ring = lg.swa_ring_cap;
      if (lg.swa_ring_cap < q_len) return;
    } else if (start < 0 || start + q_len > lg.kv_cap_tokens) {
      return;
    }
  }
  impl_->max_written_end_since_reset = std::max(impl_->max_written_end_since_reset, start + q_len);
  if (swa_ring < 0) swa_ring = std::max(s.sliding_window, 512);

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
    impl_->h_swa_slots_pin[m] = df_ring_wrap(start + m, swa_ring);
    impl_->h_bidir_pin[m] = (m < k_pfx - 1) ? pfx_mask : full_mask;
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_positions, impl_->h_pos_pin, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_slots_swa, impl_->h_swa_slots_pin, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_bidir_mask, impl_->h_bidir_pin, q_len * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_step_meta, impl_->h_step_meta_pin, sizeof(DFlashStepMeta),
                            cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const dim3 attn_grid(static_cast<unsigned>(s.n_head), static_cast<unsigned>(q_len));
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

      const int32_t* d_slots = lg.is_sliding ? impl_->d_slots_swa : nullptr;
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      const int eff_swa_win = lg.is_sliding
                                  ? dflash2::kv_effective_sliding_window(
                                        s.sliding_window, lg.swa_ring_cap, impl_->max_context + engine::kMaxSpecWindow,
                                        spec_margin)
                                  : 0;
      impl_->df_pt0();
      const int prep_items = q_len * (s.n_head + s.n_head_kv);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);
      if (impl_->kv_int8) {
        kern::gpu::launch_qkv_prep_and_cache_write<true>(
            impl_->stream, prep_grid, impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
            nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
            q_len, s.n_head, s.n_head_kv, s.head_dim, s.head_dim,
            s.rope_base, true, false, s.rms_eps, false, false, false,
            lg.is_sliding, ring_or_cap, impl_->d_positions, d_slots,
            lg.d_k_cache, lg.d_v_cache, lg.d_k_scale, lg.d_v_scale);
        if (s.head_dim == 128) {
          kern::gpu::k_flash_tree_attention_d128<true><<<attn_grid, 256, 0, impl_->stream>>>(
              impl_->d_q, lg.d_k_cache, lg.d_v_cache, q_len, 0, s.n_head, s.n_head_kv,
              attn_scale, 0.0f, lg.is_sliding, eff_swa_win, ring_or_cap,
              impl_->d_positions, d_slots, lg.is_causal ? nullptr : impl_->d_bidir_mask,
              impl_->d_attn_out, lg.d_k_scale, lg.d_v_scale, &impl_->d_step_meta->prefix_len);
        } else {
          kern::gpu::k_flash_tree_attention<true><<<attn_grid, 256, 0, impl_->stream>>>(
              impl_->d_q, lg.d_k_cache, lg.d_v_cache, q_len, 0, s.n_head, s.n_head_kv, s.head_dim,
              attn_scale, 0.0f, lg.is_sliding, eff_swa_win, ring_or_cap,
              impl_->d_positions, d_slots, lg.is_causal ? nullptr : impl_->d_bidir_mask,
              impl_->d_attn_out, lg.d_k_scale, lg.d_v_scale, &impl_->d_step_meta->prefix_len);
        }
      } else {
        kern::gpu::launch_qkv_prep_and_cache_write<false>(
            impl_->stream, prep_grid, impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
            nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
            q_len, s.n_head, s.n_head_kv, s.head_dim, s.head_dim,
            s.rope_base, true, false, s.rms_eps, false, false, false,
            lg.is_sliding, ring_or_cap, impl_->d_positions, d_slots,
            lg.d_k_cache, lg.d_v_cache);
        if (s.head_dim == 128) {
          kern::gpu::k_flash_tree_attention_d128<false><<<attn_grid, 256, 0, impl_->stream>>>(
              impl_->d_q, lg.d_k_cache, lg.d_v_cache, q_len, 0, s.n_head, s.n_head_kv,
              attn_scale, 0.0f, lg.is_sliding, eff_swa_win, ring_or_cap,
              impl_->d_positions, d_slots, lg.is_causal ? nullptr : impl_->d_bidir_mask,
              impl_->d_attn_out, nullptr, nullptr, &impl_->d_step_meta->prefix_len);
        } else {
          kern::gpu::k_flash_tree_attention<false><<<attn_grid, 256, 0, impl_->stream>>>(
              impl_->d_q, lg.d_k_cache, lg.d_v_cache, q_len, 0, s.n_head, s.n_head_kv, s.head_dim,
              attn_scale, 0.0f, lg.is_sliding, eff_swa_win, ring_or_cap,
              impl_->d_positions, d_slots, lg.is_causal ? nullptr : impl_->d_bidir_mask,
              impl_->d_attn_out, nullptr, nullptr, &impl_->d_step_meta->prefix_len);
        }
      }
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
                       static_cast<uint8_t>(gpu_embd_gather ? 1 : 0)};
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

int DFlashDrafter::kv_ring_cap() const {
  for (const auto& lg : impl_->layers) {
    if (lg.is_sliding) return lg.swa_ring_cap;
  }
  return 0;
}

int DFlashDrafter::effective_sliding_window() const {
  const int cap = kv_ring_cap();
  if (cap <= 0) return 0;
  return dflash2::kv_effective_sliding_window(
      impl_->spec.sliding_window, cap, impl_->max_context + engine::kMaxSpecWindow,
      dflash2::kv_max_proposal_margin(impl_->spec.block_size, /*supports_chain2=*/true, engine::kMaxSpecWindow));
}

void DFlashDrafter::warmup_eager_draft_graphs(int32_t dummy_root_token) {
  const int max_b = block_size();
  if (max_b < 2) return;
  const bool has_sel = supports_sparse_proposal();
  const int n_vocab = impl_->target.shared_output_head().n_vocab;
  const int32_t tok = std::clamp(dummy_root_token, 0, std::max(0, n_vocab - 1));
  std::vector<int32_t> tmp_toks(static_cast<size_t>(max_b), 0);
  DFlashProposal tmp_prop{};

  const double saved_last = impl_->last_prop_ms;
  const double saved_tot = impl_->total_ms;
  const uint64_t saved_calls = impl_->calls;

  for (int b : dflash2::kEagerDraftGraphBuckets) {
    if (b < 2 || b > max_b) continue;
    for (int pass = 0; pass < 2; ++pass) {
      propose_block(tok, b, tmp_toks.data(), nullptr, 0.0f, 0ULL, nullptr, nullptr,
                    has_sel ? &tmp_prop : nullptr, 0);
    }
  }

  impl_->last_prop_ms = saved_last;
  impl_->total_ms = saved_tot;
  impl_->calls = saved_calls;
}

}  // namespace axd::spec
