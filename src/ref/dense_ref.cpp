#include "ref/dense_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#include "core/error.h"
#include "kern/cpu_fitq_avx2.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"
#if defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#include "quant/fitq_encoder_128.h"
#include "quant/vtq_encoder_sm70.h"
#endif

namespace axd::ref {

size_t RawTensor::row_bytes() const {
  return vx::quant::row_bytes(type, ncols);
}

namespace {

std::vector<float> read_norm_fp32(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo* ti) {
  if (!ti) return {};
  const int n = static_cast<int>(ti->n_elems);
  std::vector<float> out(static_cast<size_t>(n));
  vx::quant::dequant_row(ti->type, mf.tensor_data(*ti), n, out.data());
  return out;
}

RawTensor bind_raw_tensor(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo* ti) {
  RawTensor rt;
  if (!ti) return rt;
  rt.type = ti->type;
  rt.ncols = static_cast<int>(ti->shape.at(0));
  rt.nrows = static_cast<int>(ti->shape.size() >= 2 ? ti->shape.at(1) : 1);
  rt.data = mf.tensor_data(*ti);
  // `.scale2` / `.input_scale` are ModelOpt NVFP4 companion scalars; ignore any stale companion scalars on non-NVFP4 tensors.
  if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(ti->type))) {
    if (const auto* s2 = mf.tensor(ti->name + ".scale2")) {
      auto v = read_norm_fp32(mf, s2);
      if (!v.empty()) rt.scale2 = v[0];
    }
    if (const auto* isc = mf.tensor(ti->name + ".input_scale")) {
      auto v = read_norm_fp32(mf, isc);
      if (!v.empty()) rt.input_scale = v[0];
    }
  }
  return rt;
}

void encode_matrix_fitq(uint32_t fitq_type, const std::vector<float>& f32, int nrows, int ncols,
                        RawTensor& out, bool use_gpu_encoder) {
  out.type = fitq_type;
  out.nrows = nrows;
  out.ncols = ncols;
  out.scale2 = 1.0f;
  const size_t rb = vx::quant::row_bytes(fitq_type, ncols);
  out.owned.resize(static_cast<size_t>(nrows) * rb);
  if (static_cast<vx::GgmlType>(fitq_type) == vx::GgmlType::GGML_NVFP4) {
    float gmax = 0.0f;
    for (float v : f32) gmax = std::max(gmax, std::fabs(v));
    // ModelOpt convention: global scale2 = gmax / (6.0 * 448.0) so max block scale fits UE4M3 <= 448.
    const float s2 = (gmax > 1e-12f) ? (gmax / (6.0f * 448.0f)) : 1.0f;
    out.scale2 = s2;
    const int nb64 = ncols / 64;
    for (int r = 0; r < nrows; ++r) {
      const float* row = f32.data() + static_cast<size_t>(r) * ncols;
      uint8_t* dst = out.owned.data() + static_cast<size_t>(r) * rb;
      for (int b = 0; b < nb64; ++b) {
        vx::quant::nvfp4::encode_block_nvfp4(row + b * 64, s2, dst + static_cast<size_t>(b) * 36);
      }
    }
    return;
  }
#if defined(AXD_HAVE_CUDA)
  int cur_dev = 0;
  (void)cudaGetDevice(&cur_dev);
  if (use_gpu_encoder && vx::quant::fitq::is_fitq(static_cast<int>(fitq_type))) {
    const int64_t n_blocks = (static_cast<int64_t>(nrows) * ncols) / 128;
    double sqnr = 0.0;
    if (fitq128_encode_f32(cur_dev, static_cast<int>(fitq_type), f32.data(), n_blocks, out.owned.data(), &sqnr) == 0) {
      return;
    }
  }
  if (use_gpu_encoder && vx::quant::vtq::is_vtq(static_cast<int>(fitq_type))) {
    const int64_t n_blocks = (static_cast<int64_t>(nrows) * ncols) / 128;
    double sqnr = 0.0;
    if (vtq128_encode_f32(cur_dev, static_cast<int>(fitq_type), f32.data(), n_blocks, out.owned.data(), &sqnr) == 0) {
      return;
    }
  }
#else
  (void)use_gpu_encoder;
#endif
  for (int r = 0; r < nrows; ++r) {
    vx::quant::encode_fitq128_host_test(fitq_type, f32.data() + static_cast<size_t>(r) * ncols,
                                        ncols, out.owned.data() + static_cast<size_t>(r) * rb);
  }
}

void ref_rmsnorm(const float* x, const std::vector<float>& w, int D, float eps, bool add_unit, float* y) {
  double sq = 0.0;
  for (int i = 0; i < D; ++i) sq += static_cast<double>(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
  for (int i = 0; i < D; ++i) {
    float sc = inv;
    if (!w.empty()) sc *= (add_unit ? (1.0f + w[i]) : w[i]);
    y[i] = x[i] * sc;
  }
}

void ref_rope_inplace(float* vec, int head_dim, int rope_dim, int pos, float base, bool neox, bool proportional,
                      model::RopeScalingType scaling_type = model::RopeScalingType::None,
                      float scale_factor = 1.0f, float p0 = 1.0f, float p1 = 4.0f,
                      int orig_ctx = 8192, float yarn_mscale = 1.0f,
                      const float* rope_freqs = nullptr, int rope_freqs_len = 0) {
  if (rope_dim <= 0) return;
  const int half = rope_dim / 2;
  const float denom = static_cast<float>(proportional ? head_dim : rope_dim);
  const int neox_stride = proportional ? (head_dim / 2) : half;
  constexpr float kTwoPi = 6.28318530717958647692f;
  float yarn_low = 0.0f, yarn_high = 0.0f;
  const bool use_freq_factors = (rope_freqs != nullptr && rope_freqs_len > 0);
  const bool do_yarn = (!use_freq_factors && scaling_type == model::RopeScalingType::Yarn && scale_factor > 1.0f &&
                        orig_ctx > 0 && base > 1.0f);
  if (do_yarn) {
    auto corr_dim = [&](float nrot) -> float {
      return (denom * std::log(static_cast<float>(orig_ctx) / (nrot * kTwoPi))) / (2.0f * std::log(base));
    };
    yarn_low = std::max(0.0f, std::floor(corr_dim(p0)));
    yarn_high = std::min(static_cast<float>(half - 1), std::ceil(corr_dim(p1)));
  }
  const bool do_llama3 = (!use_freq_factors && (scaling_type == model::RopeScalingType::Llama3 ||
                          (scaling_type == model::RopeScalingType::None && scale_factor > 1.0f)));
  for (int p = 0; p < half; ++p) {
    float freq = std::pow(base, -static_cast<float>(2 * p) / denom);
    if (use_freq_factors) {
      if (p < rope_freqs_len && rope_freqs[p] > 0.0f) {
        freq /= rope_freqs[p];
      }
    } else if (scaling_type == model::RopeScalingType::Linear && scale_factor > 1.0f) {
      freq /= scale_factor;
    } else if (do_yarn) {
      const float span = std::max(0.001f, yarn_high - yarn_low);
      const float ramp = std::clamp((static_cast<float>(p) - yarn_low) / span, 0.0f, 1.0f);
      freq = freq * ((1.0f - ramp) + ramp / scale_factor);
    } else if (do_llama3 && scale_factor > 1.0f && orig_ctx > 0 && p1 > p0 && freq > 0.0f) {
      const float f_orig = static_cast<float>(orig_ctx);
      const float wavelen = kTwoPi / freq;
      const float low_wl = f_orig / p0;
      const float high_wl = f_orig / p1;
      if (wavelen > low_wl) {
        freq /= scale_factor;
      } else if (wavelen >= high_wl) {
        const float smooth = (f_orig / wavelen - p0) / (p1 - p0);
        freq = (1.0f - smooth) * (freq / scale_factor) + smooth * freq;
      }
    }
    const float ang = static_cast<float>(pos) * freq;
    const float ms = (!use_freq_factors && scaling_type == model::RopeScalingType::Yarn) ? yarn_mscale : 1.0f;
    const float c = std::cos(ang) * ms;
    const float s = std::sin(ang) * ms;
    const int i0 = neox ? p : (2 * p);
    const int i1 = neox ? (p + neox_stride) : (2 * p + 1);
    const float x0 = vec[i0], x1 = vec[i1];
    vec[i0] = x0 * c - x1 * s;
    vec[i1] = x1 * c + x0 * s;
  }
}

void ref_matvec(const RawTensor& W, const float* x, float* y) {
  std::vector<float> row(static_cast<size_t>(W.ncols));
  const size_t rb = W.row_bytes();
  for (int r = 0; r < W.nrows; ++r) {
    vx::quant::dequant_row_scaled(W.type, W.ptr() + static_cast<size_t>(r) * rb, W.ncols, W.scale2, row.data());
    double s = 0.0;
    for (int k = 0; k < W.ncols; ++k) s += static_cast<double>(row[k]) * x[k];
    y[r] = static_cast<float>(s);
  }
}

void fwht128_cpu_inplace(float* v, int head_dim) {
  if ((head_dim % 128) != 0) return;
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  for (int base = 0; base < head_dim; base += 128) {
    float* p = v + base;
    for (int h = 1; h < 128; h <<= 1) {
      for (int i = 0; i < 128; i += (h << 1)) {
        for (int j = i; j < i + h; ++j) {
          const float a = p[j];
          const float b = p[j + h];
          p[j] = a + b;
          p[j + h] = a - b;
        }
      }
    }
    for (int i = 0; i < 128; ++i) p[i] *= kInvSqrt128;
  }
}

void quant_deq_nvfp4_head_cpu(float* vec, int head_dim) {
  for (int b = 0; b + 16 <= head_dim; b += 16) {
    float* blk = vec + b;
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(blk[i]));
    const uint8_t sc_u8 = vx::quant::nvfp4::f32_to_ue4m3(amax / 6.0f);
    const float eff_d = vx::quant::nvfp4::ue4m3_to_f32(sc_u8);
    const float inv_d = (eff_d > 1e-30f) ? (1.0f / eff_d) : 0.0f;
    for (int i = 0; i < 16; ++i) {
      const uint8_t nib = vx::quant::nvfp4::f32_to_e2m1(blk[i] * inv_d);
      blk[i] = vx::quant::nvfp4::e2m1_to_f32(nib) * eff_d;
    }
  }
}

}  // namespace

RawDenseWeights load_raw_weights_from_gguf(const vx::gguf::ModelFiles& mf, const model::BoundDenseModel& bm) {
  RawDenseWeights rw;
  rw.spec = bm.spec;
  rw.token_embd = bind_raw_tensor(mf, bm.token_embd);
  rw.output_norm = read_norm_fp32(mf, bm.output_norm);
  rw.output_head = bind_raw_tensor(mf, bm.output_head);
  if (bm.ple_table) rw.ple_table = bind_raw_tensor(mf, bm.ple_table);
  if (bm.ple_model_proj) rw.ple_model_proj = bind_raw_tensor(mf, bm.ple_model_proj);
  if (bm.ple_proj_norm) rw.ple_proj_norm = read_norm_fp32(mf, bm.ple_proj_norm);
  if (bm.rope_freqs) rw.rope_freqs = read_norm_fp32(mf, bm.rope_freqs);

  rw.layers.resize(bm.spec.n_layer);
  for (int l = 0; l < bm.spec.n_layer; ++l) {
    const auto& lt = bm.layers[l];
    const auto& ls = bm.spec.layers[l];
    auto& dst = rw.layers[l];
    dst.attn_norm = read_norm_fp32(mf, lt.attn_norm);
    if (lt.wqkv) {
      const RawTensor fused = bind_raw_tensor(mf, lt.wqkv);
      const size_t rb = fused.row_bytes();
      dst.wq = {fused.type, ls.q_dim(), rw.spec.n_embd, fused.scale2, fused.input_scale, fused.ptr(), {}};
      dst.wk = {fused.type, ls.kv_dim(), rw.spec.n_embd, fused.scale2, fused.input_scale,
                fused.ptr() + static_cast<size_t>(ls.q_dim()) * rb, {}};
      dst.wv = {fused.type, ls.kv_dim(), rw.spec.n_embd, fused.scale2, fused.input_scale,
                fused.ptr() + static_cast<size_t>(ls.q_dim() + ls.kv_dim()) * rb, {}};
    } else {
      dst.wq = bind_raw_tensor(mf, lt.wq);
      if (lt.wk) dst.wk = bind_raw_tensor(mf, lt.wk);
      if (lt.wv) dst.wv = bind_raw_tensor(mf, lt.wv);
    }
    if (lt.wgate) dst.wgate = bind_raw_tensor(mf, lt.wgate);
    dst.wo = bind_raw_tensor(mf, lt.wo);
    if (lt.bqkv) {
      const auto bqkv = read_norm_fp32(mf, lt.bqkv);
      if (static_cast<int>(bqkv.size()) >= ls.q_dim() + 2 * ls.kv_dim()) {
        dst.bq.assign(bqkv.begin(), bqkv.begin() + ls.q_dim());
        dst.bk.assign(bqkv.begin() + ls.q_dim(), bqkv.begin() + ls.q_dim() + ls.kv_dim());
        dst.bv.assign(bqkv.begin() + ls.q_dim() + ls.kv_dim(), bqkv.begin() + ls.q_dim() + 2 * ls.kv_dim());
      }
    } else {
      dst.bq = read_norm_fp32(mf, lt.bq);
      dst.bk = read_norm_fp32(mf, lt.bk);
      dst.bv = read_norm_fp32(mf, lt.bv);
    }
    dst.q_norm = read_norm_fp32(mf, lt.q_norm);
    dst.k_norm = read_norm_fp32(mf, lt.k_norm);
    if (ls.has_qk_norm && dst.q_norm.empty()) {
      dst.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
    }
    if (ls.has_qk_norm && ls.kv_shared_from_layer < 0 && dst.k_norm.empty()) {
      dst.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);
    }
    dst.post_attn_norm = read_norm_fp32(mf, lt.post_attn_norm);
    dst.ffn_norm = read_norm_fp32(mf, lt.ffn_norm);
    if (lt.fused_ffn_gate_up) {
      const RawTensor fused = bind_raw_tensor(mf, lt.ffn_up);
      const size_t rb = fused.row_bytes();
      dst.ffn_gate = {fused.type, ls.n_ff, rw.spec.n_embd, fused.scale2, fused.input_scale, fused.ptr(), {}};
      dst.ffn_up = {fused.type, ls.n_ff, rw.spec.n_embd, fused.scale2, fused.input_scale,
                    fused.ptr() + static_cast<size_t>(ls.n_ff) * rb, {}};
    } else {
      dst.ffn_gate = bind_raw_tensor(mf, lt.ffn_gate);
      dst.ffn_up = bind_raw_tensor(mf, lt.ffn_up);
    }
    dst.ffn_down = bind_raw_tensor(mf, lt.ffn_down);
    dst.post_ffn_norm = read_norm_fp32(mf, lt.post_ffn_norm);
    if (lt.ple_inp_gate) dst.ple_inp_gate = bind_raw_tensor(mf, lt.ple_inp_gate);
    if (lt.ple_proj) dst.ple_proj = bind_raw_tensor(mf, lt.ple_proj);
    if (lt.ple_post_norm) dst.ple_post_norm = read_norm_fp32(mf, lt.ple_post_norm);
    if (lt.layer_scalar) {
      auto sc = read_norm_fp32(mf, lt.layer_scalar);
      if (!sc.empty()) {
        dst.layer_scalar = sc[0];
        dst.has_layer_scalar = true;
      }
    }
  }
  return rw;
}

RawDenseWeights make_synthetic_gemma4_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                           uint32_t fitq_type, int swa_window, bool use_gpu_encoder) {
  if (n_embd % 128 != 0 || n_ff % 128 != 0) {
    vx::fail("make_synthetic_gemma4_fitq: n_embd={} and n_ff={} must be multiples of 128", n_embd, n_ff);
  }
  RawDenseWeights rw;
  auto& s = rw.spec;
  s.name = "synthetic-gemma4-fitq";
  s.arch_str = "gemma4";
  s.family = model::Family::Gemma4;
  s.act = model::ActKind::GeGLU;
  s.n_layer = n_layer;
  s.n_embd = n_embd;
  s.n_vocab = n_vocab;
  s.ctx_train = 2048;
  s.rms_eps = 1e-6f;
  s.rope_neox = true;
  s.embd_scale = std::sqrt(static_cast<float>(n_embd));
  s.final_logit_softcap = 30.0f;
  s.tied_lm_head = true;
  s.embd_type = fitq_type;
  s.head_type = fitq_type;
  s.attn_type = fitq_type;
  s.ffn_type = fitq_type;

  std::mt19937 rng(20261213);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.85f, 1.15f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };

  const float emb_std = 1.0f / std::sqrt(static_cast<float>(n_embd));
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, emb_std),
                     n_vocab, n_embd, rw.token_embd, use_gpu_encoder);
  rw.output_head.type = fitq_type;
  rw.output_head.nrows = n_vocab;
  rw.output_head.ncols = n_embd;
  rw.output_head.scale2 = rw.token_embd.scale2;
  rw.output_head.data = rw.token_embd.ptr();
  rw.output_norm = rand_norm(static_cast<size_t>(n_embd));

  s.bytes_head = static_cast<uint64_t>(n_vocab) * rw.token_embd.row_bytes();
  s.bytes_norms = static_cast<uint64_t>(n_embd) * sizeof(float);
  s.layers.resize(n_layer);
  s.layer_attn_bytes.resize(n_layer, 0);
  s.layer_ffn_bytes.resize(n_layer, 0);
  rw.layers.resize(n_layer);

  for (int l = 0; l < n_layer; ++l) {
    const bool is_global = (l == n_layer - 1) || (((l + 1) % 3) == 0);
    auto& ls = s.layers[l];
    ls.layer_idx = l;
    ls.is_sliding = !is_global;
    ls.sliding_window = is_global ? 0 : swa_window;
    ls.k_eq_v = is_global;
    ls.has_v_norm = true;
    ls.head_dim = is_global ? 512 : 256;
    ls.n_head = std::max(2, n_embd / 256);
    ls.n_head_kv = is_global ? 1 : std::max(1, ls.n_head / 2);
    ls.rope_dim = is_global ? 128 : 256;
    ls.rope_proportional = is_global;
    ls.rope_base = is_global ? 1000000.0f : 10000.0f;
    ls.attn_scale = 1.0f;
    ls.n_ff = n_ff;
    ls.layer_attn_type = fitq_type;
    ls.layer_ffn_type = fitq_type;
    ls.has_qk_norm = true;
    ls.has_post_attn_norm = true;
    ls.has_post_ffn_norm = true;
    ls.has_layer_scalar = true;

    auto& lw = rw.layers[l];
    lw.attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.q_norm = rand_norm(static_cast<size_t>(ls.head_dim));
    lw.k_norm = rand_norm(static_cast<size_t>(ls.head_dim));
    const float k_temp = 1.0f / std::sqrt(static_cast<float>(ls.head_dim));
    for (float& kv : lw.k_norm) kv *= k_temp;
    lw.layer_scalar = 0.92f + 0.03f * static_cast<float>(l);
    lw.has_layer_scalar = true;

    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wq, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wk, use_gpu_encoder);
    if (!ls.k_eq_v) {
      encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                         ls.kv_dim(), n_embd, lw.wv, use_gpu_encoder);
    }
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * ls.q_dim(), 1.0f / std::sqrt(static_cast<float>(ls.q_dim()))),
                       n_embd, ls.q_dim(), lw.wo, use_gpu_encoder);

    const float ff_std = 1.0f / std::sqrt(static_cast<float>(n_ff));
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_gate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_up, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * n_ff, ff_std),
                       n_embd, n_ff, lw.ffn_down, use_gpu_encoder);

    const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() + lw.wo.owned.size();
    const uint64_t fb = lw.ffn_gate.owned.size() + lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;
    s.bytes_norms += (4ull * n_embd + 2ull * ls.head_dim + 1ull) * sizeof(float);
  }
  return rw;
}

RawDenseWeights make_synthetic_gemma4_ple_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                               int ple_dim, uint32_t fitq_type,
                                               int swa_window, int num_kv_shared_layers,
                                               bool use_gpu_encoder) {
  if (n_embd % 128 != 0 || n_ff % 128 != 0 || ple_dim <= 0 || (ple_dim % 128) != 0) {
    vx::fail("make_synthetic_gemma4_ple_fitq: n_embd={}, n_ff={}, ple_dim={} must be multiples of 128",
             n_embd, n_ff, ple_dim);
  }
  RawDenseWeights rw = make_synthetic_gemma4_fitq(
      n_layer, n_embd, n_ff, n_vocab, fitq_type, swa_window, use_gpu_encoder);
  auto& s = rw.spec;
  s.name = "synthetic-gemma4-e2b-ple";
  s.ple_dim = ple_dim;
  s.ple_vocab_size = n_vocab;
  s.ple_pad_id = 0;
  s.ple_embd_type = fitq_type;
  s.ple_model_proj_type = fitq_type;

  std::mt19937 rng(20261223u);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.88f, 1.12f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };

  const int packed_ple = n_layer * ple_dim;
  auto ple_emb_f32 = rand_vec(static_cast<size_t>(n_vocab) * packed_ple, 1.0f / std::sqrt(static_cast<float>(ple_dim)));
  // Row 0 (`ple_pad_id = 0`) is zero-initialized like PyTorch `nn.Embedding(..., padding_idx=0)`.
  std::fill(ple_emb_f32.begin(), ple_emb_f32.begin() + packed_ple, 0.0f);
  encode_matrix_fitq(fitq_type, ple_emb_f32, n_vocab, packed_ple, rw.ple_table, use_gpu_encoder);
  encode_matrix_fitq(fitq_type,
                     rand_vec(static_cast<size_t>(packed_ple) * n_embd, 1.0f / std::sqrt(static_cast<float>(n_embd))),
                     packed_ple, n_embd, rw.ple_model_proj, use_gpu_encoder);
  rw.ple_proj_norm = rand_norm(static_cast<size_t>(ple_dim));
  s.bytes_ple_ram = rw.ple_table.owned.size();
  s.bytes_ple_vram = rw.ple_model_proj.owned.size() + rw.ple_proj_norm.size() * sizeof(float);

  const int first_shared = std::max(2, n_layer - std::max(0, num_kv_shared_layers));
  for (int l = 0; l < n_layer; ++l) {
    auto& ls = s.layers[static_cast<size_t>(l)];
    auto& lw = rw.layers[static_cast<size_t>(l)];
    ls.has_ple = true;
    ls.ple_gate_type = fitq_type;
    ls.ple_proj_type = fitq_type;
    encode_matrix_fitq(fitq_type,
                       rand_vec(static_cast<size_t>(ple_dim) * n_embd, 1.0f / std::sqrt(static_cast<float>(n_embd))),
                       ple_dim, n_embd, lw.ple_inp_gate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type,
                       rand_vec(static_cast<size_t>(n_embd) * ple_dim, 1.0f / std::sqrt(static_cast<float>(ple_dim))),
                       n_embd, ple_dim, lw.ple_proj, use_gpu_encoder);
    lw.ple_post_norm = rand_norm(static_cast<size_t>(n_embd));
    s.layer_attn_bytes[static_cast<size_t>(l)] += lw.ple_inp_gate.owned.size() + lw.ple_proj.owned.size();
    s.bytes_attn_total += lw.ple_inp_gate.owned.size() + lw.ple_proj.owned.size();
    s.bytes_norms += lw.ple_post_norm.size() * sizeof(float);

    if (l >= first_shared) {
      int donor = -1;
      for (int d = l - 1; d >= 0; --d) {
        if (s.layers[static_cast<size_t>(d)].kv_shared_from_layer < 0 &&
            s.layers[static_cast<size_t>(d)].is_sliding == ls.is_sliding &&
            s.layers[static_cast<size_t>(d)].head_dim == ls.head_dim) {
          donor = d;
          break;
        }
      }
      if (donor >= 0) {
        const uint64_t freed = lw.wk.owned.size() + lw.wv.owned.size();
        ls.kv_shared_from_layer = donor;
        ls.n_head_kv = s.layers[static_cast<size_t>(donor)].n_head_kv;
        ls.k_eq_v = s.layers[static_cast<size_t>(donor)].k_eq_v;
        lw.wk = RawTensor{};
        lw.wv = RawTensor{};
        lw.k_norm.clear();
        s.layer_attn_bytes[static_cast<size_t>(l)] -= freed;
        s.bytes_attn_total -= freed;
      }
    }
  }
  return rw;
}

RawDenseWeights make_synthetic_muse_glimmer_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                                 uint32_t fitq_type, int swa_window, bool use_gpu_encoder,
                                                 uint32_t ffn_type_override) {
  if (n_embd % 128 != 0 || n_ff % 128 != 0) {
    vx::fail("make_synthetic_muse_glimmer_fitq: n_embd={} and n_ff={} must be multiples of 128", n_embd, n_ff);
  }
  const uint32_t eff_ffn_type = (ffn_type_override != model::LayerSpec::kTypeInherit) ? ffn_type_override : fitq_type;
  RawDenseWeights rw;
  auto& s = rw.spec;
  s.name = "synthetic-muse-glimmer-fitq";
  s.arch_str = "muse_glimmer";
  s.family = model::Family::MuseGlimmer;
  s.act = model::ActKind::SwiGLU;
  s.n_layer = n_layer;
  s.n_embd = n_embd;
  s.n_vocab = n_vocab;
  s.ctx_train = 2048;
  s.rms_eps = 1e-5f;
  s.post_rms_eps = 1e-8f;
  s.has_embed_norm = true;
  s.rope_neox = true;
  s.embd_scale = 1.0f;
  s.output_multiplier = 0.19611613513818404f;
  s.final_logit_softcap = 20.0f;
  s.tied_lm_head = false;
  s.embd_type = fitq_type;
  s.head_type = fitq_type;
  s.attn_type = fitq_type;
  s.ffn_type = eff_ffn_type;

  std::mt19937 rng(20261219);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.85f, 1.15f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };

  const float emb_std = 1.0f / std::sqrt(static_cast<float>(n_embd));
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, emb_std),
                     n_vocab, n_embd, rw.token_embd, use_gpu_encoder);
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, 0.06f),
                     n_vocab, n_embd, rw.output_head, use_gpu_encoder);
  rw.output_norm = rand_norm(static_cast<size_t>(n_embd));

  s.bytes_embd = static_cast<uint64_t>(n_vocab) * rw.token_embd.row_bytes();
  s.bytes_head = static_cast<uint64_t>(n_vocab) * rw.output_head.row_bytes();
  s.bytes_norms = static_cast<uint64_t>(n_embd) * sizeof(float);
  s.layers.resize(n_layer);
  s.layer_attn_bytes.resize(n_layer, 0);
  s.layer_ffn_bytes.resize(n_layer, 0);
  rw.layers.resize(n_layer);

  for (int l = 0; l < n_layer; ++l) {
    const bool is_global = ((l % 4) == 3) || (l == n_layer - 1);
    auto& ls = s.layers[l];
    ls.layer_idx = l;
    ls.is_sliding = !is_global;
    ls.sliding_window = is_global ? 0 : swa_window;
    ls.k_eq_v = false;
    ls.has_v_norm = false;
    ls.has_attn_gate = true;
    ls.head_dim = 128;
    ls.n_head = std::max(2, n_embd / 128);
    ls.n_head_kv = 2;
    ls.rope_dim = is_global ? 0 : 128;  // NoPE on global layers!
    ls.rope_proportional = false;
    ls.rope_base = is_global ? 0.0f : 500000.0f;
    ls.attn_scale = 1.0f / std::sqrt(128.0f);
    ls.qk_scale_factor = 3.87f;
    ls.n_ff = n_ff;
    ls.layer_attn_type = fitq_type;
    ls.layer_ffn_type = eff_ffn_type;
    ls.has_qk_norm = true;
    ls.has_post_attn_norm = true;
    ls.has_post_ffn_norm = true;
    ls.has_layer_scalar = false;

    auto& lw = rw.layers[l];
    lw.attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.q_norm.assign(static_cast<size_t>(ls.head_dim), 3.87f);
    lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);

    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wq, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wk, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wv, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wgate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * ls.q_dim(), 1.0f / std::sqrt(static_cast<float>(ls.q_dim()))),
                       n_embd, ls.q_dim(), lw.wo, use_gpu_encoder);

    const float ff_std = 1.0f / std::sqrt(static_cast<float>(n_ff));
    encode_matrix_fitq(eff_ffn_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_gate, use_gpu_encoder);
    encode_matrix_fitq(eff_ffn_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_up, use_gpu_encoder);
    encode_matrix_fitq(eff_ffn_type, rand_vec(static_cast<size_t>(n_embd) * n_ff, ff_std),
                       n_embd, n_ff, lw.ffn_down, use_gpu_encoder);

    const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() +
                        lw.wgate.owned.size() + lw.wo.owned.size();
    const uint64_t fb = lw.ffn_gate.owned.size() + lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;
    s.bytes_norms += (4ull * n_embd + 2ull * ls.head_dim) * sizeof(float);
  }
  return rw;
}

RawDenseWeights make_synthetic_heterogeneous_dense(
    int n_layer, int n_embd, int n_ff, int n_vocab, int head_dim,
    model::RopeScalingType rope_scaling) {
  if ((n_embd % 256) != 0 || (n_ff % 256) != 0) {
    vx::fail("make_synthetic_heterogeneous_dense: n_embd={} and n_ff={} must be multiples of 256", n_embd, n_ff);
  }
  if (head_dim <= 0 || head_dim > 512 || (head_dim & 1) != 0) {
    vx::fail("make_synthetic_heterogeneous_dense: invalid head_dim={}", head_dim);
  }
  RawDenseWeights rw;
  auto& s = rw.spec;
  s.name = "synthetic-heterogeneous-q4km-dense";
  s.arch_str = "qwen3";
  s.family = model::Family::Qwen;
  s.act = model::ActKind::SwiGLU;
  s.n_layer = n_layer;
  s.n_embd = n_embd;
  s.n_vocab = n_vocab;
  s.ctx_train = 8192;
  s.rms_eps = 1e-6f;
  s.rope_neox = true;
  s.embd_scale = 1.0f;
  s.output_multiplier = 1.0f;
  s.final_logit_softcap = 0.0f;
  s.tied_lm_head = false;
  s.embd_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
  s.head_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);
  s.attn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
  s.ffn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
  s.global_ffn_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);

  std::mt19937 rng(20261221);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.85f, 1.15f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto fill_synth_quant = [&](uint32_t qtype, int nrows, int ncols, float scale_hint, RawTensor& out) {
    out.type = qtype;
    out.nrows = nrows;
    out.ncols = ncols;
    out.scale2 = 1.0f;
    const size_t rb = vx::quant::row_bytes(qtype, ncols);
    out.owned.resize(static_cast<size_t>(nrows) * rb, 0);
    if (qtype == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
      const auto f = rand_vec(static_cast<size_t>(nrows) * ncols, scale_hint);
      for (int r = 0; r < nrows; ++r) {
        vx::quant::quantize_row_q8_0(f.data() + static_cast<size_t>(r) * ncols, ncols,
                                     out.owned.data() + static_cast<size_t>(r) * rb);
      }
      return;
    }
    if (qtype == static_cast<uint32_t>(vx::GgmlType::BF16)) {
      const auto f = rand_vec(static_cast<size_t>(nrows) * ncols, scale_hint);
      for (size_t i = 0; i < f.size(); ++i) {
        const uint16_t b = vx::quant::fp32_to_bf16(f[i]);
        out.owned[2 * i + 0] = static_cast<uint8_t>(b & 0xFFu);
        out.owned[2 * i + 1] = static_cast<uint8_t>(b >> 8);
      }
      return;
    }
    if (qtype == static_cast<uint32_t>(vx::GgmlType::F16)) {
      const auto f = rand_vec(static_cast<size_t>(nrows) * ncols, scale_hint);
      for (size_t i = 0; i < f.size(); ++i) {
        const uint16_t h = vx::quant::fp32_to_fp16(f[i]);
        out.owned[2 * i + 0] = static_cast<uint8_t>(h & 0xFFu);
        out.owned[2 * i + 1] = static_cast<uint8_t>(h >> 8);
      }
      return;
    }
    const auto ti = vx::ggml_type_info(qtype);
    const size_t bb = ti->block_bytes;
    const size_t nb = rb / bb;
    // Scale super-block `d` by each format's internal `(sub_scale * quants)` RMS (~1100x for Q6_K/IQ4_XS, ~200x for Q4_K/Q5_K)
    // so synthetic dequantized weight std matches `scale_hint` (`1/sqrt(d_in)`) and logits stay in realistic LLM range.
    const float fmt_mult = (qtype == static_cast<uint32_t>(vx::GgmlType::Q6_K) ||
                            qtype == static_cast<uint32_t>(vx::GgmlType::IQ4_XS))
                               ? 0.0015f
                               : 0.005f;
    const uint16_t d_h = vx::quant::fp32_to_fp16(scale_hint * fmt_mult);
    const uint16_t m_h = vx::quant::fp32_to_fp16(scale_hint * fmt_mult * 0.5f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    for (int r = 0; r < nrows; ++r) {
      for (size_t b = 0; b < nb; ++b) {
        uint8_t* blk = out.owned.data() + static_cast<size_t>(r) * rb + b * bb;
        for (size_t i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(u8dist(rng));
        if (qtype == static_cast<uint32_t>(vx::GgmlType::Q4_K) || qtype == static_cast<uint32_t>(vx::GgmlType::Q5_K)) {
          blk[0] = static_cast<uint8_t>(d_h & 0xFFu); blk[1] = static_cast<uint8_t>(d_h >> 8);
          blk[2] = static_cast<uint8_t>(m_h & 0xFFu); blk[3] = static_cast<uint8_t>(m_h >> 8);
        } else if (qtype == static_cast<uint32_t>(vx::GgmlType::Q6_K)) {
          blk[208] = static_cast<uint8_t>(d_h & 0xFFu); blk[209] = static_cast<uint8_t>(d_h >> 8);
        } else {
          blk[0] = static_cast<uint8_t>(d_h & 0xFFu); blk[1] = static_cast<uint8_t>(d_h >> 8);
        }
      }
    }
  };

  const float emb_std = 1.0f / std::sqrt(static_cast<float>(n_embd));
  fill_synth_quant(s.embd_type, n_vocab, n_embd, emb_std, rw.token_embd);
  fill_synth_quant(s.head_type, n_vocab, n_embd, 0.06f, rw.output_head);
  rw.output_norm = rand_norm(static_cast<size_t>(n_embd));

  s.bytes_embd = rw.token_embd.owned.size();
  s.bytes_head = rw.output_head.owned.size();
  s.bytes_norms = static_cast<uint64_t>(n_embd) * sizeof(float);
  s.layers.resize(n_layer);
  s.layer_attn_bytes.resize(n_layer, 0);
  s.layer_ffn_bytes.resize(n_layer, 0);
  rw.layers.resize(n_layer);

  for (int l = 0; l < n_layer; ++l) {
    auto& ls = s.layers[l];
    ls.layer_idx = l;
    ls.is_sliding = false;
    ls.sliding_window = 0;
    ls.k_eq_v = false;
    ls.has_v_norm = false;
    ls.has_attn_gate = false;
    ls.head_dim = head_dim;
    ls.n_head = ((n_embd % head_dim) == 0) ? (n_embd / head_dim) : 4;
    ls.n_head_kv = std::max(1, ls.n_head / 2);
    ls.rope_dim = head_dim;
    ls.rope_proportional = false;
    ls.rope_base = 1000000.0f;
    ls.rope_scaling_type = rope_scaling;
    if (rope_scaling == model::RopeScalingType::Linear) {
      ls.rope_llama3_factor = 4.0f;
    } else if (rope_scaling == model::RopeScalingType::Llama3) {
      ls.rope_llama3_factor = 8.0f;
      ls.rope_llama3_low_freq = 1.0f;
      ls.rope_llama3_high_freq = 4.0f;
      ls.rope_llama3_orig_ctx = 8192;
    } else if (rope_scaling == model::RopeScalingType::Yarn) {
      ls.rope_llama3_factor = 4.0f;
      ls.rope_llama3_orig_ctx = 4096;
      ls.rope_yarn_beta_fast = 32.0f;
      ls.rope_yarn_beta_slow = 1.0f;
      ls.rope_yarn_mscale = 0.1f * std::log(4.0f) + 1.0f;
    }
    ls.attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ls.n_ff = n_ff;
    ls.wq_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
    ls.wk_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
    ls.wv_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);
    ls.wo_type = ((ls.q_dim() % 256) == 0)
                     ? static_cast<uint32_t>(vx::GgmlType::IQ4_XS)
                     : (((ls.q_dim() % 32) == 0) ? static_cast<uint32_t>(vx::GgmlType::Q8_0)
                                                 : static_cast<uint32_t>(vx::GgmlType::BF16));
    ls.ffn_gate_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
    ls.ffn_up_type = static_cast<uint32_t>(vx::GgmlType::BF16);
    ls.ffn_down_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);
    ls.layer_attn_type = ls.wq_type;
    ls.layer_ffn_type = ls.ffn_gate_type;
    ls.has_qk_norm = true;

    auto& lw = rw.layers[l];
    lw.attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.q_norm = rand_norm(static_cast<size_t>(head_dim));
    lw.k_norm = rand_norm(static_cast<size_t>(head_dim));

    fill_synth_quant(ls.wq_type, ls.q_dim(), n_embd, emb_std, lw.wq);
    fill_synth_quant(ls.wk_type, ls.kv_dim(), n_embd, emb_std, lw.wk);
    fill_synth_quant(ls.wv_type, ls.kv_dim(), n_embd, emb_std, lw.wv);
    fill_synth_quant(ls.wo_type, n_embd, ls.q_dim(), 1.0f / std::sqrt(static_cast<float>(ls.q_dim())), lw.wo);
    fill_synth_quant(ls.ffn_gate_type, n_ff, n_embd, emb_std, lw.ffn_gate);
    fill_synth_quant(ls.ffn_up_type, n_ff, n_embd, emb_std, lw.ffn_up);
    fill_synth_quant(ls.ffn_down_type, n_embd, n_ff, 1.0f / std::sqrt(static_cast<float>(n_ff)), lw.ffn_down);

    const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() + lw.wo.owned.size();
    const uint64_t fb = lw.ffn_gate.owned.size() + lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;
    s.bytes_norms += (2ull * n_embd + 2ull * head_dim) * sizeof(float);
  }
  return rw;
}

GoldenCpuReference::GoldenCpuReference(const RawDenseWeights& weights,
                                       int max_seq,
                                       bool kv_int8,
                                       vx::KvMode explicit_kv_mode,
                                       bool use_explicit_kv_mode)
    : w_(weights),
      max_seq_(max_seq),
      kv_mode_(use_explicit_kv_mode ? explicit_kv_mode : (kv_int8 ? vx::KvMode::Int8 : vx::KvMode::F16)) {
  k_hist_.resize(w_.spec.n_layer);
  v_hist_.resize(w_.spec.n_layer);
  for (int l = 0; l < w_.spec.n_layer; ++l) {
    if (w_.spec.layers[l].kv_shared_from_layer >= 0) continue;
    const size_t cap = static_cast<size_t>(max_seq_) * w_.spec.layers[l].kv_dim();
    k_hist_[l].assign(cap, 0.0f);
    v_hist_[l].assign(cap, 0.0f);
  }
}

GoldenCpuReference::GoldenCpuReference(const RawDenseWeights& weights,
                                       int max_seq,
                                       vx::KvMode kv_mode,
                                       const model::BoundLoraSet* lora)
    : GoldenCpuReference(weights, max_seq, false, kv_mode, true) {
  lora_ = lora;
}

void GoldenCpuReference::reset() {
  seq_len_ = 0;
  last_normed_hidden_.clear();
}

void GoldenCpuReference::forward_token(int32_t token_id, float* logits_out, const float* custom_input_embed) {
  const auto& s = w_.spec;
  if (seq_len_ >= max_seq_) vx::fail("GoldenCpuReference: seq_len {} >= max_seq {}", seq_len_, max_seq_);
  if (!custom_input_embed && (token_id < 0 || token_id >= s.n_vocab)) {
    vx::fail("GoldenCpuReference: invalid token_id={}", token_id);
  }
  const int pos = seq_len_;
  const std::vector<float> empty_w;
  const float post_eps = s.effective_post_rms_eps();

  std::vector<float> x(static_cast<size_t>(s.n_embd));
  if (custom_input_embed) {
    std::memcpy(x.data(), custom_input_embed, static_cast<size_t>(s.n_embd) * sizeof(float));
  } else {
    vx::quant::dequant_row_scaled(w_.token_embd.type,
                                  w_.token_embd.ptr() + static_cast<size_t>(token_id) * w_.token_embd.row_bytes(),
                                  s.n_embd, w_.token_embd.scale2, x.data());
    if (lora_ && !lora_->token_embd.empty()) {
      model::apply_lora_token_embd_cpu(lora_->token_embd, token_id, x.data());
    }
    if (s.has_embed_norm) {
      ref_rmsnorm(x.data(), empty_w, s.n_embd, s.rms_eps, false, x.data());
    }
    for (float& v : x) v *= s.embd_scale;
  }

  // Gemma 4 Per-Layer Embeddings (PLE) pre-projection (`[n_layer, ple_dim]`):
  std::vector<float> ple_all;
  if (s.ple_dim > 0) {
    const int packed_ple = s.n_layer * s.ple_dim;
    std::vector<float> ple_proj(static_cast<size_t>(packed_ple), 0.0f);
    ref_matvec(w_.ple_model_proj, x.data(), ple_proj.data());
    if (lora_ && !lora_->ple_model_proj.empty()) {
      model::apply_lora_linear_cpu(lora_->ple_model_proj, x.data(), s.n_embd, 1, ple_proj.data(), packed_ple);
    }
    const float proj_sc = 1.0f / std::sqrt(static_cast<float>(s.n_embd));
    for (float& v : ple_proj) v *= proj_sc;
    for (int l = 0; l < s.n_layer; ++l) {
      float* pl = ple_proj.data() + static_cast<size_t>(l) * s.ple_dim;
      ref_rmsnorm(pl, w_.ple_proj_norm, s.ple_dim, s.rms_eps, s.norm_add_unit_offset, pl);
    }

    if (w_.ple_table.ptr() != nullptr) {
      const int pvocab = (s.ple_vocab_size > 0) ? s.ple_vocab_size : w_.ple_table.nrows;
      const int32_t ple_id = (custom_input_embed || token_id < 0 || token_id >= pvocab)
                                 ? std::clamp(s.ple_pad_id, 0, std::max(0, pvocab - 1))
                                 : token_id;
      std::vector<float> ple_tok(static_cast<size_t>(packed_ple), 0.0f);
      vx::quant::dequant_row_scaled(w_.ple_table.type,
                                    w_.ple_table.ptr() + static_cast<size_t>(ple_id) * w_.ple_table.row_bytes(),
                                    packed_ple, w_.ple_table.scale2, ple_tok.data());
      const float emb_sc = std::sqrt(static_cast<float>(s.ple_dim));
      constexpr float kInvSqrt2 = 0.7071067811865475244f;
      ple_all.resize(static_cast<size_t>(packed_ple));
      for (int i = 0; i < packed_ple; ++i) {
        ple_all[static_cast<size_t>(i)] = (ple_proj[static_cast<size_t>(i)] + ple_tok[static_cast<size_t>(i)] * emb_sc) * kInvSqrt2;
      }
    } else {
      ple_all = std::move(ple_proj);
    }
  }

  std::vector<float> x_norm(static_cast<size_t>(s.n_embd));
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& ls = s.layers[l];
    const auto& lw = w_.layers[l];
    const model::BoundLoraLayer* ll =
        (lora_ && static_cast<size_t>(l) < lora_->layers.size()) ? &lora_->layers[static_cast<size_t>(l)] : nullptr;

    ref_rmsnorm(x.data(), lw.attn_norm, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());

    std::vector<float> q(static_cast<size_t>(ls.q_dim()));
    ref_matvec(lw.wq, x_norm.data(), q.data());
    if (ll && !ll->wq.empty()) model::apply_lora_linear_cpu(ll->wq, x_norm.data(), s.n_embd, 1, q.data(), ls.q_dim());

    std::vector<float> k_raw;
    std::vector<float> v_raw;
    const bool owns_kv = (ls.kv_shared_from_layer < 0);
    if (owns_kv) {
      k_raw.resize(static_cast<size_t>(ls.kv_dim()));
      ref_matvec(lw.wk, x_norm.data(), k_raw.data());
      if (ll && !ll->wk.empty()) model::apply_lora_linear_cpu(ll->wk, x_norm.data(), s.n_embd, 1, k_raw.data(), ls.kv_dim());
      if (!ls.k_eq_v) {
        v_raw.resize(static_cast<size_t>(ls.kv_dim()));
        ref_matvec(lw.wv, x_norm.data(), v_raw.data());
        if (ll && !ll->wv.empty()) model::apply_lora_linear_cpu(ll->wv, x_norm.data(), s.n_embd, 1, v_raw.data(), ls.kv_dim());
      }
    }
    std::vector<float> attn_gate;
    if (ls.has_attn_gate) {
      attn_gate.resize(static_cast<size_t>(ls.q_dim()));
      ref_matvec(lw.wgate, x_norm.data(), attn_gate.data());
      if (ll && !ll->wgate.empty()) model::apply_lora_linear_cpu(ll->wgate, x_norm.data(), s.n_embd, 1, attn_gate.data(), ls.q_dim());
    }

    if (!lw.bq.empty()) for (int i = 0; i < ls.q_dim(); ++i) q[i] += lw.bq[i];
    if (owns_kv) {
      if (!lw.bk.empty()) for (int i = 0; i < ls.kv_dim(); ++i) k_raw[i] += lw.bk[i];
      if (!ls.k_eq_v && !lw.bv.empty()) for (int i = 0; i < ls.kv_dim(); ++i) v_raw[i] += lw.bv[i];
    }

    const bool use_layer_rf = model::layer_uses_rope_freqs(s, ls) && !w_.rope_freqs.empty();
    const float* layer_rf_ptr = use_layer_rf ? w_.rope_freqs.data() : nullptr;
    const int layer_rf_len = use_layer_rf ? static_cast<int>(w_.rope_freqs.size()) : 0;
    const bool use_fwht_kv = (kv_mode_ == vx::KvMode::NvFp4Fwht) && ((ls.head_dim % 128) == 0);

    for (int h = 0; h < ls.n_head; ++h) {
      float* qh = q.data() + h * ls.head_dim;
      if (!lw.q_norm.empty()) {
        ref_rmsnorm(qh, lw.q_norm, ls.head_dim, s.rms_eps, s.norm_add_unit_offset, qh);
      }
      const float rope_p0 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                ? ls.rope_yarn_beta_fast
                                : ls.rope_llama3_low_freq;
      const float rope_p1 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                ? ls.rope_yarn_beta_slow
                                : ls.rope_llama3_high_freq;
      ref_rope_inplace(qh, ls.head_dim, ls.rope_dim, pos, ls.rope_base, s.rope_neox, ls.rope_proportional,
                       ls.rope_scaling_type, ls.rope_llama3_factor, rope_p0, rope_p1,
                       ls.rope_llama3_orig_ctx, ls.rope_yarn_mscale,
                       layer_rf_ptr, layer_rf_len);
      if (use_fwht_kv) fwht128_cpu_inplace(qh, ls.head_dim);
    }

    if (owns_kv) {
      float* k_dst = k_hist_[l].data() + static_cast<size_t>(pos) * ls.kv_dim();
      float* v_dst = v_hist_[l].data() + static_cast<size_t>(pos) * ls.kv_dim();
      for (int hkv = 0; hkv < ls.n_head_kv; ++hkv) {
        const float* kh_in = k_raw.data() + hkv * ls.head_dim;
        float* kh_out = k_dst + hkv * ls.head_dim;
        float* vh_out = v_dst + hkv * ls.head_dim;
        if (ls.k_eq_v) {
          ref_rmsnorm(kh_in, empty_w, ls.head_dim, s.rms_eps, false, vh_out);
        } else if (ls.has_v_norm) {
          ref_rmsnorm(v_raw.data() + hkv * ls.head_dim, empty_w, ls.head_dim, s.rms_eps, false, vh_out);
        } else {
          std::memcpy(vh_out, v_raw.data() + hkv * ls.head_dim, static_cast<size_t>(ls.head_dim) * sizeof(float));
        }
        if (!lw.k_norm.empty()) {
          ref_rmsnorm(kh_in, lw.k_norm, ls.head_dim, s.rms_eps, s.norm_add_unit_offset, kh_out);
        } else {
          std::memcpy(kh_out, kh_in, static_cast<size_t>(ls.head_dim) * sizeof(float));
        }
        const float rope_p0 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                  ? ls.rope_yarn_beta_fast
                                  : ls.rope_llama3_low_freq;
        const float rope_p1 = (ls.rope_scaling_type == model::RopeScalingType::Yarn)
                                  ? ls.rope_yarn_beta_slow
                                  : ls.rope_llama3_high_freq;
        ref_rope_inplace(kh_out, ls.head_dim, ls.rope_dim, pos, ls.rope_base, s.rope_neox, ls.rope_proportional,
                         ls.rope_scaling_type, ls.rope_llama3_factor, rope_p0, rope_p1,
                         ls.rope_llama3_orig_ctx, ls.rope_yarn_mscale,
                         layer_rf_ptr, layer_rf_len);
        if (use_fwht_kv) {
          fwht128_cpu_inplace(kh_out, ls.head_dim);
          fwht128_cpu_inplace(vh_out, ls.head_dim);
        }
        if (vx::is_nvfp4_kv(kv_mode_) && (ls.head_dim % 16) == 0) {
          quant_deq_nvfp4_head_cpu(kh_out, ls.head_dim);
          quant_deq_nvfp4_head_cpu(vh_out, ls.head_dim);
        } else if (kv_mode_ == vx::KvMode::Int8) {
          auto quant_deq_head = [&](float* vec) {
            float amax = 0.0f;
            for (int d = 0; d < ls.head_dim; ++d) amax = std::max(amax, std::fabs(vec[d]));
            const float sc_f16 = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(amax / 127.0f));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            for (int d = 0; d < ls.head_dim; ++d) {
              const int qv = static_cast<int>(std::nearbyint(std::clamp(vec[d] * inv, -127.0f, 127.0f)));
              vec[d] = static_cast<float>(qv) * sc_f16;
            }
          };
          quant_deq_head(kh_out);
          quant_deq_head(vh_out);
        } else if (kv_mode_ == vx::KvMode::F16) {
          for (int d = 0; d < ls.head_dim; ++d) {
            kh_out[d] = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(kh_out[d]));
            vh_out[d] = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(vh_out[d]));
          }
        }
      }
    }

    const int kv_layer = owns_kv ? l : ls.kv_shared_from_layer;
    std::vector<float> attn_cat(static_cast<size_t>(ls.q_dim()), 0.0f);
    const int t_start = ls.is_sliding ? std::max(0, pos - ls.sliding_window + 1) : 0;
    for (int h = 0; h < ls.n_head; ++h) {
      const int hkv = (h * ls.n_head_kv) / ls.n_head;
      const float* qh = q.data() + h * ls.head_dim;
      std::vector<float> scores(static_cast<size_t>(pos - t_start + 1));
      float mx = -1e30f;
      for (int t = t_start; t <= pos; ++t) {
        const float* kt = k_hist_[kv_layer].data() + static_cast<size_t>(t) * ls.kv_dim() + hkv * ls.head_dim;
        double dot = 0.0;
        for (int d = 0; d < ls.head_dim; ++d) dot += static_cast<double>(qh[d]) * kt[d];
        float sc = static_cast<float>(dot) * ls.attn_scale;
        if (ls.attn_softcap > 0.0f) sc = ls.attn_softcap * std::tanh(sc / ls.attn_softcap);
        scores[static_cast<size_t>(t - t_start)] = sc;
        mx = std::max(mx, sc);
      }
      double sum_e = 0.0;
      for (float& sc : scores) {
        sc = std::exp(sc - mx);
        sum_e += sc;
      }
      float* oh = attn_cat.data() + h * ls.head_dim;
      for (int t = t_start; t <= pos; ++t) {
        const float p = static_cast<float>(scores[static_cast<size_t>(t - t_start)] / sum_e);
        const float* vt = v_hist_[kv_layer].data() + static_cast<size_t>(t) * ls.kv_dim() + hkv * ls.head_dim;
        for (int d = 0; d < ls.head_dim; ++d) oh[d] += p * vt[d];
      }
      if (use_fwht_kv) fwht128_cpu_inplace(oh, ls.head_dim);
    }

    if (ls.has_attn_gate) {
      for (int i = 0; i < ls.q_dim(); ++i) {
        attn_cat[static_cast<size_t>(i)] *= 1.0f / (1.0f + std::exp(-attn_gate[static_cast<size_t>(i)]));
      }
    }

    std::vector<float> attn_proj(static_cast<size_t>(s.n_embd));
    ref_matvec(lw.wo, attn_cat.data(), attn_proj.data());
    if (ll && !ll->wo.empty()) model::apply_lora_linear_cpu(ll->wo, attn_cat.data(), ls.q_dim(), 1, attn_proj.data(), s.n_embd);
    if (ls.has_post_attn_norm && !lw.post_attn_norm.empty()) {
      ref_rmsnorm(attn_proj.data(), lw.post_attn_norm, s.n_embd, post_eps, s.norm_add_unit_offset, attn_proj.data());
    }
    for (int i = 0; i < s.n_embd; ++i) x[i] += attn_proj[i];

    ref_rmsnorm(x.data(), lw.ffn_norm, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());
    std::vector<float> gate(static_cast<size_t>(ls.n_ff));
    std::vector<float> up(static_cast<size_t>(ls.n_ff));
    std::vector<float> h_ff(static_cast<size_t>(ls.n_ff));
    ref_matvec(lw.ffn_gate, x_norm.data(), gate.data());
    if (ll && !ll->ffn_gate.empty()) model::apply_lora_linear_cpu(ll->ffn_gate, x_norm.data(), s.n_embd, 1, gate.data(), ls.n_ff);
    ref_matvec(lw.ffn_up, x_norm.data(), up.data());
    if (ll && !ll->ffn_up.empty()) model::apply_lora_linear_cpu(ll->ffn_up, x_norm.data(), s.n_embd, 1, up.data(), ls.n_ff);
    for (int i = 0; i < ls.n_ff; ++i) {
      h_ff[i] = kern::cpu::apply_glu_gate(s.act, gate[i], up[i]);
    }
    std::vector<float> ffn_out(static_cast<size_t>(s.n_embd));
    ref_matvec(lw.ffn_down, h_ff.data(), ffn_out.data());
    if (ll && !ll->ffn_down.empty()) model::apply_lora_linear_cpu(ll->ffn_down, h_ff.data(), ls.n_ff, 1, ffn_out.data(), s.n_embd);
    if (ls.has_post_ffn_norm && !lw.post_ffn_norm.empty()) {
      ref_rmsnorm(ffn_out.data(), lw.post_ffn_norm, s.n_embd, post_eps, s.norm_add_unit_offset, ffn_out.data());
    }
    for (int i = 0; i < s.n_embd; ++i) x[i] += ffn_out[i];

    // Gemma 4 Per-Layer Embedding (PLE) residual sub-block (executed AFTER FFN residual add, BEFORE `layer_scalar`!):
    if (ls.has_ple && s.ple_dim > 0 && !ple_all.empty()) {
      const float* ple_l = ple_all.data() + static_cast<size_t>(l) * s.ple_dim;
      std::vector<float> p_gate(static_cast<size_t>(s.ple_dim));
      ref_matvec(lw.ple_inp_gate, x.data(), p_gate.data());
      if (ll && !ll->ple_inp_gate.empty()) model::apply_lora_linear_cpu(ll->ple_inp_gate, x.data(), s.n_embd, 1, p_gate.data(), s.ple_dim);
      for (int i = 0; i < s.ple_dim; ++i) {
        p_gate[static_cast<size_t>(i)] = kern::cpu::apply_glu_gate(s.act, p_gate[static_cast<size_t>(i)], ple_l[i]);
      }
      std::vector<float> p_out(static_cast<size_t>(s.n_embd));
      ref_matvec(lw.ple_proj, p_gate.data(), p_out.data());
      if (ll && !ll->ple_proj.empty()) model::apply_lora_linear_cpu(ll->ple_proj, p_gate.data(), s.ple_dim, 1, p_out.data(), s.n_embd);
      if (!lw.ple_post_norm.empty()) {
        ref_rmsnorm(p_out.data(), lw.ple_post_norm, s.n_embd, s.rms_eps, s.norm_add_unit_offset, p_out.data());
      }
      for (int i = 0; i < s.n_embd; ++i) x[i] += p_out[i];
    }

    if (lw.has_layer_scalar) {
      for (int i = 0; i < s.n_embd; ++i) x[i] *= lw.layer_scalar;
    }
  }

  ref_rmsnorm(x.data(), w_.output_norm, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());
  last_normed_hidden_ = x_norm;
  if (logits_out) {
    ref_matvec(w_.output_head, x_norm.data(), logits_out);
    if (lora_ && !lora_->output_head.empty()) {
      model::apply_lora_linear_cpu(lora_->output_head, x_norm.data(), s.n_embd, 1, logits_out, s.n_vocab);
    }
    for (int i = 0; i < s.n_vocab; ++i) {
      float v = logits_out[i] * s.output_multiplier;
      if (s.final_logit_softcap > 0.0f) {
        v = s.final_logit_softcap * std::tanh(v / s.final_logit_softcap);
      }
      logits_out[i] = v;
    }
  }
  ++seq_len_;
}

}  // namespace axd::ref
