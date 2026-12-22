#include "model/lora.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_map>

#include "core/error.h"
#include "gguf/gguf.h"
#include "gguf/gguf_writer.h"
#include "platform/platform.h"
#include "quant/dequant.h"

namespace axd::model {

namespace {

std::vector<float> dequant_2d_to_f32(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo& ti) {
  if (ti.shape.size() != 2) {
    vx::fail("lora: tensor '{}' must be 2D (got {}D)", ti.name, ti.shape.size());
  }
  if (!vx::quant::can_dequant_type(ti.type)) {
    vx::fail("lora: tensor '{}' uses unsupported type {}", ti.name, vx::ggml_type_name(ti.type));
  }
  const int ncols = static_cast<int>(ti.shape[0]);
  const int nrows = static_cast<int>(ti.shape[1]);
  const size_t rb = vx::quant::row_bytes(ti.type, ncols);
  float scale2 = 1.0f;
  if (ti.type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) {
    if (const auto* s2 = mf.tensor(ti.name + ".scale2"); s2 && s2->nbytes >= 4) {
      std::memcpy(&scale2, mf.tensor_data(*s2), sizeof(float));
    }
  }
  std::vector<float> out(static_cast<size_t>(nrows) * static_cast<size_t>(ncols));
  const uint8_t* src = mf.tensor_data(ti);
  for (int r = 0; r < nrows; ++r) {
    vx::quant::dequant_row_scaled(ti.type, src + static_cast<size_t>(r) * rb, ncols, scale2,
                                  out.data() + static_cast<size_t>(r) * static_cast<size_t>(ncols));
  }
  return out;
}

std::vector<float> transpose_f32(const std::vector<float>& m, int rows, int cols) {
  std::vector<float> t(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      t[static_cast<size_t>(c) * rows + r] = m[static_cast<size_t>(r) * cols + c];
    }
  }
  return t;
}

// Normalizes `a_ti` and `b_ti` into `LoraLinearAdapter` (`a_f32` = `[rank, in_dim]`, `b_f32` = `[out_dim, rank]`).
// Standard `llama.cpp` `convert_lora_to_gguf.py` stores:
//   - Linear `lora_a`: GGUF `ne[0] = in_dim, ne[1] = rank` -> C row-major `[rank, in_dim]`
//   - Linear `lora_b`: GGUF `ne[0] = rank, ne[1] = out_dim` -> C row-major `[out_dim, rank]`
//   - `token_embd.weight.lora_a`: `convert_lora_to_gguf.py` transposes `lora_embedding_A` so GGUF has
//     `ne[0] = rank, ne[1] = n_vocab` (C `[n_vocab, rank]`) OR untransposed `[rank, n_vocab]`. Both are handled!
LoraLinearAdapter build_lora_pair(const vx::gguf::ModelFiles& mf,
                                  const vx::gguf::TensorInfo& a_ti,
                                  const vx::gguf::TensorInfo& b_ti,
                                  int expected_in,
                                  int expected_out,
                                  float alpha_opt,
                                  bool has_alpha,
                                  float user_scale) {
  auto a_raw = dequant_2d_to_f32(mf, a_ti);
  auto b_raw = dequant_2d_to_f32(mf, b_ti);
  const int a_c = static_cast<int>(a_ti.shape[0]);
  const int a_r = static_cast<int>(a_ti.shape[1]);
  const int b_c = static_cast<int>(b_ti.shape[0]);
  const int b_r = static_cast<int>(b_ti.shape[1]);

  int rank = 0;
  std::vector<float> a_mat;
  std::vector<float> b_mat;

  if (a_c == expected_in && a_r > 0) {
    rank = a_r;
    a_mat = std::move(a_raw);
  } else if (a_r == expected_in && a_c > 0) {
    rank = a_c;
    a_mat = transpose_f32(a_raw, a_r, a_c);
  } else {
    vx::fail("lora: '{}' shape [{}, {}] does not match expected in_dim={}",
             a_ti.name, a_c, a_r, expected_in);
  }

  if (b_r == expected_out && b_c == rank) {
    b_mat = std::move(b_raw);
  } else if (b_c == expected_out && b_r == rank) {
    b_mat = transpose_f32(b_raw, b_r, b_c);
  } else {
    vx::fail("lora: '{}' shape [{}, {}] does not match expected [rank={}, out_dim={}]",
             b_ti.name, b_c, b_r, rank, expected_out);
  }

  const float eff_alpha = has_alpha ? alpha_opt : static_cast<float>(rank);
  LoraLinearAdapter ad;
  ad.rank = rank;
  ad.in_dim = expected_in;
  ad.out_dim = expected_out;
  ad.scale = (eff_alpha / static_cast<float>(rank)) * user_scale;
  ad.a_f32 = std::move(a_mat);
  ad.b_f32 = std::move(b_mat);
  return ad;
}

LoraLinearAdapter slice_lora_output_rows(const LoraLinearAdapter& src, int row_off, int row_cnt) {
  if (row_off < 0 || row_cnt <= 0 || row_off + row_cnt > src.out_dim) {
    vx::fail("lora: invalid fused output slice [{}, +{}) of out_dim={}", row_off, row_cnt, src.out_dim);
  }
  LoraLinearAdapter sub;
  sub.rank = src.rank;
  sub.in_dim = src.in_dim;
  sub.out_dim = row_cnt;
  sub.scale = src.scale;
  sub.a_f32 = src.a_f32;
  sub.b_f32.assign(src.b_f32.begin() + static_cast<size_t>(row_off) * src.rank,
                   src.b_f32.begin() + static_cast<size_t>(row_off + row_cnt) * src.rank);
  return sub;
}

}  // namespace

std::pair<std::string, float> parse_lora_cli_spec(std::string_view arg, float default_scale) {
  while (!arg.empty() && (arg.front() == ' ' || arg.front() == '\t')) arg.remove_prefix(1);
  while (!arg.empty() && (arg.back() == ' ' || arg.back() == '\t')) arg.remove_suffix(1);
  if (arg.empty()) vx::fail("parse_lora_cli_spec: empty --lora path");

  // Find optional trailing `:<float>` scale while ignoring Windows `C:\...` drive letter colons at index 1.
  const size_t colon = arg.rfind(':');
  if (colon != std::string_view::npos && colon > 1) {
    const std::string_view tail = arg.substr(colon + 1);
    if (!tail.empty() && tail.find('/') == std::string_view::npos && tail.find('\\') == std::string_view::npos) {
      char* endp = nullptr;
      const std::string tail_s(tail);
      const float sc = std::strtof(tail_s.c_str(), &endp);
      if (endp == tail_s.c_str() + tail_s.size() && std::isfinite(sc)) {
        return {std::string(arg.substr(0, colon)), sc};
      }
    }
  }
  return {std::string(arg), default_scale};
}

void append_lora_gguf(BoundLoraSet& dst,
                      const DenseModelSpec& s,
                      const std::filesystem::path& lora_path,
                      float user_scale) {
  if (!std::isfinite(user_scale)) vx::fail("lora: non-finite LoRA scale");
  auto mf = vx::gguf::ModelFiles::open(lora_path);
  const auto problems = mf.validate();
  if (!problems.empty()) {
    vx::fail("lora: corrupt GGUF '{}': {}", vx::platform::path_to_utf8(lora_path), problems.front());
  }

  if (const auto* gt = mf.kv("general.type"); gt && gt->type == vx::gguf::ValueType::STRING) {
    if (gt->as_string() != "adapter") {
      vx::fail("lora: '{}' has general.type='{}' (expected 'adapter')",
               vx::platform::path_to_utf8(lora_path), gt->as_string());
    }
  }
  if (const auto* at = mf.kv("adapter.type"); at && at->type == vx::gguf::ValueType::STRING) {
    if (at->as_string() != "lora") {
      vx::fail("lora: '{}' has adapter.type='{}' (expected 'lora')",
               vx::platform::path_to_utf8(lora_path), at->as_string());
    }
  }

  bool has_alpha = false;
  float alpha_val = 0.0f;
  if (const auto* akv = mf.kv("adapter.lora.alpha")) {
    alpha_val = static_cast<float>(akv->as_float());
    has_alpha = (alpha_val > 0.0f && std::isfinite(alpha_val));
  }

  if (dst.layers.size() != static_cast<size_t>(s.n_layer)) {
    dst.layers.resize(static_cast<size_t>(s.n_layer));
  }

  struct RawPair {
    const vx::gguf::TensorInfo* a = nullptr;
    const vx::gguf::TensorInfo* b = nullptr;
  };
  std::unordered_map<std::string, RawPair> pairs;
  for (const auto* ti : mf.tensors()) {
    std::string base;
    bool is_a = false;
    if (ti->name.ends_with(".lora_a")) {
      base = ti->name.substr(0, ti->name.size() - 7);
      is_a = true;
    } else if (ti->name.ends_with(".lora_a.weight")) {
      base = ti->name.substr(0, ti->name.size() - 14);
      is_a = true;
    } else if (ti->name.ends_with(".lora_b")) {
      base = ti->name.substr(0, ti->name.size() - 7);
      is_a = false;
    } else if (ti->name.ends_with(".lora_b.weight")) {
      base = ti->name.substr(0, ti->name.size() - 14);
      is_a = false;
    } else {
      continue;
    }
    if (base.ends_with(".weight")) {
      base.resize(base.size() - 7);
    }
    if (is_a) pairs[base].a = ti;
    else pairs[base].b = ti;
  }

  if (pairs.empty()) {
    vx::fail("lora: '{}' contains no *.lora_a / *.lora_b tensor pairs",
             vx::platform::path_to_utf8(lora_path));
  }

  size_t loaded_here = 0;
  for (const auto& [base, pr] : pairs) {
    if (!pr.a || !pr.b) {
      vx::fail("lora: incomplete pair for '{}' (missing lora_a or lora_b) in '{}'",
               base, vx::platform::path_to_utf8(lora_path));
    }
    if (std::fabs(user_scale) < 1e-12f) continue;

    if (base == "token_embd") {
      auto ad = build_lora_pair(mf, *pr.a, *pr.b, s.n_vocab, s.n_embd, alpha_val, has_alpha, user_scale);
      if (s.tied_lm_head && pairs.find("output") == pairs.end()) {
        // When `output.weight` is tied to `token_embd.weight` and no separate `output.lora_*` exists,
        // `(W + s * B @ A) x` on the tied LM head is `(W_emb + s * (B @ A)^T)` where `W_emb` is `[n_vocab, n_embd]`:
        // note `token_embd` row `v` receives `s * (B @ A[:, v])`, i.e. `Delta_W[v, d] = s * sum_r A[r, v] * B[d, r]`,
        // so `Delta_W @ x = s * A^T @ (B^T @ x)` (`a_head = B^T [rank, n_embd]`, `b_head = A^T [n_vocab, rank]`)!
        LoraLinearAdapter head_ad;
        head_ad.rank = ad.rank;
        head_ad.in_dim = s.n_embd;
        head_ad.out_dim = s.n_vocab;
        head_ad.scale = ad.scale;
        head_ad.a_f32 = transpose_f32(ad.b_f32, s.n_embd, ad.rank);
        head_ad.b_f32 = transpose_f32(ad.a_f32, ad.rank, s.n_vocab);
        dst.output_head.push_back(std::move(head_ad));
      }
      dst.token_embd.push_back(std::move(ad));
      ++loaded_here;
      continue;
    }
    if (base == "output") {
      dst.output_head.push_back(
          build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, s.n_vocab, alpha_val, has_alpha, user_scale));
      ++loaded_here;
      continue;
    }
    if (base == "per_layer_model_proj" && s.ple_dim > 0) {
      dst.ple_model_proj.push_back(
          build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, s.n_layer * s.ple_dim, alpha_val, has_alpha, user_scale));
      ++loaded_here;
      continue;
    }

    if (!base.starts_with("blk.")) {
      vx::fail("lora: unrecognized target tensor '{}' in '{}'", base, vx::platform::path_to_utf8(lora_path));
    }
    const size_t dot = base.find('.', 4);
    if (dot == std::string::npos) {
      vx::fail("lora: malformed block tensor '{}' in '{}'", base, vx::platform::path_to_utf8(lora_path));
    }
    const int l = std::stoi(base.substr(4, dot - 4));
    if (l < 0 || l >= s.n_layer) {
      vx::fail("lora: layer index {} out of range [0, {}) for '{}'", l, s.n_layer, base);
    }
    const std::string role = base.substr(dot + 1);
    const auto& ls = s.layers[static_cast<size_t>(l)];
    auto& bl = dst.layers[static_cast<size_t>(l)];

    if (role == "attn_q") {
      bl.wq.push_back(build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, ls.q_dim(), alpha_val, has_alpha, user_scale));
    } else if (role == "attn_k") {
      bl.wk.push_back(build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, ls.kv_dim(), alpha_val, has_alpha, user_scale));
    } else if (role == "attn_v") {
      if (ls.k_eq_v) vx::fail("lora: layer {} uses unified K==V and has no separate attn_v", l);
      bl.wv.push_back(build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, ls.kv_dim(), alpha_val, has_alpha, user_scale));
    } else if (role == "attn_qkv") {
      const int total_qkv = ls.q_dim() + 2 * ls.kv_dim();
      auto fused = build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, total_qkv, alpha_val, has_alpha, user_scale);
      bl.wq.push_back(slice_lora_output_rows(fused, 0, ls.q_dim()));
      bl.wk.push_back(slice_lora_output_rows(fused, ls.q_dim(), ls.kv_dim()));
      if (!ls.k_eq_v) bl.wv.push_back(slice_lora_output_rows(fused, ls.q_dim() + ls.kv_dim(), ls.kv_dim()));
    } else if (role == "attn_gate" || role == "attn_q_gate") {
      bl.wgate.push_back(build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, ls.q_dim(), alpha_val, has_alpha, user_scale));
    } else if (role == "attn_output") {
      bl.wo.push_back(build_lora_pair(mf, *pr.a, *pr.b, ls.q_dim(), s.n_embd, alpha_val, has_alpha, user_scale));
    } else if (role == "ffn_gate") {
      bl.ffn_gate.push_back(build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, ls.n_ff, alpha_val, has_alpha, user_scale));
    } else if (role == "ffn_up") {
      const int b_out = std::max(static_cast<int>(pr.b->shape[0]), static_cast<int>(pr.b->shape[1]));
      if (b_out == 2 * ls.n_ff && pairs.find("blk." + std::to_string(l) + ".ffn_gate") == pairs.end()) {
        auto fused = build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, 2 * ls.n_ff, alpha_val, has_alpha, user_scale);
        bl.ffn_gate.push_back(slice_lora_output_rows(fused, 0, ls.n_ff));
        bl.ffn_up.push_back(slice_lora_output_rows(fused, ls.n_ff, ls.n_ff));
      } else {
        bl.ffn_up.push_back(build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, ls.n_ff, alpha_val, has_alpha, user_scale));
      }
    } else if (role == "ffn_down") {
      bl.ffn_down.push_back(build_lora_pair(mf, *pr.a, *pr.b, ls.n_ff, s.n_embd, alpha_val, has_alpha, user_scale));
    } else if ((role == "inp_gate" || role == "per_layer_input_gate") && s.ple_dim > 0) {
      bl.ple_inp_gate.push_back(build_lora_pair(mf, *pr.a, *pr.b, s.n_embd, s.ple_dim, alpha_val, has_alpha, user_scale));
    } else if ((role == "proj" || role == "ple_proj" || role == "per_layer_proj") && s.ple_dim > 0) {
      bl.ple_proj.push_back(build_lora_pair(mf, *pr.a, *pr.b, s.ple_dim, s.n_embd, alpha_val, has_alpha, user_scale));
    } else {
      vx::fail("lora: unsupported block role '{}' in '{}'", base, vx::platform::path_to_utf8(lora_path));
    }
    ++loaded_here;
  }

  dst.adapter_names.push_back(vx::platform::path_to_utf8(lora_path.filename()));
  dst.total_pairs += loaded_here;
}

void apply_lora_linear_cpu(std::span<const LoraLinearAdapter> adapters,
                           const float* x, int ldx,
                           int M,
                           float* y, int ldy) {
  if (adapters.empty() || M <= 0) return;
  std::vector<float> h;
  for (const auto& ad : adapters) {
    if (ad.rank <= 0 || std::fabs(ad.scale) < 1e-12f) continue;
    h.resize(static_cast<size_t>(ad.rank));
    for (int m = 0; m < M; ++m) {
      const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
      float* ym = y + static_cast<size_t>(m) * static_cast<size_t>(ldy);
      for (int r = 0; r < ad.rank; ++r) {
        const float* ar = ad.a_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(ad.in_dim);
        double s = 0.0;
        for (int k = 0; k < ad.in_dim; ++k) s += static_cast<double>(ar[k]) * xm[k];
        h[static_cast<size_t>(r)] = static_cast<float>(s);
      }
      for (int o = 0; o < ad.out_dim; ++o) {
        const float* bo = ad.b_f32.data() + static_cast<size_t>(o) * static_cast<size_t>(ad.rank);
        double s = 0.0;
        for (int r = 0; r < ad.rank; ++r) s += static_cast<double>(bo[r]) * h[static_cast<size_t>(r)];
        ym[o] += static_cast<float>(s * static_cast<double>(ad.scale));
      }
    }
  }
}

void apply_lora_token_embd_cpu(std::span<const LoraLinearAdapter> adapters,
                               int32_t token_id,
                               float* y_embd) {
  if (adapters.empty() || token_id < 0) return;
  std::vector<float> h;
  for (const auto& ad : adapters) {
    if (ad.rank <= 0 || token_id >= ad.in_dim || std::fabs(ad.scale) < 1e-12f) continue;
    h.resize(static_cast<size_t>(ad.rank));
    for (int r = 0; r < ad.rank; ++r) {
      h[static_cast<size_t>(r)] = ad.a_f32[static_cast<size_t>(r) * static_cast<size_t>(ad.in_dim) + token_id];
    }
    for (int d = 0; d < ad.out_dim; ++d) {
      const float* bd = ad.b_f32.data() + static_cast<size_t>(d) * static_cast<size_t>(ad.rank);
      double s = 0.0;
      for (int r = 0; r < ad.rank; ++r) s += static_cast<double>(bd[r]) * h[static_cast<size_t>(r)];
      y_embd[d] += static_cast<float>(s * static_cast<double>(ad.scale));
    }
  }
}

void write_synthetic_lora_gguf(const std::filesystem::path& out_path,
                               const DenseModelSpec& s,
                               int rank,
                               float alpha) {
  if (rank <= 0) vx::fail("write_synthetic_lora_gguf: rank must be > 0");
  std::mt19937 rng(20261222u);
  std::normal_distribution<float> dist(0.0f, 0.035f);

  struct OwnedBuf {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<float> data;
  };
  std::vector<OwnedBuf> bufs;

  auto add_pair = [&](const std::string& weight_name, int in_dim, int out_dim) {
    OwnedBuf ba;
    ba.name = weight_name + ".lora_a";
    ba.shape = {static_cast<uint64_t>(in_dim), static_cast<uint64_t>(rank)};
    ba.data.resize(static_cast<size_t>(rank) * static_cast<size_t>(in_dim));
    for (float& v : ba.data) v = dist(rng);
    bufs.push_back(std::move(ba));

    OwnedBuf bb;
    bb.name = weight_name + ".lora_b";
    bb.shape = {static_cast<uint64_t>(rank), static_cast<uint64_t>(out_dim)};
    bb.data.resize(static_cast<size_t>(out_dim) * static_cast<size_t>(rank));
    for (float& v : bb.data) v = dist(rng);
    bufs.push_back(std::move(bb));
  };

  for (int l = 0; l < s.n_layer; ++l) {
    const auto& ls = s.layers[static_cast<size_t>(l)];
    const std::string pfx = "blk." + std::to_string(l) + ".";
    add_pair(pfx + "attn_q.weight", s.n_embd, ls.q_dim());
    if (ls.kv_shared_from_layer < 0) {
      add_pair(pfx + "attn_k.weight", s.n_embd, ls.kv_dim());
      if (!ls.k_eq_v) add_pair(pfx + "attn_v.weight", s.n_embd, ls.kv_dim());
    }
    add_pair(pfx + "attn_output.weight", ls.q_dim(), s.n_embd);
    add_pair(pfx + "ffn_gate.weight", s.n_embd, ls.n_ff);
    add_pair(pfx + "ffn_up.weight", s.n_embd, ls.n_ff);
    add_pair(pfx + "ffn_down.weight", ls.n_ff, s.n_embd);
  }
  if (!s.tied_lm_head) {
    add_pair("output.weight", s.n_embd, s.n_vocab);
  }

  std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
  auto add_str = [&](const char* k, const std::string& v) {
    vx::gguf::Value val;
    val.type = vx::gguf::ValueType::STRING;
    val.s = v;
    kvs.emplace_back(k, std::move(val));
  };
  auto add_f32 = [&](const char* k, float v) {
    vx::gguf::Value val;
    val.type = vx::gguf::ValueType::F32;
    val.f = v;
    kvs.emplace_back(k, std::move(val));
  };
  add_str("general.type", "adapter");
  add_str("adapter.type", "lora");
  add_str("general.architecture", s.arch_str);
  add_f32("adapter.lora.alpha", alpha);

  std::vector<vx::gguf::OutTensorSlice> slices;
  slices.reserve(bufs.size());
  for (const auto& b : bufs) {
    vx::gguf::OutTensorSlice sl;
    sl.name = b.name;
    sl.shape = b.shape;
    sl.type = static_cast<uint32_t>(vx::GgmlType::F32);
    sl.nbytes = b.data.size() * sizeof(float);
    sl.raw_data = reinterpret_cast<const uint8_t*>(b.data.data());
    slices.push_back(std::move(sl));
  }
  (void)vx::gguf::write_gguf_file_or_shards(out_path, kvs, slices, 0, 32);
}

}  // namespace axd::model
