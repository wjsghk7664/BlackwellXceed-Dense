#pragma once
// Universal Multi-Family Dense Model Specification & GGUF Binder for VoltaXceed-Dense (`vxd` v0.1).
//
// First-class architectures:
//   1. Meta `MuseGlimmerForConditionalGeneration` (`Muse-Glimmer-1.5-30B`, `27.85B` Dense Text Decoder):
//      - 52 layers: 39 Sliding-Window (`W=2048`, NeoX RoPE `theta=500000`) + 13 Full Global `NoPE` (`l % 4 == 3`)
//      - 16:1 GQA (`32 Q / 2 KV`, `head_dim=128`), sigmoid-gated attention (`attn_out * sigmoid(gate_proj(x_norm))`),
//        weightless QK-Norm with `qk_scale_factor = 3.87`, weightless `embed_norm` (`eps=1e-5`),
//        4 Centered RMSNorms per layer (`rms_eps=1e-5`, `post_rms_eps=1e-8`), uncentered final RMSNorm,
//        SwiGLU FFN (`H=6656`, `FFN=19968`), `output_multiplier = 0.196116135` + `final_logit_softcap = 20.0`.
//   2. Google `Gemma4ForConditionalGeneration` (`gemma-4-31B-it` / `12B` / `E2B`):
//      - 5 Local SWA + 1 Global Unified `K == V` (`p-RoPE p=0.25`), `v_norm`, 4-Norm, `layer_scalar`, GeGLU.
//   3. Qwen 2.5 / 3 / 3.5 Dense, Llama 3 / 4 Dense, Mistral Dense.
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/ggml_types.h"
#include "gguf/gguf.h"

namespace axd::model {

enum class Family : uint8_t {
  Gemma4 = 0,
  Gemma3 = 1,
  Gemma2 = 2,
  Llama = 3,
  Qwen = 4,
  Mistral = 5,
  GenericDense = 6,
  MuseGlimmer = 7,
  Phi = 8,
};

enum class ActKind : uint8_t {
  GeGLU = 0,   // GELU_tanh(gate) * up  (Gemma 2 / 3 / 4)
  SwiGLU = 1,  // SiLU(gate) * up       (Muse Glimmer / Llama / Qwen / Mistral / Phi)
};

enum class RopeScalingType : uint8_t {
  None = 0,
  Linear = 1,
  Llama3 = 2,
  Yarn = 3,
};

struct LayerSpec {
  int layer_idx = 0;
  bool is_sliding = false;
  int sliding_window = 0;     // > 0 for Local SWA circular ring buffer (e.g. 2048 on Muse Glimmer, 1024 on Gemma 4)
  bool k_eq_v = false;        // true on Gemma 4 Global layers (no separate V projection)
  int n_head = 32;
  int n_head_kv = 8;
  int head_dim = 128;
  int rope_dim = 128;         // 0 for NoPE (Muse Glimmer Global layers l % 4 == 3!)
  bool rope_proportional = false;
  float rope_base = 10000.0f;
  float rope_freq_scale = 1.0f;
  RopeScalingType rope_scaling_type = RopeScalingType::None;
  float rope_llama3_factor = 1.0f;     // Scaling factor (> 1.0 for Linear / Llama3 / Yarn)
  float rope_llama3_low_freq = 1.0f;   // Llama3 low_freq_factor (default 1.0)
  float rope_llama3_high_freq = 4.0f;  // Llama3 high_freq_factor (default 4.0)
  int rope_llama3_orig_ctx = 8192;     // original_max_position_embeddings (Llama3 / Yarn)
  float rope_yarn_beta_fast = 32.0f;   // YaRN beta_fast (default 32.0)
  float rope_yarn_beta_slow = 1.0f;    // YaRN beta_slow (default 1.0)
  float rope_yarn_mscale = 1.0f;       // YaRN cos/sin amplitude multiplier (1.0 when inactive)
  float attn_scale = 0.0f;
  float attn_softcap = 0.0f;
  float qk_scale_factor = 1.0f;  // 3.87f on Muse Glimmer weightless Q-Norm
  int n_ff = 0;
  uint32_t layer_attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t layer_ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  // Optional per-tensor quantization types (kTypeInherit falls back to layer_attn_type / layer_ffn_type),
  // enabling drop-in heterogeneous community GGUFs (Q4_K_M, Q5_K_M, Q3_K_M, IQ4_XS, dynamic mixed quants).
  static constexpr uint32_t kTypeInherit = 0xFFFFFFFFu;
  uint32_t wq_type = kTypeInherit;
  uint32_t wk_type = kTypeInherit;
  uint32_t wv_type = kTypeInherit;
  uint32_t wgate_type = kTypeInherit;
  uint32_t wo_type = kTypeInherit;
  uint32_t ffn_gate_type = kTypeInherit;
  uint32_t ffn_up_type = kTypeInherit;
  uint32_t ffn_down_type = kTypeInherit;
  bool has_qkv_bias = false;
  bool has_attn_gate = false; // true on Muse Glimmer (`attn_out *= sigmoid(gate_proj(x_norm))` before `o_proj`)
  bool has_qk_norm = false;
  bool has_v_norm = false;
  bool has_post_attn_norm = false;
  bool has_post_ffn_norm = false;
  bool has_layer_scalar = false;
  int kv_shared_from_layer = -1;  // >= 0 on Gemma 4 E2B/E4B KV-shared layers reusing donor layer's KV cache
  bool has_ple = false;           // true when layer has Gemma 4 PLE (`inp_gate` + `proj` + `post_norm`)
  uint32_t ple_gate_type = kTypeInherit;
  uint32_t ple_proj_type = kTypeInherit;

  int q_dim() const { return n_head * head_dim; }
  int kv_dim() const { return n_head_kv * head_dim; }
  uint32_t eff_wq_type() const { return (wq_type != kTypeInherit) ? wq_type : layer_attn_type; }
  uint32_t eff_wk_type() const { return (wk_type != kTypeInherit) ? wk_type : layer_attn_type; }
  uint32_t eff_wv_type() const { return (wv_type != kTypeInherit) ? wv_type : layer_attn_type; }
  uint32_t eff_wgate_type() const { return (wgate_type != kTypeInherit) ? wgate_type : layer_attn_type; }
  uint32_t eff_wo_type() const { return (wo_type != kTypeInherit) ? wo_type : layer_attn_type; }
  uint32_t eff_ffn_gate_type() const { return (ffn_gate_type != kTypeInherit) ? ffn_gate_type : layer_ffn_type; }
  uint32_t eff_ffn_up_type() const { return (ffn_up_type != kTypeInherit) ? ffn_up_type : layer_ffn_type; }
  uint32_t eff_ffn_down_type() const { return (ffn_down_type != kTypeInherit) ? ffn_down_type : layer_ffn_type; }
  uint32_t eff_ple_gate_type() const { return (ple_gate_type != kTypeInherit) ? ple_gate_type : layer_attn_type; }
  uint32_t eff_ple_proj_type() const { return (ple_proj_type != kTypeInherit) ? ple_proj_type : layer_attn_type; }
};

struct LayerTensors {
  const vx::gguf::TensorInfo* attn_norm = nullptr;
  const vx::gguf::TensorInfo* wq = nullptr;
  const vx::gguf::TensorInfo* wk = nullptr;
  const vx::gguf::TensorInfo* wv = nullptr;
  const vx::gguf::TensorInfo* wqkv = nullptr;   // Fused QKV weight (Phi-3 / Phi-4 `blk.L.attn_qkv.weight`)
  const vx::gguf::TensorInfo* wgate = nullptr;  // Muse Glimmer `blk.L.attn_gate.weight` (`[n_embd, q_dim]`)
  const vx::gguf::TensorInfo* wo = nullptr;
  const vx::gguf::TensorInfo* bq = nullptr;
  const vx::gguf::TensorInfo* bk = nullptr;
  const vx::gguf::TensorInfo* bv = nullptr;
  const vx::gguf::TensorInfo* bqkv = nullptr;   // Fused QKV bias (`blk.L.attn_qkv.bias`)
  const vx::gguf::TensorInfo* q_norm = nullptr;
  const vx::gguf::TensorInfo* k_norm = nullptr;
  const vx::gguf::TensorInfo* post_attn_norm = nullptr;
  const vx::gguf::TensorInfo* ffn_norm = nullptr;
  const vx::gguf::TensorInfo* ffn_gate = nullptr;
  const vx::gguf::TensorInfo* ffn_up = nullptr;
  const vx::gguf::TensorInfo* ffn_down = nullptr;
  bool fused_ffn_gate_up = false;               // True when `ffn_up.weight` holds fused `[gate; up]` (`2 * n_ff` rows)
  const vx::gguf::TensorInfo* post_ffn_norm = nullptr;
  const vx::gguf::TensorInfo* layer_scalar = nullptr;
  const vx::gguf::TensorInfo* ple_inp_gate = nullptr;   // Gemma 4 `blk.L.inp_gate.weight` (`[n_embd, ple_dim]`)
  const vx::gguf::TensorInfo* ple_proj = nullptr;       // Gemma 4 `blk.L.proj.weight` (`[ple_dim, n_embd]`)
  const vx::gguf::TensorInfo* ple_post_norm = nullptr;  // Gemma 4 `blk.L.post_norm.weight` (`[n_embd]`)
};

struct DenseModelSpec {
  std::string name;
  std::string arch_str;
  Family family = Family::MuseGlimmer;
  ActKind act = ActKind::SwiGLU;

  int n_layer = 0;
  int n_embd = 0;
  int n_vocab = 0;
  int ctx_train = 32768;
  float rms_eps = 1e-5f;
  float post_rms_eps = 0.0f;       // > 0 overrides rms_eps on post_attn_norm & post_ffn_norm (1e-8 on Muse Glimmer!)
  bool norm_add_unit_offset = false;
  bool has_embed_norm = false;     // Weightless RMSNorm on input token embedding (`MuseGlimmerTextNormedEmbedding`)
  bool rope_neox = true;
  float embd_scale = 1.0f;
  float output_multiplier = 1.0f;  // 0.196116135f on Muse Glimmer (applied before final_logit_softcap = 20.0f)
  float final_logit_softcap = 0.0f;
  bool tied_lm_head = false;
  bool has_rope_freqs = false;     // True when standard GGUF supplies `rope_freqs.weight` frequency divisors
  int ple_dim = 0;                 // Gemma 4 Edge (`E2B`/`E4B`) `hidden_size_per_layer_input`
  int ple_vocab_size = 0;          // `vocab_size_per_layer_input` (defaults to `n_vocab` when PLE active)
  int ple_pad_id = 0;              // Padding token ID used for multimodal soft-token PLE lookup

  uint32_t embd_type = static_cast<uint32_t>(vx::GgmlType::F16);
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  uint32_t global_ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  uint32_t ple_embd_type = static_cast<uint32_t>(vx::GgmlType::Q4_0);
  uint32_t ple_model_proj_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);

  std::vector<LayerSpec> layers;

  uint64_t bytes_embd = 0;
  uint64_t bytes_head = 0;
  uint64_t bytes_norms = 0;
  uint64_t bytes_ple_ram = 0;
  uint64_t bytes_ple_vram = 0;
  uint64_t bytes_attn_total = 0;
  uint64_t bytes_ffn_total = 0;
  std::vector<uint64_t> layer_attn_bytes;
  std::vector<uint64_t> layer_ffn_bytes;

  float effective_post_rms_eps() const { return (post_rms_eps > 0.0f) ? post_rms_eps : rms_eps; }
  uint64_t total_params() const;
  uint64_t total_model_bytes() const {
    return bytes_embd + bytes_head + bytes_norms + bytes_ple_ram + bytes_ple_vram + bytes_attn_total + bytes_ffn_total;
  }
  double effective_bpw() const {
    const uint64_t p = total_params();
    return p > 0 ? (static_cast<double>(total_model_bytes()) * 8.0 / static_cast<double>(p)) : 0.0;
  }
  bool has_ple() const noexcept { return ple_dim > 0; }
  int count_kv_shared_layers() const noexcept {
    int n = 0;
    for (const auto& l : layers) {
      if (l.kv_shared_from_layer >= 0) ++n;
    }
    return n;
  }
  int count_sliding_layers() const;
  int count_global_layers() const;
  int count_k_eq_v_layers() const;
};

// Returns true when model-level `rope_freqs.weight` applies to layer `ls`.
// Standard llama.cpp Gemma 3/4 GGUFs store global-attention-only `rope_freqs.weight` (never applied to local SWA layers).
inline bool layer_uses_rope_freqs(const DenseModelSpec& spec, const LayerSpec& ls) {
  if (!spec.has_rope_freqs) return false;
  if ((spec.family == Family::Gemma4 || spec.family == Family::Gemma3) && ls.is_sliding) return false;
  return true;
}

// Exact Gemma 4 Local-SWA / Vision Blockwise Attention Mask (`AND(sliding_window, OR(causal, blockwise))`,
// matching Google DeepMind `gemma4/_modules.py:_create_sliding_mask` & HF `modeling_gemma4.py:create_masks_for_vision_model`):
//   - Past bound:   `t > pq - sliding_window` (`t >= mp`, where `mp = is_sliding ? max(0, pq - sliding_window + 1) : 0`)
//   - Future bound: `t <= pq` (causal) OR (`vb >= 0 && tb == vb && (!is_sliding || (t - pq < sliding_window))`)
#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr bool gemma4_flash_prefill_mask_allows(
    int t, int pq, int mp, int cta_t_end,
    int vb, int tb, bool is_sliding, int sliding_window) noexcept {
  return (t >= mp) && (t < cta_t_end) &&
         ((t <= pq) || (vb >= 0 && tb == vb && (!is_sliding || (t - pq < sliding_window))));
}

struct BoundDenseModel {
  DenseModelSpec spec;
  const vx::gguf::TensorInfo* token_embd = nullptr;
  const vx::gguf::TensorInfo* output_norm = nullptr;
  const vx::gguf::TensorInfo* output_head = nullptr;
  const vx::gguf::TensorInfo* ple_table = nullptr;       // `per_layer_token_embd.weight`
  const vx::gguf::TensorInfo* ple_model_proj = nullptr;  // `per_layer_model_proj.weight`
  const vx::gguf::TensorInfo* ple_proj_norm = nullptr;   // `per_layer_proj_norm.weight`
  const vx::gguf::TensorInfo* rope_freqs = nullptr;  // Optional standard GGUF `rope_freqs.weight` (Llama 3.1/3.2/3.3)
  std::vector<LayerTensors> layers;
  std::vector<std::string> notes;
};

const char* family_name(Family f);
const char* act_name(ActKind a);

BoundDenseModel bind_dense_gguf(const vx::gguf::ModelFiles& mf);

DenseModelSpec make_preset_spec(std::string_view preset_name,
                                uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                                uint32_t local_ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
                                uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                                uint32_t global_ffn_type = LayerSpec::kTypeInherit);

}  // namespace axd::model
