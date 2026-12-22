#pragma once
// Raw in-memory model weights representation (populated either from a GGUF file or a synthetic generator)
// + Golden CPU FP32 Reference Forward Engine for bit-accuracy & speculative invariance verification.
#include <cstdint>
#include <string>
#include <vector>

#include "core/kv_mode.h"
#include "model/dense_model.h"
#include "model/lora.h"

namespace axd::ref {

struct RawTensor {
  uint32_t type = 0;
  int nrows = 0;
  int ncols = 0;
  float scale2 = 1.0f;       // ModelOpt NVFP4 per-tensor global scale (`<name>.scale2`)
  float input_scale = 0.0f;  // Optional QAT activation scale (`<name>.input_scale`)
  const uint8_t* data = nullptr;
  std::vector<uint8_t> owned;

  const uint8_t* ptr() const { return data ? data : owned.data(); }
  size_t row_bytes() const;
};

struct RawLayerWeights {
  std::vector<float> attn_norm;
  RawTensor wq, wk, wv, wgate, wo;
  std::vector<float> bq, bk, bv;
  std::vector<float> q_norm, k_norm;
  std::vector<float> post_attn_norm;
  std::vector<float> ffn_norm;
  RawTensor ffn_gate, ffn_up, ffn_down;
  std::vector<float> post_ffn_norm;
  RawTensor ple_inp_gate;               // Gemma 4 PLE `[ple_dim, n_embd]`
  RawTensor ple_proj;                   // Gemma 4 PLE `[n_embd, ple_dim]`
  std::vector<float> ple_post_norm;     // Gemma 4 PLE `[n_embd]`
  float layer_scalar = 1.0f;
  bool has_layer_scalar = false;
};

struct RawDenseWeights {
  model::DenseModelSpec spec;
  RawTensor token_embd;
  std::vector<float> output_norm;
  RawTensor output_head;
  RawTensor ple_table;                  // Gemma 4 PLE `per_layer_token_embd.weight` (`[ple_vocab, n_layer * ple_dim]`)
  RawTensor ple_model_proj;             // Gemma 4 PLE `per_layer_model_proj.weight` (`[n_layer * ple_dim, n_embd]`)
  std::vector<float> ple_proj_norm;     // Gemma 4 PLE `per_layer_proj_norm.weight` (`[ple_dim]`)
  std::vector<float> rope_freqs;  // Optional per-frequency-pair divisors from standard GGUF `rope_freqs.weight`
  std::vector<RawLayerWeights> layers;
};

RawDenseWeights load_raw_weights_from_gguf(const vx::gguf::ModelFiles& mf, const model::BoundDenseModel& bm);

RawDenseWeights make_synthetic_gemma4_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                           uint32_t fitq_type, int swa_window = 8, bool use_gpu_encoder = true);

// Synthetic Gemma 4 Edge (E2B / E4B) model exercising Per-Layer Embeddings (`PLE`, `ple_dim > 0`)
// AND upper KV-shared decoder layers (`kv_shared_from_layer >= 0`) for exact CPU vs GPU parity tests.
RawDenseWeights make_synthetic_gemma4_ple_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                               int ple_dim, uint32_t fitq_type,
                                               int swa_window = 8, int num_kv_shared_layers = 2,
                                               bool use_gpu_encoder = true);

RawDenseWeights make_synthetic_muse_glimmer_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                                 uint32_t fitq_type, int swa_window = 8, bool use_gpu_encoder = true,
                                                 uint32_t ffn_type_override = model::LayerSpec::kTypeInherit);

// Synthetic heterogeneous standard-GGUF Dense model (mixed Q4_K / Q6_K / Q8_0 / BF16 / F16 per-tensor quants,
// configurable head_dim, n_ff, and RoPE scaling mode) for universal Dense parity verification.
RawDenseWeights make_synthetic_heterogeneous_dense(
    int n_layer, int n_embd, int n_ff, int n_vocab, int head_dim = 128,
    model::RopeScalingType rope_scaling = model::RopeScalingType::None);

// Golden single-token FP32 CPU reference runner with exact KV cache (supports Muse Glimmer & Gemma 4).
class GoldenCpuReference {
 public:
  explicit GoldenCpuReference(const RawDenseWeights& weights,
                              int max_seq = 512,
                              bool kv_int8 = false,
                              vx::KvMode explicit_kv_mode = vx::KvMode::F16,
                              bool use_explicit_kv_mode = false);

  GoldenCpuReference(const RawDenseWeights& weights,
                     int max_seq,
                     vx::KvMode kv_mode,
                     const model::BoundLoraSet* lora = nullptr);

  void set_lora(const model::BoundLoraSet* lora) noexcept { lora_ = lora; }
  void reset();
  int seq_len() const { return seq_len_; }
  const std::vector<float>& last_normed_hidden() const { return last_normed_hidden_; }

  void forward_token(int32_t token_id, float* logits_out, const float* custom_input_embed = nullptr);

 private:
  const RawDenseWeights& w_;
  int max_seq_ = 512;
  int seq_len_ = 0;
  vx::KvMode kv_mode_ = vx::KvMode::F16;
  const model::BoundLoraSet* lora_ = nullptr;
  std::vector<std::vector<float>> k_hist_;
  std::vector<std::vector<float>> v_hist_;
  std::vector<float> last_normed_hidden_;
};

}  // namespace axd::ref
