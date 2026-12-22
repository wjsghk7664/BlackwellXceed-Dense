#pragma once
// Native Volta `sm_70` / Turing `sm_75` / Ampere `sm_86` GPU Block-Diffusion Speculative Drafter
// (`DFlashDraftModel` & `DFlash2DraftModel`) for VoltaXceed-Dense (`vxd`).
//
// Volta `sm_70` optimizations ported from VoltaXceed:
//   - Matrix-level Split-Plane (`FITQ-SP`) + native `mma.sync.aligned.m8n8k4` (`0` weight SMEM, `0` extra VRAM)
//   - Concatenated `WKV` (`[wk; wv]`) & `GateUp` (`[ffn_gate; ffn_up]`) + fused `RMSNorm/SwiGLU + FWHT128`
//   - 16-byte aligned Split-Q8 `CandidateSelector` codebooks + 512-thread (`16`-warp) parallel trilinear scorer
//   - Full-vocab log-sum-exp `row_mass` (`Z_top16 / Z_full`) calibration + multi-branch Rank-2/Rank-3 continuations
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "core/kv_mode.h"
#include "engine/hybrid_engine.h"
#include "gguf/gguf.h"

namespace axd::spec {

struct DFlashSpec {
  std::string name;
  int n_layer = 5;
  int n_embd = 6656;
  int n_ff = 19968;
  int n_head = 32;
  int n_head_kv = 8;
  int head_dim = 128;
  int block_size = 16;
  int32_t mask_token_id = 201818;
  std::vector<int32_t> target_layer_ids;
  std::vector<bool> layer_is_sliding;
  std::vector<bool> layer_is_causal;
  float rms_eps = 1e-5f;
  float rope_base = 500000.0f;
  int sliding_window = 2048;
  float final_logit_softcap = 0.0f;
  float input_embedding_scale = 0.0f;
  float output_multiplier = 1.0f;

  // DFlash-2 extensions (`GroupedDynamicCausalConv` + `CandidateSelector`)
  bool is_dflash2 = false;
  int conv_kernel_size = 0;   // 2 on DFlash-2
  int conv_group_size = 0;    // 16 on DFlash-2
  int selector_rank = 0;      // 256 on DFlash-2
  int selector_top_k = 0;     // 16 on DFlash-2

  int q_dim() const { return n_head * head_dim; }
  int kv_dim() const { return n_head_kv * head_dim; }
  int concat_tap_dim() const { return static_cast<int>(target_layer_ids.size()) * n_embd; }
  int conv_groups() const { return (conv_group_size > 0) ? (n_embd / conv_group_size) : 0; }
  int conv_proj_dim() const { return 2 * conv_kernel_size * conv_groups(); }
};

// Rich calibrated multi-branch proposal emitted by the 512-thread DFlash-2 parallel CandidateSelector (< 1 KiB D2H).
struct DFlashProposal {
  static constexpr int kMaxDraft = engine::kMaxSpecWindow - 1;  // 31
  int32_t n_draft = 0;

  // Primary chain (`0 .. n_draft - 1`) + `Z_full`-calibrated confidence probabilities
  int32_t toks[kMaxDraft] = {};
  float probs[kMaxDraft] = {};

  // Per-position Rank-2..Rank-4 backup forks + trilinear-conditioned continuations
  int32_t alt_tok[kMaxDraft] = {};
  float alt_prob[kMaxDraft] = {};
  int32_t alt_cont1[kMaxDraft] = {};
  float alt_cont1_prob[kMaxDraft] = {};
  int32_t alt_cont2[kMaxDraft] = {};
  float alt_cont2_prob[kMaxDraft] = {};
  int32_t alt2_tok[kMaxDraft] = {};
  float alt2_prob[kMaxDraft] = {};
  int32_t alt2_cont1[12] = {};
  float alt2_cont1_prob[12] = {};
  int32_t alt3_tok[kMaxDraft] = {};
  float alt3_prob[kMaxDraft] = {};

  // Full Selector-ranked Root (`pos = 0`) Top-16, Step-1 (`pos = 1`) Top-8, Step-2 (`pos = 2`) Top-6 & Step-3 (`pos = 3`) Top-4
  // plus depth-2/3 trilinear continuations (zero-cost single-read `NP=4` `M=32` Prose/JSON tile packing!).
  static constexpr int kRootTopK = 16;
  static constexpr int kStep1TopK = 8;
  static constexpr int kStep2TopK = 6;
  static constexpr int kStep3TopK = 4;
  int32_t root_rank_tok[kRootTopK] = {};
  float root_rank_prob[kRootTopK] = {};
  int32_t root_rank_cont1[12] = {};
  float root_rank_cont1_prob[12] = {};
  int32_t root_rank_cont2[8] = {};
  float root_rank_cont2_prob[8] = {};
  int32_t step1_rank_tok[kStep1TopK] = {};
  float step1_rank_prob[kStep1TopK] = {};
  int32_t step1_rank_cont1[kStep1TopK] = {};
  float step1_rank_cont1_prob[kStep1TopK] = {};
  int32_t step2_rank_tok[kStep2TopK] = {};
  float step2_rank_prob[kStep2TopK] = {};
  int32_t step2_rank_cont1[kStep2TopK] = {};
  float step2_rank_cont1_prob[kStep2TopK] = {};
  int32_t step3_rank_tok[kStep3TopK] = {};
  float step3_rank_prob[kStep3TopK] = {};
};

struct BatchedDFlashTapSpan {
  int slot_id = 0;
  int start_pos = 0;
  std::span<const int32_t> row_indices;
};

struct BatchedDFlashReq {
  int slot_id = 0;
  int32_t root_token = 0;
  int verify_size = 2;       // Total block rows for this slot (`1` root + `verify_size - 1` drafted)
  float temperature = 0.0f;
  uint64_t rng_seed = 0;
};

bool is_dflash_gguf(const vx::gguf::ModelFiles& mf);
uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf, int max_context, bool kv_int8 = true);
uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf,
                                    int max_context,
                                    vx::KvMode kv_mode,
                                    int max_slots = 1);

class DFlashDrafter {
 public:
  DFlashDrafter(const vx::gguf::ModelFiles& mf,
                engine::HybridDenseEngine& target,
                int device = 0,
                int max_context = 4096);
  ~DFlashDrafter();
  DFlashDrafter(const DFlashDrafter&) = delete;
  DFlashDrafter& operator=(const DFlashDrafter&) = delete;

  const DFlashSpec& spec() const;
  int block_size() const;
  bool has_candidate_selector() const;
  int selector_top_k() const;
  bool supports_sparse_proposal() const;
  int proposal_top_k() const;
  int max_slots() const;
  int max_batched_rows() const;
  const engine::KvPagePool* kv_pool() const;
  vx::KvMode kv_mode() const;
  int committed_len() const;
  int slot_committed_len(int slot_id) const;
  double total_draft_ms() const;
  double last_propose_ms() const;
  uint64_t draft_calls() const;

  void reset_kv();
  void truncate_kv(int new_len);
  bool can_reuse_kv_prefix(int prefix_len) const;
  void reset_slot(int slot_id);
  void truncate_slot(int slot_id, int new_len);
  bool can_reuse_slot_prefix(int slot_id, int prefix_len) const;
  bool fork_slot(int src_slot, int dst_slot);
  void cache_slot_swa_snapshot(int slot_id, std::span<const int32_t> prefix_tokens);
  bool restore_slot_swa_snapshot(int slot_id, std::span<const int32_t> matched_prefix);
  bool all_layers_swa() const;
  int swa_tail_keep_tokens() const;

  void ingest_contiguous_taps(const uint16_t* d_taps_bf16, int start_pos, int num_tokens);
  void ingest_slot_contiguous_taps(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens);

  void ingest_indexed_taps(const uint16_t* d_taps_bf16,
                           std::span<const int32_t> row_indices,
                           int start_pos,
                           bool sync_after = true);
  void ingest_slot_indexed_taps(int slot_id,
                                const uint16_t* d_taps_bf16,
                                std::span<const int32_t> row_indices,
                                int start_pos,
                                bool sync_after = true);

  // 1-Pass Batched Multi-Slot Tap Ingestion (`sum span.row_indices.size() <= 64` per chunk across `B` slots!):
  void ingest_batched_taps(const uint16_t* d_taps_bf16,
                           std::span<const BatchedDFlashTapSpan> spans,
                           bool sync_after = true);

  void sync_stream() const;

  // Runs one non-autoregressive block-diffusion pass rooted at `root_token` (at position `committed_len()`)
  // for `verify_size` (`2 <= verify_size <= block_size()`) positions, writing `verify_size - 1` drafted token IDs
  // to `draft_tokens_out[0 .. verify_size - 2]`, plus optional `DFlashProposal` multi-branch tree proposals
  // and `T > 0` Top-K candidate softmax probabilities for lossless SpecInfer rejection sampling.
  void propose_block(int32_t root_token,
                     int verify_size,
                     int32_t* draft_tokens_out,
                     float* logits_out = nullptr,
                     float temperature = 0.0f,
                     uint64_t rng_seed = 0,
                     int32_t* sparse_cand_ids_out = nullptr,
                     float* sparse_cand_probs_out = nullptr,
                     DFlashProposal* proposal_out = nullptr,
                     int max_draft_out = 0,
                     int slot_id = 0);

  // 1-Pass Multi-Slot Batched Block-Diffusion Drafting (`sum req.verify_size <= max_batched_rows()` across `B = 1..16` slots in ONE weight read!):
  void propose_batched_blocks(std::span<const BatchedDFlashReq> reqs,
                              DFlashProposal* proposals_out,
                              int32_t* sparse_cand_ids_out = nullptr,
                              float* sparse_cand_probs_out = nullptr);

  // 2-Step Semi-Autoregressive Block-Diffusion Continuation (`M = 32` single-read Target verification!):
  // Conditions `[root_token, prefix_draft_tokens...]` (`1 + P` concrete embeddings, clean prefix mask) followed by
  // `tail_draft_count` (`<= 15`) masked positions (`q_len <= 31`), evaluating `LMHead + TopK + Selector` only on the tail!
  void propose_chained_continuation(int32_t root_token,
                                    std::span<const int32_t> prefix_draft_tokens,
                                    int tail_draft_count,
                                    int32_t* tail_tokens_out,
                                    DFlashProposal* tail_proposal_out);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace axd::spec
