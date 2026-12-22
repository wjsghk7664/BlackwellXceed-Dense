#pragma once
// Internal bridge declaration for HybridDenseEngine's 2-GPU Tensor-Parallel (`TP=2`) backend (`tp2_engine.cu`).
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "engine/hybrid_engine.h"

namespace axd::engine {

struct HybridDenseEngine::Tp2Impl {
  struct State;
  std::unique_ptr<State> st;

  Tp2Impl(const ref::RawDenseWeights& weights,
          const plan::SplitPlan& split_plan,
          const EngineConfig& cfg);
  ~Tp2Impl();

  void reset_kv();
  void truncate_kv(int new_seq_len);
  bool can_reuse_kv_prefix(int prefix_len) const;
  int seq_len() const;
  int device() const;
  int peer_device() const;
  bool p2p_active() const;
  DualRankExecutor* executor() const;
  bool uses_int8_kv() const;
  vx::KvMode kv_mode() const;
  int max_slots() const;
  bool uses_paged_kv() const;
  const KvPagePool* kv_pool() const;
  KvPoolStats kv_pool_stats() const;
  const model::DenseModelSpec& spec() const;
  const plan::SplitPlan& split_plan() const;
  const EngineStats& stats() const;

  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out,
                  std::span<const MultimodalEmbedSpan> mm_spans,
                  Top20Row* last_top20_out,
                  bool want_lse);

  void release_slot(int slot_id);
  void truncate_slot(int slot_id, int new_seq_len);
  int slot_seq_len(int slot_id) const;
  bool fork_slot(int src_slot, int dst_slot);
  void cache_slot_swa_snapshot(int slot_id);
  KvPrefixMatch match_and_bind_slot_prefix(int slot_id,
                                           std::span<const int32_t> prompt_tokens,
                                           std::span<const uint64_t> pos_mm_hashes,
                                           int max_match_cap);

  int32_t prefill_slot_chunk(int slot_id,
                             std::span<const int32_t> chunk_tokens,
                             bool compute_last_logits,
                             float* last_logits_out,
                             Top20Row* last_top20_out,
                             bool want_lse,
                             std::span<const MultimodalEmbedSpan> chunk_mm_spans,
                             std::span<const uint64_t> chunk_mm_hashes);

  int32_t prefill_slot(int slot_id,
                       std::span<const int32_t> prompt_tokens,
                       float* last_logits_out,
                       std::span<const MultimodalEmbedSpan> mm_spans,
                       Top20Row* last_top20_out,
                       bool want_lse);

  int32_t decode_one(int32_t token_id, float* logits_out);

  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out,
                     Top20Row* top20_out,
                     bool want_lse);

  void commit_tree_path(std::span<const int32_t> accepted_nodes);

  void evaluate_batched_trees(std::span<const BatchedSlotTree> slot_trees,
                              int32_t* argmax_out,
                              float* logits_out,
                              Top20Row* top20_out,
                              bool want_lse);

  bool commit_batched_trees(std::span<const BatchedSlotCommit> commits);

  std::vector<float> extract_embeddings(std::span<const int32_t> tokens,
                                        EmbeddingPoolMode pool_mode,
                                        bool l2_normalize,
                                        int slot_id);

  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk,
                             int min_prefill_tap_pos);

  const uint16_t* tap_buffer_bf16() const;
  const uint16_t* tap_buffer_bf16_rank(int rank) const;
  int tap_concat_dim() const;
  SharedHeadView shared_output_head() const;
  SharedHeadView shared_output_head_shard(int rank) const;
  SharedHeadView shared_token_embedding() const;
  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const;
};

}  // namespace axd::engine
