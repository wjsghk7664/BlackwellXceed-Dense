#pragma once
// 3-Way + VRAM-Gated GeGLU-Sparse Overlapped Hybrid Inference Engine for AmpereXceed-Dense v0.2 (`sm_86` / `sm_80`).
//
// Executes Gemma 4 & Multi-Family Dense Transformers across:
//   1. GPU Static VRAM (All Attention + Norms + INT8/FP16 SWA-Ring & Global KV Cache + Head + Static FFN + Optional GeGLU Router)
//   2. Stream-1 Double-Buffered Async PCIe H2D DMA (Overflow FFN DMA Slice -> Ping-Pong GPU Tensor Core Execution)
//   3. Dual-NUMA Memory-Controller Pinned `vpmaddubsw` INT8-AVX2 `CpuFfnPool` (Zero-Copy Mapped Host Join + ~80 ns Spin-Doorbell)
//
// Also natively executes:
//   - Chunked Prefill (`prefill()`) streaming ALL overflow FFN slices double-buffered over PCIe H2D into
//     `sm_86` `mma.m16n8k32` INT8 IMMA Tensor Cores (`0` CPU GEMM bottleneck during prefill!).
//   - Rollback-Free Speculative Tree Verification (`evaluate_tree()` + `commit_tree_path()`, `M = 1..32` nodes).
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"
#include "engine/kv_page_pool.h"
#include "model/dense_model.h"
#include "model/lora.h"
#include "plan/dense_planner.h"
#include "ref/dense_ref.h"

namespace axd::engine {

class DualRankExecutor;

inline constexpr int kMaxSpecWindow = 32;
inline constexpr int kMaxBatchedSpecRows = 2048;
inline constexpr int kPrefillChunkSize = 512;

enum class EmbeddingPoolMode {
  LastToken = 0,
  Mean = 1,
};

struct EngineConfig {
  int device = 0;
  int max_context = 4096;
  int cpu_threads = 0;          // 0 = auto memory-controller NUMA physical cores
  bool exact_fp32_fitq = false; // true = exact FP32 rotated FITQ on GPU & CPU, false = fast Tensor Core / dp4a + vpmaddubsw
  bool allow_imma = true;       // true = use Volta sm_70 FP16 WMMA or Ampere sm_80+ INT8 IMMA Tensor Core for M >= 8 & Prefill
  bool force_wmma_fp16 = false; // true = force Volta sm_70 FP16 WMMA Tensor Core path even on sm_80+ (for kcheck parity)
  int kv_int8_override = -1;    // -1 = follow SplitPlan.opts, 0 = force FP16 KV, 1 = force INT8 KV
  bool explicit_kv_mode = false;
  vx::KvMode kv_mode = vx::KvMode::Int8;
  int max_slots = 1;            // 1..128 concurrent continuous-batching slots (variable auto-cap or user-unlocked)
  bool enable_paged_kv = false; // Dynamic 64-token Paged KV + Radix CoW Prefix Cache (auto-enabled when max_slots > 1)
  std::vector<int> devices;     // Optional multi-GPU device list (e.g. {0, 1} for TP=2 or {0, 1, ...} with pipeline_parallel)
  std::vector<float> tensor_split;  // Optional per-GPU split weights (empty = auto proportional to GPU BW/VRAM; e.g. {75, 25})
  bool pipeline_parallel = false;
  const model::BoundLoraSet* lora = nullptr; // Optional runtime GGUF LoRA sidecar set
  bool fast_bench_init = false; // true = skip transpose re-encoding when benchmarking synthetic full-31B footprint
  uint64_t reserved_vram_after_engine = 0;  // Optional VRAM reserved for post-init modules (e.g. VisionEncoder mmproj) so prefill max_batch doesn't starve them
};

struct TreeWindow {
  // M <= kMaxSpecWindow candidate tokens. Node 0 is always the root (last unforwarded accepted token).
  // For m > 0, `parent[m]` is in `[0, m - 1]`.
  std::vector<int32_t> tokens;
  std::vector<int32_t> parent;
};

struct BatchedSlotTree {
  int slot_id = 0;
  TreeWindow tree;
};

struct GpuSpecInferSlotReq {
  int32_t row_offset = 0;
  int32_t node_count = 0;
  int32_t max_accept_draft = 0;
  int32_t early_reject_leaf = -1;
  int32_t early_reject_step = -1;
  int32_t sel_top_k = 0;
  int32_t sparse_draft_offset = -1;  // >= 0 when sparse_ids / sparse_probs apply at `(sparse_draft_offset + step) * sel_top_k`
  int32_t top_k = 0;
  float temperature = 1.0f;
  float top_p = 1.0f;
  float min_p = 0.0f;
  int32_t num_stop_ids = 0;
  int32_t stop_ids[16] = {};
  int32_t tokens[kMaxSpecWindow] = {};
  int32_t parent[kMaxSpecWindow] = {};
  int32_t node_stoch_step[kMaxSpecWindow] = {};
  double u_draws[kMaxSpecWindow * 2] = {};
};

struct GpuSpecInferSlotOut {
  int32_t accepted_len = 1;
  int32_t accepted_nodes[kMaxSpecWindow] = {};
  int32_t bonus_tok = 0;
  int32_t u_consumed = 0;
};

struct Top20Row {
  static constexpr int kK = 20;
  float vals[kK] = {};
  int32_t ids[kK] = {};
  float lse = 0.0f;  // Exact full-vocab row LogSumExp (`log(sum_v exp(logit_v))`) when `want_lse == true`
};

struct BatchedPrefillSlotChunk {
  int slot_id = 0;
  std::span<const int32_t> tokens;
  std::span<const uint64_t> mm_hashes;
  bool compute_last_logits = false;
  bool need_host_logits = false;
};

struct BatchedPrefillSlotResult {
  int32_t argmax_token = 0;
  int32_t logit_row_index = -1;
  Top20Row top20{};
};

struct EngineStats {
  uint64_t prefill_tokens = 0;
  double prefill_ms = 0.0;
  uint64_t decode_steps = 0;
  uint64_t decode_tokens = 0;
  double decode_ms = 0.0;
  int pf_pinned_layers = 0;
  int unpacked_i8_layers = 0;
  int max_batch = 512;
  double last_step_cpu_ms = 0.0;
  double last_step_xwait_ms = 0.0;
};

struct SharedHeadView {
  const uint8_t* d_weight = nullptr;
  uint32_t type = 0;
  size_t row_bytes = 0;
  int n_vocab = 0;
  int n_embd = 0;
  bool fitq_sp = false;
  float scale2 = 1.0f;
};

struct MultimodalEmbedSpan {
  int token_offset = 0;             // Start index inside `prompt_tokens`
  int num_tokens = 0;               // Number of consecutive placeholder tokens to overwrite
  const float* embeds_f32 = nullptr; // Host [num_tokens, n_embd] FP32 embeddings (already perception-normed)
  int hidden_size = 0;              // Must match target `spec.n_embd` when > 0
  size_t num_elems = 0;             // Total elements in `embeds_f32` buffer (>= num_tokens * n_embd when > 0)
};

struct DecodeGraphKey {
  int M = 0;
  uint8_t has_slots_swa = 0;
  uint8_t has_slots_glob = 0;
  uint8_t has_tree_mask = 0;
  uint8_t last_token_logits_only = 0;
  uint8_t need_host_logits = 0;
  uint8_t want_top20 = 0;
  uint8_t want_lse = 0;
  uint8_t has_taps = 0;
  uint8_t vtq_gpu_embd = 0;
  uint8_t kv_split_bucket = 0;
  uint8_t skip_lm_head = 0;
  uint8_t has_vision_bidir = 0;
  bool operator==(const DecodeGraphKey& o) const = default;
};

inline bool can_use_full_vram_decode_graph(bool is_prefill_chunk,
                                           bool skip_lm_head,
                                           bool has_offload_slices,
                                           bool has_mm_spans,
                                           int M,
                                           bool has_step_meta_buffers) noexcept {
  return (!is_prefill_chunk) && (!skip_lm_head) && (!has_offload_slices) &&
         (!has_mm_spans) && (M >= 1 && M <= kMaxSpecWindow) && has_step_meta_buffers;
}

inline DecodeGraphKey make_decode_graph_key(int M,
                                            bool has_slots_swa,
                                            bool has_slots_glob,
                                            bool has_tree_mask,
                                            bool last_token_logits_only,
                                            bool need_host_logits,
                                            bool want_top20,
                                            bool has_taps,
                                            bool vtq_gpu_embd,
                                            uint8_t kv_split_bucket,
                                            bool skip_lm_head,
                                            bool has_vision_bidir,
                                            bool want_lse = false) noexcept {
  DecodeGraphKey key{};
  key.M = M;
  key.has_slots_swa = has_slots_swa ? 1 : 0;
  key.has_slots_glob = has_slots_glob ? 1 : 0;
  key.has_tree_mask = has_tree_mask ? 1 : 0;
  key.last_token_logits_only = last_token_logits_only ? 1 : 0;
  key.need_host_logits = need_host_logits ? 1 : 0;
  key.want_top20 = want_top20 ? 1 : 0;
  key.want_lse = want_lse ? 1 : 0;
  key.has_taps = has_taps ? 1 : 0;
  key.vtq_gpu_embd = vtq_gpu_embd ? 1 : 0;
  key.kv_split_bucket = kv_split_bucket;
  key.skip_lm_head = skip_lm_head ? 1 : 0;
  key.has_vision_bidir = has_vision_bidir ? 1 : 0;
  return key;
}

inline void validate_prefill_mm_spans(model::Family family,
                                      int n_embd,
                                      size_t prompt_len,
                                      size_t pf_chunk_cap,
                                      std::span<const MultimodalEmbedSpan> mm_spans) {
  for (const auto& sp : mm_spans) {
    if (sp.num_tokens <= 0) continue;
    if (!sp.embeds_f32) vx::fail("HybridDenseEngine::prefill: null multimodal embeds_f32 span");
    if (sp.hidden_size > 0 && sp.hidden_size != n_embd) {
      vx::fail("HybridDenseEngine::prefill: vision hidden_size {} != target n_embd {}",
               sp.hidden_size, n_embd);
    }
    const size_t need_elems = static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(n_embd);
    if (sp.num_elems > 0 && sp.num_elems < need_elems) {
      vx::fail("HybridDenseEngine::prefill: multimodal embeds buffer too small ({} < {})",
               sp.num_elems, need_elems);
    }
    if (sp.token_offset < 0 ||
        static_cast<size_t>(sp.token_offset) + static_cast<size_t>(sp.num_tokens) > prompt_len) {
      vx::fail("HybridDenseEngine::prefill: multimodal span [{}, {}) out of prompt bounds ({})",
               sp.token_offset, sp.token_offset + sp.num_tokens, prompt_len);
    }
    if (family == model::Family::Gemma4 && static_cast<size_t>(sp.num_tokens) > pf_chunk_cap) {
      vx::fail("HybridDenseEngine::prefill: Gemma 4 image span ({} tokens) exceeds max_batch ({}); "
               "increase BXD_MAX_BATCH or lower --vision-tokens to preserve bidirectional intra-image attention",
               sp.num_tokens, pf_chunk_cap);
    }
  }
}

inline size_t plan_prefill_chunk_size(model::Family family,
                                      size_t off,
                                      size_t total,
                                      int cur_seq_len,
                                      size_t pf_chunk_cap,
                                      bool l2_adaptive_pf_chunk,
                                      std::span<const MultimodalEmbedSpan> mm_spans) {
  if (off >= total || pf_chunk_cap == 0) return 0;
  size_t step_cap =
      (l2_adaptive_pf_chunk && cur_seq_len < 24576) ? std::min<size_t>(1024, pf_chunk_cap) : pf_chunk_cap;
  if (family == model::Family::Gemma4 && !mm_spans.empty()) {
    for (const auto& sp : mm_spans) {
      if (sp.num_tokens <= 0) continue;
      const size_t s_lo = static_cast<size_t>(sp.token_offset);
      const size_t s_hi = s_lo + static_cast<size_t>(sp.num_tokens);
      // When `off` starts inside/at a Gemma 4 image span (e.g. 1,089 tokens at `--vision-tokens 1120` on GB10),
      // temporarily expand `step_cap` up to the allocated `pf_chunk_cap` so the entire image block stays in one chunk.
      if (s_lo <= off && s_hi > off) {
        step_cap = pf_chunk_cap;
        break;
      }
    }
  }
  size_t chunk_sz = std::min<size_t>(step_cap, total - off);
  if (family == model::Family::Gemma4 && !mm_spans.empty()) {
    bool trimmed = true;
    while (trimmed) {
      trimmed = false;
      const size_t c_end = off + chunk_sz;
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0) continue;
        const size_t s_lo = static_cast<size_t>(sp.token_offset);
        const size_t s_hi = s_lo + static_cast<size_t>(sp.num_tokens);
        // Never split a contiguous Gemma 4 vision block across two prefill chunks.
        if (s_lo > off && s_lo < c_end && s_hi > c_end) {
          chunk_sz = s_lo - off;
          trimmed = true;
        }
      }
    }
  }
  return chunk_sz;
}

// Moves a proposed prefix/snapshot boundary `pos` downward (aligned to `align_step`, e.g. 1 or `kKvPageTokens`)
// until `pos` does NOT strictly split ANY Gemma 4 bidirectional vision span `[token_offset, token_offset + num_tokens)`.
// Iterates to a fixed point so snapping past image `k` can never land inside an earlier image `j < k`.
inline int clamp_gemma4_boundary_outside_mm_spans(model::Family family,
                                                  int pos,
                                                  int align_step,
                                                  std::span<const MultimodalEmbedSpan> mm_spans) {
  if (pos <= 0) return 0;
  const int step = std::max(1, align_step);
  int cur = (pos / step) * step;
  if (family != model::Family::Gemma4 || mm_spans.empty()) return std::max(0, cur);
  bool moved = true;
  while (moved && cur > 0) {
    moved = false;
    for (const auto& sp : mm_spans) {
      if (sp.num_tokens <= 0) continue;
      const int lo = sp.token_offset;
      const int hi = sp.token_offset + sp.num_tokens;
      if (lo < cur && cur < hi) {
        const int next = (lo / step) * step;
        cur = (next < cur) ? next : 0;
        moved = true;
        break;
      }
    }
  }
  return std::max(0, cur);
}

using PrefillTapCallback = std::function<void(const uint16_t* d_taps_bf16, int start_pos, int num_tokens)>;

class HybridDenseEngine {
 public:
  HybridDenseEngine(const ref::RawDenseWeights& weights,
                    const plan::SplitPlan& split_plan,
                    const EngineConfig& cfg = {});
  ~HybridDenseEngine();
  HybridDenseEngine(const HybridDenseEngine&) = delete;
  HybridDenseEngine& operator=(const HybridDenseEngine&) = delete;

  void reset_kv();
  void truncate_kv(int new_seq_len);
  bool can_reuse_kv_prefix(int prefix_len) const;
  int seq_len() const;
  int device() const;
  bool uses_int8_kv() const;
  vx::KvMode kv_mode() const;
  int max_slots() const;
  int max_batched_spec_rows() const;
  int max_per_slot_prefill_chunk() const;
  bool supports_gpu_specinfer() const;
  bool uses_paged_kv() const;
  bool is_tp2() const;
  bool is_pipeline_parallel() const;
  int num_devices() const;
  DualRankExecutor* tp2_executor() const;
  const KvPagePool* kv_pool() const;
  KvPoolStats kv_pool_stats() const;
  const model::DenseModelSpec& spec() const;
  const plan::SplitPlan& split_plan() const;
  const EngineStats& stats() const;

  // Chunked prefill of `prompt_tokens[0 .. N-1]`. Leaves KV cache committed for all `N` tokens and returns
  // greedy next token (and optionally copies final token's `[n_vocab]` logits to `last_logits_out` if non-null).
  // Optional `mm_spans` inject pre-encoded multimodal embeddings directly into `inputs_embeds` after text embedding.
  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out = nullptr,
                  std::span<const MultimodalEmbedSpan> mm_spans = {},
                  Top20Row* last_top20_out = nullptr,
                  bool want_lse = false);

  // Multi-Slot Paged KV + Radix CoW Shared-Prefix Operations (`slot_id in [0, max_slots())`):
  void release_slot(int slot_id);
  void truncate_slot(int slot_id, int new_seq_len);
  int slot_seq_len(int slot_id) const;
  bool fork_slot(int src_slot, int dst_slot);
  void cache_slot_swa_snapshot(int slot_id);
  KvPrefixMatch match_and_bind_slot_prefix(int slot_id,
                                           std::span<const int32_t> prompt_tokens,
                                           std::span<const uint64_t> pos_mm_hashes = {},
                                           int max_match_cap = -1);

  int32_t prefill_slot_chunk(int slot_id,
                             std::span<const int32_t> chunk_tokens,
                             bool compute_last_logits,
                             float* last_logits_out = nullptr,
                             Top20Row* last_top20_out = nullptr,
                             bool want_lse = false,
                             std::span<const MultimodalEmbedSpan> chunk_mm_spans = {},
                             std::span<const uint64_t> chunk_mm_hashes = {});

  bool can_batched_prefill_slots() const;
  void prefill_batched_slot_chunks(std::span<const BatchedPrefillSlotChunk> chunks,
                                   BatchedPrefillSlotResult* results_out,
                                   float* packed_last_logits_out = nullptr,
                                   bool want_top20 = false,
                                   bool want_lse = false,
                                   int* chunk_row_offsets_out = nullptr);

  int32_t prefill_slot(int slot_id,
                       std::span<const int32_t> prompt_tokens,
                       float* last_logits_out = nullptr,
                       std::span<const MultimodalEmbedSpan> mm_spans = {},
                       Top20Row* last_top20_out = nullptr,
                       bool want_lse = false);

  // Single-token decode step (`M = 1`): commits `token_id` at `seq_len()`, returns greedy argmax next token,
  // and optionally copies `[n_vocab]` logits to `logits_out`.
  int32_t decode_one(int32_t token_id, float* logits_out = nullptr);

  // Speculative Tree Window Verification (`M = 1..32`):
  // When `top20_out != nullptr`, computes exact GPU Top-20 `(val, id)` (+ optional `lse`) per node.
  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out = nullptr,
                     Top20Row* top20_out = nullptr,
                     bool want_lse = false);

  // Commits the accepted chain `accepted_nodes[0 .. K-1]` from the most recent `evaluate_tree()` call into canonical KV slots.
  void commit_tree_path(std::span<const int32_t> accepted_nodes);

  // 1-Pass Multi-Slot Continuous-Batched Speculative Tree Verification (`sum M_b <= max_batched_spec_rows()` across `B = 1..16` slots in ONE weight read!):
  void evaluate_batched_trees(std::span<const BatchedSlotTree> slot_trees,
                              int32_t* argmax_out,
                              float* logits_out = nullptr,
                              Top20Row* top20_out = nullptr,
                              bool want_lse = false);

  // 100% GPU-Resident Lossless SpecInfer Multi-Branch Tree Rejection Sampler (`T > 0`, 0 full-vocab D2H copy):
  bool verify_specinfer_trees_gpu(std::span<const GpuSpecInferSlotReq> reqs,
                                  std::span<const int32_t> sparse_ids,
                                  std::span<const float> sparse_probs,
                                  GpuSpecInferSlotOut* out);

  bool commit_batched_trees(std::span<const BatchedSlotCommit> commits);

  // Extracts last-token or mean-pooled post-`output_norm` hidden state embedding (`[n_embd]` FP32, optionally L2-normalized).
  std::vector<float> extract_embeddings(std::span<const int32_t> tokens,
                                        EmbeddingPoolMode pool_mode = EmbeddingPoolMode::LastToken,
                                        bool l2_normalize = true,
                                        int slot_id = 0);

  // Configures 0-indexed target layer exit taps (e.g. `{1, 12, 23, 35, 46, 57}` for Gemma 4 31B DFlash).
  // When `min_prefill_tap_pos > 0`, prefill chunks strictly before `min_prefill_tap_pos` skip tap packing & sync.
  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk = {},
                             int min_prefill_tap_pos = 0);

  // Device pointer to `[M, num_taps * n_embd]` BF16 (`uint16_t`) concatenated hidden states from the last step.
  const uint16_t* tap_buffer_bf16() const;
  const uint16_t* tap_buffer_bf16_rank(int rank) const;
  int tap_concat_dim() const;

  // Read-only VRAM LM head & zero-copy GPU token embedding views + raw host token embedding helper for DFlash sharing.
  SharedHeadView shared_output_head() const;
  SharedHeadView shared_output_head_shard(int rank) const;
  SharedHeadView shared_token_embedding() const;
  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const;

 private:
  struct Impl;
  struct Tp2Impl;
  struct PpImpl;
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<Tp2Impl> tp2_;
  std::unique_ptr<PpImpl> pp_;
};

}  // namespace axd::engine
