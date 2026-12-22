#include "spec/batch_scheduler.h"

#include <algorithm>
#include <utility>

namespace axd::spec {

ContinuousBatchSchedulerCore::ContinuousBatchSchedulerCore(const BatchSchedulerConfig& cfg) {
  reset(cfg);
}

void ContinuousBatchSchedulerCore::reset(const BatchSchedulerConfig& cfg) {
  cfg_ = cfg;
  cfg_.max_slots = std::clamp(cfg_.max_slots, 1, dflash2::kMaxBatchReqs);
  cfg_.max_context = std::max(engine::kKvPageSize, cfg_.max_context);
  kv_pool_.init(cfg_.max_slots, cfg_.max_context, cfg_.total_phys_blocks,
                cfg_.n_global_layers, cfg_.collapse_2d_bt);
  adaptive_k_.configure(cfg_.adaptive_k);
  graph_buckets_ = build_vram_aware_graph_buckets(
      cfg_.max_graph_rows, cfg_.max_slots, cfg_.free_vram_bytes,
      /*pow2_above_16=*/false, /*include_r3=*/false, /*include_r5=*/true);

  slots_.assign(static_cast<size_t>(cfg_.max_slots), SlotEntry{});
  for (int i = 0; i < cfg_.max_slots; ++i) {
    slots_[static_cast<size_t>(i)].slot_id = i;
  }
  queue_.clear();
  admitted_total_ = 0;
  completed_total_ = 0;
  prefix_reused_tokens_ = 0;
  cohort_dispatches_ = 0;
  split_cohort_steps_ = 0;
}

uint64_t ContinuousBatchSchedulerCore::enqueue(BatchSlotRequest req) {
  if (req.request_id == 0) req.request_id = next_req_id_++;
  const uint64_t id = req.request_id;
  queue_.push_back(std::move(req));
  return id;
}

int ContinuousBatchSchedulerCore::admit_pending() {
  int admitted = 0;
  while (!queue_.empty()) {
    int free_sid = -1;
    for (int i = 0; i < cfg_.max_slots; ++i) {
      if (!slots_[static_cast<size_t>(i)].active) {
        free_sid = i;
        break;
      }
    }
    if (free_sid < 0) break;

    BatchSlotRequest req = std::move(queue_.front());
    std::vector<int32_t> matched_pages;
    int reused = 0;
    if (req.allow_prefix_cache && !req.prompt_tokens.empty()) {
      reused = kv_pool_.match_shared_prefix(req.prompt_tokens, req.block_mm_tags, matched_pages);
    }
    const int prompt_len = static_cast<int>(req.prompt_tokens.size());
    const int rem_prompt = std::max(0, prompt_len - reused);
    const int need_new_blocks = (rem_prompt + engine::kKvPageSize - 1) / engine::kKvPageSize;
    if (kv_pool_.available_blocks() < need_new_blocks) {
      queue_.front() = std::move(req);
      break;
    }

    queue_.pop_front();
    auto& st = slots_[static_cast<size_t>(free_sid)];
    st = SlotEntry{};
    st.slot_id = free_sid;
    st.active = true;
    st.reused_prefix = reused;
    st.seq_len = prompt_len;
    if (!matched_pages.empty()) {
      kv_pool_.attach_prefix_blocks(free_sid, matched_pages,
                                    std::span<const int32_t>(req.prompt_tokens).subspan(0, static_cast<size_t>(reused)),
                                    req.block_mm_tags);
    } else {
      kv_pool_.release_slot(free_sid);
    }
    std::vector<std::pair<int32_t, int32_t>> cow_copies;
    if (rem_prompt > 0) {
      kv_pool_.prepare_write_range(free_sid, reused, rem_prompt, cow_copies);
      kv_pool_.commit_tokens(free_sid, reused,
                             std::span<const int32_t>(req.prompt_tokens).subspan(static_cast<size_t>(reused)),
                             req.block_mm_tags);
    }

    adaptive_k_.reset_slot(free_sid);
    adaptive_k_.note_slot_context(free_sid, req.prose_hint, req.has_grammar);
    st.req = std::move(req);
    ++admitted;
    ++admitted_total_;
    prefix_reused_tokens_ += static_cast<uint64_t>(reused);
  }
  return admitted;
}

int ContinuousBatchSchedulerCore::select_graph_bucket(int total_rows) const noexcept {
  if (total_rows <= 0) return 0;
  for (int b : graph_buckets_) {
    if (b >= total_rows) return b;
  }
  return graph_buckets_.empty() ? total_rows : std::max(total_rows, graph_buckets_.back());
}

std::vector<BatchStepCohortPlan> ContinuousBatchSchedulerCore::plan_decode_cohorts() {
  std::vector<SlotDraftBudget> budgets;
  budgets.reserve(static_cast<size_t>(cfg_.max_slots));
  for (const auto& st : slots_) {
    if (!st.active) continue;
    const int rem_gen = std::max(1, st.req.max_new_tokens - st.generated);
    const int rem_ctx = std::max(1, cfg_.max_context - st.seq_len);
    const int want_b = adaptive_k_.target_B(st.slot_id, st.req.prose_hint, st.req.has_grammar);
    const int eff_b = std::clamp(std::min({want_b, st.req.window_size, rem_gen, rem_ctx}), 2, 16);
    budgets.push_back(SlotDraftBudget{st.slot_id, eff_b});
  }
  if (budgets.empty()) return {};

  const auto cohorts = partition_mixed_k_cohorts(budgets, cfg_.enable_mixed_k_cohorts, cfg_.min_cohort_spread);
  if (cohorts.size() > 1) ++split_cohort_steps_;

  std::vector<BatchStepCohortPlan> plans;
  plans.reserve(cohorts.size());
  for (const auto& c : cohorts) {
    BatchStepCohortPlan p{};
    p.block_b = c.block_b;
    int total_rows = 0;
    for (int sid : c.slot_indices) {
      const auto& st = slots_[static_cast<size_t>(sid)];
      const int rem_gen = std::max(1, st.req.max_new_tokens - st.generated);
      const int rem_ctx = std::max(1, cfg_.max_context - st.seq_len);
      const int vsz = std::min({c.block_b, st.req.window_size, rem_gen, rem_ctx});
      p.slot_ids.push_back(sid);
      p.verify_sizes.push_back(vsz);
      adaptive_k_.note_draft_emitted(sid, std::max(0, vsz - 1), vsz);
      total_rows += vsz;
    }
    p.graph_bucket_r = select_graph_bucket(total_rows);
    plans.push_back(std::move(p));
    ++cohort_dispatches_;
  }
  return plans;
}

void ContinuousBatchSchedulerCore::commit_slot_step(int slot_id,
                                                    std::span<const int32_t> newly_committed_tokens,
                                                    int accepted_tokens,
                                                    bool prose_now,
                                                    bool hit_stop) {
  if (slot_id < 0 || slot_id >= cfg_.max_slots) return;
  auto& st = slots_[static_cast<size_t>(slot_id)];
  if (!st.active) return;

  if (!newly_committed_tokens.empty()) {
    std::vector<std::pair<int32_t, int32_t>> cow_copies;
    kv_pool_.prepare_write_range(slot_id, st.seq_len, static_cast<int>(newly_committed_tokens.size()), cow_copies);
    kv_pool_.commit_tokens(slot_id, st.seq_len, newly_committed_tokens);
    st.seq_len += static_cast<int>(newly_committed_tokens.size());
  }
  const int acc = std::max(1, accepted_tokens);
  st.generated += acc;
  st.req.prose_hint = prose_now;
  (void)adaptive_k_.observe_commit(slot_id, acc, prose_now, st.req.has_grammar);

  if (hit_stop || st.generated >= st.req.max_new_tokens || st.seq_len >= cfg_.max_context) {
    release_slot(slot_id);
    ++completed_total_;
  }
}

void ContinuousBatchSchedulerCore::release_slot(int slot_id) {
  if (slot_id < 0 || slot_id >= cfg_.max_slots) return;
  auto& st = slots_[static_cast<size_t>(slot_id)];
  if (st.active) {
    kv_pool_.release_slot(slot_id);
    adaptive_k_.reset_slot(slot_id);
    st = SlotEntry{};
    st.slot_id = slot_id;
  }
}

BatchSchedulerStats ContinuousBatchSchedulerCore::stats() const {
  BatchSchedulerStats s{};
  s.max_slots = cfg_.max_slots;
  s.queued_requests = static_cast<int>(queue_.size());
  s.admitted_total = admitted_total_;
  s.completed_total = completed_total_;
  s.prefix_reused_tokens = prefix_reused_tokens_;
  s.cohort_dispatches = cohort_dispatches_;
  s.split_cohort_steps = split_cohort_steps_;
  for (const auto& st : slots_) {
    if (st.active) ++s.active_slots;
  }
  s.kv_stats = kv_pool_.stats();
  return s;
}

}  // namespace axd::spec
