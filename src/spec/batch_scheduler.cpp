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
  rejected_total_ = 0;
  prefix_reused_tokens_ = 0;
  cohort_dispatches_ = 0;
  split_cohort_steps_ = 0;
}

uint64_t ContinuousBatchSchedulerCore::enqueue(BatchSlotRequest req) {
  const int prompt_len = static_cast<int>(req.prompt_tokens.size());
  const int need_prompt_blocks = (prompt_len + engine::kKvPageSize - 1) / engine::kKvPageSize;
  const int cand_decode_reserve =
      (req.max_new_tokens > 0 && prompt_len < cfg_.max_context && (prompt_len % engine::kKvPageSize) == 0) ? 1 : 0;
  if (prompt_len <= 0 || prompt_len > cfg_.max_context ||
      need_prompt_blocks + cand_decode_reserve > kv_pool_.total_phys_blocks()) {
    ++rejected_total_;
    return 0;
  }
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
    const int prompt_len = static_cast<int>(req.prompt_tokens.size());
    const int full_prompt_blocks = (prompt_len + engine::kKvPageSize - 1) / engine::kKvPageSize;
    const int cand_decode_reserve =
        (req.max_new_tokens > 0 && prompt_len < cfg_.max_context && (prompt_len % engine::kKvPageSize) == 0) ? 1 : 0;
    if (prompt_len <= 0 || prompt_len > cfg_.max_context ||
        full_prompt_blocks + cand_decode_reserve > kv_pool_.total_phys_blocks()) {
      queue_.pop_front();
      ++rejected_total_;
      continue;
    }

    std::vector<int32_t> matched_pages;
    int reused = 0;
    if (req.allow_prefix_cache && !req.prompt_tokens.empty()) {
      reused = kv_pool_.match_shared_prefix(req.prompt_tokens, req.block_mm_tags, matched_pages);
    }

    // Deduct unique refcount==0 cached prefix pages that attaching `matched_pages` will pin (P1-9).
    int pinned_from_cache = 0;
    if (!matched_pages.empty()) {
      std::vector<int32_t> uniq_matched(matched_pages.begin(), matched_pages.end());
      std::sort(uniq_matched.begin(), uniq_matched.end());
      uniq_matched.erase(std::unique(uniq_matched.begin(), uniq_matched.end()), uniq_matched.end());
      for (int32_t pb : uniq_matched) {
        if (kv_pool_.page_refcount(pb) == 0) ++pinned_from_cache;
      }
    }

    // Reserve decode write pages for already-active slots + incoming candidate so admission cannot deadlock (P1-10).
    int active_count = 0;
    int active_decode_reserve = 0;
    for (const auto& s : slots_) {
      if (!s.active) continue;
      ++active_count;
      if (s.generated < s.req.max_new_tokens && s.seq_len < cfg_.max_context) {
        const int want_b = adaptive_k_.target_B(s.slot_id, s.req.prose_hint, s.req.has_grammar);
        const int step_w = std::clamp(
            std::min({want_b, std::max(1, s.req.window_size), s.req.max_new_tokens - s.generated,
                      cfg_.max_context - s.seq_len}),
            1, 16);
        active_decode_reserve += kv_pool_.additional_blocks_needed_for_write(s.slot_id, s.seq_len, step_w);
      }
    }

    int eff_cand_decode_reserve = cand_decode_reserve;
    if (active_count > 0 && req.max_new_tokens > 0 && prompt_len < cfg_.max_context) {
      const int cand_step_w = std::clamp(
          std::min({cfg_.adaptive_k.max_block_size, std::max(1, req.window_size), req.max_new_tokens,
                    cfg_.max_context - prompt_len}),
          1, 16);
      eff_cand_decode_reserve =
          std::max(cand_decode_reserve,
                   (prompt_len + cand_step_w + engine::kKvPageSize - 1) / engine::kKvPageSize - full_prompt_blocks);
    }

    const int rem_prompt = std::max(0, prompt_len - reused);
    const int need_new_blocks = (rem_prompt + engine::kKvPageSize - 1) / engine::kKvPageSize;
    const int avail_after_pin = kv_pool_.available_blocks() - pinned_from_cache;
    if (avail_after_pin < active_decode_reserve + need_new_blocks + eff_cand_decode_reserve) {
      queue_.front() = std::move(req);
      break;
    }

    // Atomically attach prefix + allocate prompt blocks BEFORE popping from queue or activating slot.
    try {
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
    } catch (...) {
      kv_pool_.release_slot(free_sid);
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
  return 0;  // Exceeds largest registered graph bucket -> explicit eager fallback (never emit unregistered bucket)
}

std::vector<BatchStepCohortPlan> ContinuousBatchSchedulerCore::plan_decode_cohorts() {
  std::vector<SlotDraftBudget> budgets;
  budgets.reserve(static_cast<size_t>(cfg_.max_slots));
  for (int sid = 0; sid < cfg_.max_slots; ++sid) {
    auto& st = slots_[static_cast<size_t>(sid)];
    if (!st.active) continue;
    const int rem_gen = st.req.max_new_tokens - st.generated;
    const int rem_ctx = cfg_.max_context - st.seq_len;
    if (rem_gen <= 0 || rem_ctx <= 0) {
      release_slot(sid);
      ++completed_total_;
      continue;
    }
    const int want_b = adaptive_k_.target_B(st.slot_id, st.req.prose_hint, st.req.has_grammar);
    const int eff_b = std::clamp(std::min({want_b, std::max(1, st.req.window_size), rem_gen, rem_ctx}), 1, 16);
    budgets.push_back(SlotDraftBudget{st.slot_id, eff_b});
  }
  if (budgets.empty()) return {};

  const auto cohorts = partition_mixed_k_cohorts(budgets, cfg_.enable_mixed_k_cohorts, cfg_.min_cohort_spread);
  int max_cohort_rows = (cfg_.max_graph_rows > 0) ? cfg_.max_graph_rows : 128;
  if (!graph_buckets_.empty()) {
    max_cohort_rows = std::min(max_cohort_rows, graph_buckets_.back());
  }
  max_cohort_rows = std::max(1, max_cohort_rows);

  std::vector<BatchStepCohortPlan> plans;
  plans.reserve(cohorts.size());
  for (const auto& c : cohorts) {
    BatchStepCohortPlan cur{};
    cur.block_b = c.block_b;
    int sub_rows = 0;

    auto flush_cur = [&]() {
      if (cur.slot_ids.empty()) return;
      cur.graph_bucket_r = select_graph_bucket(sub_rows);
      cur.use_cuda_graph = (cur.graph_bucket_r > 0);
      plans.push_back(std::move(cur));
      ++cohort_dispatches_;
      cur = BatchStepCohortPlan{};
      cur.block_b = c.block_b;
      sub_rows = 0;
    };

    for (int sid : c.slot_indices) {
      const auto& st = slots_[static_cast<size_t>(sid)];
      const int rem_gen = st.req.max_new_tokens - st.generated;
      const int rem_ctx = cfg_.max_context - st.seq_len;
      const int vsz = std::clamp(std::min({c.block_b, std::max(1, st.req.window_size), rem_gen, rem_ctx}), 1, 16);
      if (!cur.slot_ids.empty() && sub_rows + vsz > max_cohort_rows) {
        flush_cur();
      }
      cur.slot_ids.push_back(sid);
      cur.verify_sizes.push_back(vsz);
      adaptive_k_.note_draft_emitted(sid, std::max(0, vsz - 1), vsz);
      sub_rows += vsz;
    }
    flush_cur();
  }
  if (plans.size() > 1) ++split_cohort_steps_;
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
  s.rejected_total = rejected_total_;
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
