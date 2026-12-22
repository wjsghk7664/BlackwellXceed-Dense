#pragma once
// Dynamic Paged KV Block Pool with RefCounted Hash-Chained Prefix-Block Sharing (`kKvPageSize = 16`),
// Per-Slot Active `[dirty_lo, dirty_hi)` Incremental Block-Table Diff, Zero-Copy COW Radix Prefix Pages,
// and 2D Collapsed Block-Table Layout (Wave 3B Pillar 3B & 5D).
//
// Design:
//   - Physical KV memory for Global attention layers is partitioned into fixed-size pages of 16 tokens
//     (`total_phys_blocks`, dynamically shared across all concurrent slots `[0, num_slots)`).
//   - Each finalized full 16-token block carries a deterministic chained 64-bit FNV-1a hash
//     `H(prev_block_hash, tokens[0..15], mm_tag)`.
//   - Identical prompt prefixes across concurrent or sequential requests share the EXACT same physical
//     VRAM blocks (`ref_count > 1`) with zero memory duplication and zero redundant prefill compute.
//   - Trailing partial blocks (`len % 16 != 0`) are always privately owned (`ref_count == 1`); mutating
//     a shared/finalized block automatically triggers Copy-on-Write (`ensure_writable_block` /
//     `ensure_writable_page` with exception-safe rollback).
//   - Active per-slot `[dirty_lo, dirty_hi)` tracking cuts H2D page-table updates from full-table copies
//     down to the exact touched page range (e.g. 4-64 bytes instead of 80-96 KB!).
//   - 2D collapsed block_table (`[num_slots][max_blocks_per_slot]`) shares one page table across all
//     Global attention layers (10x-13x smaller BT VRAM and higher L1/L2 cache hit rate).
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/error.h"

namespace axd::engine {

inline constexpr int kKvPageSize = 16;
inline constexpr int kKvPageShift = 4;
inline constexpr int kKvPageMask = kKvPageSize - 1;

struct SlotDirtyRange {
  int lo = 0;  // Inclusive logical block index
  int hi = 0;  // Exclusive logical block index

  bool empty() const noexcept { return lo >= hi; }
  int count() const noexcept { return (hi > lo) ? (hi - lo) : 0; }
};

struct KvPoolStats {
  int block_size = kKvPageSize;
  int total_blocks = 0;
  int allocated_blocks = 0;    // Blocks with ref_count > 0
  int shared_blocks = 0;       // Blocks with ref_count > 1 (actively shared by multiple slots!)
  int cached_free_blocks = 0;  // Blocks with ref_count == 0 && finalized (warm prefix cache!)
  int total_token_capacity = 0;
  int active_tokens = 0;
  uint64_t prefix_hit_blocks = 0;
  uint64_t prefix_miss_blocks = 0;
};

class PagedKvPool {
 public:
  PagedKvPool() = default;

  void init(int num_slots, int max_context, int total_phys_blocks,
            int n_global_layers = 1, bool collapse_2d = true) {
    num_slots_ = std::max(1, num_slots);
    max_context_ = std::max(kKvPageSize, max_context);
    max_blocks_per_slot_ = (max_context_ + kKvPageSize - 1) / kKvPageSize;
    total_phys_blocks_ = std::max(max_blocks_per_slot_, total_phys_blocks);
    n_global_layers_ = std::max(1, n_global_layers);
    collapse_2d_ = collapse_2d;

    blocks_.assign(static_cast<size_t>(total_phys_blocks_), PhysBlock{});
    free_unhashed_.clear();
    free_unhashed_.reserve(static_cast<size_t>(total_phys_blocks_));
    for (int b = total_phys_blocks_ - 1; b >= 0; --b) {
      free_unhashed_.push_back(b);
    }
    hash_to_block_.clear();
    slot_blocks_.assign(static_cast<size_t>(num_slots_), {});
    slot_seq_len_.assign(static_cast<size_t>(num_slots_), 0);
    slot_tokens_.assign(static_cast<size_t>(num_slots_), {});
    slot_first_unhashed_pos_.assign(static_cast<size_t>(num_slots_), std::numeric_limits<int>::max());
    slot_mm_tags_.assign(static_cast<size_t>(num_slots_), {});
    slot_dirty_.assign(static_cast<size_t>(num_slots_), SlotDirtyRange{0, 0});
    lru_clock_ = 1;
    prefix_hit_blocks_ = 0;
    prefix_miss_blocks_ = 0;
  }

  void configure_bt_layout(int n_global_layers, bool collapse_2d = true) noexcept {
    n_global_layers_ = std::max(1, n_global_layers);
    collapse_2d_ = collapse_2d;
  }

  bool initialized() const { return total_phys_blocks_ > 0; }
  int num_slots() const { return num_slots_; }
  int max_context() const { return max_context_; }
  int max_blocks_per_slot() const { return max_blocks_per_slot_; }
  int total_phys_blocks() const { return total_phys_blocks_; }
  bool bt_is_collapsed_2d() const noexcept { return collapse_2d_; }
  int bt_layers_stored() const noexcept { return collapse_2d_ ? 1 : n_global_layers_; }
  size_t bt_total_elems() const noexcept {
    return static_cast<size_t>(num_slots_) *
           static_cast<size_t>(bt_layers_stored()) *
           static_cast<size_t>(max_blocks_per_slot_);
  }

  // Verifies that every slot's physical block table satisfies the 2D uniform-across-layers invariant
  // (every logical block maps to a valid physical page with positive refcount).
  bool collapse_2d_invariant_ok() const noexcept {
    if (num_slots_ <= 0 || max_blocks_per_slot_ <= 0) return true;
    for (int s = 0; s < num_slots_; ++s) {
      const auto& sb = slot_blocks_[static_cast<size_t>(s)];
      if (static_cast<int>(sb.size()) > max_blocks_per_slot_) return false;
      for (int32_t pb : sb) {
        if (pb < 0 || pb >= total_phys_blocks_) return false;
        if (blocks_[static_cast<size_t>(pb)].ref_count <= 0) return false;
      }
    }
    return true;
  }

  // Per-slot active `[dirty_lo, dirty_hi)` incremental page-table diff queries.
  SlotDirtyRange slot_dirty_range(int slot_id) const {
    check_slot(slot_id);
    return slot_dirty_[static_cast<size_t>(slot_id)];
  }

  bool has_dirty_pages() const noexcept {
    for (const auto& dr : slot_dirty_) {
      if (!dr.empty()) return true;
    }
    return false;
  }

  void clear_dirty_slot(int slot_id) {
    check_slot(slot_id);
    slot_dirty_[static_cast<size_t>(slot_id)] = SlotDirtyRange{0, 0};
  }

  void clear_all_dirty() noexcept {
    for (auto& dr : slot_dirty_) dr = SlotDirtyRange{0, 0};
  }

  static uint64_t hash_block(uint64_t prev_hash, std::span<const int32_t> toks16, uint64_t mm_tag = 0) {
    uint64_t h = (prev_hash == 0) ? 14695981039346656037ull : (prev_hash ^ 0x9E3779B97F4A7C15ull);
    for (int32_t t : toks16) {
      uint64_t u = static_cast<uint64_t>(static_cast<uint32_t>(t));
      h ^= (u & 0xFFu); h *= 1099511628211ull;
      h ^= ((u >> 8) & 0xFFu); h *= 1099511628211ull;
      h ^= ((u >> 16) & 0xFFu); h *= 1099511628211ull;
      h ^= ((u >> 24) & 0xFFu); h *= 1099511628211ull;
    }
    if (mm_tag != 0) {
      h ^= mm_tag;
      h *= 1099511628211ull;
    }
    return (h == 0) ? 1ull : h;
  }

  // Computes per-16-token-block multimodal tag array from token offsets/hashes so vision prompts never alias.
  static std::vector<uint64_t> build_block_mm_tags(size_t prompt_len,
                                                   std::span<const uint64_t> img_hashes,
                                                   std::span<const std::pair<int, int>> span_ranges) {
    const size_t n_blk = (prompt_len + kKvPageSize - 1) / kKvPageSize;
    std::vector<uint64_t> tags(n_blk, 0ull);
    for (size_t i = 0; i < img_hashes.size() && i < span_ranges.size(); ++i) {
      const int lo = std::max(0, span_ranges[i].first);
      const int hi = std::min(static_cast<int>(prompt_len), span_ranges[i].first + span_ranges[i].second);
      if (lo >= hi) continue;
      const size_t b0 = static_cast<size_t>(lo >> kKvPageShift);
      const size_t b1 = static_cast<size_t>((hi - 1) >> kKvPageShift);
      for (size_t b = b0; b <= b1 && b < n_blk; ++b) {
        tags[b] ^= (img_hashes[i] + 0x9E3779B97F4A7C15ull * (b - b0 + 1));
      }
    }
    return tags;
  }

  // Finds the longest chain of finalized full 16-token blocks already resident in the physical pool.
  // Always leaves at least 1 token of `prompt_ids` un-matched so prefill produces the first next-token logits.
  int match_shared_prefix(std::span<const int32_t> prompt_ids,
                          std::span<const uint64_t> block_mm_tags,
                          std::vector<int32_t>& matched_phys_blocks) {
    matched_phys_blocks.clear();
    if (prompt_ids.size() <= kKvPageSize) return 0;
    const size_t max_full_blocks = (prompt_ids.size() - 1) / kKvPageSize;
    uint64_t prev_h = 0;
    for (size_t lb = 0; lb < max_full_blocks; ++lb) {
      const uint64_t tag = (lb < block_mm_tags.size()) ? block_mm_tags[lb] : 0ull;
      const uint64_t h = hash_block(prev_h, prompt_ids.subspan(lb * kKvPageSize, kKvPageSize), tag);
      auto it = hash_to_block_.find(h);
      if (it == hash_to_block_.end()) {
        ++prefix_miss_blocks_;
        break;
      }
      const int32_t pb = it->second;
      if (pb < 0 || pb >= total_phys_blocks_ || !blocks_[static_cast<size_t>(pb)].finalized ||
          blocks_[static_cast<size_t>(pb)].content_hash != h) {
        ++prefix_miss_blocks_;
        break;
      }
      matched_phys_blocks.push_back(pb);
      ++prefix_hit_blocks_;
      prev_h = h;
    }
    return static_cast<int>(matched_phys_blocks.size()) * kKvPageSize;
  }

  // Retain/release explicit Radix Prefix Cache references on physical pages.
  void retain_pages(std::span<const int32_t> phys_pages) {
    for (int32_t pb : phys_pages) {
      if (pb < 0 || pb >= total_phys_blocks_) {
        vx::fail("PagedKvPool::retain_pages: invalid block {}", pb);
      }
      auto& blk = blocks_[static_cast<size_t>(pb)];
      blk.ref_count += 1;
      blk.lru_stamp = ++lru_clock_;
    }
  }

  void release_pages(std::span<const int32_t> phys_pages) {
    for (int32_t pb : phys_pages) {
      dec_ref(pb);
    }
  }

  int page_refcount(int32_t pb) const noexcept {
    if (pb < 0 || pb >= total_phys_blocks_) return 0;
    return blocks_[static_cast<size_t>(pb)].ref_count;
  }

  int unique_live_page_count() const noexcept {
    int n = 0;
    for (const auto& b : blocks_) {
      if (b.ref_count > 0) ++n;
    }
    return n;
  }

  std::vector<int32_t> get_slot_pages(int slot_id, int count = -1) const {
    check_slot(slot_id);
    const auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    const size_t n = (count < 0) ? sb.size() : std::min<size_t>(sb.size(), static_cast<size_t>(count));
    return std::vector<int32_t>(sb.begin(), sb.begin() + static_cast<std::ptrdiff_t>(n));
  }

  bool is_valid_block_id(int32_t pb) const noexcept {
    return pb >= 0 && pb < total_phys_blocks_;
  }

  // Zero-Copy COW Radix Prefix Page attachment:
  //   - Validates incoming pages, ownership (`finalized || ref_count > 0`), parent-hash chain, and mm_tags first.
  //   - Unsealed live page is allowed ONLY as the final partial page (`((n_pages - 1) * 16, n_pages * 16)`).
  //   - Acquires new refcounts BEFORE releasing `slot_id`'s previous pages (self-reattach safe; never
  //     leaves an in-use page on `free_unhashed_`).
  //   - Restores `slot_tokens_` AND `slot_mm_tags_` from `PhysBlock::mm_tag` so subsequent `truncate` / COW /
  //     `commit_tokens()` never lose multimodal isolation or seal broken chains.
  void attach_shared_prefix_pages(int slot_id,
                                  std::span<const int32_t> phys_pages,
                                  std::span<const int32_t> prefix_tokens = {},
                                  std::span<const uint64_t> block_mm_tags = {}) {
    check_slot(slot_id);
    if (static_cast<int>(phys_pages.size()) > max_blocks_per_slot_) {
      vx::fail("PagedKvPool::attach_shared_prefix_pages: {} pages exceed max_blocks_per_slot {}",
               phys_pages.size(), max_blocks_per_slot_);
    }

    const size_t n_pages = phys_pages.size();
    std::vector<int32_t> new_tokens;
    std::vector<uint64_t> new_mm_tags;
    new_tokens.reserve(prefix_tokens.empty() ? (n_pages * kKvPageSize) : prefix_tokens.size());
    new_mm_tags.reserve(n_pages);
    uint64_t prev_h = 0;
    bool saw_unsealed = false;
    int32_t unsealed_tag_update_pb = -1;
    uint64_t unsealed_tag_update_val = 0ull;
    for (size_t i = 0; i < n_pages; ++i) {
      const int32_t pb = phys_pages[i];
      if (!is_valid_block_id(pb)) {
        vx::fail("PagedKvPool::attach_shared_prefix_pages: invalid block {}", pb);
      }
      const auto& blk = blocks_[static_cast<size_t>(pb)];
      if (!blk.finalized && blk.ref_count <= 0) {
        vx::fail("PagedKvPool::attach_shared_prefix_pages: unowned free block {}", pb);
      }
      if (blk.finalized) {
        if (saw_unsealed || blk.parent_hash != prev_h || blk.content_hash == 0ull) {
          vx::fail("PagedKvPool::attach_shared_prefix_pages: broken Radix parent hash chain at page {}", i);
        }
        if (!block_mm_tags.empty() && i < block_mm_tags.size() && block_mm_tags[i] != blk.mm_tag) {
          vx::fail("PagedKvPool::attach_shared_prefix_pages: mm_tag mismatch on sealed page {}", i);
        }
        if (!prefix_tokens.empty()) {
          if (prefix_tokens.size() < (i + 1) * kKvPageSize) {
            vx::fail("PagedKvPool::attach_shared_prefix_pages: prefix_tokens too short for sealed page {}", i);
          }
          if (!std::equal(blk.toks.begin(), blk.toks.end(), prefix_tokens.data() + i * kKvPageSize)) {
            vx::fail("PagedKvPool::attach_shared_prefix_pages: prefix_tokens mismatch on sealed page {}", i);
          }
        }
        new_tokens.insert(new_tokens.end(), blk.toks.begin(), blk.toks.end());
        new_mm_tags.push_back(blk.mm_tag);
        prev_h = blk.content_hash;
      } else {
        if (i + 1 != n_pages) {
          vx::fail("PagedKvPool::attach_shared_prefix_pages: unsealed full page {} not allowed before end", i);
        }
        if (prefix_tokens.empty()) {
          vx::fail("PagedKvPool::attach_shared_prefix_pages: unsealed page {} requires explicit prefix_tokens", i);
        }
        saw_unsealed = true;
        uint64_t eff_tag = blk.mm_tag;
        if (!block_mm_tags.empty() && i < block_mm_tags.size()) {
          if (blk.mm_tag != 0ull && block_mm_tags[i] != blk.mm_tag) {
            vx::fail("PagedKvPool::attach_shared_prefix_pages: mm_tag mismatch on unsealed page {}", i);
          }
          if (blk.mm_tag == 0ull && block_mm_tags[i] != 0ull) {
            // Assigning an initial non-zero mm_tag to an untagged unsealed page is ONLY safe when
            // `slot_id` is the sole current owner (self-reattach), so we can atomically update both
            // `PhysBlock::mm_tag` and `slot_mm_tags_` without contradicting another sharing slot.
            const auto& cur_sb = slot_blocks_[static_cast<size_t>(slot_id)];
            const bool is_sole_self_owner =
                (blk.ref_count == 1) && (std::count(cur_sb.begin(), cur_sb.end(), pb) == 1);
            if (!is_sole_self_owner) {
              vx::fail(
                  "PagedKvPool::attach_shared_prefix_pages: cannot assign non-zero mm_tag to shared/non-owned unsealed page {}",
                  i);
            }
            unsealed_tag_update_pb = pb;
            unsealed_tag_update_val = block_mm_tags[i];
            eff_tag = block_mm_tags[i];
          }
        }
        new_mm_tags.push_back(eff_tag);
      }
    }
    if (saw_unsealed) {
      const size_t min_toks = (n_pages > 0) ? ((n_pages - 1) * kKvPageSize + 1) : 0;
      const size_t max_toks = (n_pages > 0) ? (n_pages * kKvPageSize - 1) : 0;
      if (prefix_tokens.size() < min_toks || prefix_tokens.size() > max_toks) {
        vx::fail("PagedKvPool::attach_shared_prefix_pages: unsealed trailing page prefix_tokens length {} out of [{}, {}]",
                 prefix_tokens.size(), min_toks, max_toks);
      }
      if (new_tokens.size() < prefix_tokens.size()) {
        new_tokens.insert(new_tokens.end(),
                          prefix_tokens.begin() + static_cast<std::ptrdiff_t>(new_tokens.size()),
                          prefix_tokens.end());
      }
    } else if (!prefix_tokens.empty() && prefix_tokens.size() != n_pages * kKvPageSize) {
      vx::fail("PagedKvPool::attach_shared_prefix_pages: prefix_tokens length {} != sealed pages tokens {}",
               prefix_tokens.size(), n_pages * kKvPageSize);
    }

    // Acquire incoming references BEFORE releasing `slot_id`'s old pages (P1-6: self-reattach safe!).
    for (int32_t pb : phys_pages) {
      auto& blk = blocks_[static_cast<size_t>(pb)];
      blk.ref_count += 1;
      blk.lru_stamp = ++lru_clock_;
    }

    auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    const int prev_sz = static_cast<int>(sb.size());
    std::vector<int32_t> old_blocks = std::move(sb);
    for (int32_t old_pb : old_blocks) dec_ref(old_pb);

    if (unsealed_tag_update_pb >= 0) {
      blocks_[static_cast<size_t>(unsealed_tag_update_pb)].mm_tag = unsealed_tag_update_val;
    }

    sb.assign(phys_pages.begin(), phys_pages.end());
    slot_tokens_[static_cast<size_t>(slot_id)] = std::move(new_tokens);
    slot_seq_len_[static_cast<size_t>(slot_id)] =
        static_cast<int>(slot_tokens_[static_cast<size_t>(slot_id)].size());
    slot_first_unhashed_pos_[static_cast<size_t>(slot_id)] = std::numeric_limits<int>::max();
    slot_mm_tags_[static_cast<size_t>(slot_id)] = std::move(new_mm_tags);
    const int hi = std::max(prev_sz, static_cast<int>(n_pages));
    if (hi > 0) mark_dirty(slot_id, 0, hi);
  }

  // Attaches `phys_blocks` (from `match_shared_prefix`) to `slot_id` with zero copy, incrementing ref_counts.
  void attach_prefix_blocks(int slot_id,
                            std::span<const int32_t> phys_blocks,
                            std::span<const int32_t> prefix_tokens,
                            std::span<const uint64_t> block_mm_tags) {
    const size_t n_tok = std::min<size_t>(prefix_tokens.size(), phys_blocks.size() * kKvPageSize);
    const size_t n_tags = std::min<size_t>(block_mm_tags.size(), phys_blocks.size());
    attach_shared_prefix_pages(slot_id, phys_blocks, prefix_tokens.subspan(0, n_tok),
                               block_mm_tags.subspan(0, n_tags));
  }

  // Ensures logical block `lb` of `slot_id` is allocated and privately writable (`ref_count == 1 && !finalized`).
  // If Copy-on-Write is needed (mutating a shared or finalized block), allocates a fresh block and writes the
  // previous physical block ID to `*cow_src_block_out` (so the caller can D2D-copy its 16 tokens if `preserve_old`).
  int32_t ensure_writable_block(int slot_id, int lb, int32_t* cow_src_block_out = nullptr) {
    check_slot(slot_id);
    if (cow_src_block_out) *cow_src_block_out = -1;
    if (lb < 0 || lb >= max_blocks_per_slot_) {
      vx::fail("PagedKvPool::ensure_writable_block: logical block {} out of range [0, {})", lb, max_blocks_per_slot_);
    }
    auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    const int old_sz = static_cast<int>(sb.size());
    while (static_cast<int>(sb.size()) <= lb) {
      sb.push_back(alloc_private_block());
    }
    if (static_cast<int>(sb.size()) > old_sz) {
      mark_dirty(slot_id, old_sz, static_cast<int>(sb.size()));
    }
    const int32_t cur_pb = sb[static_cast<size_t>(lb)];
    if (!is_valid_block_id(cur_pb)) {
      vx::fail("PagedKvPool::ensure_writable_block: invalid physical block {} at logical block {}", cur_pb, lb);
    }
    auto& blk = blocks_[static_cast<size_t>(cur_pb)];
    if (blk.ref_count == 1 && !blk.finalized) {
      blk.lru_stamp = ++lru_clock_;
      return cur_pb;
    }
    // Copy-on-Write: detach from shared/finalized block and allocate fresh private block.
    const int32_t new_pb = alloc_private_block();
    blocks_[static_cast<size_t>(new_pb)].mm_tag = blk.mm_tag;
    blk.ref_count = std::max(0, blk.ref_count - 1);
    blk.lru_stamp = ++lru_clock_;
    sb[static_cast<size_t>(lb)] = new_pb;
    mark_dirty(slot_id, lb, lb + 1);
    if (cow_src_block_out) *cow_src_block_out = cur_pb;
    return new_pb;
  }

  // Alias matching fleet `ensure_writable_page` contract (simple pointer form).
  int32_t ensure_writable_page(int slot_id, int lb, int32_t* cow_src_page_out = nullptr) {
    return ensure_writable_block(slot_id, lb, cow_src_page_out);
  }

  // Exception-safe Zero-Copy COW page mutation: invokes `copy_page_fn(dst_pb, src_pb)` when cloning a
  // shared/finalized page and `upload_bt_fn(slot_id)` to publish the updated mapping. If either callback
  // throws, rolls back the physical block table, refcount, dirty range, and free list with zero leaks!
  template <class CopyPageFn, class UploadBtFn>
  int32_t ensure_writable_page(int slot_id, int lb, CopyPageFn&& copy_page_fn, UploadBtFn&& upload_bt_fn) {
    check_slot(slot_id);
    if (lb < 0 || lb >= max_blocks_per_slot_) {
      vx::fail("PagedKvPool::ensure_writable_page: logical block {} out of range [0, {})", lb, max_blocks_per_slot_);
    }
    auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    const int old_sz = static_cast<int>(sb.size());
    const SlotDirtyRange prev_dirty = slot_dirty_[static_cast<size_t>(slot_id)];
    std::vector<int32_t> newly_appended;
    try {
      while (static_cast<int>(sb.size()) <= lb) {
        const int32_t nb = alloc_private_block();
        sb.push_back(nb);
        newly_appended.push_back(nb);
      }
      if (!newly_appended.empty()) {
        mark_dirty(slot_id, old_sz, static_cast<int>(sb.size()));
      }
      const int32_t cur_pb = sb[static_cast<size_t>(lb)];
      if (!is_valid_block_id(cur_pb)) {
        vx::fail("PagedKvPool::ensure_writable_page: invalid physical block {} at logical block {}", cur_pb, lb);
      }
      auto& blk = blocks_[static_cast<size_t>(cur_pb)];
      if (blk.ref_count == 1 && !blk.finalized) {
        blk.lru_stamp = ++lru_clock_;
        if (!newly_appended.empty()) {
          upload_bt_fn(slot_id);
        }
        return cur_pb;
      }
      const int32_t new_pb = alloc_private_block();
      blocks_[static_cast<size_t>(new_pb)].mm_tag = blk.mm_tag;
      try {
        copy_page_fn(new_pb, cur_pb);
        sb[static_cast<size_t>(lb)] = new_pb;
        blk.ref_count = std::max(0, blk.ref_count - 1);
        blk.lru_stamp = ++lru_clock_;
        mark_dirty(slot_id, lb, lb + 1);
        upload_bt_fn(slot_id);
        return new_pb;
      } catch (...) {
        // Roll back COW clone cleanly!
        if (sb[static_cast<size_t>(lb)] == new_pb) {
          sb[static_cast<size_t>(lb)] = cur_pb;
          blk.ref_count += 1;
        }
        dec_ref(new_pb);
        throw;
      }
    } catch (...) {
      while (static_cast<int>(sb.size()) > old_sz) {
        const int32_t pb = sb.back();
        sb.pop_back();
        dec_ref(pb);
      }
      slot_dirty_[static_cast<size_t>(slot_id)] = prev_dirty;
      throw;
    }
  }

  // Ensures all logical blocks covering `[start_pos, start_pos + count)` are allocated & writable.
  // Appends `(dst_blk, src_blk)` pairs to `cow_copies_out` when a partially-filled block requires CoW.
  void prepare_write_range(int slot_id,
                           int start_pos,
                           int count,
                           std::vector<std::pair<int32_t, int32_t>>& cow_copies_out) {
    check_slot(slot_id);
    cow_copies_out.clear();
    if (count <= 0) return;
    const int b0 = start_pos >> kKvPageShift;
    const int b1 = (start_pos + count - 1) >> kKvPageShift;
    for (int lb = b0; lb <= b1; ++lb) {
      int32_t cow_src = -1;
      const int32_t dst_pb = ensure_writable_block(slot_id, lb, &cow_src);
      if (cow_src >= 0 && lb == b0 && (start_pos & kKvPageMask) != 0) {
        cow_copies_out.emplace_back(dst_pb, cow_src);
      }
    }
  }

  // Records newly written tokens at `[start_pos, start_pos + tokens.size())` and registers any newly
  // completed 16-token blocks in the shared prefix hash table (deduplicating against existing identical blocks!).
  // Never zero-fills or hashes any block at or after the first unknown-token position (`advance_seq_len_unhashed`).
  void commit_tokens(int slot_id,
                     int start_pos,
                     std::span<const int32_t> tokens,
                     std::span<const uint64_t> block_mm_tags = {}) {
    check_slot(slot_id);
    if (start_pos < 0) {
      vx::fail("PagedKvPool::commit_tokens: negative start_pos {}", start_pos);
    }
    if (tokens.empty()) return;
    const size_t s = static_cast<size_t>(slot_id);
    auto& stoks = slot_tokens_[s];
    int& first_unhashed = slot_first_unhashed_pos_[s];
    const size_t new_len = static_cast<size_t>(start_pos) + tokens.size();

    if (static_cast<size_t>(start_pos) > stoks.size()) {
      first_unhashed = std::min(first_unhashed, static_cast<int>(stoks.size()));
    }
    if (start_pos < first_unhashed && static_cast<size_t>(start_pos) <= stoks.size()) {
      const size_t known_limit =
          std::min<size_t>(new_len, static_cast<size_t>(first_unhashed));
      if (stoks.size() < known_limit) stoks.resize(known_limit);
      const size_t copy_n = (known_limit > static_cast<size_t>(start_pos))
                                ? (known_limit - static_cast<size_t>(start_pos))
                                : 0u;
      for (size_t i = 0; i < copy_n; ++i) {
        stoks[static_cast<size_t>(start_pos) + i] = tokens[i];
      }
    }
    slot_seq_len_[s] = static_cast<int>(new_len);

    auto& smm = slot_mm_tags_[s];
    const size_t total_touched = (new_len + kKvPageSize - 1) / kKvPageSize;
    const size_t first_touched_blk = static_cast<size_t>(start_pos >> kKvPageShift);
    if (smm.size() < total_touched) smm.resize(total_touched, 0ull);
    if (!block_mm_tags.empty()) {
      for (size_t i = 0; i < block_mm_tags.size() && i < total_touched; ++i) {
        // Distinguish omitted tags (`block_mm_tags.empty()`) from an explicitly supplied `0` tag
        // on a mutated page (e.g. after `truncate_slot()` removes a multimodal span): overwrite
        // `smm[i]` with explicit tags (including `0`) for touched pages while preserving non-zero
        // tags on untouched prefix pages.
        if (i >= first_touched_blk || block_mm_tags[i] != 0ull) {
          smm[i] = block_mm_tags[i];
        }
      }
    }
    // Keep PhysBlock::mm_tag synchronized on sole-owned unfinalized pages (including explicit
    // resets to `0`) so sharing/COW before finalization never drops or stales multimodal tags!
    auto& sb = slot_blocks_[s];
    for (size_t lb = 0; lb < total_touched && lb < sb.size(); ++lb) {
      const int32_t pb = sb[lb];
      if (!is_valid_block_id(pb) || blocks_[static_cast<size_t>(pb)].finalized) continue;
      auto& blk = blocks_[static_cast<size_t>(pb)];
      if (blk.ref_count == 1) {
        if (lb >= first_touched_blk && !block_mm_tags.empty() && lb < block_mm_tags.size()) {
          blk.mm_tag = smm[lb];
        } else if (smm[lb] != 0ull) {
          blk.mm_tag = smm[lb];
        }
      }
    }

    const size_t known_prefix_len =
        std::min<size_t>(stoks.size(), std::min<size_t>(new_len, static_cast<size_t>(first_unhashed)));
    const size_t total_full = known_prefix_len / kKvPageSize;

    uint64_t prev_h = 0;
    for (size_t lb = 0; lb < total_full && lb < sb.size(); ++lb) {
      const int32_t pb = sb[lb];
      if (!is_valid_block_id(pb)) break;
      auto& blk = blocks_[static_cast<size_t>(pb)];
      if (blk.finalized) {
        if (blk.parent_hash != prev_h || blk.content_hash == 0ull) break;
        prev_h = blk.content_hash;
        blk.lru_stamp = ++lru_clock_;
        continue;
      }
      if (lb < first_touched_blk) {
        // An earlier full block was left unfinalized (e.g. mutated via COW without re-committing):
        // stop sealing so downstream blocks are never hashed against a stale/unsealed parent.
        break;
      }
      const uint64_t tag = (lb < smm.size()) ? smm[lb] : 0ull;
      const uint64_t h = hash_block(prev_h, std::span<const int32_t>(stoks).subspan(lb * kKvPageSize, kKvPageSize), tag);
      auto it = hash_to_block_.find(h);
      if (it != hash_to_block_.end() && it->second != pb &&
          blocks_[static_cast<size_t>(it->second)].finalized &&
          blocks_[static_cast<size_t>(it->second)].content_hash == h &&
          blocks_[static_cast<size_t>(it->second)].parent_hash == prev_h &&
          blocks_[static_cast<size_t>(it->second)].mm_tag == tag &&
          std::equal(blocks_[static_cast<size_t>(it->second)].toks.begin(),
                     blocks_[static_cast<size_t>(it->second)].toks.end(),
                     stoks.data() + lb * kKvPageSize)) {
        // Deduplicate: switch slot to existing canonical physical block and return duplicate to free pool!
        const int32_t canon_pb = it->second;
        blocks_[static_cast<size_t>(canon_pb)].ref_count += 1;
        blocks_[static_cast<size_t>(canon_pb)].lru_stamp = ++lru_clock_;
        sb[lb] = canon_pb;
        mark_dirty(slot_id, static_cast<int>(lb), static_cast<int>(lb + 1));
        blk.ref_count = std::max(0, blk.ref_count - 1);
        if (blk.ref_count == 0) {
          blk.content_hash = 0;
          blk.parent_hash = 0;
          blk.mm_tag = 0;
          blk.finalized = false;
          free_unhashed_.push_back(pb);
        }
      } else {
        blk.content_hash = h;
        blk.parent_hash = prev_h;
        blk.mm_tag = tag;
        blk.finalized = true;
        blk.lru_stamp = ++lru_clock_;
        std::copy_n(stoks.data() + lb * kKvPageSize, kKvPageSize, blk.toks.begin());
        hash_to_block_[h] = pb;
      }
      prev_h = h;
    }
  }

  // Advances `slot_seq_len` without registering hashes (e.g., synthetic/raw API calls without token IDs).
  // Marks the unknown token boundary so subsequent `commit_tokens()` NEVER zero-fills or hashes unknown pages.
  void advance_seq_len_unhashed(int slot_id, int new_seq_len) {
    check_slot(slot_id);
    const size_t s = static_cast<size_t>(slot_id);
    const int clamped_new = std::max(0, new_seq_len);
    const int cur_known = static_cast<int>(slot_tokens_[s].size());
    if (clamped_new > cur_known) {
      slot_first_unhashed_pos_[s] = std::min(slot_first_unhashed_pos_[s], cur_known);
    }
    slot_seq_len_[s] = clamped_new;
    if (slot_tokens_[s].size() > static_cast<size_t>(clamped_new)) {
      slot_tokens_[s].resize(static_cast<size_t>(clamped_new));
    }
    if (clamped_new <= slot_first_unhashed_pos_[s]) {
      slot_first_unhashed_pos_[s] = std::numeric_limits<int>::max();
    }
  }

  void truncate_slot(int slot_id, int new_seq_len) {
    check_slot(slot_id);
    const size_t s = static_cast<size_t>(slot_id);
    const int clamped = std::clamp(new_seq_len, 0, slot_seq_len_[s]);
    slot_seq_len_[s] = clamped;
    if (slot_tokens_[s].size() > static_cast<size_t>(clamped)) {
      slot_tokens_[s].resize(static_cast<size_t>(clamped));
    }
    if (clamped <= slot_first_unhashed_pos_[s]) {
      slot_first_unhashed_pos_[s] = std::numeric_limits<int>::max();
    }
    const size_t keep_blocks = static_cast<size_t>((clamped + kKvPageSize - 1) / kKvPageSize);
    auto& sb = slot_blocks_[s];
    const int old_sz = static_cast<int>(sb.size());
    while (sb.size() > keep_blocks) {
      const int32_t pb = sb.back();
      sb.pop_back();
      dec_ref(pb);
    }
    if (static_cast<int>(sb.size()) < old_sz) {
      mark_dirty(slot_id, static_cast<int>(sb.size()), old_sz);
    }
    if (slot_mm_tags_[s].size() > keep_blocks) {
      slot_mm_tags_[s].resize(keep_blocks);
    }
  }

  void release_slot(int slot_id) {
    check_slot(slot_id);
    const size_t s = static_cast<size_t>(slot_id);
    auto& sb = slot_blocks_[s];
    const int old_sz = static_cast<int>(sb.size());
    for (int32_t pb : sb) dec_ref(pb);
    sb.clear();
    if (old_sz > 0) mark_dirty(slot_id, 0, old_sz);
    slot_seq_len_[s] = 0;
    slot_tokens_[s].clear();
    slot_first_unhashed_pos_[s] = std::numeric_limits<int>::max();
    slot_mm_tags_[s].clear();
  }

  void reset_all() {
    for (int s = 0; s < num_slots_; ++s) {
      slot_blocks_[static_cast<size_t>(s)].clear();
      slot_seq_len_[static_cast<size_t>(s)] = 0;
      slot_tokens_[static_cast<size_t>(s)].clear();
      slot_first_unhashed_pos_[static_cast<size_t>(s)] = std::numeric_limits<int>::max();
      slot_mm_tags_[static_cast<size_t>(s)].clear();
      slot_dirty_[static_cast<size_t>(s)] = SlotDirtyRange{0, max_blocks_per_slot_};
    }
    hash_to_block_.clear();
    free_unhashed_.clear();
    for (int b = total_phys_blocks_ - 1; b >= 0; --b) {
      blocks_[static_cast<size_t>(b)] = PhysBlock{};
      free_unhashed_.push_back(b);
    }
  }

  int32_t phys_block(int slot_id, int lb) const {
    check_slot(slot_id);
    const auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    if (lb < 0 || static_cast<size_t>(lb) >= sb.size()) return -1;
    return sb[static_cast<size_t>(lb)];
  }

  int slot_seq_len(int slot_id) const {
    check_slot(slot_id);
    return slot_seq_len_[static_cast<size_t>(slot_id)];
  }

  // Writes ONLY the active dirty range `[dirty_lo, dirty_hi)` of `slot_id` into `slot_row_dst[0..stride)`
  // and returns the clamped dirty range for minimal H2D `cudaMemcpyAsync` (4 B - 64 B instead of 80+ KB!).
  SlotDirtyRange fill_dirty_slot_page_table(int slot_id, int32_t* slot_row_dst, int stride) const {
    check_slot(slot_id);
    const SlotDirtyRange raw = slot_dirty_[static_cast<size_t>(slot_id)];
    if (raw.empty() || stride <= 0 || !slot_row_dst) return SlotDirtyRange{0, 0};
    const int lo = std::clamp(raw.lo, 0, stride);
    const int hi = std::clamp(raw.hi, lo, stride);
    if (lo >= hi) return SlotDirtyRange{0, 0};
    const auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    const int sb_n = static_cast<int>(sb.size());
    for (int b = lo; b < hi; ++b) {
      slot_row_dst[b] = (b < sb_n) ? sb[static_cast<size_t>(b)] : 0;
    }
    return SlotDirtyRange{lo, hi};
  }

  void fill_flat_page_table(int32_t* dst, int stride) const {
    for (int s = 0; s < num_slots_; ++s) {
      int32_t* row = dst + static_cast<size_t>(s) * static_cast<size_t>(stride);
      const auto& sb = slot_blocks_[static_cast<size_t>(s)];
      const int n = std::min<int>(stride, static_cast<int>(sb.size()));
      for (int b = 0; b < n; ++b) row[b] = sb[static_cast<size_t>(b)];
      for (int b = n; b < stride; ++b) row[b] = 0;
    }
  }

  KvPoolStats stats() const {
    KvPoolStats st;
    st.block_size = kKvPageSize;
    st.total_blocks = total_phys_blocks_;
    st.total_token_capacity = total_phys_blocks_ * kKvPageSize;
    st.prefix_hit_blocks = prefix_hit_blocks_;
    st.prefix_miss_blocks = prefix_miss_blocks_;
    for (const auto& b : blocks_) {
      if (b.ref_count > 0) {
        ++st.allocated_blocks;
        if (b.ref_count > 1) ++st.shared_blocks;
      } else if (b.finalized) {
        ++st.cached_free_blocks;
      }
    }
    for (int sl : slot_seq_len_) st.active_tokens += sl;
    return st;
  }

  // Returns how many physical blocks are currently allocatable (free + evictable zero-ref cached blocks).
  int available_blocks() const {
    int avail = 0;
    for (const auto& b : blocks_) {
      if (b.ref_count == 0) ++avail;
    }
    return avail;
  }

  // Returns how many physical blocks are currently attached to `slot_id`.
  int slot_block_count(int slot_id) const {
    check_slot(slot_id);
    return static_cast<int>(slot_blocks_[static_cast<size_t>(slot_id)].size());
  }

  // Returns the EXACT number of physical blocks that `prepare_write_range(slot_id, start_pos, count)`
  // will allocate (new logical pages + CoW clones for shared/finalized pages, and 0 for private writable pages).
  int additional_blocks_needed_for_write(int slot_id, int start_pos, int count) const {
    check_slot(slot_id);
    if (count <= 0) return 0;
    const int s0 = std::max(0, start_pos);
    const int b0 = s0 >> kKvPageShift;
    const int b1 = (s0 + count - 1) >> kKvPageShift;
    const auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    const int cur_sz = static_cast<int>(sb.size());
    int need = 0;
    if (b1 >= cur_sz) {
      need += (b1 + 1 - cur_sz);
    }
    const int check_hi = std::min(b1, cur_sz - 1);
    for (int lb = b0; lb <= check_hi; ++lb) {
      const int32_t pb = sb[static_cast<size_t>(lb)];
      const auto& blk = blocks_[static_cast<size_t>(pb)];
      if (blk.ref_count != 1 || blk.finalized) {
        need += 1;
      }
    }
    return need;
  }

 private:
  struct PhysBlock {
    int ref_count = 0;
    uint64_t content_hash = 0;
    uint64_t parent_hash = 0;
    uint64_t mm_tag = 0;
    uint64_t lru_stamp = 0;
    bool finalized = false;
    std::array<int32_t, kKvPageSize> toks{};
  };

  void check_slot(int slot_id) const {
    if (slot_id < 0 || slot_id >= num_slots_) {
      vx::fail("PagedKvPool: invalid slot_id {} (valid [0, {}))", slot_id, num_slots_);
    }
  }

  void mark_dirty(int slot_id, int lo, int hi) noexcept {
    if (slot_id < 0 || slot_id >= num_slots_) return;
    lo = std::clamp(lo, 0, max_blocks_per_slot_);
    hi = std::clamp(hi, lo, max_blocks_per_slot_);
    if (lo >= hi) return;
    auto& dr = slot_dirty_[static_cast<size_t>(slot_id)];
    if (dr.empty()) {
      dr.lo = lo;
      dr.hi = hi;
    } else {
      dr.lo = std::min(dr.lo, lo);
      dr.hi = std::max(dr.hi, hi);
    }
  }

  void dec_ref(int32_t pb) {
    if (pb < 0 || pb >= total_phys_blocks_) return;
    auto& blk = blocks_[static_cast<size_t>(pb)];
    if (blk.ref_count > 0) blk.ref_count -= 1;
    blk.lru_stamp = ++lru_clock_;
    if (blk.ref_count == 0 && !blk.finalized) {
      free_unhashed_.push_back(pb);
    }
  }

  int32_t alloc_private_block() {
    while (!free_unhashed_.empty()) {
      const int32_t pb = free_unhashed_.back();
      free_unhashed_.pop_back();
      auto& blk = blocks_[static_cast<size_t>(pb)];
      if (blk.ref_count == 0 && !blk.finalized) {
        blk.ref_count = 1;
        blk.content_hash = 0;
        blk.parent_hash = 0;
        blk.mm_tag = 0;
        blk.finalized = false;
        blk.lru_stamp = ++lru_clock_;
        return pb;
      }
    }
    // Evict oldest LRU zero-ref finalized prefix cache block.
    int32_t victim = -1;
    uint64_t best_lru = std::numeric_limits<uint64_t>::max();
    for (int b = 0; b < total_phys_blocks_; ++b) {
      const auto& blk = blocks_[static_cast<size_t>(b)];
      if (blk.ref_count == 0 && blk.lru_stamp < best_lru) {
        best_lru = blk.lru_stamp;
        victim = b;
      }
    }
    if (victim < 0) {
      vx::fail("PagedKvPool: physical KV block pool exhausted ({} blocks / {} tokens all actively referenced); "
               "reduce concurrency or increase --kv-pool-tokens / --kv-q4",
               total_phys_blocks_, total_phys_blocks_ * kKvPageSize);
    }
    auto& vblk = blocks_[static_cast<size_t>(victim)];
    if (vblk.finalized && vblk.content_hash != 0) {
      auto it = hash_to_block_.find(vblk.content_hash);
      if (it != hash_to_block_.end() && it->second == victim) {
        hash_to_block_.erase(it);
      }
    }
    vblk.ref_count = 1;
    vblk.content_hash = 0;
    vblk.parent_hash = 0;
    vblk.mm_tag = 0;
    vblk.finalized = false;
    vblk.lru_stamp = ++lru_clock_;
    return victim;
  }

  int num_slots_ = 0;
  int max_context_ = 0;
  int max_blocks_per_slot_ = 0;
  int total_phys_blocks_ = 0;
  int n_global_layers_ = 1;
  bool collapse_2d_ = true;

  std::vector<PhysBlock> blocks_;
  std::vector<int32_t> free_unhashed_;
  std::unordered_map<uint64_t, int32_t> hash_to_block_;

  std::vector<std::vector<int32_t>> slot_blocks_;
  std::vector<int> slot_seq_len_;
  std::vector<std::vector<int32_t>> slot_tokens_;
  std::vector<int> slot_first_unhashed_pos_;
  std::vector<std::vector<uint64_t>> slot_mm_tags_;
  std::vector<SlotDirtyRange> slot_dirty_;

  uint64_t lru_clock_ = 1;
  uint64_t prefix_hit_blocks_ = 0;
  uint64_t prefix_miss_blocks_ = 0;
};

}  // namespace axd::engine
