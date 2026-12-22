#include "spec/speculative.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "core/error.h"
#include "spec/adaptive_relax.h"
#include "spec/prose.h"
#include "spec/token_recycling.h"

namespace axd::spec {

void SuffixTreeDrafter::reset(std::span<const int32_t> prompt) {
  history_.assign(prompt.begin(), prompt.end());
}

void SuffixTreeDrafter::append(int32_t tok) {
  history_.push_back(tok);
}

engine::TreeWindow SuffixTreeDrafter::draft_tree(int32_t root_token, int max_nodes, bool linear_only) const {
  engine::TreeWindow tw;
  tw.tokens.push_back(root_token);
  tw.parent.push_back(-1);
  if (max_nodes <= 1 || history_.size() < 2) return tw;

  std::vector<int32_t> ctx_tail;
  ctx_tail.reserve(6);
  const size_t keep = std::min<size_t>(5, history_.size());
  for (size_t k = history_.size() - keep; k < history_.size(); ++k) {
    ctx_tail.push_back(history_[k]);
  }
  ctx_tail.push_back(root_token);

  const int min_ngram = linear_only ? 3 : 2;
  const int max_ngram = std::min(6, static_cast<int>(ctx_tail.size()));
  if (max_ngram < min_ngram) return tw;

  std::unordered_set<int32_t> root_children_used;
  const int n = static_cast<int>(history_.size());
  int eff_max_nodes = 1;
  int max_branches = 1;
  int max_chain_cap = 0;

  for (int ngram = max_ngram; ngram >= min_ngram; --ngram) {
    if (eff_max_nodes > 1 && static_cast<int>(tw.tokens.size()) >= eff_max_nodes) break;
    const int32_t* pat = ctx_tail.data() + (ctx_tail.size() - static_cast<size_t>(ngram));

    for (int pos = n - ngram - 1; pos >= 0; --pos) {
      if (eff_max_nodes > 1 && static_cast<int>(tw.tokens.size()) >= eff_max_nodes) break;
      bool match = true;
      for (int j = 0; j < ngram; ++j) {
        if (history_[static_cast<size_t>(pos + j)] != pat[j]) {
          match = false;
          break;
        }
      }
      if (!match) continue;

      const int first_cont_idx = pos + ngram;
      if (first_cont_idx >= n) continue;
      const int32_t first_tok = history_[static_cast<size_t>(first_cont_idx)];
      if (root_children_used.count(first_tok)) continue;

      if (ngram == 2) {
        bool confirmed_consistent = false;
        for (int p2 = pos - 1; p2 >= 0; --p2) {
          if (history_[static_cast<size_t>(p2)] == pat[0] &&
              history_[static_cast<size_t>(p2 + 1)] == pat[1]) {
            confirmed_consistent = (history_[static_cast<size_t>(p2 + 2)] == first_tok);
            break;
          }
        }
        if (!confirmed_consistent) break;
      }

      if (eff_max_nodes == 1) {
        if (linear_only) {
          eff_max_nodes = std::min(max_nodes, (ngram >= 4) ? 8 : 4);
          max_branches = 1;
          max_chain_cap = eff_max_nodes - 1;
        } else if (ngram >= 4) {
          eff_max_nodes = std::min(max_nodes, 8);
          max_branches = 2;
          max_chain_cap = 7;
        } else if (ngram == 3) {
          eff_max_nodes = std::min(max_nodes, 8);
          max_branches = 2;
          max_chain_cap = 5;
        } else {
          eff_max_nodes = std::min(max_nodes, 4);
          max_branches = 1;
          max_chain_cap = 3;
        }
      }

      if (static_cast<int>(root_children_used.size()) >= max_branches) break;
      if (ngram == 2 && !root_children_used.empty()) break;
      root_children_used.insert(first_tok);

      int cur_parent = 0;
      const int branch_cap = (root_children_used.size() == 1) ? max_chain_cap : std::min(2, max_chain_cap);
      const int max_chain = std::min(branch_cap, eff_max_nodes - static_cast<int>(tw.tokens.size()));
      for (int step = 0; step < max_chain && (first_cont_idx + step) < n; ++step) {
        const int node_idx = static_cast<int>(tw.tokens.size());
        tw.tokens.push_back(history_[static_cast<size_t>(first_cont_idx + step)]);
        tw.parent.push_back(cur_parent);
        cur_parent = node_idx;
      }
      if (static_cast<int>(root_children_used.size()) >= max_branches) break;
    }
    if (static_cast<int>(root_children_used.size()) >= max_branches) break;
  }
  return tw;
}

namespace {

inline double clamp_prob_d(double p) {
  return std::isfinite(p) ? std::clamp(p, 1e-6, 1.0) : 1e-6;
}

void softmax_temp(const float* logits, int V, float temp, std::vector<float>& probs) {
  probs.resize(static_cast<size_t>(V));
  const float inv_t = 1.0f / std::max(1e-5f, temp);
  float mx = -1e38f;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > -1e30f) mx = std::max(mx, logits[i] * inv_t);
  }
  if (mx <= -1e30f) mx = 0.0f;
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    if (logits[i] <= -1e30f) {
      probs[static_cast<size_t>(i)] = 0.0f;
    } else {
      const float e = std::exp(logits[i] * inv_t - mx);
      probs[static_cast<size_t>(i)] = e;
      sum += e;
    }
  }
  const float inv_s = static_cast<float>(1.0 / std::max(1e-30, sum));
  for (int i = 0; i < V; ++i) probs[static_cast<size_t>(i)] *= inv_s;
}

void softmax_sample_probs(const float* logits, int V, float temp,
                          float top_p, int top_k, float min_p,
                          std::vector<float>& probs) {
  softmax_temp(logits, V, temp, probs);
  const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
  const bool use_top_k = (top_k > 0 && top_k < V);
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
  if (!use_top_p && !use_top_k && !use_min_p) return;

  float max_p = 0.0f;
  int max_idx = 0;
  for (int i = 0; i < V; ++i) {
    if (probs[static_cast<size_t>(i)] > max_p) {
      max_p = probs[static_cast<size_t>(i)];
      max_idx = i;
    }
  }
  const float min_thresh = use_min_p ? (max_p * min_p) : 0.0f;
  std::vector<std::pair<float, int32_t>> cand;
  cand.reserve(use_top_k ? static_cast<size_t>(std::min(V, std::max(top_k * 4, 256))) : 256);
  for (int i = 0; i < V; ++i) {
    const float p = probs[static_cast<size_t>(i)];
    if (p > 0.0f && (i == max_idx || p >= min_thresh)) {
      cand.emplace_back(p, i);
    }
  }
  if (cand.empty()) return;

  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  };
  if (use_top_k && static_cast<int>(cand.size()) > top_k) {
    std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(), cmp);
    cand.resize(static_cast<size_t>(top_k));
  } else if (use_top_p) {
    std::sort(cand.begin(), cand.end(), cmp);
  }

  if (use_top_p) {
    double cum = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += static_cast<double>(cand[i].first);
      keep = i + 1;
      if (cum >= static_cast<double>(top_p)) break;
    }
    cand.resize(std::max<size_t>(1, keep));
  }

  std::fill(probs.begin(), probs.end(), 0.0f);
  double rsum = 0.0;
  for (const auto& [p, idx] : cand) {
    probs[static_cast<size_t>(idx)] = p;
    rsum += static_cast<double>(p);
  }
  if (rsum > 1e-30) {
    const float inv_r = static_cast<float>(1.0 / rsum);
    for (const auto& [_, idx] : cand) probs[static_cast<size_t>(idx)] *= inv_r;
  } else {
    probs[static_cast<size_t>(max_idx)] = 1.0f;
  }
}

bool has_logit_modifiers(const SpecConfig& cfg) {
  return cfg.presence_penalty != 0.0f ||
         cfg.frequency_penalty != 0.0f ||
         std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f ||
         !cfg.logit_bias.empty();
}

void apply_logit_modifiers(float* logits, int V, const SpecConfig& cfg,
                           const std::unordered_map<int32_t, int>& gen_counts,
                           const std::unordered_set<int32_t>& seen_all,
                           std::span<const int32_t> extra_path_toks = {}) {
  for (const auto& [tid, bias] : cfg.logit_bias) {
    if (tid >= 0 && tid < V && logits[tid] > -1e30f) {
      logits[tid] += bias;
    }
  }
  const bool use_pf = (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
  const bool use_rp = (std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f);
  if (!use_pf && !use_rp) return;

  if (use_pf) {
    if (extra_path_toks.empty()) {
      for (const auto& [tid, cnt] : gen_counts) {
        if (cnt > 0 && tid >= 0 && tid < V && logits[tid] > -1e30f) {
          logits[tid] -= (cfg.presence_penalty + cfg.frequency_penalty * static_cast<float>(cnt));
        }
      }
    } else {
      std::unordered_map<int32_t, int> extra_cnt;
      for (int32_t t : extra_path_toks) extra_cnt[t] += 1;
      for (const auto& [tid, cnt] : gen_counts) {
        if (tid < 0 || tid >= V || logits[tid] <= -1e30f) continue;
        int total_c = cnt;
        if (auto it = extra_cnt.find(tid); it != extra_cnt.end()) {
          total_c += it->second;
          it->second = 0;
        }
        if (total_c > 0) {
          logits[tid] -= (cfg.presence_penalty + cfg.frequency_penalty * static_cast<float>(total_c));
        }
      }
      for (const auto& [tid, cnt] : extra_cnt) {
        if (cnt > 0 && tid >= 0 && tid < V && logits[tid] > -1e30f) {
          logits[tid] -= (cfg.presence_penalty + cfg.frequency_penalty * static_cast<float>(cnt));
        }
      }
    }
  }
  if (use_rp) {
    const float rp = std::max(1e-4f, cfg.repetition_penalty);
    auto apply_rp_tok = [&](int32_t tid) {
      if (tid < 0 || tid >= V || logits[tid] <= -1e30f) return;
      logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rp) : (logits[tid] * rp);
    };
    for (int32_t tid : seen_all) apply_rp_tok(tid);
    if (!extra_path_toks.empty()) {
      std::unordered_set<int32_t> extra_new;
      for (int32_t tid : extra_path_toks) {
        if (seen_all.find(tid) == seen_all.end() && extra_new.insert(tid).second) {
          apply_rp_tok(tid);
        }
      }
    }
  }
}

int32_t argmax_logits(const float* logits, int V) {
  int32_t best = 0;
  float best_v = (V > 0) ? logits[0] : -1e38f;
  for (int i = 1; i < V; ++i) {
    if (logits[i] > best_v) {
      best_v = logits[i];
      best = i;
    }
  }
  return best;
}

TokenLogprob build_token_logprob_from_top20(int32_t chosen_id,
                                            const engine::Top20Row& row,
                                            int top_k_req) {
  TokenLogprob lp;
  lp.id = chosen_id;
  const int top_k = std::clamp(top_k_req, 0, engine::Top20Row::kK);
  float lse = row.lse;
  if (!std::isfinite(lse) || lse <= -1e30f) {
    const float mx = row.vals[0];
    double s = 0.0;
    for (int k = 0; k < engine::Top20Row::kK; ++k) {
      if (row.ids[k] >= 0 && row.vals[k] > -1e30f) {
        s += std::exp(static_cast<double>(row.vals[k] - mx));
      }
    }
    lse = (s > 0.0) ? static_cast<float>(mx + std::log(s)) : mx;
  }
  bool found = false;
  for (int k = 0; k < engine::Top20Row::kK; ++k) {
    if (row.ids[k] == chosen_id) {
      lp.logprob = row.vals[k] - lse;
      found = true;
      break;
    }
  }
  if (!found) {
    const float floor_v = (row.vals[engine::Top20Row::kK - 1] > -1e30f)
                              ? row.vals[engine::Top20Row::kK - 1]
                              : row.vals[0];
    lp.logprob = floor_v - lse;
  }
  if (top_k > 0) {
    lp.top.reserve(static_cast<size_t>(top_k));
    for (int k = 0; k < top_k; ++k) {
      if (row.ids[k] < 0 || row.vals[k] <= -1e30f) break;
      lp.top.push_back(TokenLogprobEntry{row.ids[k], row.vals[k] - lse});
    }
  }
  return lp;
}

TokenLogprob build_token_logprob_from_logits(int32_t chosen_id,
                                             const float* logits,
                                             int V,
                                             int top_k_req) {
  TokenLogprob lp;
  lp.id = chosen_id;
  if (!logits || V <= 0) return lp;
  const int top_k = std::clamp(top_k_req, 0, std::min(V, engine::Top20Row::kK));
  float mx = -1e38f;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > -1e30f && logits[i] > mx) mx = logits[i];
  }
  if (mx <= -1e30f) {
    lp.logprob = -9999.0f;
    return lp;
  }
  double esum = 0.0;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > -1e30f) esum += std::exp(static_cast<double>(logits[i] - mx));
  }
  const float lse = (esum > 0.0) ? static_cast<float>(mx + std::log(esum)) : mx;
  const float chosen_v = (chosen_id >= 0 && chosen_id < V) ? logits[chosen_id] : -1e38f;
  lp.logprob = (chosen_v > -1e30f) ? (chosen_v - lse) : -9999.0f;

  if (top_k > 0) {
    float best_v[engine::Top20Row::kK];
    int32_t best_i[engine::Top20Row::kK];
    for (int k = 0; k < top_k; ++k) {
      best_v[k] = -1e38f;
      best_i[k] = -1;
    }
    for (int i = 0; i < V; ++i) {
      const float v = logits[i];
      if (v <= best_v[top_k - 1] || v <= -1e30f) continue;
      int ins = top_k - 1;
      while (ins > 0 && v > best_v[ins - 1]) {
        best_v[ins] = best_v[ins - 1];
        best_i[ins] = best_i[ins - 1];
        --ins;
      }
      best_v[ins] = v;
      best_i[ins] = i;
    }
    lp.top.reserve(static_cast<size_t>(top_k));
    for (int k = 0; k < top_k; ++k) {
      if (best_i[k] < 0) break;
      lp.top.push_back(TokenLogprobEntry{best_i[k], best_v[k] - lse});
    }
  }
  return lp;
}

const char* getenv_bxd_or_vxd(const char* bxd_name, const char* vxd_name, const char* vx_name = nullptr) {
  if (const char* e = std::getenv(bxd_name); e && *e) return e;
  if (const char* e = std::getenv(vxd_name); e && *e) return e;
  if (vx_name) {
    if (const char* e = std::getenv(vx_name); e && *e) return e;
  }
  return nullptr;
}

int32_t sample_categorical(const std::vector<float>& probs, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng);
  int32_t last_nonzero = 0;
  for (size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] > 0.0f) last_nonzero = static_cast<int32_t>(i);
    r -= probs[i];
    if (r <= 0.0 && probs[i] > 0.0f) return static_cast<int32_t>(i);
  }
  return last_nonzero;
}

// Live EWMA hardware bucket latency estimator for `HybridDenseEngine::evaluate_tree` / `evaluate_batched_trees`:
//   Buckets: `R <= 2`, `R <= 4`, `R <= 8`, `R <= 16`, `R <= 32`, `R <= 64`, `R <= 128`, `R <= 256`.
//   Blackwell `NVFP4` W4A4 evaluates wide multi-slot speculative trees up to `M_total = 256` in ONE weight read!
struct TargetBucketEwma {
  static constexpr int kNB = 11;
  std::array<double, kNB> prior_ms = {30.0, 30.0, 30.0, 31.2, 32.8, 36.0, 42.0, 54.0, 74.0, 108.0, 170.0};
  std::array<double, kNB> cur_ms = {30.0, 30.0, 30.0, 31.2, 32.8, 36.0, 42.0, 54.0, 74.0, 108.0, 170.0};
  std::array<uint32_t, kNB> count = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  static int bucket_idx(int rows) {
    if (rows <= 2) return 0;
    if (rows <= 4) return 1;
    if (rows <= 8) return 2;
    if (rows <= 16) return 3;
    if (rows <= 32) return 4;
    if (rows <= 64) return 5;
    if (rows <= 128) return 6;
    if (rows <= 256) return 7;
    if (rows <= 512) return 8;
    if (rows <= 1024) return 9;
    return 10;
  }

  double estimate_ms(int rows) const {
    std::array<double, kNB> m = cur_ms;
    for (int i = 1; i < kNB; ++i) {
      if (m[static_cast<size_t>(i)] < m[static_cast<size_t>(i - 1)]) {
        m[static_cast<size_t>(i)] = m[static_cast<size_t>(i - 1)];
      }
    }
    const int idx = bucket_idx(rows);
    return m[static_cast<size_t>(idx)] + 0.005 * std::max(0, rows);
  }

  void observe(int rows, double ms) {
    if (rows < 2 || !std::isfinite(ms) || ms < 0.25 || ms > 5000.0) return;
    const size_t idx = static_cast<size_t>(bucket_idx(rows));
    if (count[idx] == 0) {
      cur_ms[idx] = ms;
    } else {
      const double x = std::min(ms, 2.0 * cur_ms[idx]);
      const double a = (count[idx] < 4) ? 0.30 : 0.16;
      cur_ms[idx] = (1.0 - a) * cur_ms[idx] + a * x;
    }
    count[idx] += 1;

    // Rescale unobserved buckets proportionally so hardware prior adapts after Round 1 on any GPU!
    double rsum = 0.0;
    int rcnt = 0;
    for (size_t i = 0; i < kNB; ++i) {
      if (count[i] > 0 && prior_ms[i] > 0.1) {
        rsum += cur_ms[i] / prior_ms[i];
        ++rcnt;
      }
    }
    if (rcnt > 0) {
      const double scale = std::clamp(rsum / rcnt, 0.15, 30.0);
      for (size_t j = 0; j < kNB; ++j) {
        if (count[j] == 0) cur_ms[j] = prior_ms[j] * scale;
      }
    }
  }
};

struct TargetBucketEwmaRegistry {
  std::mutex mu;
  std::unordered_map<const void*, TargetBucketEwma> table;
};

TargetBucketEwmaRegistry& target_bucket_ewma_registry() {
  static TargetBucketEwmaRegistry reg;
  return reg;
}

TargetBucketEwma get_target_bucket_ewma(const void* key) {
  auto& reg = target_bucket_ewma_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  auto it = reg.table.find(key);
  return (it != reg.table.end()) ? it->second : TargetBucketEwma{};
}

void save_target_bucket_ewma(const void* key, const TargetBucketEwma& ewma) {
  auto& reg = target_bucket_ewma_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  if (reg.table.size() >= 16 && reg.table.find(key) == reg.table.end()) reg.table.clear();
  reg.table[key] = ewma;
}

bool subtract_sparse_q_and_normalize(std::vector<float>& p_rem,
                                     const int32_t* sparse_ids_row,
                                     const float* sparse_probs_row,
                                     int sel_top_k,
                                     int V) {
  for (int j = 0; j < sel_top_k; ++j) {
    const int32_t cid = sparse_ids_row[j];
    if (cid >= 0 && cid < V) {
      p_rem[static_cast<size_t>(cid)] -= sparse_probs_row[j];
    }
  }
  double rsum = 0.0;
  for (float& v : p_rem) {
    v = std::max(0.0f, v);
    rsum += static_cast<double>(v);
  }
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

bool subtract_dense_q_and_normalize(std::vector<float>& p_rem,
                                    const float* q_row,
                                    int V) {
  double rsum = 0.0;
  for (int i = 0; i < V; ++i) {
    const float diff = std::max(0.0f, p_rem[static_cast<size_t>(i)] - q_row[i]);
    p_rem[static_cast<size_t>(i)] = diff;
    rsum += static_cast<double>(diff);
  }
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

bool zero_point_and_normalize(std::vector<float>& p_rem, int32_t cand, int V) {
  if (cand >= 0 && cand < V) p_rem[static_cast<size_t>(cand)] = 0.0f;
  double rsum = 0.0;
  for (float v : p_rem) rsum += static_cast<double>(v);
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

// Finds the most recent match of a suffix `seq[seq_len - k .. seq_len - 1]` (`k >= min_k`) inside `seq[0 .. seq_len - 2]`.
int find_recent_kgram(const int32_t* seq, int seq_len, int min_k, int& out_k) {
  out_k = 0;
  if (!seq || seq_len <= min_k + 1) return -1;
  const int k_max = std::min(12, seq_len - 2);
  for (int k = k_max; k >= min_k; --k) {
    const int32_t* pat = seq + (seq_len - k);
    for (int j = seq_len - k - 1; j >= 0; --j) {
      if (std::memcmp(seq + j, pat, static_cast<size_t>(k) * sizeof(int32_t)) == 0) {
        out_k = k;
        return j;
      }
    }
  }
  return -1;
}

// Ported 1:1 from VoltaXceed `dflash2_cuda.cu`: 2-token-verified PLD + DFlash2 tail stabilizer (100% lossless).
bool stabilize_pld_tail(const int32_t* hist, int hist_len, int32_t root_token,
                        const std::function<bool(int32_t)>& is_stop_tok,
                        int M, int32_t* raw_toks, float* raw_probs,
                        int32_t* raw_alt_toks, float* raw_alt_probs) {
  if (!hist || hist_len < 10 || M < 6) return false;
  const int max_cap = hist_len + 1 + M;
  int32_t seq_stk[4160];
  std::vector<int32_t> seq_heap;
  int32_t* seq = seq_stk;
  if (max_cap > 4160) {
    seq_heap.resize(static_cast<size_t>(max_cap));
    seq = seq_heap.data();
  }
  std::memcpy(seq, hist, static_cast<size_t>(hist_len) * sizeof(int32_t));
  seq[hist_len] = root_token;

  int best_p = -1;
  int best_j = -1;
  int best_k = 0;
  for (int p = 1; p <= std::min(5, M - 3); ++p) {
    if (p >= 2 && raw_probs[p - 1] < 0.70f) break;
    if (is_stop_tok(raw_toks[p - 1])) return false;
    seq[hist_len + p] = raw_toks[p - 1];
    const int seq_len = hist_len + 1 + p;
    int km = 0;
    const int jm = find_recent_kgram(seq, seq_len, 4, km);
    if (jm < 0) continue;
    const int c0 = jm + km;
    if (c0 + 1 >= seq_len - 1) continue;
    const int32_t h0 = seq[c0];
    const int32_t h1 = seq[c0 + 1];
    const bool agree0 = (h0 == raw_toks[p]);
    const bool agree1 = (h1 == raw_toks[p + 1] || h1 == raw_alt_toks[p + 1]);
    if (agree0 && (agree1 || km >= 7)) {
      best_p = p;
      best_j = jm;
      best_k = km;
      break;
    }
  }
  if (best_p < 0) return false;

  for (int i = 0; i < best_p; ++i) seq[hist_len + 1 + i] = raw_toks[i];
  int seq_len = hist_len + 1 + best_p;
  int cur_pos = best_j + best_k;
  const int orig_limit = hist_len + 1;
  bool changed = false;

  for (int m = best_p; m < M; ++m) {
    if (cur_pos >= orig_limit) {
      int km2 = 0;
      const int jm2 = find_recent_kgram(seq, seq_len, 5, km2);
      if (jm2 < 0 || jm2 + km2 >= orig_limit) break;
      cur_pos = jm2 + km2;
    }
    const int32_t h_tok = seq[cur_pos];
    if (raw_toks[m] == h_tok) {
      if (raw_probs[m] < 0.86f) raw_probs[m] = std::max(raw_probs[m], 0.86f);
      seq[seq_len++] = h_tok;
      ++cur_pos;
      changed = true;
    } else if (raw_probs[m] >= 0.72f) {
      if (h_tok >= 0 && !is_stop_tok(h_tok) && raw_alt_probs[m] < 0.24f) {
        raw_alt_toks[m] = h_tok;
        raw_alt_probs[m] = 0.24f;
      }
      seq[seq_len++] = raw_toks[m];
      if (is_stop_tok(raw_toks[m])) break;
      if (cur_pos + 1 < orig_limit && m + 1 < M &&
          (seq[cur_pos + 1] == raw_toks[m + 1] || seq[cur_pos + 1] == raw_alt_toks[m + 1])) {
        ++cur_pos;
      } else {
        int km2 = 0;
        const int jm2 = find_recent_kgram(seq, seq_len, 4, km2);
        if (jm2 >= 0 && jm2 + km2 < orig_limit) {
          cur_pos = jm2 + km2;
        } else {
          break;
        }
      }
    } else {
      if (is_stop_tok(h_tok)) break;
      const int32_t orig_tok = raw_toks[m];
      const float orig_prob = raw_probs[m];
      raw_toks[m] = h_tok;
      raw_probs[m] = std::max(raw_probs[m], 0.82f);
      if (orig_tok >= 0 && orig_tok != h_tok) {
        raw_alt_toks[m] = orig_tok;
        raw_alt_probs[m] = std::max(raw_alt_probs[m], std::max(0.32f, orig_prob));
      }
      seq[seq_len++] = h_tok;
      ++cur_pos;
      changed = true;
    }
  }
  return changed;
}

// Ported 1:1 from VoltaXceed `dflash2_cuda.cu`: Suffix tail extension (respecting hardware bucket cliffs, 100% lossless).
void apply_suffix_extend(const int32_t* hist, int hist_len, int32_t root_token,
                         const std::function<bool(int32_t)>& is_stop_tok,
                         int max_total, std::vector<int32_t>& draft, int bkt_rows) {
  if (!hist || hist_len < 4 || static_cast<int>(draft.size()) >= max_total) return;
  static const int cliff_k = [] {
    const char* e = getenv_bxd_or_vxd("BXD_DFLASH2_SFX_CLIFF_K", "VXD_DFLASH2_SFX_CLIFF_K", "VX_DFLASH2_SFX_CLIFF_K");
    return e ? std::atoi(e) : 5;
  }();
  static const int no_self_cliff = [] {
    const char* e = getenv_bxd_or_vxd("BXD_DFLASH2_SFX_NOSELF", "VXD_DFLASH2_SFX_NOSELF", "VX_DFLASH2_SFX_NOSELF");
    return !e ? 1 : std::atoi(e);
  }();
  const int orig_lim = hist_len + 1;
  const int same_bkt_cap = (bkt_rows > 1) ? std::min(max_total, bkt_rows - 1) : max_total;
  std::vector<int32_t> seq;
  seq.reserve(static_cast<size_t>(hist_len) + 1 + static_cast<size_t>(max_total));
  seq.insert(seq.end(), hist, hist + hist_len);
  seq.push_back(root_token);
  seq.insert(seq.end(), draft.begin(), draft.end());
  while (static_cast<int>(draft.size()) < max_total) {
    if (!draft.empty() && is_stop_tok(draft.back())) break;
    const int cur_sz = static_cast<int>(draft.size());
    const bool at_cliff = (cur_sz == same_bkt_cap && same_bkt_cap < max_total);
    const int req_min_k = at_cliff ? cliff_k : 3;
    if (req_min_k > 12) break;
    const int L = static_cast<int>(seq.size());
    bool matched = false;
    const int k_max = std::min(12, L - 1);
    for (int k = k_max; k >= req_min_k && !matched; --k) {
      for (int j = L - k - 1; j >= 0; --j) {
        if (at_cliff && no_self_cliff && (j + k >= orig_lim)) continue;
        if (std::memcmp(&seq[static_cast<size_t>(j)], &seq[static_cast<size_t>(L - k)],
                        static_cast<size_t>(k) * sizeof(int32_t)) == 0) {
          const int32_t nxt = seq[static_cast<size_t>(j + k)];
          if (is_stop_tok(nxt)) { matched = false; break; }
          draft.push_back(nxt);
          seq.push_back(nxt);
          matched = true;
          break;
        }
      }
    }
    if (!matched) break;
  }
}

// Intra-request Pre-DFlash2 CPU Suffix Bypass (ported from VoltaXceed `VX_DFLASH2_PRE_SUFFIX=1`, 100% lossless).
engine::TreeWindow try_pre_suffix_bypass(const std::vector<int32_t>& hist,
                                         int32_t root_token,
                                         int max_draft,
                                         bool is_greedy,
                                         const std::function<bool(int32_t)>& is_stop_tok) {
  engine::TreeWindow tw;
  if (static_cast<int>(hist.size()) < 8 || max_draft < 4) return tw;
  const int min_m = is_greedy ? 5 : 6;
  const int req_len = std::max(4, std::min(max_draft, 12));

  std::vector<int32_t> seq;
  seq.reserve(hist.size() + 1 + static_cast<size_t>(max_draft));
  seq.insert(seq.end(), hist.begin(), hist.end());
  seq.push_back(root_token);
  const int orig_len = static_cast<int>(seq.size());

  int km = 0;
  const int jm = find_recent_kgram(seq.data(), orig_len, min_m, km);
  if (jm < 0) return tw;
  int cur_pos = jm + km;
  if (cur_pos >= orig_len - 1) return tw;

  std::vector<int32_t> chain;
  chain.reserve(static_cast<size_t>(max_draft));
  while (static_cast<int>(chain.size()) < max_draft && cur_pos < orig_len - 1) {
    const int32_t nxt = seq[static_cast<size_t>(cur_pos)];
    if (is_stop_tok(nxt)) break;
    chain.push_back(nxt);
    ++cur_pos;
  }
  if (static_cast<int>(chain.size()) < req_len) return tw;

  tw.tokens.push_back(root_token);
  tw.parent.push_back(-1);
  for (size_t i = 0; i < chain.size(); ++i) {
    tw.parent.push_back(static_cast<int32_t>(i));
    tw.tokens.push_back(chain[i]);
  }
  return tw;
}

bool collect_gpu_stop_ids(int32_t eos_id,
                          std::span<const int32_t> extra_eos_ids,
                          int32_t (&out_ids)[16],
                          int32_t& out_count) {
  out_count = 0;
  auto push_unique = [&](int32_t id) -> bool {
    if (id < 0) return true;
    for (int i = 0; i < out_count; ++i) {
      if (out_ids[i] == id) return true;
    }
    if (out_count >= 16) return false;
    out_ids[out_count++] = id;
    return true;
  };
  if (!push_unique(eos_id)) return false;
  for (int32_t e : extra_eos_ids) {
    if (!push_unique(e)) return false;
  }
  return true;
}

engine::GpuSpecInferSlotReq build_gpu_specinfer_req(
    int row_offset,
    const engine::TreeWindow& tree,
    const int32_t* node_stoch_step,
    int max_accept_draft,
    int early_reject_leaf,
    int early_reject_step,
    int sel_top_k,
    int sparse_draft_offset,
    float temperature,
    float top_p,
    int top_k,
    float min_p,
    const int32_t (&stop_ids)[16],
    int32_t num_stop_ids,
    const std::mt19937_64& rng) {
  engine::GpuSpecInferSlotReq req{};
  const int M = std::clamp(static_cast<int>(tree.tokens.size()), 1, engine::kMaxSpecWindow);
  req.row_offset = row_offset;
  req.node_count = M;
  req.max_accept_draft = max_accept_draft;
  req.early_reject_leaf = early_reject_leaf;
  req.early_reject_step = early_reject_step;
  req.sel_top_k = sel_top_k;
  req.sparse_draft_offset = sparse_draft_offset;
  req.top_k = top_k;
  req.temperature = temperature;
  req.top_p = top_p;
  req.min_p = min_p;
  req.num_stop_ids = num_stop_ids;
  for (int i = 0; i < num_stop_ids && i < 16; ++i) req.stop_ids[i] = stop_ids[i];
  for (int m = 0; m < M; ++m) {
    req.tokens[m] = tree.tokens[static_cast<size_t>(m)];
    req.parent[m] = tree.parent[static_cast<size_t>(m)];
    req.node_stoch_step[m] = node_stoch_step ? node_stoch_step[m] : -1;
  }
  std::mt19937_64 rng_probe = rng;
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const int n_draws = std::min(engine::kMaxSpecWindow * 2, M * 2 + 2);
  for (int k = 0; k < n_draws; ++k) {
    req.u_draws[k] = u01(rng_probe);
  }
  return req;
}

void unpack_gpu_specinfer_out(const engine::GpuSpecInferSlotOut& out,
                              std::mt19937_64& rng,
                              std::vector<int32_t>& accepted_nodes,
                              int32_t& bonus_tok) {
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const int used = std::clamp(out.u_consumed, 0, engine::kMaxSpecWindow * 2);
  for (int k = 0; k < used; ++k) {
    (void)u01(rng);
  }
  const int len = std::clamp(out.accepted_len, 1, engine::kMaxSpecWindow);
  accepted_nodes.assign(out.accepted_nodes, out.accepted_nodes + len);
  bonus_tok = out.bonus_tok;
}

}  // namespace

int verify_relaxed_from_topk20(const engine::TreeWindow& tree,
                               const engine::Top20Row* top20,
                               double eff_relax_r,
                               int max_accept_draft,
                               const std::function<bool(int32_t)>& is_stop_tok,
                               const std::function<bool(int32_t)>& is_protected_tok,
                               std::vector<int32_t>& accepted_nodes,
                               int32_t& bonus_tok) {
  static const bool mtp3_ru = [] {
    const char* s = getenv_bxd_or_vxd("BXD_MTP3_RUNNER_UP", "VXD_MTP3_RUNNER_UP", "VX_MTP3_RUNNER_UP");
    return s && std::atoi(s) != 0;
  }();

  accepted_nodes.clear();
  accepted_nodes.push_back(0);
  bonus_tok = -1;
  int relaxed_cnt = 0;
  const int M = static_cast<int>(tree.tokens.size());
  int cur_node = 0;

  while (true) {
    const auto& row = top20[cur_node];
    const int32_t am = row.ids[0];
    const float zmax = row.vals[0];

    auto passes = [&](int32_t tk) -> bool {
      if (is_protected_tok(am) || is_protected_tok(tk)) return false;
      if (!(eff_relax_r > 0.0) || !std::isfinite(zmax)) return false;
      for (int above = 0; above < engine::Top20Row::kK; ++above) {
        if (row.ids[above] < 0) break;
        if (row.ids[above] == tk) {
          const float zt = row.vals[above];
          if (!std::isfinite(zt)) return false;
          const double rel = std::exp(static_cast<double>(zt) - static_cast<double>(zmax));
          const double r_min = mtp3_ru ? 0.65 * eff_relax_r : eff_relax_r;
          return (rel >= eff_relax_r && above < engine::Top20Row::kK) || (mtp3_ru && above == 1 && rel >= r_min);
        }
      }
      return false;
    };

    int matched_child = -1;
    bool matched_relaxed = false;
    for (int c = cur_node + 1; c < M; ++c) {
      if (tree.parent[static_cast<size_t>(c)] == cur_node && tree.tokens[static_cast<size_t>(c)] == am) {
        matched_child = c;
        break;
      }
    }
    if (matched_child < 0 && eff_relax_r > 0.0) {
      for (int c = cur_node + 1; c < M; ++c) {
        if (tree.parent[static_cast<size_t>(c)] == cur_node && passes(tree.tokens[static_cast<size_t>(c)])) {
          matched_child = c;
          matched_relaxed = true;
          break;
        }
      }
    }

    if (matched_child >= 0 && static_cast<int>(accepted_nodes.size()) <= max_accept_draft) {
      const int32_t cand = tree.tokens[static_cast<size_t>(matched_child)];
      if (is_stop_tok(cand)) {
        bonus_tok = cand;
        break;
      }
      if (matched_relaxed) ++relaxed_cnt;
      accepted_nodes.push_back(matched_child);
      cur_node = matched_child;
    } else {
      bonus_tok = am;
      break;
    }
  }
  return relaxed_cnt;
}

void verify_specinfer_tree_sample(const engine::TreeWindow& tree,
                                  const float* target_logits,
                                  int V,
                                  float temperature,
                                  const int32_t* node_stoch_step,
                                  const int32_t* sparse_ids,
                                  const float* sparse_probs,
                                  int sel_top_k,
                                  const float* dense_chain_probs,
                                  int early_reject_leaf_node,
                                  int early_reject_step,
                                  int max_accept_draft,
                                  const std::function<bool(int32_t)>& is_stop_tok,
                                  std::mt19937_64& rng,
                                  std::vector<int32_t>& accepted_nodes,
                                  int32_t& bonus_tok,
                                  float top_p,
                                  int top_k,
                                  float min_p) {
  accepted_nodes.clear();
  accepted_nodes.push_back(0);
  bonus_tok = -1;

  const int M = static_cast<int>(tree.tokens.size());
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<float> p_orig;
  std::vector<float> p_rem;

  int cur_node = 0;
  while (true) {
    softmax_sample_probs(target_logits + static_cast<size_t>(cur_node) * V, V, temperature,
                         top_p, top_k, min_p, p_orig);
    p_rem = p_orig;

    // Collect children of `cur_node`: at most 1 stochastic child tested first, followed by deterministic children.
    int stoch_child = -1;
    std::vector<int> det_children;
    for (int c = cur_node + 1; c < M; ++c) {
      if (tree.parent[static_cast<size_t>(c)] != cur_node) continue;
      if (node_stoch_step && node_stoch_step[c] >= 0 && stoch_child < 0) {
        stoch_child = c;
      } else {
        det_children.push_back(c);
      }
    }

    int accepted_child = -1;
    bool resid_valid = true;

    if (stoch_child >= 0) {
      const int step = node_stoch_step[stoch_child];
      const int32_t cand = tree.tokens[static_cast<size_t>(stoch_child)];
      const float pt = (cand >= 0 && cand < V) ? p_rem[static_cast<size_t>(cand)] : 0.0f;
      float qd = 1.0f;
      if (sparse_ids && sparse_probs && sel_top_k > 0) {
        qd = 0.0f;
        const size_t sb = static_cast<size_t>(step) * sel_top_k;
        for (int j = 0; j < sel_top_k; ++j) {
          if (sparse_ids[sb + j] == cand) qd += sparse_probs[sb + j];
        }
      } else if (dense_chain_probs) {
        qd = (cand >= 0 && cand < V)
                 ? std::max(1e-12f, dense_chain_probs[static_cast<size_t>(step) * V + cand])
                 : 1e-12f;
      }

      if (qd <= 0.0f ? (pt > 0.0f) : (u01(rng) * static_cast<double>(qd) < static_cast<double>(pt))) {
        accepted_child = stoch_child;
      } else {
        if (sparse_ids && sparse_probs && sel_top_k > 0) {
          const size_t sb = static_cast<size_t>(step) * sel_top_k;
          resid_valid = subtract_sparse_q_and_normalize(p_rem, sparse_ids + sb, sparse_probs + sb, sel_top_k, V);
        } else if (dense_chain_probs) {
          resid_valid = subtract_dense_q_and_normalize(p_rem, dense_chain_probs + static_cast<size_t>(step) * V, V);
        } else {
          resid_valid = zero_point_and_normalize(p_rem, cand, V);
        }
      }
    }

    // SpecInfer Theorem 3.1 Stage 2..B: test deterministic point-mass backup children against normalized residual `p_rem`!
    if (accepted_child < 0 && resid_valid) {
      for (int dc : det_children) {
        const int32_t cand = tree.tokens[static_cast<size_t>(dc)];
        const float pr = (cand >= 0 && cand < V) ? p_rem[static_cast<size_t>(cand)] : 0.0f;
        if (pr > 0.0f && u01(rng) < static_cast<double>(pr)) {
          accepted_child = dc;
          break;
        }
        if (!zero_point_and_normalize(p_rem, cand, V)) {
          resid_valid = false;
          break;
        }
      }
    }

    if (accepted_child >= 0) {
      const int32_t cand = tree.tokens[static_cast<size_t>(accepted_child)];
      if (is_stop_tok(cand) || static_cast<int>(accepted_nodes.size()) > max_accept_draft) {
        bonus_tok = cand;
        return;
      }
      accepted_nodes.push_back(accepted_child);
      cur_node = accepted_child;
      continue;
    }

    // Leaf or all children rejected at `cur_node`:
    if (stoch_child < 0 && det_children.empty() &&
        early_reject_leaf_node == cur_node && early_reject_step >= 0 &&
        sparse_ids && sparse_probs && sel_top_k > 0) {
      const size_t sb = static_cast<size_t>(early_reject_step) * sel_top_k;
      resid_valid = subtract_sparse_q_and_normalize(p_rem, sparse_ids + sb, sparse_probs + sb, sel_top_k, V);
    }
    bonus_tok = sample_categorical(resid_valid ? p_rem : p_orig, rng);
    return;
  }
}

void build_dflash_verification_tree(const DFlashProposal& df_prop,
                                    const DFlashTreeBuildInput& in,
                                    const std::function<bool(int32_t)>& is_stop_tok,
                                    const std::function<double(int)>& estimate_verify_ms,
                                    engine::TreeWindow& tree,
                                    std::vector<JsonGrammarState>& node_states,
                                    std::vector<int32_t>& node_stoch_step,
                                    int& primary_chain_len,
                                    int& dflash2_early_reject_leaf,
                                    int& dflash2_early_reject_step) {
  const bool greedy = in.greedy;
  const bool has_grammar = (in.grammar != nullptr);
  const int win_budget = in.win_budget;

  tree.tokens.clear();
  tree.parent.clear();
  node_states.clear();
  if (static_cast<int>(node_stoch_step.size()) < engine::kMaxSpecWindow) {
    node_stoch_step.assign(engine::kMaxSpecWindow, -1);
  } else {
    std::fill(node_stoch_step.begin(), node_stoch_step.end(), -1);
  }
  primary_chain_len = 0;
  dflash2_early_reject_leaf = -1;
  dflash2_early_reject_step = -1;

  tree.tokens.push_back(in.cur_tok);
  tree.parent.push_back(-1);
  if (has_grammar) node_states.push_back(in.g_state);

  const int K_cap = std::min(win_budget - 1,
                             has_grammar && in.gram_jump_on ? (engine::kMaxSpecWindow - 1)
                                                            : static_cast<int>(df_prop.n_draft));
  std::array<JsonGrammarState, engine::kMaxSpecWindow> g_chain{};
  if (has_grammar) g_chain[0] = in.g_state;

  std::vector<int32_t> cand_toks;
  std::vector<float> cand_probs;
  std::vector<int32_t> cand_stoch;
  cand_toks.reserve(static_cast<size_t>(std::max(0, K_cap)));
  cand_probs.reserve(static_cast<size_t>(std::max(0, K_cap)));
  cand_stoch.reserve(static_cast<size_t>(std::max(0, K_cap)));

  int grammar_blocked_step = -1;
  bool chain_ends_with_stop = false;
  bool on_stoch_chain = !greedy;

  for (int step = 0; step < K_cap; ) {
    const bool have_df = (step < df_prop.n_draft);
    const int32_t d_out = have_df ? df_prop.toks[step] : -1;
    bool primary_ok = have_df;
    if (primary_ok && has_grammar) {
      primary_ok = is_stop_tok(d_out)
                       ? in.grammar->can_end(g_chain[static_cast<size_t>(step)])
                       : in.grammar->is_token_allowed(g_chain[static_cast<size_t>(step)], d_out);
    }
    if (primary_ok) {
      if (is_stop_tok(d_out)) {
        if (!greedy && on_stoch_chain) {
          cand_toks.push_back(d_out);
          cand_probs.push_back(df_prop.probs[step]);
          cand_stoch.push_back(step);
          chain_ends_with_stop = true;
          if (has_grammar) g_chain[static_cast<size_t>(step + 1)] = g_chain[static_cast<size_t>(step)];
        }
        break;
      }
      cand_toks.push_back(d_out);
      cand_probs.push_back(df_prop.probs[step]);
      cand_stoch.push_back(on_stoch_chain ? step : -1);
      if (has_grammar) {
        g_chain[static_cast<size_t>(step + 1)] = in.grammar->advance(g_chain[static_cast<size_t>(step)], d_out);
      }
      ++step;
      continue;
    }

    if (!has_grammar) break;

    // Grammar-guided rescue: (a) Full Top-16 DFlash-2 candidate scan (greedy), then (b) Lossless Grammar Jump-Forward!
    int32_t rescued = -1;
    if (greedy && have_df && in.df_sparse_ids != nullptr && in.sel_top_k > 0) {
      const size_t sb = static_cast<size_t>(step) * static_cast<size_t>(in.sel_top_k);
      for (int j = 0; j < in.sel_top_k; ++j) {
        const int32_t cid = in.df_sparse_ids[sb + static_cast<size_t>(j)];
        if (cid >= 0 && !is_stop_tok(cid) &&
            in.grammar->is_token_allowed(g_chain[static_cast<size_t>(step)], cid)) {
          rescued = cid;
          break;
        }
      }
    }
    if (rescued >= 0) {
      cand_toks.push_back(rescued);
      cand_probs.push_back(0.72f);
      cand_stoch.push_back(-1);
      g_chain[static_cast<size_t>(step + 1)] = in.grammar->advance(g_chain[static_cast<size_t>(step)], rescued);
      on_stoch_chain = false;
      ++step;
      continue;
    }

    if (in.gram_jump_on && (greedy || !on_stoch_chain || !have_df)) {
      const auto jf = in.grammar->forced_tokens(g_chain[static_cast<size_t>(step)], K_cap - step);
      if (!jf.empty()) {
        on_stoch_chain = false;
        bool hit_stop = false;
        for (int32_t ft : jf) {
          if (step >= K_cap) break;
          if (is_stop_tok(ft)) {
            hit_stop = true;
            break;
          }
          cand_toks.push_back(ft);
          cand_probs.push_back(0.995f);
          cand_stoch.push_back(-1);
          g_chain[static_cast<size_t>(step + 1)] = in.grammar->advance(g_chain[static_cast<size_t>(step)], ft);
          ++step;
        }
        if (hit_stop) break;
        continue;
      }
    }

    if (on_stoch_chain && have_df) {
      grammar_blocked_step = step;
    }
    break;
  }

  const int K_valid = static_cast<int>(cand_toks.size());

  // CRITICAL (`T > 0` SpecInfer Unbiasedness):
  // At `!greedy` (`temperature > 0.0f`), `df_prop.probs[step]` and `df_prop.alt_prob[step]` depend on the realized
  // stochastic sample `chosen_k`. Pruning the primary chain based on a realized draw's probability selectively keeps
  // high-probability samples and drops low-probability samples before rejection sampling against unpruned `q`.
  // Therefore `!greedy` ALWAYS takes the unpruned linear chain path (`in.force_full_chain || !greedy`).
  if (K_valid == 0) {
    if (!greedy && grammar_blocked_step == 0) {
      dflash2_early_reject_step = 0;
    }
  } else if (in.force_full_chain || !greedy) {
    for (int step = 0; step < K_valid; ++step) {
      const int nid = static_cast<int>(tree.tokens.size());
      tree.parent.push_back(nid - 1);
      tree.tokens.push_back(cand_toks[static_cast<size_t>(step)]);
      node_stoch_step[static_cast<size_t>(nid)] = cand_stoch[static_cast<size_t>(step)];
      if (has_grammar) node_states.push_back(g_chain[static_cast<size_t>(step + 1)]);
    }
    primary_chain_len = K_valid;
    if (!greedy && grammar_blocked_step == K_valid) {
      dflash2_early_reject_leaf = K_valid;
      dflash2_early_reject_step = K_valid;
    }
  } else {
    // Greedy (`T == 0.0`) Bucket-Cost + Multi-Branch EV Optimizer:
    const double gamma = (in.eff_relax_r > 0.0f)
                             ? (in.prose_now ? 0.78 : 0.72)
                             : (in.prose_now ? 1.25 : 1.12);
    const double kMinBranchEv = (win_budget > 16) ? 0.00025 : 0.002;

    double cal_alpha = 1.0;
    double cal_exp = 1.0;
    double root_br_boost = 1.0;
    double step1_br_boost = 1.0;
    if (in.eff_relax_r <= 0.0f && in.cal_obs >= 2 && (in.ema_pred_p0 - in.ema_true_hit0) >= 0.08) {
      if (in.ema_pred_p0 >= 0.72) {
        const double raw_ratio = in.ema_true_hit0 / std::max(0.25, in.ema_pred_p0);
        cal_alpha = std::clamp(raw_ratio, 0.76, 1.0);
        const double p0_raw = clamp_prob_d(cand_probs[0]);
        const double p0_cal = std::clamp(p0_raw * cal_alpha, 0.25, 0.98);
        const double miss_cal = std::max(0.05, 1.0 - p0_cal);
        double sum_br_raw = 0.0;
        for (int rk = 1; rk < DFlashProposal::kRootTopK; ++rk) {
          if (df_prop.root_rank_tok[rk] < 0) break;
          sum_br_raw += std::pow(clamp_prob_d(df_prop.root_rank_prob[rk]), 0.70);
        }
        if (sum_br_raw > 1e-6) {
          root_br_boost = std::clamp((miss_cal * 0.75) / sum_br_raw, 1.0, 2.2);
        }
      } else if (in.ema_pred_p0 >= 0.40 && in.ema_true_hit0 < 0.54) {
        const double p_e = std::clamp(in.ema_pred_p0, 0.25, 0.72);
        const double h_e = std::clamp(in.ema_true_hit0, 0.12, p_e - 0.01);
        cal_exp = std::clamp(std::log(h_e) / std::log(p_e), 1.0, 2.2);
        const double p0_raw = clamp_prob_d(cand_probs[0]);
        const double p0_cal = std::clamp(std::pow(p0_raw, cal_exp), 0.15, 0.985);
        const double miss_cal = std::max(0.05, 1.0 - p0_cal);
        double sum_br_raw = 0.0;
        for (int rk = 1; rk < DFlashProposal::kRootTopK; ++rk) {
          if (df_prop.root_rank_tok[rk] < 0) break;
          sum_br_raw += std::pow(clamp_prob_d(df_prop.root_rank_prob[rk]), 0.70);
        }
        if (sum_br_raw > 1e-6) {
          root_br_boost = std::clamp((miss_cal * 0.90) / sum_br_raw, 1.0, 3.0);
        }
        step1_br_boost = std::clamp(1.0 + (cal_exp - 1.0) * 0.65, 1.0, 1.8);
      }
    }

    auto cal_prob = [&](float p_raw) -> double {
      const double p = clamp_prob_d(p_raw);
      return (cal_exp > 1.0) ? std::clamp(std::pow(p, cal_exp), 1e-6, 0.995)
                             : std::clamp(p * cal_alpha, 1e-6, 0.995);
    };

    std::array<double, engine::kMaxSpecWindow> reach{};
    reach[0] = 1.0;
    for (int s = 0; s < K_valid; ++s) {
      reach[static_cast<size_t>(s + 1)] = reach[static_cast<size_t>(s)] * cal_prob(cand_probs[static_cast<size_t>(s)]);
    }
    const int eff_win_budget =
        (win_budget > 16 && !in.prose_now && K_valid <= 15) ? 16 : win_budget;
    const double br_gamma =
        (cal_exp > 1.15) ? 1.0 : ((in.prose_now && eff_win_budget > 16 && in.eff_relax_r <= 0.0f) ? 1.0 : gamma);
    const double eff_min_branch_ev =
        (cal_exp > 1.15) ? 0.002 : ((eff_win_budget > 16) ? kMinBranchEv : 0.002);

    struct BranchFam {
      int parent_step = 0;
      int len = 0;
      int32_t tok[3] = {-1, -1, -1};
      double ev[3] = {0.0, 0.0, 0.0};
      JsonGrammarState gst[3] = {};
    };
    std::vector<BranchFam> fams;
    fams.reserve(32);

    auto fam_sib_exists = [&](int p_step, int32_t t0) -> bool {
      if (p_step < K_valid && cand_toks[static_cast<size_t>(p_step)] == t0) return true;
      for (const auto& ef : fams) {
        if (ef.parent_step == p_step && ef.tok[0] == t0) return true;
      }
      return false;
    };

    auto try_build_fam = [&](int p_step, int32_t t0, float p0,
                             int32_t t1, float p1, int32_t t2, float p2,
                             bool allow_low_ev = false) {
      if (t0 < 0 || is_stop_tok(t0) || fam_sib_exists(p_step, t0)) return;
      JsonGrammarState gs0 = has_grammar ? g_chain[static_cast<size_t>(p_step)] : JsonGrammarState{};
      if (has_grammar && !in.grammar->is_token_allowed(gs0, t0)) return;
      const double eff_p0 = (p_step == 0 && root_br_boost > 1.0)
                                ? std::min(0.85, std::pow(clamp_prob_d(p0), 0.70) * root_br_boost)
                                : ((p_step == 1 && step1_br_boost > 1.0)
                                       ? std::min(0.75, std::pow(clamp_prob_d(p0), 0.80) * step1_br_boost)
                                       : clamp_prob_d(p0));
      const double pq0 = reach[static_cast<size_t>(p_step)] * clamp_prob_d(eff_p0);
      const double ev0 = std::pow(pq0, br_gamma);
      if (!allow_low_ev && ev0 < eff_min_branch_ev) return;

      BranchFam bf;
      bf.parent_step = p_step;
      bf.tok[0] = t0;
      bf.ev[0] = ev0;
      if (has_grammar) bf.gst[0] = in.grammar->advance(gs0, t0);
      bf.len = 1;

      if (t1 >= 0 && !is_stop_tok(t1) &&
          (!has_grammar || in.grammar->is_token_allowed(bf.gst[0], t1))) {
        const double pq1 = pq0 * cal_prob(p1);
        const double ev1 = std::pow(pq1, br_gamma);
        if (allow_low_ev || ev1 >= eff_min_branch_ev) {
          bf.tok[1] = t1;
          bf.ev[1] = ev1;
          if (has_grammar) bf.gst[1] = in.grammar->advance(bf.gst[0], t1);
          bf.len = 2;

          if (t2 >= 0 && !is_stop_tok(t2) &&
              (!has_grammar || in.grammar->is_token_allowed(bf.gst[1], t2))) {
            const double pq2 = pq1 * cal_prob(p2);
            const double ev2 = std::pow(pq2, br_gamma);
            if (allow_low_ev || ev2 >= eff_min_branch_ev) {
              bf.tok[2] = t2;
              bf.ev[2] = ev2;
              if (has_grammar) bf.gst[2] = in.grammar->advance(bf.gst[1], t2);
              bf.len = 3;
            }
          }
        }
      }
      fams.push_back(bf);
    };

    const int max_fork_step = std::min({K_valid, static_cast<int>(df_prop.n_draft), (eff_win_budget > 16) ? 14 : 8});
    for (int p = 0; p < max_fork_step; ++p) {
      if (chain_ends_with_stop && p == K_valid - 1) break;
      if (has_grammar && cand_toks[static_cast<size_t>(p)] != df_prop.toks[p]) continue;
      try_build_fam(p, df_prop.alt_tok[p], df_prop.alt_prob[p],
                    df_prop.alt_cont1[p], df_prop.alt_cont1_prob[p],
                    df_prop.alt_cont2[p], df_prop.alt_cont2_prob[p],
                    /*allow_low_ev=*/(eff_win_budget > 16 ? (p <= 3) : (p <= 1)));
      if (p == 0) {
        for (int rk = 2; rk < DFlashProposal::kRootTopK; ++rk) {
          const int32_t rt = df_prop.root_rank_tok[rk];
          if (rt < 0) break;
          const int32_t rc1 = (rk < 12) ? df_prop.root_rank_cont1[rk] : -1;
          const float rp1 = (rk < 12) ? df_prop.root_rank_cont1_prob[rk] : 0.0f;
          const int32_t rc2 = (rk < 8) ? df_prop.root_rank_cont2[rk] : -1;
          const float rp2 = (rk < 8) ? df_prop.root_rank_cont2_prob[rk] : 0.0f;
          try_build_fam(0, rt, df_prop.root_rank_prob[rk], rc1, rp1, rc2, rp2, /*allow_low_ev=*/true);
        }
      } else if (p == 1) {
        for (int rk = 2; rk < DFlashProposal::kStep1TopK; ++rk) {
          const int32_t st = df_prop.step1_rank_tok[rk];
          if (st < 0) break;
          try_build_fam(1, st, df_prop.step1_rank_prob[rk],
                        df_prop.step1_rank_cont1[rk], df_prop.step1_rank_cont1_prob[rk],
                        -1, 0.0f, /*allow_low_ev=*/true);
        }
      } else if (p == 2 && eff_win_budget > 16 && cal_exp <= 1.15) {
        for (int rk = 2; rk < DFlashProposal::kStep2TopK; ++rk) {
          const int32_t st = df_prop.step2_rank_tok[rk];
          if (st < 0) break;
          try_build_fam(2, st, df_prop.step2_rank_prob[rk], -1, 0.0f, -1, 0.0f, /*allow_low_ev=*/false);
        }
      } else if (p == 3 && eff_win_budget > 16 && cal_exp <= 1.15) {
        for (int rk = 2; rk < DFlashProposal::kStep3TopK; ++rk) {
          const int32_t st = df_prop.step3_rank_tok[rk];
          if (st < 0) break;
          try_build_fam(3, st, df_prop.step3_rank_prob[rk], -1, 0.0f, -1, 0.0f, /*allow_low_ev=*/false);
        }
      }
    }

    const double dms = std::max(0.5, in.dms);
    int cand_buckets[3];
    int n_cb = 0;
    for (int raw_b : {8, 16, 32}) {
      const int b = std::min(raw_b, eff_win_budget);
      if (b >= 2 && (n_cb == 0 || cand_buckets[n_cb - 1] != b)) {
        cand_buckets[n_cb++] = b;
      }
    }

    double best_score = -1.0;
    int best_B = cand_buckets[std::max(0, n_cb - 1)];
    int best_L = std::min(K_valid, eff_win_budget - 1);
    std::vector<int> best_take(fams.size(), 0);
    std::vector<int> cur_take(fams.size(), 0);

    for (int bi = 0; bi < n_cb; ++bi) {
      const int B = cand_buckets[bi];
      const int L_max = std::min(K_valid, B - 1);
      const int L_min = (cal_exp > 1.15 && reach[2] < 0.25)
                            ? ((B >= 8 && L_max >= 2 && reach[1] >= 0.25) ? 2 : 1)
                            : ((B >= 8 && L_max >= 3 && reach[1] >= 0.25) ? 3 : 1);
      for (int L = L_min; L <= L_max; ++L) {
        double e_tau = 1.0;
        for (int s = 0; s < L; ++s) {
          e_tau += std::pow(reach[static_cast<size_t>(s + 1)], gamma);
        }
        std::fill(cur_take.begin(), cur_take.end(), 0);
        const int free_slots = (B - 1) - L;
        int used_extra = 0;
        for (int sl = 0; sl < free_slots; ++sl) {
          int best_f = -1;
          double best_ev = -1.0;
          for (size_t fi = 0; fi < fams.size(); ++fi) {
            if (fams[fi].parent_step >= L) continue;
            const int d = cur_take[fi];
            if (d < fams[fi].len && fams[fi].ev[d] > best_ev) {
              best_ev = fams[fi].ev[d];
              best_f = static_cast<int>(fi);
            }
          }
          if (best_f < 0) break;
          cur_take[static_cast<size_t>(best_f)] += 1;
          e_tau += best_ev;
          ++used_extra;
        }
        const int actual_rows = 1 + L + used_extra;
        const double cost_ms = estimate_verify_ms(actual_rows) + dms + 0.20;
        const double score = e_tau / cost_ms;
        if (score > best_score) {
          best_score = score;
          best_B = B;
          best_L = L;
          best_take = cur_take;
        }
      }
    }

    std::vector<int32_t> final_chain(cand_toks.begin(), cand_toks.begin() + best_L);
    int total_branch_nodes = 0;
    for (size_t fi = 0; fi < fams.size(); ++fi) {
      if (fams[fi].parent_step < best_L) total_branch_nodes += best_take[fi];
    }
    if (!has_grammar && in.dflash_suffix_on && in.suffix_drafter != nullptr && best_L >= 3) {
      const int max_sfx_cap = std::max(best_L, (eff_win_budget - 1) - total_branch_nodes);
      if (static_cast<int>(final_chain.size()) < max_sfx_cap) {
        apply_suffix_extend(in.suffix_drafter->history().data(),
                            static_cast<int>(in.suffix_drafter->history().size()),
                            in.cur_tok, is_stop_tok, max_sfx_cap, final_chain, best_B);
      }
    }

    const int final_L = static_cast<int>(final_chain.size());
    for (int step = 0; step < final_L; ++step) {
      const int nid = static_cast<int>(tree.tokens.size());
      tree.parent.push_back(nid - 1);
      tree.tokens.push_back(final_chain[static_cast<size_t>(step)]);
      node_stoch_step[static_cast<size_t>(nid)] = -1;
      if (has_grammar) node_states.push_back(g_chain[static_cast<size_t>(step + 1)]);
    }
    primary_chain_len = final_L;

    std::vector<int> fam_last_nid(fams.size(), -1);
    for (size_t fi = 0; fi < fams.size(); ++fi) {
      const int tk = best_take[fi];
      if (tk <= 0 || fams[fi].parent_step >= best_L) continue;
      int cur_p = fams[fi].parent_step;
      for (int d = 0; d < tk && static_cast<int>(tree.tokens.size()) < eff_win_budget; ++d) {
        const int nid = static_cast<int>(tree.tokens.size());
        tree.parent.push_back(cur_p);
        tree.tokens.push_back(fams[fi].tok[d]);
        node_stoch_step[static_cast<size_t>(nid)] = -1;
        if (has_grammar) node_states.push_back(fams[fi].gst[d]);
        cur_p = nid;
      }
      fam_last_nid[fi] = cur_p;
    }

    if (in.recycling != nullptr && !has_grammar && tree.tokens.size() >= 2) {
      const int cur_m = static_cast<int>(tree.tokens.size());
      const int hw_tile_cap = std::min(eff_win_budget, std::max(best_B, (cur_m <= 8) ? 8 : ((cur_m <= 16) ? 16 : 32)));
      auto has_child = [&](int p_nid, int32_t tk) -> bool {
        for (size_t i = static_cast<size_t>(p_nid + 1); i < tree.tokens.size(); ++i) {
          if (tree.parent[i] == p_nid && tree.tokens[i] == tk) return true;
        }
        return false;
      };
      for (int p = 0; p <= final_L && static_cast<int>(tree.tokens.size()) < hw_tile_cap; ++p) {
        const int32_t tok_p = tree.tokens[static_cast<size_t>(p)];
        const int32_t prev_p = (p == 0) ? in.prev_root_tok : tree.tokens[static_cast<size_t>(p - 1)];
        const auto prop = in.recycling->propose_continuation(tok_p, prev_p, 0.0f, -1, 0.45f);
        if (prop.source != TokenRecyclingCache::kNone && prop.top1 >= 0 &&
            !is_stop_tok(prop.top1) && !has_child(p, prop.top1)) {
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(p);
          tree.tokens.push_back(prop.top1);
          node_stoch_step[static_cast<size_t>(nid)] = -1;
          if (static_cast<int>(tree.tokens.size()) < hw_tile_cap &&
              (prop.source == TokenRecyclingCache::kCarryover || prop.source == TokenRecyclingCache::kTrigram)) {
            const auto prop2 = in.recycling->propose_continuation(prop.top1, tok_p, 0.0f, -1, 0.45f);
            if (prop2.source != TokenRecyclingCache::kNone && prop2.top1 >= 0 && !is_stop_tok(prop2.top1)) {
              const int nid2 = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(nid);
              tree.tokens.push_back(prop2.top1);
              node_stoch_step[static_cast<size_t>(nid2)] = -1;
            }
          }
        }
      }
    }

    if (tree.tokens.size() >= 2) {
      const int cur_m = static_cast<int>(tree.tokens.size());
      const int hw_tile_cap = std::min(eff_win_budget, std::max(best_B, (cur_m <= 8) ? 8 : ((cur_m <= 16) ? 16 : 32)));
      auto has_child = [&](int p_nid, int32_t tk) -> bool {
        for (size_t i = static_cast<size_t>(p_nid + 1); i < tree.tokens.size(); ++i) {
          if (tree.parent[i] == p_nid && tree.tokens[i] == tk) return true;
        }
        return false;
      };
      int chain_tail_step = (final_L == best_L) ? best_L : K_valid;
      int chain_tail_nid = final_L;
      while (static_cast<int>(tree.tokens.size()) < hw_tile_cap) {
        int best_f = -1;
        double best_ev = -1.0;
        for (size_t fi = 0; fi < fams.size(); ++fi) {
          if (fams[fi].parent_step >= best_L) continue;
          const int d = best_take[fi];
          if (d >= fams[fi].len) continue;
          const int parent_nid = (d == 0) ? fams[fi].parent_step : fam_last_nid[fi];
          if (parent_nid < 0 || has_child(parent_nid, fams[fi].tok[d])) {
            best_take[fi] = fams[fi].len;
            continue;
          }
          if (fams[fi].ev[d] > best_ev) {
            best_ev = fams[fi].ev[d];
            best_f = static_cast<int>(fi);
          }
        }
        if (chain_tail_step < K_valid && has_child(chain_tail_nid, cand_toks[static_cast<size_t>(chain_tail_step)])) {
          chain_tail_step = K_valid;
        }
        const double tail_ev = (chain_tail_step < K_valid)
                                   ? std::pow(reach[static_cast<size_t>(chain_tail_step + 1)], gamma)
                                   : -1.0;
        if (best_f < 0 && tail_ev < 0.0) break;
        if (tail_ev >= best_ev && chain_tail_step < K_valid) {
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(chain_tail_nid);
          tree.tokens.push_back(cand_toks[static_cast<size_t>(chain_tail_step)]);
          node_stoch_step[static_cast<size_t>(nid)] = -1;
          if (has_grammar) node_states.push_back(g_chain[static_cast<size_t>(chain_tail_step + 1)]);
          chain_tail_nid = nid;
          ++chain_tail_step;
          primary_chain_len = std::max(primary_chain_len, chain_tail_step);
        } else {
          const int d = best_take[static_cast<size_t>(best_f)];
          const int parent_nid = (d == 0) ? fams[static_cast<size_t>(best_f)].parent_step
                                          : fam_last_nid[static_cast<size_t>(best_f)];
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(parent_nid);
          tree.tokens.push_back(fams[static_cast<size_t>(best_f)].tok[d]);
          node_stoch_step[static_cast<size_t>(nid)] = -1;
          if (has_grammar) node_states.push_back(fams[static_cast<size_t>(best_f)].gst[d]);
          fam_last_nid[static_cast<size_t>(best_f)] = nid;
          best_take[static_cast<size_t>(best_f)] += 1;
        }
      }
    }
  }
}

SpecResult generate_speculative(engine::HybridDenseEngine& target,
                                engine::HybridDenseEngine* companion_drafter,
                                std::span<const int32_t> prompt,
                                int max_new_tokens,
                                int32_t eos_id,
                                const SpecConfig& cfg,
                                DFlashDrafter* dflash_drafter) {
  if (prompt.empty()) vx::fail("generate_speculative: empty prompt");
  SpecResult res;
  if (max_new_tokens <= 0) return res;

  const int cand_reuse = engine::clamp_gemma4_boundary_outside_mm_spans(
      target.spec().family, cfg.reuse_prefix_len, /*align_step=*/1, cfg.mm_spans);
  int reuse_n = 0;
  if (cand_reuse > 0 &&
      cand_reuse < static_cast<int>(prompt.size()) &&
      target.can_reuse_kv_prefix(cand_reuse) &&
      (!companion_drafter || companion_drafter->can_reuse_kv_prefix(cand_reuse)) &&
      (!dflash_drafter || dflash_drafter->can_reuse_kv_prefix(cand_reuse))) {
    reuse_n = cand_reuse;
    target.truncate_kv(reuse_n);
    if (companion_drafter) companion_drafter->truncate_kv(reuse_n);
    if (dflash_drafter) dflash_drafter->truncate_kv(reuse_n);
  } else {
    target.reset_kv();
    if (companion_drafter) companion_drafter->reset_kv();
    if (dflash_drafter) dflash_drafter->reset_kv();
  }

  if (dflash_drafter) {
    // When every DFlash layer is sliding-window (e.g. Muse-Glimmer 5/5 SWA), tokens strictly before
    // `prompt.size() - swa_ring_cap` would be overwritten inside the SWA ring before decoding begins:
    // skip their drafter tap packing & ingest (+12-28% long-context prefill speedup, 100% lossless!).
    const int swa_tail_keep = dflash_drafter->swa_tail_keep_tokens();
    const int min_tap_pos =
        (swa_tail_keep > 0 && static_cast<int>(prompt.size()) > swa_tail_keep)
            ? std::max(reuse_n, static_cast<int>(prompt.size()) - swa_tail_keep)
            : 0;
    target.configure_target_taps(
        dflash_drafter->spec().target_layer_ids,
        [dflash_drafter](const uint16_t* d_taps, int start_pos, int count) {
          dflash_drafter->ingest_contiguous_taps(d_taps, start_pos, count);
        },
        min_tap_pos);
  }
  struct TapCallbackCleanup {
    engine::HybridDenseEngine& tgt;
    DFlashDrafter* df;
    ~TapCallbackCleanup() {
      if (df) tgt.configure_target_taps(df->spec().target_layer_ids, {}, 0);
    }
  } tap_cleanup{target, dflash_drafter};

  const int V = target.spec().n_vocab;
  if (companion_drafter && companion_drafter->spec().n_vocab != V) {
    vx::fail("generate_speculative: companion drafter n_vocab ({}) != target n_vocab ({})",
             companion_drafter->spec().n_vocab, V);
  }
  const bool greedy = (cfg.temperature <= 0.0f);
  const JsonSchemaGrammar* active_grammar = cfg.grammar;
  const bool has_dyn_grammar = static_cast<bool>(cfg.on_grammar_switch);
  const bool use_logit_mods = has_logit_modifiers(cfg);
  const bool want_logprobs = cfg.collect_logprobs;
  const int top_lp_k = std::clamp(cfg.top_logprobs, 0, engine::Top20Row::kK);
  const int M_cap = std::clamp(cfg.window_size, 1, engine::kMaxSpecWindow);
  std::mt19937_64 rng(cfg.seed);
  std::unordered_map<int32_t, int> gen_counts;
  std::unordered_set<int32_t> seen_all;
  if (std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f) {
    seen_all.reserve(prompt.size() + static_cast<size_t>(std::min(max_new_tokens, 4096)));
    for (int32_t t : prompt) seen_all.insert(t);
  }
  auto record_generated_tok = [&](int32_t tok) {
    if (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f) {
      gen_counts[tok] += 1;
    }
    if (std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f) {
      seen_all.insert(tok);
    }
  };
  auto is_stop_tok = [&](int32_t t) -> bool {
    if (eos_id >= 0 && t == eos_id) return true;
    for (int32_t e : cfg.extra_eos_ids) if (e >= 0 && t == e) return true;
    return false;
  };
  auto is_protected_tok = [&](int32_t t) -> bool {
    if (is_stop_tok(t)) return true;
    if (cfg.tokenizer && cfg.tokenizer->is_special(t)) return true;
    return false;
  };
  auto deliver_tok = [&](int32_t tok, const TokenLogprob* lp_ptr) -> bool {
    if (cfg.on_token_ex) {
      if (!cfg.on_token_ex(tok, lp_ptr)) return false;
    }
    if (cfg.on_token) {
      if (!cfg.on_token(tok)) return false;
    }
    return true;
  };

  ProseState prose_state(cfg.tokenizer ? ProseTable::from_tokenizer(*cfg.tokenizer) : nullptr);
  AdaptiveRelaxState adaptive_relax;
  const bool force_full_chain = []() {
    const char* s = getenv_bxd_or_vxd("BXD_DFLASH_FULL_CHAIN", "VXD_DFLASH_FULL_CHAIN");
    return s && std::atoi(s) != 0;
  }();
  const bool pre_suffix_on = []() {
    const char* s = getenv_bxd_or_vxd("BXD_DFLASH2_PRE_SUFFIX", "VXD_DFLASH2_PRE_SUFFIX", "VX_DFLASH2_PRE_SUFFIX");
    return !s || std::atoi(s) != 0;
  }();
  const bool dflash_suffix_on = []() {
    const char* s = getenv_bxd_or_vxd("BXD_DFLASH2_SUFFIX", "VXD_DFLASH2_SUFFIX", "VX_DFLASH2_SUFFIX");
    return !s || std::atoi(s) != 0;
  }();
  const bool gram_jump_on = []() {
    const char* s = getenv_bxd_or_vxd("BXD_GRAMMAR_JUMP", "VXD_GRAMMAR_JUMP", "VX_GRAMMAR_JUMP");
    return !s || std::atoi(s) != 0;
  }();
  const bool dflash_chain2_on = []() {
    const char* s = getenv_bxd_or_vxd("BXD_DFLASH2_CHAIN2", "VXD_DFLASH2_CHAIN2");
    return s && std::atoi(s) != 0;
  }();
  const bool spec_trace = []() {
    const char* s = getenv_bxd_or_vxd("BXD_SPEC_TRACE", "VXD_SPEC_TRACE");
    return s && std::atoi(s) != 0;
  }();
  const int recycling_mode = env_token_recycling_mode();
  std::unique_ptr<TokenRecyclingCache> recycling;
  if (recycling_mode > 0 && greedy && active_grammar == nullptr && !has_dyn_grammar) {
    recycling = std::make_unique<TokenRecyclingCache>();
    recycling->ingest_prompt(prompt.data(), prompt.size());
  }

  JsonGrammarState g_state = (active_grammar != nullptr) ? active_grammar->start_state() : JsonGrammarState{};
  std::vector<float> p_buf;

  if (cfg.is_cancelled && cfg.is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  int32_t gpu_stop_ids[16] = {};
  int32_t num_gpu_stop_ids = 0;
  const bool can_gpu_stop_ids = collect_gpu_stop_ids(eos_id, cfg.extra_eos_ids, gpu_stop_ids, num_gpu_stop_ids);

  const auto tp0 = std::chrono::steady_clock::now();
  const auto pf_span = prompt.subspan(static_cast<size_t>(reuse_n));
  res.reused_prefix_tokens = reuse_n;
  res.prefilled_tokens = static_cast<int>(pf_span.size());
  const bool pf_use_gpu_sample =
      (!greedy) && (!want_logprobs) && (active_grammar == nullptr) && (!use_logit_mods) &&
      target.supports_gpu_specinfer() && can_gpu_stop_ids;
  const bool pf_need_host_logits = (!greedy && !pf_use_gpu_sample) || (active_grammar != nullptr) || use_logit_mods;
  std::vector<float> first_logits(pf_need_host_logits ? static_cast<size_t>(V) : 0);
  engine::Top20Row first_top20{};
  std::vector<engine::MultimodalEmbedSpan> pf_mm_spans;
  if (!cfg.mm_spans.empty()) {
    const int pf_lo = reuse_n;
    const int pf_hi = static_cast<int>(prompt.size());
    const int embd = target.spec().n_embd;
    for (const auto& sp : cfg.mm_spans) {
      if (sp.num_tokens <= 0) continue;
      if (!sp.embeds_f32) {
        vx::fail("generate_speculative: null multimodal embeds_f32 span");
      }
      if (sp.hidden_size > 0 && sp.hidden_size != embd) {
        vx::fail("generate_speculative: multimodal hidden_size ({}) != target n_embd ({})",
                 sp.hidden_size, embd);
      }
      const size_t full_need = static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(embd);
      if (sp.num_elems > 0 && sp.num_elems < full_need) {
        vx::fail("generate_speculative: multimodal embeds buffer too small ({} < {})",
                 sp.num_elems, full_need);
      }
      if (sp.token_offset < 0 ||
          static_cast<size_t>(sp.token_offset) + static_cast<size_t>(sp.num_tokens) > prompt.size()) {
        vx::fail("generate_speculative: multimodal span [{}, {}) out of prompt bounds ({})",
                 sp.token_offset, sp.token_offset + sp.num_tokens, prompt.size());
      }
      const int lo = std::max(pf_lo, sp.token_offset);
      const int hi = std::min(pf_hi, sp.token_offset + sp.num_tokens);
      if (lo < hi) {
        const size_t row_skip = static_cast<size_t>(lo - sp.token_offset);
        const size_t skip_elems = row_skip * static_cast<size_t>(embd);
        const size_t rem_elems = (sp.num_elems > 0)
                                     ? (sp.num_elems - skip_elems)
                                     : (static_cast<size_t>(hi - lo) * static_cast<size_t>(embd));
        pf_mm_spans.push_back(engine::MultimodalEmbedSpan{
            lo - pf_lo,
            hi - lo,
            sp.embeds_f32 + skip_elems,
            (sp.hidden_size > 0) ? sp.hidden_size : embd,
            rem_elems,
        });
      }
    }
  }
  const bool pf_want_top20 = want_logprobs && !pf_need_host_logits;
  int32_t cur_tok = target.prefill(pf_span,
                                   pf_need_host_logits ? first_logits.data() : nullptr,
                                   pf_mm_spans,
                                   pf_want_top20 ? &first_top20 : nullptr,
                                   pf_want_top20);
  if (use_logit_mods) {
    apply_logit_modifiers(first_logits.data(), V, cfg, gen_counts, seen_all);
    if (greedy && active_grammar == nullptr) cur_tok = argmax_logits(first_logits.data(), V);
  }
  if (active_grammar != nullptr) {
    const int32_t g_top = active_grammar->mask_logits(g_state, first_logits.data(), V);
    if (greedy) cur_tok = g_top;
  }
  if (!greedy) {
    if (pf_use_gpu_sample) {
      engine::TreeWindow dummy_pf_tree;
      dummy_pf_tree.tokens = {prompt.back()};
      dummy_pf_tree.parent = {-1};
      const engine::GpuSpecInferSlotReq pf_req = build_gpu_specinfer_req(
          /*row_offset=*/0, dummy_pf_tree, nullptr, /*max_accept_draft=*/0,
          /*early_reject_leaf=*/-1, /*early_reject_step=*/-1,
          /*sel_top_k=*/0, /*sparse_draft_offset=*/-1,
          cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p,
          gpu_stop_ids, num_gpu_stop_ids, rng);
      engine::GpuSpecInferSlotOut pf_out{};
      if (!target.verify_specinfer_trees_gpu(std::span<const engine::GpuSpecInferSlotReq>(&pf_req, 1), {}, {}, &pf_out)) {
        vx::fail("generate_speculative: post-prefill verify_specinfer_trees_gpu failed");
      }
      std::vector<int32_t> dummy_acc;
      unpack_gpu_specinfer_out(pf_out, rng, dummy_acc, cur_tok);
    } else {
      softmax_sample_probs(first_logits.data(), V, cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, p_buf);
      cur_tok = sample_categorical(p_buf, rng);
    }
  }
  if (companion_drafter) {
    (void)companion_drafter->prefill(pf_span, nullptr);
  }
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  SuffixTreeDrafter suffix_drafter;
  suffix_drafter.reset(prompt);

  res.tokens.push_back(cur_tok);
  const TokenLogprob* first_lp_ptr = nullptr;
  if (want_logprobs) {
    res.logprobs.push_back(pf_need_host_logits
                               ? build_token_logprob_from_logits(cur_tok, first_logits.data(), V, top_lp_k)
                               : build_token_logprob_from_top20(cur_tok, first_top20, top_lp_k));
    first_lp_ptr = &res.logprobs.back();
  }
  record_generated_tok(cur_tok);
  prose_state.push(cur_tok);
  if (is_stop_tok(cur_tok)) {
    res.hit_stop_token = true;
    res.committed_kv_len = target.seq_len();
    return res;
  }
  if (!deliver_tok(cur_tok, first_lp_ptr)) {
    res.stopped_by_callback = true;
    res.committed_kv_len = target.seq_len();
    return res;
  }
  if (active_grammar != nullptr) {
    g_state = active_grammar->advance(g_state, cur_tok);
  }
  if (has_dyn_grammar) {
    DynamicGrammarSwitch sw{};
    if (cfg.on_grammar_switch(cur_tok, active_grammar, g_state, sw)) {
      active_grammar = sw.grammar;
      g_state = sw.state;
    }
  }

  const auto tg0 = std::chrono::steady_clock::now();
  const double df_ms0 = dflash_drafter ? dflash_drafter->total_draft_ms() : 0.0;
  const int max_df_block = dflash_drafter ? dflash_drafter->block_size() : 0;
  const bool dflash2_sparse = (dflash_drafter != nullptr && dflash_drafter->supports_sparse_proposal());
  const int sel_top_k = dflash2_sparse ? dflash_drafter->proposal_top_k() : 0;

  TargetBucketEwma bucket_ewma = get_target_bucket_ewma(&target);

  const bool use_dense_q_any = ((dflash_drafter != nullptr && !dflash2_sparse) || companion_drafter != nullptr);
  const bool ever_need_host_logits =
      ((!greedy) && (!target.supports_gpu_specinfer() || !can_gpu_stop_ids || use_dense_q_any)) ||
      (cfg.grammar != nullptr) || has_dyn_grammar || use_logit_mods;
  std::vector<int32_t> node_argmax(static_cast<size_t>(M_cap));
  std::vector<engine::Top20Row> node_top20(static_cast<size_t>(M_cap));
  std::vector<int32_t> node_stoch_step(static_cast<size_t>(M_cap), -1);
  std::vector<float> target_logits(ever_need_host_logits ? static_cast<size_t>(M_cap) * V : 0);
  std::vector<float> draft_chain_probs;
  std::vector<float> dl_buf((companion_drafter && ever_need_host_logits) ? static_cast<size_t>(V) : 0);
  const int df_buf_cap = std::max(max_df_block, engine::kMaxSpecWindow);
  std::vector<int32_t> df_toks(dflash_drafter ? static_cast<size_t>(df_buf_cap) : 0);
  std::vector<float> df_logits((dflash_drafter && ever_need_host_logits && !dflash2_sparse) ? static_cast<size_t>(df_buf_cap) * V : 0);
  std::vector<int32_t> df_sparse_ids((dflash2_sparse && (!greedy || cfg.grammar != nullptr || has_dyn_grammar || spec_trace))
                                        ? static_cast<size_t>(df_buf_cap * sel_top_k)
                                        : 0);
  std::vector<float> df_sparse_probs((dflash2_sparse && !greedy) ? static_cast<size_t>(df_buf_cap * sel_top_k) : 0);
  DFlashProposal df_prop;
  bool dflash_ingest_pending = false;
  int32_t prev_root_tok = prompt.empty() ? -1 : prompt.back();
  double recent_tau_ema = 5.0;
  double ema_pred_p0 = 0.78;
  double ema_true_hit0 = 0.78;
  int cal_obs = 0;
  int prose_rounds_seen = 0;

  // Diagnostic Top-16 rank & tree utilization counters (`VXD_SPEC_TRACE=1`)
  struct SpecDiagStats {
    int rounds = 0;
    int r_hist[7] = {};      // R1, R2, R3, R4, R5..8, R9..16, Miss
    int u_hist[4] = {};      // Unary U1, U2..4, U5..16, UMiss
    int s1_total = 0;
    int s1_hist[5] = {};     // S1_R1, S1_R2, S1_R3..4, S1_R5..8, S1_Miss
    int m_le4 = 0, m_5_7 = 0, m_8 = 0, m_9_15 = 0, m_16 = 0;
    int cap_hits = 0;
    int branch_hits = 0;
    double sum_p0 = 0.0;
  } diag;

  while (static_cast<int>(res.tokens.size()) < max_new_tokens) {
    if (cfg.is_cancelled && cfg.is_cancelled()) {
      res.cancelled = true;
      break;
    }
    const bool has_grammar = (active_grammar != nullptr);
    const bool round_gpu_specinfer =
        (!greedy) && (!want_logprobs) && (!has_grammar) && (!use_logit_mods) && (!use_dense_q_any) &&
        target.supports_gpu_specinfer() && can_gpu_stop_ids;
    const bool need_host_logits = (!greedy && !round_gpu_specinfer) || has_grammar || use_logit_mods;
    if (need_host_logits && target_logits.size() < static_cast<size_t>(M_cap) * static_cast<size_t>(V)) {
      target_logits.resize(static_cast<size_t>(M_cap) * static_cast<size_t>(V));
    }
    const bool relax_eligible = greedy && !has_grammar && !use_logit_mods &&
                                (cfg.relax_r > 0.0f || cfg.relax_r_prose > 0.0f);
    const int rem = max_new_tokens - static_cast<int>(res.tokens.size());
    const int win_budget = std::min(M_cap, rem + 1);
    const bool prose_now = (!has_grammar) && prose_state.prose();
    const float base_r = relax_eligible
                             ? ((prose_now && cfg.relax_r_prose > 0.0f) ? cfg.relax_r_prose : cfg.relax_r)
                             : 0.0f;
    const float eff_relax_r = (relax_eligible && cfg.adaptive_relax)
                                  ? adaptive_relax.effective_relax_r(base_r)
                                  : base_r;

    engine::TreeWindow tree;
    std::vector<JsonGrammarState> node_states;
    std::fill(node_stoch_step.begin(), node_stoch_step.end(), -1);
    const int target_base_seq = target.seq_len();
    const int drafter_base_seq = companion_drafter ? companion_drafter->seq_len() : 0;
    bool companion_ran = false;
    std::vector<int32_t> companion_kv_tokens;
    bool dflash_ran_this_round = false;
    int primary_chain_len = 0;
    int dflash2_early_reject_leaf = -1;
    int dflash2_early_reject_step = -1;

    if (win_budget > 1 && (dflash_drafter != nullptr || companion_drafter != nullptr || M_cap > 1)) {
      if (dflash_drafter && dflash2_sparse) {
        // 1) VoltaXceed Pre-DFlash2 CPU Suffix Bypass (~5 us, intra-request only, 100% lossless!):
        if (pre_suffix_on && !has_grammar && win_budget >= 5) {
          tree = try_pre_suffix_bypass(suffix_drafter.history(), cur_tok, win_budget - 1, greedy, is_stop_tok);
          if (tree.tokens.size() > 1) {
            primary_chain_len = static_cast<int>(tree.tokens.size()) - 1;
            res.suffix_bypasses += 1;
          }
        }

        if (tree.tokens.size() <= 1) {
          tree.tokens.clear();
          tree.parent.clear();
          // Always run DFlash-2's 5 bidirectional layers at native `q_len = 16` (100% training parity!).
          // Note: On Blackwell `NVFP4-SP` (`NP=2`), `n_draft = 15` ALREADY executes `lm_head` in ONE weight read
          // (`3.85 ms` vs `3.80 ms` for `m8`), so never truncate `df_head_cap = 8` on `NVFP4`!
          const int df_run_sz = dflash_drafter->block_size();
          const bool head_is_single_read_m16 =
              (target.shared_output_head().type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) &&
              target.shared_output_head().fitq_sp;
          const bool prose_fast_head =
              greedy && (!head_is_single_read_m16) && prose_now && !has_grammar && !force_full_chain &&
              (prose_rounds_seen >= 2) && (recent_tau_ema < 5.5);
          const int df_head_cap = prose_fast_head ? std::min(8, df_run_sz - 1) : 0;
          dflash_drafter->propose_block(cur_tok, df_run_sz, df_toks.data(),
                                        /*logits_out=*/nullptr,
                                        cfg.temperature,
                                        (!greedy) ? rng() : 0ULL,
                                        (!greedy || has_grammar || spec_trace) ? df_sparse_ids.data() : nullptr,
                                        (!greedy) ? df_sparse_probs.data() : nullptr,
                                        &df_prop,
                                        df_head_cap);
          dflash_ran_this_round = true;
          dflash_ingest_pending = false;

          // VoltaXceed PLD + DFlash2 tail stabilizer (100% lossless, preserves DFlash2 token as alt_tok!)
          if (greedy && !has_grammar && dflash_suffix_on && df_prop.n_draft >= 6 &&
              suffix_drafter.history().size() >= 10) {
            (void)stabilize_pld_tail(suffix_drafter.history().data(),
                                     static_cast<int>(suffix_drafter.history().size()),
                                     cur_tok, is_stop_tok,
                                     df_prop.n_draft, df_prop.toks, df_prop.probs,
                                     df_prop.alt_tok, df_prop.alt_prob);
          }

          // 2-Step Semi-Autoregressive Chained DFlash-2 (`15 -> 30` draft tokens for single-read `M = 31..32` `NP = 4`!):
          // Triggered ONLY on high-confidence chains (`reach_12 >= 0.30`, non-stop prefix) so Prose pays 0 ms overhead
          // while Structured / Code / repetitive JSON break past the 16.0 E[tau] ceiling up to E[tau] <= 31.0!
          if (dflash_chain2_on && greedy && !has_grammar && !prose_now &&
              win_budget >= 22 && df_prop.n_draft == (df_run_sz - 1) && df_prop.n_draft >= 15) {
            bool pfx_all_ok = true;
            double pfx_reach12 = 1.0;
            for (int i = 0; i < df_prop.n_draft; ++i) {
              if (df_prop.toks[i] < 0 || is_stop_tok(df_prop.toks[i])) {
                pfx_all_ok = false;
                break;
              }
              if (i < 12) pfx_reach12 *= clamp_prob_d(df_prop.probs[i]);
            }
            if (pfx_all_ok && pfx_reach12 >= 0.42 && df_prop.probs[df_prop.n_draft - 1] >= 0.62f && recent_tau_ema < 15.2) {
              // Cap Pass 2 at 8 tail tokens (`NP = 1` on LMHead + 24-token DFlash window -> ~7 ms, capturing high-value
              // code/JSON continuations while letting `E[tau] >= 15.2` Structured skip Pass 2 or use 0-ms Suffix extend!).
              const int n_pfx = df_prop.n_draft;
              const int want_tail = std::min({8,
                                              df_run_sz - 1,
                                              win_budget - 1 - n_pfx,
                                              DFlashProposal::kMaxDraft - n_pfx});
              if (want_tail >= 4) {
                DFlashProposal tail_prop;
                int32_t tail_toks[DFlashProposal::kMaxDraft] = {};
                dflash_drafter->propose_chained_continuation(
                    cur_tok,
                    std::span<const int32_t>(df_prop.toks, static_cast<size_t>(n_pfx)),
                    want_tail, tail_toks, &tail_prop);
                const int got_tail = std::clamp(static_cast<int>(tail_prop.n_draft), 0, want_tail);
                for (int t = 0; t < got_tail; ++t) {
                  const int dst = n_pfx + t;
                  df_prop.toks[dst] = tail_prop.toks[t];
                  df_prop.probs[dst] = tail_prop.probs[t];
                  df_prop.alt_tok[dst] = tail_prop.alt_tok[t];
                  df_prop.alt_prob[dst] = tail_prop.alt_prob[t];
                  df_prop.alt_cont1[dst] = tail_prop.alt_cont1[t];
                  df_prop.alt_cont1_prob[dst] = tail_prop.alt_cont1_prob[t];
                  df_prop.alt_cont2[dst] = tail_prop.alt_cont2[t];
                  df_prop.alt_cont2_prob[dst] = tail_prop.alt_cont2_prob[t];
                  df_prop.alt2_tok[dst] = tail_prop.alt2_tok[t];
                  df_prop.alt2_prob[dst] = tail_prop.alt2_prob[t];
                  df_prop.alt3_tok[dst] = tail_prop.alt3_tok[t];
                  df_prop.alt3_prob[dst] = tail_prop.alt3_prob[t];
                }
                df_prop.n_draft = n_pfx + got_tail;
              }
            }
          }

          DFlashTreeBuildInput tbi;
          tbi.cur_tok = cur_tok;
          tbi.prev_root_tok = prev_root_tok;
          tbi.win_budget = win_budget;
          tbi.greedy = greedy;
          tbi.force_full_chain = force_full_chain;
          tbi.prose_now = prose_now;
          tbi.eff_relax_r = eff_relax_r;
          tbi.gram_jump_on = gram_jump_on;
          tbi.dflash_suffix_on = dflash_suffix_on;
          tbi.grammar = active_grammar;
          tbi.g_state = g_state;
          tbi.df_sparse_ids = df_sparse_ids.empty() ? nullptr : df_sparse_ids.data();
          tbi.sel_top_k = sel_top_k;
          tbi.suffix_drafter = &suffix_drafter;
          tbi.recycling = recycling.get();
          tbi.dms = dflash_drafter->last_propose_ms();
          tbi.ema_pred_p0 = ema_pred_p0;
          tbi.ema_true_hit0 = ema_true_hit0;
          tbi.cal_obs = cal_obs;
          build_dflash_verification_tree(
              df_prop, tbi, is_stop_tok,
              [&](int actual_rows) { return bucket_ewma.estimate_ms(actual_rows); },
              tree, node_states, node_stoch_step,
              primary_chain_len, dflash2_early_reject_leaf, dflash2_early_reject_step);
        }
      } else if (dflash_drafter) {
        // DFlash v1 (`!dflash2_sparse`) path:
        const int verify_sz = std::min(win_budget, dflash_drafter->block_size());
        const int K = verify_sz - 1;
        dflash_drafter->propose_block(cur_tok, verify_sz, df_toks.data(),
                                      need_host_logits ? df_logits.data() : nullptr,
                                      0.0f, 0ULL, nullptr, nullptr, nullptr);
        dflash_ran_this_round = true;
        dflash_ingest_pending = false;

        tree.tokens.push_back(cur_tok);
        tree.parent.push_back(-1);
        if (has_grammar) node_states.push_back(g_state);
        draft_chain_probs.assign(greedy ? 0 : static_cast<size_t>(K) * V, 0.0f);

        JsonGrammarState d_gstate = g_state;
        for (int step = 0; step < K; ++step) {
          int32_t d_out = df_toks[static_cast<size_t>(step)];
          float* step_logits = need_host_logits ? (df_logits.data() + static_cast<size_t>(step) * V) : nullptr;
          if (has_grammar) {
            const int32_t dg_top = active_grammar->mask_logits(d_gstate, step_logits, V);
            if (greedy) d_out = dg_top;
          }
          if (!greedy) {
            softmax_temp(step_logits, V, cfg.temperature, p_buf);
            std::copy(p_buf.begin(), p_buf.end(), draft_chain_probs.begin() + static_cast<size_t>(step) * V);
            d_out = sample_categorical(p_buf, rng);
          }
          if (is_stop_tok(d_out)) {
            if (!greedy) {
              const int nid = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(nid - 1);
              tree.tokens.push_back(d_out);
              node_stoch_step[static_cast<size_t>(nid)] = step;
              if (has_grammar) node_states.push_back(d_gstate);
            }
            break;
          }
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(nid - 1);
          tree.tokens.push_back(d_out);
          if (!greedy) node_stoch_step[static_cast<size_t>(nid)] = step;
          if (has_grammar) {
            d_gstate = active_grammar->advance(d_gstate, d_out);
            node_states.push_back(d_gstate);
          }
        }
      } else if (companion_drafter) {
        companion_ran = true;
        const int K = std::min(cfg.draft_chain_len, win_budget - 1);
        tree.tokens.push_back(cur_tok);
        tree.parent.push_back(-1);
        draft_chain_probs.assign(greedy ? 0 : static_cast<size_t>(K) * V, 0.0f);

        JsonGrammarState d_gstate = g_state;
        int32_t d_in = cur_tok;
        for (int step = 0; step < K; ++step) {
          companion_kv_tokens.push_back(d_in);
          int32_t d_out = companion_drafter->decode_one(d_in, need_host_logits ? dl_buf.data() : nullptr);
          if (has_grammar) {
            const int32_t dg_top = active_grammar->mask_logits(d_gstate, dl_buf.data(), V);
            if (greedy) d_out = dg_top;
          }
          if (!greedy) {
            softmax_temp(dl_buf.data(), V, cfg.temperature, p_buf);
            std::copy(p_buf.begin(), p_buf.end(), draft_chain_probs.begin() + static_cast<size_t>(step) * V);
            d_out = sample_categorical(p_buf, rng);
          }
          if (is_stop_tok(d_out)) {
            if (!greedy) {
              const int nid = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(nid - 1);
              tree.tokens.push_back(d_out);
              node_stoch_step[static_cast<size_t>(nid)] = step;
            }
            break;
          }
          if (has_grammar) d_gstate = active_grammar->advance(d_gstate, d_out);
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(nid - 1);
          tree.tokens.push_back(d_out);
          if (!greedy) node_stoch_step[static_cast<size_t>(nid)] = step;
          d_in = d_out;
        }

        if (greedy && static_cast<int>(tree.tokens.size()) < win_budget) {
          const auto sfx = suffix_drafter.draft_tree(
              cur_tok, win_budget - static_cast<int>(tree.tokens.size()) + 1, /*linear_only=*/false);
          const int32_t main_child = (tree.tokens.size() > 1) ? tree.tokens[1] : -1;
          std::vector<int32_t> remap(sfx.tokens.size(), -1);
          remap[0] = 0;
          for (size_t i = 1; i < sfx.tokens.size() && static_cast<int>(tree.tokens.size()) < win_budget; ++i) {
            const int sp = sfx.parent[i];
            if (sp == 0 && sfx.tokens[i] == main_child) continue;
            if (remap[static_cast<size_t>(sp)] < 0) continue;
            remap[i] = static_cast<int32_t>(tree.tokens.size());
            tree.parent.push_back(remap[static_cast<size_t>(sp)]);
            tree.tokens.push_back(sfx.tokens[i]);
          }
        }
      } else {
        // Adaptive Zero-VRAM Suffix/N-gram Tree Drafter (multi-branch tree at BOTH T=0 and T>0 via SpecInfer!).
        tree = suffix_drafter.draft_tree(cur_tok, win_budget, /*linear_only=*/false);
      }

      if (!dflash_drafter && tree.tokens.size() > 1) {
        engine::TreeWindow clean_tree;
        std::vector<int32_t> clean_stoch(static_cast<size_t>(M_cap), -1);
        clean_tree.tokens.push_back(cur_tok);
        clean_tree.parent.push_back(-1);
        if (has_grammar) node_states.push_back(g_state);

        std::vector<int32_t> remap(tree.tokens.size(), -1);
        remap[0] = 0;
        for (size_t i = 1; i < tree.tokens.size(); ++i) {
          const int rp = remap[static_cast<size_t>(tree.parent[i])];
          if (rp < 0) continue;
          const int32_t cand = tree.tokens[i];
          const bool cand_is_stop = is_stop_tok(cand);
          if (cand_is_stop && (greedy || node_stoch_step[i] < 0)) continue;
          if (has_grammar) {
            const bool ok = cand_is_stop
                                ? active_grammar->can_end(node_states[static_cast<size_t>(rp)])
                                : active_grammar->is_token_allowed(node_states[static_cast<size_t>(rp)], cand);
            if (!ok) continue;
          }
          const int new_id = static_cast<int>(clean_tree.tokens.size());
          remap[i] = new_id;
          clean_tree.parent.push_back(rp);
          clean_tree.tokens.push_back(cand);
          clean_stoch[static_cast<size_t>(new_id)] = node_stoch_step[i];
          if (has_grammar) {
            node_states.push_back(cand_is_stop ? node_states[static_cast<size_t>(rp)]
                                               : active_grammar->advance(node_states[static_cast<size_t>(rp)], cand));
          }
        }
        tree = std::move(clean_tree);
        node_stoch_step = std::move(clean_stoch);
      }
    }

    // Ensure any previous async DFlash tap ingestion finished reading `target.tap_buffer_bf16()`
    // before Target overwrites `d_tap_bf16` (only needed when `propose_block` was skipped this round!).
    if (dflash_drafter && dflash_ingest_pending && !dflash_ran_this_round) {
      dflash_drafter->sync_stream();
      dflash_ingest_pending = false;
    }

    // Fast M=1 direct decode path whenever no draft candidates survived (and GPU Top-20 LSE / GPU SpecInfer isn't used)!
    if (tree.tokens.size() <= 1 && !round_gpu_specinfer && (!want_logprobs || need_host_logits)) {
      int32_t nxt = target.decode_one(cur_tok, need_host_logits ? target_logits.data() : nullptr);
      if (use_logit_mods) {
        apply_logit_modifiers(target_logits.data(), V, cfg, gen_counts, seen_all);
        if (greedy && !has_grammar) nxt = argmax_logits(target_logits.data(), V);
      }
      if (has_grammar) {
        const int32_t g_top = active_grammar->mask_logits(g_state, target_logits.data(), V);
        if (greedy) nxt = g_top;
      }
      if (!greedy) {
        softmax_sample_probs(target_logits.data(), V, cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, p_buf);
        if (dflash2_sparse && dflash2_early_reject_step == 0) {
          std::vector<float> p_rem = p_buf;
          if (subtract_sparse_q_and_normalize(p_rem, df_sparse_ids.data(), df_sparse_probs.data(), sel_top_k, V)) {
            p_buf.swap(p_rem);
          }
        }
        nxt = sample_categorical(p_buf, rng);
      }
      if (companion_drafter) {
        if (companion_ran && !companion_kv_tokens.empty() && companion_kv_tokens[0] == cur_tok) {
          companion_drafter->truncate_kv(drafter_base_seq + 1);
        } else {
          companion_drafter->truncate_kv(drafter_base_seq);
          (void)companion_drafter->decode_one(cur_tok, nullptr);
        }
      }
      if (recycling) {
        recycling->record_transition(prev_root_tok, cur_tok, nxt, -1, true, false);
      }
      suffix_drafter.append(cur_tok);
      prev_root_tok = cur_tok;
      cur_tok = nxt;
      res.tokens.push_back(cur_tok);
      const TokenLogprob* lp_ptr = nullptr;
      if (want_logprobs) {
        res.logprobs.push_back(build_token_logprob_from_logits(cur_tok, target_logits.data(), V, top_lp_k));
        lp_ptr = &res.logprobs.back();
      }
      record_generated_tok(cur_tok);
      prose_state.push(cur_tok);
      res.rounds += 1;
      res.total_accepted += 1;
      if (is_stop_tok(cur_tok)) {
        res.hit_stop_token = true;
      } else if (!deliver_tok(cur_tok, lp_ptr)) {
        res.stopped_by_callback = true;
      }
      const bool keep_going = (!res.hit_stop_token && !res.stopped_by_callback &&
                               static_cast<int>(res.tokens.size()) < max_new_tokens);
      if (dflash_drafter && (keep_going || cfg.preserve_kv_on_exit)) {
        dflash_drafter->ingest_contiguous_taps(target.tap_buffer_bf16(), target_base_seq, 1);
        dflash_ingest_pending = false;
      }
      if (!keep_going) break;
      if (has_grammar) g_state = active_grammar->advance(g_state, cur_tok);
      if (has_dyn_grammar) {
        DynamicGrammarSwitch sw{};
        if (cfg.on_grammar_switch(cur_tok, active_grammar, g_state, sw)) {
          active_grammar = sw.grammar;
          g_state = sw.state;
        }
      }
      continue;
    }

    if (tree.tokens.empty()) {
      tree.tokens.push_back(cur_tok);
      tree.parent.push_back(-1);
      if (has_grammar) node_states.push_back(g_state);
    }

    const int M = static_cast<int>(tree.tokens.size());
    const bool use_top20_relax = (eff_relax_r > 0.0f) && greedy && !has_grammar;
    const bool want_gpu_top20 = use_top20_relax || (want_logprobs && !need_host_logits);
    const bool want_gpu_lse = want_logprobs && !need_host_logits;
    const auto tv0 = std::chrono::steady_clock::now();
    target.evaluate_tree(tree, node_argmax.data(),
                         need_host_logits ? target_logits.data() : nullptr,
                         want_gpu_top20 ? node_top20.data() : nullptr,
                         want_gpu_lse);
    const auto tv1 = std::chrono::steady_clock::now();
    bucket_ewma.observe(M, std::chrono::duration<double, std::milli>(tv1 - tv0).count());

    if (use_logit_mods) {
      std::vector<int32_t> path_toks;
      path_toks.reserve(static_cast<size_t>(M));
      for (int m = 0; m < M; ++m) {
        path_toks.clear();
        // Ancestors strictly after root (root = cur_tok is already in gen_counts / seen_all!)
        for (int anc = m; anc > 0; anc = tree.parent[static_cast<size_t>(anc)]) {
          path_toks.push_back(tree.tokens[static_cast<size_t>(anc)]);
        }
        float* row_logits = target_logits.data() + static_cast<size_t>(m) * V;
        apply_logit_modifiers(row_logits, V, cfg, gen_counts, seen_all, path_toks);
        if (greedy && !has_grammar) {
          node_argmax[static_cast<size_t>(m)] = argmax_logits(row_logits, V);
        }
      }
    }

    if (has_grammar) {
      for (int m = 0; m < M; ++m) {
        node_argmax[static_cast<size_t>(m)] = active_grammar->mask_logits(
            node_states[static_cast<size_t>(m)],
            target_logits.data() + static_cast<size_t>(m) * V, V);
      }
    }

    std::vector<int32_t> accepted_nodes;
    int32_t bonus_tok = -1;
    int win_relaxed = 0;

    if (greedy) {
      const int max_accept_draft = std::max(0, max_new_tokens - static_cast<int>(res.tokens.size()) - 1);
      if (use_top20_relax) {
        win_relaxed = verify_relaxed_from_topk20(
            tree, node_top20.data(), static_cast<double>(eff_relax_r), max_accept_draft,
            is_stop_tok, is_protected_tok, accepted_nodes, bonus_tok);
      } else {
        accepted_nodes.push_back(0);
        int cur_node = 0;
        while (true) {
          const int32_t want = node_argmax[static_cast<size_t>(cur_node)];
          int matched_child = -1;
          for (int c = cur_node + 1; c < M; ++c) {
            if (tree.parent[static_cast<size_t>(c)] == cur_node && tree.tokens[static_cast<size_t>(c)] == want) {
              matched_child = c;
              break;
            }
          }
          if (matched_child >= 0 && static_cast<int>(accepted_nodes.size()) <= max_accept_draft) {
            if (is_stop_tok(want)) {
              bonus_tok = want;
              break;
            }
            accepted_nodes.push_back(matched_child);
            cur_node = matched_child;
          } else {
            bonus_tok = want;
            break;
          }
        }
      }
      if (relax_eligible && M > 1) {
        const int win_drafted = (primary_chain_len > 0) ? primary_chain_len : (M - 1);
        const int win_accepted = static_cast<int>(accepted_nodes.size()) - 1;
        adaptive_relax.observe(win_drafted, win_accepted, win_relaxed, eff_relax_r);
      }
      res.relaxed_accepts += static_cast<uint64_t>(win_relaxed);
    } else {
      const int max_accept_draft = std::max(0, max_new_tokens - static_cast<int>(res.tokens.size()) - 1);
      const bool use_dense_q = ((dflash_drafter != nullptr && !dflash2_sparse) || companion_drafter != nullptr);
      if (round_gpu_specinfer) {
        const bool have_sp = dflash2_sparse && !df_sparse_ids.empty() && !df_sparse_probs.empty();
        const int eff_er_leaf = (M == 1 && dflash2_early_reject_step == 0) ? 0 : dflash2_early_reject_leaf;
        const engine::GpuSpecInferSlotReq si_req = build_gpu_specinfer_req(
            /*row_offset=*/0,
            tree,
            node_stoch_step.data(),
            max_accept_draft,
            eff_er_leaf,
            dflash2_early_reject_step,
            have_sp ? sel_top_k : 0,
            have_sp ? 0 : -1,
            cfg.temperature,
            cfg.top_p,
            cfg.top_k,
            cfg.min_p,
            gpu_stop_ids,
            num_gpu_stop_ids,
            rng);
        const size_t sp_n = have_sp ? static_cast<size_t>(std::max(1, df_prop.n_draft) * sel_top_k) : 0;
        const std::span<const int32_t> sp_ids_span =
            have_sp ? std::span<const int32_t>(df_sparse_ids.data(), std::min(sp_n, df_sparse_ids.size()))
                    : std::span<const int32_t>{};
        const std::span<const float> sp_probs_span =
            have_sp ? std::span<const float>(df_sparse_probs.data(), std::min(sp_n, df_sparse_probs.size()))
                    : std::span<const float>{};
        engine::GpuSpecInferSlotOut si_out{};
        if (!target.verify_specinfer_trees_gpu(std::span<const engine::GpuSpecInferSlotReq>(&si_req, 1),
                                               sp_ids_span, sp_probs_span, &si_out)) {
          vx::fail("generate_speculative: verify_specinfer_trees_gpu failed");
        }
        unpack_gpu_specinfer_out(si_out, rng, accepted_nodes, bonus_tok);
      } else {
        verify_specinfer_tree_sample(
            tree,
            target_logits.data(),
            V,
            cfg.temperature,
            node_stoch_step.data(),
            dflash2_sparse ? df_sparse_ids.data() : nullptr,
            dflash2_sparse ? df_sparse_probs.data() : nullptr,
            sel_top_k,
            use_dense_q ? draft_chain_probs.data() : nullptr,
            dflash2_early_reject_leaf,
            dflash2_early_reject_step,
            max_accept_draft,
            is_stop_tok,
            rng,
            accepted_nodes,
            bonus_tok,
            cfg.top_p,
            cfg.top_k,
            cfg.min_p);
      }
    }

    // Harvest ALL M verified tree transitions (including rejected branches!) into TokenRecyclingCache!
    if (recycling) {
      uint8_t acc_flags[engine::kMaxSpecWindow] = {};
      for (int32_t nid : accepted_nodes) {
        if (nid >= 0 && nid < M) acc_flags[nid] = 1;
      }
      int32_t runner_up[engine::kMaxSpecWindow];
      if (use_top20_relax) {
        for (int m = 0; m < M; ++m) runner_up[m] = node_top20[static_cast<size_t>(m)].ids[1];
      }
      recycling->record_verified_window(tree.tokens.data(), tree.parent.data(),
                                        node_argmax.data(),
                                        use_top20_relax ? runner_up : nullptr,
                                        acc_flags, M, prev_root_tok);
    }

    bool mid_tree_stop = false;
    bool mid_tree_grammar_switch = false;
    int32_t mid_switch_tok = -1;
    DynamicGrammarSwitch pending_sw{};
    for (size_t i = 1; i < accepted_nodes.size(); ++i) {
      const int parent_nid = accepted_nodes[i - 1];
      const int cur_nid = accepted_nodes[i];
      const int32_t tok_i = tree.tokens[static_cast<size_t>(cur_nid)];
      res.tokens.push_back(tok_i);
      const TokenLogprob* lp_ptr = nullptr;
      if (want_logprobs) {
        res.logprobs.push_back(need_host_logits
                                   ? build_token_logprob_from_logits(
                                         tok_i, target_logits.data() + static_cast<size_t>(parent_nid) * V, V, top_lp_k)
                                   : build_token_logprob_from_top20(
                                         tok_i, node_top20[static_cast<size_t>(parent_nid)], top_lp_k));
        lp_ptr = &res.logprobs.back();
      }
      record_generated_tok(tok_i);
      prose_state.push(tok_i);
      if (!deliver_tok(tok_i, lp_ptr)) {
        res.stopped_by_callback = true;
        accepted_nodes.resize(i);
        mid_tree_stop = true;
        break;
      }
      if (has_dyn_grammar) {
        const JsonGrammarState st_after =
            has_grammar ? node_states[static_cast<size_t>(cur_nid)] : JsonGrammarState{};
        if (cfg.on_grammar_switch(tok_i, active_grammar, st_after, pending_sw)) {
          accepted_nodes.resize(i);
          mid_switch_tok = tok_i;
          mid_tree_grammar_switch = true;
          break;
        }
      }
    }

    target.commit_tree_path(accepted_nodes);

    for (size_t i = 0; i < accepted_nodes.size(); ++i) {
      const int32_t t_acc = tree.tokens[static_cast<size_t>(accepted_nodes[i])];
      suffix_drafter.append(t_acc);
      prev_root_tok = t_acc;
    }

    if (companion_drafter) {
      size_t match_prefix = 0;
      while (match_prefix < accepted_nodes.size() &&
             match_prefix < companion_kv_tokens.size() &&
             tree.tokens[static_cast<size_t>(accepted_nodes[match_prefix])] == companion_kv_tokens[match_prefix]) {
        ++match_prefix;
      }
      companion_drafter->truncate_kv(drafter_base_seq + static_cast<int>(match_prefix));
      if (match_prefix < accepted_nodes.size()) {
        std::vector<int32_t> tail;
        tail.reserve(accepted_nodes.size() - match_prefix);
        for (size_t i = match_prefix; i < accepted_nodes.size(); ++i) {
          tail.push_back(tree.tokens[static_cast<size_t>(accepted_nodes[i])]);
        }
        (void)companion_drafter->prefill(tail, nullptr);
      }
    }

    res.rounds += 1;
    res.total_accepted += accepted_nodes.size();
    if (spec_trace && dflash_ran_this_round && dflash2_sparse) {
      ++diag.rounds;
      diag.sum_p0 += df_prop.probs[0];
      if (M <= 4) ++diag.m_le4;
      else if (M < 8) ++diag.m_5_7;
      else if (M == 8) ++diag.m_8;
      else if (M < 16) ++diag.m_9_15;
      else ++diag.m_16;
      if (primary_chain_len > 0 && static_cast<int>(accepted_nodes.size()) - 1 >= primary_chain_len) ++diag.cap_hits;
      if (accepted_nodes.size() >= 2 && accepted_nodes[1] != 1) ++diag.branch_hits;
      const int32_t w0 = node_argmax[0];
      int rk0 = -1;
      for (int k = 0; k < DFlashProposal::kRootTopK; ++k) {
        if (df_prop.root_rank_tok[k] == w0) { rk0 = k; break; }
      }
      if (rk0 == 0) ++diag.r_hist[0];
      else if (rk0 == 1) ++diag.r_hist[1];
      else if (rk0 == 2) ++diag.r_hist[2];
      else if (rk0 == 3) ++diag.r_hist[3];
      else if (rk0 >= 4 && rk0 < 8) ++diag.r_hist[4];
      else if (rk0 >= 8) ++diag.r_hist[5];
      else ++diag.r_hist[6];
      if (!df_sparse_ids.empty()) {
        int urk = -1;
        for (int k = 0; k < sel_top_k; ++k) {
          if (df_sparse_ids[static_cast<size_t>(k)] == w0) { urk = k; break; }
        }
        if (urk == 0) ++diag.u_hist[0];
        else if (urk >= 1 && urk < 4) ++diag.u_hist[1];
        else if (urk >= 4) ++diag.u_hist[2];
        else ++diag.u_hist[3];
      }
      if (rk0 == 0 && M >= 2 && tree.tokens[1] == w0) {
        ++diag.s1_total;
        const int32_t w1 = node_argmax[1];
        int rk1 = -1;
        for (int k = 0; k < DFlashProposal::kStep1TopK; ++k) {
          if (df_prop.step1_rank_tok[k] == w1) { rk1 = k; break; }
        }
        if (rk1 == 0) ++diag.s1_hist[0];
        else if (rk1 == 1) ++diag.s1_hist[1];
        else if (rk1 >= 2 && rk1 < 4) ++diag.s1_hist[2];
        else if (rk1 >= 4) ++diag.s1_hist[3];
        else ++diag.s1_hist[4];
      }
    }
    if (spec_trace && res.rounds <= 12) {
      std::fprintf(stderr, "[SPEC_TRACE r=%llu M=%d primL=%d tau=%zu prose=%d t_ms=%.2f d_ms=%.2f nodes=",
                   static_cast<unsigned long long>(res.rounds), M, primary_chain_len,
                   accepted_nodes.size(), prose_now ? 1 : 0,
                   std::chrono::duration<double, std::milli>(tv1 - tv0).count(),
                   dflash_ran_this_round && dflash_drafter ? dflash_drafter->last_propose_ms() : 0.0);
      for (size_t i = 0; i < accepted_nodes.size(); ++i) {
        std::fprintf(stderr, "%s%d", i ? "," : "", accepted_nodes[i]);
      }
      std::fprintf(stderr, " root=%d want0=%d d0=%d]\n",
                   tree.tokens[0], node_argmax[0], (M > 1) ? tree.tokens[1] : -1);
    }
    recent_tau_ema = 0.65 * recent_tau_ema + 0.35 * static_cast<double>(accepted_nodes.size());
    if (dflash_ran_this_round && dflash2_sparse && greedy && M >= 2) {
      const double obs_p0 = clamp_prob_d(df_prop.probs[0]);
      const double obs_hit0 = (node_argmax[0] == df_prop.toks[0]) ? 1.0 : 0.0;
      const double a = (cal_obs < 4) ? 0.35 : 0.18;
      ema_pred_p0 = (1.0 - a) * ema_pred_p0 + a * obs_p0;
      ema_true_hit0 = (1.0 - a) * ema_true_hit0 + a * obs_hit0;
      ++cal_obs;
    }
    if (prose_now) ++prose_rounds_seen;
    else prose_rounds_seen = 0;

    if (mid_tree_stop) {
      if (dflash_drafter && cfg.preserve_kv_on_exit) {
        dflash_drafter->ingest_indexed_taps(target.tap_buffer_bf16(), accepted_nodes, target_base_seq, /*sync_after=*/true);
      }
      break;
    }
    if (mid_tree_grammar_switch) {
      cur_tok = mid_switch_tok;
      active_grammar = pending_sw.grammar;
      g_state = pending_sw.state;
      const bool keep_going = (static_cast<int>(res.tokens.size()) < max_new_tokens);
      if (dflash_drafter && (keep_going || cfg.preserve_kv_on_exit)) {
        dflash_drafter->ingest_indexed_taps(target.tap_buffer_bf16(), accepted_nodes, target_base_seq,
                                            /*sync_after=*/!keep_going);
        dflash_ingest_pending = keep_going;
      }
      if (!keep_going) break;
      continue;
    }

    cur_tok = bonus_tok;
    if (static_cast<int>(res.tokens.size()) < max_new_tokens) {
      const int last_acc = accepted_nodes.back();
      res.tokens.push_back(cur_tok);
      const TokenLogprob* lp_ptr = nullptr;
      if (want_logprobs) {
        res.logprobs.push_back(need_host_logits
                                   ? build_token_logprob_from_logits(
                                         cur_tok, target_logits.data() + static_cast<size_t>(last_acc) * V, V, top_lp_k)
                                   : build_token_logprob_from_top20(
                                         cur_tok, node_top20[static_cast<size_t>(last_acc)], top_lp_k));
        lp_ptr = &res.logprobs.back();
      }
      record_generated_tok(cur_tok);
      prose_state.push(cur_tok);
      if (is_stop_tok(cur_tok)) {
        res.hit_stop_token = true;
      } else if (!deliver_tok(cur_tok, lp_ptr)) {
        res.stopped_by_callback = true;
      }
    }
    const bool keep_going = (!res.hit_stop_token && !res.stopped_by_callback &&
                             static_cast<int>(res.tokens.size()) < max_new_tokens);
    if (dflash_drafter && (keep_going || cfg.preserve_kv_on_exit)) {
      dflash_drafter->ingest_indexed_taps(target.tap_buffer_bf16(), accepted_nodes, target_base_seq,
                                          /*sync_after=*/!keep_going);
      dflash_ingest_pending = keep_going;
    }
    if (!keep_going) break;
    if (has_grammar) {
      const int last_acc = accepted_nodes.back();
      g_state = active_grammar->advance(node_states[static_cast<size_t>(last_acc)], cur_tok);
    }
    if (has_dyn_grammar) {
      DynamicGrammarSwitch sw{};
      if (cfg.on_grammar_switch(cur_tok, active_grammar, g_state, sw)) {
        active_grammar = sw.grammar;
        g_state = sw.state;
      }
    }
  }

  if (spec_trace && diag.rounds > 0) {
    const double inv = 100.0 / static_cast<double>(diag.rounds);
    std::fprintf(stderr,
                 "[SPEC_HIST rnd=%d meanP0=%.2f | Sel R1=%d(%.1f%%) R2=%d(%.1f%%) R3=%d(%.1f%%) R4=%d(%.1f%%) R5-8=%d(%.1f%%) R9-16=%d(%.1f%%) Miss=%d(%.1f%%) | "
                 "Unary U1=%d U2-4=%d U5-16=%d UMiss=%d | S1(n=%d): R1=%d R2=%d R3-4=%d R5-8=%d Miss=%d | "
                 "M(<=4:%d,5-7:%d,8:%d,9-15:%d,16:%d) cap=%d brHit=%d]\n",
                 diag.rounds, diag.sum_p0 / diag.rounds,
                 diag.r_hist[0], diag.r_hist[0] * inv,
                 diag.r_hist[1], diag.r_hist[1] * inv,
                 diag.r_hist[2], diag.r_hist[2] * inv,
                 diag.r_hist[3], diag.r_hist[3] * inv,
                 diag.r_hist[4], diag.r_hist[4] * inv,
                 diag.r_hist[5], diag.r_hist[5] * inv,
                 diag.r_hist[6], diag.r_hist[6] * inv,
                 diag.u_hist[0], diag.u_hist[1], diag.u_hist[2], diag.u_hist[3],
                 diag.s1_total, diag.s1_hist[0], diag.s1_hist[1], diag.s1_hist[2], diag.s1_hist[3], diag.s1_hist[4],
                 diag.m_le4, diag.m_5_7, diag.m_8, diag.m_9_15, diag.m_16, diag.cap_hits, diag.branch_hits);
  }
  save_target_bucket_ewma(&target, bucket_ewma);
  const auto tg1 = std::chrono::steady_clock::now();
  res.gen_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
  res.committed_kv_len = target.seq_len();
  if (dflash_drafter) {
    res.draft_ms = std::max(0.0, dflash_drafter->total_draft_ms() - df_ms0);
  }
  return res;
}

// ========================================================================================================
// Multi-Request Continuous-Batching & 1-Pass Multi-Slot Speculative Decoding Scheduler (`c = 1..16`)
// ========================================================================================================

struct MultiSlotSpecScheduler::Impl {
  struct PendingItem {
    std::shared_ptr<BatchRequestSpec> req;
    int comp_idx = 0;
    int fork_count = 1;
  };

  struct ActiveSlot {
    int slot_id = 0;
    SlotRunPhase phase = SlotRunPhase::Idle;
    std::shared_ptr<BatchRequestSpec> req;
    int comp_idx = 0;
    int fork_count = 1;

    SpecConfig cfg;
    GrammarSwitchCallback grammar_switcher;
    const JsonSchemaGrammar* active_grammar = nullptr;
    JsonGrammarState g_state{};

    int pf_cursor = 0;
    int swa_snap_boundary = 0;
    std::chrono::steady_clock::time_point t_pf_start{};
    std::chrono::steady_clock::time_point t_gen_start{};

    int32_t cur_tok = 0;
    int32_t prev_root_tok = -1;
    std::mt19937_64 rng{42};
    std::unordered_map<int32_t, int> gen_counts;
    std::unordered_set<int32_t> seen_all;
    SuffixTreeDrafter suffix_drafter;
    std::unique_ptr<ProseState> prose_state;
    AdaptiveRelaxState adaptive_relax;
    std::unique_ptr<TokenRecyclingCache> recycling;

    double recent_tau_ema = 5.0;
    double alpha_ewma = 0.93;
    double ema_pred_p0 = 0.78;
    double ema_true_hit0 = 0.78;
    int cal_obs = 0;

    SpecResult res;
  };

  engine::HybridDenseEngine& target;
  DFlashDrafter* dflash = nullptr;
  int max_slots = 1;
  int prefill_chunk_tokens = 512;
  int rr_prefill_cursor = 0;
  bool dflash_ingest_pending = false;

  bool force_full_chain = false;
  bool pre_suffix_on = true;
  bool dflash_suffix_on = true;
  bool gram_jump_on = true;
  int recycling_mode = 0;

  mutable std::mutex mu;
  std::condition_variable cv;
  bool shutdown_flag = false;
  std::deque<PendingItem> pending_queue;
  std::vector<ActiveSlot> slots;
  std::vector<SlotStatusSnapshot> snapshots;
  SchedulerTelemetrySnapshot telem{};
  std::vector<int32_t> nonpaged_cached_tokens;
  std::vector<uint64_t> nonpaged_cached_mm_hashes;

  Impl(engine::HybridDenseEngine& tgt, DFlashDrafter* df, const MultiSlotSchedulerConfig& scfg)
      : target(tgt), dflash(df) {
    const int eng_cap = std::max(1, target.max_slots());
    const int df_cap = dflash ? std::max(1, dflash->max_slots()) : eng_cap;
    max_slots = std::clamp(scfg.max_parallel_slots, 1, std::min({engine::kMaxBatchedSlots, eng_cap, df_cap}));
    prefill_chunk_tokens = std::clamp(scfg.prefill_chunk_tokens, 64, std::max(64, target.stats().max_batch));

    force_full_chain = []() {
      const char* s = getenv_bxd_or_vxd("BXD_DFLASH_FULL_CHAIN", "VXD_DFLASH_FULL_CHAIN");
      return s && std::atoi(s) != 0;
    }();
    pre_suffix_on = []() {
      const char* s = getenv_bxd_or_vxd("BXD_DFLASH2_PRE_SUFFIX", "VXD_DFLASH2_PRE_SUFFIX", "VX_DFLASH2_PRE_SUFFIX");
      return !s || std::atoi(s) != 0;
    }();
    dflash_suffix_on = []() {
      const char* s = getenv_bxd_or_vxd("BXD_DFLASH2_SUFFIX", "VXD_DFLASH2_SUFFIX", "VX_DFLASH2_SUFFIX");
      return !s || std::atoi(s) != 0;
    }();
    gram_jump_on = []() {
      const char* s = getenv_bxd_or_vxd("BXD_GRAMMAR_JUMP", "VXD_GRAMMAR_JUMP", "VX_GRAMMAR_JUMP");
      return !s || std::atoi(s) != 0;
    }();
    recycling_mode = env_token_recycling_mode();

    slots.resize(static_cast<size_t>(max_slots));
    snapshots.resize(static_cast<size_t>(max_slots));
    for (int i = 0; i < max_slots; ++i) {
      slots[static_cast<size_t>(i)].slot_id = i;
      snapshots[static_cast<size_t>(i)].slot_id = i;
    }
    telem.max_slots = max_slots;

    if (dflash) {
      target.configure_target_taps(dflash->spec().target_layer_ids, {}, 0);
    }
  }

  void refresh_locked_snapshots() {
    int n_act = 0;
    int n_pf = 0;
    int n_dec = 0;
    for (int i = 0; i < max_slots; ++i) {
      const auto& sl = slots[static_cast<size_t>(i)];
      auto& sn = snapshots[static_cast<size_t>(i)];
      sn.slot_id = i;
      sn.busy = (sl.phase != SlotRunPhase::Idle);
      sn.phase = sl.phase;
      if (sn.busy && sl.req) {
        ++n_act;
        if (sl.phase == SlotRunPhase::Prefilling) ++n_pf;
        if (sl.phase == SlotRunPhase::Decoding) ++n_dec;
        sn.request_id = sl.req->request_id;
        sn.completion_idx = sl.comp_idx;
        sn.prompt_tokens = static_cast<int>(sl.req->prompt.size());
        sn.reused_prefix_tokens = sl.res.reused_prefix_tokens;
        sn.prefilled_tokens = std::max(0, sl.pf_cursor - sl.res.reused_prefix_tokens);
        sn.generated_tokens = static_cast<int>(sl.res.tokens.size());
        sn.max_new_tokens = sl.req->max_new_tokens;
        sn.committed_kv_len = target.slot_seq_len(i);
      } else {
        sn.request_id = 0;
        sn.completion_idx = 0;
        sn.prompt_tokens = 0;
        sn.reused_prefix_tokens = 0;
        sn.prefilled_tokens = 0;
        sn.generated_tokens = 0;
        sn.max_new_tokens = 0;
        sn.committed_kv_len = 0;
      }
    }
    telem.active_slots = n_act;
    telem.prefilling_slots = n_pf;
    telem.decoding_slots = n_dec;
    telem.queued_requests = static_cast<uint64_t>(pending_queue.size());
  }

  static bool slot_is_stop_tok(const ActiveSlot& sl, int32_t t) {
    if (sl.req && sl.req->eos_id >= 0 && t == sl.req->eos_id) return true;
    for (int32_t e : sl.cfg.extra_eos_ids) {
      if (e >= 0 && t == e) return true;
    }
    return false;
  }

  static bool slot_is_protected_tok(const ActiveSlot& sl, int32_t t) {
    if (slot_is_stop_tok(sl, t)) return true;
    if (sl.cfg.tokenizer && sl.cfg.tokenizer->is_special(t)) return true;
    return false;
  }

  static void slot_record_tok(ActiveSlot& sl, int32_t tok) {
    if (sl.cfg.presence_penalty != 0.0f || sl.cfg.frequency_penalty != 0.0f) {
      sl.gen_counts[tok] += 1;
    }
    if (std::abs(sl.cfg.repetition_penalty - 1.0f) > 1e-6f) {
      sl.seen_all.insert(tok);
    }
    if (sl.prose_state) sl.prose_state->push(tok);
  }

  static bool slot_deliver_tok(ActiveSlot& sl, int32_t tok, const TokenLogprob* lp) {
    if (sl.req && sl.req->on_completion_token) {
      if (!sl.req->on_completion_token(sl.comp_idx, tok, lp)) return false;
    }
    if (sl.cfg.on_token_ex) {
      if (!sl.cfg.on_token_ex(tok, lp)) return false;
    }
    if (sl.cfg.on_token) {
      if (!sl.cfg.on_token(tok)) return false;
    }
    return true;
  }

  void init_slot_common_state(ActiveSlot& sl,
                              const std::shared_ptr<BatchRequestSpec>& req,
                              int comp_idx,
                              int fork_count) {
    sl.req = req;
    sl.comp_idx = comp_idx;
    sl.fork_count = fork_count;
    sl.cfg = req->cfg;
    sl.cfg.seed = req->cfg.seed + static_cast<uint64_t>(comp_idx) * 0x9E3779B97F4A7C15ULL;
    sl.grammar_switcher = req->make_grammar_switcher ? req->make_grammar_switcher(comp_idx) : req->cfg.on_grammar_switch;
    sl.active_grammar = sl.cfg.grammar;
    sl.g_state = (sl.active_grammar != nullptr) ? sl.active_grammar->start_state() : JsonGrammarState{};
    sl.rng.seed(sl.cfg.seed);
    sl.gen_counts.clear();
    sl.seen_all.clear();
    if (std::abs(sl.cfg.repetition_penalty - 1.0f) > 1e-6f) {
      sl.seen_all.reserve(req->prompt.size() + static_cast<size_t>(std::min(req->max_new_tokens, 4096)));
      for (int32_t t : req->prompt) sl.seen_all.insert(t);
    }
    sl.suffix_drafter.reset(req->prompt);
    sl.prose_state = std::make_unique<ProseState>(
        sl.cfg.tokenizer ? ProseTable::from_tokenizer(*sl.cfg.tokenizer) : nullptr);
    sl.adaptive_relax = AdaptiveRelaxState{};
    sl.recycling.reset();
    if (recycling_mode > 0 && sl.cfg.temperature <= 0.0f &&
        sl.active_grammar == nullptr && !static_cast<bool>(sl.grammar_switcher)) {
      sl.recycling = std::make_unique<TokenRecyclingCache>();
      sl.recycling->ingest_prompt(req->prompt.data(), req->prompt.size());
    }
    sl.prev_root_tok = req->prompt.empty() ? -1 : req->prompt.back();
    sl.recent_tau_ema = 5.0;
    sl.alpha_ewma = 0.93;
    sl.ema_pred_p0 = 0.78;
    sl.ema_true_hit0 = 0.78;
    sl.cal_obs = 0;
    sl.res = SpecResult{};
  }

  void sync_dflash_if_pending() {
    if (dflash && dflash_ingest_pending) {
      dflash->sync_stream();
      dflash_ingest_pending = false;
    }
  }

  void invalidate_nonpaged_prefix_cache() {
    nonpaged_cached_tokens.clear();
    nonpaged_cached_mm_hashes.clear();
  }

  static void notify_pending_item_failure(const PendingItem& item,
                                          const std::string& err_msg,
                                          bool kv_exh) {
    if (!item.req || !item.req->on_completion_done) return;
    const int n_f = std::max(1, item.fork_count);
    for (int fk = 0; fk < n_f; ++fk) {
      SpecResult r{};
      r.failed = true;
      r.kv_exhausted = kv_exh;
      r.error_message = err_msg;
      item.req->on_completion_done(item.comp_idx + fk, std::move(r));
    }
  }

  void retire_slot(int slot_id, bool was_cancelled) {
    auto& sl = slots[static_cast<size_t>(slot_id)];
    if (sl.phase == SlotRunPhase::Idle) return;
    if (sl.phase == SlotRunPhase::Decoding) {
      const auto t_now = std::chrono::steady_clock::now();
      sl.res.gen_ms = std::chrono::duration<double, std::milli>(t_now - sl.t_gen_start).count();
    }
    sl.res.committed_kv_len = target.slot_seq_len(slot_id);
    sl.res.cancelled = was_cancelled;

    const bool keep_single_kv =
        sl.cfg.preserve_kv_on_exit && (max_slots == 1) && !was_cancelled && !sl.res.failed &&
        (sl.res.committed_kv_len > 0);
    if (keep_single_kv && !target.uses_paged_kv() && sl.req) {
      nonpaged_cached_tokens.assign(sl.req->prompt.begin(), sl.req->prompt.end());
      nonpaged_cached_tokens.insert(nonpaged_cached_tokens.end(), sl.res.tokens.begin(), sl.res.tokens.end());
      nonpaged_cached_mm_hashes.assign(nonpaged_cached_tokens.size(), 0ull);
      const size_t copy_mm = std::min(sl.cfg.pos_mm_hashes.size(), sl.req->prompt.size());
      for (size_t i = 0; i < copy_mm; ++i) nonpaged_cached_mm_hashes[i] = sl.cfg.pos_mm_hashes[i];
      if (static_cast<size_t>(sl.res.committed_kv_len) <= nonpaged_cached_tokens.size()) {
        nonpaged_cached_tokens.resize(static_cast<size_t>(sl.res.committed_kv_len));
        nonpaged_cached_mm_hashes.resize(static_cast<size_t>(sl.res.committed_kv_len));
      } else {
        invalidate_nonpaged_prefix_cache();
      }
    } else if (!keep_single_kv) {
      if (max_slots == 1 && !target.uses_paged_kv()) invalidate_nonpaged_prefix_cache();
      sync_dflash_if_pending();
      target.release_slot(slot_id);
      if (dflash) dflash->reset_slot(slot_id);
    }

    auto done_req = sl.req;
    const int done_comp = sl.comp_idx;
    const bool notify_leftover = (was_cancelled || sl.res.failed) && (sl.phase == SlotRunPhase::Prefilling);
    const int leftover_forks = notify_leftover ? std::max(0, sl.fork_count - 1) : 0;
    const bool done_failed = sl.res.failed;
    const bool done_kv_exh = sl.res.kv_exhausted;
    const std::string done_err = sl.res.error_message;
    SpecResult done_res = std::move(sl.res);
    const uint64_t gen_n = static_cast<uint64_t>(done_res.tokens.size());

    sl.phase = SlotRunPhase::Idle;
    sl.req.reset();
    sl.grammar_switcher = {};
    sl.active_grammar = nullptr;
    sl.g_state = {};
    sl.pf_cursor = 0;
    sl.swa_snap_boundary = 0;

    {
      std::lock_guard<std::mutex> lk(mu);
      if (was_cancelled) {
        telem.cancelled_requests += static_cast<uint64_t>(1 + leftover_forks);
      } else {
        telem.completed_requests += 1;
      }
      telem.total_generated_tokens += gen_n;
      refresh_locked_snapshots();
    }

    if (done_req && done_req->on_completion_done) {
      for (int fk = 1; fk <= leftover_forks; ++fk) {
        SpecResult sibling_res{};
        sibling_res.cancelled = was_cancelled;
        sibling_res.failed = done_failed;
        sibling_res.kv_exhausted = done_kv_exh;
        sibling_res.error_message = done_err;
        done_req->on_completion_done(done_comp + fk, std::move(sibling_res));
      }
      done_req->on_completion_done(done_comp, std::move(done_res));
    }
  }

  void fail_slot(int slot_id, std::string err_msg, bool kv_exh = false) {
    auto& sl = slots[static_cast<size_t>(slot_id)];
    if (sl.phase == SlotRunPhase::Idle) return;
    sl.res.failed = true;
    sl.res.kv_exhausted = kv_exh;
    sl.res.error_message = std::move(err_msg);
    retire_slot(slot_id, /*was_cancelled=*/false);
  }

  // Samples first token after prefill for `sl` (mutating a local copy of `base_logits` when host logits are used)
  // and transitions `sl` either to `Decoding` or retires it immediately if done.
  void activate_post_prefill_slot(int slot_id,
                                  int32_t raw_argmax_tok,
                                  const std::vector<float>& base_logits,
                                  const engine::Top20Row& first_top20,
                                  bool have_host_logits,
                                  bool have_top20,
                                  double prefill_ms) {
    auto& sl = slots[static_cast<size_t>(slot_id)];
    const int V = target.spec().n_vocab;
    const bool greedy = (sl.cfg.temperature <= 0.0f);
    const bool use_mods = has_logit_modifiers(sl.cfg);
    const bool want_lp = sl.cfg.collect_logprobs;
    const int top_lp_k = std::clamp(sl.cfg.top_logprobs, 0, engine::Top20Row::kK);

    int32_t first_tok = raw_argmax_tok;
    std::vector<float> work_logits;
    if (have_host_logits) {
      work_logits = base_logits;
      if (use_mods) {
        apply_logit_modifiers(work_logits.data(), V, sl.cfg, sl.gen_counts, sl.seen_all);
        if (greedy && sl.active_grammar == nullptr) first_tok = argmax_logits(work_logits.data(), V);
      }
      if (sl.active_grammar != nullptr) {
        const int32_t g_top = sl.active_grammar->mask_logits(sl.g_state, work_logits.data(), V);
        if (greedy) first_tok = g_top;
      }
      if (!greedy) {
        std::vector<float> p_buf;
        softmax_sample_probs(work_logits.data(), V, sl.cfg.temperature,
                             sl.cfg.top_p, sl.cfg.top_k, sl.cfg.min_p, p_buf);
        first_tok = sample_categorical(p_buf, sl.rng);
      }
    }

    sl.res.prefill_ms = prefill_ms;
    sl.cur_tok = first_tok;
    sl.res.tokens.push_back(first_tok);
    const TokenLogprob* lp_ptr = nullptr;
    if (want_lp) {
      if (have_host_logits && !work_logits.empty()) {
        sl.res.logprobs.push_back(build_token_logprob_from_logits(first_tok, work_logits.data(), V, top_lp_k));
      } else if (have_top20) {
        sl.res.logprobs.push_back(build_token_logprob_from_top20(first_tok, first_top20, top_lp_k));
      }
      if (!sl.res.logprobs.empty()) lp_ptr = &sl.res.logprobs.back();
    }
    slot_record_tok(sl, first_tok);

    if (slot_is_stop_tok(sl, first_tok)) {
      sl.res.hit_stop_token = true;
      retire_slot(slot_id, /*was_cancelled=*/false);
      return;
    }
    if (!slot_deliver_tok(sl, first_tok, lp_ptr)) {
      sl.res.stopped_by_callback = true;
      const bool was_canc = (sl.cfg.is_cancelled && sl.cfg.is_cancelled());
      retire_slot(slot_id, was_canc);
      return;
    }
    if (static_cast<int>(sl.res.tokens.size()) >= sl.req->max_new_tokens) {
      retire_slot(slot_id, /*was_cancelled=*/false);
      return;
    }
    if (sl.active_grammar != nullptr) {
      sl.g_state = sl.active_grammar->advance(sl.g_state, first_tok);
    }
    if (sl.grammar_switcher) {
      DynamicGrammarSwitch sw{};
      if (sl.grammar_switcher(first_tok, sl.active_grammar, sl.g_state, sw)) {
        sl.active_grammar = sw.grammar;
        sl.g_state = sw.state;
      }
    }
    sl.phase = SlotRunPhase::Decoding;
    sl.t_gen_start = std::chrono::steady_clock::now();
  }

  void sweep_cancellations() {
    // 1) Sweep queued requests:
    std::vector<PendingItem> cancelled_q;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (auto it = pending_queue.begin(); it != pending_queue.end(); ) {
        if (it->req && it->req->cfg.is_cancelled && it->req->cfg.is_cancelled()) {
          cancelled_q.push_back(*it);
          telem.cancelled_requests += static_cast<uint64_t>(std::max(1, it->fork_count));
          it = pending_queue.erase(it);
        } else {
          ++it;
        }
      }
      if (!cancelled_q.empty()) refresh_locked_snapshots();
    }
    for (const auto& item : cancelled_q) {
      if (item.req && item.req->on_completion_done) {
        for (int fk = 0; fk < item.fork_count; ++fk) {
          SpecResult r{};
          r.cancelled = true;
          item.req->on_completion_done(item.comp_idx + fk, std::move(r));
        }
      }
    }

    // 2) Sweep active slots:
    for (int s = 0; s < max_slots; ++s) {
      auto& sl = slots[static_cast<size_t>(s)];
      if (sl.phase == SlotRunPhase::Idle || !sl.req) continue;
      if (sl.cfg.is_cancelled && sl.cfg.is_cancelled()) {
        retire_slot(s, /*was_cancelled=*/true);
      }
    }
  }

  int reserved_prefill_pages_for_pool(const engine::KvPagePool* pool, int exclude_slot = -1) const {
    if (!pool) return 0;
    int total = 0;
    for (int p = 0; p < max_slots; ++p) {
      if (p == exclude_slot) continue;
      const auto& act = slots[static_cast<size_t>(p)];
      if (act.phase != SlotRunPhase::Prefilling || !act.req) continue;
      const int rem = pool->pages_needed_for_capacity(p, static_cast<int>(act.req->prompt.size()));
      if (rem > 0) total += rem;
    }
    return total;
  }

  bool has_any_decoding_slot(int exclude_slot = -1) const {
    for (int p = 0; p < max_slots; ++p) {
      if (p == exclude_slot) continue;
      if (slots[static_cast<size_t>(p)].phase == SlotRunPhase::Decoding) return true;
    }
    return false;
  }

  void admit_pending_requests() {
    auto shares_inflight_leader_prefix = [&](const PendingItem& cand) -> bool {
      if (!target.uses_paged_kv() || !cand.req ||
          static_cast<int>(cand.req->prompt.size()) <= engine::kKvPageTokens) {
        return false;
      }
      auto mm_at = [](const std::vector<uint64_t>& v, int idx) -> uint64_t {
        return (static_cast<size_t>(idx) < v.size()) ? v[static_cast<size_t>(idx)] : 0ull;
      };
      for (int p = 0; p < max_slots; ++p) {
        const auto& act = slots[static_cast<size_t>(p)];
        if (act.phase != SlotRunPhase::Prefilling || !act.req) continue;
        // Only hold back followers when the active Leader has an uncomputed shared prefix boundary
        // (`swa_snap_boundary > pf_cursor`) that `cand` ALSO matches beyond `pf_cursor`!
        if (act.swa_snap_boundary <= act.pf_cursor) continue;
        const int check_len = std::min(act.swa_snap_boundary, act.pf_cursor + engine::kKvPageTokens);
        if (static_cast<int>(act.req->prompt.size()) < check_len ||
            static_cast<int>(cand.req->prompt.size()) < check_len) {
          continue;
        }
        if (std::memcmp(act.req->prompt.data(), cand.req->prompt.data(),
                        static_cast<size_t>(check_len) * sizeof(int32_t)) != 0) {
          continue;
        }
        bool mm_same = true;
        for (int k = 0; k < check_len; ++k) {
          if (mm_at(act.cfg.pos_mm_hashes, k) != mm_at(cand.req->cfg.pos_mm_hashes, k)) {
            mm_same = false;
            break;
          }
        }
        if (mm_same) return true;
      }
      return false;
    };

    for (int s = 0; s < max_slots; ++s) {
      if (slots[static_cast<size_t>(s)].phase != SlotRunPhase::Idle) continue;
      PendingItem item{};
      bool found = false;
      int follower_lcp64 = 0;
      bool pending_was_empty_after = false;
      {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = pending_queue.begin(); it != pending_queue.end(); ++it) {
          if (!shares_inflight_leader_prefix(*it)) {
            item = *it;
            pending_queue.erase(it);
            telem.queued_requests = static_cast<uint64_t>(pending_queue.size());
            pending_was_empty_after = pending_queue.empty();
            found = true;
            if (target.uses_paged_kv() && item.req &&
                static_cast<int>(item.req->prompt.size()) >= engine::kKvPageTokens) {
              auto mm_at = [](const std::vector<uint64_t>& v, int idx) -> uint64_t {
                return (static_cast<size_t>(idx) < v.size()) ? v[static_cast<size_t>(idx)] : 0ull;
              };
              int best_lcp = std::numeric_limits<int>::max();
              for (const auto& oth : pending_queue) {
                if (!oth.req || static_cast<int>(oth.req->prompt.size()) < engine::kKvPageTokens) continue;
                const int lim = std::min(static_cast<int>(item.req->prompt.size()),
                                         static_cast<int>(oth.req->prompt.size()));
                int lcp = 0;
                while (lcp < lim &&
                       item.req->prompt[static_cast<size_t>(lcp)] == oth.req->prompt[static_cast<size_t>(lcp)] &&
                       mm_at(item.req->cfg.pos_mm_hashes, lcp) == mm_at(oth.req->cfg.pos_mm_hashes, lcp)) {
                  ++lcp;
                }
                const int b64 = (lcp / engine::kKvPageTokens) * engine::kKvPageTokens;
                if (b64 >= engine::kKvPageTokens && b64 < best_lcp) {
                  best_lcp = b64;
                }
              }
              if (best_lcp != std::numeric_limits<int>::max()) {
                follower_lcp64 = best_lcp;
              }
            }
            break;
          }
        }
      }
      if (!found) break;
      if (!item.req || item.req->prompt.empty() || item.req->max_new_tokens <= 0) {
        if (item.req && item.req->on_completion_done) {
          for (int fk = 0; fk < item.fork_count; ++fk) {
            SpecResult empty_res{};
            item.req->on_completion_done(item.comp_idx + fk, std::move(empty_res));
          }
        }
        continue;
      }

      const int prompt_len = static_cast<int>(item.req->prompt.size());
      const size_t phys_pf_cap = static_cast<size_t>(std::max(
          1, target.uses_paged_kv() ? target.max_per_slot_prefill_chunk() : target.stats().max_batch));

      // Upfront Gemma 4 bidirectional vision block capacity check (fail cleanly instead of splitting mid-image!).
      if (target.spec().family == model::Family::Gemma4) {
        bool mm_too_large = false;
        int bad_mm_toks = 0;
        for (const auto& sp : item.req->cfg.mm_spans) {
          if (sp.num_tokens > 0 && static_cast<size_t>(sp.num_tokens) > phys_pf_cap) {
            mm_too_large = true;
            bad_mm_toks = sp.num_tokens;
            break;
          }
        }
        if (mm_too_large) {
          notify_pending_item_failure(
              item,
              "Gemma 4 image span (" + std::to_string(bad_mm_toks) +
                  " tokens) exceeds per-slot prefill capacity (" + std::to_string(phys_pf_cap) + ")",
              /*kv_exh=*/false);
          continue;
        }
      }

      // Compute active slots & reserved pages for all currently in-flight slots BEFORE touching `s`:
      bool any_other_active = false;
      int target_inflight_reserved = 0;
      int df_inflight_reserved = 0;
      const engine::KvPagePool* tpool = target.uses_paged_kv() ? target.kv_pool() : nullptr;
      const engine::KvPagePool* dfpool = (dflash != nullptr) ? dflash->kv_pool() : nullptr;
      for (int p = 0; p < max_slots; ++p) {
        if (p == s) continue;
        const auto& act = slots[static_cast<size_t>(p)];
        if (act.phase == SlotRunPhase::Idle || !act.req) continue;
        any_other_active = true;
        const int act_plen = static_cast<int>(act.req->prompt.size());
        if (tpool) {
          if (act.phase == SlotRunPhase::Prefilling) {
            const int rem_p = tpool->pages_needed_for_capacity(p, act_plen);
            if (rem_p > 0) target_inflight_reserved += rem_p;
          }
          if (act.req->max_new_tokens > 1) target_inflight_reserved += 1;
        }
        if (dfpool) {
          if (act.phase == SlotRunPhase::Prefilling) {
            const int rem_df = dfpool->pages_needed_for_capacity(p, act_plen);
            if (rem_df > 0) df_inflight_reserved += rem_df;
          }
          if (act.req->max_new_tokens > 1) df_inflight_reserved += 1;
        }
      }

      const int prompt_pages_ub = (prompt_len + engine::kKvPageMask) >> engine::kKvPageShift;
      if (tpool && (prompt_pages_ub > tpool->total_pages() || prompt_pages_ub > tpool->max_pages_per_slot())) {
        notify_pending_item_failure(
            item,
            "Prompt (" + std::to_string(prompt_len) + " tokens, " + std::to_string(prompt_pages_ub) +
                " pages) exceeds paged KV pool capacity (" + std::to_string(tpool->total_pages()) + " pages)",
            /*kv_exh=*/true);
        continue;
      }
      if (dfpool && (prompt_pages_ub > dfpool->total_pages() || prompt_pages_ub > dfpool->max_pages_per_slot())) {
        notify_pending_item_failure(
            item,
            "Prompt (" + std::to_string(prompt_len) + " tokens) exceeds DFlash paged KV pool capacity",
            /*kv_exh=*/true);
        continue;
      }

      sync_dflash_if_pending();
      const bool nonpaged_single = (max_slots == 1) && !target.uses_paged_kv();
      if (!nonpaged_single) {
        target.release_slot(s);
        if (dflash) dflash->reset_slot(s);
      }

      auto& sl = slots[static_cast<size_t>(s)];
      init_slot_common_state(sl, item.req, item.comp_idx, item.fork_count);

      int match_cap = engine::clamp_gemma4_boundary_outside_mm_spans(
          target.spec().family, std::max(0, prompt_len - 1), /*align_step=*/1, sl.cfg.mm_spans);
      int reuse_n = 0;
      if (target.uses_paged_kv() && match_cap >= engine::kKvPageTokens) {
        while (match_cap >= engine::kKvPageTokens) {
          const auto pm = target.match_and_bind_slot_prefix(s, item.req->prompt, sl.cfg.pos_mm_hashes, match_cap);
          const int safe_reuse = engine::clamp_gemma4_boundary_outside_mm_spans(
              target.spec().family, pm.matched_tokens, engine::kKvPageTokens, sl.cfg.mm_spans);
          if (safe_reuse == pm.matched_tokens) {
            reuse_n = pm.matched_tokens;
            break;
          }
          // Page-aligned Radix hit landed inside a Gemma 4 bidirectional vision block: unbind and retry below it.
          target.release_slot(s);
          if (safe_reuse < engine::kKvPageTokens) {
            reuse_n = 0;
            break;
          }
          match_cap = safe_reuse;
        }
        if (reuse_n > 0 && dflash != nullptr) {
          (void)dflash->restore_slot_swa_snapshot(
              s, std::span<const int32_t>(item.req->prompt.data(), static_cast<size_t>(reuse_n)));
        }
      } else if (nonpaged_single) {
        // Restore v0.3.0 single-slot non-paged LCP prefix reuse (checking tokens, image hashes, target & drafter bounds).
        auto mm_at = [](const std::vector<uint64_t>& v, int idx) -> uint64_t {
          return (static_cast<size_t>(idx) < v.size()) ? v[static_cast<size_t>(idx)] : 0ull;
        };
        int lcp = 0;
        const int lim = std::min(match_cap, static_cast<int>(nonpaged_cached_tokens.size()));
        while (lcp < lim &&
               nonpaged_cached_tokens[static_cast<size_t>(lcp)] == item.req->prompt[static_cast<size_t>(lcp)] &&
               mm_at(nonpaged_cached_mm_hashes, lcp) == mm_at(sl.cfg.pos_mm_hashes, lcp)) {
          ++lcp;
        }
        lcp = engine::clamp_gemma4_boundary_outside_mm_spans(
            target.spec().family, lcp, /*align_step=*/1, sl.cfg.mm_spans);
        if (lcp > 0 && target.can_reuse_kv_prefix(lcp) &&
            (!dflash || dflash->can_reuse_kv_prefix(lcp))) {
          target.truncate_slot(0, lcp);
          if (dflash) dflash->truncate_slot(0, lcp);
          reuse_n = lcp;
        } else {
          invalidate_nonpaged_prefix_cache();
          target.release_slot(0);
          if (dflash) dflash->reset_slot(0);
          reuse_n = 0;
        }
      }

      // Admission KV page-budget gate (after Radix prefix binding so shared pages are accurately deduplicated!).
      if (tpool || dfpool) {
        const int t_need = tpool ? tpool->pages_needed_for_capacity(s, prompt_len) : 0;
        const int t_avail = tpool ? (tpool->available_allocatable_pages() - target_inflight_reserved) : 0;
        const int df_need = dfpool ? dfpool->pages_needed_for_capacity(s, prompt_len) : 0;
        const int df_avail = dfpool ? (dfpool->available_allocatable_pages() - df_inflight_reserved) : 0;
        const bool target_fits = (!tpool) || (t_need >= 0 && t_need <= t_avail);
        const bool df_fits = (!dfpool) || (df_need >= 0 && df_need <= df_avail);
        if (!target_fits || !df_fits) {
          target.release_slot(s);
          if (dflash) dflash->reset_slot(s);
          sl.req.reset();
          sl.grammar_switcher = {};
          sl.active_grammar = nullptr;
          if (any_other_active) {
            std::lock_guard<std::mutex> lk(mu);
            pending_queue.push_front(std::move(item));
            telem.queued_requests = static_cast<uint64_t>(pending_queue.size());
            refresh_locked_snapshots();
            break;
          }
          notify_pending_item_failure(item, "Paged KV pool cannot fit request prompt", /*kv_exh=*/true);
          continue;
        }
      }

      int snap_b = 0;
      if (follower_lcp64 > reuse_n && follower_lcp64 < prompt_len) {
        // Active Leader with queued followers sharing `follower_lcp64` tokens beyond `reuse_n`:
        snap_b = follower_lcp64;
      } else if (pending_was_empty_after) {
        // Lone request (no concurrent peers waiting to pack): cache last aligned page for future warm waves!
        bool any_other_pf = false;
        for (int p = 0; p < max_slots; ++p) {
          if (p != s && slots[static_cast<size_t>(p)].phase == SlotRunPhase::Prefilling) {
            any_other_pf = true;
            break;
          }
        }
        if (!any_other_pf) {
          snap_b = (prompt_len / engine::kKvPageTokens) * engine::kKvPageTokens;
        }
      }
      snap_b = engine::clamp_gemma4_boundary_outside_mm_spans(
          target.spec().family, snap_b, engine::kKvPageTokens, sl.cfg.mm_spans);

      sl.phase = SlotRunPhase::Prefilling;
      sl.pf_cursor = reuse_n;
      sl.swa_snap_boundary = (snap_b > reuse_n && snap_b < prompt_len) ? snap_b : 0;
      sl.res.reused_prefix_tokens = reuse_n;
      sl.res.prefilled_tokens = prompt_len - reuse_n;
      sl.t_pf_start = std::chrono::steady_clock::now();

      {
        std::lock_guard<std::mutex> lk(mu);
        telem.total_prompt_tokens += static_cast<uint64_t>(prompt_len);
        telem.total_cached_prefix_tokens += static_cast<uint64_t>(reuse_n);
        refresh_locked_snapshots();
      }
    }
  }

  void finish_prefilled_slot(int sid,
                             int32_t first_tok_or_argmax,
                             const std::vector<float>& first_logits,
                             const engine::Top20Row& first_top20,
                             bool have_host_logits,
                             bool have_top20) {
    auto& sl = slots[static_cast<size_t>(sid)];
    const int prompt_len = static_cast<int>(sl.req->prompt.size());
    const auto t_pf_end = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t_pf_end - sl.t_pf_start).count();

    // Fork `n - 1` sibling completions (`fork_slot` zero-reprefill when free slots exist; Radix queue fallback otherwise)!
    const int total_forks = sl.fork_count;
    const int base_comp = sl.comp_idx;
    const auto shared_req = sl.req;
    sl.fork_count = 1;

    std::vector<int> forked_slots;
    const engine::KvPagePool* tpool = target.uses_paged_kv() ? target.kv_pool() : nullptr;
    const engine::KvPagePool* dfpool = (dflash != nullptr) ? dflash->kv_pool() : nullptr;
    const int fork_cow_pages = ((prompt_len % engine::kKvPageTokens) != 0) ? 1 : 0;
    for (int fk = 1; fk < total_forks; ++fk) {
      const int child_comp = base_comp + fk;
      int dst_slot = -1;
      const bool fork_fits_reserved =
          (!tpool || fork_cow_pages + reserved_prefill_pages_for_pool(tpool, sid) <= tpool->available_allocatable_pages()) &&
          (!dfpool || fork_cow_pages + reserved_prefill_pages_for_pool(dfpool, sid) <= dfpool->available_allocatable_pages());
      if (fork_fits_reserved) {
        for (int cand = 0; cand < max_slots; ++cand) {
          if (cand != sid && slots[static_cast<size_t>(cand)].phase == SlotRunPhase::Idle) {
            if (target.fork_slot(sid, cand)) {
              if (!dflash || dflash->fork_slot(sid, cand)) {
                dst_slot = cand;
                break;
              }
              target.release_slot(cand);
            }
          }
        }
      }
      if (dst_slot >= 0) {
        auto& child = slots[static_cast<size_t>(dst_slot)];
        init_slot_common_state(child, shared_req, child_comp, /*fork_count=*/1);
        child.phase = SlotRunPhase::Prefilling;
        child.pf_cursor = prompt_len;
        child.res.reused_prefix_tokens = prompt_len;
        child.res.prefilled_tokens = 0;
        child.t_pf_start = t_pf_end;
        forked_slots.push_back(dst_slot);
      } else {
        std::lock_guard<std::mutex> lk(mu);
        pending_queue.push_front(PendingItem{shared_req, child_comp, /*fork_count=*/1});
      }
    }

    activate_post_prefill_slot(sid, first_tok_or_argmax, first_logits, first_top20, have_host_logits, have_top20, pf_ms);
    for (int fslot : forked_slots) {
      activate_post_prefill_slot(fslot, first_tok_or_argmax, first_logits, first_top20, have_host_logits, have_top20, 0.0);
    }
  }

  // Returns `true` if `chosen` made progress or terminated, or `false` if deferred due to transient KV pressure
  // while another decoding slot is active.
  bool run_single_slot_prefill_chunk(int chosen, int token_budget) {
    sync_dflash_if_pending();
    auto& sl = slots[static_cast<size_t>(chosen)];
    const auto& prompt = sl.req->prompt;
    const int prompt_len = static_cast<int>(prompt.size());
    const int cur_off = sl.pf_cursor;
    int limit_pos = (sl.swa_snap_boundary > cur_off) ? sl.swa_snap_boundary : prompt_len;
    if (limit_pos < prompt_len && target.spec().family == model::Family::Gemma4 && !sl.cfg.mm_spans.empty()) {
      const int safe_lim = engine::clamp_gemma4_boundary_outside_mm_spans(
          target.spec().family, limit_pos, engine::kKvPageTokens, sl.cfg.mm_spans);
      limit_pos = (safe_lim > cur_off) ? safe_lim : prompt_len;
    }
    const size_t phys_cap = static_cast<size_t>(std::max(
        1, target.uses_paged_kv() ? target.max_per_slot_prefill_chunk() : target.stats().max_batch));
    size_t step_cap = std::min(phys_cap, static_cast<size_t>(std::max(1, token_budget)));
    if (target.spec().family == model::Family::Gemma4 && !sl.cfg.mm_spans.empty()) {
      for (const auto& sp : sl.cfg.mm_spans) {
        if (sp.num_tokens <= 0) continue;
        if (static_cast<size_t>(sp.num_tokens) > phys_cap) {
          fail_slot(chosen,
                    "Gemma 4 image span (" + std::to_string(sp.num_tokens) +
                        " tokens) exceeds per-slot prefill capacity (" + std::to_string(phys_cap) + ")",
                    /*kv_exh=*/false);
          return true;
        }
        // When `cur_off` begins at or inside a bidirectional Gemma 4 image span, expand scheduling budget up to
        // physical capacity so the entire image block is ingested atomically in ONE chunk.
        if (sp.token_offset <= cur_off && cur_off < sp.token_offset + sp.num_tokens) {
          step_cap = phys_cap;
          break;
        }
      }
    }

    size_t chunk_sz = engine::plan_prefill_chunk_size(
        target.spec().family,
        static_cast<size_t>(cur_off),
        static_cast<size_t>(limit_pos),
        cur_off,
        step_cap,
        /*l2_adaptive_pf_chunk=*/false,
        sl.cfg.mm_spans);
    if (chunk_sz == 0) {
      chunk_sz = engine::plan_prefill_chunk_size(
          target.spec().family,
          static_cast<size_t>(cur_off),
          static_cast<size_t>(limit_pos),
          cur_off,
          phys_cap,
          /*l2_adaptive_pf_chunk=*/false,
          sl.cfg.mm_spans);
    }
    if (chunk_sz == 0) {
      chunk_sz = std::min(phys_cap, static_cast<size_t>(limit_pos - cur_off));
    }

    const int chunk_end = cur_off + static_cast<int>(chunk_sz);
    const bool is_final_chunk = (chunk_end >= prompt_len);

    // Post-condition check: never emit a chunk that partially slices ANY Gemma 4 bidirectional vision block!
    if (target.spec().family == model::Family::Gemma4 && !sl.cfg.mm_spans.empty()) {
      for (const auto& sp : sl.cfg.mm_spans) {
        if (sp.num_tokens <= 0) continue;
        const int sp_lo = sp.token_offset;
        const int sp_hi = sp.token_offset + sp.num_tokens;
        const bool overlaps = (std::max(cur_off, sp_lo) < std::min(chunk_end, sp_hi));
        if (overlaps && (cur_off > sp_lo || chunk_end < sp_hi)) {
          fail_slot(chosen,
                    "Gemma 4 image span [" + std::to_string(sp_lo) + ", " + std::to_string(sp_hi) +
                        ") would be split by prefill chunk [" + std::to_string(cur_off) + ", " +
                        std::to_string(chunk_end) + ")",
                    /*kv_exh=*/false);
          return true;
        }
      }
    }

    // Per-slot KV page pre-flight check so recoverable KV exhaustion never kills innocent active peer slots:
    const engine::KvPagePool* tpool = target.uses_paged_kv() ? target.kv_pool() : nullptr;
    const engine::KvPagePool* dfpool = (dflash != nullptr) ? dflash->kv_pool() : nullptr;
    if (tpool || dfpool) {
      const int t_need = tpool ? tpool->pages_needed_for_capacity(chosen, chunk_end) : 0;
      const int df_need = dfpool ? dfpool->pages_needed_for_capacity(chosen, chunk_end) : 0;
      const bool t_ok = (!tpool) || (t_need >= 0 && t_need <= tpool->available_allocatable_pages());
      const bool df_ok = (!dfpool) || (df_need >= 0 && df_need <= dfpool->available_allocatable_pages());
      if (!t_ok || !df_ok) {
        if (t_need >= 0 && df_need >= 0 && has_any_decoding_slot(chosen)) {
          return false;
        }
        fail_slot(chosen, "Paged KV pool exhausted during prefill", /*kv_exh=*/true);
        return true;
      }
    }
    const auto chunk_toks = std::span<const int32_t>(prompt.data() + cur_off, chunk_sz);

    std::vector<engine::MultimodalEmbedSpan> chunk_mm;
    const int embd = target.spec().n_embd;
    for (const auto& sp : sl.cfg.mm_spans) {
      if (sp.num_tokens <= 0) continue;
      const int lo = std::max(cur_off, sp.token_offset);
      const int hi = std::min(chunk_end, sp.token_offset + sp.num_tokens);
      if (lo < hi) {
        const size_t skip_e = static_cast<size_t>(lo - sp.token_offset) * static_cast<size_t>(embd);
        const size_t rem_e = (sp.num_elems > 0)
                                 ? (sp.num_elems - skip_e)
                                 : (static_cast<size_t>(hi - lo) * static_cast<size_t>(embd));
        chunk_mm.push_back(engine::MultimodalEmbedSpan{
            lo - cur_off,
            hi - lo,
            sp.embeds_f32 + skip_e,
            (sp.hidden_size > 0) ? sp.hidden_size : embd,
            rem_e,
        });
      }
    }
    std::span<const uint64_t> chunk_hashes{};
    if (sl.cfg.pos_mm_hashes.size() >= static_cast<size_t>(chunk_end)) {
      chunk_hashes = std::span<const uint64_t>(sl.cfg.pos_mm_hashes.data() + cur_off, chunk_sz);
    }

    if (dflash) {
      const int swa_keep = dflash->swa_tail_keep_tokens();
      const int min_tap_pos =
          (swa_keep > 0 && prompt_len > swa_keep)
              ? std::max(sl.res.reused_prefix_tokens, prompt_len - swa_keep)
              : 0;
      const int sid = chosen;
      DFlashDrafter* df_ptr = dflash;
      target.configure_target_taps(
          dflash->spec().target_layer_ids,
          [df_ptr, sid](const uint16_t* d_taps, int start_pos, int count) {
            df_ptr->ingest_slot_contiguous_taps(sid, d_taps, start_pos, count);
          },
          min_tap_pos);
    }

    const int V = target.spec().n_vocab;
    const bool greedy = (sl.cfg.temperature <= 0.0f);
    int32_t stop_ids[16] = {};
    int32_t n_stop_ids = 0;
    const bool ok_gpu_stops = collect_gpu_stop_ids(sl.req->eos_id, sl.cfg.extra_eos_ids, stop_ids, n_stop_ids);
    const bool use_gpu_sample =
        is_final_chunk && (!greedy) && (!sl.cfg.collect_logprobs) && (sl.active_grammar == nullptr) &&
        (!has_logit_modifiers(sl.cfg)) && (sl.fork_count == 1) &&
        target.supports_gpu_specinfer() && ok_gpu_stops;
    const bool need_host_logits =
        is_final_chunk && ((!greedy && !use_gpu_sample) || (sl.active_grammar != nullptr) ||
                           has_logit_modifiers(sl.cfg) || (sl.fork_count > 1));
    const bool want_top20 = is_final_chunk && sl.cfg.collect_logprobs && !need_host_logits;
    std::vector<float> first_logits(need_host_logits ? static_cast<size_t>(V) : 0);
    engine::Top20Row first_top20{};

    int32_t raw_first_tok = 0;
    try {
      raw_first_tok = target.prefill_slot_chunk(
          chosen,
          chunk_toks,
          /*compute_last_logits=*/is_final_chunk,
          need_host_logits ? first_logits.data() : nullptr,
          want_top20 ? &first_top20 : nullptr,
          want_top20,
          chunk_mm,
          chunk_hashes);
    } catch (const std::exception& e) {
      if (dflash) {
        target.configure_target_taps(dflash->spec().target_layer_ids, {}, 0);
      }
      const std::string_view emsg(e.what());
      if (emsg.find("Paged KV pool") != std::string_view::npos) {
        fail_slot(chosen, e.what(), /*kv_exh=*/true);
        return true;
      }
      throw;
    }

    if (dflash) {
      target.configure_target_taps(dflash->spec().target_layer_ids, {}, 0);
    }

    if (use_gpu_sample) {
      engine::TreeWindow dummy_tree;
      dummy_tree.tokens = {chunk_toks.back()};
      dummy_tree.parent = {-1};
      const engine::GpuSpecInferSlotReq pf_req = build_gpu_specinfer_req(
          /*row_offset=*/0, dummy_tree, nullptr, /*max_accept_draft=*/0,
          -1, -1, 0, -1,
          sl.cfg.temperature, sl.cfg.top_p, sl.cfg.top_k, sl.cfg.min_p,
          stop_ids, n_stop_ids, sl.rng);
      engine::GpuSpecInferSlotOut pf_out{};
      if (!target.verify_specinfer_trees_gpu(std::span<const engine::GpuSpecInferSlotReq>(&pf_req, 1), {}, {}, &pf_out)) {
        vx::fail("MultiSlotSpecScheduler: post-prefill verify_specinfer_trees_gpu failed");
      }
      std::vector<int32_t> dummy_acc;
      unpack_gpu_specinfer_out(pf_out, sl.rng, dummy_acc, raw_first_tok);
    }

    sl.pf_cursor = chunk_end;
    if (target.uses_paged_kv() && chunk_end > 0 && (chunk_end % engine::kKvPageTokens) == 0 &&
        (chunk_end == sl.swa_snap_boundary || is_final_chunk)) {
      target.cache_slot_swa_snapshot(chosen);
      if (dflash) {
        dflash->cache_slot_swa_snapshot(chosen, std::span<const int32_t>(prompt.data(), static_cast<size_t>(chunk_end)));
      }
    }

    if (!is_final_chunk) {
      std::lock_guard<std::mutex> lk(mu);
      refresh_locked_snapshots();
      return true;
    }

    finish_prefilled_slot(chosen, raw_first_tok, first_logits, first_top20, need_host_logits, want_top20);
    {
      std::lock_guard<std::mutex> lk(mu);
      refresh_locked_snapshots();
    }
    return true;
  }

  // Runs one bounded prefill step when `any_dec == true`, OR drains burst prefills when `any_dec == false`
  // using 1-pass ragged multi-slot packed prefill (`prefill_batched_slot_chunks`) + Leader->Follower SWA wakeups!
  void run_prefill_phase(bool any_dec) {
    const int max_passes = any_dec ? 1 : std::max(1, max_slots * 4);
    for (int pass = 0; pass < max_passes; ++pass) {
      if (pass > 0) {
        sweep_cancellations();
        admit_pending_requests();
      }
      const int token_budget = any_dec ? std::max(1, prefill_chunk_tokens) : std::max(64, target.stats().max_batch);

      // 1) Prioritize any Leader slot advancing toward `swa_snap_boundary` (or multimodal slot) via Tensor Core FlashPrefill:
      int special_slot = -1;
      for (int off = 0; off < max_slots; ++off) {
        const int s = (rr_prefill_cursor + off) % max_slots;
        const auto& sl = slots[static_cast<size_t>(s)];
        if (sl.phase != SlotRunPhase::Prefilling) continue;
        if (sl.swa_snap_boundary > sl.pf_cursor || !sl.cfg.mm_spans.empty() || !target.can_batched_prefill_slots()) {
          special_slot = s;
          rr_prefill_cursor = (s + 1) % max_slots;
          break;
        }
      }
      if (special_slot >= 0) {
        const bool was_leader_snap =
            (slots[static_cast<size_t>(special_slot)].swa_snap_boundary >
             slots[static_cast<size_t>(special_slot)].pf_cursor);
        if (!run_single_slot_prefill_chunk(special_slot, token_budget)) {
          return;
        }
        if (was_leader_snap &&
            slots[static_cast<size_t>(special_slot)].phase == SlotRunPhase::Prefilling &&
            slots[static_cast<size_t>(special_slot)].pf_cursor >=
                slots[static_cast<size_t>(special_slot)].swa_snap_boundary) {
          // Immediately admit waiting followers so their short suffixes pack into the next pass!
          admit_pending_requests();
        }
        if (any_dec) return;
        continue;
      }

      // 2) Gather all ready non-MM `Prefilling` slots starting at `rr_prefill_cursor`:
      std::vector<int> cand_slots;
      cand_slots.reserve(static_cast<size_t>(max_slots));
      int max_rem_chunk = 0;
      int sum_prefix = 0;
      for (int off = 0; off < max_slots; ++off) {
        const int s = (rr_prefill_cursor + off) % max_slots;
        const auto& sl = slots[static_cast<size_t>(s)];
        if (sl.phase == SlotRunPhase::Prefilling) {
          cand_slots.push_back(s);
          const int rem = static_cast<int>(sl.req->prompt.size()) - sl.pf_cursor;
          max_rem_chunk = std::max(max_rem_chunk, rem);
          sum_prefix += sl.pf_cursor;
        }
      }
      if (cand_slots.empty()) return;

      // Count TRUE unique physical KV tokens (deduplicating Radix CoW shared pages across slots!):
      const int unique_prefix_toks =
          (target.kv_pool() != nullptr)
              ? (target.kv_pool()->count_unique_pages(cand_slots) * engine::kKvPageTokens)
              : sum_prefix;
      // Single ready slot (or huge unshared L2 working set with large chunks): use Tensor Core `m16n8k16` FlashPrefill!
      if (cand_slots.size() == 1 || (unique_prefix_toks > 32768 && max_rem_chunk > 128)) {
        const int chosen = cand_slots[0];
        rr_prefill_cursor = (chosen + 1) % max_slots;
        if (!run_single_slot_prefill_chunk(chosen, token_budget)) {
          return;
        }
        if (any_dec) return;
        continue;
      }

      // 3) Pack `>= 2` ready slots into ONE single ragged `target.prefill_batched_slot_chunks` pass!
      struct PackedPfEntry {
        int slot_id = 0;
        int cur_off = 0;
        int chunk_sz = 0;
        int chunk_end = 0;
        bool is_final = false;
        bool use_gpu_sample = false;
        bool need_host_logits = false;
        bool want_top20 = false;
        int32_t stop_ids[16] = {};
        int32_t n_stop_ids = 0;
      };
      std::vector<PackedPfEntry> entries;
      std::vector<engine::BatchedPrefillSlotChunk> batch_chunks;
      entries.reserve(cand_slots.size());
      batch_chunks.reserve(cand_slots.size());

      const int per_slot_pf_cap = std::max(1, target.max_per_slot_prefill_chunk());
      const int fair_share = std::min(per_slot_pf_cap, std::max(64, token_budget / static_cast<int>(cand_slots.size())));
      int used_tokens = 0;
      bool any_want_top20 = false;
      int host_logit_rows = 0;

      for (int sid : cand_slots) {
        if (used_tokens >= token_budget) break;
        const auto& sl = slots[static_cast<size_t>(sid)];
        const int prompt_len = static_cast<int>(sl.req->prompt.size());
        const int rem = prompt_len - sl.pf_cursor;
        if (rem <= 0) continue;
        const int room = std::min(token_budget - used_tokens, per_slot_pf_cap);
        const int sub = (rem <= room && (rem <= fair_share || entries.empty() || !any_dec))
                            ? rem
                            : std::min({rem, room, fair_share});
        if (sub <= 0) continue;

        PackedPfEntry pe{};
        pe.slot_id = sid;
        pe.cur_off = sl.pf_cursor;
        pe.chunk_sz = sub;
        pe.chunk_end = pe.cur_off + sub;
        pe.is_final = (pe.chunk_end >= prompt_len);
        if (pe.is_final) {
          const bool greedy = (sl.cfg.temperature <= 0.0f);
          const bool ok_stops = collect_gpu_stop_ids(sl.req->eos_id, sl.cfg.extra_eos_ids, pe.stop_ids, pe.n_stop_ids);
          pe.use_gpu_sample =
              (!greedy) && (!sl.cfg.collect_logprobs) && (sl.active_grammar == nullptr) &&
              (!has_logit_modifiers(sl.cfg)) && (sl.fork_count == 1) && target.supports_gpu_specinfer() && ok_stops;
          pe.need_host_logits =
              (!greedy && !pe.use_gpu_sample) || (sl.active_grammar != nullptr) ||
              has_logit_modifiers(sl.cfg) || (sl.fork_count > 1);
          pe.want_top20 = sl.cfg.collect_logprobs && !pe.need_host_logits;
          if (pe.want_top20) any_want_top20 = true;
          if (pe.need_host_logits) ++host_logit_rows;
        }

        std::span<const uint64_t> ch_hashes{};
        if (sl.cfg.pos_mm_hashes.size() >= static_cast<size_t>(pe.chunk_end)) {
          ch_hashes = std::span<const uint64_t>(sl.cfg.pos_mm_hashes.data() + pe.cur_off, static_cast<size_t>(sub));
        }
        batch_chunks.push_back(engine::BatchedPrefillSlotChunk{
            sid,
            std::span<const int32_t>(sl.req->prompt.data() + pe.cur_off, static_cast<size_t>(sub)),
            ch_hashes,
            pe.is_final,
            pe.need_host_logits,
        });
        entries.push_back(pe);
        used_tokens += sub;
      }

      // Trim packed prefill batch to fit available physical KV pages without throwing across sibling slots:
      const engine::KvPagePool* tpool_pf = target.uses_paged_kv() ? target.kv_pool() : nullptr;
      const engine::KvPagePool* dfpool_pf = (dflash != nullptr) ? dflash->kv_pool() : nullptr;
      if (tpool_pf || dfpool_pf) {
        const int t_avail = tpool_pf ? tpool_pf->available_allocatable_pages() : 0;
        const int df_avail = dfpool_pf ? dfpool_pf->available_allocatable_pages() : 0;
        int t_sum = 0;
        int df_sum = 0;
        size_t keep_n = 0;
        for (; keep_n < entries.size(); ++keep_n) {
          const auto& pe = entries[keep_n];
          const int tn = tpool_pf ? tpool_pf->pages_needed_for_capacity(pe.slot_id, pe.chunk_end) : 0;
          const int dn = dfpool_pf ? dfpool_pf->pages_needed_for_capacity(pe.slot_id, pe.chunk_end) : 0;
          if ((tpool_pf && (tn < 0 || t_sum + tn > t_avail)) ||
              (dfpool_pf && (dn < 0 || df_sum + dn > df_avail))) {
            break;
          }
          t_sum += tn;
          df_sum += dn;
        }
        if (keep_n < entries.size()) {
          entries.resize(keep_n);
          batch_chunks.resize(keep_n);
          host_logit_rows = 0;
          any_want_top20 = false;
          for (const auto& pe : entries) {
            if (pe.need_host_logits) ++host_logit_rows;
            if (pe.want_top20) any_want_top20 = true;
          }
        }
      }

      if (entries.size() <= 1) {
        const int chosen = cand_slots[0];
        rr_prefill_cursor = (chosen + 1) % max_slots;
        if (!run_single_slot_prefill_chunk(chosen, token_budget)) {
          return;
        }
        if (any_dec) return;
        continue;
      }
      rr_prefill_cursor = (entries.back().slot_id + 1) % max_slots;

      sync_dflash_if_pending();
      if (dflash) {
        target.configure_target_taps(dflash->spec().target_layer_ids, {}, 0);
      }

      const int V = target.spec().n_vocab;
      const int B_pf = static_cast<int>(entries.size());
      std::vector<engine::BatchedPrefillSlotResult> pf_results(static_cast<size_t>(B_pf));
      std::vector<int> pf_row_offsets(static_cast<size_t>(B_pf + 1), 0);
      int total_fin_rows = 0;
      for (const auto& pe : entries) {
        if (pe.is_final) ++total_fin_rows;
      }
      std::vector<float> packed_host_logits(
          (host_logit_rows > 0) ? (static_cast<size_t>(total_fin_rows) * static_cast<size_t>(V)) : 0);

      target.prefill_batched_slot_chunks(
          batch_chunks,
          pf_results.data(),
          (host_logit_rows > 0) ? packed_host_logits.data() : nullptr,
          any_want_top20,
          any_want_top20,
          pf_row_offsets.data());

      // 1-pass batched DFlash tap ingestion across all `B_pf` prefill chunks (with SWA tail clipping!):
      if (dflash && target.tap_buffer_bf16() != nullptr) {
        const int swa_keep = dflash->swa_tail_keep_tokens();
        std::vector<std::vector<int32_t>> pf_tap_rows(static_cast<size_t>(B_pf));
        std::vector<BatchedDFlashTapSpan> pf_tap_spans;
        pf_tap_spans.reserve(static_cast<size_t>(B_pf));
        for (int b = 0; b < B_pf; ++b) {
          const auto& pe = entries[static_cast<size_t>(b)];
          const auto& sl = slots[static_cast<size_t>(pe.slot_id)];
          const int prompt_len = static_cast<int>(sl.req->prompt.size());
          const int min_tap_pos =
              (swa_keep > 0 && prompt_len > swa_keep)
                  ? std::max(sl.res.reused_prefix_tokens, prompt_len - swa_keep)
                  : 0;
          if (pe.chunk_end <= min_tap_pos) continue;
          const int skip = std::max(0, min_tap_pos - pe.cur_off);
          const int cnt = pe.chunk_sz - skip;
          if (cnt <= 0) continue;
          auto& rvec = pf_tap_rows[static_cast<size_t>(b)];
          rvec.resize(static_cast<size_t>(cnt));
          const int base_row = pf_row_offsets[static_cast<size_t>(b)] + skip;
          for (int i = 0; i < cnt; ++i) rvec[static_cast<size_t>(i)] = base_row + i;
          pf_tap_spans.push_back(BatchedDFlashTapSpan{
              pe.slot_id,
              pe.cur_off + skip,
              rvec,
          });
        }
        if (!pf_tap_spans.empty()) {
          dflash->ingest_batched_taps(target.tap_buffer_bf16(), pf_tap_spans, /*sync_after=*/true);
        }
      }

      // Batch GPU first-token sampling for all `T > 0` finishing slots in 1 kernel launch:
      std::vector<engine::GpuSpecInferSlotReq> gpu_pf_reqs;
      std::vector<int> gpu_pf_b_idx;
      for (int b = 0; b < B_pf; ++b) {
        const auto& pe = entries[static_cast<size_t>(b)];
        if (pe.is_final && pe.use_gpu_sample && pf_results[static_cast<size_t>(b)].logit_row_index >= 0) {
          const auto& sl = slots[static_cast<size_t>(pe.slot_id)];
          engine::TreeWindow dummy_tree;
          dummy_tree.tokens = {sl.req->prompt.back()};
          dummy_tree.parent = {-1};
          gpu_pf_reqs.push_back(build_gpu_specinfer_req(
              pf_results[static_cast<size_t>(b)].logit_row_index,
              dummy_tree, nullptr, /*max_accept_draft=*/0,
              -1, -1, 0, -1,
              sl.cfg.temperature, sl.cfg.top_p, sl.cfg.top_k, sl.cfg.min_p,
              pe.stop_ids, pe.n_stop_ids, sl.rng));
          gpu_pf_b_idx.push_back(b);
        }
      }
      if (!gpu_pf_reqs.empty()) {
        std::vector<engine::GpuSpecInferSlotOut> gpu_pf_outs(gpu_pf_reqs.size());
        if (!target.verify_specinfer_trees_gpu(gpu_pf_reqs, {}, {}, gpu_pf_outs.data())) {
          vx::fail("MultiSlotSpecScheduler: batched post-prefill verify_specinfer_trees_gpu failed");
        }
        for (size_t k = 0; k < gpu_pf_b_idx.size(); ++k) {
          const int b = gpu_pf_b_idx[k];
          auto& sl = slots[static_cast<size_t>(entries[static_cast<size_t>(b)].slot_id)];
          std::vector<int32_t> dummy_acc;
          unpack_gpu_specinfer_out(gpu_pf_outs[k], sl.rng, dummy_acc, pf_results[static_cast<size_t>(b)].argmax_token);
        }
      }

      // Advance cursors, cache aligned SWA snapshots, and activate all finished slots simultaneously!
      std::vector<float> slot_logits;
      for (int b = 0; b < B_pf; ++b) {
        const auto& pe = entries[static_cast<size_t>(b)];
        auto& sl = slots[static_cast<size_t>(pe.slot_id)];
        sl.pf_cursor = pe.chunk_end;
        if (target.uses_paged_kv() && pe.chunk_end > 0 && (pe.chunk_end % engine::kKvPageTokens) == 0 &&
            (pe.chunk_end == sl.swa_snap_boundary || pe.is_final)) {
          target.cache_slot_swa_snapshot(pe.slot_id);
          if (dflash) {
            dflash->cache_slot_swa_snapshot(
                pe.slot_id,
                std::span<const int32_t>(sl.req->prompt.data(), static_cast<size_t>(pe.chunk_end)));
          }
        }
        if (pe.is_final) {
          const auto& pr = pf_results[static_cast<size_t>(b)];
          if (pe.need_host_logits && pr.logit_row_index >= 0) {
            const float* src = packed_host_logits.data() + static_cast<size_t>(pr.logit_row_index) * static_cast<size_t>(V);
            slot_logits.assign(src, src + V);
          } else {
            slot_logits.clear();
          }
          finish_prefilled_slot(pe.slot_id, pr.argmax_token, slot_logits, pr.top20, pe.need_host_logits, pe.want_top20);
        }
      }

      {
        std::lock_guard<std::mutex> lk(mu);
        refresh_locked_snapshots();
      }
      if (any_dec) return;
    }
  }

  void run_batched_decode_tick() {
    std::vector<int> all_dec_slots;
    all_dec_slots.reserve(static_cast<size_t>(max_slots));
    for (int s = 0; s < max_slots; ++s) {
      if (slots[static_cast<size_t>(s)].phase == SlotRunPhase::Decoding) {
        all_dec_slots.push_back(s);
      }
    }
    if (all_dec_slots.empty()) return;

    const int eng_spec_cap = std::max(1, target.max_batched_spec_rows());
    for (size_t sub_base = 0; sub_base < all_dec_slots.size(); sub_base += static_cast<size_t>(eng_spec_cap)) {
      const size_t sub_end = std::min(all_dec_slots.size(), sub_base + static_cast<size_t>(eng_spec_cap));
      std::vector<int> dec_slots(all_dec_slots.begin() + static_cast<ptrdiff_t>(sub_base),
                                 all_dec_slots.begin() + static_cast<ptrdiff_t>(sub_end));
      run_batched_decode_subbatch(dec_slots, eng_spec_cap);
    }
  }

  void run_batched_decode_subbatch(const std::vector<int>& dec_slots, int eng_spec_cap) {
    if (dec_slots.empty()) return;

    const int B = static_cast<int>(dec_slots.size());
    const int V = target.spec().n_vocab;
    const bool dflash2_sparse = (dflash != nullptr && dflash->supports_sparse_proposal());
    const int sel_top_k = dflash2_sparse ? dflash->proposal_top_k() : 0;
    TargetBucketEwma bucket_ewma = get_target_bucket_ewma(&target);

    // 1) Goodput-optimal marginal allocation strictly bounded by `eng_spec_cap` (32 on TP2/PP, up to 2048 on 1-GPU):
    const int df_spec_cap = (dflash != nullptr) ? dflash->max_batched_rows() : eng_spec_cap;
    const int max_total_rows = eng_spec_cap;
    std::vector<int> win_budgets(static_cast<size_t>(B), 1);
    std::vector<int> max_wants(static_cast<size_t>(B), 1);
    std::vector<double> slot_etau(static_cast<size_t>(B), 1.0);
    for (int b = 0; b < B; ++b) {
      const auto& sl = slots[static_cast<size_t>(dec_slots[static_cast<size_t>(b)])];
      const int m_cap = std::clamp(sl.cfg.window_size, 1, engine::kMaxSpecWindow);
      const int rem = std::max(1, sl.req->max_new_tokens - static_cast<int>(sl.res.tokens.size()));
      max_wants[static_cast<size_t>(b)] = std::min(m_cap, rem + 1);
    }
    int cur_total_rows = B;
    for (int b = 0; b < B && cur_total_rows < max_total_rows; ++b) {
      if (win_budgets[static_cast<size_t>(b)] < max_wants[static_cast<size_t>(b)]) {
        const double a = std::clamp(slots[static_cast<size_t>(dec_slots[static_cast<size_t>(b)])].alpha_ewma, 0.10, 0.985);
        win_budgets[static_cast<size_t>(b)] += 1;
        slot_etau[static_cast<size_t>(b)] += a;
        ++cur_total_rows;
      }
    }
    // Smooth hardware latency ridge model `T(M) = T_base + c_slope * M` calibrated from `bucket_ewma`:
    const double t16 = std::max(4.0, bucket_ewma.estimate_ms(16));
    const int hi_rows = std::max(32, std::min(max_total_rows, engine::kMaxBatchedSpecRows));
    const double t_hi = std::max(t16 + 2.0, bucket_ewma.estimate_ms(hi_rows));
    const double c_slope = std::clamp((t_hi - t16) / std::max(16.0, static_cast<double>(hi_rows - 16)), 0.015, 0.35);
    const double t_base = std::max(4.0, t16 - 16.0 * c_slope) + (dflash ? 3.2 : 0.2);
    const int df_blk_lim = (dflash && dflash2_sparse) ? dflash->block_size() : 16;

    auto marginal_ev = [&](int b, int next_q) -> double {
      const double a = std::clamp(slots[static_cast<size_t>(dec_slots[static_cast<size_t>(b)])].alpha_ewma, 0.10, 0.985);
      if (next_q <= df_blk_lim) {
        const double chain_ev = std::pow(a, static_cast<double>(next_q - 1));
        const double branch_floor = (dflash && next_q <= 12) ? (0.14 * a * (1.0 - a)) : 0.0;
        return std::max(chain_ev, branch_floor);
      }
      // Secondary backup-branch rows `17..32` when `B <= 8` has spare batch headroom:
      return (dflash != nullptr) ? (0.28 * a * (1.0 - a) * std::pow(0.84, static_cast<double>(next_q - df_blk_lim - 1))) : 0.0;
    };

    while (cur_total_rows < max_total_rows) {
      int best_b = -1;
      double best_ev = -1.0;
      double sum_etau = 0.0;
      for (int b = 0; b < B; ++b) {
        sum_etau += slot_etau[static_cast<size_t>(b)];
        const int cur_q = win_budgets[static_cast<size_t>(b)];
        if (cur_q >= max_wants[static_cast<size_t>(b)]) continue;
        const double ev = marginal_ev(b, cur_q + 1);
        if (ev > best_ev) {
          best_ev = ev;
          best_b = b;
        }
      }
      if (best_b < 0 || best_ev <= 1e-4) break;
      const double cur_t = t_base + c_slope * static_cast<double>(cur_total_rows);
      // Stop expanding once marginal token/ms drops below 80% of current batch goodput:
      if (cur_total_rows >= 2 * B && (best_ev / c_slope) < 0.80 * (sum_etau / cur_t)) {
        break;
      }
      win_budgets[static_cast<size_t>(best_b)] += 1;
      slot_etau[static_cast<size_t>(best_b)] += best_ev;
      ++cur_total_rows;
    }

    // Adaptive DFlash-vs-AR Bypass at high concurrency (`B >= 32`):
    // If batch-wide acceptance is so low that speculative verification cannot beat Pure AR (`B` rows, 0 draft ms),
    // automatically run this tick as Pure AR (`win_budgets = 1`) so batched DFlash strictly dominates Pure AR everywhere!
    if (dflash != nullptr && B >= 32) {
      double final_etau = 0.0;
      for (double v : slot_etau) final_etau += v;
      if (final_etau < static_cast<double>(B) * 1.35) {
        std::fill(win_budgets.begin(), win_budgets.end(), 1);
      }
    }

    // 2) Draft trees for all `B` slots (CPU Pre-Suffix Bypass -> 1-Pass Batched DFlash-2 -> SuffixTree fallback):
    struct SlotRoundPlan {
      engine::TreeWindow tree;
      std::vector<JsonGrammarState> node_states;
      std::vector<int32_t> node_stoch_step;
      int primary_chain_len = 0;
      int early_reject_leaf = -1;
      int early_reject_step = -1;
      int df_req_idx = -1;
      int df_draft_offset = 0;
      bool ran_dflash = false;
      bool greedy = true;
      bool has_grammar = false;
      bool use_mods = false;
      bool can_gpu_specinfer = false;
      bool need_host_logits = false;
      bool use_top20_relax = false;
      bool want_gpu_top20 = false;
      bool want_gpu_lse = false;
      float eff_relax_r = 0.0f;
      int prev_seq_len = 0;
      int32_t gpu_stop_ids[16] = {};
      int32_t num_gpu_stop_ids = 0;
    };
    std::vector<SlotRoundPlan> plans(static_cast<size_t>(B));
    std::vector<BatchedDFlashReq> df_reqs;
    df_reqs.reserve(static_cast<size_t>(B));
    int total_df_draft_rows = 0;
    bool any_df_sparse_ids = false;
    bool any_df_sparse_probs = false;
    const int per_slot_df_cap =
        (dflash != nullptr) ? std::max(2, std::min(dflash->block_size(), df_spec_cap / std::max(1, B))) : 2;

    for (int b = 0; b < B; ++b) {
      const int sid = dec_slots[static_cast<size_t>(b)];
      auto& sl = slots[static_cast<size_t>(sid)];
      auto& pl = plans[static_cast<size_t>(b)];
      const int wb = win_budgets[static_cast<size_t>(b)];

      pl.prev_seq_len = target.slot_seq_len(sid);
      pl.greedy = (sl.cfg.temperature <= 0.0f);
      pl.has_grammar = (sl.active_grammar != nullptr);
      pl.use_mods = has_logit_modifiers(sl.cfg);
      const bool ok_stops = collect_gpu_stop_ids(sl.req->eos_id, sl.cfg.extra_eos_ids, pl.gpu_stop_ids, pl.num_gpu_stop_ids);
      pl.can_gpu_specinfer =
          (!pl.greedy) && (!sl.cfg.collect_logprobs) && (!pl.has_grammar) && (!pl.use_mods) &&
          target.supports_gpu_specinfer() && ok_stops;
      pl.need_host_logits = (!pl.greedy && !pl.can_gpu_specinfer) || pl.has_grammar || pl.use_mods;
      const bool prose_now = (!pl.has_grammar) && sl.prose_state && sl.prose_state->prose();
      const bool relax_elig = pl.greedy && !pl.has_grammar && !pl.use_mods &&
                              (sl.cfg.relax_r > 0.0f || sl.cfg.relax_r_prose > 0.0f);
      const float base_r = relax_elig
                               ? ((prose_now && sl.cfg.relax_r_prose > 0.0f) ? sl.cfg.relax_r_prose : sl.cfg.relax_r)
                               : 0.0f;
      pl.eff_relax_r = (relax_elig && sl.cfg.adaptive_relax)
                           ? sl.adaptive_relax.effective_relax_r(base_r)
                           : base_r;
      pl.use_top20_relax = (pl.eff_relax_r > 0.0f) && pl.greedy && !pl.has_grammar;
      pl.want_gpu_lse = sl.cfg.collect_logprobs && !pl.need_host_logits;
      pl.want_gpu_top20 = pl.use_top20_relax || pl.want_gpu_lse;
      pl.node_stoch_step.assign(engine::kMaxSpecWindow, -1);

      auto stop_fn = [&](int32_t t) { return slot_is_stop_tok(sl, t); };

      if (wb >= 2 && dflash && dflash2_sparse) {
        if (pre_suffix_on && !pl.has_grammar && wb >= 5) {
          pl.tree = try_pre_suffix_bypass(sl.suffix_drafter.history(), sl.cur_tok, wb - 1, pl.greedy, stop_fn);
          if (pl.tree.tokens.size() > 1) {
            pl.primary_chain_len = static_cast<int>(pl.tree.tokens.size()) - 1;
            sl.res.suffix_bypasses += 1;
          }
        }
        if (pl.tree.tokens.size() <= 1) {
          pl.tree.tokens.clear();
          pl.tree.parent.clear();
          const int df_q = (B == 1) ? dflash->block_size() : std::clamp(wb, 2, per_slot_df_cap);
          pl.df_req_idx = static_cast<int>(df_reqs.size());
          pl.df_draft_offset = total_df_draft_rows;
          total_df_draft_rows += (df_q - 1);
          if (!pl.greedy || pl.has_grammar) any_df_sparse_ids = true;
          if (!pl.greedy) any_df_sparse_probs = true;
          df_reqs.push_back(BatchedDFlashReq{
              sid,
              sl.cur_tok,
              df_q,
              sl.cfg.temperature,
              (!pl.greedy) ? sl.rng() : 0ULL,
          });
        }
      } else if (wb >= 2 && !dflash) {
        pl.tree = sl.suffix_drafter.draft_tree(sl.cur_tok, wb, /*linear_only=*/false);
        if (pl.tree.tokens.size() > 1) {
          engine::TreeWindow clean_tree;
          std::vector<int32_t> clean_stoch(engine::kMaxSpecWindow, -1);
          clean_tree.tokens.push_back(sl.cur_tok);
          clean_tree.parent.push_back(-1);
          if (pl.has_grammar) pl.node_states.push_back(sl.g_state);
          std::vector<int32_t> remap(pl.tree.tokens.size(), -1);
          remap[0] = 0;
          for (size_t i = 1; i < pl.tree.tokens.size(); ++i) {
            const int rp = remap[static_cast<size_t>(pl.tree.parent[i])];
            if (rp < 0) continue;
            const int32_t cand = pl.tree.tokens[i];
            const bool cand_stop = stop_fn(cand);
            if (cand_stop) continue;
            if (pl.has_grammar && !sl.active_grammar->is_token_allowed(pl.node_states[static_cast<size_t>(rp)], cand)) {
              continue;
            }
            const int new_id = static_cast<int>(clean_tree.tokens.size());
            remap[i] = new_id;
            clean_tree.parent.push_back(rp);
            clean_tree.tokens.push_back(cand);
            if (pl.has_grammar) {
              pl.node_states.push_back(sl.active_grammar->advance(pl.node_states[static_cast<size_t>(rp)], cand));
            }
          }
          pl.tree = std::move(clean_tree);
          pl.node_stoch_step = std::move(clean_stoch);
        }
      }
    }

    std::vector<DFlashProposal> df_props;
    std::vector<int32_t> df_sparse_ids;
    std::vector<float> df_sparse_probs;
    if (!df_reqs.empty()) {
      df_props.resize(df_reqs.size());
      if (any_df_sparse_ids && sel_top_k > 0) {
        df_sparse_ids.resize(static_cast<size_t>(total_df_draft_rows * sel_top_k));
      }
      if (any_df_sparse_probs && sel_top_k > 0) {
        df_sparse_probs.resize(static_cast<size_t>(total_df_draft_rows * sel_top_k));
      }
      // Execute all `df_reqs` in 1 single batched pass (`sum verify_size <= max_batched_rows()`, up to `256`)!
      int sum_q = 0;
      for (const auto& rq : df_reqs) sum_q += rq.verify_size;
      if (sum_q <= df_spec_cap) {
        dflash->propose_batched_blocks(
            df_reqs,
            df_props.data(),
            df_sparse_ids.empty() ? nullptr : df_sparse_ids.data(),
            df_sparse_probs.empty() ? nullptr : df_sparse_probs.data());
      } else {
        int d_off = 0;
        for (size_t k = 0; k < df_reqs.size(); ++k) {
          const int nb = df_reqs[k].verify_size - 1;
          dflash->propose_block(
              df_reqs[k].root_token, df_reqs[k].verify_size, nullptr, nullptr,
              df_reqs[k].temperature, df_reqs[k].rng_seed,
              df_sparse_ids.empty() ? nullptr : (df_sparse_ids.data() + static_cast<size_t>(d_off * sel_top_k)),
              df_sparse_probs.empty() ? nullptr : (df_sparse_probs.data() + static_cast<size_t>(d_off * sel_top_k)),
              &df_props[k], 0, df_reqs[k].slot_id);
          d_off += nb;
        }
      }
      dflash_ingest_pending = false;

      const double per_slot_dms = dflash->last_propose_ms() / static_cast<double>(std::max<size_t>(1, df_reqs.size()));
      for (int b = 0; b < B; ++b) {
        auto& pl = plans[static_cast<size_t>(b)];
        if (pl.df_req_idx < 0) continue;
        const int sid = dec_slots[static_cast<size_t>(b)];
        auto& sl = slots[static_cast<size_t>(sid)];
        sl.res.draft_ms += per_slot_dms;
        pl.ran_dflash = true;
        DFlashProposal& prop = df_props[static_cast<size_t>(pl.df_req_idx)];
        auto stop_fn = [&](int32_t t) { return slot_is_stop_tok(sl, t); };

        if (pl.greedy && !pl.has_grammar && dflash_suffix_on && prop.n_draft >= 6 &&
            sl.suffix_drafter.history().size() >= 10) {
          (void)stabilize_pld_tail(sl.suffix_drafter.history().data(),
                                   static_cast<int>(sl.suffix_drafter.history().size()),
                                   sl.cur_tok, stop_fn,
                                   prop.n_draft, prop.toks, prop.probs,
                                   prop.alt_tok, prop.alt_prob);
        }

        DFlashTreeBuildInput tbi{};
        tbi.cur_tok = sl.cur_tok;
        tbi.prev_root_tok = sl.prev_root_tok;
        tbi.win_budget = win_budgets[static_cast<size_t>(b)];
        tbi.greedy = pl.greedy;
        tbi.force_full_chain = force_full_chain;
        tbi.prose_now = (!pl.has_grammar) && sl.prose_state && sl.prose_state->prose();
        tbi.eff_relax_r = pl.eff_relax_r;
        tbi.gram_jump_on = gram_jump_on;
        tbi.dflash_suffix_on = dflash_suffix_on;
        tbi.grammar = sl.active_grammar;
        tbi.g_state = sl.g_state;
        tbi.df_sparse_ids = df_sparse_ids.empty()
                                ? nullptr
                                : (df_sparse_ids.data() + static_cast<size_t>(pl.df_draft_offset * sel_top_k));
        tbi.sel_top_k = sel_top_k;
        tbi.suffix_drafter = &sl.suffix_drafter;
        tbi.recycling = sl.recycling.get();
        tbi.dms = per_slot_dms;
        tbi.ema_pred_p0 = sl.ema_pred_p0;
        tbi.ema_true_hit0 = sl.ema_true_hit0;
        tbi.cal_obs = sl.cal_obs;

        build_dflash_verification_tree(
            prop, tbi, stop_fn,
            [&](int actual_rows) { return bucket_ewma.estimate_ms(actual_rows * B) / static_cast<double>(B); },
            pl.tree, pl.node_states, pl.node_stoch_step,
            pl.primary_chain_len, pl.early_reject_leaf, pl.early_reject_step);
      }
    }

    // 3) Pack `BatchedSlotTree`s across all `B` slots (`M_total <= 32`) & evaluate target model in ONE weight read!
    std::vector<engine::BatchedSlotTree> batched_trees;
    batched_trees.reserve(static_cast<size_t>(B));
    std::vector<int> row_offsets(static_cast<size_t>(B + 1), 0);
    bool any_host_logits = false;
    bool any_gpu_top20 = false;
    bool any_gpu_lse = false;

    for (int b = 0; b < B; ++b) {
      const int sid = dec_slots[static_cast<size_t>(b)];
      auto& sl = slots[static_cast<size_t>(sid)];
      auto& pl = plans[static_cast<size_t>(b)];
      if (pl.tree.tokens.empty()) {
        pl.tree.tokens.push_back(sl.cur_tok);
        pl.tree.parent.push_back(-1);
        if (pl.has_grammar) pl.node_states.push_back(sl.g_state);
      }
      if (pl.has_grammar && pl.node_states.size() < pl.tree.tokens.size()) {
        pl.node_states.assign(pl.tree.tokens.size(), sl.g_state);
      }
      any_host_logits = any_host_logits || pl.need_host_logits;
      any_gpu_top20 = any_gpu_top20 || pl.want_gpu_top20;
      any_gpu_lse = any_gpu_lse || pl.want_gpu_lse;
      row_offsets[static_cast<size_t>(b + 1)] =
          row_offsets[static_cast<size_t>(b)] + static_cast<int>(pl.tree.tokens.size());
      batched_trees.push_back(engine::BatchedSlotTree{sid, pl.tree});
    }

    // Ensure any previous async DFlash tap ingestion finished reading `target.tap_buffer_bf16()` if propose was bypassed:
    sync_dflash_if_pending();

    const int M_total = row_offsets[static_cast<size_t>(B)];
    std::vector<int32_t> flat_argmax(static_cast<size_t>(M_total), 0);
    std::vector<engine::Top20Row> flat_top20(any_gpu_top20 ? static_cast<size_t>(M_total) : 0);
    std::vector<float> flat_logits(any_host_logits ? static_cast<size_t>(M_total) * V : 0);

    const auto tv0 = std::chrono::steady_clock::now();
    target.evaluate_batched_trees(
        batched_trees,
        flat_argmax.data(),
        any_host_logits ? flat_logits.data() : nullptr,
        any_gpu_top20 ? flat_top20.data() : nullptr,
        any_gpu_lse);
    const auto tv1 = std::chrono::steady_clock::now();
    bucket_ewma.observe(M_total, std::chrono::duration<double, std::milli>(tv1 - tv0).count());
    save_target_bucket_ewma(&target, bucket_ewma);

    // Execute 1-launch parallel GPU SpecInfer rejection sampling across all stochastic non-grammar/non-mod slots (`0` logit D2H!):
    std::vector<engine::GpuSpecInferSlotReq> gpu_si_reqs;
    std::vector<int> gpu_si_b_idx;
    for (int b = 0; b < B; ++b) {
      const auto& pl = plans[static_cast<size_t>(b)];
      if (!pl.can_gpu_specinfer) continue;
      const int sid = dec_slots[static_cast<size_t>(b)];
      const auto& sl = slots[static_cast<size_t>(sid)];
      const auto& tree = batched_trees[static_cast<size_t>(b)].tree;
      const int M = static_cast<int>(tree.tokens.size());
      const int max_accept_draft = std::max(0, sl.req->max_new_tokens - static_cast<int>(sl.res.tokens.size()) - 1);
      const bool have_sp =
          dflash2_sparse && pl.df_req_idx >= 0 && !df_sparse_ids.empty() && !df_sparse_probs.empty();
      const int eff_er_leaf = (M == 1 && pl.early_reject_step == 0) ? 0 : pl.early_reject_leaf;
      gpu_si_reqs.push_back(build_gpu_specinfer_req(
          row_offsets[static_cast<size_t>(b)],
          tree,
          pl.node_stoch_step.data(),
          max_accept_draft,
          eff_er_leaf,
          pl.early_reject_step,
          have_sp ? sel_top_k : 0,
          have_sp ? pl.df_draft_offset : -1,
          sl.cfg.temperature,
          sl.cfg.top_p,
          sl.cfg.top_k,
          sl.cfg.min_p,
          pl.gpu_stop_ids,
          pl.num_gpu_stop_ids,
          sl.rng));
      gpu_si_b_idx.push_back(b);
    }
    std::vector<engine::GpuSpecInferSlotOut> gpu_si_outs;
    std::vector<int> b_to_gpu_si(static_cast<size_t>(B), -1);
    if (!gpu_si_reqs.empty()) {
      gpu_si_outs.resize(gpu_si_reqs.size());
      const std::span<const int32_t> sp_ids_span =
          (!df_sparse_ids.empty() && !df_sparse_probs.empty())
              ? std::span<const int32_t>(df_sparse_ids.data(), df_sparse_ids.size())
              : std::span<const int32_t>{};
      const std::span<const float> sp_probs_span =
          (!df_sparse_ids.empty() && !df_sparse_probs.empty())
              ? std::span<const float>(df_sparse_probs.data(), df_sparse_probs.size())
              : std::span<const float>{};
      if (!target.verify_specinfer_trees_gpu(gpu_si_reqs, sp_ids_span, sp_probs_span, gpu_si_outs.data())) {
        vx::fail("MultiSlotSpecScheduler: verify_specinfer_trees_gpu failed");
      }
      for (size_t k = 0; k < gpu_si_b_idx.size(); ++k) {
        b_to_gpu_si[static_cast<size_t>(gpu_si_b_idx[k])] = static_cast<int>(k);
      }
    }

    // 4) Per-slot verification, streaming delivery, dynamic grammar switches, & commit preparation:
    std::vector<std::vector<int32_t>> slot_accepted_local(static_cast<size_t>(B));
    std::vector<std::vector<int32_t>> slot_accepted_global(static_cast<size_t>(B));
    std::vector<engine::BatchedSlotCommit> commits;
    commits.reserve(static_cast<size_t>(B));
    std::vector<bool> slot_keep_going(static_cast<size_t>(B), true);
    uint64_t tick_accepted_sum = 0;

    for (int b = 0; b < B; ++b) {
      const int sid = dec_slots[static_cast<size_t>(b)];
      auto& sl = slots[static_cast<size_t>(sid)];
      auto& pl = plans[static_cast<size_t>(b)];
      const auto& tree = batched_trees[static_cast<size_t>(b)].tree;
      const int M = static_cast<int>(tree.tokens.size());
      const int roff = row_offsets[static_cast<size_t>(b)];
      int32_t* node_argmax = flat_argmax.data() + roff;
      float* slot_logits = any_host_logits ? (flat_logits.data() + static_cast<size_t>(roff) * V) : nullptr;
      const engine::Top20Row* slot_top20 = any_gpu_top20 ? (flat_top20.data() + roff) : nullptr;
      const bool want_lp = sl.cfg.collect_logprobs;
      const int top_lp_k = std::clamp(sl.cfg.top_logprobs, 0, engine::Top20Row::kK);

      if (pl.use_mods && slot_logits) {
        std::vector<int32_t> path_toks;
        path_toks.reserve(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
          path_toks.clear();
          for (int anc = m; anc > 0; anc = tree.parent[static_cast<size_t>(anc)]) {
            path_toks.push_back(tree.tokens[static_cast<size_t>(anc)]);
          }
          float* row_l = slot_logits + static_cast<size_t>(m) * V;
          apply_logit_modifiers(row_l, V, sl.cfg, sl.gen_counts, sl.seen_all, path_toks);
          if (pl.greedy && !pl.has_grammar) {
            node_argmax[m] = argmax_logits(row_l, V);
          }
        }
      }
      if (pl.has_grammar && slot_logits) {
        for (int m = 0; m < M; ++m) {
          node_argmax[m] = sl.active_grammar->mask_logits(
              pl.node_states[static_cast<size_t>(m)],
              slot_logits + static_cast<size_t>(m) * V, V);
        }
      }

      auto stop_fn = [&](int32_t t) { return slot_is_stop_tok(sl, t); };
      auto prot_fn = [&](int32_t t) { return slot_is_protected_tok(sl, t); };
      auto& accepted_nodes = slot_accepted_local[static_cast<size_t>(b)];
      int32_t bonus_tok = -1;
      int win_relaxed = 0;
      const int max_accept_draft = std::max(0, sl.req->max_new_tokens - static_cast<int>(sl.res.tokens.size()) - 1);

      if (pl.greedy) {
        if (pl.use_top20_relax && slot_top20) {
          win_relaxed = verify_relaxed_from_topk20(
              tree, slot_top20, static_cast<double>(pl.eff_relax_r), max_accept_draft,
              stop_fn, prot_fn, accepted_nodes, bonus_tok);
        } else {
          accepted_nodes.push_back(0);
          int cur_node = 0;
          while (true) {
            const int32_t want = node_argmax[cur_node];
            int matched_child = -1;
            for (int c = cur_node + 1; c < M; ++c) {
              if (tree.parent[static_cast<size_t>(c)] == cur_node && tree.tokens[static_cast<size_t>(c)] == want) {
                matched_child = c;
                break;
              }
            }
            if (matched_child >= 0 && static_cast<int>(accepted_nodes.size()) <= max_accept_draft) {
              if (stop_fn(want)) {
                bonus_tok = want;
                break;
              }
              accepted_nodes.push_back(matched_child);
              cur_node = matched_child;
            } else {
              bonus_tok = want;
              break;
            }
          }
        }
        if (pl.eff_relax_r > 0.0f && M > 1) {
          const int win_drafted = (pl.primary_chain_len > 0) ? pl.primary_chain_len : (M - 1);
          const int win_accepted = static_cast<int>(accepted_nodes.size()) - 1;
          sl.adaptive_relax.observe(win_drafted, win_accepted, win_relaxed, pl.eff_relax_r);
        }
        sl.res.relaxed_accepts += static_cast<uint64_t>(win_relaxed);
      } else if (b_to_gpu_si[static_cast<size_t>(b)] >= 0) {
        unpack_gpu_specinfer_out(
            gpu_si_outs[static_cast<size_t>(b_to_gpu_si[static_cast<size_t>(b)])],
            sl.rng,
            accepted_nodes,
            bonus_tok);
      } else {
        const int32_t* sp_ids =
            (dflash2_sparse && pl.df_req_idx >= 0 && !df_sparse_ids.empty())
                ? (df_sparse_ids.data() + static_cast<size_t>(pl.df_draft_offset * sel_top_k))
                : nullptr;
        const float* sp_probs =
            (dflash2_sparse && pl.df_req_idx >= 0 && !df_sparse_probs.empty())
                ? (df_sparse_probs.data() + static_cast<size_t>(pl.df_draft_offset * sel_top_k))
                : nullptr;
        verify_specinfer_tree_sample(
            tree,
            slot_logits,
            V,
            sl.cfg.temperature,
            pl.node_stoch_step.data(),
            sp_ids,
            sp_probs,
            sel_top_k,
            /*dense_chain_probs=*/nullptr,
            pl.early_reject_leaf,
            pl.early_reject_step,
            max_accept_draft,
            stop_fn,
            sl.rng,
            accepted_nodes,
            bonus_tok,
            sl.cfg.top_p,
            sl.cfg.top_k,
            sl.cfg.min_p);
      }

      if (sl.recycling) {
        uint8_t acc_flags[engine::kMaxSpecWindow] = {};
        for (int32_t nid : accepted_nodes) {
          if (nid >= 0 && nid < M) acc_flags[nid] = 1;
        }
        int32_t runner_up[engine::kMaxSpecWindow];
        if (pl.use_top20_relax && slot_top20) {
          for (int m = 0; m < M; ++m) runner_up[m] = slot_top20[m].ids[1];
        }
        sl.recycling->record_verified_window(tree.tokens.data(), tree.parent.data(),
                                             node_argmax,
                                             (pl.use_top20_relax && slot_top20) ? runner_up : nullptr,
                                             acc_flags, M, sl.prev_root_tok);
      }

      bool mid_tree_stop = false;
      bool mid_tree_gram_switch = false;
      int32_t mid_switch_tok = -1;
      DynamicGrammarSwitch pending_sw{};

      for (size_t i = 1; i < accepted_nodes.size(); ++i) {
        const int parent_nid = accepted_nodes[i - 1];
        const int cur_nid = accepted_nodes[i];
        const int32_t tok_i = tree.tokens[static_cast<size_t>(cur_nid)];
        sl.res.tokens.push_back(tok_i);
        const TokenLogprob* lp_ptr = nullptr;
        if (want_lp) {
          if (pl.need_host_logits && slot_logits) {
            sl.res.logprobs.push_back(
                build_token_logprob_from_logits(tok_i, slot_logits + static_cast<size_t>(parent_nid) * V, V, top_lp_k));
          } else if (slot_top20) {
            sl.res.logprobs.push_back(build_token_logprob_from_top20(tok_i, slot_top20[parent_nid], top_lp_k));
          }
          if (!sl.res.logprobs.empty()) lp_ptr = &sl.res.logprobs.back();
        }
        slot_record_tok(sl, tok_i);
        if (!slot_deliver_tok(sl, tok_i, lp_ptr)) {
          sl.res.stopped_by_callback = true;
          accepted_nodes.resize(i);
          mid_tree_stop = true;
          break;
        }
        if (sl.grammar_switcher) {
          const JsonGrammarState st_after =
              pl.has_grammar ? pl.node_states[static_cast<size_t>(cur_nid)] : JsonGrammarState{};
          if (sl.grammar_switcher(tok_i, sl.active_grammar, st_after, pending_sw)) {
            accepted_nodes.resize(i);
            mid_switch_tok = tok_i;
            mid_tree_gram_switch = true;
            break;
          }
        }
      }

      for (size_t i = 0; i < accepted_nodes.size(); ++i) {
        const int32_t t_acc = tree.tokens[static_cast<size_t>(accepted_nodes[i])];
        sl.suffix_drafter.append(t_acc);
        sl.prev_root_tok = t_acc;
      }

      sl.res.rounds += 1;
      sl.res.total_accepted += accepted_nodes.size();
      tick_accepted_sum += accepted_nodes.size();
      sl.recent_tau_ema = 0.65 * sl.recent_tau_ema + 0.35 * static_cast<double>(accepted_nodes.size());
      if (M > 1) {
        const int win_drafted = std::max(1, (pl.primary_chain_len > 0) ? pl.primary_chain_len : (M - 1));
        const int win_accepted = std::max(0, static_cast<int>(accepted_nodes.size()) - 1);
        const double obs_alpha = std::clamp(static_cast<double>(win_accepted) / static_cast<double>(win_drafted), 0.0, 1.0);
        const double blend = (obs_alpha >= 0.95 && obs_alpha > sl.alpha_ewma) ? 0.45 : 0.25;
        sl.alpha_ewma = std::clamp((1.0 - blend) * sl.alpha_ewma + blend * obs_alpha, 0.10, 0.985);
      }
      if (pl.ran_dflash && dflash2_sparse && pl.greedy && M >= 2 && pl.df_req_idx >= 0) {
        const auto& prop = df_props[static_cast<size_t>(pl.df_req_idx)];
        const double obs_p0 = clamp_prob_d(prop.probs[0]);
        const double obs_hit0 = (node_argmax[0] == prop.toks[0]) ? 1.0 : 0.0;
        const double a = (sl.cal_obs < 4) ? 0.35 : 0.18;
        sl.ema_pred_p0 = (1.0 - a) * sl.ema_pred_p0 + a * obs_p0;
        sl.ema_true_hit0 = (1.0 - a) * sl.ema_true_hit0 + a * obs_hit0;
        ++sl.cal_obs;
      }

      if (mid_tree_stop) {
        slot_keep_going[static_cast<size_t>(b)] = false;
      } else if (mid_tree_gram_switch) {
        sl.cur_tok = mid_switch_tok;
        sl.active_grammar = pending_sw.grammar;
        sl.g_state = pending_sw.state;
        slot_keep_going[static_cast<size_t>(b)] =
            (static_cast<int>(sl.res.tokens.size()) < sl.req->max_new_tokens);
      } else {
        sl.cur_tok = bonus_tok;
        if (static_cast<int>(sl.res.tokens.size()) < sl.req->max_new_tokens) {
          const int last_acc = accepted_nodes.back();
          sl.res.tokens.push_back(sl.cur_tok);
          const TokenLogprob* lp_ptr = nullptr;
          if (want_lp) {
            if (pl.need_host_logits && slot_logits) {
              sl.res.logprobs.push_back(
                  build_token_logprob_from_logits(sl.cur_tok, slot_logits + static_cast<size_t>(last_acc) * V, V, top_lp_k));
            } else if (slot_top20) {
              sl.res.logprobs.push_back(build_token_logprob_from_top20(sl.cur_tok, slot_top20[last_acc], top_lp_k));
            }
            if (!sl.res.logprobs.empty()) lp_ptr = &sl.res.logprobs.back();
          }
          slot_record_tok(sl, sl.cur_tok);
          if (stop_fn(sl.cur_tok)) {
            sl.res.hit_stop_token = true;
          } else if (!slot_deliver_tok(sl, sl.cur_tok, lp_ptr)) {
            sl.res.stopped_by_callback = true;
          }
        }
        const bool kg = (!sl.res.hit_stop_token && !sl.res.stopped_by_callback &&
                         static_cast<int>(sl.res.tokens.size()) < sl.req->max_new_tokens);
        slot_keep_going[static_cast<size_t>(b)] = kg;
        if (kg) {
          if (pl.has_grammar) {
            const int last_acc = accepted_nodes.back();
            sl.g_state = sl.active_grammar->advance(pl.node_states[static_cast<size_t>(last_acc)], sl.cur_tok);
          }
          if (sl.grammar_switcher) {
            DynamicGrammarSwitch sw{};
            if (sl.grammar_switcher(sl.cur_tok, sl.active_grammar, sl.g_state, sw)) {
              sl.active_grammar = sw.grammar;
              sl.g_state = sw.state;
            }
          }
        }
      }

      commits.push_back(engine::BatchedSlotCommit{sid, accepted_nodes});
      auto& glob_rows = slot_accepted_global[static_cast<size_t>(b)];
      glob_rows.reserve(accepted_nodes.size());
      for (int32_t ln : accepted_nodes) glob_rows.push_back(roff + ln);
    }

    // 5) Atomic commit of accepted KV across all `B` slots + 1-pass batched DFlash tap ingestion:
    // Preserve reserved remaining prefill pages for any concurrently prefilling slots (`F >= R`) so decode
    // commits never steal pages already promised to an in-flight prefill. Because `commit_batched_trees` uses
    // an atomic read-only pre-flight check, a `false` return guarantees ZERO partial KV mutations.
    std::vector<uint8_t> slot_evicted(static_cast<size_t>(B), 0);
    std::vector<uint8_t> slot_commit_dropped(static_cast<size_t>(B), 0);
    auto decode_commits_respect_reservations = [&]() -> bool {
      const engine::KvPagePool* tpool = target.uses_paged_kv() ? target.kv_pool() : nullptr;
      const engine::KvPagePool* dfpool = (dflash != nullptr) ? dflash->kv_pool() : nullptr;
      if (tpool) {
        const int pf_res = reserved_prefill_pages_for_pool(tpool);
        int dec_need = 0;
        for (const auto& cm : commits) {
          const int n = tpool->pages_needed_for_capacity(
              cm.slot_id, target.slot_seq_len(cm.slot_id) + static_cast<int>(cm.accepted_local_nodes.size()));
          if (n < 0) return false;
          dec_need += n;
        }
        if (dec_need + pf_res > tpool->available_allocatable_pages()) return false;
      }
      if (dfpool) {
        const int df_pf_res = reserved_prefill_pages_for_pool(dfpool);
        int df_dec_need = 0;
        for (int b = 0; b < B; ++b) {
          if (slot_evicted[static_cast<size_t>(b)] || slot_commit_dropped[static_cast<size_t>(b)]) continue;
          const int sid = dec_slots[static_cast<size_t>(b)];
          const auto& sl = slots[static_cast<size_t>(sid)];
          if (slot_keep_going[static_cast<size_t>(b)] || (sl.cfg.preserve_kv_on_exit && max_slots == 1)) {
            const int n = dfpool->pages_needed_for_capacity(
                sid, plans[static_cast<size_t>(b)].prev_seq_len +
                         static_cast<int>(slot_accepted_global[static_cast<size_t>(b)].size()));
            if (n < 0) return false;
            df_dec_need += n;
          }
        }
        if (df_dec_need + df_pf_res > dfpool->available_allocatable_pages()) return false;
      }
      return true;
    };

    while (!commits.empty() && (!decode_commits_respect_reservations() || !target.commit_batched_trees(commits))) {
      // First release any already-finished non-preserved slots whose KV is about to be discarded anyway.
      bool dropped_finishing = false;
      for (int b = 0; b < B; ++b) {
        if (slot_evicted[static_cast<size_t>(b)] || slot_commit_dropped[static_cast<size_t>(b)]) continue;
        const int sid = dec_slots[static_cast<size_t>(b)];
        const auto& sl = slots[static_cast<size_t>(sid)];
        if (!slot_keep_going[static_cast<size_t>(b)] && !(sl.cfg.preserve_kv_on_exit && max_slots == 1)) {
          slot_commit_dropped[static_cast<size_t>(b)] = 1;
          commits.erase(
              std::remove_if(commits.begin(), commits.end(),
                             [&](const engine::BatchedSlotCommit& cm) { return cm.slot_id == sid; }),
              commits.end());
          const bool was_canc = (sl.cfg.is_cancelled && sl.cfg.is_cancelled());
          retire_slot(sid, was_canc);
          dropped_finishing = true;
          break;
        }
      }
      if (dropped_finishing) continue;

      int victim_b = -1;
      int max_len = -1;
      for (int b = 0; b < B; ++b) {
        if (slot_evicted[static_cast<size_t>(b)] || slot_commit_dropped[static_cast<size_t>(b)]) continue;
        const int sid = dec_slots[static_cast<size_t>(b)];
        const int slen = target.slot_seq_len(sid);
        if (slen > max_len) {
          max_len = slen;
          victim_b = b;
        }
      }
      if (victim_b < 0) break;
      const int victim_sid = dec_slots[static_cast<size_t>(victim_b)];
      slot_evicted[static_cast<size_t>(victim_b)] = 1;
      slot_keep_going[static_cast<size_t>(victim_b)] = false;
      commits.erase(
          std::remove_if(commits.begin(), commits.end(),
                         [&](const engine::BatchedSlotCommit& cm) { return cm.slot_id == victim_sid; }),
          commits.end());
      fail_slot(victim_sid, "Paged KV pool exhausted during decode", /*kv_exh=*/true);
    }

    if (dflash && !commits.empty()) {
      std::vector<BatchedDFlashTapSpan> tap_spans;
      tap_spans.reserve(static_cast<size_t>(B));
      bool any_continuing = false;
      for (int b = 0; b < B; ++b) {
        if (slot_evicted[static_cast<size_t>(b)] || slot_commit_dropped[static_cast<size_t>(b)]) continue;
        const int sid = dec_slots[static_cast<size_t>(b)];
        const auto& sl = slots[static_cast<size_t>(sid)];
        if (slot_keep_going[static_cast<size_t>(b)]) any_continuing = true;
        if (slot_keep_going[static_cast<size_t>(b)] || (sl.cfg.preserve_kv_on_exit && max_slots == 1)) {
          tap_spans.push_back(BatchedDFlashTapSpan{
              sid,
              plans[static_cast<size_t>(b)].prev_seq_len,
              slot_accepted_global[static_cast<size_t>(b)],
          });
        }
      }
      if (!tap_spans.empty()) {
        const bool sync_now = !any_continuing;
        dflash->ingest_batched_taps(target.tap_buffer_bf16(), tap_spans, /*sync_after=*/sync_now);
        dflash_ingest_pending = !sync_now;
      }
    }

    {
      std::lock_guard<std::mutex> lk(mu);
      telem.total_decode_ticks += 1;
      telem.total_accepted_tokens += tick_accepted_sum;
      refresh_locked_snapshots();
    }

    for (int b = 0; b < B; ++b) {
      if (!slot_evicted[static_cast<size_t>(b)] && !slot_commit_dropped[static_cast<size_t>(b)] &&
          !slot_keep_going[static_cast<size_t>(b)]) {
        const int sid = dec_slots[static_cast<size_t>(b)];
        const auto& sl = slots[static_cast<size_t>(sid)];
        const bool was_canc = (sl.cfg.is_cancelled && sl.cfg.is_cancelled());
        retire_slot(sid, was_canc);
      }
    }
  }
};

MultiSlotSpecScheduler::MultiSlotSpecScheduler(engine::HybridDenseEngine& target,
                                               DFlashDrafter* dflash_drafter,
                                               const MultiSlotSchedulerConfig& cfg)
    : impl_(std::make_unique<Impl>(target, dflash_drafter, cfg)) {}

MultiSlotSpecScheduler::~MultiSlotSpecScheduler() = default;

int MultiSlotSpecScheduler::max_slots() const { return impl_->max_slots; }
int MultiSlotSpecScheduler::prefill_chunk_tokens() const { return impl_->prefill_chunk_tokens; }

void MultiSlotSpecScheduler::enqueue_request(BatchRequestSpec req) {
  const int n_comp = std::max(1, req.num_completions);
  req.num_completions = n_comp;
  auto shared = std::make_shared<BatchRequestSpec>(std::move(req));
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->pending_queue.push_back(Impl::PendingItem{std::move(shared), /*comp_idx=*/0, n_comp});
    impl_->telem.queued_requests = static_cast<uint64_t>(impl_->pending_queue.size());
  }
  impl_->cv.notify_all();
}

bool MultiSlotSpecScheduler::step_tick() {
  try {
    impl_->sweep_cancellations();
    impl_->admit_pending_requests();

    bool any_pf = false;
    bool any_dec = false;
    for (int s = 0; s < impl_->max_slots; ++s) {
      const auto ph = impl_->slots[static_cast<size_t>(s)].phase;
      if (ph == SlotRunPhase::Prefilling) any_pf = true;
      if (ph == SlotRunPhase::Decoding) any_dec = true;
    }
    if (!any_pf && !any_dec) {
      return has_active_work();
    }

    if (any_pf) {
      impl_->run_prefill_phase(any_dec);
    }
    impl_->sweep_cancellations();
    impl_->run_batched_decode_tick();
  } catch (const std::exception& e) {
    // Isolate any unexpected engine/runtime exception to currently active slots so the server worker never terminates.
    const std::string msg = e.what();
    std::fprintf(stderr, "[SCHEDULER] Isolated runtime error: %s\n", msg.c_str());
    for (int s = 0; s < impl_->max_slots; ++s) {
      if (impl_->slots[static_cast<size_t>(s)].phase != SlotRunPhase::Idle) {
        impl_->fail_slot(s, msg, msg.find("KV pool") != std::string::npos);
      }
    }
  }
  return has_active_work();
}

void MultiSlotSpecScheduler::invalidate_nonpaged_prefix_cache() {
  impl_->invalidate_nonpaged_prefix_cache();
}

bool MultiSlotSpecScheduler::wait_for_work(int timeout_ms) {
  std::unique_lock<std::mutex> lk(impl_->mu);
  if (impl_->shutdown_flag) return false;
  auto has_work_locked = [&]() {
    return impl_->shutdown_flag || !impl_->pending_queue.empty() || impl_->telem.active_slots > 0;
  };
  if (!has_work_locked()) {
    impl_->cv.wait_for(lk, std::chrono::milliseconds(std::max(1, timeout_ms)), has_work_locked);
  }
  return !impl_->shutdown_flag && (!impl_->pending_queue.empty() || impl_->telem.active_slots > 0);
}

void MultiSlotSpecScheduler::notify_work() {
  impl_->cv.notify_all();
}

void MultiSlotSpecScheduler::notify_shutdown() {
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->shutdown_flag = true;
  }
  impl_->cv.notify_all();
}

bool MultiSlotSpecScheduler::has_active_work() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return !impl_->pending_queue.empty() || impl_->telem.active_slots > 0;
}

std::vector<SlotStatusSnapshot> MultiSlotSpecScheduler::slots_snapshot() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->snapshots;
}

SchedulerTelemetrySnapshot MultiSlotSpecScheduler::telemetry() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->telem;
}

BatchRunSummary run_batch_speculative(engine::HybridDenseEngine& target,
                                      DFlashDrafter* dflash_drafter,
                                      std::vector<BatchRequestSpec> requests,
                                      const MultiSlotSchedulerConfig& cfg) {
  BatchRunSummary summary;
  if (requests.empty()) return summary;

  size_t total_outputs = 0;
  std::vector<size_t> req_out_base(requests.size(), 0);
  for (size_t i = 0; i < requests.size(); ++i) {
    requests[i].num_completions = std::max(1, requests[i].num_completions);
    req_out_base[i] = total_outputs;
    total_outputs += static_cast<size_t>(requests[i].num_completions);
  }
  summary.results.resize(total_outputs);

  MultiSlotSpecScheduler sched(target, dflash_drafter, cfg);
  std::mutex res_mu;
  const auto t0 = std::chrono::steady_clock::now();

  for (size_t i = 0; i < requests.size(); ++i) {
    BatchRequestSpec rq = std::move(requests[i]);
    if (rq.request_id == 0) rq.request_id = static_cast<uint64_t>(i + 1);
    const size_t base_idx = req_out_base[i];
    auto user_done = std::move(rq.on_completion_done);
    rq.on_completion_done = [&summary, &res_mu, base_idx, user_done](int comp_idx, SpecResult&& r) {
      if (user_done) {
        SpecResult copy_r = r;
        user_done(comp_idx, std::move(copy_r));
      }
      std::lock_guard<std::mutex> lk(res_mu);
      const size_t dst = base_idx + static_cast<size_t>(std::max(0, comp_idx));
      if (dst < summary.results.size()) {
        summary.results[dst] = std::move(r);
      }
    };
    sched.enqueue_request(std::move(rq));
  }

  while (sched.has_active_work()) {
    (void)sched.step_tick();
  }

  const auto t1 = std::chrono::steady_clock::now();
  summary.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const auto tm = sched.telemetry();
  summary.total_prompt_tokens = tm.total_prompt_tokens;
  summary.total_reused_prefix_tokens = tm.total_cached_prefix_tokens;
  summary.total_generated_tokens = tm.total_generated_tokens;
  summary.total_decode_ticks = tm.total_decode_ticks;
  summary.total_accepted_tokens = tm.total_accepted_tokens;
  return summary;
}

}  // namespace axd::spec
