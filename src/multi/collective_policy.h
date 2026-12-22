#pragma once
// Wave 3B (Pillar 2) — Clean-Room Variable-Topology Collective Dispatch Policy for Dense Fleet.
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under *_CUDA=OFF).
//
// Dispatches multi-GPU decode/verify collective & fusion paths across world in {1, 2, 3, 4}
// strictly via ExecTopologyDesc / CommLinkKind:
//   - SingleGpu / UnifiedMemory : local bypass (0 P2P alloc, 0 sync)
//   - PipelineHop               : PP stage handoff
//   - HostMailbox               : mapped-host tear-free 8B uint2 LL8 ring (__nanosleep(32))
//   - PcieP2P                   : tear-free 8B uint2 LL8 P2P with CTA cap <= 8 (avoids root-port WC contention)
//   - NvLinkMesh                : 16B uint4 LL16-F16/BF16 multi-CTA fused norm+rot128 + DirectPush epilogue

#include <algorithm>
#include <cstdint>

#include "multi/exec_topology.h"

namespace axd::multi {

enum class CollectivePath : uint8_t {
  BypassLocal = 0,
  PipelineLink,
  HostMailboxLl8,
  PcieP2pLl8,
  NvLinkLl16MultiCta,
  NvLinkLl16DirectPush
};

struct CollectivePlan {
  CollectivePath path = CollectivePath::BypassLocal;
  bool use_low_precision_wire = false;  // symmetric F16/BF16 wire (2x less bandwidth) vs exact FP32
  bool use_direct_push = false;         // GEMV/proj DirectPush LL16 epilogue + poll-only fused consumer
  bool use_fused_norm_rot = false;      // fuse AR + PostNorm + Residual + Tap + NextRMSNorm + FWHT
  int cta_cap = 0;                      // <= 8 on PCIe P2P, SM-scaled on NVLink
  int row_ctas = 1;                     // CTAs per row C for multi-CTA fused norm+rot128 (M * C <= sm_count)
  int peer_count = 0;                   // world - 1 in {0, 1, 2, 3}
};

// Decide whether bit-symmetric F16/BF16 wire is permitted (disabled under exact/reproducible/verify).
inline bool allow_symmetric_ll16_f16(bool default_or_lossless,
                                     bool require_batch_invariance,
                                     bool verify,
                                     bool env_ll16_f16_on = true) noexcept {
  return env_ll16_f16_on && default_or_lossless && !require_batch_invariance && !verify;
}

// Compute topology-adaptive CTA ceiling across variable SM counts (48 / 68 / 80 / 108 / 128+) and links.
inline int collective_cta_cap_for_topology(const ExecTopologyDesc& topo,
                                           int total_blks,
                                           int max_nvlink_ctas = 480) noexcept {
  if (topo.world < 2 || total_blks <= 0) return 0;
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    const int cap = std::max(1, std::min(8, topo.recommended_p2p_cta_cap()));
    return std::min(total_blks, cap);
  }
  if (topo.link_kind == CommLinkKind::NvLinkMesh) {
    const int sms = topo.effective_collective_sm_count();
    const int sm_scaled = std::max(sms, std::min(max_nvlink_ctas, sms * 6));
    return std::min(total_blks, sm_scaled);
  }
  if (topo.link_kind == CommLinkKind::HostMailbox) {
    const int sms = topo.effective_collective_sm_count();
    return std::min(total_blks, std::min(sms, 32));
  }
  return 0;
}

// Compute wave-deadlock-free consensus multi-CTA count C per row (`M * C <= min_clique_sm_count`, capped <= 16).
inline int compute_multi_cta_per_row(const ExecTopologyDesc& topo, int M, int D) noexcept {
  if (M <= 0 || D <= 0) return 1;
  const int nb = std::max(1, D >> 7);
  const int sms = topo.effective_collective_sm_count();
  int max_c_hw = std::max(1, std::min({16, nb, std::max(1, sms / std::max(1, M))}));
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    max_c_hw = std::min(max_c_hw, std::max(1, 8 / std::max(1, M)));
  }
  int C = max_c_hw;
  if (M <= 4) C = std::min(max_c_hw, 13);
  else if (M <= 16) C = std::min(max_c_hw, 4);
  else C = std::min(max_c_hw, 2);
  return std::max(1, C);
}

// Unified Wave 3B collective & DirectPush planner across all dense fleet topologies (world in {1,2,3,4}).
inline CollectivePlan plan_dense_collective(const ExecTopologyDesc& topo,
                                            int M,
                                            int D,
                                            bool exact_fp32,
                                            bool require_batch_invariance,
                                            bool verify,
                                            bool env_ll16_on = true,
                                            bool env_ll16_f16_on = true,
                                            bool env_direct_push_on = true) noexcept {
  CollectivePlan plan{};
  plan.peer_count = std::max(0, topo.world - 1);

  if (topo.world <= 1 || topo.link_kind == CommLinkKind::SingleGpu ||
      topo.link_kind == CommLinkKind::UnifiedMemory) {
    plan.path = CollectivePath::BypassLocal;
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PipelineHop) {
    plan.path = CollectivePath::PipelineLink;
    return plan;
  }

  const bool default_or_lossless = !exact_fp32;
  const bool low_prec_ok = allow_symmetric_ll16_f16(default_or_lossless, require_batch_invariance, verify, env_ll16_f16_on);
  const bool d_aligned_128 = (D > 0 && (D % 128) == 0 && D <= 16384);
  const int total_blks = std::max(1, M) * std::max(1, D >> 7);

  if (topo.link_kind == CommLinkKind::HostMailbox || !env_ll16_on || topo.world > 4 || M <= 0 || M > 32) {
    plan.path = CollectivePath::HostMailboxLl8;
    plan.use_low_precision_wire = false;  // HostMailbox LL8 sends exact FP32 + seq per 8B uint2
    plan.cta_cap = collective_cta_cap_for_topology(topo, total_blks, 32);
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PcieP2P) {
    // Tear-free 8B uint2 LL8 over PCIe P2P with strict CTA cap <= 8 to avoid root-port WC contention.
    // PostNorm/Residual/Tap/NextNorm+FWHT run via the dedicated post-op kernel immediately after LL8 reduce.
    plan.path = CollectivePath::PcieP2pLl8;
    plan.use_low_precision_wire = low_prec_ok;
    plan.cta_cap = collective_cta_cap_for_topology(topo, total_blks, 8);
    plan.row_ctas = compute_multi_cta_per_row(topo, M, D);
    plan.use_fused_norm_rot = false;
    return plan;
  }

  // CommLinkKind::NvLinkMesh across world in {2, 3 (odd TP-3), 4}
  plan.use_low_precision_wire = low_prec_ok;
  plan.cta_cap = collective_cta_cap_for_topology(topo, total_blks, 480);
  plan.row_ctas = compute_multi_cta_per_row(topo, M, D);
  plan.use_fused_norm_rot = d_aligned_128 && (M <= std::max(1, topo.effective_collective_sm_count()));
  const bool can_direct_push = env_direct_push_on && low_prec_ok && !exact_fp32 &&
                               !require_batch_invariance && !verify &&
                               d_aligned_128 && M >= 1 && M <= 16;
  if (can_direct_push) {
    plan.path = CollectivePath::NvLinkLl16DirectPush;
    plan.use_direct_push = true;
  } else {
    plan.path = CollectivePath::NvLinkLl16MultiCta;
    plan.use_direct_push = false;
  }
  return plan;
}

}  // namespace axd::multi
