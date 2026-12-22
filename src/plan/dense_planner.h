#pragma once
// 3-Way + VRAM-Gated GeGLU Sparse Hybrid Split Planner for AmpereXceed-Dense v0.2 (`sm_86` / `sm_80`).
//
// Major v0.2 Speed Upgrades:
//   1. Memory-Controller NUMA Node Discovery: automatically sums ONLY local-DRAM NUMA nodes (e.g. Nodes 0 + 2 = 52.0 GB/s
//      on Threadripper 2970WX, avoiding IO-less Compute Dies 1 & 3 Infinity Fabric contention!) + `vpmaddubsw` INT8 AVX2 rate.
//   2. Single-deduction WDDM safety margin (640 MiB default above live NVML physical free VRAM) + default INT8 KV cache + exact 2-layer DMA ping-pong sizing
//      -> rescues +1.85 GiB of extra weight VRAM on consumer 12 GB / 16 GB Windows WDDM GPUs!
//   3. Sensitivity-Aware Mixed-Tier Placement: pins 100% of Global full-attention layers' FFNs in VRAM first before placing
//      Local SWA FFNs, minimizing spill bytes.
//   4. Optional VRAM-Gated GeGLU Dynamic Sparsity ("Runtime MoEification"): keeps `W_gate_cpu` (`1/3` of CPU FFN) in VRAM
//      so GPU filters active GeGLU channels and CPU only reads `up + down^T` slabs for active neurons (`~30-45%`)!
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/kv_mode.h"
#include "model/dense_model.h"
#include "probe/probe.h"

namespace axd::plan {

struct HardwareEnvelope {
  std::string gpu_name = "NVIDIA GeForce RTX 3060 (sm_86)";
  int cc_major = 8;
  int cc_minor = 6;
  bool is_wddm = true;
  bool is_unified = false;  // Unified-memory Blackwell (e.g. DGX Spark GB10 sm_121a, 128 GB LPDDR5X)
  uint64_t vram_total_bytes = 12ull * 1024 * 1024 * 1024;
  uint64_t vram_free_bytes = 11500ull * 1024 * 1024;
  uint64_t host_ram_avail_bytes = 46ull * 1024 * 1024 * 1024;
  double gddr_bw_gbs = 328.0;
  double pcie_h2d_bw_gbs = 13.0;
  double cpu_avx2_bw_gbs = 50.0;   // Effective Dual-Memory-Die NUMA + vpmaddubsw INT8 AVX2 BW
  int cpu_workers = 12;
  std::vector<int> active_numa_nodes;  // Memory-controller NUMA nodes selected for striping (e.g. {0, 2} on 2970WX)
};

struct PlanOptions {
  int max_context = 8192;
  int spec_window_m = 16;
  int parallel_slots = 1;                // Concurrent Paged KV request slots (`1..128`, auto-sized or user-unlocked)
  bool kv_fp8_or_q8 = true;              // Legacy flag: true -> Int8 when explicit_kv_mode == false
  bool explicit_kv_mode = false;         // When true, `kv_mode` overrides `kv_fp8_or_q8`
  vx::KvMode kv_mode = vx::KvMode::Int8; // F16, Int8, NvFp4, or NvFp4Fwht (`0.5625 B/elem`!)
  bool unified_global_kv = true;
  uint64_t drafter_vram_bytes = 160ull * 1024 * 1024;  // Compact 1-2L DFlash2/MTP head or 0 for Suffix/Self-Spec
  uint64_t vision_vram_bytes = 0;                      // Optional VRAM reserve for VisionEncoder (--mmproj)
  uint64_t wddm_margin_bytes = 640ull * 1024 * 1024;   // Single physical GDDR safety margin above WDDM eviction watermark!
  bool enable_pcie_dma_overlap = true;
  bool enable_cpu_avx2_overlap = true;
  // Runtime GeGLU Gate-Driven Sparsity on CPU-spilled FFN neurons (`0.0` = 100% dense lossless; e.g. `0.60` = skip 60% near-zero GeGLU channels -> keep top 40% active!):
  double cpu_geglu_skip_ratio = 0.0;

  vx::KvMode effective_kv_mode() const noexcept {
    if (explicit_kv_mode) return kv_mode;
    return kv_fp8_or_q8 ? vx::KvMode::Int8 : vx::KvMode::F16;
  }
  void set_kv_mode(vx::KvMode m) noexcept {
    kv_mode = m;
    explicit_kv_mode = true;
    kv_fp8_or_q8 = (m != vx::KvMode::F16 && m != vx::KvMode::F32 && m != vx::KvMode::K32V16);
  }
};

struct LayerSlicePlan {
  int layer_idx = 0;
  bool attn_in_vram = true;
  bool cpu_gate_in_vram = false;  // When true, GPU computes `GELU(W_gate_cpu * x)` and sends active channel indices to CPU!
  int ffn_unit_neurons = 128;     // Split granularity (256 for K/I-quants, 128 for NVFP4/VTQ/FITQ, or <=64 for non-128 n_ff)
  int total_ffn_blocks128 = 0;    // Number of `ffn_unit_neurons` units in this layer
  int vram_ffn_blocks128 = 0;
  int dma_ffn_blocks128 = 0;
  int cpu_ffn_blocks128 = 0;

  int vram_neurons() const { return vram_ffn_blocks128 * ffn_unit_neurons; }
  int dma_neurons() const { return dma_ffn_blocks128 * ffn_unit_neurons; }
  int cpu_neurons() const { return cpu_ffn_blocks128 * ffn_unit_neurons; }
};

struct SplitPlan {
  HardwareEnvelope hw;
  PlanOptions opts;

  uint64_t usable_vram_budget = 0;
  uint64_t kv_cache_vram_bytes = 0;
  uint64_t naive_kv_cache_bytes = 0;
  uint64_t workspace_vram_bytes = 0;
  uint64_t dma_pingpong_vram_bytes = 0;
  uint64_t drafter_vram_bytes = 0;

  uint64_t pinned_attn_vram_bytes = 0;
  uint64_t pinned_head_vram_bytes = 0;
  uint64_t static_ffn_vram_bytes = 0;
  uint64_t vram_cpu_gate_router_bytes = 0;  // VRAM used to hold `W_gate` of CPU-spilled channels for GeGLU routing
  uint64_t total_vram_used_bytes = 0;

  uint64_t host_pinned_dma_bytes = 0;
  uint64_t host_avx2_ram_bytes = 0;         // Total stored CPU FFN bytes
  uint64_t host_avx2_active_bytes = 0;      // Active CPU bytes actually read per step after GeGLU cold-neuron skip!
  uint64_t host_embd_ple_bytes = 0;

  int attn_layers_in_vram = 0;
  double ffn_vram_ratio = 0.0;
  double ffn_dma_ratio = 0.0;
  double ffn_cpu_ratio = 0.0;

  double est_gpu_compute_ms = 0.0;
  double est_pcie_dma_ms = 0.0;
  double est_cpu_avx2_ms = 0.0;
  double est_draft_ms = 0.0;
  double est_ar_step_ms = 0.0;
  double est_verify_step_ms = 0.0;
  double est_ar_tok_s = 0.0;
  double est_spec_prose_tok_s = 0.0;
  double est_spec_code_tok_s = 0.0;
  double est_prefill_tok_s = 0.0;

  std::vector<LayerSlicePlan> layers;
};

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx = 0);
HardwareEnvelope make_preset_card(std::string_view card_slug);
SplitPlan build_split_plan(const model::DenseModelSpec& model, const HardwareEnvelope& hw, const PlanOptions& opts);
int recommend_max_parallel_slots(const model::DenseModelSpec& model,
                                 const HardwareEnvelope& hw,
                                 const PlanOptions& base_opts,
                                 const std::function<uint64_t(int)>& drafter_vram_for_slots = {},
                                 int max_cap = 64,
                                 const std::function<bool(int)>& extra_fit_check = {});
int recommend_auto_context_length(const model::DenseModelSpec& model,
                                  const HardwareEnvelope& hw,
                                  const PlanOptions& base_opts,
                                  const std::function<uint64_t(int)>& drafter_vram_for_ctx = {},
                                  int preferred_cap = 65536,
                                  const std::function<bool(int)>& extra_fit_check = {});

struct Tp2KvLayout {
  bool use_paged_kv = false;
  int max_swa_win = 0;
  int uniform_swa_ring_cap = 0;
  int swa_snap_cap = 0;
  int num_swa_snaps = 0;
  int swa_snap_base = 0;
  int swa_scratch_base = 0;
  int total_kv_pages = 0;
  int max_pages_per_slot = 0;
  int glob_scratch_base = 0;
  int swa_kv_cap_tokens = 0;   // Exact paged SWA token rows per owning SWA layer (includes 4x snapshots + scratch)
  int glob_kv_cap_tokens = 0;  // Exact global KV token rows per owning global layer (includes scratch)
};

// Single source of truth for TP=2 SWA ring, multi-slot SWA snapshots, paged global KV, and scratch token counts
// shared identically by `dense_planner.cpp` and `tp2_engine.cu`.
Tp2KvLayout compute_tp2_kv_layout(const model::DenseModelSpec& model,
                                  int max_context,
                                  int parallel_slots,
                                  bool force_paged_kv = false,
                                  int max_batch = 512,
                                  int spec_scratch_pad = 40);

struct Tp2SplitDecision {
  float ratio0 = 0.5f;              // Exact split ratio [0.10, 0.90] for GPU0 (GPU1 gets 1 - ratio0)
  uint64_t est_gpu0_bytes = 0;      // Estimated GPU0 total VRAM (sharded weights + KV + workspace + extra)
  uint64_t est_gpu1_bytes = 0;      // Estimated GPU1 total VRAM (sharded weights + KV + workspace + extra)
  bool fits_both_gpus = true;
};

// Single source of truth for heterogeneous TP=2 asymmetric sharding shared by CLI planner and `tp2_engine.cu`.
// Accounts for integer-GQA head rounding, quant-block FFN alignment, 8-aligned LM head, exact per-GPU KV cache bytes
// (via `compute_tp2_kv_layout`), replicated norms/PLE, activation workspace, TP2 comm buffers, and per-GPU reserves.
Tp2SplitDecision resolve_tp2_asymmetric_split(const model::DenseModelSpec& model,
                                              int max_context,
                                              vx::KvMode kv_mode,
                                              int parallel_slots,
                                              uint64_t gpu0_free_bytes,
                                              double gpu0_bw_gbs,
                                              uint64_t gpu1_free_bytes,
                                              double gpu1_bw_gbs,
                                              const std::vector<float>& user_split = {},
                                              uint64_t gpu0_extra_reserve = 0,
                                              uint64_t gpu1_extra_reserve = 0,
                                              bool force_paged_kv = false);

std::string format_split_plan(const model::DenseModelSpec& model, const SplitPlan& plan);

}  // namespace axd::plan
