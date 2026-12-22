#include "plan/dense_planner.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace axd::plan {

namespace {

// On Windows WDDM, `cudaMemGetInfo` reports per-process virtual WDDM quota even when other desktop
// processes hold 2+ GiB of physical GDDR, risking silent WDDM paging over PCIe.
// Querying `nvml.dll` via PCI bus ID (`nvmlDeviceGetHandleByPciBusId_v2`) returns the TRUE physical
// free GDDR for the exact CUDA device (never mixing up CUDA vs NVML ordinals) and cleanly shuts down NVML.
uint64_t query_nvml_physical_free_vram(std::string_view pci_bus_id, int fallback_gpu_idx) {
#if defined(_WIN32)
  struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
  };
  HMODULE h = LoadLibraryW(L"nvml.dll");
  if (!h) {
    wchar_t pf[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(L"ProgramFiles", pf, MAX_PATH);
    if (n > 0 && n < MAX_PATH - 40) {
      std::wstring nvsmi = std::wstring(pf) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
      h = LoadLibraryExW(nvsmi.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
  }
  if (!h) return 0;
  using FnInit = int (*)();
  using FnShutdown = int (*)();
  using FnGetByPci = int (*)(const char*, void**);
  using FnGetDev = int (*)(unsigned int, void**);
  using FnGetMem = int (*)(void*, NvmlMemory*);
  auto fn_init = reinterpret_cast<FnInit>(GetProcAddress(h, "nvmlInit_v2"));
  auto fn_shutdown = reinterpret_cast<FnShutdown>(GetProcAddress(h, "nvmlShutdown"));
  auto fn_by_pci = reinterpret_cast<FnGetByPci>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2"));
  auto fn_dev = reinterpret_cast<FnGetDev>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
  auto fn_mem = reinterpret_cast<FnGetMem>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo"));
  uint64_t phys_free = 0;
  if (fn_init && fn_mem && fn_init() == 0) {
    void* dev = nullptr;
    bool got_dev = false;
    if (!pci_bus_id.empty() && fn_by_pci) {
      std::string pci_s(pci_bus_id);
      got_dev = (fn_by_pci(pci_s.c_str(), &dev) == 0 && dev != nullptr);
    }
    if (!got_dev && fn_dev) {
      got_dev = (fn_dev(static_cast<unsigned int>(std::max(0, fallback_gpu_idx)), &dev) == 0 && dev != nullptr);
    }
    NvmlMemory mem{};
    if (got_dev && fn_mem(dev, &mem) == 0) {
      phys_free = static_cast<uint64_t>(mem.free);
    }
    if (fn_shutdown) fn_shutdown();
  }
  FreeLibrary(h);
  return phys_free;
#else
  (void)pci_bus_id;
  (void)fallback_gpu_idx;
  return 0;
#endif
}

}  // namespace

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx) {
  HardwareEnvelope env;
  env.host_ram_avail_bytes = pr.mem.available > 0 ? pr.mem.available : pr.mem.total;

  // Deterministic Memory-Controller NUMA Node Selector:
  // On multi-die systems (e.g. Threadripper 2970WX: Nodes {0, 2} own local quad-channel DDR4 while Nodes {1, 3} have 0 local DRAM!),
  // select ALL NUMA nodes that physically own local DRAM (`max(mem_total, mem_free) > 512 MiB`) and count exact physical cores
  // on those DRAM dies (12 physical cores = 6 + 6 on {0, 2}), leaving SMT siblings free so main thread never preempts workers!
  std::unordered_set<int> dram_node_set;
  for (const auto& n : pr.mem.nodes) {
    if (std::max(n.mem_total, n.mem_free) > (512ull * 1024 * 1024) && !n.cpus.empty()) {
      env.active_numa_nodes.push_back(n.id);
      dram_node_set.insert(n.id);
    }
  }

  double sum_selected_nodes_bw = 0.0;
  int selected_workers = 0;
  if (!dram_node_set.empty()) {
    std::unordered_set<int> seen_phys;
    for (const auto& lc : pr.cpu.cpus) {
      if (lc.kind == vx::platform::CoreKind::Efficiency) continue;
      if (dram_node_set.count(lc.numa_node) == 0) continue;
      const int core_key = (lc.core >= 0) ? (lc.package * 65536 + lc.core) : lc.id;
      if (seen_phys.insert(core_key).second) ++selected_workers;
    }
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0 && dram_node_set.count(mb.node) > 0) {
        sum_selected_nodes_bw += mb.read_gbs;
      }
    }
  } else {
    double max_node_bw = 0.0;
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0) max_node_bw = std::max(max_node_bw, mb.read_gbs);
    }
    if (max_node_bw > 1.0 && pr.membw.size() > 1) {
      for (const auto& mb : pr.membw) {
        if (mb.node >= 0 && mb.read_gbs >= max_node_bw * 0.72) {
          env.active_numa_nodes.push_back(mb.node);
          sum_selected_nodes_bw += mb.read_gbs;
          selected_workers += std::max(1, mb.threads);
        }
      }
    }
  }

  double all_bw = 0.0;
  for (const auto& mb : pr.worker_bw_curve) all_bw = std::max(all_bw, mb.read_gbs);
  for (const auto& mb : pr.membw) if (mb.node < 0) all_bw = std::max(all_bw, mb.read_gbs);

  const double raw_ram_bw = std::max(sum_selected_nodes_bw, all_bw);
  if (!env.active_numa_nodes.empty() && selected_workers > 0) {
    env.cpu_workers = selected_workers;
  } else {
    env.active_numa_nodes.clear();
    env.cpu_workers = std::max(1, pr.cpu.physical_cores > 0 ? pr.cpu.physical_cores : 8);
  }
  // Under concurrent PCIe H2D DMA (~13 GB/s sharing DDR4 channels with CPU cores!), net concurrent Dual-NUMA
  // `vpmaddubsw` INT8 AVX2 read rate is ~66% of unloaded raw DRAM stream BW (~35 GB/s on 2970WX {0,2}).
  env.cpu_avx2_bw_gbs = std::max(18.0, (raw_ram_bw > 5.0 ? raw_ram_bw : 50.0) * 0.66);

  const vx::probe::GpuInfo* found_gpu = nullptr;
  for (const auto& g : pr.gpus) {
    if (g.index == gpu_idx) { found_gpu = &g; break; }
  }
  if (!found_gpu && gpu_idx >= 0 && static_cast<size_t>(gpu_idx) < pr.gpus.size()) {
    found_gpu = &pr.gpus[gpu_idx];
  }
  if (!found_gpu && !pr.gpus.empty()) {
    found_gpu = &pr.gpus[0];
  }
  int resolved_gpu_idx = gpu_idx;
  if (found_gpu) {
    const auto& g = *found_gpu;
    resolved_gpu_idx = g.index;
    env.gpu_name = std::format("{} (sm_{}{})", g.name, g.cc_major, g.cc_minor);
    env.cc_major = g.cc_major;
    env.cc_minor = g.cc_minor;
    env.is_wddm = (g.driver_model == "WDDM");
    env.is_unified = g.integrated || (g.cc_major == 12 && g.cc_minor == 1);
    env.vram_total_bytes = g.vram_total;
    env.vram_free_bytes = g.vram_free > 0 ? g.vram_free : static_cast<uint64_t>(g.vram_total * 0.94);
    if (env.is_unified) {
      if (env.vram_total_bytes == 0 && pr.mem.total > 0) env.vram_total_bytes = pr.mem.total;
      if (env.host_ram_avail_bytes > env.vram_free_bytes && env.vram_total_bytes > 0) {
        env.vram_free_bytes = std::min(env.vram_total_bytes, env.host_ram_avail_bytes);
      }
      if (env.cc_major == 12 && env.cc_minor == 1) {
        env.gddr_bw_gbs = 255.0;  // Practical sustained LPDDR5X BW on DGX Spark GB10 (273 GB/s peak)
        env.pcie_h2d_bw_gbs = 120.0;
      }
    }
    const uint64_t nvml_free = query_nvml_physical_free_vram(g.pci_bus_id, g.index);
    if (!env.is_unified && nvml_free > 0 && nvml_free < env.vram_free_bytes) {
      env.vram_free_bytes = nvml_free;
    }
    // Keep env.vram_free_bytes as true physical free VRAM (consistent with make_preset_card):
    // build_split_plan() applies opts.wddm_margin_bytes ONCE (never double-deduct!).
  }
  for (const auto& lk : pr.links) {
    if (lk.gpu == resolved_gpu_idx) {
      if (lk.hbm_gbs > 10.0) env.gddr_bw_gbs = lk.hbm_gbs;
      if (lk.h2d_gbs > 1.0) env.pcie_h2d_bw_gbs = lk.h2d_gbs;
      break;
    }
  }
  return env;
}

HardwareEnvelope make_preset_card(std::string_view slug) {
  HardwareEnvelope e;
  if (slug == "v100-16g" || slug == "v100") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 830.0;  // Practical sustained HBM2 BW on V100 SXM2 (900 GB/s peak)
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-pcie-16g") {
    e.gpu_name = "NVIDIA Tesla V100-PCIE-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 810.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-32g") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-32GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 31800ull * 1024 * 1024;
    e.gddr_bw_gbs = 835.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 70.0;
    e.cpu_workers = 16;
  } else if (slug == "t4-16g") {
    e.gpu_name = "NVIDIA Tesla T4 16GB (sm_75, GDDR6 320 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 5;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15700ull * 1024 * 1024;
    e.gddr_bw_gbs = 295.0;
    e.pcie_h2d_bw_gbs = 12.5;
    e.cpu_avx2_bw_gbs = 55.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3060-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 3060 12GB (sm_86, PCIe 3.0/4.0)";
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11500ull * 1024 * 1024;
    e.gddr_bw_gbs = 328.0;
    e.pcie_h2d_bw_gbs = 13.0;
    e.cpu_avx2_bw_gbs = 50.0;
    e.cpu_workers = 12;
    e.active_numa_nodes = {0, 2};
  } else if (slug == "rtx3070-8g" || slug == "rtx3060ti-8g") {
    e.gpu_name = "NVIDIA GeForce RTX 3070 8GB (sm_86, PCIe 4.0)";
    e.vram_total_bytes = 8ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 7550ull * 1024 * 1024;
    e.gddr_bw_gbs = 415.0;
    e.pcie_h2d_bw_gbs = 24.0;
    e.cpu_avx2_bw_gbs = 54.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3080-10g") {
    e.gpu_name = "NVIDIA GeForce RTX 3080 10GB (sm_86, GDDR6X)";
    e.vram_total_bytes = 10ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 9450ull * 1024 * 1024;
    e.gddr_bw_gbs = 690.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 58.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3090-24g") {
    e.gpu_name = "NVIDIA GeForce RTX 3090 24GB (sm_86, GDDR6X)";
    e.vram_total_bytes = 24ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 23000ull * 1024 * 1024;
    e.gddr_bw_gbs = 850.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 62.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5060ti-16g" || slug == "rtx5060ti") {
    e.gpu_name = "NVIDIA GeForce RTX 5060 Ti 16GB (sm_120, GDDR7 448 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15600ull * 1024 * 1024;
    e.gddr_bw_gbs = 410.0;
    e.pcie_h2d_bw_gbs = 24.0;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5060ti-16g-win") {
    e.gpu_name = "NVIDIA GeForce RTX 5060 Ti 16GB Windows WDDM (sm_120, GDDR7 448 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.is_wddm = true;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 410.0;
    e.pcie_h2d_bw_gbs = 24.0;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx5070-12g" || slug == "rtx5070") {
    e.gpu_name = "NVIDIA GeForce RTX 5070 12GB (sm_120, GDDR7 672 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11600ull * 1024 * 1024;
    e.gddr_bw_gbs = 620.0;
    e.pcie_h2d_bw_gbs = 48.0;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5070-12g-win") {
    e.gpu_name = "NVIDIA GeForce RTX 5070 12GB Windows WDDM (sm_120, GDDR7 672 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.is_wddm = true;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11350ull * 1024 * 1024;
    e.gddr_bw_gbs = 620.0;
    e.pcie_h2d_bw_gbs = 48.0;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx5080-16g" || slug == "rtx5080") {
    e.gpu_name = "NVIDIA GeForce RTX 5080 16GB (sm_120, GDDR7 960 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15600ull * 1024 * 1024;
    e.gddr_bw_gbs = 880.0;
    e.pcie_h2d_bw_gbs = 48.0;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5080-16g-win") {
    e.gpu_name = "NVIDIA GeForce RTX 5080 16GB Windows WDDM (sm_120, GDDR7 960 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.is_wddm = true;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 880.0;
    e.pcie_h2d_bw_gbs = 48.0;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx5090-32g" || slug == "rtx5090") {
    e.gpu_name = "NVIDIA GeForce RTX 5090 32GB (sm_120, GDDR7 1792 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 31400ull * 1024 * 1024;
    e.gddr_bw_gbs = 1650.0;
    e.pcie_h2d_bw_gbs = 48.0;
    e.cpu_avx2_bw_gbs = 70.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5090-32g-win") {
    e.gpu_name = "NVIDIA GeForce RTX 5090 32GB Windows WDDM (sm_120, GDDR7 1792 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.is_wddm = true;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 30800ull * 1024 * 1024;
    e.gddr_bw_gbs = 1650.0;
    e.pcie_h2d_bw_gbs = 48.0;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "dgx-spark-128g" || slug == "dgx-spark" || slug == "gb10" || slug == "gb10-128g") {
    e.gpu_name = "NVIDIA GB10 DGX Spark (sm_121, 128GB Unified LPDDR5X 273 GB/s)";
    e.cc_major = 12;
    e.cc_minor = 1;
    e.is_wddm = false;
    e.is_unified = true;
    e.vram_total_bytes = 128ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 118ull * 1024 * 1024 * 1024;
    e.host_ram_avail_bytes = 118ull * 1024 * 1024 * 1024;
    e.gddr_bw_gbs = 255.0;
    e.pcie_h2d_bw_gbs = 120.0;
    e.cpu_avx2_bw_gbs = 180.0;
    e.cpu_workers = 20;
  } else {
    vx::fail("make_preset_card: unknown card '{}' (expected rtx5060ti-16g, rtx5060ti-16g-win, rtx5070-12g, rtx5070-12g-win, rtx5080-16g, rtx5080-16g-win, rtx5090-32g, rtx5090-32g-win, dgx-spark-128g, v100-16g, rtx3060-12g, rtx3090-24g)", slug);
  }
  return e;
}

SplitPlan build_split_plan(const model::DenseModelSpec& m, const HardwareEnvelope& hw, const PlanOptions& opts) {
  SplitPlan p;
  p.hw = hw;
  p.opts = opts;
  p.layers.resize(m.n_layer);

  // 1. Strict physical GDDR / Unified LPDDR5X safety margin:
  //    - Unified memory (DGX Spark GB10): reserve 2 GiB OS + page-cache headroom so Linux OOM killer never triggers.
  //    - Windows WDDM: reserve opts.wddm_margin_bytes (640 MiB default) to avoid silent PCIe shared-RAM paging.
  //    - Discrete Linux TCC/GDDR: reserve 256 MiB driver headroom.
  const uint64_t margin = hw.is_unified
                              ? (2048ull * 1024 * 1024)
                              : (hw.is_wddm ? opts.wddm_margin_bytes : (256ull * 1024 * 1024));
  const uint64_t cap_total = (hw.vram_total_bytes > margin) ? (hw.vram_total_bytes - margin) : 0;
  const uint64_t free_safe = (hw.vram_free_bytes > margin) ? (hw.vram_free_bytes - margin) : (hw.vram_free_bytes / 2);
  p.usable_vram_budget = std::min(cap_total, free_safe);

  // 2. Exact KV Cache sizing matching HybridDenseEngine allocations (`2 * kv_dim` per layer, SWA ring + Paged Global KV Pool!).
  const vx::KvMode eff_kv = opts.effective_kv_mode();
  const double elem_bytes = vx::kv_elem_bytes(eff_kv);
  uint64_t kv_opt = 0;
  uint64_t kv_naive = 0;
  const int ctx = std::max(64, opts.max_context);
  const int n_slots = std::clamp(opts.parallel_slots, 1, 128);
  auto compute_kv_opt = [&](int sr) -> uint64_t {
    uint64_t ksum = 0;
    const int sp_pad = sr + 8;
    const int pg_toks = ((ctx + 63) & ~63) + n_slots * 64 + sp_pad;
    for (int l = 0; l < m.n_layer; ++l) {
      const auto& ls = m.layers[l];
      if (ls.kv_shared_from_layer >= 0) continue;
      const bool eff_swa_ring = ls.is_sliding && (ls.sliding_window > 0) && (ls.sliding_window < ctx);
      const int swa_per_slot = ls.sliding_window + 512 + sp_pad;
      const int swa_snap_extra = (n_slots > 1) ? (4 * (ls.sliding_window + 512)) : 0;
      const int eff_tokens = eff_swa_ring
                                 ? (n_slots * swa_per_slot + swa_snap_extra)
                                 : ((n_slots > 1) ? pg_toks : (ctx + sp_pad));
      ksum += static_cast<uint64_t>(std::ceil(static_cast<double>(eff_tokens) * 2.0 * ls.kv_dim() * elem_bytes));
    }
    return ksum;
  };
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    if (ls.kv_shared_from_layer >= 0) continue;
    const bool eff_swa_ring = ls.is_sliding && (ls.sliding_window > 0) && (ls.sliding_window < ctx);
    const uint64_t naive_toks =
        (n_slots > 1 && eff_swa_ring)
            ? static_cast<uint64_t>(n_slots) * static_cast<uint64_t>(ls.sliding_window + 512)
            : static_cast<uint64_t>(ctx);
    kv_naive += std::max<uint64_t>(static_cast<uint64_t>(ctx), naive_toks) * 2ull * ls.kv_dim() * 2ull;
  }
  int eff_spec_rows =
      (n_slots > 1) ? std::min(2048, std::max(256, n_slots * std::max(16, opts.spec_window_m)))
                    : std::max(32, opts.spec_window_m);
  if (n_slots > 1) {
    eff_spec_rows = std::min(eff_spec_rows, n_slots * std::max(16, opts.spec_window_m));
  }
  kv_opt = compute_kv_opt(eff_spec_rows);
  p.kv_cache_vram_bytes = kv_opt;
  p.naive_kv_cache_bytes = kv_naive;

  // 3. Exact Activation + Prefill/DMA Staging Workspace (accounts for 512-token prefill buffers + 2-slot prefill/DMA ping-pong!).
  uint64_t max_l_ffn = 0;
  for (uint64_t fb : m.layer_ffn_bytes) max_l_ffn = std::max(max_l_ffn, fb);
  p.drafter_vram_bytes = (opts.spec_window_m > 1) ? opts.drafter_vram_bytes : 0;
  const uint64_t host_embd_alloc =
      (m.bytes_embd > 0) ? m.bytes_embd : (m.tied_lm_head ? m.bytes_head : 0ull);
  p.host_embd_ple_bytes = (hw.is_unified ? host_embd_alloc : m.bytes_embd) + m.bytes_ple_ram;
  const uint64_t unified_host_resident = hw.is_unified ? p.host_embd_ple_bytes : 0ull;
  auto compute_base_ws = [&](int sr) -> uint64_t {
    const uint64_t extra_logits =
        (n_slots > 1 && sr > 32)
            ? (static_cast<uint64_t>(sr - 32) * static_cast<uint64_t>(m.n_vocab) * sizeof(float))
            : 0ull;
    return 264ull * 1024 * 1024 + extra_logits + opts.vision_vram_bytes;
  };
  uint64_t base_ws = compute_base_ws(eff_spec_rows);
  uint64_t all_vram_needed = p.kv_cache_vram_bytes + base_ws + p.drafter_vram_bytes +
                             unified_host_resident +
                             m.bytes_head + m.bytes_norms + m.bytes_ple_vram +
                             m.bytes_attn_total + m.bytes_ffn_total;
  while (eff_spec_rows > 32 && all_vram_needed > p.usable_vram_budget) {
    eff_spec_rows = std::max(32, eff_spec_rows / 2);
    p.kv_cache_vram_bytes = compute_kv_opt(eff_spec_rows);
    base_ws = compute_base_ws(eff_spec_rows);
    all_vram_needed = p.kv_cache_vram_bytes + base_ws + p.drafter_vram_bytes +
                      unified_host_resident +
                      m.bytes_head + m.bytes_norms + m.bytes_ple_vram +
                      m.bytes_attn_total + m.bytes_ffn_total;
  }
  const bool fits_all_vram = (all_vram_needed <= p.usable_vram_budget);

  // Reserve exact 2-layer prefill CPU-stream + decode DMA ping-pong buffers when discrete-VRAM model spills to host RAM:
  p.dma_pingpong_vram_bytes = (!fits_all_vram && !hw.is_unified) ? (max_l_ffn * 2 + 16ull * 1024 * 1024) : 0ull;
  p.workspace_vram_bytes = base_ws + p.dma_pingpong_vram_bytes;

  if (hw.is_unified && all_vram_needed > p.usable_vram_budget) {
    vx::fail("dense_planner: unified-memory footprint ({:.2f} GiB = weights + host_embd + KV + workspace{}) exceeds usable unified RAM ({:.2f} GiB); host DMA/CPU offload cannot free physical RAM on unified-memory GPUs — use a smaller quantization, lower --ctx, --kv-q8, or reduce/disable drafter",
             all_vram_needed / 1073741824.0,
             (p.drafter_vram_bytes > 0) ? " + drafter" : "",
             p.usable_vram_budget / 1073741824.0);
  }

  uint64_t rem_vram = p.usable_vram_budget;
  auto consume_vram = [&](uint64_t need) -> bool {
    if (rem_vram >= need) {
      rem_vram -= need;
      return true;
    }
    return false;
  };

  if (!consume_vram(p.kv_cache_vram_bytes + p.workspace_vram_bytes + unified_host_resident)) {
    vx::fail("dense_planner: KV cache + workspace{} ({:.2f} GiB) exceeds usable {} ({:.2f} GiB)",
             hw.is_unified ? " + host_embd" : "",
             (p.kv_cache_vram_bytes + p.workspace_vram_bytes + unified_host_resident) / 1073741824.0,
             hw.is_unified ? "unified RAM" : "VRAM",
             p.usable_vram_budget / 1073741824.0);
  }
  if (p.drafter_vram_bytes > 0) {
    const uint64_t need_for_model = hw.is_unified
                                        ? (m.bytes_head + m.bytes_norms + m.bytes_ple_vram + m.bytes_attn_total + m.bytes_ffn_total)
                                        : 0ull;
    if (rem_vram >= p.drafter_vram_bytes + need_for_model) {
      rem_vram -= p.drafter_vram_bytes;
    } else {
      p.drafter_vram_bytes = 0;
    }
  }

  // Pin Head + Norms + Model-Level PLE Projection + All Attention layers in VRAM.
  const uint64_t head_and_norms = m.bytes_head + m.bytes_norms + m.bytes_ple_vram;
  if (consume_vram(head_and_norms)) {
    p.pinned_head_vram_bytes = head_and_norms;
  } else {
    p.pinned_head_vram_bytes = m.bytes_norms + m.bytes_ple_vram;
    consume_vram(std::min(rem_vram, m.bytes_norms + m.bytes_ple_vram));
    p.host_avx2_ram_bytes += m.bytes_head;
  }

  std::vector<int> attn_order;
  for (int l = 0; l < m.n_layer; ++l) if (!m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l = 0; l < m.n_layer; ++l) if (m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l : attn_order) {
    if (consume_vram(m.layer_attn_bytes[l])) {
      p.layers[l].attn_in_vram = true;
      p.pinned_attn_vram_bytes += m.layer_attn_bytes[l];
      ++p.attn_layers_in_vram;
    } else {
      p.layers[l].attn_in_vram = false;
      p.host_avx2_ram_bytes += m.layer_attn_bytes[l];
    }
  }

  // 4. Hybrid FFN split across VRAM, Async PCIe DMA (GPU), and Dual-NUMA INT8-AVX2 (CPU, homogeneous FITQ-only).
  // Non-FITQ types (NVFP4/VTQ/standard GGUF) lack pre-unpacked INT8 AVX2 CPU kernels and fall back to scalar dequant on CPU,
  // so route 100% of spilled blocks through fast GPU PCIe DMA slabs instead of scalar CPU offload!
  bool ffn_is_fitq = (m.n_layer > 0) && ((m.n_embd % 128) == 0);
  for (int l = 0; l < m.n_layer && ffn_is_fitq; ++l) {
    const auto& ls = m.layers[l];
    const uint32_t gt = ls.eff_ffn_gate_type();
    const uint32_t ut = ls.eff_ffn_up_type();
    const uint32_t dt = ls.eff_ffn_down_type();
    if (gt != ut || gt != dt || (ls.n_ff % 128) != 0 ||
        gt < static_cast<uint32_t>(vx::GgmlType::FITQ_T2) ||
        gt > static_cast<uint32_t>(vx::GgmlType::FITQ_T5)) {
      ffn_is_fitq = false;
    }
  }
  const bool allow_cpu_ffn = opts.enable_cpu_avx2_overlap && (ffn_is_fitq || !opts.enable_pcie_dma_overlap);
  const double skip_r = (ffn_is_fitq && m.act == model::ActKind::GeGLU)
                            ? std::clamp(opts.cpu_geglu_skip_ratio, 0.0, 0.85)
                            : 0.0;
  const bool use_vram_gate_router = allow_cpu_ffn && (skip_r > 0.01);

  int64_t total_blocks_all = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    const int n_ff = m.layers[l].n_ff;
    const auto ti_dn = vx::ggml_type_info(m.layers[l].eff_ffn_down_type());
    const int down_be = (ti_dn.has_value() && ti_dn->block_elems > 0) ? static_cast<int>(ti_dn->block_elems) : 1;
    if (n_ff <= 0 || (n_ff % down_be) != 0) {
      vx::fail("dense_planner: layer {} has invalid n_ff={} (must be positive multiple of ffn_down block_elems={})",
               l, n_ff, down_be);
    }
    int unit = 128;
    if (down_be >= 256 && (n_ff % down_be) == 0) {
      unit = down_be;  // K-quants & I-quants require 256-elem superblock column alignment on W_down!
    } else if ((n_ff % 128) == 0 && (128 % down_be) == 0) {
      unit = 128;      // Exact 128-neuron blocks for NVFP4 W4A4 / FITQ / VTQ / Q8_0 / Q4_0 / F16
    } else {
      unit = 0;
      for (int cand : {128, 64, 32, down_be}) {
        if (cand > 0 && cand >= down_be && (cand % down_be) == 0 && (n_ff % cand) == 0) {
          unit = cand;
          break;
        }
      }
      if (unit <= 0) unit = n_ff;
    }
    p.layers[l].layer_idx = l;
    p.layers[l].ffn_unit_neurons = unit;
    p.layers[l].total_ffn_blocks128 = n_ff / unit;
    total_blocks_all += p.layers[l].total_ffn_blocks128;
  }

  // Effective CPU read throughput (accounting for pre-unpacked 132-byte zero-decode INT8 blocks in DDR4 vs compressed FITQ over PCIe!):
  double avg_fitq_blk_b = 50.0;
  if (total_blocks_all > 0 && m.n_embd > 0) {
    avg_fitq_blk_b = static_cast<double>(m.bytes_ffn_total) /
                     (3.0 * static_cast<double>(total_blocks_all) * static_cast<double>(m.n_embd));
  }
  const bool can_unpack_i8 = ffn_is_fitq && (hw.host_ram_avail_bytes > (12ull * 1024 * 1024 * 1024));
  const double unpack_ratio = can_unpack_i8 ? (132.0 / std::max(34.0, avg_fitq_blk_b)) : 1.0;

  const bool sustained_large_m = (p.drafter_vram_bytes >= (512ull * 1024 * 1024)) && (opts.spec_window_m >= 8);
  const double batch_cpu_factor = sustained_large_m
                                      ? (1.0 / (1.0 + 0.17 * static_cast<double>(opts.spec_window_m - 1)))
                                      : ((opts.spec_window_m > 4) ? 0.90 : 1.0);
  const double m_cpu_eff = batch_cpu_factor * (use_vram_gate_router ? 0.68 : 1.0);
  const double active_frac = use_vram_gate_router ? (1.0 - skip_r) : 1.0;
  const double bw_dma = opts.enable_pcie_dma_overlap ? hw.pcie_h2d_bw_gbs : 0.0;
  const double cpu_bytes_factor = (use_vram_gate_router ? ((2.0 / 3.0) * active_frac) : 1.0) * unpack_ratio;
  const double eff_bw_cpu_logical = allow_cpu_ffn
                                        ? ((hw.cpu_avx2_bw_gbs * m_cpu_eff) / std::max(0.1, cpu_bytes_factor))
                                        : 0.0;
  const double dma_share = (bw_dma + eff_bw_cpu_logical > 1e-6) ? (bw_dma / (bw_dma + eff_bw_cpu_logical)) : 0.0;

  // Compute how much VRAM we can devote to full VRAM blocks while reserving `1/3` gate bytes for any CPU-routed blocks!
  uint64_t total_ffn_bytes = m.bytes_ffn_total;
  double vram_frac = 1.0;
  if (total_ffn_bytes > rem_vram) {
    if (use_vram_gate_router) {
      // Solve: v * Total + (1 - v) * (1 - dma_share) * (1/3) * Total <= rem_vram
      const double gate_tax = (1.0 - dma_share) * (1.0 / 3.0);
      const double rhs = static_cast<double>(rem_vram) / static_cast<double>(total_ffn_bytes);
      vram_frac = std::clamp((rhs - gate_tax) / std::max(1e-6, 1.0 - gate_tax), 0.0, 1.0);
    } else {
      vram_frac = std::clamp(static_cast<double>(rem_vram) / static_cast<double>(total_ffn_bytes), 0.0, 1.0);
    }
  }

  int64_t vram_blks_sum = 0, dma_blks_sum = 0, cpu_blks_sum = 0;
  uint64_t max_single_layer_dma = 0;

  for (int l = 0; l < m.n_layer; ++l) {
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const uint64_t b_per_blk = (tot > 0) ? (m.layer_ffn_bytes[l] / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b_per_blk = b_per_blk / 3;

    int v_blk = static_cast<int>(std::floor(tot * vram_frac + 1e-9));
    int over = tot - v_blk;
    int d_blk = 0, c_blk = 0;
    if (over > 0) {
      if (opts.enable_pcie_dma_overlap && allow_cpu_ffn) {
        d_blk = std::clamp(static_cast<int>(std::nearbyint(over * dma_share)), 0, over);
        c_blk = over - d_blk;
      } else if (opts.enable_pcie_dma_overlap) {
        d_blk = over;
      } else {
        c_blk = over;
      }
    }

    uint64_t vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                           (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    while (v_blk > 0 && vram_need_l > rem_vram) {
      --v_blk;
      if (opts.enable_pcie_dma_overlap && !allow_cpu_ffn) ++d_blk;
      else ++c_blk;
      vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                    (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    }
    const bool gate_fits = (vram_need_l <= rem_vram);
    if (gate_fits) {
      rem_vram -= vram_need_l;
      lp.cpu_gate_in_vram = (use_vram_gate_router && c_blk > 0);
    } else {
      const uint64_t plain_v = static_cast<uint64_t>(v_blk) * b_per_blk;
      rem_vram -= std::min(rem_vram, plain_v);
      lp.cpu_gate_in_vram = false;
    }

    lp.vram_ffn_blocks128 = v_blk;
    lp.dma_ffn_blocks128 = d_blk;
    lp.cpu_ffn_blocks128 = c_blk;

    p.static_ffn_vram_bytes += static_cast<uint64_t>(v_blk) * b_per_blk;
    const uint64_t l_dma_bytes = static_cast<uint64_t>(d_blk) * b_per_blk;
    p.host_pinned_dma_bytes += l_dma_bytes;
    max_single_layer_dma = std::max(max_single_layer_dma, l_dma_bytes);

    if (lp.cpu_gate_in_vram) {
      const uint64_t gb = static_cast<uint64_t>(c_blk) * gate_b_per_blk;
      const uint64_t udb = static_cast<uint64_t>(c_blk) * (b_per_blk - gate_b_per_blk);
      p.vram_cpu_gate_router_bytes += gb;
      p.host_avx2_ram_bytes += udb;
      p.host_avx2_active_bytes += static_cast<uint64_t>(std::ceil(udb * active_frac));
    } else {
      const uint64_t cb = static_cast<uint64_t>(c_blk) * b_per_blk;
      p.host_avx2_ram_bytes += cb;
      p.host_avx2_active_bytes += cb;
    }

    vram_blks_sum += v_blk;
    dma_blks_sum += d_blk;
    cpu_blks_sum += c_blk;
  }

  // Exact-size the 2-slot DMA + 2-slot Prefill CPU ping-pong buffers and pour any reclaimed VRAM back into static VRAM FFN!
  uint64_t max_single_layer_cpu = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    const int tot = p.layers[l].total_ffn_blocks128;
    const uint64_t b_per_blk = (tot > 0) ? (m.layer_ffn_bytes[l] / static_cast<uint64_t>(tot)) : 0;
    max_single_layer_cpu = std::max(max_single_layer_cpu, static_cast<uint64_t>(p.layers[l].cpu_ffn_blocks128) * b_per_blk);
  }
  const uint64_t exact_pp = ((dma_blks_sum > 0) ? (2ull * max_single_layer_dma) : 0ull) +
                            ((cpu_blks_sum > 0) ? (2ull * max_single_layer_cpu) : 0ull) +
                            ((dma_blks_sum + cpu_blks_sum > 0) ? (4ull * 1024 * 1024) : 0ull);
  if (exact_pp < p.dma_pingpong_vram_bytes) {
    const uint64_t refund = p.dma_pingpong_vram_bytes - exact_pp;
    p.dma_pingpong_vram_bytes = exact_pp;
    p.workspace_vram_bytes = base_ws + exact_pp;
    rem_vram += refund;
  }

  for (int l : attn_order) {
    if (rem_vram == 0) break;
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const uint64_t b_per_blk = (tot > 0) ? (m.layer_ffn_bytes[l] / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b = b_per_blk / 3;
    if (b_per_blk == 0) continue;

    while (lp.cpu_ffn_blocks128 > 0 || lp.dma_ffn_blocks128 > 0) {
      const double cur_spill = static_cast<double>(lp.cpu_ffn_blocks128 + lp.dma_ffn_blocks128);
      const bool prefer_cpu = (lp.dma_ffn_blocks128 == 0) ||
                              (lp.cpu_ffn_blocks128 > 0 &&
                               (static_cast<double>(lp.cpu_ffn_blocks128) / cur_spill) >= (1.0 - dma_share));
      const bool take_cpu = prefer_cpu && (lp.cpu_ffn_blocks128 > 0);
      const uint64_t net_vram_cost = (take_cpu && lp.cpu_gate_in_vram) ? (b_per_blk - gate_b) : b_per_blk;
      if (rem_vram < net_vram_cost) break;
      rem_vram -= net_vram_cost;
      p.static_ffn_vram_bytes += b_per_blk;
      ++lp.vram_ffn_blocks128;
      ++vram_blks_sum;
      if (take_cpu) {
        --lp.cpu_ffn_blocks128;
        --cpu_blks_sum;
        if (lp.cpu_gate_in_vram) {
          p.vram_cpu_gate_router_bytes -= gate_b;
          const uint64_t udb = b_per_blk - gate_b;
          p.host_avx2_ram_bytes -= udb;
          p.host_avx2_active_bytes = (p.host_avx2_active_bytes > static_cast<uint64_t>(udb * active_frac))
                                         ? (p.host_avx2_active_bytes - static_cast<uint64_t>(udb * active_frac))
                                         : 0;
          if (lp.cpu_ffn_blocks128 == 0) lp.cpu_gate_in_vram = false;
        } else {
          p.host_avx2_ram_bytes -= b_per_blk;
          p.host_avx2_active_bytes -= b_per_blk;
        }
      } else {
        --lp.dma_ffn_blocks128;
        --dma_blks_sum;
        p.host_pinned_dma_bytes -= b_per_blk;
      }
    }
  }

  p.total_vram_used_bytes = p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.drafter_vram_bytes +
                            unified_host_resident +
                            p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                            p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes;
  if (hw.is_unified && (p.host_pinned_dma_bytes > 0 || p.host_avx2_ram_bytes > 0 || p.attn_layers_in_vram < m.n_layer)) {
    const uint64_t total_req = p.total_vram_used_bytes + p.host_pinned_dma_bytes + p.host_avx2_ram_bytes;
    vx::fail("dense_planner: unified-memory footprint ({:.2f} GiB) exceeds usable unified RAM ({:.2f} GiB); offload to host RAM is disabled on unified-memory GPUs",
             total_req / 1073741824.0,
             p.usable_vram_budget / 1073741824.0);
  }

  if (total_blocks_all > 0) {
    p.ffn_vram_ratio = static_cast<double>(vram_blks_sum) / total_blocks_all;
    p.ffn_dma_ratio = static_cast<double>(dma_blks_sum) / total_blocks_all;
    p.ffn_cpu_ratio = static_cast<double>(cpu_blks_sum) / total_blocks_all;
  }

  // 5. Roofline timing with Zero-Copy Spin-Doorbell (2.6 us RTT!) + Dual-NUMA `vpmaddubsw` + PCIe Full-Step Overlap:
  const uint64_t active_kv_bytes = std::min<uint64_t>(p.kv_cache_vram_bytes, 256ull * 1024 * 1024);
  const uint64_t gpu_bytes_read = p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                                  p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes +
                                  p.host_pinned_dma_bytes + active_kv_bytes;
  p.est_gpu_compute_ms = (static_cast<double>(gpu_bytes_read) / 1e9) / std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  p.est_pcie_dma_ms = (p.host_pinned_dma_bytes > 0 && bw_dma > 0.1)
                          ? ((static_cast<double>(p.host_pinned_dma_bytes) / 1e9) / bw_dma * 1000.0)
                          : 0.0;
  const double cpu_phys_bw = hw.cpu_avx2_bw_gbs * m_cpu_eff;
  p.est_cpu_avx2_ms = (p.host_avx2_active_bytes > 0 && cpu_phys_bw > 0.1)
                          ? ((static_cast<double>(p.host_avx2_active_bytes) * unpack_ratio / 1e9) / cpu_phys_bw * 1000.0)
                          : 0.0;

  const double attn_head_ms = (static_cast<double>(p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes + active_kv_bytes) / 1e9) /
                              std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  const double gpu_ffn_ms = std::max(0.0, p.est_gpu_compute_ms - attn_head_ms);
  // Zero-copy spin-doorbell (`2.6 us` measured on 2970WX + RTX 3060!) * 60 layers = only `0.16 ms` total sync overhead!
  const double sync_overhead_ms = (p.host_avx2_active_bytes > 0) ? (m.n_layer * 0.004) : 0.15;

  p.est_ar_step_ms = std::max(attn_head_ms + std::max(gpu_ffn_ms, p.est_cpu_avx2_ms), p.est_pcie_dma_ms) + sync_overhead_ms;
  p.est_ar_tok_s = 1000.0 / std::max(0.1, p.est_ar_step_ms);

  p.est_draft_ms = (p.drafter_vram_bytes > 0)
                       ? ((static_cast<double>(p.drafter_vram_bytes) / 1e9) / std::max(50.0, hw.gddr_bw_gbs) * 1000.0 * 3.0 + 0.8)
                       : 0.20;
  const double verify_compute_ms = attn_head_ms * 1.05 + std::max(gpu_ffn_ms * 1.04, p.est_cpu_avx2_ms);
  p.est_verify_step_ms = std::max(p.est_draft_ms + verify_compute_ms, p.est_pcie_dma_ms) + sync_overhead_ms;

  p.est_spec_prose_tok_s = 4.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);
  p.est_spec_code_tok_s = 8.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);

  const uint64_t prefill_h2d_bytes = p.host_pinned_dma_bytes + p.host_avx2_ram_bytes;
  const double pf_chunks_4k = 4096.0 / 512.0;
  const double prefill_h2d_s = (prefill_h2d_bytes > 0)
                                   ? (pf_chunks_4k * (static_cast<double>(prefill_h2d_bytes) / 1e9) /
                                      std::max(1.0, hw.pcie_h2d_bw_gbs))
                                   : 0.0;
  double eff_tc_tops = std::max(40.0, hw.gddr_bw_gbs * 0.125);
  if (hw.cc_major >= 12) {
    eff_tc_tops = std::max(85.0, hw.gddr_bw_gbs * 0.22);  // Blackwell sm_120a sustained FP16->FP32 Tensor Core + unpack
  } else if (hw.cc_major == 7 && hw.cc_minor == 0) {
    eff_tc_tops = 102.0;  // Volta GV100 (Tesla V100): 125 TFLOPS HMMA.884 FP16->FP32 peak (~102 TFLOPS sustained + strip unpack)
  } else if (hw.cc_major == 7) {
    eff_tc_tops = 52.0;   // Turing TU104 (Tesla T4): 65 TFLOPS FP16 Tensor Core peak
  }
  const double prefill_4k_ops = 2.0 * static_cast<double>(m.total_params()) * 4096.0;
  const double prefill_compute_s = prefill_4k_ops / (eff_tc_tops * 1e12) + 0.12;
  p.est_prefill_tok_s = 4096.0 / (std::max(prefill_compute_s, prefill_h2d_s) + 0.02);

  return p;
}

int recommend_max_parallel_slots(const model::DenseModelSpec& m,
                                 const HardwareEnvelope& hw,
                                 const PlanOptions& base_opts,
                                 const std::function<uint64_t(int)>& drafter_vram_for_slots,
                                 int max_cap,
                                 const std::function<bool(int)>& extra_fit_check) {
  const int cap = std::clamp(max_cap, 1, 128);
  const uint64_t safety_headroom = hw.is_unified
                                       ? (2048ull << 20)
                                       : (hw.is_wddm ? (768ull << 20) : (512ull << 20));
  auto fits_slots = [&](int cand) -> bool {
    if (extra_fit_check && !extra_fit_check(cand)) return false;
    PlanOptions po = base_opts;
    po.parallel_slots = cand;
    if (drafter_vram_for_slots) {
      po.drafter_vram_bytes = drafter_vram_for_slots(cand);
    }
    try {
      const SplitPlan sp = build_split_plan(m, hw, po);
      if (sp.host_pinned_dma_bytes > 0 || sp.host_avx2_ram_bytes > 0) return false;
      if (po.spec_window_m > 1 && po.drafter_vram_bytes > 0 && sp.drafter_vram_bytes == 0) return false;
      return (sp.total_vram_used_bytes + safety_headroom) <= sp.usable_vram_budget;
    } catch (...) {
      return false;
    }
  };
  if (fits_slots(cap)) return cap;
  static constexpr int kTiers[] = {128, 96, 64, 48, 32, 24, 16, 12, 8, 4, 2, 1};
  for (int t : kTiers) {
    if (t > cap) continue;
    if (t == 1) return 1;
    if (fits_slots(t)) return t;
  }
  return 1;
}

int recommend_auto_context_length(const model::DenseModelSpec& m,
                                  const HardwareEnvelope& hw,
                                  const PlanOptions& base_opts,
                                  const std::function<uint64_t(int)>& drafter_vram_for_ctx,
                                  int preferred_cap,
                                  const std::function<bool(int)>& extra_fit_check) {
  const int model_max = (m.ctx_train > 0) ? m.ctx_train : 131072;
  const int hw_cap = hw.is_unified
                         ? 131072
                         : ((hw.vram_total_bytes >= (28ull << 30)) ? 65536 : 32768);
  const int upper = std::min({model_max, std::max(4096, preferred_cap), hw_cap});
  const uint64_t safety_headroom = hw.is_unified
                                       ? (2048ull << 20)
                                       : (hw.is_wddm ? (512ull << 20) : (384ull << 20));
  auto fits_ctx = [&](int cand, bool require_full_vram) -> bool {
    if (extra_fit_check && !extra_fit_check(cand)) return false;
    PlanOptions po = base_opts;
    po.max_context = cand;
    if (drafter_vram_for_ctx) {
      po.drafter_vram_bytes = drafter_vram_for_ctx(cand);
    }
    try {
      const SplitPlan sp = build_split_plan(m, hw, po);
      if (po.spec_window_m > 1 && po.drafter_vram_bytes > 0 && sp.drafter_vram_bytes == 0) return false;
      if (require_full_vram && (sp.host_pinned_dma_bytes > 0 || sp.host_avx2_ram_bytes > 0)) return false;
      return (sp.total_vram_used_bytes + safety_headroom) <= sp.usable_vram_budget;
    } catch (...) {
      return false;
    }
  };
  static constexpr int kCtxTiers[] = {262144, 131072, 65536, 32768, 16384, 8192, 4096};
  // Pass 1: largest 100% Full-VRAM context tier within `upper`.
  for (int c : kCtxTiers) {
    if (c > upper) continue;
    if (fits_ctx(c, /*require_full_vram=*/true)) return c;
  }
  // Pass 2: if model requires hybrid offload (e.g. 12 GB GPU), pick a clean hybrid tier without KV OOM.
  for (int c : {16384, 8192, 4096}) {
    if (c > upper) continue;
    if (fits_ctx(c, /*require_full_vram=*/false)) return c;
  }
  // Pass 3 (per-GPU constrained modes like heterogeneous TP=2): probe smaller valid context tiers before fallback.
  if (extra_fit_check) {
    for (int c : {2048, 1024, 512, 256, 128}) {
      if (c > model_max) continue;
      if (fits_ctx(c, /*require_full_vram=*/false)) return c;
    }
  }
  return std::min(4096, model_max);
}

namespace {

int tp2_plan_quant_block_cols(uint32_t t) {
  const auto ti = vx::ggml_type_info(t);
  return ti ? std::max(1, static_cast<int>(ti->block_elems)) : 1;
}

}  // namespace

Tp2KvLayout compute_tp2_kv_layout(const model::DenseModelSpec& m,
                                  int max_context,
                                  int parallel_slots,
                                  bool force_paged_kv,
                                  int max_batch,
                                  int spec_scratch_pad) {
  Tp2KvLayout ly{};
  const int ctx = std::max(128, max_context);
  const int slots = std::max(1, parallel_slots);
  ly.use_paged_kv = force_paged_kv || (slots > 1);
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[static_cast<size_t>(l)];
    if (ls.kv_shared_from_layer < 0 && ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < ctx) {
      ly.max_swa_win = std::max(ly.max_swa_win, ls.sliding_window);
    }
  }
  ly.uniform_swa_ring_cap = (ly.max_swa_win > 0) ? (ly.max_swa_win + max_batch) : 0;
  ly.swa_snap_cap = (ly.max_swa_win > 0) ? (ly.max_swa_win + 512) : 0;
  ly.num_swa_snaps = (ly.use_paged_kv && slots > 1 && ly.max_swa_win > 0) ? 4 : 0;
  ly.swa_snap_base = slots * ly.uniform_swa_ring_cap;
  ly.swa_scratch_base = ly.swa_snap_base + ly.num_swa_snaps * ly.swa_snap_cap;
  ly.total_kv_pages = ((ctx + 63) / 64) + slots;
  ly.max_pages_per_slot = ((ctx + 63) / 64) + 2;
  ly.glob_scratch_base = ly.total_kv_pages * 64;
  ly.swa_kv_cap_tokens = ly.use_paged_kv
                             ? (ly.swa_scratch_base + spec_scratch_pad)
                             : ((ly.max_swa_win > 0) ? (ly.uniform_swa_ring_cap + spec_scratch_pad) : 0);
  ly.glob_kv_cap_tokens = ly.use_paged_kv ? (ly.glob_scratch_base + spec_scratch_pad) : (ctx + spec_scratch_pad);
  return ly;
}

Tp2SplitDecision resolve_tp2_asymmetric_split(const model::DenseModelSpec& m,
                                              int max_context,
                                              vx::KvMode kv_mode,
                                              int parallel_slots,
                                              uint64_t gpu0_free_bytes,
                                              double gpu0_bw_gbs,
                                              uint64_t gpu1_free_bytes,
                                              double gpu1_bw_gbs,
                                              const std::vector<float>& user_split,
                                              uint64_t gpu0_extra_reserve,
                                              uint64_t gpu1_extra_reserve,
                                              bool force_paged_kv) {
  const int ctx = std::max(128, max_context);
  const int slots = std::max(1, parallel_slots);
  const Tp2KvLayout kv_ly = compute_tp2_kv_layout(m, ctx, slots, force_paged_kv, 512, 40);

  // Exact per-GPU VRAM estimator mirroring `tp2_engine.cu`'s integer GQA, aligned FFN, 8-aligned vocab,
  // and unified `compute_tp2_kv_layout` SWA ring + multi-slot SWA snapshots + paged global KV + scratch!
  auto estimate_pair = [&](double r0) -> std::pair<uint64_t, uint64_t> {
    uint64_t b0 = m.bytes_norms + m.bytes_ple_vram;
    uint64_t b1 = m.bytes_norms + m.bytes_ple_vram;

    // 8-aligned LM head split:
    if (m.n_vocab > 1) {
      const int raw_v0 = static_cast<int>(std::lround(m.n_vocab * r0));
      const int aligned_v0 = ((raw_v0 + 4) / 8) * 8;
      const int v0 = (m.n_vocab >= 16) ? std::clamp(aligned_v0, 8, m.n_vocab - 8)
                                       : std::clamp(raw_v0, 1, m.n_vocab - 1);
      const double vf0 = static_cast<double>(v0) / static_cast<double>(m.n_vocab);
      b0 += static_cast<uint64_t>(std::llround(static_cast<double>(m.bytes_head) * vf0));
      b1 += static_cast<uint64_t>(std::llround(static_cast<double>(m.bytes_head) * (1.0 - vf0)));
    } else {
      b0 += m.bytes_head;
      b1 += m.bytes_head;
    }

    // Per-layer sharded attention + FFN + KV cache:
    const bool kv_is_nvfp4 = vx::is_nvfp4_kv(kv_mode);
    const bool kv_is_int8 = (kv_mode == vx::KvMode::Int8);
    for (int l = 0; l < m.n_layer; ++l) {
      const auto& ls = m.layers[static_cast<size_t>(l)];
      double attn_f0 = r0;
      int kv0 = 1, kv1 = 1;
      if (ls.n_head_kv >= 2) {
        kv0 = std::clamp(static_cast<int>(std::lround(ls.n_head_kv * r0)), 1, ls.n_head_kv - 1);
        kv1 = ls.n_head_kv - kv0;
        attn_f0 = static_cast<double>(kv0) / static_cast<double>(ls.n_head_kv);
      } else if (ls.n_head >= 2) {
        const int h0 = std::clamp(static_cast<int>(std::lround(ls.n_head * r0)), 1, ls.n_head - 1);
        attn_f0 = static_cast<double>(h0) / static_cast<double>(ls.n_head);
      }
      const uint64_t la = (static_cast<size_t>(l) < m.layer_attn_bytes.size()) ? m.layer_attn_bytes[static_cast<size_t>(l)] : 0ull;
      b0 += static_cast<uint64_t>(std::llround(static_cast<double>(la) * attn_f0));
      b1 += static_cast<uint64_t>(std::llround(static_cast<double>(la) * (1.0 - attn_f0)));

      const int ag = tp2_plan_quant_block_cols(ls.eff_ffn_gate_type());
      const int au = tp2_plan_quant_block_cols(ls.eff_ffn_up_type());
      const int ad = tp2_plan_quant_block_cols(ls.eff_ffn_down_type());
      const int ffn_align = std::lcm(std::lcm(ag, au), ad);
      int n_ff0 = static_cast<int>(std::lround((ls.n_ff * r0) / ffn_align)) * ffn_align;
      if (ls.n_ff >= 2 * ffn_align) {
        n_ff0 = std::clamp(n_ff0, ffn_align, ls.n_ff - ffn_align);
      } else if (ls.n_ff >= 2) {
        n_ff0 = std::clamp(static_cast<int>(std::lround(ls.n_ff * r0)), 1, ls.n_ff - 1);
      } else {
        n_ff0 = ls.n_ff;
      }
      const double ff_f0 = (ls.n_ff > 0) ? (static_cast<double>(n_ff0) / static_cast<double>(ls.n_ff)) : 0.5;
      const uint64_t lf = (static_cast<size_t>(l) < m.layer_ffn_bytes.size()) ? m.layer_ffn_bytes[static_cast<size_t>(l)] : 0ull;
      b0 += static_cast<uint64_t>(std::llround(static_cast<double>(lf) * ff_f0));
      b1 += static_cast<uint64_t>(std::llround(static_cast<double>(lf) * (1.0 - ff_f0)));

      // KV cache (only for layers that own KV cache — exact match with `tp2_engine.cu` via `kv_ly`!):
      if (ls.kv_shared_from_layer < 0) {
        const bool is_swa = ls.is_sliding && ls.sliding_window > 0 && ls.sliding_window < ctx;
        const uint64_t kv_toks =
            is_swa
                ? static_cast<uint64_t>(kv_ly.use_paged_kv ? kv_ly.swa_kv_cap_tokens
                                                           : (ls.sliding_window + 512 + 40))
                : static_cast<uint64_t>(kv_ly.glob_kv_cap_tokens);
        auto kv_bytes_for_heads = [&](int n_kv_h) -> uint64_t {
          const uint64_t dim = static_cast<uint64_t>(n_kv_h) * static_cast<uint64_t>(ls.head_dim);
          uint64_t per_tok = 0;
          if (kv_is_nvfp4 && (ls.head_dim % 32) == 0) {
            per_tok = dim / 2 + dim / 16;  // 0.5625 B/elem per tensor (K or V)
          } else if (kv_is_int8) {
            per_tok = dim + static_cast<uint64_t>(n_kv_h) * 4ull;
          } else {
            per_tok = dim * 2ull;
          }
          return kv_toks * per_tok * 2ull;  // K + V
        };
        b0 += kv_bytes_for_heads(kv0);
        b1 += kv_bytes_for_heads(kv1);
      }
    }

    // Per-rank activation workspace + TP2 communication staging + per-GPU reserves (drafter/vision on GPU0):
    const uint64_t ws_and_tp = 384ull << 20;
    b0 += ws_and_tp + gpu0_extra_reserve;
    b1 += ws_and_tp + gpu1_extra_reserve;
    return {b0, b1};
  };

  const uint64_t margin = 512ull << 20;
  const uint64_t usable0 = (gpu0_free_bytes > margin) ? (gpu0_free_bytes - margin) : gpu0_free_bytes;
  const uint64_t usable1 = (gpu1_free_bytes > margin) ? (gpu1_free_bytes - margin) : gpu1_free_bytes;

  Tp2SplitDecision dec{};
  if (!user_split.empty()) {
    if (user_split.size() != 2) {
      vx::fail("TP2: --tensor-split expects exactly 2 weights for 2 GPUs (got {})", user_split.size());
    }
    const double w0 = static_cast<double>(user_split[0]);
    const double w1 = static_cast<double>(user_split[1]);
    if (w0 <= 0.0 || w1 <= 0.0 || !std::isfinite(w0) || !std::isfinite(w1)) {
      vx::fail("TP2: --tensor-split weights must be positive finite numbers");
    }
    const double r0 = std::clamp(w0 / (w0 + w1), 0.10, 0.90);
    const auto [e0, e1] = estimate_pair(r0);
    dec.ratio0 = static_cast<float>(r0);
    dec.est_gpu0_bytes = e0;
    dec.est_gpu1_bytes = e1;
    dec.fits_both_gpus = (gpu0_free_bytes == 0 || e0 <= usable0) && (gpu1_free_bytes == 0 || e1 <= usable1);
    return dec;
  }

  const double r_vram = (gpu0_free_bytes + gpu1_free_bytes > 0)
                            ? (static_cast<double>(gpu0_free_bytes) /
                               static_cast<double>(gpu0_free_bytes + gpu1_free_bytes))
                            : 0.5;
  const double r_bw = (gpu0_bw_gbs > 0.0 && gpu1_bw_gbs > 0.0)
                          ? (gpu0_bw_gbs / (gpu0_bw_gbs + gpu1_bw_gbs))
                          : r_vram;
  const double target_r = (std::abs(r_bw - 0.5) <= 0.05 && std::abs(r_vram - 0.5) <= 0.05) ? 0.5 : std::clamp(r_bw, 0.15, 0.85);

  if (gpu0_free_bytes == 0 || gpu1_free_bytes == 0) {
    const auto [e0, e1] = estimate_pair(target_r);
    dec.ratio0 = static_cast<float>(target_r);
    dec.est_gpu0_bytes = e0;
    dec.est_gpu1_bytes = e1;
    dec.fits_both_gpus = true;
    return dec;
  }

  // Search fine grid in `[0.15, 0.85]` for the ratio closest to `target_r` (BW-optimal) that fits BOTH GPUs
  // (including weights + KV cache + workspace + extra reserves!). If none fits both, minimize peak utilization ratio.
  bool found_feasible = false;
  double best_feas_r = target_r;
  double best_feas_dist = 1e9;
  uint64_t best_feas_e0 = 0, best_feas_e1 = 0;

  double best_fallback_r = std::clamp(r_vram, 0.15, 0.85);
  double best_fallback_peak = 1e9;
  uint64_t best_fb_e0 = 0, best_fb_e1 = 0;

  for (int pct = 15; pct <= 85; ++pct) {
    const double cand = static_cast<double>(pct) / 100.0;
    const auto [e0, e1] = estimate_pair(cand);
    const bool ok = (e0 <= usable0) && (e1 <= usable1);
    if (ok) {
      const double dist = std::abs(cand - target_r);
      if (!found_feasible || dist < best_feas_dist) {
        found_feasible = true;
        best_feas_dist = dist;
        best_feas_r = cand;
        best_feas_e0 = e0;
        best_feas_e1 = e1;
      }
    }
    const double u0 = usable0 > 0 ? (static_cast<double>(e0) / static_cast<double>(usable0)) : 1e6;
    const double u1 = usable1 > 0 ? (static_cast<double>(e1) / static_cast<double>(usable1)) : 1e6;
    const double pk = std::max(u0, u1);
    if (pk < best_fallback_peak) {
      best_fallback_peak = pk;
      best_fallback_r = cand;
      best_fb_e0 = e0;
      best_fb_e1 = e1;
    }
  }

  if (found_feasible) {
    dec.ratio0 = static_cast<float>(best_feas_r);
    dec.est_gpu0_bytes = best_feas_e0;
    dec.est_gpu1_bytes = best_feas_e1;
    dec.fits_both_gpus = true;
  } else {
    dec.ratio0 = static_cast<float>(best_fallback_r);
    dec.est_gpu0_bytes = best_fb_e0;
    dec.est_gpu1_bytes = best_fb_e1;
    dec.fits_both_gpus = false;
  }
  return dec;
}

std::string format_split_plan(const model::DenseModelSpec& m, const SplitPlan& p) {
  auto gib = [](uint64_t b) { return static_cast<double>(b) / 1073741824.0; };
  auto mib = [](uint64_t b) { return static_cast<double>(b) / 1048576.0; };

  std::string numa_str = "all";
  if (!p.hw.active_numa_nodes.empty()) {
    numa_str = "";
    for (size_t i = 0; i < p.hw.active_numa_nodes.size(); ++i) {
      if (i > 0) numa_str += ",";
      numa_str += std::to_string(p.hw.active_numa_nodes[i]);
    }
  }

  std::string out;
  out += std::format("================================================================================\n");
  out += std::format(" BlackwellXceed-Dense v0.4.0 (`bxd`) sm_120a / sm_121a Full-VRAM & Hybrid Plan\n");
  out += std::format("================================================================================\n");
  out += std::format(" Model          : {} ({}, {}, {:.2f}B params, {} layers)\n",
                     m.name, model::family_name(m.family), model::act_name(m.act),
                     m.total_params() / 1e9, m.n_layer);
  out += std::format(" Attention Topo : {} Local SWA + {} Global ({} K==V unified) | Tied Head: {}\n",
                     m.count_sliding_layers(), m.count_global_layers(), m.count_k_eq_v_layers(),
                     m.tied_lm_head ? "yes" : "no");
  const bool attn_nvfp4 = (m.attn_type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4));
  const bool ffn_nvfp4 = (m.ffn_type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4));
  const bool ffn_vtq = (m.ffn_type >= static_cast<uint32_t>(vx::GgmlType::VTQ_T2) &&
                        m.ffn_type <= static_cast<uint32_t>(vx::GgmlType::VTQ_T5));
  const bool attn_vtq = (m.attn_type >= static_cast<uint32_t>(vx::GgmlType::VTQ_T2) &&
                         m.attn_type <= static_cast<uint32_t>(vx::GgmlType::VTQ_T5));
  const bool ffn_fitq = (m.ffn_type >= static_cast<uint32_t>(vx::GgmlType::FITQ_T2) &&
                         m.ffn_type <= static_cast<uint32_t>(vx::GgmlType::FITQ_T5));
  const char* tier_tag = (attn_nvfp4 && ffn_nvfp4)
                             ? "NVFP4 (Pure Blackwell FP4)"
                             : ((attn_nvfp4 && ffn_vtq)
                                    ? "NVFP4+VTQ (Blackwell Consumer Hybrid)"
                                    : ((attn_vtq && ffn_vtq)
                                           ? "VTQ (100% VTQ 1.0)"
                                           : (ffn_fitq ? "Mixed/FITQ" : "Standard GGUF")));
  out += std::format(" Weight Recipe  : [{}] Attn={} | LocalFFN={} | GlobalFFN={} | Eff={:.2f} bpw ({:.2f} GiB)\n",
                     tier_tag, vx::ggml_type_name(m.attn_type), vx::ggml_type_name(m.ffn_type),
                     vx::ggml_type_name(m.global_ffn_type), m.effective_bpw(), gib(m.total_model_bytes()));
  out += std::format(" Target GPU     : {} | Usable {:.2f} / {:.2f} GiB ({})\n",
                     p.hw.gpu_name, gib(p.usable_vram_budget), gib(p.hw.vram_total_bytes),
                     p.hw.is_unified ? "Unified LPDDR5X" : (p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/GDDR"));
  out += std::format(" Bandwidths     : HBM/GDDR {:.1f} GB/s | PCIe H2D {:.2f} GB/s | NUMA[{}] INT8-AVX2 {:.1f} GB/s ({} cores)\n",
                     p.hw.gddr_bw_gbs, p.hw.pcie_h2d_bw_gbs, numa_str, p.hw.cpu_avx2_bw_gbs, p.hw.cpu_workers);
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" VRAM Allocation Ledger ({:.2f} / {:.2f} GiB used):\n",
                     gib(p.total_vram_used_bytes), gib(p.usable_vram_budget));
  const vx::KvMode disp_kv = p.opts.effective_kv_mode();
  const char* kv_label = (disp_kv == vx::KvMode::NvFp4Fwht) ? "NVFP4+FWHT"
                       : (disp_kv == vx::KvMode::NvFp4)     ? "NVFP4"
                       : (disp_kv == vx::KvMode::Int8)      ? "INT8"
                                                            : "FP16";
  out += std::format("   - {:<10} KV (ctx={}, c={}) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                     kv_label, p.opts.max_context, std::max(1, p.opts.parallel_slots), mib(p.kv_cache_vram_bytes),
                     gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                     gib(p.naive_kv_cache_bytes));
  out += std::format("   - Workspace + PingPong   : {:6.1f} MiB  (Exact 2-layer DMA ring: {:.1f} MiB)\n",
                     mib(p.workspace_vram_bytes), mib(p.dma_pingpong_vram_bytes));
  out += std::format("   - VRAM Drafter (M={:2d})    : {:6.1f} MiB\n",
                     p.opts.spec_window_m, mib(p.drafter_vram_bytes));
  out += std::format("   - Pinned Head + Norms    : {:6.2f} GiB\n", gib(p.pinned_head_vram_bytes));
  out += std::format("   - Pinned Attention       : {:6.2f} GiB  ({}/{} layers 100% in VRAM)\n",
                     gib(p.pinned_attn_vram_bytes), p.attn_layers_in_vram, m.n_layer);
  out += std::format("   - Static VRAM FFN        : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks)\n",
                     gib(p.static_ffn_vram_bytes), p.ffn_vram_ratio * 100.0);
  if (p.vram_cpu_gate_router_bytes > 0) {
    out += std::format("   - VRAM GeGLU Gate Router : {:6.2f} GiB  (Routes CPU FFN -> skips {:.0f}% cold channels!)\n",
                       gib(p.vram_cpu_gate_router_bytes), p.opts.cpu_geglu_skip_ratio * 100.0);
  }
  out += std::format(" Host Memory-Controller NUMA RAM Ledger:\n");
  out += std::format("   - Async PCIe DMA FFN     : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks -> Stream 1 H2D)\n",
                     gib(p.host_pinned_dma_bytes), p.ffn_dma_ratio * 100.0);
  out += std::format("   - Dual-NUMA INT8-AVX2    : {:6.2f} GiB  ({:5.1f}% of FFN -> Active read {:.2f} GiB/step!)\n",
                     gib(p.host_avx2_ram_bytes), p.ffn_cpu_ratio * 100.0, gib(p.host_avx2_active_bytes));
  if (p.host_embd_ple_bytes > 0) {
    out += std::format("   - Host TokenEmbd / PLE   : {:6.2f} GiB  ({})\n",
                       gib(p.host_embd_ple_bytes),
                       p.hw.is_unified ? "O(1) row gather; counted in Unified RAM above" : "O(1) row gather");
  }
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" Roofline Timing & Throughput Projection:\n");
  out += std::format("   - Step Overlap           : GPU {:.1f} ms || PCIe DMA {:.1f} ms || CPU AVX2 {:.1f} ms (+Draft {:.1f} ms)\n",
                     p.est_gpu_compute_ms, p.est_pcie_dma_ms, p.est_cpu_avx2_ms, p.est_draft_ms);
  out += std::format("   - Pure AR Decode (M=1)   : {:6.1f} tok/s  ({:.1f} ms/tok)\n",
                     p.est_ar_tok_s, p.est_ar_step_ms);
  out += std::format("   - SpecDecode Prose       : {:6.1f} tok/s  (E[tau] = 4.5, M = {})\n",
                     p.est_spec_prose_tok_s, p.opts.spec_window_m);
  out += std::format("   - SpecDecode Code/JSON   : {:6.1f} tok/s  (E[tau] = 8.5, M = {})\n",
                     p.est_spec_code_tok_s, p.opts.spec_window_m);
  out += std::format("   - Pure Prefill (4K)      : {:6.0f} tok/s  ({})\n",
                     p.est_prefill_tok_s,
                     (p.hw.cc_major >= 12)
                         ? ((p.hw.cc_minor == 1) ? "Blackwell sm_121a (DGX Spark) NVFP4 / FP16 Tensor Core"
                                                 : "Blackwell sm_120a NVFP4 W4A4 / MXFP8 / FP16 Tensor Core")
                         : ((p.hw.cc_major == 7) ? "Volta sm_70 FP16 WMMA Tensor Core"
                                                 : "Double-Buffered H2D + Tensor Core"));
  out += std::format("================================================================================\n");
  return out;
}

}  // namespace axd::plan
