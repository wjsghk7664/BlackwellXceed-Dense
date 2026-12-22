#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cli/bundle_hub.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "core/json.h"
#include "core/kv_mode.h"
#include "engine/kv_page_pool.h"
#include "gguf/gguf.h"
#include "gguf/gguf_writer.h"
#include "model/dense_model.h"
#include "model/lora.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "server/openai_server.h"
#include "tokenizer/tokenizer.h"

#if defined(_WIN32)
#include <io.h>
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

#if defined(AXD_HAVE_CUDA)
#include "cli/axd_kcheck.h"
#include "engine/hybrid_engine.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq_encoder_sm70.h"
#include "spec/json_grammar.h"
#include "spec/speculative.h"
#include "vision/vision_encoder.h"
#endif

namespace {

uint32_t parse_type_name(std::string_view s) {
  if (s == "FITQ_T2" || s == "T2" || s == "2.2") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2);
  if (s == "FITQ_T2P5" || s == "T2P5" || s == "2.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2P5);
  if (s == "FITQ_T3" || s == "T3" || s == "3.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  if (s == "FITQ_T3P5" || s == "T3P5" || s == "3.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  if (s == "FITQ_T4" || s == "T4" || s == "4.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  if (s == "FITQ_T5" || s == "T5" || s == "5.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
  if (s == "VTQ_T2") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2);
  if (s == "VTQ_T2P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2P5);
  if (s == "VTQ_T3") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  if (s == "VTQ_T3P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5);
  if (s == "VTQ_T4") return static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
  if (s == "VTQ_T5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T5);
  if (s == "NVFP4" || s == "GGML_NVFP4") return static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
  if (s == "MXFP4") return static_cast<uint32_t>(vx::GgmlType::MXFP4);
  if (s == "MXFP8") return static_cast<uint32_t>(vx::GgmlType::MXFP8);
  if (s == "Q4_0") return static_cast<uint32_t>(vx::GgmlType::Q4_0);
  if (s == "Q4_1") return static_cast<uint32_t>(vx::GgmlType::Q4_1);
  if (s == "Q5_0") return static_cast<uint32_t>(vx::GgmlType::Q5_0);
  if (s == "Q5_1") return static_cast<uint32_t>(vx::GgmlType::Q5_1);
  if (s == "Q8_0") return static_cast<uint32_t>(vx::GgmlType::Q8_0);
  if (s == "Q2_K") return static_cast<uint32_t>(vx::GgmlType::Q2_K);
  if (s == "Q3_K") return static_cast<uint32_t>(vx::GgmlType::Q3_K);
  if (s == "Q4_K") return static_cast<uint32_t>(vx::GgmlType::Q4_K);
  if (s == "Q5_K") return static_cast<uint32_t>(vx::GgmlType::Q5_K);
  if (s == "Q6_K") return static_cast<uint32_t>(vx::GgmlType::Q6_K);
  if (s == "Q8_K") return static_cast<uint32_t>(vx::GgmlType::Q8_K);
  if (s == "IQ4_NL") return static_cast<uint32_t>(vx::GgmlType::IQ4_NL);
  if (s == "IQ4_XS") return static_cast<uint32_t>(vx::GgmlType::IQ4_XS);
  if (s == "IQ3_S") return static_cast<uint32_t>(vx::GgmlType::IQ3_S);
  if (s == "IQ3_XXS") return static_cast<uint32_t>(vx::GgmlType::IQ3_XXS);
  if (s == "IQ2_S") return static_cast<uint32_t>(vx::GgmlType::IQ2_S);
  if (s == "IQ2_XS") return static_cast<uint32_t>(vx::GgmlType::IQ2_XS);
  if (s == "IQ2_XXS") return static_cast<uint32_t>(vx::GgmlType::IQ2_XXS);
  if (s == "F16") return static_cast<uint32_t>(vx::GgmlType::F16);
  if (s == "BF16") return static_cast<uint32_t>(vx::GgmlType::BF16);
  if (s == "F32") return static_cast<uint32_t>(vx::GgmlType::F32);
  vx::fail("Unknown quantization type '{}' (expected NVFP4, MXFP4, MXFP8, VTQ_T2..T5, FITQ_T2..T5, Q2_K..Q8_K, IQ2..IQ4, Q4_0..Q8_0, F16, BF16, F32)", s);
}

const char* getenv_bxd_vxd(const char* bxd_name, const char* vxd_name) {
  if (const char* v = std::getenv(bxd_name); v && *v) return v;
  if (const char* v = std::getenv(vxd_name); v && *v) return v;
  return nullptr;
}

struct ConcurrencyCliSpec {
  int slots = 1;
  bool is_auto = false;
  bool unlocked = false;
  bool explicit_set = false;

  int max_limit() const noexcept {
    return unlocked ? axd::engine::kMaxBatchedSlots : 64;
  }
};

void parse_concurrency_value(std::string_view raw, ConcurrencyCliSpec& out, const char* src_name) {
  while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) raw.remove_prefix(1);
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) raw.remove_suffix(1);
  if (raw.empty()) vx::fail("{}: empty concurrency value", src_name);
  std::string lower(raw);
  for (char& ch : lower) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  if (lower == "auto") {
    out.is_auto = true;
    out.explicit_set = true;
    out.slots = 1;
    return;
  }
  size_t parsed = 0;
  int v = 0;
  try {
    v = std::stoi(lower, &parsed);
  } catch (const std::exception&) {
    vx::fail("{}: invalid concurrency '{}' (expected integer or 'auto')", src_name, raw);
  }
  if (parsed != lower.size()) {
    vx::fail("{}: invalid concurrency '{}' (expected integer or 'auto')", src_name, raw);
  }
  out.is_auto = false;
  out.explicit_set = true;
  out.slots = v;
}

void init_concurrency_from_env(ConcurrencyCliSpec& out, int default_slots) {
  out.slots = default_slots;
  out.is_auto = false;
  out.explicit_set = false;
  const char* u = getenv_bxd_vxd("BXD_UNLOCK_CONCURRENCY", "VXD_UNLOCK_CONCURRENCY");
  out.unlocked = (u && std::atoi(u) != 0);
  if (const char* env_ms = getenv_bxd_vxd("BXD_MAX_SLOTS", "VXD_MAX_SLOTS"); env_ms && env_ms[0] != '\0') {
    parse_concurrency_value(env_ms, out, "BXD_MAX_SLOTS");
  }
}

void validate_concurrency_spec(const ConcurrencyCliSpec& spec, const char* cmd_name) {
  const int limit = spec.max_limit();
  if (!spec.is_auto && spec.explicit_set && (spec.slots < 1 || spec.slots > limit)) {
    vx::fail("{}: --parallel {} out of range [1, {}]{}", cmd_name, spec.slots, limit,
             spec.unlocked ? "" : " (pass --unlock-concurrency or BXD_UNLOCK_CONCURRENCY=1 for up to 128)");
  }
  if (!spec.is_auto && !spec.explicit_set && (spec.slots < 0 || spec.slots > limit)) {
    vx::fail("{}: --parallel {} out of range [1, {}]{}", cmd_name, spec.slots, limit,
             spec.unlocked ? "" : " (pass --unlock-concurrency or BXD_UNLOCK_CONCURRENCY=1 for up to 128)");
  }
}

#if defined(AXD_HAVE_CUDA)
std::vector<int> parse_devices_csv(std::string_view csv) {
  std::vector<int> devs;
  size_t pos = 0;
  while (pos <= csv.size()) {
    const size_t comma = csv.find(',', pos);
    std::string_view tok = (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
    while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
    while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
    if (tok.empty()) vx::fail("--devices: empty device index in '{}'", csv);
    const int d = std::stoi(std::string(tok));
    if (d < 0) vx::fail("--devices: invalid negative device index {} in '{}'", d, csv);
    devs.push_back(d);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  if (devs.empty()) vx::fail("--devices: expected at least 1 GPU index");
  return devs;
}

vx::KvMode resolve_cli_kv_mode(bool explicit_kv, vx::KvMode flag_mode, bool kv_q8) {
  if (explicit_kv) return flag_mode;
  return vx::resolve_bxd_env_kv_mode(kv_q8 ? vx::KvMode::Int8 : vx::KvMode::F16);
}
struct PromptItem {
  std::string text;
  std::string json_schema;
};

struct LoadedPrompt {
  std::string label;
  std::string text;
  std::string json_schema;
  std::vector<PromptItem> batch_items;
};

// Reads a prompt (or multi-item c16 batch + optional `"json_schema"`) from a sparkDash JSON file or plain UTF-8 text file.
LoadedPrompt load_prompt_case(const std::string& path) {
  std::ifstream in(vx::platform::utf8_path(path), std::ios::binary);
  if (!in) vx::fail("Cannot open prompt file '{}'", path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  LoadedPrompt lp;
  const std::filesystem::path fsp = vx::platform::utf8_path(path);
  const std::string parent = fsp.has_parent_path() ? vx::platform::path_to_utf8(fsp.parent_path().filename()) : "";
  const std::string fname = vx::platform::path_to_utf8(fsp.filename());
  lp.label = parent.empty() ? fname : (parent + "/" + fname);

  if (!path.ends_with(".json")) {
    lp.text = raw;
    lp.batch_items.push_back(PromptItem{raw, ""});
    return lp;
  }

  const auto root = axd::server::JsonValue::parse(raw);
  if (!root.is_object()) vx::fail("Prompt JSON '{}' root must be an object", path);
  std::string root_schema;
  if (const auto* js_root = root.find("json_schema"); js_root && js_root->is_object()) {
    root_schema = js_root->dump();
  }

  if (const auto* items = root.find("items"); items && items->is_array() && !items->arr.empty()) {
    for (const auto& entry : items->arr) {
      if (!entry.is_object()) continue;
      const auto* pv = entry.find("p");
      if (!pv || !pv->is_string()) pv = entry.find("prompt");
      if (!pv || !pv->is_string()) continue;
      std::string item_sch = root_schema;
      if (const auto* js = entry.find("json_schema"); js && js->is_object()) {
        item_sch = js->dump();
      }
      lp.batch_items.push_back(PromptItem{pv->str, std::move(item_sch)});
    }
  }
  if (lp.batch_items.empty()) {
    const auto* pval = root.find("p");
    if (!pval || !pval->is_string()) pval = root.find("prompt");
    if (!pval || !pval->is_string()) vx::fail("Prompt JSON '{}' has no string \"p\" field", path);
    lp.batch_items.push_back(PromptItem{pval->str, root_schema});
  }
  lp.text = lp.batch_items[0].text;
  lp.json_schema = lp.batch_items[0].json_schema;
  return lp;
}

axd::plan::HardwareEnvelope build_effective_hw_envelope(const vx::probe::Result& pr,
                                                        const std::vector<int>& devices,
                                                        bool pipeline_parallel,
                                                        const std::vector<float>& tensor_split = {}) {
  const int d0 = devices.empty() ? 0 : devices[0];
  auto hw = axd::plan::envelope_from_probe(pr, d0);
  if (devices.size() <= 1) return hw;

  if (!tensor_split.empty() && tensor_split.size() != devices.size()) {
    vx::fail("--tensor-split count ({}) must match --devices count ({})",
             tensor_split.size(), devices.size());
  }
  std::vector<int> uniq;
  for (int d : devices) {
    if (std::find(uniq.begin(), uniq.end(), d) == uniq.end()) uniq.push_back(d);
  }
  // If `--devices 0,0` is used on a single GPU for TP=2/PP=2 lockstep parity testing, keep single-GPU physical budget!
  if (uniq.size() <= 1) return hw;

  if (!pipeline_parallel && devices.size() == 2) {
    const auto hw1 = axd::plan::envelope_from_probe(pr, devices[1]);
    double r0 = 0.5;
    if (tensor_split.size() == 2 && tensor_split[0] > 0.0f && tensor_split[1] > 0.0f) {
      r0 = std::clamp(static_cast<double>(tensor_split[0]) /
                          (static_cast<double>(tensor_split[0]) + static_cast<double>(tensor_split[1])),
                      0.10, 0.90);
    } else {
      const double bw0 = hw.gddr_bw_gbs > 0.0 ? hw.gddr_bw_gbs : static_cast<double>(hw.vram_total_bytes);
      const double bw1 = hw1.gddr_bw_gbs > 0.0 ? hw1.gddr_bw_gbs : static_cast<double>(hw1.vram_total_bytes);
      const double r_bw = (bw0 + bw1 > 0.0) ? (bw0 / (bw0 + bw1)) : 0.5;
      const double r_vr = (hw.vram_free_bytes + hw1.vram_free_bytes > 0)
                              ? (static_cast<double>(hw.vram_free_bytes) /
                                 static_cast<double>(hw.vram_free_bytes + hw1.vram_free_bytes))
                              : 0.5;
      if (std::abs(r_bw - 0.5) <= 0.05 && std::abs(r_vr - 0.5) <= 0.05) r0 = 0.5;
      else r0 = std::clamp(r_vr, 0.15, 0.85);  // Use VRAM-balanced envelope ceiling for planning capacity
    }
    const double r1 = 1.0 - r0;
    const uint64_t tp_overhead = 192ull << 20;
    const uint64_t usable0 = (hw.vram_free_bytes > tp_overhead) ? (hw.vram_free_bytes - tp_overhead) : hw.vram_free_bytes;
    const uint64_t usable1 = (hw1.vram_free_bytes > tp_overhead) ? (hw1.vram_free_bytes - tp_overhead) : hw1.vram_free_bytes;
    const double cap_free0 = static_cast<double>(usable0) / r0;
    const double cap_free1 = static_cast<double>(usable1) / r1;
    const double cap_tot0 = static_cast<double>(hw.vram_total_bytes) / r0;
    const double cap_tot1 = static_cast<double>(hw1.vram_total_bytes) / r1;
    hw.vram_free_bytes = static_cast<uint64_t>(std::min(cap_free0, cap_free1));
    hw.vram_total_bytes = static_cast<uint64_t>(std::min(cap_tot0, cap_tot1));
    hw.gddr_bw_gbs = hw.gddr_bw_gbs + hw1.gddr_bw_gbs;
    if (std::abs(r0 - 0.5) > 0.01) {
      hw.gpu_name += " [TP=2 " + std::to_string(static_cast<int>(std::lround(r0 * 100.0))) + ":" +
                     std::to_string(static_cast<int>(std::lround(r1 * 100.0))) + "]";
    } else {
      hw.gpu_name += " [TP=2]";
    }
  } else if (pipeline_parallel) {
    uint64_t sum_free = 0;
    uint64_t sum_tot = 0;
    for (int ud : uniq) {
      const auto hwi = axd::plan::envelope_from_probe(pr, ud);
      sum_free += hwi.vram_free_bytes;
      sum_tot += hwi.vram_total_bytes;
    }
    if (!tensor_split.empty()) {
      double wsum = 0.0;
      for (float w : tensor_split) wsum += static_cast<double>(w);
      if (wsum > 0.0) {
        double min_cap_free = static_cast<double>(sum_free);
        double min_cap_tot = static_cast<double>(sum_tot);
        for (size_t i = 0; i < devices.size(); ++i) {
          const double ri = static_cast<double>(tensor_split[i]) / wsum;
          if (ri <= 0.0) continue;
          const auto hwi = axd::plan::envelope_from_probe(pr, devices[i]);
          min_cap_free = std::min(min_cap_free, static_cast<double>(hwi.vram_free_bytes) / ri);
          min_cap_tot = std::min(min_cap_tot, static_cast<double>(hwi.vram_total_bytes) / ri);
        }
        sum_free = static_cast<uint64_t>(min_cap_free);
        sum_tot = static_cast<uint64_t>(min_cap_tot);
      }
    }
    hw.vram_free_bytes = sum_free;
    hw.vram_total_bytes = sum_tot;
    hw.gpu_name += " [PP=" + std::to_string(devices.size()) + "]";
  }
  return hw;
}

axd::plan::Tp2SplitDecision refine_tp2_hw_and_split(const vx::probe::Result& pr,
                                                    const std::vector<int>& devices,
                                                    bool pipeline_parallel,
                                                    const axd::model::DenseModelSpec& mspec,
                                                    int max_ctx,
                                                    vx::KvMode kv_mode,
                                                    int parallel_slots,
                                                    uint64_t gpu0_extra_reserve,
                                                    const std::vector<float>& user_split,
                                                    axd::plan::HardwareEnvelope& hw_io,
                                                    std::vector<float>& effective_split_out) {
  effective_split_out = user_split;
  axd::plan::Tp2SplitDecision dec{};
  dec.fits_both_gpus = true;
  if (pipeline_parallel || devices.size() != 2 || devices[0] == devices[1]) return dec;
  const auto hw0 = axd::plan::envelope_from_probe(pr, devices[0]);
  const auto hw1 = axd::plan::envelope_from_probe(pr, devices[1]);
  dec = axd::plan::resolve_tp2_asymmetric_split(
      mspec, max_ctx, kv_mode, parallel_slots,
      hw0.vram_free_bytes, hw0.gddr_bw_gbs,
      hw1.vram_free_bytes, hw1.gddr_bw_gbs,
      user_split, gpu0_extra_reserve, 0);
  effective_split_out = {dec.ratio0, 1.0f - dec.ratio0};
  hw_io = build_effective_hw_envelope(pr, devices, false, effective_split_out);
  return dec;
}

bool tp2_candidate_fits_both_gpus(const vx::probe::Result& pr,
                                  const std::vector<int>& devices,
                                  bool pipeline_parallel,
                                  const axd::model::DenseModelSpec& mspec,
                                  int cand_ctx,
                                  vx::KvMode kv_mode,
                                  int cand_slots,
                                  uint64_t gpu0_extra_reserve,
                                  const std::vector<float>& user_split) {
  if (pipeline_parallel || devices.size() != 2 || devices[0] == devices[1]) return true;
  const auto hw0 = axd::plan::envelope_from_probe(pr, devices[0]);
  const auto hw1 = axd::plan::envelope_from_probe(pr, devices[1]);
  const auto dec = axd::plan::resolve_tp2_asymmetric_split(
      mspec, cand_ctx, kv_mode, cand_slots,
      hw0.vram_free_bytes, hw0.gddr_bw_gbs,
      hw1.vram_free_bytes, hw1.gddr_bw_gbs,
      user_split, gpu0_extra_reserve, 0);
  return dec.fits_both_gpus;
}

void validate_tp2_fit_or_fail(const vx::probe::Result& pr,
                              const std::vector<int>& devices,
                              bool pipeline_parallel,
                              const axd::plan::Tp2SplitDecision& dec,
                              int max_ctx,
                              int parallel_slots,
                              vx::KvMode kv_mode) {
  if (pipeline_parallel || devices.size() != 2 || devices[0] == devices[1]) return;
  if (dec.fits_both_gpus) return;
  const auto hw0 = axd::plan::envelope_from_probe(pr, devices[0]);
  const auto hw1 = axd::plan::envelope_from_probe(pr, devices[1]);
  const double g = 1073741824.0;
  vx::fail("TP2: configuration (ctx={}, slots={}, kv={}, split={:.0f}:{:.0f}) exceeds per-GPU free VRAM "
           "(GPU{}: est {:.2f} GiB / free {:.2f} GiB, GPU{}: est {:.2f} GiB / free {:.2f} GiB); "
           "try --kv-nvfp4, smaller --ctx, --tensor-split auto, or --pp",
           max_ctx, parallel_slots, vx::kv_mode_name(kv_mode),
           dec.ratio0 * 100.0f, (1.0f - dec.ratio0) * 100.0f,
           devices[0], static_cast<double>(dec.est_gpu0_bytes) / g, static_cast<double>(hw0.vram_free_bytes) / g,
           devices[1], static_cast<double>(dec.est_gpu1_bytes) / g, static_cast<double>(hw1.vram_free_bytes) / g);
}

axd::cli::DiscoveredBundle resolve_cli_model_input(std::string& model_arg,
                                                   std::string& drafter_arg,
                                                   bool explicit_drafter,
                                                   bool no_drafter,
                                                   std::string& mmproj_path,
                                                   bool explicit_mmproj,
                                                   bool no_vision,
                                                   uint64_t avail_vram_bytes) {
  axd::cli::DiscoveredBundle b;
  if (model_arg.empty()) return b;
  const std::filesystem::path lp = vx::platform::utf8_path(model_arg);
  std::error_code ec;
  if (std::filesystem::exists(lp, ec)) {
    b = axd::cli::discover_model_bundle(
        lp, avail_vram_bytes, "", /*auto_drafter=*/(!no_drafter && !explicit_drafter),
        /*auto_vision=*/(!no_vision && !explicit_mmproj));
  } else {
    const auto spec = axd::cli::parse_hf_spec(model_arg, /*allow_bare=*/true);
    if (spec.valid) {
      axd::cli::PullOptions popts;
      b = axd::cli::pull_hf_model(spec, popts);
      if (no_drafter) b.drafter_path.clear();
      if (no_vision) b.mmproj_path.clear();
    } else {
      vx::fail("Model path '{}' does not exist and is not a valid HuggingFace repo spec (use local path, directory, or hf:org/repo)",
               model_arg);
    }
  }

  model_arg = vx::platform::path_to_utf8(b.main_path);
  if (no_drafter) {
    drafter_arg = "none";
  } else if (!explicit_drafter && !b.drafter_path.empty()) {
    drafter_arg = vx::platform::path_to_utf8(b.drafter_path);
  }
  if (no_vision) {
    mmproj_path.clear();
  } else if (!explicit_mmproj && !b.mmproj_path.empty()) {
    mmproj_path = vx::platform::path_to_utf8(b.mmproj_path);
  }
  std::printf("[BUNDLE] id='%s' | main=%s (%.2f GiB)%s%s\n",
              b.id.c_str(),
              vx::platform::path_to_utf8(b.main_path.filename()).c_str(),
              static_cast<double>(b.main_bytes) / (1024.0 * 1024.0 * 1024.0),
              (!no_drafter && !drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none")
                  ? (" | drafter=" + vx::platform::path_to_utf8(vx::platform::utf8_path(drafter_arg).filename())).c_str()
                  : "",
              (!no_vision && !mmproj_path.empty())
                  ? (" | vision=" + vx::platform::path_to_utf8(vx::platform::utf8_path(mmproj_path).filename())).c_str()
                  : "");
  return b;
}

void fail_unknown_flag(const char* cmd, std::string_view flag, const std::vector<std::string_view>& known) {
  const std::string sug = axd::cli::suggest_closest_flag(flag, known);
  if (!sug.empty()) {
    vx::fail("{}: unknown argument '{}' (did you mean '{}'?)", cmd, flag, sug);
  }
  vx::fail("{}: unknown argument '{}' (run `{} --help`)", cmd, flag, cmd);
}

axd::plan::SplitPlan build_companion_drafter_plan(const axd::model::DenseModelSpec& draft_spec,
                                                  const axd::plan::HardwareEnvelope& hw,
                                                  const axd::plan::SplitPlan& target_plan,
                                                  int max_ctx,
                                                  bool kv_q8,
                                                  uint64_t vram_margin_bytes) {
  // Target's `total_vram_used_bytes` already includes `drafter_vram_bytes` (reserved for the companion!)
  // and `vision_vram_bytes` (inside `workspace_vram_bytes`). Subtract ONLY target's own allocation so we
  // never double-deduct the companion's reserved VRAM!
  const uint64_t target_only_used =
      (target_plan.total_vram_used_bytes > target_plan.drafter_vram_bytes)
          ? (target_plan.total_vram_used_bytes - target_plan.drafter_vram_bytes)
          : 0ull;
  axd::plan::HardwareEnvelope dhw = hw;
  dhw.vram_free_bytes = (hw.vram_free_bytes > target_only_used)
                            ? (hw.vram_free_bytes - target_only_used)
                            : (512ull << 20);
  axd::plan::PlanOptions dpopts;
  dpopts.max_context = max_ctx;
  dpopts.spec_window_m = 1;
  dpopts.kv_fp8_or_q8 = kv_q8;
  dpopts.drafter_vram_bytes = 0;
  dpopts.wddm_margin_bytes = vram_margin_bytes;
  return axd::plan::build_split_plan(draft_spec, dhw, dpopts);
}
#endif

void print_usage() {
  std::printf(
      "BlackwellXceed-Dense (`bxd` v0.4.0) - Blackwell sm_120a (RTX 50xx/PRO 6000) & sm_121a (DGX Spark GB10) Universal Dense LLM Engine\n"
      "\n"
      "Quick Start:\n"
      "  bxd pull hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ\n"
      "  bxd serve ./my_model_dir                    (auto-discovers GGUF + DFlash + Vision + --ctx auto)\n"
      "  bxd serve --models-dir ./models             (Router Mode: on-demand multi-model swap)\n"
      "  bxd chat  ./my_model_dir                    (interactive terminal REPL with CJK IME & Ctrl+C cancel)\n"
      "\n"
      "Commands:\n"
      "  bxd --version | -v | version                Show version and build architecture ID.\n"
      "  bxd pull <hf:org/repo[:filter]> [--no-verify] [--cache-dir <dir>]\n"
      "      Download & SHA-256 verify a HuggingFace GGUF bundle (model + DFlash + Vision) into local cache.\n"
      "  bxd list [--models-dir <dir>] [--cache-dir <dir>]\n"
      "      List all locally cached and discovered runnable model bundles.\n"
      "  bxd rm <name|org/repo> [--cache-dir <dir>]  Remove a cached model bundle.\n"
      "  bxd probe                                   Measure GPU, VRAM BW, PCIe H2D/D2H BW, and Host RAM BW.\n"
      "  bxd plan [<model.gguf|dir> | --model <path> | --preset <slug>] [--card live|rtx5080-16g-win|...]\n"
      "           [--ctx auto|32768] [--parallel auto|1..64] [--kv-mode int8|f16|nvfp4|nvfp4_fwht]\n"
      "      Compute exact Full-VRAM or 3-Way Hybrid + Paged/NVFP4 KV + DFlash split & roofline tok/s.\n"
      "  bxd kcheck [--device 0]                     Run Blackwell kernel & SpecTree verification suite.\n"
      "  bxd vision-check --mmproj <vision.gguf> --image <img_or_url> [--device 0]\n"
      "  bxd speedbench [--preset muse-glimmer-30b] [--steps 16] [--device 0]\n"
      "  bxd quantize <in.gguf> <out.gguf> [--attn-type VTQ_T4] [--ffn-type VTQ_T3P5] [--split-max-size 20G]\n"
      "  bxd run [<model|dir|hf:...>] [--drafter <path|suffix|none>] [--no-drafter] [--mmproj <path>] [--no-vision]\n"
      "          [--prompt \"...\" | --prompt-file <sparkdash.json>] [--ctx auto|8192] [--parallel auto|1..64]\n"
      "          [--devices 0,1] [--tensor-split auto|75,25] [--pp] [--kv-nvfp4] [--reps 1]\n"
      "  bxd chat [<model|dir|hf:...>] [--no-drafter] [--no-vision] [--system \"...\"] [--ctx auto|32768]\n"
      "           [--devices 0,1] [--tensor-split auto|75,25] [--pp] [--kv-nvfp4]\n"
      "  bxd serve [<model|dir|hf:...>] [--alias <id>] [--config <file.toml|.json>] [--models-dir <dir>]\n"
      "            [--host 127.0.0.1] [--port 8080] [--api-key <key>] [--cors-origin <origin>]\n"
      "            [--ctx auto|32768] [--parallel auto|1..64] [--unlock-concurrency] [--paged-kv]\n"
      "            [--devices 0,1] [--tensor-split auto|75,25] [--pp] [--no-drafter] [--no-vision]\n"
      "      Start multi-protocol local server: OpenAI (/v1/chat/completions, /v1/responses, /v1/completions,\n"
      "      /v1/embeddings), Anthropic (/v1/messages for Claude Code), Ollama (/api/chat, /api/tags),\n"
      "      Router Mode (/v1/models/load|unload), Telemetry (/health, /props, /slots, /metrics), and KO/EN WebUI.\n"
      "\n"
      "Run `bxd <command> --help` for detailed per-command flags and environment variables.\n");
}

int cmd_pull(int argc, char** argv) {
  std::string target;
  axd::cli::PullOptions popts;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: bxd pull <hf:org/repo[:filter]> [--no-verify] [--quiet] [--cache-dir <dir>]\n"
                  "Environment: HF_TOKEN (private repos), BXD_CACHE_DIR (override cache root)\n");
      return 0;
    }
    if (a == "--no-verify") popts.verify_sha256 = false;
    else if (a == "--quiet" || a == "-q") popts.quiet = true;
    else if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      popts.cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-' && target.empty()) {
      target = std::string(a);
    } else {
      vx::fail("bxd pull: unknown argument '{}'", a);
    }
  }
  if (target.empty()) vx::fail("bxd pull: specify a HuggingFace repo (e.g. `bxd pull hf:org/repo`)");
  const auto spec = axd::cli::parse_hf_spec(target, /*allow_bare=*/true);
  if (!spec.valid) vx::fail("bxd pull: invalid HuggingFace repo spec '{}'", target);
  const auto b = axd::cli::pull_hf_model(spec, popts);
  std::printf("[PULL] Ready: %s\n", vx::platform::path_to_utf8(b.main_path).c_str());
  if (!b.drafter_path.empty()) {
    std::printf("       DFlash : %s\n", vx::platform::path_to_utf8(b.drafter_path).c_str());
  }
  if (!b.mmproj_path.empty()) {
    std::printf("       Vision : %s\n", vx::platform::path_to_utf8(b.mmproj_path).c_str());
  }
  std::printf("       Run with: bxd serve %s\n", vx::platform::path_to_utf8(b.main_path.parent_path()).c_str());
  return 0;
}

int cmd_list(int argc, char** argv) {
  std::vector<std::filesystem::path> dirs;
  std::filesystem::path cache_dir;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: bxd list [--models-dir <dir>] [--cache-dir <dir>]\n");
      return 0;
    }
    if (a == "--models-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --models-dir");
      dirs.push_back(vx::platform::utf8_path(argv[++i]));
    } else if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-') {
      dirs.push_back(vx::platform::utf8_path(a));
    } else {
      vx::fail("bxd list: unknown argument '{}'", a);
    }
  }
  if (dirs.empty()) {
    dirs.push_back(cache_dir.empty() ? axd::cli::default_bxd_cache_dir() : cache_dir);
  }
  const auto bundles = axd::cli::discover_all_models_in_dirs(dirs, 0);
  if (bundles.empty()) {
    std::printf("No models found in %s\n", vx::platform::path_to_utf8(dirs[0]).c_str());
    std::printf("Pull a model with: bxd pull hf:<org>/<repo>\n");
    return 0;
  }
  std::printf("%-36s  %-10s  %-8s  %-6s  %-6s  %s\n",
              "MODEL ID", "FAMILY", "SIZE", "DFLASH", "VISION", "PATH");
  for (const auto& b : bundles) {
    const double gib = static_cast<double>(b.main_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("%-36s  %-10s  %5.2f GB  %-6s  %-6s  %s\n",
                b.id.c_str(),
                b.family.empty() ? "-" : b.family.c_str(),
                gib,
                b.drafter_path.empty() ? "no" : "yes",
                b.mmproj_path.empty() ? "no" : "yes",
                vx::platform::path_to_utf8(b.main_path).c_str());
  }
  return 0;
}

int cmd_rm(int argc, char** argv) {
  std::string query;
  std::filesystem::path cache_dir;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: bxd rm <model_id|org/repo> [--cache-dir <dir>]\n");
      return 0;
    }
    if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-' && query.empty()) {
      query = std::string(a);
    } else {
      vx::fail("bxd rm: unknown argument '{}'", a);
    }
  }
  if (query.empty()) vx::fail("bxd rm: specify a cached model name (see `bxd list`)");
  if (!axd::cli::remove_cached_bundle(query, cache_dir)) {
    vx::fail("bxd rm: no cached bundle matched '{}'", query);
  }
  std::printf("[RM] Removed cached bundle '%s'\n", query.c_str());
  return 0;
}

int cmd_probe() {
  vx::probe::Options opts;
  auto res = vx::probe::probe_host(opts);
#if defined(AXD_HAVE_CUDA)
  vx::probe::probe_gpus(res, opts);
#else
  vx::probe::probe_gpus_driver_fallback(res, opts);
#endif
  vx::probe::print(res);
  return 0;
}

int cmd_plan(int argc, char** argv) {
  std::string model_path;
  std::string preset = "muse-glimmer-30b";
  std::string card = "live";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  uint32_t global_ffn_type = axd::model::LayerSpec::kTypeInherit;
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  axd::plan::PlanOptions popts;
  popts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // Official 5L DFlash-2 FITQ_T3P5 + Q8_0 Selector (~1.35 GiB)
  ConcurrencyCliSpec plan_conc;
  init_concurrency_from_env(plan_conc, 1);
  bool auto_ctx = false;

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf("Usage: bxd plan [<model.gguf|dir>] [--model <path>] [--preset <slug>] [--card live|rtx5080-16g-win|all-blackwell]\n"
                  "                [--ctx auto|32768] [--parallel auto|1..64] [--unlock-concurrency] [--spec-m 16]\n"
                  "                [--drafter-mib 1380] [--vram-margin-mb 640] [--kv-q8|--kv-f16|--kv-nvfp4|--kv-mode <m>]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--preset") preset = std::string(next());
    else if (a == "--card") card = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--ctx") popts.max_context = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    else if (a == "--spec-m") popts.spec_window_m = axd::cli::parse_int_flag(next(), "--spec-m", 1, 32);
    else if (a == "--drafter-mib") popts.drafter_vram_bytes = axd::cli::parse_u64_flag(next(), "--drafter-mib", 0, 1048576) * 1024ull * 1024ull;
    else if (a == "--vram-margin-mb") popts.wddm_margin_bytes = axd::cli::parse_u64_flag(next(), "--vram-margin-mb", 0, 1048576) * 1024ull * 1024ull;
    else if (a == "--geglu-skip") popts.cpu_geglu_skip_ratio = static_cast<double>(axd::cli::parse_float_flag(next(), "--geglu-skip", 0.0f, 0.99f));
    else if (a == "--parallel" || a == "--concurrency") {
      parse_concurrency_value(next(), plan_conc, "bxd plan --parallel");
    }
    else if (a == "--unlock-concurrency" || a == "--max-slots-unlock") plan_conc.unlocked = true;
    else if (a == "--kv-q8") popts.set_kv_mode(vx::KvMode::Int8);
    else if (a == "--kv-f16") popts.set_kv_mode(vx::KvMode::F16);
    else if (a == "--kv-nvfp4") popts.set_kv_mode(vx::KvMode::NvFp4Fwht);
    else if (a == "--kv-nvfp4-raw") popts.set_kv_mode(vx::KvMode::NvFp4);
    else if (a == "--kv-mode") popts.set_kv_mode(vx::parse_kv_mode_str(next()));
    else if (a == "--no-dma") popts.enable_pcie_dma_overlap = false;
    else if (a == "--no-cpu") popts.enable_cpu_avx2_overlap = false;
    else if (!a.empty() && a[0] != '-' && model_path.empty()) model_path = std::string(a);
    else {
      static const std::vector<std::string_view> kPlanFlags = {
          "--model", "--preset", "--card", "--attn-type", "--ffn-type", "--global-ffn-type",
          "--head-type", "--ctx", "--spec-m", "--drafter-mib", "--vram-margin-mb", "--geglu-skip",
          "--parallel", "--concurrency", "--unlock-concurrency", "--kv-q8", "--kv-f16", "--kv-nvfp4",
          "--kv-nvfp4-raw", "--kv-mode", "--no-dma", "--no-cpu", "--help"};
      const std::string sug = axd::cli::suggest_closest_flag(a, kPlanFlags);
      if (!sug.empty()) vx::fail("bxd plan: unknown argument '{}' (did you mean '{}'?)", a, sug);
      vx::fail("bxd plan: unknown argument '{}'", a);
    }
  }
  if (!auto_ctx && popts.max_context < 128) vx::fail("bxd plan: --ctx must be >= 128");
  if (popts.spec_window_m < 1 || popts.spec_window_m > 32) vx::fail("bxd plan: --spec-m must be in [1, 32]");
  validate_concurrency_spec(plan_conc, "bxd plan");
  popts.parallel_slots = plan_conc.slots;

  axd::model::DenseModelSpec mspec;
  if (!model_path.empty()) {
    const auto lp = vx::platform::utf8_path(model_path);
    std::error_code ec;
    if (std::filesystem::is_directory(lp, ec)) {
      const auto db = axd::cli::discover_model_bundle(lp, 0, "", true, true);
      model_path = vx::platform::path_to_utf8(db.main_path);
    }
    auto mf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path));
    mspec = axd::model::bind_dense_gguf(mf).spec;
  } else {
    mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  }

  std::vector<axd::plan::HardwareEnvelope> cards;
  if (card == "live") {
    vx::probe::Options o;
    auto pr = vx::probe::probe_host(o);
#if defined(AXD_HAVE_CUDA)
    vx::probe::probe_gpus(pr, o);
#else
    vx::probe::probe_gpus_driver_fallback(pr, o);
#endif
    if (!pr.gpus.empty()) cards.push_back(axd::plan::envelope_from_probe(pr, 0));
    else cards.push_back(axd::plan::make_preset_card("v100-16g"));
  } else if (card == "all-blackwell") {
    for (std::string_view slug : {"rtx5070-12g-win", "rtx5070-12g", "rtx5060ti-16g-win", "rtx5060ti-16g",
                                  "rtx5080-16g-win", "rtx5080-16g", "rtx5090-32g-win", "rtx5090-32g",
                                  "dgx-spark-128g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else if (card == "all-volta") {
    for (std::string_view slug : {"t4-16g", "v100-16g", "v100-32g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else if (card == "all-sm86") {
    for (std::string_view slug : {"rtx3070-8g", "rtx3080-10g", "rtx3060-12g", "rtx3090-24g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else {
    cards.push_back(axd::plan::make_preset_card(card));
  }

  for (const auto& hw : cards) {
    axd::plan::PlanOptions card_popts = popts;
    if (auto_ctx) {
      card_popts.max_context = axd::plan::recommend_auto_context_length(mspec, hw, card_popts);
    }
    if (plan_conc.is_auto) {
      card_popts.parallel_slots = axd::plan::recommend_max_parallel_slots(
          mspec, hw, card_popts, {}, plan_conc.max_limit());
    }
    const auto sp = axd::plan::build_split_plan(mspec, hw, card_popts);
    const std::string txt = axd::plan::format_split_plan(mspec, sp);
    std::fwrite(txt.data(), 1, txt.size(), stdout);
  }
  return 0;
}

#if defined(AXD_HAVE_CUDA)

// Builds a fast-initialized RawDenseWeights matching `mspec` (sharing read-only seed FITQ buffers on `RawDenseWeights`
// while `HybridDenseEngine` uploads/copies 60 independent physical layers into VRAM, PCIe Pinned, and Dual-NUMA RAM!).
struct SeedArena {
  std::vector<std::vector<uint8_t>> pools;
};

axd::ref::RawDenseWeights build_fast_physical_footprint_weights(const axd::model::DenseModelSpec& mspec,
                                                                int device,
                                                                SeedArena& arena) {
  axd::ref::RawDenseWeights rw;
  rw.spec = mspec;

  // Encode 4096 realistic FITQ blocks per needed type on GPU in < 20 ms, then tile into seed matrices.
  auto make_seed_matrix = [&](uint32_t tp, int nrows, int ncols) -> axd::ref::RawTensor {
    const size_t rb = vx::quant::row_bytes(tp, ncols);
    const size_t total_b = static_cast<size_t>(nrows) * rb;
    arena.pools.emplace_back(total_b, 0u);
    uint8_t* dst = arena.pools.back().data();

    if (vx::quant::fitq::is_fitq(static_cast<int>(tp)) || vx::quant::vtq::is_vtq(static_cast<int>(tp))) {
      const int seed_blks = 1024;
      std::mt19937 rng(42 + static_cast<uint32_t>(nrows ^ ncols ^ tp));
      std::normal_distribution<float> nd(0.0f, 0.02f);
      std::vector<float> seed_f32(static_cast<size_t>(seed_blks) * 128);
      for (float& x : seed_f32) x = nd(rng);

      const size_t blk_b = vx::quant::row_bytes(tp, 128);
      std::vector<uint8_t> seed_q(static_cast<size_t>(seed_blks) * blk_b);
      double sqnr = 0.0;
      if (vx::quant::fitq::is_fitq(static_cast<int>(tp))) {
        (void)fitq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
      } else {
        (void)vtq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
      }

      size_t copied = 0;
      while (copied < total_b) {
        const size_t chunk = std::min(seed_q.size(), total_b - copied);
        std::memcpy(dst + copied, seed_q.data(), chunk);
        copied += chunk;
      }
    }

    axd::ref::RawTensor rt;
    rt.type = tp;
    rt.nrows = nrows;
    rt.ncols = ncols;
    rt.data = dst;
    return rt;
  };

  rw.token_embd = make_seed_matrix(mspec.embd_type, mspec.n_vocab, mspec.n_embd);
  rw.output_head = mspec.tied_lm_head ? rw.token_embd : make_seed_matrix(mspec.head_type, mspec.n_vocab, mspec.n_embd);
  rw.output_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);

  // Reuse seed tensors across identical-shape layers during `HybridDenseEngine` construction (`HybridDenseEngine`
  // allocates 60 completely separate physical GPU VRAM, PCIe DMA, and Dual-NUMA DDR4 buffers!).
  axd::ref::RawTensor loc_wq, loc_wk, loc_wv, loc_wg, loc_wo, loc_fg, loc_fu, loc_fd;
  axd::ref::RawTensor glb_wq, glb_wk, glb_wv, glb_wg, glb_wo, glb_fg, glb_fu, glb_fd;
  bool has_loc = false, has_glb = false;

  rw.layers.resize(mspec.n_layer);
  for (int l = 0; l < mspec.n_layer; ++l) {
    const auto& ls = mspec.layers[l];
    auto& lw = rw.layers[l];
    lw.attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    lw.ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_attn_norm) lw.post_attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_ffn_norm) lw.post_ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_qk_norm) {
      lw.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
      lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 0.25f);
    }
    lw.has_layer_scalar = ls.has_layer_scalar;
    lw.layer_scalar = 0.95f;

    if (ls.is_sliding) {
      if (!has_loc) {
        loc_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) loc_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) loc_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        loc_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_loc = true;
      }
      lw.wq = loc_wq; lw.wk = loc_wk; lw.wv = loc_wv; lw.wgate = loc_wg; lw.wo = loc_wo;
      lw.ffn_gate = loc_fg; lw.ffn_up = loc_fu; lw.ffn_down = loc_fd;
    } else {
      if (!has_glb) {
        glb_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) glb_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) glb_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        glb_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_glb = true;
      }
      lw.wq = glb_wq; lw.wk = glb_wk; lw.wv = glb_wv; lw.wgate = glb_wg; lw.wo = glb_wo;
      lw.ffn_gate = glb_fg; lw.ffn_up = glb_fu; lw.ffn_down = glb_fd;
    }
  }
  return rw;
}

int cmd_speedbench(int argc, char** argv) {
  std::string preset = "gemma4-31b";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_type = axd::model::LayerSpec::kTypeInherit;
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  double geglu_skip = 0.60;
  int ctx = 4096;
  int steps = 12;
  int device = 0;
  int threads = 0;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--preset") preset = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--geglu-skip") geglu_skip = std::stod(std::string(next()));
    else if (a == "--ctx") ctx = std::stoi(std::string(next()));
    else if (a == "--steps") steps = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else vx::fail("bxd speedbench: unknown argument '{}'", a);
  }

  vx::probe::Options po;
  po.devices = {device};
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  SeedArena arena;
  const auto rw = build_fast_physical_footprint_weights(mspec, device, arena);

  struct ModeResult {
    std::string label;
    double ar_ms = 0.0;
    double ar_tok_s = 0.0;
    double tree16_ms = 0.0;
    double spec_prose_tok_s = 0.0;
    double spec_code_tok_s = 0.0;
    double prefill_tok_s = 0.0;
  };
  std::vector<ModeResult> results;

  for (double skip_r : {0.0, geglu_skip}) {
    if (skip_r > 0.0 && results.size() == 1 && mspec.act != axd::model::ActKind::GeGLU) continue;

    axd::plan::PlanOptions popts;
    popts.max_context = ctx;
    popts.spec_window_m = 16;
    popts.kv_fp8_or_q8 = true;
    popts.drafter_vram_bytes = 0;
    popts.cpu_geglu_skip_ratio = skip_r;

    const auto sp = axd::plan::build_split_plan(mspec, hw, popts);
    const std::string plan_txt = axd::plan::format_split_plan(mspec, sp);
    std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

    axd::engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = ctx;
    ecfg.cpu_threads = threads;
    ecfg.fast_bench_init = true;
    const auto ti0 = std::chrono::steady_clock::now();
    axd::engine::HybridDenseEngine eng(rw, sp, ecfg);
    const auto ti1 = std::chrono::steady_clock::now();
    std::printf(" [bench] Engine allocated & uploaded in %.1f ms (skip=%.2f, pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
                std::chrono::duration<double, std::milli>(ti1 - ti0).count(), skip_r,
                eng.stats().pf_pinned_layers, mspec.n_layer,
                eng.stats().unpacked_i8_layers, mspec.n_layer);

    // 1) Pure Prefill (512 tokens, 1 warmup + Best-of-3)
    std::vector<int32_t> pf_toks(512, 17);
    (void)eng.prefill(pf_toks, nullptr);
    double best_pf_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      eng.reset_kv();
      const auto t0 = std::chrono::steady_clock::now();
      (void)eng.prefill(pf_toks, nullptr);
      const auto t1 = std::chrono::steady_clock::now();
      best_pf_ms = std::min(best_pf_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf(" [bench] Prefill 512 best=%.1f ms (%.1f tok/s)\n", best_pf_ms, 512000.0 / best_pf_ms);

    // 2) Pure M=1 AR Decode (3 warmup steps + Best-of-3 x `steps` tokens!)
    eng.reset_kv();
    std::vector<int32_t> seed_pf(32, 7);
    int32_t tok = eng.prefill(seed_pf, nullptr);
    for (int w = 0; w < 3; ++w) tok = eng.decode_one((tok + w) % 1024 + 1, nullptr);

    double best_ar_step_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        tok = eng.decode_one((tok + s) % 1024 + 1, nullptr);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_ar_step_ms = std::min(best_ar_step_ms,
                                 std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] AR M=1 best=%.2f ms/tok (%.2f tok/s) [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_ar_step_ms, 1000.0 / best_ar_step_ms,
                eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    // 3) Speculative Tree Window Verification (`M = 16` nodes, 2 warmup + Best-of-3 x `steps` rounds!)
    axd::engine::TreeWindow tree16;
    tree16.tokens.resize(16);
    tree16.parent.resize(16);
    for (int m = 0; m < 16; ++m) {
      tree16.tokens[static_cast<size_t>(m)] = 10 + m;
      tree16.parent[static_cast<size_t>(m)] = (m == 0) ? -1 : (m - 1);
    }
    int32_t argmax16[16];
    const int32_t commit1[1] = {0};
    for (int w = 0; w < 2; ++w) {
      eng.evaluate_tree(tree16, argmax16, nullptr);
      eng.commit_tree_path(commit1);
    }
    double best_tree16_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        eng.evaluate_tree(tree16, argmax16, nullptr);
        eng.commit_tree_path(commit1);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_tree16_ms = std::min(best_tree16_ms,
                                std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] SpecTree M=16 best=%.2f ms/round [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_tree16_ms, eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    ModeResult mr;
    mr.label = (skip_r > 0.0) ? ("v0.2 GeGLU-MoE Sparse (skip=" + std::to_string(static_cast<int>(skip_r * 100)) + "%)")
                              : "v0.2 Dual-NUMA INT8-AVX2 Lossless (skip=0%)";
    mr.ar_ms = best_ar_step_ms;
    mr.ar_tok_s = 1000.0 / best_ar_step_ms;
    mr.tree16_ms = best_tree16_ms;
    mr.spec_prose_tok_s = 4.5 * 1000.0 / best_tree16_ms;
    mr.spec_code_tok_s = 8.5 * 1000.0 / best_tree16_ms;
    mr.prefill_tok_s = 512.0 * 1000.0 / best_pf_ms;
    results.push_back(mr);
    if (geglu_skip <= 0.0) break;
  }

  std::printf("\n================================================================================\n");
  std::printf(" LIVE HARDWARE SPEEDBENCH SUMMARY (%s, %.2fB params, %d layers)\n",
              mspec.name.c_str(), mspec.total_params() / 1e9, mspec.n_layer);
  std::printf(" GPU: %s | Active NUMA Cores: %d\n", hw.gpu_name.c_str(), hw.cpu_workers);
  std::printf("================================================================================\n");
  for (const auto& r : results) {
    std::printf(" [%s]\n", r.label.c_str());
    std::printf("   * Pure AR Decode (M=1)      : %6.2f tok/s  (%6.2f ms/tok)\n", r.ar_tok_s, r.ar_ms);
    std::printf("   * SpecTree Verify (M=16)    : %6.2f ms/round -> Prose(E[tau]=4.5): %6.1f tok/s | Code(E[tau]=8.5): %6.1f tok/s\n",
                r.tree16_ms, r.spec_prose_tok_s, r.spec_code_tok_s);
    std::printf("   * Chunked Prefill (chunk256): %6.1f tok/s\n", r.prefill_tok_s);
  }
  std::printf("================================================================================\n");
  return 0;
}

int cmd_quantize(int argc, char** argv) {
  if (argc < 4) vx::fail("Usage: bxd quantize <input.gguf> <output.gguf> [--attn-type VTQ_T4] [--ffn-type VTQ_T3P5] [--global-ffn-type VTQ_T4] [--head-type VTQ_T4] [--split-max-size 20G]");
  const std::string in_path = argv[2];
  const std::string out_path = argv[3];
  uint32_t attn_t = static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
  uint32_t ffn_t = static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5);
  uint32_t global_ffn_t = axd::model::LayerSpec::kTypeInherit;
  uint32_t head_t = static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
  uint64_t split_max_bytes = 0;
  int dev = 0;

  for (int i = 4; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--attn-type") attn_t = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_t = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_t = parse_type_name(next());
    else if (a == "--head-type") head_t = parse_type_name(next());
    else if (a == "--split-max-size" || a == "--split-size") split_max_bytes = vx::gguf::parse_split_size_bytes(next());
    else if (a == "--device") dev = std::stoi(std::string(next()));
    else vx::fail("bxd quantize: unknown argument '{}'", a);
  }
  if (global_ffn_t == axd::model::LayerSpec::kTypeInherit) global_ffn_t = attn_t;
  auto check_trellis = [](uint32_t t, const char* flag) {
    if (!vx::quant::fitq::is_fitq(static_cast<int>(t)) && !vx::quant::vtq::is_vtq(static_cast<int>(t))) {
      vx::fail("bxd quantize: {}='{}' is not supported by native GPU trellis quantize (expected FITQ_T2..T5 or VTQ_T2..T5; "
               "for NVFP4/MXFP8/hybrid conversion use tools/blackwell/convert_hf_dense_blackwell.py)",
               flag, vx::ggml_type_name(t));
    }
  };
  check_trellis(attn_t, "--attn-type");
  check_trellis(ffn_t, "--ffn-type");
  check_trellis(global_ffn_t, "--global-ffn-type");
  check_trellis(head_t, "--head-type");

  auto mf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(in_path));
  const auto all_tensors = mf.tensors();
  if (mf.shards().empty()) vx::fail("bxd quantize: empty input GGUF");
  const uint64_t align = mf.shards()[0].alignment;

  std::string arch_str;
  if (const auto* av = mf.kv("general.architecture")) arch_str = av->as_string();
  const auto* swa_pat_kv = arch_str.empty() ? nullptr : mf.kv(arch_str + ".attention.sliding_window_pattern");
  auto is_global_layer = [&](int l) -> bool {
    if (l < 0) return false;
    if (swa_pat_kv && swa_pat_kv->type == vx::gguf::ValueType::ARRAY &&
        static_cast<size_t>(l) < swa_pat_kv->ints.size()) {
      return swa_pat_kv->ints[static_cast<size_t>(l)] == 0;
    }
    return mf.tensor("blk." + std::to_string(l) + ".attn_v.weight") == nullptr;
  };
  auto parse_blk_idx = [](const std::string& name) -> int {
    if (!name.starts_with("blk.")) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::stoi(name.substr(4, dot - 4));
  };

  auto classify_target_type = [&](const vx::gguf::TensorInfo& t) -> uint32_t {
    if (t.shape.size() != 2 || (t.shape[0] % 128) != 0) return t.type;
    if (!vx::quant::can_dequant_type(t.type)) return t.type;
    if (t.name.find(".ffn_gate.weight") != std::string::npos ||
        t.name.find(".ffn_up.weight") != std::string::npos ||
        t.name.find(".ffn_down.weight") != std::string::npos) {
      const int l = parse_blk_idx(t.name);
      return is_global_layer(l) ? global_ffn_t : ffn_t;
    }
    if (t.name.find(".attn_q.weight") != std::string::npos ||
        t.name.find(".attn_k.weight") != std::string::npos ||
        t.name.find(".attn_v.weight") != std::string::npos ||
        t.name.find(".attn_gate.weight") != std::string::npos ||
        t.name.find(".attn_q_gate.weight") != std::string::npos ||
        t.name.find(".attn_output.weight") != std::string::npos) {
      return attn_t;
    }
    if (t.name == "token_embd.weight" || t.name == "output.weight") {
      return head_t;
    }
    return t.type;
  };

  std::unordered_set<std::string> requantized_parents;
  for (const auto* ti : all_tensors) {
    const uint32_t dt = classify_target_type(*ti);
    if (dt != ti->type) requantized_parents.insert(ti->name);
  }

  struct OutTensorPlan {
    const vx::gguf::TensorInfo* src;
    uint32_t dst_type;
    uint64_t dst_bytes;
  };
  std::vector<OutTensorPlan> plans;
  plans.reserve(all_tensors.size());
  uint64_t total_tensor_bytes = 0;

  for (const auto* ti : all_tensors) {
    auto strip_suffix = [&](std::string_view suf) -> bool {
      if (ti->name.size() > suf.size() && ti->name.ends_with(suf)) {
        const std::string parent = ti->name.substr(0, ti->name.size() - suf.size());
        return requantized_parents.count(parent) > 0;
      }
      return false;
    };
    if (strip_suffix(".scale2") || strip_suffix(".input_scale")) continue;

    const uint32_t dt = classify_target_type(*ti);
    const uint64_t db = (dt == ti->type) ? ti->nbytes : vx::ggml_tensor_bytes(dt, ti->n_elems).value();
    plans.push_back(OutTensorPlan{ti, dt, db});
    total_tensor_bytes += db;
  }

  std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
  for (const auto& sh : mf.shards()) {
    for (const auto& [k, v] : sh.kv) {
      if (k.starts_with("split.")) continue;
      bool exists = false;
      for (const auto& [ek, _] : kvs) if (ek == k) { exists = true; break; }
      if (!exists) kvs.emplace_back(k, v);
    }
  }

  const size_t total_plans = plans.size();
  std::vector<vx::gguf::OutTensorSlice> slices;
  slices.reserve(total_plans);
  for (size_t idx = 0; idx < total_plans; ++idx) {
    const auto p = plans[idx];
    vx::gguf::OutTensorSlice sl;
    sl.name = p.src->name;
    sl.shape = p.src->shape;
    sl.type = p.dst_type;
    sl.nbytes = p.dst_bytes;
    const uint8_t* src_ptr = mf.tensor_data(*p.src);
    if (p.dst_type == p.src->type) {
      sl.raw_data = src_ptr;
    } else {
      sl.stream_writer = [&mf, src_ptr, p, idx, total_plans, dev](std::ostream& out) {
        const int ncols = static_cast<int>(p.src->shape[0]);
        const int nrows = static_cast<int>(p.src->shape[1]);
        const size_t src_rb = vx::quant::row_bytes(p.src->type, ncols);
        const size_t dst_rb = vx::quant::row_bytes(p.dst_type, ncols);
        const int row_chunk = std::max(1, std::min(nrows, 2048));
        std::vector<float> f32_buf;
        std::vector<uint8_t> out_buf;
        double last_sqnr = 0.0;
        for (int r0 = 0; r0 < nrows; r0 += row_chunk) {
          const int rn = std::min(row_chunk, nrows - r0);
          const int64_t n_blks = (static_cast<int64_t>(rn) * ncols) / 128;
          out_buf.resize(static_cast<size_t>(rn) * dst_rb);
          int rc = 0;
          const bool dst_is_vtq = vx::quant::vtq::is_vtq(static_cast<int>(p.dst_type));
          if (p.src->type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
            rc = dst_is_vtq
                     ? vtq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                          src_ptr + static_cast<size_t>(r0) * src_rb,
                                          n_blks, out_buf.data(), &last_sqnr)
                     : fitq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                           src_ptr + static_cast<size_t>(r0) * src_rb,
                                           n_blks, out_buf.data(), &last_sqnr);
          } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
            rc = vtq128_encode_bf16(dev, static_cast<int>(p.dst_type),
                                    reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                    n_blks, out_buf.data(), &last_sqnr);
          } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::F16)) {
            rc = vtq128_encode_f16(dev, static_cast<int>(p.dst_type),
                                   reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                   n_blks, out_buf.data(), &last_sqnr);
          } else {
            float src_scale2 = 1.0f;
            if (p.src->type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) {
              if (const auto* s2t = mf.tensor(p.src->name + ".scale2")) {
                if (s2t->type == static_cast<uint32_t>(vx::GgmlType::F32) && s2t->nbytes >= 4) {
                  std::memcpy(&src_scale2, mf.tensor_data(*s2t), sizeof(float));
                }
              }
            }
            f32_buf.resize(static_cast<size_t>(rn) * ncols);
            for (int r = 0; r < rn; ++r) {
              vx::quant::dequant_row_scaled(p.src->type, src_ptr + static_cast<size_t>(r0 + r) * src_rb,
                                            ncols, src_scale2, f32_buf.data() + static_cast<size_t>(r) * ncols);
            }
            rc = dst_is_vtq
                     ? vtq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                         f32_buf.data(), n_blks, out_buf.data(), &last_sqnr)
                     : fitq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                          f32_buf.data(), n_blks, out_buf.data(), &last_sqnr);
          }
          if (rc != 0) vx::fail("trellis128_encode failed on '{}' with rc={}", p.src->name, rc);
          out.write(reinterpret_cast<const char*>(out_buf.data()), static_cast<std::streamsize>(out_buf.size()));
        }
        std::printf(" [%4zu/%4zu] %-36s %s -> %-9s (%6.2f MiB, SQNR=%5.2f dB)\n",
                    idx + 1, total_plans, p.src->name.c_str(),
                    std::string(vx::ggml_type_name(p.src->type)).c_str(),
                    std::string(vx::ggml_type_name(p.dst_type)).c_str(),
                    p.dst_bytes / 1048576.0, last_sqnr);
      };
    }
    slices.push_back(std::move(sl));
  }

  const auto written_files = vx::gguf::write_gguf_file_or_shards(
      vx::platform::utf8_path(out_path), kvs, slices, split_max_bytes, align);
  std::printf("Saved quantized GGUF (%zu file%s, %.2f GiB tensor payload) -> '%s'\n",
              written_files.size(), written_files.size() == 1 ? "" : "s",
              total_tensor_bytes / 1073741824.0,
              vx::platform::path_to_utf8(written_files.front()).c_str());
  return 0;
}

int query_gpu_temp_c(const std::string& pci_bus_id, int device) {
  std::string id;
  for (char ch : pci_bus_id) {
    if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F') || ch == ':' || ch == '.') {
      id.push_back(ch);
    }
  }
  if (id.empty()) id = std::to_string(std::max(0, device));
  std::string cmd = "nvidia-smi -i " + id + " --query-gpu=temperature.gpu --format=csv,noheader,nounits";
#if defined(_WIN32)
  FILE* fp = _popen(cmd.c_str(), "r");
#else
  FILE* fp = popen(cmd.c_str(), "r");
#endif
  if (!fp) return -1;
  char buf[64] = {};
  int temp = -1;
  if (std::fgets(buf, sizeof(buf), fp)) {
    char* endp = nullptr;
    long v = std::strtol(buf, &endp, 10);
    if (endp != buf && v > 0 && v < 150) temp = static_cast<int>(v);
  }
#if defined(_WIN32)
  _pclose(fp);
#else
  pclose(fp);
#endif
  return temp;
}

void cooldown_gpu(const std::string& pci_bus_id, int device, int target_temp_c, int min_sec, const char* tag) {
  if (target_temp_c <= 0 && min_sec <= 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (min_sec > 0) {
    std::this_thread::sleep_for(std::chrono::seconds(min_sec));
  }
  int temp = (target_temp_c > 0) ? query_gpu_temp_c(pci_bus_id, device) : -1;
  constexpr int kMaxWaitSec = 90;
  while (target_temp_c > 0 && temp > target_temp_c) {
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (elapsed >= kMaxWaitSec) break;
    std::this_thread::sleep_for(std::chrono::seconds(1));
    temp = query_gpu_temp_c(pci_bus_id, device);
  }
  const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[COOLDOWN] %s (dev=%d pci=%s): temp=%dC (target<=%dC, waited=%.1fs)\n",
              tag, device, pci_bus_id.empty() ? "idx" : pci_bus_id.c_str(), temp, target_temp_c, waited);
}

int cmd_vision_check(int argc, char** argv) {
  std::string mmproj_path;
  std::string image_path;
  std::string dump_path;
  int device = 0;
  int reps = 1;
  axd::vision::VisionOffloadMode vmode = axd::vision::VisionOffloadMode::Auto;
  int explicit_vram_layers = -1;
  int vision_tokens = 0;

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--image") image_path = std::string(next());
    else if (a == "--dump-f32") dump_path = std::string(next());
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--reps") reps = std::max(1, std::stoi(std::string(next())));
    else if (a == "--vision-mode") vmode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") explicit_vram_layers = std::stoi(std::string(next()));
    else if (a == "--vision-tokens") vision_tokens = std::stoi(std::string(next()));
    else vx::fail("bxd vision-check: unknown argument '{}'", a);
  }
  if (mmproj_path.empty()) vx::fail("bxd vision-check: --mmproj <vision.gguf> is required");
  if (image_path.empty()) vx::fail("bxd vision-check: --image <path> is required");

  const auto tl0 = std::chrono::steady_clock::now();
  auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
  axd::vision::VisionEncoderConfig vcfg;
  vcfg.device = device;
  vcfg.offload_mode = vmode;
  vcfg.explicit_vram_layers = explicit_vram_layers;
  vcfg.max_soft_tokens = vision_tokens;
  axd::vision::VisionEncoder venc(vmf, vcfg);
  const auto tl1 = std::chrono::steady_clock::now();
  std::printf("%s (loaded in %.2f s)\n", venc.format_summary().c_str(),
              std::chrono::duration<double>(tl1 - tl0).count());

  const auto rgb = axd::vision::load_image_from_source(image_path, /*allow_local_files=*/true, /*allow_remote_urls=*/true);
  if (reps > 1) {
    (void)venc.encode_rgb(rgb);  // 1 warmup pass (excludes cold cuBLAS/context init)
  }
  axd::vision::VisionEncodeResult res;
  double best_enc_ms = 1e30;
  for (int r = 0; r < reps; ++r) {
    auto cur = venc.encode_rgb(rgb);
    if (cur.encode_ms < best_enc_ms) {
      best_enc_ms = cur.encode_ms;
      res = std::move(cur);
    }
  }
  double sum = 0.0, sq = 0.0;
  float mn = 1e30f, mx = -1e30f;
  for (float v : res.embeds_f32) {
    sum += v;
    sq += static_cast<double>(v) * v;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
  }
  const double n = static_cast<double>(std::max<size_t>(1, res.embeds_f32.size()));
  std::printf("[VISION-CHECK] src=%s (%dx%d) -> grid=(1,%d,%d) patches=%d merged=%d dim=%d | pre=%.2f ms, enc=%.2f ms | mean=%.6f rms=%.6f min=%.4f max=%.4f\n",
              image_path.c_str(), rgb.width, rgb.height, res.grid_h, res.grid_w,
              res.num_patches, res.num_merged_tokens, res.text_hidden_size,
              res.preprocess_ms, res.encode_ms, sum / n, std::sqrt(sq / n), mn, mx);
  std::printf("[VISION-CHECK] tok0[0..7]:");
  for (int i = 0; i < std::min(8, static_cast<int>(res.embeds_f32.size())); ++i) {
    std::printf(" %.5f", res.embeds_f32[static_cast<size_t>(i)]);
  }
  std::printf("\n");

  if (!dump_path.empty()) {
    std::ofstream out(vx::platform::utf8_path(dump_path), std::ios::binary);
    if (!out) vx::fail("bxd vision-check: cannot open '{}' for writing", dump_path);
    int32_t hdr[4] = {res.grid_h, res.grid_w, res.num_merged_tokens, res.text_hidden_size};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(res.embeds_f32.data()),
              static_cast<std::streamsize>(res.embeds_f32.size() * sizeof(float)));
    std::printf("[VISION-CHECK] Dumped %zu floats to %s\n", res.embeds_f32.size(), dump_path.c_str());
  }
  return 0;
}

int cmd_run(int argc, char** argv) {
  std::string model_path;
  if (const char* em = getenv_bxd_vxd("BXD_MODEL", "VXD_MODEL")) model_path = em;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  std::vector<std::string> lora_specs;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  std::vector<std::string> image_paths;
  std::string prompt_text = "Write a fast binary search function in C++:";
  std::vector<std::string> prompt_files;
  std::vector<int> prefill_only_lens;
  std::vector<float> temps;
  int max_tokens = 128;
  int max_ctx = 4096;
  bool auto_ctx = false;
  if (const char* ec = getenv_bxd_vxd("BXD_CTX", "VXD_CTX")) max_ctx = axd::cli::parse_ctx_flag(ec, "BXD_CTX", auto_ctx);
  int device = 0;
  std::vector<int> devices;
  std::vector<float> tensor_split;
  bool tensor_split_auto = true;
  bool pipeline_parallel = false;
  int threads = 0;
  int spec_m = 16;
  bool explicit_spec_m = false;
  int concurrency = 0;  // 0 = auto (`batch_items.size()` up to 16)
  int prefill_chunk = 512;
  bool force_paged_kv = false;
  int reps = 1;
  int cooldown_temp = 0;
  int cooldown_sec = 0;
  double geglu_skip = 0.0;
  float relax_r = 0.0f;        // Default 100% strict lossless
  float relax_r_prose = 0.0f;  // Default 100% strict lossless
  bool no_relax = false;
  bool explicit_relax_prose = false;
  bool kv_q8 = true;
  bool explicit_kv_mode = false;
  vx::KvMode kv_mode_flag = vx::KvMode::Int8;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  int chat_mode = -1;  // -1 = auto (ON for MuseGlimmer & Gemma4 instruct), 0 = raw prompt, 1 = wrap chat template
  std::string reasoning_effort = "auto";  // MuseGlimmer default: `auto` (to=user for structured/code/JSON, to=self low for prose/Q&A)
  if (const char* env_re = getenv_bxd_vxd("BXD_REASONING_EFFORT", "VXD_REASONING_EFFORT")) {
    reasoning_effort = env_re;
  } else if (const char* env_th = getenv_bxd_vxd("BXD_CHAT_THINK", "VXD_CHAT_THINK")) {
    reasoning_effort = (std::atoi(env_th) != 0) ? "low" : "none";
  }

  ConcurrencyCliSpec run_conc;
  init_concurrency_from_env(run_conc, 0);
  bool cli_positional_model_seen = false;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf("Usage: bxd run [<model.gguf|dir|hf:org/repo>] [--model <path>] [--drafter <path|suffix|none>] [--no-drafter]\n"
                  "               [--mmproj <vision.gguf>] [--no-vision] [--lora <adapter.gguf[:scale]>] [--image <path|url>]\n"
                  "               [--prompt \"...\"] [--prompt-file <sparkdash.json>] [--prefill-only <len>]\n"
                  "               [--ctx auto|8192] [--max-tokens 128] [--temp 0.0] [--reps 1] [--spec-m 16]\n"
                  "               [--parallel auto|1..64] [--unlock-concurrency] [--prefill-chunk 512] [--paged-kv]\n"
                  "               [--kv-q8|--kv-f16|--kv-nvfp4|--kv-nvfp4-raw|--kv-mode <m>]\n"
                  "               [--device 0] [--devices 0,1] [--tensor-split auto|75,25] [--pp]\n"
                  "               [--chat|--no-chat] [--reasoning-effort auto|low|medium|high|xhigh|none]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); explicit_drafter = true; no_drafter = (drafter_arg == "none"); }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); explicit_mmproj = true; no_vision = mmproj_path.empty(); }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = axd::cli::parse_int_flag(next(), "--vision-vram-layers", -1, 256);
    else if (a == "--vision-tokens") vision_tokens = axd::cli::parse_int_flag(next(), "--vision-tokens", 0, 16384);
    else if (a == "--image") image_paths.push_back(std::string(next()));
    else if (a == "--prompt") prompt_text = std::string(next());
    else if (a == "--prompt-file") prompt_files.push_back(std::string(next()));
    else if (a == "--max-tokens") max_tokens = axd::cli::parse_int_flag(next(), "--max-tokens", 1, 1048576);
    else if (a == "--ctx") max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    else if (a == "--device") { device = axd::cli::parse_int_flag(next(), "--device", 0, 64); devices.clear(); }
    else if (a == "--devices") devices = parse_devices_csv(next());
    else if (a == "--tensor-split") tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    else if (a == "--pp") pipeline_parallel = true;
    else if (a == "--threads") threads = axd::cli::parse_int_flag(next(), "--threads", 0, 1024);
    else if (a == "--concurrency" || a == "--parallel") {
      parse_concurrency_value(next(), run_conc, "bxd run --parallel");
    }
    else if (a == "--unlock-concurrency" || a == "--max-slots-unlock") run_conc.unlocked = true;
    else if (a == "--prefill-chunk") prefill_chunk = axd::cli::parse_int_flag(next(), "--prefill-chunk", 64, 65536);
    else if (a == "--paged-kv") force_paged_kv = true;
    else if (a == "--prefill-only") prefill_only_lens.push_back(axd::cli::parse_int_flag(next(), "--prefill-only", 1, 4194304));
    else if (a == "--spec-m") { spec_m = axd::cli::parse_int_flag(next(), "--spec-m", 1, 32); explicit_spec_m = true; }
    else if (a == "--vram-margin-mb") vram_margin_bytes = axd::cli::parse_u64_flag(next(), "--vram-margin-mb", 0, 1048576) * 1024ull * 1024ull;
    else if (a == "--reps") reps = axd::cli::parse_int_flag(next(), "--reps", 1, 10000);
    else if (a == "--cooldown-temp") cooldown_temp = axd::cli::parse_int_flag(next(), "--cooldown-temp", 0, 120);
    else if (a == "--cooldown-sec") cooldown_sec = axd::cli::parse_int_flag(next(), "--cooldown-sec", 0, 3600);
    else if (a == "--temp") temps.push_back(axd::cli::parse_float_flag(next(), "--temp", 0.0f, 5.0f));
    else if (a == "--relax") { relax_r = axd::cli::parse_float_flag(next(), "--relax", 0.0f, 10.0f); no_relax = (relax_r <= 0.0f); }
    else if (a == "--relax-prose") { relax_r_prose = axd::cli::parse_float_flag(next(), "--relax-prose", 0.0f, 10.0f); explicit_relax_prose = true; }
    else if (a == "--no-relax") { no_relax = true; relax_r = 0.0f; relax_r_prose = 0.0f; }
    else if (a == "--geglu-skip") geglu_skip = static_cast<double>(axd::cli::parse_float_flag(next(), "--geglu-skip", 0.0f, 0.99f));
    else if (a == "--kv-q8") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::Int8; }
    else if (a == "--kv-f16") { kv_q8 = false; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::F16; }
    else if (a == "--kv-nvfp4") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4Fwht; }
    else if (a == "--kv-nvfp4-raw") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4; }
    else if (a == "--kv-mode") { kv_mode_flag = vx::parse_kv_mode_str(next()); explicit_kv_mode = true; kv_q8 = (kv_mode_flag != vx::KvMode::F16); }
    else if (a == "--chat") chat_mode = 1;
    else if (a == "--no-chat") chat_mode = 0;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string_view> kRunFlags = {
          "--model", "--drafter", "--no-drafter", "--mmproj", "--no-vision", "--lora", "--vision-mode",
          "--vision-vram-layers", "--vision-tokens", "--image", "--prompt", "--prompt-file", "--max-tokens",
          "--ctx", "--device", "--devices", "--tensor-split", "--pp", "--threads", "--parallel", "--concurrency",
          "--unlock-concurrency", "--prefill-chunk", "--paged-kv", "--prefill-only", "--spec-m", "--vram-margin-mb",
          "--reps", "--cooldown-temp", "--cooldown-sec", "--temp", "--relax", "--relax-prose", "--no-relax",
          "--geglu-skip", "--kv-q8", "--kv-f16", "--kv-nvfp4", "--kv-nvfp4-raw", "--kv-mode", "--chat",
          "--no-chat", "--reasoning-effort", "--help"};
      fail_unknown_flag("bxd run", a, kRunFlags);
    }
  }
  (void)tensor_split_auto;
  if (!devices.empty()) device = devices[0];
  const vx::KvMode eff_kv_mode = resolve_cli_kv_mode(explicit_kv_mode, kv_mode_flag, kv_q8);
  kv_q8 = (eff_kv_mode != vx::KvMode::F16);

  if (const char* nr = getenv_bxd_vxd("BXD_NO_RELAX", "VXD_NO_RELAX"); nr && std::atoi(nr) != 0) {
    no_relax = true;
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  }
  if (no_relax) {
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  } else if (!explicit_relax_prose && relax_r <= 0.0f) {
    relax_r_prose = 0.0f;
  }
  if (model_path.empty()) vx::fail("bxd run: specify a model path, directory, or hf:org/repo (or --model <path>)");
  if (!auto_ctx && max_ctx < 128) vx::fail("bxd run: --ctx must be >= 128");
  if (max_tokens < 1) vx::fail("bxd run: --max-tokens must be >= 1");
  if (spec_m < 1 || spec_m > 32) vx::fail("bxd run: --spec-m must be in [1, 32]");
  if (device < 0) vx::fail("bxd run: --device must be >= 0");
  validate_concurrency_spec(run_conc, "bxd run");
  const int cli_slot_max = run_conc.max_limit();
  concurrency = run_conc.is_auto ? 0 : run_conc.slots;
  if (temps.empty()) temps.push_back(0.0f);
  int min_prefill_ctx = 0;
  for (int pf_len : prefill_only_lens) {
    if (pf_len > 0) min_prefill_ctx = std::max(min_prefill_ctx, pf_len + 64);
  }
  if (!auto_ctx && min_prefill_ctx > max_ctx) max_ctx = min_prefill_ctx;

  std::vector<LoadedPrompt> cases;
  if (!prompt_files.empty()) {
    for (const auto& pf : prompt_files) cases.push_back(load_prompt_case(pf));
  } else {
    LoadedPrompt lp{"inline", prompt_text, "", {{prompt_text, ""}}};
    cases.push_back(std::move(lp));
  }

  int max_case_batch = 1;
  for (const auto& c : cases) {
    max_case_batch = std::max(max_case_batch,
                              static_cast<int>(std::min<size_t>(static_cast<size_t>(cli_slot_max), c.batch_items.size())));
  }
  int eff_slots = (concurrency > 0) ? concurrency : max_case_batch;

  vx::probe::Options po;
  if (devices.empty()) {
    po.devices = {device};
  } else {
    for (int d : devices) {
      if (std::find(po.devices.begin(), po.devices.end(), d) == po.devices.end()) po.devices.push_back(d);
    }
  }
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  auto hw = build_effective_hw_envelope(pr, devices, pipeline_parallel, tensor_split);
  (void)resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                mmproj_path, explicit_mmproj, no_vision, hw.vram_free_bytes);
  // Auto-promote default speculative tree window to `M = 32` (`NP = 4` single weight read!) on Unified-Memory
  // / bandwidth-bound high-memory Blackwell (e.g. DGX Spark GB10 128GB LPDDR5X) when c == 1!
  if (!explicit_spec_m && drafter_arg != "none" && eff_slots == 1 &&
      (hw.is_unified || (hw.cc_major >= 12 && hw.vram_total_bytes >= (22ull << 30) && hw.gddr_bw_gbs > 0.0 && hw.gddr_bw_gbs < 400.0))) {
    spec_m = 32;
  }
  std::string gpu_pci_id;
  for (const auto& g : pr.gpus) {
    if (g.index == device) {
      gpu_pci_id = g.pci_bus_id;
      break;
    }
  }

  auto mf_holder = std::make_unique<vx::gguf::ModelFiles>(
      vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path)));
  const auto bound = axd::model::bind_dense_gguf(*mf_holder);
  axd::tok::Tokenizer tok(axd::tok::load_vocab_from_gguf(*mf_holder));

  axd::model::BoundLoraSet lora_set;
  for (const auto& ls : lora_specs) {
    const auto [lpath, lscale] = axd::model::parse_lora_cli_spec(ls);
    axd::model::append_lora_gguf(lora_set, bound.spec, vx::platform::utf8_path(lpath), lscale);
    std::printf("[LORA] Loaded adapter '%s' (scale=%.3f, total_pairs=%zu)\n",
                lpath.c_str(), lscale, lora_set.total_pairs);
  }

  const bool use_chat = (chat_mode == 1) ||
                        (chat_mode == -1 && (bound.spec.family == axd::model::Family::Gemma4 ||
                                             bound.spec.family == axd::model::Family::Gemma3 ||
                                             bound.spec.family == axd::model::Family::Gemma2 ||
                                             bound.spec.family == axd::model::Family::MuseGlimmer ||
                                             bound.spec.family == axd::model::Family::Qwen ||
                                             bound.spec.family == axd::model::Family::Llama ||
                                             bound.spec.family == axd::model::Family::Mistral ||
                                             bound.spec.family == axd::model::Family::Phi));

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  bool use_dflash = false;

  const int eff_spec_m = (drafter_arg == "none") ? 1 : spec_m;
  uint64_t drafter_vram_reserve = 0;
  const bool has_drafter_path = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
  const bool use_companion = (eff_spec_m > 1) && has_drafter_path;
  if (has_drafter_path && !use_companion) {
    std::printf("[DRAFTER] --spec-m 1 disables speculative decoding; skipping drafter '%s'\n", drafter_arg.c_str());
  }
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(
        vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, eff_slots);
    } else {
      const auto d_bound = axd::model::bind_dense_gguf(*draft_mf);
      if (d_bound.spec.n_vocab != bound.spec.n_vocab) {
        vx::fail("companion drafter n_vocab ({}) != target n_vocab ({})",
                 d_bound.spec.n_vocab, bound.spec.n_vocab);
      }
      drafter_vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
      draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*draft_mf, d_bound));
    }
  }

  uint64_t vision_vram_reserve = 0;
  if (!mmproj_path.empty()) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (vision_mode == axd::vision::VisionOffloadMode::Vram) {
      if (!ec && mm_sz > 0) vision_vram_reserve = mm_sz + (256ull * 1024 * 1024);
    } else {
      vision_vram_reserve = (bound.spec.family == axd::model::Family::MuseGlimmer)
                                ? (384ull * 1024 * 1024)
                                : (320ull * 1024 * 1024);
    }
  }

  if (min_prefill_ctx > 0 && bound.spec.ctx_train > 0 && min_prefill_ctx > bound.spec.ctx_train) {
    vx::fail("bxd run: --prefill-only requires context >= {} tokens, exceeding model ctx_train ({})",
             min_prefill_ctx, bound.spec.ctx_train);
  }
  std::vector<float> resolved_tp_split = tensor_split;

  // Resolve `--ctx auto` using live hardware VRAM + per-GPU TP=2 fit + drafter + vision + `--prefill-only` floor:
  if (auto_ctx) {
    axd::plan::PlanOptions auto_po;
    auto_po.spec_window_m = eff_spec_m;
    auto_po.parallel_slots = eff_slots;
    auto_po.set_kv_mode(eff_kv_mode);
    auto_po.vision_vram_bytes = vision_vram_reserve;
    auto_po.wddm_margin_bytes = vram_margin_bytes;
    auto_po.cpu_geglu_skip_ratio = geglu_skip;
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      if (use_dflash && draft_mf) {
        return axd::spec::estimate_dflash_vram_bytes(*draft_mf, cand_ctx, eff_kv_mode, eff_slots);
      }
      return drafter_vram_reserve;
    };
    auto tp2_ctx_fits = [&](int cand_ctx) -> bool {
      return tp2_candidate_fits_both_gpus(pr, devices, pipeline_parallel, bound.spec, cand_ctx, eff_kv_mode,
                                          eff_slots, drafter_for_ctx(cand_ctx) + vision_vram_reserve, tensor_split);
    };
    max_ctx = axd::plan::recommend_auto_context_length(
        bound.spec, hw, auto_po, drafter_for_ctx, std::max(32768, min_prefill_ctx), tp2_ctx_fits);
    if (min_prefill_ctx > max_ctx) {
      if (!tp2_ctx_fits(min_prefill_ctx)) {
        vx::fail("bxd run: --prefill-only requires context >= {} tokens, which does not fit per-GPU TP=2 VRAM "
                 "(auto-selected ctx={}); try --kv-nvfp4, smaller --prefill-only, or --pp",
                 min_prefill_ctx, max_ctx);
      }
      axd::plan::PlanOptions pf_po = auto_po;
      pf_po.max_context = min_prefill_ctx;
      pf_po.drafter_vram_bytes = drafter_for_ctx(min_prefill_ctx);
      const auto pf_sp = axd::plan::build_split_plan(bound.spec, hw, pf_po);
      if (pf_sp.total_vram_used_bytes > pf_sp.usable_vram_budget) {
        vx::fail("bxd run: --prefill-only requires context >= {} tokens, exceeding usable VRAM budget",
                 min_prefill_ctx);
      }
      max_ctx = min_prefill_ctx;
    }
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, eff_slots);
    }
    std::printf("[CTX] Auto-selected --ctx %d for %s (kv=%s, slots=%d)\n",
                max_ctx, hw.gpu_name.c_str(), vx::kv_mode_name(eff_kv_mode), eff_slots);
  }

  // Variable VRAM-Adaptive Concurrency Ceiling (with `--parallel auto` or `--unlock-concurrency` / `BXD_UNLOCK_CONCURRENCY=1`):
  {
    auto drafter_for_slots = [&](int cand_slots) -> uint64_t {
      if (use_dflash && draft_mf) {
        return axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, cand_slots);
      }
      return drafter_vram_reserve;
    };
    auto tp2_slots_fits = [&](int cand_slots) -> bool {
      return tp2_candidate_fits_both_gpus(pr, devices, pipeline_parallel, bound.spec, max_ctx, eff_kv_mode,
                                          cand_slots, drafter_for_slots(cand_slots) + vision_vram_reserve, tensor_split);
    };
    axd::plan::PlanOptions probe_po;
    probe_po.max_context = max_ctx;
    probe_po.spec_window_m = eff_spec_m;
    probe_po.set_kv_mode(eff_kv_mode);
    probe_po.drafter_vram_bytes = drafter_vram_reserve;
    probe_po.vision_vram_bytes = vision_vram_reserve;
    probe_po.wddm_margin_bytes = vram_margin_bytes;
    probe_po.cpu_geglu_skip_ratio = geglu_skip;
    const int safe_max_slots = axd::plan::recommend_max_parallel_slots(
        bound.spec, hw, probe_po, drafter_for_slots, cli_slot_max, tp2_slots_fits);
    if (run_conc.is_auto) {
      eff_slots = safe_max_slots;
      std::printf("[CONCURRENCY] Auto-selected --parallel %d for %s (ctx=%d, kv=%s, max_safe=%d)\n",
                  eff_slots, hw.gpu_name.c_str(), max_ctx, vx::kv_mode_name(eff_kv_mode), safe_max_slots);
    } else if (!run_conc.unlocked && eff_slots > safe_max_slots) {
      std::printf("[CONCURRENCY] Auto-clamped --parallel %d -> %d to preserve 100%% VRAM residency on %s "
                  "(pass --unlock-concurrency or BXD_UNLOCK_CONCURRENCY=1 to override)\n",
                  eff_slots, safe_max_slots, hw.gpu_name.c_str());
      eff_slots = safe_max_slots;
    } else if (run_conc.unlocked && eff_slots > safe_max_slots) {
      std::printf("[CONCURRENCY] User unlocked --parallel %d (above auto VRAM cap %d on %s)\n",
                  eff_slots, safe_max_slots, hw.gpu_name.c_str());
    }
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, eff_slots);
    }
  }

  const auto final_tp2_dec = refine_tp2_hw_and_split(
      pr, devices, pipeline_parallel, bound.spec, max_ctx, eff_kv_mode, eff_slots,
      drafter_vram_reserve + vision_vram_reserve, tensor_split, hw, resolved_tp_split);
  validate_tp2_fit_or_fail(pr, devices, pipeline_parallel, final_tp2_dec, max_ctx, eff_slots, eff_kv_mode);

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = eff_spec_m;
  popts.parallel_slots = eff_slots;
  popts.set_kv_mode(eff_kv_mode);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  popts.cpu_geglu_skip_ratio = geglu_skip;
  const auto splan = axd::plan::build_split_plan(bound.spec, hw, popts);
  const std::string plan_txt = axd::plan::format_split_plan(bound.spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);
  if ((use_dflash || use_companion) && splan.drafter_vram_bytes == 0) {
    std::printf("[DRAFTER] Insufficient VRAM to keep drafter '%s' resident at --ctx %d; "
                "falling back to zero-VRAM suffix drafter (try --kv-nvfp4 or smaller --ctx)\n",
                drafter_arg.c_str(), max_ctx);
    use_dflash = false;
    draft_mf.reset();
    draft_rw.reset();
    drafter_vram_reserve = 0;
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices;
  ecfg.tensor_split = resolved_tp_split;
  ecfg.pipeline_parallel = pipeline_parallel;
  ecfg.max_context = max_ctx;
  ecfg.cpu_threads = threads;
  ecfg.explicit_kv_mode = true;
  ecfg.kv_mode = eff_kv_mode;
  ecfg.max_slots = eff_slots;
  ecfg.enable_paged_kv = force_paged_kv || (eff_slots > 1);
  ecfg.lora = lora_set.empty() ? nullptr : &lora_set;
  ecfg.reserved_vram_after_engine = drafter_vram_reserve + vision_vram_reserve;
  if (!mmproj_path.empty() && vision_mode != axd::vision::VisionOffloadMode::Stream &&
      vision_mode != axd::vision::VisionOffloadMode::Vram) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (!ec && mm_sz > 0) {
      const uint64_t desired_vis = std::min<uint64_t>(mm_sz + (128ull << 20), 512ull << 20);
      if (desired_vis > vision_vram_reserve) ecfg.reserved_vram_after_engine += (desired_vis - vision_vram_reserve);
    }
  }
  if (const char* ef = getenv_bxd_vxd("BXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
    ecfg.exact_fp32_fitq = true;
  }
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng_ptr;
  {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, bound);
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
  }
  mf_holder.reset();
  auto& target_eng = *target_eng_ptr;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready in %.2f s (kv=%s, paged=%s, slots=%d, devs=%d%s, max_batch=%d, pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              vx::kv_mode_name(target_eng.kv_mode()),
              target_eng.uses_paged_kv() ? "yes" : "no",
              target_eng.max_slots(),
              target_eng.num_devices(),
              target_eng.is_tp2() ? "[TP2]" : (target_eng.is_pipeline_parallel() ? "[PP]" : ""),
              target_eng.stats().max_batch,
              target_eng.stats().pf_pinned_layers, bound.spec.n_layer,
              target_eng.stats().unpacked_i8_layers, bound.spec.n_layer);

  if (!prefill_only_lens.empty()) {
    const int warm_len = std::max(1, std::min(256, max_ctx));
    std::vector<int32_t> warm(static_cast<size_t>(warm_len), 101);
    (void)target_eng.prefill(warm, nullptr);
    for (int pf_len : prefill_only_lens) {
      if (pf_len <= 0) continue;
      if (pf_len > max_ctx) {
        vx::fail("bxd run: --prefill-only {} exceeds active --ctx {}", pf_len, max_ctx);
      }
      std::vector<int32_t> pf_toks(static_cast<size_t>(pf_len));
      for (int i = 0; i < pf_len; ++i) pf_toks[static_cast<size_t>(i)] = 100 + (i % 2048);
      double best_ms = 1e30;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, "prefill");
        target_eng.reset_kv();
        const auto t0 = std::chrono::steady_clock::now();
        (void)target_eng.prefill(pf_toks, nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best_ms = std::min(best_ms, ms);
      }
      std::printf("[PREFILL] tokens=%d best_of_%d_ms=%.2f tok_s=%.1f\n",
                  pf_len, reps, best_ms, pf_len * 1000.0 / best_ms);
    }
    if (prompt_files.empty()) return 0;
  }

  if (use_dflash && draft_mf) {
    const auto td0 = std::chrono::steady_clock::now();
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, device, max_ctx);
    draft_mf.reset();
    const auto td1 = std::chrono::steady_clock::now();
    std::printf("[DFLASH] Ready '%s' (%dL, B=%d, slots=%d, mask=%d, reserve=%.1f MiB) in %.2f s\n",
                dflash_eng->spec().name.c_str(),
                dflash_eng->spec().n_layer,
                dflash_eng->block_size(),
                dflash_eng->max_slots(),
                dflash_eng->spec().mask_token_id,
                drafter_vram_reserve / 1048576.0,
                std::chrono::duration<double>(td1 - td0).count());
  } else if (use_companion && draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft_rw->spec, hw, splan, max_ctx, kv_q8, vram_margin_bytes);
    axd::engine::EngineConfig decfg = ecfg;
    decfg.max_slots = 1;
    decfg.enable_paged_kv = false;
    decfg.reserved_vram_after_engine = vision_vram_reserve;
    draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft_rw, dplan, decfg);
    draft_rw.reset();
    draft_mf.reset();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    const auto tv0 = std::chrono::steady_clock::now();
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vcfg.vram_margin_bytes = vram_margin_bytes;
    vcfg.max_soft_tokens = vision_tokens;
    if (target_eng.spec().family == axd::model::Family::Gemma4) {
      vcfg.max_soft_tokens_cap = target_eng.stats().max_batch;
    }
    vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
    if (vision_eng->spec().text_hidden_size != target_eng.spec().n_embd) {
      vx::fail("vision mmproj text_hidden_size ({}) != target n_embd ({})",
               vision_eng->spec().text_hidden_size, target_eng.spec().n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }
  if (!image_paths.empty() && !vision_eng) {
    vx::fail("bxd run: --image requires --mmproj <vision.gguf>");
  }

  std::vector<axd::vision::VisionEncodeResult> cli_encoded_images;
  if (vision_eng && !image_paths.empty()) {
    cli_encoded_images.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
      const auto rgb = axd::vision::load_image_from_source(ip, /*allow_local_files=*/true, /*allow_remote_urls=*/true);
      auto er = vision_eng->encode_rgb(rgb);
      std::printf("[VISION] Encoded '%s' (%dx%d -> grid %dx%d, %d tokens, pre=%.1f ms, enc=%.1f ms)\n",
                  ip.c_str(), rgb.width, rgb.height, er.grid_h, er.grid_w, er.num_merged_tokens,
                  er.preprocess_ms, er.encode_ms);
      cli_encoded_images.push_back(std::move(er));
    }
  }

  const auto chat_style = axd::server::detect_chat_template_style(bound.spec.family, tok);
  std::vector<int32_t> extra_eos = axd::server::collect_family_extra_eos(bound.spec.family, chat_style, tok);
  int32_t muse_start_id = -1, muse_eom_id = -1, muse_msg_id = -1;
  axd::server::Gemma4ControlTokens g4_ctrl;
  if (bound.spec.family == axd::model::Family::MuseGlimmer) {
    muse_start_id = tok.find_token_id("<|start|>");
    muse_eom_id = tok.find_token_id("<|eom|>");
    muse_msg_id = tok.find_token_id("<|message|>");
  } else if (bound.spec.family == axd::model::Family::Gemma4) {
    g4_ctrl.channel_open_id = tok.find_token_id("<|channel>");
    g4_ctrl.channel_close_id = tok.find_token_id("<channel|>");
    g4_ctrl.tool_call_open_id = tok.find_token_id("<|tool_call>");
    g4_ctrl.tool_call_close_id = tok.find_token_id("<tool_call|>");
    g4_ctrl.tool_resp_open_id = tok.find_token_id("<|tool_response>");
    g4_ctrl.tool_resp_close_id = tok.find_token_id("<tool_response|>");
    g4_ctrl.quote_escape_id = tok.find_token_id("<|\"|>");
  }
  std::vector<int32_t> all_end_toks = extra_eos;
  if (tok.eos_id() >= 0 && std::find(all_end_toks.begin(), all_end_toks.end(), tok.eos_id()) == all_end_toks.end()) {
    all_end_toks.push_back(tok.eos_id());
  }

  std::shared_ptr<const axd::spec::VocabByteTrie> vocab_trie;

  auto format_one_prompt = [&](const std::string& raw_text,
                               const std::string& jschema,
                               std::string& out_route_tag,
                               axd::server::MuseInitialChannel& out_muse_chan) -> std::string {
    std::string formatted = raw_text;
    out_route_tag = "raw";
    out_muse_chan = axd::server::MuseInitialChannel::User;
    if (use_chat) {
      const bool already_wrapped = axd::server::is_prompt_already_wrapped(chat_style, formatted);
      if (!already_wrapped) {
        std::string user_body = formatted;
        if (!cli_encoded_images.empty()) {
          std::string prefix;
          for (size_t k = 0; k < cli_encoded_images.size(); ++k) {
            prefix += axd::server::kImagePlaceholderSentinel;
          }
          user_body = prefix + user_body;
        }
        axd::server::ChatMessage um;
        um.role = "user";
        um.content = user_body;
        um.images = image_paths;
        std::vector<axd::server::ChatMessage> msgs = {std::move(um)};

        const bool has_schema = !jschema.empty();
        bool think_on = false;
        if (bound.spec.family == axd::model::Family::MuseGlimmer) {
          if (has_schema || reasoning_effort == "none" || reasoning_effort == "off") {
            think_on = false;
          } else if (reasoning_effort == "auto") {
            think_on = axd::server::should_use_muse_thinking_auto(msgs, has_schema);
          } else {
            think_on = true;
          }
          out_route_tag = think_on ? "to=self" : "to=user";
        } else {
          think_on = (!has_schema && reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
          out_route_tag = axd::model::family_name(bound.spec.family);
        }
        axd::server::ChatFormatOptions fopts;
        fopts.enable_thinking = think_on;
        fopts.reasoning_effort = reasoning_effort;
        fopts.response_schema_json = jschema;
        fopts.template_style = chat_style;
        formatted = axd::server::format_chat_messages(bound.spec.family, msgs, fopts, &out_muse_chan);
      }
    } else if (!cli_encoded_images.empty()) {
      const std::string_view raw_ph = (bound.spec.family == axd::model::Family::Gemma4) ? "<|image|>" : "<|patch|>";
      if (formatted.find(raw_ph) == std::string::npos) {
        std::string prefix;
        for (size_t k = 0; k < cli_encoded_images.size(); ++k) prefix.append(raw_ph);
        formatted = prefix + formatted;
      }
    }
    return formatted;
  };

  if (draft_eng != nullptr && concurrency > 1) {
    vx::fail("bxd run: --parallel {} is not supported with a companion Dense drafter (use --parallel 1 or a DFlash drafter)",
             concurrency);
  }

  for (float temp : temps) {
    for (const auto& c : cases) {
      const int req_count = (concurrency > 1)
                                ? std::max(concurrency, static_cast<int>(c.batch_items.size()))
                                : static_cast<int>(c.batch_items.size());
      const bool run_batched = (req_count > 1) && (draft_eng == nullptr);

      if (run_batched) {
        const int batch_slots = std::min(target_eng.max_slots(), req_count);
        std::vector<std::unique_ptr<axd::spec::JsonSchemaGrammar>> item_grammars(static_cast<size_t>(req_count));
        std::vector<std::vector<int32_t>> item_prompts(static_cast<size_t>(req_count));
        std::vector<std::vector<axd::engine::MultimodalEmbedSpan>> item_mms(static_cast<size_t>(req_count));
        std::string route_tag = "raw";

        for (int bi = 0; bi < req_count; ++bi) {
          const auto& item = c.batch_items[static_cast<size_t>(bi) % c.batch_items.size()];
          axd::server::MuseInitialChannel mchan = axd::server::MuseInitialChannel::User;
          const std::string fmt_p = format_one_prompt(item.text, item.json_schema, route_tag, mchan);
          auto pids = tok.encode(fmt_p);
          if (vision_eng && !cli_encoded_images.empty()) {
            std::vector<int32_t> exp_ids;
            axd::server::expand_vision_placeholders(pids, cli_encoded_images, vision_eng->spec(),
                                                    exp_ids, item_mms[static_cast<size_t>(bi)]);
            pids = std::move(exp_ids);
          }
          if (!item.json_schema.empty()) {
            if (!vocab_trie) vocab_trie = axd::spec::VocabByteTrie::build(tok);
            item_grammars[static_cast<size_t>(bi)] =
                std::make_unique<axd::spec::JsonSchemaGrammar>(item.json_schema, vocab_trie, all_end_toks);
          }
          item_prompts[static_cast<size_t>(bi)] = std::move(pids);
        }

        auto make_batch_specs = [&](int tok_cap, uint64_t seed_base) {
          std::vector<axd::spec::BatchRequestSpec> specs;
          specs.reserve(static_cast<size_t>(req_count));
          for (int bi = 0; bi < req_count; ++bi) {
            const int avail = max_ctx - static_cast<int>(item_prompts[static_cast<size_t>(bi)].size()) - 16;
            if (avail < 1) {
              vx::fail("bxd run: batch item {} prompt ({} tokens) exceeds --ctx {}",
                       bi, item_prompts[static_cast<size_t>(bi)].size(), max_ctx);
            }
            axd::spec::BatchRequestSpec br;
            br.request_id = static_cast<uint64_t>(bi + 1);
            br.prompt = item_prompts[static_cast<size_t>(bi)];
            br.max_new_tokens = std::min(tok_cap, avail);
            br.eos_id = tok.eos_id();
            br.cfg.window_size = (drafter_arg == "none") ? 1 : spec_m;
            br.cfg.temperature = temp;
            const bool has_g = (item_grammars[static_cast<size_t>(bi)] != nullptr);
            const bool active_rel = (!no_relax) && (temp <= 0.0f) && (!has_g) && (drafter_arg != "none") &&
                                    (relax_r > 0.0f || relax_r_prose > 0.0f);
            br.cfg.relax_r = active_rel ? relax_r : 0.0f;
            br.cfg.relax_r_prose = active_rel ? relax_r_prose : 0.0f;
            br.cfg.adaptive_relax = true;
            br.cfg.seed = seed_base + static_cast<uint64_t>(bi) * 1315423911ULL;
            br.cfg.extra_eos_ids = extra_eos;
            br.cfg.grammar = item_grammars[static_cast<size_t>(bi)].get();
            br.cfg.tokenizer = &tok;
            br.cfg.mm_spans = item_mms[static_cast<size_t>(bi)];
            specs.push_back(std::move(br));
          }
          return specs;
        };

        axd::spec::MultiSlotSchedulerConfig sched_cfg;
        sched_cfg.max_parallel_slots = batch_slots;
        sched_cfg.prefill_chunk_tokens = prefill_chunk;

        auto check_batch_summary_or_fail = [&](const axd::spec::BatchRunSummary& sum, const char* phase) {
          for (size_t i = 0; i < sum.results.size(); ++i) {
            const auto& sr = sum.results[i];
            if (sr.failed) {
              vx::fail("bxd run ({} {}): batch request #{} failed{}: {}",
                       c.label, phase, i,
                       sr.kv_exhausted ? " [KV pool exhausted]" : "",
                       sr.error_message.empty() ? "unknown error" : sr.error_message);
            }
          }
        };

        if (reps > 1) {
          target_eng.reset_kv();
          if (dflash_eng) dflash_eng->reset_kv();
          const auto warm_sum = axd::spec::run_batch_speculative(
              target_eng, dflash_eng.get(), make_batch_specs(std::min(16, max_tokens), 999), sched_cfg);
          check_batch_summary_or_fail(warm_sum, "warmup");
        }

        axd::spec::BatchRunSummary best_sum;
        double best_agg_tps = -1.0;
        for (int r = 0; r < reps; ++r) {
          cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, c.label.c_str());
          target_eng.reset_kv();
          if (dflash_eng) dflash_eng->reset_kv();
          auto sum = axd::spec::run_batch_speculative(
              target_eng, dflash_eng.get(), make_batch_specs(max_tokens, 42 + static_cast<uint64_t>(r) * 1000), sched_cfg);
          check_batch_summary_or_fail(sum, "measure");
          if (sum.aggregate_tok_per_sec() > best_agg_tps) {
            best_agg_tps = sum.aggregate_tok_per_sec();
            best_sum = std::move(sum);
          }
        }

        uint64_t sum_slot_rounds = 0;
        uint64_t sum_relaxed = 0;
        for (const auto& sr : best_sum.results) {
          sum_slot_rounds += sr.rounds;
          sum_relaxed += sr.relaxed_accepts;
        }
        const double mean_tau = best_sum.mean_slot_tau(sum_slot_rounds);
        const std::string lossless_str = (geglu_skip > 0.0) ? "geglu-sparse"
                                         : (sum_relaxed > 0 ? "relaxed" : "yes");
        const std::string sample0 = best_sum.results.empty() ? "" : tok.decode(best_sum.results[0].tokens, true);
        std::printf("\n--- Sample Output [slot 0 of %d | %s | T=%.1f] ---\n%s\n--------------\n",
                    req_count, c.label.c_str(), temp, sample0.c_str());
        std::printf("[BATCH-RESULT] case=%s | c=%d (slots=%d) | route=%s | T=%.1f | prompt_tot=%llu (radix_hit=%llu) | gen_tot=%llu tok / %.2f ms | agg_best_of_%d=%.2f tok/s (per_slot=%.2f tok/s) | ticks=%llu | E[tau]=%.2f | kv=%s | lossless=%s\n",
                    c.label.c_str(), req_count, batch_slots, route_tag.c_str(), temp,
                    static_cast<unsigned long long>(best_sum.total_prompt_tokens),
                    static_cast<unsigned long long>(best_sum.total_reused_prefix_tokens),
                    static_cast<unsigned long long>(best_sum.total_generated_tokens),
                    best_sum.wall_ms, reps,
                    best_sum.aggregate_tok_per_sec(),
                    best_sum.aggregate_tok_per_sec() / std::max(1, batch_slots),
                    static_cast<unsigned long long>(best_sum.total_decode_ticks),
                    mean_tau,
                    vx::kv_mode_name(target_eng.kv_mode()),
                    lossless_str.c_str());
        continue;
      }

      const size_t n_seq_items = c.batch_items.empty() ? 1 : c.batch_items.size();
      for (size_t item_i = 0; item_i < n_seq_items; ++item_i) {
        const std::string& item_text = c.batch_items.empty() ? c.text : c.batch_items[item_i].text;
        const std::string& item_schema = c.batch_items.empty() ? c.json_schema : c.batch_items[item_i].json_schema;
        const std::string item_label =
            (n_seq_items > 1) ? (c.label + "#" + std::to_string(item_i)) : c.label;

        std::string route_tag = "raw";
        axd::server::MuseInitialChannel muse_init_chan = axd::server::MuseInitialChannel::User;
        const std::string formatted = format_one_prompt(item_text, item_schema, route_tag, muse_init_chan);

        auto prompt_ids = tok.encode(formatted);
        std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;
        if (vision_eng && !cli_encoded_images.empty()) {
          std::vector<int32_t> expanded_ids;
          axd::server::expand_vision_placeholders(prompt_ids, cli_encoded_images, vision_eng->spec(),
                                                  expanded_ids, mm_spans);
          prompt_ids = std::move(expanded_ids);
        }
        const int avail_gen = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
        if (avail_gen < 1) {
          vx::fail("bxd run: prompt length ({} tokens) exceeds --ctx {}", prompt_ids.size(), max_ctx);
        }
        const int eff_max_tokens = std::min(max_tokens, avail_gen);

        std::unique_ptr<axd::spec::JsonSchemaGrammar> grammar;
        if (!item_schema.empty()) {
          if (!vocab_trie) vocab_trie = axd::spec::VocabByteTrie::build(tok);
          grammar = std::make_unique<axd::spec::JsonSchemaGrammar>(item_schema, vocab_trie, all_end_toks);
        }

        axd::spec::SpecConfig scfg;
        scfg.window_size = (drafter_arg == "none") ? 1 : spec_m;
        scfg.temperature = temp;
        const bool active_relax = (!no_relax) && (temp <= 0.0f) && (!grammar) && (drafter_arg != "none") && (relax_r > 0.0f || relax_r_prose > 0.0f);
        scfg.relax_r = active_relax ? relax_r : 0.0f;
        scfg.relax_r_prose = active_relax ? relax_r_prose : 0.0f;
        scfg.adaptive_relax = true;
        scfg.extra_eos_ids = extra_eos;
        scfg.grammar = grammar.get();
        scfg.tokenizer = &tok;
        scfg.mm_spans = mm_spans;

        if (reps > 1) {
          scfg.seed = 999;
          const auto warm_res = axd::spec::generate_speculative(
              target_eng, draft_eng.get(), prompt_ids, std::min(16, eff_max_tokens), tok.eos_id(), scfg, dflash_eng.get());
          if (warm_res.failed) {
            vx::fail("bxd run ({} warmup): inference failed{}: {}",
                     item_label, warm_res.kv_exhausted ? " [KV pool exhausted]" : "",
                     warm_res.error_message.empty() ? "unknown error" : warm_res.error_message);
          }
        }

        axd::spec::SpecResult best_res;
        double best_tps = -1.0;
        for (int r = 0; r < reps; ++r) {
          cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, item_label.c_str());
          scfg.seed = 42 + static_cast<uint64_t>(r);
          auto res = axd::spec::generate_speculative(
              target_eng, draft_eng.get(), prompt_ids, eff_max_tokens, tok.eos_id(), scfg, dflash_eng.get());
          if (res.failed) {
            vx::fail("bxd run ({} measure): inference failed{}: {}",
                     item_label, res.kv_exhausted ? " [KV pool exhausted]" : "",
                     res.error_message.empty() ? "unknown error" : res.error_message);
          }
          if (res.tok_per_sec() > best_tps) {
            best_tps = res.tok_per_sec();
            best_res = std::move(res);
          }
        }

        std::string decoded;
        std::string decoded_thinking;
        if (bound.spec.family == axd::model::Family::MuseGlimmer && use_chat && !grammar) {
          axd::server::MuseOutputStreamParser mp(
              tok, muse_start_id, muse_eom_id, muse_msg_id, muse_init_chan);
          axd::server::MuseParsedChunk ch;
          for (int32_t tid : best_res.tokens) {
            if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
            mp.push_token(tid, ch);
            decoded_thinking += ch.reasoning_delta;
            decoded += ch.content_delta;
          }
          mp.finish(ch);
          decoded_thinking += ch.reasoning_delta;
          decoded += ch.content_delta;
        } else if (bound.spec.family == axd::model::Family::Gemma4 && use_chat && !grammar) {
          axd::server::Gemma4OutputStreamParser gp(&tok, g4_ctrl, /*parse_channels=*/true);
          axd::server::MuseParsedChunk ch;
          for (int32_t tid : best_res.tokens) {
            if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
            gp.push_token(tid, ch);
            decoded_thinking += ch.reasoning_delta;
            decoded += ch.content_delta;
          }
          gp.finish(ch);
          decoded_thinking += ch.reasoning_delta;
          decoded += ch.content_delta;
        } else {
          decoded = tok.decode(best_res.tokens, true);
        }
        bool schema_prefix_ok = false;
        bool schema_complete_ok = false;
        if (grammar) {
          auto st = grammar->start_state();
          schema_prefix_ok = grammar->step_bytes(st, decoded);
          schema_complete_ok = schema_prefix_ok && grammar->can_end(st);
        }

        std::string lossless_str = (geglu_skip > 0.0) ? "geglu-sparse-60%" : "yes";
        if (geglu_skip <= 0.0 && active_relax) {
          char rb[96];
          std::snprintf(rb, sizeof(rb), "relaxed(R=%.2f/%.2f,rel=%llu)",
                        scfg.relax_r, scfg.relax_r_prose,
                        static_cast<unsigned long long>(best_res.relaxed_accepts));
          lossless_str = rb;
        }
        if (!decoded_thinking.empty()) {
          std::printf("\n--- Thinking [%s] ---\n%s\n", item_label.c_str(), decoded_thinking.c_str());
        }
        std::printf("\n--- Output [%s | T=%.1f | guided=%s] ---\n%s\n--------------\n",
                    item_label.c_str(), temp, grammar ? "yes" : "no", decoded.c_str());
        std::printf("[RESULT] case=%s | route=%s | T=%.1f | guided=%s%s | prefill=%zu tok / %.2f ms (%.1f tok/s) | decode_best_of_%d=%zu tok / %.2f ms (%.2f tok/s) | E[tau]=%.2f (%llu rounds, draft=%.1f ms, sfx_byp=%llu, xw=%.1f ms, cpu=%.1f ms) | kv=%s | lossless=%s\n",
                    item_label.c_str(), route_tag.c_str(), temp,
                    grammar ? "yes" : "no",
                    grammar ? (schema_complete_ok ? "(valid-complete)" : (schema_prefix_ok ? "(valid-prefix)" : "(INVALID)")) : "",
                    prompt_ids.size(), best_res.prefill_ms,
                    best_res.prefill_ms > 0.0 ? (prompt_ids.size() * 1000.0 / best_res.prefill_ms) : 0.0,
                    reps, best_res.tokens.size(), best_res.gen_ms, best_res.tok_per_sec(),
                    best_res.mean_tau(), static_cast<unsigned long long>(best_res.rounds),
                    best_res.draft_ms,
                    static_cast<unsigned long long>(best_res.suffix_bypasses),
                    target_eng.stats().last_step_xwait_ms,
                    target_eng.stats().last_step_cpu_ms,
                    vx::kv_mode_name(target_eng.kv_mode()),
                    lossless_str.c_str());
      }
    }
  }
  return 0;
}

std::atomic<bool> g_chat_generating{false};
std::atomic<bool> g_chat_cancel_turn{false};
std::atomic<bool> g_chat_exit_requested{false};

void handle_chat_sigint(int) {
  if (g_chat_generating.load()) {
    g_chat_cancel_turn.store(true);
  } else {
    g_chat_exit_requested.store(true);
  }
}

#if defined(_WIN32)
BOOL WINAPI handle_chat_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
    if (g_chat_generating.load()) {
      g_chat_cancel_turn.store(true);
      return TRUE;
    }
    g_chat_exit_requested.store(true);
    return TRUE;
  }
  return FALSE;
}
#endif

bool enable_terminal_ansi_colors() {
  if (std::getenv("NO_COLOR") != nullptr) return false;
#if defined(_WIN32)
  HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
  if (h == INVALID_HANDLE_VALUE || h == nullptr) return false;
  DWORD mode = 0;
  if (!GetConsoleMode(h, &mode)) return false;
  (void)SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
  return true;
#else
  return ::isatty(STDOUT_FILENO) != 0;
#endif
}

bool read_terminal_line_utf8(std::string& out) {
  out.clear();
#if defined(_WIN32)
  HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
  DWORD mode = 0;
  if (hin != INVALID_HANDLE_VALUE && hin != nullptr && GetConsoleMode(hin, &mode)) {
    std::wstring wline;
    wchar_t wbuf[1024];
    while (true) {
      DWORD nread = 0;
      if (!ReadConsoleW(hin, wbuf, 1024, &nread, nullptr)) {
        return false;
      }
      if (nread == 0) {
        if (g_chat_exit_requested.load()) return false;
        return !wline.empty();
      }
      wline.append(wbuf, nread);
      if (!wline.empty() && wline.back() == L'\n') break;
    }
    while (!wline.empty() && (wline.back() == L'\n' || wline.back() == L'\r')) wline.pop_back();
    if (wline.empty()) return true;
    const int need = WideCharToMultiByte(CP_UTF8, 0, wline.data(), static_cast<int>(wline.size()), nullptr, 0, nullptr, nullptr);
    if (need > 0) {
      out.resize(static_cast<size_t>(need));
      (void)WideCharToMultiByte(CP_UTF8, 0, wline.data(), static_cast<int>(wline.size()), out.data(), need, nullptr, nullptr);
    }
    return true;
  }
#endif
  if (!std::getline(std::cin, out)) return false;
  if (!out.empty() && out.back() == '\r') out.pop_back();
  return true;
}

std::string strip_wrapping_quotes(std::string_view sv) {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
  if (sv.size() >= 2 &&
      ((sv.front() == '"' && sv.back() == '"') || (sv.front() == '\'' && sv.back() == '\''))) {
    sv = sv.substr(1, sv.size() - 2);
  }
  return std::string(sv);
}

int cmd_chat(int argc, char** argv) {
  std::string model_path;
  if (const char* em = getenv_bxd_vxd("BXD_MODEL", "VXD_MODEL")) model_path = em;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  std::vector<std::string> lora_specs;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  std::string system_prompt;
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  float min_p = 0.0f;
  float repeat_penalty = 1.0f;
  int max_tokens = axd::server::resolve_default_max_tokens();
  int max_ctx = 32768;
  bool auto_ctx = true;  // Default `--ctx auto` up to 32768!
  if (const char* ec = getenv_bxd_vxd("BXD_CTX", "VXD_CTX")) max_ctx = axd::cli::parse_ctx_flag(ec, "BXD_CTX", auto_ctx);
  int device = 0;
  std::vector<int> devices;
  std::vector<float> tensor_split;
  bool tensor_split_auto = true;
  bool pipeline_parallel = false;
  int threads = 0;
  int spec_m = 16;
  bool explicit_spec_m = false;
  bool force_paged_kv = false;
  bool kv_q8 = true;
  bool explicit_kv_mode = false;
  vx::KvMode kv_mode_flag = vx::KvMode::Int8;
  float relax_r = 0.0f;
  float relax_r_prose = 0.0f;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  std::string reasoning_effort = "auto";
  bool cli_positional_model_seen = false;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf("Usage: bxd chat [<model.gguf|dir|hf:org/repo>] [--model <path>] [--drafter <path|suffix|none>] [--no-drafter]\n"
                  "                [--mmproj <vision.gguf>] [--no-vision] [--lora <adapter.gguf[:scale]>] [--system \"...\"]\n"
                  "                [--ctx auto|32768] [--temp 0.0] [--max-tokens 4096] [--spec-m 16]\n"
                  "                [--kv-q8|--kv-f16|--kv-nvfp4|--kv-nvfp4-raw|--kv-mode <m>]\n"
                  "                [--device 0] [--devices 0,1] [--tensor-split auto|75,25] [--pp] [--reasoning-effort auto]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); explicit_drafter = true; no_drafter = (drafter_arg == "none"); }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); explicit_mmproj = true; no_vision = mmproj_path.empty(); }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = axd::cli::parse_int_flag(next(), "--vision-vram-layers", -1, 256);
    else if (a == "--vision-tokens") vision_tokens = axd::cli::parse_int_flag(next(), "--vision-tokens", 0, 16384);
    else if (a == "--system") system_prompt = std::string(next());
    else if (a == "--temp") temperature = axd::cli::parse_float_flag(next(), "--temp", 0.0f, 5.0f);
    else if (a == "--max-tokens") max_tokens = axd::cli::parse_int_flag(next(), "--max-tokens", 1, 1048576);
    else if (a == "--ctx") max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    else if (a == "--device") { device = axd::cli::parse_int_flag(next(), "--device", 0, 64); devices.clear(); }
    else if (a == "--devices") devices = parse_devices_csv(next());
    else if (a == "--tensor-split") tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    else if (a == "--pp") pipeline_parallel = true;
    else if (a == "--threads") threads = axd::cli::parse_int_flag(next(), "--threads", 0, 1024);
    else if (a == "--spec-m") { spec_m = axd::cli::parse_int_flag(next(), "--spec-m", 1, 32); explicit_spec_m = true; }
    else if (a == "--paged-kv") force_paged_kv = true;
    else if (a == "--vram-margin-mb") vram_margin_bytes = axd::cli::parse_u64_flag(next(), "--vram-margin-mb", 0, 1048576) * 1024ull * 1024ull;
    else if (a == "--relax") relax_r = axd::cli::parse_float_flag(next(), "--relax", 0.0f, 10.0f);
    else if (a == "--relax-prose") relax_r_prose = axd::cli::parse_float_flag(next(), "--relax-prose", 0.0f, 10.0f);
    else if (a == "--no-relax") { relax_r = 0.0f; relax_r_prose = 0.0f; }
    else if (a == "--kv-q8") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::Int8; }
    else if (a == "--kv-f16") { kv_q8 = false; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::F16; }
    else if (a == "--kv-nvfp4") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4Fwht; }
    else if (a == "--kv-nvfp4-raw") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4; }
    else if (a == "--kv-mode") { kv_mode_flag = vx::parse_kv_mode_str(next()); explicit_kv_mode = true; kv_q8 = (kv_mode_flag != vx::KvMode::F16); }
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string_view> kChatFlags = {
          "--model", "--drafter", "--no-drafter", "--mmproj", "--no-vision", "--lora", "--vision-mode",
          "--vision-vram-layers", "--vision-tokens", "--system", "--temp", "--max-tokens", "--ctx",
          "--device", "--devices", "--tensor-split", "--pp", "--threads", "--spec-m", "--paged-kv",
          "--vram-margin-mb", "--relax", "--relax-prose", "--no-relax", "--kv-q8", "--kv-f16",
          "--kv-nvfp4", "--kv-nvfp4-raw", "--kv-mode", "--reasoning-effort", "--help"};
      fail_unknown_flag("bxd chat", a, kChatFlags);
    }
  }
  (void)tensor_split_auto;
  if (!devices.empty()) device = devices[0];
  if (model_path.empty()) vx::fail("bxd chat: specify a model path, directory, or hf:org/repo (or --model <path>)");
  if (!auto_ctx && max_ctx < 128) vx::fail("bxd chat: --ctx must be >= 128");
  const vx::KvMode eff_kv_mode = resolve_cli_kv_mode(explicit_kv_mode, kv_mode_flag, kv_q8);
  kv_q8 = (eff_kv_mode != vx::KvMode::F16);

  vx::probe::Options po;
  if (devices.empty()) po.devices = {device};
  else {
    for (int d : devices) {
      if (std::find(po.devices.begin(), po.devices.end(), d) == po.devices.end()) po.devices.push_back(d);
    }
  }
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  auto hw = build_effective_hw_envelope(pr, devices, pipeline_parallel, tensor_split);
  (void)resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                mmproj_path, explicit_mmproj, no_vision, hw.vram_free_bytes);
  if (!explicit_spec_m && drafter_arg != "none" &&
      (hw.is_unified || (hw.cc_major >= 12 && hw.vram_total_bytes >= (22ull << 30) && hw.gddr_bw_gbs > 0.0 && hw.gddr_bw_gbs < 400.0))) {
    spec_m = 32;
  }

  auto mf_holder = std::make_unique<vx::gguf::ModelFiles>(
      vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path)));
  const auto bound = axd::model::bind_dense_gguf(*mf_holder);
  axd::tok::Tokenizer tok(axd::tok::load_vocab_from_gguf(*mf_holder));

  axd::model::BoundLoraSet lora_set;
  for (const auto& ls : lora_specs) {
    const auto [lpath, lscale] = axd::model::parse_lora_cli_spec(ls);
    axd::model::append_lora_gguf(lora_set, bound.spec, vx::platform::utf8_path(lpath), lscale);
    std::printf("[LORA] Loaded adapter '%s' (scale=%.3f, total_pairs=%zu)\n",
                lpath.c_str(), lscale, lora_set.total_pairs);
  }

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  bool use_dflash = false;

  const int eff_spec_m = (drafter_arg == "none") ? 1 : spec_m;
  uint64_t drafter_vram_reserve = 0;
  const bool has_drafter_path = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
  const bool use_companion = (eff_spec_m > 1) && has_drafter_path;
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(
        vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, 1);
    } else {
      const auto d_bound = axd::model::bind_dense_gguf(*draft_mf);
      drafter_vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
      draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*draft_mf, d_bound));
    }
  }

  uint64_t vision_vram_reserve = 0;
  if (!mmproj_path.empty()) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (vision_mode == axd::vision::VisionOffloadMode::Vram) {
      if (!ec && mm_sz > 0) vision_vram_reserve = mm_sz + (256ull * 1024 * 1024);
    } else {
      vision_vram_reserve = (bound.spec.family == axd::model::Family::MuseGlimmer)
                                ? (384ull * 1024 * 1024)
                                : (320ull * 1024 * 1024);
    }
  }

  std::vector<float> resolved_tp_split = tensor_split;

  if (auto_ctx) {
    axd::plan::PlanOptions auto_po;
    auto_po.spec_window_m = eff_spec_m;
    auto_po.parallel_slots = 1;
    auto_po.set_kv_mode(eff_kv_mode);
    auto_po.vision_vram_bytes = vision_vram_reserve;
    auto_po.wddm_margin_bytes = vram_margin_bytes;
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      if (use_dflash && draft_mf) return axd::spec::estimate_dflash_vram_bytes(*draft_mf, cand_ctx, eff_kv_mode, 1);
      return drafter_vram_reserve;
    };
    auto tp2_ctx_fits = [&](int cand_ctx) -> bool {
      return tp2_candidate_fits_both_gpus(pr, devices, pipeline_parallel, bound.spec, cand_ctx, eff_kv_mode,
                                          1, drafter_for_ctx(cand_ctx) + vision_vram_reserve, tensor_split);
    };
    max_ctx = axd::plan::recommend_auto_context_length(bound.spec, hw, auto_po, drafter_for_ctx, 32768, tp2_ctx_fits);
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, 1);
    }
    std::printf("[CTX] Auto-selected --ctx %d for %s (kv=%s)\n",
                max_ctx, hw.gpu_name.c_str(), vx::kv_mode_name(eff_kv_mode));
  }

  const auto final_tp2_dec = refine_tp2_hw_and_split(
      pr, devices, pipeline_parallel, bound.spec, max_ctx, eff_kv_mode, 1,
      drafter_vram_reserve + vision_vram_reserve, tensor_split, hw, resolved_tp_split);
  validate_tp2_fit_or_fail(pr, devices, pipeline_parallel, final_tp2_dec, max_ctx, 1, eff_kv_mode);

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = eff_spec_m;
  popts.set_kv_mode(eff_kv_mode);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  const auto splan = axd::plan::build_split_plan(bound.spec, hw, popts);
  if ((use_dflash || use_companion) && splan.drafter_vram_bytes == 0) {
    std::printf("[DRAFTER] Insufficient VRAM for '%s' at --ctx %d; falling back to suffix drafter\n",
                drafter_arg.c_str(), max_ctx);
    use_dflash = false;
    draft_mf.reset();
    draft_rw.reset();
    drafter_vram_reserve = 0;
  }

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices;
  ecfg.tensor_split = resolved_tp_split;
  ecfg.pipeline_parallel = pipeline_parallel;
  ecfg.max_context = max_ctx;
  ecfg.cpu_threads = threads;
  ecfg.explicit_kv_mode = true;
  ecfg.kv_mode = eff_kv_mode;
  ecfg.max_slots = 1;
  ecfg.enable_paged_kv = force_paged_kv;
  ecfg.lora = lora_set.empty() ? nullptr : &lora_set;
  ecfg.reserved_vram_after_engine = drafter_vram_reserve + vision_vram_reserve;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng_ptr;
  {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, bound);
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
  }
  mf_holder.reset();
  auto& target_eng = *target_eng_ptr;

  if (use_dflash && draft_mf) {
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, device, max_ctx);
    draft_mf.reset();
  } else if (use_companion && draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft_rw->spec, hw, splan, max_ctx, kv_q8, vram_margin_bytes);
    axd::engine::EngineConfig decfg = ecfg;
    decfg.reserved_vram_after_engine = vision_vram_reserve;
    draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft_rw, dplan, decfg);
    draft_rw.reset();
    draft_mf.reset();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vcfg.vram_margin_bytes = vram_margin_bytes;
    vcfg.max_soft_tokens = vision_tokens;
    if (target_eng.spec().family == axd::model::Family::Gemma4) {
      vcfg.max_soft_tokens_cap = target_eng.stats().max_batch;
    }
    vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
  }

  const auto chat_style = axd::server::detect_chat_template_style(bound.spec.family, tok);
  const std::vector<int32_t> extra_eos = axd::server::collect_family_extra_eos(bound.spec.family, chat_style, tok);
  int32_t muse_start_id = -1, muse_eom_id = -1, muse_msg_id = -1;
  axd::server::Gemma4ControlTokens g4_ctrl;
  if (bound.spec.family == axd::model::Family::MuseGlimmer) {
    muse_start_id = tok.find_token_id("<|start|>");
    muse_eom_id = tok.find_token_id("<|eom|>");
    muse_msg_id = tok.find_token_id("<|message|>");
  } else if (bound.spec.family == axd::model::Family::Gemma4) {
    g4_ctrl.channel_open_id = tok.find_token_id("<|channel>");
    g4_ctrl.channel_close_id = tok.find_token_id("<channel|>");
    g4_ctrl.tool_call_open_id = tok.find_token_id("<|tool_call>");
    g4_ctrl.tool_call_close_id = tok.find_token_id("<tool_call|>");
    g4_ctrl.tool_resp_open_id = tok.find_token_id("<|tool_response>");
    g4_ctrl.tool_resp_close_id = tok.find_token_id("<tool_response|>");
    g4_ctrl.quote_escape_id = tok.find_token_id("<|\"|>");
  }

  const bool ansi = enable_terminal_ansi_colors();
  const char* c_reset = ansi ? "\x1b[0m" : "";
  const char* c_user = ansi ? "\x1b[1;36m" : "";
  const char* c_asst = ansi ? "\x1b[1;32m" : "";
  const char* c_dim = ansi ? "\x1b[2;37m" : "";
  const char* c_warn = ansi ? "\x1b[33m" : "";

  std::vector<axd::server::ChatMessage> history;
  if (!system_prompt.empty()) {
    axd::server::ChatMessage sm;
    sm.role = "system";
    sm.content = system_prompt;
    history.push_back(std::move(sm));
  }
  std::vector<std::shared_ptr<const axd::vision::VisionEncodeResult>> conv_images;
  std::vector<std::shared_ptr<const axd::vision::VisionEncodeResult>> pending_turn_images;
  std::vector<std::string> pending_turn_image_srcs;
  std::vector<int32_t> cached_kv_tokens;
  axd::spec::SpecResult last_res;
  int last_prompt_len = 0;

  g_chat_generating.store(false);
  g_chat_cancel_turn.store(false);
  g_chat_exit_requested.store(false);
  std::signal(SIGINT, handle_chat_sigint);
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_chat_win_ctrl, TRUE);
#endif

  std::printf("\n%s[BXD CHAT v0.4.0]%s Model='%s' | kv=%s | ctx=%d | spec_m=%d | Ctrl+C cancels generation\n",
              c_asst, c_reset, bound.spec.name.c_str(), vx::kv_mode_name(target_eng.kv_mode()), max_ctx, eff_spec_m);
  std::printf("%sType /help for slash commands, end line with \\ or wrap with \"\"\" for multiline input.%s\n",
              c_dim, c_reset);

  auto run_generation_turn = [&](bool revert_last_user_on_overflow = false) {
    bool think_on = false;
    if (bound.spec.family == axd::model::Family::MuseGlimmer) {
      if (reasoning_effort == "none" || reasoning_effort == "off") think_on = false;
      else if (reasoning_effort == "auto") think_on = axd::server::should_use_muse_thinking_auto(history, false);
      else think_on = true;
    } else {
      think_on = (reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
    }

    axd::server::ChatFormatOptions fopts;
    fopts.enable_thinking = think_on;
    fopts.reasoning_effort = reasoning_effort;
    fopts.template_style = chat_style;

    axd::server::MuseInitialChannel muse_chan = axd::server::MuseInitialChannel::User;
    std::vector<int32_t> prompt_ids;
    std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;

    // Non-destructive rolling context trim: probe on temporary copies first so an oversized new input
    // NEVER wipes prior conversation history or attached images!
    auto cand_hist = history;
    auto cand_imgs = conv_images;
    int trimmed_turns = 0;
    while (true) {
      const std::string formatted = axd::server::format_chat_messages(bound.spec.family, cand_hist, fopts, &muse_chan);
      prompt_ids = tok.encode(formatted);
      mm_spans.clear();
      if (vision_eng && !cand_imgs.empty()) {
        std::vector<int32_t> exp_ids;
        axd::server::expand_vision_placeholders(prompt_ids, cand_imgs, vision_eng->spec(), exp_ids, mm_spans);
        prompt_ids = std::move(exp_ids);
      }
      if (static_cast<int>(prompt_ids.size()) + 64 <= max_ctx) break;
      const size_t first_non_sys = (!cand_hist.empty() && cand_hist[0].role == "system") ? 1 : 0;
      if (cand_hist.size() <= first_non_sys + 1) {
        std::printf("%s[CHAT] Input (%zu tokens) exceeds --ctx %d; existing conversation preserved.%s\n",
                    c_warn, prompt_ids.size(), max_ctx, c_reset);
        if (revert_last_user_on_overflow && !history.empty() && history.back().role == "user") {
          const size_t n_rev_imgs = history.back().images.size();
          history.pop_back();
          if (n_rev_imgs > 0 && n_rev_imgs <= conv_images.size()) {
            conv_images.resize(conv_images.size() - n_rev_imgs);
          }
        }
        return;
      }
      // Drop oldest user (+ assistant) turn in temporary candidate copy:
      size_t drop_imgs = cand_hist[first_non_sys].images.size();
      cand_hist.erase(cand_hist.begin() + static_cast<ptrdiff_t>(first_non_sys));
      if (first_non_sys < cand_hist.size() && cand_hist[first_non_sys].role == "assistant") {
        drop_imgs += cand_hist[first_non_sys].images.size();
        cand_hist.erase(cand_hist.begin() + static_cast<ptrdiff_t>(first_non_sys));
      }
      if (drop_imgs > 0 && drop_imgs <= cand_imgs.size()) {
        cand_imgs.erase(cand_imgs.begin(), cand_imgs.begin() + static_cast<ptrdiff_t>(drop_imgs));
      }
      ++trimmed_turns;
    }
    if (trimmed_turns > 0) {
      history = std::move(cand_hist);
      conv_images = std::move(cand_imgs);
      cached_kv_tokens.clear();
      std::printf("%s[CHAT] Context window trimmed %d oldest turn(s) to stay within --ctx %d.%s\n",
                  c_warn, trimmed_turns, max_ctx, c_reset);
    }

    const int avail_gen = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
    const int eff_max = std::min(max_tokens, std::max(1, avail_gen));

    size_t lcp = 0;
    const size_t max_lcp = std::min(cached_kv_tokens.size(), prompt_ids.size() > 0 ? prompt_ids.size() - 1 : 0);
    while (lcp < max_lcp && cached_kv_tokens[lcp] == prompt_ids[lcp]) ++lcp;

    const bool is_muse = (bound.spec.family == axd::model::Family::MuseGlimmer);
    const bool is_gemma4 = (bound.spec.family == axd::model::Family::Gemma4);
    std::unique_ptr<axd::server::MuseOutputStreamParser> muse_p;
    std::unique_ptr<axd::server::Gemma4OutputStreamParser> g4_p;
    std::unique_ptr<axd::server::TagOutputStreamParser> tag_p;
    axd::tok::StreamDecoder raw_dec(tok);
    if (is_muse) {
      muse_p = std::make_unique<axd::server::MuseOutputStreamParser>(
          tok, muse_start_id, muse_eom_id, muse_msg_id, muse_chan);
    } else if (is_gemma4) {
      g4_p = std::make_unique<axd::server::Gemma4OutputStreamParser>(&tok, g4_ctrl, true);
    } else {
      tag_p = std::make_unique<axd::server::TagOutputStreamParser>(true);
    }

    std::string acc_reply;
    std::string acc_thought;
    bool printed_think_hdr = false;
    bool printed_reply_hdr = false;

    auto print_chunk = [&](const axd::server::MuseParsedChunk& ch) {
      if (!ch.reasoning_delta.empty()) {
        if (!printed_think_hdr) {
          std::printf("\n%s[Thinking] ", c_dim);
          printed_think_hdr = true;
        }
        acc_thought += ch.reasoning_delta;
        std::fwrite(ch.reasoning_delta.data(), 1, ch.reasoning_delta.size(), stdout);
        std::fflush(stdout);
      }
      if (!ch.content_delta.empty()) {
        if (!printed_reply_hdr) {
          if (printed_think_hdr) std::printf("%s\n\n", c_reset);
          else std::printf("\n");
          std::printf("%sAssistant>%s ", c_asst, c_reset);
          printed_reply_hdr = true;
        }
        acc_reply += ch.content_delta;
        std::fwrite(ch.content_delta.data(), 1, ch.content_delta.size(), stdout);
        std::fflush(stdout);
      }
    };

    axd::spec::SpecConfig scfg;
    scfg.window_size = eff_spec_m;
    scfg.temperature = temperature;
    scfg.top_p = top_p;
    scfg.top_k = top_k;
    scfg.min_p = min_p;
    scfg.repetition_penalty = repeat_penalty;
    scfg.relax_r = (temperature <= 0.0f) ? relax_r : 0.0f;
    scfg.relax_r_prose = (temperature <= 0.0f) ? relax_r_prose : 0.0f;
    scfg.extra_eos_ids = extra_eos;
    scfg.tokenizer = &tok;
    scfg.reuse_prefix_len = static_cast<int>(lcp);
    scfg.preserve_kv_on_exit = true;
    scfg.mm_spans = std::move(mm_spans);
    scfg.is_cancelled = [&]() -> bool { return g_chat_cancel_turn.load(); };
    scfg.on_token = [&](int32_t tid) -> bool {
      if (g_chat_cancel_turn.load()) return false;
      axd::server::MuseParsedChunk ch;
      if (muse_p) {
        muse_p->push_token(tid, ch);
      } else if (g4_p) {
        g4_p->push_token(tid, ch);
      } else {
        const std::string p = raw_dec.push(tid, false);
        if (!p.empty()) tag_p->push_text(p, ch);
      }
      print_chunk(ch);
      return !g_chat_cancel_turn.load();
    };

    g_chat_cancel_turn.store(false);
    g_chat_generating.store(true);
    last_prompt_len = static_cast<int>(prompt_ids.size());
    last_res = axd::spec::generate_speculative(
        target_eng, draft_eng.get(), prompt_ids, eff_max, tok.eos_id(), scfg, dflash_eng.get());
    g_chat_generating.store(false);
    const bool was_cancelled = g_chat_cancel_turn.exchange(false) || last_res.cancelled;

    {
      axd::server::MuseParsedChunk tail;
      if (muse_p) muse_p->finish(tail);
      else if (g4_p) g4_p->finish(tail);
      else {
        const std::string rem = raw_dec.flush();
        if (!rem.empty()) {
          axd::server::MuseParsedChunk c0;
          tag_p->push_text(rem, c0);
          print_chunk(c0);
        }
        tag_p->finish(tail);
      }
      print_chunk(tail);
    }
    if (printed_think_hdr && !printed_reply_hdr) std::printf("%s", c_reset);
    if (was_cancelled) {
      std::printf("\n%s[Cancelled]%s", c_warn, c_reset);
    }
    std::printf("\n%s  [%.2f tok/s | E[tau]=%.2f | TTFT=%.1f ms | KV reused %d/%d tok]%s\n",
                c_dim, last_res.tok_per_sec(), last_res.mean_tau(), last_res.prefill_ms,
                last_res.reused_prefix_tokens, last_prompt_len, c_reset);

    cached_kv_tokens.clear();
    if (!was_cancelled && last_res.committed_kv_len > 0) {
      cached_kv_tokens.assign(prompt_ids.begin(), prompt_ids.end());
      cached_kv_tokens.insert(cached_kv_tokens.end(), last_res.tokens.begin(), last_res.tokens.end());
      if (static_cast<size_t>(last_res.committed_kv_len) <= cached_kv_tokens.size()) {
        cached_kv_tokens.resize(static_cast<size_t>(last_res.committed_kv_len));
      } else {
        cached_kv_tokens.clear();
      }
    }

    if (!acc_reply.empty() || !acc_thought.empty()) {
      axd::server::ChatMessage am;
      am.role = "assistant";
      am.content = acc_reply;
      am.reasoning_content = acc_thought;
      history.push_back(std::move(am));
    }
  };

  std::string line;
  bool idle_ctrl_c_warned = false;
  while (true) {
    if (g_chat_exit_requested.exchange(false)) {
      if (idle_ctrl_c_warned) {
        std::printf("\n");
        break;
      }
      idle_ctrl_c_warned = true;
      std::printf("\n%s(Press Ctrl+C again or type /exit to quit)%s\n", c_warn, c_reset);
    }
    std::printf("\n%sUser>%s ", c_user, c_reset);
    std::fflush(stdout);
    if (!read_terminal_line_utf8(line)) {
      if (g_chat_exit_requested.load()) continue;
      std::printf("\n");
      break;
    }
    idle_ctrl_c_warned = false;
    if (line.empty()) continue;

    // Multiline input (`"""` block or trailing `\`):
    if (line == "\"\"\"") {
      std::string block;
      std::string sub;
      while (true) {
        std::printf("%s...>%s ", c_dim, c_reset);
        std::fflush(stdout);
        if (!read_terminal_line_utf8(sub) || sub == "\"\"\"") break;
        if (!block.empty()) block.push_back('\n');
        block += sub;
      }
      line = std::move(block);
      if (line.empty()) continue;
    } else {
      while (!line.empty() && line.back() == '\\') {
        line.pop_back();
        std::printf("%s...>%s ", c_dim, c_reset);
        std::fflush(stdout);
        std::string cont;
        if (!read_terminal_line_utf8(cont)) break;
        line.push_back('\n');
        line += cont;
      }
    }

    if (line == "/exit" || line == "/quit") break;
    if (line == "/help") {
      std::printf(
          "  /image <path_or_url>       : attach an image to your next message (drag-drop quotes auto-stripped)\n"
          "  /system <prompt>           : set system prompt and reset chat history\n"
          "  /clear | /reset            : reset chat history & KV cache\n"
          "  /retry | /regen            : regenerate the last assistant response\n"
          "  /undo                      : remove the last user + assistant turn\n"
          "  /temp <0..2>               : set temperature (current: %.2f)\n"
          "  /top-p <0..1>              : set top_p (current: %.2f)\n"
          "  /top-k <0..1000>           : set top_k (current: %d)\n"
          "  /min-p <0..0.99>           : set min_p (current: %.2f)\n"
          "  /repeat-penalty <0.5..3>   : set repetition penalty (current: %.2f)\n"
          "  /max-tokens <N>            : set max generation tokens (current: %d)\n"
          "  /thinking <auto|low|...|none>: set reasoning effort (current: %s)\n"
          "  /save <file.json>          : save conversation history to JSON\n"
          "  /load <file.json>          : load conversation history from JSON\n"
          "  /context                   : show context usage, turn count, and active settings\n"
          "  /stats                     : show last turn latency, tok/s, E[tau], and KV reuse\n"
          "  /exit | /quit              : quit interactive REPL\n",
          temperature, top_p, top_k, min_p, repeat_penalty, max_tokens, reasoning_effort.c_str());
      continue;
    }
    if (line == "/clear" || line == "/reset") {
      history.clear();
      if (!system_prompt.empty()) {
        axd::server::ChatMessage sm;
        sm.role = "system";
        sm.content = system_prompt;
        history.push_back(std::move(sm));
      }
      conv_images.clear();
      pending_turn_images.clear();
      pending_turn_image_srcs.clear();
      cached_kv_tokens.clear();
      target_eng.reset_kv();
      if (dflash_eng) dflash_eng->reset_kv();
      std::printf("[CHAT] Conversation and KV cache cleared.\n");
      continue;
    }
    if (line.starts_with("/system ")) {
      system_prompt = line.substr(8);
      history.clear();
      axd::server::ChatMessage sm;
      sm.role = "system";
      sm.content = system_prompt;
      history.push_back(std::move(sm));
      conv_images.clear();
      pending_turn_images.clear();
      pending_turn_image_srcs.clear();
      cached_kv_tokens.clear();
      target_eng.reset_kv();
      if (dflash_eng) dflash_eng->reset_kv();
      std::printf("[CHAT] System prompt updated; conversation reset.\n");
      continue;
    }
    if (line.starts_with("/temp ")) {
      try { temperature = axd::cli::parse_float_flag(line.substr(6), "/temp", 0.0f, 5.0f); std::printf("[CHAT] temperature=%.2f\n", temperature); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/top-p ")) {
      try { top_p = axd::cli::parse_float_flag(line.substr(7), "/top-p", 0.001f, 1.0f); std::printf("[CHAT] top_p=%.2f\n", top_p); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/top-k ")) {
      try { top_k = axd::cli::parse_int_flag(line.substr(7), "/top-k", 0, 100000); std::printf("[CHAT] top_k=%d\n", top_k); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/min-p ")) {
      try { min_p = axd::cli::parse_float_flag(line.substr(7), "/min-p", 0.0f, 0.999f); std::printf("[CHAT] min_p=%.3f\n", min_p); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/repeat-penalty ")) {
      try { repeat_penalty = axd::cli::parse_float_flag(line.substr(16), "/repeat-penalty", 0.1f, 10.0f); std::printf("[CHAT] repeat_penalty=%.2f\n", repeat_penalty); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/max-tokens ")) {
      try { max_tokens = axd::cli::parse_int_flag(line.substr(12), "/max-tokens", 1, max_ctx); std::printf("[CHAT] max_tokens=%d\n", max_tokens); }
      catch (const std::exception& e) { std::printf("[CHAT] %s\n", e.what()); }
      continue;
    }
    if (line.starts_with("/thinking ")) {
      reasoning_effort = strip_wrapping_quotes(line.substr(10));
      std::printf("[CHAT] reasoning_effort=%s\n", reasoning_effort.c_str());
      continue;
    }
    if (line == "/undo") {
      const size_t min_sz = (!history.empty() && history[0].role == "system") ? 1 : 0;
      if (history.size() <= min_sz) {
        std::printf("[CHAT] Nothing to undo.\n");
        continue;
      }
      size_t popped_imgs = 0;
      if (history.back().role == "assistant") {
        popped_imgs += history.back().images.size();
        history.pop_back();
      }
      if (history.size() > min_sz && history.back().role == "user") {
        popped_imgs += history.back().images.size();
        history.pop_back();
      }
      if (popped_imgs > 0) {
        if (popped_imgs <= conv_images.size()) {
          conv_images.resize(conv_images.size() - popped_imgs);
        } else {
          conv_images.clear();
        }
      }
      cached_kv_tokens.clear();
      std::printf("[CHAT] Removed last turn (%zu messages remaining).\n", history.size());
      continue;
    }
    if (line == "/retry" || line == "/regen") {
      if (!history.empty() && history.back().role == "assistant") {
        const size_t n_asst_imgs = history.back().images.size();
        history.pop_back();
        if (n_asst_imgs > 0 && n_asst_imgs <= conv_images.size()) {
          conv_images.resize(conv_images.size() - n_asst_imgs);
        }
      }
      if (history.empty() || history.back().role != "user") {
        std::printf("[CHAT] No previous user message to retry.\n");
        continue;
      }
      cached_kv_tokens.clear();
      run_generation_turn();
      continue;
    }
    if (line.starts_with("/save ")) {
      const std::string p = strip_wrapping_quotes(line.substr(6));
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("model").value(bound.spec.name);
      jw.key("messages").begin_array();
      for (const auto& m : history) {
        jw.begin_object();
        jw.key("role").value(m.role);
        jw.key("content").value(m.content);
        if (!m.reasoning_content.empty()) jw.key("reasoning_content").value(m.reasoning_content);
        if (!m.images.empty()) {
          jw.key("images").begin_array();
          for (const auto& src : m.images) jw.value(src);
          jw.end_array();
        }
        jw.end_object();
      }
      jw.end_array();
      jw.end_object();
      std::ofstream out(vx::platform::utf8_path(p), std::ios::binary);
      if (!out) std::printf("[CHAT] Failed to open '%s' for writing.\n", p.c_str());
      else {
        const std::string s = jw.str();
        out.write(s.data(), static_cast<std::streamsize>(s.size()));
        std::printf("[CHAT] Saved %zu messages to '%s'.\n", history.size(), p.c_str());
      }
      continue;
    }
    if (line.starts_with("/load ")) {
      const std::string p = strip_wrapping_quotes(line.substr(6));
      std::ifstream in(vx::platform::utf8_path(p), std::ios::binary);
      if (!in) {
        std::printf("[CHAT] Cannot open '%s'.\n", p.c_str());
        continue;
      }
      std::ostringstream ss;
      ss << in.rdbuf();
      try {
        const auto root = axd::server::JsonValue::parse(ss.str());
        const auto* msgs = root.is_object() ? root.find("messages") : nullptr;
        if (!msgs || !msgs->is_array()) vx::fail("Missing 'messages' array");
        std::vector<axd::server::ChatMessage> new_history;
        std::vector<std::shared_ptr<const axd::vision::VisionEncodeResult>> new_conv_images;
        for (const auto& item : msgs->arr) {
          if (!item.is_object()) continue;
          axd::server::ChatMessage m;
          m.role = item.find("role") ? item.find("role")->as_string("user") : "user";
          m.content = item.find("content") ? item.find("content")->as_string("") : "";
          if (const auto* rc = item.find("reasoning_content"); rc && rc->is_string()) m.reasoning_content = rc->str;
          if (const auto* imgs = item.find("images"); imgs && imgs->is_array()) {
            for (const auto& im : imgs->arr) {
              if (im.is_string() && !im.str.empty()) m.images.push_back(im.str);
            }
          }
          size_t sentinels = 0;
          for (size_t pos = 0; (pos = m.content.find(axd::server::kImagePlaceholderSentinel, pos)) != std::string::npos;
               pos += axd::server::kImagePlaceholderSentinel.size()) {
            ++sentinels;
          }
          if (sentinels != m.images.size()) {
            vx::fail("Saved message has {} image placeholder(s) but {} image source(s); cannot safely restore",
                     sentinels, m.images.size());
          }
          if (!m.images.empty()) {
            if (!vision_eng) {
              vx::fail("Conversation contains images; restart `bxd chat` with `--mmproj <vision.gguf>` to load");
            }
            for (const auto& src : m.images) {
              new_conv_images.push_back(std::make_shared<axd::vision::VisionEncodeResult>(
                  vision_eng->encode_source(src, /*allow_local_files=*/true, /*allow_remote_urls=*/true)));
            }
          }
          new_history.push_back(std::move(m));
        }
        history = std::move(new_history);
        conv_images = std::move(new_conv_images);
        cached_kv_tokens.clear();
        target_eng.reset_kv();
        if (dflash_eng) dflash_eng->reset_kv();
        std::printf("[CHAT] Loaded %zu messages (%zu image(s)) from '%s'.\n",
                    history.size(), conv_images.size(), p.c_str());
      } catch (const std::exception& e) {
        std::printf("[CHAT] Failed to load '%s': %s (existing conversation preserved)\n", p.c_str(), e.what());
      }
      continue;
    }
    if (line == "/context") {
      std::printf("[CONTEXT] messages=%zu | last_prompt=%d / %d tok (%.1f%%) | kv=%s | temp=%.2f top_p=%.2f top_k=%d min_p=%.2f rep=%.2f thinking=%s\n",
                  history.size(), last_prompt_len, max_ctx,
                  max_ctx > 0 ? (100.0 * last_prompt_len / max_ctx) : 0.0,
                  vx::kv_mode_name(target_eng.kv_mode()),
                  temperature, top_p, top_k, min_p, repeat_penalty, reasoning_effort.c_str());
      continue;
    }
    if (line.starts_with("/image ")) {
      if (!vision_eng) {
        std::printf("[CHAT] Vision is not active (start `bxd chat` with `--mmproj <vision.gguf>` or a vision bundle dir).\n");
        continue;
      }
      const std::string img_src = strip_wrapping_quotes(line.substr(7));
      try {
        auto enc = std::make_shared<axd::vision::VisionEncodeResult>(
            vision_eng->encode_source(img_src, /*allow_local_files=*/true, /*allow_remote_urls=*/true));
        std::printf("[VISION] Attached '%s' (%dx%d grid, %d tokens, %.1f ms)\n",
                    img_src.c_str(), enc->grid_h, enc->grid_w, enc->num_merged_tokens, enc->encode_ms);
        pending_turn_images.push_back(std::move(enc));
        pending_turn_image_srcs.push_back(img_src);
      } catch (const std::exception& e) {
        std::printf("[VISION] Failed to load/encode '%s': %s\n", img_src.c_str(), e.what());
      }
      continue;
    }
    if (line == "/stats") {
      std::printf("[STATS] last_prompt=%d tok (reused=%d, prefill=%.1f ms) | gen=%zu tok in %.1f ms (%.2f tok/s, E[tau]=%.2f)\n",
                  last_prompt_len, last_res.reused_prefix_tokens, last_res.prefill_ms,
                  last_res.tokens.size(), last_res.gen_ms, last_res.tok_per_sec(), last_res.mean_tau());
      continue;
    }

    axd::server::ChatMessage um;
    um.role = "user";
    std::string prefix;
    for (size_t k = 0; k < pending_turn_images.size(); ++k) {
      prefix += axd::server::kImagePlaceholderSentinel;
    }
    um.content = prefix + line;
    um.images = pending_turn_image_srcs;
    history.push_back(std::move(um));

    for (auto& im : pending_turn_images) conv_images.push_back(std::move(im));
    pending_turn_images.clear();
    pending_turn_image_srcs.clear();

    run_generation_turn(/*revert_last_user_on_overflow=*/true);
  }
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_chat_win_ctrl, FALSE);
#endif
  return 0;
}

std::atomic<axd::server::OpenAIServer*> g_active_server{nullptr};
void handle_shutdown_signal(int) {
  if (auto* s = g_active_server.load(std::memory_order_acquire)) s->request_stop();
}
#if defined(_WIN32)
BOOL WINAPI handle_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
    if (auto* s = g_active_server.load(std::memory_order_acquire)) s->request_stop();
    return TRUE;
  }
  return FALSE;
}
#endif

// Owns all loaded model/GPU objects for both Early-Bind Async Startup and Router Mode Dynamic Swap.
// Declaration order ensures reverse destruction frees vision -> dflash -> companion -> target -> lora -> tok cleanly!
struct OwnedServerModelBundle {
  std::unique_ptr<axd::tok::Tokenizer> tok;
  axd::model::BoundLoraSet lora_set;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
};

struct ServeLoadParams {
  int device = 0;
  std::vector<int> devices;
  std::vector<float> tensor_split;
  bool pipeline_parallel = false;
  int threads = 0;
  int max_ctx = 32768;
  bool auto_ctx = true;
  int spec_m = 16;
  bool explicit_spec_m = false;
  ConcurrencyCliSpec conc;
  bool force_paged_kv = false;
  vx::KvMode kv_mode = vx::KvMode::Int8;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  double geglu_skip = 0.0;
  std::vector<std::string> lora_specs;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
};

axd::server::LoadedModelRuntime load_owned_server_bundle(
    const std::string& model_path,
    const std::string& drafter_arg,
    const std::string& mmproj_path,
    const std::string& model_id,
    const std::string& quant_hint,
    uint64_t file_size_bytes,
    const vx::probe::Result& pr,
    axd::plan::HardwareEnvelope hw,
    const ServeLoadParams& lp) {
  auto bundle = std::make_shared<OwnedServerModelBundle>();
  auto mf_holder = std::make_unique<vx::gguf::ModelFiles>(
      vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path)));
  const auto bound = axd::model::bind_dense_gguf(*mf_holder);
  bundle->tok = std::make_unique<axd::tok::Tokenizer>(axd::tok::load_vocab_from_gguf(*mf_holder));

  for (const auto& ls : lp.lora_specs) {
    const auto [lpath, lscale] = axd::model::parse_lora_cli_spec(ls);
    axd::model::append_lora_gguf(bundle->lora_set, bound.spec, vx::platform::utf8_path(lpath), lscale);
    std::printf("[LORA] Loaded adapter '%s' (scale=%.3f, total_pairs=%zu)\n",
                lpath.c_str(), lscale, bundle->lora_set.total_pairs);
  }

  int eff_spec_m = (drafter_arg == "none") ? 1 : lp.spec_m;
  int parallel_slots = lp.conc.slots;
  const bool spark_like_single_slot =
      (hw.is_unified || (hw.cc_major >= 12 && hw.vram_total_bytes >= (22ull << 30) &&
                         hw.gddr_bw_gbs > 0.0 && hw.gddr_bw_gbs < 400.0));
  if (!lp.explicit_spec_m && drafter_arg != "none" && !lp.conc.is_auto && parallel_slots == 1 &&
      spark_like_single_slot) {
    eff_spec_m = 32;
  }

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  bool use_dflash = false;
  uint64_t drafter_vram_reserve = 0;
  const bool has_drafter_path = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
  const bool use_companion = (eff_spec_m > 1) && has_drafter_path;
  int max_ctx = lp.max_ctx;

  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(
        vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, lp.kv_mode, std::max(1, parallel_slots));
    } else {
      const auto d_bound = axd::model::bind_dense_gguf(*draft_mf);
      if (d_bound.spec.n_vocab != bound.spec.n_vocab) {
        vx::fail("companion drafter n_vocab ({}) != target n_vocab ({})",
                 d_bound.spec.n_vocab, bound.spec.n_vocab);
      }
      drafter_vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
      draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*draft_mf, d_bound));
    }
  }

  uint64_t vision_vram_reserve = 0;
  if (!mmproj_path.empty()) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (lp.vision_mode == axd::vision::VisionOffloadMode::Vram) {
      if (!ec && mm_sz > 0) vision_vram_reserve = mm_sz + (256ull * 1024 * 1024);
    } else {
      vision_vram_reserve = (bound.spec.family == axd::model::Family::MuseGlimmer)
                                ? (384ull * 1024 * 1024)
                                : (320ull * 1024 * 1024);
    }
  }

  std::vector<float> resolved_tp_split = lp.tensor_split;

  if (lp.auto_ctx) {
    axd::plan::PlanOptions auto_po;
    auto_po.spec_window_m = eff_spec_m;
    auto_po.parallel_slots = std::max(1, parallel_slots);
    auto_po.set_kv_mode(lp.kv_mode);
    auto_po.vision_vram_bytes = vision_vram_reserve;
    auto_po.wddm_margin_bytes = lp.vram_margin_bytes;
    auto_po.cpu_geglu_skip_ratio = lp.geglu_skip;
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      if (use_dflash && draft_mf) {
        return axd::spec::estimate_dflash_vram_bytes(*draft_mf, cand_ctx, lp.kv_mode, std::max(1, parallel_slots));
      }
      return drafter_vram_reserve;
    };
    auto tp2_ctx_fits = [&](int cand_ctx) -> bool {
      return tp2_candidate_fits_both_gpus(pr, lp.devices, lp.pipeline_parallel, bound.spec, cand_ctx, lp.kv_mode,
                                          std::max(1, parallel_slots),
                                          drafter_for_ctx(cand_ctx) + vision_vram_reserve, lp.tensor_split);
    };
    max_ctx = axd::plan::recommend_auto_context_length(bound.spec, hw, auto_po, drafter_for_ctx, 32768, tp2_ctx_fits);
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, lp.kv_mode, std::max(1, parallel_slots));
    }
    std::printf("[CTX] Auto-selected --ctx %d for '%s' on %s (kv=%s)\n",
                max_ctx, model_id.c_str(), hw.gpu_name.c_str(), vx::kv_mode_name(lp.kv_mode));
  }

  // Variable VRAM-Adaptive Concurrency Ceiling:
  {
    const int srv_slot_max = lp.conc.max_limit();
    auto drafter_for_slots = [&](int cand_slots) -> uint64_t {
      if (use_dflash && draft_mf) {
        return axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, lp.kv_mode, cand_slots);
      }
      return drafter_vram_reserve;
    };
    auto tp2_slots_fits = [&](int cand_slots) -> bool {
      return tp2_candidate_fits_both_gpus(pr, lp.devices, lp.pipeline_parallel, bound.spec, max_ctx, lp.kv_mode,
                                          cand_slots, drafter_for_slots(cand_slots) + vision_vram_reserve,
                                          lp.tensor_split);
    };
    axd::plan::PlanOptions probe_po;
    probe_po.max_context = max_ctx;
    probe_po.spec_window_m = eff_spec_m;
    probe_po.set_kv_mode(lp.kv_mode);
    probe_po.drafter_vram_bytes = drafter_vram_reserve;
    probe_po.vision_vram_bytes = vision_vram_reserve;
    probe_po.wddm_margin_bytes = lp.vram_margin_bytes;
    probe_po.cpu_geglu_skip_ratio = lp.geglu_skip;
    const int safe_max_slots = axd::plan::recommend_max_parallel_slots(
        bound.spec, hw, probe_po, drafter_for_slots, srv_slot_max, tp2_slots_fits);
    if (lp.conc.is_auto) {
      parallel_slots = safe_max_slots;
      std::printf("[CONCURRENCY] Auto-selected --parallel %d for %s (ctx=%d, kv=%s, max_safe=%d)\n",
                  parallel_slots, hw.gpu_name.c_str(), max_ctx, vx::kv_mode_name(lp.kv_mode), safe_max_slots);
    } else if (!lp.conc.unlocked && parallel_slots > safe_max_slots) {
      std::printf("[CONCURRENCY] Auto-clamped --parallel %d -> %d to preserve 100%% VRAM residency on %s\n",
                  parallel_slots, safe_max_slots, hw.gpu_name.c_str());
      parallel_slots = safe_max_slots;
    }
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, lp.kv_mode, parallel_slots);
    }
    // Re-evaluate DGX Spark M=32 promotion AFTER `--parallel auto` resolves final `parallel_slots`:
    if (!lp.explicit_spec_m && drafter_arg != "none" && spark_like_single_slot) {
      eff_spec_m = (parallel_slots == 1) ? 32 : lp.spec_m;
    }
  }

  const auto final_tp2_dec = refine_tp2_hw_and_split(
      pr, lp.devices, lp.pipeline_parallel, bound.spec, max_ctx, lp.kv_mode, parallel_slots,
      drafter_vram_reserve + vision_vram_reserve, lp.tensor_split, hw, resolved_tp_split);
  validate_tp2_fit_or_fail(pr, lp.devices, lp.pipeline_parallel, final_tp2_dec, max_ctx, parallel_slots, lp.kv_mode);

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = eff_spec_m;
  popts.parallel_slots = parallel_slots;
  popts.set_kv_mode(lp.kv_mode);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = lp.vram_margin_bytes;
  popts.cpu_geglu_skip_ratio = lp.geglu_skip;
  const auto splan = axd::plan::build_split_plan(bound.spec, hw, popts);
  const std::string plan_txt = axd::plan::format_split_plan(bound.spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);
  if ((use_dflash || use_companion) && splan.drafter_vram_bytes == 0) {
    std::printf("[DRAFTER] Insufficient VRAM to keep drafter '%s' resident at --ctx %d; "
                "falling back to zero-VRAM suffix drafter (try --kv-nvfp4 or smaller --ctx)\n",
                drafter_arg.c_str(), max_ctx);
    use_dflash = false;
    draft_mf.reset();
    draft_rw.reset();
    drafter_vram_reserve = 0;
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = lp.device;
  ecfg.devices = lp.devices;
  ecfg.tensor_split = resolved_tp_split;
  ecfg.pipeline_parallel = lp.pipeline_parallel;
  ecfg.max_context = max_ctx;
  ecfg.cpu_threads = lp.threads;
  ecfg.explicit_kv_mode = true;
  ecfg.kv_mode = lp.kv_mode;
  ecfg.max_slots = parallel_slots;
  ecfg.enable_paged_kv = lp.force_paged_kv || (parallel_slots > 1);
  ecfg.lora = bundle->lora_set.empty() ? nullptr : &bundle->lora_set;
  ecfg.reserved_vram_after_engine = drafter_vram_reserve + vision_vram_reserve;
  if (!mmproj_path.empty() && lp.vision_mode != axd::vision::VisionOffloadMode::Stream &&
      lp.vision_mode != axd::vision::VisionOffloadMode::Vram) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (!ec && mm_sz > 0) {
      const uint64_t desired_vis = std::min<uint64_t>(mm_sz + (128ull << 20), 512ull << 20);
      if (desired_vis > vision_vram_reserve) ecfg.reserved_vram_after_engine += (desired_vis - vision_vram_reserve);
    }
  }
  if (const char* ef = getenv_bxd_vxd("BXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
    ecfg.exact_fp32_fitq = true;
  }
  {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, bound);
    bundle->target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
  }
  mf_holder.reset();
  auto& target_eng = *bundle->target_eng;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready '%s' in %.2f s (kv=%s, paged=%s, slots=%d, devs=%d%s, max_batch=%d, pf_pinned=%d/%d)\n",
              model_id.c_str(),
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              vx::kv_mode_name(target_eng.kv_mode()),
              target_eng.uses_paged_kv() ? "yes" : "no",
              target_eng.max_slots(),
              target_eng.num_devices(),
              target_eng.is_tp2() ? "[TP2]" : (target_eng.is_pipeline_parallel() ? "[PP]" : ""),
              target_eng.stats().max_batch,
              target_eng.stats().pf_pinned_layers, bound.spec.n_layer);

  if (use_dflash && draft_mf) {
    const auto td0 = std::chrono::steady_clock::now();
    bundle->dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, lp.device, max_ctx);
    draft_mf.reset();
    const auto td1 = std::chrono::steady_clock::now();
    std::printf("[DFLASH] Ready '%s' (%dL, B=%d, slots=%d, reserve=%.1f MiB) in %.2f s\n",
                bundle->dflash_eng->spec().name.c_str(),
                bundle->dflash_eng->spec().n_layer,
                bundle->dflash_eng->block_size(),
                bundle->dflash_eng->max_slots(),
                drafter_vram_reserve / 1048576.0,
                std::chrono::duration<double>(td1 - td0).count());
  } else if (use_companion && draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft_rw->spec, hw, splan, max_ctx, lp.kv_mode != vx::KvMode::F16, lp.vram_margin_bytes);
    axd::engine::EngineConfig decfg = ecfg;
    decfg.max_slots = 1;
    decfg.enable_paged_kv = false;
    decfg.reserved_vram_after_engine = vision_vram_reserve;
    bundle->draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft_rw, dplan, decfg);
    draft_rw.reset();
    draft_mf.reset();
  }

  if (!mmproj_path.empty()) {
    const auto tv0 = std::chrono::steady_clock::now();
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = lp.device;
    vcfg.offload_mode = lp.vision_mode;
    vcfg.explicit_vram_layers = lp.vision_vram_layers;
    vcfg.vram_margin_bytes = lp.vram_margin_bytes;
    vcfg.max_soft_tokens = lp.vision_tokens;
    if (target_eng.spec().family == axd::model::Family::Gemma4) {
      vcfg.max_soft_tokens_cap = target_eng.stats().max_batch;
    }
    bundle->vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
    if (bundle->vision_eng->spec().text_hidden_size != target_eng.spec().n_embd) {
      vx::fail("vision mmproj text_hidden_size ({}) != target n_embd ({})",
               bundle->vision_eng->spec().text_hidden_size, target_eng.spec().n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", bundle->vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }

  axd::server::LoadedModelRuntime rt;
  rt.model_id = model_id;
  rt.family_name = axd::model::family_name(bound.spec.family);
  rt.quant_name = quant_hint;
  rt.max_context = max_ctx;
  rt.default_spec_window = eff_spec_m;
  rt.size_bytes = file_size_bytes > 0 ? file_size_bytes : bound.spec.total_model_bytes();
  rt.vram_bytes = splan.total_vram_used_bytes;
  rt.loaded_unix = static_cast<int64_t>(std::time(nullptr));
  rt.target = bundle->target_eng.get();
  rt.companion_drafter = bundle->draft_eng.get();
  rt.dflash_drafter = bundle->dflash_eng.get();
  rt.vision_encoder = bundle->vision_eng.get();
  rt.tokenizer = bundle->tok.get();
  rt.owner_keepalive = std::move(bundle);
  return rt;
}

int cmd_serve(int argc, char** argv) {
  std::string config_path;
  if (const char* ec = getenv_bxd_vxd("BXD_CONFIG", "VXD_CONFIG")) config_path = ec;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: bxd serve [<model.gguf|dir|hf:org/repo>] [options]\n"
          "  Model & Router Mode:\n"
          "    --model <path|dir|hf:...>    Primary model GGUF, directory bundle, or HuggingFace repo\n"
          "    --alias / --model-id <name>  Public API model identifier\n"
          "    --drafter <path|suffix|none> Speculative drafter (auto-discovered in dir unless --no-drafter)\n"
          "    --no-drafter                 Disable DFlash/companion drafter\n"
          "    --mmproj <vision.gguf>       Vision projector (auto-discovered in dir unless --no-vision)\n"
          "    --no-vision                  Disable Vision encoder\n"
          "    --lora <adapter.gguf[:scale]> Runtime LoRA adapter(s)\n"
          "    --models-dir <dir>           Router Mode: discover & hot-swap models on demand (repeatable)\n"
          "    --models-max 1               Max resident models in Router Mode (single-resident VRAM drain/swap)\n"
          "    --config <file.toml|.json>   Load defaults from config file (CLI > env > config)\n"
          "  Server & Security:\n"
          "    --host <addr>                Listen address (default: 127.0.0.1, env: BXD_HOST)\n"
          "    --port <port>                Listen port (default: 8080, env: BXD_PORT)\n"
          "    --api-key <key>              Require Bearer or x-api-key auth (env: BXD_API_KEY)\n"
          "    --cors-origin <origin>       Access-Control-Allow-Origin header (default: *, env: BXD_CORS_ORIGIN)\n"
          "    --allow-local-images         Permit local filesystem image URLs in API requests\n"
          "    --allow-remote-images        Permit remote HTTP(S) image fetches in API requests\n"
          "  Engine & Multi-GPU:\n"
          "    --ctx <auto|N>               Context length (default: auto up to 32768, env: BXD_CTX)\n"
          "    --parallel <auto|1..64>      Concurrent continuous-batching slots (--unlock-concurrency for 128)\n"
          "    --kv-q8|--kv-f16|--kv-nvfp4|--kv-nvfp4-raw|--kv-mode <mode>\n"
          "    --device 0 | --devices 0,1 [--tensor-split auto|75,25] [--pp]\n"
          "  Protocols served simultaneously: OpenAI (/v1/chat/completions, /v1/responses, /v1/completions,\n"
          "    /v1/embeddings), Anthropic (/v1/messages), Ollama (/api/chat, /api/generate, /api/tags),\n"
          "    Ops (/health 503->200, /props, /slots, /metrics), and KO/EN WebUI (/).\n");
      return 0;
    }
    if (a == "--config" && i + 1 < argc) config_path = argv[++i];
  }

  std::string model_path;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  std::vector<std::filesystem::path> models_dirs;
  axd::server::ServerConfig srv_cfg;
  srv_cfg.host = "127.0.0.1";
  srv_cfg.port = 8080;
  srv_cfg.model_id.clear();
  int port_int = 8080;
  ServeLoadParams lp;
  lp.max_ctx = 32768;
  lp.auto_ctx = true;  // Default `--ctx auto`!
  lp.conc.slots = 1;
  bool kv_q8 = true;
  bool explicit_kv_mode = false;
  bool config_kv_set = false;
  vx::KvMode kv_mode_flag = vx::KvMode::Int8;
  bool explicit_relax_prose = false;
  bool tensor_split_auto = true;
  bool cli_positional_model_seen = false;

  // 1. Load optional config file (.json / .toml) — lowest priority (overridden by env vars and CLI flags):
  if (!config_path.empty()) {
    const auto kv = axd::cli::load_bxd_config_file(vx::platform::utf8_path(config_path));
    auto get_k = [&](const char* k) -> std::string {
      auto it = kv.find(k);
      return (it != kv.end()) ? it->second : std::string();
    };
    if (auto v = get_k("model"); !v.empty()) model_path = v;
    if (auto v = get_k("drafter"); !v.empty()) { drafter_arg = v; explicit_drafter = true; no_drafter = (v == "none"); }
    if (auto v = get_k("no_drafter"); v == "true" || v == "1") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    if (auto v = get_k("mmproj"); !v.empty()) { mmproj_path = v; explicit_mmproj = true; no_vision = false; }
    if (auto v = get_k("no_vision"); v == "true" || v == "1") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    if (auto v = get_k("host"); !v.empty()) srv_cfg.host = v;
    if (auto v = get_k("port"); !v.empty()) port_int = axd::cli::parse_int_flag(v, "config:port", 1, 65535);
    if (auto v = get_k("alias"); !v.empty()) srv_cfg.model_id = v;
    if (auto v = get_k("model_id"); !v.empty()) srv_cfg.model_id = v;
    if (auto v = get_k("api_key"); !v.empty()) srv_cfg.api_key = v;
    if (auto v = get_k("cors_origin"); !v.empty()) srv_cfg.cors_origin = v;
    if (auto v = get_k("ctx"); !v.empty()) lp.max_ctx = axd::cli::parse_ctx_flag(v, "config:ctx", lp.auto_ctx);
    if (auto v = get_k("parallel"); !v.empty()) parse_concurrency_value(v, lp.conc, "config:parallel");
    if (auto v = get_k("kv_mode"); !v.empty()) { kv_mode_flag = vx::parse_kv_mode_str(v); config_kv_set = true; kv_q8 = (kv_mode_flag != vx::KvMode::F16); }
    if (auto v = get_k("device"); !v.empty()) { lp.device = axd::cli::parse_int_flag(v, "config:device", 0, 64); lp.devices.clear(); }
    if (auto v = get_k("devices"); !v.empty()) lp.devices = parse_devices_csv(v);
    if (auto v = get_k("tensor_split"); !v.empty()) lp.tensor_split = axd::cli::parse_tensor_split_flag(v, tensor_split_auto);
    if (auto v = get_k("pp"); v == "true" || v == "1") lp.pipeline_parallel = true;
    if (auto v = get_k("models_dir"); !v.empty()) models_dirs.push_back(vx::platform::utf8_path(v));
  }

  // 2. Apply standard environment variables (strictly override config file; CLI flags override env):
  if (const char* v = getenv_bxd_vxd("BXD_MODEL", "VXD_MODEL")) model_path = v;
  if (const char* v = getenv_bxd_vxd("BXD_HOST", "VXD_HOST")) srv_cfg.host = v;
  if (const char* v = getenv_bxd_vxd("BXD_PORT", "VXD_PORT")) port_int = axd::cli::parse_int_flag(v, "BXD_PORT", 1, 65535);
  if (const char* v = getenv_bxd_vxd("BXD_API_KEY", "VXD_API_KEY")) srv_cfg.api_key = v;
  if (const char* v = getenv_bxd_vxd("BXD_CORS_ORIGIN", "VXD_CORS_ORIGIN")) srv_cfg.cors_origin = v;
  if (const char* v = getenv_bxd_vxd("BXD_CTX", "VXD_CTX")) lp.max_ctx = axd::cli::parse_ctx_flag(v, "BXD_CTX", lp.auto_ctx);
  if (const char* v = getenv_bxd_vxd("BXD_MODELS_DIR", "VXD_MODELS_DIR")) models_dirs.push_back(vx::platform::utf8_path(v));
  if (const char* v = getenv_bxd_vxd("BXD_MAX_SLOTS", "VXD_MAX_SLOTS")) parse_concurrency_value(v, lp.conc, "BXD_MAX_SLOTS");
  if (const char* v = getenv_bxd_vxd("BXD_UNLOCK_CONCURRENCY", "VXD_UNLOCK_CONCURRENCY")) {
    if (std::atoi(v) != 0) lp.conc.unlocked = true;
  }
  if (const char* v = getenv_bxd_vxd("BXD_KV_MODE", "VXD_KV_MODE")) {
    kv_mode_flag = vx::parse_kv_mode_str(v);
    config_kv_set = true;
    kv_q8 = (kv_mode_flag != vx::KvMode::F16);
  }

  // 3. Parse CLI arguments (highest priority):
  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--config") { (void)next(); }
    else if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); explicit_drafter = true; no_drafter = (drafter_arg == "none"); }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); explicit_mmproj = true; no_vision = mmproj_path.empty(); }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--lora") lp.lora_specs.push_back(std::string(next()));
    else if (a == "--models-dir") models_dirs.push_back(vx::platform::utf8_path(next()));
    else if (a == "--models-max") {
      const int mm = axd::cli::parse_int_flag(next(), "--models-max", 1, 16);
      if (mm != 1) vx::fail("bxd serve: --models-max {} is unsupported (Router Mode currently supports 1 resident GPU model at a time with automatic VRAM drain/hot-swap)", mm);
      srv_cfg.models_max = 1;
    }
    else if (a == "--vision-mode") lp.vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") lp.vision_vram_layers = axd::cli::parse_int_flag(next(), "--vision-vram-layers", -1, 256);
    else if (a == "--vision-tokens") lp.vision_tokens = axd::cli::parse_int_flag(next(), "--vision-tokens", 0, 16384);
    else if (a == "--allow-local-images") srv_cfg.allow_local_images = true;
    else if (a == "--allow-remote-images") srv_cfg.allow_remote_images = true;
    else if (a == "--host") srv_cfg.host = std::string(next());
    else if (a == "--port") port_int = axd::cli::parse_int_flag(next(), "--port", 1, 65535);
    else if (a == "--model-id" || a == "--alias") srv_cfg.model_id = std::string(next());
    else if (a == "--api-key") srv_cfg.api_key = std::string(next());
    else if (a == "--cors-origin") srv_cfg.cors_origin = std::string(next());
    else if (a == "--ctx") lp.max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", lp.auto_ctx);
    else if (a == "--device") { lp.device = axd::cli::parse_int_flag(next(), "--device", 0, 64); lp.devices.clear(); }
    else if (a == "--devices") lp.devices = parse_devices_csv(next());
    else if (a == "--tensor-split") lp.tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    else if (a == "--pp") lp.pipeline_parallel = true;
    else if (a == "--parallel" || a == "--concurrency") {
      parse_concurrency_value(next(), lp.conc, "bxd serve --parallel");
    }
    else if (a == "--unlock-concurrency" || a == "--max-slots-unlock") lp.conc.unlocked = true;
    else if (a == "--prefill-chunk") srv_cfg.prefill_chunk_tokens = axd::cli::parse_int_flag(next(), "--prefill-chunk", 64, 65536);
    else if (a == "--paged-kv") lp.force_paged_kv = true;
    else if (a == "--threads") lp.threads = axd::cli::parse_int_flag(next(), "--threads", 0, 1024);
    else if (a == "--spec-m") { lp.spec_m = axd::cli::parse_int_flag(next(), "--spec-m", 1, 32); lp.explicit_spec_m = true; }
    else if (a == "--vram-margin-mb") lp.vram_margin_bytes = axd::cli::parse_u64_flag(next(), "--vram-margin-mb", 0, 1048576) * 1024ull * 1024ull;
    else if (a == "--relax") {
      srv_cfg.default_relax_r = axd::cli::parse_float_flag(next(), "--relax", 0.0f, 10.0f);
      if (!explicit_relax_prose && srv_cfg.default_relax_r <= 0.0f) srv_cfg.default_relax_r_prose = 0.0f;
    } else if (a == "--relax-prose") {
      srv_cfg.default_relax_r_prose = axd::cli::parse_float_flag(next(), "--relax-prose", 0.0f, 10.0f);
      explicit_relax_prose = true;
    } else if (a == "--no-relax") {
      srv_cfg.default_relax_r = 0.0f;
      srv_cfg.default_relax_r_prose = 0.0f;
    } else if (a == "--geglu-skip") lp.geglu_skip = static_cast<double>(axd::cli::parse_float_flag(next(), "--geglu-skip", 0.0f, 0.99f));
    else if (a == "--kv-q8") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::Int8; }
    else if (a == "--kv-f16") { kv_q8 = false; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::F16; }
    else if (a == "--kv-nvfp4") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4Fwht; }
    else if (a == "--kv-nvfp4-raw") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4; }
    else if (a == "--kv-mode") { kv_mode_flag = vx::parse_kv_mode_str(next()); explicit_kv_mode = true; kv_q8 = (kv_mode_flag != vx::KvMode::F16); }
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string_view> kServeFlags = {
          "--model", "--alias", "--model-id", "--drafter", "--no-drafter", "--mmproj", "--no-vision",
          "--lora", "--models-dir", "--models-max", "--config", "--vision-mode", "--vision-vram-layers",
          "--vision-tokens", "--allow-local-images", "--allow-remote-images", "--host", "--port",
          "--api-key", "--cors-origin", "--ctx", "--device", "--devices", "--tensor-split", "--pp",
          "--parallel", "--concurrency", "--unlock-concurrency", "--prefill-chunk", "--paged-kv",
          "--threads", "--spec-m", "--vram-margin-mb", "--relax", "--relax-prose", "--no-relax",
          "--geglu-skip", "--kv-q8", "--kv-f16", "--kv-nvfp4", "--kv-nvfp4-raw", "--kv-mode", "--help"};
      fail_unknown_flag("bxd serve", a, kServeFlags);
    }
  }
  (void)tensor_split_auto;
  if (!lp.devices.empty()) lp.device = lp.devices[0];
  lp.kv_mode = (explicit_kv_mode || config_kv_set) ? kv_mode_flag : resolve_cli_kv_mode(false, kv_mode_flag, kv_q8);
  validate_concurrency_spec(lp.conc, "bxd serve");
  srv_cfg.port = static_cast<uint16_t>(port_int);
  srv_cfg.max_parallel_slots = lp.conc.is_auto ? 0 : lp.conc.slots;
  srv_cfg.max_context = lp.max_ctx;
  srv_cfg.default_spec_window = (drafter_arg == "none") ? 1 : lp.spec_m;

  // Auto-enter Router Mode if zero model args given and local cache has downloaded models:
  if (model_path.empty() && models_dirs.empty()) {
    const auto cached = axd::cli::list_cached_bundles();
    if (!cached.empty()) {
      models_dirs.push_back(axd::cli::default_bxd_cache_dir());
    }
  }
  if (model_path.empty() && models_dirs.empty()) {
    vx::fail("bxd serve: specify a model path, directory, hf:org/repo, or --models-dir <dir> (or run `bxd pull hf:org/repo`)");
  }

  vx::probe::Options po;
  if (lp.devices.empty()) po.devices = {lp.device};
  else {
    for (int d : lp.devices) {
      if (std::find(po.devices.begin(), po.devices.end(), d) == po.devices.end()) po.devices.push_back(d);
    }
  }
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = build_effective_hw_envelope(pr, lp.devices, lp.pipeline_parallel, lp.tensor_split);

  // Discover Router Mode catalog (if `--models-dir` active):
  std::vector<axd::cli::DiscoveredBundle> router_bundles;
  if (!models_dirs.empty()) {
    router_bundles = axd::cli::discover_all_models_in_dirs(models_dirs, hw.vram_free_bytes);
    if (router_bundles.empty() && model_path.empty()) {
      vx::fail("bxd serve: no runnable GGUF bundles found in --models-dir");
    }
    srv_cfg.router_mode = true;
  }

  // Resolve primary model bundle (if provided):
  axd::cli::DiscoveredBundle primary_bundle;
  if (!model_path.empty()) {
    primary_bundle = resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                             mmproj_path, explicit_mmproj, no_vision, hw.vram_free_bytes);
    if (srv_cfg.model_id.empty()) srv_cfg.model_id = primary_bundle.id;
    primary_bundle.id = srv_cfg.model_id;
  } else if (!router_bundles.empty() && srv_cfg.model_id.empty()) {
    srv_cfg.model_id = router_bundles[0].id;
  }

  axd::server::OpenAIServer server(srv_cfg);

  // Populate Router Mode catalog & dynamic hot-swap loader (preserving explicit primary `--drafter`/`--mmproj`!):
  struct RouterEntry {
    axd::cli::DiscoveredBundle b;
    std::string drafter_arg;
    std::string mmproj_path;
  };
  std::unordered_map<std::string, RouterEntry> bundle_map;
  if (srv_cfg.router_mode) {
    std::vector<axd::server::ModelCatalogInfo> cat;
    for (const auto& rb : router_bundles) {
      RouterEntry re;
      re.b = rb;
      re.drafter_arg = no_drafter ? std::string("none")
                                  : (rb.drafter_path.empty() ? std::string("suffix")
                                                             : vx::platform::path_to_utf8(rb.drafter_path));
      re.mmproj_path = no_vision ? std::string() : vx::platform::path_to_utf8(rb.mmproj_path);
      bundle_map[rb.id] = re;
      axd::server::ModelCatalogInfo mi;
      mi.id = rb.id;
      mi.family = rb.family;
      mi.quant = rb.quant_hint;
      mi.size_bytes = rb.main_bytes;
      mi.context_length = lp.max_ctx;
      mi.loaded = false;
      mi.has_vision = !re.mmproj_path.empty();
      mi.has_drafter = (!re.drafter_arg.empty() && re.drafter_arg != "suffix" && re.drafter_arg != "none");
      cat.push_back(std::move(mi));
    }
    if (!model_path.empty()) {
      RouterEntry pre;
      pre.b = primary_bundle;
      pre.b.main_path = vx::platform::utf8_path(model_path);
      pre.drafter_arg = drafter_arg;
      pre.mmproj_path = mmproj_path;
      const bool existed = (bundle_map.find(primary_bundle.id) != bundle_map.end());
      bundle_map[primary_bundle.id] = pre;
      axd::server::ModelCatalogInfo mi;
      mi.id = primary_bundle.id;
      mi.family = primary_bundle.family;
      mi.quant = primary_bundle.quant_hint;
      mi.size_bytes = primary_bundle.main_bytes;
      mi.context_length = lp.max_ctx;
      mi.has_vision = !mmproj_path.empty();
      mi.has_drafter = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
      if (existed) {
        for (auto& existing_mi : cat) {
          if (existing_mi.id == primary_bundle.id) { existing_mi = mi; break; }
        }
      } else {
        cat.insert(cat.begin(), std::move(mi));
      }
    }
    server.set_model_catalog(std::move(cat));
    server.set_model_loader([&bundle_map, &pr, &hw, &lp](const std::string& req_id) {
      auto it = bundle_map.find(req_id);
      if (it == bundle_map.end()) vx::fail("Router Mode: unknown model '{}'", req_id);
      const auto& re = it->second;
      const std::string m_path = vx::platform::path_to_utf8(re.b.main_path);
      std::printf("[ROUTER] Loading model '%s' on demand...\n", req_id.c_str());
      return load_owned_server_bundle(m_path, re.drafter_arg, re.mmproj_path, re.b.id,
                                      re.b.quant_hint, re.b.main_bytes, pr, hw, lp);
    });
  }

  // Bind HTTP socket EARLY so `/health` immediately answers `503 {"status":"loading"}` while weights load!
  if (!model_path.empty()) {
    server.set_loading_state(true, srv_cfg.model_id);
  }
  server.bind_listening_socket();

  g_active_server.store(&server, std::memory_order_release);
  std::signal(SIGINT, handle_shutdown_signal);
#if defined(SIGTERM)
  std::signal(SIGTERM, handle_shutdown_signal);
#endif
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, TRUE);
#endif

  std::string async_load_error;
  std::thread loader_thread;
  if (!model_path.empty()) {
    loader_thread = std::thread([&]() {
      const bool ok = server.load_initial_runtime(
          srv_cfg.model_id,
          [&]() {
            return load_owned_server_bundle(
                model_path, drafter_arg, mmproj_path, srv_cfg.model_id,
                primary_bundle.quant_hint, primary_bundle.main_bytes, pr, hw, lp);
          },
          async_load_error);
      if (!ok) {
        if (!srv_cfg.router_mode) {
          server.request_stop();
        } else {
          std::fprintf(stderr, "[ROUTER] Initial load of '%s' failed: %s (server stays ready for other catalog models)\n",
                       srv_cfg.model_id.c_str(), async_load_error.c_str());
          async_load_error.clear();
        }
      }
    });
  }

  server.serve_forever();
  if (loader_thread.joinable()) loader_thread.join();

#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, FALSE);
#endif
  g_active_server.store(nullptr, std::memory_order_release);
  if (!async_load_error.empty()) {
    vx::fail("{}", async_load_error);
  }
  return 0;
}

#endif  // AXD_HAVE_CUDA

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(_WIN32)
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  std::vector<std::string> u8_args;
  std::vector<char*> u8_argv;
  int wargc = 0;
  if (LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc)) {
    u8_args.reserve(static_cast<size_t>(wargc));
    u8_argv.reserve(static_cast<size_t>(wargc) + 1);
    for (int i = 0; i < wargc; ++i) {
      const int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
      std::string s;
      if (n > 1) {
        s.resize(static_cast<size_t>(n));
        if (WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr) > 0) {
          s.pop_back();  // strip terminating NUL cleanly without ERROR_INSUFFICIENT_BUFFER (122)
        } else {
          s.clear();
        }
      }
      u8_args.push_back(std::move(s));
    }
    LocalFree(wargv);
    for (auto& s : u8_args) u8_argv.push_back(s.data());
    u8_argv.push_back(nullptr);
    argc = wargc;
    argv = u8_argv.data();
  }
#endif
  try {
    if (argc < 2) {
      print_usage();
      return 0;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      print_usage();
      return 0;
    }
    if (cmd == "--version" || cmd == "-v" || cmd == "-V" || cmd == "version") {
      std::printf("BlackwellXceed-Dense (bxd) v0.4.0 (%s)\n", vx::platform::build_id());
      return 0;
    }
    if (cmd == "pull") return cmd_pull(argc, argv);
    if (cmd == "list" || cmd == "ls") return cmd_list(argc, argv);
    if (cmd == "rm" || cmd == "remove") return cmd_rm(argc, argv);
    if (cmd == "probe") return cmd_probe();
    if (cmd == "plan") return cmd_plan(argc, argv);
#if defined(AXD_HAVE_CUDA)
    if (cmd == "kcheck") {
      int dev = 0;
      if (argc >= 4 && std::string_view(argv[2]) == "--device") dev = std::stoi(argv[3]);
      return axd::cli::run_gpu_kcheck(dev);
    }
    if (cmd == "vision-check") return cmd_vision_check(argc, argv);
    if (cmd == "speedbench") return cmd_speedbench(argc, argv);
    if (cmd == "quantize") return cmd_quantize(argc, argv);
    if (cmd == "run" || cmd == "bench" || cmd == "vx-prefill" || cmd == "prefill") return cmd_run(argc, argv);
    if (cmd == "chat" || cmd == "repl") return cmd_chat(argc, argv);
    if (cmd == "serve" || cmd == "server") return cmd_serve(argc, argv);
#endif
    vx::fail("Unknown command '{}' (run `bxd --help`)", cmd);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
