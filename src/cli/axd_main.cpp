#include <algorithm>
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
#include <unordered_set>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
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
#include <windows.h>
#include <shellapi.h>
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
                                                        bool pipeline_parallel) {
  const int d0 = devices.empty() ? 0 : devices[0];
  auto hw = axd::plan::envelope_from_probe(pr, d0);
  if (devices.size() <= 1) return hw;

  std::vector<int> uniq;
  for (int d : devices) {
    if (std::find(uniq.begin(), uniq.end(), d) == uniq.end()) uniq.push_back(d);
  }
  // If `--devices 0,0` is used on a single GPU for TP=2/PP=2 lockstep parity testing, keep single-GPU physical budget!
  if (uniq.size() <= 1) return hw;

  if (!pipeline_parallel && devices.size() == 2) {
    const auto hw1 = axd::plan::envelope_from_probe(pr, devices[1]);
    const uint64_t min_free = std::min(hw.vram_free_bytes, hw1.vram_free_bytes);
    const uint64_t min_tot = std::min(hw.vram_total_bytes, hw1.vram_total_bytes);
    const uint64_t tp_overhead = 192ull << 20;
    hw.vram_free_bytes = (min_free > tp_overhead) ? (2ull * (min_free - tp_overhead)) : min_free;
    hw.vram_total_bytes = 2ull * min_tot;
    hw.gddr_bw_gbs = hw.gddr_bw_gbs + hw1.gddr_bw_gbs;
    hw.gpu_name += " [TP=2]";
  } else if (pipeline_parallel) {
    uint64_t sum_free = 0;
    uint64_t sum_tot = 0;
    for (int ud : uniq) {
      const auto hwi = axd::plan::envelope_from_probe(pr, ud);
      sum_free += hwi.vram_free_bytes;
      sum_tot += hwi.vram_total_bytes;
    }
    hw.vram_free_bytes = sum_free;
    hw.vram_total_bytes = sum_tot;
    hw.gpu_name += " [PP=" + std::to_string(devices.size()) + "]";
  }
  return hw;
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
      "BlackwellXceed-Dense (`bxd` v0.3.1) - Blackwell sm_120a (RTX 50xx/PRO 6000) & sm_121a (DGX Spark GB10) Universal Dense LLM Engine\n"
      "\n"
      "Commands:\n"
      "  bxd probe\n"
      "      Measure local Blackwell GPU (sm_120a/sm_121a), GDDR7/LPDDR5X BW, PCIe H2D/D2H BW, and Host RAM BW.\n"
      "  bxd plan [--model <file.gguf> | --preset muse-glimmer-30b|gemma4-31b|gemma4-12b|qwen3-32b|llama3-70b]\n"
      "           [--card live|rtx5070-12g-win|rtx5060ti-16g-win|rtx5080-16g-win|rtx5080-16g|rtx5090-32g-win|rtx5090-32g|dgx-spark-128g|all-blackwell]\n"
      "           [--attn-type NVFP4] [--ffn-type VTQ_T3P5] [--global-ffn-type NVFP4] [--head-type NVFP4]\n"
      "           [--ctx 32768] [--parallel auto|1..64] [--unlock-concurrency] [--spec-m 16] [--drafter-mib 1270] [--vram-margin-mb 640]\n"
      "           [--kv-q8|--kv-f16|--kv-nvfp4|--kv-nvfp4-raw|--kv-mode int8|f16|nvfp4|nvfp4_fwht]\n"
      "      Compute exact Windows WDDM / Linux Full-VRAM or 3-Way Hybrid + Paged/NVFP4 KV + DFlash split & roofline tok/s.\n"
      "  bxd kcheck [--device 0]\n"
      "      Run Blackwell sm_120a NVFP4-SP / MXFP4 / MXFP8 / VTQ m16n8k16 / Gemma 4 d256+d512 / Mixed Muse-Glimmer & B=16 SpecTree checks.\n"
      "  bxd vision-check --mmproj <vision.gguf> --image <img_or_url> [--device 0]\n"
      "                   [--vision-mode auto|vram|hybrid|stream] [--vision-tokens 280] [--dump-f32 <out.bin>]\n"
      "      Encode a local or HTTP(S) image with the Gemma 4 27L or Muse-Glimmer 50L Vision Encoder.\n"
      "  bxd speedbench [--preset muse-glimmer-30b] [--ffn-type VTQ_T3P5] [--steps 16] [--device 0]\n"
      "      Live physical full-footprint throughput benchmark on hardware.\n"
      "  bxd quantize <input.gguf> <output.gguf> [--attn-type VTQ_T4] [--ffn-type VTQ_T3P5]\n"
      "               [--global-ffn-type VTQ_T3P5] [--head-type VTQ_T4] [--split-max-size 20G] [--device 0]\n"
      "      Native GPU-accelerated FITQ/VTQ mixed-tier GGUF converter (single-file or multi-shard split GGUF).\n"
      "  bxd run --model <file.gguf> [--drafter <dflash.gguf|suffix|none>] [--lora <adapter.gguf[:scale]>]\n"
      "          [--mmproj <vision.gguf>] [--vision-mode auto|vram|hybrid|stream] [--vision-tokens 280] [--image <img_or_url>]\n"
      "          [--prompt \"...\" | --prompt-file <sparkdash.json>] [--parallel auto|1..64] [--unlock-concurrency] [--prefill-chunk 512]\n"
      "          [--chat|--no-chat] [--reasoning-effort auto|low|medium|high|xhigh|none] [--max-tokens 128] [--ctx 8192]\n"
      "          [--temp 0.0] [--spec-m 16] [--vram-margin-mb 640] [--reps 1] [--paged-kv]\n"
      "          [--kv-q8|--kv-f16|--kv-nvfp4|--kv-nvfp4-raw|--kv-mode <mode>] [--devices 0,1] [--pp] [--device 0]\n"
      "      Run end-to-end variable-concurrency (1..64, up to 128 unlocked) Continuous-Batched Speculative + Paged/Radix KV + Vision benchmark.\n"
      "  bxd chat --model <file.gguf> [--drafter <dflash.gguf|suffix|none>] [--lora <adapter.gguf[:scale]>]\n"
      "           [--mmproj <vision.gguf>] [--system \"...\"] [--ctx 32768] [--kv-nvfp4] [--devices 0,1] [--pp]\n"
      "      Interactive multi-turn terminal chat REPL (/image, /system, /clear, /stats, /exit) with zero-reprefill KV reuse.\n"
      "  bxd serve --model <file.gguf> [--drafter <dflash.gguf|suffix|none>] [--lora <adapter.gguf[:scale]>]\n"
      "            [--mmproj <vision.gguf>] [--allow-local-images] [--allow-remote-images]\n"
      "            [--host 127.0.0.1] [--port 8080] [--ctx 32768] [--parallel auto|1..64] [--unlock-concurrency] [--prefill-chunk 512] [--paged-kv]\n"
      "            [--kv-q8|--kv-f16|--kv-nvfp4|--kv-nvfp4-raw|--kv-mode <mode>] [--devices 0,1] [--pp] [--device 0]\n"
      "      Start HTTP/1.1 Keep-Alive + Continuous-Batching OpenAI Server (/v1/chat/completions, /v1/completions,\n"
      "      /v1/embeddings, /tokenize, /detokenize, /slots, /metrics + Web UI).\n");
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

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--preset") preset = std::string(next());
    else if (a == "--card") card = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--ctx") popts.max_context = std::stoi(std::string(next()));
    else if (a == "--spec-m") popts.spec_window_m = std::stoi(std::string(next()));
    else if (a == "--drafter-mib") popts.drafter_vram_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    else if (a == "--vram-margin-mb") popts.wddm_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    else if (a == "--geglu-skip") popts.cpu_geglu_skip_ratio = std::stod(std::string(next()));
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
    else vx::fail("bxd plan: unknown argument '{}'", a);
  }
  if (popts.max_context < 128) vx::fail("bxd plan: --ctx must be >= 128");
  if (popts.spec_window_m < 1 || popts.spec_window_m > 32) vx::fail("bxd plan: --spec-m must be in [1, 32]");
  validate_concurrency_spec(plan_conc, "bxd plan");
  popts.parallel_slots = plan_conc.slots;

  axd::model::DenseModelSpec mspec;
  if (!model_path.empty()) {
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
  std::string drafter_arg = "suffix";
  std::string mmproj_path;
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
  int device = 0;
  std::vector<int> devices;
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

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = std::stoi(std::string(next()));
    else if (a == "--vision-tokens") vision_tokens = std::stoi(std::string(next()));
    else if (a == "--image") image_paths.push_back(std::string(next()));
    else if (a == "--prompt") prompt_text = std::string(next());
    else if (a == "--prompt-file") prompt_files.push_back(std::string(next()));
    else if (a == "--max-tokens") max_tokens = std::stoi(std::string(next()));
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--devices") devices = parse_devices_csv(next());
    else if (a == "--pp") pipeline_parallel = true;
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else if (a == "--concurrency" || a == "--parallel") {
      parse_concurrency_value(next(), run_conc, "bxd run --parallel");
    }
    else if (a == "--unlock-concurrency" || a == "--max-slots-unlock") run_conc.unlocked = true;
    else if (a == "--prefill-chunk") prefill_chunk = std::max(64, std::stoi(std::string(next())));
    else if (a == "--paged-kv") force_paged_kv = true;
    else if (a == "--prefill-only") prefill_only_lens.push_back(std::stoi(std::string(next())));
    else if (a == "--spec-m") { spec_m = std::stoi(std::string(next())); explicit_spec_m = true; }
    else if (a == "--vram-margin-mb") vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    else if (a == "--reps") reps = std::max(1, std::stoi(std::string(next())));
    else if (a == "--cooldown-temp") cooldown_temp = std::max(0, std::stoi(std::string(next())));
    else if (a == "--cooldown-sec") cooldown_sec = std::max(0, std::stoi(std::string(next())));
    else if (a == "--temp") temps.push_back(std::stof(std::string(next())));
    else if (a == "--relax") { relax_r = std::stof(std::string(next())); no_relax = (relax_r <= 0.0f); }
    else if (a == "--relax-prose") { relax_r_prose = std::stof(std::string(next())); explicit_relax_prose = true; }
    else if (a == "--no-relax") { no_relax = true; relax_r = 0.0f; relax_r_prose = 0.0f; }
    else if (a == "--geglu-skip") geglu_skip = std::stod(std::string(next()));
    else if (a == "--kv-q8") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::Int8; }
    else if (a == "--kv-f16") { kv_q8 = false; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::F16; }
    else if (a == "--kv-nvfp4") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4Fwht; }
    else if (a == "--kv-nvfp4-raw") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4; }
    else if (a == "--kv-mode") { kv_mode_flag = vx::parse_kv_mode_str(next()); explicit_kv_mode = true; kv_q8 = (kv_mode_flag != vx::KvMode::F16); }
    else if (a == "--chat") chat_mode = 1;
    else if (a == "--no-chat") chat_mode = 0;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else vx::fail("bxd run: unknown argument '{}'", a);
  }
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
  if (model_path.empty()) vx::fail("bxd run: --model <file.gguf> is required");
  if (max_ctx < 128) vx::fail("bxd run: --ctx must be >= 128");
  if (max_tokens < 1) vx::fail("bxd run: --max-tokens must be >= 1");
  if (spec_m < 1 || spec_m > 32) vx::fail("bxd run: --spec-m must be in [1, 32]");
  if (device < 0) vx::fail("bxd run: --device must be >= 0");
  validate_concurrency_spec(run_conc, "bxd run");
  const int cli_slot_max = run_conc.max_limit();
  concurrency = run_conc.is_auto ? 0 : run_conc.slots;
  if (temps.empty()) temps.push_back(0.0f);
  for (int pf_len : prefill_only_lens) {
    if (pf_len > 0 && max_ctx < pf_len + 64) max_ctx = pf_len + 64;
  }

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
  const auto hw = build_effective_hw_envelope(pr, devices, pipeline_parallel);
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

  // Variable VRAM-Adaptive Concurrency Ceiling (with `--parallel auto` or `--unlock-concurrency` / `BXD_UNLOCK_CONCURRENCY=1`):
  {
    auto drafter_for_slots = [&](int cand_slots) -> uint64_t {
      if (use_dflash && draft_mf) {
        return axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, cand_slots);
      }
      return drafter_vram_reserve;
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
        bound.spec, hw, probe_po, drafter_for_slots, cli_slot_max);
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

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices;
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
    std::vector<int32_t> warm(256, 101);
    (void)target_eng.prefill(warm, nullptr);
    for (int pf_len : prefill_only_lens) {
      if (pf_len <= 0) continue;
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

int cmd_chat(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "suffix";
  std::string mmproj_path;
  std::vector<std::string> lora_specs;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  std::string system_prompt;
  float temperature = 0.0f;
  int max_tokens = axd::server::resolve_default_max_tokens();
  int max_ctx = 32768;
  int device = 0;
  std::vector<int> devices;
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

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = std::stoi(std::string(next()));
    else if (a == "--vision-tokens") vision_tokens = std::stoi(std::string(next()));
    else if (a == "--system") system_prompt = std::string(next());
    else if (a == "--temp") temperature = std::stof(std::string(next()));
    else if (a == "--max-tokens") max_tokens = std::stoi(std::string(next()));
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--devices") devices = parse_devices_csv(next());
    else if (a == "--pp") pipeline_parallel = true;
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else if (a == "--spec-m") { spec_m = std::stoi(std::string(next())); explicit_spec_m = true; }
    else if (a == "--paged-kv") force_paged_kv = true;
    else if (a == "--vram-margin-mb") vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    else if (a == "--relax") relax_r = std::stof(std::string(next()));
    else if (a == "--relax-prose") relax_r_prose = std::stof(std::string(next()));
    else if (a == "--no-relax") { relax_r = 0.0f; relax_r_prose = 0.0f; }
    else if (a == "--kv-q8") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::Int8; }
    else if (a == "--kv-f16") { kv_q8 = false; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::F16; }
    else if (a == "--kv-nvfp4") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4Fwht; }
    else if (a == "--kv-nvfp4-raw") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4; }
    else if (a == "--kv-mode") { kv_mode_flag = vx::parse_kv_mode_str(next()); explicit_kv_mode = true; kv_q8 = (kv_mode_flag != vx::KvMode::F16); }
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else vx::fail("bxd chat: unknown argument '{}'", a);
  }
  if (!devices.empty()) device = devices[0];
  if (model_path.empty()) vx::fail("bxd chat: --model <file.gguf> is required");
  if (max_ctx < 256) vx::fail("bxd chat: --ctx must be >= 256");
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
  const auto hw = build_effective_hw_envelope(pr, devices, pipeline_parallel);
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

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = eff_spec_m;
  popts.set_kv_mode(eff_kv_mode);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  const auto splan = axd::plan::build_split_plan(bound.spec, hw, popts);

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices;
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

  std::printf("\n[BXD CHAT] Model='%s' | kv=%s | ctx=%d | spec_m=%d\n",
              bound.spec.name.c_str(), vx::kv_mode_name(target_eng.kv_mode()), max_ctx, eff_spec_m);
  std::printf("Commands: /image <path_or_url> | /system <prompt> | /clear | /stats | /exit\n");

  std::string line;
  while (true) {
    std::printf("\nUser> ");
    std::fflush(stdout);
    if (!std::getline(std::cin, line)) {
      std::printf("\n");
      break;
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;

    if (line == "/exit" || line == "/quit") break;
    if (line == "/help") {
      std::printf("  /image <path_or_url> : attach an image to your next message\n"
                  "  /system <prompt>     : set system prompt and reset chat history\n"
                  "  /clear               : reset chat history & KV cache\n"
                  "  /stats               : show last turn latency, tok/s, E[tau], and KV reuse\n"
                  "  /exit                : quit interactive REPL\n");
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
    if (line.starts_with("/image ")) {
      if (!vision_eng) {
        std::printf("[CHAT] Vision is not active (start `bxd chat` with `--mmproj <vision.gguf>`).\n");
        continue;
      }
      const std::string img_src = line.substr(7);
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

    const size_t prev_img_cnt = conv_images.size();
    for (auto& im : pending_turn_images) conv_images.push_back(std::move(im));
    pending_turn_images.clear();
    pending_turn_image_srcs.clear();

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
    const std::string formatted = axd::server::format_chat_messages(bound.spec.family, history, fopts, &muse_chan);
    auto prompt_ids = tok.encode(formatted);
    std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;
    if (vision_eng && !conv_images.empty()) {
      std::vector<int32_t> exp_ids;
      axd::server::expand_vision_placeholders(prompt_ids, conv_images, vision_eng->spec(), exp_ids, mm_spans);
      prompt_ids = std::move(exp_ids);
    }

    const int avail_gen = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
    if (avail_gen < 1) {
      std::printf("[CHAT] Context full (%zu tokens >= --ctx %d). Use `/clear` to start a fresh turn.\n",
                  prompt_ids.size(), max_ctx);
      history.pop_back();
      conv_images.resize(prev_img_cnt);
      continue;
    }
    const int eff_max = std::min(max_tokens, avail_gen);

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
          std::printf("\n[Thinking] ");
          printed_think_hdr = true;
        }
        acc_thought += ch.reasoning_delta;
        std::fwrite(ch.reasoning_delta.data(), 1, ch.reasoning_delta.size(), stdout);
        std::fflush(stdout);
      }
      if (!ch.content_delta.empty()) {
        if (!printed_reply_hdr) {
          std::printf("%sAssistant> ", printed_think_hdr ? "\n\n" : "\n");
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
    scfg.relax_r = (temperature <= 0.0f) ? relax_r : 0.0f;
    scfg.relax_r_prose = (temperature <= 0.0f) ? relax_r_prose : 0.0f;
    scfg.extra_eos_ids = extra_eos;
    scfg.tokenizer = &tok;
    scfg.reuse_prefix_len = static_cast<int>(lcp);
    scfg.preserve_kv_on_exit = true;
    scfg.mm_spans = std::move(mm_spans);
    scfg.on_token = [&](int32_t tid) -> bool {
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
      return true;
    };

    last_prompt_len = static_cast<int>(prompt_ids.size());
    last_res = axd::spec::generate_speculative(
        target_eng, draft_eng.get(), prompt_ids, eff_max, tok.eos_id(), scfg, dflash_eng.get());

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
    std::printf("\n  [%.2f tok/s | E[tau]=%.2f | TTFT=%.1f ms | KV reused %d/%d tok]\n",
                last_res.tok_per_sec(), last_res.mean_tau(), last_res.prefill_ms,
                last_res.reused_prefix_tokens, last_prompt_len);

    cached_kv_tokens.clear();
    if (last_res.committed_kv_len > 0) {
      cached_kv_tokens.assign(prompt_ids.begin(), prompt_ids.end());
      cached_kv_tokens.insert(cached_kv_tokens.end(), last_res.tokens.begin(), last_res.tokens.end());
      if (static_cast<size_t>(last_res.committed_kv_len) <= cached_kv_tokens.size()) {
        cached_kv_tokens.resize(static_cast<size_t>(last_res.committed_kv_len));
      } else {
        cached_kv_tokens.clear();
      }
    }

    axd::server::ChatMessage am;
    am.role = "assistant";
    am.content = acc_reply;
    am.reasoning_content = acc_thought;
    history.push_back(std::move(am));
  }
  return 0;
}

axd::server::OpenAIServer* g_active_server = nullptr;
void handle_shutdown_signal(int) {
  if (g_active_server) g_active_server->request_stop();
}
#if defined(_WIN32)
BOOL WINAPI handle_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
    if (g_active_server) g_active_server->request_stop();
    return TRUE;
  }
  return FALSE;
}
#endif

int cmd_serve(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "suffix";
  std::string mmproj_path;
  std::vector<std::string> lora_specs;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  axd::server::ServerConfig srv_cfg;
  srv_cfg.host = "127.0.0.1";
  srv_cfg.port = 8080;
  srv_cfg.model_id.clear();
  int port_int = 8080;
  int max_ctx = 4096;
  int device = 0;
  std::vector<int> devices;
  bool pipeline_parallel = false;
  int parallel_slots = 1;
  ConcurrencyCliSpec serve_conc;
  init_concurrency_from_env(serve_conc, 1);
  bool force_paged_kv = false;
  int threads = 0;
  int spec_m = 16;
  bool explicit_spec_m = false;
  double geglu_skip = 0.0;
  bool kv_q8 = true;
  bool explicit_kv_mode = false;
  vx::KvMode kv_mode_flag = vx::KvMode::Int8;
  bool explicit_relax_prose = false;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = std::stoi(std::string(next()));
    else if (a == "--vision-tokens") vision_tokens = std::stoi(std::string(next()));
    else if (a == "--allow-local-images") srv_cfg.allow_local_images = true;
    else if (a == "--allow-remote-images") srv_cfg.allow_remote_images = true;
    else if (a == "--host") srv_cfg.host = std::string(next());
    else if (a == "--port") port_int = std::stoi(std::string(next()));
    else if (a == "--model-id") srv_cfg.model_id = std::string(next());
    else if (a == "--api-key") srv_cfg.api_key = std::string(next());
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--devices") devices = parse_devices_csv(next());
    else if (a == "--pp") pipeline_parallel = true;
    else if (a == "--parallel" || a == "--concurrency") {
      parse_concurrency_value(next(), serve_conc, "bxd serve --parallel");
    }
    else if (a == "--unlock-concurrency" || a == "--max-slots-unlock") serve_conc.unlocked = true;
    else if (a == "--prefill-chunk") srv_cfg.prefill_chunk_tokens = std::max(64, std::stoi(std::string(next())));
    else if (a == "--paged-kv") force_paged_kv = true;
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else if (a == "--spec-m") { spec_m = std::stoi(std::string(next())); explicit_spec_m = true; }
    else if (a == "--vram-margin-mb") vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    else if (a == "--relax") {
      srv_cfg.default_relax_r = std::stof(std::string(next()));
      if (!explicit_relax_prose && srv_cfg.default_relax_r <= 0.0f) srv_cfg.default_relax_r_prose = 0.0f;
    } else if (a == "--relax-prose") {
      srv_cfg.default_relax_r_prose = std::stof(std::string(next()));
      explicit_relax_prose = true;
    } else if (a == "--no-relax") {
      srv_cfg.default_relax_r = 0.0f;
      srv_cfg.default_relax_r_prose = 0.0f;
    } else if (a == "--geglu-skip") geglu_skip = std::stod(std::string(next()));
    else if (a == "--kv-q8") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::Int8; }
    else if (a == "--kv-f16") { kv_q8 = false; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::F16; }
    else if (a == "--kv-nvfp4") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4Fwht; }
    else if (a == "--kv-nvfp4-raw") { kv_q8 = true; explicit_kv_mode = true; kv_mode_flag = vx::KvMode::NvFp4; }
    else if (a == "--kv-mode") { kv_mode_flag = vx::parse_kv_mode_str(next()); explicit_kv_mode = true; kv_q8 = (kv_mode_flag != vx::KvMode::F16); }
    else vx::fail("bxd serve: unknown argument '{}'", a);
  }
  if (!devices.empty()) device = devices[0];
  const vx::KvMode eff_kv_mode = resolve_cli_kv_mode(explicit_kv_mode, kv_mode_flag, kv_q8);
  kv_q8 = (eff_kv_mode != vx::KvMode::F16);

  if (model_path.empty()) vx::fail("bxd serve: --model <file.gguf> is required");
  if (port_int < 1 || port_int > 65535) vx::fail("bxd serve: --port {} out of range [1, 65535]", port_int);
  if (max_ctx < 128) vx::fail("bxd serve: --ctx must be >= 128");
  if (spec_m < 1 || spec_m > 32) vx::fail("bxd serve: --spec-m must be in [1, 32]");
  validate_concurrency_spec(serve_conc, "bxd serve");
  const int srv_slot_max = serve_conc.max_limit();
  parallel_slots = serve_conc.slots;
  if (device < 0) vx::fail("bxd serve: --device must be >= 0");
  srv_cfg.port = static_cast<uint16_t>(port_int);
  srv_cfg.max_parallel_slots = parallel_slots;

  vx::probe::Options po;
  if (devices.empty()) po.devices = {device};
  else {
    for (int d : devices) {
      if (std::find(po.devices.begin(), po.devices.end(), d) == po.devices.end()) po.devices.push_back(d);
    }
  }
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = build_effective_hw_envelope(pr, devices, pipeline_parallel);
  if (!explicit_spec_m && drafter_arg != "none" && parallel_slots == 1 &&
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

  if (srv_cfg.model_id.empty()) {
    srv_cfg.model_id = vx::platform::path_to_utf8(vx::platform::utf8_path(model_path).stem());
  }
  srv_cfg.max_context = max_ctx;
  srv_cfg.default_spec_window = (drafter_arg == "none") ? 1 : spec_m;

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  bool use_dflash = false;

  uint64_t drafter_vram_reserve = 0;
  const bool has_drafter_path = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
  const bool use_companion = (srv_cfg.default_spec_window > 1) && has_drafter_path;
  if (has_drafter_path && !use_companion) {
    std::printf("[DRAFTER] --spec-m 1 disables speculative decoding; skipping drafter '%s'\n", drafter_arg.c_str());
  }
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(
        vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, parallel_slots);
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

  // Variable VRAM-Adaptive Concurrency Ceiling for `bxd serve` (`--parallel auto` or `--unlock-concurrency`):
  {
    auto drafter_for_slots = [&](int cand_slots) -> uint64_t {
      if (use_dflash && draft_mf) {
        return axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, cand_slots);
      }
      return drafter_vram_reserve;
    };
    axd::plan::PlanOptions probe_po;
    probe_po.max_context = max_ctx;
    probe_po.spec_window_m = srv_cfg.default_spec_window;
    probe_po.set_kv_mode(eff_kv_mode);
    probe_po.drafter_vram_bytes = drafter_vram_reserve;
    probe_po.vision_vram_bytes = vision_vram_reserve;
    probe_po.wddm_margin_bytes = vram_margin_bytes;
    probe_po.cpu_geglu_skip_ratio = geglu_skip;
    const int safe_max_slots = axd::plan::recommend_max_parallel_slots(
        bound.spec, hw, probe_po, drafter_for_slots, srv_slot_max);
    if (serve_conc.is_auto) {
      parallel_slots = safe_max_slots;
      std::printf("[CONCURRENCY] Auto-selected --parallel %d for %s (ctx=%d, kv=%s, max_safe=%d)\n",
                  parallel_slots, hw.gpu_name.c_str(), max_ctx, vx::kv_mode_name(eff_kv_mode), safe_max_slots);
    } else if (!serve_conc.unlocked && parallel_slots > safe_max_slots) {
      std::printf("[CONCURRENCY] Auto-clamped --parallel %d -> %d to preserve 100%% VRAM residency on %s "
                  "(pass --unlock-concurrency or BXD_UNLOCK_CONCURRENCY=1 to override)\n",
                  parallel_slots, safe_max_slots, hw.gpu_name.c_str());
      parallel_slots = safe_max_slots;
    } else if (serve_conc.unlocked && parallel_slots > safe_max_slots) {
      std::printf("[CONCURRENCY] User unlocked --parallel %d (above auto VRAM cap %d on %s)\n",
                  parallel_slots, safe_max_slots, hw.gpu_name.c_str());
    }
    srv_cfg.max_parallel_slots = parallel_slots;
    if (use_dflash && draft_mf) {
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, eff_kv_mode, parallel_slots);
    }
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = srv_cfg.default_spec_window;
  popts.parallel_slots = parallel_slots;
  popts.set_kv_mode(eff_kv_mode);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  popts.cpu_geglu_skip_ratio = geglu_skip;
  const auto splan = axd::plan::build_split_plan(bound.spec, hw, popts);
  const std::string plan_txt = axd::plan::format_split_plan(bound.spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices;
  ecfg.pipeline_parallel = pipeline_parallel;
  ecfg.max_context = max_ctx;
  ecfg.cpu_threads = threads;
  ecfg.explicit_kv_mode = true;
  ecfg.kv_mode = eff_kv_mode;
  ecfg.max_slots = parallel_slots;
  ecfg.enable_paged_kv = force_paged_kv || (parallel_slots > 1);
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

  axd::server::OpenAIServer server(target_eng, draft_eng.get(), dflash_eng.get(), tok, srv_cfg, vision_eng.get());
  g_active_server = &server;
  std::signal(SIGINT, handle_shutdown_signal);
#if defined(SIGTERM)
  std::signal(SIGTERM, handle_shutdown_signal);
#endif
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, TRUE);
#endif
  server.serve_forever();
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, FALSE);
#endif
  g_active_server = nullptr;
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
