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
#include "gguf/gguf.h"
#include "model/dense_model.h"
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

#if defined(AXD_HAVE_CUDA)
struct LoadedPrompt {
  std::string label;
  std::string text;
  std::string json_schema;
};

// Reads a prompt (and optional `"json_schema"`) from a sparkDash JSON file or plain UTF-8 text file.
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
    return lp;
  }

  const auto root = axd::server::JsonValue::parse(raw);
  if (!root.is_object()) vx::fail("Prompt JSON '{}' root must be an object", path);
  const axd::server::JsonValue* item = &root;
  if (const auto* items = root.find("items"); items && items->is_array() && !items->arr.empty() && items->arr[0].is_object()) {
    item = &items->arr[0];
  }
  const auto* pval = item->find("p");
  if (!pval || !pval->is_string()) pval = item->find("prompt");
  if (!pval || !pval->is_string()) vx::fail("Prompt JSON '{}' has no string \"p\" field", path);
  lp.text = pval->str;

  if (const auto* js = item->find("json_schema"); js && js->is_object()) {
    lp.json_schema = js->dump();
  } else if (const auto* js_root = root.find("json_schema"); js_root && js_root->is_object()) {
    lp.json_schema = js_root->dump();
  }
  return lp;
}

const char* getenv_bxd_vxd(const char* bxd_name, const char* vxd_name) {
  if (const char* v = std::getenv(bxd_name); v && *v) return v;
  if (const char* v = std::getenv(vxd_name); v && *v) return v;
  return nullptr;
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
      "BlackwellXceed-Dense (`bxd` v0.3.0) - Blackwell sm_120a (RTX 50xx/PRO 6000) & sm_121a (DGX Spark GB10) Universal Dense LLM Engine\n"
      "\n"
      "Commands:\n"
      "  bxd probe\n"
      "      Measure local Blackwell GPU (sm_120a/sm_121a), GDDR7/LPDDR5X BW, PCIe H2D/D2H BW, and Host RAM BW.\n"
      "  bxd plan [--model <file.gguf> | --preset muse-glimmer-30b|gemma4-31b|gemma4-12b|qwen3-32b|llama3-70b]\n"
      "           [--card live|rtx5070-12g-win|rtx5060ti-16g-win|rtx5080-16g-win|rtx5080-16g|rtx5090-32g-win|rtx5090-32g|dgx-spark-128g|all-blackwell]\n"
      "           [--attn-type NVFP4] [--ffn-type VTQ_T3P5] [--global-ffn-type NVFP4] [--head-type NVFP4]\n"
      "           [--ctx 32768] [--spec-m 16] [--drafter-mib 1270] [--vram-margin-mb 640] [--geglu-skip 0.0] [--kv-q8|--kv-f16]\n"
      "      Compute exact Windows WDDM / Linux Full-VRAM or 3-Way Hybrid + DFlash split & roofline tok/s.\n"
      "  bxd kcheck [--device 0]\n"
      "      Run Blackwell sm_120a NVFP4-SP / MXFP4 / MXFP8 / VTQ m16n8k16 / Gemma 4 d256+d512 / Mixed Muse-Glimmer & B=16 SpecTree checks.\n"
      "  bxd vision-check --mmproj <vision.gguf> --image <img.png> [--device 0]\n"
      "                   [--vision-mode auto|vram|hybrid|stream] [--vision-tokens 280] [--dump-f32 <out.bin>]\n"
      "      Encode an image with the Gemma 4 27L or Muse-Glimmer 50L Vision Encoder, inspect VRAM/RAM placement, or dump FP32 features.\n"
      "  bxd speedbench [--preset muse-glimmer-30b] [--ffn-type VTQ_T3P5] [--steps 16] [--device 0]\n"
      "      Live physical full-footprint throughput benchmark on hardware.\n"
      "  bxd quantize <input.gguf> <output.gguf> [--attn-type VTQ_T4] [--ffn-type VTQ_T3P5]\n"
      "               [--global-ffn-type VTQ_T3P5] [--head-type VTQ_T4] [--device 0]\n"
      "      Native GPU-accelerated FITQ/VTQ mixed-tier GGUF converter.\n"
      "  bxd run --model <file.gguf> [--drafter <dflash.gguf|suffix|none>]\n"
      "          [--mmproj <vision.gguf>] [--vision-mode auto|vram|hybrid|stream] [--vision-tokens 280] [--image <img.png>]\n"
      "          [--prompt \"...\" | --prompt-file <sparkdash.json>] [--chat|--no-chat]\n"
      "          [--reasoning-effort auto|low|medium|high|xhigh|none] [--max-tokens 128] [--ctx 8192]\n"
      "          [--temp 0.0] [--spec-m 16] [--vram-margin-mb 640] [--reps 1] [--cooldown-temp 0] [--cooldown-sec 0]\n"
      "          [--relax 0.0] [--relax-prose 0.0] [--no-relax] [--kv-q8|--kv-f16] [--device 0]\n"
      "      Run end-to-end Full-VRAM / 3-Way Hybrid + DFlash + Vision inference / sparkDash benchmark.\n"
      "  bxd serve --model <file.gguf> [--drafter <dflash.gguf|suffix|none>]\n"
      "            [--mmproj <vision.gguf>] [--vision-mode auto|vram|hybrid|stream] [--vision-tokens 280] [--allow-local-images]\n"
      "            [--host 127.0.0.1] [--port 8080] [--ctx 8192] [--spec-m 16] [--vram-margin-mb 640]\n"
      "            [--relax 0.0] [--relax-prose 0.0] [--no-relax] [--kv-q8|--kv-f16]\n"
      "            [--model-id <name>] [--api-key <token>] [--geglu-skip 0.0] [--device 0]\n"
      "      Start OpenAI-compatible HTTP/SSE Tool Calling + Vision + Text server (/v1/chat/completions, /v1/completions + Web UI).\n");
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
    else if (a == "--kv-q8") popts.kv_fp8_or_q8 = true;
    else if (a == "--kv-f16") popts.kv_fp8_or_q8 = false;
    else if (a == "--no-dma") popts.enable_pcie_dma_overlap = false;
    else if (a == "--no-cpu") popts.enable_cpu_avx2_overlap = false;
    else vx::fail("bxd plan: unknown argument '{}'", a);
  }
  if (popts.max_context < 128) vx::fail("bxd plan: --ctx must be >= 128");
  if (popts.spec_window_m < 1 || popts.spec_window_m > 32) vx::fail("bxd plan: --spec-m must be in [1, 32]");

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
    const auto sp = axd::plan::build_split_plan(mspec, hw, popts);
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

void write_u32(std::ofstream& out, uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& out, uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); }
void write_str(std::ofstream& out, std::string_view s) {
  write_u64(out, s.size());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void write_gguf_val(std::ofstream& out, const vx::gguf::Value& v) {
  using VT = vx::gguf::ValueType;
  write_u32(out, static_cast<uint32_t>(v.type));
  switch (v.type) {
    case VT::U8:  { uint8_t x = static_cast<uint8_t>(v.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::I8:  { int8_t x = static_cast<int8_t>(v.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::U16: { uint16_t x = static_cast<uint16_t>(v.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
    case VT::I16: { int16_t x = static_cast<int16_t>(v.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
    case VT::U32: { uint32_t x = static_cast<uint32_t>(v.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::I32: { int32_t x = static_cast<int32_t>(v.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::U64: { uint64_t x = static_cast<uint64_t>(v.i); out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::I64: { int64_t x = v.i; out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::BOOL:{ uint8_t x = v.i ? 1 : 0; out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::F32: { float x = static_cast<float>(v.f); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::F64: { double x = v.f; out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::STRING: write_str(out, v.s); break;
    case VT::ARRAY: {
      write_u32(out, static_cast<uint32_t>(v.elem));
      write_u64(out, v.count);
      for (uint64_t idx = 0; idx < v.count; ++idx) {
        vx::gguf::Value ev;
        ev.type = v.elem;
        if (v.elem == VT::STRING) ev.s = v.strings[idx];
        else if (v.elem == VT::F32 || v.elem == VT::F64) ev.f = v.floats[idx];
        else ev.i = v.ints[idx];
        switch (ev.type) {
          case VT::U8:  { uint8_t x = static_cast<uint8_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::I8:  { int8_t x = static_cast<int8_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::U16: { uint16_t x = static_cast<uint16_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
          case VT::I16: { int16_t x = static_cast<int16_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
          case VT::U32: { uint32_t x = static_cast<uint32_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::I32: { int32_t x = static_cast<int32_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::U64: { uint64_t x = static_cast<uint64_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::I64: { int64_t x = ev.i; out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::BOOL:{ uint8_t x = ev.i ? 1 : 0; out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::F32: { float x = static_cast<float>(ev.f); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::F64: { double x = ev.f; out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::STRING: write_str(out, ev.s); break;
          default: vx::fail("Unsupported nested GGUF array element");
        }
      }
      break;
    }
  }
}

int cmd_quantize(int argc, char** argv) {
  if (argc < 4) vx::fail("Usage: bxd quantize <input.gguf> <output.gguf> [--attn-type VTQ_T4] [--ffn-type VTQ_T3P5] [--global-ffn-type VTQ_T4] [--head-type VTQ_T4]");
  const std::string in_path = argv[2];
  const std::string out_path = argv[3];
  uint32_t attn_t = static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
  uint32_t ffn_t = static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5);
  uint32_t global_ffn_t = axd::model::LayerSpec::kTypeInherit;
  uint32_t head_t = static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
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
    else if (a == "--device") dev = std::stoi(std::string(next()));
    else vx::fail("bxd quantize: unknown argument '{}'", a);
  }
  if (global_ffn_t == axd::model::LayerSpec::kTypeInherit) global_ffn_t = attn_t;
  auto check_trellis = [](uint32_t t, const char* flag) {
    if (!vx::quant::fitq::is_fitq(static_cast<int>(t)) && !vx::quant::vtq::is_vtq(static_cast<int>(t))) {
      vx::fail("bxd quantize: {}='{}' is not supported by native GPU trellis quantize (expected FITQ_T2..T5 or VTQ_T2..T5; "
               "for NVFP4/MXFP8/hybrid conversion use tools/blackwell/convert_hf_muse_glimmer_blackwell.py)",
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

  struct OutTensorPlan {
    const vx::gguf::TensorInfo* src;
    uint32_t dst_type;
    uint64_t dst_bytes;
    uint64_t dst_offset;
  };
  std::vector<OutTensorPlan> plans;
  plans.reserve(all_tensors.size());
  uint64_t cur_off = 0;
  auto align_up = [&](uint64_t v) { return (v + align - 1) & ~(align - 1); };

  std::unordered_set<std::string> requantized_parents;
  for (const auto* ti : all_tensors) {
    const uint32_t dt = classify_target_type(*ti);
    if (dt != ti->type) {
      requantized_parents.insert(ti->name);
    }
  }

  for (const auto* ti : all_tensors) {
    // Strip NVFP4 companion scalars (`.scale2` / `.input_scale`) whenever their parent weight is re-quantized
    // to FITQ/VTQ (otherwise re-loading would observe stale companion scalars!). Preserve for verbatim NVFP4 tensors.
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
    cur_off = align_up(cur_off);
    plans.push_back(OutTensorPlan{ti, dt, db, cur_off});
    cur_off += db;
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

  std::ofstream out(vx::platform::utf8_path(out_path), std::ios::binary);
  if (!out) vx::fail("bxd quantize: cannot open '{}' for writing", out_path);

  out.write("GGUF", 4);
  write_u32(out, 3);
  write_u64(out, plans.size());
  write_u64(out, kvs.size());
  for (const auto& [k, v] : kvs) {
    write_str(out, k);
    write_gguf_val(out, v);
  }
  for (const auto& p : plans) {
    write_str(out, p.src->name);
    write_u32(out, static_cast<uint32_t>(p.src->shape.size()));
    for (uint64_t d : p.src->shape) write_u64(out, d);
    write_u32(out, p.dst_type);
    write_u64(out, p.dst_offset);
  }

  const uint64_t hdr_end = static_cast<uint64_t>(out.tellp());
  const uint64_t data_start = align_up(hdr_end);
  if (data_start > hdr_end) {
    std::vector<char> zeros(static_cast<size_t>(data_start - hdr_end), 0);
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }

  uint64_t written_off = 0;
  for (size_t idx = 0; idx < plans.size(); ++idx) {
    const auto& p = plans[idx];
    if (p.dst_offset > written_off) {
      std::vector<char> pad(static_cast<size_t>(p.dst_offset - written_off), 0);
      out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      written_off = p.dst_offset;
    }

    const uint8_t* src_ptr = mf.tensor_data(*p.src);
    if (p.dst_type == p.src->type) {
      out.write(reinterpret_cast<const char*>(src_ptr), static_cast<std::streamsize>(p.dst_bytes));
    } else {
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
                  idx + 1, plans.size(), p.src->name.c_str(),
                  std::string(vx::ggml_type_name(p.src->type)).c_str(),
                  std::string(vx::ggml_type_name(p.dst_type)).c_str(),
                  p.dst_bytes / 1048576.0, last_sqnr);
    }
    written_off += p.dst_bytes;
  }
  out.close();
  std::printf("Saved quantized GGUF to '%s' (%.2f GiB)\n", out_path.c_str(), (data_start + written_off) / 1073741824.0);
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

  const auto rgb = axd::vision::load_image_from_source(image_path);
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
  int threads = 0;
  int spec_m = 16;
  bool explicit_spec_m = false;
  int reps = 1;
  int cooldown_temp = 0;
  int cooldown_sec = 0;
  double geglu_skip = 0.0;
  float relax_r = 0.0f;        // Default 100% strict lossless
  float relax_r_prose = 0.0f;  // Default 100% strict lossless
  bool no_relax = false;
  bool explicit_relax_prose = false;
  bool kv_q8 = true;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  int chat_mode = -1;  // -1 = auto (ON for MuseGlimmer & Gemma4 instruct), 0 = raw prompt, 1 = wrap chat template
  std::string reasoning_effort = "auto";  // MuseGlimmer default: `auto` (to=user for structured/code/JSON, to=self low for prose/Q&A)
  if (const char* env_re = getenv_bxd_vxd("BXD_REASONING_EFFORT", "VXD_REASONING_EFFORT")) {
    reasoning_effort = env_re;
  } else if (const char* env_th = getenv_bxd_vxd("BXD_CHAT_THINK", "VXD_CHAT_THINK")) {
    reasoning_effort = (std::atoi(env_th) != 0) ? "low" : "none";
  }

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = std::stoi(std::string(next()));
    else if (a == "--vision-tokens") vision_tokens = std::stoi(std::string(next()));
    else if (a == "--image") image_paths.push_back(std::string(next()));
    else if (a == "--prompt") prompt_text = std::string(next());
    else if (a == "--prompt-file") prompt_files.push_back(std::string(next()));
    else if (a == "--max-tokens") max_tokens = std::stoi(std::string(next()));
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--threads") threads = std::stoi(std::string(next()));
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
    else if (a == "--kv-q8") kv_q8 = true;
    else if (a == "--kv-f16") kv_q8 = false;
    else if (a == "--chat") chat_mode = 1;
    else if (a == "--no-chat") chat_mode = 0;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else vx::fail("bxd run: unknown argument '{}'", a);
  }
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
  if (temps.empty()) temps.push_back(0.0f);
  for (int pf_len : prefill_only_lens) {
    if (pf_len > 0 && max_ctx < pf_len + 64) max_ctx = pf_len + 64;
  }

  std::vector<LoadedPrompt> cases;
  if (!prompt_files.empty()) {
    for (const auto& pf : prompt_files) cases.push_back(load_prompt_case(pf));
  } else {
    cases.push_back(LoadedPrompt{"inline", prompt_text, ""});
  }

  vx::probe::Options po;
  po.devices = {device};
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);
  // Auto-promote default speculative tree window to `M = 32` (`NP = 4` single weight read!) on Unified-Memory
  // / bandwidth-bound high-memory Blackwell (e.g. DGX Spark GB10 128GB LPDDR5X)!
  if (!explicit_spec_m && drafter_arg != "none" &&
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
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, kv_q8);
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
      // Reserve fixed tensors + ping-pong slab + chunk scratch + transient image activations (including 4K images!)
      // so `HybridDenseEngine` max_batch/unpack promotion never starves Stream/Hybrid/Auto vision encoding!
      vision_vram_reserve = (bound.spec.family == axd::model::Family::MuseGlimmer)
                                ? (384ull * 1024 * 1024)
                                : (320ull * 1024 * 1024);
    }
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = eff_spec_m;
  popts.kv_fp8_or_q8 = kv_q8;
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
  ecfg.max_context = max_ctx;
  ecfg.cpu_threads = threads;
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
  // Unmap the 13.75 GiB GGUF file mapping immediately after weights are uploaded/unpacked into VRAM & NUMA DRAM!
  mf_holder.reset();
  auto& target_eng = *target_eng_ptr;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready in %.2f s (max_batch=%d, pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
              std::chrono::duration<double>(t_load1 - t_load0).count(),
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
    std::printf("[DFLASH] Ready '%s' (%dL, B=%d, mask=%d, reserve=%.1f MiB) in %.2f s\n",
                dflash_eng->spec().name.c_str(),
                dflash_eng->spec().n_layer,
                dflash_eng->block_size(),
                dflash_eng->spec().mask_token_id,
                drafter_vram_reserve / 1048576.0,
                std::chrono::duration<double>(td1 - td0).count());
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
      const auto rgb = axd::vision::load_image_from_source(ip);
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

  for (float temp : temps) {
    for (const auto& c : cases) {
      std::string formatted = c.text;
      std::string route_tag = "raw";
      axd::server::MuseInitialChannel muse_init_chan = axd::server::MuseInitialChannel::User;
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

          const bool has_schema = !c.json_schema.empty();
          bool think_on = false;
          if (bound.spec.family == axd::model::Family::MuseGlimmer) {
            if (has_schema || reasoning_effort == "none" || reasoning_effort == "off") {
              think_on = false;
            } else if (reasoning_effort == "auto") {
              think_on = axd::server::should_use_muse_thinking_auto(msgs, has_schema);
            } else {
              think_on = true;
            }
            route_tag = think_on ? "to=self" : "to=user";
          } else {
            think_on = (!has_schema && reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
            route_tag = axd::model::family_name(bound.spec.family);
          }
          axd::server::ChatFormatOptions fopts;
          fopts.enable_thinking = think_on;
          fopts.reasoning_effort = reasoning_effort;
          fopts.response_schema_json = c.json_schema;
          fopts.template_style = chat_style;
          formatted = axd::server::format_chat_messages(bound.spec.family, msgs, fopts, &muse_init_chan);
        }
      } else if (!cli_encoded_images.empty()) {
        const std::string_view raw_ph = (bound.spec.family == axd::model::Family::Gemma4) ? "<|image|>" : "<|patch|>";
        if (formatted.find(raw_ph) == std::string::npos) {
          std::string prefix;
          for (size_t k = 0; k < cli_encoded_images.size(); ++k) prefix.append(raw_ph);
          formatted = prefix + formatted;
        }
      }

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
      if (!c.json_schema.empty()) {
        if (!vocab_trie) vocab_trie = axd::spec::VocabByteTrie::build(tok);
        grammar = std::make_unique<axd::spec::JsonSchemaGrammar>(c.json_schema, vocab_trie, all_end_toks);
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
        (void)axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, std::min(16, eff_max_tokens), tok.eos_id(), scfg, dflash_eng.get());
      }

      axd::spec::SpecResult best_res;
      double best_tps = -1.0;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, c.label.c_str());
        scfg.seed = 42 + static_cast<uint64_t>(r);
        auto res = axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, eff_max_tokens, tok.eos_id(), scfg, dflash_eng.get());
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
        std::printf("\n--- Thinking [%s] ---\n%s\n", c.label.c_str(), decoded_thinking.c_str());
      }
      std::printf("\n--- Output [%s | T=%.1f | guided=%s] ---\n%s\n--------------\n",
                  c.label.c_str(), temp, grammar ? "yes" : "no", decoded.c_str());
      std::printf("[RESULT] case=%s | route=%s | T=%.1f | guided=%s%s | prefill=%zu tok / %.2f ms (%.1f tok/s) | decode_best_of_%d=%zu tok / %.2f ms (%.2f tok/s) | E[tau]=%.2f (%llu rounds, draft=%.1f ms, sfx_byp=%llu, xw=%.1f ms, cpu=%.1f ms) | lossless=%s\n",
                  c.label.c_str(), route_tag.c_str(), temp,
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
                  lossless_str.c_str());
    }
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
  int threads = 0;
  int spec_m = 16;
  bool explicit_spec_m = false;
  double geglu_skip = 0.0;
  bool kv_q8 = true;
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
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = std::stoi(std::string(next()));
    else if (a == "--vision-tokens") vision_tokens = std::stoi(std::string(next()));
    else if (a == "--allow-local-images") srv_cfg.allow_local_images = true;
    else if (a == "--host") srv_cfg.host = std::string(next());
    else if (a == "--port") port_int = std::stoi(std::string(next()));
    else if (a == "--model-id") srv_cfg.model_id = std::string(next());
    else if (a == "--api-key") srv_cfg.api_key = std::string(next());
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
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
    else if (a == "--kv-q8") kv_q8 = true;
    else if (a == "--kv-f16") kv_q8 = false;
    else vx::fail("bxd serve: unknown argument '{}'", a);
  }
  if (model_path.empty()) vx::fail("bxd serve: --model <file.gguf> is required");
  if (port_int < 1 || port_int > 65535) vx::fail("bxd serve: --port {} out of range [1, 65535]", port_int);
  if (max_ctx < 128) vx::fail("bxd serve: --ctx must be >= 128");
  if (spec_m < 1 || spec_m > 32) vx::fail("bxd serve: --spec-m must be in [1, 32]");
  if (device < 0) vx::fail("bxd serve: --device must be >= 0");
  srv_cfg.port = static_cast<uint16_t>(port_int);

  vx::probe::Options po;
  po.devices = {device};
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);
  // Auto-promote default speculative tree window to `M = 32` (`NP = 4` single weight read!) on Unified-Memory
  // / bandwidth-bound high-memory Blackwell (e.g. DGX Spark GB10 128GB LPDDR5X)!
  if (!explicit_spec_m && drafter_arg != "none" &&
      (hw.is_unified || (hw.cc_major >= 12 && hw.vram_total_bytes >= (22ull << 30) && hw.gddr_bw_gbs > 0.0 && hw.gddr_bw_gbs < 400.0))) {
    spec_m = 32;
  }

  auto mf_holder = std::make_unique<vx::gguf::ModelFiles>(
      vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path)));
  const auto bound = axd::model::bind_dense_gguf(*mf_holder);
  axd::tok::Tokenizer tok(axd::tok::load_vocab_from_gguf(*mf_holder));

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
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, kv_q8);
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
      // Reserve fixed tensors + ping-pong slab + chunk scratch + transient image activations (including 4K images!)
      // so `HybridDenseEngine` max_batch/unpack promotion never starves Stream/Hybrid/Auto vision encoding!
      vision_vram_reserve = (bound.spec.family == axd::model::Family::MuseGlimmer)
                                ? (384ull * 1024 * 1024)
                                : (320ull * 1024 * 1024);
    }
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = srv_cfg.default_spec_window;
  popts.kv_fp8_or_q8 = kv_q8;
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
  ecfg.max_context = max_ctx;
  ecfg.cpu_threads = threads;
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
  std::printf("[ENGINE] Ready in %.2f s (max_batch=%d, pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              target_eng.stats().max_batch,
              target_eng.stats().pf_pinned_layers, bound.spec.n_layer,
              target_eng.stats().unpacked_i8_layers, bound.spec.n_layer);

  if (use_dflash && draft_mf) {
    const auto td0 = std::chrono::steady_clock::now();
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, device, max_ctx);
    draft_mf.reset();
    const auto td1 = std::chrono::steady_clock::now();
    std::printf("[DFLASH] Ready '%s' (%dL, B=%d, mask=%d, reserve=%.1f MiB) in %.2f s\n",
                dflash_eng->spec().name.c_str(),
                dflash_eng->spec().n_layer,
                dflash_eng->block_size(),
                dflash_eng->spec().mask_token_id,
                drafter_vram_reserve / 1048576.0,
                std::chrono::duration<double>(td1 - td0).count());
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
    if (cmd == "serve" || cmd == "server") return cmd_serve(argc, argv);
#endif
    vx::fail("Unknown command '{}' (run `bxd --help`)", cmd);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
