#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include "cli/bundle_hub.h"
#include "core/ggml_types.h"
#include "core/kv_mode.h"
#include "engine/hybrid_engine.h"
#include "engine/kv_page_pool.h"
#include "gguf/gguf.h"
#include "gguf/gguf_writer.h"
#include "kern/cpu_fitq_avx2.h"
#include "model/dense_model.h"
#include "model/lora.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "kern/fitq_sp.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "server/openai_server.h"
#include "server/protocol_adapters.h"
#include "server/webui_html.h"
#include "spec/adaptive_relax.h"
#include "spec/dflash_act_state.h"
#include "spec/json_grammar.h"
#include "spec/prose.h"
#include "spec/token_recycling.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision_image.h"
#if defined(AXD_HAVE_CUDA)
#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include <cuda_runtime.h>
#include "spec/dflash_drafter.h"
#include "spec/speculative.h"
#endif

namespace {

int g_fails = 0;
#define AXD_EXPECT(cond, msg)                                                   \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++g_fails;                                                                \
    }                                                                           \
  } while (0)

void test_gemma4_31b_anatomy_and_planner() {
  const auto spec = axd::model::make_preset_spec(
      "gemma4-31b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));

  AXD_EXPECT(spec.n_layer == 60, "Gemma 4 31B has 60 layers");
  AXD_EXPECT(spec.count_sliding_layers() == 50, "Gemma 4 31B has 50 Local SWA layers");
  AXD_EXPECT(spec.count_global_layers() == 10, "Gemma 4 31B has 10 Global layers");
  AXD_EXPECT(spec.count_k_eq_v_layers() == 10, "Gemma 4 31B has 10 Unified K==V layers");
  const double params_b = spec.total_params() / 1e9;
  AXD_EXPECT(params_b > 30.5 && params_b < 30.9, "Gemma 4 31B total params == ~30.70B");

  axd::plan::PlanOptions opts;
  opts.max_context = 16384;
  opts.spec_window_m = 16;

  // Test across 8GB (RTX 3070), 12GB (RTX 3060), and 24GB (RTX 3090) sm_86 cards!
  axd::plan::PlanOptions opts_8k = opts;
  opts_8k.max_context = 8192;
  const auto plan_8g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3070-8g"), opts_8k);
  const auto plan_12g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3060-12g"), opts);
  const auto plan_24g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3090-24g"), opts);

  AXD_EXPECT(plan_8g.attn_layers_in_vram == 60, "All 60 Attention layers of Gemma 4 31B fit inside 8GB RTX 3070 VRAM at 8K ctx!");
  AXD_EXPECT(plan_12g.attn_layers_in_vram == 60, "All 60 Attention layers fit inside 12GB RTX 3060 VRAM!");
  AXD_EXPECT(plan_12g.kv_cache_vram_bytes < plan_12g.naive_kv_cache_bytes / 8,
             "INT8 SWA Ring shrinks 16K KV cache by >8x vs naive FP16 full-context KV");
  AXD_EXPECT(plan_12g.ffn_vram_ratio > 0.35 && plan_12g.ffn_dma_ratio > 0.03 && plan_12g.ffn_cpu_ratio > 0.10,
             "12GB RTX 3060 engages balanced 3-Way (VRAM + PCIe DMA + Dual-NUMA INT8-AVX2) FFN split");
  AXD_EXPECT(plan_24g.host_pinned_dma_bytes == 0 && plan_24g.host_avx2_ram_bytes == 0,
             "24GB RTX 3090 runs Gemma 4 31B FITQ 100% All-VRAM");

  // Test VRAM-Gated GeGLU Dynamic Sparsity (`cpu_geglu_skip_ratio = 0.60`)
  axd::plan::PlanOptions sparse_opts = opts;
  sparse_opts.cpu_geglu_skip_ratio = 0.60;
  const auto plan_12g_sparse = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3060-12g"), sparse_opts);
  AXD_EXPECT(plan_12g_sparse.vram_cpu_gate_router_bytes > 0, "VRAM GeGLU gate router allocated for CPU FFN slice");
  AXD_EXPECT(plan_12g_sparse.host_avx2_active_bytes < plan_12g_sparse.host_avx2_ram_bytes / 2,
             "60% GeGLU cold-channel skipping cuts active CPU DDR reads by >2x");
  AXD_EXPECT(plan_12g_sparse.est_ar_tok_s > plan_12g.est_ar_tok_s * 1.30,
             "GeGLU dynamic sparsity accelerates M=1 AR decode throughput by >30%");

  // Also test Qwen3-32B SwiGLU Dense expansion preset
  const auto qwen_spec = axd::model::make_preset_spec("qwen3-32b");
  const auto qwen_plan = axd::plan::build_split_plan(qwen_spec, axd::plan::make_preset_card("rtx3060-12g"), opts);
  AXD_EXPECT(qwen_spec.act == axd::model::ActKind::SwiGLU, "Qwen3-32B binds as SwiGLU");
  AXD_EXPECT(qwen_plan.total_vram_used_bytes <= qwen_plan.usable_vram_budget, "WDDM budget strictly respected");

  // Test Muse-Glimmer-1.5-30B (27.85B Dense Text + DFlash-2) on a SINGLE 16GB Tesla V100 (sm_70): 100% Full-VRAM!
  const auto muse_spec = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
  AXD_EXPECT(muse_spec.n_layer == 52, "Muse-Glimmer-1.5-30B has 52 layers");
  AXD_EXPECT(muse_spec.count_sliding_layers() == 39, "Muse-Glimmer-1.5-30B has 39 SWA W=2048 layers");
  AXD_EXPECT(muse_spec.count_global_layers() == 13, "Muse-Glimmer-1.5-30B has 13 Global NoPE layers");
  axd::plan::PlanOptions v100_opts;
  v100_opts.max_context = 32768;
  v100_opts.spec_window_m = 16;
  v100_opts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // DFlash-2 5L FITQ_T3P5 + Q8_0 CandidateSelector
  const auto v100_plan = axd::plan::build_split_plan(muse_spec, axd::plan::make_preset_card("v100-16g"), v100_opts);
  AXD_EXPECT(v100_plan.attn_layers_in_vram == 52, "All 52 Gated-Attention layers fit in V100 16GB VRAM");
  AXD_EXPECT(v100_plan.host_pinned_dma_bytes == 0 && v100_plan.host_avx2_ram_bytes == 0,
             "Muse-Glimmer-1.5-30B + DFlash-2 + 32K KV runs 100% ALL-VRAM (0 PCIe/CPU offload!) on a single 16GB V100!");
  std::printf(" [PASS] Muse-Glimmer-1.5-30B (Single V100 16GB 100%% Full-VRAM!) & Gemma-4 3-Way Split Planner\n");
}

void test_dual_tokenizer() {
  // 1. SentencePiece ("llama") mode for Gemma 4
  axd::tok::VocabConfig spm;
  spm.model = "llama";
  spm.tokens = {"<pad>", "<bos>", "<eos>", "<unk>", "<start_of_turn>", "<end_of_turn>",
                "\xE2\x96\x81", "H", "e", "l", "o", "\xE2\x96\x81Hello", "He", "llo"};
  spm.scores = {0, 0, 0, 0, 0, 0, -1.0f, -5.0f, -5.0f, -5.0f, -5.0f, -0.5f, -2.0f, -2.0f};
  spm.types = {3, 3, 3, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1};
  spm.bos_id = 1;
  spm.eos_id = 2;
  spm.add_bos = true;
  spm.add_space_prefix = false;

  axd::tok::Tokenizer tok_spm(spm);
  const auto ids = tok_spm.encode("<start_of_turn>Hello Hello<end_of_turn>");
  AXD_EXPECT(!ids.empty() && ids[0] == 1 && ids[1] == 4 && ids.back() == 5, "Gemma SPM special token & BOS handling");
  const std::string roundtrip = tok_spm.decode(ids, /*skip_special=*/true);
  AXD_EXPECT(roundtrip == "Hello Hello", "Gemma SPM U+2581 space roundtrip");

  // 2. Byte-BPE ("gpt2") mode for Llama / Qwen
  axd::tok::VocabConfig bpe;
  bpe.model = "gpt2";
  bpe.tokens = {"<|endoftext|>", "a", "b", "c", "ab", "abc"};
  bpe.types = {3, 1, 1, 1, 1, 1};
  bpe.merges = {"a b", "ab c"};
  bpe.bos_id = -1;
  bpe.eos_id = 0;
  bpe.add_bos = false;
  axd::tok::Tokenizer tok_bpe(bpe);
  const auto bpe_ids = tok_bpe.encode("abc");
  AXD_EXPECT(bpe_ids.size() == 1 && bpe_ids[0] == 5, "Byte-BPE rank merge order");
  std::printf(" [PASS] Dual-mode Tokenizer (Gemma 4 SentencePiece + Llama/Qwen Byte-BPE)\n");
}

void test_avx2_fitq_pool_invariance() {
  const int H = 256;
  const int N_CPU = 256;
  const int M = 16;
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 0.1f);

  std::vector<float> fg(H * N_CPU), fu(H * N_CPU), fd(N_CPU * H), x(M * H);
  for (float& v : fg) v = nd(rng);
  for (float& v : fu) v = nd(rng);
  for (float& v : fd) v = nd(rng);
  for (float& v : x) v = nd(rng) * 3.0f;

  const uint32_t tp = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  const size_t rb_gu = vx::quant::row_bytes(tp, H);
  const size_t rb_dn = vx::quant::row_bytes(tp, N_CPU);
  std::vector<uint8_t> qg(N_CPU * rb_gu), qu(N_CPU * rb_gu), qd(H * rb_dn);
  for (int r = 0; r < N_CPU; ++r) {
    vx::quant::encode_fitq128_host_test(tp, fg.data() + r * H, H, qg.data() + r * rb_gu);
    vx::quant::encode_fitq128_host_test(tp, fu.data() + r * H, H, qu.data() + r * rb_gu);
  }
  for (int r = 0; r < H; ++r) {
    vx::quant::encode_fitq128_host_test(tp, fd.data() + r * N_CPU, N_CPU, qd.data() + r * rb_dn);
  }

  axd::kern::cpu::CpuFfnSlice sl{};
  sl.type = tp;
  sl.n_embd = H;
  sl.n_cpu = N_CPU;
  sl.rb_gu = rb_gu;
  sl.rb_down = rb_dn;
  sl.gate = qg.data();
  sl.up = qu.data();
  sl.down = qd.data();

  for (bool exact_fp32 : {false, true}) {
    axd::kern::cpu::CpuFfnPool pool(4, {}, exact_fp32);
    for (auto act : {axd::model::ActKind::GeGLU, axd::model::ActKind::SwiGLU}) {
      std::vector<float> y_m16(M * H, 0.0f), y_m1(M * H, 0.0f);
      pool.compute_sync(act, sl, x.data(), H, M, y_m16.data(), H);
      for (int m = 0; m < M; ++m) {
        pool.compute_sync(act, sl, x.data() + m * H, H, 1, y_m1.data() + m * H, H);
      }
      float max_diff = 0.0f;
      for (size_t i = 0; i < y_m16.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(y_m16[i] - y_m1[i]));
      }
      AXD_EXPECT(max_diff == 0.0f, "Multi-thread AVX2 CpuFfnPool M=1 vs M=16 strict bit-identical invariance");
    }
  }
  std::printf(" [PASS] Multi-thread 8-Wide AVX2 CpuFfnPool (vpmaddubsw INT8 & Exact FP32, M=1 vs M=16 diff == 0.0)\n");
}

void test_json_schema_grammar() {
  const char* sparkdash_raw = R"JSON({
    "name": "sparkdash-ko-json-guided-c1",
    "items": [{
      "p": "test",
      "json_schema": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "host": { "type": "string" },
            "gpuIndex": { "type": "integer" },
            "utilPct": { "type": "integer" }
          },
          "required": ["host", "gpuIndex", "utilPct"],
          "additionalProperties": false
        }
      }
    }]
  })JSON";

  const std::string schema = axd::spec::extract_json_schema_field(sparkdash_raw);
  AXD_EXPECT(!schema.empty(), "extract_json_schema_field extracts nested json_schema");

  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {"<pad>", "<bos>", "<eos>", "<unk>", "```json", "[", "]", "{", "}", "\"", ":", ",", " ",
               "host", "gpuIndex", "utilPct", "extra", "0", "85",
               "<0xEC>", "<0x84>", "<0x9C>", "<0xEC>", "<0x9A>", "<0xB8>", "-01"};
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types = {3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
              1, 1, 1, 1, 1, 1,
              6, 6, 6, 6, 6, 6, 1};
  vc.bos_id = 1;
  vc.eos_id = 2;
  axd::tok::Tokenizer tok(vc);
  auto trie = axd::spec::VocabByteTrie::build(tok);
  axd::spec::JsonSchemaGrammar g(schema, trie, {2});

  // 1) Reject markdown fence ` ```json ` at start; allow `[`!
  auto st0 = g.start_state();
  AXD_EXPECT(!g.is_token_allowed(st0, 4), "Markdown ```json token rejected at root");
  AXD_EXPECT(g.is_token_allowed(st0, 5), "Array '[' token allowed at root");

  // 2) Full Korean UTF-8 JSON (`"서울-01"`) + multi-byte `<0xXX>` token stepping!
  const std::string valid_ko = "[{\"host\": \"\xEC\x84\x9C\xEC\x9A\xB8-01\", \"gpuIndex\": 0, \"utilPct\": 85}]";
  AXD_EXPECT(g.validate_complete_json(valid_ko), "Valid Korean UTF-8 array-of-objects passes schema");

  // Step individual `<0xEC>`, `<0x84>`, `<0x9C>` byte tokens across token boundaries!
  auto st = g.start_state();
  AXD_EXPECT(g.step_bytes(st, "[{\"host\": \""), "Prefix up to Korean string value accepted");
  st = g.advance(st, 19);  // <0xEC> (1st byte of '서')
  AXD_EXPECT(!st.dead && !g.is_token_allowed(st, 9), "Closing quote forbidden mid-UTF8 codepoint");
  st = g.advance(st, 20);  // <0x84> (2nd byte of '서')
  st = g.advance(st, 21);  // <0x9C> (3rd byte of '서')
  AXD_EXPECT(!st.dead && g.is_token_allowed(st, 9), "Closing quote allowed once 3-byte Hangul codepoint completes");

  // 3) Reject missing required keys, extra keys (`additionalProperties: false`), and float for integer!
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0}]"), "Missing required utilPct rejected");
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0, \"utilPct\": 85, \"extra\": 1}]"),
             "additionalProperties:false rejects extra key");
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0.5, \"utilPct\": 85}]"),
             "Float rejected for integer field");
  std::printf(" [PASS] Byte-Trie JSON Schema Grammar (UTF-8 Hangul byte splits + additionalProperties:false)\n");
}

void test_fitq_sp_roundtrip_and_prose_detector() {
  // 1) Bit-exact FITQ-SP Split-Plane concat pack + row unpack across all 6 FITQ tiers (58..63)
  const int K = 256;
  const int nb = K / 128;
  const int N0 = 5, N1 = 7, N = N0 + N1;
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<float> f0(static_cast<size_t>(N0 * K)), f1(static_cast<size_t>(N1 * K));
  for (float& v : f0) v = nd(rng);
  for (float& v : f1) v = nd(rng);

  for (uint32_t tp : {58u, 59u, 60u, 61u, 62u, 63u}) {
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> q0(static_cast<size_t>(N0) * rb), q1(static_cast<size_t>(N1) * rb);
    for (int r = 0; r < N0; ++r) vx::quant::encode_fitq128_host_test(tp, f0.data() + r * K, K, q0.data() + r * rb);
    for (int r = 0; r < N1; ++r) vx::quant::encode_fitq128_host_test(tp, f1.data() + r * K, K, q1.data() + r * rb);

    std::vector<uint8_t> sp(static_cast<size_t>(N) * rb);
    const std::pair<const uint8_t*, int> segs[2] = {{q0.data(), N0}, {q1.data(), N1}};
    axd::kern::fitq_sp::pack_fitq_concat_sp(tp, segs, rb, sp.data(), nb);

    std::vector<uint8_t> row_out(rb);
    bool exact = true;
    for (int r = 0; r < N; ++r) {
      axd::kern::fitq_sp::unpack_fitq_row_sp(tp, sp.data(), N, nb, r, row_out.data());
      const uint8_t* exp_row = (r < N0) ? (q0.data() + r * rb) : (q1.data() + (r - N0) * rb);
      if (std::memcmp(row_out.data(), exp_row, rb) != 0) exact = false;
    }
    AXD_EXPECT(exact, "FITQ-SP pack_fitq_concat_sp + unpack_fitq_row_sp is 100% bit-exact");
  }

  // 2) VoltaXceed ProseState classifier across English, Korean Hangul, Fenced Code, and JSON braces
  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {"<pad>", "<bos>", "<eos>", "<unk>",
               "\xE2\x96\x81" "Hash", "\xE2\x96\x81" "tables", "\xE2\x96\x81" "provide", "\xE2\x96\x81" "fast",
               "\xE2\x96\x81" "lookup", ".",
               "\xE2\x96\x81\xED\x95\xB4\xEC\x8B\x9C",
               "\xE2\x96\x81\xED\x85\x8C\xEC\x9D\xB4\xEB\xB8\x94",
               "\xE2\x96\x81\xEC\x84\xA4\xEB\xAA\x85",
               "```", "python", "\n", "{", "}", "\"k\":", "|"};
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types = {3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  vc.bos_id = 1;
  vc.eos_id = 2;
  axd::tok::Tokenizer tok(vc);
  auto ptab = axd::spec::ProseTable::from_tokenizer(tok);

  axd::spec::ProseState ps_en(ptab);
  for (int i = 0; i < 20; ++i) ps_en.push(4 + (i % 6));
  AXD_EXPECT(ps_en.prose(), "English natural prose classified as prose() == true");

  axd::spec::ProseState ps_ko(ptab);
  for (int i = 0; i < 20; ++i) ps_ko.push(10 + (i % 3));
  AXD_EXPECT(ps_ko.prose(), "Korean Hangul natural prose classified as prose() == true");

  ps_en.push(13);  // ```
  ps_en.push(14);  // python (completes backtick run -> enters fence)
  AXD_EXPECT(!ps_en.prose(), "Fenced code block immediately switches prose() == false");
  ps_en.push(13);  // ```
  ps_en.push(15);  // \n (completes closing backtick run -> exits fence)
  AXD_EXPECT(ps_en.prose(), "Closing code fence restores prose() == true");

  ps_ko.push(16);  // {
  AXD_EXPECT(!ps_ko.prose(), "Open JSON brace depth > 0 switches prose() == false");
  ps_ko.push(17);  // }
  AXD_EXPECT(ps_ko.prose(), "Closing JSON brace restores prose() == true");

  std::printf(" [PASS] FITQ-SP 6-Tier Concat Roundtrip & VoltaXceed ProseState (EN/KO/Fence/JSON)\n");
}

void test_openai_server_protocol_and_chat() {
  // 1) JSON DOM parse & dump roundtrip (nested JSON Schema + Hangul UTF-8 + integer preservation)
  const char* req_raw = R"JSON({
    "model": "gemma-4-31b-fitq",
    "stream": true,
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [
      {"role": "system", "content": "You are a helpful GPU systems assistant."},
      {"role": "user", "content": [{"type": "text", "text": "서울 GPU 상태를 요약해줘"}]}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "telemetry",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "gpus": {"type": "integer"}
          },
          "required": ["city", "gpus"],
          "additionalProperties": false
        }
      }
    }
  })JSON";
  const auto dom = axd::server::JsonValue::parse(req_raw);
  AXD_EXPECT(dom.is_object() && dom.find("stream")->as_bool() == true, "JSON DOM parses root fields");
  const auto* rf_schema = dom.find("response_format")->find("json_schema")->find("schema");
  AXD_EXPECT(rf_schema && rf_schema->is_object(), "Nested response_format.json_schema.schema resolved");
  const std::string dumped_schema = rf_schema->dump();
  const auto reparsed = axd::server::JsonValue::parse(dumped_schema);
  AXD_EXPECT(reparsed.find("additionalProperties")->as_bool(true) == false,
             "JsonValue::dump roundtrips nested JSON Schema cleanly");

  // 2) Multi-turn Gemma 4 chat template (official `<|turn>` / `<|channel>thought` / `<turn|>` format)
  auto mk_msg = [](std::string role, std::string content, std::string reasoning = "") {
    axd::server::ChatMessage m;
    m.role = std::move(role);
    m.content = std::move(content);
    m.reasoning_content = std::move(reasoning);
    return m;
  };
  std::vector<axd::server::ChatMessage> turn1 = {
      mk_msg("user", "Write binary_search"),
  };
  const std::string p1 = axd::server::format_chat_messages(axd::model::Family::Gemma4, turn1, false);
  const std::string assistant_reply = "def binary_search(a, x): return 0";
  std::vector<axd::server::ChatMessage> turn2 = {
      mk_msg("user", "Write binary_search"),
      mk_msg("assistant", assistant_reply),
      mk_msg("user", "Explain complexity"),
  };
  const std::string p2 = axd::server::format_chat_messages(axd::model::Family::Gemma4, turn2, false);
  AXD_EXPECT(p1 == "<|turn>user\nWrite binary_search<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
             "Gemma 4 Turn-1 non-thinking prompt matches official <|turn>model\\n<|channel>thought\\n<channel|>");
  AXD_EXPECT(p2.starts_with("<|turn>user\nWrite binary_search<turn|>\n<|turn>model\n" + assistant_reply + "<turn|>\n"),
             "Gemma 4 Turn-2 prompt preserves user prefix and strips historical thought channel per official template");

  // 2b) Multi-turn Muse Glimmer 1.5 chat template prefix-exactness invariant (both `to=user` & official `to=self` reasoning)
  const std::string mp1 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, false, "none");
  const std::string mp2 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn2, false, "none");
  AXD_EXPECT(mp2.starts_with(mp1 + assistant_reply + "<|eot|>"),
             "Muse Glimmer 1.5 Turn-2 (to=user) prompt preserves Turn-1 prompt + assistant response + <|eot|> as exact prefix!");

  const std::string r_thought = "Need standard O(log n) binary search.";
  std::vector<axd::server::ChatMessage> muse_think_t2 = {
      mk_msg("user", "Write binary_search"),
      mk_msg("assistant", assistant_reply, r_thought),
      mk_msg("user", "Explain complexity"),
  };
  const std::string mt1 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, true, "low");
  const std::string mt2 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, muse_think_t2, true, "low");
  AXD_EXPECT(mt1.find("Reasoning strength: 8.") != std::string::npos &&
                 mt1.ends_with("<|start|>assistant to=self<|message|>"),
             "Muse Glimmer 1.5 official to=self low reasoning uses strength 8 and to=self header");
  AXD_EXPECT(mt2.starts_with(mt1 + r_thought + "<|eom|><|start|>assistant to=user<|message|>" + assistant_reply + "<|eot|>"),
             "Muse Glimmer 1.5 Turn-2 (to=self) preserves Turn-1 prompt + reasoning + reply as exact KV prefix!");
  const std::string mt_xh = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, true, "xhigh");
  AXD_EXPECT(mt_xh.find("Reasoning strength: 512.") != std::string::npos,
             "Muse Glimmer 1.5 xhigh reasoning maps to strength 512");

  // 2c) Automatic domain router (`should_use_muse_thinking_auto`): prose/Q&A -> to=self, structured/code-only/JSON -> to=user
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Write a detailed step-by-step explanation of how a hash map works.")}, false),
             "EN prose explanation routes to to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "\xed\x95\xb4\xec\x8b\x9c \xeb\xa7\xb5\xec\x9d\xb4 \xec\x96\xb4\xeb\x96\xbb\xea\xb2\x8c \xeb\x8f\x99\xec\x9e\x91\xed\x95\x98\xeb\x8a\x94\xec\xa7\x80 \xec\x84\xa4\xeb\xaa\x85\xed\x95\xb4 \xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94.")}, false),
             "KO prose explanation routes to to=self reasoning");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Count from 1 to 200. Output only the numbers.")}, false),
             "EN structured enumeration routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "def binary_search(nums, target): Output only Python source.")}, false),
             "EN code-only request routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "1\xeb\xb6\x80\xed\x84\xb0 200\xea\xb9\x8c\xec\xa7\x80 \xec\x88\xab\xec\x9e\x90\xeb\xa7\x8c \xec\xb6\x9c\xeb\xa0\xa5\xed\x95\xb4 \xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94.")}, false),
             "KO structured enumeration routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Emit only a JSON array of GPU metrics.")}, false),
             "Free JSON-only request routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Explain hash maps.")}, true),
             "Active JSON Schema grammar always forces direct to=user");
  // Narrowed heuristic checks (v0.1.1): normal coding/explanation questions should NOT be misrouted to no-thinking!
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Explain why def foo(x) fails on empty input.")}, false),
             "Code debugging explanation question stays on to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Here is my snippet:\n```python\ndef f(x): return x+1\n```\nWhy does it fail?")}, false),
             "Fenced code question stays on to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "\xec\x84\x9c\xec\x9a\xb8\xeb\xb6\x80\xed\x84\xb0 \xeb\xb6\x80\xec\x82\xb0\xea\xb9\x8c\xec\xa7\x80 KTX\xeb\xa1\x9c \xec\x96\xbc\xeb\xa7\x88\xeb\x82\x98 \xea\xb1\xb8\xeb\xa0\xa4?")}, false),
             "Korean '~부터 ~까지' travel question stays on to=self reasoning");

  // 3) Streaming StopSequenceFilter holdback across partial multi-chunk stop prefixes
  axd::server::StopSequenceFilter sf({"END_TURN", "\n---\n"});
  std::string out, chunk;
  AXD_EXPECT(!sf.push("Hello END", chunk), "Partial stop prefix held back without premature stop");
  out += chunk;
  AXD_EXPECT(out == "Hello ", "Safe prefix before 'END' emitted immediately");
  AXD_EXPECT(!sf.push(" world\n--", chunk), "Non-matching 'END ' released while '\\n--' held back");
  out += chunk;
  AXD_EXPECT(out == "Hello END world", "Held-back 'END' released once mismatch confirmed");
  AXD_EXPECT(sf.push("-\nignored_trailing", chunk), "Full '\\n---\\n' match triggers immediate stop");
  out += chunk;
  AXD_EXPECT(out == "Hello END world", "Matched stop sequence and trailing text excluded from output");

  std::printf(" [PASS] OpenAI HTTP/SSE JSON DOM, Gemma 4 Multi-Turn Prefix Template & StopSequenceFilter\n");
}

#if defined(AXD_HAVE_CUDA)

void test_specinfer_multibranch_unbiasedness() {
  // Verify Theorem 3.1 exact target distribution (`KL == 0`) on a 5-node hybrid multi-branch tree:
  //   node 0 (root) -> child 1 (stochastic primary), child 2 (deterministic Rank-2) -> child 4 (det cont), child 3 (det Rank-3)
  const int V = 6;
  axd::engine::TreeWindow tree;
  tree.tokens = {0, 1, 2, 3, 4};
  tree.parent = {-1, 0, 0, 0, 2};
  const int32_t node_stoch[5] = {-1, 0, -1, -1, -1};

  const float logits[5 * V] = {
      // node 0: true P proportional to varied logits
      1.10f, 1.45f, 1.30f, 0.95f, 0.40f, -0.20f,
      // node 1
      0.20f, 0.80f, 1.50f, 0.10f, -0.30f, 0.60f,
      // node 2 (has det child 4)
      -0.10f, 0.50f, 0.30f, 1.10f, 1.40f, 0.00f,
      // node 3
      0.50f, 0.40f, 0.30f, 0.20f, 0.10f, 0.00f,
      // node 4
      0.00f, 0.10f, 0.20f, 0.30f, 0.40f, 0.50f,
  };
  const float temp = 0.7f;
  // Intentionally miscalibrated Top-3 draft probabilities at step 0 (overestimates tok 1, underestimates tok 2 & 3!):
  const int32_t sparse_ids[3] = {1, 2, 5};
  const float sparse_probs[3] = {0.62f, 0.13f, 0.25f};

  auto exact_softmax = [&](const float* row) {
    std::vector<double> p(V);
    double mx = -1e30, s = 0.0;
    for (int i = 0; i < V; ++i) mx = std::max(mx, static_cast<double>(row[i]) / temp);
    for (int i = 0; i < V; ++i) { p[i] = std::exp(static_cast<double>(row[i]) / temp - mx); s += p[i]; }
    for (int i = 0; i < V; ++i) p[i] /= s;
    return p;
  };
  const auto p0_true = exact_softmax(logits + 0 * V);
  const auto p2_true = exact_softmax(logits + 2 * V);

  std::mt19937_64 rng(20261219ULL);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const int trials = 80000;
  std::vector<int> cnt_step1(V, 0);
  std::vector<int> cnt_after_node2(V, 0);
  int node2_visits = 0;
  std::vector<int32_t> acc;

  for (int t = 0; t < trials; ++t) {
    // Draw primary child token `c1 ~ sparse_probs` just like k_dflash2_selector_parallel!
    double r = u01(rng);
    int32_t c1 = sparse_ids[2];
    if (r < sparse_probs[0]) c1 = sparse_ids[0];
    else if (r < sparse_probs[0] + sparse_probs[1]) c1 = sparse_ids[1];
    tree.tokens[1] = c1;
    // Ensure deterministic backup siblings under root are distinct from sampled `c1`:
    tree.tokens[2] = (c1 != 2) ? 2 : 0;
    tree.tokens[3] = (c1 != 3 && tree.tokens[2] != 3) ? 3 : 4;

    int32_t bonus = -1;
    axd::spec::verify_specinfer_tree_sample(
        tree, logits, V, temp, node_stoch, sparse_ids, sparse_probs, 3, nullptr,
        -1, -1, 10, [](int32_t) { return false; }, rng, acc, bonus);

    const int32_t first_out = (acc.size() >= 2) ? tree.tokens[static_cast<size_t>(acc[1])] : bonus;
    ++cnt_step1[static_cast<size_t>(first_out)];
    if (acc.size() >= 2 && acc[1] == 2) {
      ++node2_visits;
      const int32_t second_out = (acc.size() >= 3) ? tree.tokens[static_cast<size_t>(acc[2])] : bonus;
      ++cnt_after_node2[static_cast<size_t>(second_out)];
    }
  }

  double max_err0 = 0.0, max_err2 = 0.0;
  for (int i = 0; i < V; ++i) {
    max_err0 = std::max(max_err0, std::fabs(static_cast<double>(cnt_step1[i]) / trials - p0_true[i]));
    if (node2_visits > 2000) {
      max_err2 = std::max(max_err2, std::fabs(static_cast<double>(cnt_after_node2[i]) / node2_visits - p2_true[i]));
    }
  }
  AXD_EXPECT(max_err0 < 0.008 && node2_visits > 3000 && max_err2 < 0.015,
             "SpecInfer Multi-Branch Tree Rejection Sampling is strictly lossless (empirical TV -> 0)");
  std::printf(" [PASS] SpecInfer Multi-Branch Tree T=0.7 Unbiasedness (80K trials: max_TV0=%.4f, backup_rescues=%d, max_TV2=%.4f)\n",
              max_err0, node2_visits, max_err2);
}

void test_adaptive_relax_recycling_and_grammar_jump() {
  // 1) AdaptiveRelaxState: warmup -> high-exact bypass -> periodic probe -> drift backoff
  axd::spec::AdaptiveRelaxState ar;
  AXD_EXPECT(ar.effective_relax_r(0.0f, true) == 0.0f, "base_r=0 always returns 0");
  AXD_EXPECT(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "warmup window 0 returns base_r");
  ar.observe(10, 9, 0, 0.30f);
  ar.observe(10, 9, 0, 0.30f);
  AXD_EXPECT(ar.effective_relax_r(0.30f, true) == 0.0f, "high exact ratio >= 0.76 triggers strict exact bypass");
  for (int w = 0; w < 8; ++w) ar.observe(10, 9, 0, 0.0f);
  AXD_EXPECT(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "periodic probe re-engages after 8 bypasses");

  axd::spec::AdaptiveRelaxState ar_drift;
  for (int w = 0; w < 8; ++w) {
    ar_drift.observe(8, (w % 2 == 0) ? 2 : 0, (w % 2 == 0) ? 1 : 0, 0.30f);
  }
  const float r_after_drift = ar_drift.effective_relax_r(0.30f, true);
  AXD_EXPECT(r_after_drift == 0.0f || r_after_drift > 0.30f, "post-relax collapse tightens or bypasses");

  // 2) TokenRecyclingCache: rejected-branch carryover + trigram + adjacency
  auto rc = std::make_unique<axd::spec::TokenRecyclingCache>();
  const int32_t nodes[3] = {10, 20, 30};
  const int32_t parents[3] = {-1, 0, 0};
  const int32_t argmaxes[3] = {20, 40, 50};
  const uint8_t acc_f[3] = {1, 1, 0};  // node 2 (tok 30) was rejected, its target argmax 50 is harvested as carryover!
  rc->record_verified_window(nodes, parents, argmaxes, nullptr, acc_f, 3, 5);
  const auto prop_co = rc->propose_continuation(30, 10, 0.0f, -1, 0.45f);
  AXD_EXPECT(prop_co.source == axd::spec::TokenRecyclingCache::kCarryover && prop_co.top1 == 50,
             "TokenRecyclingCache harvests rejected-branch carryover transition");
  const auto prop_tri = rc->propose_continuation(20, 10, 0.0f, -1, 0.45f);
  AXD_EXPECT(prop_tri.source == axd::spec::TokenRecyclingCache::kTrigram && prop_tri.top1 == 40,
             "TokenRecyclingCache recalls verified trigram transition");

  // 3) verify_relaxed_from_topk20: exact priority + relaxed pass + protected/special token guard
  axd::engine::TreeWindow tw;
  tw.tokens = {0, 2, 3};
  tw.parent = {-1, 0, 1};
  axd::engine::Top20Row rows[3];
  for (int r = 0; r < 3; ++r) {
    for (int k = 0; k < 20; ++k) { rows[r].ids[k] = -1; rows[r].vals[k] = -1e38f; }
  }
  // Node 0: argmax=1 (z=10.0), runner-up=2 (z=9.0 -> exp(-1.0)=0.368 >= 0.30 -> relaxed accept!)
  rows[0].ids[0] = 1; rows[0].vals[0] = 10.0f;
  rows[0].ids[1] = 2; rows[0].vals[1] = 9.0f;
  // Node 1: argmax=7 (EOS/protected! z=10.0), runner-up=3 (z=9.9) -> MUST NOT override protected argmax!
  rows[1].ids[0] = 7; rows[1].vals[0] = 10.0f;
  rows[1].ids[1] = 3; rows[1].vals[1] = 9.9f;
  rows[2].ids[0] = 4; rows[2].vals[0] = 10.0f;

  std::vector<int32_t> acc_nodes;
  int32_t bonus = -1;
  const int rel_n = axd::spec::verify_relaxed_from_topk20(
      tw, rows, 0.30, 8,
      [](int32_t t) { return t == 7; },
      [](int32_t t) { return t == 7; },
      acc_nodes, bonus);
  AXD_EXPECT(rel_n == 1 && acc_nodes.size() == 2 && acc_nodes[1] == 1 && bonus == 7,
             "verify_relaxed_from_topk20 accepts node 1 via R=0.30 and refuses to override protected EOS argmax 7");

  // 4) JsonSchemaGrammar::forced_tokens (Lossless Grammar Jump-Forward)
  axd::tok::VocabConfig v;
  v.model = "gpt2";
  v.tokens = {"<eos>", "{", "}", "\"", ":", "name", "\"name\":", "true", "tr", "ue", "x"};
  v.scores.assign(v.tokens.size(), -1.0f);
  v.types = {3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  v.eos_id = 0;
  axd::tok::Tokenizer tok(v);
  auto trie = axd::spec::VocabByteTrie::build(tok);
  const std::string schema = R"({"type":"object","properties":{"name":{"type":"boolean"}},"required":["name"],"additionalProperties":false})";
  axd::spec::JsonSchemaGrammar g(schema, trie, {0});
  auto st = g.start_state();
  st = g.advance(st, 1);  // '{'
  const auto jf = g.forced_tokens(st, 4);
  AXD_EXPECT(!jf.empty() && jf[0] == 6, "forced_tokens jumps mandatory literal '\"name\":' in 1 token");

  // 5) ProseState: Korean markdown prose stays prose()==true while Korean JSON is prose()==false!
  axd::tok::VocabConfig kv;
  kv.model = "spm";
  kv.tokens = {"<eos>", "해시", "맵은", "키를", "값에", "연결하는", "자료구조", "입니다.", "\n\n", "###", ":", "`", "{", "}", "\""};
  kv.scores.assign(kv.tokens.size(), -1.0f);
  kv.types.assign(kv.tokens.size(), 1);
  kv.types[0] = 3;
  axd::tok::Tokenizer ktok(kv);
  auto ptab = axd::spec::ProseTable::from_tokenizer(ktok);
  axd::spec::ProseState ps_ko(ptab);
  // Push 20 tokens of Korean markdown prose including headings, paragraph breaks, and colon:
  for (int i = 0; i < 3; ++i) {
    ps_ko.push(1); ps_ko.push(2); ps_ko.push(3); ps_ko.push(4); ps_ko.push(5); ps_ko.push(6); ps_ko.push(7);
  }
  ps_ko.push(8); ps_ko.push(9); ps_ko.push(10); ps_ko.push(8);
  AXD_EXPECT(ps_ko.prose(), "ProseState recognizes Korean markdown prose with Hangul wcwidth=2 weighting");
  axd::spec::ProseState ps_json(ptab);
  ps_json.push(12); ps_json.push(14); ps_json.push(1); ps_json.push(14); ps_json.push(10);
  AXD_EXPECT(!ps_json.prose(), "ProseState rejects Korean JSON immediately via brace_depth");

  std::printf(" [PASS] AdaptiveRelaxState + TokenRecyclingCache + Top20 verify_relaxed + Grammar Jump-Forward + KO ProseState\n");
}
#endif

void test_vision_preprocessing_and_geometry() {
  // 1) smart_resize_muse aspect-preserving grid under token cap
  const auto [rh1, rw1] = axd::vision::smart_resize_muse(480, 640, 28, 4096);
  AXD_EXPECT((rh1 % 28) == 0 && (rw1 % 28) == 0, "smart_resize outputs multiples of patch*merge (28)");
  AXD_EXPECT((rh1 / 28) * (rw1 / 28) <= 4096, "smart_resize respects max_image_tokens");
  AXD_EXPECT(std::abs(static_cast<double>(rh1) / rw1 - 480.0 / 640.0) < 0.06, "smart_resize preserves 4:3 aspect ratio");

  const auto [rh2, rw2] = axd::vision::smart_resize_muse(4000, 4000, 28, 4096);
  AXD_EXPECT(rh2 == 1792 && rw2 == 1792, "smart_resize caps 4000x4000 to 64x64 merged tokens (1792x1792)");

  // 2) base64 decode
  const auto dec = axd::vision::base64_decode("SGVsbG8h");
  AXD_EXPECT(dec.size() == 6 && std::memcmp(dec.data(), "Hello!", 6) == 0, "base64_decode decodes ASCII cleanly");

  // 3) preprocess_muse_image (T, C, P, P) temporal duplication & [-1, 1] normalization
  axd::vision::RgbImage img;
  img.width = 56;
  img.height = 28;
  img.rgb.resize(static_cast<size_t>(img.width * img.height * 3));
  for (int y = 0; y < img.height; ++y) {
    for (int x = 0; x < img.width; ++x) {
      const size_t i = static_cast<size_t>(y * img.width + x) * 3u;
      img.rgb[i + 0] = 255;  // R -> +1.0
      img.rgb[i + 1] = 0;    // G -> -1.0
      img.rgb[i + 2] = 128;  // B -> ~0.00392
    }
  }
  const auto prep = axd::vision::preprocess_muse_image(img, 14, 2, 2, 4096);
  AXD_EXPECT(prep.grid_h == 2 && prep.grid_w == 4 && prep.num_patches == 8 && prep.num_merged_tokens == 2,
             "preprocess_muse_image computes exact non-square patch/merged grid");
  AXD_EXPECT(prep.patch_dim == 1176 && prep.pixel_values.size() == 8u * 1176u, "patch_dim == 1176");
  // Verify (t=0, c=0) == +1.0, (t=0, c=1) == -1.0, and t=1 duplicates t=0 identically:
  AXD_EXPECT(std::abs(prep.pixel_values[0] - 1.0f) < 1e-4f, "patch (t=0, c=0) R=+1.0");
  AXD_EXPECT(std::abs(prep.pixel_values[196] - (-1.0f)) < 1e-4f, "patch (t=0, c=1) G=-1.0");
  AXD_EXPECT(std::abs(prep.pixel_values[588 + 0] - 1.0f) < 1e-4f && std::abs(prep.pixel_values[588 + 196] - (-1.0f)) < 1e-4f,
             "patch layout is (T, C, P, P) with temporal duplication");

  // 4) Non-square multi-window geometry (grid_h=34, grid_w=66 -> 2x3 = 6 windows)
  const auto geo = axd::vision::build_muse_vision_geometry(34, 66, 32, 14, 2, 96, 10000.0f);
  const int N = 34 * 66;
  AXD_EXPECT(geo.num_patches == N && geo.num_merged_tokens == N / 4, "geometry counts match");
  AXD_EXPECT(geo.cu_window_seqlens.size() == 7 && geo.cu_window_seqlens.back() == N,
             "34x66 grid splits into 2x3=6 windows covering all N patches");
  bool inv_ok = true;
  for (int i = 0; i < N; ++i) {
    if (geo.reverse_window_index[static_cast<size_t>(geo.window_index[static_cast<size_t>(i)])] != i) {
      inv_ok = false;
      break;
    }
  }
  AXD_EXPECT(inv_ok, "reverse_window_index is exact inverse of window_index");
  // Verify 2D Axial RoPE recomposition symmetry: cos[0..47] == cos[48..95] and sin[0..47] == sin[48..95]
  bool rope_ok = true;
  for (int d = 0; d < 48; ++d) {
    if (std::abs(geo.rope_cos[static_cast<size_t>(d)] - geo.rope_cos[static_cast<size_t>(48 + d)]) > 1e-6f ||
        std::abs(geo.rope_sin[static_cast<size_t>(d)] - geo.rope_sin[static_cast<size_t>(48 + d)]) > 1e-6f) {
      rope_ok = false;
      break;
    }
  }
  AXD_EXPECT(rope_ok, "2D axial RoPE halves are identical for rotate_half");

  // 5) Sentinel-safe Muse chat template preserves real image placeholder while escaping user '<|'
  axd::server::ChatMessage vm_msg;
  vm_msg.role = "user";
  vm_msg.content = std::string(axd::server::kImagePlaceholderSentinel) + "What is <|patch|> in this photo?";
  vm_msg.images = {"a.png"};
  std::vector<axd::server::ChatMessage> vm = {vm_msg};
  const std::string fmt = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, vm, false, "none");
  AXD_EXPECT(fmt.find("<|message|><|patch|>What is < |patch|> in this photo?") != std::string::npos,
             "Real image sentinel emits <|patch|> while user-typed <|patch|> is safely escaped");

  // 6) Gemma 4 Vision preprocessing & 2D Axial RoPE geometry (`patch=16`, `pool=3`, `head_dim=72`, `theta=100`)
  {
    const auto [gh1, gw1] = axd::vision::aspect_ratio_preserving_size_gemma4(1080, 1920, 16, 280 * 9, 3);
    AXD_EXPECT((gh1 % 48) == 0 && (gw1 % 48) == 0 && (gh1 / 16) * (gw1 / 16) <= 2520 && (gh1 / 48) * (gw1 / 48) <= 280,
               "Gemma 4 aspect_ratio_preserving_size produces multiples of 48 within 280 soft tokens");
    AXD_EXPECT(std::abs(static_cast<double>(gh1) / gw1 - 1080.0 / 1920.0) < 0.08,
               "Gemma 4 resize preserves 16:9 aspect ratio");

    // Extreme aspect ratio fallback (height rounds to 0 -> clamps to 48)
    const auto [gh_ext, gw_ext] = axd::vision::aspect_ratio_preserving_size_gemma4(20, 4000, 16, 70 * 9, 3);
    AXD_EXPECT(gh_ext == 48 && (gw_ext % 48) == 0 && (gh_ext / 48) * (gw_ext / 48) <= 70,
               "Gemma 4 extreme aspect ratio clamps narrow edge to 48 and fits soft-token budget");

    axd::vision::RgbImage g4img;
    g4img.width = 96;
    g4img.height = 48;
    g4img.rgb.resize(static_cast<size_t>(g4img.width * g4img.height * 3));
    for (int y = 0; y < g4img.height; ++y) {
      for (int x = 0; x < g4img.width; ++x) {
        const size_t i = static_cast<size_t>(y * g4img.width + x) * 3u;
        g4img.rgb[i + 0] = 255;  // R -> +1.0
        g4img.rgb[i + 1] = 0;    // G -> -1.0
        g4img.rgb[i + 2] = 128;  // B -> +0.00392
      }
    }
    const auto g4prep = axd::vision::preprocess_gemma4_image(g4img, 16, 3, 280);
    AXD_EXPECT(g4prep.patch_dim == 768 && (g4prep.grid_h % 3) == 0 && (g4prep.grid_w % 3) == 0 &&
                   g4prep.num_merged_tokens == g4prep.num_patches / 9 && g4prep.num_merged_tokens <= 280,
               "Gemma 4 preprocess computes exact patch_dim=768 and 3x3 pooled token count");
    // Interleaved (py, px, c) layout inside patch 0: elem 0=R(+1), elem 1=G(-1), elem 2=B(~0)
    AXD_EXPECT(std::abs(g4prep.pixel_values[0] - 1.0f) < 1e-4f &&
                   std::abs(g4prep.pixel_values[1] - (-1.0f)) < 1e-4f &&
                   std::abs(g4prep.pixel_values[2] - (128.0f * 2.0f / 255.0f - 1.0f)) < 1e-3f,
               "Gemma 4 patch layout is interleaved (py, px, c) in [-1, 1]");

    const auto g4geo = axd::vision::build_gemma4_vision_geometry(6, 9, 3, 72, 100.0f);
    AXD_EXPECT(g4geo.num_patches == 54 && g4geo.num_merged_tokens == 6 && g4geo.head_dim == 72,
               "Gemma 4 geometry matches 6x9 -> 54 patches -> 6 soft tokens");
    // Patch index p = y * 9 + x: check p = 2*9 + 5 = 23 has (x=5, y=2)
    AXD_EXPECT(g4geo.pos_x[23] == 5 && g4geo.pos_y[23] == 2, "Gemma 4 pos_x/pos_y match meshgrid(W, H, indexing='xy')");
    // Verify H-H-W-W (x-x-y-y) recomposition layout: cos[0..17]==cos[18..35] and cos[36..53]==cos[54..71]
    bool g4_rope_ok = true;
    const float* rc23 = g4geo.rope_cos.data() + 23u * 72u;
    const float* rs23 = g4geo.rope_sin.data() + 23u * 72u;
    for (int k = 0; k < 18; ++k) {
      if (std::abs(rc23[k] - rc23[18 + k]) > 1e-6f || std::abs(rc23[36 + k] - rc23[54 + k]) > 1e-6f ||
          std::abs(rs23[k] - rs23[18 + k]) > 1e-6f || std::abs(rs23[36 + k] - rs23[54 + k]) > 1e-6f) {
        g4_rope_ok = false;
        break;
      }
    }
    AXD_EXPECT(g4_rope_ok && std::abs(rc23[0] - std::cos(5.0f)) < 1e-5f && std::abs(rc23[36] - std::cos(2.0f)) < 1e-5f,
               "Gemma 4 2D axial RoPE uses [x, x, y, y] layout with theta=100");
  }
  std::printf(" [PASS] Vision Image Preprocessing (Muse + Gemma 4), Bicubic/Lanczos-3, 2D RoPE Geometry & Sentinel Safety\n");
}

uint64_t estimate_dflash2_vtq_t3_vram_bytes() {
  // Exact DFlashDrafter::estimate_dflash_vram_bytes() for `muse_glimmer_1_5_30b_dflash2_vtq_t3.gguf`:
  // All 5 layers are `sliding_attention` (W=2048 -> cap=2600 fixed, 0 MiB/1K growth even at 256K!):
  // 1,271 MiB weights + 50.78 MiB 5L SWA FP16 KV + 32.5 MiB tap + 104.1 MiB scratch/unpack = ~1,459 MiB FIXED.
  const uint64_t weights_tap_scratch = 1408ull * 1024 * 1024;
  const uint64_t swa_kv_5l = 5ull * static_cast<uint64_t>(2048 + 512 + 32 + 8) * 2ull * 1024ull * 2ull;
  return weights_tap_scratch + swa_kv_5l;
}

uint64_t estimate_dflash2_nvfp4_vram_bytes() {
  // Exact DFlashDrafter::estimate_dflash_vram_bytes() for `muse_glimmer_1_5_30b_dflash2_nvfp4.gguf`:
  // 1,691 MiB weights + 50.78 MiB 5L SWA FP16 KV + 32.5 MiB tap + 104.1 MiB scratch/unpack = ~1,879 MiB FIXED.
  const uint64_t weights_tap_scratch = 1828ull * 1024 * 1024;
  const uint64_t swa_kv_5l = 5ull * static_cast<uint64_t>(2048 + 512 + 32 + 8) * 2ull * 1024ull * 2ull;
  return weights_tap_scratch + swa_kv_5l;
}

void test_blackwell_nvfp4_mxfp_and_planner() {
  // 1) NVFP4 encode/decode + scale2 + NVFP4-SP concat super-tile roundtrip (with non-mult-8 tail)
  std::mt19937 rng(5060);
  std::normal_distribution<float> nd(0.0f, 0.2f);
  const int K = 128;
  const int N0 = 5, N1 = 7, N = N0 + N1;
  const float scale2 = 0.042f;
  const uint32_t nv_t = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
  const size_t rb = vx::quant::row_bytes(nv_t, K);
  AXD_EXPECT(rb == 72, "GGML_NVFP4 K=128 row_bytes == 72");
  AXD_EXPECT(vx::quant::row_bytes(static_cast<uint32_t>(vx::GgmlType::MXFP4), 128) == 68, "MXFP4 K=128 row_bytes == 68");
  AXD_EXPECT(vx::quant::row_bytes(static_cast<uint32_t>(vx::GgmlType::MXFP8), 128) == 132, "MXFP8 K=128 row_bytes == 132");

  std::vector<float> f_in(static_cast<size_t>(N) * K);
  for (float& v : f_in) v = nd(rng);
  std::vector<uint8_t> raw(static_cast<size_t>(N) * rb);
  for (int r = 0; r < N; ++r) {
    for (int b = 0; b < K / 64; ++b) {
      vx::quant::nvfp4::encode_block_nvfp4(f_in.data() + r * K + b * 64, scale2, raw.data() + r * rb + b * 36);
    }
  }
  double sig = 0.0, err = 0.0;
  std::vector<float> f_deq(static_cast<size_t>(N) * K);
  for (int r = 0; r < N; ++r) {
    vx::quant::dequant_row_scaled(nv_t, raw.data() + r * rb, K, scale2, f_deq.data() + r * K);
    for (int k = 0; k < K; ++k) {
      const double d = static_cast<double>(f_in[r * K + k]) - f_deq[r * K + k];
      sig += static_cast<double>(f_in[r * K + k]) * f_in[r * K + k];
      err += d * d;
    }
  }
  const double sqnr_db = 10.0 * std::log10(sig / std::max(err, 1e-30));
  AXD_EXPECT(sqnr_db > 15.0, "NVFP4 Gaussian SQNR > 15 dB");

  // Verify NVFP4-SP packing preserves every scale and nibble across both full 8-row tile and 4-row tail
  std::vector<uint8_t> sp(raw.size());
  const std::pair<const uint8_t*, int> segs[2] = {{raw.data(), N0}, {raw.data() + N0 * rb, N1}};
  axd::kern::nvfp4_gpu::pack_nvfp4_concat_sp(segs, rb, sp.data(), K / 64);
  bool sp_exact = true;
  for (int r = 0; r < 8; ++r) {
    for (int b = 0; b < K / 64; ++b) {
      const uint8_t* src_blk = raw.data() + r * rb + b * 36;
      const uint8_t* tile = sp.data() + b * 288;
      if (std::memcmp(tile + r * 4, src_blk, 4) != 0) sp_exact = false;
      if (std::memcmp(tile + 32 + r * 32, src_blk + 4, 32) != 0) sp_exact = false;
    }
  }
  for (int r = 8; r < N; ++r) {
    const uint8_t* tail_row = sp.data() + (K / 64) * 288 + static_cast<size_t>(r - 8) * rb;
    if (std::memcmp(tail_row, raw.data() + r * rb, rb) != 0) sp_exact = false;
  }
  AXD_EXPECT(sp_exact, "NVFP4-SP concat pack is 100% bit-exact for tiles and non-mult-8 tail");

  // 2) Blackwell Windows WDDM planner checks for 12GB / 16GB / 32GB tiers
  const auto win16_spec = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
      static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4));
  const auto hw_5060ti_win = axd::plan::make_preset_card("rtx5060ti-16g-win");
  axd::plan::PlanOptions po;
  po.max_context = 32768;
  po.drafter_vram_bytes = 1380ull * 1024 * 1024;
  const auto sp16 = axd::plan::build_split_plan(win16_spec, hw_5060ti_win, po);
  AXD_EXPECT(sp16.host_pinned_dma_bytes == 0 && sp16.host_avx2_ram_bytes == 0,
             "Windows 16GB Mixed NVFP4+VTQ_T3P5 + DFlash-2 + 32K KV fits 100% Full-VRAM under WDDM");

  const auto nv32_spec = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4));
  AXD_EXPECT(nv32_spec.layers[0].is_sliding && nv32_spec.layers[0].sliding_window == 2048,
             "Muse-Glimmer local SWA window is 2048");
  AXD_EXPECT(!nv32_spec.layers[3].is_sliding && nv32_spec.layers[3].sliding_window == 0,
             "Muse-Glimmer global attention layer has sliding_window=0");
  const auto hw_5090 = axd::plan::make_preset_card("rtx5090-32g");
  const auto sp32 = axd::plan::build_split_plan(nv32_spec, hw_5090, po);
  AXD_EXPECT(sp32.host_pinned_dma_bytes == 0 && sp32.host_avx2_ram_bytes == 0,
             "RTX 5090 32GB Pure QAT NVFP4 + DFlash-2 + 32K KV fits 100% Full-VRAM");

  // 3) Verify exact Windows WDDM vs Linux Full-VRAM AR context limits documented in README
  {
    axd::plan::PlanOptions ar256;
    ar256.max_context = 262144;
    ar256.spec_window_m = 1;
    ar256.drafter_vram_bytes = 0;
    const auto sp16_ar = axd::plan::build_split_plan(win16_spec, hw_5060ti_win, ar256);
    AXD_EXPECT(sp16_ar.host_pinned_dma_bytes == 0 && sp16_ar.host_avx2_ram_bytes == 0,
               "Win16G Pure AR 256K INT8 KV fits 100% Full-VRAM under RTX 5060 Ti 16GB WDDM");

    const auto win12_spec = axd::model::make_preset_spec(
        "muse-glimmer-30b",
        static_cast<uint32_t>(vx::GgmlType::VTQ_T3),
        static_cast<uint32_t>(vx::GgmlType::VTQ_T3),
        static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5),
        static_cast<uint32_t>(vx::GgmlType::VTQ_T3));
    const auto hw_5070_win = axd::plan::make_preset_card("rtx5070-12g-win");
    const auto hw_5070_lin = axd::plan::make_preset_card("rtx5070-12g");

    axd::plan::PlanOptions ar32;
    ar32.max_context = 32768;
    ar32.spec_window_m = 1;
    ar32.drafter_vram_bytes = 0;
    const auto sp12_win32 = axd::plan::build_split_plan(win12_spec, hw_5070_win, ar32);
    AXD_EXPECT(sp12_win32.host_pinned_dma_bytes == 0 && sp12_win32.host_avx2_ram_bytes == 0,
               "Win12G High-Q Pure AR 32K INT8 KV fits 100% Full-VRAM under RTX 5070 12GB WDDM");

    axd::plan::PlanOptions ar128 = ar32;
    ar128.max_context = 131072;
    const auto sp12_lin128 = axd::plan::build_split_plan(win12_spec, hw_5070_lin, ar128);
    AXD_EXPECT(sp12_lin128.host_pinned_dma_bytes == 0 && sp12_lin128.host_avx2_ram_bytes == 0,
               "Win12G High-Q Pure AR 128K INT8 KV fits 100% Full-VRAM on RTX 5070 12GB Linux");

    const auto win12df_spec = axd::model::make_preset_spec(
        "muse-glimmer-30b",
        static_cast<uint32_t>(vx::GgmlType::VTQ_T3),
        static_cast<uint32_t>(vx::GgmlType::VTQ_T2P5),
        static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5),
        static_cast<uint32_t>(vx::GgmlType::VTQ_T3));
    axd::plan::PlanOptions ar160 = ar32;
    ar160.max_context = 163840;
    const auto sp12df_win160 = axd::plan::build_split_plan(win12df_spec, hw_5070_win, ar160);
    AXD_EXPECT(sp12df_win160.host_pinned_dma_bytes == 0 && sp12df_win160.host_avx2_ram_bytes == 0,
               "Win12G-DFlash Pure AR 160K INT8 KV fits 100% Full-VRAM under RTX 5070 12GB WDDM");

    // Verify DFlash-2 VTQ_T3 active context limits using exact 5L SWA (cap=2600, 50.78 MiB fixed!) math:
    axd::plan::PlanOptions df64;
    df64.max_context = 65536;  // 64K!
    df64.spec_window_m = 16;
    df64.drafter_vram_bytes = estimate_dflash2_vtq_t3_vram_bytes();
    const auto sp12df_lin64 = axd::plan::build_split_plan(win12df_spec, hw_5070_lin, df64);
    AXD_EXPECT(sp12df_lin64.host_pinned_dma_bytes == 0 && sp12df_lin64.host_avx2_ram_bytes == 0,
               "Win12G-DFlash + DFlash-2 VTQ_T3 (5L SWA fixed) 64K fits 100% Full-VRAM on RTX 5070 12GB Linux");

    axd::plan::PlanOptions df100 = df64;
    df100.max_context = 102400;  // 100K!
    const auto sp16_win100 = axd::plan::build_split_plan(win16_spec, hw_5060ti_win, df100);
    AXD_EXPECT(sp16_win100.host_pinned_dma_bytes == 0 && sp16_win100.host_avx2_ram_bytes == 0,
               "Win16G + DFlash-2 VTQ_T3 (5L SWA fixed) 100K fits 100% Full-VRAM under RTX 5060 Ti 16GB WDDM");

    axd::plan::PlanOptions df208 = df64;
    df208.max_context = 212992;  // 208K!
    const auto hw_5080_lin = axd::plan::make_preset_card("rtx5080-16g");
    const auto sp16_lin208 = axd::plan::build_split_plan(win16_spec, hw_5080_lin, df208);
    AXD_EXPECT(sp16_lin208.host_pinned_dma_bytes == 0 && sp16_lin208.host_avx2_ram_bytes == 0,
               "Win16G + DFlash-2 VTQ_T3 (5L SWA fixed) 208K fits 100% Full-VRAM on RTX 5080 16GB Linux");

    axd::plan::PlanOptions df40_nv = df64;
    df40_nv.max_context = 40960;  // 40K!
    df40_nv.drafter_vram_bytes = estimate_dflash2_nvfp4_vram_bytes();
    const auto hw_5080_win = axd::plan::make_preset_card("rtx5080-16g-win");
    const auto sp16_win40_nv = axd::plan::build_split_plan(win16_spec, hw_5080_win, df40_nv);
    AXD_EXPECT(sp16_win40_nv.host_pinned_dma_bytes == 0 && sp16_win40_nv.host_avx2_ram_bytes == 0,
               "Win16G + DFlash-2 NVFP4 (5L SWA fixed) 40K fits 100% Full-VRAM under RTX 5080 16GB WDDM");
  }

  std::printf(" [PASS] Blackwell NVFP4/MXFP4/MXFP8 (SQNR=%.2f dB), NVFP4-SP Pack & Win12G/16G/32G WDDM Planner\n", sqnr_db);
}

void test_dflash_shared_act_state() {
  using namespace axd::spec;
  const uint32_t kNVFP4 = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
  const uint32_t kVTQ = static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  const uint32_t kFITQ = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);

  // 1) Mixed Q=NVFP4 -> K=VTQ_T3 -> V=NVFP4 on Blackwell (use_wmma_fp16=true, fitq_uses_wmma=false)
  {
    DFlashSharedActState st{DFlashActF16Kind::RawF16, false};
    const auto pq = plan_dflash_shared_act(kNVFP4, true, false, false, st);
    AXD_EXPECT(!pq.run_quant_act && !pq.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
               "DFlash mixed QKV: Q=NVFP4 reuses fused RawF16");

    const auto pk = plan_dflash_shared_act(kVTQ, true, false, false, st);
    AXD_EXPECT(pk.run_quant_act && pk.quant_vtq_r64 && !pk.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::VtqRot64,
               "DFlash mixed QKV: K=VTQ_T3 overwrites d_x_rot_f16 with VtqRot64");

    const auto pv = plan_dflash_shared_act(kNVFP4, true, false, false, st);
    AXD_EXPECT(!pv.run_quant_act && pv.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
               "DFlash mixed QKV: V=NVFP4 recasts RawF16 after VTQ rotation");
  }

  // 2) Mixed per-layer ingest KV: NVFP4 -> VTQ_T3 -> NVFP4 -> FITQ_T3P5 -> NVFP4 (Blackwell with d_xq)
  {
    DFlashSharedActState st{DFlashActF16Kind::RawF16, false};
    const auto l0 = plan_dflash_shared_act(kNVFP4, true, false, true, st);
    AXD_EXPECT(!l0.run_quant_act && !l0.run_cast_raw_f16, "L0 NVFP4 reuses RawF16");
    const auto l1 = plan_dflash_shared_act(kVTQ, true, false, true, st);
    AXD_EXPECT(l1.run_quant_act && l1.quant_vtq_r64, "L1 VTQ rotates d_x_rot_f16");
    const auto l2 = plan_dflash_shared_act(kNVFP4, true, false, true, st);
    AXD_EXPECT(l2.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16, "L2 NVFP4 restores RawF16");
    const auto l3 = plan_dflash_shared_act(kFITQ, true, false, true, st);
    AXD_EXPECT(l3.run_quant_act && !l3.quant_vtq_r64 && st.xq_fitq && st.f16 == DFlashActF16Kind::RawF16,
               "L3 FITQ populates d_xq without clobbering RawF16 on Blackwell");
    const auto l4 = plan_dflash_shared_act(kNVFP4, true, false, true, st);
    AXD_EXPECT(!l4.run_quant_act && !l4.run_cast_raw_f16, "L4 NVFP4 safely reuses untouched RawF16");
    const auto l5 = plan_dflash_shared_act(kFITQ, true, false, true, st);
    AXD_EXPECT(!l5.run_quant_act && !l5.run_cast_raw_f16, "L5 FITQ safely reuses populated d_xq");
  }

  // 3) Volta (fitq_uses_wmma=true): NVFP4 -> FITQ -> VTQ -> NVFP4 transitions d_x_rot_f16 cleanly
  {
    DFlashSharedActState st{DFlashActF16Kind::RawF16, false};
    const auto p1 = plan_dflash_shared_act(kFITQ, true, true, false, st);
    AXD_EXPECT(p1.run_quant_act && !p1.quant_vtq_r64 && st.f16 == DFlashActF16Kind::FitqRot128,
               "Volta FITQ writes FitqRot128");
    const auto p2 = plan_dflash_shared_act(kVTQ, true, true, false, st);
    AXD_EXPECT(p2.run_quant_act && p2.quant_vtq_r64 && st.f16 == DFlashActF16Kind::VtqRot64,
               "Volta VTQ transitions FitqRot128 -> VtqRot64");
    const auto p3 = plan_dflash_shared_act(kNVFP4, true, true, false, st);
    AXD_EXPECT(p3.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
               "Volta NVFP4 restores RawF16 after VtqRot64");
  }

  // 4) Standard GGML types (Q8_0, Q6_K, Q4_K, BF16, IQ4_XS) consume unrotated RawF16 when M >= 16:
  //    MUST recast RawF16 after VTQ/FITQ rotation, and reuse RawF16 after NVFP4 without extra cast!
  {
    const uint32_t kQ8 = static_cast<uint32_t>(vx::GgmlType::Q8_0);
    const uint32_t kQ6K = static_cast<uint32_t>(vx::GgmlType::Q6_K);
    const uint32_t kIQ4XS = static_cast<uint32_t>(vx::GgmlType::IQ4_XS);
    DFlashSharedActState st{DFlashActF16Kind::VtqRot64, false};
    const auto p_q8 = plan_dflash_shared_act(kQ8, true, false, false, st);
    AXD_EXPECT(!p_q8.run_quant_act && p_q8.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
               "DFlash standard GGML Q8_0 recasts RawF16 after VTQ rotation");
    const auto p_q6k = plan_dflash_shared_act(kQ6K, true, false, false, st);
    AXD_EXPECT(!p_q6k.run_quant_act && !p_q6k.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
               "DFlash standard GGML Q6_K reuses existing RawF16 without redundant cast");
    const auto p_vtq = plan_dflash_shared_act(kVTQ, true, false, false, st);
    AXD_EXPECT(p_vtq.run_quant_act && p_vtq.quant_vtq_r64 && st.f16 == DFlashActF16Kind::VtqRot64,
               "DFlash VTQ rotates back to VtqRot64");
    const auto p_iq = plan_dflash_shared_act(kIQ4XS, true, false, false, st);
    AXD_EXPECT(!p_iq.run_quant_act && p_iq.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
               "DFlash standard GGML IQ4_XS recasts RawF16 after VTQ rotation");
  }

  std::printf(" [PASS] DFlash Mixed-Precision Shared Activation State Machine (NVFP4/VTQ/FITQ/Standard GGML)\n");
}

void test_v011_planner_wddm_and_presets() {
  // 1) RTX 5080 16GB Windows WDDM + Win16G + FULL DFlash-2 VTQ_T3 (weights + scratch + taps + 5L FP16 KV) -> 100% Full-VRAM!
  const auto win16_spec = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
      static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4));
  const auto hw_5080_win = axd::plan::make_preset_card("rtx5080-16g-win");
  AXD_EXPECT(hw_5080_win.is_wddm && hw_5080_win.cc_major == 12, "rtx5080-16g-win preset exists and marks WDDM sm_120");
  const auto hw_5090_win = axd::plan::make_preset_card("rtx5090-32g-win");
  AXD_EXPECT(hw_5090_win.is_wddm && hw_5090_win.vram_total_bytes == 32ull * 1024 * 1024 * 1024,
             "rtx5090-32g-win preset exists");

  axd::plan::PlanOptions po;
  po.max_context = 98304;  // 96K context with full DFlash-2 VTQ_T3 reserve (1,459 MiB FIXED 5L SWA!)
  po.spec_window_m = 16;
  po.drafter_vram_bytes = estimate_dflash2_vtq_t3_vram_bytes();
  const auto sp5080 = axd::plan::build_split_plan(win16_spec, hw_5080_win, po);
  AXD_EXPECT(sp5080.usable_vram_budget == hw_5080_win.vram_free_bytes - po.wddm_margin_bytes,
             "WDDM usable_vram_budget applies a single margin deduction (no double-deduction)");
  AXD_EXPECT(sp5080.ffn_vram_ratio == 1.0 && sp5080.host_pinned_dma_bytes == 0 && sp5080.host_avx2_ram_bytes == 0,
             "RTX 5080 16GB Win WDDM + Win16G + FULL DFlash-2 VTQ_T3 (5L SWA) + 96K KV stays 100% Full-VRAM!");

  // Even DFlash-2 NVFP4 (1,879 MiB fixed 5L SWA) fits 32K+ Full-VRAM under Windows 16GB WDDM!
  axd::plan::PlanOptions po_nv = po;
  po_nv.max_context = 32768;
  po_nv.drafter_vram_bytes = estimate_dflash2_nvfp4_vram_bytes();
  const auto sp5080_nv = axd::plan::build_split_plan(win16_spec, hw_5080_win, po_nv);
  AXD_EXPECT(sp5080_nv.ffn_vram_ratio == 1.0 && sp5080_nv.host_pinned_dma_bytes == 0 && sp5080_nv.host_avx2_ram_bytes == 0,
             "RTX 5080 16GB Win WDDM + Win16G + FULL DFlash-2 NVFP4 (5L SWA) + 32K KV stays 100% Full-VRAM!");

  // On Linux 16GB (`rtx5080-16g`), 200K context + FULL DFlash-2 VTQ_T3 stays 100% Full-VRAM!
  axd::plan::PlanOptions po200 = po;
  po200.max_context = 204800;
  po200.drafter_vram_bytes = estimate_dflash2_vtq_t3_vram_bytes();
  const auto sp5080_lin = axd::plan::build_split_plan(win16_spec, axd::plan::make_preset_card("rtx5080-16g"), po200);
  AXD_EXPECT(sp5080_lin.ffn_vram_ratio == 1.0 && sp5080_lin.host_pinned_dma_bytes == 0 && sp5080_lin.host_avx2_ram_bytes == 0,
             "RTX 5080 16GB Linux + Win16G + FULL DFlash-2 VTQ_T3 (5L SWA) + 200K KV stays 100% Full-VRAM!");

  // Verify Linux 16GB Pure NVFP4 AR 116K limit documented in README (`14.96 / 14.98 GiB`)
  const auto nv_pure_spec = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
      static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4));
  axd::plan::PlanOptions po116;
  po116.max_context = 118784;
  po116.spec_window_m = 1;
  po116.drafter_vram_bytes = 0;
  const auto sp16_nv116 = axd::plan::build_split_plan(nv_pure_spec, axd::plan::make_preset_card("rtx5080-16g"), po116);
  AXD_EXPECT(sp16_nv116.host_pinned_dma_bytes == 0 && sp16_nv116.host_avx2_ram_bytes == 0,
             "RTX 5080 16GB Linux Pure NVFP4 AR 116K INT8 KV fits 100% Full-VRAM (14.96 / 14.98 GiB)");

  // 2) Vision VRAM reservation directly increases workspace_vram_bytes by vision_vram_bytes (no loose || check!)
  axd::plan::PlanOptions po_vis = po;
  po_vis.drafter_vram_bytes = 0;
  po_vis.spec_window_m = 1;
  const auto sp_base = axd::plan::build_split_plan(win16_spec, hw_5080_win, po_vis);
  po_vis.vision_vram_bytes = 1200ull * 1024 * 1024;
  const auto sp_vis = axd::plan::build_split_plan(win16_spec, hw_5080_win, po_vis);
  AXD_EXPECT(sp_vis.workspace_vram_bytes == sp_base.workspace_vram_bytes + po_vis.vision_vram_bytes &&
                 sp_vis.total_vram_used_bytes <= sp_vis.usable_vram_budget,
             "vision_vram_bytes increases workspace_vram_bytes by exact reserve inside WDDM budget");

  // 3) Non-FITQ (VTQ/NVFP4) offloaded model must NEVER allocate CPU AVX2 offload or GeGLU router
  axd::plan::PlanOptions po_tight;
  po_tight.max_context = 32768;
  po_tight.drafter_vram_bytes = 3500ull * 1024 * 1024;  // Force spill
  po_tight.cpu_geglu_skip_ratio = 0.60;
  const auto sp_spill = axd::plan::build_split_plan(win16_spec, hw_5080_win, po_tight);
  AXD_EXPECT(sp_spill.host_avx2_ram_bytes == 0 && sp_spill.vram_cpu_gate_router_bytes == 0,
             "Non-FITQ spill disables scalar CPU AVX2 offload & GeGLU gate router, routing offload to PCIe DMA only");
  AXD_EXPECT(sp_spill.host_pinned_dma_bytes > 0, "Non-FITQ spill routes overflow FFN slices to PCIe DMA");

  // 4) Non-multiple-of-128 n_ff throws cleanly instead of silently mis-slicing
  auto bad_spec = win16_spec;
  bad_spec.layers[0].n_ff = 1000;
  bool threw_bad_nff = false;
  try {
    (void)axd::plan::build_split_plan(bad_spec, hw_5080_win, po);
  } catch (const std::exception&) {
    threw_bad_nff = true;
  }
  AXD_EXPECT(threw_bad_nff, "build_split_plan rejects n_ff % 128 != 0");

  std::printf(" [PASS] v0.1.1 WDDM Single-Deduction Planner, RTX 5080/5090 Win Presets, Vision Reserve & Non-FITQ Spill\n");
}

void test_v011_muse_tool_calling_and_multiseq_parser() {
  // 1) Official Muse-Glimmer 1.5 chat template with tools, tool_choice, assistant tool_calls, and role="tool"
  axd::server::ToolDef weather_tool;
  weather_tool.name = "get_weather";
  weather_tool.description = "Get current weather for a city";
  weather_tool.parameters = axd::server::JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {
      "city": {"type": "string"},
      "days": {"type": "integer"},
      "precise": {"type": "boolean"},
      "ratio": {"type": "number"},
      "zip_code": {"type": "string"},
      "tags": {"type": "array", "items": {"type": "string"}},
      "meta": {"type": "object"},
      "note": {"type": "null"}
    },
    "required": ["city"]
  })JSON");

  axd::server::ToolDef time_tool;
  time_tool.name = "get_time";
  time_tool.description = "Get current time in timezone";
  time_tool.parameters = axd::server::JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {"tz": {"type": "string"}},
    "required": ["tz"]
  })JSON");

  axd::server::ChatMessage u1;
  u1.role = "user";
  u1.content = "What is the weather in Seoul?";

  axd::server::ChatFormatOptions opts;
  opts.enable_thinking = false;
  opts.reasoning_effort = "none";
  opts.tools = {weather_tool, time_tool};
  opts.tool_choice = axd::server::ToolChoiceMode::Auto;

  axd::server::MuseInitialChannel init_ch = axd::server::MuseInitialChannel::User;
  const std::string p_auto = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1}, opts, &init_ch);
  AXD_EXPECT(p_auto.find("get_weather") != std::string::npos &&
                 p_auto.find("<atem:function_calls>") != std::string::npos,
             "Muse tool prompt injects tool declarations and official <atem:function_calls> format");
  AXD_EXPECT(p_auto.ends_with("<|start|>assistant") && init_ch == axd::server::MuseInitialChannel::Header,
             "Muse tool prompt ends with <|start|>assistant (NEVER to=user) and sets MuseInitialChannel::Header");

  // Named tool_choice forces `to=<tool_name><|message|>`!
  auto opts_named = opts;
  opts_named.tool_choice = axd::server::ToolChoiceMode::Named;
  opts_named.forced_tool_name = "get_weather";
  const std::string p_named = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1}, opts_named, &init_ch);
  AXD_EXPECT(p_named.ends_with("<|start|>assistant to=get_weather<|message|>") &&
                 init_ch == axd::server::MuseInitialChannel::Tool,
             "Named tool_choice forces <|start|>assistant to=get_weather<|message|> and MuseInitialChannel::Tool");

  // Multi-turn tool round-trip: assistant tool_calls + role="tool" correlated by tool_call_id!
  axd::server::ChatMessage a1;
  a1.role = "assistant";
  a1.reasoning_content = "I should query Seoul weather.";
  a1.tool_calls = {{"call_1", "get_weather", R"({"city":"Seoul","days":3})"}};

  axd::server::ChatMessage t1;
  t1.role = "tool";
  t1.tool_call_id = "call_1";  // intentionally omit t1.name to verify lookup via tool_call_id!
  t1.content = R"({"temp_c": 22, "condition": "sunny"})";

  const std::string p_rt = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1, a1, t1}, opts, &init_ch);
  AXD_EXPECT(p_rt.find("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">") != std::string::npos,
             "Assistant tool_calls serialize to official <|start|>assistant to=<name><|message|><atem:function_calls>\\n<atem:invoke>");
  AXD_EXPECT(p_rt.find("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n{\"temp_c\": 22, \"condition\": \"sunny\"}\n</tool_output><|eot|>") != std::string::npos,
             "role=tool resolves tool name via tool_call_id and formats per official chat_template.jinja");

  // 2) parse_atem_function_calls: schema-aware coercion, multiline whitespace, leading-zero strings, entities, JSON fallback
  const std::string atem_xml =
      "<atem:function_calls>"
      "<atem:invoke name=\"get_weather\">"
      "<atem:parameter name=\"city\">Seoul\n  Line 2</atem:parameter>"
      "<atem:parameter name=\"days\">3</atem:parameter>"
      "<atem:parameter name=\"precise\">true</atem:parameter>"
      "<atem:parameter name=\"ratio\">0.75</atem:parameter>"
      "<atem:parameter name=\"zip_code\">01234</atem:parameter>"
      "<atem:parameter name=\"tags\">[\"korea\", \"capital\"]</atem:parameter>"
      "<atem:parameter name=\"meta\">{\"unit\":\"C\"}</atem:parameter>"
      "<atem:parameter name=\"note\">null</atem:parameter>"
      "</atem:invoke>"
      "</atem:function_calls>";
  const auto parsed_calls = axd::server::parse_atem_function_calls(atem_xml, {weather_tool});
  AXD_EXPECT(parsed_calls.size() == 1 && parsed_calls[0].name == "get_weather", "Parsed 1 ATEM tool call");
  if (!parsed_calls.empty()) {
    const auto args = axd::server::JsonValue::parse(parsed_calls[0].arguments);
    AXD_EXPECT(args.find("city")->as_string() == "Seoul\n  Line 2", "Multiline string preserves internal newlines/whitespace");
    AXD_EXPECT(args.find("days")->is_number() && args.find("days")->as_int64() == 3, "Integer schema parameter coerced to JSON number");
    AXD_EXPECT(args.find("precise")->is_bool() && args.find("precise")->as_bool() == true, "Boolean schema parameter coerced to JSON bool");
    AXD_EXPECT(args.find("ratio")->is_number() && std::fabs(args.find("ratio")->as_double() - 0.75) < 1e-6, "Number schema parameter coerced");
    AXD_EXPECT(args.find("zip_code")->is_string() && args.find("zip_code")->as_string() == "01234", "Leading-zero string preserved as string");
    AXD_EXPECT(args.find("tags")->is_array() && args.find("tags")->arr.size() == 2, "Array schema parameter parsed as JSON array");
    AXD_EXPECT(args.find("meta")->is_object() && args.find("meta")->find("unit")->as_string() == "C", "Object schema parameter parsed as JSON object");
    AXD_EXPECT(args.find("note")->is_null(), "Null schema parameter coerced to JSON null");
  }
  // Entity unescaping in XML attributes + verbatim raw parameter body preservation (per Meta chat_template.jinja) + raw JSON fallback
  const auto ent_calls = axd::server::parse_atem_function_calls(
      "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"a&amp;b\">A & B <1></atem:parameter></atem:invoke></atem:function_calls>",
      {weather_tool});
  AXD_EXPECT(ent_calls.size() == 1 &&
                 axd::server::JsonValue::parse(ent_calls[0].arguments).find("a&b") != nullptr &&
                 axd::server::JsonValue::parse(ent_calls[0].arguments).find("a&b")->as_string() == "A & B <1>",
             "ATEM XML attribute entity unescaping & raw parameter body preservation work");
  const auto raw_json_calls = axd::server::parse_atem_function_calls(R"({"city":"Busan","days":2})", {weather_tool}, "get_weather");
  AXD_EXPECT(raw_json_calls.size() == 1 && raw_json_calls[0].name == "get_weather" &&
                 axd::server::JsonValue::parse(raw_json_calls[0].arguments).find("city")->as_string() == "Busan",
             "Raw JSON fallback inside to=<tool> produces valid ToolCall");

  // 3) Multi-segment MuseOutputStreamParser: ZERO reasoning leak across multiple to=self / to=commentary / to=tool / to=user!
  axd::tok::VocabConfig vc;
  vc.model = "gpt2";
  vc.tokens = {
      "<|end_of_text|>", "<|start|>", "<|eom|>", "<|message|>",
      "assistant", " to=self", " to=user", " to=commentary", " to=get_weather", " to=get_time",
      "Thought1", "Thought2", "FinalAnswer", "PlanNote",
      "<atem:function_calls>", "<atem:invoke name=\"get_weather\">",
      "<atem:parameter name=\"city\">Seoul</atem:parameter>", "</atem:invoke>", "</atem:function_calls>",
      "<atem:invoke name=\"get_time\">", "<atem:parameter name=\"tz\">Asia/Seoul</atem:parameter>",
      "Hello ", " done."
  };
  vc.types.assign(vc.tokens.size(), 1);
  vc.types[0] = 3; vc.types[1] = 3; vc.types[2] = 3; vc.types[3] = 3;
  vc.bos_id = -1;
  vc.eos_id = 0;
  vc.add_bos = false;
  axd::tok::Tokenizer tok(vc);
  const int32_t id_start = 1, id_eom = 2, id_msg = 3;

  // Case A: Multi-segment `to=self` -> `to=self` -> `to=user` -> unexpected `to=self` -> `to=user` (0% leak!)
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Self, "", {weather_tool, time_tool}, false);
    const std::vector<int32_t> seq = {
        10,                                  // Thought1 (in initial to=self)
        id_eom, id_start, 4, 5, id_msg, 11,  // <|eom|><|start|>assistant to=self<|message|>Thought2
        id_eom, id_start, 4, 6, id_msg, 12,  // <|eom|><|start|>assistant to=user<|message|>FinalAnswer
        id_eom, id_start, 4, 5, id_msg, 10,  // unexpected second to=self after to=user!
        id_eom, id_start, 4, 6, id_msg, 22   // <|eom|><|start|>assistant to=user<|message|> done.
    };
    std::string all_r, all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    AXD_EXPECT(all_r.find("Thought1") != std::string::npos && all_r.find("Thought2") != std::string::npos,
               "Multi-segment parser captures all to=self reasoning segments");
    AXD_EXPECT(all_c.find("Thought1") == std::string::npos && all_c.find("Thought2") == std::string::npos &&
                   all_c.find("to=self") == std::string::npos && all_c.find("FinalAnswer") != std::string::npos &&
                   all_c.find(" done.") != std::string::npos,
               "ZERO reasoning or header tokens leak into content across multi-segment to=self/to=user transitions");
  }

  // Case B: `Header` -> `to=self` -> `to=commentary` -> parallel `to=get_weather` + `to=get_time`
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "", {weather_tool, time_tool}, true);
    const std::vector<int32_t> seq = {
        5, id_msg, 10,                                              //  to=self<|message|>Thought1
        id_eom, id_start, 4, 7, id_msg, 13,                         //  to=commentary<|message|>PlanNote
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18,         //  to=get_weather<|message|><atem:...>
        id_eom, id_start, 4, 9, id_msg, 14, 19, 20, 17, 18          //  to=get_time<|message|><atem:...>
    };
    std::string all_r, all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(all_r.find("Thought1") != std::string::npos && all_r.find("PlanNote") == std::string::npos,
               "Only private to=self routes to reasoning_delta (not user-visible to=commentary)");
    AXD_EXPECT(all_c.find("PlanNote") != std::string::npos && all_c.find("Thought1") == std::string::npos &&
                   all_c.find("<atem:") == std::string::npos,
               "User-visible to=commentary routes to content_delta with ZERO private reasoning or ATEM XML leak");
    AXD_EXPECT(all_tc.size() == 2 && all_tc[0].name == "get_weather" && all_tc[1].name == "get_time",
               "Parallel tool calls across separate <|eom|><|start|> segments parsed into 2 ToolCalls");
  }

  // Case C: Inline `<atem:function_calls>` accidentally emitted inside `to=user` when tools_enabled=true
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::User, "", {weather_tool}, true);
    const std::vector<int32_t> seq = {21, 14, 15, 16, 17, 18, 22};  // "Hello " + <atem:...> + " done."
    std::string all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(all_tc.size() == 1 && all_tc[0].name == "get_weather", "Inline <atem:function_calls> inside to=user parsed into ToolCall");
    AXD_EXPECT(all_c.find("<atem:") == std::string::npos && all_c.find("Hello ") != std::string::npos,
               "Inline <atem:function_calls> held back cleanly without leaking XML into content");
  }

  // Case D (P1-10 + Mode::Discard): tool_choice enforcement (disabled tools, Named forced tool, parallel_tool_calls=false)
  {
    axd::server::MuseOutputStreamParser p_disabled(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "", {weather_tool}, false);
    const std::vector<int32_t> seq = {8, id_msg, 14, 15, 16, 17, 18};  // to=get_weather<|message|><atem:...>
    std::string r, c;
    std::vector<axd::server::ToolCall> tcs;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      p_disabled.push_token(id, ch);
      r += ch.reasoning_delta;
      c += ch.content_delta;
      tcs.insert(tcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    p_disabled.finish(fin);
    r += fin.reasoning_delta;
    c += fin.content_delta;
    tcs.insert(tcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(tcs.empty() && c.empty() && r.empty(),
               "tools_enabled=false discards to=<tool> segments (empty tool_calls, content, AND reasoning_content)");

    // Named forced tool rejects calls to other tools; parallel_tool_calls=false caps at 1 call!
    axd::server::MuseOutputStreamParser parser_named(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "",
        {weather_tool, time_tool}, true, axd::server::ToolChoiceMode::Named, "get_weather", false);
    const std::vector<int32_t> seq2 = {
        9, id_msg, 14, 19, 20, 17, 18,                       // to=get_time (must be rejected!)
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18,  // to=get_weather (accepted)
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18   // 2nd get_weather (blocked by parallel=false)
    };
    std::vector<axd::server::ToolCall> tcs2;
    for (int32_t id : seq2) {
      axd::server::MuseParsedChunk ch;
      parser_named.push_token(id, ch);
      tcs2.insert(tcs2.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin2;
    parser_named.finish(fin2);
    tcs2.insert(tcs2.end(), fin2.tool_calls.begin(), fin2.tool_calls.end());
    AXD_EXPECT(tcs2.size() == 1 && tcs2[0].name == "get_weather",
               "Named tool_choice + parallel_tool_calls=false enforces exact tool name and single-call cap");
  }

  // Case E (P1-11): Truncated ATEM call (e.g. hit max_tokens before closing tags) must NEVER fabricate a completed ToolCall!
  {
    const auto trunc1 = axd::server::parse_atem_function_calls(
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seo", {weather_tool});
    AXD_EXPECT(trunc1.empty(), "Truncated <atem:parameter> without closing tag yields 0 ToolCalls");
    const auto trunc2 = axd::server::parse_atem_function_calls(
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seoul</atem:parameter>", {weather_tool});
    AXD_EXPECT(trunc2.empty(), "Truncated <atem:invoke> without </atem:invoke> yields 0 ToolCalls");

    axd::server::MuseOutputStreamParser p_trunc(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Tool, "get_weather", {weather_tool}, true);
    const std::vector<int32_t> seq_t = {14, 15, 16};  // missing </atem:invoke> and </atem:function_calls>
    std::vector<axd::server::ToolCall> tcs_t;
    for (int32_t id : seq_t) {
      axd::server::MuseParsedChunk ch;
      p_trunc.push_token(id, ch);
      tcs_t.insert(tcs_t.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin_t;
    p_trunc.finish(fin_t);
    tcs_t.insert(tcs_t.end(), fin_t.tool_calls.begin(), fin_t.tool_calls.end());
    AXD_EXPECT(tcs_t.empty(), "MuseOutputStreamParser::finish() discards truncated BodyTool invocation");
  }

  std::printf(" [PASS] v0.1.1 Muse-Glimmer 1.5 Tool Calling (ATEM XML, Coercion, Parallel, ToolChoice, Truncation) & 0%%-Leak Parser\n");
}

void test_v011_quant_and_ref_regression() {
  using namespace vx::quant::nvfp4;
  // 1) f32_to_ue4m3 RNE boundary & NaN/negative safety
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  AXD_EXPECT(f32_to_ue4m3(qnan) == 0u && f32_to_ue4m3(-1.0f) == 0u && f32_to_ue4m3(0.0f) == 0u,
             "f32_to_ue4m3 maps NaN and <=0 to 0");
  AXD_EXPECT(f32_to_ue4m3(1.0f / 1024.0f) == 0u, "f32_to_ue4m3 RNE exact midpoint 2^-10 ties to even (0)");
  AXD_EXPECT(f32_to_ue4m3(1.0f / 1024.0f + 1e-6f) == 1u, "f32_to_ue4m3 above midpoint rounds up to smallest subnormal 1");
  AXD_EXPECT(f32_to_ue4m3(500.0f) == 0x7Eu && ue4m3_to_f32(0x7Eu) == 448.0f, "f32_to_ue4m3 clamps >=448 to 0x7E");

  // 2) f32_to_e2m1 NaN & RNE midpoints
  AXD_EXPECT(f32_to_e2m1(qnan) == 0u, "f32_to_e2m1 maps NaN to 0.0 (not 6.0)");
  AXD_EXPECT(f32_to_e2m1(0.25f) == 0u && f32_to_e2m1(0.75f) == 2u && f32_to_e2m1(1.25f) == 2u &&
                 f32_to_e2m1(2.5f) == 4u && f32_to_e2m1(5.0f) == 6u,
             "f32_to_e2m1 obeys IEEE round-to-nearest-even at all midpoints");

  // 3) quantize_row_q8_0 uses FP16-rounded scale (tight reconstruction error)
  {
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> src(64), dst(64);
    for (float& v : src) v = nd(rng);
    std::vector<uint8_t> q8(vx::quant::row_bytes(static_cast<uint32_t>(vx::GgmlType::Q8_0), 64));
    vx::quant::quantize_row_q8_0(src.data(), 64, q8.data());
    vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q8_0), q8.data(), 64, dst.data());
    float max_err = 0.0f;
    for (int i = 0; i < 64; ++i) max_err = std::max(max_err, std::fabs(src[i] - dst[i]));
    AXD_EXPECT(max_err < 0.05f, "quantize_row_q8_0 FP16-scale roundtrip error is tight");
  }

  // 4) VTQ canonical <-> Quadpair Super-Tile pack/unpack bit-exactness (with non-mult-8 tail) + dequant finiteness
  {
    std::mt19937 rng(7070);
    const int K = 256, nb = K / 128, M = 11;
    for (int vt : {vx::quant::vtq::kVTQ_T2, vx::quant::vtq::kVTQ_T2P5, vx::quant::vtq::kVTQ_T3,
                   vx::quant::vtq::kVTQ_T3P5, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T5}) {
      const size_t rb = vx::quant::row_bytes(static_cast<uint32_t>(vt), K);
      std::vector<uint8_t> src(static_cast<size_t>(M) * rb);
      for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(rng() & 0xFFu);
      // Set valid FP16 scale (0x3800 = 0.5) on every block header
      const int bb = vx::quant::vtq::block_bytes(vt);
      for (int r = 0; r < M; ++r) {
        for (int b = 0; b < nb; ++b) {
          src[r * rb + b * bb + 0] = 0x00u;
          src[r * rb + b * bb + 1] = 0x38u;
        }
      }
      std::vector<uint8_t> qp(src.size()), row_out(rb);
      vx::quant::vtq::pack_vtq_matrix_qp(vt, src.data(), static_cast<int64_t>(rb), qp.data(), M, nb);
      bool exact = true;
      for (int r = 0; r < M; ++r) {
        vx::quant::vtq::unpack_vtq_row_qp(vt, qp.data(), M, nb, r, row_out.data());
        if (std::memcmp(row_out.data(), src.data() + r * rb, rb) != 0) exact = false;
      }
      AXD_EXPECT(exact, "VTQ pack_vtq_matrix_qp + unpack_vtq_row_qp is bit-exact across all 6 tiers + tail");
      std::vector<float> dq(K);
      vx::quant::dequant_row(static_cast<uint32_t>(vt), src.data(), K, dq.data());
      bool all_fin = true;
      for (float v : dq) if (!std::isfinite(v)) all_fin = false;
      AXD_EXPECT(all_fin, "VTQ dequant_row produces 100% finite outputs");
    }
  }

  // 5) MXFP4 & MXFP8 analytical decode verification
  {
    uint8_t mxfp4_blk[17]{};
    mxfp4_blk[0] = 128u;  // 2^(128-127) = 2.0
    mxfp4_blk[1] = 0x92u; // lo=2 (+1.0 -> +2.0), hi=9 (-0.5 -> -1.0)
    float out32[32]{};
    vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::MXFP4), mxfp4_blk, 32, out32);
    AXD_EXPECT(std::fabs(out32[0] - 2.0f) < 1e-6f && std::fabs(out32[1] - (-1.0f)) < 1e-6f, "MXFP4 dequant matches exact formula");

    uint8_t mxfp8_blk[33]{};
    mxfp8_blk[0] = 127u;  // 2^0 = 1.0
    mxfp8_blk[1] = 0x38u; // FP8 E4M3FN: exp=7, mant=0 -> +1.0
    mxfp8_blk[2] = 0xC0u; // sign=1, exp=8, mant=0 -> -2.0
    vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::MXFP8), mxfp8_blk, 32, out32);
    AXD_EXPECT(std::fabs(out32[0] - 1.0f) < 1e-6f && std::fabs(out32[1] - (-2.0f)) < 1e-6f, "MXFP8 dequant matches exact formula");
  }

  // 6) FITQ_T2 / FITQ_T3 CPU AVX2 kSafeFastU8 (P0-13 int16 overflow regression test!)
  {
    const int H = 256, N_CPU = 128;
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> fg(H * N_CPU), fu(H * N_CPU), fd(N_CPU * H), x(H);
    for (float& v : fg) v = nd(rng);
    for (float& v : fu) v = nd(rng);
    for (float& v : fd) v = nd(rng);
    // Construct worst-case uniform high-amplitude vector to maximize `sum(|q_x| * c_max)` in vpmaddubsw!
    for (int i = 0; i < H; ++i) x[i] = (i & 1) ? 4.0f : -4.0f;

    for (uint32_t tp : {static_cast<uint32_t>(vx::GgmlType::FITQ_T2), static_cast<uint32_t>(vx::GgmlType::FITQ_T3)}) {
      const size_t rb_gu = vx::quant::row_bytes(tp, H);
      const size_t rb_dn = vx::quant::row_bytes(tp, N_CPU);
      std::vector<uint8_t> qg(N_CPU * rb_gu), qu(N_CPU * rb_gu), qd(H * rb_dn);
      for (int r = 0; r < N_CPU; ++r) {
        vx::quant::encode_fitq128_host_test(tp, fg.data() + r * H, H, qg.data() + r * rb_gu);
        vx::quant::encode_fitq128_host_test(tp, fu.data() + r * H, H, qu.data() + r * rb_gu);
      }
      for (int r = 0; r < H; ++r) {
        vx::quant::encode_fitq128_host_test(tp, fd.data() + r * N_CPU, N_CPU, qd.data() + r * rb_dn);
      }
      axd::kern::cpu::CpuFfnSlice sl{};
      sl.type = tp;
      sl.n_embd = H;
      sl.n_cpu = N_CPU;
      sl.rb_gu = rb_gu;
      sl.rb_down = rb_dn;
      sl.gate = qg.data();
      sl.up = qu.data();
      sl.down = qd.data();
      std::vector<float> y_fast(H, 0.0f), y_fp32(H, 0.0f);
      axd::kern::cpu::CpuFfnPool pool_fast(2, {}, false);
      axd::kern::cpu::CpuFfnPool pool_fp32(2, {}, true);
      pool_fast.compute_sync(axd::model::ActKind::SwiGLU, sl, x.data(), H, 1, y_fast.data(), H);
      pool_fp32.compute_sync(axd::model::ActKind::SwiGLU, sl, x.data(), H, 1, y_fp32.data(), H);
      double sig = 0.0, err = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = static_cast<double>(y_fast[i]) - y_fp32[i];
        sig += static_cast<double>(y_fp32[i]) * y_fp32[i];
        err += d * d;
      }
      const double rel = std::sqrt(err / std::max(sig, 1e-12));
      AXD_EXPECT(rel < 0.03, "FITQ_T2/T3 AVX2 kSafeFastU8 matches exact FP32 with zero int16 saturation overflow");
    }
  }

  // 7) NVFP4 (with small scale2 = 0.000279) -> dequant_row_scaled -> FITQ re-quantization preserves exact magnitude (no scale2 double-apply!)
  {
    const float scale2 = 0.75f / (6.0f * 448.0f);  // 0.000279017857
    std::vector<float> orig(128, 0.75f);
    for (int i = 0; i < 128; ++i) orig[static_cast<size_t>(i)] = (i & 1) ? 0.75f : -0.75f;
    uint8_t nv_row[72]{};
    vx::quant::nvfp4::encode_block_nvfp4(orig.data(), scale2, nv_row);
    vx::quant::nvfp4::encode_block_nvfp4(orig.data() + 64, scale2, nv_row + 36);
    std::vector<float> dq_nv(128);
    vx::quant::dequant_row_scaled(static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4), nv_row, 128, scale2, dq_nv.data());
    const uint32_t ft4 = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
    std::vector<uint8_t> fitq_row(vx::quant::row_bytes(ft4, 128));
    vx::quant::encode_fitq128_host_test(ft4, dq_nv.data(), 128, fitq_row.data());
    std::vector<float> dq_fitq(128);
    // Re-quantized FITQ tensor has scale2 == 1.0f (must NEVER re-multiply by original NVFP4 scale2!)
    vx::quant::dequant_row_scaled(ft4, fitq_row.data(), 128, 1.0f, dq_fitq.data());
    double mean_abs = 0.0;
    for (float v : dq_fitq) mean_abs += std::fabs(v);
    mean_abs /= 128.0;
    AXD_EXPECT(mean_abs > 0.65 && mean_abs < 0.85,
               "NVFP4 -> FITQ re-quantization preserves true weight scale (~0.75, zero scale2 double-application)");
  }

  // 8) Synthetic Gemma4 reference model + GoldenCpuReference finite logits & tied scale2
  {
    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, /*use_gpu_encoder=*/false);
    AXD_EXPECT(syn.output_head.scale2 == syn.token_embd.scale2, "Synthetic tied output_head preserves token_embd.scale2");
    axd::ref::GoldenCpuReference ref(syn, 32, true);
    std::vector<float> logits(64, 0.0f);
    ref.forward_token(1, logits.data());
    bool all_fin = true;
    for (float v : logits) if (!std::isfinite(v)) all_fin = false;
    AXD_EXPECT(all_fin, "GoldenCpuReference INT8 KV forward_token produces finite logits");
  }

  std::printf(" [PASS] v0.1.1 Quant RNE/NaN, Q8_0, VTQ-QP 6-Tier, MXFP4/8, FITQ AVX2 kSafeFastU8 & GoldenCpuRef\n");
}

void test_v011_tokenizer_and_json_schema_regression() {
  // 1) Tokenizer regressions: find_token_id, o200k emoji + fullwidth digits, long-piece O(N log N) BPE,
  //    StreamDecoder RFC 3629 invalid UTF-8 -> U+FFFD, kTokUnused/kTokUnknown special, GPT-2 <0x00> literal
  {
    axd::tok::VocabConfig vc;
    vc.model = "gpt2";
    vc.tokens = {"<|eos|>", "<|unk|>", "<|unused|>", "<0x00>", "a", "b", "ab", "aa",
                 "\xC4\xA0", "0", "1"};
    vc.types = {axd::tok::kTokControl, axd::tok::kTokUnknown, axd::tok::kTokUnused, axd::tok::kTokNormal,
                1, 1, 1, 1, 1, 1, 1};
    vc.merges = {"a a", "a b"};
    vc.bos_id = -1;
    vc.eos_id = 0;
    vc.add_bos = false;
    axd::tok::Tokenizer tok(vc);
    AXD_EXPECT(tok.find_token_id("<|eos|>") == 0 && tok.find_token_id("missing_tok") == -1,
               "Tokenizer::find_token_id resolves exact token IDs");
    AXD_EXPECT(tok.is_special(0) && tok.is_special(1) && tok.is_special(2) && !tok.is_special(3),
               "kTokControl, kTokUnknown, and kTokUnused are all marked special");
    AXD_EXPECT(tok.token_to_bytes(3) == "<0x00>",
               "GPT-2 normal token '<0x00>' stays literal text instead of decaying to NUL byte");

    // Long piece BPE merge (2000 'a's) completes instantaneously in O(N log N) -> 1000 'aa' tokens!
    const std::string long_a(2000, 'a');
    const auto ids_long = tok.encode(long_a);
    AXD_EXPECT(ids_long.size() == 1000 && ids_long[0] == 7 && ids_long.back() == 7,
               "O(N log N) GPT-2 BPE merges 2000-byte piece cleanly into 1000 pairs");

    // StreamDecoder RFC 3629 invalid byte handling (emits U+FFFD instead of stalling)
    axd::tok::VocabConfig v_bad;
    v_bad.model = "llama";
    v_bad.tokens = {"<eos>", "<0xFF>", "A"};
    v_bad.scores = {0.0f, -1.0f, -1.0f};
    v_bad.types = {3, 6, 1};
    v_bad.bos_id = -1;
    v_bad.eos_id = 0;
    v_bad.add_bos = false;
    axd::tok::Tokenizer t_bad(v_bad);
    axd::tok::StreamDecoder sd(t_bad);
    const std::string s1 = sd.push(1);  // invalid 0xFF byte
    const std::string s2 = sd.push(2);  // valid 'A'
    AXD_EXPECT(s1 == "\xEF\xBF\xBD" && s2 == "A", "StreamDecoder emits U+FFFD for invalid UTF-8 byte without stalling");
  }

  // 2) JSON Schema Grammar v0.1.1 expansions & bug fixes
  static_assert(sizeof(axd::spec::JsonGrammarFrame) == 24, "JsonGrammarFrame packed size == 24");
  axd::tok::VocabConfig gv;
  gv.model = "llama";
  gv.tokens = {"<eos>", "{", "}", "[", "]", "\"", ":", ",", " ", "a", "b", "1", "0", "true", "false", "null"};
  gv.scores.assign(gv.tokens.size(), -1.0f);
  gv.types.assign(gv.tokens.size(), 1);
  gv.types[0] = 3;
  gv.bos_id = -1;
  gv.eos_id = 0;
  gv.add_bos = false;
  axd::tok::Tokenizer gtok(gv);
  auto trie = axd::spec::VocabByteTrie::build(gtok);

  // 2a) 65..128 byte object keys (previously dead-end trapped at 65B!), empty key "", Hangul & escaped keys
  {
    axd::spec::JsonSchemaGrammar g_obj(R"({"type":"object","additionalProperties":{"type":"integer"}})", trie, {0});
    const std::string key70(70, 'k');
    const std::string key128(128, 'm');
    AXD_EXPECT(g_obj.validate_complete_json("{\"" + key70 + "\": 42}"), "70-byte object key accepted (no 65B dead-end trap)");
    AXD_EXPECT(g_obj.validate_complete_json("{\"" + key128 + "\": 7}"), "128-byte object key accepted");
    AXD_EXPECT(g_obj.validate_complete_json("{\"\": 1}"), "Empty object key \"\" accepted when additionalProperties allowed");
    AXD_EXPECT(g_obj.validate_complete_json("{\"\xEC\x84\x9C\xEC\x9A\xB8\": 9}"), "UTF-8 Hangul object key accepted");
    AXD_EXPECT(g_obj.validate_complete_json("{\"a\\\"b\\u0041\": 3}"), "Escaped object key accepted");
    AXD_EXPECT(!g_obj.validate_complete_json("{\"a\\z\": 3}"), "Invalid escape sequence in object key rejected");
    AXD_EXPECT(!g_obj.validate_complete_json("{\"x\": \"not_an_int\"}"), "additionalProperties sub-schema enforces integer type");
  }

  // 2b) const, enum (strings + numeric prefix overlap [1, 10]), nullable type array, anyOf/oneOf, $ref/$defs + recursion
  {
    const char* adv_schema = R"JSON({
      "$defs": {
        "node": {
          "type": "object",
          "properties": {
            "kind": {"const": "leaf"},
            "code": {"enum": [1, 10]},
            "tag": {"enum": ["a", "ab"]},
            "label": {"type": ["string", "null"]},
            "payload": {"anyOf": [{"type": "boolean"}, {"type": "integer"}]},
            "next": {"oneOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}
          },
          "required": ["kind", "code", "tag", "label", "payload"],
          "additionalProperties": false
        }
      },
      "$ref": "#/$defs/node"
    })JSON";
    axd::spec::JsonSchemaGrammar g_adv(adv_schema, trie, {0});
    AXD_EXPECT(g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":{"kind":"leaf","code":10,"tag":"ab","label":"ok","payload":42,"next":null}})"),
               "const, enum ([1,10] & ['a','ab']), nullable type, anyOf/oneOf, and recursive $ref/$defs all validate");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"wrong","code":1,"tag":"a","label":null,"payload":true})"),
               "const rejects mismatched literal");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":2,"tag":"a","label":null,"payload":true})"),
               "enum rejects unlisted value");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":123,"payload":true})"),
               "nullable type:['string','null'] rejects integer");
    // Recursive $ref inside oneOf must retain full object constraints (NEVER decay to Kind::Any!)
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":42})"),
               "recursive $ref in oneOf rejects invalid scalar (42)");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":{}})"),
               "recursive $ref in oneOf rejects empty object missing required fields");

    // Ambiguous oneOf with 2 object branches sharing '{' must fail compile cleanly instead of weakening to any_obj!
    bool threw_ambig = false;
    try {
      axd::spec::JsonSchemaGrammar g_ambig(
          R"({"oneOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"b":{"type":"string"}},"required":["b"]}]})",
          trie, {0});
    } catch (const std::exception&) {
      threw_ambig = true;
    }
    AXD_EXPECT(threw_ambig, "Ambiguous multi-object oneOf throws cleanly at compile time instead of accepting {}");

    // Overlapping oneOf exclusivity checks (number+integer, overlapping enums, duplicate $ref):
    bool threw_oneof_num = false;
    try {
      axd::spec::JsonSchemaGrammar g_num(R"({"oneOf":[{"type":"number"},{"type":"integer"}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_num = true;
    }
    AXD_EXPECT(threw_oneof_num, "oneOf [number, integer] throws cleanly to preserve mutual exclusivity");

    bool threw_oneof_enum = false;
    try {
      axd::spec::JsonSchemaGrammar g_en(R"({"oneOf":[{"enum":["A","B"]},{"enum":["B","C"]}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_enum = true;
    }
    AXD_EXPECT(threw_oneof_enum, "oneOf with overlapping enum value 'B' throws cleanly");

    bool threw_oneof_dup_ref = false;
    try {
      axd::spec::JsonSchemaGrammar g_dr(R"({"$defs":{"s":{"type":"string"}},"oneOf":[{"$ref":"#/$defs/s"},{"$ref":"#/$defs/s"}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_dup_ref = true;
    }
    AXD_EXPECT(threw_oneof_dup_ref, "oneOf with duplicate $ref branch throws cleanly");

    // Combining oneOf and anyOf in the same schema node must throw cleanly even alongside $ref / const / enum:
    for (const char* bad_both : {
             R"({"oneOf":[{"type":"integer"},{"type":"string"}],"anyOf":[{"type":"integer"},{"const":"auto"}]})",
             R"({"enum":[0,1,"auto","manual"],"oneOf":[{"type":"integer"},{"type":"string"}],"anyOf":[{"type":"integer"},{"const":"auto"}]})",
             R"({"const":"auto","oneOf":[{"type":"integer"},{"type":"string"}],"anyOf":[{"type":"integer"},{"const":"auto"}]})",
             R"({"$defs":{"s":{"type":"string"}},"$ref":"#/$defs/s","oneOf":[{"type":"integer"},{"type":"string"}],"anyOf":[{"type":"integer"},{"const":"auto"}]})",
         }) {
      bool threw_oneof_anyof = false;
      try {
        axd::spec::JsonSchemaGrammar g_both(bad_both, trie, {0});
      } catch (const std::exception&) {
        threw_oneof_anyof = true;
      }
      AXD_EXPECT(threw_oneof_anyof, "Combining oneOf and anyOf in one schema node throws cleanly before $ref/const/enum");
    }

    // Whereas disjunctive anyOf [number, integer] remains valid and accepts both integer and float:
    axd::spec::JsonSchemaGrammar g_any_num(R"({"anyOf":[{"type":"number"},{"type":"integer"}]})", trie, {0});
    AXD_EXPECT(g_any_num.validate_complete_json("1") && g_any_num.validate_complete_json("1.5"),
               "anyOf [number, integer] compiles and accepts both 1 and 1.5");
  }

  // 3) JsonValue::parse ERANGE overflow rejection & unpaired surrogate -> U+FFFD
  {
    bool threw_erange = false;
    try {
      (void)axd::server::JsonValue::parse("1e400");
    } catch (const std::exception&) {
      threw_erange = true;
    }
    AXD_EXPECT(threw_erange, "JsonValue::parse rejects out-of-range float literal (1e400)");
    const auto surr = axd::server::JsonValue::parse(R"("\uD800")");
    AXD_EXPECT(surr.is_string() && surr.as_string() == "\xEF\xBF\xBD",
               "JsonValue::parse converts unpaired UTF-16 surrogate to U+FFFD");
    const auto pair = axd::server::JsonValue::parse(R"("\uD83D\uDE00")");
    AXD_EXPECT(pair.is_string() && pair.as_string() == "\xF0\x9F\x98\x80",
               "JsonValue::parse decodes valid UTF-16 surrogate pair to 4-byte UTF-8");
  }

  std::printf(" [PASS] v0.1.1 Tokenizer (O(N log N) BPE/RFC3629), Advanced JSON Schema ($ref/enum/anyOf/128B key) & JsonValue\n");
}

void test_v011_platform_utf8_and_mapped_file() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path();
  const std::string ko_name = "bxd_test_" + std::to_string(vx::platform::now_ns()) + "_\xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8.bin";
  const fs::path ko_path = tmp_dir / vx::platform::utf8_path(ko_name);
  const std::string rt_utf8 = vx::platform::path_to_utf8(ko_path);
  AXD_EXPECT(rt_utf8.find(ko_name) != std::string::npos, "utf8_path / path_to_utf8 roundtrips Korean UTF-8 cleanly");

  {
    std::ofstream ofs(ko_path, std::ios::binary | std::ios::trunc);
    const char payload[32] = "BlackwellXceed-Dense-UTF8-Test!";
    ofs.write(payload, sizeof(payload));
  }
  {
    vx::platform::MappedFile mf(ko_path);
    AXD_EXPECT(mf.size() == 32 && mf.data() != nullptr, "MappedFile opens Korean UTF-8 path cleanly");
    // Tiny file (< 4096 bytes): must NOT underflow inside advise_willneed!
    mf.advise_willneed(0, 16);
    mf.advise_willneed(16, 16);
    mf.advise_willneed(100, 16);  // out-of-range offset safely ignored
  }
  std::error_code ec;
  fs::remove(ko_path, ec);

  // Environment variable UTF-8 roundtrip
  const std::string env_val = "v0.1.1_\xEC\x84\x9C\xEC\x9A\xB8";
  AXD_EXPECT(vx::platform::set_env_utf8("BXD_TEST_UTF8_VAR", env_val), "set_env_utf8 succeeds");
  const auto got = vx::platform::env_utf8("BXD_TEST_UTF8_VAR");
  AXD_EXPECT(got.has_value() && *got == env_val, "env_utf8 roundtrips Korean UTF-8 value");

  std::printf(" [PASS] v0.1.1 Platform UTF-8 Paths, MappedFile tiny-file advise_willneed & env_utf8\n");
}

void test_dense_multimodel_rope_and_presets() {
  const auto g12 = axd::model::make_preset_spec("gemma4-12b");
  AXD_EXPECT(g12.ctx_train == 262144, "gemma4-12b preset ctx_train == 262144");
  AXD_EXPECT(g12.layers.size() == 48 && g12.layers[0].n_head_kv == 8 && g12.layers[5].n_head_kv == 1,
             "gemma4-12b preset uses 8 SWA KV heads and 1 Global KV head");

  const auto l70 = axd::model::make_preset_spec("llama3-70b");
  AXD_EXPECT(l70.layers.size() == 80 && std::fabs(l70.layers[0].rope_llama3_factor - 8.0f) < 1e-6f &&
                 l70.layers[0].rope_llama3_orig_ctx == 8192,
             "llama3-70b preset configures Llama-3 smoothstep RoPE scaling");

  auto syn_unscaled = axd::ref::make_synthetic_gemma4_fitq(
      2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, /*use_gpu_encoder=*/false);
  for (auto& ls : syn_unscaled.spec.layers) {
    ls.rope_base = 500000.0f;
    ls.rope_proportional = false;
    ls.rope_dim = ls.head_dim;
    ls.rope_llama3_factor = 1.0f;
  }
  auto syn_scaled = syn_unscaled;
  for (auto& ls : syn_scaled.spec.layers) {
    ls.rope_llama3_factor = 8.0f;
    ls.rope_llama3_low_freq = 1.0f;
    ls.rope_llama3_high_freq = 4.0f;
    ls.rope_llama3_orig_ctx = 8192;
  }
  axd::ref::GoldenCpuReference ref_unscaled(syn_unscaled, 32, false);
  axd::ref::GoldenCpuReference ref_scaled(syn_scaled, 32, false);
  std::vector<float> lg_u(64, 0.0f), lg_s(64, 0.0f);
  for (int32_t tok : {1, 7, 13, 21}) {
    ref_unscaled.forward_token(tok, lg_u.data());
    ref_scaled.forward_token(tok, lg_s.data());
  }
  float max_diff = 0.0f;
  for (int i = 0; i < 64; ++i) {
    AXD_EXPECT(std::isfinite(lg_s[static_cast<size_t>(i)]), "Llama-3 RoPE scaled logits are finite");
    max_diff = std::max(max_diff, std::fabs(lg_u[static_cast<size_t>(i)] - lg_s[static_cast<size_t>(i)]));
  }
  AXD_EXPECT(max_diff > 1e-4f, "Llama-3 smoothstep RoPE scaling alters attention logits vs unscaled RoPE");

  axd::server::ChatMessage um;
  um.role = "user";
  um.content = "Hello";
  const std::string q_nothink = axd::server::format_chat_messages(axd::model::Family::Qwen, {um}, false);
  const std::string q_think = axd::server::format_chat_messages(axd::model::Family::Qwen, {um}, true);
  AXD_EXPECT(q_nothink.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
             "Qwen3 non-thinking template emits empty <think> block");
  AXD_EXPECT(q_think.ends_with("<|im_start|>assistant\n"),
             "Qwen3 thinking template ends with <|im_start|>assistant\\n");
  const std::string l_fmt = axd::server::format_chat_messages(axd::model::Family::Llama, {um}, false);
  AXD_EXPECT(l_fmt.find("<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n") != std::string::npos,
             "Llama-3.3 chat template matches official header/eot_id format");

  std::printf(" [PASS] Multi-Model Dense Presets (Gemma4-12B, Llama-3.3-70B), Llama-3 RoPE Scaling & Qwen3/Llama3 Chat Templates\n");
}

void write_u32_le(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64_le(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32_le(std::ofstream& f, float v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_gguf_str(std::ofstream& f, std::string_view s) {
  write_u64_le(f, static_cast<uint64_t>(s.size()));
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void write_kv_str(std::ofstream& f, std::string_view k, std::string_view v) {
  write_gguf_str(f, k);
  write_u32_le(f, 8u);  // GGUF_TYPE_STRING
  write_gguf_str(f, v);
}
void write_kv_u32(std::ofstream& f, std::string_view k, uint32_t v) {
  write_gguf_str(f, k);
  write_u32_le(f, 4u);  // GGUF_TYPE_UINT32
  write_u32_le(f, v);
}
void write_kv_f32(std::ofstream& f, std::string_view k, float v) {
  write_gguf_str(f, k);
  write_u32_le(f, 6u);  // GGUF_TYPE_FLOAT32
  write_f32_le(f, v);
}
void write_kv_bool_arr(std::ofstream& f, std::string_view k, const std::vector<bool>& arr) {
  write_gguf_str(f, k);
  write_u32_le(f, 9u);  // GGUF_TYPE_ARRAY
  write_u32_le(f, 7u);  // GGUF_TYPE_BOOL
  write_u64_le(f, static_cast<uint64_t>(arr.size()));
  for (bool b : arr) f.put(b ? '\x01' : '\x00');
}

void test_v020_ggml_all_formats_spark_dense_and_tags() {
  // 1) Exhaustive CPU dequant_row / row_bytes / can_dequant_type across ALL 28 standard GGML formats
  {
    const uint32_t all_std_types[] = {
        static_cast<uint32_t>(vx::GgmlType::F32),
        static_cast<uint32_t>(vx::GgmlType::F16),
        static_cast<uint32_t>(vx::GgmlType::BF16),
        static_cast<uint32_t>(vx::GgmlType::Q4_0),
        static_cast<uint32_t>(vx::GgmlType::Q4_1),
        static_cast<uint32_t>(vx::GgmlType::Q5_0),
        static_cast<uint32_t>(vx::GgmlType::Q5_1),
        static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_1),
        static_cast<uint32_t>(vx::GgmlType::Q1_0),
        static_cast<uint32_t>(vx::GgmlType::Q2_0),
        static_cast<uint32_t>(vx::GgmlType::Q2_K),
        static_cast<uint32_t>(vx::GgmlType::Q3_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q5_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::Q8_K),
        static_cast<uint32_t>(vx::GgmlType::IQ1_S),
        static_cast<uint32_t>(vx::GgmlType::IQ1_M),
        static_cast<uint32_t>(vx::GgmlType::IQ2_XXS),
        static_cast<uint32_t>(vx::GgmlType::IQ2_XS),
        static_cast<uint32_t>(vx::GgmlType::IQ2_S),
        static_cast<uint32_t>(vx::GgmlType::IQ3_XXS),
        static_cast<uint32_t>(vx::GgmlType::IQ3_S),
        static_cast<uint32_t>(vx::GgmlType::IQ4_NL),
        static_cast<uint32_t>(vx::GgmlType::IQ4_XS),
        static_cast<uint32_t>(vx::GgmlType::TQ1_0),
        static_cast<uint32_t>(vx::GgmlType::TQ2_0),
    };
    const int K = 256;
    std::vector<float> out(K);
    for (uint32_t tp : all_std_types) {
      AXD_EXPECT(vx::quant::can_dequant_type(tp), "can_dequant_type returns true for all 28 standard GGML types");
      const size_t rb = vx::quant::row_bytes(tp, K);
      AXD_EXPECT(rb > 0, "row_bytes(tp, 256) > 0 for all 28 standard GGML types");
      // Fill with 0x38 repeating pattern (valid finite FP16/BF16/FP32 values & safe non-NaN scales)
      std::vector<uint8_t> raw(rb, 0x38u);
      vx::quant::dequant_row(tp, raw.data(), K, out.data());
      bool all_fin = true;
      for (float v : out) {
        if (!std::isfinite(v)) all_fin = false;
      }
      AXD_EXPECT(all_fin, "dequant_row produces 100% finite outputs across all 28 standard GGML types");
    }

    // Analytical block spot-checks (BF16, Q4_1, Q5_0, Q5_1, Q8_1, Q4_K, Q6_K, IQ4_NL, TQ2_0):
    {
      uint16_t bf[2] = {0x3F80u, 0xC000u};
      float bf_out[2]{};
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::BF16),
                             reinterpret_cast<const uint8_t*>(bf), 2, bf_out);
      AXD_EXPECT(std::fabs(bf_out[0] - 1.0f) < 1e-6f && std::fabs(bf_out[1] - (-2.0f)) < 1e-6f, "BF16 exact dequant");

      uint8_t q41[20]{};
      q41[0] = 0x00u; q41[1] = 0x38u;  // d = 0.5
      q41[2] = 0x00u; q41[3] = 0x3Cu;  // m = 1.0
      q41[4] = 0x21u;                  // lo=1 -> 1.5, hi=2 -> 2.0
      float o32[32]{};
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q4_1), q41, 32, o32);
      AXD_EXPECT(std::fabs(o32[0] - 1.5f) < 1e-6f && std::fabs(o32[16] - 2.0f) < 1e-6f, "Q4_1 exact dequant");

      uint8_t q50[22]{};
      q50[0] = 0x00u; q50[1] = 0x38u;  // d = 0.5
      q50[2] = 0x01u; q50[4] = 0x01u;  // qh = 0x00010001 (bit 0 and bit 16 set)
      q50[6] = 0x21u;                  // lo=1|16=17->+1 (+0.5), hi=2|16=18->+2 (+1.0)
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q5_0), q50, 32, o32);
      AXD_EXPECT(std::fabs(o32[0] - 0.5f) < 1e-6f && std::fabs(o32[16] - 1.0f) < 1e-6f, "Q5_0 exact dequant");

      uint8_t q51[24]{};
      q51[0] = 0x00u; q51[1] = 0x38u;  // d = 0.5
      q51[2] = 0x00u; q51[3] = 0x3Cu;  // m = 1.0
      q51[4] = 0x01u; q51[6] = 0x01u;  // qh = 0x00010001
      q51[8] = 0x21u;                  // lo=17->9.5, hi=18->10.0
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q5_1), q51, 32, o32);
      AXD_EXPECT(std::fabs(o32[0] - 9.5f) < 1e-6f && std::fabs(o32[16] - 10.0f) < 1e-6f, "Q5_1 exact dequant");

      uint8_t q81[36]{};
      q81[0] = 0x00u; q81[1] = 0x34u;  // d = 0.25
      q81[4] = static_cast<uint8_t>(int8_t{4});
      q81[5] = static_cast<uint8_t>(int8_t{-8});
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q8_1), q81, 32, o32);
      AXD_EXPECT(std::fabs(o32[0] - 1.0f) < 1e-6f && std::fabs(o32[1] - (-2.0f)) < 1e-6f, "Q8_1 exact dequant");

      uint8_t q4k[144]{};
      q4k[0] = 0x00u; q4k[1] = 0x38u;  // d = 0.5
      q4k[2] = 0x00u; q4k[3] = 0x34u;  // dmin = 0.25
      q4k[4] = 1u;                     // sc0 = 1
      q4k[8] = 2u;                     // m0 = 2
      q4k[16] = 0x32u;                 // lo=2 -> 0.5*1*2 - 0.25*2 = 0.5
      float o256[256]{};
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q4_K), q4k, 256, o256);
      AXD_EXPECT(std::fabs(o256[0] - 0.5f) < 1e-6f, "Q4_K exact dequant");

      uint8_t q6k[210]{};
      q6k[0] = 0x01u;                  // ql[0] lo = 1
      q6k[192] = 2u;                   // scales[0] = 2
      q6k[208] = 0x00u; q6k[209] = 0x38u;  // d = 0.5
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q6_K), q6k, 256, o256);
      AXD_EXPECT(std::fabs(o256[0] - (-31.0f)) < 1e-6f, "Q6_K exact dequant");

      uint8_t iq4nl[18]{};
      iq4nl[0] = 0x00u; iq4nl[1] = 0x38u;  // d = 0.5
      iq4nl[2] = 0x87u;                    // lo=7 (kvalues_iq4nl[7]=-10 -> -5.0), hi=8 (kvalues_iq4nl[8]=+1 -> +0.5)
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::IQ4_NL), iq4nl, 32, o32);
      AXD_EXPECT(std::fabs(o32[0] - (-5.0f)) < 1e-6f && std::fabs(o32[16] - 0.5f) < 1e-6f, "IQ4_NL exact dequant");

      uint8_t tq2[66]{};
      tq2[0] = 0x24u;  // bits: 00 (-1), 01 (0), 10 (+1), 00 (-1) -> indices 0, 32, 64, 96
      tq2[64] = 0x00u; tq2[65] = 0x38u;  // d = 0.5
      vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::TQ2_0), tq2, 256, o256);
      AXD_EXPECT(std::fabs(o256[0] - (-0.5f)) < 1e-6f && std::fabs(o256[32] - 0.0f) < 1e-6f &&
                     std::fabs(o256[64] - 0.5f) < 1e-6f,
                 "TQ2_0 exact dequant");
    }
  }

  // 2) DGX Spark (`sm_121a` GB10 128 GB Unified Memory) preset & planner verification
  {
    const auto spark = axd::plan::make_preset_card("dgx-spark-128g");
    const auto spark_alias = axd::plan::make_preset_card("gb10");
    AXD_EXPECT(spark.cc_major == 12 && spark.cc_minor == 1 && spark.is_unified &&
                   spark.vram_total_bytes == 128ull * 1024 * 1024 * 1024 &&
                   spark_alias.is_unified,
               "DGX Spark GB10 sm_121a unified-memory preset configured correctly");

    const auto l70_q4k = axd::model::make_preset_spec(
        "llama3-70b",
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K));
    axd::plan::PlanOptions po;
    po.max_context = 32768;
    po.spec_window_m = 1;
    po.drafter_vram_bytes = 0;
    const auto sp_spark = axd::plan::build_split_plan(l70_q4k, spark, po);
    AXD_EXPECT(sp_spark.usable_vram_budget == spark.vram_free_bytes - (2048ull * 1024 * 1024),
               "DGX Spark unified memory reserves 2 GiB OS headroom");
    AXD_EXPECT(sp_spark.host_pinned_dma_bytes == 0 && sp_spark.host_avx2_ram_bytes == 0 &&
                   sp_spark.layers[0].ffn_unit_neurons == 256,
               "Llama-3.3-70B Q4_K + 32K KV fits 100% resident on DGX Spark 128GB with 256-elem K-quant alignment");

    // Non-128-multiple n_ff (e.g. 2752 = 43*64) on Q8_0 (block_elems=32) succeeds with unit=64!
    auto q8_non128 = axd::model::make_preset_spec(
        "qwen3-32b",
        static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_0));
    for (auto& ls : q8_non128.layers) ls.n_ff = 2752;
    const auto sp_non128 = axd::plan::build_split_plan(q8_non128, spark, po);
    AXD_EXPECT(sp_non128.layers[0].ffn_unit_neurons == 64 &&
                   sp_non128.layers[0].vram_neurons() == 2752,
               "Planner handles non-128-multiple n_ff (2752) cleanly with 64-neuron slicing");
  }

  // 3) Heterogeneous mixed-quant (`Q4_K`/`Q6_K`/`IQ4_XS`/`Q8_0`/`BF16`) + non-32 head_dim=80 + Linear & YaRN RoPE
  {
    const auto syn_none = axd::ref::make_synthetic_heterogeneous_dense(
        2, 256, 512, 64, 80, axd::model::RopeScalingType::None);
    const auto syn_lin = axd::ref::make_synthetic_heterogeneous_dense(
        2, 256, 512, 64, 80, axd::model::RopeScalingType::Linear);
    const auto syn_yarn = axd::ref::make_synthetic_heterogeneous_dense(
        2, 256, 512, 64, 80, axd::model::RopeScalingType::Yarn);
    AXD_EXPECT(syn_none.spec.layers[0].wq_type != syn_none.spec.layers[0].wv_type &&
                   syn_none.spec.layers[0].head_dim == 80,
               "Synthetic heterogeneous model exercises mixed per-tensor GGML types & head_dim=80");
    axd::ref::GoldenCpuReference r_none(syn_none, 32, false);
    axd::ref::GoldenCpuReference r_lin(syn_lin, 32, false);
    axd::ref::GoldenCpuReference r_yarn(syn_yarn, 32, false);
    std::vector<float> ln(64), ll(64), ly(64);
    for (int32_t tk : {1, 5, 19, 31}) {
      r_none.forward_token(tk, ln.data());
      r_lin.forward_token(tk, ll.data());
      r_yarn.forward_token(tk, ly.data());
    }
    float d_lin = 0.0f, d_yarn = 0.0f;
    bool all_fin = true;
    for (int i = 0; i < 64; ++i) {
      if (!std::isfinite(ln[i]) || !std::isfinite(ll[i]) || !std::isfinite(ly[i])) all_fin = false;
      d_lin = std::max(d_lin, std::fabs(ln[i] - ll[i]));
      d_yarn = std::max(d_yarn, std::fabs(ln[i] - ly[i]));
    }
    AXD_EXPECT(all_fin && d_lin > 1e-4f && d_yarn > 1e-4f,
               "Heterogeneous GoldenCpuReference produces finite logits and distinct Linear/YaRN RoPE outputs");
  }

  // 4) Phi-3 / Phi-4 fused `attn_qkv.weight` + fused `ffn_up.weight` real GGUF binding & zero-copy slicing
  {
    namespace fs = std::filesystem;
    const fs::path gpath = fs::temp_directory_path() /
                           vx::platform::utf8_path("bxd_phi3_fused_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, FF = 128, V = 32;
    struct TDef { std::string name; std::vector<uint64_t> dims; uint32_t type; std::vector<uint8_t> data; uint64_t off = 0; };
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    auto make_f32_tensor = [&](std::string name, std::vector<uint64_t> dims, float fill = 0.0f, bool is_norm = false) {
      TDef td;
      td.name = std::move(name);
      td.dims = std::move(dims);
      td.type = static_cast<uint32_t>(vx::GgmlType::F32);
      size_t ne = 1;
      for (uint64_t d : td.dims) ne *= static_cast<size_t>(d);
      td.data.resize(ne * 4);
      auto* fp = reinterpret_cast<float*>(td.data.data());
      for (size_t i = 0; i < ne; ++i) fp[i] = is_norm ? fill : nd(rng);
      return td;
    };
    std::vector<TDef> tensors;
    tensors.push_back(make_f32_tensor("token_embd.weight", {H, V}));
    tensors.push_back(make_f32_tensor("output_norm.weight", {H}, 1.0f, true));
    tensors.push_back(make_f32_tensor("output.weight", {H, V}));
    tensors.push_back(make_f32_tensor("blk.0.attn_norm.weight", {H}, 1.0f, true));
    tensors.push_back(make_f32_tensor("blk.0.attn_qkv.weight", {H, 3 * H}));
    tensors.push_back(make_f32_tensor("blk.0.attn_output.weight", {H, H}));
    tensors.push_back(make_f32_tensor("blk.0.ffn_norm.weight", {H}, 1.0f, true));
    tensors.push_back(make_f32_tensor("blk.0.ffn_up.weight", {H, 2 * FF}));
    tensors.push_back(make_f32_tensor("blk.0.ffn_down.weight", {FF, H}));
    uint64_t cur_off = 0;
    for (auto& td : tensors) {
      cur_off = (cur_off + 31ull) & ~31ull;
      td.off = cur_off;
      cur_off += td.data.size();
    }
    {
      std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le(ofs, 3u);
      write_u64_le(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le(ofs, 8u);
      write_kv_str(ofs, "general.architecture", "phi3");
      write_kv_u32(ofs, "phi3.block_count", 1u);
      write_kv_u32(ofs, "phi3.embedding_length", H);
      write_kv_u32(ofs, "phi3.feed_forward_length", FF);
      write_kv_u32(ofs, "phi3.attention.head_count", 2u);
      write_kv_u32(ofs, "phi3.attention.head_count_kv", 2u);
      write_kv_u32(ofs, "phi3.context_length", 4096u);
      write_kv_f32(ofs, "phi3.attention.layer_norm_rms_epsilon", 1e-5f);
      for (const auto& td : tensors) {
        write_gguf_str(ofs, td.name);
        write_u32_le(ofs, static_cast<uint32_t>(td.dims.size()));
        for (uint64_t d : td.dims) write_u64_le(ofs, d);
        write_u32_le(ofs, td.type);
        write_u64_le(ofs, td.off);
      }
      const auto pos = static_cast<uint64_t>(ofs.tellp());
      const uint64_t pad = ((pos + 31ull) & ~31ull) - pos;
      for (uint64_t p = 0; p < pad; ++p) ofs.put('\0');
      uint64_t written = 0;
      for (const auto& td : tensors) {
        while (written < td.off) { ofs.put('\0'); ++written; }
        ofs.write(reinterpret_cast<const char*>(td.data.data()), static_cast<std::streamsize>(td.data.size()));
        written += td.data.size();
      }
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(gpath));
      const auto bm = axd::model::bind_dense_gguf(mf);
      const auto& spec = bm.spec;
      AXD_EXPECT(spec.family == axd::model::Family::Phi && spec.n_layer == 1 &&
                     bm.layers[0].wqkv != nullptr && bm.layers[0].fused_ffn_gate_up,
                 "Phi-3/4 GGUF binds fused attn_qkv.weight and fused ffn_up.weight");
      const auto raw = axd::ref::load_raw_weights_from_gguf(mf, bm);
      AXD_EXPECT(raw.layers[0].wq.nrows == static_cast<int>(H) &&
                     raw.layers[0].wk.nrows == static_cast<int>(H) &&
                     raw.layers[0].wv.nrows == static_cast<int>(H) &&
                     raw.layers[0].ffn_gate.nrows == static_cast<int>(FF) &&
                     raw.layers[0].ffn_up.nrows == static_cast<int>(FF),
                 "Zero-copy slicing splits Phi-3/4 fused QKV and fused Gate/Up rows accurately");
      axd::ref::GoldenCpuReference phi_ref(raw, 16, false);
      std::vector<float> logits(V);
      phi_ref.forward_token(1, logits.data());
      bool ok_fin = true;
      for (float v : logits) if (!std::isfinite(v)) ok_fin = false;
      AXD_EXPECT(ok_fin, "Phi-3/4 fused-weight GoldenCpuReference forward pass produces finite logits");
    }
    std::error_code ec;
    fs::remove(gpath, ec);
  }

  // 5) Mistral/Phi/Qwen-tools chat templates & 1-char-split TagOutputStreamParser (`<think>`, `<thought>`, `<tool_call>`)
  {
    auto mk = [](std::string r, std::string c) {
      axd::server::ChatMessage m;
      m.role = std::move(r);
      m.content = std::move(c);
      return m;
    };
    const std::string mis1 = axd::server::format_chat_messages(axd::model::Family::Mistral, {mk("user", "Hi")}, false);
    const std::string mis2 = axd::server::format_chat_messages(
        axd::model::Family::Mistral, {mk("user", "Hi"), mk("assistant", "Hello!"), mk("user", "Next")}, false);
    AXD_EXPECT(mis1 == "[INST] Hi [/INST]" && mis2.starts_with(mis1 + "Hello!</s>"),
               "Mistral [INST] template preserves exact multi-turn KV prefix");

    const std::string phi1 = axd::server::format_chat_messages(axd::model::Family::Phi, {mk("user", "Hi")}, false);
    const std::string phi2 = axd::server::format_chat_messages(
        axd::model::Family::Phi, {mk("user", "Hi"), mk("assistant", "Hello!"), mk("user", "Next")}, false);
    AXD_EXPECT(phi1 == "<|user|>\nHi<|end|>\n<|assistant|>\n" && phi2.starts_with(phi1 + "Hello!<|end|>\n"),
               "Phi-3/4 template preserves exact multi-turn KV prefix");

    axd::server::ToolDef wt;
    wt.name = "get_weather";
    wt.description = "Get weather";
    wt.parameters = axd::server::JsonValue::parse(R"({"type":"object","properties":{"city":{"type":"string"}}})");
    axd::server::ToolDef tt;
    tt.name = "get_time";
    tt.description = "Get time";
    tt.parameters = axd::server::JsonValue::parse(R"({"type":"object","properties":{"tz":{"type":"string"}}})");

    axd::server::ChatFormatOptions topts;
    topts.tools = {wt, tt};
    topts.tool_choice = axd::server::ToolChoiceMode::Auto;
    const std::string q_tool_p = axd::server::format_chat_messages(axd::model::Family::Qwen, {mk("user", "Weather?")}, topts);
    AXD_EXPECT(q_tool_p.find("<tools>") != std::string::npos && q_tool_p.find("get_weather") != std::string::npos &&
                   q_tool_p.find("<tool_call>") != std::string::npos,
               "Qwen/Hermes tool prompt injects <tools> and <tool_call> declarations");

    // Stream 1 byte at a time through TagOutputStreamParser (`<think>` + 2 `<tool_call>`s + zero leaks!)
    const std::string stream_in =
        "<think>\nPlan: check Seoul weather and time.\n</think>\n\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Seoul\"}}\n</tool_call>\n"
        "<tool_call>\n{\"name\": \"get_time\", \"arguments\": \"{\\\"tz\\\": \\\"Asia/Seoul\\\"}\"}\n</tool_call>\n";
    axd::server::TagOutputStreamParser tp(true, false, {wt, tt}, true, axd::server::ToolChoiceMode::Auto, "", true);
    std::string r_acc, c_acc;
    std::vector<axd::server::ToolCall> tc_acc;
    for (size_t i = 0; i < stream_in.size(); ++i) {
      axd::server::MuseParsedChunk ch;
      tp.push_text(std::string_view(stream_in).substr(i, 1), ch);
      r_acc += ch.reasoning_delta;
      c_acc += ch.content_delta;
      tc_acc.insert(tc_acc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    tp.finish(fin);
    r_acc += fin.reasoning_delta;
    c_acc += fin.content_delta;
    tc_acc.insert(tc_acc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(r_acc.find("Plan: check Seoul weather") != std::string::npos &&
                   c_acc.empty() &&
                   tc_acc.size() == 2 && tc_acc[0].name == "get_weather" && tc_acc[1].name == "get_time",
               "1-byte-chunked TagOutputStreamParser separates <think> and parses parallel <tool_call>s with 0% leak");

    // Named tool_choice + parallel=false + <thought> + truncated <tool_call> discard
    axd::server::TagOutputStreamParser tp_named(
        true, false, {wt, tt}, true, axd::server::ToolChoiceMode::Named, "get_weather", false);
    std::string rn, cn;
    std::vector<axd::server::ToolCall> tcn;
    const std::string s2 =
        "<thought>Private</thought>\nAnswer"
        "<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>"
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Busan\"}}</tool_call>"
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Trunc";
    for (size_t i = 0; i < s2.size(); i += 3) {
      axd::server::MuseParsedChunk ch;
      tp_named.push_text(std::string_view(s2).substr(i, std::min<size_t>(3, s2.size() - i)), ch);
      rn += ch.reasoning_delta;
      cn += ch.content_delta;
      tcn.insert(tcn.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin2;
    tp_named.finish(fin2);
    rn += fin2.reasoning_delta;
    cn += fin2.content_delta;
    tcn.insert(tcn.end(), fin2.tool_calls.begin(), fin2.tool_calls.end());
    AXD_EXPECT(rn == "Private" && cn == "Answer" && tcn.size() == 1 && tcn[0].name == "get_weather",
               "TagOutputStreamParser enforces Named tool_choice, <thought>, and discards truncated <tool_call>");
  }

  std::printf(" [PASS] v0.2.0 All-28 GGML Codecs, DGX Spark sm_121a, Heterogeneous Dense, Phi Fused GGUF & TagOutputStreamParser\n");
}

void test_v020_pr3_p1_regressions() {
  namespace fs = std::filesystem;
  struct TDef {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    std::vector<uint8_t> data;
    uint64_t off = 0;
  };
  auto make_f32 = [](std::string name, std::vector<uint64_t> dims, std::mt19937& rng,
                     bool fill_const = false, float fill_val = 1.0f) {
    TDef td;
    td.name = std::move(name);
    td.dims = std::move(dims);
    td.type = static_cast<uint32_t>(vx::GgmlType::F32);
    size_t ne = 1;
    for (uint64_t d : td.dims) ne *= static_cast<size_t>(d);
    td.data.resize(ne * 4);
    auto* fp = reinterpret_cast<float*>(td.data.data());
    std::normal_distribution<float> nd(0.0f, 0.08f);
    for (size_t i = 0; i < ne; ++i) fp[i] = fill_const ? fill_val : nd(rng);
    return td;
  };
  auto finish_gguf = [](std::ofstream& ofs, std::vector<TDef>& tensors) {
    uint64_t cur_off = 0;
    for (auto& td : tensors) {
      cur_off = (cur_off + 31ull) & ~31ull;
      td.off = cur_off;
      cur_off += td.data.size();
    }
    for (const auto& td : tensors) {
      write_gguf_str(ofs, td.name);
      write_u32_le(ofs, static_cast<uint32_t>(td.dims.size()));
      for (uint64_t d : td.dims) write_u64_le(ofs, d);
      write_u32_le(ofs, td.type);
      write_u64_le(ofs, td.off);
    }
    const auto pos = static_cast<uint64_t>(ofs.tellp());
    const uint64_t pad = ((pos + 31ull) & ~31ull) - pos;
    for (uint64_t p = 0; p < pad; ++p) ofs.put('\0');
    uint64_t written = 0;
    for (const auto& td : tensors) {
      while (written < td.off) { ofs.put('\0'); ++written; }
      ofs.write(reinterpret_cast<const char*>(td.data.data()), static_cast<std::streamsize>(td.data.size()));
      written += td.data.size();
    }
  };

  // P1 #1: Standard Llama 3.1/3.2/3.3 GGUF `rope_freqs.weight` binding & GoldenCpuReference application
  {
    const fs::path gpath = fs::temp_directory_path() /
                           vx::platform::utf8_path("bxd_rope_freqs_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, FF = 128, V = 32;
    std::mt19937 rng(31337);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    tensors.push_back(make_f32("output.weight", {H, V}, rng));
    tensors.push_back(make_f32("rope_freqs.weight", {16}, rng, true, 8.0f));
    tensors.push_back(make_f32("blk.0.attn_norm.weight", {H}, rng, true, 1.0f));
    tensors.push_back(make_f32("blk.0.attn_q.weight", {H, H}, rng));
    tensors.push_back(make_f32("blk.0.attn_k.weight", {H, H}, rng));
    tensors.push_back(make_f32("blk.0.attn_v.weight", {H, H}, rng));
    tensors.push_back(make_f32("blk.0.attn_output.weight", {H, H}, rng));
    tensors.push_back(make_f32("blk.0.ffn_norm.weight", {H}, rng, true, 1.0f));
    tensors.push_back(make_f32("blk.0.ffn_gate.weight", {H, FF}, rng));
    tensors.push_back(make_f32("blk.0.ffn_up.weight", {H, FF}, rng));
    tensors.push_back(make_f32("blk.0.ffn_down.weight", {FF, H}, rng));
    {
      std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le(ofs, 3u);
      write_u64_le(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le(ofs, 9u);
      write_kv_str(ofs, "general.architecture", "llama");
      write_kv_u32(ofs, "llama.block_count", 1u);
      write_kv_u32(ofs, "llama.embedding_length", H);
      write_kv_u32(ofs, "llama.feed_forward_length", FF);
      write_kv_u32(ofs, "llama.attention.head_count", 2u);
      write_kv_u32(ofs, "llama.attention.head_count_kv", 2u);
      write_kv_u32(ofs, "llama.context_length", 131072u);
      write_kv_f32(ofs, "llama.rope.freq_base", 500000.0f);
      write_kv_f32(ofs, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
      finish_gguf(ofs, tensors);
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(gpath));
      const auto bm = axd::model::bind_dense_gguf(mf);
      AXD_EXPECT(bm.rope_freqs != nullptr && bm.spec.has_rope_freqs,
                 "P1 #1: bind_dense_gguf detects and binds optional rope_freqs.weight tensor");
      const auto rw_rf = axd::ref::load_raw_weights_from_gguf(mf, bm);
      AXD_EXPECT(rw_rf.rope_freqs.size() == 16 && std::fabs(rw_rf.rope_freqs[0] - 8.0f) < 1e-6f,
                 "P1 #1: load_raw_weights_from_gguf loads FP32 rope_freqs.weight divisors");

      auto rw_unscaled = rw_rf;
      rw_unscaled.rope_freqs.clear();
      auto rw_lin8 = rw_rf;
      rw_lin8.rope_freqs.clear();
      rw_lin8.spec.layers[0].rope_scaling_type = axd::model::RopeScalingType::Linear;
      rw_lin8.spec.layers[0].rope_llama3_factor = 8.0f;

      axd::ref::GoldenCpuReference ref_rf(rw_rf, 32, false);
      axd::ref::GoldenCpuReference ref_un(rw_unscaled, 32, false);
      axd::ref::GoldenCpuReference ref_l8(rw_lin8, 32, false);
      std::vector<float> l_rf(V), l_un(V), l_l8(V);
      for (int32_t tk : {1, 3, 7, 11, 15, 21}) {
        ref_rf.forward_token(tk, l_rf.data());
        ref_un.forward_token(tk, l_un.data());
        ref_l8.forward_token(tk, l_l8.data());
      }
      float max_diff_lin = 0.0f, max_diff_un = 0.0f;
      for (uint32_t i = 0; i < V; ++i) {
        max_diff_lin = std::max(max_diff_lin, std::fabs(l_rf[i] - l_l8[i]));
        max_diff_un = std::max(max_diff_un, std::fabs(l_rf[i] - l_un[i]));
      }
      AXD_EXPECT(max_diff_lin < 1e-5f && max_diff_un > 1e-4f,
                 "P1 #1: uniform rope_freqs.weight=8.0 matches Linear(8.0) and differs from unscaled RoPE");
    }
    std::error_code ec;
    fs::remove(gpath, ec);
  }

  // P1 #2: Standard Gemma 4 GGUF `attention.sliding_window_pattern` as `BOOL[]` maps `true -> default_swa`, `false -> 0`
  {
    const fs::path gpath = fs::temp_directory_path() /
                           vx::platform::utf8_path("bxd_gemma4_bool_swa_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, FF = 128, V = 32;
    std::mt19937 rng(4242);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    for (int l = 0; l < 2; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      tensors.push_back(make_f32(p + "attn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "attn_q.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_k.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_v.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_output.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "ffn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "ffn_gate.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_up.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_down.weight", {FF, H}, rng));
    }
    {
      std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le(ofs, 3u);
      write_u64_le(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le(ofs, 10u);
      write_kv_str(ofs, "general.architecture", "gemma4");
      write_kv_u32(ofs, "gemma4.block_count", 2u);
      write_kv_u32(ofs, "gemma4.embedding_length", H);
      write_kv_u32(ofs, "gemma4.feed_forward_length", FF);
      write_kv_u32(ofs, "gemma4.attention.head_count", 2u);
      write_kv_u32(ofs, "gemma4.attention.head_count_kv", 2u);
      write_kv_u32(ofs, "gemma4.context_length", 8192u);
      write_kv_f32(ofs, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
      write_kv_u32(ofs, "gemma4.attention.sliding_window", 1024u);
      write_kv_bool_arr(ofs, "gemma4.attention.sliding_window_pattern", {true, false});
      finish_gguf(ofs, tensors);
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(gpath));
      const auto bm = axd::model::bind_dense_gguf(mf);
      AXD_EXPECT(bm.spec.layers.size() == 2 &&
                     bm.spec.layers[0].is_sliding && bm.spec.layers[0].sliding_window == 1024 &&
                     !bm.spec.layers[1].is_sliding && bm.spec.layers[1].sliding_window == 0,
                 "P1 #2: BOOL[] sliding_window_pattern maps true->1024 (not 1!) and false->0");
    }
    std::error_code ec;
    fs::remove(gpath, ec);
  }

  // P1 #3: Command-R / Cohere parallel-attention architecture fails fast with explicit message
  {
    const fs::path gpath = fs::temp_directory_path() /
                           vx::platform::utf8_path("bxd_cohere_reject_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, V = 32;
    std::mt19937 rng(77);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    {
      std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le(ofs, 3u);
      write_u64_le(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le(ofs, 5u);
      write_kv_str(ofs, "general.architecture", "command-r");
      write_kv_u32(ofs, "command-r.block_count", 1u);
      write_kv_u32(ofs, "command-r.embedding_length", H);
      write_kv_u32(ofs, "command-r.attention.head_count", 2u);
      write_kv_u32(ofs, "command-r.feed_forward_length", 128u);
      finish_gguf(ofs, tensors);
    }
    bool rejected = false;
    try {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(gpath));
      (void)axd::model::bind_dense_gguf(mf);
    } catch (const std::exception& e) {
      const std::string msg = e.what();
      rejected = (msg.find("command-r") != std::string::npos && msg.find("not supported") != std::string::npos);
    }
    AXD_EXPECT(rejected, "P1 #3: command-r / cohere architecture is rejected with explicit unsupported error");
    std::error_code ec;
    fs::remove(gpath, ec);
  }

  // P1 #4: Phi-4 vs Phi-3 and Qwen2.5 vs Qwen3 template style detection, formatting, wrapping & EOS
  {
    auto mk_tok = [](std::vector<std::string> toks, std::string chat_tmpl) {
      axd::tok::VocabConfig vc;
      vc.model = "gpt2";
      vc.tokens = std::move(toks);
      vc.types.assign(vc.tokens.size(), 3);
      vc.scores.assign(vc.tokens.size(), 0.0f);
      vc.bos_id = 0;
      vc.eos_id = 1;
      vc.chat_template = std::move(chat_tmpl);
      return axd::tok::Tokenizer(std::move(vc));
    };
    auto mk_msg = [](std::string r, std::string c) {
      axd::server::ChatMessage m;
      m.role = std::move(r);
      m.content = std::move(c);
      return m;
    };

    const auto tok_phi4 = mk_tok({"<|endoftext|>", "<|im_end|>", "<|im_start|>", "<|im_sep|>"},
                                 "{% for m in messages %}<|im_start|>{{m.role}}<|im_sep|>{{m.content}}<|im_end|>{% endfor %}");
    const auto tok_phi4_notmpl = mk_tok({"<|endoftext|>", "<|im_end|>", "<|im_start|>", "<|im_sep|>"}, "");
    const auto tok_phi3 = mk_tok({"<s>", "<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>"},
                                 "{% for m in messages %}<|user|>\n{{m.content}}<|end|>\n{% endfor %}");
    const auto tok_qwen25 = mk_tok({"<|endoftext|>", "<|im_end|>", "<|im_start|>"},
                                   "{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}");
    const auto tok_qwen3 = mk_tok({"<|endoftext|>", "<|im_end|>", "<|im_start|>", "<think>", "</think>"},
                                  "{% if enable_thinking %}<think>{% endif %}<|im_start|>assistant\n");

    const auto st_phi4 = axd::server::detect_chat_template_style(axd::model::Family::Phi, tok_phi4);
    const auto st_phi4_nt = axd::server::detect_chat_template_style(axd::model::Family::Phi, tok_phi4_notmpl);
    const auto st_phi3 = axd::server::detect_chat_template_style(axd::model::Family::Phi, tok_phi3);
    const auto st_q25 = axd::server::detect_chat_template_style(axd::model::Family::Qwen, tok_qwen25);
    const auto st_q3 = axd::server::detect_chat_template_style(axd::model::Family::Qwen, tok_qwen3);

    AXD_EXPECT(st_phi4 == axd::server::ChatTemplateStyle::Phi4 &&
                   st_phi4_nt == axd::server::ChatTemplateStyle::Phi4 &&
                   st_phi3 == axd::server::ChatTemplateStyle::Phi3,
               "P1 #4: Phi-4 (<|im_sep|>) and Phi-3 (<|user|>) styles distinguished cleanly");
    AXD_EXPECT(st_q25 == axd::server::ChatTemplateStyle::ChatML &&
                   st_q3 == axd::server::ChatTemplateStyle::Qwen3,
               "P1 #4: Qwen2.5 (ChatML) and Qwen3 (thinking) styles distinguished cleanly");

    axd::server::ChatFormatOptions fo_phi4;
    fo_phi4.template_style = st_phi4;
    const std::string p_phi4 = axd::server::format_chat_messages(axd::model::Family::Phi, {mk_msg("user", "Hi")}, fo_phi4);
    AXD_EXPECT(p_phi4 == "<|im_start|>user<|im_sep|>Hi<|im_end|><|im_start|>assistant<|im_sep|>" &&
                   axd::server::is_prompt_already_wrapped(st_phi4, p_phi4),
               "P1 #4: Phi-4 renders official <|im_start|>role<|im_sep|>...<|im_end|> format");
    const auto eos_phi4 = axd::server::collect_family_extra_eos(axd::model::Family::Phi, st_phi4, tok_phi4);
    AXD_EXPECT(std::find(eos_phi4.begin(), eos_phi4.end(), 1) != eos_phi4.end(),
               "P1 #4: Phi-4 registers <|im_end|> in extra EOS tokens");

    axd::server::ChatFormatOptions fo_q25;
    fo_q25.template_style = st_q25;
    fo_q25.enable_thinking = false;
    const std::string p_q25 = axd::server::format_chat_messages(axd::model::Family::Qwen, {mk_msg("user", "Hi")}, fo_q25);
    AXD_EXPECT(p_q25 == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n" &&
                   p_q25.find("<think>") == std::string::npos,
               "P1 #4: Qwen2.5 uses pure ChatML without empty <think> block");

    axd::server::ChatFormatOptions fo_q3;
    fo_q3.template_style = st_q3;
    fo_q3.enable_thinking = false;
    const std::string p_q3 = axd::server::format_chat_messages(axd::model::Family::Qwen, {mk_msg("user", "Hi")}, fo_q3);
    AXD_EXPECT(p_q3 == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
               "P1 #4: Qwen3 keeps empty <think> prefill when enable_thinking=false");
  }

  // P1 #5: DGX Spark unified memory accounts for host embeddings (untied & tied) and rejects OOM plans
  {
    const auto spark = axd::plan::make_preset_card("dgx-spark-128g");
    const auto l70_f16 = axd::model::make_preset_spec(
        "llama3-70b",
        static_cast<uint32_t>(vx::GgmlType::F16),
        static_cast<uint32_t>(vx::GgmlType::F16),
        static_cast<uint32_t>(vx::GgmlType::F16));
    axd::plan::PlanOptions po_oom;
    po_oom.max_context = 32768;
    po_oom.kv_fp8_or_q8 = false;
    po_oom.drafter_vram_bytes = 0;
    bool threw_oom = false;
    try {
      (void)axd::plan::build_split_plan(l70_f16, spark, po_oom);
    } catch (const std::exception& e) {
      const std::string msg = e.what();
      threw_oom = (msg.find("unified-memory") != std::string::npos);
    }
    AXD_EXPECT(threw_oom, "P1 #5: DGX Spark rejects Llama-3 70B F16 + 32K FP16 KV instead of offloading to host RAM");

    const auto l70_q4k = axd::model::make_preset_spec(
        "llama3-70b",
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K));
    axd::plan::PlanOptions po_ok;
    po_ok.max_context = 8192;
    po_ok.kv_fp8_or_q8 = true;
    po_ok.drafter_vram_bytes = 0;
    const auto sp_ok = axd::plan::build_split_plan(l70_q4k, spark, po_ok);
    const uint64_t expected_min = sp_ok.kv_cache_vram_bytes + sp_ok.workspace_vram_bytes +
                                  sp_ok.host_embd_ple_bytes + sp_ok.pinned_head_vram_bytes +
                                  sp_ok.pinned_attn_vram_bytes + sp_ok.static_ffn_vram_bytes;
    AXD_EXPECT(sp_ok.host_pinned_dma_bytes == 0 && sp_ok.host_avx2_ram_bytes == 0 &&
                   sp_ok.dma_pingpong_vram_bytes == 0 && sp_ok.host_embd_ple_bytes > 0 &&
                   sp_ok.total_vram_used_bytes >= expected_min,
               "P1 #5: DGX Spark counts host_embd inside total_vram_used_bytes with zero DMA/CPU offload");

    const auto g31_tied = axd::model::make_preset_spec("gemma4-31b");
    const auto sp_tied = axd::plan::build_split_plan(g31_tied, spark, po_ok);
    AXD_EXPECT(g31_tied.tied_lm_head && sp_tied.host_embd_ple_bytes >= g31_tied.bytes_head &&
                   sp_tied.total_vram_used_bytes >= sp_tied.pinned_head_vram_bytes + sp_tied.host_embd_ple_bytes,
               "P1 #5: DGX Spark counts tied-head host h_token_embd copy in unified footprint");
  }

  // P1 #6 (planner defense-in-depth): sliding_window >= ctx allocates ctx KV, NOT sliding_window KV
  {
    auto m_swa = axd::model::make_preset_spec("qwen3-32b",
                                              static_cast<uint32_t>(vx::GgmlType::Q4_K),
                                              static_cast<uint32_t>(vx::GgmlType::Q4_K),
                                              static_cast<uint32_t>(vx::GgmlType::Q6_K));
    auto m_lin = m_swa;
    for (auto& ls : m_swa.layers) {
      ls.is_sliding = true;
      ls.sliding_window = 131072;
    }
    const auto spark = axd::plan::make_preset_card("dgx-spark-128g");
    axd::plan::PlanOptions po;
    po.max_context = 4096;
    po.kv_fp8_or_q8 = false;
    po.drafter_vram_bytes = 0;
    const auto p_swa = axd::plan::build_split_plan(m_swa, spark, po);
    const auto p_lin = axd::plan::build_split_plan(m_lin, spark, po);
    AXD_EXPECT(p_swa.kv_cache_vram_bytes == p_lin.kv_cache_vram_bytes,
               "P1 #6: planner caps sliding_window >= ctx to linear ctx KV allocation");
  }

  // P1 #9: `--global-ffn-type F32` (type ID 0) is preserved instead of overwritten via sentinel collision
  {
    const auto m_q4k = axd::model::make_preset_spec(
        "muse-glimmer-30b",
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K));
    const auto m_f32 = axd::model::make_preset_spec(
        "muse-glimmer-30b",
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::F32));
    const uint64_t delta_b = (m_f32.bytes_ffn_total > m_q4k.bytes_ffn_total)
                                 ? (m_f32.bytes_ffn_total - m_q4k.bytes_ffn_total)
                                 : 0ull;
    AXD_EXPECT(m_f32.global_ffn_type == static_cast<uint32_t>(vx::GgmlType::F32) &&
                   delta_b > (15ull << 30),
               "P1 #9: explicit global_ffn_type=F32 (ID 0) is preserved and adds >15 GiB for 13 global layers");

    // Global-only presets (`qwen3-32b`, `llama3-70b`) must honor explicit `--global-ffn-type` AND inherit `local_ffn_type` when omitted!
    const auto q32_q4k = axd::model::make_preset_spec(
        "qwen3-32b",
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K));
    const auto q32_f32 = axd::model::make_preset_spec(
        "qwen3-32b",
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::F32));
    AXD_EXPECT(q32_q4k.global_ffn_type == static_cast<uint32_t>(vx::GgmlType::Q4_K) &&
                   q32_q4k.layers[0].layer_ffn_type == static_cast<uint32_t>(vx::GgmlType::Q4_K) &&
                   q32_f32.global_ffn_type == static_cast<uint32_t>(vx::GgmlType::F32) &&
                   q32_f32.layers[0].layer_ffn_type == static_cast<uint32_t>(vx::GgmlType::F32) &&
                   q32_f32.bytes_ffn_total > (90ull << 30),
               "Round2 P1 #4: qwen3-32b inherits local_ffn_type by default and applies explicit global_ffn_type=F32 (>90 GiB)");
    const auto l70_f32 = axd::model::make_preset_spec(
        "llama3-70b",
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::F32));
    AXD_EXPECT(l70_f32.layers[0].layer_ffn_type == static_cast<uint32_t>(vx::GgmlType::F32) &&
                   l70_f32.bytes_ffn_total > (200ull << 30),
               "Round2 P1 #4: llama3-70b applies explicit global_ffn_type=F32 across all 80 global layers");
  }

  // Round2 P1 #1: Gemma 4 `rope_freqs.weight` MUST apply ONLY to global layers, NEVER to local SWA layers!
  {
    const fs::path gpath = fs::temp_directory_path() /
                           vx::platform::utf8_path("bxd_gemma4_rf_scope_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, FF = 128, V = 32;
    std::mt19937 rng(7331);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    // `rope_freqs.weight` has [0..7]=1.0, [8..15]=1e30 (simulating Gemma 4 global proportional RoPE factors!)
    TDef rf_td;
    rf_td.name = "rope_freqs.weight";
    rf_td.dims = {16};
    rf_td.type = static_cast<uint32_t>(vx::GgmlType::F32);
    rf_td.data.resize(16 * 4);
    auto* rfp = reinterpret_cast<float*>(rf_td.data.data());
    for (int i = 0; i < 16; ++i) rfp[i] = (i < 8) ? 1.0f : 1e30f;
    tensors.push_back(std::move(rf_td));
    // 1-layer local SWA gemma4 (`is_sliding=true`) + 1-layer global gemma4 (`is_sliding=false`)
    for (int l = 0; l < 2; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      tensors.push_back(make_f32(p + "attn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "attn_q.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_k.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_v.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_output.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "ffn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "ffn_gate.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_up.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_down.weight", {FF, H}, rng));
    }
    {
      std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le(ofs, 3u);
      write_u64_le(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le(ofs, 10u);
      write_kv_str(ofs, "general.architecture", "gemma4");
      write_kv_u32(ofs, "gemma4.block_count", 2u);
      write_kv_u32(ofs, "gemma4.embedding_length", H);
      write_kv_u32(ofs, "gemma4.feed_forward_length", FF);
      write_kv_u32(ofs, "gemma4.attention.head_count", 2u);
      write_kv_u32(ofs, "gemma4.attention.head_count_kv", 2u);
      write_kv_u32(ofs, "gemma4.context_length", 8192u);
      write_kv_f32(ofs, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
      write_kv_u32(ofs, "gemma4.attention.sliding_window", 1024u);
      write_kv_bool_arr(ofs, "gemma4.attention.sliding_window_pattern", {true, false});
      finish_gguf(ofs, tensors);
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(gpath));
      const auto bm = axd::model::bind_dense_gguf(mf);
      AXD_EXPECT(!axd::model::layer_uses_rope_freqs(bm.spec, bm.spec.layers[0]) &&
                     axd::model::layer_uses_rope_freqs(bm.spec, bm.spec.layers[1]),
                 "Round2 P1 #1: Gemma 4 skips rope_freqs.weight on local SWA layer 0 and applies it on global layer 1");

      // Isolate local layer 0 (`n_layer=1`) and verify logits with vs without `rope_freqs.weight` are bit-identical!
      auto rw_loc_with = axd::ref::load_raw_weights_from_gguf(mf, bm);
      rw_loc_with.spec.n_layer = 1;
      rw_loc_with.spec.layers.resize(1);
      rw_loc_with.layers.resize(1);
      auto rw_loc_without = rw_loc_with;
      rw_loc_without.rope_freqs.clear();
      rw_loc_without.spec.has_rope_freqs = false;
      axd::ref::GoldenCpuReference r_w(rw_loc_with, 16, false);
      axd::ref::GoldenCpuReference r_wo(rw_loc_without, 16, false);
      std::vector<float> lw(V), lwo(V);
      for (int32_t tk : {1, 4, 9, 13}) {
        r_w.forward_token(tk, lw.data());
        r_wo.forward_token(tk, lwo.data());
      }
      float diff_loc = 0.0f;
      for (uint32_t i = 0; i < V; ++i) diff_loc = std::max(diff_loc, std::fabs(lw[i] - lwo[i]));
      AXD_EXPECT(diff_loc < 1e-6f, "Round2 P1 #1: Gemma 4 local SWA layer logits are unaffected by global rope_freqs.weight");

      // Isolate global layer 1 and verify `rope_freqs.weight` DOES take effect on global layer!
      auto rw_glb_with = axd::ref::load_raw_weights_from_gguf(mf, bm);
      rw_glb_with.spec.n_layer = 1;
      rw_glb_with.spec.layers = {rw_glb_with.spec.layers[1]};
      rw_glb_with.layers = {rw_glb_with.layers[1]};
      auto rw_glb_without = rw_glb_with;
      rw_glb_without.rope_freqs.clear();
      rw_glb_without.spec.has_rope_freqs = false;
      axd::ref::GoldenCpuReference rg_w(rw_glb_with, 16, false);
      axd::ref::GoldenCpuReference rg_wo(rw_glb_without, 16, false);
      std::vector<float> lgw(V), lgwo(V);
      for (int32_t tk : {1, 4, 9, 13}) {
        rg_w.forward_token(tk, lgw.data());
        rg_wo.forward_token(tk, lgwo.data());
      }
      float diff_glb = 0.0f;
      for (uint32_t i = 0; i < V; ++i) diff_glb = std::max(diff_glb, std::fabs(lgw[i] - lgwo[i]));
      AXD_EXPECT(diff_glb > 1e-4f, "Round2 P1 #1: Gemma 4 global layer applies rope_freqs.weight as expected");
    }
    std::error_code ec;
    fs::remove(gpath, ec);
  }

  // Round2 P1 #2: DGX Spark rejects plans where `model + drafter > usable_unified_ram` instead of silently dropping drafter
  {
    const auto spark = axd::plan::make_preset_card("dgx-spark-128g");
    const auto l70_q8 = axd::model::make_preset_spec(
        "llama3-70b",
        static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_0));
    axd::plan::PlanOptions po_dr;
    po_dr.max_context = 131072;
    po_dr.kv_fp8_or_q8 = false;
    po_dr.spec_window_m = 16;
    po_dr.drafter_vram_bytes = 8192ull * 1024 * 1024;  // 110.09 + 8.00 = 118.09 GiB > 116 GiB!
    bool threw_drafter_oom = false;
    try {
      (void)axd::plan::build_split_plan(l70_q8, spark, po_dr);
    } catch (const std::exception& e) {
      const std::string msg = e.what();
      threw_drafter_oom = (msg.find("unified-memory") != std::string::npos && msg.find("drafter") != std::string::npos);
    }
    AXD_EXPECT(threw_drafter_oom,
               "Round2 P1 #2: DGX Spark rejects model + drafter exceeding 116 GiB instead of silently zeroing drafter");
  }

  // Self-audit P1: Gemma 3 standard GGUF local SWA layers MUST use default local rope_base=10000 and NEVER inherit
  // global linear RoPE scaling (`factor=8.0`), while global layers apply `rope_base=1e6` + `factor=8.0`!
  {
    const fs::path g3path = fs::temp_directory_path() /
                            vx::platform::utf8_path("bxd_gemma3_swa_rope_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    const uint32_t H = 64, FF = 128, V = 32;
    std::mt19937 rng(8842);
    std::vector<TDef> tensors;
    tensors.push_back(make_f32("token_embd.weight", {H, V}, rng));
    tensors.push_back(make_f32("output_norm.weight", {H}, rng, true, 1.0f));
    for (int l = 0; l < 6; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      tensors.push_back(make_f32(p + "attn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "attn_q.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_k.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_v.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "attn_output.weight", {H, H}, rng));
      tensors.push_back(make_f32(p + "ffn_norm.weight", {H}, rng, true, 1.0f));
      tensors.push_back(make_f32(p + "ffn_gate.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_up.weight", {H, FF}, rng));
      tensors.push_back(make_f32(p + "ffn_down.weight", {FF, H}, rng));
    }
    {
      std::ofstream ofs(g3path, std::ios::binary | std::ios::trunc);
      ofs.write("GGUF", 4);
      write_u32_le(ofs, 3u);
      write_u64_le(ofs, static_cast<uint64_t>(tensors.size()));
      write_u64_le(ofs, 12u);
      write_kv_str(ofs, "general.architecture", "gemma3");
      write_kv_u32(ofs, "gemma3.block_count", 6u);
      write_kv_u32(ofs, "gemma3.embedding_length", H);
      write_kv_u32(ofs, "gemma3.feed_forward_length", FF);
      write_kv_u32(ofs, "gemma3.attention.head_count", 2u);
      write_kv_u32(ofs, "gemma3.attention.head_count_kv", 2u);
      write_kv_u32(ofs, "gemma3.context_length", 131072u);
      write_kv_f32(ofs, "gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
      write_kv_u32(ofs, "gemma3.attention.sliding_window", 1024u);
      write_kv_f32(ofs, "gemma3.rope.freq_base", 1000000.0f);  // Intentionally omit `rope.freq_base_swa`!
      write_kv_str(ofs, "gemma3.rope.scaling.type", "linear");
      write_kv_f32(ofs, "gemma3.rope.scaling.factor", 8.0f);
      finish_gguf(ofs, tensors);
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(vx::platform::path_to_utf8(g3path));
      const auto bm = axd::model::bind_dense_gguf(mf);
      AXD_EXPECT(bm.spec.layers[0].is_sliding &&
                     std::fabs(bm.spec.layers[0].rope_base - 10000.0f) < 1e-3f &&
                     bm.spec.layers[0].rope_scaling_type == axd::model::RopeScalingType::None &&
                     std::fabs(bm.spec.layers[0].rope_llama3_factor - 1.0f) < 1e-6f,
                 "Self-audit P1: Gemma 3 local SWA layer 0 defaults rope_base=10000 and disables global linear RoPE scaling");
      AXD_EXPECT(!bm.spec.layers[5].is_sliding &&
                     std::fabs(bm.spec.layers[5].rope_base - 1000000.0f) < 1e-1f &&
                     bm.spec.layers[5].rope_scaling_type == axd::model::RopeScalingType::Linear &&
                     std::fabs(bm.spec.layers[5].rope_llama3_factor - 8.0f) < 1e-6f,
                 "Self-audit P1: Gemma 3 global layer 5 keeps rope_base=1e6 and linear factor=8.0");
    }
    std::error_code ec;
    fs::remove(g3path, ec);
  }

  std::printf(" [PASS] v0.2.0 PR #3 P1 Regressions (rope_freqs, BOOL[] SWA, Command-R reject, Phi-4/Qwen2.5 templates, Spark unified RAM, SWA>=ctx, F32 global FFN, Gemma3 SWA RoPE)\n");
}

void test_v030_gemma4_chat_reasoning_and_tools() {
  using namespace axd::server;

  // 1) Official Gemma 4 `<|think|>` system turn, `<|tool>declaration:...<tool|>`, and image sentinel escaping
  ToolDef weather_tool;
  weather_tool.name = "get_weather";
  weather_tool.description = "Get weather forecast";
  weather_tool.parameters = JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {
      "unit": {"type": "string", "description": "Temperature unit", "enum": ["celsius", "fahrenheit"]},
      "city": {"type": "string", "description": "City name"},
      "days": {"type": "integer", "nullable": true},
      "filters": {"type": "array", "items": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}
    },
    "required": ["city"]
  })JSON");

  ToolDef sql_tool;
  sql_tool.name = "run_sql";
  sql_tool.description = "Run SQL query";
  sql_tool.parameters = JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
    "required": ["query"]
  })JSON");

  ChatMessage sys_m;
  sys_m.role = "system";
  sys_m.content = "  Be concise.  ";
  ChatMessage u1;
  u1.role = "user";
  u1.content = std::string(kImagePlaceholderSentinel) + "Check Seoul weather and literal <|image|>";

  ChatFormatOptions opts;
  opts.enable_thinking = true;
  opts.tools = {weather_tool, sql_tool};
  opts.tool_choice = ToolChoiceMode::Auto;

  const std::string p_t1 = format_chat_messages(axd::model::Family::Gemma4, {sys_m, u1}, opts);
  AXD_EXPECT(p_t1.starts_with("<|turn>system\n<|think|>\nBe concise.<|tool>declaration:get_weather{"),
             "Gemma 4 system turn emits <|think|>\\n + trimmed system text + native <|tool>declaration:");
  AXD_EXPECT(p_t1.find("city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>}") != std::string::npos &&
                 p_t1.find("days:{nullable:true,type:<|\"|>INTEGER<|\"|>}") != std::string::npos &&
                 p_t1.find("enum:[<|\"|>celsius<|\"|>,<|\"|>fahrenheit<|\"|>]") != std::string::npos &&
                 p_t1.find("required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>") != std::string::npos,
             "Gemma 4 declaration sorts keys alphabetically, uppercases types, and uses <|\"|> string quotes");
  AXD_EXPECT(p_t1.find("<|turn>user\n<|image|>Check Seoul weather and literal < |image|><turn|>\n<|turn>model\n") != std::string::npos,
             "Gemma 4 replaces real image sentinel with <|image|>, escapes user <|image|>, and ends thinking prompt with <|turn>model\\n");

  // 2) Same-turn agentic tool loop KV prefix invariance + continuation suppression
  ChatMessage a1;
  a1.role = "assistant";
  a1.reasoning_content = "I will check Seoul weather.";
  a1.tool_calls = {{"call_1", "get_weather", R"({"unit":"celsius","city":"Seoul"})"}};
  ChatMessage tr1;
  tr1.role = "tool";
  tr1.tool_call_id = "call_1";
  tr1.content = R"({"temp_c": 22, "condition": "sunny"})";

  const std::string p_t2 = format_chat_messages(axd::model::Family::Gemma4, {sys_m, u1, a1, tr1}, opts);
  const std::string expected_t2_suffix =
      "<|channel>thought\nI will check Seoul weather.\n<channel|>"
      "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,unit:<|\"|>celsius<|\"|>}<tool_call|>"
      "<|tool_response>response:get_weather{condition:<|\"|>sunny<|\"|>,temp_c:22}<tool_response|>";
  AXD_EXPECT(p_t2 == p_t1 + expected_t2_suffix,
             "Gemma 4 active tool loop preserves 100% exact KV prefix and keeps tool_response inside same model turn");

  // Multi-step continuation (2nd assistant tool_call after tool_response must suppress duplicate <|turn>model\n!)
  ChatMessage a2;
  a2.role = "assistant";
  a2.reasoning_content = "Now log it in SQL.";
  a2.tool_calls = {{"call_2", "run_sql", R"({"query":"SELECT 1","limit":1})"}};
  ChatMessage tr2;
  tr2.role = "tool";
  tr2.tool_call_id = "call_2";
  tr2.content = "OK";
  const std::string p_t3 = format_chat_messages(axd::model::Family::Gemma4, {sys_m, u1, a1, tr1, a2, tr2}, opts);
  AXD_EXPECT(p_t3.starts_with(p_t2 + "<|channel>thought\nNow log it in SQL.\n<channel|><|tool_call>call:run_sql{") &&
                 p_t3.ends_with("<|tool_response>response:run_sql{value:<|\"|>OK<|\"|>}<tool_response|>"),
             "Gemma 4 multi-step tool loop suppresses duplicate <|turn>model\\n and formats scalar tool response as {value:...}");

  // 3) Recursive-descent parse_gemma4_tool_calls (quotes/newlines/nested objects/arrays/bools/null/Korean + truncation reject)
  const std::string tricky_call =
      "call:run_sql{query:<|\"|>SELECT * FROM users WHERE name = \"김철수\\n박\" AND x > 1<|\"|>,"
      "limit:5,opts:{dry_run:false,ratio:1.25e-1,tags:[<|\"|>prod<|\"|>,<|\"|>v2<|\"|>],note:null}}";
  const auto parsed = parse_gemma4_tool_calls(tricky_call);
  AXD_EXPECT(parsed.size() == 1 && parsed[0].name == "run_sql", "parse_gemma4_tool_calls parses complex nested call");
  if (!parsed.empty()) {
    const auto args = JsonValue::parse(parsed[0].arguments);
    AXD_EXPECT(args.find("query")->as_string() == "SELECT * FROM users WHERE name = \"김철수\\n박\" AND x > 1",
               "parse_gemma4_tool_calls preserves embedded double-quotes, backslashes, and Hangul verbatim");
    AXD_EXPECT(args.find("limit")->is_int && args.find("limit")->as_int64() == 5, "Integer argument parsed accurately");
    const auto* op = args.find("opts");
    AXD_EXPECT(op && op->is_object() && op->find("dry_run")->as_bool(true) == false &&
                   std::fabs(op->find("ratio")->as_double() - 0.125) < 1e-6 &&
                   op->find("tags")->is_array() && op->find("tags")->arr.size() == 2 &&
                   op->find("note")->is_null(),
               "Nested object, float, array, boolean, and null arguments parsed accurately");
  }
  AXD_EXPECT(parse_gemma4_tool_calls("call:get_weather{}").size() == 1 &&
                 parse_gemma4_tool_calls("call:get_weather{}")[0].arguments == "{}",
             "Empty argument object {} parses cleanly");
  AXD_EXPECT(parse_gemma4_tool_calls("call:run_sql{query:<|\"|>unterminated").empty(),
             "Truncated <|\"|> string rejected cleanly");
  AXD_EXPECT(parse_gemma4_tool_calls("call:run_sql{limit:5").empty(),
             "Truncated missing closing brace rejected cleanly");
  AXD_EXPECT(parse_gemma4_tool_calls(R"({"name":"get_weather","arguments":{"city":"Busan"}})").size() == 1,
             "JSON tool call fallback inside Gemma 4 <|tool_call> works");

  // 4) Special-token-ID streaming Gemma4OutputStreamParser + collect_family_extra_eos (<turn|> + <|tool_response>)
  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {
      "<pad>", "<eos>", "<bos>", "<unk>",
      "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
      "<|tool_response>", "<tool_response|>", "<|\"|>", "<turn|>",
      "thought\n", "Plan 1", "call:get_weather{city:", "Seoul", "}",
      "hallucinated", "Plan 2", "Final answer."
  };
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types.assign(vc.tokens.size(), 1);
  for (int i = 0; i <= 11; ++i) vc.types[static_cast<size_t>(i)] = 3;  // ALL Gemma 4 control tokens are special!
  vc.bos_id = 2;
  vc.eos_id = 1;
  vc.add_bos = false;
  axd::tok::Tokenizer g4tok(vc);

  const auto g4_eos = collect_family_extra_eos(axd::model::Family::Gemma4, ChatTemplateStyle::Gemma4, g4tok);
  AXD_EXPECT(std::find(g4_eos.begin(), g4_eos.end(), 11) != g4_eos.end() &&
                 std::find(g4_eos.begin(), g4_eos.end(), 8) != g4_eos.end(),
             "Gemma 4 collect_family_extra_eos registers both <turn|> and <|tool_response>");

  Gemma4ControlTokens ctrl;
  ctrl.channel_open_id = 4;
  ctrl.channel_close_id = 5;
  ctrl.tool_call_open_id = 6;
  ctrl.tool_call_close_id = 7;
  ctrl.tool_resp_open_id = 8;
  ctrl.tool_resp_close_id = 9;
  ctrl.quote_escape_id = 10;

  // Token stream with special `<|"|>` inside `<|tool_call>`, multi-thought, and hallucinated `<|tool_response>`:
  {
    Gemma4OutputStreamParser parser(&g4tok, ctrl, true, false, {weather_tool, sql_tool}, true);
    const std::vector<int32_t> seq = {
        4, 12, 13, 5,                      // <|channel>thought\nPlan 1<channel|>
        6, 14, 10, 15, 10, 16, 7,          // <|tool_call>call:get_weather{city:<|"|>Seoul<|"|>}<tool_call|>
        8, 17, 9,                          // <|tool_response>hallucinated<tool_response|> (must discard!)
        4, 12, 18, 5,                      // <|channel>thought\nPlan 2<channel|>
        19                                 // Final answer.
    };
    std::string all_r, all_c;
    std::vector<ToolCall> all_tc;
    for (int32_t id : seq) {
      MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());

    AXD_EXPECT(all_r == "Plan 1\n\nPlan 2", "Gemma4OutputStreamParser captures multiple thought blocks cleanly");
    AXD_EXPECT(all_c == "Final answer.", "ZERO thought, tool_call, or hallucinated tool_response leaks into content");
    AXD_EXPECT(all_tc.size() == 1 && all_tc[0].name == "get_weather" &&
                   JsonValue::parse(all_tc[0].arguments).find("city")->as_string() == "Seoul",
               "Special token <|\"|> preserved through push_token() and parsed into valid JSON arguments");
  }

  // 1-byte-chunked push_text + Named tool_choice + parallel=false + truncated tool_call discard
  {
    Gemma4OutputStreamParser parser(
        nullptr, {}, true, false, {weather_tool, sql_tool}, true, ToolChoiceMode::Named, "get_weather", false);
    const std::string raw =
        "<|channel>thought\nStep 1<channel|>\n"
        "<|tool_call>call:run_sql{query:<|\"|>SELECT 1<|\"|>}<tool_call|>"
        "<|tool_call>call:get_weather{city:<|\"|>Busan<|\"|>}<tool_call|>"
        "<|tool_call>call:get_weather{city:<|\"|>Second<|\"|>}<tool_call|>"
        "<|tool_call>call:get_weather{city:<|\"|>Trunc";
    std::string r, c;
    std::vector<ToolCall> tcs;
    for (size_t i = 0; i < raw.size(); ++i) {
      MuseParsedChunk ch;
      parser.push_text(std::string_view(raw).substr(i, 1), ch);
      r += ch.reasoning_delta;
      c += ch.content_delta;
      tcs.insert(tcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    MuseParsedChunk fin;
    parser.finish(fin);
    r += fin.reasoning_delta;
    c += fin.content_delta;
    tcs.insert(tcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(r == "Step 1" && c.empty() && tcs.size() == 1 && tcs[0].name == "get_weather" &&
                   JsonValue::parse(tcs[0].arguments).find("city")->as_string() == "Busan",
               "1-byte Gemma4OutputStreamParser enforces Named tool_choice, parallel=false, 0% leak, and truncation discard");
  }

  std::printf(" [PASS] v0.3.0 Gemma 4 Native Chat Template (<|think|>, <|tool>, Same-Turn Loop), Call Parser & 0%%-Leak Streamer\n");
}

void test_v030_gemma4_blackwell_presets() {
  using vx::GgmlType;
  const uint32_t T_NVFP4 = static_cast<uint32_t>(GgmlType::GGML_NVFP4);
  const uint32_t T_T3P5 = static_cast<uint32_t>(GgmlType::VTQ_T3P5);
  const uint32_t T_T3 = static_cast<uint32_t>(GgmlType::VTQ_T3);
  const uint32_t T_T2P5 = static_cast<uint32_t>(GgmlType::VTQ_T2P5);

  // 1) `win16g-dflash` (VTQ_T3P5 Attn/GlobFFN/Head + VTQ_T3 LocFFN, ~11.96 GiB):
  //    - 16GB Windows WDDM: 100% Full-VRAM with DFlash VTQ_T3 + 16K INT8 KV, OR Pure AR + 32K INT8 KV!
  //    - 16GB Linux:        100% Full-VRAM with DFlash VTQ_T3 + 32K INT8 KV!
  {
    const auto spec = axd::model::make_preset_spec("gemma4-31b", T_T3P5, T_T3, T_T3P5, T_T3P5);
    const auto card_win = axd::plan::make_preset_card("rtx5060ti-16g-win");
    axd::plan::PlanOptions po_win_df;
    po_win_df.max_context = 16384;
    po_win_df.spec_window_m = 16;
    po_win_df.kv_fp8_or_q8 = true;
    po_win_df.drafter_vram_bytes = 640ull * 1024 * 1024;  // z-lab Gemma 4 31B DFlash VTQ_T3 + INT8 KV (~0.62 GiB)
    const auto sp_win_df = axd::plan::build_split_plan(spec, card_win, po_win_df);
    AXD_EXPECT(sp_win_df.host_pinned_dma_bytes == 0 && sp_win_df.host_avx2_ram_bytes == 0 &&
                   sp_win_df.attn_layers_in_vram == 60 && sp_win_df.ffn_vram_ratio >= 0.999 &&
                   sp_win_df.drafter_vram_bytes == po_win_df.drafter_vram_bytes,
               "Gemma 4 31B win16g-dflash + DFlash VTQ_T3 + 16K INT8 KV fits 100% Full-VRAM on 16GB Windows WDDM");

    axd::plan::PlanOptions po_win_ar;
    po_win_ar.max_context = 32768;
    po_win_ar.spec_window_m = 1;
    po_win_ar.kv_fp8_or_q8 = true;
    po_win_ar.drafter_vram_bytes = 0;
    const auto sp_win_ar = axd::plan::build_split_plan(spec, card_win, po_win_ar);
    AXD_EXPECT(sp_win_ar.host_pinned_dma_bytes == 0 && sp_win_ar.host_avx2_ram_bytes == 0 &&
                   sp_win_ar.attn_layers_in_vram == 60 && sp_win_ar.ffn_vram_ratio >= 0.999,
               "Gemma 4 31B win16g-dflash Pure AR + 32K INT8 KV fits 100% Full-VRAM on 16GB Windows WDDM");

    const auto card_lin = axd::plan::make_preset_card("rtx5060ti-16g");
    axd::plan::PlanOptions po_lin_df = po_win_df;
    po_lin_df.max_context = 32768;
    const auto sp_lin_df = axd::plan::build_split_plan(spec, card_lin, po_lin_df);
    AXD_EXPECT(sp_lin_df.host_pinned_dma_bytes == 0 && sp_lin_df.host_avx2_ram_bytes == 0 &&
                   sp_lin_df.attn_layers_in_vram == 60 && sp_lin_df.ffn_vram_ratio >= 0.999 &&
                   sp_lin_df.drafter_vram_bytes == po_lin_df.drafter_vram_bytes,
               "Gemma 4 31B win16g-dflash + DFlash VTQ_T3 + 32K INT8 KV fits 100% Full-VRAM on 16GB Linux");
  }

  // 2) `win12g-dflash` (VTQ_T3 Attn/GlobFFN + VTQ_T2P5 LocFFN + VTQ_T3P5 Head, ~10.24 GiB):
  //    On 12GB RTX 5070 (30.7B dense + 32K INT8 KV), planner keeps 60/60 Attention + DFlash + >65% FFN in VRAM
  //    and streams only the remaining ~2 GiB FFN over PCIe 5.0 x16 DMA without OOM!
  {
    const auto spec = axd::model::make_preset_spec("gemma4-31b", T_T3, T_T2P5, T_T3P5, T_T3);
    const auto card_win = axd::plan::make_preset_card("rtx5070-12g-win");
    axd::plan::PlanOptions po_win;
    po_win.max_context = 32768;
    po_win.spec_window_m = 1;
    po_win.kv_fp8_or_q8 = true;
    po_win.drafter_vram_bytes = 0;
    const auto sp_win = axd::plan::build_split_plan(spec, card_win, po_win);
    AXD_EXPECT(sp_win.attn_layers_in_vram == 60 && sp_win.ffn_vram_ratio >= 0.65 &&
                   sp_win.host_avx2_ram_bytes == 0 && sp_win.total_vram_used_bytes <= sp_win.usable_vram_budget,
               "Gemma 4 31B win12g-dflash + 32K INT8 KV runs 60/60 Attn + >65% FFN in VRAM on 12GB Windows WDDM");

    const auto card_lin = axd::plan::make_preset_card("rtx5070-12g");
    axd::plan::PlanOptions po_lin = po_win;
    po_lin.spec_window_m = 16;
    po_lin.drafter_vram_bytes = 640ull * 1024 * 1024;
    const auto sp_lin = axd::plan::build_split_plan(spec, card_lin, po_lin);
    AXD_EXPECT(sp_lin.attn_layers_in_vram == 60 && sp_lin.ffn_vram_ratio >= 0.65 &&
                   sp_lin.drafter_vram_bytes == po_lin.drafter_vram_bytes &&
                   sp_lin.total_vram_used_bytes <= sp_lin.usable_vram_budget,
               "Gemma 4 31B win12g-dflash + DFlash VTQ_T3 + 32K INT8 KV keeps 60/60 Attn + DFlash in VRAM on 12GB Linux");
  }

  // 3) Pure NVFP4 + DFlash NVFP4 + 256K INT8 KV fits 100% Full-VRAM on RTX 5090 32GB & DGX Spark 128GB!
  {
    const auto spec = axd::model::make_preset_spec("gemma4-31b", T_NVFP4, T_NVFP4, T_NVFP4, T_NVFP4);
    axd::plan::PlanOptions po;
    po.max_context = 262144;
    po.spec_window_m = 16;
    po.kv_fp8_or_q8 = true;
    po.drafter_vram_bytes = 1024ull * 1024 * 1024;  // Gemma 4 31B DFlash NVFP4 + INT8 KV (~0.85 GiB)
    for (const char* cname : {"rtx5090-32g", "dgx-spark-128g"}) {
      const auto sp = axd::plan::build_split_plan(spec, axd::plan::make_preset_card(cname), po);
      AXD_EXPECT(sp.host_pinned_dma_bytes == 0 && sp.host_avx2_ram_bytes == 0 &&
                     sp.attn_layers_in_vram == 60 && sp.ffn_vram_ratio >= 0.999,
                 "Gemma 4 31B Pure NVFP4 + DFlash NVFP4 + 256K INT8 KV fits 100% Full-VRAM on flagship Blackwell");
    }
  }

  std::printf(" [PASS] v0.3.0 Gemma 4 31B Consumer Blackwell Presets (Win16G-DFlash 16K/32K, Win12G-DFlash 32K, 5090/Spark 256K)\n");
}

void set_test_env_var(const char* k, const char* v) {
#if defined(_WIN32)
  (void)_putenv_s(k, v ? v : "");
#else
  if (v && *v) (void)setenv(k, v, 1);
  else (void)unsetenv(k);
#endif
}

void test_v030_community_ergonomics_and_defaults() {
  const char* prev_bxd = std::getenv("BXD_DEFAULT_MAX_TOKENS");
  const char* prev_vxd = std::getenv("VXD_DEFAULT_MAX_TOKENS");
  const std::string saved_bxd = prev_bxd ? std::string(prev_bxd) : std::string();
  const std::string saved_vxd = prev_vxd ? std::string(prev_vxd) : std::string();

  set_test_env_var("BXD_DEFAULT_MAX_TOKENS", nullptr);
  set_test_env_var("VXD_DEFAULT_MAX_TOKENS", nullptr);
  AXD_EXPECT(axd::server::resolve_default_max_tokens() == 4096,
             "OpenAI server default max_tokens is 4096 when unset (prevents thinking truncation)");

  set_test_env_var("BXD_DEFAULT_MAX_TOKENS", "8192");
  AXD_EXPECT(axd::server::resolve_default_max_tokens() == 8192,
             "BXD_DEFAULT_MAX_TOKENS overrides default max_tokens cleanly");

  set_test_env_var("BXD_DEFAULT_MAX_TOKENS", "invalid");
  AXD_EXPECT(axd::server::resolve_default_max_tokens() == 4096,
             "Invalid BXD_DEFAULT_MAX_TOKENS falls back safely to 4096");

  set_test_env_var("BXD_DEFAULT_MAX_TOKENS", "99999999");
  AXD_EXPECT(axd::server::resolve_default_max_tokens() == 1048576,
             "Huge BXD_DEFAULT_MAX_TOKENS clamps cleanly at 1048576");

  set_test_env_var("BXD_DEFAULT_MAX_TOKENS", saved_bxd.empty() ? nullptr : saved_bxd.c_str());
  set_test_env_var("VXD_DEFAULT_MAX_TOKENS", saved_vxd.empty() ? nullptr : saved_vxd.c_str());

  std::printf(" [PASS] v0.3.0 Community Ergonomics (Default max_tokens=4096 + BXD_DEFAULT_MAX_TOKENS override/clamp)\n");
}

void test_v030_dgx_spark_unified_and_dflash_m32() {
  const uint32_t T_NVFP4 = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
  const auto spark = axd::plan::make_preset_card("dgx-spark-128g");
  AXD_EXPECT(spark.is_unified && !spark.is_wddm && spark.cc_major == 12 && spark.cc_minor == 1 &&
                 spark.vram_total_bytes == (128ull << 30),
             "dgx-spark-128g marks Unified LPDDR5X sm_121a 128 GiB envelope");

  // Muse-Glimmer-1.5-30B Pure NVFP4 + DFlash-2 NVFP4 (M=32) + 50L Vision Full-VRAM at 256K & 512K INT8 KV!
  const auto muse_nv = axd::model::make_preset_spec("muse-glimmer-30b", T_NVFP4, T_NVFP4, T_NVFP4, T_NVFP4);
  for (int ctx_test : {262144, 524288}) {
    axd::plan::PlanOptions po;
    po.max_context = ctx_test;
    po.spec_window_m = 32;
    po.kv_fp8_or_q8 = true;
    po.drafter_vram_bytes = 1880ull * 1024 * 1024;
    po.vision_vram_bytes = 1900ull * 1024 * 1024;
    const auto sp = axd::plan::build_split_plan(muse_nv, spark, po);
    AXD_EXPECT(sp.host_pinned_dma_bytes == 0 && sp.host_avx2_ram_bytes == 0 &&
                   sp.attn_layers_in_vram == 52 && sp.ffn_vram_ratio == 1.0 &&
                   sp.total_vram_used_bytes <= (26ull << 30),
               "Muse-Glimmer 30B Pure NVFP4 + DFlash-2 NVFP4 (M=32) + 50L Vision + 256K/512K INT8 KV stays <26 GiB Full-Unified-RAM on DGX Spark");
  }

#if defined(AXD_HAVE_CUDA)
  static_assert(axd::engine::kMaxSpecWindow == 32, "kMaxSpecWindow must support single-read NP=4 M=32 SpecTree");
  static_assert(axd::spec::DFlashProposal::kMaxDraft == 31, "DFlashProposal::kMaxDraft must be 31");
  static_assert(sizeof(axd::spec::DFlashProposal) <= 4096, "DFlashProposal D2H payload must fit in one 4 KiB page");
  axd::spec::DFlashProposal prop{};
  AXD_EXPECT(prop.n_draft == 0 && axd::spec::DFlashProposal::kRootTopK == 16 &&
                 axd::spec::DFlashProposal::kStep1TopK == 8 && axd::spec::DFlashProposal::kStep2TopK == 6,
             "DFlashProposal M=32 multi-branch ranks initialized cleanly");
#endif

  std::printf(" [PASS] v0.3.0 DGX Spark (GB10 sm_121a) 256K/512K Co-Resident NVFP4+DF2+Vision & M=32 SpecTree Invariants\n");
}

void test_v030_pr5_p1_regressions() {
  // 1) P1 #3: Gemma 4 multimodal image span chunk-boundary planning, oversized span guard, & 1,089-tok SWA=1024 mask parity
  {
    std::vector<float> dummy_emb(2048 * 4, 0.25f);

    // (a) Oversized Gemma 4 image span (`266 > pf_chunk_cap = 256`, e.g. BXD_MAX_BATCH=256 w/ un-clamped 266-tok span)
    //     must fail fast instead of silently splitting bidirectional intra-image SWA attention!
    const axd::engine::MultimodalEmbedSpan sp_266{6, 266, dummy_emb.data(), 4, 266 * 4};
    bool threw_oversized = false;
    try {
      axd::engine::validate_prefill_mm_spans(
          axd::model::Family::Gemma4, 4, 273, /*pf_chunk_cap=*/256,
          std::span<const axd::engine::MultimodalEmbedSpan>(&sp_266, 1));
    } catch (const std::exception&) {
      threw_oversized = true;
    }
    AXD_EXPECT(threw_oversized, "Gemma 4 validate_prefill_mm_spans rejects image span > pf_chunk_cap cleanly");

    // (b) BXD_MAX_BATCH=512 with 300 text tokens + <|image|> + 266 image tokens + <image|> (total 568):
    //     must trim chunk 0 at offset 301 and keep all 266 image tokens together in chunk 1 (`301 + 267`).
    const axd::engine::MultimodalEmbedSpan sp_cross512{301, 266, dummy_emb.data(), 4, 266 * 4};
    const size_t c0_512 = axd::engine::plan_prefill_chunk_size(
        axd::model::Family::Gemma4, 0, 568, 0, /*pf_chunk_cap=*/512, /*l2_adaptive=*/false,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_cross512, 1));
    const size_t c1_512 = axd::engine::plan_prefill_chunk_size(
        axd::model::Family::Gemma4, c0_512, 568, static_cast<int>(c0_512), /*pf_chunk_cap=*/512, /*l2_adaptive=*/false,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_cross512, 1));
    AXD_EXPECT(c0_512 == 301 && c1_512 == 267,
               "Gemma 4 pf_chunk_cap=512 trims preceding text chunk and keeps 266-token image unsplit");

    // (c) DGX Spark GB10 (`pf_chunk_cap = 2048`, `l2_adaptive_pf_chunk = true`, `step_cap = 1024` for `seq_len < 24K`)
    //     with 5 text tokens + <|image|> + 1,089 image tokens (`--vision-tokens 1120`) + <image|> (total 1,096):
    //     chunk 0 trims to `6`, and chunk 1 promotes `step_cap` -> `2048` so all `1,089` image tokens stay in ONE chunk!
    const axd::engine::MultimodalEmbedSpan sp_gb10_1089{6, 1089, dummy_emb.data(), 4, 1089 * 4};
    axd::engine::validate_prefill_mm_spans(
        axd::model::Family::Gemma4, 4, 1096, /*pf_chunk_cap=*/2048,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_gb10_1089, 1));
    const size_t c0_gb10 = axd::engine::plan_prefill_chunk_size(
        axd::model::Family::Gemma4, 0, 1096, 0, /*pf_chunk_cap=*/2048, /*l2_adaptive=*/true,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_gb10_1089, 1));
    const size_t c1_gb10 = axd::engine::plan_prefill_chunk_size(
        axd::model::Family::Gemma4, c0_gb10, 1096, static_cast<int>(c0_gb10), /*pf_chunk_cap=*/2048, /*l2_adaptive=*/true,
        std::span<const axd::engine::MultimodalEmbedSpan>(&sp_gb10_1089, 1));
    AXD_EXPECT(c0_gb10 == 6 && c1_gb10 == 1090,
               "GB10 l2_adaptive_pf_chunk promotes step_cap 1024->2048 at image boundary to keep 1,089-tok image intact");

    // (d) P1 #4 Host Invariants: `skip_lm_head = true` intermediate 5-token prefill chunk is BOTH barred from
    //     decode CUDA Graph capture (`can_use_full_vram_decode_graph == false`) AND strictly distinct in `DecodeGraphKey`
    //     from a 5-token final prefill (`skip_lm_head = false`).
    AXD_EXPECT(!axd::engine::can_use_full_vram_decode_graph(
                   /*is_prefill_chunk=*/false, /*skip_lm_head=*/true, /*has_offload_slices=*/false,
                   /*has_mm_spans=*/false, /*M=*/5, /*has_step_meta_buffers=*/true),
               "Intermediate prefill chunk (skip_lm_head=true) never enters decode CUDA Graph cache");
    AXD_EXPECT(axd::engine::can_use_full_vram_decode_graph(
                   /*is_prefill_chunk=*/false, /*skip_lm_head=*/false, /*has_offload_slices=*/false,
                   /*has_mm_spans=*/false, /*M=*/5, /*has_step_meta_buffers=*/true),
               "Final Full-VRAM M<=32 step (skip_lm_head=false) remains eligible for CUDA Graph capture");
    const auto k_inter = axd::engine::make_decode_graph_key(
        5, false, false, false, /*last_token_logits_only=*/true, false, false, false, false, 0,
        /*skip_lm_head=*/true, /*has_vision_bidir=*/false);
    const auto k_final = axd::engine::make_decode_graph_key(
        5, false, false, false, /*last_token_logits_only=*/true, false, false, false, false, 0,
        /*skip_lm_head=*/false, /*has_vision_bidir=*/false);
    const auto k_vbid = axd::engine::make_decode_graph_key(
        5, false, false, false, /*last_token_logits_only=*/true, false, false, false, false, 0,
        /*skip_lm_head=*/false, /*has_vision_bidir=*/true);
    AXD_EXPECT(!(k_inter == k_final) && !(k_final == k_vbid),
               "DecodeGraphKey distinguishes skip_lm_head and has_vision_bidir");

    // (e) Exact Gemma 4 Local-SWA (`sliding_window = 1024`) + `1,089`-token image (`[6, 1095)`) mask check:
    //     Must enforce `AND(|pq - t| < 1024, (t <= pq) || same_image)` across all 1,096 x 1,096 pairs!
    //     In particular, `pq = 1094` (last image token, `img_idx = 1088`) must BLOCK `t = 6..70` (`img_idx = 0..64`)
    //     and ALLOW `t = 71..1094` (`img_idx = 65..1088`); `pq = 6` (`img_idx = 0`) must ALLOW `t = 6..1029` and BLOCK `t = 1030..1094`.
    constexpr int kSeq = 1096;
    constexpr int kWin = 1024;
    std::vector<int> vbid(kSeq, -1);
    for (int i = 6; i < 6 + 1089; ++i) vbid[static_cast<size_t>(i)] = 0;
    int mask_mismatches = 0;
    for (int pq = 0; pq < kSeq; ++pq) {
      const int mp = std::max(0, pq - kWin + 1);
      int cta_end = std::min(kSeq, pq + 1);
      if (vbid[static_cast<size_t>(pq)] >= 0) {
        const int win_end = std::min(kSeq, pq + kWin);
        while (cta_end < win_end && vbid[static_cast<size_t>(cta_end)] == vbid[static_cast<size_t>(pq)]) ++cta_end;
      }
      for (int t = 0; t < kSeq; ++t) {
        const bool got = axd::model::gemma4_flash_prefill_mask_allows(
            t, pq, mp, cta_end, vbid[static_cast<size_t>(pq)], vbid[static_cast<size_t>(t)], /*is_sliding=*/true, kWin);
        const bool same_img = (vbid[static_cast<size_t>(pq)] >= 0 && vbid[static_cast<size_t>(pq)] == vbid[static_cast<size_t>(t)]);
        const bool in_swa = (t > pq - kWin) && (t < pq + kWin);
        const bool expected = in_swa && ((t <= pq) || same_img);
        if (got != expected) ++mask_mismatches;
      }
    }
    AXD_EXPECT(mask_mismatches == 0,
               "Gemma 4 1,089-tok image SWA=1024 mask matches AND(sliding_window, OR(causal, blockwise)) across 1,201,216 pairs");
  }

#if defined(AXD_HAVE_CUDA)
  // 2) P1 #1: Production `build_dflash_verification_tree` + `verify_specinfer_tree_sample` at `T = 1.0`, `--spec-m 3`
  //    on the exact 2-step DFlash-1 counterexample (`q1 = (0.57, 0.43)`, `q2` Top-16 `mass = 0.20` w/ `0.90/0.10` split).
  //    Sample-dependent dynamic EV pruning previously biased `P(tok2 == 3 | tok1 == 1)` from `0.9000` -> `0.9902`!
  {
    constexpr int V = 8;
    constexpr int kTopK = 2;
    const float temp = 1.0f;
    // Node 0 (`root = 0`) -> target P(1)=0.57, P(2)=0.43; Node 1 (`tok1 = 1`) -> target P(3)=0.90, P(4)=0.10!
    float logits[3 * V];
    for (float& v : logits) v = -30.0f;
    logits[0 * V + 1] = std::log(0.57f);
    logits[0 * V + 2] = std::log(0.43f);
    logits[1 * V + 3] = std::log(0.90f);
    logits[1 * V + 4] = std::log(0.10f);
    logits[2 * V + 5] = 0.0f;

    const int32_t sparse_ids[2 * kTopK] = {1, 2, 3, 4};
    const float sparse_probs[2 * kTopK] = {0.57f, 0.43f, 0.90f, 0.10f};
    const float u0_pos0 = std::log(0.57f), u1_pos0 = std::log(0.43f);
    const float u0_pos1 = std::log(0.90f), u1_pos1 = std::log(0.10f);
    const float mass0 = 1.00f, mass1 = 0.20f;
    const float p_best0 = 0.57f, p_best1 = 0.20f * 0.90f;  // 0.18f > 0.85 * 0.20 = 0.17f!

    std::mt19937_64 rng(20261222ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int trials = 160000;
    int tok1_hits = 0;
    int tok2_is_3 = 0;
    bool all_chains_unpruned = true;

    axd::engine::TreeWindow tree;
    std::vector<axd::spec::JsonGrammarState> node_states;
    std::vector<int32_t> node_stoch;
    std::vector<int32_t> acc;

    for (int t = 0; t < trials; ++t) {
      const int c0 = (u01(rng) < 0.57) ? 0 : 1;
      const int c1 = (u01(rng) < 0.90) ? 0 : 1;

      axd::spec::DFlashProposal prop{};
      for (int i = 0; i < axd::spec::DFlashProposal::kRootTopK; ++i) prop.root_rank_tok[i] = -1;
      for (int i = 0; i < axd::spec::DFlashProposal::kStep1TopK; ++i) prop.step1_rank_tok[i] = -1;
      for (int i = 0; i < axd::spec::DFlashProposal::kStep2TopK; ++i) prop.step2_rank_tok[i] = -1;
      for (int i = 0; i < axd::spec::DFlashProposal::kStep3TopK; ++i) prop.step3_rank_tok[i] = -1;
      for (int i = 0; i < axd::spec::DFlashProposal::kMaxDraft; ++i) {
        prop.alt_tok[i] = -1;
        prop.alt_cont1[i] = -1;
        prop.alt_cont2[i] = -1;
      }
      prop.n_draft = 2;

      // Exact `k_dflash1_build_proposal` formulas (`dflash_drafter.cu:1256-1304`):
      const float u_c0 = (c0 == 0) ? u0_pos0 : u1_pos0;
      const float u_s0 = (c0 == 0) ? u1_pos0 : u0_pos0;
      prop.toks[0] = sparse_ids[c0];
      prop.probs[0] = std::max(p_best0 * std::exp(u_c0 - u0_pos0), std::min(mass0, 0.85f * mass0));
      prop.alt_tok[0] = sparse_ids[1 - c0];
      prop.alt_prob[0] = p_best0 * std::exp(u_s0 - u0_pos0);
      prop.root_rank_tok[0] = prop.toks[0];
      prop.root_rank_prob[0] = prop.probs[0];
      prop.root_rank_tok[1] = prop.alt_tok[0];
      prop.root_rank_prob[1] = prop.alt_prob[0];

      const float u_c1 = (c1 == 0) ? u0_pos1 : u1_pos1;
      const float u_s1 = (c1 == 0) ? u1_pos1 : u0_pos1;
      prop.toks[1] = sparse_ids[2 + c1];
      prop.probs[1] = std::max(p_best1 * std::exp(u_c1 - u0_pos1), std::min(mass1, 0.85f * mass1));
      prop.alt_tok[1] = sparse_ids[2 + (1 - c1)];
      prop.alt_prob[1] = p_best1 * std::exp(u_s1 - u0_pos1);
      prop.step1_rank_tok[0] = prop.toks[1];
      prop.step1_rank_prob[0] = prop.probs[1];
      prop.step1_rank_tok[1] = prop.alt_tok[1];
      prop.step1_rank_prob[1] = prop.alt_prob[1];

      axd::spec::DFlashTreeBuildInput tbi;
      tbi.cur_tok = 0;
      tbi.win_budget = 3;  // `--spec-m 3`
      tbi.greedy = false;  // `--temp 1.0`
      tbi.force_full_chain = false;
      tbi.dms = 1.0;

      int prim_len = 0, er_leaf = -1, er_step = -1;
      axd::spec::build_dflash_verification_tree(
          prop, tbi, [](int32_t) { return false; }, [](int) { return 1.0; },
          tree, node_states, node_stoch, prim_len, er_leaf, er_step);
      if (prim_len != 2 || tree.tokens.size() != 3 || node_stoch[1] != 0 || node_stoch[2] != 1) {
        all_chains_unpruned = false;
      }

      // Dynamic `target_logits` row 1 depends on `tree.tokens[1]` (1 vs 2):
      float step_logits[3 * V];
      std::memcpy(step_logits, logits, sizeof(logits));
      if (tree.tokens[1] != 1) {
        for (int v = 0; v < V; ++v) step_logits[1 * V + v] = -30.0f;
        step_logits[1 * V + 6] = 0.0f;
      }

      int32_t bonus = -1;
      axd::spec::verify_specinfer_tree_sample(
          tree, step_logits, V, temp, node_stoch.data(),
          sparse_ids, sparse_probs, kTopK, nullptr,
          er_leaf, er_step, 10, [](int32_t) { return false; }, rng, acc, bonus);

      const int32_t out1 = (acc.size() >= 2) ? tree.tokens[static_cast<size_t>(acc[1])] : bonus;
      if (out1 == 1 && acc.size() >= 2 && acc[1] == 1) {
        ++tok1_hits;
        const int32_t out2 = (acc.size() >= 3) ? tree.tokens[static_cast<size_t>(acc[2])] : bonus;
        if (out2 == 3) ++tok2_is_3;
      }
    }

    const double emp_p3 = (tok1_hits > 0) ? (static_cast<double>(tok2_is_3) / tok1_hits) : 0.0;
    AXD_EXPECT(all_chains_unpruned && tok1_hits > 80000 && std::fabs(emp_p3 - 0.90) < 0.007,
               "DFlash-1 T=1.0 dynamic tree builder preserves unpruned chain & exact 0.90 target probability");
    std::printf(" [PASS] v0.3.0 P1 #1 DFlash-1 T=1.0 Unbiasedness (160K trials: emp_P(3|1)=%.4f vs 0.9000, unpruned=%d)\n",
                emp_p3, all_chains_unpruned ? 1 : 0);
  }

  // 3) P1 #4 & P1 #3 Live GPU Verification (when a CUDA GPU is present):
  //    (a) CUDA Graph cache collision test (`2x` [5 text + 64 image] prefill -> `reset_kv()` -> `3x` [5 text only] prefill
  //        with `last_logits_out == nullptr` vs `BXD_DISABLE_CUDA_GRAPH=1` reference).
  //    (b) Live Gemma 4 Layer-0 SWA bidirectional intra-image attention vs causal text prefix (`M = 10 < 16` & `M = 24 >= 16`).
  int n_cuda_dev = 0;
  if (cudaGetDeviceCount(&n_cuda_dev) == cudaSuccess && n_cuda_dev > 0) {
    const char* prev_mb = std::getenv("BXD_MAX_BATCH");
    const char* prev_ng = std::getenv("BXD_DISABLE_CUDA_GRAPH");
    const std::string saved_mb = prev_mb ? std::string(prev_mb) : std::string();
    const std::string saved_ng = prev_ng ? std::string(prev_ng) : std::string();

    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 256, 512, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/64, /*use_gpu_encoder=*/false);
    axd::plan::PlanOptions po;
    po.max_context = 512;
    po.spec_window_m = 16;
    po.kv_fp8_or_q8 = true;
    const auto full_plan = axd::plan::build_split_plan(syn.spec, axd::plan::make_preset_card("rtx3090-24g"), po);

    axd::engine::EngineConfig ecfg;
    ecfg.device = 0;
    ecfg.max_context = 512;

    set_test_env_var("BXD_MAX_BATCH", "256");
    set_test_env_var("BXD_DISABLE_CUDA_GRAPH", "1");
    axd::engine::HybridDenseEngine eng_nograph(syn, full_plan, ecfg);

    set_test_env_var("BXD_DISABLE_CUDA_GRAPH", nullptr);
    axd::engine::HybridDenseEngine eng_graph(syn, full_plan, ecfg);

    set_test_env_var("BXD_MAX_BATCH", saved_mb.empty() ? nullptr : saved_mb.c_str());
    set_test_env_var("BXD_DISABLE_CUDA_GRAPH", saved_ng.empty() ? nullptr : saved_ng.c_str());

    // Probe whether this binary includes a runnable cubin/PTX for Device 0 (e.g. skip live kernel run cleanly when a
    // `-DBXD_CUDA_ARCH=120a-real` Blackwell-only binary runs host tests on an Ampere/Ada CI or dev machine).
    (void)cudaGetLastError();
    const int32_t probe_toks[2] = {1, 2};
    (void)eng_nograph.prefill(probe_toks, nullptr);
    const cudaError_t probe_err = cudaGetLastError();
    if (probe_err == cudaErrorNoKernelImageForDevice || probe_err == cudaErrorInvalidDeviceFunction) {
      cudaDeviceProp dprop{};
      (void)cudaGetDeviceProperties(&dprop, 0);
      std::printf(" [SKIP] Live GPU kernel subtest skipped (binary compiled for Blackwell cubin, local GPU is %s sm_%d%d)\n",
                  dprop.name, dprop.major, dprop.minor);
    } else {
      AXD_EXPECT(probe_err == cudaSuccess, "Live GPU synthetic Gemma 4 prefill probe succeeded");

      // Exact Codex P1 #4 reproduction:
      // 5 prefix tokens (`0..4`) + 252 image tokens (`5 + 252 > 256` -> trims chunk 0 to `5` tokens with `skip_lm_head = true`!).
      std::vector<int32_t> mm_prompt(5 + 252 + 1, 7);
      for (int i = 0; i < 5; ++i) mm_prompt[static_cast<size_t>(i)] = 10 + i;
      std::vector<float> img_emb(252 * 256, 0.05f);
      for (size_t i = 0; i < img_emb.size(); ++i) {
        img_emb[i] = 0.08f * std::sin(0.013f * static_cast<float>(i));
      }
      const axd::engine::MultimodalEmbedSpan mm_sp{5, 252, img_emb.data(), 256, img_emb.size()};
      for (int rep = 0; rep < 2; ++rep) {
        eng_nograph.reset_kv();
        eng_graph.reset_kv();
        const int32_t t_ng = eng_nograph.prefill(
            mm_prompt, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&mm_sp, 1));
        const int32_t t_gr = eng_graph.prefill(
            mm_prompt, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&mm_sp, 1));
        AXD_EXPECT(t_gr == t_ng, "Gemma 4 chunked multimodal prefill matches BXD_DISABLE_CUDA_GRAPH=1");
      }

      // Now prefill distinct 5-token text-only prompts (`last_logits_out == nullptr`) across 3 repetitions (eager + capture + replay):
      const int32_t txt_a[5] = {2, 19, 31, 44, 53};
      const int32_t txt_b[5] = {61, 14, 27, 8, 39};
      eng_nograph.reset_kv();
      const int32_t ref_a = eng_nograph.prefill(txt_a, nullptr);
      eng_nograph.reset_kv();
      const int32_t ref_b = eng_nograph.prefill(txt_b, nullptr);

      bool graph_matches_all = true;
      for (int rep = 0; rep < 3; ++rep) {
        eng_graph.reset_kv();
        if (eng_graph.prefill(txt_a, nullptr) != ref_a) graph_matches_all = false;
        eng_graph.reset_kv();
        if (eng_graph.prefill(txt_b, nullptr) != ref_b) graph_matches_all = false;
      }
      AXD_EXPECT(graph_matches_all,
                 "5-token final prefill never collides with 5-token skip_lm_head intermediate prefill CUDA Graph");

      // Verify Gemma 4 Layer-0 SWA bidirectional intra-image attention even on compact `M = 10 < 16` chunks:
      const int32_t tap_l0[1] = {0};
      std::vector<uint16_t> tap_a(10 * 256, 0), tap_b(10 * 256, 0);
      eng_nograph.configure_target_taps(tap_l0, [&](const uint16_t* d_taps, int, int cnt) {
        (void)cudaMemcpy(tap_a.data(), d_taps, static_cast<size_t>(cnt) * 256 * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      });
      const int32_t short_mm[10] = {3, 4, 9, 9, 9, 9, 9, 9, 5, 6};
      std::vector<float> short_img_a(6 * 256, 0.0f);
      for (size_t i = 0; i < short_img_a.size(); ++i) short_img_a[i] = 0.15f * std::cos(0.03f * static_cast<float>(i));
      std::vector<float> short_img_b = short_img_a;
      for (int d = 0; d < 256; ++d) short_img_b[5 * 256 + d] = -0.35f * std::sin(0.07f * static_cast<float>(d) + 1.0f);

      const axd::engine::MultimodalEmbedSpan sp_a{2, 6, short_img_a.data(), 256, short_img_a.size()};
      const axd::engine::MultimodalEmbedSpan sp_b{2, 6, short_img_b.data(), 256, short_img_b.size()};
      eng_nograph.reset_kv();
      (void)eng_nograph.prefill(short_mm, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&sp_a, 1));

      eng_nograph.configure_target_taps(tap_l0, [&](const uint16_t* d_taps, int, int cnt) {
        (void)cudaMemcpy(tap_b.data(), d_taps, static_cast<size_t>(cnt) * 256 * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      });
      eng_nograph.reset_kv();
      (void)eng_nograph.prefill(short_mm, nullptr, std::span<const axd::engine::MultimodalEmbedSpan>(&sp_b, 1));
      eng_nograph.configure_target_taps(tap_l0, {});

      int diff_text_pos1 = 0;
      int diff_img_pos2 = 0;
      for (int d = 0; d < 256; ++d) {
        if (tap_a[1 * 256 + d] != tap_b[1 * 256 + d]) ++diff_text_pos1;
        if (tap_a[2 * 256 + d] != tap_b[2 * 256 + d]) ++diff_img_pos2;
      }
      AXD_EXPECT(diff_text_pos1 == 0 && diff_img_pos2 > 32,
                 "Gemma 4 Layer-0 SWA attends bidirectionally inside image span [2,8) (even M<16) while keeping text pos 1 causal");
      std::printf(" [PASS] v0.3.0 P1 #3/#4 Live GPU CUDA Graph Key Isolation & Gemma 4 Bidirectional Image SWA (text_diff=%d, img0_diff=%d/256)\n",
                  diff_text_pos1, diff_img_pos2);
    }
  }
#endif

  std::printf(" [PASS] v0.3.0 PR #5 P1 Regressions (Gemma 4 Image Chunk Boundaries, DFlash T>0 Unbiasedness, CUDA Graph Key)\n");
}

void test_v040_host_paged_kv_nvfp4_ple_lora_split_and_ssrf() {
  namespace fs = std::filesystem;

  // 1) Paged KV + Radix CoW Shared-Prefix Cache + SWA Snapshots + fork_slot + LRU Eviction
  {
    axd::engine::KvPagePool pool(/*max_slots=*/4, /*total_pages=*/16, /*max_pages_per_slot=*/16,
                                 /*has_swa_layers=*/false, /*num_swa_snapshots=*/0);
    AXD_EXPECT(pool.total_pages() == 16 && pool.max_slots() == 4, "KvPagePool initialized 16x64-tok pages across 4 slots");

    std::vector<int32_t> sys_prompt(150);
    for (int i = 0; i < 150; ++i) sys_prompt[static_cast<size_t>(i)] = 100 + i;

    std::vector<axd::engine::KvPageCopyOp> copies;
    AXD_EXPECT(pool.ensure_capacity(0, 150, &copies) && copies.empty(), "Slot 0 allocates 3 fresh pages for 150 tokens");
    pool.commit_tokens(0, sys_prompt);
    pool.release_slot(0);

    const auto st_after_rel = pool.stats();
    AXD_EXPECT(st_after_rel.active_pinned_pages == 0 && st_after_rel.cached_evictable_pages == 2,
               "Released Slot 0 keeps 2 completed 64-token pages in evictable Radix prefix cache");

    // Two concurrent requests sharing the first 140 tokens of `sys_prompt`:
    std::vector<int32_t> req1 = sys_prompt;
    req1.resize(140);
    req1.push_back(901);
    req1.push_back(902);
    std::vector<int32_t> req2 = sys_prompt;
    req2.resize(140);
    req2.push_back(903);
    req2.push_back(904);

    const auto m1 = pool.match_and_bind_prefix(1, req1);
    const auto m2 = pool.match_and_bind_prefix(2, req2);
    AXD_EXPECT(m1.matched_tokens == 128 && m2.matched_tokens == 128,
               "Concurrent Slots 1 & 2 both reuse 2 full 64-token Radix pages with zero duplicate Global KV");

    // Append tokens onto Slot 1 & Slot 2 (isolates mutated tail page [2] per slot while sharing full pages [0,1]!)
    AXD_EXPECT(pool.ensure_capacity(1, static_cast<int>(req1.size()), &copies), "Slot 1 extends capacity");
    pool.commit_tokens(1, std::span<const int32_t>(req1).subspan(static_cast<size_t>(m1.matched_tokens)));
    AXD_EXPECT(pool.ensure_capacity(2, static_cast<int>(req2.size()), &copies), "Slot 2 extends capacity");
    pool.commit_tokens(2, std::span<const int32_t>(req2).subspan(static_cast<size_t>(m2.matched_tokens)));
    AXD_EXPECT(pool.slot_page_table(1)[0] == pool.slot_page_table(2)[0] &&
                   pool.slot_page_table(1)[1] == pool.slot_page_table(2)[1] &&
                   pool.slot_page_table(1)[2] != pool.slot_page_table(2)[2],
               "CoW shares full pages [0,1] across concurrent slots while isolating mutated tail page [2]");

    // Fork Slot 1 -> Slot 3 (`n > 1` multi-completion sharing):
    std::vector<axd::engine::KvPageCopyOp> fork_copies;
    AXD_EXPECT(pool.fork_slot(1, 3, &fork_copies), "fork_slot(1 -> 3) succeeds");
    AXD_EXPECT(pool.slot_seq_len(3) == pool.slot_seq_len(1) &&
                   pool.slot_page_table(3)[0] == pool.slot_page_table(1)[0] &&
                   pool.slot_page_table(3)[2] != pool.slot_page_table(1)[2] &&
                   fork_copies.size() == 1,
               "fork_slot shares full pages zero-copy and CoW-copies only the 1 partial tail page");

    pool.release_slot(1);
    pool.release_slot(2);
    pool.release_slot(3);

    // Trigger LRU Radix eviction by allocating all 16 pages for a brand-new 1024-token sequence in a 16-page pool:
    std::vector<int32_t> big_seq(1024, 777);
    AXD_EXPECT(pool.ensure_capacity(0, 1024, &copies), "LRU eviction reclaims cached Radix pages on demand");
    pool.commit_tokens(0, big_seq);
    AXD_EXPECT(pool.stats().radix_evictions >= 2, "KvPagePool records LRU Radix evictions accurately");
    pool.release_slot(0);

    // Hybrid SWA Radix snapshot matching (`has_swa_layers = true`):
    axd::engine::KvPagePool swa_pool(/*max_slots=*/4, /*total_pages=*/16, /*max_pages_per_slot=*/16,
                                     /*has_swa_layers=*/true, /*num_swa_snapshots=*/4);
    std::vector<int32_t> pfx128(sys_prompt.begin(), sys_prompt.begin() + 128);
    AXD_EXPECT(swa_pool.ensure_capacity(0, 128, nullptr), "SWA pool Slot 0 allocates 2 pages");
    swa_pool.commit_tokens(0, pfx128);
    const int snap_idx = swa_pool.allocate_or_update_swa_snapshot(0);
    swa_pool.release_slot(0);
    const auto m_swa = swa_pool.match_and_bind_prefix(1, req1);
    AXD_EXPECT(snap_idx >= 0 && m_swa.matched_tokens == 128 && m_swa.swa_snapshot_idx == snap_idx,
               "Hybrid SWA Radix match binds 128-tok pages and restores matching SWA ring snapshot slot");
    swa_pool.release_slot(1);
  }

  // 2) 4-Bit NVFP4 & NVFP4+FWHT-128 KV Mode Parsing, Planner Footprint (-44.6% vs INT8), & GoldenCpuReference
  {
    AXD_EXPECT(vx::parse_kv_mode_str("nvfp4") == vx::KvMode::NvFp4 &&
                   vx::parse_kv_mode_str("nvfp4_fwht") == vx::KvMode::NvFp4Fwht &&
                   vx::parse_kv_mode_str("int8") == vx::KvMode::Int8 &&
                   vx::parse_kv_mode_str("f16") == vx::KvMode::F16,
               "parse_kv_mode_str parses all 4 KV cache modes");

    const auto muse_spec = axd::model::make_preset_spec(
        "muse-glimmer-30b",
        static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
        static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5),
        static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4));
    const auto card = axd::plan::make_preset_card("rtx5080-16g");
    axd::plan::PlanOptions p_i8;
    p_i8.max_context = 262144;
    p_i8.drafter_vram_bytes = 0;
    p_i8.set_kv_mode(vx::KvMode::Int8);
    axd::plan::PlanOptions p_fp4 = p_i8;
    p_fp4.set_kv_mode(vx::KvMode::NvFp4Fwht);

    const auto sp_i8 = axd::plan::build_split_plan(muse_spec, card, p_i8);
    const auto sp_fp4 = axd::plan::build_split_plan(muse_spec, card, p_fp4);
    const double ratio = static_cast<double>(sp_fp4.kv_cache_vram_bytes) /
                         static_cast<double>(std::max<uint64_t>(1, sp_i8.kv_cache_vram_bytes));
    AXD_EXPECT(ratio > 0.50 && ratio < 0.58,
               "256K NVFP4+FWHT KV cache shrinks KV VRAM by ~44.6% vs INT8 KV");

    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 256, 512, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 32, false);
    axd::ref::GoldenCpuReference ref_f16(syn, 64, vx::KvMode::F16);
    axd::ref::GoldenCpuReference ref_fwht(syn, 64, vx::KvMode::NvFp4Fwht);
    std::vector<float> l16(64), l4(64);
    for (int32_t tk : {1, 9, 17, 25, 33, 41}) {
      ref_f16.forward_token(tk, l16.data());
      ref_fwht.forward_token(tk, l4.data());
    }
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int i = 0; i < 64; ++i) {
      dot += static_cast<double>(l16[i]) * l4[i];
      n1 += static_cast<double>(l16[i]) * l16[i];
      n2 += static_cast<double>(l4[i]) * l4[i];
    }
    const double cos_sim = dot / std::max(1e-12, std::sqrt(n1 * n2));
    AXD_EXPECT(cos_sim > 0.985, "GoldenCpuReference NVFP4+FWHT-128 KV maintains >0.985 cosine parity vs FP16 KV");
  }

  // 3) Vision Remote URL SSRF IP/Protocol Blocker & base64_encode Roundtrip
  {
    for (size_t len = 0; len <= 19; ++len) {
      std::vector<uint8_t> src(len);
      for (size_t i = 0; i < len; ++i) src[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFFu);
      const std::string b64 = axd::vision::base64_encode(src);
      const auto dec = axd::vision::base64_decode(b64);
      AXD_EXPECT(dec == src, "base64_encode <-> base64_decode exact roundtrip across padding lengths");
    }

    for (const char* blocked_ip : {
             "0.0.0.0", "0.1.2.3", "127.0.0.1", "127.255.255.254",
             "10.0.0.1", "10.255.255.255", "172.16.0.1", "172.31.255.254",
             "192.168.0.1", "192.168.255.254", "169.254.169.254", "169.254.0.1",
             "100.64.0.1", "100.127.255.254", "192.0.0.1", "192.0.2.1",
             "198.18.0.1", "198.51.100.1", "203.0.113.1", "224.0.0.1", "255.255.255.255",
             "::", "::1", "[::1]", "[::ffff:127.0.0.1]", "[::ffff:169.254.169.254]",
             "[::ffff:10.0.0.1]", "[64:ff9b::a9fe:a9fe]", "[64:ff9b::8.8.8.8]",
             "[2002:7f00:0001::1]", "[2001:0000:4136:e378:8000:63bf:3fff:fdd2]",
             "[2001:db8::1]", "[100::1]", "[fc00::1]", "[fd12:3456::1]",
             "[fe80::1]", "[fe80::1%eth0]", "[fec0::1]", "[ff02::1]"}) {
      AXD_EXPECT(!axd::vision::is_public_unicast_ip_literal(blocked_ip),
                 "SSRF IP classifier blocks private/loopback/IMDS/NAT64/ULA/link-local/multicast literal");
    }
    for (const char* public_ip : {
             "1.1.1.1", "8.8.8.8", "93.184.216.34",
             "2606:4700:4700::1111", "[2001:4860:4860::8888]", "[::ffff:93.184.216.34]"}) {
      AXD_EXPECT(axd::vision::is_public_unicast_ip_literal(public_ip),
                 "SSRF IP classifier allows public global unicast IPv4/IPv6 literal");
    }

    bool blocked_policy = false;
    try {
      (void)axd::vision::load_image_from_source("http://93.184.216.34/test.png", true, /*allow_remote_urls=*/false);
    } catch (const std::exception& e) {
      blocked_policy = (std::string(e.what()).find("disabled by server policy") != std::string::npos);
    }
    AXD_EXPECT(blocked_policy, "Remote HTTP(S) image URLs are disabled by default unless allow_remote_urls=true");

    bool blocked_imds = false;
    try {
      (void)axd::vision::load_image_from_source("http://169.254.169.254/latest/meta-data/", true, /*allow_remote_urls=*/true);
    } catch (const std::exception& e) {
      blocked_imds = (std::string(e.what()).find("SSRF protection blocked") != std::string::npos);
    }
    AXD_EXPECT(blocked_imds, "Cloud metadata 169.254.169.254 URL blocked immediately before TCP connect");
  }

  // 4) Gemma 4 Edge (`E2B` / `E4B`) Per-Layer Embeddings (`PLE`) + Upper KV-Shared Layers + Runtime GGUF `--lora`
  {
    const auto syn_ple = axd::ref::make_synthetic_gemma4_ple_fitq(
        /*n_layer=*/6, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/64, /*ple_dim=*/128,
        static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/32, /*num_kv_shared_layers=*/2, /*use_gpu_encoder=*/false);
    AXD_EXPECT(syn_ple.spec.has_ple() && syn_ple.spec.ple_dim == 128 &&
                   syn_ple.spec.count_kv_shared_layers() == 2 &&
                   syn_ple.spec.layers[4].kv_shared_from_layer == 3 &&
                   syn_ple.spec.layers[5].kv_shared_from_layer == 2,
               "Synthetic Gemma 4 Edge PLE model configures ple_dim=128 and 2 upper KV-shared layers (SWA+Global)");

    const fs::path lora_path = fs::temp_directory_path() /
                               vx::platform::utf8_path("bxd_lora_test_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    axd::model::write_synthetic_lora_gguf(lora_path, syn_ple.spec, /*rank=*/4, /*alpha=*/8.0f);

    const std::string spec_with_scale = vx::platform::path_to_utf8(lora_path) + ":0.75";
    const auto [parsed_p, parsed_sc] = axd::model::parse_lora_cli_spec(spec_with_scale);
    AXD_EXPECT(parsed_p == vx::platform::path_to_utf8(lora_path) && std::fabs(parsed_sc - 0.75f) < 1e-6f,
               "parse_lora_cli_spec preserves Windows drive colons while splitting trailing :scale");

    axd::model::BoundLoraSet lora_set;
    axd::model::append_lora_gguf(lora_set, syn_ple.spec, lora_path, parsed_sc);
    AXD_EXPECT(!lora_set.empty() && lora_set.total_pairs >= 10, "append_lora_gguf loads synthetic GGUF LoRA tensors");

    axd::ref::GoldenCpuReference ref_base(syn_ple, 32, vx::KvMode::F16, nullptr);
    axd::ref::GoldenCpuReference ref_lora(syn_ple, 32, vx::KvMode::F16, &lora_set);
    std::vector<float> lb(64), ll(64);
    for (int32_t tk : {2, 11, 23, 37}) {
      ref_base.forward_token(tk, lb.data());
      ref_lora.forward_token(tk, ll.data());
    }
    float max_delta = 0.0f;
    bool all_fin = true;
    for (int i = 0; i < 64; ++i) {
      if (!std::isfinite(lb[i]) || !std::isfinite(ll[i])) all_fin = false;
      max_delta = std::max(max_delta, std::fabs(lb[i] - ll[i]));
    }
    AXD_EXPECT(all_fin && max_delta > 1e-3f,
               "Gemma 4 PLE + KV-Shared + GGUF LoRA GoldenCpuReference produces finite LoRA-shifted logits");
    std::error_code ec;
    fs::remove(lora_path, ec);
  }

  // 5) Multi-Shard Split GGUF Writer (`write_gguf_file_or_shards` -> `*-00001-of-0000N.gguf` + `ModelFiles::open` roundtrip)
  {
    AXD_EXPECT(vx::gguf::parse_split_size_bytes("0") == 0ull &&
                   vx::gguf::parse_split_size_bytes("500M") == (500ull << 20) &&
                   vx::gguf::parse_split_size_bytes("2GiB") == (2ull << 30),
               "parse_split_size_bytes parses binary size suffixes accurately");

    const fs::path base_out = fs::temp_directory_path() /
                              vx::platform::utf8_path("bxd_split_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
    vx::gguf::Value arch_v; arch_v.type = vx::gguf::ValueType::STRING; arch_v.s = "llama";
    kvs.emplace_back("general.architecture", arch_v);

    std::vector<std::vector<float>> payloads(5);
    std::vector<vx::gguf::OutTensorSlice> slices;
    for (int i = 0; i < 5; ++i) {
      payloads[static_cast<size_t>(i)].resize(256);
      for (int k = 0; k < 256; ++k) payloads[static_cast<size_t>(i)][static_cast<size_t>(k)] = static_cast<float>(i * 1000 + k);
      vx::gguf::OutTensorSlice sl;
      sl.name = "blk." + std::to_string(i) + ".w";
      sl.shape = {64, 4};
      sl.type = static_cast<uint32_t>(vx::GgmlType::F32);
      sl.nbytes = 256 * sizeof(float);
      if (i % 2 == 0) {
        sl.raw_data = reinterpret_cast<const uint8_t*>(payloads[static_cast<size_t>(i)].data());
      } else {
        const auto* ptr = payloads[static_cast<size_t>(i)].data();
        sl.stream_writer = [ptr](std::ostream& os) {
          os.write(reinterpret_cast<const char*>(ptr), 256 * sizeof(float));
        };
      }
      slices.push_back(std::move(sl));
    }

    // Cap at ~2.5 KiB per shard so 5 x 1 KiB tensors split across >= 3 shards:
    const auto written = vx::gguf::write_gguf_file_or_shards(base_out, kvs, slices, /*split_max_bytes=*/2600, 32);
    AXD_EXPECT(written.size() >= 3 &&
                   vx::platform::path_to_utf8(written[0]).find("-00001-of-0000") != std::string::npos,
               "write_gguf_file_or_shards emits multi-shard *-00001-of-0000N.gguf files");

    {
      const auto mf = vx::gguf::ModelFiles::open(written[0]);
      AXD_EXPECT(mf.shards().size() == written.size() && mf.tensors().size() == 5,
                 "ModelFiles::open auto-discovers all split GGUF shards from shard 00001");
      bool bit_exact = true;
      for (int i = 0; i < 5; ++i) {
        const auto* ti = mf.tensor("blk." + std::to_string(i) + ".w");
        if (!ti || ti->nbytes != 1024) { bit_exact = false; break; }
        if (std::memcmp(mf.tensor_data(*ti), payloads[static_cast<size_t>(i)].data(), 1024) != 0) bit_exact = false;
      }
      AXD_EXPECT(bit_exact, "Split GGUF multi-shard tensor data roundtrips 100% bit-identically");
    }
    std::error_code ec;
    for (const auto& p : written) fs::remove(p, ec);
  }

  // 6) Hybrid SWA Sub-Slice Snapshot Matching (`swa_snapshot_src_offset > 0` when follower diverges up to 512 tokens earlier)
  {
    axd::engine::KvPagePool swa_pool(/*num_slots=*/4, /*num_pages=*/32, /*max_pages_per_slot=*/16,
                                     /*has_swa_layers=*/true, /*num_swa_snapshots=*/4,
                                     /*swa_window=*/128, /*swa_snap_cap=*/128 + axd::engine::kKvSwaSnapLookbackMargin);
    std::vector<int32_t> leader_toks(256);
    for (int i = 0; i < 256; ++i) leader_toks[static_cast<size_t>(i)] = 10 + (i % 97);
    std::vector<axd::engine::KvPageCopyOp> copies;
    AXD_EXPECT(swa_pool.ensure_capacity(0, 256, &copies), "SWA sub-slice pool allocates 256 tokens on leader slot 0");
    swa_pool.commit_tokens(0, leader_toks);
    const int snap_id = swa_pool.allocate_or_update_swa_snapshot(0);
    AXD_EXPECT(snap_id >= 0, "Leader slot 0 caches extended SWA snapshot at 256 tokens");

    // Follower diverges at token 195 (3 full 64-token pages = 192 shared tokens, 64 tokens before leader's 256-token snapshot!):
    std::vector<int32_t> follower_toks = leader_toks;
    follower_toks[195] = 999;
    const auto pm = swa_pool.match_and_bind_prefix(1, follower_toks);
    // Leader snapshot holds `[0..256)` (`t0_snap = max(0, 256 - 640) = 0`), follower needs `[64..192)` (`src_offset = 64`)!
    AXD_EXPECT(pm.matched_tokens == 192 && pm.swa_snapshot_idx == snap_id && pm.swa_snapshot_src_offset == 64,
               "Hybrid SWA Radix cache hits sub-slice of longer leader snapshot with exact swa_snapshot_src_offset=64");
  }

  // 7) Multi-slot SWA+Global planner `naive_kv_cache_bytes` & `v0.3.1` banner accuracy
  {
    const auto muse = axd::model::make_preset_spec("muse-glimmer-30b");
    const auto r5090 = axd::plan::make_preset_card("rtx5090-32g");
    axd::plan::PlanOptions po;
    po.max_context = 16384;
    po.parallel_slots = 8;
    po.set_kv_mode(vx::KvMode::NvFp4Fwht);
    const auto sp = axd::plan::build_split_plan(muse, r5090, po);
    const std::string txt = axd::plan::format_split_plan(muse, sp);
    AXD_EXPECT(sp.naive_kv_cache_bytes > sp.kv_cache_vram_bytes &&
                   txt.find("v0.4.0") != std::string::npos &&
                   txt.find("Saved 0.00 GiB") == std::string::npos,
               "Multi-slot SWA planner reports positive FP16 KV savings and v0.4.0 banner");
  }

  // 8) PR #7 P0 #2: Shared `prepare_atomic_batched_commit` prevents partial KV mutation on pool exhaustion (1-GPU/TP2/PP)
  {
    axd::engine::KvPagePool pool(/*max_slots=*/2, /*total_pages=*/34, /*max_pages_per_slot=*/32);
    std::vector<int32_t> s0_toks(1024, 11);
    std::vector<int32_t> s1_toks(1088, 22);
    for (int i = 0; i < 1024; ++i) s0_toks[static_cast<size_t>(i)] = 1000 + i;
    for (int i = 0; i < 1088; ++i) s1_toks[static_cast<size_t>(i)] = 5000 + i;
    AXD_EXPECT(pool.ensure_capacity(0, 1024) && pool.ensure_capacity(1, 1088),
               "P0 #2: 16 + 17 = 33 pages allocated out of 34");
    pool.commit_tokens(0, s0_toks);
    pool.commit_tokens(1, s1_toks);
    AXD_EXPECT(pool.available_allocatable_pages() == 1, "P0 #2: exactly 1 free page remains");

    std::vector<axd::engine::PendingSlotBatchEntry> entries = {
        {0, 0, 1, {777}},
        {1, 1, 1, {888}},
    };
    const std::array<int32_t, 1> acc0 = {0};
    const std::array<int32_t, 1> acc1 = {0};
    const std::array<axd::engine::BatchedSlotCommit, 2> commits = {{
        {0, acc0},
        {1, acc1},
    }};
    axd::engine::BatchedCommitPlan plan{};
    AXD_EXPECT(!axd::engine::prepare_atomic_batched_commit(pool, entries, commits, 2048, "test_atomic", plan) &&
                   plan.items.empty() &&
                   pool.slot_seq_len(0) == 1024 && pool.slot_seq_len(1) == 1088 &&
                   pool.available_allocatable_pages() == 1,
               "P0 #2: prepare_atomic_batched_commit rejects batch needing 2 pages when 1 free with ZERO slot mutation");

    // After releasing slot 1, committing slot 0 alone succeeds cleanly!
    pool.release_slot(1);
    const std::array<axd::engine::BatchedSlotCommit, 1> commit0 = {{{0, acc0}}};
    AXD_EXPECT(axd::engine::prepare_atomic_batched_commit(pool, entries, commit0, 2048, "test_atomic", plan) &&
                   plan.items.size() == 1 && plan.total_pages_needed == 1,
               "P0 #2: single-slot commit succeeds atomically after victim eviction");
  }

  // 9) PR #7 P0 #4: Split GGUF atomic overwrite & rollback preserves prior shard set on failure
  {
    const fs::path base_p = fs::temp_directory_path() /
                            vx::platform::utf8_path("bxd_split_atomic_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    vx::gguf::Value arch_val{};
    arch_val.type = vx::gguf::ValueType::STRING;
    arch_val.s = "llama";
    std::vector<std::pair<std::string, vx::gguf::Value>> kvs = {{"general.architecture", arch_val}};
    std::vector<std::vector<uint8_t>> v1_data(4, std::vector<uint8_t>(1024, 0x3A));
    std::vector<vx::gguf::OutTensorSlice> v1_tensors;
    for (int i = 0; i < 4; ++i) {
      v1_tensors.push_back(vx::gguf::OutTensorSlice{
          "blk." + std::to_string(i) + ".w", {256}, static_cast<uint32_t>(vx::GgmlType::F32),
          1024, v1_data[static_cast<size_t>(i)].data(), {}});
    }
    const auto v1_paths = vx::gguf::write_gguf_file_or_shards(base_p, kvs, v1_tensors, /*split_max_bytes=*/2048);
    AXD_EXPECT(v1_paths.size() >= 2, "P0 #4: initial multi-shard v1 GGUF created");

    // Attempt overwrite with a failing stream_writer on the final tensor -> existing v1 shards must stay intact!
    std::vector<std::vector<uint8_t>> v2_data(4, std::vector<uint8_t>(1024, 0x7C));
    std::vector<vx::gguf::OutTensorSlice> bad_tensors;
    for (int i = 0; i < 4; ++i) {
      if (i < 3) {
        bad_tensors.push_back(vx::gguf::OutTensorSlice{
            "blk." + std::to_string(i) + ".w", {256}, static_cast<uint32_t>(vx::GgmlType::F32),
            1024, v2_data[static_cast<size_t>(i)].data(), {}});
      } else {
        bad_tensors.push_back(vx::gguf::OutTensorSlice{
            "blk." + std::to_string(i) + ".w", {256}, static_cast<uint32_t>(vx::GgmlType::F32),
            1024, nullptr, [](std::ostream&) { vx::fail("simulated shard write failure"); }});
      }
    }
    // Pre-existing `.tmp` file belonging to another run MUST NOT be deleted when shard 1 fails!
    const fs::path preexist_tmp = vx::platform::utf8_path(vx::platform::path_to_utf8(v1_paths[1]) + ".tmp");
    {
      std::ofstream ptf(preexist_tmp, std::ios::binary);
      ptf << "keep-preexisting-tmp";
    }
    bool threw_fail = false;
    try {
      (void)vx::gguf::write_gguf_file_or_shards(base_p, kvs, bad_tensors, /*split_max_bytes=*/2048);
    } catch (const std::exception&) {
      threw_fail = true;
    }
    std::string preexist_after;
    {
      std::ifstream ptr(preexist_tmp, std::ios::binary);
      ptr >> preexist_after;
    }
    AXD_EXPECT(threw_fail && fs::exists(preexist_tmp) && preexist_after == "keep-preexisting-tmp",
               "P0 #4 / R3 P0: failing split GGUF overwrite throws cleanly without deleting pre-existing .tmp files");
    {
      std::error_code rec;
      fs::remove(preexist_tmp, rec);
    }
    {
      const auto mf = vx::gguf::ModelFiles::open(v1_paths[0]);
      bool all_v1 = (mf.tensors().size() == 4);
      for (int i = 0; i < 4 && all_v1; ++i) {
        const auto* ti = mf.tensor("blk." + std::to_string(i) + ".w");
        if (!ti || std::memcmp(mf.tensor_data(*ti), v1_data[static_cast<size_t>(i)].data(), 1024) != 0) {
          all_v1 = false;
        }
      }
      AXD_EXPECT(all_v1, "P0 #4: failed overwrite leaves ALL prior v1 split GGUF shards 100% intact");
    }

    // Valid atomic overwrite v1 -> v2 succeeds cleanly!
    std::vector<vx::gguf::OutTensorSlice> v2_tensors;
    for (int i = 0; i < 4; ++i) {
      v2_tensors.push_back(vx::gguf::OutTensorSlice{
          "blk." + std::to_string(i) + ".w", {256}, static_cast<uint32_t>(vx::GgmlType::F32),
          1024, v2_data[static_cast<size_t>(i)].data(), {}});
    }
    const auto v2_paths = vx::gguf::write_gguf_file_or_shards(base_p, kvs, v2_tensors, /*split_max_bytes=*/2048);
    {
      const auto mf = vx::gguf::ModelFiles::open(v2_paths[0]);
      bool all_v2 = (mf.tensors().size() == 4);
      for (int i = 0; i < 4 && all_v2; ++i) {
        const auto* ti = mf.tensor("blk." + std::to_string(i) + ".w");
        if (!ti || std::memcmp(mf.tensor_data(*ti), v2_data[static_cast<size_t>(i)].data(), 1024) != 0) {
          all_v2 = false;
        }
      }
      AXD_EXPECT(all_v2, "P0 #4: successful atomic split GGUF overwrite updates all shards cleanly");
    }
    std::error_code ec;
    for (const auto& p : v1_paths) fs::remove(p, ec);
    for (const auto& p : v2_paths) fs::remove(p, ec);
  }

  // 10) PR #7 R2 P1-2: Consecutive Gemma 4 images fixed-point boundary clamping never splits an earlier image
  {
    const std::array<axd::engine::MultimodalEmbedSpan, 2> consec_imgs = {{
        {10, 256, nullptr, 128, 0},
        {268, 256, nullptr, 128, 0},
    }};
    // Exact repro: 536-tok prompt -> initial 64-aligned snap_b=512 inside img2 [268,524) -> floor(268/64)*64=256 inside
    // img1 [10,266) -> must keep iterating to fixed point `0`!
    const int sb0 = axd::engine::clamp_gemma4_boundary_outside_mm_spans(
        axd::model::Family::Gemma4, /*pos=*/512, /*align_step=*/axd::engine::kKvPageTokens, consec_imgs);
    AXD_EXPECT(sb0 == 0, "P1-2: consecutive Gemma 4 images [10,266)+[268,524) snap_b=512 clamps to fixed-point 0");

    const std::array<axd::engine::MultimodalEmbedSpan, 2> aligned_imgs = {{
        {64, 256, nullptr, 128, 0},
        {322, 256, nullptr, 128, 0},
    }};
    // Image 1 ends exactly at 320, so snapping past image 2 `[322,578)` lands cleanly at 320 (outside both images!).
    const int sb1 = axd::engine::clamp_gemma4_boundary_outside_mm_spans(
        axd::model::Family::Gemma4, /*pos=*/576, /*align_step=*/axd::engine::kKvPageTokens, aligned_imgs);
    AXD_EXPECT(sb1 == 320, "P1-2: consecutive Gemma 4 images [64,320)+[322,578) snap_b=576 clamps cleanly to 320");

    const std::array<axd::engine::MultimodalEmbedSpan, 2> cascade_imgs = {{
        {65, 256, nullptr, 128, 0},
        {322, 256, nullptr, 128, 0},
    }};
    // Image 1 `[65,321)` straddles 320, so snapping past image 2 -> 320 must cascade again to 64!
    const int sb2 = axd::engine::clamp_gemma4_boundary_outside_mm_spans(
        axd::model::Family::Gemma4, /*pos=*/576, /*align_step=*/axd::engine::kKvPageTokens, cascade_imgs);
    AXD_EXPECT(sb2 == 64, "P1-2: cascading Gemma 4 images [65,321)+[322,578) snap_b=576 cascades cleanly to 64");

    // Walk full prefill chunks across `[0, 536)` with `phys_cap=512` and verify NEITHER image is ever split!
    bool no_split = true;
    size_t off = 0;
    const size_t total_len = 536;
    while (off < total_len) {
      const size_t csz = axd::engine::plan_prefill_chunk_size(
          axd::model::Family::Gemma4, off, total_len, static_cast<int>(off), /*pf_chunk_cap=*/512,
          /*l2_adaptive=*/false, consec_imgs);
      if (csz == 0) {
        no_split = false;
        break;
      }
      const int c_lo = static_cast<int>(off);
      const int c_hi = static_cast<int>(off + csz);
      for (const auto& sp : consec_imgs) {
        const int sp_lo = sp.token_offset;
        const int sp_hi = sp.token_offset + sp.num_tokens;
        if (std::max(c_lo, sp_lo) < std::min(c_hi, sp_hi) && (c_lo > sp_lo || c_hi < sp_hi)) {
          no_split = false;
        }
      }
      off += csz;
    }
    AXD_EXPECT(no_split && off == total_len,
               "P1-2: chunk walk over consecutive Gemma 4 images never splits any bidirectional image block");
  }

  // 11) PR #7 R2 P1-5: GGUF writer rejects existing directory target (single & multi-shard) without renaming/moving it
  {
    std::error_code ec;
    const fs::path test_root = fs::temp_directory_path() /
                               vx::platform::utf8_path("bxd_dir_reject_" + std::to_string(vx::platform::now_ns()));
    const fs::path existing_dir = test_root / "out";
    fs::create_directories(existing_dir, ec);
    const fs::path sentinel = existing_dir / "keep_model.gguf";
    {
      std::ofstream sf(sentinel, std::ios::binary);
      sf << "preserve-me";
    }
    vx::gguf::Value arch_val{};
    arch_val.type = vx::gguf::ValueType::STRING;
    arch_val.s = "llama";
    std::vector<std::pair<std::string, vx::gguf::Value>> kvs = {{"general.architecture", arch_val}};
    std::vector<uint8_t> tdata(1024, 0x55);
    std::vector<vx::gguf::OutTensorSlice> tensors = {
        {"blk.0.w", {256}, static_cast<uint32_t>(vx::GgmlType::F32), 1024, tdata.data(), {}},
    };
    bool threw_dir = false;
    try {
      (void)vx::gguf::write_gguf_file_or_shards(existing_dir, kvs, tensors, /*split_max_bytes=*/0);
    } catch (const std::exception&) {
      threw_dir = true;
    }
    bool bak_created = false;
    for (const auto& entry : fs::directory_iterator(test_root, ec)) {
      if (vx::platform::path_to_utf8(entry.path().filename()).find(".bxd_bak_") != std::string::npos) {
        bak_created = true;
      }
    }
    AXD_EXPECT(threw_dir && fs::is_directory(existing_dir) && fs::exists(sentinel) && !bak_created,
               "P1-5: single-file GGUF rejects existing directory output without moving it to .bxd_bak_*");

    // Multi-shard: shard 2 path is an existing directory while shard 1 is an existing regular file
    const fs::path ms_base = test_root / "multi.gguf";
    const fs::path ms_s1 = test_root / "multi-00001-of-00002.gguf";
    const fs::path ms_s2_dir = test_root / "multi-00002-of-00002.gguf";
    fs::create_directories(ms_s2_dir, ec);
    {
      std::ofstream s1f(ms_s1, std::ios::binary);
      s1f << "orig-shard-1";
    }
    std::vector<vx::gguf::OutTensorSlice> ms_tensors = {
        {"blk.0.w", {256}, static_cast<uint32_t>(vx::GgmlType::F32), 1024, tdata.data(), {}},
        {"blk.1.w", {256}, static_cast<uint32_t>(vx::GgmlType::F32), 1024, tdata.data(), {}},
    };
    bool threw_ms_dir = false;
    try {
      (void)vx::gguf::write_gguf_file_or_shards(ms_base, kvs, ms_tensors, /*split_max_bytes=*/1200);
    } catch (const std::exception&) {
      threw_ms_dir = true;
    }
    std::string s1_after;
    {
      std::ifstream s1r(ms_s1, std::ios::binary);
      s1r >> s1_after;
    }
    AXD_EXPECT(threw_ms_dir && fs::is_directory(ms_s2_dir) && s1_after == "orig-shard-1",
               "P1-5: multi-shard GGUF rejects directory collision on later shard before touching shard 1");
    fs::remove_all(test_root, ec);
  }

  std::printf(" [PASS] v0.3.1 Host Suite (Paged KV Radix CoW/Fork/LRU/SWA-SubSlice, Atomic Batch Commit, Split GGUF Rollback/DirGuard, Gemma4 Multi-Image Clamp, NVFP4+FWHT KV, SSRF Blocker, Gemma4 PLE+LoRA)\n");
}

void test_v040_usability_hub_protocols_and_webui() {
  namespace fs = std::filesystem;

  // 1) HuggingFace spec parsing & injection/traversal rejection
  {
    const auto s1 = axd::cli::parse_hf_spec("hf:karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ");
    AXD_EXPECT(s1.valid && s1.org == "karwin7664" && s1.repo == "BX-Gemma-4-31B-Win16G-DFlash-VTQ" && s1.filter.empty(),
               "parse_hf_spec parses hf:org/repo");
    const auto s2 = axd::cli::parse_hf_spec("hf://Org-1/Model.Repo:Win16G");
    AXD_EXPECT(s2.valid && s2.org == "Org-1" && s2.repo == "Model.Repo" && s2.filter == "Win16G",
               "parse_hf_spec parses hf://org/repo:filter");
    const auto s3 = axd::cli::parse_hf_spec("https://huggingface.co/karwin7664/BX-Muse-Glimmer-30B");
    AXD_EXPECT(s3.valid && s3.org == "karwin7664" && s3.repo == "BX-Muse-Glimmer-30B",
               "parse_hf_spec parses huggingface.co URL");
    const auto s4 = axd::cli::parse_hf_spec("karwin7664/test-model", true);
    AXD_EXPECT(s4.valid && s4.cache_slug() == "karwin7664__test-model",
               "parse_hf_spec parses bare org/repo");
    for (const char* bad : {"../evil/repo", "org/-leading", "org/repo;rm -rf /", "org/repo/extra", "noslash", "hf:"}) {
      AXD_EXPECT(!axd::cli::parse_hf_spec(bad, true).valid,
                 "parse_hf_spec rejects malformed/traversal/injection spec");
    }
  }

  // 2) Pure C++20 FIPS 180-4 SHA-256 NIST test vectors
  {
    const fs::path tmp_dir = fs::temp_directory_path() /
                             vx::platform::utf8_path("bxd_v040_test_" + std::to_string(vx::platform::now_ns()));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const fs::path f_abc = tmp_dir / "abc.bin";
    const fs::path f_empty = tmp_dir / "empty.bin";
    { std::ofstream o(f_abc, std::ios::binary); o << "abc"; }
    { std::ofstream o(f_empty, std::ios::binary); }
    AXD_EXPECT(axd::cli::sha256_file_hex(f_abc) ==
                   "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
               "sha256_file_hex matches NIST FIPS 180-4 vector for 'abc'");
    AXD_EXPECT(axd::cli::sha256_file_hex(f_empty) ==
                   "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
               "sha256_file_hex matches NIST FIPS 180-4 vector for empty input");

    // 3) Bundle Auto-Discovery + GGUF Role Classifier (including `win16g-dflash` main model edge case!)
    auto write_dummy_gguf = [](const fs::path& p, const std::string& arch, uint32_t block_cnt, bool has_tokens) {
      std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
      vx::gguf::Value v_arch; v_arch.type = vx::gguf::ValueType::STRING; v_arch.s = arch;
      kvs.emplace_back("general.architecture", v_arch);
      if (block_cnt > 0) {
        vx::gguf::Value v_bc; v_bc.type = vx::gguf::ValueType::U32; v_bc.i = static_cast<int64_t>(block_cnt);
        kvs.emplace_back(arch + ".block_count", v_bc);
      }
      if (has_tokens) {
        vx::gguf::Value v_tok; v_tok.type = vx::gguf::ValueType::ARRAY; v_tok.elem = vx::gguf::ValueType::STRING;
        v_tok.strings = {"<pad>", "a", "b"};
        v_tok.count = v_tok.strings.size();
        kvs.emplace_back("tokenizer.ggml.tokens", v_tok);
      }
      std::vector<uint8_t> zeros(64, 0);
      std::vector<vx::gguf::OutTensorSlice> ts = {
          {"blk.0.w", {16}, static_cast<uint32_t>(vx::GgmlType::F32), 64, zeros.data(), {}}
      };
      (void)vx::gguf::write_gguf_file_or_shards(p, kvs, ts, 0);
    };

    const fs::path bundle_dir = tmp_dir / "gemma4_win16g_bundle";
    fs::create_directories(bundle_dir, ec);
    const fs::path main_p = bundle_dir / "gemma4-31b-win16g-dflash.gguf";
    const fs::path df_p = bundle_dir / "dflash2_nvfp4.gguf";
    const fs::path vis_p = bundle_dir / "mmproj-vision-f16.gguf";
    write_dummy_gguf(main_p, "gemma4", 60, true);
    write_dummy_gguf(df_p, "dflash", 5, false);
    write_dummy_gguf(vis_p, "clip", 27, false);

    AXD_EXPECT(axd::cli::classify_gguf_role(main_p) == axd::cli::GgufRole::MainModel,
               "classify_gguf_role classifies 'gemma4-31b-win16g-dflash.gguf' as MainModel (not DFlashDrafter)");
    AXD_EXPECT(axd::cli::classify_gguf_role(df_p) == axd::cli::GgufRole::DFlashDrafter,
               "classify_gguf_role classifies DFlash GGUF as DFlashDrafter");
    AXD_EXPECT(axd::cli::classify_gguf_role(vis_p) == axd::cli::GgufRole::VisionMmproj,
               "classify_gguf_role classifies clip GGUF as VisionMmproj");

    const auto disc_dir = axd::cli::discover_model_bundle(bundle_dir, 16ull << 30, "", true, true);
    AXD_EXPECT(disc_dir.main_path == main_p && disc_dir.drafter_path == df_p && disc_dir.mmproj_path == vis_p,
               "discover_model_bundle(dir) auto-discovers MainModel + sibling DFlash + Vision mmproj");
    const auto disc_single = axd::cli::discover_model_bundle(main_p, 16ull << 30, "", true, true);
    AXD_EXPECT(disc_single.main_path == main_p && disc_single.drafter_path == df_p && disc_single.mmproj_path == vis_p,
               "discover_model_bundle(main.gguf) auto-discovers sibling DFlash + Vision mmproj");
    const auto disc_disabled = axd::cli::discover_model_bundle(main_p, 16ull << 30, "", false, false);
    AXD_EXPECT(disc_disabled.drafter_path.empty() && disc_disabled.mmproj_path.empty(),
               "discover_model_bundle honors --no-drafter and --no-vision suppression");

    // 4) TOML & JSON Config File Loader
    const fs::path toml_p = tmp_dir / "bxd.toml";
    {
      std::ofstream o(toml_p);
      o << "# BlackwellXceed-Dense config\n"
           "[serve]\n"
           "host = \"0.0.0.0\"\n"
           "port = 9090\n"
           "ctx = \"auto\"\n"
           "kv_mode = \"nvfp4_fwht\"\n"
           "no-drafter = true\n";
    }
    const auto toml_kv = axd::cli::load_bxd_config_file(toml_p);
    AXD_EXPECT(toml_kv.at("host") == "0.0.0.0" && toml_kv.at("port") == "9090" &&
                   toml_kv.at("ctx") == "auto" && toml_kv.at("kv_mode") == "nvfp4_fwht" &&
                   toml_kv.at("no_drafter") == "true",
               "load_bxd_config_file parses TOML sections, comments, and normalizes hyphenated keys");

    const fs::path json_p = tmp_dir / "bxd.json";
    {
      std::ofstream o(json_p);
      o << R"({"host":"127.0.0.1","port":8181,"serve":{"alias":"my-model","pp":true}})";
    }
    const auto json_kv = axd::cli::load_bxd_config_file(json_p);
    AXD_EXPECT(json_kv.at("port") == "8181" && json_kv.at("alias") == "my-model" && json_kv.at("pp") == "true",
               "load_bxd_config_file parses nested JSON config");

    fs::remove_all(tmp_dir, ec);
  }

  // 5) Strict CLI Flag Parsers, `--ctx auto`, `--tensor-split`, Levenshtein suggestions & `recommend_auto_context_length`
  {
    bool is_auto_ctx = false;
    AXD_EXPECT(axd::cli::parse_ctx_flag("auto", "--ctx", is_auto_ctx) == 32768 && is_auto_ctx,
               "parse_ctx_flag recognizes 'auto'");
    AXD_EXPECT(axd::cli::parse_ctx_flag("16384", "--ctx", is_auto_ctx) == 16384 && !is_auto_ctx,
               "parse_ctx_flag parses numeric context length");
    bool ts_auto = false;
    const auto ts_a = axd::cli::parse_tensor_split_flag("auto", ts_auto);
    AXD_EXPECT(ts_a.empty() && ts_auto, "parse_tensor_split_flag recognizes 'auto'");
    const auto ts_m = axd::cli::parse_tensor_split_flag("75,25", ts_auto);
    AXD_EXPECT(ts_m.size() == 2 && !ts_auto && std::fabs(ts_m[0] - 75.0f) < 1e-4f && std::fabs(ts_m[1] - 25.0f) < 1e-4f,
               "parse_tensor_split_flag parses '75,25'");
    static const std::vector<std::string_view> kFlags = {"--model", "--drafter", "--mmproj", "--tensor-split", "--ctx"};
    AXD_EXPECT(axd::cli::suggest_closest_flag("--draftre", kFlags) == "--drafter",
               "suggest_closest_flag catches typo '--draftre' -> '--drafter'");

    const auto muse = axd::model::make_preset_spec("muse-glimmer-30b");
    const auto r5090 = axd::plan::make_preset_card("rtx5090-32g");
    axd::plan::PlanOptions po;
    po.set_kv_mode(vx::KvMode::Int8);
    const int auto_c = axd::plan::recommend_auto_context_length(muse, r5090, po);
    AXD_EXPECT(auto_c >= 8192 && auto_c <= 65536, "recommend_auto_context_length picks >= 8192 on RTX 5090 32GB");
  }

  // 6) Protocol Adapters Unit Tests: Anthropic Messages, OpenAI Responses (+ state store), Ollama Compat, WebUI HTML
  {
    // (a) Anthropic Messages parse + response + SSE
    const auto anth_req = axd::server::JsonValue::parse(R"JSON({
      "model": "claude-sonnet-4-5",
      "max_tokens": 512,
      "system": [{"type": "text", "text": "Be concise."}],
      "thinking": {"type": "enabled", "budget_tokens": 2048},
      "stop_sequences": ["STOP_NOW"],
      "tools": [{
        "name": "read_file",
        "description": "Read a file",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
      }],
      "tool_choice": {"type": "tool", "name": "read_file", "disable_parallel_tool_use": true},
      "messages": [
        {"role": "user", "content": [
          {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
          {"type": "text", "text": "Check main.cpp"}
        ]},
        {"role": "assistant", "content": [
          {"type": "thinking", "thinking": "Need to open file."},
          {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "main.cpp"}}
        ]},
        {"role": "user", "content": [
          {"type": "tool_result", "tool_use_id": "toolu_1", "content": "int main() {}"}
        ]}
      ]
    })JSON");
    axd::server::CanonicalChatInput cin;
    std::string perr;
    AXD_EXPECT(axd::server::parse_anthropic_messages_request(anth_req, 4096, cin, perr),
               "parse_anthropic_messages_request succeeds on rich multimodal/thinking/tool request");
    AXD_EXPECT(cin.messages.size() == 4 && cin.messages[0].role == "system" &&
                   cin.messages[1].images.size() == 1 &&
                   cin.messages[2].tool_calls.size() == 1 && cin.messages[3].role == "tool" &&
                   cin.tool_choice == axd::server::ToolChoiceMode::Named && cin.forced_tool_name == "read_file" &&
                   !cin.parallel_tool_calls && cin.has_explicit_thinking && cin.explicit_thinking &&
                   cin.stop_sequences.size() == 1 && cin.stop_sequences[0] == "STOP_NOW",
               "Anthropic Messages adapter accurately maps system, base64 image, thinking, tool_use, tool_result, and tool_choice");

    axd::server::CanonicalChatOutcome out;
    out.id = "msg_bxd_1"; out.model = "muse-30b"; out.created_unix = 1700000000;
    out.reasoning = "checking"; out.content = "Done."; out.stop_reason = "tool_calls";
    out.tool_calls = {{"toolu_9", "read_file", R"({"path":"a.cpp"})"}};
    out.prompt_tokens = 120; out.cached_prompt_tokens = 80; out.completion_tokens = 15;
    const auto anth_resp = axd::server::JsonValue::parse(axd::server::format_anthropic_message_response(out));
    AXD_EXPECT(anth_resp.find("type")->as_string() == "message" &&
                   anth_resp.find("stop_reason")->as_string() == "tool_use" &&
                   anth_resp.find("content")->arr.size() == 3 &&
                   anth_resp.find("usage")->find("cache_read_input_tokens")->as_int64() == 80,
               "format_anthropic_message_response emits thinking/text/tool_use content blocks and cache_read_input_tokens");

    axd::server::AnthropicSseFormatter asse("msg_1", "muse-30b", 100, 50);
    std::string astream = asse.emit_start() + asse.emit_thinking_delta("step") +
                          asse.emit_text_delta("hello") + asse.emit_tool_call(out.tool_calls[0]) +
                          asse.emit_finish("tool_calls", 15);
    AXD_EXPECT(astream.find("event: message_start") != std::string::npos &&
                   astream.find("thinking_delta") != std::string::npos &&
                   astream.find("text_delta") != std::string::npos &&
                   astream.find("input_json_delta") != std::string::npos &&
                   astream.find("event: message_stop") != std::string::npos,
               "AnthropicSseFormatter emits complete Anthropic SSE event sequence");

    // (b) OpenAI Responses + ResponseStateStore chaining
    axd::server::ResponseStateStore store;
    axd::server::StoredResponseRecord prev;
    prev.response_id = "resp_prev_1";
    prev.model = "muse-30b";
    prev.conversation = {{"user", "Hi", "", "", "", {}, {}}, {"assistant", "Hello!", "", "", "", {}, {}}};
    prev.response_json = R"({"id":"resp_prev_1","object":"response","status":"completed"})";
    store.put(prev);

    const auto r_req = axd::server::JsonValue::parse(R"JSON({
      "model": "muse-30b",
      "previous_response_id": "resp_prev_1",
      "instructions": "Speak briefly",
      "input": "Follow up question",
      "reasoning": {"effort": "low"},
      "max_output_tokens": 256,
      "stream": true
    })JSON");
    axd::server::CanonicalChatInput rcin;
    int rcode = 0;
    std::string rerr;
    AXD_EXPECT(axd::server::parse_openai_responses_request(r_req, store, 4096, rcin, rcode, rerr) &&
                   rcin.messages.size() == 4 && rcin.messages[0].role == "system" &&
                   rcin.messages[1].content == "Hi" && rcin.messages[3].content == "Follow up question" &&
                   rcin.max_tokens == 256 && rcin.stream,
               "parse_openai_responses_request chains previous_response_id history + instructions");

    axd::server::ResponsesSseFormatter rsse("resp_2", "muse-30b", 1700000001);
    const std::string rstream = rsse.emit_start() + rsse.emit_reasoning_delta("hmm") +
                                rsse.emit_text_delta("ok") + rsse.emit_completed(out);
    AXD_EXPECT(rstream.find("event: response.created") != std::string::npos &&
                   rstream.find("event: response.reasoning_summary_text.delta") != std::string::npos &&
                   rstream.find("event: response.output_text.delta") != std::string::npos &&
                   rstream.find("event: response.completed") != std::string::npos,
               "ResponsesSseFormatter emits OpenAI Responses SSE event sequence");
    AXD_EXPECT(store.erase("resp_prev_1") && !store.get("resp_prev_1", prev),
               "ResponseStateStore DELETE removes stored response");

    // (c) Ollama compat
    const auto o_req = axd::server::JsonValue::parse(R"JSON({
      "model": "gemma4:latest",
      "messages": [{"role": "user", "content": "Hello", "images": ["AAAA"]}],
      "format": "json",
      "options": {"temperature": 0.6, "repeat_penalty": 1.15, "num_predict": 128}
    })JSON");
    axd::server::CanonicalChatInput ocin;
    std::string oerr;
    AXD_EXPECT(axd::server::parse_ollama_chat_request(o_req, 4096, ocin, oerr) &&
                   ocin.stream && ocin.messages.size() == 1 && ocin.messages[0].images.size() == 1 &&
                   !ocin.response_schema_json.empty() && ocin.max_tokens == 128 &&
                   std::fabs(ocin.repetition_penalty - 1.15f) < 1e-4f,
               "parse_ollama_chat_request defaults stream=true and maps format/images/options");

    const std::string nd = axd::server::format_ollama_chat_chunk_ndjson("gemma4", "hi", "think", {}, true, &out);
    AXD_EXPECT(!nd.empty() && nd.back() == '\n' && nd.find("\"done\":true") != std::string::npos &&
                   nd.find("\"eval_count\":15") != std::string::npos,
               "format_ollama_chat_chunk_ndjson emits valid NDJSON with eval_count");

    // (d) Modern Zero-CDN WebUI sanity checks + P0-2 non-destructive edit & quota-safe persistence
    const auto& html = axd::server::webui_playground_html();
    AXD_EXPECT(html.find("e.isComposing") != std::string::npos &&
                   html.find("e.keyCode !== 229") != std::string::npos &&
                   html.find("AbortController") != std::string::npos &&
                   html.find("localStorage") != std::string::npos &&
                   html.find("/v1/models/load") != std::string::npos &&
                   html.find("addEventListener(\"paste\"") != std::string::npos,
               "webui_playground_html includes Korean IME guard, AbortController, localStorage, Router switcher, and clipboard paste");
    AXD_EXPECT(html.find("editingState") != std::string::npos &&
                   html.find("editingState.chatId") != std::string::npos &&
                   html.find("deletingEdited") != std::string::npos &&
                   html.find("showEditMode") != std::string::npos &&
                   html.find("clearEditMode") != std::string::npos &&
                   html.find("slice(0, 40)") == std::string::npos &&
                   html.find("Browser storage is full") != std::string::npos,
               "WebUI edit mode binds state to {chatId,index}, clears on chat delete, and saveChats never silently truncates history");

    // (e) P1-13: ResponsesSseFormatter function_call item IDs match format_openai_response_object(out) BEFORE response.completed
    {
      axd::server::CanonicalChatOutcome tc_out;
      tc_out.id = "resp_tc_match"; tc_out.model = "muse-30b"; tc_out.created_unix = 1700000010;
      tc_out.reasoning = "planning"; tc_out.content = "calling tools"; tc_out.stop_reason = "tool_calls";
      tc_out.tool_calls = {
          {"call_a", "get_weather", R"({"city":"Seoul"})"},
          {"call_b", "get_time", R"({"tz":"KST"})"},
      };
      axd::server::ResponsesSseFormatter tc_sse("resp_tc_match", "muse-30b", 1700000010);
      const std::string tc_hdr = tc_sse.emit_start() + tc_sse.emit_reasoning_delta("planning") +
                                 tc_sse.emit_text_delta("calling tools");
      const std::string tc_ev0 = tc_sse.emit_tool_call(tc_out.tool_calls[0]);
      const std::string tc_ev1 = tc_sse.emit_tool_call(tc_out.tool_calls[1]);
      const std::string tc_done = tc_sse.emit_completed(tc_out);
      const std::string tc_obj = axd::server::format_openai_response_object(tc_out);
      AXD_EXPECT(!tc_hdr.empty() &&
                     tc_ev0.find("\"id\":\"fc_resp_tc_match_0\"") != std::string::npos &&
                     tc_ev0.find("\"call_id\":\"call_a\"") != std::string::npos &&
                     tc_ev1.find("\"id\":\"fc_resp_tc_match_1\"") != std::string::npos &&
                     tc_ev1.find("\"call_id\":\"call_b\"") != std::string::npos &&
                     tc_done.find("event: response.completed") != std::string::npos &&
                     tc_obj.find("\"id\":\"fc_resp_tc_match_0\"") != std::string::npos &&
                     tc_obj.find("\"id\":\"fc_resp_tc_match_1\"") != std::string::npos,
                 "ResponsesSseFormatter emits matching per-call item_id/call_id pairs matching format_openai_response_object");
    }

    // (f) P1-15: Ollama role:tool preserves tool_name / tool_call_id (and Gemma 4 renders response:<name>)
    {
      const auto o_tool_req = axd::server::JsonValue::parse(R"JSON({
        "model": "gemma4",
        "messages": [
          {"role": "user", "content": "Weather in Seoul?"},
          {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_w1", "function": {"name": "get_weather", "arguments": {"city": "Seoul"}}}
          ]},
          {"role": "tool", "tool_name": "get_weather", "tool_call_id": "call_w1", "content": "{\"temp\":22}"}
        ]
      })JSON");
      axd::server::CanonicalChatInput ot_in;
      std::string ot_err;
      AXD_EXPECT(axd::server::parse_ollama_chat_request(o_tool_req, 4096, ot_in, ot_err) &&
                     ot_in.messages.size() == 3 &&
                     ot_in.messages[2].role == "tool" &&
                     ot_in.messages[2].name == "get_weather" &&
                     ot_in.messages[2].tool_call_id == "call_w1",
                 "parse_ollama_chat_request preserves tool_name and tool_call_id on role:tool");
      axd::server::ChatFormatOptions g4_opts;
      g4_opts.template_style = axd::server::ChatTemplateStyle::Gemma4;
      const std::string g4_prompt = axd::server::format_chat_messages(axd::model::Family::Gemma4, ot_in.messages, g4_opts);
      AXD_EXPECT(g4_prompt.find("response:get_weather") != std::string::npos,
                 "Ollama role:tool tool_name flows into Gemma 4 <|tool_response>response:get_weather");
    }
  }

  // 7) Round 1 Regression Guards: P0-1 multi-model rm, P1-3 heterogeneous TP=2 split, P1-5 mixed-dir companion compat,
  //    P1-9 strict :filter rejection, and P2 unified --ctx >= 128 lower bound
  {
    bool is_auto_128 = false;
    AXD_EXPECT(axd::cli::parse_ctx_flag("128", "--ctx", is_auto_128) == 128 && !is_auto_128,
               "parse_ctx_flag accepts --ctx 128 (unified lower bound)");
    bool threw_64 = false;
    try { (void)axd::cli::parse_ctx_flag("64", "--ctx", is_auto_128); } catch (const std::exception&) { threw_64 = true; }
    AXD_EXPECT(threw_64, "parse_ctx_flag rejects --ctx 64 (< 128)");

    // P1-3 + R2 P1-4: Heterogeneous TP=2 per-GPU VRAM clamping AND per-GPU fit check in `recommend_auto_context_length`
    {
      const auto llama70 = axd::model::make_preset_spec(
          "llama3-70b",
          static_cast<uint32_t>(vx::GgmlType::NVFP4),
          static_cast<uint32_t>(vx::GgmlType::NVFP4),
          static_cast<uint32_t>(vx::GgmlType::NVFP4));
      const auto dec = axd::plan::resolve_tp2_asymmetric_split(
          llama70, 32768, vx::KvMode::Int8, 1,
          30ull << 30, 1500.0, 15ull << 30, 500.0);
      AXD_EXPECT(dec.fits_both_gpus && dec.ratio0 >= 0.15f && dec.ratio0 <= 0.85f &&
                     dec.est_gpu0_bytes <= (30ull << 30) - (512ull << 20) &&
                     dec.est_gpu1_bytes <= (15ull << 30) - (512ull << 20),
                 "resolve_tp2_asymmetric_split clamps BW ratio into exact per-GPU VRAM-feasible range");

      // Exact R2 P1-4 scenario: Llama 70B NVFP4, 26.875 GiB + 21.25 GiB, F16 KV, c=1 -> 32K fails GPU1, 16K fits!
      const uint64_t f0 = (26ull << 30) + (896ull << 20);  // 26.875 GiB
      const uint64_t f1 = (21ull << 30) + (256ull << 20);  // 21.25 GiB
      const auto d32 = axd::plan::resolve_tp2_asymmetric_split(llama70, 32768, vx::KvMode::F16, 1, f0, 1000.0, f1, 800.0);
      const auto d16 = axd::plan::resolve_tp2_asymmetric_split(llama70, 16384, vx::KvMode::F16, 1, f0, 1000.0, f1, 800.0);
      AXD_EXPECT(!d32.fits_both_gpus && d16.fits_both_gpus,
                 "R2 P1-4: TP=2 per-GPU estimator rejects 32K F16 KV on 26.875/21.25 GiB and accepts 16K");

      axd::plan::HardwareEnvelope sum_hw = axd::plan::make_preset_card("rtx5090-32g");
      sum_hw.vram_free_bytes = f0 + f1;
      sum_hw.vram_total_bytes = f0 + f1 + (2ull << 30);
      axd::plan::PlanOptions f16_po;
      f16_po.set_kv_mode(vx::KvMode::F16);
      f16_po.spec_window_m = 1;
      auto tp2_fit_pred = [&](int cand_ctx) -> bool {
        return axd::plan::resolve_tp2_asymmetric_split(
                   llama70, cand_ctx, vx::KvMode::F16, 1, f0, 1000.0, f1, 800.0)
            .fits_both_gpus;
      };
      const int auto_tp2_ctx = axd::plan::recommend_auto_context_length(llama70, sum_hw, f16_po, {}, 32768, tp2_fit_pred);
      AXD_EXPECT(auto_tp2_ctx == 16384,
                 "R2 P1-4: recommend_auto_context_length enforces per-GPU TP=2 fit check (selects 16384, not 32768)");

      // R3 P1-3: Multi-slot SWA TP=2 MUST include 4x SWA snapshots + scratch (`compute_tp2_kv_layout`)!
      // Exact Codex R3 formula: 32 SWA layers (win=4096, hidden=4096, ff=14336, 32/8 heads, hd=128, vocab=32000, F16),
      // GPU0=9.375 GiB / GPU1=11.5 GiB, BW 57:43, ctx=8192, slots=2, F16 KV -> GPU0 overflows -> fits_both_gpus == false!
      axd::model::DenseModelSpec swa32;
      swa32.name = "swa32-f16-test";
      swa32.n_layer = 32; swa32.n_embd = 4096; swa32.n_vocab = 32000; swa32.ctx_train = 8192;
      swa32.attn_type = static_cast<uint32_t>(vx::GgmlType::F16);
      swa32.ffn_type = static_cast<uint32_t>(vx::GgmlType::F16);
      swa32.head_type = static_cast<uint32_t>(vx::GgmlType::F16);
      swa32.bytes_head = 32000ull * 4096ull * 2ull;
      swa32.bytes_norms = 32ull * 2ull * 4096ull * 4ull;
      swa32.layers.resize(32);
      swa32.layer_attn_bytes.resize(32);
      swa32.layer_ffn_bytes.resize(32);
      for (int l = 0; l < 32; ++l) {
        auto& ls = swa32.layers[static_cast<size_t>(l)];
        ls.layer_idx = l;
        ls.n_head = 32; ls.n_head_kv = 8; ls.head_dim = 128; ls.n_ff = 14336;
        ls.is_sliding = true; ls.sliding_window = 4096;
        ls.layer_attn_type = swa32.attn_type; ls.layer_ffn_type = swa32.ffn_type;
        // Exact F16 attention (Q+K+V+O) + FFN (Gate+Up+Down) bytes per layer:
        swa32.layer_attn_bytes[static_cast<size_t>(l)] = (4096ull * 4096ull * 2ull + 4096ull * 1024ull * 2ull) * 2ull;
        swa32.layer_ffn_bytes[static_cast<size_t>(l)] = 3ull * 4096ull * 14336ull * 2ull;
        swa32.bytes_attn_total += swa32.layer_attn_bytes[static_cast<size_t>(l)];
        swa32.bytes_ffn_total += swa32.layer_ffn_bytes[static_cast<size_t>(l)];
      }
      const auto swa_ly = axd::plan::compute_tp2_kv_layout(swa32, 8192, 2, false, 512, 40);
      AXD_EXPECT(swa_ly.num_swa_snaps == 4 && swa_ly.swa_kv_cap_tokens == 2 * 4608 + 4 * 4608 + 40,
                 "R3 P1-3: compute_tp2_kv_layout matches TP2 engine SWA ring + 4x snapshots + scratch exactly");
      const uint64_t g0_swa = (9ull << 30) + (384ull << 20);   // 9.375 GiB
      const uint64_t g1_swa = (11ull << 30) + (512ull << 20);  // 11.5 GiB
      const auto swa_explicit_57 = axd::plan::resolve_tp2_asymmetric_split(
          swa32, 8192, vx::KvMode::F16, 2, g0_swa, 570.0, g1_swa, 430.0, {57.0f, 43.0f});
      AXD_EXPECT(!swa_explicit_57.fits_both_gpus && swa_explicit_57.est_gpu0_bytes > g0_swa,
                 "R3 P1-3: 57:43 multi-slot SWA TP=2 accurately detects >9.375 GiB GPU0 overflow with 4x SWA snapshots");
      const auto swa_auto = axd::plan::resolve_tp2_asymmetric_split(
          swa32, 8192, vx::KvMode::F16, 2, g0_swa, 570.0, g1_swa, 430.0);
      AXD_EXPECT(swa_auto.fits_both_gpus && swa_auto.ratio0 <= 0.51f &&
                     swa_auto.est_gpu0_bytes <= g0_swa - (512ull << 20) &&
                     swa_auto.est_gpu1_bytes <= g1_swa - (512ull << 20),
                 "R3 P1-3: auto TP=2 shifts away from overflowing 57:43 onto larger GPU1 so both GPUs fit with snapshots");
    }

    // P0-1, P1-5, P1-9 with realistic multi-family synthetic GGUFs
    const fs::path reg_dir = fs::temp_directory_path() / ("bxd_r1_reg_" + std::to_string(vx::platform::now_ns()));
    std::error_code ec;
    fs::create_directories(reg_dir, ec);
    auto write_meta_gguf = [](const fs::path& p, const std::string& arch, uint32_t n_layer, uint32_t n_embd,
                              bool has_tokens, uint32_t text_hidden = 0, std::vector<int64_t> target_layers = {}) {
      std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
      vx::gguf::Value v_arch; v_arch.type = vx::gguf::ValueType::STRING; v_arch.s = arch;
      kvs.emplace_back("general.architecture", v_arch);
      if (n_layer > 0) {
        vx::gguf::Value v_bc; v_bc.type = vx::gguf::ValueType::U32; v_bc.i = static_cast<int64_t>(n_layer);
        kvs.emplace_back(arch + ".block_count", v_bc);
      }
      if (n_embd > 0) {
        vx::gguf::Value v_em; v_em.type = vx::gguf::ValueType::U32; v_em.i = static_cast<int64_t>(n_embd);
        kvs.emplace_back(arch + ".embedding_length", v_em);
      }
      if (text_hidden > 0) {
        vx::gguf::Value v_th; v_th.type = vx::gguf::ValueType::U32; v_th.i = static_cast<int64_t>(text_hidden);
        kvs.emplace_back(arch + ".text_hidden_size", v_th);
      }
      if (!target_layers.empty()) {
        vx::gguf::Value v_tl; v_tl.type = vx::gguf::ValueType::ARRAY; v_tl.elem = vx::gguf::ValueType::I32;
        v_tl.ints = target_layers; v_tl.count = target_layers.size();
        kvs.emplace_back("dflash.target_layer_ids", v_tl);
      }
      if (has_tokens) {
        vx::gguf::Value v_tok; v_tok.type = vx::gguf::ValueType::ARRAY; v_tok.elem = vx::gguf::ValueType::STRING;
        v_tok.strings = {"<pad>", "a", "b"}; v_tok.count = v_tok.strings.size();
        kvs.emplace_back("tokenizer.ggml.tokens", v_tok);
      }
      std::vector<uint8_t> zeros(64, 0);
      std::vector<vx::gguf::OutTensorSlice> ts = {
          {"blk.0.w", {16}, static_cast<uint32_t>(vx::GgmlType::F32), 64, zeros.data(), {}}
      };
      (void)vx::gguf::write_gguf_file_or_shards(p, kvs, ts, 0);
    };

    // P1-5: Mixed directory never cross-wires Gemma 4 vs Muse vs Llama companions
    const fs::path mix_dir = reg_dir / "mixed_out";
    fs::create_directories(mix_dir, ec);
    const fs::path g4_main = mix_dir / "gemma4-31b-win16g.gguf";
    const fs::path mu_main = mix_dir / "muse-glimmer-30b-win12g.gguf";
    const fs::path ll_main = mix_dir / "llama3-8b-q4.gguf";
    const fs::path g4_vis  = mix_dir / "gemma4-vision-f16.gguf";
    const fs::path mu_vis  = mix_dir / "muse-vision-nvfp4.gguf";
    const fs::path g4_df   = mix_dir / "gemma4-dflash2-nvfp4.gguf";
    write_meta_gguf(g4_main, "gemma4", 60, 5376, true);
    write_meta_gguf(mu_main, "muse_glimmer", 48, 6656, true);
    write_meta_gguf(ll_main, "llama", 32, 4096, true);
    write_meta_gguf(g4_vis,  "gemma4_vision", 27, 0, false, 5376);
    write_meta_gguf(mu_vis,  "muse_glimmer_vision", 24, 0, false, 6656);
    write_meta_gguf(g4_df,   "dflash", 5, 5376, false, 0, {5, 15, 25, 35, 55});

    const auto bg4 = axd::cli::discover_model_bundle(g4_main, 16ull << 30, "", true, true);
    const auto bmu = axd::cli::discover_model_bundle(mu_main, 16ull << 30, "", true, true);
    const auto bll = axd::cli::discover_model_bundle(ll_main, 16ull << 30, "", true, true);
    AXD_EXPECT(bg4.drafter_path == g4_df && bg4.mmproj_path == g4_vis,
               "Mixed dir attaches Gemma 4 DFlash + Gemma 4 Vision to Gemma 4");
    AXD_EXPECT(bmu.drafter_path.empty() && bmu.mmproj_path == mu_vis,
               "Mixed dir refuses Gemma 4 DFlash for Muse and picks Muse Vision (no cross-wiring)");
    AXD_EXPECT(bll.drafter_path.empty() && bll.mmproj_path.empty(),
               "Mixed dir refuses both Gemma 4 DFlash and Gemma/Muse Vision for Llama 3");

    // P1-9: Explicit non-matching filter throws instead of silently picking an unrelated MainModel
    bool threw_filter = false;
    try { (void)axd::cli::discover_model_bundle(mix_dir, 0, "NONEXISTENT_Q9_FILTER", true, true); }
    catch (const std::exception&) { threw_filter = true; }
    AXD_EXPECT(threw_filter, "discover_model_bundle rejects explicit non-matching :filter instead of silent fallback");

    // P0-1 + R2 P0-1: remove_cached_bundle never wipes a folder just because folder name == model ID!
    const fs::path cache_root = reg_dir / "cache";
    const fs::path repo_dir = cache_root / "myorg__multi-quant";
    fs::create_directories(repo_dir, ec);
    const fs::path q4_p = repo_dir / "demo-Q4_K_M.gguf";
    const fs::path q8_p = repo_dir / "demo-Q8_0.gguf";
    const fs::path sh_v = repo_dir / "gemma4-vision-f16.gguf";
    write_meta_gguf(q4_p, "gemma4", 60, 5376, true);
    write_meta_gguf(q8_p, "gemma4", 60, 5376, true);
    write_meta_gguf(sh_v, "gemma4_vision", 27, 0, false, 5376);
    AXD_EXPECT(axd::cli::remove_cached_bundle("demo-Q4_K_M", cache_root) &&
                   !fs::exists(q4_p, ec) && fs::exists(q8_p, ec) && fs::exists(sh_v, ec),
               "remove_cached_bundle(model_id) deletes ONLY target model in multi-model repo dir");
    AXD_EXPECT(axd::cli::remove_cached_bundle("myorg/multi-quant", cache_root) && !fs::exists(repo_dir, ec),
               "remove_cached_bundle(org/repo) deletes entire repo cache directory");

    const fs::path same_name_dir = cache_root / "gemma4";
    fs::create_directories(same_name_dir, ec);
    const fs::path g4_a = same_name_dir / "gemma4.gguf";
    const fs::path g4_b = same_name_dir / "gemma4-Q8.gguf";
    write_meta_gguf(g4_a, "gemma4", 60, 5376, true);
    write_meta_gguf(g4_b, "gemma4", 60, 5376, true);
    AXD_EXPECT(axd::cli::remove_cached_bundle("gemma4", cache_root) &&
                   !fs::exists(g4_a, ec) && fs::exists(g4_b, ec),
               "R2 P0-1: remove_cached_bundle('gemma4') removes ONLY gemma4.gguf even when folder is named 'gemma4'");

    // R3 P0-1: Exact case priority (`Gemma4` vs `gemma4`) AND repo-slug-vs-model-ID conflict guard (`org__demo`)!
    {
      const fs::path case_a = cache_root / "a__demo";
      const fs::path case_b = cache_root / "b__demo";
      fs::create_directories(case_a, ec);
      fs::create_directories(case_b, ec);
      const fs::path up_g4 = case_a / "Gemma4.gguf";
      const fs::path lo_g4 = case_b / "gemma4.gguf";
      write_meta_gguf(up_g4, "gemma4", 60, 5376, true);
      write_meta_gguf(lo_g4, "gemma4", 60, 5376, true);
      AXD_EXPECT(axd::cli::remove_cached_bundle("gemma4", cache_root) &&
                     fs::exists(up_g4, ec) && !fs::exists(lo_g4, ec),
                 "R3 P0-1: remove_cached_bundle prefers exact case match ('gemma4' leaves 'Gemma4' intact)");

      const fs::path slug_dir = cache_root / "org__demo";
      fs::create_directories(slug_dir, ec);
      const fs::path slug_m1 = slug_dir / "org__demo.gguf";
      const fs::path slug_m2 = slug_dir / "demo-Q8.gguf";
      write_meta_gguf(slug_m1, "gemma4", 60, 5376, true);
      write_meta_gguf(slug_m2, "gemma4", 60, 5376, true);
      bool threw_conflict = false;
      try { (void)axd::cli::remove_cached_bundle("org__demo", cache_root); }
      catch (const std::exception&) { threw_conflict = true; }
      AXD_EXPECT(threw_conflict && fs::exists(slug_m1, ec) && fs::exists(slug_m2, ec),
                 "R3 P0-1: remove_cached_bundle refuses ambiguous repo-slug vs model-ID conflict ('org__demo')");
      AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo", cache_root) && !fs::exists(slug_dir, ec),
                 "R3 P0-1: explicit 'hf:org/demo' removes repository directory cleanly");
    }

    // R3 P0-2 + R4 P1-3 + R4 P1-4: Split shard expansion, exact split-filename selection, and incomplete local split rejection!
    {
      const std::vector<std::string> all_shards = {
          "m-Q4-00001-of-00002.gguf", "m-Q4-00002-of-00002.gguf", "mmproj-vision.gguf"};
      const auto expanded = axd::cli::expand_and_validate_split_selection(
          all_shards, {"m-Q4-00001-of-00002.gguf"});
      AXD_EXPECT(expanded.size() == 2 && expanded[0] == "m-Q4-00001-of-00002.gguf" &&
                     expanded[1] == "m-Q4-00002-of-00002.gguf",
                 "R3 P0-2: selecting shard 1 expands to full split GGUF group");
      bool threw_incomplete = false;
      try {
        (void)axd::cli::expand_and_validate_split_selection(
            {"m-Q4-00001-of-00002.gguf"}, {"m-Q4-00001-of-00002.gguf"});
      } catch (const std::exception&) {
        threw_incomplete = true;
      }
      AXD_EXPECT(threw_incomplete, "R3 P0-2: incomplete split GGUF group is rejected before downloading");

      // R4 P1-4: Local/offline scan rejects incomplete split group (`00001-of-00002` missing shard 2)!
      const fs::path split_dir = reg_dir / "split_local_check";
      fs::create_directories(split_dir, ec);
      const fs::path sp1 = split_dir / "m-Q4-00001-of-00002.gguf";
      const fs::path sp2 = split_dir / "m-Q4-00002-of-00002.gguf";
      write_meta_gguf(sp1, "llama", 32, 4096, true);
      bool threw_local_inc = false;
      try { (void)axd::cli::discover_model_bundle(split_dir, 0, "m-Q4-00002-of-00002.gguf"); }
      catch (const std::exception&) { threw_local_inc = true; }
      AXD_EXPECT(threw_local_inc, "R4 P1-4: local/offline bundle discovery rejects incomplete split GGUF (missing shard 2)");

      // R4 P1-3 + R5 P1-3: Explicit split filter selects exact (base_stem, shard_total) even when BOTH a larger
      // `m-Q4_K_M.gguf` AND a 3-shard V2 (`00001..00003-of-00003`) with the same `m-Q4` stem coexist!
      write_meta_gguf(sp2, "llama", 32, 4096, false);
      const fs::path sp3_1 = split_dir / "m-Q4-00001-of-00003.gguf";
      const fs::path sp3_2 = split_dir / "m-Q4-00002-of-00003.gguf";
      const fs::path sp3_3 = split_dir / "m-Q4-00003-of-00003.gguf";
      write_meta_gguf(sp3_1, "llama", 32, 4096, true);
      write_meta_gguf(sp3_2, "llama", 32, 4096, false);
      write_meta_gguf(sp3_3, "llama", 32, 4096, false);
      const fs::path bigger_other = split_dir / "m-Q4_K_M.gguf";
      write_meta_gguf(bigger_other, "llama", 32, 4096, true);
      {
        std::ofstream pad(bigger_other, std::ios::binary | std::ios::app);
        std::string extra(65536, '\0');
        pad.write(extra.data(), static_cast<std::streamsize>(extra.size()));
      }
      const auto picked_split = axd::cli::discover_model_bundle(split_dir, 0, "m-Q4-00001-of-00002.gguf");
      const auto picked_split3 = axd::cli::discover_model_bundle(split_dir, 0, "m-Q4-00001-of-00003.gguf");
      AXD_EXPECT(picked_split.main_path == sp1 && picked_split.num_shards == 2 &&
                     picked_split3.main_path == sp3_1 && picked_split3.num_shards == 3,
                 "R4/R5 P1-3: coexisting 2-shard & 3-shard groups with same stem remain distinct and match exact shard_total");

      // R5 P0-2: Checksum source disagreement between SHA256SUMS.txt and LFS OID throws immediately!
      const std::string sha_v1(64, 'a');
      const std::string sha_v2(64, 'b');
      AXD_EXPECT(axd::cli::resolve_verified_expected_sha(sha_v2, sha_v2, true, "m.gguf") == sha_v2 &&
                     axd::cli::resolve_verified_expected_sha("", sha_v2, true, "m.gguf") == sha_v2 &&
                     axd::cli::resolve_verified_expected_sha(sha_v1, sha_v2, false, "m.gguf").empty(),
                 "R5 P0-2: resolve_verified_expected_sha resolves matching SHA256SUMS / LFS OID cleanly");
      bool threw_sha_conflict = false;
      try { (void)axd::cli::resolve_verified_expected_sha(sha_v1, sha_v2, true, "m.gguf"); }
      catch (const std::exception&) { threw_sha_conflict = true; }
      AXD_EXPECT(threw_sha_conflict,
                 "R5 P0-2: resolve_verified_expected_sha rejects mismatch between SHA256SUMS.txt and LFS OID");
    }

      // R4/R5/R6 P0-1: Disambiguated `/` model ID (`org/m`) vs repo dir (`org__m`) conflict guard EVEN AFTER `rm m`
      // AND EVEN WHEN `--cache-dir` HAS A TRAILING SLASH (`cache/`)!
    {
      const fs::path rm_cache = reg_dir / "rm_slash_cache";
      const fs::path rm_cache_trailing = vx::platform::utf8_path(vx::platform::path_to_utf8(rm_cache) + "/");
      const fs::path sub_org = rm_cache / "org";
      const fs::path repo_org_m = rm_cache / "org__m";
      fs::create_directories(sub_org, ec);
      fs::create_directories(repo_org_m, ec);
      const fs::path root_m = rm_cache / "m.gguf";
      const fs::path org_m = sub_org / "m.gguf";
      const fs::path repo_other = repo_org_m / "other.gguf";
      write_meta_gguf(root_m, "llama", 32, 4096, true);
      write_meta_gguf(org_m, "llama", 32, 4096, true);
      write_meta_gguf(repo_other, "llama", 32, 4096, true);

      // Step 1: Delete root `m` FIRST via trailing-slash cache path (`cache/`), then try `rm org/m`:
      AXD_EXPECT(axd::cli::remove_cached_bundle("m", rm_cache_trailing) &&
                     !fs::exists(root_m, ec) && fs::exists(org_m, ec),
                 "R5/R6 P0-1: removing root 'm' with trailing-slash cache_dir leaves 'org/m.gguf' intact");
      bool threw_slash_conflict = false;
      try { (void)axd::cli::remove_cached_bundle("org/m", rm_cache_trailing); }
      catch (const std::exception&) { threw_slash_conflict = true; }
      AXD_EXPECT(threw_slash_conflict && fs::exists(org_m, ec) && fs::exists(repo_other, ec),
                 "R5/R6 P0-1: bxd rm 'org/m' with trailing-slash cache_dir STILL refuses conflict with 'org__m'");

      // Step 2: Explicit `hf:org/m` deletes ONLY repo dir `org__m`, leaving `org/m.gguf` intact!
      const fs::path rm_cache_dot = rm_cache / ".";
      AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/m", rm_cache_dot) &&
                     !fs::exists(repo_org_m, ec) && fs::exists(org_m, ec),
                 "R4/R6 P0-1: explicit 'hf:org/m' with trailing-dot cache_dir deletes ONLY 'org__m'");

      // Step 3: Now that `org__m` is gone, `bxd rm org/m` deletes `org/m.gguf` AND prunes empty `org/` dir!
      AXD_EXPECT(axd::cli::remove_cached_bundle("org/m", rm_cache_trailing) &&
                     !fs::exists(org_m, ec) && !fs::exists(sub_org, ec),
                 "R5/R6 P0-1: non-conflicting qualified path 'org/m' with trailing-slash cache_dir deletes model & empty parent dir");
    }

    // R6 P1-3 + R7 P0-1: Coexisting root single + 2-shard & 3-shard split groups with the same stem receive
    // stable shard-1 IDs (`m-Q4-00001-of-00002`, `m-Q4-00001-of-00003`) that NEVER reassign on sibling deletion,
    // and coarse `org__repo/m-Q4` NEVER deletes the wrong split group!
    {
      const fs::path split_rm_cache = reg_dir / "rm_split_coexist";
      const fs::path repo_sub = split_rm_cache / "org__repo";
      fs::create_directories(repo_sub, ec);
      const fs::path root_single = split_rm_cache / "m-Q4.gguf";
      const fs::path s2_1 = repo_sub / "m-Q4-00001-of-00002.gguf";
      const fs::path s2_2 = repo_sub / "m-Q4-00002-of-00002.gguf";
      const fs::path s3_1 = repo_sub / "m-Q4-00001-of-00003.gguf";
      const fs::path s3_2 = repo_sub / "m-Q4-00002-of-00003.gguf";
      const fs::path s3_3 = repo_sub / "m-Q4-00003-of-00003.gguf";
      write_meta_gguf(root_single, "llama", 32, 4096, true);
      write_meta_gguf(s2_1, "llama", 32, 4096, true);
      write_meta_gguf(s2_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_1, "llama", 32, 4096, true);
      write_meta_gguf(s3_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_3, "llama", 32, 4096, false);

      const auto listed0 = axd::cli::list_cached_bundles(split_rm_cache);
      AXD_EXPECT(listed0.size() == 3 && listed0[0].id == "m-Q4" && listed0[0].num_shards == 1 &&
                     listed0[1].id == "m-Q4-00001-of-00002" && listed0[1].num_shards == 2 &&
                     listed0[2].id == "m-Q4-00001-of-00003" && listed0[2].num_shards == 3,
                 "R7 P0-1: coexisting root + 2-shard + 3-shard models get stable intrinsic IDs");

      // Delete root `m-Q4` FIRST, then verify coarse `org__repo/m-Q4` does NOT delete 2-shard OR 3-shard!
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-Q4", split_rm_cache) && !fs::exists(root_single, ec),
                 "R7 P0-1: removing root 'm-Q4' leaves split groups intact");
      const auto listed1 = axd::cli::list_cached_bundles(split_rm_cache);
      AXD_EXPECT(listed1.size() == 2 && listed1[0].id == "m-Q4-00001-of-00002" &&
                     listed1[1].id == "m-Q4-00001-of-00003",
                 "R7 P0-1: split group IDs do NOT shift after deleting root sibling");
      AXD_EXPECT(!axd::cli::remove_cached_bundle("org__repo/m-Q4", split_rm_cache) &&
                     fs::exists(s2_1, ec) && fs::exists(s3_1, ec),
                 "R7 P0-1: coarse 'org__repo/m-Q4' never deletes the wrong split group when 2-shard & 3-shard coexist");

      // Recreate root single `m-Q4.gguf` and delete 2-shard FIRST while keeping root intact (R8 P1-1):
      write_meta_gguf(root_single, "llama", 32, 4096, true);
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-Q4-00001-of-00002", split_rm_cache) &&
                     !fs::exists(s2_1, ec) && !fs::exists(s2_2, ec) &&
                     fs::exists(root_single, ec) && fs::exists(s3_1, ec),
                 "R8 P1-1: deleting 2-shard while root single exists leaves 3-shard & root single intact");
      const auto listed_after_2 = axd::cli::list_cached_bundles(split_rm_cache);
      AXD_EXPECT(listed_after_2.size() == 2 && listed_after_2[0].id == "m-Q4" &&
                     listed_after_2[1].id == "m-Q4-00001-of-00003",
                 "R8 P1-1: 3-shard keeps its exact intrinsic ID 'm-Q4-00001-of-00003' after 2-shard deletion");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-Q4-00001-of-00003", split_rm_cache) &&
                     !fs::exists(s3_1, ec) && !fs::exists(s3_2, ec) && !fs::exists(s3_3, ec) &&
                     !fs::exists(repo_sub, ec) && fs::exists(root_single, ec),
                 "R8 P1-1: deleting 3-shard by 'm-Q4-00001-of-00003' succeeds & prunes folder while keeping root single");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-Q4", split_rm_cache) && !fs::exists(root_single, ec),
                 "R8 P1-1: root single 'm-Q4' deletes cleanly afterward");
    }

    // R8 P0-1 + P1-1: Cross-directory split models NEVER steal bare `m` from a subdir model, and listed
    // display IDs NEVER collide with another bundle's alias!
    {
      const fs::path xdir_cache = reg_dir / "rm_crossdir_split";
      const fs::path sub_repo = xdir_cache / "org__repo";
      fs::create_directories(sub_repo, ec);
      const fs::path r2_1 = xdir_cache / "m-00001-of-00002.gguf";
      const fs::path r2_2 = xdir_cache / "m-00002-of-00002.gguf";
      const fs::path r3_1 = xdir_cache / "m-00001-of-00003.gguf";
      const fs::path r3_2 = xdir_cache / "m-00002-of-00003.gguf";
      const fs::path r3_3 = xdir_cache / "m-00003-of-00003.gguf";
      const fs::path sub_single = sub_repo / "m.gguf";
      write_meta_gguf(r2_1, "llama", 32, 4096, true);
      write_meta_gguf(r2_2, "llama", 32, 4096, false);
      write_meta_gguf(r3_1, "llama", 32, 4096, true);
      write_meta_gguf(r3_2, "llama", 32, 4096, false);
      write_meta_gguf(r3_3, "llama", 32, 4096, false);
      write_meta_gguf(sub_single, "llama", 32, 4096, true);

      // P0-1: Delete root 2-shard -> root 3-shard stays `m-00001-of-00003`, `org__repo/m.gguf` stays `m`!
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00002", xdir_cache) &&
                     !fs::exists(r2_1, ec) && fs::exists(r3_1, ec) && fs::exists(sub_single, ec),
                 "R8 P0-1: deleting root 2-shard preserves root 3-shard and subdir 'm.gguf'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m", xdir_cache) &&
                     !fs::exists(sub_single, ec) && fs::exists(r3_1, ec),
                 "R8 P0-1: 'bxd rm m' deletes ONLY subdir 'm.gguf' (root 3-shard NEVER steals 'm')");
      // Now ONLY root 3-shard remains: globally unique short alias `m` cleanly deletes root 3-shard!
      AXD_EXPECT(axd::cli::remove_cached_bundle("m", xdir_cache) && !fs::exists(r3_1, ec),
                 "R8 P0-1: globally unique short alias 'm' deletes sole remaining 3-shard model");

      // P1-1: Root 2-shard + root 3-shard + subdir 2-shard (`org__repo/m-00001-of-00002`):
      fs::create_directories(sub_repo, ec);
      const fs::path s2_1 = sub_repo / "m-00001-of-00002.gguf";
      const fs::path s2_2 = sub_repo / "m-00002-of-00002.gguf";
      write_meta_gguf(r2_1, "llama", 32, 4096, true);
      write_meta_gguf(r2_2, "llama", 32, 4096, false);
      write_meta_gguf(r3_1, "llama", 32, 4096, true);
      write_meta_gguf(r3_2, "llama", 32, 4096, false);
      write_meta_gguf(r3_3, "llama", 32, 4096, false);
      write_meta_gguf(s2_1, "llama", 32, 4096, true);
      write_meta_gguf(s2_2, "llama", 32, 4096, false);

      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00002", xdir_cache) &&
                     !fs::exists(r2_1, ec) && fs::exists(s2_1, ec) && fs::exists(r3_1, ec),
                 "R8 P1-1: listed ID 'm-00001-of-00002' deletes ONLY root 2-shard without colliding with subdir 2-shard");
      AXD_EXPECT(axd::cli::remove_cached_bundle("org__repo/m-00001-of-00002", xdir_cache) &&
                     !fs::exists(s2_1, ec) && fs::exists(r3_1, ec),
                 "R8 P1-1: qualified ID 'org__repo/m-00001-of-00002' deletes ONLY subdir 2-shard");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00003", xdir_cache) && !fs::exists(r3_1, ec),
                 "R8 P1-1: remaining root 3-shard deletes cleanly");
    }

    // R7 P0-2: Root-level coexisting split models inside `org/` + `org/org__m/` repo conflict protection!
    {
      const fs::path root_org = reg_dir / "org";
      const fs::path root_org_trailing = vx::platform::utf8_path(vx::platform::path_to_utf8(root_org) + "/");
      const fs::path repo_org_m = root_org / "org__m";
      fs::create_directories(repo_org_m, ec);
      const fs::path s2_1 = root_org / "m-00001-of-00002.gguf";
      const fs::path s2_2 = root_org / "m-00002-of-00002.gguf";
      const fs::path s3_1 = root_org / "m-00001-of-00003.gguf";
      const fs::path s3_2 = root_org / "m-00002-of-00003.gguf";
      const fs::path s3_3 = root_org / "m-00003-of-00003.gguf";
      const fs::path repo_other = repo_org_m / "other.gguf";
      write_meta_gguf(s2_1, "llama", 32, 4096, true);
      write_meta_gguf(s2_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_1, "llama", 32, 4096, true);
      write_meta_gguf(s3_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_3, "llama", 32, 4096, false);
      write_meta_gguf(repo_other, "llama", 32, 4096, true);

      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00002", root_org_trailing) &&
                     !fs::exists(s2_1, ec) && fs::exists(s3_1, ec),
                 "R7 P0-2: deleting root 2-shard 'm-00001-of-00002' preserves root 3-shard & org__m");
      bool threw_root_conflict = false;
      try { (void)axd::cli::remove_cached_bundle("org/m", root_org_trailing); }
      catch (const std::exception&) { threw_root_conflict = true; }
      AXD_EXPECT(threw_root_conflict && fs::exists(repo_other, ec) && fs::exists(s3_1, ec),
                 "R7 P0-2: bxd rm 'org/m' against cache root 'org/' refuses to silently delete 'org/org__m/'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/m", root_org_trailing) &&
                     !fs::exists(repo_org_m, ec) && fs::exists(s3_1, ec),
                 "R7 P0-2: explicit 'hf:org/m' deletes ONLY 'org/org__m/'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m-00001-of-00003", root_org_trailing) &&
                     !fs::exists(s3_1, ec) && fs::exists(root_org, ec),
                 "R7 P0-2: removing last root model deletes model shards while keeping cache root 'org/' intact");
    }

    // R7 P0-3 + R8 P1-2: OS-canonical resolution (never lexical `..` collapse before OS path resolution!)
    {
      const fs::path sym_base = reg_dir / "sym_rm_test";
      const fs::path srv_rel = sym_base / "srv" / "releases";
      const fs::path srv_v1 = srv_rel / "v1";
      const fs::path real_cache = srv_rel / "cache";
      const fs::path real_repo = real_cache / "org__demo";
      const fs::path app_dir = sym_base / "app";
      const fs::path wrong_cache = app_dir / "cache";
      const fs::path wrong_repo = wrong_cache / "org__demo";
      fs::create_directories(srv_v1, ec);
      fs::create_directories(real_repo, ec);
      fs::create_directories(wrong_repo, ec);
      write_meta_gguf(real_repo / "demo.gguf", "llama", 32, 4096, true);
      write_meta_gguf(wrong_repo / "demo.gguf", "llama", 32, 4096, true);
      const fs::path link_cur = app_dir / "current";
      std::error_code sym_ec;
      fs::create_directory_symlink(srv_v1, link_cur, sym_ec);
      if (!sym_ec) {
        // Match the EXACT directory resolved by the host OS (on POSIX, `current/../cache` resolves through the
        // symlink to `srv/releases/cache`; on Win32, `GetFullPathNameW` collapses `..` before symlink traversal):
        const fs::path via_symlink = link_cur / ".." / "cache";
        std::error_code eq_ec1, eq_ec2;
        const bool os_is_real = fs::equivalent(via_symlink, real_cache, eq_ec1) && !eq_ec1;
        const bool os_is_wrong = fs::equivalent(via_symlink, wrong_cache, eq_ec2) && !eq_ec2;
        AXD_EXPECT(os_is_real != os_is_wrong,
                   "R7 P0-3 / R8 P1-2: via_symlink must resolve to exactly one of real_cache (POSIX) or wrong_cache (Win32)");
#if !defined(_WIN32)
        AXD_EXPECT(os_is_real && !os_is_wrong,
                   "R7 P0-3 / R8 P1-2 (POSIX): OS resolves symlink + '..' to real_cache");
#endif
        if (os_is_real) {
          AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo", via_symlink) &&
                         !fs::exists(real_repo, ec) && fs::exists(wrong_repo, ec),
                     "R7 P0-3: remove_cached_bundle matches OS canonical symlink target (real_cache)");
        } else {
          AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo", via_symlink) &&
                         !fs::exists(wrong_repo, ec) && fs::exists(real_repo, ec),
                     "R8 P1-2: remove_cached_bundle matches OS Win32 path target (wrong_cache)");
        }
      }
    }

    // R9 P0-1, P0-2, P0-3: Duplicate split repo-slug guard, CI ambiguity across split+single, and Linux case-ext files!
    {
      // R9 P0-1: Duplicate split models sharing `org__demo` base_name STILL block bare `bxd rm org__demo` repo deletion!
      const fs::path dup_slug_cache = reg_dir / "rm_r9_dup_slug";
      const fs::path dup_slug_repo = dup_slug_cache / "org__demo";
      fs::create_directories(dup_slug_repo, ec);
      const fs::path r2_1 = dup_slug_cache / "org__demo-00001-of-00002.gguf";
      const fs::path r2_2 = dup_slug_cache / "org__demo-00002-of-00002.gguf";
      const fs::path s3_1 = dup_slug_repo / "org__demo-00001-of-00003.gguf";
      const fs::path s3_2 = dup_slug_repo / "org__demo-00002-of-00003.gguf";
      const fs::path s3_3 = dup_slug_repo / "org__demo-00003-of-00003.gguf";
      const fs::path sibling_q8 = dup_slug_repo / "demo-Q8.gguf";
      write_meta_gguf(r2_1, "llama", 32, 4096, true);
      write_meta_gguf(r2_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_1, "llama", 32, 4096, true);
      write_meta_gguf(s3_2, "llama", 32, 4096, false);
      write_meta_gguf(s3_3, "llama", 32, 4096, false);
      write_meta_gguf(sibling_q8, "llama", 32, 4096, true);
      bool threw_dup_slug = false;
      try { (void)axd::cli::remove_cached_bundle("org__demo", dup_slug_cache); }
      catch (const std::exception&) { threw_dup_slug = true; }
      AXD_EXPECT(threw_dup_slug && fs::exists(sibling_q8, ec) && fs::exists(r2_1, ec) && fs::exists(s3_1, ec),
                 "R9 P0-1: duplicate split models with base_name 'org__demo' block silent repo deletion of org__demo/");

      // R9 P0-2: Case-insensitive `GEMMA4` across split `Gemma4` + single `gemma4` MUST fail as ambiguous!
      const fs::path ci_ambig_cache = reg_dir / "rm_r9_ci_ambig";
      const fs::path dir_a = ci_ambig_cache / "a__demo";
      const fs::path dir_b = ci_ambig_cache / "b__demo";
      fs::create_directories(dir_a, ec);
      fs::create_directories(dir_b, ec);
      const fs::path g_sp1 = dir_a / "Gemma4-00001-of-00002.gguf";
      const fs::path g_sp2 = dir_a / "Gemma4-00002-of-00002.gguf";
      const fs::path g_sng = dir_b / "gemma4.gguf";
      write_meta_gguf(g_sp1, "gemma4", 32, 4096, true);
      write_meta_gguf(g_sp2, "gemma4", 32, 4096, false);
      write_meta_gguf(g_sng, "gemma4", 32, 4096, true);
      bool threw_ci_ambig = false;
      try { (void)axd::cli::remove_cached_bundle("GEMMA4", ci_ambig_cache); }
      catch (const std::exception&) { threw_ci_ambig = true; }
      AXD_EXPECT(threw_ci_ambig && fs::exists(g_sp1, ec) && fs::exists(g_sng, ec),
                 "R9 P0-2: ambiguous CI query 'GEMMA4' refuses to delete when 'Gemma4' split & 'gemma4' single coexist");
      AXD_EXPECT(axd::cli::remove_cached_bundle("Gemma4", ci_ambig_cache) &&
                     !fs::exists(g_sp1, ec) && fs::exists(g_sng, ec),
                 "R9 P0-2: exact-case 'Gemma4' deletes ONLY the split model");
      AXD_EXPECT(axd::cli::remove_cached_bundle("gemma4", ci_ambig_cache) && !fs::exists(g_sng, ec),
                 "R9 P0-2: exact-case 'gemma4' deletes ONLY the single model");

      // R10 P0-1: Duplicate `Gemma4` split groups + `gemma4.gguf` single -> `Gemma4` / `GEMMA4` MUST fail as ambiguous!
      const fs::path dup_sp_ci = reg_dir / "rm_r10_dup_split_ci";
      const fs::path ds_a = dup_sp_ci / "a__demo";
      const fs::path ds_b = dup_sp_ci / "b__demo";
      const fs::path ds_c = dup_sp_ci / "c__demo";
      fs::create_directories(ds_a, ec);
      fs::create_directories(ds_b, ec);
      fs::create_directories(ds_c, ec);
      write_meta_gguf(ds_a / "Gemma4-00001-of-00002.gguf", "gemma4", 32, 4096, true);
      write_meta_gguf(ds_a / "Gemma4-00002-of-00002.gguf", "gemma4", 32, 4096, false);
      write_meta_gguf(ds_b / "Gemma4-00001-of-00003.gguf", "gemma4", 32, 4096, true);
      write_meta_gguf(ds_b / "Gemma4-00002-of-00003.gguf", "gemma4", 32, 4096, false);
      write_meta_gguf(ds_b / "Gemma4-00003-of-00003.gguf", "gemma4", 32, 4096, false);
      const fs::path ds_single = ds_c / "gemma4.gguf";
      write_meta_gguf(ds_single, "gemma4", 32, 4096, true);
      bool threw_r10_cap = false, threw_r10_allcaps = false;
      try { (void)axd::cli::remove_cached_bundle("Gemma4", dup_sp_ci); }
      catch (const std::exception&) { threw_r10_cap = true; }
      try { (void)axd::cli::remove_cached_bundle("GEMMA4", dup_sp_ci); }
      catch (const std::exception&) { threw_r10_allcaps = true; }
      AXD_EXPECT(threw_r10_cap && threw_r10_allcaps && fs::exists(ds_single, ec),
                 "R10 P0-1: duplicate 'Gemma4' splits block CI deletion of 'gemma4.gguf' on 'Gemma4'/'GEMMA4'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("gemma4", dup_sp_ci) && !fs::exists(ds_single, ec),
                 "R10 P0-1: exact-case 'gemma4' still deletes ONLY 'gemma4.gguf'");

      // R12 P0-1: Single `m.gguf` coexisting with split `m.gguf-00001-of-00002.gguf`..`00002` in subdir:
      // `bxd rm m.gguf` MUST reject as ambiguous (preserving BOTH models!), while sole `solo.gguf` still deletes via `solo.gguf`!
      const fs::path r12_cache = reg_dir / "rm_r12_split_vs_fn";
      const fs::path r12_sub = r12_cache / "org__repo";
      fs::create_directories(r12_sub, ec);
      const fs::path r12_sng = r12_sub / "m.gguf";
      const fs::path r12_sp1 = r12_sub / "m.gguf-00001-of-00002.gguf";
      const fs::path r12_sp2 = r12_sub / "m.gguf-00002-of-00002.gguf";
      const fs::path r12_solo = r12_sub / "solo.gguf";
      write_meta_gguf(r12_sng, "llama", 32, 4096, true);
      write_meta_gguf(r12_sp1, "llama", 32, 4096, true);
      write_meta_gguf(r12_sp2, "llama", 32, 4096, false);
      write_meta_gguf(r12_solo, "llama", 32, 4096, true);
      bool threw_r12_fn_split = false;
      try { (void)axd::cli::remove_cached_bundle("m.gguf", r12_cache); }
      catch (const std::exception&) { threw_r12_fn_split = true; }
      AXD_EXPECT(threw_r12_fn_split && fs::exists(r12_sng, ec) && fs::exists(r12_sp1, ec) && fs::exists(r12_sp2, ec),
                 "R12 P0-1: 'bxd rm m.gguf' rejects ambiguity between single 'm.gguf' and split 'm.gguf-00001-of-00002.gguf'");
      AXD_EXPECT(axd::cli::remove_cached_bundle("solo.gguf", r12_cache) && !fs::exists(r12_solo, ec),
                 "R12 P0-1: non-colliding subdir single 'solo.gguf' remains deletable by full filename");

#if !defined(_WIN32)
      // R9 P0-3 + R10 P0-1/P0-2 + R11 P0-1/P0-2 (Linux case-sensitive FS):
      // 1) Subdir dup-ext singles (`org__repo/m.GGUF`, `org__repo/m.gguf`) ALWAYS get `<dir>/<filename>` from
      //    the start so adding a new root `m.gguf` later NEVER redirects a listed ID to the new root file!
      // 2) Full filenames are reserved and retained as exact-only aliases so sequential `rm m.GGUF` -> `rm m.gguf`
      //    deletes ONLY the exact original targets across all 4 files.
      // 3) Case-insensitive repo conflict protection covers `raw_filename` (`ORG__DEMO.GGUF` vs `org__demo.gguf/`).
      const fs::path ext_case_cache = reg_dir / "rm_r9_ext_case";
      const fs::path ext_sub = ext_case_cache / "org__repo";
      fs::create_directories(ext_sub, ec);
      const fs::path m_up = ext_case_cache / "m.GGUF";
      const fs::path m_lo = ext_case_cache / "m.gguf";
      const fs::path m_sub_up = ext_sub / "m.GGUF";
      const fs::path m_sub_lo = ext_sub / "m.gguf";
      const fs::path g_up = ext_case_cache / "Gemma4.GGUF";
      const fs::path g_lo = ext_case_cache / "Gemma4.gguf";
      const fs::path g_sub = ext_sub / "gemma4.gguf";
      write_meta_gguf(m_sub_up, "llama", 32, 4096, true);
      write_meta_gguf(m_sub_lo, "llama", 32, 4096, true);
      if (fs::exists(m_sub_up, ec) && fs::exists(m_sub_lo, ec) && !fs::equivalent(m_sub_up, m_sub_lo, ec)) {
        // R11 P0-1 + R12 P1-2: List subdir-only dup-ext files BEFORE adding root `m.gguf`, guarding `[1]` bounds!
        const auto sub_only_list = axd::cli::list_cached_bundles(ext_case_cache);
        const bool sub_only_ok = (sub_only_list.size() == 2 && sub_only_list[0].id == "org__repo/m.GGUF" &&
                                  sub_only_list[1].id == "org__repo/m.gguf");
        AXD_EXPECT(sub_only_ok,
                   "R11 P0-1: subdir dup-ext singles immediately receive qualified '<dir>/<filename>' display IDs");
        if (sub_only_ok) {
          const std::string saved_sub_lo_id = sub_only_list[1].id;
          write_meta_gguf(m_lo, "llama", 32, 4096, true);
          AXD_EXPECT(axd::cli::remove_cached_bundle(saved_sub_lo_id, ext_case_cache) &&
                         !fs::exists(m_sub_lo, ec) && fs::exists(m_lo, ec) && fs::exists(m_sub_up, ec),
                     "R11 P0-1: adding root 'm.gguf' never redirects saved subdir ID to the new root file");
        }

        // Now populate full 4-file `m.*` + 3-file `Gemma4.*` matrix, verify `list_cached_bundles` IDs, and delete sequentially!
        write_meta_gguf(m_sub_lo, "llama", 32, 4096, true);
        write_meta_gguf(m_up, "llama", 32, 4096, true);
        write_meta_gguf(g_up, "gemma4", 32, 4096, true);
        write_meta_gguf(g_lo, "gemma4", 32, 4096, true);
        write_meta_gguf(g_sub, "gemma4", 32, 4096, true);

        const auto full_list = axd::cli::list_cached_bundles(ext_case_cache);
        std::set<std::string> full_ids;
        for (const auto& b : full_list) full_ids.insert(b.id);
        AXD_EXPECT(full_ids.count("m.GGUF") == 1 && full_ids.count("m.gguf") == 1 &&
                       full_ids.count("org__repo/m.GGUF") == 1 && full_ids.count("org__repo/m.gguf") == 1 &&
                       full_ids.count("Gemma4.GGUF") == 1 && full_ids.count("Gemma4.gguf") == 1 &&
                       full_ids.count("gemma4") == 1,
                   "R11 P2: list_cached_bundles emits exact expected display IDs for root & subdir dup-ext files");

        // R10 P0-1: `Gemma4` and `GEMMA4` must reject ambiguity instead of deleting `org__repo/gemma4.gguf`!
        bool threw_g_cap = false, threw_g_all = false;
        try { (void)axd::cli::remove_cached_bundle("Gemma4", ext_case_cache); }
        catch (const std::exception&) { threw_g_cap = true; }
        try { (void)axd::cli::remove_cached_bundle("GEMMA4", ext_case_cache); }
        catch (const std::exception&) { threw_g_all = true; }
        AXD_EXPECT(threw_g_cap && threw_g_all && fs::exists(g_sub, ec) && fs::exists(g_up, ec),
                   "R10 P0-1 (Linux): reserved stems of Gemma4.GGUF/Gemma4.gguf block CI deletion of org__repo/gemma4.gguf");

        // R10 P0-2: Sequential `rm m.GGUF` -> `rm m.gguf` -> `rm org__repo/m.GGUF` -> `rm org__repo/m.gguf`:
        AXD_EXPECT(axd::cli::remove_cached_bundle("m.GGUF", ext_case_cache) &&
                       !fs::exists(m_up, ec) && fs::exists(m_lo, ec) &&
                       fs::exists(m_sub_up, ec) && fs::exists(m_sub_lo, ec),
                   "R9/R10 P0-2: 'bxd rm m.GGUF' deletes ONLY root 'm.GGUF'");
        AXD_EXPECT(axd::cli::remove_cached_bundle("m.gguf", ext_case_cache) &&
                       !fs::exists(m_lo, ec) && fs::exists(m_sub_up, ec) && fs::exists(m_sub_lo, ec),
                   "R10 P0-2: subsequent 'bxd rm m.gguf' deletes ONLY root 'm.gguf' (never steals org__repo/m.gguf!)");
        AXD_EXPECT(axd::cli::remove_cached_bundle("org__repo/m.GGUF", ext_case_cache) &&
                       !fs::exists(m_sub_up, ec) && fs::exists(m_sub_lo, ec),
                   "R10 P0-2: 'org__repo/m.GGUF' deletes ONLY subdir 'm.GGUF'");
        AXD_EXPECT(axd::cli::remove_cached_bundle("org__repo/m.gguf", ext_case_cache) &&
                       !fs::exists(m_sub_lo, ec),
                   "R10 P0-2: 'org__repo/m.gguf' deletes ONLY subdir 'm.gguf'");

        // R11 P0-2: Case-insensitive full-filename conflict blocks silent `remove_all` of `org__demo.gguf/`!
        const fs::path fn_repo_cache = reg_dir / "rm_r11_fn_repo_conflict";
        const fs::path fn_repo_dir = fn_repo_cache / "org__demo.gguf";
        const fs::path fn_sub_a = fn_repo_cache / "a";
        fs::create_directories(fn_repo_dir, ec);
        fs::create_directories(fn_sub_a, ec);
        write_meta_gguf(fn_repo_cache / "Org__Demo.gguf", "llama", 32, 4096, true);
        write_meta_gguf(fn_sub_a / "Org__Demo.GGUF", "llama", 32, 4096, true);
        write_meta_gguf(fn_repo_dir / "Org__Demo.GGUF", "llama", 32, 4096, true);
        write_meta_gguf(fn_repo_dir / "Org__Demo.gguf", "llama", 32, 4096, true);
        const fs::path fn_repo_other = fn_repo_dir / "other.gguf";
        write_meta_gguf(fn_repo_other, "llama", 32, 4096, true);
        bool threw_fn_repo_ci = false;
        try { (void)axd::cli::remove_cached_bundle("ORG__DEMO.GGUF", fn_repo_cache); }
        catch (const std::exception&) { threw_fn_repo_ci = true; }
        AXD_EXPECT(threw_fn_repo_ci && fs::exists(fn_repo_other, ec),
                   "R11 P0-2: CI full-filename query 'ORG__DEMO.GGUF' refuses to wipe 'org__demo.gguf/' repo dir");
        AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo.gguf", fn_repo_cache) && !fs::exists(fn_repo_dir, ec),
                   "R11 P0-2: explicit 'hf:org/demo.gguf' still deletes repo dir cleanly");
      }
#endif
    }

    // R2 P1-5: Merged LoRA MainModel (even with `.bxd_dl` staged suffix) classifies as MainModel via GGUF header!
    const fs::path merged_lora_p = reg_dir / "llama3-lora-merged-Q4_K_M.gguf.bxd_dl";
    write_meta_gguf(merged_lora_p, "llama", 32, 4096, true);
    AXD_EXPECT(axd::cli::classify_gguf_role(merged_lora_p) == axd::cli::GgufRole::MainModel,
               "R2 P1-5: classify_gguf_role classifies merged LoRA MainModel (.bxd_dl staged) as MainModel");

    // R2 P0-3 + R6 P0-2: Transactional multi-shard commit rolls back ALL live shards AND stale `.bxd_rev` removals
    // on failure, and atomically invalidates stale `.bxd_rev` sidecars on commit; plus pull identity gate!
    {
      // R6 P0-2: Pull identity gate refuses downloads that lack BOTH verifiable 64-hex SHA-256 AND immutable provenance!
      bool threw_unverifiable = false;
      try { axd::cli::require_verifiable_pull_identity("", "", "m.gguf"); }
      catch (const std::exception&) { threw_unverifiable = true; }
      AXD_EXPECT(threw_unverifiable, "R6 P0-2: require_verifiable_pull_identity rejects missing SHA-256 + missing revision");
      axd::cli::require_verifiable_pull_identity(std::string(64, 'a'), "", "m.gguf");
      axd::cli::require_verifiable_pull_identity("", "0123456789abcdef0123456789abcdef01234567|oid|123", "m.gguf");

      const fs::path tx_dir = reg_dir / "atomic_tx";
      fs::create_directories(tx_dir, ec);
      const fs::path s1_live = tx_dir / "m-00001-of-00002.gguf";
      const fs::path s2_live = tx_dir / "m-00002-of-00002.gguf";
      const fs::path s1_rev  = tx_dir / "m-00001-of-00002.gguf.bxd_rev";
      const fs::path s1_new  = tx_dir / "m-00001-of-00002.gguf.bxd_dl";
      const fs::path s2_new  = tx_dir / "m-00002-of-00002.gguf.bxd_dl";
      const fs::path bad_dst = tx_dir / "nonexistent_parent_dir" / "m-00002-of-00002.gguf";
      { std::ofstream o(s1_live, std::ios::binary); o << "OLD_SHARD_1"; }
      { std::ofstream o(s2_live, std::ios::binary); o << "OLD_SHARD_2"; }
      { std::ofstream o(s1_rev,  std::ios::binary); o << "revA|oidA|11\n"; }
      { std::ofstream o(s1_new,  std::ios::binary); o << "NEW_SHARD_1"; }
      { std::ofstream o(s2_new,  std::ios::binary); o << "NEW_SHARD_2"; }
      bool rolled_back = false;
      try {
        axd::cli::commit_staged_files_atomic({{s1_new, s1_live}, {s2_new, bad_dst}}, {s1_rev});
      } catch (const std::exception&) {
        rolled_back = true;
      }
      auto read_str = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      };
      AXD_EXPECT(rolled_back && read_str(s1_live) == "OLD_SHARD_1" && read_str(s2_live) == "OLD_SHARD_2" &&
                     read_str(s1_new) == "NEW_SHARD_1" && read_str(s1_rev) == "revA|oidA|11\n",
                 "R2 P0-3 + R6 P0-2: commit_staged_files_atomic rolls back shards AND invalidated .bxd_rev on failure");

      axd::cli::commit_staged_files_atomic({{s1_new, s1_live}, {s2_new, s2_live}}, {s1_rev});
      AXD_EXPECT(read_str(s1_live) == "NEW_SHARD_1" && read_str(s2_live) == "NEW_SHARD_2" && !fs::exists(s1_rev, ec),
                 "R2 P0-3 + R6 P0-2: commit_staged_files_atomic atomically commits shards and removes stale .bxd_rev");
    }

    fs::remove_all(reg_dir, ec);
  }

  std::printf(" [PASS] v0.4.0 Usability Suite (Bundle Hub, SHA-256, TOML/JSON Config, Auto-Ctx, Anthropic/Responses/Ollama Adapters, KO/EN WebUI, R1 Regressions)\n");
}

#if defined(AXD_HAVE_CUDA)
void test_v040_live_gpu_batching_tp2_pp2_and_server() {
  int n_cuda_dev = 0;
  if (cudaGetDeviceCount(&n_cuda_dev) != cudaSuccess || n_cuda_dev <= 0) {
    std::printf(" [SKIP] v0.3.1 Live GPU & OpenAIServer tests skipped (no CUDA device)\n");
    return;
  }

  namespace fs = std::filesystem;
  const auto syn_ple = axd::ref::make_synthetic_gemma4_ple_fitq(
      /*n_layer=*/6, /*n_embd=*/256, /*n_ff=*/512, /*n_vocab=*/64, /*ple_dim=*/128,
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/32, /*num_kv_shared_layers=*/2, /*use_gpu_encoder=*/false);

  axd::plan::PlanOptions po;
  po.max_context = 512;
  po.spec_window_m = 16;
  po.parallel_slots = 4;
  po.set_kv_mode(vx::KvMode::F16);
  const auto plan_f16 = axd::plan::build_split_plan(syn_ple.spec, axd::plan::make_preset_card("rtx3090-24g"), po);

  // Probe whether this binary has a runnable cubin for Device 0:
  {
    axd::engine::EngineConfig probe_cfg;
    probe_cfg.device = 0;
    probe_cfg.max_context = 128;
    axd::engine::HybridDenseEngine probe_eng(syn_ple, plan_f16, probe_cfg);
    (void)cudaGetLastError();
    const int32_t ptoks[2] = {1, 2};
    (void)probe_eng.prefill(ptoks, nullptr);
    const cudaError_t perr = cudaGetLastError();
    if (perr == cudaErrorNoKernelImageForDevice || perr == cudaErrorInvalidDeviceFunction) {
      cudaDeviceProp dprop{};
      (void)cudaGetDeviceProperties(&dprop, 0);
      std::printf(" [SKIP] v0.3.1 Live GPU kernel subtest skipped (Blackwell cubin on %s sm_%d%d)\n",
                  dprop.name, dprop.major, dprop.minor);
      return;
    }
    AXD_EXPECT(perr == cudaSuccess, "v0.3.1 Live GPU probe succeeded");
  }

  // 1) Live GPU 4-Bit `NVFP4 + FWHT-128` Paged KV Cache Parity vs GoldenCpuReference (>64 tokens across 2 pages!)
  {
    axd::plan::PlanOptions po_fp4 = po;
    po_fp4.set_kv_mode(vx::KvMode::NvFp4Fwht);
    const auto plan_fp4 = axd::plan::build_split_plan(syn_ple.spec, axd::plan::make_preset_card("rtx3090-24g"), po_fp4);

    axd::engine::EngineConfig ecfg;
    ecfg.device = 0;
    ecfg.max_context = 256;
    ecfg.exact_fp32_fitq = true;
    ecfg.explicit_kv_mode = true;
    ecfg.kv_mode = vx::KvMode::NvFp4Fwht;
    ecfg.max_slots = 4;
    ecfg.enable_paged_kv = true;
    axd::engine::HybridDenseEngine eng_fp4(syn_ple, plan_fp4, ecfg);
    AXD_EXPECT(eng_fp4.kv_mode() == vx::KvMode::NvFp4Fwht && eng_fp4.uses_paged_kv(),
               "HybridDenseEngine activates NvFp4Fwht + Paged KV");

    axd::ref::GoldenCpuReference ref_fp4(syn_ple, 256, vx::KvMode::NvFp4Fwht);
    std::vector<int32_t> seq72(72);
    for (int i = 0; i < 72; ++i) seq72[static_cast<size_t>(i)] = 2 + (i % 55);
    std::vector<float> ref_lg(64), gpu_lg(64);
    for (int32_t t : seq72) ref_fp4.forward_token(t, ref_lg.data());
    (void)eng_fp4.prefill(seq72, gpu_lg.data());

    for (int32_t dt : {11, 29, 43, 57}) {
      ref_fp4.forward_token(dt, ref_lg.data());
      (void)eng_fp4.decode_one(dt, gpu_lg.data());
    }
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int i = 0; i < 64; ++i) {
      dot += static_cast<double>(ref_lg[i]) * gpu_lg[i];
      n1 += static_cast<double>(ref_lg[i]) * ref_lg[i];
      n2 += static_cast<double>(gpu_lg[i]) * gpu_lg[i];
    }
    const double cos_sim = dot / std::max(1e-12, std::sqrt(n1 * n2));
    AXD_EXPECT(cos_sim > 0.998, "Live GPU NVFP4+FWHT-128 Paged KV (76 tokens, PLE+KV-shared) matches GoldenCpuReference (>0.998 cos)");
  }

  // 2) Live GPU Gemma 4 `PLE` + `kv_shared_from_layer` + Runtime `--lora` + `TP=2` ({0,0}) + `PP=2` ({0,0}) + `c=4` Continuous Batching!
  {
    const fs::path lora_path = fs::temp_directory_path() /
                               vx::platform::utf8_path("bxd_gpu_lora_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    axd::model::write_synthetic_lora_gguf(lora_path, syn_ple.spec, /*rank=*/4, /*alpha=*/8.0f);
    axd::model::BoundLoraSet lora_set;
    axd::model::append_lora_gguf(lora_set, syn_ple.spec, lora_path, 0.8f);
    std::error_code ec;
    fs::remove(lora_path, ec);

    axd::ref::GoldenCpuReference cpu_ref(syn_ple, 256, vx::KvMode::F16, &lora_set);

    axd::engine::EngineConfig cfg_1g;
    cfg_1g.device = 0;
    cfg_1g.max_context = 512;
    cfg_1g.exact_fp32_fitq = true;
    cfg_1g.explicit_kv_mode = true;
    cfg_1g.kv_mode = vx::KvMode::F16;
    cfg_1g.max_slots = 4;
    cfg_1g.enable_paged_kv = true;
    cfg_1g.lora = &lora_set;

    axd::engine::EngineConfig cfg_tp2 = cfg_1g;
    cfg_tp2.devices = {0, 0};
    cfg_tp2.pipeline_parallel = false;

    axd::engine::EngineConfig cfg_pp2 = cfg_1g;
    cfg_pp2.devices = {0, 0};
    cfg_pp2.pipeline_parallel = true;

    axd::engine::HybridDenseEngine eng_1g(syn_ple, plan_f16, cfg_1g);
    axd::engine::HybridDenseEngine eng_tp2(syn_ple, plan_f16, cfg_tp2);
    axd::engine::HybridDenseEngine eng_pp2(syn_ple, plan_f16, cfg_pp2);

    AXD_EXPECT(eng_tp2.is_tp2() && eng_tp2.num_devices() == 2, "HybridDenseEngine activates TP=2 DualRankExecutor on {0,0}");
    AXD_EXPECT(eng_pp2.is_pipeline_parallel() && eng_pp2.num_devices() == 2, "HybridDenseEngine activates PP=2 stage engine on {0,0}");

    const std::vector<int32_t> p_toks = {3, 14, 15, 9, 26, 5, 35, 42};
    std::vector<float> l_cpu(64), l_1g(64), l_tp2(64), l_pp2(64);
    for (int32_t t : p_toks) cpu_ref.forward_token(t, l_cpu.data());
    (void)eng_1g.prefill(p_toks, l_1g.data());
    (void)eng_tp2.prefill(p_toks, l_tp2.data());
    (void)eng_pp2.prefill(p_toks, l_pp2.data());

    // Decode 2 tokens:
    for (int32_t dt : {19, 31}) {
      cpu_ref.forward_token(dt, l_cpu.data());
      (void)eng_1g.decode_one(dt, l_1g.data());
      (void)eng_tp2.decode_one(dt, l_tp2.data());
      (void)eng_pp2.decode_one(dt, l_pp2.data());
    }

    float err_1g = 0.0f, err_tp2 = 0.0f, err_pp2 = 0.0f;
    for (int i = 0; i < 64; ++i) {
      err_1g = std::max(err_1g, std::fabs(l_cpu[i] - l_1g[i]));
      err_tp2 = std::max(err_tp2, std::fabs(l_1g[i] - l_tp2[i]));
      err_pp2 = std::max(err_pp2, std::fabs(l_1g[i] - l_pp2[i]));
    }
    AXD_EXPECT(err_1g < 1.5e-2f && err_tp2 < 1.5e-2f && err_pp2 < 1.5e-2f,
               "Single-GPU, TP=2, and PP=2 all match GoldenCpuReference on Gemma 4 PLE + KV-Shared + LoRA!");

    // Embeddings parity (`LastToken` & `Mean`) across 1G, TP=2, and PP=2:
    const auto emb_1g = eng_1g.extract_embeddings(p_toks, axd::engine::EmbeddingPoolMode::Mean, true, 0);
    const auto emb_tp2 = eng_tp2.extract_embeddings(p_toks, axd::engine::EmbeddingPoolMode::Mean, true, 0);
    const auto emb_pp2 = eng_pp2.extract_embeddings(p_toks, axd::engine::EmbeddingPoolMode::Mean, true, 0);
    float emb_diff = 0.0f;
    double emb_norm_sq = 0.0;
    for (size_t i = 0; i < emb_1g.size(); ++i) {
      emb_norm_sq += static_cast<double>(emb_1g[i]) * emb_1g[i];
      emb_diff = std::max(emb_diff, std::max(std::fabs(emb_1g[i] - emb_tp2[i]), std::fabs(emb_1g[i] - emb_pp2[i])));
    }
    AXD_EXPECT(emb_1g.size() == 256 && std::fabs(emb_norm_sq - 1.0) < 1e-4 && emb_diff < 2e-3f,
               "extract_embeddings (Mean + L2 norm) matches across Single-GPU, TP=2, and PP=2");

    // Continuous Batching `c = 4` (with 70-token shared Radix CoW system prefix + chunked prefill 32!) vs `c = 1` standalone:
    std::vector<int32_t> shared_pfx(70);
    for (int i = 0; i < 70; ++i) shared_pfx[static_cast<size_t>(i)] = 4 + (i % 40);

    std::vector<std::vector<int32_t>> req_prompts(4);
    std::vector<std::vector<int32_t>> ref_c1_out(4);
    for (int r = 0; r < 4; ++r) {
      req_prompts[static_cast<size_t>(r)] = shared_pfx;
      for (int k = 0; k < 8; ++k) req_prompts[static_cast<size_t>(r)].push_back(10 + r * 7 + k);

      eng_1g.reset_kv();
      axd::spec::SpecConfig sc;
      sc.window_size = 8;
      sc.temperature = 0.0f;
      sc.collect_logprobs = true;
      sc.top_logprobs = 3;
      const auto c1_res = axd::spec::generate_speculative(eng_1g, nullptr, req_prompts[static_cast<size_t>(r)], 14, -1, sc, nullptr);
      ref_c1_out[static_cast<size_t>(r)] = c1_res.tokens;
      AXD_EXPECT(c1_res.tokens.size() == 14 && c1_res.logprobs.size() == 14 &&
                     std::isfinite(c1_res.logprobs[0].logprob) && c1_res.logprobs[0].logprob <= 1e-4f &&
                     c1_res.logprobs[0].top.size() == 3,
                 "c=1 generate_speculative collects exact GPU Top-20 + LogSumExp token logprobs");
    }

    auto verify_c4_batch_on_engine = [&](axd::engine::HybridDenseEngine& eng, const char* tag) {
      eng.reset_kv();
      std::vector<axd::spec::BatchRequestSpec> breqs;
      for (int r = 0; r < 4; ++r) {
        axd::spec::BatchRequestSpec br;
        br.request_id = static_cast<uint64_t>(r + 1);
        br.prompt = req_prompts[static_cast<size_t>(r)];
        br.max_new_tokens = 14;
        br.eos_id = -1;
        br.cfg.window_size = 6;  // 4 slots * 6 nodes = 24 <= 32 batched 1-pass tree verify!
        br.cfg.temperature = 0.0f;
        br.cfg.collect_logprobs = true;
        br.cfg.top_logprobs = 3;
        breqs.push_back(std::move(br));
      }
      axd::spec::MultiSlotSchedulerConfig mcfg;
      mcfg.max_parallel_slots = 4;
      mcfg.prefill_chunk_tokens = 32;  // Forces interleaved chunked prefill across all 4 slots!
      const auto bsum = axd::spec::run_batch_speculative(eng, nullptr, std::move(breqs), mcfg);
      AXD_EXPECT(bsum.results.size() == 4 && bsum.total_reused_prefix_tokens >= 3 * 64,
                 "c=4 MultiSlotSpecScheduler shares 64-tok Radix prefix page across sibling slots");
      bool exact_tokens = true;
      for (int r = 0; r < 4; ++r) {
        if (bsum.results[static_cast<size_t>(r)].tokens != ref_c1_out[static_cast<size_t>(r)]) exact_tokens = false;
      }
      AXD_EXPECT(exact_tokens, tag);
    };

    verify_c4_batch_on_engine(eng_1g, "Single-GPU c=4 1-Pass Batched Speculative Decoding matches c=1 100% bit-identically");
    verify_c4_batch_on_engine(eng_tp2, "TP=2 c=4 1-Pass Batched Speculative Decoding matches c=1 100% bit-identically");
    verify_c4_batch_on_engine(eng_pp2, "PP=2 c=4 1-Pass Batched Speculative Decoding matches c=1 100% bit-identically");

    // 2b) Wide Multi-Slot (`M_total = 48 > 32`) + Packed Ragged Multi-Slot Prefill + 100% GPU SpecInfer (`T = 0.7`) Parity!
    {
      AXD_EXPECT(eng_1g.max_batched_spec_rows() >= 64 && eng_1g.can_batched_prefill_slots() &&
                     eng_1g.supports_gpu_specinfer(),
                 "Single-GPU Paged engine exposes wide max_batched_spec_rows >= 64, batched prefill, and GPU SpecInfer");

      const std::array<int, 4> pf_lens = {19, 27, 33, 41};
      std::array<std::vector<int32_t>, 4> ragged_prompts;
      std::array<axd::engine::TreeWindow, 4> wide_trees;
      std::array<std::vector<float>, 4> ref_tree_logits;
      std::array<std::vector<int32_t>, 4> ref_tree_argmax;

      for (int b = 0; b < 4; ++b) {
        ragged_prompts[static_cast<size_t>(b)].resize(static_cast<size_t>(pf_lens[static_cast<size_t>(b)]));
        for (int i = 0; i < pf_lens[static_cast<size_t>(b)]; ++i) {
          ragged_prompts[static_cast<size_t>(b)][static_cast<size_t>(i)] = 3 + ((b * 13 + i * 5) % 55);
        }
        // Build a 12-node multi-branch tree per slot -> `4 * 12 = 48 > 32` total rows!
        auto& tw = wide_trees[static_cast<size_t>(b)];
        tw.tokens = {
            static_cast<int32_t>(5 + b),
            static_cast<int32_t>(11 + b), static_cast<int32_t>(17 + b), static_cast<int32_t>(23 + b),
            static_cast<int32_t>(29 + b), static_cast<int32_t>(31 + b), static_cast<int32_t>(37 + b),
            static_cast<int32_t>(41 + b), static_cast<int32_t>(43 + b), static_cast<int32_t>(47 + b),
            static_cast<int32_t>(13 + b), static_cast<int32_t>(19 + b),
        };
        tw.parent = {-1, 0, 1, 2, 3, 0, 5, 1, 7, 2, 0, 10};

        eng_1g.reset_kv();
        std::vector<float> single_pf_lg(64);
        const int32_t single_pf_am = eng_1g.prefill_slot(0, ragged_prompts[static_cast<size_t>(b)], single_pf_lg.data());
        (void)single_pf_am;
        ref_tree_logits[static_cast<size_t>(b)].resize(12 * 64);
        ref_tree_argmax[static_cast<size_t>(b)].resize(12);
        eng_1g.evaluate_tree(tw,
                             ref_tree_argmax[static_cast<size_t>(b)].data(),
                             ref_tree_logits[static_cast<size_t>(b)].data());
      }

      // Now execute ALL 4 ragged prefills (`M_tot = 120`) in ONE `prefill_batched_slot_chunks` pass,
      // followed by ALL 4 multi-branch trees (`M_total = 48 > 32`) in ONE `evaluate_batched_trees` pass!
      eng_1g.reset_kv();
      std::vector<axd::engine::BatchedPrefillSlotChunk> pf_chunks;
      for (int b = 0; b < 4; ++b) {
        pf_chunks.push_back(axd::engine::BatchedPrefillSlotChunk{
            b, ragged_prompts[static_cast<size_t>(b)], {}, /*compute_last_logits=*/true, /*need_host_logits=*/false});
      }
      std::array<axd::engine::BatchedPrefillSlotResult, 4> pf_res{};
      std::array<int, 5> pf_offs{};
      eng_1g.prefill_batched_slot_chunks(pf_chunks, pf_res.data(), nullptr, false, false, pf_offs.data());
      AXD_EXPECT(pf_offs[4] == 120, "prefill_batched_slot_chunks packs 19+27+33+41 = 120 ragged tokens");

      std::vector<axd::engine::BatchedSlotTree> btrees;
      for (int b = 0; b < 4; ++b) btrees.push_back(axd::engine::BatchedSlotTree{b, wide_trees[static_cast<size_t>(b)]});
      std::vector<int32_t> batch_argmax(48, -1);
      // Note: pass `logits_out = nullptr` so `d_logits` stays unscaled on GPU (`0` host logit transfer!) for GPU SpecInfer test!
      eng_1g.evaluate_batched_trees(btrees, batch_argmax.data(), nullptr, nullptr, false);

      bool wide_argmax_ok = true;
      for (int b = 0; b < 4; ++b) {
        for (int m = 0; m < 12; ++m) {
          if (batch_argmax[static_cast<size_t>(b * 12 + m)] !=
              ref_tree_argmax[static_cast<size_t>(b)][static_cast<size_t>(m)]) {
            wide_argmax_ok = false;
          }
        }
      }
      AXD_EXPECT(wide_argmax_ok,
                 "1-pass prefill_batched_slot_chunks (M=120) + wide evaluate_batched_trees (M=48 > 32) matches single-slot argmax 48/48");

      // Test `verify_specinfer_trees_gpu` vs CPU `verify_specinfer_tree_sample` across 16 seeds x 4 slots = 64 tree samples
      // (exercising T=0.7, top_k=12, top_p=0.85, min_p=0.04, stochastic primary + deterministic backups, AND sparse DFlash-2 q!):
      constexpr int kSelK = 4;
      std::vector<int32_t> sp_ids(16 * kSelK, 0);
      std::vector<float> sp_probs(16 * kSelK, 0.0f);
      for (int s = 0; s < 16; ++s) {
        for (int k = 0; k < kSelK; ++k) {
          sp_ids[static_cast<size_t>(s * kSelK + k)] = 5 + ((s * 7 + k * 5) % 50);
          sp_probs[static_cast<size_t>(s * kSelK + k)] = 0.25f;
        }
      }
      const std::array<int32_t, 12> stoch_steps = {-1, 0, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1};
      bool gpu_specinfer_exact = true;
      for (uint64_t trial = 0; trial < 16 && gpu_specinfer_exact; ++trial) {
        std::array<axd::engine::GpuSpecInferSlotReq, 4> greqs{};
        std::array<std::mt19937_64, 4> cpu_rngs;
        std::array<std::mt19937_64, 4> gpu_rngs;
        for (int b = 0; b < 4; ++b) {
          const uint64_t seed = 0xC0FFEE1234ULL + trial * 97ULL + static_cast<uint64_t>(b) * 13ULL;
          cpu_rngs[static_cast<size_t>(b)].seed(seed);
          gpu_rngs[static_cast<size_t>(b)].seed(seed);

          auto& gr = greqs[static_cast<size_t>(b)];
          gr.row_offset = b * 12;
          gr.node_count = 12;
          gr.max_accept_draft = 10;
          gr.early_reject_leaf = -1;
          gr.early_reject_step = -1;
          gr.sel_top_k = (b % 2 == 0) ? kSelK : 0;
          gr.sparse_draft_offset = (b % 2 == 0) ? (b * 4) : -1;
          gr.temperature = 0.7f;
          gr.top_k = (b == 1) ? 12 : 0;
          gr.top_p = (b == 2) ? 0.85f : 1.0f;
          gr.min_p = (b == 3) ? 0.04f : 0.0f;
          gr.num_stop_ids = 1;
          gr.stop_ids[0] = 0;
          for (int m = 0; m < 12; ++m) {
            gr.tokens[m] = wide_trees[static_cast<size_t>(b)].tokens[static_cast<size_t>(m)];
            gr.parent[m] = wide_trees[static_cast<size_t>(b)].parent[static_cast<size_t>(m)];
            gr.node_stoch_step[m] = stoch_steps[static_cast<size_t>(m)];
          }
          std::mt19937_64 probe = gpu_rngs[static_cast<size_t>(b)];
          std::uniform_real_distribution<double> u01(0.0, 1.0);
          for (int k = 0; k < 26; ++k) gr.u_draws[k] = u01(probe);
        }

        std::array<axd::engine::GpuSpecInferSlotOut, 4> gouts{};
        AXD_EXPECT(eng_1g.verify_specinfer_trees_gpu(greqs, sp_ids, sp_probs, gouts.data()),
                   "verify_specinfer_trees_gpu succeeds on 4 concurrent SpecInfer trees");

        for (int b = 0; b < 4; ++b) {
          std::uniform_real_distribution<double> u01(0.0, 1.0);
          for (int k = 0; k < gouts[static_cast<size_t>(b)].u_consumed; ++k) {
            (void)u01(gpu_rngs[static_cast<size_t>(b)]);
          }
          std::vector<int32_t> cpu_acc;
          int32_t cpu_bonus = -1;
          const bool use_sp = (b % 2 == 0);
          axd::spec::verify_specinfer_tree_sample(
              wide_trees[static_cast<size_t>(b)],
              ref_tree_logits[static_cast<size_t>(b)].data(),
              64,
              0.7f,
              stoch_steps.data(),
              use_sp ? (sp_ids.data() + b * 4 * kSelK) : nullptr,
              use_sp ? (sp_probs.data() + b * 4 * kSelK) : nullptr,
              use_sp ? kSelK : 0,
              nullptr,
              -1, -1, 10,
              [](int32_t t) { return t == 0; },
              cpu_rngs[static_cast<size_t>(b)],
              cpu_acc,
              cpu_bonus,
              (b == 2) ? 0.85f : 1.0f,
              (b == 1) ? 12 : 0,
              (b == 3) ? 0.04f : 0.0f);

          const auto& go = gouts[static_cast<size_t>(b)];
          std::vector<int32_t> gpu_acc(go.accepted_nodes, go.accepted_nodes + go.accepted_len);
          const uint64_t g_next = gpu_rngs[static_cast<size_t>(b)]();
          const uint64_t c_next = cpu_rngs[static_cast<size_t>(b)]();
          if (gpu_acc != cpu_acc || go.bonus_tok != cpu_bonus || g_next != c_next) {
            std::fprintf(stderr,
                         "[DEBUG GPU SpecInfer mismatch] trial=%llu b=%d gpu_len=%zu cpu_len=%zu gpu_bonus=%d cpu_bonus=%d u_used=%d rng_eq=%d\n",
                         static_cast<unsigned long long>(trial), b, gpu_acc.size(), cpu_acc.size(),
                         go.bonus_tok, cpu_bonus, go.u_consumed, (g_next == c_next) ? 1 : 0);
            gpu_specinfer_exact = false;
          }
        }
      }
      AXD_EXPECT(gpu_specinfer_exact,
                 "GPU k_specinfer_verify_sample_gpu matches CPU verify_specinfer_tree_sample 64/64 (accepted_nodes, bonus_tok, & RNG state)");

      // End-to-end `c = 4` `T = 0.7` GPU SpecInfer batch generation vs `c = 1` `T = 0.7` standalone parity:
      std::vector<std::vector<int32_t>> ref_t07(4);
      for (int r = 0; r < 4; ++r) {
        eng_1g.reset_kv();
        axd::spec::SpecConfig sc07;
        sc07.window_size = 8;
        sc07.temperature = 0.7f;
        sc07.top_p = 0.9f;
        sc07.top_k = 16;
        sc07.min_p = 0.03f;
        sc07.seed = 77700 + static_cast<uint64_t>(r);
        ref_t07[static_cast<size_t>(r)] =
            axd::spec::generate_speculative(eng_1g, nullptr, req_prompts[static_cast<size_t>(r)], 12, -1, sc07, nullptr).tokens;
      }
      eng_1g.reset_kv();
      std::vector<axd::spec::BatchRequestSpec> breqs07;
      for (int r = 0; r < 4; ++r) {
        axd::spec::BatchRequestSpec br;
        br.request_id = static_cast<uint64_t>(100 + r);
        br.prompt = req_prompts[static_cast<size_t>(r)];
        br.max_new_tokens = 12;
        br.eos_id = -1;
        br.cfg.window_size = 8;
        br.cfg.temperature = 0.7f;
        br.cfg.top_p = 0.9f;
        br.cfg.top_k = 16;
        br.cfg.min_p = 0.03f;
        br.cfg.seed = 77700 + static_cast<uint64_t>(r);
        breqs07.push_back(std::move(br));
      }
      axd::spec::MultiSlotSchedulerConfig mcfg07;
      mcfg07.max_parallel_slots = 4;
      mcfg07.prefill_chunk_tokens = 512;
      const auto bsum07 = axd::spec::run_batch_speculative(eng_1g, nullptr, std::move(breqs07), mcfg07);
      bool t07_batch_match = (bsum07.results.size() == 4);
      for (int r = 0; r < 4 && t07_batch_match; ++r) {
        if (bsum07.results[static_cast<size_t>(r)].tokens != ref_t07[static_cast<size_t>(r)]) t07_batch_match = false;
      }
      AXD_EXPECT(t07_batch_match,
                 "c=4 T=0.7 Packed Prefill + Wide GPU SpecInfer matches c=1 T=0.7 100% bit-identically");

      // Regression test 1: CUDA Graph capture & replay (3x evaluate_tree(M=12)) followed by verify_specinfer_trees_gpu!
      {
        eng_1g.reset_kv();
        (void)eng_1g.prefill(req_prompts[0], nullptr);
        std::array<int32_t, 12> argmax_cg{};
        for (int rep = 0; rep < 3; ++rep) {
          eng_1g.evaluate_tree(wide_trees[0], argmax_cg.data(), nullptr, nullptr, false);
        }
        axd::engine::GpuSpecInferSlotReq cg_req{};
        cg_req.row_offset = 0;
        cg_req.node_count = 12;
        cg_req.max_accept_draft = 10;
        cg_req.temperature = 0.7f;
        cg_req.top_p = 1.0f;
        for (int m = 0; m < 12; ++m) {
          cg_req.tokens[m] = wide_trees[0].tokens[static_cast<size_t>(m)];
          cg_req.parent[m] = wide_trees[0].parent[static_cast<size_t>(m)];
          cg_req.node_stoch_step[m] = -1;
        }
        for (int k = 0; k < 26; ++k) cg_req.u_draws[k] = 0.37;
        axd::engine::GpuSpecInferSlotOut cg_out{};
        AXD_EXPECT(eng_1g.verify_specinfer_trees_gpu(
                       std::span<const axd::engine::GpuSpecInferSlotReq>(&cg_req, 1), {}, {}, &cg_out),
                   "verify_specinfer_trees_gpu succeeds after CUDA Graph replay (last_logits_rows regression guard)");
      }

      // Regression test 2: KvPagePool::count_unique_pages deduplicates Radix CoW pages across 16 slots
      {
        axd::engine::KvPagePool pool16(16, 128, 128, true, 4, 256, 256);
        std::vector<int32_t> pfx(192);
        for (int i = 0; i < 192; ++i) pfx[static_cast<size_t>(i)] = 10 + i;
        AXD_EXPECT(pool16.ensure_capacity(0, 192), "pool16 ensure_capacity slot 0");
        pool16.commit_tokens(0, pfx);
        (void)pool16.allocate_or_update_swa_snapshot(0);
        std::vector<int> all16;
        for (int s = 0; s < 16; ++s) {
          if (s > 0) {
            const auto pm = pool16.match_and_bind_prefix(s, pfx, {}, 192);
            AXD_EXPECT(pm.matched_tokens == 192, "pool16 slot matches shared 192-tok prefix");
          }
          all16.push_back(s);
        }
        AXD_EXPECT(pool16.count_unique_pages(all16) == 3,
                   "KvPagePool::count_unique_pages deduplicates 16 shared CoW slots (3 unique pages vs 48 sum pages)");
      }

      // Regression test 2b: KvPagePool::pages_needed_for_capacity & atomic ensure_capacity on pool exhaustion
      {
        axd::engine::KvPagePool tiny_pool(/*max_slots=*/2, /*total_pages=*/3, /*max_pages_per_slot=*/4);
        std::vector<int32_t> p90(90);
        for (int i = 0; i < 90; ++i) p90[static_cast<size_t>(i)] = 100 + i;
        AXD_EXPECT(tiny_pool.pages_needed_for_capacity(0, 90) == 2, "Slot 0 needs 2 pages for 90 tokens");
        AXD_EXPECT(tiny_pool.ensure_capacity(0, 90), "Slot 0 allocates 2 pages (1 page remaining)");
        tiny_pool.commit_tokens(0, p90);
        // Fork slot 0 -> slot 1 uses the last free page for partial tail copy (0 free pages left!)
        std::vector<axd::engine::KvPageCopyOp> fcops;
        AXD_EXPECT(tiny_pool.fork_slot(0, 1, &fcops) && fcops.size() == 1, "fork_slot consumes the 3rd page");
        AXD_EXPECT(tiny_pool.available_allocatable_pages() == 0, "Pool is now full (0 pages free)");
        const std::vector<int32_t> pt0_before(tiny_pool.slot_page_table(0).begin(), tiny_pool.slot_page_table(0).end());
        AXD_EXPECT(tiny_pool.pages_needed_for_capacity(0, 140) == 1, "Extending slot 0 from 90->140 needs 1 page");
        std::vector<axd::engine::KvPageCopyOp> fail_ops;
        AXD_EXPECT(!tiny_pool.ensure_capacity(0, 140, &fail_ops) && fail_ops.empty(),
                   "ensure_capacity fails atomically when pool is exhausted");
        const std::vector<int32_t> pt0_after(tiny_pool.slot_page_table(0).begin(), tiny_pool.slot_page_table(0).end());
        AXD_EXPECT(pt0_before == pt0_after && tiny_pool.slot_seq_len(0) == 90,
                   "Failed ensure_capacity leaves slot page table and seq_len 100% untouched");
      }

      // Regression test 3: Variable VRAM-Adaptive Concurrency Planner across Blackwell tiers
      {
        const auto m30b = axd::model::make_preset_spec(
            "muse-glimmer-30b",
            static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
            static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
            static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4));
        axd::plan::PlanOptions po_rec;
        po_rec.max_context = 32768;
        po_rec.spec_window_m = 16;
        po_rec.set_kv_mode(vx::KvMode::NvFp4Fwht);
        po_rec.drafter_vram_bytes = 1800ull << 20;
        const int rec_5090 = axd::plan::recommend_max_parallel_slots(
            m30b, axd::plan::make_preset_card("rtx5090-32g"), po_rec, {}, 64);
        const int rec_spark = axd::plan::recommend_max_parallel_slots(
            m30b, axd::plan::make_preset_card("dgx-spark-128g"), po_rec, {}, 64);
        const int rec_5060 = axd::plan::recommend_max_parallel_slots(
            m30b, axd::plan::make_preset_card("rtx5060ti-16g"), po_rec, {}, 64);
        AXD_EXPECT(rec_5090 >= 32 && rec_spark == 64 && rec_5060 < rec_5090,
                   "recommend_max_parallel_slots scales cleanly across RTX 5060 Ti 16GB < RTX 5090 32GB <= DGX Spark 128GB");
      }

      // Regression test 4 (PR #7 P0 #1 + P1 #5 + P1 #9 + P1 #10):
      //   - P0 #1: Tight shared KV pool (max_context=128, max_slots=2 -> 4 pages) cleanly queues 2 disjoint 110-tok prompts
      //   - P1 #5: `n=2, max_tokens=1` and `n=3, max_tokens=1` fork child slots complete ALL callbacks (zero hang!)
      //   - P1 #9: `T=1.5` stochastic `logprobs` computes exact full-vocab logprob (no rank-20 floor clamping)
      //   - P1 #10: Single-slot non-paged scheduler preserves & reuses LCP prefix across sequential turns
      {
        axd::engine::EngineConfig tight_cfg;
        tight_cfg.device = 0;
        tight_cfg.max_context = 128;
        tight_cfg.max_slots = 2;
        tight_cfg.enable_paged_kv = true;
        tight_cfg.kv_mode = vx::KvMode::F16;
        axd::engine::HybridDenseEngine tight_eng(syn_ple, plan_f16, tight_cfg);

        std::vector<int32_t> long_a(110), long_b(110);
        for (int i = 0; i < 110; ++i) {
          long_a[static_cast<size_t>(i)] = 10 + (i % 40);
          long_b[static_cast<size_t>(i)] = 20 + ((i * 3) % 40);
        }
        std::vector<axd::spec::BatchRequestSpec> qreqs(2);
        qreqs[0].request_id = 501;
        qreqs[0].prompt = long_a;
        qreqs[0].max_new_tokens = 4;
        qreqs[0].cfg.window_size = 1;
        qreqs[1].request_id = 502;
        qreqs[1].prompt = long_b;
        qreqs[1].max_new_tokens = 4;
        qreqs[1].cfg.window_size = 1;
        axd::spec::MultiSlotSchedulerConfig sc_tight;
        sc_tight.max_parallel_slots = 2;
        sc_tight.prefill_chunk_tokens = 64;
        const auto tight_sum = axd::spec::run_batch_speculative(tight_eng, nullptr, std::move(qreqs), sc_tight);
        AXD_EXPECT(tight_sum.results.size() == 2 &&
                       !tight_sum.results[0].failed && !tight_sum.results[1].failed &&
                       tight_sum.results[0].tokens.size() == 4 && tight_sum.results[1].tokens.size() == 4,
                   "P0 #1: Tight shared KV pool queues overlapping prompts cleanly without crashing or dropping tokens");

        // P1 #5: `n=2, max_tokens=1` and `n=3, max_tokens=1` fork callback completeness:
        std::vector<axd::spec::BatchRequestSpec> nreqs(2);
        nreqs[0].request_id = 601;
        nreqs[0].prompt = {11, 12, 13, 14};
        nreqs[0].max_new_tokens = 1;
        nreqs[0].num_completions = 2;
        nreqs[0].cfg.window_size = 1;
        nreqs[1].request_id = 602;
        nreqs[1].prompt = {15, 16, 17, 18};
        nreqs[1].max_new_tokens = 1;
        nreqs[1].num_completions = 3;
        nreqs[1].cfg.window_size = 1;
        axd::spec::MultiSlotSchedulerConfig sc_n;
        sc_n.max_parallel_slots = 4;
        const auto n_sum = axd::spec::run_batch_speculative(eng_1g, nullptr, std::move(nreqs), sc_n);
        bool all_n_ok = (n_sum.results.size() == 5);
        for (const auto& sr : n_sum.results) {
          if (sr.failed || sr.tokens.size() != 1) all_n_ok = false;
        }
        AXD_EXPECT(all_n_ok, "P1 #5: n=2 and n=3 with max_tokens=1 deliver completion callbacks for every child slot");

        // P1 #9: Stochastic T=1.5 logprobs exactness check:
        std::vector<axd::spec::BatchRequestSpec> lpreqs(1);
        lpreqs[0].request_id = 701;
        lpreqs[0].prompt = {11, 12, 13, 14, 15};
        lpreqs[0].max_new_tokens = 4;
        lpreqs[0].cfg.window_size = 1;
        lpreqs[0].cfg.temperature = 1.5f;
        lpreqs[0].cfg.collect_logprobs = true;
        lpreqs[0].cfg.top_logprobs = 5;
        lpreqs[0].cfg.seed = 9991;
        const auto lp_sum = axd::spec::run_batch_speculative(eng_1g, nullptr, std::move(lpreqs), sc_n);
        AXD_EXPECT(lp_sum.results.size() == 1 && lp_sum.results[0].logprobs.size() == 4 &&
                       std::isfinite(lp_sum.results[0].logprobs[0].logprob) &&
                       lp_sum.results[0].logprobs[0].logprob <= 0.0f,
                   "P1 #9: Stochastic T=1.5 logprobs uses full logits and produces valid finite logprobs");

        // P1 #10: Single-slot non-paged scheduler LCP prefix reuse across sequential requests:
        axd::engine::EngineConfig np_cfg;
        np_cfg.device = 0;
        np_cfg.max_context = 256;
        np_cfg.max_slots = 1;
        np_cfg.enable_paged_kv = false;
        np_cfg.kv_mode = vx::KvMode::F16;
        axd::engine::HybridDenseEngine np_eng(syn_ple, plan_f16, np_cfg);
        axd::spec::MultiSlotSchedulerConfig sc_np;
        sc_np.max_parallel_slots = 1;
        axd::spec::MultiSlotSpecScheduler np_sched(np_eng, nullptr, sc_np);
        std::vector<int32_t> pfx_turn1 = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33};
        std::vector<int32_t> pfx_turn2 = pfx_turn1;
        pfx_turn2.push_back(41);
        pfx_turn2.push_back(42);
        axd::spec::SpecResult r_t1{}, r_t2{};
        {
          axd::spec::BatchRequestSpec br1;
          br1.request_id = 801;
          br1.prompt = pfx_turn1;
          br1.max_new_tokens = 3;
          br1.cfg.window_size = 1;
          br1.cfg.preserve_kv_on_exit = true;
          br1.on_completion_done = [&](int, axd::spec::SpecResult&& r) { r_t1 = std::move(r); };
          np_sched.enqueue_request(std::move(br1));
          while (np_sched.has_active_work()) (void)np_sched.step_tick();
        }
        {
          axd::spec::BatchRequestSpec br2;
          br2.request_id = 802;
          br2.prompt = pfx_turn2;
          br2.max_new_tokens = 3;
          br2.cfg.window_size = 1;
          br2.cfg.preserve_kv_on_exit = true;
          br2.on_completion_done = [&](int, axd::spec::SpecResult&& r) { r_t2 = std::move(r); };
          np_sched.enqueue_request(std::move(br2));
          while (np_sched.has_active_work()) (void)np_sched.step_tick();
        }
        AXD_EXPECT(!r_t1.failed && !r_t2.failed && r_t2.reused_prefix_tokens == 24 && r_t2.prefilled_tokens == 2,
                   "P1 #10: Single-slot non-paged scheduler preserves and reuses exact 24-token LCP prefix");

        // PR #7 R2 P1-1: Long multi-tick prefill KV reservation vs concurrent decode growth (never kills BOTH slots!)
        {
          axd::engine::EngineConfig res_cfg;
          res_cfg.device = 0;
          res_cfg.max_context = 5120;  // 80 + 2 = 82 physical pages
          res_cfg.max_slots = 2;
          res_cfg.enable_paged_kv = true;
          res_cfg.kv_mode = vx::KvMode::F16;
          axd::engine::HybridDenseEngine res_eng(syn_ple, plan_f16, res_cfg);

          axd::spec::MultiSlotSchedulerConfig sc_res;
          sc_res.max_parallel_slots = 2;
          sc_res.prefill_chunk_tokens = 64;  // 4,928-tok prompt takes 77 ticks while slot A decodes >64 tokens!
          axd::spec::MultiSlotSpecScheduler res_sched(res_eng, nullptr, sc_res);

          std::vector<int32_t> p_a(128), p_b(4928);
          for (int i = 0; i < 128; ++i) p_a[static_cast<size_t>(i)] = 5 + (i % 25);
          for (int i = 0; i < 4928; ++i) p_b[static_cast<size_t>(i)] = 35 + ((i * 7) % 25);

          axd::spec::SpecResult res_a{}, res_b{};
          bool done_a = false, done_b = false;
          bool observed_concurrent_pf_and_dec = false;
          {
            axd::spec::BatchRequestSpec req_a;
            req_a.request_id = 901;
            req_a.prompt = p_a;
            req_a.max_new_tokens = 96;
            req_a.eos_id = -1;
            req_a.cfg.window_size = 1;
            req_a.on_completion_done = [&](int, axd::spec::SpecResult&& r) {
              res_a = std::move(r);
              done_a = true;
            };
            res_sched.enqueue_request(std::move(req_a));
            // Let request A finish prefill and enter Decoding (occupying 2 of 82 pages, leaving 80 free).
            for (int t = 0; t < 10 && res_eng.slot_seq_len(0) < 128; ++t) {
              (void)res_sched.step_tick();
            }
          }
          {
            axd::spec::BatchRequestSpec req_b;
            req_b.request_id = 902;
            req_b.prompt = p_b;
            req_b.max_new_tokens = 4;
            req_b.eos_id = -1;
            req_b.cfg.window_size = 1;
            req_b.on_completion_done = [&](int, axd::spec::SpecResult&& r) {
              res_b = std::move(r);
              done_b = true;
            };
            res_sched.enqueue_request(std::move(req_b));
          }
          while (res_sched.has_active_work()) {
            (void)res_sched.step_tick();
            const auto snaps = res_sched.slots_snapshot();
            bool has_pf = false, has_dec = false;
            for (const auto& sn : snaps) {
              if (sn.phase == axd::spec::SlotRunPhase::Prefilling) has_pf = true;
              if (sn.phase == axd::spec::SlotRunPhase::Decoding) has_dec = true;
            }
            if (has_pf && has_dec) observed_concurrent_pf_and_dec = true;
          }
          AXD_EXPECT(done_a && done_b && observed_concurrent_pf_and_dec &&
                         !res_b.failed && res_b.tokens.size() == 4 &&
                         (!res_a.failed || res_a.kv_exhausted),
                     "P1-1: Real concurrent prefill+decode preserves reserved KV pages and isolates decode victim without failing prefilling peer");
        }

        // PR #7 R3 P1: Gemma 4 consecutive images `[10,266)` + `[268,524)` Radix cache reuse MUST NOT start mid-image!
        {
          axd::engine::EngineConfig g4mm_cfg;
          g4mm_cfg.device = 0;
          g4mm_cfg.max_context = 1024;
          g4mm_cfg.max_slots = 2;
          g4mm_cfg.enable_paged_kv = true;
          g4mm_cfg.kv_mode = vx::KvMode::F16;
          axd::engine::HybridDenseEngine g4mm_eng(syn_ple, plan_f16, g4mm_cfg);

          axd::spec::MultiSlotSchedulerConfig sc_g4;
          sc_g4.max_parallel_slots = 2;
          sc_g4.prefill_chunk_tokens = 512;
          axd::spec::MultiSlotSpecScheduler g4_sched(g4mm_eng, nullptr, sc_g4);

          const int embd = syn_ple.spec.n_embd;
          std::vector<float> img1_emb(static_cast<size_t>(256 * embd), 0.05f);
          std::vector<float> img2_emb(static_cast<size_t>(256 * embd), -0.05f);

          std::vector<int32_t> p1(576, 12);
          std::vector<uint64_t> h1(576, 0ull);
          for (int i = 0; i < 576; ++i) p1[static_cast<size_t>(i)] = 10 + (i % 40);
          for (int i = 10; i < 266; ++i) h1[static_cast<size_t>(i)] = 0xAA11223344556677ull;
          for (int i = 268; i < 524; ++i) h1[static_cast<size_t>(i)] = 0xBB8899AABBCCDDEEull;

          axd::spec::SpecResult r_mm1{}, r_mm2{}, r_peer{};
          {
            axd::spec::BatchRequestSpec b1;
            b1.request_id = 951;
            b1.prompt = p1;
            b1.max_new_tokens = 2;
            b1.eos_id = -1;
            b1.cfg.window_size = 1;
            b1.cfg.mm_spans = {
                {10, 256, img1_emb.data(), embd, img1_emb.size()},
                {268, 256, img2_emb.data(), embd, img2_emb.size()},
            };
            b1.cfg.pos_mm_hashes = h1;
            b1.on_completion_done = [&](int, axd::spec::SpecResult&& r) { r_mm1 = std::move(r); };
            g4_sched.enqueue_request(std::move(b1));
            while (g4_sched.has_active_work()) (void)g4_sched.step_tick();
          }
          // Turn 2: 536-tok prompt with identical `[0..524)` images + different trailing text `[524..536)`,
          // running concurrently with an unrelated peer request!
          std::vector<int32_t> p2(p1.begin(), p1.begin() + 536);
          for (int i = 524; i < 536; ++i) p2[static_cast<size_t>(i)] = 55;
          std::vector<uint64_t> h2(h1.begin(), h1.begin() + 536);
          {
            axd::spec::BatchRequestSpec b2;
            b2.request_id = 952;
            b2.prompt = p2;
            b2.max_new_tokens = 2;
            b2.eos_id = -1;
            b2.cfg.window_size = 1;
            b2.cfg.mm_spans = {
                {10, 256, img1_emb.data(), embd, img1_emb.size()},
                {268, 256, img2_emb.data(), embd, img2_emb.size()},
            };
            b2.cfg.pos_mm_hashes = h2;
            b2.on_completion_done = [&](int, axd::spec::SpecResult&& r) { r_mm2 = std::move(r); };
            g4_sched.enqueue_request(std::move(b2));

            axd::spec::BatchRequestSpec bp;
            bp.request_id = 953;
            bp.prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
            bp.max_new_tokens = 2;
            bp.eos_id = -1;
            bp.cfg.window_size = 1;
            bp.on_completion_done = [&](int, axd::spec::SpecResult&& r) { r_peer = std::move(r); };
            g4_sched.enqueue_request(std::move(bp));

            while (g4_sched.has_active_work()) (void)g4_sched.step_tick();
          }
          AXD_EXPECT(!r_mm1.failed && !r_mm2.failed && !r_peer.failed &&
                         r_mm2.reused_prefix_tokens == 0 &&
                         r_mm2.tokens.size() == 2 && r_peer.tokens.size() == 2,
                     "R3 P1: Gemma 4 consecutive-image Radix reuse clamps actual matched_tokens outside images and never fails concurrent peer");
        }
      }
    }

    std::printf(" [PASS] v0.3.1 Live GPU NVFP4+FWHT KV, Gemma4 PLE+LoRA, TP=2, PP=2, Wide M=48 Batching, Packed Prefill & GPU SpecInfer Parity\n");

    // 3) Live Loopback TCP `OpenAIServer` End-to-End Verification:
    //    Keep-Alive socket reuse, /tokenize, /detokenize, /slots, /metrics, /v1/embeddings (float+base64),
    //    n=2 + logprobs + stop_token_ids, tools + response_format coexistence, /v1/completions token arrays,
    //    and concurrent c=4 + immediate client disconnect cancellation!
    {
      axd::tok::VocabConfig vc;
      vc.model = "llama";
      vc.tokens = {
          "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
          "{", "}", "[", "]", "\"", ":", ",", "\xE2\x96\x81", "\n",
          "name", "arguments", "city", "Seoul", "ans", "ok",
          "get_weather", "Hello", "World", "A", "B", "C", "0", "1", "2", "3",
          "true", "false", "null", "a", "b", "c", "d", "e", "f", "g",
          "h", "i", "j", "k", "l", "m", "n", "o", "p", "q",
          "r", "s", "t", "u", "v", "w", "x", "y", "z", "_",
          "-", ".", "?", "!"
      };
      vc.types.assign(vc.tokens.size(), 1);
      for (int i = 0; i < 5; ++i) vc.types[static_cast<size_t>(i)] = 3;
      vc.scores.assign(vc.tokens.size(), -1.0f);
      vc.bos_id = -1;
      vc.eos_id = 0;
      vc.add_bos = false;
      vc.add_space_prefix = false;
      axd::tok::Tokenizer srv_tok(vc);

#if defined(_WIN32)
      WSADATA wsa{};
      (void)::WSAStartup(MAKEWORD(2, 2), &wsa);
      using TstSock = SOCKET;
      constexpr TstSock kBadSock = INVALID_SOCKET;
      auto close_s = [](TstSock s) { if (s != INVALID_SOCKET) ::closesocket(s); };
#else
      using TstSock = int;
      constexpr TstSock kBadSock = -1;
      auto close_s = [](TstSock s) { if (s >= 0) ::close(s); };
#endif

      // Find an ephemeral port on 127.0.0.1:
      uint16_t free_port = 18941;
      {
        TstSock ps = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (ps != kBadSock) {
          sockaddr_in sa{};
          sa.sin_family = AF_INET;
          sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
          sa.sin_port = 0;
          if (::bind(ps, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0) {
#if defined(_WIN32)
            int slen = sizeof(sa);
#else
            socklen_t slen = sizeof(sa);
#endif
            if (::getsockname(ps, reinterpret_cast<sockaddr*>(&sa), &slen) == 0) {
              free_port = ntohs(sa.sin_port);
            }
          }
          close_s(ps);
        }
      }

      eng_1g.reset_kv();
      axd::server::ServerConfig scfg;
      scfg.host = "127.0.0.1";
      scfg.port = free_port;
      scfg.model_id = "test-bxd-v040";
      scfg.default_spec_window = 6;
      scfg.max_context = 512;
      scfg.max_parallel_slots = 4;
      scfg.prefill_chunk_tokens = 32;

      axd::server::OpenAIServer srv(eng_1g, nullptr, nullptr, srv_tok, scfg, nullptr);
      std::thread srv_th([&]() { srv.serve_forever(); });

      auto connect_loopback = [&]() -> TstSock {
        for (int attempt = 0; attempt < 50; ++attempt) {
          TstSock s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
          if (s == kBadSock) return kBadSock;
          sockaddr_in sa{};
          sa.sin_family = AF_INET;
          sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
          sa.sin_port = htons(free_port);
          if (::connect(s, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0) return s;
          close_s(s);
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return kBadSock;
      };

      auto http_roundtrip_on_sock = [&](TstSock s,
                                        const std::string& method,
                                        const std::string& path,
                                        const std::string& body,
                                        std::string& rx_carry,
                                        std::string* out_headers = nullptr) -> std::pair<int, std::string> {
        std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n";
        if (!body.empty()) {
          req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        }
        req += "\r\n" + body;
        size_t off = 0;
        while (off < req.size()) {
#if defined(_WIN32)
          const int n = ::send(s, req.data() + off, static_cast<int>(req.size() - off), 0);
#else
          const ssize_t n = ::send(s, req.data() + off, req.size() - off, 0);
#endif
          if (n <= 0) return {-1, ""};
          off += static_cast<size_t>(n);
        }

        std::string raw = std::move(rx_carry);
        rx_carry.clear();
        char buf[4096];
        size_t hend = raw.find("\r\n\r\n");
        while (hend == std::string::npos) {
#if defined(_WIN32)
          const int n = ::recv(s, buf, sizeof(buf), 0);
#else
          const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
          if (n <= 0) return {-1, ""};
          raw.append(buf, static_cast<size_t>(n));
          hend = raw.find("\r\n\r\n");
        }
        const std::string hdrs = raw.substr(0, hend);
        if (out_headers) *out_headers = hdrs;
        int code = 0;
        if (const size_t sp = hdrs.find(' '); sp != std::string::npos) {
          code = std::atoi(hdrs.c_str() + sp + 1);
        }
        size_t cl = 0;
        const std::string low_h = [&]() {
          std::string t = hdrs;
          for (char& c : t) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
          return t;
        }();
        if (const size_t clp = low_h.find("content-length:"); clp != std::string::npos) {
          cl = static_cast<size_t>(std::strtoull(low_h.c_str() + clp + 15, nullptr, 10));
        }
        std::string rem = raw.substr(hend + 4);
        while (rem.size() < cl) {
#if defined(_WIN32)
          const int n = ::recv(s, buf, sizeof(buf), 0);
#else
          const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
          if (n <= 0) break;
          rem.append(buf, static_cast<size_t>(n));
        }
        if (rem.size() > cl) rx_carry = rem.substr(cl);
        return {code, rem.substr(0, cl)};
      };

      // (a) Persistent HTTP/1.1 Keep-Alive: 4 requests over ONE single TCP socket!
      TstSock ka_sock = connect_loopback();
      AXD_EXPECT(ka_sock != kBadSock, "Connected to live loopback OpenAIServer");
      if (ka_sock != kBadSock) {
        std::string carry, hdrs;
        const auto [c_health, b_health] = http_roundtrip_on_sock(ka_sock, "GET", "/health", "", carry, &hdrs);
        AXD_EXPECT(c_health == 200 && hdrs.find("keep-alive") != std::string::npos,
                   "GET /health returns 200 OK with Connection: keep-alive");
        const auto h_dom = axd::server::JsonValue::parse(b_health);
        AXD_EXPECT(h_dom.find("max_slots")->as_int64() == 4 && h_dom.find("paged_kv")->as_bool() == true,
                   "/health reports max_slots=4 and paged_kv=true");

        // /tokenize + /detokenize on the SAME Keep-Alive socket!
        const auto [c_tok, b_tok] = http_roundtrip_on_sock(
            ka_sock, "POST", "/tokenize", R"({"content":"abc def"})", carry);
        AXD_EXPECT(c_tok == 200, "POST /tokenize succeeds on reused Keep-Alive socket");
        const auto tok_dom = axd::server::JsonValue::parse(b_tok);
        const auto* tok_arr = tok_dom.find("tokens");
        AXD_EXPECT(tok_arr && tok_arr->is_array() && tok_arr->arr.size() == 7, "/tokenize encodes 'abc def'");

        const auto [c_detok, b_detok] = http_roundtrip_on_sock(
            ka_sock, "POST", "/detokenize", "{\"tokens\":" + tok_arr->dump() + "}", carry);
        AXD_EXPECT(c_detok == 200 && axd::server::JsonValue::parse(b_detok).find("content")->as_string() == "abc def",
                   "POST /detokenize roundtrips tokens on 3rd Keep-Alive request");

        // /v1/embeddings (float + base64) on the SAME Keep-Alive socket (4th & 5th requests)!
        const auto [c_emb_f, b_emb_f] = http_roundtrip_on_sock(
            ka_sock, "POST", "/v1/embeddings", R"({"input":["Hello","World"],"encoding_format":"float","pooling":"mean"})", carry);
        const auto [c_emb_b, b_emb_b] = http_roundtrip_on_sock(
            ka_sock, "POST", "/v1/embeddings", R"({"input":"Hello","encoding_format":"base64","pooling":"mean"})", carry);
        AXD_EXPECT(c_emb_f == 200 && c_emb_b == 200, "POST /v1/embeddings (float & base64) returns 200 OK");
        const auto ef_dom = axd::server::JsonValue::parse(b_emb_f);
        const auto eb_dom = axd::server::JsonValue::parse(b_emb_b);
        const auto& fvec = ef_dom.find("data")->arr[0].find("embedding")->arr;
        const auto raw_b64 = axd::vision::base64_decode(eb_dom.find("data")->arr[0].find("embedding")->as_string());
        AXD_EXPECT(fvec.size() == 256 && raw_b64.size() == 256 * sizeof(float),
                   "/v1/embeddings float[256] and base64 byte length match");
        float b64_f0 = 0.0f;
        std::memcpy(&b64_f0, raw_b64.data(), sizeof(float));
        AXD_EXPECT(std::fabs(static_cast<float>(fvec[0].as_double()) - b64_f0) < 1e-4f,
                   "/v1/embeddings base64 payload matches float embedding");

        // /v1/chat/completions with n=2, logprobs=true, top_logprobs=2, stop_token_ids, AND tools + response_format coexistence!
        const char* chat_coexist_req = R"JSON({
          "messages": [{"role": "user", "content": "Hello"}],
          "max_tokens": 6,
          "temperature": 0.0,
          "n": 2,
          "logprobs": true,
          "top_logprobs": 2,
          "stop_token_ids": [62],
          "tools": [{
            "type": "function",
            "function": {
              "name": "get_weather",
              "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": false
              }
            }
          }],
          "tool_choice": "auto",
          "response_format": {
            "type": "json_schema",
            "json_schema": {
              "name": "ans_schema",
              "schema": {
                "type": "object",
                "properties": {"ans": {"type": "string"}},
                "required": ["ans"],
                "additionalProperties": false
              }
            }
          }
        })JSON";
        const auto [c_chat, b_chat] = http_roundtrip_on_sock(
            ka_sock, "POST", "/v1/chat/completions", chat_coexist_req, carry);
        AXD_EXPECT(c_chat == 200, "POST /v1/chat/completions supports tools + response_format coexistence + n=2 + logprobs");
        if (c_chat == 200) {
          const auto cdom = axd::server::JsonValue::parse(b_chat);
          const auto* chs = cdom.find("choices");
          AXD_EXPECT(chs && chs->is_array() && chs->arr.size() == 2 &&
                         chs->arr[0].find("logprobs") && chs->arr[0].find("logprobs")->is_object() &&
                         !chs->arr[0].find("logprobs")->find("content")->arr.empty(),
                     "Chat response contains n=2 choices with populated OpenAI logprobs.content");
        }

        // /v1/completions with batched token-ID arrays + n=2 + numeric logprobs=2!
        const auto [c_cmpl, b_cmpl] = http_roundtrip_on_sock(
            ka_sock, "POST", "/v1/completions",
            R"({"prompt":[[21,12,22],[23,24,25]],"max_tokens":4,"n":2,"logprobs":2,"temperature":0.0})", carry);
        AXD_EXPECT(c_cmpl == 200 && axd::server::JsonValue::parse(b_cmpl).find("choices")->arr.size() == 4,
                   "POST /v1/completions handles batched token-ID arrays x n=2 -> 4 choices with logprobs");

        // P1 #5 HTTP E2E: `/v1/completions` with `n=2, max_tokens=1` and `n=3, max_tokens=1` (zero hang!)
        const auto [c_n2, b_n2] = http_roundtrip_on_sock(
            ka_sock, "POST", "/v1/completions",
            R"({"prompt":"hi","n":2,"max_tokens":1,"temperature":0.0})", carry);
        const auto [c_n3, b_n3] = http_roundtrip_on_sock(
            ka_sock, "POST", "/v1/completions",
            R"({"prompt":"hi","n":3,"max_tokens":1,"temperature":0.0})", carry);
        AXD_EXPECT(c_n2 == 200 && axd::server::JsonValue::parse(b_n2).find("choices")->arr.size() == 2 &&
                       c_n3 == 200 && axd::server::JsonValue::parse(b_n3).find("choices")->arr.size() == 3,
                   "P1 #5: POST /v1/completions n=2 and n=3 with max_tokens=1 complete cleanly with all choices");

        // Concurrent c=4 requests + mid-stream client disconnect cancellation:
        std::atomic<int> ok_workers{0};
        std::vector<std::thread> workers;
        for (int w = 0; w < 3; ++w) {
          workers.emplace_back([&, w]() {
            TstSock ws = connect_loopback();
            if (ws == kBadSock) return;
            std::string wc;
            const std::string body =
                "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello World " + std::to_string(w) +
                "\"}],\"max_tokens\":10,\"temperature\":0.0}";
            const auto [code, resp] = http_roundtrip_on_sock(ws, "POST", "/v1/chat/completions", body, wc);
            if (code == 200 && !resp.empty()) ok_workers.fetch_add(1);
            close_s(ws);
          });
        }
        // 4th client opens an SSE stream with max_tokens=400 and disconnects immediately after the initial chunk!
        std::thread cancel_worker([&]() {
          TstSock cs = connect_loopback();
          if (cs == kBadSock) return;
          const std::string sbody =
              R"({"messages":[{"role":"user","content":"Hello A B C"}],"max_tokens":400,"stream":true,"temperature":0.0})";
          const std::string sreq =
              "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              "Connection: close\r\nContent-Length: " + std::to_string(sbody.size()) + "\r\n\r\n" + sbody;
#if defined(_WIN32)
          (void)::send(cs, sreq.data(), static_cast<int>(sreq.size()), 0);
          char rbuf[512];
          (void)::recv(cs, rbuf, sizeof(rbuf), 0);
#else
          (void)::send(cs, sreq.data(), sreq.size(), 0);
          char rbuf[512];
          (void)::recv(cs, rbuf, sizeof(rbuf), 0);
#endif
          // Abruptly close socket mid-generation!
          close_s(cs);
        });

        cancel_worker.join();
        for (auto& th : workers) th.join();
        std::this_thread::sleep_for(std::chrono::milliseconds(40));

        const auto [c_slots, b_slots] = http_roundtrip_on_sock(ka_sock, "GET", "/slots", "", carry);
        const auto [c_met, b_met] = http_roundtrip_on_sock(ka_sock, "GET", "/metrics", "", carry);
        AXD_EXPECT(ok_workers.load() == 3 && c_slots == 200 && c_met == 200 &&
                       b_met.find("bxd_scheduler_max_slots 4") != std::string::npos &&
                       b_met.find("bxd_requests_cancelled_total ") != std::string::npos &&
                       b_met.find("bxd_requests_cancelled_total 0\n") == std::string::npos,
                   "Concurrent c=4 requests complete cleanly while disconnected SSE client is cancelled immediately & counted in /metrics");

        // PR #7 R2 P1-3: Rapid back-to-back streaming SSE completions on BOTH endpoints (CompletionDoneLatch safety)
        int sse_ok_cnt = 0;
        for (int it = 0; it < 12; ++it) {
          const bool is_chat = ((it & 1) == 0);
          const std::string ep = is_chat ? "/v1/chat/completions" : "/v1/completions";
          const std::string payload =
              is_chat
                  ? R"({"model":"synthetic","messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0.0,"stream":true})"
                  : R"({"model":"synthetic","prompt":"hi","max_tokens":3,"temperature":0.0,"stream":true})";
          TstSock ss = connect_loopback();
          if (ss == kBadSock) continue;
          const std::string sreq = "POST " + ep + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                   std::to_string(payload.size()) + "\r\nConnection: close\r\n\r\n" + payload;
#ifdef _WIN32
          (void)::send(ss, sreq.data(), static_cast<int>(sreq.size()), 0);
#else
          (void)::send(ss, sreq.data(), sreq.size(), 0);
#endif
          std::string resp;
          char rbuf[1024];
          while (true) {
#ifdef _WIN32
            const int n = ::recv(ss, rbuf, static_cast<int>(sizeof(rbuf)), 0);
#else
            const ssize_t n = ::recv(ss, rbuf, sizeof(rbuf), 0);
#endif
            if (n <= 0) break;
            resp.append(rbuf, static_cast<size_t>(n));
          }
          close_s(ss);
          if (resp.find("200 OK") != std::string::npos && resp.find("data: [DONE]") != std::string::npos) {
            ++sse_ok_cnt;
          }
        }
        AXD_EXPECT(sse_ok_cnt == 12,
                   "P1-3: 12 rapid back-to-back streaming SSE completions on /v1/chat/completions and /v1/completions finish cleanly");

        close_s(ka_sock);
      }

      srv.request_stop();
      srv_th.join();
      std::printf(" [PASS] v0.3.1 Live OpenAIServer (Keep-Alive, /tokenize, /detokenize, /slots, /metrics, /v1/embeddings, n=2+logprobs, tools+schema, c=4 + Disconnect Cancel)\n");
    }

    // 7) v0.4.0 Heterogeneous Multi-GPU Asymmetric Split Parity (TP=2 75:25 & PP=2 70:30 vs 1-GPU!)
    {
      axd::engine::EngineConfig cfg_ref;
      cfg_ref.device = 0;
      cfg_ref.max_context = 256;
      cfg_ref.exact_fp32_fitq = true;
      cfg_ref.explicit_kv_mode = true;
      cfg_ref.kv_mode = vx::KvMode::F16;
      axd::engine::HybridDenseEngine eng_ref(syn_ple, plan_f16, cfg_ref);

      axd::engine::EngineConfig cfg_tp_asym = cfg_ref;
      cfg_tp_asym.devices = {0, 0};
      cfg_tp_asym.tensor_split = {75.0f, 25.0f};
      axd::engine::HybridDenseEngine eng_tp_asym(syn_ple, plan_f16, cfg_tp_asym);

      axd::engine::EngineConfig cfg_pp_asym = cfg_ref;
      cfg_pp_asym.devices = {0, 0};
      cfg_pp_asym.pipeline_parallel = true;
      cfg_pp_asym.tensor_split = {70.0f, 30.0f};
      axd::engine::HybridDenseEngine eng_pp_asym(syn_ple, plan_f16, cfg_pp_asym);

      const std::vector<int32_t> prompt = {2, 5, 9, 14, 21, 33, 41};
      std::vector<float> lg_ref(64), lg_tp(64), lg_pp(64);
      const int32_t a_ref = eng_ref.prefill(prompt, lg_ref.data());
      const int32_t a_tp = eng_tp_asym.prefill(prompt, lg_tp.data());
      const int32_t a_pp = eng_pp_asym.prefill(prompt, lg_pp.data());
      float max_tp_diff = 0.0f, max_pp_diff = 0.0f;
      for (int i = 0; i < 64; ++i) {
        max_tp_diff = std::max(max_tp_diff, std::fabs(lg_ref[static_cast<size_t>(i)] - lg_tp[static_cast<size_t>(i)]));
        max_pp_diff = std::max(max_pp_diff, std::fabs(lg_ref[static_cast<size_t>(i)] - lg_pp[static_cast<size_t>(i)]));
      }
      AXD_EXPECT(a_tp == a_ref && max_tp_diff < 1e-3f,
                 "Asymmetric TP=2 (75:25) prefill logits & argmax match single-GPU reference");
      AXD_EXPECT(a_pp == a_ref && max_pp_diff < 1e-3f,
                 "Asymmetric PP=2 (70:30) prefill logits & argmax match single-GPU reference");

      // Multi-step decode parity:
      const int32_t d_ref = eng_ref.decode_one(a_ref, lg_ref.data());
      const int32_t d_tp = eng_tp_asym.decode_one(a_tp, lg_tp.data());
      const int32_t d_pp = eng_pp_asym.decode_one(a_pp, lg_pp.data());
      AXD_EXPECT(d_tp == d_ref && d_pp == d_ref,
                 "Asymmetric TP=2 (75:25) and PP=2 (70:30) decode step matches single-GPU argmax");
      std::printf(" [PASS] v0.4.0 Live GPU Asymmetric TP=2 (75:25, max_diff=%.2e) & PP=2 (70:30, max_diff=%.2e) Parity\n",
                  static_cast<double>(max_tp_diff), static_cast<double>(max_pp_diff));
    }

    // 8) v0.4.0 Live Multi-Protocol HTTP E2E (Early /health 503->200, x-api-key + CORS, Anthropic, Responses, Ollama, /props, Router Swap, Fast <2.5s Shutdown)
    {
      axd::engine::EngineConfig ecfg;
      ecfg.device = 0;
      ecfg.max_context = 256;
      ecfg.explicit_kv_mode = true;
      ecfg.kv_mode = vx::KvMode::F16;
      ecfg.max_slots = 2;
      ecfg.enable_paged_kv = true;
      axd::engine::HybridDenseEngine eng_a(syn_ple, plan_f16, ecfg);
      axd::engine::HybridDenseEngine eng_b(syn_ple, plan_f16, ecfg);

      axd::tok::VocabConfig vc;
      vc.tokens.resize(64);
      vc.scores.assign(64, 0.0f);
      vc.types.assign(64, axd::tok::kTokNormal);
      vc.bos_id = 1; vc.eos_id = 2; vc.pad_id = 0; vc.unk_id = 0;
      vc.tokens[0] = "<unk>"; vc.tokens[1] = "<bos>"; vc.tokens[2] = "<eos>";
      vc.types[0] = axd::tok::kTokControl; vc.types[1] = axd::tok::kTokControl; vc.types[2] = axd::tok::kTokControl;
      const char* alpha = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ";
      for (int i = 3; i < 64; ++i) vc.tokens[static_cast<size_t>(i)] = std::string(1, alpha[(i - 3) % 63]);
      axd::tok::Tokenizer tok(std::move(vc));

      const uint16_t port = static_cast<uint16_t>(28600 + (vx::platform::now_ns() % 10000));
      axd::server::ServerConfig scfg;
      scfg.host = "127.0.0.1";
      scfg.port = port;
      scfg.model_id = "model-alpha";
      scfg.max_context = 256;
      scfg.max_parallel_slots = 0;  // P1-2: `--parallel auto` must inherit engine max_slots (2), NOT cap to 1!
      scfg.api_key = "bxd-secret-test-key";
      scfg.cors_origin = "https://local.bxd.test";
      scfg.router_mode = true;

      axd::server::OpenAIServer srv(scfg);
      axd::server::ModelCatalogInfo ma; ma.id = "model-alpha"; ma.family = "gemma4"; ma.context_length = 256;
      axd::server::ModelCatalogInfo mb; mb.id = "model-beta"; mb.family = "gemma4"; mb.context_length = 256;
      srv.set_model_catalog({ma, mb});
      std::atomic<int> active_loads{0};
      std::atomic<int> peak_concurrent_loads{0};
      srv.set_model_loader([&](const std::string& req_id) {
        const int cur = ++active_loads;
        int prev_peak = peak_concurrent_loads.load();
        while (cur > prev_peak && !peak_concurrent_loads.compare_exchange_weak(prev_peak, cur)) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        axd::server::LoadedModelRuntime rt;
        rt.model_id = req_id;
        rt.family_name = "gemma4";
        rt.max_context = 256;
        rt.default_spec_window = 24;  // P1-2: Verify per-runtime spec_window propagates to /health!
        rt.target = (req_id == "model-beta") ? &eng_b : &eng_a;
        rt.tokenizer = &tok;
        --active_loads;
        return rt;
      });
      srv.set_loading_state(true, "model-alpha");
      srv.bind_listening_socket();
      std::thread srv_th([&]() { srv.serve_forever(); });

#if defined(_WIN32)
      using TstSock2 = SOCKET;
      constexpr TstSock2 kBad2 = INVALID_SOCKET;
      auto close2 = [](TstSock2 s) { if (s != kBad2) ::closesocket(s); };
#else
      using TstSock2 = int;
      constexpr TstSock2 kBad2 = -1;
      auto close2 = [](TstSock2 s) { if (s >= 0) ::close(s); };
#endif
      auto dial = [&]() -> TstSock2 {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        for (int attempt = 0; attempt < 40; ++attempt) {
          TstSock2 s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
          if (s != kBad2 && ::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) return s;
          close2(s);
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        return kBad2;
      };
      auto http_once = [&](const std::string& method, const std::string& path,
                           const std::string& extra_hdrs, const std::string& body) -> std::pair<int, std::string> {
        TstSock2 s = dial();
        if (s == kBad2) return {-1, ""};
        std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n" + extra_hdrs;
        if (!body.empty()) req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        req += "\r\n" + body;
#if defined(_WIN32)
        (void)::send(s, req.data(), static_cast<int>(req.size()), 0);
#else
        (void)::send(s, req.data(), req.size(), 0);
#endif
        std::string resp;
        char buf[4096];
        while (true) {
#if defined(_WIN32)
          const int n = ::recv(s, buf, static_cast<int>(sizeof(buf)), 0);
#else
          const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
          if (n <= 0) break;
          resp.append(buf, static_cast<size_t>(n));
        }
        close2(s);
        int code = 0;
        if (const size_t sp = resp.find(' '); sp != std::string::npos) code = std::atoi(resp.c_str() + sp + 1);
        return {code, resp};
      };
      auto body_of = [](const std::string& raw) -> std::string {
        const size_t p = raw.find("\r\n\r\n");
        return (p == std::string::npos) ? std::string() : raw.substr(p + 4);
      };

      // (a) Early /health 503 loading readiness BEFORE model installed:
      const auto [c_load, r_load] = http_once("GET", "/health", "", "");
      AXD_EXPECT(c_load == 503 && body_of(r_load).find("\"loading\"") != std::string::npos &&
                     r_load.find("Access-Control-Allow-Origin: https://local.bxd.test") != std::string::npos,
                 "Early /health returns 503 loading + custom --cors-origin before weights finish loading");

      // P1-4: Load initial runtime asynchronously while a concurrent Router request for model-beta arrives;
      // both MUST serialize under swap_mu_ (peak_concurrent_loads == 1) without overlapping GPU loads!
      bool init_ok = false;
      std::string init_err;
      std::thread init_th([&]() {
        init_ok = srv.load_initial_runtime("model-alpha", [&]() {
          const int cur = ++active_loads;
          int prev_peak = peak_concurrent_loads.load();
          while (cur > prev_peak && !peak_concurrent_loads.compare_exchange_weak(prev_peak, cur)) {}
          std::this_thread::sleep_for(std::chrono::milliseconds(80));
          axd::server::LoadedModelRuntime rt;
          rt.model_id = "model-alpha"; rt.family_name = "gemma4"; rt.max_context = 256;
          rt.default_spec_window = 24;
          rt.target = &eng_a; rt.tokenizer = &tok;
          --active_loads;
          return rt;
        }, init_err);
      });
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      const auto [c_conc_load, r_conc_load] = http_once(
          "POST", "/v1/models/load", "Authorization: Bearer bxd-secret-test-key\r\n",
          R"({"model":"model-beta"})");
      init_th.join();
      AXD_EXPECT(init_ok && init_err.empty() && c_conc_load == 200 &&
                     body_of(r_conc_load).find("\"model-beta\"") != std::string::npos &&
                     peak_concurrent_loads.load() == 1,
                 "P1-4: Initial background load (model-alpha) and concurrent Router load (model-beta) serialize cleanly under swap_mu_");

      // Switch back to model-alpha for subsequent protocol checks:
      const auto [c_back_a, r_back_a] = http_once(
          "POST", "/v1/models/load", "Authorization: Bearer bxd-secret-test-key\r\n",
          R"({"model":"model-alpha"})");
      AXD_EXPECT(c_back_a == 200 && body_of(r_back_a).find("\"model-alpha\"") != std::string::npos,
                 "Router Mode switches cleanly back to model-alpha");

      // P1-2: Verify /health reflects engine max_slots=2 (not capped to 1 by --parallel auto) and spec_window=24!
      const auto [c_ok, r_ok] = http_once("GET", "/health", "", "");
      AXD_EXPECT(c_ok == 200 && body_of(r_ok).find("\"ok\"") != std::string::npos &&
                     body_of(r_ok).find("\"max_slots\":2") != std::string::npos &&
                     body_of(r_ok).find("\"spec_window\":24") != std::string::npos,
                 "/health transitions cleanly 503->200 and preserves --parallel auto max_slots=2 + runtime spec_window=24");

      // (b) Auth: missing key -> 401; x-api-key -> 200; Bearer -> 200; /props total_slots == 2!
      const auto [c_unauth, r_unauth] = http_once("GET", "/v1/models", "", "");
      const auto [c_xkey, r_xkey] = http_once("GET", "/v1/models", "x-api-key: bxd-secret-test-key\r\n", "");
      const auto [c_props, r_props] = http_once("GET", "/props", "Authorization: Bearer bxd-secret-test-key\r\n", "");
      AXD_EXPECT(c_unauth == 401 && c_xkey == 200 && c_props == 200 &&
                     body_of(r_xkey).find("\"context_length\"") != std::string::npos &&
                     body_of(r_props).find("\"BlackwellXceed-Dense v0.4.0\"") != std::string::npos &&
                     body_of(r_props).find("\"total_slots\":2") != std::string::npos,
                 "Auth accepts both Bearer & x-api-key, /v1/models reports rich metadata, and /props reports total_slots=2");

      const std::string auth_x = "x-api-key: bxd-secret-test-key\r\n";
      const std::string auth_b = "Authorization: Bearer bxd-secret-test-key\r\n";

      // (c) Anthropic Messages API (/v1/messages/count_tokens + non-stream + SSE stream)
      const auto [c_ct, r_ct] = http_once(
          "POST", "/v1/messages/count_tokens", auth_x,
          R"({"model":"model-alpha","messages":[{"role":"user","content":"Hello"}]})");
      const auto [c_am, r_am] = http_once(
          "POST", "/v1/messages", auth_x,
          R"({"model":"model-alpha","max_tokens":4,"messages":[{"role":"user","content":"Hello"}]})");
      const auto [c_ams, r_ams] = http_once(
          "POST", "/v1/messages", auth_x,
          R"({"model":"model-alpha","max_tokens":4,"stream":true,"messages":[{"role":"user","content":"Hello"}]})");
      AXD_EXPECT(c_ct == 200 && body_of(r_ct).find("\"input_tokens\"") != std::string::npos &&
                     c_am == 200 && body_of(r_am).find("\"type\":\"message\"") != std::string::npos &&
                     c_ams == 200 && r_ams.find("event: message_start") != std::string::npos &&
                     r_ams.find("event: message_stop") != std::string::npos,
                 "Live Anthropic /v1/messages (non-stream + SSE + count_tokens) works with x-api-key");

      // (d) OpenAI Responses API (POST turn 1 -> GET -> POST turn 2 with previous_response_id + SSE -> DELETE -> GET 404)
      const auto [c_rp1, r_rp1] = http_once(
          "POST", "/v1/responses", auth_b,
          R"({"model":"model-alpha","input":"Hello","max_output_tokens":4})");
      std::string resp1_id;
      if (c_rp1 == 200) {
        const auto d1 = axd::server::JsonValue::parse(body_of(r_rp1));
        if (const auto* iv = d1.find("id")) resp1_id = iv->as_string("");
      }
      const auto [c_rp_get, r_rp_get] = http_once("GET", "/v1/responses/" + resp1_id, auth_b, "");
      const auto [c_rp2, r_rp2] = http_once(
          "POST", "/v1/responses", auth_b,
          "{\"model\":\"model-alpha\",\"previous_response_id\":\"" + resp1_id +
              "\",\"input\":\"Next\",\"max_output_tokens\":4,\"stream\":true}");
      const auto [c_rp_del, r_rp_del] = http_once("DELETE", "/v1/responses/" + resp1_id, auth_b, "");
      const auto [c_rp_404, r_rp_404] = http_once("GET", "/v1/responses/" + resp1_id, auth_b, "");
      AXD_EXPECT(c_rp1 == 200 && !resp1_id.empty() && c_rp_get == 200 &&
                     c_rp2 == 200 && r_rp2.find("event: response.completed") != std::string::npos &&
                     c_rp_del == 200 && c_rp_404 == 404,
                 "Live OpenAI /v1/responses supports stateful previous_response_id chaining, SSE, GET, and DELETE");

      // (e) Ollama Compatibility API (/api/version, /api/tags, /api/ps, /api/show, /api/chat, /api/generate)
      const auto [c_ov, r_ov] = http_once("GET", "/api/version", "", "");
      const auto [c_ot, r_ot] = http_once("GET", "/api/tags", auth_b, "");
      const auto [c_op, r_op] = http_once("GET", "/api/ps", auth_b, "");
      const auto [c_os, r_os] = http_once("POST", "/api/show", auth_b, R"({"model":"model-alpha"})");
      const auto [c_oc, r_oc] = http_once(
          "POST", "/api/chat", auth_b,
          R"({"model":"model-alpha","stream":false,"messages":[{"role":"user","content":"Hi"}],"options":{"num_predict":4}})");
      const auto [c_og, r_og] = http_once(
          "POST", "/api/generate", auth_b,
          R"({"model":"model-alpha","stream":true,"prompt":"Hi","options":{"num_predict":4}})");
      AXD_EXPECT(c_ov == 200 && c_ot == 200 && c_op == 200 && c_os == 200 &&
                     c_oc == 200 && body_of(r_oc).find("\"done\":true") != std::string::npos &&
                     c_og == 200 && r_og.find("application/x-ndjson") != std::string::npos &&
                     r_og.find("\"done\":true") != std::string::npos,
                 "Live Ollama /api/version, /api/tags, /api/ps, /api/show, /api/chat, and NDJSON /api/generate work");

      // (f) Router Mode on-demand model swap (`model-alpha` -> `model-beta`) + `/v1/completions` include_usage + `repeat_penalty`
      const auto [c_swap, r_swap] = http_once(
          "POST", "/v1/completions", auth_b,
          R"({"model":"model-beta","prompt":"hi","max_tokens":3,"repeat_penalty":1.1,"stream":true,"stream_options":{"include_usage":true}})");
      const auto [c_unld, r_unld] = http_once("POST", "/v1/models/unload", auth_b, "{}");
      AXD_EXPECT(c_swap == 200 && r_swap.find("\"model\":\"model-beta\"") != std::string::npos &&
                     r_swap.find("\"usage\":") != std::string::npos && c_unld == 200,
                 "Live Router Mode hot-swaps to model-beta on demand, emits /v1/completions stream usage, and unloads cleanly");

      // (g) Fast graceful shutdown (< 2.5s) even while an idle Keep-Alive TCP socket stays open!
      TstSock2 idle_ka = dial();
      AXD_EXPECT(idle_ka != kBad2, "Opened idle Keep-Alive socket before shutdown");
      const auto t_stop0 = std::chrono::steady_clock::now();
      srv.request_stop();
      srv_th.join();
      const double stop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stop0).count();
      close2(idle_ka);
      AXD_EXPECT(stop_ms < 2500.0, "Graceful shutdown wakes idle Keep-Alive socket in < 2.5s (not 30s!)");
      std::printf(" [PASS] v0.4.0 Live Multi-Protocol Server E2E (503->200, x-api-key+CORS, Anthropic, Responses, Ollama, Router Swap, Shutdown=%.0f ms)\n",
                  stop_ms);
    }
  }
}
#endif

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("Running BlackwellXceed-Dense Host Unit Tests...\n");
  try {
    test_gemma4_31b_anatomy_and_planner();
    test_dual_tokenizer();
    test_avx2_fitq_pool_invariance();
    test_json_schema_grammar();
    test_fitq_sp_roundtrip_and_prose_detector();
    test_vision_preprocessing_and_geometry();
    test_blackwell_nvfp4_mxfp_and_planner();
    test_dflash_shared_act_state();
    test_openai_server_protocol_and_chat();
    test_v011_planner_wddm_and_presets();
    test_v011_muse_tool_calling_and_multiseq_parser();
    test_v011_quant_and_ref_regression();
    test_v011_tokenizer_and_json_schema_regression();
    test_v011_platform_utf8_and_mapped_file();
    test_dense_multimodel_rope_and_presets();
    test_v020_ggml_all_formats_spark_dense_and_tags();
    test_v020_pr3_p1_regressions();
    test_v030_gemma4_chat_reasoning_and_tools();
    test_v030_gemma4_blackwell_presets();
    test_v030_community_ergonomics_and_defaults();
    test_v030_dgx_spark_unified_and_dflash_m32();
    test_v030_pr5_p1_regressions();
    test_v040_host_paged_kv_nvfp4_ple_lora_split_and_ssrf();
    test_v040_usability_hub_protocols_and_webui();
#if defined(AXD_HAVE_CUDA)
    test_specinfer_multibranch_unbiasedness();
    test_adaptive_relax_recycling_and_grammar_jump();
    test_v040_live_gpu_batching_tp2_pp2_and_server();
#endif
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[EXCEPTION] %s\n", e.what());
    ++g_fails;
  }
  if (g_fails == 0) {
    std::printf("ALL HOST TESTS PASSED (0 failures).\n");
    return 0;
  }
  std::fprintf(stderr, "%d host test failure(s).\n", g_fails);
  return 1;
}
