#pragma once
// Zero-dependency OpenAI-Compatible Local HTTP/1.1 + SSE Inference Server for AmpereXceed-Dense (`axd serve`).
//
// Features:
//   - Endpoints:
//       * `GET /`                    : Built-in zero-dependency Dark-Mode Browser Chat Playground (live SSE + telemetry)
//       * `GET /health`              : Health & engine status JSON
//       * `GET /v1/models`           : OpenAI-compatible model listing
//       * `POST /v1/chat/completions`: Non-streaming (`application/json`) & streaming (`text/event-stream` SSE)
//       * `OPTIONS *`                : CORS preflight (`204 No Content`)
//   - Multi-Turn Zero-Reprefill KV Prefix Cache Reuse:
//       * Computes Longest-Common-Prefix (`LCP`) against the synchronized target + DFlash KV cache state,
//         safely rewinding/reusing SWA circular ring + global KV slots and reporting `cached_tokens`.
//   - OpenAI Structured Outputs (`response_format`):
//       * Compiles `response_format.json_schema.schema` (or `json_object`) into `axd::spec::JsonSchemaGrammar`
//         for 100% lossless speculative Byte-Trie constrained decoding.
//   - Multi-family Chat Templates (Gemma 4 `<|turn>...<turn|>` + `<|channel>thought\n<channel|>`, Qwen ChatML, Llama 3).
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model/dense_model.h"
#include "spec/json_grammar.h"
#include "tokenizer/tokenizer.h"

#if defined(AXD_HAVE_CUDA)
#include "engine/hybrid_engine.h"
#include "spec/dflash_drafter.h"
#include "spec/speculative.h"
#include "vision/vision_encoder.h"
#endif

namespace axd::server {

// Minimal RFC 8259 JSON DOM value + serializer (`parse` & `dump`) for HTTP request bodies and nested JSON Schemas.
struct JsonValue {
  enum class Kind : uint8_t {
    Null = 0,
    Bool = 1,
    Number = 2,
    String = 3,
    Array = 4,
    Object = 5,
  };

  Kind kind = Kind::Null;
  bool b = false;
  double num = 0.0;
  int64_t i64 = 0;
  bool is_int = false;
  std::string str;
  std::vector<JsonValue> arr;
  std::vector<std::pair<std::string, JsonValue>> obj;

  bool is_null() const { return kind == Kind::Null; }
  bool is_bool() const { return kind == Kind::Bool; }
  bool is_number() const { return kind == Kind::Number; }
  bool is_string() const { return kind == Kind::String; }
  bool is_array() const { return kind == Kind::Array; }
  bool is_object() const { return kind == Kind::Object; }

  const JsonValue* find(std::string_view key) const;
  std::string as_string(std::string_view def = "") const;
  double as_double(double def = 0.0) const;
  int64_t as_int64(int64_t def = 0) const;
  bool as_bool(bool def = false) const;

  std::string dump() const;
  static JsonValue parse(std::string_view src);
};

inline constexpr std::string_view kImagePlaceholderSentinel = "\x1F<VXD_IMG>\x1F";

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::vector<std::string> images;
};

// Automatic domain router for `MuseGlimmer` (`--reasoning-effort auto`):
// Returns `false` (`to=user` direct output) for strict JSON Schema, raw/code-only/no-preamble format requests,
// and structured enumerations; returns `true` (`to=self` official reasoning) for prose, explanations, and Q&A.
bool should_use_muse_thinking_auto(const std::vector<ChatMessage>& messages,
                                   bool has_json_schema = false);

// Formats multi-turn chat messages according to the target model family (`MuseGlimmer`, `Gemma4`, `Gemma2/3`, `Qwen`, `Llama`, etc.).
// For `MuseGlimmer`, `reasoning_effort` accepts `"auto"`, `"low"` (8), `"medium"` (32), `"high"` (256), `"xhigh"` (512), or `"none"` (direct `to=user`).
std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking = false,
                                 std::string_view reasoning_effort = "");

// Streaming string stop-sequence holdback filter:
// Buffers only the shortest trailing suffix that is a proper prefix of any configured `stop` string,
// flushing safe bytes immediately and returning `true` the instant any stop sequence matches.
class StopSequenceFilter {
 public:
  explicit StopSequenceFilter(std::vector<std::string> stops);

  // Appends `chunk`, writes safe non-matching prefix bytes to `emit_out`, and returns `true` if a stop string matched.
  bool push(std::string_view chunk, std::string& emit_out);

  // Flushes any remaining held-back partial prefix when generation ends naturally without hitting a stop string.
  std::string flush();

  bool hit_stop() const { return hit_; }

 private:
  std::vector<std::string> stops_;
  std::string pending_;
  bool hit_ = false;
};

#if defined(AXD_HAVE_CUDA)

// Expands each single `vision_spec.image_token_id` (`<|patch|>`) placeholder in `raw_prompt_ids` into
// `[image_start_token_id, N_merged x image_token_id, image_end_token_id]` and emits matching `MultimodalEmbedSpan`s.
void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out);

struct ServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  std::string model_id = "gemma-4-31b-fitq";
  int default_spec_window = 16;
  int max_context = 4096;
  float default_relax_r = 0.30f;
  float default_relax_r_prose = 0.10f;
  std::string api_key;
};

class OpenAIServer {
 public:
  OpenAIServer(engine::HybridDenseEngine& target,
               engine::HybridDenseEngine* companion_drafter,
               spec::DFlashDrafter* dflash_drafter,
               const tok::Tokenizer& tokenizer,
               ServerConfig cfg,
               vision::VisionEncoder* vision_encoder = nullptr);
  ~OpenAIServer();

  OpenAIServer(const OpenAIServer&) = delete;
  OpenAIServer& operator=(const OpenAIServer&) = delete;

  // Binds listening TCP socket and serves HTTP/1.1 + SSE requests until `request_stop()` or process termination.
  void serve_forever();
  void request_stop();

 private:
  void handle_client(uintptr_t sock_handle);

  engine::HybridDenseEngine& target_;
  engine::HybridDenseEngine* companion_drafter_ = nullptr;
  spec::DFlashDrafter* dflash_drafter_ = nullptr;
  vision::VisionEncoder* vision_encoder_ = nullptr;
  const tok::Tokenizer& tok_;
  ServerConfig cfg_;

  std::vector<int32_t> extra_eos_ids_;
  std::vector<int32_t> all_end_toks_;
  int32_t thought_end_tok_id_ = -1;    // `<channel|>` (Gemma 4) or `<|eom|>` (Muse Glimmer)
  int32_t content_start_tok_id_ = -1;  // `<|message|>` after `<|eom|>` on Muse Glimmer
  std::shared_ptr<const spec::VocabByteTrie> vocab_trie_;

  std::mutex engine_mu_;
  std::vector<int32_t> cached_kv_tokens_;
  std::vector<uint64_t> cached_img_hashes_;
  std::vector<vision::VisionEncodeResult> cached_img_results_;
  uint64_t req_seq_ = 0;

  std::atomic<bool> stop_requested_{false};
  std::atomic<uintptr_t> listen_sock_{~static_cast<uintptr_t>(0)};
};

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
