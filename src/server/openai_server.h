#pragma once
// Zero-dependency OpenAI-Compatible Local HTTP/1.1 + SSE Inference Server for BlackwellXceed-Dense (`bxd serve`).
//
// Features:
//   - Endpoints:
//       * `GET /`                    : Built-in zero-dependency Dark-Mode Browser Chat Playground (live SSE + telemetry)
//       * `GET|HEAD /health`         : Health & engine status JSON
//       * `GET /v1/models`           : OpenAI-compatible model listing
//       * `GET /v1/models/{id}`      : OpenAI-compatible single model metadata
//       * `POST /v1/chat/completions`: Non-streaming & SSE streaming, Tool Calling (`tools` / `tool_choice`),
//                                      Multi-segment Reasoning separation, Vision (`image_url`), Structured Outputs
//       * `POST /v1/completions`     : Classic OpenAI text completions (non-streaming & SSE streaming)
//       * `OPTIONS *`                : CORS preflight (`204 No Content`)
//   - Multi-Turn Zero-Reprefill KV Prefix Cache Reuse:
//       * Computes Longest-Common-Prefix (`LCP`) against the synchronized target + DFlash KV cache state,
//         safely rewinding/reusing SWA circular ring + global KV slots and reporting `cached_tokens`.
//   - OpenAI Structured Outputs (`response_format`):
//       * Compiles `response_format.json_schema.schema` (or `json_object`) into `axd::spec::JsonSchemaGrammar`
//         for 100% lossless speculative Byte-Trie constrained decoding.
//   - Multi-family Chat Templates (Muse-Glimmer 1.5 with official `<atem:function_calls>` tools & multi-segment
//     `to=self`/`to=commentary`/`to=<tool>`/`to=user`, Gemma 4, Gemma 2/3, Qwen ChatML, Llama 3, Mistral, Phi-3/4,
//     plus universal `<think>...</think>` reasoning & Hermes/Qwen `<tool_call>` tool-calling parser).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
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

struct ToolDef {
  std::string name;
  std::string description;
  JsonValue parameters;         // JSON Schema object for function parameters
  std::string namespace_name;   // Optional namespace grouping
  bool defer_loading = false;
};

enum class ToolChoiceMode : uint8_t {
  Auto = 0,
  None = 1,
  Required = 2,
  Named = 3,
};

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments;  // Compact JSON object string per OpenAI specification
};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::string name;                  // Optional tool/participant name (used by `role: "tool"`)
  std::string tool_call_id;          // Tool call ID correlating `role: "tool"` with prior assistant `tool_calls`
  std::vector<ToolCall> tool_calls;  // Assistant-emitted tool invocations
  std::vector<std::string> images;
};

enum class ChatTemplateStyle : uint8_t {
  Auto = 0,
  MuseGlimmer = 1,
  Gemma4 = 2,
  Gemma23 = 3,
  Llama3 = 4,
  Mistral = 5,
  Phi3 = 6,
  Phi4 = 7,
  ChatML = 8,  // Qwen 2 / 2.5 & generic ChatML (no empty `<think>` prefill)
  Qwen3 = 9,   // Qwen 3 / thinking ChatML (prefills `<think>\n\n</think>\n\n` when `!enable_thinking`)
};

struct ChatFormatOptions {
  bool enable_thinking = false;
  std::string reasoning_effort;       // `"auto"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"none"`
  std::vector<ToolDef> tools;
  ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
  std::string forced_tool_name;       // Used when `tool_choice == ToolChoiceMode::Named`
  bool parallel_tool_calls = true;
  std::string response_schema_json;   // Non-empty for `response_format.type == "json_schema"`
  ChatTemplateStyle template_style = ChatTemplateStyle::Auto;
};

enum class MuseInitialChannel : uint8_t {
  Header = 0,  // Prompt ended with `<|start|>assistant` (model emits ` to=<recipient><|message|>`)
  Self = 1,    // Prompt ended with `<|start|>assistant to=self<|message|>`
  User = 2,    // Prompt ended with `<|start|>assistant to=user<|message|>`
  Tool = 3,    // Prompt ended with `<|start|>assistant to=<tool><|message|>`
};

// Automatic domain router for `MuseGlimmer` (`--reasoning-effort auto`):
// Returns `false` (`to=user` direct output) for strict JSON Schema, raw/code-only/no-preamble format requests,
// and structured enumerations; returns `true` (`to=self` official reasoning) for prose, explanations, and Q&A.
bool should_use_muse_thinking_auto(const std::vector<ChatMessage>& messages,
                                   bool has_json_schema = false);

// Detects the exact chat template dialect from `model::Family`, GGUF `tokenizer.chat_template`, and special tokens
// (e.g. distinguishing Phi-4 `<|im_sep|>` from Phi-3 `<|user|>`, and Qwen2/2.5 ChatML from Qwen3 thinking).
ChatTemplateStyle detect_chat_template_style(model::Family family, const tok::Tokenizer& tok);

// Returns true if `prompt` already contains the chat template's native turn markers.
bool is_prompt_already_wrapped(ChatTemplateStyle style, std::string_view prompt);

// Collects exact vocabulary control/EOS stop token IDs matching `(family, style)`.
std::vector<int32_t> collect_family_extra_eos(model::Family family,
                                              ChatTemplateStyle style,
                                              const tok::Tokenizer& tok);

// Formats multi-turn chat messages according to the target model family (`MuseGlimmer`, `Gemma4`, `Gemma2/3`, `Qwen`, `Llama`, `Phi-3/4`, etc.).
std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 const ChatFormatOptions& opts,
                                 MuseInitialChannel* out_muse_channel = nullptr);

// Convenience overload preserving the 4-argument call signature.
std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking = false,
                                 std::string_view reasoning_effort = "");

// Parses Muse-Glimmer 1.5 `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`
// blocks into OpenAI-compatible `ToolCall` structs with JSON-Schema-aware parameter type coercion.
std::vector<ToolCall> parse_atem_function_calls(std::string_view text,
                                                const std::vector<ToolDef>& tools = {},
                                                std::string_view fallback_tool_name = "");

// Multi-segment streaming parser for Muse-Glimmer 1.5 (`<|start|>`, `<|eom|>`, `<|message|>`).
// Re-arms cleanly on EVERY `<|eom|>` / `<|start|>` segment boundary so multiple `to=self` reasoning blocks
// NEVER leak into `content` and every `to=<tool>` / `<atem:function_calls>` segment is parsed into `ToolCall`s.
struct MuseParsedChunk {
  std::string reasoning_delta;
  std::string content_delta;
  std::vector<ToolCall> tool_calls;
};

class MuseOutputStreamParser {
 public:
  MuseOutputStreamParser(const tok::Tokenizer& tok,
                         int32_t start_tok_id,
                         int32_t eom_tok_id,
                         int32_t msg_tok_id,
                         MuseInitialChannel init_channel,
                         std::string init_tool_name = "",
                         std::vector<ToolDef> tools = {},
                         bool tools_enabled = false,
                         ToolChoiceMode tool_choice = ToolChoiceMode::Auto,
                         std::string forced_tool_name = "",
                         bool parallel_tool_calls = true);

  void push_token(int32_t tok_id, MuseParsedChunk& out);
  void finish(MuseParsedChunk& out);

 private:
  enum class Mode : uint8_t { Header, BodySelf, BodyUser, BodyTool, Discard };

  void flush_segment_body(MuseParsedChunk& out);
  void emit_user_text(std::string_view text, MuseParsedChunk& out, bool final_flush);
  void emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out);
  void apply_header(std::string_view hdr);

  const tok::Tokenizer& tok_;
  tok::StreamDecoder dec_;
  int32_t start_tok_id_ = -1;
  int32_t eom_tok_id_ = -1;
  int32_t msg_tok_id_ = -1;
  std::vector<ToolDef> tools_;
  bool tools_enabled_ = false;
  ToolChoiceMode tool_choice_ = ToolChoiceMode::Auto;
  std::string forced_tool_name_;
  bool parallel_tool_calls_ = true;
  size_t emitted_tool_calls_ = 0;

  Mode mode_ = Mode::Header;
  std::string header_buf_;
  std::string tool_name_;
  std::string tool_body_;
  std::string atem_hold_;
  bool in_inline_atem_ = false;
  bool has_emitted_reasoning_ = false;
  bool reasoning_seg_started_ = false;
  bool has_emitted_content_ = false;
  bool content_seg_started_ = false;
};

// Parses Hermes / Qwen / Llama / Mistral / Phi JSON `<tool_call>` payloads (`{"name": ..., "arguments": ...}`
// or array of tool calls) into OpenAI-compatible `ToolCall` structs.
std::vector<ToolCall> parse_json_tool_calls(std::string_view text);

// Parses a native Gemma 4 `<|tool_call>call:name{k:<|"|>v<|"|>,n:42}<tool_call|>` payload (recursive-descent
// parser converting Gemma 4's unquoted keys and `<|"|>`-delimited strings into strict RFC 8259 JSON `arguments`).
// Falls back to `parse_json_tool_calls` if a fine-tuned Gemma 4 variant emits JSON inside `<|tool_call>`.
// Returns empty vector on malformed or truncated payloads (e.g. hit `max_tokens`).
std::vector<ToolCall> parse_gemma4_tool_calls(std::string_view text);

struct Gemma4ControlTokens {
  int32_t channel_open_id = -1;     // `<|channel>`
  int32_t channel_close_id = -1;    // `<channel|>`
  int32_t tool_call_open_id = -1;   // `<|tool_call>`
  int32_t tool_call_close_id = -1;  // `<tool_call|>`
  int32_t tool_resp_open_id = -1;   // `<|tool_response>`
  int32_t tool_resp_close_id = -1;  // `<tool_response|>`
  int32_t quote_escape_id = -1;     // `<|"|>`
};

// Native streaming output parser for Gemma 4 (`<|channel>thought\n...<channel|>`, `<|tool_call>call:...<tool_call|>`,
// `<|"|>`, and `<|tool_response>...<tool_response|>`).
// Handles BOTH special-token-ID streaming (`push_token`, preventing `skip_special` from dropping `<|"|>` or markers)
// AND raw text streaming (`push_text`) through a unified prefix-holdback state machine with 0% reasoning/tag leak.
class Gemma4OutputStreamParser {
 public:
  Gemma4OutputStreamParser(const tok::Tokenizer* tok,
                           Gemma4ControlTokens ctrl = {},
                           bool parse_channels = true,
                           bool initial_in_thought = false,
                           std::vector<ToolDef> tools = {},
                           bool tools_enabled = false,
                           ToolChoiceMode tool_choice = ToolChoiceMode::Auto,
                           std::string forced_tool_name = "",
                           bool parallel_tool_calls = true);

  void push_token(int32_t tok_id, MuseParsedChunk& out);
  void push_text(std::string_view text, MuseParsedChunk& out);
  void finish(MuseParsedChunk& out);

 private:
  enum class State : uint8_t { Content, ChannelName, Thought, ChannelOther, ToolCall, DiscardToolResp };

  void process(MuseParsedChunk& out, bool final_flush);
  void emit_content(std::string_view s, MuseParsedChunk& out);
  void emit_reasoning(std::string_view s, MuseParsedChunk& out);
  void emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out);

  std::unique_ptr<tok::StreamDecoder> dec_;
  Gemma4ControlTokens ctrl_;
  bool parse_channels_ = true;
  std::vector<ToolDef> tools_;
  bool tools_enabled_ = false;
  ToolChoiceMode tool_choice_ = ToolChoiceMode::Auto;
  std::string forced_tool_name_;
  bool parallel_tool_calls_ = true;
  size_t emitted_tool_calls_ = 0;

  State state_ = State::Content;
  std::string buf_;
  bool trim_leading_content_nl_ = false;
  bool has_emitted_content_ = false;
  bool has_emitted_reasoning_ = false;
  bool reasoning_seg_started_ = false;
};

// Universal streaming output parser for non-Muse Dense models (Qwen 2.5/3, DeepSeek-R1-Distill, Llama 3/4,
// Mistral/Devstral/Codestral, Phi-3/4, Gemma 2/3/4, GenericDense):
//   - Separates `<think>...</think>` and `<thought>...</thought>` into `reasoning_delta` with exact partial-tag
//     prefix holdback (zero raw tag leaks across arbitrary token/byte chunk boundaries).
//   - Parses `<tool_call>...</tool_call>` blocks into OpenAI `tool_calls` with `tool_choice` and
//     `parallel_tool_calls` enforcement (discarding incomplete/truncated calls on max_tokens).
class TagOutputStreamParser {
 public:
  TagOutputStreamParser(bool parse_think_tags = true,
                        bool initial_in_think = false,
                        std::vector<ToolDef> tools = {},
                        bool tools_enabled = false,
                        ToolChoiceMode tool_choice = ToolChoiceMode::Auto,
                        std::string forced_tool_name = "",
                        bool parallel_tool_calls = true);

  void push_text(std::string_view text, MuseParsedChunk& out);
  void finish(MuseParsedChunk& out);

 private:
  enum class State : uint8_t { Content, Think, ToolCall };

  void process(MuseParsedChunk& out, bool final_flush);
  void emit_content(std::string_view s, MuseParsedChunk& out);
  void emit_reasoning(std::string_view s, MuseParsedChunk& out);
  void emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out);

  bool parse_think_tags_ = true;
  std::vector<ToolDef> tools_;
  bool tools_enabled_ = false;
  ToolChoiceMode tool_choice_ = ToolChoiceMode::Auto;
  std::string forced_tool_name_;
  bool parallel_tool_calls_ = true;
  size_t emitted_tool_calls_ = 0;

  State state_ = State::Content;
  std::string think_close_tag_ = "</think>";
  std::string buf_;
  bool trim_leading_content_nl_ = false;
  bool has_emitted_content_ = false;
  bool has_emitted_reasoning_ = false;
  bool reasoning_seg_started_ = false;
};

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

// Resolves default `max_tokens` for OpenAI endpoints & Playground (`4096`, overridable via `BXD_DEFAULT_MAX_TOKENS`).
int resolve_default_max_tokens();

// Model catalog metadata shared by `/v1/models`, `/props`, Ollama `/api/tags|ps|show`, and Router Mode.
struct ModelCatalogInfo {
  std::string id;
  std::string family;
  std::string quant;
  uint64_t size_bytes = 0;
  int context_length = 4096;
  bool loaded = false;
  bool has_vision = false;
  bool has_tools = true;
  bool has_thinking = true;
  bool has_drafter = false;
  uint64_t vram_bytes = 0;
};

class ResponseStateStore;
struct CanonicalChatInput;
struct CanonicalChatOutcome;

#if defined(AXD_HAVE_CUDA)

// Expands each single `vision_spec.image_token_id` (`<|patch|>`) placeholder in `raw_prompt_ids` into
// `[image_start_token_id, N_merged x image_token_id, image_end_token_id]` and emits matching `MultimodalEmbedSpan`s.
void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out);

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<std::shared_ptr<const vision::VisionEncodeResult>>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out);

struct ServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  std::string model_id = "blackwellxceed-dense";
  int default_spec_window = 16;
  int max_context = 4096;
  int max_parallel_slots = 0;          // 0 = auto `target.max_slots()` (`1..128` variable/unlockable continuous batching)
  int prefill_chunk_tokens = 512;      // Chunked prefill interleave quantum (`--prefill-chunk`)
  float default_relax_r = 0.0f;        // Default 100% strict lossless serving
  float default_relax_r_prose = 0.0f;  // Default 100% strict lossless serving
  std::string api_key;
  std::string cors_origin = "*";       // Configurable `Access-Control-Allow-Origin` (`--cors-origin`)
  bool allow_local_images = false;     // Security default: disable server-side local file reads unless opted in
  bool allow_remote_images = false;    // Security default: disable server-side remote HTTP(S) fetches unless opted in
  bool router_mode = false;            // True when serving a multi-model catalog with on-demand load/unload
  int models_max = 1;                  // Max concurrently resident models in Router Mode (currently 1)
};

// Runtime bundle installed into `OpenAIServer` (either non-owning pointers from the classic constructor
// or owning `owner_keepalive` from async startup / Router Mode dynamic loader).
struct LoadedModelRuntime {
  std::string model_id;
  std::string family_name;
  std::string quant_name;
  int max_context = 4096;
  int default_spec_window = 0;  // 0 = inherit ServerConfig::default_spec_window (e.g. 32 on DGX Spark)
  uint64_t size_bytes = 0;
  uint64_t vram_bytes = 0;
  int64_t loaded_unix = 0;
  std::shared_ptr<void> owner_keepalive;
  engine::HybridDenseEngine* target = nullptr;
  engine::HybridDenseEngine* companion_drafter = nullptr;
  spec::DFlashDrafter* dflash_drafter = nullptr;
  vision::VisionEncoder* vision_encoder = nullptr;
  const tok::Tokenizer* tokenizer = nullptr;
};

using RouterModelLoader = std::function<LoadedModelRuntime(const std::string& model_id)>;

class OpenAIServer {
 public:
  // Classic synchronous constructor (100% backwards-compatible: model is already loaded).
  OpenAIServer(engine::HybridDenseEngine& target,
               engine::HybridDenseEngine* companion_drafter,
               spec::DFlashDrafter* dflash_drafter,
               const tok::Tokenizer& tokenizer,
               ServerConfig cfg,
               vision::VisionEncoder* vision_encoder = nullptr);

  // Async-loading / Router Mode constructor: allows binding the HTTP socket BEFORE weights finish loading
  // (so `/health` immediately serves `503 {"status":"loading"}`) and hot-swapping models on demand.
  explicit OpenAIServer(ServerConfig cfg);
  ~OpenAIServer();

  OpenAIServer(const OpenAIServer&) = delete;
  OpenAIServer& operator=(const OpenAIServer&) = delete;

  // Sets the discoverable model catalog (Router Mode / `/v1/models` / Ollama `/api/tags`).
  void set_model_catalog(std::vector<ModelCatalogInfo> catalog);

  // Registers the dynamic model loader callback used by Router Mode (`POST /v1/models/load` & auto-swap).
  void set_model_loader(RouterModelLoader loader);

  // Updates early startup loading status (`/health` returns `503 {"status":"loading"}` while `loading == true`).
  void set_loading_state(bool loading, std::string pending_model = "", std::string load_error = "");

  // Runs initial startup loading serialized under `swap_mu_` so Router Mode requests cannot overlap startup GPU load.
  bool load_initial_runtime(const std::string& model_id,
                            std::function<LoadedModelRuntime()> loader,
                            std::string& err_out);

  // Installs a newly loaded model runtime atomically (drains active requests & frees any previous runtime first).
  void install_runtime(LoadedModelRuntime rt);

  // Drains active requests and unloads the currently resident GPU model runtime.
  void unload_runtime();

  // Optionally binds the TCP listening socket early before calling `serve_forever()` on another or the same thread.
  void bind_listening_socket();

  // Binds listening TCP socket (if not already bound) and serves HTTP/1.1 + SSE requests until `request_stop()`.
  void serve_forever();
  void request_stop();

 private:
  struct ActiveRuntime;
  struct EmbeddingWorkItem;
  struct PreparedCanonicalPrompt;
  enum class CanonicalWire : uint8_t { Anthropic, Responses, OllamaChat, OllamaGenerate };

  void handle_client(uintptr_t sock_handle);
  bool ensure_model_for_request(uintptr_t sock_handle,
                                std::string_view requested_model,
                                bool keep_alive,
                                std::shared_lock<std::shared_mutex>& out_lock,
                                ActiveRuntime*& out_rt);
  bool ensure_model_loaded_locked_swap(const std::string& model_id, std::string& err_out);
  std::string resolve_catalog_model_id_unlocked(std::string_view requested) const;
  std::vector<ModelCatalogInfo> snapshot_catalog_unlocked() const;
  bool prepare_canonical_prompt(ActiveRuntime& rt,
                                const CanonicalChatInput& cin,
                                PreparedCanonicalPrompt& out,
                                std::string& err_out);

  bool run_canonical_chat(ActiveRuntime& rt,
                          uintptr_t sock_handle,
                          const CanonicalChatInput& cin,
                          CanonicalWire wire,
                          bool keep_alive,
                          CanonicalChatOutcome* out_outcome = nullptr);

  bool handle_chat_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_text_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_embeddings(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_tokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_detokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_slots(uintptr_t sock_handle, bool head_only, bool keep_alive);
  bool handle_metrics(uintptr_t sock_handle, bool head_only, bool keep_alive);
  bool handle_props(uintptr_t sock_handle, bool head_only, bool keep_alive);
  bool handle_anthropic_messages(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_anthropic_count_tokens(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_openai_responses_post(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_openai_responses_get(uintptr_t sock_handle, std::string_view resp_id, bool keep_alive);
  bool handle_openai_responses_delete(uintptr_t sock_handle, std::string_view resp_id, bool keep_alive);
  bool handle_ollama_tags(uintptr_t sock_handle, bool keep_alive);
  bool handle_ollama_ps(uintptr_t sock_handle, bool keep_alive);
  bool handle_ollama_show(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_ollama_chat(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_ollama_generate(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_router_load(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_router_unload(uintptr_t sock_handle, bool keep_alive);

  ServerConfig cfg_;
  int64_t server_start_unix_ = 0;

  mutable std::shared_mutex runtime_mu_;
  std::mutex swap_mu_;
  std::unique_ptr<ActiveRuntime> active_;
  std::vector<ModelCatalogInfo> catalog_;
  RouterModelLoader router_loader_;
  std::atomic<bool> loading_{false};
  std::string loading_model_;
  std::string load_error_;

  std::unique_ptr<ResponseStateStore> response_store_;
  std::atomic<uint64_t> req_seq_{0};

  std::atomic<bool> stop_requested_{false};
  std::atomic<uintptr_t> listen_sock_{~static_cast<uintptr_t>(0)};
  std::atomic<int> active_clients_{0};
  std::mutex clients_mu_;
  std::condition_variable clients_cv_;
};

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
