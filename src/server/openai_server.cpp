#include "server/openai_server.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <thread>

#include "core/error.h"
#include "core/json.h"

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace axd::server {

namespace {

void append_utf8_cp(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

class JsonDomParser {
 public:
  explicit JsonDomParser(std::string_view s) : s_(s) {}

  JsonValue parse_root() {
    skip_ws();
    if (pos_ >= s_.size()) throw std::runtime_error("Empty JSON payload");
    JsonValue v = parse_value(0);
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::runtime_error("Trailing characters after JSON root at byte " + std::to_string(pos_));
    }
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
    return s_[pos_];
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\uXXXX escape in JSON");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + (c - 'a'));
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + (c - 'A'));
      else throw std::runtime_error("Invalid hex digit in \\uXXXX escape");
    }
    return v;
  }

  std::string parse_string_raw() {
    if (peek() != '"') throw std::runtime_error("Expected '\"' at byte " + std::to_string(pos_));
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (static_cast<uint8_t>(c) < 0x20u) {
        throw std::runtime_error("Unescaped control character in JSON string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape sequence in JSON string");
      const char esc = s_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 6 <= s_.size() &&
              s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
            pos_ += 2;
            const uint32_t lo = parse_hex4();
            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
            }
          }
          append_utf8_cp(out, cp);
          break;
        }
        default:
          throw std::runtime_error("Invalid JSON string escape");
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JsonValue parse_number() {
    const size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      throw std::runtime_error("Invalid JSON number at byte " + std::to_string(start));
    }
    if (s_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid fractional number at byte " + std::to_string(start));
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid exponent in JSON number at byte " + std::to_string(start));
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    const std::string tok(s_.substr(start, pos_ - start));
    JsonValue v;
    v.kind = JsonValue::Kind::Number;
    v.num = std::strtod(tok.c_str(), nullptr);
    if (!is_float) {
      char* endp = nullptr;
      const long long iv = std::strtoll(tok.c_str(), &endp, 10);
      if (endp && *endp == '\0') {
        v.is_int = true;
        v.i64 = static_cast<int64_t>(iv);
      }
    }
    return v;
  }

  JsonValue parse_value(int depth) {
    if (depth > 128) throw std::runtime_error("JSON nesting depth exceeds 128");
    skip_ws();
    const char c = peek();
    if (c == '"') {
      JsonValue v;
      v.kind = JsonValue::Kind::String;
      v.str = parse_string_raw();
      return v;
    }
    if (c == '{') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::Kind::Object;
      skip_ws();
      if (peek() == '}') {
        ++pos_;
        return v;
      }
      while (true) {
        skip_ws();
        std::string k = parse_string_raw();
        skip_ws();
        if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
        ++pos_;
        JsonValue val = parse_value(depth + 1);
        v.obj.emplace_back(std::move(k), std::move(val));
        skip_ws();
        const char sep = peek();
        if (sep == '}') {
          ++pos_;
          break;
        }
        if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        ++pos_;
      }
      return v;
    }
    if (c == '[') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::Kind::Array;
      skip_ws();
      if (peek() == ']') {
        ++pos_;
        return v;
      }
      while (true) {
        v.arr.push_back(parse_value(depth + 1));
        skip_ws();
        const char sep = peek();
        if (sep == ']') {
          ++pos_;
          break;
        }
        if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        ++pos_;
      }
      return v;
    }
    if (c == 't') {
      if (s_.substr(pos_, 4) != "true") throw std::runtime_error("Invalid token (expected true)");
      pos_ += 4;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = true;
      return v;
    }
    if (c == 'f') {
      if (s_.substr(pos_, 5) != "false") throw std::runtime_error("Invalid token (expected false)");
      pos_ += 5;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = false;
      return v;
    }
    if (c == 'n') {
      if (s_.substr(pos_, 4) != "null") throw std::runtime_error("Invalid token (expected null)");
      pos_ += 4;
      return JsonValue{};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    throw std::runtime_error("Unexpected character in JSON at byte " + std::to_string(pos_));
  }

  std::string_view s_;
  size_t pos_ = 0;
};

void dump_json_impl(const JsonValue& v, std::string& out) {
  switch (v.kind) {
    case JsonValue::Kind::Null:
      out += "null";
      break;
    case JsonValue::Kind::Bool:
      out += (v.b ? "true" : "false");
      break;
    case JsonValue::Kind::Number: {
      char buf[64];
      if (v.is_int) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.i64));
      } else if (std::isfinite(v.num)) {
        std::snprintf(buf, sizeof(buf), "%.15g", v.num);
      } else {
        std::snprintf(buf, sizeof(buf), "null");
      }
      out += buf;
      break;
    }
    case JsonValue::Kind::String:
      out.push_back('"');
      out += vx::json_escape(v.str);
      out.push_back('"');
      break;
    case JsonValue::Kind::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        dump_json_impl(v.arr[i], out);
      }
      out.push_back(']');
      break;
    case JsonValue::Kind::Object:
      out.push_back('{');
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('"');
        out += vx::json_escape(v.obj[i].first);
        out += "\":";
        dump_json_impl(v.obj[i].second, out);
      }
      out.push_back('}');
      break;
  }
}

}  // namespace

const JsonValue* JsonValue::find(std::string_view key) const {
  if (kind != Kind::Object) return nullptr;
  for (const auto& kv : obj) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

std::string JsonValue::as_string(std::string_view def) const {
  return (kind == Kind::String) ? str : std::string(def);
}

double JsonValue::as_double(double def) const {
  if (kind == Kind::Number) return is_int ? static_cast<double>(i64) : num;
  return def;
}

int64_t JsonValue::as_int64(int64_t def) const {
  if (kind == Kind::Number) return is_int ? i64 : static_cast<int64_t>(num);
  return def;
}

bool JsonValue::as_bool(bool def) const {
  return (kind == Kind::Bool) ? b : def;
}

std::string JsonValue::dump() const {
  std::string out;
  dump_json_impl(*this, out);
  return out;
}

JsonValue JsonValue::parse(std::string_view src) {
  return JsonDomParser(src).parse_root();
}

std::string escape_muse_text(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  const size_t slen = kImagePlaceholderSentinel.size();
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + slen <= s.size() && s.substr(i, slen) == kImagePlaceholderSentinel) {
      out += "<|patch|>";
      i += slen - 1;
    } else if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '|') {
      out += "< |";
      ++i;
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

bool should_use_muse_thinking_auto(const std::vector<ChatMessage>& messages,
                                   bool has_json_schema) {
  if (has_json_schema) return false;
  std::string last_user;
  for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
    if (it->role == "user") {
      last_user = it->content;
      break;
    }
  }
  if (last_user.empty()) return true;

  std::string low;
  low.reserve(last_user.size());
  for (unsigned char c : last_user) {
    low.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
  }

  auto has = [&](std::string_view pat) -> bool {
    return low.find(pat) != std::string::npos;
  };

  // Direct raw/structured/code-only/no-preamble requests perform much faster (`+20% to +50%`) and cleaner in `to=user`.
  static constexpr std::string_view kDirectCues[] = {
      "output only", "emit only", "return only", "print only", "only the numbers",
      "only python", "only code", "only json", "only a json", "json only",
      "no other text", "no markdown", "no explanation", "without explanation",
      "no comments", "csv only", "yaml only", "sql only", "count from ",
      "def ", "class ", "#include", "```",
      // Korean direct raw/code/structured/JSON output cues (UTF-8)
      "\xeb\xa7\x8c \xec\xb6\x9c\xeb\xa0\xa5",                         // 만 출력
      "\xeb\xa7\x8c \xec\x9e\x91\xec\x84\xb1",                         // 만 작성
      "\xeb\xa7\x8c \xeb\xb0\x98\xed\x99\x98",                         // 만 반환
      "\xec\xbd\x94\xeb\x93\x9c\xeb\xa7\x8c",                          // 코드만
      "\xec\x88\xab\xec\x9e\x90\xeb\xa7\x8c",                          // 숫자만
      "\xeb\xb0\xb0\xec\x97\xb4\xeb\xa7\x8c",                          // 배열만
      "\xec\x84\xa4\xeb\xaa\x85 \xec\x97\x86\xec\x9d\xb4",             // 설명 없이
      "\xec\x84\xa4\xeb\xaa\x85\xec\x97\x86\xec\x9d\xb4",              // 설명없이
      "\xeb\xa7\x88\xed\x81\xac\xeb\x8b\xa4\xec\x9a\xb4 \xec\xbd\x94\xeb\x93\x9c \xeb\xb8\x94\xeb\xa1\x9d \xec\x97\x86\xec\x9d\xb4",  // 마크다운 코드 블록 없이
      "\xec\xa0\x88\xeb\x8c\x80 \xec\x93\xb0\xec\xa7\x80",             // 절대 쓰지
  };
  for (std::string_view cue : kDirectCues) {
    if (has(cue)) return false;
  }
  // Korean numeric enumeration ("1부터 200까지")
  if (has("\xeb\xb6\x80\xed\x84\xb0 ") && has("\xea\xb9\x8c\xec\xa7\x80")) {
    return false;
  }
  return true;
}

std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking,
                                 std::string_view reasoning_effort) {
  std::string out;
  if (family == model::Family::MuseGlimmer) {
    size_t idx = 0;
    std::string sys_instructions;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
      sys_instructions = escape_muse_text(messages[0].content);
      idx = 1;
    }
    const char* strength = "8";
    if (reasoning_effort == "xhigh") strength = "512";
    else if (reasoning_effort == "high") strength = "256";
    else if (reasoning_effort == "medium") strength = "32";
    else if (reasoning_effort == "low") strength = "8";
    else if (reasoning_effort == "none" || reasoning_effort == "off") {
      strength = "8";
      enable_thinking = false;
    } else if (enable_thinking) {
      strength = "8";
    }
    out += "<|start|>system<|message|>"
           "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
           "Knowledge cutoff: 2026-02-28.";
    if (!sys_instructions.empty()) {
      out += "\n\n";
      out += sys_instructions;
    }
    out += "\n\nReasoning strength: ";
    out += strength;
    out += ".";
    out += "\n\nUse the appropriate recipient for each message:\n\n"
           "- \"self\": private reasoning and tool planning.\n"
           "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
           "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
           "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";

    for (; idx < messages.size(); ++idx) {
      const auto& m = messages[idx];
      if (m.role == "system" || m.role == "developer") {
        out += "<|start|>" + m.role + "<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      } else if (m.role == "assistant" || m.role == "model") {
        if (!m.reasoning_content.empty()) {
          out += "<|start|>assistant to=self<|message|>" + escape_muse_text(m.reasoning_content) + "<|eom|>";
        }
        out += "<|start|>assistant to=user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      } else {
        out += "<|start|>user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      }
    }
    out += enable_thinking ? "<|start|>assistant to=self<|message|>"
                           : "<|start|>assistant to=user<|message|>";
    return out;
  }

  if (family == model::Family::Gemma4) {
    for (const auto& m : messages) {
      if (m.role == "system" || m.role == "developer") {
        out += "<|turn>system\n";
        out += m.content;
        out += "<turn|>\n";
      } else if (m.role == "assistant" || m.role == "model") {
        // Preserve `<|channel>thought\n{reasoning}<channel|>` prefix so multi-turn KV cache token IDs
        // align 100% identically with the tokens generated and committed on previous turns!
        out += "<|turn>model\n<|channel>thought\n";
        out += m.reasoning_content;
        out += "<channel|>";
        out += m.content;
        out += "<turn|>\n";
      } else {
        out += "<|turn>user\n";
        out += m.content;
        out += "<turn|>\n";
      }
    }
    out += enable_thinking ? "<|turn>model\n<|channel>thought\n"
                           : "<|turn>model\n<|channel>thought\n<channel|>";
    return out;
  }

  if (family == model::Family::Gemma2 || family == model::Family::Gemma3) {
    std::string pending_sys;
    for (const auto& m : messages) {
      if (m.role == "system" || m.role == "developer") {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += "<start_of_turn>model\n";
        out += m.content;
        out += "<end_of_turn>\n";
      } else {
        out += "<start_of_turn>user\n";
        if (!pending_sys.empty()) {
          out += pending_sys;
          out += "\n\n";
          pending_sys.clear();
        }
        out += m.content;
        out += "<end_of_turn>\n";
      }
    }
    if (!pending_sys.empty()) {
      out += "<start_of_turn>user\n" + pending_sys + "<end_of_turn>\n";
    }
    out += "<start_of_turn>model\n";
    return out;
  }

  if (family == model::Family::Llama) {
    for (const auto& m : messages) {
      const std::string role = (m.role == "developer") ? "system" : m.role;
      out += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
    }
    out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return out;
  }

  // Qwen / Mistral / Generic ChatML:
  for (const auto& m : messages) {
    const std::string role = (m.role == "developer") ? "system" : m.role;
    out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
  }
  out += "<|im_start|>assistant\n";
  return out;
}

StopSequenceFilter::StopSequenceFilter(std::vector<std::string> stops) {
  for (auto& s : stops) {
    if (!s.empty()) stops_.push_back(std::move(s));
  }
}

bool StopSequenceFilter::push(std::string_view chunk, std::string& emit_out) {
  emit_out.clear();
  if (hit_) return true;
  if (stops_.empty()) {
    emit_out.assign(chunk);
    return false;
  }
  pending_.append(chunk);

  size_t best_pos = std::string::npos;
  for (const auto& st : stops_) {
    const size_t p = pending_.find(st);
    if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
      best_pos = p;
    }
  }
  if (best_pos != std::string::npos) {
    emit_out = pending_.substr(0, best_pos);
    pending_.clear();
    hit_ = true;
    return true;
  }

  size_t max_hold = 0;
  for (const auto& st : stops_) {
    const size_t lim = std::min(pending_.size(), st.size() - 1);
    for (size_t h = lim; h > max_hold; --h) {
      if (std::memcmp(pending_.data() + (pending_.size() - h), st.data(), h) == 0) {
        max_hold = h;
        break;
      }
    }
  }

  const size_t safe_len = pending_.size() - max_hold;
  if (safe_len > 0) {
    emit_out = pending_.substr(0, safe_len);
    pending_.erase(0, safe_len);
  }
  return false;
}

std::string StopSequenceFilter::flush() {
  if (hit_) return {};
  std::string out = std::move(pending_);
  pending_.clear();
  return out;
}

#if defined(AXD_HAVE_CUDA)

namespace {

#if defined(_WIN32)
using NativeSock = SOCKET;
constexpr NativeSock kInvalidSock = INVALID_SOCKET;
void close_native_sock(NativeSock s) {
  if (s != kInvalidSock) ::closesocket(s);
}
struct WsaGuard {
  WsaGuard() {
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
      vx::fail("WSAStartup(2.2) failed");
    }
  }
  ~WsaGuard() { ::WSACleanup(); }
};
void ensure_sockets_init() {
  static WsaGuard guard;
  (void)guard;
}
#else
using NativeSock = int;
constexpr NativeSock kInvalidSock = -1;
void close_native_sock(NativeSock s) {
  if (s >= 0) ::close(s);
}
void ensure_sockets_init() {}
#endif

bool send_all(NativeSock s, std::string_view data) {
  size_t off = 0;
  while (off < data.size()) {
    const size_t rem = data.size() - off;
#if defined(_WIN32)
    const int chunk = static_cast<int>(std::min<size_t>(rem, 1u << 20));
    const int n = ::send(s, data.data() + off, chunk, 0);
#elif defined(MSG_NOSIGNAL)
    const ssize_t n = ::send(s, data.data() + off, rem, MSG_NOSIGNAL);
#else
    const ssize_t n = ::send(s, data.data() + off, rem, 0);
#endif
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string_view trim_sv(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;

  std::string header(std::string_view key_lower) const {
    for (const auto& kv : headers) {
      if (kv.first == key_lower) return kv.second;
    }
    return {};
  }
};

bool read_http_request(NativeSock s, HttpRequest& req) {
  std::string raw;
  raw.reserve(4096);
  char buf[8192];
  size_t hdr_end = std::string::npos;

  while (hdr_end == std::string::npos) {
    if (raw.size() > 65536) return false;
#if defined(_WIN32)
    const int n = ::recv(s, buf, sizeof(buf), 0);
#else
    const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0) return false;
    raw.append(buf, static_cast<size_t>(n));
    hdr_end = raw.find("\r\n\r\n");
  }

  const std::string_view hdr_block(raw.data(), hdr_end);
  const size_t line0_end = hdr_block.find("\r\n");
  const std::string_view req_line = (line0_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line0_end);
  const size_t sp1 = req_line.find(' ');
  if (sp1 == std::string::npos) return false;
  const size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string::npos) return false;

  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target_uri = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const size_t qpos = target_uri.find('?');
  if (qpos != std::string::npos) target_uri = target_uri.substr(0, qpos);
  req.path = std::string(target_uri);

  size_t cur = (line0_end == std::string::npos) ? hdr_block.size() : (line0_end + 2);
  while (cur < hdr_block.size()) {
    const size_t nl = hdr_block.find("\r\n", cur);
    const std::string_view line = (nl == std::string::npos) ? hdr_block.substr(cur) : hdr_block.substr(cur, nl - cur);
    const size_t colon = line.find(':');
    if (colon != std::string::npos) {
      req.headers.emplace_back(ascii_lower(trim_sv(line.substr(0, colon))),
                               std::string(trim_sv(line.substr(colon + 1))));
    }
    if (nl == std::string::npos) break;
    cur = nl + 2;
  }

  const size_t body_start = hdr_end + 4;
  std::string rem_buf = raw.substr(body_start);
  const std::string te = ascii_lower(req.header("transfer-encoding"));

  if (te.find("chunked") != std::string::npos) {
    size_t p = 0;
    auto ensure_bytes = [&](size_t need_more_until) -> bool {
      while (rem_buf.size() < need_more_until) {
        if (rem_buf.size() > (64u << 20)) return false;
#if defined(_WIN32)
        const int n = ::recv(s, buf, sizeof(buf), 0);
#else
        const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        rem_buf.append(buf, static_cast<size_t>(n));
      }
      return true;
    };
    while (true) {
      size_t crlf = rem_buf.find("\r\n", p);
      while (crlf == std::string::npos) {
        if (!ensure_bytes(rem_buf.size() + 1)) return false;
        crlf = rem_buf.find("\r\n", p);
      }
      const std::string hex_str(trim_sv(std::string_view(rem_buf).substr(p, crlf - p)));
      char* endp = nullptr;
      const unsigned long chunk_sz = std::strtoul(hex_str.c_str(), &endp, 16);
      if (endp == hex_str.c_str() || chunk_sz > (64u << 20)) return false;
      p = crlf + 2;
      if (!ensure_bytes(p + chunk_sz + 2)) return false;
      if (chunk_sz == 0) break;
      req.body.append(rem_buf.data() + p, chunk_sz);
      if (req.body.size() > (64u << 20)) return false;
      p += chunk_sz + 2;
    }
    return true;
  }

  const std::string cl_str = req.header("content-length");
  if (!cl_str.empty()) {
    const long long cl = std::atoll(cl_str.c_str());
    if (cl < 0 || cl > (64ll << 20)) return false;
    const size_t target_len = static_cast<size_t>(cl);
    while (rem_buf.size() < target_len) {
#if defined(_WIN32)
      const int n = ::recv(s, buf, sizeof(buf), 0);
#else
      const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
      if (n <= 0) return false;
      rem_buf.append(buf, static_cast<size_t>(n));
    }
    req.body = rem_buf.substr(0, target_len);
  }
  return true;
}

void send_http_response(NativeSock s,
                        int status_code,
                        std::string_view status_text,
                        std::string_view content_type,
                        std::string_view body) {
  std::string hdr;
  hdr.reserve(320 + body.size());
  hdr += "HTTP/1.1 " + std::to_string(status_code) + " " + std::string(status_text) + "\r\n";
  hdr += "Content-Type: " + std::string(content_type) + "\r\n";
  hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  hdr += "Connection: close\r\n";
  hdr += "Access-Control-Allow-Origin: *\r\n";
  hdr += "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
  hdr += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n";
  hdr.append(body);
  (void)send_all(s, hdr);
}

void send_json_error(NativeSock s, int status_code, std::string_view status_text, std::string_view message) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("error").begin_object();
  jw.key("message").value(message);
  jw.key("type").value(status_code >= 500 ? "server_error" : "invalid_request_error");
  jw.key("code").value(status_code);
  jw.end_object();
  jw.end_object();
  send_http_response(s, status_code, status_text, "application/json; charset=utf-8", jw.str());
}

void write_usage_and_telemetry(vx::JsonWriter& jw,
                               int prompt_tokens,
                               int completion_tokens,
                               const spec::SpecResult& res) {
  jw.key("usage").begin_object();
  jw.key("prompt_tokens").value(prompt_tokens);
  jw.key("completion_tokens").value(completion_tokens);
  jw.key("total_tokens").value(prompt_tokens + completion_tokens);
  jw.key("prompt_tokens_details").begin_object();
  jw.key("cached_tokens").value(res.reused_prefix_tokens);
  jw.end_object();
  jw.end_object();

  jw.key("timings").begin_object();
  jw.key("cache_n").value(res.reused_prefix_tokens);
  jw.key("prompt_n").value(res.prefilled_tokens);
  jw.key("prompt_ms").value(res.prefill_ms);
  jw.key("predicted_n").value(completion_tokens);
  jw.key("predicted_ms").value(res.gen_ms);
  jw.key("predicted_per_second").value(res.tok_per_sec());
  jw.end_object();

  jw.key("meta_info").begin_object();
  jw.key("reused_prefix_tokens").value(res.reused_prefix_tokens);
  jw.key("prefilled_tokens").value(res.prefilled_tokens);
  jw.key("prefill_ms").value(res.prefill_ms);
  jw.key("decode_ms").value(res.gen_ms);
  jw.key("draft_ms").value(res.draft_ms);
  jw.key("decode_tok_per_s").value(res.tok_per_sec());
  jw.key("spec_verify_ct").value(res.rounds);
  jw.key("spec_accept_length").value(res.mean_tau());
  jw.end_object();
}

// Split into <8 KB chunks to stay well under MSVC C2026 (16,380-byte literal token limit).
const std::string& playground_html() {
  static const std::string html = []() {
    static constexpr std::string_view kPart1 = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>VoltaXceed-Dense (vxd serve)</title>
<style>
:root{--bg:#0b0f17;--panel:#131a27;--border:#233047;--txt:#e6edf7;--muted:#8b9bb4;--acc:#38bdf8;--ok:#22c55e;--code:#090d14;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;display:flex;flex-direction:column;height:100vh}
header{padding:12px 20px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.brand{font-weight:700;font-size:15px;display:flex;align-items:center;gap:10px}
.badge{font-size:12px;padding:2px 9px;border-radius:999px;background:#17253a;border:1px solid var(--border);color:var(--acc);font-family:ui-monospace,Consolas,monospace}
.badge.ok{color:var(--ok);border-color:#1e4d32;background:#0f291c}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
select,input[type=number]{background:#0d131f;color:var(--txt);border:1px solid var(--border);border-radius:6px;padding:4px 8px;font-size:12px}
button{background:#1d4ed8;color:#fff;border:none;border-radius:7px;padding:7px 14px;font-weight:600;cursor:pointer;font-size:13px}
button.sec{background:#1e293b;color:var(--txt);border:1px solid var(--border)}
button:disabled{opacity:.5;cursor:not-allowed}
#chat{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:14px;max-width:960px;width:100%;margin:0 auto}
.msg{padding:12px 16px;border-radius:12px;border:1px solid var(--border);background:var(--panel);white-space:pre-wrap;word-break:break-word}
.msg.user{align-self:flex-end;background:#172554;border-color:#1e3a8a;max-width:82%}
.msg.assistant{align-self:flex-start;width:100%}
.thought{font-size:12px;color:var(--muted);border-left:2px solid var(--border);padding-left:10px;margin-bottom:8px}
.meta{margin-top:8px;padding-top:7px;border-top:1px dashed var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace;display:flex;gap:14px;flex-wrap:wrap}
.meta .hit{color:var(--ok);font-weight:600}
footer{background:var(--panel);border-top:1px solid var(--border);padding:12px 20px}
.composer{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:8px}
.row{display:flex;gap:10px}
textarea{flex:1;background:#0d131f;color:var(--txt);border:1px solid var(--border);border-radius:8px;padding:10px 12px;font:inherit;resize:vertical;min-height:52px;max-height:180px}
details{font-size:12px;color:var(--muted)}
details textarea{width:100%;min-height:64px;font-family:ui-monospace,Consolas,monospace;font-size:12px;margin-top:6px}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>VoltaXceed-Dense</span>
    <span class="badge" id="modelBadge">connecting...</span>
    <span class="badge ok">sm_70 / sm_86 FITQ-128 + DFlash-2</span>
  </div>
  <div class="controls">
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.0" style="width:58px"/></label>
    <label>MaxTok <input id="maxTok" type="number" step="64" min="16" max="4096" value="512" style="width:70px"/></label>
    <label><input id="think" type="checkbox"/> Thinking</label>
    <button class="sec" id="clearBtn">New Chat</button>
  </div>
</header>
<main id="chat"></main>
<footer>
  <div class="composer">
    <details>
      <summary>Optional JSON Schema (Structured Outputs / Grammar-Guided)</summary>
      <textarea id="schemaBox" placeholder='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}'></textarea>
    </details>
    <div class="row">
      <input id="imgFile" type="file" accept="image/*" style="max-width:170px;align-self:center;color:var(--muted);font-size:11px"/>
      <textarea id="promptBox" placeholder="Send a message... (Enter to send, Shift+Enter for newline)"></textarea>
      <button id="sendBtn">Send</button>
    </div>
  </div>
</footer>
)HTML";

    static constexpr std::string_view kPart2 = R"HTML(<script>
let history = [];
let modelId = "default";
const chatEl = document.getElementById("chat");
const promptEl = document.getElementById("promptBox");
const sendBtn = document.getElementById("sendBtn");

fetch("/v1/models").then(r=>r.json()).then(d=>{
  if(d.data && d.data.length){ modelId = d.data[0].id; document.getElementById("modelBadge").textContent = modelId; }
}).catch(()=>{ document.getElementById("modelBadge").textContent = "offline"; });

function addMsg(role, text){
  const d = document.createElement("div");
  d.className = "msg " + role;
  const body = document.createElement("div");
  body.textContent = text;
  d.appendChild(body);
  chatEl.appendChild(d);
  chatEl.scrollTop = chatEl.scrollHeight;
  return {wrap: d, body};
}

document.getElementById("clearBtn").onclick = () => { history = []; chatEl.innerHTML = ""; };
promptEl.addEventListener("keydown", e => {
  if(e.key === "Enter" && !e.shiftKey){ e.preventDefault(); sendBtn.click(); }
});

sendBtn.onclick = async () => {
  const text = promptEl.value.trim();
  const imgInput = document.getElementById("imgFile");
  const imgFile = imgInput && imgInput.files && imgInput.files[0] ? imgInput.files[0] : null;
  if((!text && !imgFile) || sendBtn.disabled) return;
  promptEl.value = "";
  if(imgInput) imgInput.value = "";
  sendBtn.disabled = true;
  if(imgFile){
    const dataUrl = await new Promise((res, rej) => { const r = new FileReader(); r.onload=()=>res(r.result); r.onerror=rej; r.readAsDataURL(imgFile); });
    const parts = [{type:"image_url", image_url:{url:dataUrl}}];
    if(text) parts.push({type:"text", text});
    history.push({role:"user", content:parts});
    addMsg("user", "[Image: " + imgFile.name + "]\n" + text);
  } else {
    history.push({role:"user", content:text});
    addMsg("user", text);
  }

  const cur = addMsg("assistant", "");
  let thoughtEl = null;
  let fullContent = "", fullThought = "";
  const reqBody = {
    model: modelId,
    messages: history,
    stream: true,
    temperature: parseFloat(document.getElementById("temp").value || "0"),
    max_tokens: parseInt(document.getElementById("maxTok").value || "512", 10),
    chat_template_kwargs: { enable_thinking: document.getElementById("think").checked }
  };
  const rawSchema = document.getElementById("schemaBox").value.trim();
  if(rawSchema){
    try {
      reqBody.response_format = { type:"json_schema", json_schema:{ name:"custom", strict:true, schema: JSON.parse(rawSchema) } };
    } catch(err){
      cur.body.textContent = "Invalid JSON Schema: " + err.message;
      history.pop();
      sendBtn.disabled = false;
      return;
    }
  }

  const t0 = performance.now();
  let ttft = null;
  try {
    const resp = await fetch("/v1/chat/completions", {
      method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(reqBody)
    });
    if(!resp.ok){
      const errTxt = await resp.text();
      cur.body.textContent = "HTTP " + resp.status + ": " + errTxt;
      history.pop();
      sendBtn.disabled = false;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null;
    while(true){
      const {value, done} = await reader.read();
      if(done) break;
      buf += dec.decode(value, {stream:true});
      let idx;
      while((idx = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        for(const line of frame.split("\n")){
          if(!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if(payload === "[DONE]") continue;
          const ev = JSON.parse(payload);
          if(ttft === null) ttft = performance.now() - t0;
          if(ev.choices && ev.choices.length){
            const delta = ev.choices[0].delta || {};
            if(delta.reasoning_content){
              if(!thoughtEl){
                thoughtEl = document.createElement("div");
                thoughtEl.className = "thought";
                cur.wrap.insertBefore(thoughtEl, cur.body);
              }
              fullThought += delta.reasoning_content;
              thoughtEl.textContent = fullThought;
            }
            if(delta.content){
              fullContent += delta.content;
              cur.body.textContent = fullContent;
            }
            chatEl.scrollTop = chatEl.scrollHeight;
          }
          if(ev.meta_info) finalMeta = ev.meta_info;
          if(ev.usage) finalUsage = ev.usage;
        }
      }
    }
    const msgEntry = {role:"assistant", content: fullContent};
    if(fullThought) msgEntry.reasoning_content = fullThought;
    history.push(msgEntry);
    if(finalMeta && finalUsage){
      const m = document.createElement("div");
      m.className = "meta";
      const cached = (finalUsage.prompt_tokens_details && finalUsage.prompt_tokens_details.cached_tokens) || 0;
      m.innerHTML =
        `<span><b>${finalMeta.decode_tok_per_s.toFixed(2)} tok/s</b></span>` +
        `<span>E[&tau;] = <b>${finalMeta.spec_accept_length.toFixed(2)}</b> (${finalMeta.spec_verify_ct} rounds)</span>` +
        `<span>TTFT = <b>${finalMeta.prefill_ms.toFixed(1)} ms</b></span>` +
        `<span class="${cached>0?'hit':''}">KV Cache: <b>${cached}/${finalUsage.prompt_tokens}</b> tok reused</span>`;
      cur.wrap.appendChild(m);
    }
  } catch(e){
    cur.body.textContent += "\n[Stream error: " + e.message + "]";
  }
  sendBtn.disabled = false;
  promptEl.focus();
};
</script>
</body>
</html>
)HTML";

    std::string combined;
    combined.reserve(kPart1.size() + kPart2.size());
    combined.append(kPart1);
    combined.append(kPart2);
    return combined;
  }();
  return html;
}

uint64_t fnv1a_hash_str(std::string_view s) {
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ull;
  }
  return h;
}

void extract_message_content(const JsonValue* content_val,
                             std::string& out_text,
                             std::vector<std::string>& out_images) {
  out_text.clear();
  out_images.clear();
  if (!content_val || content_val->is_null()) return;
  if (content_val->is_string()) {
    out_text = content_val->str;
    return;
  }
  if (content_val->is_array()) {
    for (const auto& part : content_val->arr) {
      if (part.is_string()) {
        out_text += part.str;
      } else if (part.is_object()) {
        const auto* tp = part.find("type");
        const std::string tstr = tp ? tp->as_string("text") : "text";
        if (tstr == "text" || tstr == "input_text" || tstr == "output_text") {
          const auto* tx = part.find("text");
          if (tx && tx->is_string()) out_text += tx->str;
        } else if (tstr == "image_url" || tstr == "image" || tstr == "input_image") {
          std::string src;
          if (const auto* iu = part.find("image_url")) {
            if (iu->is_string()) src = iu->str;
            else if (iu->is_object()) {
              if (const auto* u = iu->find("url"); u && u->is_string()) src = u->str;
            }
          }
          if (src.empty()) {
            if (const auto* u = part.find("url"); u && u->is_string()) src = u->str;
            else if (const auto* im = part.find("image"); im && im->is_string()) src = im->str;
          }
          if (!src.empty()) {
            out_text += kImagePlaceholderSentinel;
            out_images.push_back(std::move(src));
          }
        }
      }
    }
  }
}

}  // namespace

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out) {
  expanded_ids_out.clear();
  mm_spans_out.clear();
  size_t total_extra = 0;
  for (const auto& img : encoded_images) total_extra += static_cast<size_t>(img.num_merged_tokens + 2);
  expanded_ids_out.reserve(raw_prompt_ids.size() + total_extra);

  size_t img_cursor = 0;
  for (int32_t id : raw_prompt_ids) {
    if (id == vspec.image_token_id && img_cursor < encoded_images.size()) {
      const auto& img = encoded_images[img_cursor++];
      expanded_ids_out.push_back(vspec.image_start_token_id);
      const int span_off = static_cast<int>(expanded_ids_out.size());
      expanded_ids_out.insert(expanded_ids_out.end(), static_cast<size_t>(img.num_merged_tokens), vspec.image_token_id);
      expanded_ids_out.push_back(vspec.image_end_token_id);
      mm_spans_out.push_back(engine::MultimodalEmbedSpan{
          span_off,
          img.num_merged_tokens,
          img.embeds_f32.data(),
      });
    } else {
      expanded_ids_out.push_back(id);
    }
  }
  if (img_cursor != encoded_images.size()) {
    vx::fail("vision: placeholder count ({}) != attached image count ({})", img_cursor, encoded_images.size());
  }
}

OpenAIServer::OpenAIServer(engine::HybridDenseEngine& target,
                           engine::HybridDenseEngine* companion_drafter,
                           spec::DFlashDrafter* dflash_drafter,
                           const tok::Tokenizer& tokenizer,
                           ServerConfig cfg,
                           vision::VisionEncoder* vision_encoder)
    : target_(target),
      companion_drafter_(companion_drafter),
      dflash_drafter_(dflash_drafter),
      vision_encoder_(vision_encoder),
      tok_(tokenizer),
      cfg_(std::move(cfg)) {
  const auto fam = target_.spec().family;
  if (fam == model::Family::MuseGlimmer) {
    for (int32_t id : tok_.encode("<|eot|>")) {
      if (id != tok_.bos_id()) extra_eos_ids_.push_back(id);
    }
    for (int32_t id : tok_.encode("<|eom|>")) {
      if (id != tok_.bos_id()) thought_end_tok_id_ = id;
    }
    for (int32_t id : tok_.encode("<|message|>")) {
      if (id != tok_.bos_id()) content_start_tok_id_ = id;
    }
  } else if (fam == model::Family::Gemma4) {
    for (int32_t id : tok_.encode("<turn|>")) {
      if (id != tok_.bos_id()) extra_eos_ids_.push_back(id);
    }
    for (int32_t id : tok_.encode("<channel|>")) {
      if (id != tok_.bos_id()) thought_end_tok_id_ = id;
    }
  } else if (fam == model::Family::Gemma2 || fam == model::Family::Gemma3) {
    for (int32_t id : tok_.encode("<end_of_turn>")) {
      if (id != tok_.bos_id()) extra_eos_ids_.push_back(id);
    }
  } else if (fam == model::Family::Qwen) {
    for (int32_t id : tok_.encode("<|im_end|>")) {
      if (id != tok_.bos_id()) extra_eos_ids_.push_back(id);
    }
  } else if (fam == model::Family::Llama) {
    for (int32_t id : tok_.encode("<|eot_id|>")) {
      if (id != tok_.bos_id()) extra_eos_ids_.push_back(id);
    }
  }

  all_end_toks_ = extra_eos_ids_;
  if (tok_.eos_id() >= 0) all_end_toks_.push_back(tok_.eos_id());
}

OpenAIServer::~OpenAIServer() {
  request_stop();
}

void OpenAIServer::request_stop() {
  stop_requested_.store(true);
  const uintptr_t raw = listen_sock_.exchange(~static_cast<uintptr_t>(0));
  if (raw != ~static_cast<uintptr_t>(0)) {
    close_native_sock(static_cast<NativeSock>(raw));
  }
}

void OpenAIServer::serve_forever() {
  ensure_sockets_init();
  stop_requested_.store(false);

  const NativeSock lsock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (lsock == kInvalidSock) vx::fail("OpenAIServer: socket() failed");

  int opt = 1;
#if defined(_WIN32)
  // On Windows, SO_REUSEADDR allows hijacking an already-listening port; SO_EXCLUSIVEADDRUSE enforces true exclusivity!
  (void)::setsockopt(lsock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
  (void)::setsockopt(lsock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.port);
  if (cfg_.host == "0.0.0.0" || cfg_.host == "*" || cfg_.host.empty()) {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else {
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
      close_native_sock(lsock);
      vx::fail("OpenAIServer: invalid IPv4 bind address '{}'", cfg_.host);
    }
  }

  if (::bind(lsock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
    close_native_sock(lsock);
    vx::fail("OpenAIServer: bind({}:{}) failed (port already in use?)", cfg_.host, cfg_.port);
  }
  if (::listen(lsock, 32) != 0) {
    close_native_sock(lsock);
    vx::fail("OpenAIServer: listen() failed");
  }

  listen_sock_.store(static_cast<uintptr_t>(lsock));
  std::printf("[SERVER] OpenAI HTTP/SSE Server listening on http://%s:%u\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * Playground UI : http://%s:%u/\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * Models API    : http://%s:%u/v1/models\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * Chat API      : http://%s:%u/v1/chat/completions\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));

  while (!stop_requested_.load()) {
    sockaddr_in cli_addr{};
#if defined(_WIN32)
    int cli_len = sizeof(cli_addr);
#else
    socklen_t cli_len = sizeof(cli_addr);
#endif
    const NativeSock csock = ::accept(lsock, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
    if (csock == kInvalidSock) {
      if (stop_requested_.load()) break;
      continue;
    }

    int nodelay = 1;
#if defined(_WIN32)
    (void)::setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#else
    (void)::setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif

    std::thread(&OpenAIServer::handle_client, this, static_cast<uintptr_t>(csock)).detach();
  }

  const uintptr_t rem = listen_sock_.exchange(~static_cast<uintptr_t>(0));
  if (rem != ~static_cast<uintptr_t>(0)) {
    close_native_sock(static_cast<NativeSock>(rem));
  }
}

void OpenAIServer::handle_client(uintptr_t sock_handle) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  struct SockCleanup {
    NativeSock s;
    ~SockCleanup() {
      if (s != kInvalidSock) {
#if defined(_WIN32)
        (void)::shutdown(s, SD_SEND);
#else
        (void)::shutdown(s, SHUT_WR);
#endif
        close_native_sock(s);
      }
    }
  } cleanup{csock};

  HttpRequest req;
  if (!read_http_request(csock, req)) return;

  if (req.method == "OPTIONS") {
    send_http_response(csock, 204, "No Content", "text/plain; charset=utf-8", "");
    return;
  }

  if (!cfg_.api_key.empty() && req.path.starts_with("/v1/")) {
    const std::string auth = req.header("authorization");
    const std::string expected = "Bearer " + cfg_.api_key;
    if (auth != expected) {
      send_json_error(csock, 401, "Unauthorized", "Invalid or missing Bearer API key");
      return;
    }
  }

  if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
    send_http_response(csock, 200, "OK", "text/html; charset=utf-8", playground_html());
    return;
  }

  if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("status").value("ok");
    jw.key("model").value(cfg_.model_id);
    jw.key("family").value(model::family_name(target_.spec().family));
    jw.key("dflash").value(dflash_drafter_ != nullptr);
    jw.key("vision").value(vision_encoder_ != nullptr);
    if (vision_encoder_) {
      jw.key("vision_mode").value(vision::vision_mode_name(vision_encoder_->placement().effective_mode));
      jw.key("vision_vram_layers").value(vision_encoder_->placement().vram_layers);
      jw.key("vision_total_layers").value(vision_encoder_->placement().total_layers);
    }
    jw.key("spec_window").value(cfg_.default_spec_window);
    jw.key("max_context").value(cfg_.max_context);
    jw.end_object();
    send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str());
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("object").value("list");
    jw.key("data").begin_array();
    jw.begin_object();
    jw.key("id").value(cfg_.model_id);
    jw.key("object").value("model");
    jw.key("created").value(now_s);
    jw.key("owned_by").value("amperexceed-dense");
    jw.end_object();
    jw.end_array();
    jw.end_object();
    send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str());
    return;
  }

  if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
    send_json_error(csock, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path);
    return;
  }

  JsonValue body;
  try {
    body = JsonValue::parse(req.body);
  } catch (const std::exception& e) {
    send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what());
    return;
  }
  if (!body.is_object()) {
    send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object");
    return;
  }

  const JsonValue* msgs_val = body.find("messages");
  if (!msgs_val || !msgs_val->is_array() || msgs_val->arr.empty()) {
    send_json_error(csock, 400, "Bad Request", "'messages' must be a non-empty array");
    return;
  }

  std::vector<ChatMessage> messages;
  messages.reserve(msgs_val->arr.size());
  for (const auto& item : msgs_val->arr) {
    if (!item.is_object()) {
      send_json_error(csock, 400, "Bad Request", "Each entry in 'messages' must be an object");
      return;
    }
    const JsonValue* role_v = item.find("role");
    if (!role_v || !role_v->is_string()) {
      send_json_error(csock, 400, "Bad Request", "Each message requires a string 'role'");
      return;
    }
    ChatMessage cm;
    cm.role = role_v->str;
    extract_message_content(item.find("content"), cm.content, cm.images);
    if (const JsonValue* rc = item.find("reasoning_content"); rc && rc->is_string()) {
      cm.reasoning_content = rc->str;
    }
    messages.push_back(std::move(cm));
  }

  const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
  bool include_usage_chunk = false;
  if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
    if (const JsonValue* iu = so->find("include_usage")) include_usage_chunk = iu->as_bool(false);
  }

  float temperature = 0.0f;
  if (const JsonValue* tv = body.find("temperature"); tv && tv->is_number()) {
    temperature = std::max(0.0f, static_cast<float>(tv->as_double(0.0)));
  }

  int max_tokens = 512;
  if (const JsonValue* mct = body.find("max_completion_tokens"); mct && mct->is_number()) {
    max_tokens = static_cast<int>(mct->as_int64(512));
  } else if (const JsonValue* mt = body.find("max_tokens"); mt && mt->is_number()) {
    max_tokens = static_cast<int>(mt->as_int64(512));
  }
  max_tokens = std::max(1, max_tokens);

  uint64_t seed = 42;
  if (const JsonValue* sv = body.find("seed"); sv && sv->is_number()) {
    seed = static_cast<uint64_t>(sv->as_int64(42));
  } else if (temperature > 0.0f) {
    seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
  }

  const bool is_muse = (target_.spec().family == model::Family::MuseGlimmer);
  bool enable_thinking = false;
  bool explicit_thinking = false;
  std::string reasoning_effort = is_muse ? "auto" : "";
  if (const JsonValue* re = body.find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
    reasoning_effort = re->str;
    if (reasoning_effort != "auto") {
      enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
      explicit_thinking = true;
    }
  }
  if (const JsonValue* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
    if (const JsonValue* re = ctk->find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
      reasoning_effort = re->str;
      if (reasoning_effort != "auto") {
        enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
        explicit_thinking = true;
      }
    }
    if (const JsonValue* et = ctk->find("enable_thinking")) {
      enable_thinking = et->as_bool(enable_thinking);
      explicit_thinking = true;
    }
  } else if (const JsonValue* reas = body.find("enable_thinking"); reas && reas->is_bool()) {
    enable_thinking = reas->b;
    explicit_thinking = true;
  }

  std::vector<std::string> stop_seqs;
  if (const JsonValue* st = body.find("stop")) {
    if (st->is_string() && !st->str.empty()) {
      stop_seqs.push_back(st->str);
    } else if (st->is_array()) {
      for (const auto& elem : st->arr) {
        if (elem.is_string() && !elem.str.empty()) stop_seqs.push_back(elem.str);
      }
    }
  }

  std::string schema_json;
  if (const JsonValue* rf = body.find("response_format"); rf && rf->is_object()) {
    const std::string rf_type = rf->find("type") ? rf->find("type")->as_string("text") : "text";
    if (rf_type == "json_schema") {
      const JsonValue* schema_obj = nullptr;
      if (const JsonValue* js = rf->find("json_schema"); js && js->is_object()) {
        schema_obj = js->find("schema");
      }
      if (!schema_obj) schema_obj = rf->find("schema");
      if (!schema_obj || !schema_obj->is_object()) {
        send_json_error(csock, 400, "Bad Request",
                        "response_format.type='json_schema' requires a 'json_schema.schema' object");
        return;
      }
      schema_json = schema_obj->dump();
      // Grammar-guided JSON output must start directly on JSON bytes without free-form thinking preamble.
      enable_thinking = false;
    } else if (rf_type == "json_object") {
      if (const JsonValue* schema_obj = rf->find("schema"); schema_obj && schema_obj->is_object()) {
        schema_json = schema_obj->dump();
      } else {
        schema_json = R"({"type":"object"})";
      }
      enable_thinking = false;
    } else if (rf_type != "text") {
      send_json_error(csock, 400, "Bad Request", "Unsupported response_format.type: " + rf_type);
      return;
    }
  }

  std::vector<std::string> all_image_sources;
  for (const auto& m : messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty() && !vision_encoder_) {
    send_json_error(csock, 400, "Bad Request",
                    "Image inputs require starting vxd serve with --mmproj <vision.gguf>");
    return;
  }

  if (is_muse && !explicit_thinking && schema_json.empty()) {
    enable_thinking = should_use_muse_thinking_auto(messages, /*has_json_schema=*/false);
  }
  const std::string formatted_prompt =
      format_chat_messages(target_.spec().family, messages, enable_thinking, reasoning_effort);
  const std::vector<int32_t> raw_prompt_ids = tok_.encode(formatted_prompt);
  if (raw_prompt_ids.empty()) {
    send_json_error(csock, 400, "Bad Request", "Encoded prompt is empty");
    return;
  }

  // Serialize GPU/CPU hybrid engine & vision encoder access across requests.
  std::lock_guard<std::mutex> lock(engine_mu_);
  const uint64_t req_num = ++req_seq_;
  const std::string cmpl_id = "chatcmpl-axd-" + std::to_string(req_num);
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

  std::vector<int32_t> prompt_ids;
  std::vector<uint64_t> req_img_hashes;
  std::vector<vision::VisionEncodeResult> req_img_results;
  std::vector<engine::MultimodalEmbedSpan> mm_spans;
  if (!all_image_sources.empty()) {
    req_img_hashes.reserve(all_image_sources.size());
    req_img_results.reserve(all_image_sources.size());
    try {
      for (size_t i = 0; i < all_image_sources.size(); ++i) {
        const uint64_t h = fnv1a_hash_str(all_image_sources[i]);
        req_img_hashes.push_back(h);
        if (i < cached_img_hashes_.size() && cached_img_hashes_[i] == h) {
          req_img_results.push_back(cached_img_results_[i]);
        } else {
          req_img_results.push_back(vision_encoder_->encode_source(all_image_sources[i]));
        }
      }
      expand_vision_placeholders(raw_prompt_ids, req_img_results, vision_encoder_->spec(), prompt_ids, mm_spans);
    } catch (const std::exception& e) {
      send_json_error(csock, 400, "Bad Request", std::string("Vision encoding failed: ") + e.what());
      return;
    }
  } else {
    prompt_ids = raw_prompt_ids;
  }

  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int avail_gen = cfg_.max_context - prompt_len - 16;
  if (avail_gen < 1) {
    send_json_error(csock, 400, "Bad Request",
                    "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                        std::to_string(cfg_.max_context));
    return;
  }
  max_tokens = std::min(max_tokens, avail_gen);

  std::unique_ptr<spec::JsonSchemaGrammar> grammar;
  if (!schema_json.empty()) {
    try {
      if (!vocab_trie_) vocab_trie_ = spec::VocabByteTrie::build(tok_);
      grammar = std::make_unique<spec::JsonSchemaGrammar>(schema_json, vocab_trie_, all_end_toks_);
    } catch (const std::exception& e) {
      send_json_error(csock, 400, "Bad Request", std::string("Invalid JSON Schema: ") + e.what());
      return;
    }
  }

  // Compute Longest-Common-Prefix against committed KV cache state (`[0 .. prompt_len - 1)` so >= 1 token prefills).
  // When images are present, only reuse prefix up to the first image whose content hash differs!
  size_t lcp = 0;
  size_t img_safe_limit = prompt_ids.size() - 1;
  if (!req_img_hashes.empty() || !cached_img_hashes_.empty()) {
    size_t match_imgs = 0;
    while (match_imgs < req_img_hashes.size() && match_imgs < cached_img_hashes_.size() &&
           req_img_hashes[match_imgs] == cached_img_hashes_[match_imgs]) {
      ++match_imgs;
    }
    if (match_imgs < mm_spans.size()) {
      img_safe_limit = std::min(img_safe_limit, static_cast<size_t>(std::max(0, mm_spans[match_imgs].token_offset - 1)));
    } else if (match_imgs < cached_img_hashes_.size()) {
      img_safe_limit = 0;
    }
  }
  const size_t max_lcp = std::min(cached_kv_tokens_.size(), img_safe_limit);
  while (lcp < max_lcp && cached_kv_tokens_[lcp] == prompt_ids[lcp]) {
    ++lcp;
  }

  bool sse_headers_sent = false;
  bool client_disconnected = false;
  bool in_thinking = enable_thinking && (thought_end_tok_id_ >= 0);
  bool waiting_content_start = false;
  std::string acc_content;
  std::string acc_reasoning;
  tok::StreamDecoder content_dec(tok_);
  tok::StreamDecoder reasoning_dec(tok_);
  StopSequenceFilter stop_filter(stop_seqs);

  auto ensure_sse_headers = [&]() -> bool {
    if (sse_headers_sent) return !client_disconnected;
    sse_headers_sent = true;
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n";

    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(cfg_.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(0);
    jw.key("delta").begin_object();
    jw.key("role").value("assistant");
    jw.key("content").value("");
    jw.end_object();
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();

    hdr += "data: " + jw.str() + "\n\n";
    if (!send_all(csock, hdr)) {
      client_disconnected = true;
      return false;
    }
    return true;
  };

  auto send_sse_delta = [&](std::string_view field_name, std::string_view text) -> bool {
    if (text.empty()) return true;
    if (!ensure_sse_headers()) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(cfg_.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(0);
    jw.key("delta").begin_object();
    jw.key(field_name).value(text);
    jw.end_object();
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();

    const std::string frame = "data: " + jw.str() + "\n\n";
    if (!send_all(csock, frame)) {
      client_disconnected = true;
      return false;
    }
    return true;
  };

  spec::SpecConfig scfg;
  scfg.window_size = cfg_.default_spec_window;
  scfg.temperature = temperature;
  scfg.seed = seed;
  scfg.relax_r = (temperature <= 0.0f && !grammar) ? cfg_.default_relax_r : 0.0f;
  scfg.relax_r_prose = (temperature <= 0.0f && !grammar) ? cfg_.default_relax_r_prose : 0.0f;
  scfg.adaptive_relax = true;
  scfg.extra_eos_ids = extra_eos_ids_;
  scfg.grammar = grammar.get();
  scfg.tokenizer = &tok_;
  scfg.reuse_prefix_len = static_cast<int>(lcp);
  scfg.preserve_kv_on_exit = true;
  scfg.mm_spans = std::move(mm_spans);
  scfg.on_token = [&](int32_t tok_id) -> bool {
    if (in_thinking) {
      if (tok_id == thought_end_tok_id_) {
        const std::string tail = reasoning_dec.flush();
        if (!tail.empty()) {
          acc_reasoning += tail;
          if (stream && !send_sse_delta("reasoning_content", tail)) return false;
        }
        in_thinking = false;
        waiting_content_start = (content_start_tok_id_ >= 0);
        return true;
      }
      const std::string piece = reasoning_dec.push(tok_id, /*skip_special=*/true);
      if (!piece.empty()) {
        acc_reasoning += piece;
        if (stream && !send_sse_delta("reasoning_content", piece)) return false;
      }
      return true;
    }
    if (waiting_content_start) {
      if (tok_id == content_start_tok_id_) {
        waiting_content_start = false;
      }
      return true;
    }

    const std::string piece = content_dec.push(tok_id, /*skip_special=*/true);
    if (piece.empty()) return true;

    std::string emit_chunk;
    const bool matched_stop = stop_filter.push(piece, emit_chunk);
    if (!emit_chunk.empty()) {
      acc_content += emit_chunk;
      if (stream && !send_sse_delta("content", emit_chunk)) return false;
    }
    return !matched_stop;
  };

  cached_kv_tokens_.clear();
  cached_img_hashes_.clear();
  cached_img_results_.clear();
  spec::SpecResult res;
  try {
    res = spec::generate_speculative(
        target_, companion_drafter_, prompt_ids, max_tokens, tok_.eos_id(), scfg, dflash_drafter_);
  } catch (const std::exception& e) {
    if (!sse_headers_sent) {
      send_json_error(csock, 500, "Internal Server Error", std::string("Inference failed: ") + e.what());
    }
    return;
  }

  // Record exact committed KV token sequence `[0 .. res.committed_kv_len)` for subsequent multi-turn requests!
  if (res.committed_kv_len > 0) {
    cached_kv_tokens_.reserve(prompt_ids.size() + res.tokens.size());
    cached_kv_tokens_.assign(prompt_ids.begin(), prompt_ids.end());
    cached_kv_tokens_.insert(cached_kv_tokens_.end(), res.tokens.begin(), res.tokens.end());
    if (static_cast<size_t>(res.committed_kv_len) <= cached_kv_tokens_.size()) {
      cached_kv_tokens_.resize(static_cast<size_t>(res.committed_kv_len));
      cached_img_hashes_ = std::move(req_img_hashes);
      cached_img_results_ = std::move(req_img_results);
    } else {
      cached_kv_tokens_.clear();
    }
  }

  // Flush any trailing partial UTF-8 bytes or held-back non-matching stop prefix:
  if (in_thinking) {
    const std::string rtail = reasoning_dec.flush();
    if (!rtail.empty()) {
      acc_reasoning += rtail;
      if (stream && !client_disconnected) (void)send_sse_delta("reasoning_content", rtail);
    }
  } else {
    const std::string ctail = content_dec.flush();
    if (!ctail.empty()) {
      std::string emit_tail;
      (void)stop_filter.push(ctail, emit_tail);
      if (!emit_tail.empty()) {
        acc_content += emit_tail;
        if (stream && !client_disconnected) (void)send_sse_delta("content", emit_tail);
      }
    }
    const std::string held_tail = stop_filter.flush();
    if (!held_tail.empty()) {
      acc_content += held_tail;
      if (stream && !client_disconnected) (void)send_sse_delta("content", held_tail);
    }
  }

  const int completion_tokens = static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0);
  const int reported_completion_tokens = std::max(0, completion_tokens);
  const std::string_view finish_reason =
      (res.hit_stop_token || stop_filter.hit_stop()) ? "stop" : "length";

  std::printf("[REQ #%llu] prompt=%d (reused=%d, prefill=%d in %.1f ms) | gen=%d tok in %.1f ms (%.2f tok/s, E[tau]=%.2f) | stream=%s%s\n",
              static_cast<unsigned long long>(req_num),
              prompt_len,
              res.reused_prefix_tokens,
              res.prefilled_tokens,
              res.prefill_ms,
              reported_completion_tokens,
              res.gen_ms,
              res.tok_per_sec(),
              res.mean_tau(),
              stream ? "yes" : "no",
              grammar ? " | json_schema" : "");

  if (stream) {
    if (client_disconnected) return;
    if (!ensure_sse_headers()) return;

    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(cfg_.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(0);
    jw.key("delta").begin_object().end_object();
    jw.key("finish_reason").value(finish_reason);
    jw.end_object();
    jw.end_array();
    if (!include_usage_chunk) {
      write_usage_and_telemetry(jw, prompt_len, reported_completion_tokens, res);
    }
    jw.end_object();

    std::string tail_frames = "data: " + jw.str() + "\n\n";
    if (include_usage_chunk) {
      vx::JsonWriter ujw;
      ujw.begin_object();
      ujw.key("id").value(cmpl_id);
      ujw.key("object").value("chat.completion.chunk");
      ujw.key("created").value(created_ts);
      ujw.key("model").value(cfg_.model_id);
      ujw.key("choices").begin_array().end_array();
      write_usage_and_telemetry(ujw, prompt_len, reported_completion_tokens, res);
      ujw.end_object();
      tail_frames += "data: " + ujw.str() + "\n\n";
    }
    tail_frames += "data: [DONE]\n\n";
    (void)send_all(csock, tail_frames);
    return;
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(cmpl_id);
  jw.key("object").value("chat.completion");
  jw.key("created").value(created_ts);
  jw.key("model").value(cfg_.model_id);
  jw.key("choices").begin_array();
  jw.begin_object();
  jw.key("index").value(0);
  jw.key("message").begin_object();
  jw.key("role").value("assistant");
  jw.key("content").value(acc_content);
  if (!acc_reasoning.empty()) {
    jw.key("reasoning_content").value(acc_reasoning);
  }
  jw.end_object();
  jw.key("finish_reason").value(finish_reason);
  jw.end_object();
  jw.end_array();
  write_usage_and_telemetry(jw, prompt_len, reported_completion_tokens, res);
  jw.end_object();

  send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str());
}

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
