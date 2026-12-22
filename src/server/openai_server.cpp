#include "server/openai_server.h"
#include "server/protocol_adapters.h"
#include "server/webui_html.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <stdexcept>
#include <thread>

#include "core/error.h"
#include "core/json.h"
#include "platform/platform.h"
#include "vision/vision_image.h"

#if defined(AXD_HAVE_CUDA)
#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif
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

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string ascii_upper(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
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

std::string replace_all(std::string_view src, std::string_view from, std::string_view to) {
  if (from.empty()) return std::string(src);
  std::string out;
  out.reserve(src.size());
  size_t pos = 0;
  while (pos < src.size()) {
    const size_t found = src.find(from, pos);
    if (found == std::string_view::npos) {
      out.append(src.substr(pos));
      break;
    }
    out.append(src.substr(pos, found - pos));
    out.append(to);
    pos = found + from.size();
  }
  return out;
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
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
              const size_t saved = pos_;
              pos_ += 2;
              const uint32_t lo = parse_hex4();
              if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
              } else {
                pos_ = saved;
                cp = 0xFFFDu;
              }
            } else {
              cp = 0xFFFDu;
            }
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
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
    errno = 0;
    char* endd = nullptr;
    const double dv = std::strtod(tok.c_str(), &endd);
    if (errno == ERANGE || !std::isfinite(dv) || !endd || *endd != '\0') {
      throw std::runtime_error("JSON number out of range at byte " + std::to_string(start));
    }
    v.num = dv;
    if (!is_float) {
      errno = 0;
      char* endp = nullptr;
      const long long iv = std::strtoll(tok.c_str(), &endp, 10);
      if (errno == 0 && endp && *endp == '\0') {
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

std::string json_quote(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  out += vx::json_escape(s);
  out.push_back('"');
  return out;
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
    } else if (i + 7 <= s.size() && s.substr(i, 7) == "<image>") {
      out += "< image>";
      i += 6;
    } else if (i + 7 <= s.size() && s.substr(i, 7) == "<video>") {
      out += "< video>";
      i += 6;
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

std::string escape_muse_header(std::string_view s) {
  std::string out = escape_muse_text(s);
  for (char& c : out) {
    if (c == '\r' || c == '\n') c = ' ';
  }
  return out;
}

std::string escape_muse_attr(std::string_view s) {
  std::string h = escape_muse_header(s);
  std::string out;
  out.reserve(h.size() + 8);
  for (char c : h) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

std::string unescape_xml_attr(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '&') {
      if (s.substr(i).starts_with("&amp;")) { out.push_back('&'); i += 4; continue; }
      if (s.substr(i).starts_with("&quot;")) { out.push_back('"'); i += 5; continue; }
      if (s.substr(i).starts_with("&#39;")) { out.push_back('\''); i += 4; continue; }
      if (s.substr(i).starts_with("&apos;")) { out.push_back('\''); i += 5; continue; }
      if (s.substr(i).starts_with("&lt;")) { out.push_back('<'); i += 3; continue; }
      if (s.substr(i).starts_with("&gt;")) { out.push_back('>'); i += 3; continue; }
    }
    out.push_back(s[i]);
  }
  return out;
}

std::string render_muse_fn_line(const ToolDef& fn) {
  std::string full_name = fn.namespace_name.empty() ? fn.name : (fn.namespace_name + "." + fn.name);
  if (fn.defer_loading) {
    std::string desc = fn.description;
    if (!desc.empty()) desc.push_back(' ');
    desc += "[deferred: use tool_search to load full schema]";
    return "\n{\"name\": " + escape_muse_text(json_quote(full_name)) +
           ", \"description\": " + escape_muse_text(json_quote(desc)) +
           ", \"defer_loading\": true}";
  }
  std::string p_str;
  if (!fn.parameters.is_object() || fn.parameters.obj.empty()) {
    p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
  } else {
    JsonValue pcopy = fn.parameters;
    if (!pcopy.find("additionalProperties")) {
      JsonValue f;
      f.kind = JsonValue::Kind::Bool;
      f.b = false;
      pcopy.obj.emplace_back("additionalProperties", std::move(f));
    }
    p_str = pcopy.dump();
  }
  return "\n{\"name\": " + escape_muse_text(json_quote(full_name)) +
         ", \"description\": " + escape_muse_text(json_quote(fn.description)) +
         ", \"parameters\": " + escape_muse_text(p_str) + "}";
}

std::string render_muse_tool_defs(const std::vector<ToolDef>& tools, bool parallel_tool_calls) {
  std::string out;
  out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
  out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
  out += "<atem:function_calls>\n"
         "<atem:invoke name=\"$FUNCTION_NAME\">\n"
         "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
         "...\n"
         "</atem:invoke>\n"
         "</atem:function_calls>\n\n";
  out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
         "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
  out += "Here are the functions available in JSONSchema format:\n";

  std::string meta;
  std::string fns;
  bool has_loose = false;
  std::vector<std::string> emitted_ns;
  for (const auto& t : tools) {
    if (!t.namespace_name.empty()) {
      if (std::find(emitted_ns.begin(), emitted_ns.end(), t.namespace_name) == emitted_ns.end()) {
        emitted_ns.push_back(t.namespace_name);
        meta += "\n{\"name\": " + escape_muse_text(json_quote(t.namespace_name)) + ", \"description\": \"\"}";
      }
    } else if (!has_loose) {
      has_loose = true;
      meta += "\n{\"name\": \"\", \"description\": \"\"}";
    }
    fns += render_muse_fn_line(t);
  }
  out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
  out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
  out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
  out += "to=example_tool_name_1.example_function_name_1\n\n";
  out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
         "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n";
  out += "to=example_tool_name_2.example_function_name_2\n\n";
  out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
         "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
         "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n";
  out += "Tool Use Constraints:\n";
  if (parallel_tool_calls) {
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
  } else {
    out += "You can only invoke one tool call per assistant turn.";
  }
  return out;
}

std::string render_muse_valid_recipients(const std::vector<ToolDef>& tools) {
  std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
  std::string out;
  out += "Use the appropriate recipient for each message:\n\n";
  out += "- \"self\": private reasoning and tool planning.\n";
  out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
  if (!tools.empty()) {
    std::vector<std::string> tool_names;
    std::string first_loose;
    for (const auto& t : tools) {
      if (!t.namespace_name.empty()) {
        const std::string ns_pat = t.namespace_name + ".*";
        if (std::find(tool_names.begin(), tool_names.end(), ns_pat) == tool_names.end()) {
          tool_names.push_back(ns_pat);
        }
      } else if (first_loose.empty()) {
        first_loose = t.name;
        tool_names.push_back("[func_name] (e.g., " + first_loose + ")");
      }
    }
    std::sort(tool_names.begin(), tool_names.end());
    for (const auto& tn : tool_names) {
      recipients.push_back("\"" + escape_muse_header(tn) + "\"");
    }
    out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
  }
  recipients.push_back("\"user\"");
  out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";
  out += "# Valid recipients: ";
  for (size_t i = 0; i < recipients.size(); ++i) {
    if (i > 0) out += ", ";
    out += recipients[i];
  }
  out.push_back('.');
  return out;
}

std::string render_muse_atem_call(const ToolCall& tc) {
  std::string out;
  out += "<atem:function_calls>\n<atem:invoke name=\"";
  out += escape_muse_attr(tc.name);
  out += "\">\n";
  if (!tc.arguments.empty()) {
    try {
      const JsonValue args = JsonValue::parse(tc.arguments);
      if (args.is_object()) {
        for (const auto& [k, v] : args.obj) {
          out += "<atem:parameter name=\"";
          out += escape_muse_attr(k);
          out += "\">";
          if (v.is_bool()) {
            out += v.b ? "true" : "false";
          } else if (v.is_null()) {
            out += "null";
          } else if (v.is_object() || v.is_array()) {
            out += escape_muse_text(v.dump());
          } else if (v.is_string()) {
            out += escape_muse_text(v.str);
          } else {
            out += escape_muse_text(v.dump());
          }
          out += "</atem:parameter>\n";
        }
      }
    } catch (...) {
      // Malformed historical arguments: omit parameters rather than crashing the request.
    }
  }
  out += "</atem:invoke>\n</atem:function_calls>";
  return out;
}

bool parse_strict_json_number_sv(std::string_view sv, JsonValue& out) {
  if (sv.empty()) return false;
  size_t i = 0;
  if (sv[i] == '-') ++i;
  if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
  if (sv[i] == '0') {
    ++i;
    if (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) return false;  // reject leading zero like "01234"
  } else {
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  bool is_float = false;
  if (i < sv.size() && sv[i] == '.') {
    is_float = true;
    ++i;
    if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  if (i < sv.size() && (sv[i] == 'e' || sv[i] == 'E')) {
    is_float = true;
    ++i;
    if (i < sv.size() && (sv[i] == '+' || sv[i] == '-')) ++i;
    if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  if (i != sv.size()) return false;
  const std::string s(sv);
  errno = 0;
  char* endd = nullptr;
  const double dv = std::strtod(s.c_str(), &endd);
  if (errno == ERANGE || !std::isfinite(dv) || !endd || *endd != '\0') return false;
  out = JsonValue{};
  out.kind = JsonValue::Kind::Number;
  out.num = dv;
  if (!is_float) {
    errno = 0;
    char* endp = nullptr;
    const long long iv = std::strtoll(s.c_str(), &endp, 10);
    if (errno == 0 && endp && *endp == '\0') {
      out.is_int = true;
      out.i64 = static_cast<int64_t>(iv);
    }
  }
  return true;
}

JsonValue coerce_atem_param_value(std::string_view raw_val, const JsonValue* prop_schema) {
  const std::string_view tr = trim_sv(raw_val);
  auto make_str = [&](std::string_view s) {
    JsonValue v;
    v.kind = JsonValue::Kind::String;
    v.str.assign(s);
    return v;
  };

  // Inspect declared schema types (supports `"type": "integer"` and `"type": ["integer", "null"]`).
  bool allows_str = false, allows_int = false, allows_num = false, allows_bool = false;
  bool allows_null = false, allows_arr = false, allows_obj = false, has_typed_schema = false;
  auto mark_type = [&](std::string_view t) {
    if (t == "string") { allows_str = true; has_typed_schema = true; }
    else if (t == "integer") { allows_int = true; has_typed_schema = true; }
    else if (t == "number") { allows_num = true; has_typed_schema = true; }
    else if (t == "boolean") { allows_bool = true; has_typed_schema = true; }
    else if (t == "null") { allows_null = true; has_typed_schema = true; }
    else if (t == "array") { allows_arr = true; has_typed_schema = true; }
    else if (t == "object") { allows_obj = true; has_typed_schema = true; }
  };
  if (prop_schema && prop_schema->is_object()) {
    if (const JsonValue* tv = prop_schema->find("type")) {
      if (tv->is_string()) {
        mark_type(tv->str);
      } else if (tv->is_array()) {
        for (const auto& elem : tv->arr) {
          if (elem.is_string()) mark_type(elem.str);
        }
      }
    }
    const JsonValue* un = prop_schema->find("anyOf");
    if (!un) un = prop_schema->find("oneOf");
    if (un && un->is_array()) {
      for (const auto& br : un->arr) {
        if (br.is_object()) {
          if (const JsonValue* btv = br.find("type"); btv && btv->is_string()) mark_type(btv->str);
        }
      }
    }
  }

  if (has_typed_schema) {
    if (allows_str && !allows_int && !allows_num && !allows_bool && !allows_null && !allows_arr && !allows_obj) {
      return make_str(raw_val);
    }
    if (allows_null && tr == "null") {
      return JsonValue{};
    }
    if (allows_bool && (tr == "true" || tr == "false")) {
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = (tr == "true");
      return v;
    }
    if ((allows_int || allows_num)) {
      JsonValue nv;
      if (parse_strict_json_number_sv(tr, nv)) {
        if (allows_num || nv.is_int) return nv;
      }
    }
    if (allows_arr || allows_obj) {
      try {
        JsonValue pv = JsonValue::parse(tr);
        if ((allows_arr && pv.is_array()) || (allows_obj && pv.is_object())) {
          return pv;
        }
      } catch (...) {}
    }
    return make_str(raw_val);
  }

  // Unspecified schema: infer JSON native scalars/containers cleanly while keeping leading-zero strings intact.
  if (tr == "true" || tr == "false") {
    JsonValue v;
    v.kind = JsonValue::Kind::Bool;
    v.b = (tr == "true");
    return v;
  }
  if (tr == "null") {
    return JsonValue{};
  }
  if (!tr.empty() && (tr.front() == '{' || tr.front() == '[')) {
    try {
      return JsonValue::parse(tr);
    } catch (...) {}
  }
  JsonValue nv;
  if (parse_strict_json_number_sv(tr, nv)) {
    return nv;
  }
  return make_str(raw_val);
}

const ToolDef* find_tool_def(const std::vector<ToolDef>& tools, std::string_view name) {
  for (const auto& t : tools) {
    if (t.namespace_name.empty()) {
      if (t.name == name) return &t;
    } else {
      if ((t.namespace_name + "." + t.name) == name || t.name == name) return &t;
    }
  }
  return nullptr;
}

bool is_tool_call_permitted(std::string_view name,
                            const std::vector<ToolDef>& tools,
                            bool tools_enabled,
                            ToolChoiceMode tool_choice,
                            std::string_view forced_tool_name) {
  if (!tools_enabled || tool_choice == ToolChoiceMode::None) return false;
  if (!tools.empty() && find_tool_def(tools, name) == nullptr) return false;
  if (tool_choice == ToolChoiceMode::Named && !forced_tool_name.empty() && name != forced_tool_name) {
    return false;
  }
  return true;
}

bool extract_attr_value(std::string_view tag_attrs, std::string_view attr_name, std::string& out_val) {
  size_t pos = 0;
  while (pos < tag_attrs.size()) {
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    const size_t name_start = pos;
    while (pos < tag_attrs.size() && tag_attrs[pos] != '=' && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    const std::string_view cur_name = tag_attrs.substr(name_start, pos - name_start);
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    if (pos >= tag_attrs.size() || tag_attrs[pos] != '=') {
      while (pos < tag_attrs.size() && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
      continue;
    }
    ++pos;
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    if (pos >= tag_attrs.size()) break;
    std::string_view val_sv;
    if (tag_attrs[pos] == '"' || tag_attrs[pos] == '\'') {
      const char q = tag_attrs[pos++];
      const size_t vstart = pos;
      while (pos < tag_attrs.size() && tag_attrs[pos] != q) ++pos;
      val_sv = tag_attrs.substr(vstart, pos - vstart);
      if (pos < tag_attrs.size()) ++pos;
    } else {
      const size_t vstart = pos;
      while (pos < tag_attrs.size() && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
      val_sv = tag_attrs.substr(vstart, pos - vstart);
    }
    if (cur_name == attr_name) {
      out_val = unescape_xml_attr(val_sv);
      return true;
    }
  }
  return false;
}

std::string resolve_tool_name_from_history(const ChatMessage& m, const std::vector<ChatMessage>& messages) {
  if (!m.name.empty()) return m.name;
  if (!m.tool_call_id.empty()) {
    for (const auto& prev : messages) {
      for (const auto& tc : prev.tool_calls) {
        if (tc.id == m.tool_call_id && !tc.name.empty()) return tc.name;
      }
    }
    return m.tool_call_id;
  }
  return "tool";
}

std::string render_hermes_tool_defs(const std::vector<ToolDef>& tools,
                                    ToolChoiceMode tool_choice,
                                    std::string_view forced_tool_name,
                                    bool parallel_tool_calls) {
  std::string out;
  out += "# Tools\n\n";
  out += "You may call one or more functions to assist with the user query.\n\n";
  out += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
  for (const auto& t : tools) {
    const std::string full_name = t.namespace_name.empty() ? t.name : (t.namespace_name + "." + t.name);
    std::string p_str;
    if (t.parameters.is_object() && !t.parameters.obj.empty()) {
      p_str = t.parameters.dump();
    } else {
      p_str = "{\"type\":\"object\",\"properties\":{}}";
    }
    out += "\n{\"type\":\"function\",\"function\":{\"name\":" + json_quote(full_name) +
           ",\"description\":" + json_quote(t.description) +
           ",\"parameters\":" + p_str + "}}";
  }
  out += "\n</tools>\n\n";
  out += "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n";
  out += "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
  if (tool_choice == ToolChoiceMode::Required) {
    out += "\n\nYou must call at least one of the available tools using <tool_call></tool_call>.";
  } else if (tool_choice == ToolChoiceMode::Named && !forced_tool_name.empty()) {
    out += "\n\nYou must invoke the function " + json_quote(forced_tool_name) + " using <tool_call></tool_call>.";
  }
  if (!parallel_tool_calls) {
    out += "\nCall at most one function in this turn.";
  }
  return out;
}

std::string render_hermes_tool_call(const ToolCall& tc) {
  std::string args_json = "{}";
  if (!tc.arguments.empty()) {
    try {
      const JsonValue parsed = JsonValue::parse(tc.arguments);
      if (parsed.is_object()) args_json = parsed.dump();
    } catch (...) {}
  }
  return "<tool_call>\n{\"name\": " + json_quote(tc.name) + ", \"arguments\": " + args_json + "}\n</tool_call>";
}

std::string format_generic_assistant_body(const ChatMessage& m) {
  std::string body;
  if (!m.reasoning_content.empty()) {
    body += "<think>\n" + m.reasoning_content + "\n</think>\n\n";
  }
  body += m.content;
  for (const auto& tc : m.tool_calls) {
    if (!body.empty() && body.back() != '\n') body.push_back('\n');
    body += render_hermes_tool_call(tc);
  }
  return body;
}

std::string format_generic_tool_response(const ChatMessage& m, const std::vector<ChatMessage>& messages) {
  const std::string tname = resolve_tool_name_from_history(m, messages);
  (void)tname;
  return "<tool_response>\n" + m.content + "\n</tool_response>";
}

std::string render_gemma4_text(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  const size_t slen = kImagePlaceholderSentinel.size();
  static constexpr std::string_view kImgTok = "<|image|>";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + slen <= s.size() && s.substr(i, slen) == kImagePlaceholderSentinel) {
      out += kImgTok;
      i += slen - 1;
    } else if (i + kImgTok.size() <= s.size() && s.substr(i, kImgTok.size()) == kImgTok) {
      out += "< |image|>";
      i += kImgTok.size() - 1;
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

std::string strip_gemma4_thinking(std::string_view text) {
  static constexpr std::string_view kChanOpen = "<|channel>";
  static constexpr std::string_view kChanClose = "<channel|>";
  std::string out;
  out.reserve(text.size());
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t open_pos = text.find(kChanOpen, pos);
    if (open_pos == std::string_view::npos) {
      out.append(text.substr(pos));
      break;
    }
    out.append(text.substr(pos, open_pos - pos));
    const size_t close_pos = text.find(kChanClose, open_pos + kChanOpen.size());
    if (close_pos == std::string_view::npos) {
      break;
    }
    pos = close_pos + kChanClose.size();
  }
  return std::string(trim_sv(out));
}

std::vector<size_t> sorted_obj_indices(const JsonValue& obj) {
  std::vector<size_t> idx(obj.obj.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
    return obj.obj[a].first < obj.obj[b].first;
  });
  return idx;
}

void format_gemma4_argument_impl(const JsonValue& v, bool escape_keys, std::string& out, int depth) {
  if (depth > 128) {
    out += "null";
    return;
  }
  switch (v.kind) {
    case JsonValue::Kind::String:
      out += "<|\"|>";
      out += v.str;
      out += "<|\"|>";
      break;
    case JsonValue::Kind::Bool:
      out += (v.b ? "true" : "false");
      break;
    case JsonValue::Kind::Null:
      out += "null";
      break;
    case JsonValue::Kind::Number:
      out += v.dump();
      break;
    case JsonValue::Kind::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        format_gemma4_argument_impl(v.arr[i], escape_keys, out, depth + 1);
      }
      out.push_back(']');
      break;
    case JsonValue::Kind::Object: {
      out.push_back('{');
      const auto order = sorted_obj_indices(v);
      for (size_t i = 0; i < order.size(); ++i) {
        const auto& kv = v.obj[order[i]];
        if (i > 0) out.push_back(',');
        if (escape_keys) {
          out += "<|\"|>";
          out += kv.first;
          out += "<|\"|>";
        } else {
          out += kv.first;
        }
        out.push_back(':');
        format_gemma4_argument_impl(kv.second, escape_keys, out, depth + 1);
      }
      out.push_back('}');
      break;
    }
  }
}

std::string format_gemma4_argument(const JsonValue& v, bool escape_keys = true) {
  std::string out;
  format_gemma4_argument_impl(v, escape_keys, out, 0);
  return out;
}

void format_gemma4_parameters_impl(const JsonValue& properties, bool filter_keys, std::string& out, int depth) {
  if (!properties.is_object() || depth > 64) return;
  const auto order = sorted_obj_indices(properties);
  bool found_first = false;
  for (size_t idx : order) {
    const std::string& key = properties.obj[idx].first;
    const JsonValue& val = properties.obj[idx].second;
    if (filter_keys &&
        (key == "description" || key == "type" || key == "properties" || key == "required" || key == "nullable")) {
      continue;
    }
    if (!val.is_object()) continue;
    if (found_first) out.push_back(',');
    found_first = true;
    out += key;
    out += ":{";
    bool add_comma = false;

    if (const JsonValue* desc = val.find("description"); desc && desc->is_string() && !desc->str.empty()) {
      out += "description:<|\"|>" + desc->str + "<|\"|>";
      add_comma = true;
    }

    std::string type_upper;
    bool is_nullable = false;
    if (const JsonValue* nv = val.find("nullable"); nv && nv->is_bool() && nv->b) {
      is_nullable = true;
    }
    if (const JsonValue* tv = val.find("type")) {
      if (tv->is_string() && !tv->str.empty()) {
        type_upper = ascii_upper(tv->str);
      } else if (tv->is_array()) {
        for (const auto& elem : tv->arr) {
          if (!elem.is_string()) continue;
          const std::string u = ascii_upper(elem.str);
          if (u == "NULL") is_nullable = true;
          else if (type_upper.empty()) type_upper = u;
        }
      }
    }

    if (type_upper == "STRING") {
      if (const JsonValue* ev = val.find("enum"); ev && ev->is_array() && !ev->arr.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "enum:" + format_gemma4_argument(*ev, true);
      }
    } else if (type_upper == "ARRAY") {
      if (const JsonValue* iv = val.find("items"); iv && iv->is_object() && !iv->obj.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "items:{";
        const auto iorder = sorted_obj_indices(*iv);
        bool first_item = false;
        for (size_t iidx : iorder) {
          const std::string& ik = iv->obj[iidx].first;
          const JsonValue& ival = iv->obj[iidx].second;
          if (ival.is_null()) continue;
          if (first_item) out.push_back(',');
          first_item = true;
          if (ik == "properties") {
            out += "properties:{";
            if (ival.is_object()) {
              format_gemma4_parameters_impl(ival, false, out, depth + 1);
            }
            out.push_back('}');
          } else if (ik == "required" && ival.is_array()) {
            out += "required:[";
            for (size_t ri = 0; ri < ival.arr.size(); ++ri) {
              if (ri > 0) out.push_back(',');
              out += "<|\"|>" + ival.arr[ri].as_string() + "<|\"|>";
            }
            out.push_back(']');
          } else if (ik == "type") {
            if (ival.is_string()) {
              out += "type:<|\"|>" + ascii_upper(ival.str) + "<|\"|>";
            } else if (ival.is_array()) {
              out += "type:[";
              for (size_t ti = 0; ti < ival.arr.size(); ++ti) {
                if (ti > 0) out.push_back(',');
                out += "<|\"|>" + ascii_upper(ival.arr[ti].as_string()) + "<|\"|>";
              }
              out.push_back(']');
            } else {
              out += "type:" + format_gemma4_argument(ival, true);
            }
          } else {
            out += ik + ":" + format_gemma4_argument(ival, true);
          }
        }
        out.push_back('}');
      }
    }

    if (is_nullable) {
      if (add_comma) out.push_back(',');
      add_comma = true;
      out += "nullable:true";
    }

    if (type_upper == "OBJECT") {
      if (const JsonValue* pv = val.find("properties"); pv && pv->is_object()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "properties:{";
        format_gemma4_parameters_impl(*pv, false, out, depth + 1);
        out.push_back('}');
      } else {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "properties:{";
        format_gemma4_parameters_impl(val, true, out, depth + 1);
        out.push_back('}');
      }
      if (const JsonValue* rv = val.find("required"); rv && rv->is_array() && !rv->arr.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "required:[";
        for (size_t ri = 0; ri < rv->arr.size(); ++ri) {
          if (ri > 0) out.push_back(',');
          out += "<|\"|>" + rv->arr[ri].as_string() + "<|\"|>";
        }
        out.push_back(']');
      }
    }

    if (!type_upper.empty()) {
      if (add_comma) out.push_back(',');
      out += "type:<|\"|>" + type_upper + "<|\"|>";
    }
    out.push_back('}');
  }
}

std::string format_gemma4_function_declaration(const ToolDef& fn) {
  const std::string full_name = fn.namespace_name.empty() ? fn.name : (fn.namespace_name + "." + fn.name);
  std::string out;
  out += "declaration:" + full_name + "{description:<|\"|>" + fn.description + "<|\"|>";
  if (fn.parameters.is_object() && !fn.parameters.obj.empty()) {
    out += ",parameters:{";
    bool pfirst = false;
    if (const JsonValue* props = fn.parameters.find("properties"); props && props->is_object() && !props->obj.empty()) {
      out += "properties:{";
      format_gemma4_parameters_impl(*props, false, out, 0);
      out.push_back('}');
      pfirst = true;
    }
    if (const JsonValue* req = fn.parameters.find("required"); req && req->is_array() && !req->arr.empty()) {
      if (pfirst) out.push_back(',');
      out += "required:[";
      for (size_t i = 0; i < req->arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += "<|\"|>" + req->arr[i].as_string() + "<|\"|>";
      }
      out.push_back(']');
      pfirst = true;
    }
    std::string ptype = "OBJECT";
    if (const JsonValue* tv = fn.parameters.find("type"); tv && tv->is_string() && !tv->str.empty()) {
      ptype = ascii_upper(tv->str);
    }
    if (pfirst) out.push_back(',');
    out += "type:<|\"|>" + ptype + "<|\"|>}";
  }
  out.push_back('}');
  return "<|tool>" + std::string(trim_sv(out)) + "<tool|>";
}

std::string format_gemma4_tool_call(const ToolCall& tc) {
  std::string out = "<|tool_call>call:" + tc.name + "{";
  if (!tc.arguments.empty()) {
    bool emitted = false;
    try {
      const JsonValue parsed = JsonValue::parse(tc.arguments);
      if (parsed.is_object()) {
        const auto order = sorted_obj_indices(parsed);
        for (size_t i = 0; i < order.size(); ++i) {
          if (i > 0) out.push_back(',');
          const auto& kv = parsed.obj[order[i]];
          out += kv.first;
          out.push_back(':');
          format_gemma4_argument_impl(kv.second, /*escape_keys=*/false, out, 0);
        }
        emitted = true;
      }
    } catch (...) {}
    if (!emitted) {
      out += tc.arguments;
    }
  }
  out += "}<tool_call|>";
  return out;
}

std::string format_gemma4_tool_response_block(std::string_view tool_name, std::string_view content) {
  std::string out = "<|tool_response>response:";
  out.append(tool_name);
  out.push_back('{');
  const std::string_view tr = trim_sv(content);
  bool emitted_map = false;
  if (!tr.empty() && tr.front() == '{') {
    try {
      const JsonValue parsed = JsonValue::parse(tr);
      if (parsed.is_object()) {
        const auto order = sorted_obj_indices(parsed);
        for (size_t i = 0; i < order.size(); ++i) {
          if (i > 0) out.push_back(',');
          const auto& kv = parsed.obj[order[i]];
          out += kv.first;
          out.push_back(':');
          format_gemma4_argument_impl(kv.second, /*escape_keys=*/false, out, 0);
        }
        emitted_map = true;
      }
    } catch (...) {}
  }
  if (!emitted_map) {
    out += "value:<|\"|>";
    out.append(content);
    out += "<|\"|>";
  }
  out += "}<tool_response|>";
  return out;
}

bool extract_one_json_tool_call(const JsonValue& obj, ToolCall& out_tc) {
  if (!obj.is_object()) return false;
  const JsonValue* fn = obj.find("function");
  const JsonValue* src = (fn && fn->is_object()) ? fn : &obj;
  const JsonValue* name_v = src->find("name");
  if (!name_v || !name_v->is_string() || name_v->str.empty()) return false;

  std::string args_str = "{}";
  const JsonValue* args_v = src->find("arguments");
  if (!args_v) args_v = src->find("parameters");
  if (args_v && !args_v->is_null()) {
    if (args_v->is_object()) {
      args_str = args_v->dump();
    } else if (args_v->is_string()) {
      const std::string_view tr = trim_sv(args_v->str);
      if (tr.empty()) {
        args_str = "{}";
      } else {
        try {
          const JsonValue parsed = JsonValue::parse(tr);
          if (parsed.is_object()) args_str = parsed.dump();
          else return false;
        } catch (...) {
          return false;
        }
      }
    } else {
      return false;
    }
  }
  out_tc = ToolCall{};
  out_tc.name = name_v->str;
  out_tc.arguments = std::move(args_str);
  return true;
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

  const std::string low = ascii_lower(last_user);
  auto has = [&](std::string_view pat) -> bool {
    return low.find(pat) != std::string::npos;
  };

  // Narrow direct raw/structured/no-preamble cues so general coding & Q&A questions still think properly.
  static constexpr std::string_view kDirectCues[] = {
      "output only", "emit only", "return only", "print only", "only the numbers",
      "only python", "only code", "only json", "only a json", "json only",
      "no other text", "no markdown", "no explanation", "without explanation",
      "no comments", "csv only", "yaml only", "sql only", "count from ",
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
  // Korean numeric enumeration ("1부터 200까지 출력/나열/숫자") without catching travel/time questions.
  if (has("\xeb\xb6\x80\xed\x84\xb0 ") && has("\xea\xb9\x8c\xec\xa7\x80") &&
      (has("\xec\xb6\x9c\xeb\xa0\xa5") || has("\xeb\x82\x98\xec\x97\xb4") || has("\xec\x88\xab\xec\x9e\x90"))) {
    return false;
  }
  return true;
}

namespace {

ChatTemplateStyle resolve_auto_template_style(model::Family family, ChatTemplateStyle requested) {
  if (requested != ChatTemplateStyle::Auto) return requested;
  switch (family) {
    case model::Family::MuseGlimmer: return ChatTemplateStyle::MuseGlimmer;
    case model::Family::Gemma4:      return ChatTemplateStyle::Gemma4;
    case model::Family::Gemma3:
    case model::Family::Gemma2:      return ChatTemplateStyle::Gemma23;
    case model::Family::Llama:       return ChatTemplateStyle::Llama3;
    case model::Family::Mistral:     return ChatTemplateStyle::Mistral;
    case model::Family::Phi:         return ChatTemplateStyle::Phi3;
    case model::Family::Qwen:        return ChatTemplateStyle::Qwen3;
    case model::Family::GenericDense:
    default:                         return ChatTemplateStyle::ChatML;
  }
}

}  // namespace

ChatTemplateStyle detect_chat_template_style(model::Family family, const tok::Tokenizer& tok) {
  const std::string& tmpl = tok.config().chat_template;
  auto tmpl_has = [&](std::string_view s) {
    return !tmpl.empty() && tmpl.find(s) != std::string::npos;
  };
  auto vocab_has = [&](std::string_view s) {
    return tok.find_token_id(s) >= 0;
  };

  switch (family) {
    case model::Family::MuseGlimmer: return ChatTemplateStyle::MuseGlimmer;
    case model::Family::Gemma4:      return ChatTemplateStyle::Gemma4;
    case model::Family::Gemma3:
    case model::Family::Gemma2:      return ChatTemplateStyle::Gemma23;
    case model::Family::Llama:       return ChatTemplateStyle::Llama3;
    case model::Family::Mistral:     return ChatTemplateStyle::Mistral;
    case model::Family::Phi:
      if (tmpl_has("<|im_sep|>")) return ChatTemplateStyle::Phi4;
      if (tmpl_has("<|user|>")) return ChatTemplateStyle::Phi3;
      if (tmpl_has("<|im_start|>")) return ChatTemplateStyle::ChatML;
      if (vocab_has("<|im_sep|>") && vocab_has("<|im_start|>")) return ChatTemplateStyle::Phi4;
      if (vocab_has("<|user|>")) return ChatTemplateStyle::Phi3;
      if (vocab_has("<|im_start|>")) return ChatTemplateStyle::ChatML;
      return ChatTemplateStyle::Phi3;
    case model::Family::Qwen:
      if (!tmpl.empty()) {
        if (tmpl_has("enable_thinking") || tmpl_has("<think>")) return ChatTemplateStyle::Qwen3;
        return ChatTemplateStyle::ChatML;
      }
      if (vocab_has("<think>") && vocab_has("</think>")) return ChatTemplateStyle::Qwen3;
      return ChatTemplateStyle::ChatML;
    case model::Family::GenericDense:
    default:
      if (tmpl_has("<|start_header_id|>")) return ChatTemplateStyle::Llama3;
      if (tmpl_has("[INST]")) return ChatTemplateStyle::Mistral;
      if (tmpl_has("<|im_sep|>")) return ChatTemplateStyle::Phi4;
      if (tmpl_has("<|user|>")) return ChatTemplateStyle::Phi3;
      if (tmpl_has("<|im_start|>")) {
        return (tmpl_has("enable_thinking") || tmpl_has("<think>")) ? ChatTemplateStyle::Qwen3 : ChatTemplateStyle::ChatML;
      }
      if (vocab_has("<|start_header_id|>")) return ChatTemplateStyle::Llama3;
      if (vocab_has("<|im_sep|>") && vocab_has("<|im_start|>")) return ChatTemplateStyle::Phi4;
      if (vocab_has("<|user|>")) return ChatTemplateStyle::Phi3;
      return ChatTemplateStyle::ChatML;
  }
}

bool is_prompt_already_wrapped(ChatTemplateStyle style, std::string_view prompt) {
  switch (style) {
    case ChatTemplateStyle::MuseGlimmer: return prompt.find("<|start|>") != std::string_view::npos;
    case ChatTemplateStyle::Gemma4:      return prompt.find("<|turn>") != std::string_view::npos;
    case ChatTemplateStyle::Gemma23:     return prompt.find("<start_of_turn>") != std::string_view::npos;
    case ChatTemplateStyle::Llama3:      return prompt.find("<|start_header_id|>") != std::string_view::npos;
    case ChatTemplateStyle::Mistral:     return prompt.find("[INST]") != std::string_view::npos;
    case ChatTemplateStyle::Phi3:        return prompt.find("<|user|>") != std::string_view::npos;
    case ChatTemplateStyle::Phi4:
    case ChatTemplateStyle::ChatML:
    case ChatTemplateStyle::Qwen3:
    case ChatTemplateStyle::Auto:
    default:                             return prompt.find("<|im_start|>") != std::string_view::npos;
  }
}

std::vector<int32_t> collect_family_extra_eos(model::Family family,
                                              ChatTemplateStyle style,
                                              const tok::Tokenizer& tok) {
  std::vector<int32_t> out;
  auto add_eos = [&](std::string_view s) {
    const int32_t id = tok.find_token_id(s);
    if (id >= 0 && std::find(out.begin(), out.end(), id) == out.end()) {
      out.push_back(id);
    }
  };
  const ChatTemplateStyle eff = resolve_auto_template_style(family, style);
  switch (eff) {
    case ChatTemplateStyle::MuseGlimmer:
      add_eos("<|eot|>");
      break;
    case ChatTemplateStyle::Gemma4:
      add_eos("<turn|>");
      add_eos("<|tool_response>");
      break;
    case ChatTemplateStyle::Gemma23:
      add_eos("<end_of_turn>");
      break;
    case ChatTemplateStyle::Llama3:
      add_eos("<|eot_id|>");
      add_eos("<|eom_id|>");
      add_eos("<|end_of_text|>");
      break;
    case ChatTemplateStyle::Mistral:
      add_eos("</s>");
      break;
    case ChatTemplateStyle::Phi4:
      add_eos("<|im_end|>");
      add_eos("<|endoftext|>");
      add_eos("<|end|>");
      break;
    case ChatTemplateStyle::Phi3:
      add_eos("<|end|>");
      add_eos("<|endoftext|>");
      add_eos("<|im_end|>");
      break;
    case ChatTemplateStyle::Qwen3:
    case ChatTemplateStyle::ChatML:
    case ChatTemplateStyle::Auto:
    default:
      add_eos("<|im_end|>");
      add_eos("<|endoftext|>");
      if (family == model::Family::GenericDense) {
        add_eos("<|eot_id|>");
        add_eos("<|end|>");
        add_eos("</s>");
      }
      break;
  }
  return out;
}

std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 const ChatFormatOptions& opts,
                                 MuseInitialChannel* out_muse_channel) {
  std::string out;
  bool enable_thinking = opts.enable_thinking;
  const std::string_view reasoning_effort = opts.reasoning_effort;
  const bool tools_active = (!opts.tools.empty() && opts.tool_choice != ToolChoiceMode::None);
  const ChatTemplateStyle style = resolve_auto_template_style(family, opts.template_style);

  if (style == ChatTemplateStyle::MuseGlimmer) {
    size_t idx = 0;
    std::string sys_instructions;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
      sys_instructions = escape_muse_text(messages[0].content);
      sys_instructions = replace_all(sys_instructions, "Reasoning effort", "Reasoning strength");
      sys_instructions = replace_all(sys_instructions, "Reasoning Effort", "Reasoning Strength");
      sys_instructions = replace_all(sys_instructions, "reasoning effort", "reasoning strength");
      sys_instructions = replace_all(sys_instructions, "REASONING EFFORT", "REASONING STRENGTH");
      idx = 1;
    }

    const char* strength = tools_active ? "32" : "8";
    if (reasoning_effort == "xhigh") strength = "512";
    else if (reasoning_effort == "high") strength = "256";
    else if (reasoning_effort == "medium") strength = "32";
    else if (reasoning_effort == "low") strength = "8";
    else if (reasoning_effort == "none" || reasoning_effort == "off") {
      strength = "8";
      enable_thinking = false;
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!sys_instructions.empty()) {
      sys_parts.push_back(sys_instructions);
    }
    if (tools_active) {
      sys_parts.push_back(render_muse_tool_defs(opts.tools, opts.parallel_tool_calls));
      if (opts.tool_choice == ToolChoiceMode::Required) {
        sys_parts.push_back("You must call at least one of the available tools to answer the user's request.");
      } else if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty()) {
        sys_parts.push_back("You must invoke the function `" + escape_muse_header(opts.forced_tool_name) + "` to answer the user's request.");
      }
    }
    if (!opts.response_schema_json.empty()) {
      sys_parts.push_back("In your final response to the user's latest message the output must adhere to the following json schema: " +
                          escape_muse_text(opts.response_schema_json));
    }
    if (ascii_lower(sys_instructions).find("reasoning strength:") == std::string::npos) {
      sys_parts.push_back(std::string("Reasoning strength: ") + strength + ".");
    }
    sys_parts.push_back(render_muse_valid_recipients(tools_active ? opts.tools : std::vector<ToolDef>{}));

    out += "<|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
      if (i > 0) out += "\n\n";
      out += sys_parts[i];
    }
    out += "<|eot|>";

    for (; idx < messages.size(); ++idx) {
      const auto& m = messages[idx];
      const bool same_next_role = (idx + 1 < messages.size() && messages[idx + 1].role == m.role);
      const char* end_token = same_next_role ? "<|eom|>" : "<|eot|>";

      if (m.role == "system" || m.role == "developer") {
        out += "<|start|>" + m.role + "<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      } else if (m.role == "user") {
        out += "<|start|>user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      } else if (m.role == "tool") {
        std::string tname = m.name;
        if (tname.empty() && !m.tool_call_id.empty()) {
          for (const auto& prev : messages) {
            for (const auto& tc : prev.tool_calls) {
              if (tc.id == m.tool_call_id) {
                tname = tc.name;
                break;
              }
            }
            if (!tname.empty()) break;
          }
          if (tname.empty()) tname = m.tool_call_id;
        }
        if (tname.empty()) tname = "tool";
        out += "<|start|>tool " + escape_muse_header(tname) + "<|message|><tool_output name=\"" +
               escape_muse_attr(tname) + "\">\n" + escape_muse_text(m.content) + "\n</tool_output><|eot|>";
      } else if (m.role == "assistant" || m.role == "model") {
        if (!m.reasoning_content.empty()) {
          out += "<|start|>assistant to=self<|message|>" + escape_muse_text(m.reasoning_content) + "<|eom|>";
        }
        if (!m.tool_calls.empty()) {
          if (!m.content.empty()) {
            out += "<|start|>assistant to=commentary<|message|>" + escape_muse_text(m.content) + "<|eom|>";
          }
          for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
            const auto& tc = m.tool_calls[ti];
            out += "<|start|>assistant to=" + escape_muse_header(tc.name) + "<|message|>";
            out += render_muse_atem_call(tc);
            out += (ti + 1 == m.tool_calls.size()) ? end_token : "<|eom|>";
          }
        } else if (!m.content.empty() || m.reasoning_content.empty()) {
          out += "<|start|>assistant to=user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
        }
      } else {
        out += "<|start|>user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      }
    }

    // Generation prompt:
    // - When tools are active: NEVER force `to=user`! Match official `chat_template.jinja` (`<|start|>assistant`)
    //   or force `to=<tool_name><|message|>` when `tool_choice` forces a specific function without thinking.
    // - When no tools are active: use `to=user<|message|>` for JSON schema / no-thinking, or `to=self<|message|>` for thinking.
    if (tools_active) {
      if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty() && !enable_thinking) {
        out += "<|start|>assistant to=" + escape_muse_header(opts.forced_tool_name) + "<|message|>";
        if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Tool;
      } else {
        out += "<|start|>assistant";
        if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Header;
      }
    } else if (enable_thinking) {
      out += "<|start|>assistant to=self<|message|>";
      if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Self;
    } else {
      out += "<|start|>assistant to=user<|message|>";
      if (out_muse_channel) *out_muse_channel = MuseInitialChannel::User;
    }
    return out;
  }

  if (out_muse_channel) *out_muse_channel = MuseInitialChannel::User;

  const std::string hermes_tools_block =
      tools_active ? render_hermes_tool_defs(opts.tools, opts.tool_choice, opts.forced_tool_name, opts.parallel_tool_calls)
                   : std::string{};

  if (style == ChatTemplateStyle::Gemma4) {
    // Official Google Gemma 4 chat template (`<|turn>system\n<|think|>\n...<|tool>declaration:...<tool|><turn|>\n`,
    // `<|channel>thought\n...<channel|>`, `<|tool_call>call:...<tool_call|>`, same-turn `<|tool_response>response:...<tool_response|>`).
    const bool has_leading_sys =
        !messages.empty() && (messages[0].role == "system" || messages[0].role == "developer");
    const size_t start_idx = has_leading_sys ? 1 : 0;

    enum class G4PrevType : uint8_t { None = 0, Think, Tool, ToolCall, ToolResponse };
    G4PrevType prev_type = G4PrevType::None;

    if (enable_thinking || tools_active || has_leading_sys || !opts.response_schema_json.empty()) {
      out += "<|turn>system\n";
      if (enable_thinking) {
        out += "<|think|>\n";
        prev_type = G4PrevType::Think;
      }
      std::string sys_text;
      if (has_leading_sys) {
        sys_text = std::string(trim_sv(render_gemma4_text(messages[0].content)));
      }
      auto append_sys_line = [&](std::string_view line) {
        if (line.empty()) return;
        if (!sys_text.empty()) sys_text += "\n";
        sys_text.append(line);
      };
      if (tools_active) {
        if (opts.tool_choice == ToolChoiceMode::Required) {
          append_sys_line("You must call at least one of the declared tools.");
        } else if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty()) {
          append_sys_line("You must invoke the function " + opts.forced_tool_name + ".");
        }
        if (!opts.parallel_tool_calls) {
          append_sys_line("Call at most one tool in this turn.");
        }
      }
      if (!opts.response_schema_json.empty()) {
        append_sys_line("Your response must strictly adhere to the following JSON schema: " + opts.response_schema_json);
      }
      out += sys_text;
      if (tools_active) {
        for (const auto& t : opts.tools) {
          out += format_gemma4_function_declaration(t);
        }
        prev_type = G4PrevType::Tool;
      }
      out += "<turn|>\n";
    }

    int last_user_idx = -1;
    for (size_t i = start_idx; i < messages.size(); ++i) {
      if (messages[i].role == "user") last_user_idx = static_cast<int>(i);
    }

    std::vector<bool> consumed(messages.size(), false);
    for (size_t i = start_idx; i < messages.size(); ++i) {
      if (consumed[i]) continue;
      const auto& m = messages[i];
      if (m.role == "tool") {
        // Defensive fallback for orphaned `role:"tool"` messages without a preceding assistant tool_calls turn.
        const std::string tname = resolve_tool_name_from_history(m, messages);
        out += "<|turn>model\n" + format_gemma4_tool_response_block(tname, m.content);
        prev_type = G4PrevType::ToolResponse;
        continue;
      }

      prev_type = G4PrevType::None;
      const bool is_model = (m.role == "assistant" || m.role == "model");
      const std::string role = is_model ? "model" : m.role;

      // Continuation detection: suppress duplicate `<|turn>model\n` when previous non-tool message was also assistant.
      bool continue_same_model_turn = false;
      if (is_model && i > start_idx) {
        for (size_t j = i; j-- > start_idx;) {
          if (messages[j].role != "tool") {
            continue_same_model_turn = (messages[j].role == "assistant" || messages[j].role == "model");
            break;
          }
        }
      }
      if (!continue_same_model_turn) {
        out += "<|turn>" + role + "\n";
      }

      if (is_model && !m.reasoning_content.empty() && static_cast<int>(i) > last_user_idx && !m.tool_calls.empty()) {
        out += "<|channel>thought\n" + m.reasoning_content + "\n<channel|>";
      }

      if (!m.tool_calls.empty()) {
        for (const auto& tc : m.tool_calls) {
          out += format_gemma4_tool_call(tc);
        }
        prev_type = G4PrevType::ToolCall;
      }

      bool tr_out = false;
      if (!m.tool_calls.empty()) {
        for (size_t k = i + 1; k < messages.size() && messages[k].role == "tool"; ++k) {
          const auto& follow = messages[k];
          std::string tname = follow.name;
          if (!follow.tool_call_id.empty()) {
            for (const auto& tc : m.tool_calls) {
              if (tc.id == follow.tool_call_id && !tc.name.empty()) {
                tname = tc.name;
                break;
              }
            }
          }
          if (tname.empty()) tname = resolve_tool_name_from_history(follow, messages);
          out += format_gemma4_tool_response_block(tname, follow.content);
          consumed[k] = true;
          tr_out = true;
          prev_type = G4PrevType::ToolResponse;
        }
      }

      std::string rendered = render_gemma4_text(m.content);
      if (is_model) {
        rendered = strip_gemma4_thinking(rendered);
      } else {
        rendered = std::string(trim_sv(rendered));
      }
      out += rendered;
      const bool has_content = !trim_sv(rendered).empty();

      if (prev_type == G4PrevType::ToolCall && !tr_out) {
        out += "<|tool_response>";
      } else if (!(tr_out && !has_content)) {
        out += "<turn|>\n";
      }
    }

    if (prev_type != G4PrevType::ToolResponse && prev_type != G4PrevType::ToolCall) {
      out += "<|turn>model\n";
      if (!enable_thinking) {
        out += "<|channel>thought\n<channel|>";
      }
    }
    return out;
  }

  if (style == ChatTemplateStyle::Gemma23) {
    std::string pending_sys;
    bool injected_tools = !tools_active;
    auto flush_tools_into_sys = [&]() {
      if (!injected_tools) {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += hermes_tools_block;
        injected_tools = true;
      }
    };
    for (const auto& m : messages) {
      if (m.role == "system" || m.role == "developer") {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += "<start_of_turn>model\n";
        out += format_generic_assistant_body(m);
        out += "<end_of_turn>\n";
      } else if (m.role == "tool") {
        flush_tools_into_sys();
        out += "<start_of_turn>user\n";
        if (!pending_sys.empty()) {
          out += pending_sys + "\n\n";
          pending_sys.clear();
        }
        out += format_generic_tool_response(m, messages);
        out += "<end_of_turn>\n";
      } else {
        flush_tools_into_sys();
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
    flush_tools_into_sys();
    if (!pending_sys.empty()) {
      out += "<start_of_turn>user\n" + pending_sys + "<end_of_turn>\n";
    }
    out += "<start_of_turn>model\n";
    return out;
  }

  if (style == ChatTemplateStyle::Mistral) {
    std::string pending_sys;
    bool injected_tools = !tools_active;
    auto flush_tools_into_sys = [&]() {
      if (!injected_tools) {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += hermes_tools_block;
        injected_tools = true;
      }
    };
    for (const auto& m : messages) {
      if (m.role == "system" || m.role == "developer") {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += format_generic_assistant_body(m);
        out += "</s>";
      } else if (m.role == "tool") {
        flush_tools_into_sys();
        out += "[INST] ";
        if (!pending_sys.empty()) {
          out += pending_sys + "\n\n";
          pending_sys.clear();
        }
        out += format_generic_tool_response(m, messages);
        out += " [/INST]";
      } else {
        flush_tools_into_sys();
        out += "[INST] ";
        if (!pending_sys.empty()) {
          out += pending_sys + "\n\n";
          pending_sys.clear();
        }
        out += m.content;
        out += " [/INST]";
      }
    }
    flush_tools_into_sys();
    if (!pending_sys.empty()) {
      out += "[INST] " + pending_sys + " [/INST]";
    }
    return out;
  }

  if (style == ChatTemplateStyle::Phi4) {
    bool injected_tools = !tools_active;
    for (const auto& m : messages) {
      if (m.role == "system" || m.role == "developer") {
        out += "<|im_start|>system<|im_sep|>" + m.content;
        if (!injected_tools) {
          if (!m.content.empty()) out += "\n\n";
          out += hermes_tools_block;
          injected_tools = true;
        }
        out += "<|im_end|>";
      } else if (m.role == "assistant" || m.role == "model") {
        if (!injected_tools) {
          out += "<|im_start|>system<|im_sep|>" + hermes_tools_block + "<|im_end|>";
          injected_tools = true;
        }
        out += "<|im_start|>assistant<|im_sep|>" + format_generic_assistant_body(m) + "<|im_end|>";
      } else if (m.role == "tool") {
        if (!injected_tools) {
          out += "<|im_start|>system<|im_sep|>" + hermes_tools_block + "<|im_end|>";
          injected_tools = true;
        }
        out += "<|im_start|>user<|im_sep|>" + format_generic_tool_response(m, messages) + "<|im_end|>";
      } else {
        if (!injected_tools) {
          out += "<|im_start|>system<|im_sep|>" + hermes_tools_block + "<|im_end|>";
          injected_tools = true;
        }
        out += "<|im_start|>" + m.role + "<|im_sep|>" + m.content + "<|im_end|>";
      }
    }
    if (!injected_tools) {
      out += "<|im_start|>system<|im_sep|>" + hermes_tools_block + "<|im_end|>";
    }
    out += "<|im_start|>assistant<|im_sep|>";
    return out;
  }

  if (style == ChatTemplateStyle::Phi3) {
    bool injected_tools = !tools_active;
    for (const auto& m : messages) {
      if (m.role == "system" || m.role == "developer") {
        out += "<|system|>\n" + m.content;
        if (!injected_tools) {
          if (!m.content.empty()) out += "\n\n";
          out += hermes_tools_block;
          injected_tools = true;
        }
        out += "<|end|>\n";
      } else if (m.role == "assistant" || m.role == "model") {
        if (!injected_tools) {
          out += "<|system|>\n" + hermes_tools_block + "<|end|>\n";
          injected_tools = true;
        }
        out += "<|assistant|>\n" + format_generic_assistant_body(m) + "<|end|>\n";
      } else if (m.role == "tool") {
        if (!injected_tools) {
          out += "<|system|>\n" + hermes_tools_block + "<|end|>\n";
          injected_tools = true;
        }
        out += "<|user|>\n" + format_generic_tool_response(m, messages) + "<|end|>\n";
      } else {
        if (!injected_tools) {
          out += "<|system|>\n" + hermes_tools_block + "<|end|>\n";
          injected_tools = true;
        }
        out += "<|user|>\n" + m.content + "<|end|>\n";
      }
    }
    if (!injected_tools) {
      out += "<|system|>\n" + hermes_tools_block + "<|end|>\n";
    }
    out += "<|assistant|>\n";
    return out;
  }

  if (style == ChatTemplateStyle::Llama3) {
    bool injected_tools = !tools_active;
    for (const auto& m : messages) {
      if (m.role == "system" || m.role == "developer") {
        out += "<|start_header_id|>system<|end_header_id|>\n\n" + m.content;
        if (!injected_tools) {
          if (!m.content.empty()) out += "\n\n";
          out += hermes_tools_block;
          injected_tools = true;
        }
        out += "<|eot_id|>";
      } else if (m.role == "assistant" || m.role == "model") {
        if (!injected_tools) {
          out += "<|start_header_id|>system<|end_header_id|>\n\n" + hermes_tools_block + "<|eot_id|>";
          injected_tools = true;
        }
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n" + format_generic_assistant_body(m) + "<|eot_id|>";
      } else if (m.role == "tool") {
        if (!injected_tools) {
          out += "<|start_header_id|>system<|end_header_id|>\n\n" + hermes_tools_block + "<|eot_id|>";
          injected_tools = true;
        }
        out += "<|start_header_id|>ipython<|end_header_id|>\n\n" + format_generic_tool_response(m, messages) + "<|eot_id|>";
      } else {
        if (!injected_tools) {
          out += "<|start_header_id|>system<|end_header_id|>\n\n" + hermes_tools_block + "<|eot_id|>";
          injected_tools = true;
        }
        out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
      }
    }
    if (!injected_tools) {
      out += "<|start_header_id|>system<|end_header_id|>\n\n" + hermes_tools_block + "<|eot_id|>";
    }
    out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return out;
  }

  // Qwen / Generic ChatML:
  bool injected_tools = !tools_active;
  for (const auto& m : messages) {
    if (m.role == "system" || m.role == "developer") {
      out += "<|im_start|>system\n" + m.content;
      if (!injected_tools) {
        if (!m.content.empty()) out += "\n\n";
        out += hermes_tools_block;
        injected_tools = true;
      }
      out += "<|im_end|>\n";
    } else if (m.role == "assistant" || m.role == "model") {
      if (!injected_tools) {
        out += "<|im_start|>system\n" + hermes_tools_block + "<|im_end|>\n";
        injected_tools = true;
      }
      out += "<|im_start|>assistant\n" + format_generic_assistant_body(m) + "<|im_end|>\n";
    } else if (m.role == "tool") {
      if (!injected_tools) {
        out += "<|im_start|>system\n" + hermes_tools_block + "<|im_end|>\n";
        injected_tools = true;
      }
      out += "<|im_start|>user\n" + format_generic_tool_response(m, messages) + "<|im_end|>\n";
    } else {
      if (!injected_tools) {
        out += "<|im_start|>system\n" + hermes_tools_block + "<|im_end|>\n";
        injected_tools = true;
      }
      out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
  }
  if (!injected_tools) {
    out += "<|im_start|>system\n" + hermes_tools_block + "<|im_end|>\n";
  }
  out += (style == ChatTemplateStyle::Qwen3 && !enable_thinking)
             ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
             : "<|im_start|>assistant\n";
  return out;
}

std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking,
                                 std::string_view reasoning_effort) {
  ChatFormatOptions opts;
  opts.enable_thinking = enable_thinking;
  opts.reasoning_effort = std::string(reasoning_effort);
  return format_chat_messages(family, messages, opts, nullptr);
}

std::vector<ToolCall> parse_atem_function_calls(std::string_view text,
                                                const std::vector<ToolDef>& tools,
                                                std::string_view fallback_tool_name) {
  std::vector<ToolCall> calls;
  size_t pos = 0;
  static constexpr std::string_view kInvOpen = "<atem:invoke";
  static constexpr std::string_view kInvClose = "</atem:invoke>";
  static constexpr std::string_view kParamOpen = "<atem:parameter";
  static constexpr std::string_view kParamClose = "</atem:parameter>";

  while (pos < text.size()) {
    const size_t inv_pos = text.find(kInvOpen, pos);
    if (inv_pos == std::string_view::npos) break;
    const size_t tag_end = text.find('>', inv_pos + kInvOpen.size());
    if (tag_end == std::string_view::npos) break;

    const std::string_view inv_attrs = text.substr(inv_pos + kInvOpen.size(), tag_end - (inv_pos + kInvOpen.size()));
    std::string fn_name;
    (void)extract_attr_value(inv_attrs, "name", fn_name);
    if (fn_name.empty()) fn_name = std::string(fallback_tool_name);

    const bool self_closing = (tag_end > inv_pos && text[tag_end - 1] == '/');
    size_t body_end = tag_end + 1;
    std::string_view body;
    if (!self_closing) {
      const size_t close_pos = text.find(kInvClose, tag_end + 1);
      if (close_pos == std::string_view::npos) {
        // Incomplete/truncated `<atem:invoke>` (e.g. hit `max_tokens`): never fabricate a partial tool call!
        break;
      }
      body = text.substr(tag_end + 1, close_pos - (tag_end + 1));
      body_end = close_pos + kInvClose.size();
    }

    const ToolDef* tdef = find_tool_def(tools, fn_name);
    const JsonValue* props_obj = (tdef && tdef->parameters.is_object()) ? tdef->parameters.find("properties") : nullptr;

    JsonValue args_obj;
    args_obj.kind = JsonValue::Kind::Object;

    size_t ppos = 0;
    bool invoke_truncated = false;
    while (ppos < body.size()) {
      const size_t p_open = body.find(kParamOpen, ppos);
      if (p_open == std::string_view::npos) break;
      const size_t p_gt = body.find('>', p_open + kParamOpen.size());
      if (p_gt == std::string_view::npos) {
        invoke_truncated = true;
        break;
      }

      const std::string_view p_attrs = body.substr(p_open + kParamOpen.size(), p_gt - (p_open + kParamOpen.size()));
      std::string pname;
      (void)extract_attr_value(p_attrs, "name", pname);

      const bool p_self_closing = (p_gt > p_open && body[p_gt - 1] == '/');
      std::string_view raw_val;
      if (p_self_closing) {
        ppos = p_gt + 1;
      } else {
        const size_t p_close = body.find(kParamClose, p_gt + 1);
        if (p_close == std::string_view::npos) {
          invoke_truncated = true;
          break;
        }
        raw_val = body.substr(p_gt + 1, p_close - (p_gt + 1));
        ppos = p_close + kParamClose.size();
      }
      if (!pname.empty()) {
        const JsonValue* pschema = (props_obj && props_obj->is_object()) ? props_obj->find(pname) : nullptr;
        args_obj.obj.emplace_back(std::move(pname), coerce_atem_param_value(raw_val, pschema));
      }
    }

    if (!invoke_truncated && !fn_name.empty()) {
      ToolCall tc;
      tc.name = std::move(fn_name);
      tc.arguments = args_obj.dump();
      calls.push_back(std::move(tc));
    }
    pos = body_end;
  }

  // Fallback for fine-tuned / uncensored variants that emit raw JSON arguments inside `to=<tool_name>`.
  if (calls.empty() && !fallback_tool_name.empty()) {
    const std::string_view tr = trim_sv(text);
    if (!tr.empty() && tr.front() == '{') {
      try {
        const JsonValue parsed = JsonValue::parse(tr);
        if (parsed.is_object()) {
          ToolCall tc;
          tc.name = std::string(fallback_tool_name);
          tc.arguments = parsed.dump();
          calls.push_back(std::move(tc));
        }
      } catch (...) {}
    }
  }

  return calls;
}

MuseOutputStreamParser::MuseOutputStreamParser(const tok::Tokenizer& tok,
                                               int32_t start_tok_id,
                                               int32_t eom_tok_id,
                                               int32_t msg_tok_id,
                                               MuseInitialChannel init_channel,
                                               std::string init_tool_name,
                                               std::vector<ToolDef> tools,
                                               bool tools_enabled,
                                               ToolChoiceMode tool_choice,
                                               std::string forced_tool_name,
                                               bool parallel_tool_calls)
    : tok_(tok),
      dec_(tok),
      start_tok_id_(start_tok_id),
      eom_tok_id_(eom_tok_id),
      msg_tok_id_(msg_tok_id),
      tools_(std::move(tools)),
      tools_enabled_(tools_enabled && tool_choice != ToolChoiceMode::None),
      tool_choice_(tool_choice),
      forced_tool_name_(std::move(forced_tool_name)),
      parallel_tool_calls_(parallel_tool_calls),
      tool_name_(std::move(init_tool_name)) {
  switch (init_channel) {
    case MuseInitialChannel::Header: mode_ = Mode::Header; break;
    case MuseInitialChannel::Self:   mode_ = Mode::BodySelf; break;
    case MuseInitialChannel::User:   mode_ = Mode::BodyUser; break;
    case MuseInitialChannel::Tool:   mode_ = tools_enabled_ ? Mode::BodyTool : Mode::Discard; break;
  }
}

void MuseOutputStreamParser::emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out) {
  for (auto& tc : parsed) {
    if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) break;
    if (!is_tool_call_permitted(tc.name, tools_, tools_enabled_, tool_choice_, forced_tool_name_)) continue;
    ++emitted_tool_calls_;
    out.tool_calls.push_back(std::move(tc));
  }
}

void MuseOutputStreamParser::apply_header(std::string_view hdr) {
  std::string_view recipient;
  const size_t to_pos = hdr.find("to=");
  if (to_pos != std::string_view::npos) {
    recipient = trim_sv(hdr.substr(to_pos + 3));
    // Stop at first whitespace if trailing tokens exist.
    size_t sp = 0;
    while (sp < recipient.size() && !std::isspace(static_cast<unsigned char>(recipient[sp]))) ++sp;
    recipient = recipient.substr(0, sp);
  }
  tool_name_.clear();
  tool_body_.clear();
  reasoning_seg_started_ = false;
  content_seg_started_ = false;

  if (recipient == "self" || recipient == "thought" || recipient == "thinking") {
    mode_ = Mode::BodySelf;
  } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
    mode_ = Mode::BodyUser;
  } else if (tools_enabled_) {
    mode_ = Mode::BodyTool;
    tool_name_ = std::string(recipient);
  } else {
    // Tools are disabled (`tool_choice: "none"` or no tools): silently discard until next segment boundary
    // so raw ATEM XML leaks into NEITHER `content_delta` NOR `reasoning_delta` NOR `tool_calls`.
    mode_ = Mode::Discard;
  }
}

void MuseOutputStreamParser::emit_user_text(std::string_view text, MuseParsedChunk& out, bool final_flush) {
  auto append_content = [&](std::string_view s) {
    if (s.empty()) return;
    if (!content_seg_started_ && has_emitted_content_) {
      out.content_delta += "\n";
    }
    out.content_delta.append(s);
    has_emitted_content_ = true;
    content_seg_started_ = true;
  };

  if (!tools_enabled_) {
    append_content(text);
    return;
  }

  atem_hold_.append(text);
  static constexpr std::string_view kOpenTag1 = "<atem:function_calls>";
  static constexpr std::string_view kOpenTag2 = "<atem:invoke";
  static constexpr std::string_view kCloseTag1 = "</atem:function_calls>";
  static constexpr std::string_view kCloseTag2 = "</atem:invoke>";

  while (!atem_hold_.empty()) {
    if (in_inline_atem_) {
      size_t cpos = atem_hold_.find(kCloseTag1);
      size_t clen = kCloseTag1.size();
      if (cpos == std::string::npos && atem_hold_.find(kOpenTag1) == std::string::npos) {
        cpos = atem_hold_.find(kCloseTag2);
        clen = kCloseTag2.size();
      }
      if (cpos != std::string::npos) {
        const std::string block = atem_hold_.substr(0, cpos + clen);
        atem_hold_.erase(0, cpos + clen);
        in_inline_atem_ = false;
        auto parsed = parse_atem_function_calls(block, tools_, "");
        emit_parsed_tool_calls(parsed, out);
        continue;
      }
      if (final_flush) {
        auto parsed = parse_atem_function_calls(atem_hold_, tools_, "");
        emit_parsed_tool_calls(parsed, out);
        atem_hold_.clear();
        in_inline_atem_ = false;
      }
      return;
    }

    const size_t p1 = atem_hold_.find(kOpenTag1);
    const size_t p2 = atem_hold_.find(kOpenTag2);
    const size_t pos = std::min(p1, p2);
    if (pos != std::string::npos) {
      if (pos > 0) append_content(std::string_view(atem_hold_).substr(0, pos));
      atem_hold_.erase(0, pos);
      in_inline_atem_ = true;
      continue;
    }

    if (final_flush) {
      append_content(atem_hold_);
      atem_hold_.clear();
      return;
    }

    // Hold back only the shortest suffix that could start `<atem:function_calls>` or `<atem:invoke`.
    size_t hold = 0;
    for (std::string_view tag : {kOpenTag1, kOpenTag2}) {
      const size_t lim = std::min(atem_hold_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(atem_hold_.data() + (atem_hold_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    }
    const size_t safe = atem_hold_.size() - hold;
    if (safe > 0) {
      append_content(std::string_view(atem_hold_).substr(0, safe));
      atem_hold_.erase(0, safe);
    }
    return;
  }
}

void MuseOutputStreamParser::flush_segment_body(MuseParsedChunk& out) {
  const std::string rem = dec_.flush();
  if (mode_ == Mode::Header) {
    header_buf_ += rem;
    return;
  }
  if (mode_ == Mode::Discard) {
    return;
  }
  if (mode_ == Mode::BodySelf) {
    if (!rem.empty()) {
      if (!reasoning_seg_started_ && has_emitted_reasoning_) out.reasoning_delta += "\n\n";
      out.reasoning_delta += rem;
      has_emitted_reasoning_ = true;
      reasoning_seg_started_ = true;
    }
    return;
  }
  if (mode_ == Mode::BodyTool) {
    tool_body_ += rem;
    if (!tool_body_.empty()) {
      auto parsed = parse_atem_function_calls(tool_body_, tools_, tool_name_);
      emit_parsed_tool_calls(parsed, out);
    }
    tool_body_.clear();
    tool_name_.clear();
    return;
  }
  emit_user_text(rem, out, /*final_flush=*/true);
}

void MuseOutputStreamParser::push_token(int32_t tok_id, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (eom_tok_id_ >= 0 && tok_id == eom_tok_id_) {
    flush_segment_body(out);
    mode_ = Mode::Header;
    header_buf_.clear();
    return;
  }
  if (start_tok_id_ >= 0 && tok_id == start_tok_id_) {
    if (mode_ != Mode::Header) {
      flush_segment_body(out);
    } else {
      (void)dec_.flush();
    }
    mode_ = Mode::Header;
    header_buf_.clear();
    return;
  }
  if (msg_tok_id_ >= 0 && tok_id == msg_tok_id_) {
    if (mode_ == Mode::Header) {
      header_buf_ += dec_.flush();
      apply_header(header_buf_);
      header_buf_.clear();
    }
    return;
  }

  const std::string piece = dec_.push(tok_id, /*skip_special=*/true);
  if (piece.empty()) return;

  if (mode_ == Mode::Header) {
    header_buf_ += piece;
    if (header_buf_.size() > 160) {
      // Safety fallback if a model never emits `<|message|>`.
      const std::string spilled = std::move(header_buf_);
      header_buf_.clear();
      mode_ = Mode::BodyUser;
      emit_user_text(spilled, out, /*final_flush=*/false);
    }
    return;
  }
  if (mode_ == Mode::Discard) {
    return;
  }
  if (mode_ == Mode::BodySelf) {
    if (!reasoning_seg_started_ && has_emitted_reasoning_) {
      out.reasoning_delta += "\n\n";
    }
    out.reasoning_delta += piece;
    has_emitted_reasoning_ = true;
    reasoning_seg_started_ = true;
    return;
  }
  if (mode_ == Mode::BodyTool) {
    tool_body_ += piece;
    return;
  }
  emit_user_text(piece, out, /*final_flush=*/false);
}

void MuseOutputStreamParser::finish(MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  flush_segment_body(out);
  header_buf_.clear();
}

std::vector<ToolCall> parse_json_tool_calls(std::string_view text) {
  std::vector<ToolCall> out;
  std::string_view sv = trim_sv(text);
  // Strip optional markdown fence inside `<tool_call>...</tool_call>`
  if (sv.starts_with("```")) {
    const size_t nl = sv.find('\n');
    if (nl != std::string_view::npos) {
      sv.remove_prefix(nl + 1);
      sv = trim_sv(sv);
      if (sv.ends_with("```")) {
        sv.remove_suffix(3);
        sv = trim_sv(sv);
      }
    }
  }
  if (sv.empty()) return out;
  try {
    const JsonValue root = JsonValue::parse(sv);
    if (root.is_object()) {
      ToolCall tc;
      if (extract_one_json_tool_call(root, tc)) out.push_back(std::move(tc));
    } else if (root.is_array()) {
      for (const auto& elem : root.arr) {
        ToolCall tc;
        if (extract_one_json_tool_call(elem, tc)) out.push_back(std::move(tc));
      }
    }
  } catch (...) {}
  return out;
}

namespace {

class Gemma4CallParser {
 public:
  explicit Gemma4CallParser(std::string_view src) : s_(src) {}

  bool parse_call(ToolCall& out_tc) {
    skip_ws();
    if (!s_.substr(pos_).starts_with("call:")) return false;
    pos_ += 5;
    const size_t name_start = pos_;
    while (pos_ < s_.size() && s_[pos_] != '{' && !std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
    const std::string_view fn_name = trim_sv(s_.substr(name_start, pos_ - name_start));
    if (fn_name.empty()) return false;
    skip_ws();
    if (pos_ >= s_.size() || s_[pos_] != '{') return false;
    JsonValue args_obj;
    if (!parse_object(args_obj, 0)) return false;
    skip_ws();
    if (pos_ != s_.size()) return false;
    out_tc = ToolCall{};
    out_tc.name = std::string(fn_name);
    out_tc.arguments = args_obj.dump();
    return true;
  }

 private:
  static constexpr std::string_view kEscQuote = "<|\"|>";

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
      else break;
    }
  }

  static bool is_delim_or_ws(char c) {
    return c == ',' || c == '}' || c == ']' || c == ' ' || c == '\t' || c == '\r' || c == '\n';
  }

  bool parse_esc_string(std::string& out) {
    if (!s_.substr(pos_).starts_with(kEscQuote)) return false;
    pos_ += kEscQuote.size();
    const size_t close = s_.find(kEscQuote, pos_);
    if (close == std::string_view::npos) return false;
    out.assign(s_.substr(pos_, close - pos_));
    pos_ = close + kEscQuote.size();
    return true;
  }

  bool parse_json_string(std::string& out) {
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    const size_t start = pos_;
    ++pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '\\') {
        if (pos_ >= s_.size()) return false;
        ++pos_;
      } else if (c == '"') {
        try {
          const JsonValue v = JsonValue::parse(s_.substr(start, pos_ - start));
          if (!v.is_string()) return false;
          out = v.str;
          return true;
        } catch (...) {
          return false;
        }
      }
    }
    return false;
  }

  bool parse_key(std::string& out) {
    skip_ws();
    if (pos_ >= s_.size()) return false;
    if (s_.substr(pos_).starts_with(kEscQuote)) {
      return parse_esc_string(out);
    }
    if (s_[pos_] == '"') {
      return parse_json_string(out);
    }
    const size_t start = pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ':' || c == '{' || c == '}' || c == '[' || c == ']' || c == ',') break;
      ++pos_;
    }
    const std::string_view k = trim_sv(s_.substr(start, pos_ - start));
    if (k.empty()) return false;
    out.assign(k);
    return true;
  }

  bool parse_object(JsonValue& out, int depth) {
    if (depth > 128 || pos_ >= s_.size() || s_[pos_] != '{') return false;
    ++pos_;
    out = JsonValue{};
    out.kind = JsonValue::Kind::Object;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (pos_ < s_.size()) {
      std::string key;
      if (!parse_key(key)) return false;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') return false;
      ++pos_;
      JsonValue val;
      if (!parse_value(val, depth + 1)) return false;
      out.obj.emplace_back(std::move(key), std::move(val));
      skip_ws();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == '}') {
        ++pos_;
        return true;
      }
      if (s_[pos_] != ',') return false;
      ++pos_;
      skip_ws();
    }
    return false;
  }

  bool parse_array(JsonValue& out, int depth) {
    if (depth > 128 || pos_ >= s_.size() || s_[pos_] != '[') return false;
    ++pos_;
    out = JsonValue{};
    out.kind = JsonValue::Kind::Array;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (pos_ < s_.size()) {
      JsonValue elem;
      if (!parse_value(elem, depth + 1)) return false;
      out.arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == ']') {
        ++pos_;
        return true;
      }
      if (s_[pos_] != ',') return false;
      ++pos_;
      skip_ws();
    }
    return false;
  }

  bool parse_value(JsonValue& out, int depth) {
    if (depth > 128) return false;
    skip_ws();
    if (pos_ >= s_.size()) return false;
    if (s_.substr(pos_).starts_with(kEscQuote)) {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_esc_string(out.str);
    }
    const char c = s_[pos_];
    if (c == '"') {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_json_string(out.str);
    }
    if (c == '{') return parse_object(out, depth);
    if (c == '[') return parse_array(out, depth);
    if (s_.substr(pos_).starts_with("true") &&
        (pos_ + 4 == s_.size() || is_delim_or_ws(s_[pos_ + 4]))) {
      pos_ += 4;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Bool;
      out.b = true;
      return true;
    }
    if (s_.substr(pos_).starts_with("false") &&
        (pos_ + 5 == s_.size() || is_delim_or_ws(s_[pos_ + 5]))) {
      pos_ += 5;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Bool;
      out.b = false;
      return true;
    }
    if (s_.substr(pos_).starts_with("null") &&
        (pos_ + 4 == s_.size() || is_delim_or_ws(s_[pos_ + 4]))) {
      pos_ += 4;
      out = JsonValue{};
      return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      const size_t start = pos_;
      while (pos_ < s_.size() && !is_delim_or_ws(s_[pos_])) ++pos_;
      return parse_strict_json_number_sv(s_.substr(start, pos_ - start), out);
    }
    return false;
  }

  std::string_view s_;
  size_t pos_ = 0;
};

}  // namespace

std::vector<ToolCall> parse_gemma4_tool_calls(std::string_view text) {
  std::vector<ToolCall> out;
  const std::string_view tr = trim_sv(text);
  if (tr.empty()) return out;
  ToolCall tc;
  Gemma4CallParser parser(tr);
  if (parser.parse_call(tc)) {
    out.push_back(std::move(tc));
    return out;
  }
  if (tr.front() == '{' || tr.front() == '[') {
    return parse_json_tool_calls(tr);
  }
  return out;
}

Gemma4OutputStreamParser::Gemma4OutputStreamParser(const tok::Tokenizer* tok,
                                                   Gemma4ControlTokens ctrl,
                                                   bool parse_channels,
                                                   bool initial_in_thought,
                                                   std::vector<ToolDef> tools,
                                                   bool tools_enabled,
                                                   ToolChoiceMode tool_choice,
                                                   std::string forced_tool_name,
                                                   bool parallel_tool_calls)
    : dec_(tok ? std::make_unique<tok::StreamDecoder>(*tok) : nullptr),
      ctrl_(ctrl),
      parse_channels_(parse_channels),
      tools_(std::move(tools)),
      tools_enabled_(tools_enabled && tool_choice != ToolChoiceMode::None),
      tool_choice_(tool_choice),
      forced_tool_name_(std::move(forced_tool_name)),
      parallel_tool_calls_(parallel_tool_calls),
      state_((parse_channels && initial_in_thought) ? State::Thought : State::Content) {}

void Gemma4OutputStreamParser::emit_content(std::string_view s, MuseParsedChunk& out) {
  if (trim_leading_content_nl_) {
    size_t skip = 0;
    while (skip < s.size() && (s[skip] == '\r' || s[skip] == '\n')) ++skip;
    s.remove_prefix(skip);
    if (!s.empty()) trim_leading_content_nl_ = false;
  }
  if (s.empty()) return;
  out.content_delta.append(s);
  has_emitted_content_ = true;
}

void Gemma4OutputStreamParser::emit_reasoning(std::string_view s, MuseParsedChunk& out) {
  if (s.empty()) return;
  if (!reasoning_seg_started_ && has_emitted_reasoning_) {
    out.reasoning_delta += "\n\n";
  }
  out.reasoning_delta.append(s);
  has_emitted_reasoning_ = true;
  reasoning_seg_started_ = true;
}

void Gemma4OutputStreamParser::emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out) {
  for (auto& tc : parsed) {
    if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) break;
    if (!is_tool_call_permitted(tc.name, tools_, tools_enabled_, tool_choice_, forced_tool_name_)) continue;
    ++emitted_tool_calls_;
    out.tool_calls.push_back(std::move(tc));
  }
}

void Gemma4OutputStreamParser::process(MuseParsedChunk& out, bool final_flush) {
  static constexpr std::string_view kChanOpen = "<|channel>";
  static constexpr std::string_view kChanClose = "<channel|>";
  static constexpr std::string_view kToolOpen = "<|tool_call>";
  static constexpr std::string_view kToolClose = "<tool_call|>";
  static constexpr std::string_view kRespOpen = "<|tool_response>";
  static constexpr std::string_view kRespClose = "<tool_response|>";
  static constexpr size_t kMaxToolBodyBytes = 256u * 1024u;

  while (!buf_.empty()) {
    if (state_ == State::ChannelName) {
      const size_t nl = buf_.find('\n');
      const size_t cpos = buf_.find(kChanClose);
      if (cpos != std::string::npos && (nl == std::string::npos || cpos < nl)) {
        // Empty channel like `<|channel>thought<channel|>` without newline.
        buf_.erase(0, cpos + kChanClose.size());
        state_ = State::Content;
        continue;
      }
      if (nl != std::string::npos) {
        const std::string cname = ascii_lower(trim_sv(std::string_view(buf_).substr(0, nl)));
        buf_.erase(0, nl + 1);
        if (cname.empty() || cname == "thought" || cname == "thinking" ||
            cname == "reasoning" || cname == "analysis") {
          state_ = State::Thought;
          reasoning_seg_started_ = false;
        } else {
          state_ = State::ChannelOther;
        }
        continue;
      }
      if (final_flush) {
        // Truncated channel header: discard cleanly so raw header never leaks into content.
        buf_.clear();
        state_ = State::Content;
        return;
      }
      if (buf_.size() > 64) {
        // Safety fallback: treat oversized channel header as thought to prevent leakage into content.
        state_ = State::Thought;
        reasoning_seg_started_ = false;
        continue;
      }
      return;
    }

    if (state_ == State::Thought || state_ == State::ChannelOther) {
      const bool is_thought = (state_ == State::Thought);
      const size_t cpos = buf_.find(kChanClose);
      if (cpos != std::string::npos) {
        if (cpos > 0) {
          const std::string_view seg = std::string_view(buf_).substr(0, cpos);
          if (is_thought) emit_reasoning(seg, out);
          else emit_content(seg, out);
        }
        buf_.erase(0, cpos + kChanClose.size());
        state_ = State::Content;
        if (is_thought) {
          reasoning_seg_started_ = false;
          trim_leading_content_nl_ = true;
        }
        continue;
      }
      if (final_flush) {
        if (is_thought) emit_reasoning(buf_, out);
        else emit_content(buf_, out);
        buf_.clear();
        return;
      }
      size_t hold = 0;
      const size_t lim = std::min(buf_.size(), kChanClose.size() - 1);
      for (size_t h = lim; h > 0; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), kChanClose.data(), h) == 0) {
          hold = h;
          break;
        }
      }
      const size_t safe = buf_.size() - hold;
      if (safe > 0) {
        const std::string_view seg = std::string_view(buf_).substr(0, safe);
        if (is_thought) emit_reasoning(seg, out);
        else emit_content(seg, out);
        buf_.erase(0, safe);
      }
      return;
    }

    if (state_ == State::ToolCall) {
      const size_t cpos = buf_.find(kToolClose);
      if (cpos != std::string::npos) {
        const std::string body = buf_.substr(0, cpos);
        buf_.erase(0, cpos + kToolClose.size());
        if (tools_enabled_) {
          auto parsed = parse_gemma4_tool_calls(body);
          emit_parsed_tool_calls(parsed, out);
        }
        state_ = State::Content;
        if (!has_emitted_content_) trim_leading_content_nl_ = true;
        continue;
      }
      if (final_flush || buf_.size() > kMaxToolBodyBytes) {
        // Incomplete/truncated `<|tool_call>` (e.g. hit `max_tokens`): discard cleanly.
        buf_.clear();
        state_ = State::Content;
      }
      return;
    }

    if (state_ == State::DiscardToolResp) {
      const size_t cpos = buf_.find(kRespClose);
      if (cpos != std::string::npos) {
        buf_.erase(0, cpos + kRespClose.size());
        state_ = State::Content;
        continue;
      }
      if (final_flush) {
        buf_.clear();
        state_ = State::Content;
        return;
      }
      const size_t keep = std::min(buf_.size(), kRespClose.size() - 1);
      if (buf_.size() > keep) {
        buf_.erase(0, buf_.size() - keep);
      }
      return;
    }

    // State::Content: locate earliest active Gemma 4 control marker.
    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    State next_state = State::Content;
    auto check_open = [&](std::string_view tag, State st) {
      const size_t p = buf_.find(tag);
      if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
        best_pos = p;
        best_len = tag.size();
        next_state = st;
      }
    };
    if (parse_channels_) {
      check_open(kChanOpen, State::ChannelName);
    }
    check_open(kToolOpen, State::ToolCall);
    check_open(kRespOpen, State::DiscardToolResp);

    if (best_pos != std::string::npos) {
      if (best_pos > 0) emit_content(std::string_view(buf_).substr(0, best_pos), out);
      buf_.erase(0, best_pos + best_len);
      state_ = next_state;
      continue;
    }

    if (final_flush) {
      emit_content(buf_, out);
      buf_.clear();
      return;
    }

    size_t hold = 0;
    auto check_hold = [&](std::string_view tag) {
      const size_t lim = std::min(buf_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    };
    if (parse_channels_) check_hold(kChanOpen);
    check_hold(kToolOpen);
    check_hold(kRespOpen);

    const size_t safe = buf_.size() - hold;
    if (safe > 0) {
      emit_content(std::string_view(buf_).substr(0, safe), out);
      buf_.erase(0, safe);
    }
    return;
  }
}

void Gemma4OutputStreamParser::push_token(int32_t tok_id, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  std::string_view ctrl_str;
  if (ctrl_.channel_open_id >= 0 && tok_id == ctrl_.channel_open_id) ctrl_str = "<|channel>";
  else if (ctrl_.channel_close_id >= 0 && tok_id == ctrl_.channel_close_id) ctrl_str = "<channel|>";
  else if (ctrl_.tool_call_open_id >= 0 && tok_id == ctrl_.tool_call_open_id) ctrl_str = "<|tool_call>";
  else if (ctrl_.tool_call_close_id >= 0 && tok_id == ctrl_.tool_call_close_id) ctrl_str = "<tool_call|>";
  else if (ctrl_.tool_resp_open_id >= 0 && tok_id == ctrl_.tool_resp_open_id) ctrl_str = "<|tool_response>";
  else if (ctrl_.tool_resp_close_id >= 0 && tok_id == ctrl_.tool_resp_close_id) ctrl_str = "<tool_response|>";
  else if (ctrl_.quote_escape_id >= 0 && tok_id == ctrl_.quote_escape_id) ctrl_str = "<|\"|>";

  if (!ctrl_str.empty()) {
    if (dec_) {
      const std::string pre = dec_->flush();
      if (!pre.empty()) buf_.append(pre);
    }
    buf_.append(ctrl_str);
    process(out, /*final_flush=*/false);
    return;
  }

  if (!dec_) return;
  const std::string piece = dec_->push(tok_id, /*skip_special=*/true);
  if (piece.empty()) return;
  buf_.append(piece);
  process(out, /*final_flush=*/false);
}

void Gemma4OutputStreamParser::push_text(std::string_view text, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (text.empty()) return;
  buf_.append(text);
  process(out, /*final_flush=*/false);
}

void Gemma4OutputStreamParser::finish(MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (dec_) {
    const std::string rem = dec_->flush();
    if (!rem.empty()) buf_.append(rem);
  }
  process(out, /*final_flush=*/true);
}

TagOutputStreamParser::TagOutputStreamParser(bool parse_think_tags,
                                             bool initial_in_think,
                                             std::vector<ToolDef> tools,
                                             bool tools_enabled,
                                             ToolChoiceMode tool_choice,
                                             std::string forced_tool_name,
                                             bool parallel_tool_calls)
    : parse_think_tags_(parse_think_tags),
      tools_(std::move(tools)),
      tools_enabled_(tools_enabled && tool_choice != ToolChoiceMode::None),
      tool_choice_(tool_choice),
      forced_tool_name_(std::move(forced_tool_name)),
      parallel_tool_calls_(parallel_tool_calls),
      state_((parse_think_tags && initial_in_think) ? State::Think : State::Content) {}

void TagOutputStreamParser::emit_content(std::string_view s, MuseParsedChunk& out) {
  if (trim_leading_content_nl_) {
    size_t skip = 0;
    while (skip < s.size() && (s[skip] == '\r' || s[skip] == '\n')) ++skip;
    s.remove_prefix(skip);
    if (!s.empty()) trim_leading_content_nl_ = false;
  }
  if (s.empty()) return;
  out.content_delta.append(s);
  has_emitted_content_ = true;
}

void TagOutputStreamParser::emit_reasoning(std::string_view s, MuseParsedChunk& out) {
  if (s.empty()) return;
  if (!reasoning_seg_started_ && has_emitted_reasoning_) {
    out.reasoning_delta += "\n\n";
  }
  out.reasoning_delta.append(s);
  has_emitted_reasoning_ = true;
  reasoning_seg_started_ = true;
}

void TagOutputStreamParser::emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out) {
  for (auto& tc : parsed) {
    if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) break;
    if (!is_tool_call_permitted(tc.name, tools_, tools_enabled_, tool_choice_, forced_tool_name_)) continue;
    ++emitted_tool_calls_;
    out.tool_calls.push_back(std::move(tc));
  }
}

void TagOutputStreamParser::process(MuseParsedChunk& out, bool final_flush) {
  static constexpr std::string_view kThinkOpen = "<think>";
  static constexpr std::string_view kThoughtOpen = "<thought>";
  static constexpr std::string_view kToolOpen = "<tool_call>";
  static constexpr std::string_view kToolClose = "</tool_call>";
  static constexpr size_t kMaxToolBodyBytes = 256u * 1024u;

  while (!buf_.empty()) {
    if (state_ == State::Think) {
      const size_t cpos = buf_.find(think_close_tag_);
      if (cpos != std::string::npos) {
        if (cpos > 0) emit_reasoning(std::string_view(buf_).substr(0, cpos), out);
        buf_.erase(0, cpos + think_close_tag_.size());
        state_ = State::Content;
        reasoning_seg_started_ = false;
        trim_leading_content_nl_ = true;
        continue;
      }
      if (final_flush) {
        emit_reasoning(buf_, out);
        buf_.clear();
        return;
      }
      size_t hold = 0;
      const size_t lim = std::min(buf_.size(), think_close_tag_.size() - 1);
      for (size_t h = lim; h > 0; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), think_close_tag_.data(), h) == 0) {
          hold = h;
          break;
        }
      }
      const size_t safe = buf_.size() - hold;
      if (safe > 0) {
        emit_reasoning(std::string_view(buf_).substr(0, safe), out);
        buf_.erase(0, safe);
      }
      return;
    }

    if (state_ == State::ToolCall) {
      const size_t cpos = buf_.find(kToolClose);
      if (cpos != std::string::npos) {
        const std::string body = buf_.substr(0, cpos);
        buf_.erase(0, cpos + kToolClose.size());
        auto parsed = parse_json_tool_calls(body);
        emit_parsed_tool_calls(parsed, out);
        state_ = State::Content;
        if (!has_emitted_content_) trim_leading_content_nl_ = true;
        continue;
      }
      if (final_flush || buf_.size() > kMaxToolBodyBytes) {
        // Incomplete/truncated `<tool_call>` (e.g. hit `max_tokens`): never fabricate a partial ToolCall!
        buf_.clear();
        state_ = State::Content;
      }
      return;
    }

    // State::Content: locate earliest active opening tag (`<think>`, `<thought>`, `<tool_call>`).
    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    State next_state = State::Content;
    std::string next_close;

    auto check_open = [&](std::string_view tag, State st, std::string_view close_tag) {
      const size_t p = buf_.find(tag);
      if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
        best_pos = p;
        best_len = tag.size();
        next_state = st;
        next_close = std::string(close_tag);
      }
    };
    if (parse_think_tags_) {
      check_open(kThinkOpen, State::Think, "</think>");
      check_open(kThoughtOpen, State::Think, "</thought>");
    }
    if (tools_enabled_) {
      check_open(kToolOpen, State::ToolCall, kToolClose);
    }

    if (best_pos != std::string::npos) {
      if (best_pos > 0) emit_content(std::string_view(buf_).substr(0, best_pos), out);
      buf_.erase(0, best_pos + best_len);
      state_ = next_state;
      if (next_state == State::Think) {
        think_close_tag_ = std::move(next_close);
        reasoning_seg_started_ = false;
      }
      continue;
    }

    if (final_flush) {
      emit_content(buf_, out);
      buf_.clear();
      return;
    }

    size_t hold = 0;
    auto check_hold = [&](std::string_view tag) {
      const size_t lim = std::min(buf_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    };
    if (parse_think_tags_) {
      check_hold(kThinkOpen);
      check_hold(kThoughtOpen);
    }
    if (tools_enabled_) {
      check_hold(kToolOpen);
    }

    const size_t safe = buf_.size() - hold;
    if (safe > 0) {
      emit_content(std::string_view(buf_).substr(0, safe), out);
      buf_.erase(0, safe);
    }
    return;
  }
}

void TagOutputStreamParser::push_text(std::string_view text, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (text.empty()) return;
  buf_.append(text);
  process(out, /*final_flush=*/false);
}

void TagOutputStreamParser::finish(MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  process(out, /*final_flush=*/true);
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

int resolve_default_max_tokens() {
  const char* s = std::getenv("BXD_DEFAULT_MAX_TOKENS");
  if (!s || !*s) s = std::getenv("VXD_DEFAULT_MAX_TOKENS");
  if (s && *s) {
    char* endp = nullptr;
    const long v = std::strtol(s, &endp, 10);
    if (endp != s && (*endp == '\0' || std::isspace(static_cast<unsigned char>(*endp))) && v >= 1) {
      return static_cast<int>(std::min<long>(v, 1048576l));
    }
  }
  return 4096;
}

#if defined(AXD_HAVE_CUDA)

namespace {

constexpr int kMinMaxConcurrentClients = 128;
constexpr size_t kMaxHttpBodyBytes = 64u << 20;
constexpr int kHttpIdleTimeoutMs = 30000;
constexpr int kHttpRecvSliceMs = 1000;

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
void set_socket_timeouts(NativeSock s, int rcv_timeout_ms, int snd_timeout_ms) {
  const DWORD rtv = static_cast<DWORD>(rcv_timeout_ms);
  const DWORD stv = static_cast<DWORD>(snd_timeout_ms);
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rtv), sizeof(rtv));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&stv), sizeof(stv));
}
bool is_recv_timeout_err() {
  const int e = ::WSAGetLastError();
  return e == WSAETIMEDOUT || e == WSAEWOULDBLOCK || e == WSAEINTR;
}
#else
using NativeSock = int;
constexpr NativeSock kInvalidSock = -1;
void close_native_sock(NativeSock s) {
  if (s >= 0) ::close(s);
}
void ensure_sockets_init() {}
void set_socket_timeouts(NativeSock s, int rcv_timeout_ms, int snd_timeout_ms) {
  struct timeval rtv{};
  rtv.tv_sec = rcv_timeout_ms / 1000;
  rtv.tv_usec = (rcv_timeout_ms % 1000) * 1000;
  struct timeval stv{};
  stv.tv_sec = snd_timeout_ms / 1000;
  stv.tv_usec = (snd_timeout_ms % 1000) * 1000;
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
}
bool is_recv_timeout_err() {
  return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
}
#endif

// Interruptible recv() in 1-second slices so graceful shutdown wakes immediately without stalling 30s on idle keep-alive sockets.
ptrdiff_t recv_with_stop(NativeSock s,
                         char* buf,
                         size_t len,
                         const std::atomic<bool>& stop_requested,
                         int max_wait_ms = kHttpIdleTimeoutMs) {
  const auto t0 = std::chrono::steady_clock::now();
  while (true) {
    if (stop_requested.load()) return 0;
#if defined(_WIN32)
    const int n = ::recv(s, buf, static_cast<int>(len), 0);
#else
    const ssize_t n = ::recv(s, buf, len, 0);
#endif
    if (n > 0) return static_cast<ptrdiff_t>(n);
    if (n == 0) return 0;
    if (is_recv_timeout_err()) {
      if (stop_requested.load()) return 0;
      const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
      if (elapsed_ms >= max_wait_ms) return 0;
      continue;
    }
    return -1;
  }
}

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

bool constant_time_equal(std::string_view a, std::string_view b) {
  volatile uint8_t diff = static_cast<uint8_t>(a.size() != b.size());
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    diff |= static_cast<uint8_t>(static_cast<uint8_t>(a[i]) ^ static_cast<uint8_t>(b[i]));
  }
  return diff == 0;
}

bool verify_bearer_auth(std::string_view auth_header, std::string_view expected_key) {
  const std::string_view tr = trim_sv(auth_header);
  if (tr.size() < 7) return false;
  if (ascii_lower(tr.substr(0, 6)) != "bearer") return false;
  if (tr[6] != ' ' && tr[6] != '\t') return false;
  const std::string_view token = trim_sv(tr.substr(7));
  return constant_time_equal(token, expected_key);
}

bool verify_x_api_key_auth(std::string_view x_api_key_header, std::string_view expected_key) {
  const std::string_view tr = trim_sv(x_api_key_header);
  if (tr.empty()) return false;
  return constant_time_equal(tr, expected_key);
}

bool is_socket_disconnected_nonblocking(NativeSock s) {
  if (s == kInvalidSock) return true;
#if defined(_WIN32)
  WSAPOLLFD pfd{};
  pfd.fd = s;
  pfd.events = POLLRDNORM;
  const int prc = ::WSAPoll(&pfd, 1, 0);
  if (prc < 0) return true;
  if (prc == 0) return false;
  if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
  char tmp = 0;
  const int n = ::recv(s, &tmp, 1, MSG_PEEK);
  if (n == 0) return true;
  if (n < 0) {
    const int err = ::WSAGetLastError();
    return (err != WSAEWOULDBLOCK && err != WSAEINPROGRESS);
  }
  return false;
#else
  struct pollfd pfd{};
  pfd.fd = s;
  pfd.events = POLLIN;
  const int prc = ::poll(&pfd, 1, 0);
  if (prc < 0) return (errno != EINTR);
  if (prc == 0) return false;
  if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
  char tmp = 0;
  const ssize_t n = ::recv(s, &tmp, 1, MSG_PEEK | MSG_DONTWAIT);
  if (n == 0) return true;
  if (n < 0) {
    return (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
  }
  return false;
#endif
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string http_version = "HTTP/1.1";
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;

  std::string header(std::string_view key_lower) const {
    for (const auto& kv : headers) {
      if (kv.first == key_lower) return kv.second;
    }
    return {};
  }
};

bool should_http_keep_alive(const HttpRequest& req) {
  const std::string conn = ascii_lower(req.header("connection"));
  if (req.http_version == "HTTP/1.0") {
    return conn.find("keep-alive") != std::string::npos;
  }
  return conn.find("close") == std::string::npos;
}

enum class HttpReadStatus : uint8_t {
  Ok = 0,
  Closed = 1,
  BadRequest = 2,
  PayloadTooLarge = 3,
};

HttpReadStatus read_http_request(NativeSock s,
                                 HttpRequest& req,
                                 std::string& conn_rx_buf,
                                 const std::atomic<bool>& stop_requested) {
  req = HttpRequest{};
  std::string raw = std::move(conn_rx_buf);
  conn_rx_buf.clear();
  if (raw.capacity() < 4096) raw.reserve(4096);
  char buf[8192];
  size_t hdr_end = raw.find("\r\n\r\n");

  while (hdr_end == std::string::npos) {
    if (raw.size() > 65536) return HttpReadStatus::BadRequest;
    const ptrdiff_t n = recv_with_stop(s, buf, sizeof(buf), stop_requested);
    if (n <= 0) return raw.empty() ? HttpReadStatus::Closed : HttpReadStatus::BadRequest;
    raw.append(buf, static_cast<size_t>(n));
    hdr_end = raw.find("\r\n\r\n");
  }

  const std::string_view hdr_block(raw.data(), hdr_end);
  const size_t line0_end = hdr_block.find("\r\n");
  const std::string_view req_line = (line0_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line0_end);
  const size_t sp1 = req_line.find(' ');
  if (sp1 == std::string::npos) return HttpReadStatus::BadRequest;
  const size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string::npos) return HttpReadStatus::BadRequest;

  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target_uri = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  req.http_version = std::string(trim_sv(req_line.substr(sp2 + 1)));
  const size_t qpos = target_uri.find('?');
  if (qpos != std::string_view::npos) target_uri = target_uri.substr(0, qpos);
  req.path = std::string(target_uri);

  size_t cur = (line0_end == std::string::npos) ? hdr_block.size() : (line0_end + 2);
  std::string cl_seen;
  bool cl_conflict = false;
  while (cur < hdr_block.size()) {
    const size_t nl = hdr_block.find("\r\n", cur);
    const std::string_view line = (nl == std::string::npos) ? hdr_block.substr(cur) : hdr_block.substr(cur, nl - cur);
    const size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string k = ascii_lower(trim_sv(line.substr(0, colon)));
      std::string v(trim_sv(line.substr(colon + 1)));
      if (k == "content-length") {
        if (!cl_seen.empty() && cl_seen != v) cl_conflict = true;
        cl_seen = v;
      }
      req.headers.emplace_back(std::move(k), std::move(v));
    }
    if (nl == std::string::npos) break;
    cur = nl + 2;
  }
  if (cl_conflict) return HttpReadStatus::BadRequest;

  const size_t body_start = hdr_end + 4;
  std::string rem_buf = raw.substr(body_start);
  const std::string te = ascii_lower(req.header("transfer-encoding"));
  const bool is_chunked = (te.find("chunked") != std::string::npos);

  size_t target_len = 0;
  bool has_cl = false;
  if (!is_chunked && !cl_seen.empty()) {
    for (char ch : cl_seen) {
      if (ch < '0' || ch > '9') return HttpReadStatus::BadRequest;
    }
    errno = 0;
    char* endp = nullptr;
    const unsigned long long cl = std::strtoull(cl_seen.c_str(), &endp, 10);
    if (errno == ERANGE || !endp || *endp != '\0') return HttpReadStatus::PayloadTooLarge;
    if (cl > kMaxHttpBodyBytes) return HttpReadStatus::PayloadTooLarge;
    target_len = static_cast<size_t>(cl);
    has_cl = true;
  }

  // RFC 9110: reply `100 Continue` after validating headers/limits so curl/SDK large POST bodies proceed immediately.
  if (ascii_lower(req.header("expect")) == "100-continue") {
    if (!send_all(s, "HTTP/1.1 100 Continue\r\n\r\n")) return HttpReadStatus::Closed;
  }

  if (is_chunked) {
    size_t p = 0;
    auto ensure_bytes = [&](size_t need_more_until) -> HttpReadStatus {
      while (rem_buf.size() < need_more_until) {
        if (rem_buf.size() > kMaxHttpBodyBytes + 65536) return HttpReadStatus::PayloadTooLarge;
        const ptrdiff_t n = recv_with_stop(s, buf, sizeof(buf), stop_requested);
        if (n <= 0) return HttpReadStatus::BadRequest;
        rem_buf.append(buf, static_cast<size_t>(n));
      }
      return HttpReadStatus::Ok;
    };
    while (true) {
      size_t crlf = rem_buf.find("\r\n", p);
      while (crlf == std::string::npos) {
        const auto st = ensure_bytes(rem_buf.size() + 1);
        if (st != HttpReadStatus::Ok) return st;
        crlf = rem_buf.find("\r\n", p);
      }
      std::string_view size_line = trim_sv(std::string_view(rem_buf).substr(p, crlf - p));
      if (const size_t semi = size_line.find(';'); semi != std::string_view::npos) {
        size_line = trim_sv(size_line.substr(0, semi));
      }
      if (size_line.empty()) return HttpReadStatus::BadRequest;
      for (char ch : size_line) {
        if (!std::isxdigit(static_cast<unsigned char>(ch))) return HttpReadStatus::BadRequest;
      }
      errno = 0;
      char* endp = nullptr;
      const std::string hex_str(size_line);
      const unsigned long long chunk_sz = std::strtoull(hex_str.c_str(), &endp, 16);
      if (errno == ERANGE || !endp || *endp != '\0' || chunk_sz > kMaxHttpBodyBytes) {
        return HttpReadStatus::PayloadTooLarge;
      }
      p = crlf + 2;
      if (chunk_sz == 0) {
        // Consume empty trailer `\r\n` or trailer headers ending with `\r\n\r\n`:
        while (true) {
          if (rem_buf.size() >= p + 2 && rem_buf[p] == '\r' && rem_buf[p + 1] == '\n') {
            p += 2;
            break;
          }
          const size_t tr_end = rem_buf.find("\r\n\r\n", p);
          if (tr_end != std::string::npos) {
            p = tr_end + 4;
            break;
          }
          const auto st = ensure_bytes(rem_buf.size() + 1);
          if (st != HttpReadStatus::Ok) return st;
        }
        if (p < rem_buf.size()) conn_rx_buf = rem_buf.substr(p);
        break;
      }
      if (req.body.size() + static_cast<size_t>(chunk_sz) > kMaxHttpBodyBytes) {
        return HttpReadStatus::PayloadTooLarge;
      }
      const auto st = ensure_bytes(p + static_cast<size_t>(chunk_sz) + 2);
      if (st != HttpReadStatus::Ok) return st;
      req.body.append(rem_buf.data() + p, static_cast<size_t>(chunk_sz));
      p += static_cast<size_t>(chunk_sz) + 2;
    }
    return HttpReadStatus::Ok;
  }

  if (has_cl) {
    while (rem_buf.size() < target_len) {
      const ptrdiff_t n = recv_with_stop(s, buf, sizeof(buf), stop_requested);
      if (n <= 0) return HttpReadStatus::BadRequest;
      rem_buf.append(buf, static_cast<size_t>(n));
    }
    req.body = rem_buf.substr(0, target_len);
    if (rem_buf.size() > target_len) {
      conn_rx_buf = rem_buf.substr(target_len);
    }
  } else if (!rem_buf.empty()) {
    conn_rx_buf = std::move(rem_buf);
  }
  return HttpReadStatus::Ok;
}

void append_cors_headers(std::string& hdr, std::string_view cors_origin) {
  const std::string_view orig = cors_origin.empty() ? std::string_view("*") : cors_origin;
  hdr += "Access-Control-Allow-Origin: ";
  hdr.append(orig);
  hdr += "\r\n";
  if (orig != "*") hdr += "Vary: Origin\r\n";
  hdr += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";
  hdr += "Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n";
}

bool send_http_response(NativeSock s,
                        int status_code,
                        std::string_view status_text,
                        std::string_view content_type,
                        std::string_view body,
                        bool head_only = false,
                        bool keep_alive = false,
                        std::string_view cors_origin = "*") {
  std::string hdr;
  hdr.reserve(420 + (head_only ? 0 : body.size()));
  hdr += "HTTP/1.1 " + std::to_string(status_code) + " " + std::string(status_text) + "\r\n";
  hdr += "Content-Type: " + std::string(content_type) + "\r\n";
  hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  if (keep_alive) {
    hdr += "Connection: keep-alive\r\n";
    hdr += "Keep-Alive: timeout=30, max=1000\r\n";
  } else {
    hdr += "Connection: close\r\n";
  }
  append_cors_headers(hdr, cors_origin);
  hdr += "\r\n";
  if (!head_only) hdr.append(body);
  return send_all(s, hdr) && keep_alive;
}

bool send_json_error(NativeSock s,
                     int status_code,
                     std::string_view status_text,
                     std::string_view message,
                     bool keep_alive = false,
                     std::string_view cors_origin = "*") {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("error").begin_object();
  jw.key("message").value(message);
  jw.key("type").value(status_code >= 500 ? "server_error" : "invalid_request_error");
  jw.key("code").value(status_code);
  jw.end_object();
  jw.end_object();
  return send_http_response(s, status_code, status_text, "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cors_origin);
}

bool send_anthropic_error(NativeSock s,
                          int status_code,
                          std::string_view status_text,
                          std::string_view message,
                          bool keep_alive = false,
                          std::string_view cors_origin = "*") {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("type").value("error");
  jw.key("error").begin_object();
  jw.key("type").value(status_code == 401 ? "authentication_error"
                       : (status_code == 404 ? "not_found_error"
                          : (status_code == 503 ? "overloaded_error"
                             : (status_code >= 500 ? "api_error" : "invalid_request_error"))));
  jw.key("message").value(message);
  jw.end_object();
  jw.end_object();
  return send_http_response(s, status_code, status_text, "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cors_origin);
}

std::string build_stream_http_headers(std::string_view content_type,
                                      bool chunked_ka,
                                      std::string_view cors_origin) {
  std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: ";
  hdr.append(content_type);
  hdr += "\r\nCache-Control: no-cache\r\n";
  if (chunked_ka) {
    hdr += "Transfer-Encoding: chunked\r\n";
    hdr += "Connection: keep-alive\r\n";
    hdr += "Keep-Alive: timeout=30, max=1000\r\n";
  } else {
    hdr += "Connection: close\r\n";
  }
  hdr += "X-Accel-Buffering: no\r\n";
  append_cors_headers(hdr, cors_origin);
  hdr += "\r\n";
  return hdr;
}

bool send_sse_payload(NativeSock s, std::string_view frame, bool chunked_keep_alive) {
  if (frame.empty()) return true;
  if (!chunked_keep_alive) return send_all(s, frame);
  char hex_buf[32];
  const int hlen = std::snprintf(hex_buf, sizeof(hex_buf), "%zx\r\n", frame.size());
  std::string out;
  out.reserve(static_cast<size_t>(hlen) + frame.size() + 2);
  out.append(hex_buf, static_cast<size_t>(hlen));
  out.append(frame);
  out.append("\r\n");
  return send_all(s, out);
}

// Per-request bounded SSE frame queue so the scheduler worker thread NEVER performs blocking socket send().
// Slow or stalled clients hit the queue cap or socket write timeout on their own HTTP handler thread and cancel
// only themselves without stalling other active slots.
class AsyncSseStream {
 public:
  static constexpr size_t kMaxQueuedFrames = 512;
  static constexpr size_t kMaxQueuedBytes = 4u << 20;

  AsyncSseStream(NativeSock sock, bool chunked_ka, std::atomic<bool>& disc_flag)
      : sock_(sock), chunked_ka_(chunked_ka), disconnected_(disc_flag) {}

  bool enqueue_frame(std::string payload) {
    if (payload.empty()) return true;
    std::lock_guard<std::mutex> lk(mu_);
    if (disconnected_.load() || write_failed_ || finished_) return false;
    if (queue_.size() >= kMaxQueuedFrames || queued_bytes_ + payload.size() > kMaxQueuedBytes) {
      disconnected_.store(true);
      write_failed_ = true;
      cv_.notify_all();
      return false;
    }
    queued_bytes_ += payload.size();
    queue_.push_back(std::move(payload));
    cv_.notify_one();
    return true;
  }

  void mark_producer_done() {
    std::lock_guard<std::mutex> lk(mu_);
    producer_done_ = true;
    cv_.notify_all();
  }

  bool drain_until_done() {
    while (true) {
      std::string frame;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() {
          return !queue_.empty() || producer_done_ || write_failed_ || disconnected_.load();
        });
        if (write_failed_ || disconnected_.load()) {
          finished_ = true;
          return false;
        }
        if (queue_.empty() && producer_done_) {
          finished_ = true;
          return true;
        }
        frame = std::move(queue_.front());
        queue_.pop_front();
        queued_bytes_ -= frame.size();
      }
      if (!send_sse_payload(sock_, frame, chunked_ka_)) {
        disconnected_.store(true);
        std::lock_guard<std::mutex> lk(mu_);
        write_failed_ = true;
        finished_ = true;
        return false;
      }
    }
  }

 private:
  NativeSock sock_ = kInvalidSock;
  bool chunked_ka_ = false;
  std::atomic<bool>& disconnected_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> queue_;
  size_t queued_bytes_ = 0;
  bool producer_done_ = false;
  bool write_failed_ = false;
  bool finished_ = false;
};

// Shared-lifetime completion synchronization latch so a scheduler worker callback can never race
// against destruction of a stack-local mutex/condition_variable on the HTTP connection thread.
struct CompletionDoneLatch {
  std::mutex mu;
  std::condition_variable cv;
  size_t done_count = 0;

  void wait_all(size_t expected) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&]() { return done_count >= expected; });
  }
};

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

const std::string& playground_html() {
  return webui_playground_html();
}

uint64_t fnv1a_hash_bytes(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ull) {
  uint64_t h = seed;
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

uint64_t hash_image_source_key(std::string_view src, bool allow_local_files) {
  uint64_t h = fnv1a_hash_bytes(src.data(), src.size());
  if (allow_local_files && !src.starts_with("data:") && !src.starts_with("http://") && !src.starts_with("https://")) {
    std::error_code ec;
    const std::filesystem::path p = vx::platform::utf8_path(src);
    const auto sz = std::filesystem::file_size(p, ec);
    if (!ec) h = fnv1a_hash_bytes(&sz, sizeof(sz), h);
    const auto mt = std::filesystem::last_write_time(p, ec);
    if (!ec) {
      const auto ticks = mt.time_since_epoch().count();
      h = fnv1a_hash_bytes(&ticks, sizeof(ticks), h);
    }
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

bool parse_sampling_params(const JsonValue& body,
                           spec::SpecConfig& scfg,
                           int& max_tokens_out,
                           std::string& err_out) {
  scfg.temperature = 0.0f;
  if (const JsonValue* tv = body.find("temperature"); tv && !tv->is_null()) {
    if (!tv->is_number()) { err_out = "'temperature' must be a number"; return false; }
    const double d = tv->as_double(0.0);
    if (!std::isfinite(d) || d < 0.0 || d > 2.0) {
      err_out = "'temperature' must be finite and in [0.0, 2.0]";
      return false;
    }
    scfg.temperature = static_cast<float>(d);
  }

  scfg.top_p = 1.0f;
  if (const JsonValue* pv = body.find("top_p"); pv && !pv->is_null()) {
    if (!pv->is_number()) { err_out = "'top_p' must be a number"; return false; }
    const double d = pv->as_double(1.0);
    if (!std::isfinite(d) || d <= 0.0 || d > 1.0) {
      err_out = "'top_p' must be finite and in (0.0, 1.0]";
      return false;
    }
    scfg.top_p = static_cast<float>(d);
  }

  scfg.top_k = 0;
  if (const JsonValue* kv = body.find("top_k"); kv && !kv->is_null()) {
    if (!kv->is_number()) { err_out = "'top_k' must be an integer"; return false; }
    const int64_t k = kv->as_int64(0);
    if (k < 0) { err_out = "'top_k' must be >= 0"; return false; }
    scfg.top_k = static_cast<int>(std::min<int64_t>(k, 1000000));
  }

  scfg.min_p = 0.0f;
  if (const JsonValue* mp = body.find("min_p"); mp && !mp->is_null()) {
    if (!mp->is_number()) { err_out = "'min_p' must be a number"; return false; }
    const double d = mp->as_double(0.0);
    if (!std::isfinite(d) || d < 0.0 || d >= 1.0) {
      err_out = "'min_p' must be finite and in [0.0, 1.0)";
      return false;
    }
    scfg.min_p = static_cast<float>(d);
  }

  scfg.presence_penalty = 0.0f;
  if (const JsonValue* pp = body.find("presence_penalty"); pp && !pp->is_null()) {
    if (!pp->is_number()) { err_out = "'presence_penalty' must be a number"; return false; }
    const double d = pp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'presence_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    scfg.presence_penalty = static_cast<float>(d);
  }

  scfg.frequency_penalty = 0.0f;
  if (const JsonValue* fp = body.find("frequency_penalty"); fp && !fp->is_null()) {
    if (!fp->is_number()) { err_out = "'frequency_penalty' must be a number"; return false; }
    const double d = fp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'frequency_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    scfg.frequency_penalty = static_cast<float>(d);
  }

  scfg.repetition_penalty = 1.0f;
  const JsonValue* rp = body.find("repetition_penalty");
  if (!rp || rp->is_null()) rp = body.find("repeat_penalty");
  if (rp && !rp->is_null()) {
    if (!rp->is_number()) { err_out = "'repetition_penalty' must be a number"; return false; }
    const double d = rp->as_double(1.0);
    if (!std::isfinite(d) || d <= 0.0 || d > 10.0) {
      err_out = "'repetition_penalty' must be finite and in (0.0, 10.0]";
      return false;
    }
    scfg.repetition_penalty = static_cast<float>(d);
  }

  scfg.logit_bias.clear();
  if (const JsonValue* lb = body.find("logit_bias"); lb && !lb->is_null()) {
    if (!lb->is_object()) { err_out = "'logit_bias' must be an object"; return false; }
    for (const auto& [k, v] : lb->obj) {
      if (!v.is_number()) { err_out = "'logit_bias' values must be numbers"; return false; }
      const double b = v.as_double(0.0);
      if (!std::isfinite(b) || b < -100.0 || b > 100.0) {
        err_out = "'logit_bias' values must be in [-100.0, 100.0]";
        return false;
      }
      errno = 0;
      char* endp = nullptr;
      const long long tid = std::strtoll(k.c_str(), &endp, 10);
      if (errno != 0 || !endp || *endp != '\0' || tid < 0 || tid > 10000000) {
        err_out = "'logit_bias' keys must be valid non-negative integer token IDs";
        return false;
      }
      scfg.logit_bias.emplace_back(static_cast<int32_t>(tid), static_cast<float>(b));
    }
  }

  max_tokens_out = resolve_default_max_tokens();
  const JsonValue* mt = body.find("max_completion_tokens");
  if (!mt || mt->is_null()) mt = body.find("max_tokens");
  if (mt && !mt->is_null()) {
    if (!mt->is_number()) { err_out = "'max_tokens' must be a positive integer"; return false; }
    const int64_t m = mt->as_int64(-1);
    if (m < 1) { err_out = "'max_tokens' must be >= 1"; return false; }
    max_tokens_out = static_cast<int>(std::min<int64_t>(m, 1048576));
  }

  if (const JsonValue* stids = body.find("stop_token_ids"); stids && !stids->is_null()) {
    if (!stids->is_array()) { err_out = "'stop_token_ids' must be an array of integers"; return false; }
    for (const auto& elem : stids->arr) {
      if (!elem.is_number()) { err_out = "'stop_token_ids' elements must be integer token IDs"; return false; }
      const int64_t tid = elem.as_int64(-1);
      if (tid < 0 || tid > 10000000) { err_out = "'stop_token_ids' element out of range"; return false; }
      scfg.extra_eos_ids.push_back(static_cast<int32_t>(tid));
    }
  }

  if (const JsonValue* sv = body.find("seed"); sv && sv->is_number()) {
    scfg.seed = static_cast<uint64_t>(sv->as_int64(42));
  } else if (scfg.temperature > 0.0f) {
    scfg.seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
  } else {
    scfg.seed = 42;
  }
  return true;
}

std::string sanitize_utf8_token_piece(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  size_t i = 0;
  while (i < raw.size()) {
    const uint8_t c0 = static_cast<uint8_t>(raw[i]);
    if (c0 < 0x80u) {
      out.push_back(static_cast<char>(c0));
      ++i;
      continue;
    }
    size_t len = 0;
    uint32_t cp = 0;
    uint32_t min_cp = 0;
    if ((c0 & 0xE0u) == 0xC0u) { len = 2; cp = c0 & 0x1Fu; min_cp = 0x80u; }
    else if ((c0 & 0xF0u) == 0xE0u) { len = 3; cp = c0 & 0x0Fu; min_cp = 0x800u; }
    else if ((c0 & 0xF8u) == 0xF0u) { len = 4; cp = c0 & 0x07u; min_cp = 0x10000u; }
    bool ok = (len >= 2 && i + len <= raw.size());
    for (size_t k = 1; ok && k < len; ++k) {
      const uint8_t ck = static_cast<uint8_t>(raw[i + k]);
      if ((ck & 0xC0u) != 0x80u) ok = false;
      else cp = (cp << 6) | (ck & 0x3Fu);
    }
    if (ok && cp >= min_cp && cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
      out.append(raw.data() + i, len);
      i += len;
    } else {
      out.append("\xEF\xBF\xBD");
      ++i;
    }
  }
  return out;
}

void write_token_bytes_and_piece(vx::JsonWriter& jw, const tok::Tokenizer& tok, int32_t id) {
  std::string raw;
  if (id >= 0 && id < tok.vocab_size()) {
    raw = tok.is_special(id) ? tok.decode(std::vector<int32_t>{id}, /*skip_special=*/false)
                             : tok.token_to_bytes(id);
  }
  jw.key("token").value(sanitize_utf8_token_piece(raw));
  jw.key("bytes").begin_array();
  for (unsigned char b : raw) jw.value(static_cast<int64_t>(b));
  jw.end_array();
}

void write_chat_token_logprob_json(vx::JsonWriter& jw,
                                   const tok::Tokenizer& tok,
                                   const spec::TokenLogprob& lp) {
  jw.begin_object();
  write_token_bytes_and_piece(jw, tok, lp.id);
  jw.key("logprob").value(static_cast<double>(lp.logprob));
  jw.key("top_logprobs").begin_array();
  for (const auto& tp : lp.top) {
    jw.begin_object();
    write_token_bytes_and_piece(jw, tok, tp.id);
    jw.key("logprob").value(static_cast<double>(tp.logprob));
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
}

void write_text_completions_logprobs_json(vx::JsonWriter& jw,
                                          const tok::Tokenizer& tok,
                                          std::span<const spec::TokenLogprob> lps,
                                          int base_offset = 0) {
  jw.key("logprobs").begin_object();
  std::vector<std::string> pieces;
  pieces.reserve(lps.size());
  jw.key("tokens").begin_array();
  for (const auto& lp : lps) {
    std::string raw;
    if (lp.id >= 0 && lp.id < tok.vocab_size() && !tok.is_special(lp.id)) {
      raw = tok.token_to_bytes(lp.id);
    }
    std::string clean = sanitize_utf8_token_piece(raw);
    jw.value(clean);
    pieces.push_back(std::move(clean));
  }
  jw.end_array();

  jw.key("token_logprobs").begin_array();
  for (const auto& lp : lps) jw.value(static_cast<double>(lp.logprob));
  jw.end_array();

  jw.key("top_logprobs").begin_array();
  for (const auto& lp : lps) {
    jw.begin_object();
    std::vector<std::string> used_keys;
    for (const auto& tp : lp.top) {
      std::string raw;
      if (tp.id >= 0 && tp.id < tok.vocab_size()) {
        raw = tok.is_special(tp.id) ? tok.decode(std::vector<int32_t>{tp.id}, false)
                                    : tok.token_to_bytes(tp.id);
      }
      std::string k = sanitize_utf8_token_piece(raw);
      if (std::find(used_keys.begin(), used_keys.end(), k) != used_keys.end()) continue;
      used_keys.push_back(k);
      jw.key(k).value(static_cast<double>(tp.logprob));
    }
    jw.end_object();
  }
  jw.end_array();

  jw.key("text_offset").begin_array();
  int cur_off = base_offset;
  for (const auto& pc : pieces) {
    jw.value(cur_off);
    cur_off += static_cast<int>(pc.size());
  }
  jw.end_array();
  jw.end_object();
}

std::string build_single_tool_call_schema_json(const ToolDef& td) {
  JsonValue root;
  root.kind = JsonValue::Kind::Object;

  JsonValue t_obj;
  t_obj.kind = JsonValue::Kind::String;
  t_obj.str = "object";
  root.obj.emplace_back("type", std::move(t_obj));

  JsonValue props;
  props.kind = JsonValue::Kind::Object;

  JsonValue name_sch;
  name_sch.kind = JsonValue::Kind::Object;
  JsonValue name_c;
  name_c.kind = JsonValue::Kind::String;
  name_c.str = td.name;
  name_sch.obj.emplace_back("const", std::move(name_c));
  props.obj.emplace_back("name", std::move(name_sch));

  if (td.parameters.is_object()) {
    props.obj.emplace_back("arguments", td.parameters);
  } else {
    JsonValue any_args;
    any_args.kind = JsonValue::Kind::Object;
    JsonValue ao_t;
    ao_t.kind = JsonValue::Kind::String;
    ao_t.str = "object";
    any_args.obj.emplace_back("type", std::move(ao_t));
    props.obj.emplace_back("arguments", std::move(any_args));
  }
  root.obj.emplace_back("properties", std::move(props));

  JsonValue req;
  req.kind = JsonValue::Kind::Array;
  JsonValue r0; r0.kind = JsonValue::Kind::String; r0.str = "name";
  JsonValue r1; r1.kind = JsonValue::Kind::String; r1.str = "arguments";
  req.arr.push_back(std::move(r0));
  req.arr.push_back(std::move(r1));
  root.obj.emplace_back("required", std::move(req));

  JsonValue ap;
  ap.kind = JsonValue::Kind::Bool;
  ap.b = false;
  root.obj.emplace_back("additionalProperties", std::move(ap));
  return root.dump();
}

std::string build_multi_tool_dispatch_schema_json(const std::vector<const ToolDef*>& allowed) {
  if (allowed.size() == 1) return build_single_tool_call_schema_json(*allowed[0]);
  JsonValue root;
  root.kind = JsonValue::Kind::Object;
  JsonValue t_obj; t_obj.kind = JsonValue::Kind::String; t_obj.str = "object";
  root.obj.emplace_back("type", std::move(t_obj));

  JsonValue props;
  props.kind = JsonValue::Kind::Object;

  JsonValue name_sch;
  name_sch.kind = JsonValue::Kind::Object;
  JsonValue en;
  en.kind = JsonValue::Kind::Array;
  for (const ToolDef* td : allowed) {
    JsonValue s; s.kind = JsonValue::Kind::String; s.str = td->name;
    en.arr.push_back(std::move(s));
  }
  name_sch.obj.emplace_back("enum", std::move(en));
  props.obj.emplace_back("name", std::move(name_sch));

  JsonValue any_args;
  any_args.kind = JsonValue::Kind::Object;
  JsonValue ao_t; ao_t.kind = JsonValue::Kind::String; ao_t.str = "object";
  any_args.obj.emplace_back("type", std::move(ao_t));
  props.obj.emplace_back("arguments", std::move(any_args));
  root.obj.emplace_back("properties", std::move(props));

  JsonValue req;
  req.kind = JsonValue::Kind::Array;
  JsonValue r0; r0.kind = JsonValue::Kind::String; r0.str = "name";
  JsonValue r1; r1.kind = JsonValue::Kind::String; r1.str = "arguments";
  req.arr.push_back(std::move(r0));
  req.arr.push_back(std::move(r1));
  root.obj.emplace_back("required", std::move(req));

  JsonValue ap; ap.kind = JsonValue::Kind::Bool; ap.b = false;
  root.obj.emplace_back("additionalProperties", std::move(ap));
  return root.dump();
}

bool parse_prompt_list_or_token_arrays(const JsonValue* pv,
                                       const tok::Tokenizer& tok,
                                       std::vector<std::vector<int32_t>>& out_prompts,
                                       std::vector<std::string>* out_texts,
                                       std::string& err_out) {
  out_prompts.clear();
  if (out_texts) out_texts->clear();
  if (!pv || pv->is_null()) {
    err_out = "input/prompt is required";
    return false;
  }
  if (pv->is_string()) {
    auto ids = tok.encode(pv->str);
    if (ids.empty()) { err_out = "Encoded prompt is empty"; return false; }
    out_prompts.push_back(std::move(ids));
    if (out_texts) out_texts->push_back(pv->str);
    return true;
  }
  if (!pv->is_array() || pv->arr.empty()) {
    err_out = "input/prompt must be a non-empty string, string array, or token-ID array";
    return false;
  }
  if (pv->arr[0].is_string()) {
    out_prompts.reserve(pv->arr.size());
    if (out_texts) out_texts->reserve(pv->arr.size());
    for (const auto& el : pv->arr) {
      if (!el.is_string()) { err_out = "Mixed types inside string prompt array"; return false; }
      auto ids = tok.encode(el.str);
      if (ids.empty()) { err_out = "Encoded prompt in array is empty"; return false; }
      out_prompts.push_back(std::move(ids));
      if (out_texts) out_texts->push_back(el.str);
    }
    return true;
  }
  if (pv->arr[0].is_number()) {
    std::vector<int32_t> ids;
    ids.reserve(pv->arr.size());
    for (const auto& el : pv->arr) {
      if (!el.is_number()) { err_out = "Mixed types inside token-ID prompt array"; return false; }
      const int64_t tid = el.as_int64(-1);
      if (tid < 0 || tid >= tok.vocab_size()) { err_out = "Token ID out of vocabulary range"; return false; }
      ids.push_back(static_cast<int32_t>(tid));
    }
    if (out_texts) out_texts->push_back(tok.decode(ids, false));
    out_prompts.push_back(std::move(ids));
    return true;
  }
  if (pv->arr[0].is_array()) {
    out_prompts.reserve(pv->arr.size());
    if (out_texts) out_texts->reserve(pv->arr.size());
    for (const auto& sub : pv->arr) {
      if (!sub.is_array() || sub.arr.empty()) {
        err_out = "Nested token-ID prompt array entries must be non-empty arrays";
        return false;
      }
      std::vector<int32_t> ids;
      ids.reserve(sub.arr.size());
      for (const auto& el : sub.arr) {
        if (!el.is_number()) { err_out = "Nested token-ID array must contain integers"; return false; }
        const int64_t tid = el.as_int64(-1);
        if (tid < 0 || tid >= tok.vocab_size()) { err_out = "Token ID out of vocabulary range"; return false; }
        ids.push_back(static_cast<int32_t>(tid));
      }
      if (out_texts) out_texts->push_back(tok.decode(ids, false));
      out_prompts.push_back(std::move(ids));
    }
    return true;
  }
  err_out = "Unsupported input/prompt array element type";
  return false;
}

int32_t resolve_control_token_id(const tok::Tokenizer& tok, std::string_view token_str) {
  // Only match exact vocabulary special/control tokens; NEVER split unrecognized strings into ordinary pieces!
  return tok.find_token_id(token_str);
}

}  // namespace

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<std::shared_ptr<const vision::VisionEncodeResult>>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out) {
  expanded_ids_out.clear();
  mm_spans_out.clear();
  size_t total_extra = 0;
  for (const auto& img : encoded_images) {
    if (!img) vx::fail("vision: null encoded image entry");
    if (img->num_merged_tokens <= 0 || img->text_hidden_size <= 0 ||
        img->embeds_f32.size() < static_cast<size_t>(img->num_merged_tokens) * static_cast<size_t>(img->text_hidden_size)) {
      vx::fail("vision: malformed encoded image buffer (tokens={}, hidden={}, elems={})",
               img->num_merged_tokens, img->text_hidden_size, img->embeds_f32.size());
    }
    total_extra += static_cast<size_t>(img->num_merged_tokens + 2);
  }
  expanded_ids_out.reserve(raw_prompt_ids.size() + total_extra);

  size_t img_cursor = 0;
  for (int32_t id : raw_prompt_ids) {
    if (id == vspec.image_token_id && img_cursor < encoded_images.size()) {
      const auto& img = *encoded_images[img_cursor++];
      expanded_ids_out.push_back(vspec.image_start_token_id);
      const int span_off = static_cast<int>(expanded_ids_out.size());
      expanded_ids_out.insert(expanded_ids_out.end(), static_cast<size_t>(img.num_merged_tokens), vspec.image_token_id);
      expanded_ids_out.push_back(vspec.image_end_token_id);
      mm_spans_out.push_back(engine::MultimodalEmbedSpan{
          span_off,
          img.num_merged_tokens,
          img.embeds_f32.data(),
          img.text_hidden_size,
          img.embeds_f32.size(),
      });
    } else {
      expanded_ids_out.push_back(id);
    }
  }
  if (img_cursor != encoded_images.size()) {
    vx::fail("vision: placeholder count ({}) != attached image count ({})", img_cursor, encoded_images.size());
  }
}

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out) {
  expanded_ids_out.clear();
  mm_spans_out.clear();
  size_t total_extra = 0;
  for (const auto& img : encoded_images) {
    if (img.num_merged_tokens <= 0 || img.text_hidden_size <= 0 ||
        img.embeds_f32.size() < static_cast<size_t>(img.num_merged_tokens) * static_cast<size_t>(img.text_hidden_size)) {
      vx::fail("vision: malformed encoded image buffer (tokens={}, hidden={}, elems={})",
               img.num_merged_tokens, img.text_hidden_size, img.embeds_f32.size());
    }
    total_extra += static_cast<size_t>(img.num_merged_tokens + 2);
  }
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
          img.text_hidden_size,
          img.embeds_f32.size(),
      });
    } else {
      expanded_ids_out.push_back(id);
    }
  }
  if (img_cursor != encoded_images.size()) {
    vx::fail("vision: placeholder count ({}) != attached image count ({})", img_cursor, encoded_images.size());
  }
}

struct OpenAIServer::EmbeddingWorkItem {
  std::vector<int32_t> tokens;
  engine::EmbeddingPoolMode pool_mode = engine::EmbeddingPoolMode::LastToken;
  bool normalize = true;
  std::vector<float> embedding;
  std::string error;
  bool done = false;
  std::mutex mu;
  std::condition_variable cv;
};

struct OpenAIServer::ActiveRuntime {
  // Declared FIRST so C++ reverse destruction joins worker_thread & destroys scheduler/vision LRU
  // BEFORE `rt.owner_keepalive` frees GPU engines/GGUF memory!
  LoadedModelRuntime rt;

  ChatTemplateStyle template_style = ChatTemplateStyle::Auto;
  std::vector<int32_t> extra_eos_ids;
  std::vector<int32_t> all_end_toks;
  int32_t start_tok_id = -1;
  int32_t thought_end_tok_id = -1;
  int32_t content_start_tok_id = -1;
  Gemma4ControlTokens gemma4_ctrl;
  int32_t think_open_tok_id = -1;
  int32_t think_close_tok_id = -1;
  int32_t thought_open_tok_id = -1;
  int32_t thought_close_tok_id = -1;
  int32_t tool_call_open_tok_id = -1;
  int32_t tool_call_close_tok_id = -1;

  std::mutex trie_mu;
  std::shared_ptr<const spec::VocabByteTrie> vocab_trie;
  std::mutex vision_mu;
  std::vector<std::pair<uint64_t, std::shared_ptr<const vision::VisionEncodeResult>>> vision_lru;
  std::mutex engine_mu;
  std::vector<int32_t> cached_kv_tokens;
  std::vector<uint64_t> cached_img_hashes;
  std::vector<std::shared_ptr<const vision::VisionEncodeResult>> cached_img_results;

  std::unique_ptr<spec::MultiSlotSpecScheduler> scheduler;
  std::atomic<bool> stop_worker{false};
  std::mutex emb_mu;
  std::condition_variable emb_cv;
  std::vector<std::shared_ptr<EmbeddingWorkItem>> emb_queue;
  const std::atomic<bool>* parent_stop = nullptr;
  std::thread worker_thread;

  ActiveRuntime(LoadedModelRuntime loaded, const ServerConfig& cfg, const std::atomic<bool>* pstop)
      : rt(std::move(loaded)), parent_stop(pstop) {
    if (!rt.target || !rt.tokenizer) {
      vx::fail("OpenAIServer: LoadedModelRuntime requires non-null target and tokenizer");
    }
    if (rt.companion_drafter && rt.companion_drafter->spec().n_vocab != rt.target->spec().n_vocab) {
      vx::fail("OpenAIServer: companion drafter n_vocab ({}) != target n_vocab ({})",
               rt.companion_drafter->spec().n_vocab, rt.target->spec().n_vocab);
    }
    if (rt.vision_encoder && rt.vision_encoder->spec().text_hidden_size != rt.target->spec().n_embd) {
      vx::fail("OpenAIServer: vision encoder text_hidden_size ({}) != target n_embd ({})",
               rt.vision_encoder->spec().text_hidden_size, rt.target->spec().n_embd);
    }
    if (rt.model_id.empty()) rt.model_id = cfg.model_id;
    if (rt.family_name.empty()) rt.family_name = model::family_name(rt.target->spec().family);
    if (rt.max_context <= 0) rt.max_context = cfg.max_context;
    if (rt.loaded_unix <= 0) rt.loaded_unix = static_cast<int64_t>(std::time(nullptr));

    const auto fam = rt.target->spec().family;
    const auto& tok = *rt.tokenizer;
    template_style = detect_chat_template_style(fam, tok);
    extra_eos_ids = collect_family_extra_eos(fam, template_style, tok);
    if (fam == model::Family::MuseGlimmer) {
      start_tok_id = resolve_control_token_id(tok, "<|start|>");
      thought_end_tok_id = resolve_control_token_id(tok, "<|eom|>");
      content_start_tok_id = resolve_control_token_id(tok, "<|message|>");
    } else if (fam == model::Family::Gemma4) {
      gemma4_ctrl.channel_open_id = resolve_control_token_id(tok, "<|channel>");
      gemma4_ctrl.channel_close_id = resolve_control_token_id(tok, "<channel|>");
      gemma4_ctrl.tool_call_open_id = resolve_control_token_id(tok, "<|tool_call>");
      gemma4_ctrl.tool_call_close_id = resolve_control_token_id(tok, "<tool_call|>");
      gemma4_ctrl.tool_resp_open_id = resolve_control_token_id(tok, "<|tool_response>");
      gemma4_ctrl.tool_resp_close_id = resolve_control_token_id(tok, "<tool_response|>");
      gemma4_ctrl.quote_escape_id = resolve_control_token_id(tok, "<|\"|>");
      thought_end_tok_id = gemma4_ctrl.channel_close_id;
    }

    think_open_tok_id = resolve_control_token_id(tok, "<think>");
    think_close_tok_id = resolve_control_token_id(tok, "</think>");
    thought_open_tok_id = resolve_control_token_id(tok, "<thought>");
    thought_close_tok_id = resolve_control_token_id(tok, "</thought>");
    tool_call_open_tok_id = resolve_control_token_id(tok, "<tool_call>");
    tool_call_close_tok_id = resolve_control_token_id(tok, "</tool_call>");

    all_end_toks = extra_eos_ids;
    if (tok.eos_id() >= 0 &&
        std::find(all_end_toks.begin(), all_end_toks.end(), tok.eos_id()) == all_end_toks.end()) {
      all_end_toks.push_back(tok.eos_id());
    }

    if (rt.companion_drafter == nullptr) {
      spec::MultiSlotSchedulerConfig sc;
      sc.max_parallel_slots = (cfg.max_parallel_slots > 0)
                                  ? std::min(cfg.max_parallel_slots, rt.target->max_slots())
                                  : rt.target->max_slots();
      sc.prefill_chunk_tokens = std::max(64, cfg.prefill_chunk_tokens);
      scheduler = std::make_unique<spec::MultiSlotSpecScheduler>(*rt.target, rt.dflash_drafter, sc);
      worker_thread = std::thread(&ActiveRuntime::scheduler_worker_loop, this);
    }
  }

  ~ActiveRuntime() {
    stop_worker.store(true);
    if (scheduler) scheduler->notify_shutdown();
    emb_cv.notify_all();
    if (worker_thread.joinable()) worker_thread.join();
    scheduler.reset();
    vision_lru.clear();
    cached_img_results.clear();
    vocab_trie.reset();
  }

  void wake_worker() {
    if (scheduler) scheduler->notify_work();
    emb_cv.notify_all();
  }

  void scheduler_worker_loop() {
    while (true) {
      const bool stopping = stop_worker.load() || (parent_stop && parent_stop->load());
      std::shared_ptr<EmbeddingWorkItem> emb_job;
      int free_slot = -1;
      {
        std::lock_guard<std::mutex> lk(emb_mu);
        if (!emb_queue.empty()) {
          const auto snaps = scheduler->slots_snapshot();
          for (const auto& sn : snaps) {
            if (!sn.busy) {
              free_slot = sn.slot_id;
              break;
            }
          }
          if (free_slot >= 0 || stopping) {
            emb_job = emb_queue.front();
            emb_queue.erase(emb_queue.begin());
          }
        }
      }
      if (emb_job) {
        {
          std::lock_guard<std::mutex> jlk(emb_job->mu);
          if (stopping && free_slot < 0) {
            emb_job->error = "Server shutting down";
          } else {
            try {
              emb_job->embedding = rt.target->extract_embeddings(
                  emb_job->tokens, emb_job->pool_mode, emb_job->normalize, std::max(0, free_slot));
            } catch (const std::exception& e) {
              emb_job->error = e.what();
            }
            if (!rt.target->uses_paged_kv()) {
              scheduler->invalidate_nonpaged_prefix_cache();
            }
          }
          emb_job->done = true;
        }
        emb_job->cv.notify_all();
        continue;
      }

      bool more_work = false;
      try {
        more_work = scheduler->step_tick();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[SERVER] Scheduler worker caught exception: %s\n", e.what());
      }
      if (more_work) continue;

      bool pending_emb = false;
      {
        std::lock_guard<std::mutex> lk(emb_mu);
        pending_emb = !emb_queue.empty();
      }
      if (pending_emb) continue;
      if (stop_worker.load() && !scheduler->has_active_work()) break;
      (void)scheduler->wait_for_work(15);
    }
  }
};

OpenAIServer::OpenAIServer(ServerConfig cfg)
    : cfg_(std::move(cfg)),
      server_start_unix_(static_cast<int64_t>(std::time(nullptr))),
      response_store_(std::make_unique<ResponseStateStore>()) {}

OpenAIServer::OpenAIServer(engine::HybridDenseEngine& target,
                           engine::HybridDenseEngine* companion_drafter,
                           spec::DFlashDrafter* dflash_drafter,
                           const tok::Tokenizer& tokenizer,
                           ServerConfig cfg,
                           vision::VisionEncoder* vision_encoder)
    : OpenAIServer(std::move(cfg)) {
  LoadedModelRuntime rt;
  rt.model_id = cfg_.model_id;
  rt.family_name = model::family_name(target.spec().family);
  rt.max_context = cfg_.max_context;
  rt.loaded_unix = server_start_unix_;
  rt.target = &target;
  rt.companion_drafter = companion_drafter;
  rt.dflash_drafter = dflash_drafter;
  rt.vision_encoder = vision_encoder;
  rt.tokenizer = &tokenizer;
  install_runtime(std::move(rt));
}

OpenAIServer::~OpenAIServer() {
  request_stop();
  {
    std::unique_lock<std::mutex> lk(clients_mu_);
    clients_cv_.wait(lk, [&]() { return active_clients_.load() == 0; });
  }
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  active_.reset();
}

void OpenAIServer::set_model_catalog(std::vector<ModelCatalogInfo> catalog) {
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  catalog_ = std::move(catalog);
  if (active_) {
    bool found = false;
    for (auto& m : catalog_) {
      m.loaded = (m.id == active_->rt.model_id);
      if (m.loaded) {
        found = true;
        m.context_length = active_->rt.max_context;
        m.has_vision = (active_->rt.vision_encoder != nullptr);
        m.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
      }
    }
    if (!found && !active_->rt.model_id.empty()) {
      ModelCatalogInfo mi;
      mi.id = active_->rt.model_id;
      mi.family = active_->rt.family_name;
      mi.quant = active_->rt.quant_name;
      mi.size_bytes = active_->rt.size_bytes;
      mi.vram_bytes = active_->rt.vram_bytes;
      mi.context_length = active_->rt.max_context;
      mi.loaded = true;
      mi.has_vision = (active_->rt.vision_encoder != nullptr);
      mi.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
      catalog_.insert(catalog_.begin(), std::move(mi));
    }
  }
}

void OpenAIServer::set_model_loader(RouterModelLoader loader) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  router_loader_ = std::move(loader);
}

void OpenAIServer::set_loading_state(bool loading, std::string pending_model, std::string load_error) {
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  loading_.store(loading);
  loading_model_ = std::move(pending_model);
  load_error_ = std::move(load_error);
}

void OpenAIServer::install_runtime(LoadedModelRuntime rt) {
  auto next = std::make_unique<ActiveRuntime>(std::move(rt), cfg_, &stop_requested_);
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  active_.reset();
  active_ = std::move(next);
  cfg_.model_id = active_->rt.model_id;
  cfg_.max_context = active_->rt.max_context;
  loading_.store(false);
  loading_model_.clear();
  load_error_.clear();
  bool found = false;
  for (auto& m : catalog_) {
    m.loaded = (m.id == active_->rt.model_id);
    if (m.loaded) {
      found = true;
      m.context_length = active_->rt.max_context;
      m.family = active_->rt.family_name;
      if (!active_->rt.quant_name.empty()) m.quant = active_->rt.quant_name;
      m.has_vision = (active_->rt.vision_encoder != nullptr);
      m.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
      if (active_->rt.vram_bytes > 0) m.vram_bytes = active_->rt.vram_bytes;
    }
  }
  if (!found && !active_->rt.model_id.empty()) {
    ModelCatalogInfo mi;
    mi.id = active_->rt.model_id;
    mi.family = active_->rt.family_name;
    mi.quant = active_->rt.quant_name;
    mi.size_bytes = active_->rt.size_bytes;
    mi.vram_bytes = active_->rt.vram_bytes;
    mi.context_length = active_->rt.max_context;
    mi.loaded = true;
    mi.has_vision = (active_->rt.vision_encoder != nullptr);
    mi.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
    catalog_.push_back(std::move(mi));
  }
}

void OpenAIServer::unload_runtime() {
  std::lock_guard<std::mutex> slk(swap_mu_);
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  active_.reset();
  for (auto& m : catalog_) m.loaded = false;
}

void OpenAIServer::request_stop() {
  // Async-signal-safe: only atomic operations and closing the listening socket so POSIX SIGINT/SIGTERM never deadlocks.
  stop_requested_.store(true, std::memory_order_relaxed);
  const uintptr_t raw = listen_sock_.exchange(~static_cast<uintptr_t>(0), std::memory_order_acq_rel);
  if (raw != ~static_cast<uintptr_t>(0)) {
    close_native_sock(static_cast<NativeSock>(raw));
  }
}

std::string OpenAIServer::resolve_catalog_model_id_unlocked(std::string_view requested) const {
  if (catalog_.empty()) {
    return active_ ? active_->rt.model_id : std::string();
  }
  const std::string_view req = trim_sv(requested);
  if (req.empty() || req == "default") {
    if (active_) return active_->rt.model_id;
    return catalog_[0].id;
  }
  for (const auto& m : catalog_) {
    if (m.id == req) return m.id;
  }
  const std::string req_lo = ascii_lower(req);
  for (const auto& m : catalog_) {
    if (ascii_lower(m.id) == req_lo) return m.id;
  }
  // Match after org/ prefix or before :tag suffix (e.g. Ollama `model:latest` -> `model`).
  const size_t colon = req_lo.find(':');
  const std::string base_req = (colon != std::string::npos) ? req_lo.substr(0, colon) : req_lo;
  for (const auto& m : catalog_) {
    if (ascii_lower(m.id) == base_req) return m.id;
  }
  if (catalog_.size() == 1) {
    return catalog_[0].id;
  }
  return {};
}

std::vector<ModelCatalogInfo> OpenAIServer::snapshot_catalog_unlocked() const {
  std::vector<ModelCatalogInfo> out = catalog_;
  if (out.empty() && active_) {
    ModelCatalogInfo mi;
    mi.id = active_->rt.model_id;
    mi.family = active_->rt.family_name;
    mi.quant = active_->rt.quant_name;
    mi.size_bytes = active_->rt.size_bytes;
    mi.vram_bytes = active_->rt.vram_bytes;
    mi.context_length = active_->rt.max_context;
    mi.loaded = true;
    mi.has_vision = (active_->rt.vision_encoder != nullptr);
    mi.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
    out.push_back(std::move(mi));
  }
  return out;
}

bool OpenAIServer::load_initial_runtime(const std::string& model_id,
                                        std::function<LoadedModelRuntime()> loader,
                                        std::string& err_out) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(true);
    loading_model_ = model_id;
    load_error_.clear();
  }
  try {
    LoadedModelRuntime loaded = loader();
    if (loaded.model_id.empty()) loaded.model_id = model_id;
    install_runtime(std::move(loaded));
    return true;
  } catch (const std::exception& e) {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(false);
    loading_model_.clear();
    load_error_ = e.what();
    err_out = e.what();
    return false;
  }
}

bool OpenAIServer::ensure_model_loaded_locked_swap(const std::string& model_id, std::string& err_out) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  RouterModelLoader loader_copy;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (active_ && active_->rt.model_id == model_id) return true;
    loader_copy = router_loader_;
  }
  if (!loader_copy) {
    err_out = "Dynamic model loading is not enabled on this server";
    return false;
  }

  // Drain all in-flight inference requests and free previous GPU VRAM BEFORE loading next model!
  {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(true);
    loading_model_ = model_id;
    load_error_.clear();
    active_.reset();
    for (auto& m : catalog_) m.loaded = false;
  }

  try {
    LoadedModelRuntime loaded = loader_copy(model_id);
    if (loaded.model_id.empty()) loaded.model_id = model_id;
    install_runtime(std::move(loaded));
    return true;
  } catch (const std::exception& e) {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(false);
    loading_model_.clear();
    load_error_ = e.what();
    err_out = e.what();
    return false;
  }
}

bool OpenAIServer::ensure_model_for_request(uintptr_t sock_handle,
                                            std::string_view requested_model,
                                            bool keep_alive,
                                            std::shared_lock<std::shared_mutex>& out_lock,
                                            ActiveRuntime*& out_rt) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  out_rt = nullptr;

  while (true) {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (loading_.load()) {
      rlk.unlock();
      if (!cfg_.router_mode) {
        (void)send_json_error(csock, 503, "Service Unavailable",
                              "Model is still loading into GPU VRAM; retry once /health returns 200",
                              keep_alive, cfg_.cors_origin);
        return false;
      }
      // In Router Mode, serialize behind the active initial load or swap so two loaders NEVER run on GPU simultaneously!
      {
        std::lock_guard<std::mutex> slk(swap_mu_);
      }
      if (stop_requested_.load()) return false;
      continue;
    }

    if (active_) {
      if (!cfg_.router_mode || !router_loader_) {
        out_rt = active_.get();
        out_lock = std::move(rlk);
        return true;
      }
      const std::string resolved = resolve_catalog_model_id_unlocked(requested_model);
      if (resolved.empty() && !requested_model.empty()) {
        std::string avail;
        for (size_t i = 0; i < catalog_.size(); ++i) {
          if (i) avail += ", ";
          avail += catalog_[i].id;
        }
        rlk.unlock();
        (void)send_json_error(csock, 404, "Not Found",
                              "Model '" + std::string(requested_model) + "' not found. Available: " + avail,
                              keep_alive, cfg_.cors_origin);
        return false;
      }
      if (resolved.empty() || resolved == active_->rt.model_id) {
        out_rt = active_.get();
        out_lock = std::move(rlk);
        return true;
      }
      // Need on-demand Router Mode hot-swap to `resolved`:
      rlk.unlock();
      std::string err;
      if (!ensure_model_loaded_locked_swap(resolved, err)) {
        (void)send_json_error(csock, 500, "Internal Server Error",
                              "Failed to load model '" + resolved + "': " + err, keep_alive, cfg_.cors_origin);
        return false;
      }
      continue;
    }

    // No model currently resident:
    if (cfg_.router_mode && router_loader_) {
      const std::string resolved = resolve_catalog_model_id_unlocked(requested_model);
      if (resolved.empty()) {
        rlk.unlock();
        (void)send_json_error(csock, catalog_.empty() ? 503 : 404,
                              catalog_.empty() ? "Service Unavailable" : "Not Found",
                              catalog_.empty() ? "No models discovered in --models-dir"
                                               : ("Model '" + std::string(requested_model) + "' not found"),
                              keep_alive, cfg_.cors_origin);
        return false;
      }
      rlk.unlock();
      std::string err;
      if (!ensure_model_loaded_locked_swap(resolved, err)) {
        (void)send_json_error(csock, 500, "Internal Server Error",
                              "Failed to load model '" + resolved + "': " + err, keep_alive, cfg_.cors_origin);
        return false;
      }
      continue;
    }

    const std::string msg = !load_error_.empty() ? ("Model load failed: " + load_error_)
                                                 : "Model is still loading into GPU VRAM";
    rlk.unlock();
    (void)send_json_error(csock, 503, "Service Unavailable", msg, keep_alive, cfg_.cors_origin);
    return false;
  }
}

void OpenAIServer::bind_listening_socket() {
  if (listen_sock_.load() != ~static_cast<uintptr_t>(0)) return;
  ensure_sockets_init();
  stop_requested_.store(false);

  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  hints.ai_flags = AI_PASSIVE;

  const std::string port_str = std::to_string(cfg_.port);
  const char* node = (cfg_.host.empty() || cfg_.host == "*") ? "0.0.0.0" : cfg_.host.c_str();
  struct addrinfo* res_ai = nullptr;
  const int gai = ::getaddrinfo(node, port_str.c_str(), &hints, &res_ai);
  if (gai != 0 || !res_ai) {
    vx::fail("OpenAIServer: getaddrinfo({}:{}) failed (rc={})", node, cfg_.port, gai);
  }

  NativeSock lsock = kInvalidSock;
  for (struct addrinfo* ai = res_ai; ai != nullptr; ai = ai->ai_next) {
    NativeSock cand = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (cand == kInvalidSock) continue;

    int opt = 1;
#if defined(_WIN32)
    (void)::setsockopt(cand, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    (void)::setsockopt(cand, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
    if (ai->ai_family == AF_INET6 && cfg_.host == "::") {
      int v6only = 0;
#if defined(_WIN32)
      (void)::setsockopt(cand, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&v6only), sizeof(v6only));
#else
      (void)::setsockopt(cand, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
#endif
    }
    if (::bind(cand, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0 && ::listen(cand, 128) == 0) {
      lsock = cand;
      break;
    }
    close_native_sock(cand);
  }
  ::freeaddrinfo(res_ai);

  if (lsock == kInvalidSock) {
    vx::fail("OpenAIServer: bind/listen({}:{}) failed (port already in use?)", cfg_.host, cfg_.port);
  }

  listen_sock_.store(static_cast<uintptr_t>(lsock));

  int slots = 1;
  int pf_chunk = cfg_.prefill_chunk_tokens;
  const char* kv_str = "loading";
  size_t cat_count = 0;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    cat_count = catalog_.size();
    if (active_) {
      slots = active_->scheduler ? active_->scheduler->max_slots() : 1;
      pf_chunk = active_->scheduler ? active_->scheduler->prefill_chunk_tokens() : cfg_.prefill_chunk_tokens;
      kv_str = vx::kv_mode_name(active_->rt.target->kv_mode());
    }
  }

  std::printf("[SERVER] BlackwellXceed-Dense v0.4.0 Multi-Protocol Server listening on http://%s:%u (slots=%d, pf_chunk=%d, kv=%s%s)\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port),
              slots, pf_chunk, kv_str,
              cfg_.router_mode ? (", router_models=" + std::to_string(cat_count)).c_str() : "");
  std::printf("[SERVER]   * WebUI Playground : http://%s:%u/\n", cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * OpenAI APIs      : /v1/chat/completions, /v1/responses, /v1/completions, /v1/embeddings, /v1/models\n");
  std::printf("[SERVER]   * Anthropic API    : /v1/messages, /v1/messages/count_tokens (Claude Code zero-proxy)\n");
  std::printf("[SERVER]   * Ollama API       : /api/chat, /api/generate, /api/tags, /api/ps, /api/show, /api/version\n");
  std::printf("[SERVER]   * Ops & Telemetry  : /health, /props, /slots, /metrics, /tokenize, /detokenize\n");
  std::fflush(stdout);
}

void OpenAIServer::serve_forever() {
  bind_listening_socket();
  const NativeSock lsock = static_cast<NativeSock>(listen_sock_.load());
  if (lsock == kInvalidSock) return;

  while (!stop_requested_.load()) {
#if defined(_WIN32)
    WSAPOLLFD pfd{};
    pfd.fd = lsock;
    pfd.events = POLLRDNORM;
    const int prc = ::WSAPoll(&pfd, 1, 200);
#else
    struct pollfd pfd{};
    pfd.fd = lsock;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1, 200);
#endif
    if (prc == 0) continue;
    if (prc < 0) {
      if (stop_requested_.load()) break;
      continue;
    }

    sockaddr_storage cli_addr{};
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
    set_socket_timeouts(csock, kHttpRecvSliceMs, kHttpIdleTimeoutMs);

    int cur_slots = std::max(1, cfg_.max_parallel_slots);
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (active_ && active_->scheduler) cur_slots = std::max(cur_slots, active_->scheduler->max_slots());
    }
    const int max_clients = std::max(kMinMaxConcurrentClients, cur_slots * 2);
    if (active_clients_.load() >= max_clients) {
      (void)send_json_error(csock, 503, "Service Unavailable", "Too many concurrent connections",
                            false, cfg_.cors_origin);
      close_native_sock(csock);
      continue;
    }

    {
      std::lock_guard<std::mutex> lk(clients_mu_);
      active_clients_.fetch_add(1);
    }
    std::thread([this, csock]() {
      struct ActiveGuard {
        OpenAIServer* self;
        ~ActiveGuard() {
          std::lock_guard<std::mutex> lk(self->clients_mu_);
          if (self->active_clients_.fetch_sub(1) == 1) {
            self->clients_cv_.notify_all();
          }
        }
      } guard{this};
      this->handle_client(static_cast<uintptr_t>(csock));
    }).detach();
  }

  const uintptr_t rem = listen_sock_.exchange(~static_cast<uintptr_t>(0));
  if (rem != ~static_cast<uintptr_t>(0)) {
    close_native_sock(static_cast<NativeSock>(rem));
  }

  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (active_) active_->wake_worker();
  }

  std::unique_lock<std::mutex> lk(clients_mu_);
  clients_cv_.wait(lk, [&]() { return active_clients_.load() == 0; });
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

  std::string conn_rx_buf;
  int reqs_on_conn = 0;
  while (!stop_requested_.load() && reqs_on_conn < 1000) {
    HttpRequest req;
    const HttpReadStatus rstat = read_http_request(csock, req, conn_rx_buf, stop_requested_);
    if (rstat == HttpReadStatus::Closed) return;
    if (rstat == HttpReadStatus::PayloadTooLarge) {
      (void)send_json_error(csock, 413, "Payload Too Large", "Request body exceeds 64 MiB limit",
                            false, cfg_.cors_origin);
      return;
    }
    if (rstat == HttpReadStatus::BadRequest) {
      (void)send_json_error(csock, 400, "Bad Request", "Malformed HTTP request", false, cfg_.cors_origin);
      return;
    }
    ++reqs_on_conn;
    const bool keep_alive = should_http_keep_alive(req) && !stop_requested_.load();

    if (req.method == "OPTIONS") {
      if (!send_http_response(csock, 204, "No Content", "text/plain; charset=utf-8", "",
                              false, keep_alive, cfg_.cors_origin)) return;
      continue;
    }

    const bool is_public_route =
        ((req.method == "GET" || req.method == "HEAD") &&
         (req.path == "/" || req.path == "/index.html" || req.path == "/health" ||
          req.path == "/v1/health" || req.path == "/api/version"));

    if (!cfg_.api_key.empty() && !is_public_route) {
      const bool ok_auth = verify_bearer_auth(req.header("authorization"), cfg_.api_key) ||
                           verify_x_api_key_auth(req.header("x-api-key"), cfg_.api_key);
      if (!ok_auth) {
        if (req.path.starts_with("/v1/messages")) {
          if (!send_anthropic_error(csock, 401, "Unauthorized",
                                    "Invalid or missing API key (Bearer or x-api-key)", keep_alive, cfg_.cors_origin)) return;
        } else {
          if (!send_json_error(csock, 401, "Unauthorized",
                               "Invalid or missing API key (Bearer or x-api-key)", keep_alive, cfg_.cors_origin)) return;
        }
        continue;
      }
    }

    if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/" || req.path == "/index.html")) {
      if (!send_http_response(csock, 200, "OK", "text/html; charset=utf-8",
                              playground_html(), req.method == "HEAD", keep_alive, cfg_.cors_origin)) return;
      continue;
    }

    if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/health" || req.path == "/v1/health")) {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      const bool is_loading = loading_.load();
      vx::JsonWriter jw;
      jw.begin_object();
      if (is_loading) {
        jw.key("status").value("loading");
        jw.key("model").value(loading_model_.empty() ? cfg_.model_id : loading_model_);
        jw.key("router_mode").value(cfg_.router_mode);
        jw.end_object();
        rlk.unlock();
        if (!send_http_response(csock, 503, "Service Unavailable", "application/json; charset=utf-8",
                                jw.str(), req.method == "HEAD", keep_alive, cfg_.cors_origin)) return;
        continue;
      }
      if (!active_ && !load_error_.empty() && !cfg_.router_mode) {
        jw.key("status").value("error");
        jw.key("error").value(load_error_);
        jw.end_object();
        rlk.unlock();
        if (!send_http_response(csock, 500, "Internal Server Error", "application/json; charset=utf-8",
                                jw.str(), req.method == "HEAD", keep_alive, cfg_.cors_origin)) return;
        continue;
      }
      jw.key("status").value("ok");
      jw.key("version").value("0.4.0");
      jw.key("router_mode").value(cfg_.router_mode);
      jw.key("loaded").value(active_ != nullptr);
      jw.key("default_max_tokens").value(resolve_default_max_tokens());
      if (active_) {
        const auto& rt = active_->rt;
        jw.key("model").value(rt.model_id);
        jw.key("family").value(rt.family_name);
        jw.key("kv_mode").value(vx::kv_mode_name(rt.target->kv_mode()));
        jw.key("paged_kv").value(rt.target->uses_paged_kv());
        jw.key("max_slots").value(active_->scheduler ? active_->scheduler->max_slots() : 1);
        jw.key("num_devices").value(rt.target->num_devices());
        jw.key("tp2").value(rt.target->is_tp2());
        jw.key("pipeline_parallel").value(rt.target->is_pipeline_parallel());
        jw.key("dflash").value(rt.dflash_drafter != nullptr);
        jw.key("vision").value(rt.vision_encoder != nullptr);
        if (rt.vision_encoder) {
          jw.key("vision_mode").value(vision::vision_mode_name(rt.vision_encoder->placement().effective_mode));
          jw.key("vision_vram_layers").value(rt.vision_encoder->placement().vram_layers);
          jw.key("vision_total_layers").value(rt.vision_encoder->placement().total_layers);
        }
        jw.key("spec_window").value(rt.default_spec_window > 0 ? rt.default_spec_window : cfg_.default_spec_window);
        jw.key("max_context").value(rt.max_context);
      } else {
        jw.key("model").value(catalog_.empty() ? cfg_.model_id : catalog_[0].id);
        jw.key("models_available").value(static_cast<int64_t>(catalog_.size()));
        jw.key("max_context").value(cfg_.max_context);
        jw.key("vision").value(false);
        jw.key("dflash").value(false);
      }
      jw.end_object();
      rlk.unlock();
      if (!send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                              jw.str(), req.method == "HEAD", keep_alive, cfg_.cors_origin)) return;
      continue;
    }

    if ((req.method == "GET" || req.method == "HEAD") && req.path == "/props") {
      if (!handle_props(sock_handle, req.method == "HEAD", keep_alive)) return;
      continue;
    }

    if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/slots" || req.path == "/v1/slots")) {
      if (!handle_slots(sock_handle, req.method == "HEAD", keep_alive)) return;
      continue;
    }

    if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/metrics" || req.path == "/v1/metrics")) {
      if (!handle_metrics(sock_handle, req.method == "HEAD", keep_alive)) return;
      continue;
    }

    if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("object").value("list");
      jw.key("data").begin_array();
      for (const auto& m : cat) {
        jw.begin_object();
        jw.key("id").value(m.id);
        jw.key("object").value("model");
        jw.key("created").value(server_start_unix_);
        jw.key("owned_by").value("blackwellxceed-dense");
        jw.key("context_length").value(m.context_length);
        jw.key("max_model_len").value(m.context_length);
        jw.key("family").value(m.family);
        if (!m.quant.empty()) jw.key("quantization").value(m.quant);
        jw.key("loaded").value(m.loaded);
        jw.key("capabilities").begin_object();
        jw.key("vision").value(m.has_vision);
        jw.key("tools").value(m.has_tools);
        jw.key("thinking").value(m.has_thinking);
        jw.key("structured_outputs").value(true);
        jw.key("dflash").value(m.has_drafter);
        jw.end_object();
        jw.end_object();
      }
      jw.end_array();
      jw.end_object();
      if (!send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                              jw.str(), false, keep_alive, cfg_.cors_origin)) return;
      continue;
    }

    if (req.method == "POST" && req.path == "/v1/models/load") {
      if (!handle_router_load(sock_handle, req.body, keep_alive)) return;
      continue;
    }

    if (req.method == "POST" && req.path == "/v1/models/unload") {
      if (!handle_router_unload(sock_handle, keep_alive)) return;
      continue;
    }

    if (req.method == "GET" && req.path.starts_with("/v1/models/")) {
      const std::string_view req_mid = std::string_view(req.path).substr(11);
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      const ModelCatalogInfo* found = nullptr;
      for (const auto& m : cat) {
        if (m.id == req_mid) { found = &m; break; }
      }
      if (found) {
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("id").value(found->id);
        jw.key("object").value("model");
        jw.key("created").value(server_start_unix_);
        jw.key("owned_by").value("blackwellxceed-dense");
        jw.key("context_length").value(found->context_length);
        jw.key("max_model_len").value(found->context_length);
        jw.key("family").value(found->family);
        if (!found->quant.empty()) jw.key("quantization").value(found->quant);
        jw.key("loaded").value(found->loaded);
        jw.key("capabilities").begin_object();
        jw.key("vision").value(found->has_vision);
        jw.key("tools").value(found->has_tools);
        jw.key("thinking").value(found->has_thinking);
        jw.key("structured_outputs").value(true);
        jw.key("dflash").value(found->has_drafter);
        jw.end_object();
        jw.end_object();
        if (!send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                                jw.str(), false, keep_alive, cfg_.cors_origin)) return;
      } else {
        if (!send_json_error(csock, 404, "Not Found", "Model not found: " + std::string(req_mid),
                             keep_alive, cfg_.cors_origin)) return;
      }
      continue;
    }

    if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
      if (!handle_chat_completions(sock_handle, req.body, keep_alive)) return;
      continue;
    }

    if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
      if (!handle_text_completions(sock_handle, req.body, keep_alive)) return;
      continue;
    }

    if (req.method == "POST" && (req.path == "/v1/embeddings" || req.path == "/embeddings")) {
      if (!handle_embeddings(sock_handle, req.body, keep_alive)) return;
      continue;
    }

    if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
      if (!handle_tokenize(sock_handle, req.body, keep_alive)) return;
      continue;
    }

    if (req.method == "POST" && (req.path == "/detokenize" || req.path == "/v1/detokenize")) {
      if (!handle_detokenize(sock_handle, req.body, keep_alive)) return;
      continue;
    }

    // --- Pillar 2A: Anthropic Messages API (Claude Code zero-proxy) ---
    if (req.method == "POST" && req.path == "/v1/messages") {
      if (!handle_anthropic_messages(sock_handle, req.body, keep_alive)) return;
      continue;
    }
    if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
      if (!handle_anthropic_count_tokens(sock_handle, req.body, keep_alive)) return;
      continue;
    }

    // --- Pillar 2B: OpenAI Responses API (Codex CLI & stateful agents) ---
    if (req.method == "POST" && (req.path == "/v1/responses" || req.path == "/responses")) {
      if (!handle_openai_responses_post(sock_handle, req.body, keep_alive)) return;
      continue;
    }
    if (req.method == "GET" && req.path.starts_with("/v1/responses/")) {
      if (!handle_openai_responses_get(sock_handle, std::string_view(req.path).substr(14), keep_alive)) return;
      continue;
    }
    if (req.method == "DELETE" && req.path.starts_with("/v1/responses/")) {
      if (!handle_openai_responses_delete(sock_handle, std::string_view(req.path).substr(14), keep_alive)) return;
      continue;
    }

    // --- Pillar 2C: Ollama Compatibility API ---
    if (req.method == "GET" && req.path == "/api/version") {
      if (!send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                              R"({"version":"0.4.0"})", false, keep_alive, cfg_.cors_origin)) return;
      continue;
    }
    if (req.method == "GET" && req.path == "/api/tags") {
      if (!handle_ollama_tags(sock_handle, keep_alive)) return;
      continue;
    }
    if (req.method == "GET" && req.path == "/api/ps") {
      if (!handle_ollama_ps(sock_handle, keep_alive)) return;
      continue;
    }
    if (req.method == "POST" && req.path == "/api/show") {
      if (!handle_ollama_show(sock_handle, req.body, keep_alive)) return;
      continue;
    }
    if (req.method == "POST" && req.path == "/api/chat") {
      if (!handle_ollama_chat(sock_handle, req.body, keep_alive)) return;
      continue;
    }
    if (req.method == "POST" && req.path == "/api/generate") {
      if (!handle_ollama_generate(sock_handle, req.body, keep_alive)) return;
      continue;
    }

    if (!send_json_error(csock, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path,
                         keep_alive, cfg_.cors_origin)) {
      return;
    }
  }
}

bool OpenAIServer::handle_props(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("build_info").value("BlackwellXceed-Dense v0.4.0");
  jw.key("model_alias").value(active_ ? active_->rt.model_id : cfg_.model_id);
  jw.key("total_slots").value((active_ && active_->scheduler) ? active_->scheduler->max_slots() : 1);
  jw.key("n_ctx").value(active_ ? active_->rt.max_context : cfg_.max_context);
  jw.key("router_mode").value(cfg_.router_mode);
  jw.key("modalities").begin_object();
  jw.key("vision").value(active_ && active_->rt.vision_encoder != nullptr);
  jw.key("audio").value(false);
  jw.end_object();
  jw.key("default_generation_settings").begin_object();
  jw.key("n_ctx").value(active_ ? active_->rt.max_context : cfg_.max_context);
  jw.key("max_tokens").value(resolve_default_max_tokens());
  jw.key("spec_window").value((active_ && active_->rt.default_spec_window > 0)
                                  ? active_->rt.default_spec_window
                                  : cfg_.default_spec_window);
  jw.end_object();
  jw.end_object();
  rlk.unlock();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), head_only, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_router_load(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::string resolved;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    resolved = resolve_catalog_model_id_unlocked(req_m);
  }
  if (resolved.empty()) {
    return send_json_error(csock, 404, "Not Found", "Model not found in catalog: " + req_m,
                           keep_alive, cfg_.cors_origin);
  }
  std::string err;
  if (!ensure_model_loaded_locked_swap(resolved, err)) {
    return send_json_error(csock, 500, "Internal Server Error", err, keep_alive, cfg_.cors_origin);
  }
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("status").value("loaded");
  jw.key("model").value(resolved);
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_router_unload(uintptr_t sock_handle, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  if (!cfg_.router_mode || !router_loader_) {
    return send_json_error(csock, 400, "Bad Request",
                           "Model unload is only available in Router Mode (--models-dir)",
                           keep_alive, cfg_.cors_origin);
  }
  unload_runtime();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            R"({"status":"unloaded"})", false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_ollama_tags(uintptr_t sock_handle, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::vector<ModelCatalogInfo> cat;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    cat = snapshot_catalog_unlocked();
  }
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            format_ollama_tags_json(cat), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_ollama_ps(uintptr_t sock_handle, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::vector<ModelCatalogInfo> cat;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    cat = snapshot_catalog_unlocked();
  }
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            format_ollama_ps_json(cat), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_ollama_show(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  std::string req_name;
  if (body.is_object()) {
    if (const JsonValue* nv = body.find("model"); nv && nv->is_string()) req_name = nv->str;
    else if (const JsonValue* nm = body.find("name"); nm && nm->is_string()) req_name = nm->str;
  }
  std::vector<ModelCatalogInfo> cat;
  std::string resolved;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    cat = snapshot_catalog_unlocked();
    resolved = resolve_catalog_model_id_unlocked(req_name);
  }
  for (const auto& m : cat) {
    if (m.id == resolved || (!cat.empty() && resolved.empty())) {
      return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                                format_ollama_show_json(m), false, keep_alive, cfg_.cors_origin);
    }
  }
  return send_json_error(csock, 404, "Not Found", "Model not found: " + req_name, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_openai_responses_get(uintptr_t sock_handle, std::string_view resp_id, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  StoredResponseRecord rec;
  if (!response_store_ || !response_store_->get(std::string(resp_id), rec)) {
    return send_json_error(csock, 404, "Not Found", "Response not found: " + std::string(resp_id),
                           keep_alive, cfg_.cors_origin);
  }
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            rec.response_json, false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_openai_responses_delete(uintptr_t sock_handle, std::string_view resp_id, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  if (!response_store_ || !response_store_->erase(std::string(resp_id))) {
    return send_json_error(csock, 404, "Not Found", "Response not found: " + std::string(resp_id),
                           keep_alive, cfg_.cors_origin);
  }
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(resp_id);
  jw.key("object").value("response.deleted");
  jw.key("deleted").value(true);
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_tokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  const auto& tok = *rt->rt.tokenizer;

  const JsonValue* cv = body.find("content");
  if (!cv) cv = body.find("prompt");
  if (!cv) cv = body.find("text");
  if (!cv || !cv->is_string()) {
    return send_json_error(csock, 400, "Bad Request", "'content' (or 'prompt'/'text') string is required",
                           keep_alive, cfg_.cors_origin);
  }
  const bool add_special = body.find("add_special") ? body.find("add_special")->as_bool(false) : false;
  const bool with_pieces = body.find("with_pieces") ? body.find("with_pieces")->as_bool(false) : false;

  std::vector<int32_t> ids = tok.encode(cv->str);
  if (add_special && tok.bos_id() >= 0 && (ids.empty() || ids.front() != tok.bos_id())) {
    ids.insert(ids.begin(), tok.bos_id());
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("count").value(static_cast<int64_t>(ids.size()));
  jw.key("tokens").begin_array();
  if (with_pieces) {
    for (int32_t id : ids) {
      jw.begin_object();
      jw.key("id").value(id);
      write_token_bytes_and_piece(jw, tok, id);
      jw.end_object();
    }
  } else {
    for (int32_t id : ids) jw.value(id);
  }
  jw.end_array();
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_detokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  const auto& tok = *rt->rt.tokenizer;

  const JsonValue* tv = body.find("tokens");
  if (!tv || !tv->is_array()) {
    return send_json_error(csock, 400, "Bad Request", "'tokens' integer array is required",
                           keep_alive, cfg_.cors_origin);
  }
  const bool skip_special = body.find("skip_special") ? body.find("skip_special")->as_bool(false) : false;
  std::vector<int32_t> ids;
  ids.reserve(tv->arr.size());
  for (const auto& el : tv->arr) {
    if (!el.is_number()) {
      return send_json_error(csock, 400, "Bad Request", "All elements in 'tokens' must be integer IDs",
                             keep_alive, cfg_.cors_origin);
    }
    const int64_t tid = el.as_int64(-1);
    if (tid < 0 || tid >= tok.vocab_size()) {
      return send_json_error(csock, 400, "Bad Request", "Token ID out of vocabulary range",
                             keep_alive, cfg_.cors_origin);
    }
    ids.push_back(static_cast<int32_t>(tid));
  }
  const std::string text = tok.decode(ids, skip_special);
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("content").value(text);
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_slots(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  vx::JsonWriter jw;
  jw.begin_object();
  if (!active_) {
    jw.key("model").value(cfg_.model_id);
    jw.key("loaded").value(false);
    jw.key("max_slots").value(0);
    jw.key("slots").begin_array().end_array();
    jw.key("kv_pool").begin_object();
    jw.key("total_pages").value(0);
    jw.key("active_pinned_pages").value(0);
    jw.key("cached_evictable_pages").value(0);
    jw.end_object();
    jw.end_object();
    rlk.unlock();
    return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                              jw.str(), head_only, keep_alive, cfg_.cors_origin);
  }
  const auto& target = *active_->rt.target;
  jw.key("model").value(active_->rt.model_id);
  jw.key("loaded").value(true);
  jw.key("paged_kv").value(target.uses_paged_kv());
  jw.key("kv_mode").value(vx::kv_mode_name(target.kv_mode()));
  if (active_->scheduler) {
    const auto snaps = active_->scheduler->slots_snapshot();
    const auto telem = active_->scheduler->telemetry();
    jw.key("max_slots").value(telem.max_slots);
    jw.key("prefill_chunk_tokens").value(active_->scheduler->prefill_chunk_tokens());
    jw.key("slots").begin_array();
    for (const auto& s : snaps) {
      jw.begin_object();
      jw.key("id").value(s.slot_id);
      jw.key("busy").value(s.busy);
      jw.key("state").value(s.phase == spec::SlotRunPhase::Prefilling ? "prefilling"
                             : (s.phase == spec::SlotRunPhase::Decoding ? "decoding" : "idle"));
      jw.key("request_id").value(s.request_id);
      jw.key("completion_index").value(s.completion_idx);
      jw.key("prompt_tokens").value(s.prompt_tokens);
      jw.key("reused_prefix_tokens").value(s.reused_prefix_tokens);
      jw.key("prefilled_tokens").value(s.prefilled_tokens);
      jw.key("generated_tokens").value(s.generated_tokens);
      jw.key("max_new_tokens").value(s.max_new_tokens);
      jw.key("committed_kv_len").value(s.committed_kv_len);
      jw.end_object();
    }
    jw.end_array();

    jw.key("telemetry").begin_object();
    jw.key("active_slots").value(telem.active_slots);
    jw.key("prefilling_slots").value(telem.prefilling_slots);
    jw.key("decoding_slots").value(telem.decoding_slots);
    jw.key("queued_requests").value(telem.queued_requests);
    jw.key("completed_requests").value(telem.completed_requests);
    jw.key("cancelled_requests").value(telem.cancelled_requests);
    jw.key("total_prompt_tokens").value(telem.total_prompt_tokens);
    jw.key("total_cached_prefix_tokens").value(telem.total_cached_prefix_tokens);
    jw.key("total_generated_tokens").value(telem.total_generated_tokens);
    jw.key("total_decode_ticks").value(telem.total_decode_ticks);
    jw.key("total_accepted_tokens").value(telem.total_accepted_tokens);
    jw.end_object();
  } else {
    jw.key("max_slots").value(1);
    jw.key("slots").begin_array();
    jw.begin_object();
    jw.key("id").value(0);
    jw.key("busy").value(false);
    jw.key("state").value("idle");
    jw.end_object();
    jw.end_array();
  }
  const auto kv_st = target.kv_pool_stats();
  jw.key("kv_pool").begin_object();
  jw.key("total_pages").value(kv_st.total_pages);
  jw.key("page_tokens").value(engine::kKvPageTokens);
  jw.key("free_unallocated_pages").value(kv_st.free_unallocated_pages);
  jw.key("active_pinned_pages").value(kv_st.active_pinned_pages);
  jw.key("cached_evictable_pages").value(kv_st.cached_evictable_pages);
  jw.key("prefix_hit_tokens").value(kv_st.prefix_hit_tokens);
  jw.key("cow_copies").value(kv_st.cow_copies);
  jw.key("radix_evictions").value(kv_st.radix_evictions);
  jw.end_object();
  jw.end_object();
  rlk.unlock();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), head_only, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_metrics(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  const auto telem = (active_ && active_->scheduler) ? active_->scheduler->telemetry() : spec::SchedulerTelemetrySnapshot{};
  const auto kv_st = active_ ? active_->rt.target->kv_pool_stats() : engine::KvPoolStats{};
  const uint64_t max_sl = static_cast<uint64_t>((active_ && active_->scheduler) ? telem.max_slots : (active_ ? 1 : 0));
  rlk.unlock();

  std::string m;
  m.reserve(2048);
  auto add_metric = [&](const char* name, const char* type, const char* help, uint64_t val) {
    m += "# HELP "; m += name; m += ' '; m += help; m += '\n';
    m += "# TYPE "; m += name; m += ' '; m += type; m += '\n';
    m += name; m += ' '; m += std::to_string(val); m += '\n';
  };
  add_metric("bxd_scheduler_max_slots", "gauge", "Configured concurrent continuous-batching slots.", max_sl);
  add_metric("bxd_scheduler_active_slots", "gauge", "Currently active prefilling or decoding slots.",
             static_cast<uint64_t>(telem.active_slots));
  add_metric("bxd_scheduler_prefilling_slots", "gauge", "Currently prefilling slots.",
             static_cast<uint64_t>(telem.prefilling_slots));
  add_metric("bxd_scheduler_decoding_slots", "gauge", "Currently decoding slots.",
             static_cast<uint64_t>(telem.decoding_slots));
  add_metric("bxd_scheduler_queued_requests", "gauge", "Pending requests waiting for a free slot.",
             telem.queued_requests);
  add_metric("bxd_requests_completed_total", "counter", "Completed slot completions.",
             telem.completed_requests);
  add_metric("bxd_requests_cancelled_total", "counter", "Cancelled or client-disconnected requests.",
             telem.cancelled_requests);
  add_metric("bxd_prompt_tokens_total", "counter", "Total prompt tokens processed.",
             telem.total_prompt_tokens);
  add_metric("bxd_cached_prefix_tokens_total", "counter", "Total prompt tokens satisfied by Radix KV prefix cache.",
             telem.total_cached_prefix_tokens);
  add_metric("bxd_generated_tokens_total", "counter", "Total completion tokens generated.",
             telem.total_generated_tokens);
  add_metric("bxd_decode_ticks_total", "counter", "Total 1-pass batched target verification ticks.",
             telem.total_decode_ticks);
  add_metric("bxd_spec_accepted_tokens_total", "counter", "Total accepted speculative tokens across ticks.",
             telem.total_accepted_tokens);
  add_metric("bxd_kv_pages_total", "gauge", "Total 64-token physical KV pages in pool.",
             static_cast<uint64_t>(std::max(0, kv_st.total_pages)));
  add_metric("bxd_kv_pages_active", "gauge", "Pinned physical KV pages owned by active slots.",
             static_cast<uint64_t>(std::max(0, kv_st.active_pinned_pages)));
  add_metric("bxd_kv_pages_cached", "gauge", "Evictable Radix-cached physical KV pages.",
             static_cast<uint64_t>(std::max(0, kv_st.cached_evictable_pages)));
  add_metric("bxd_kv_prefix_hit_tokens_total", "counter", "Cumulative Radix KV prefix hit tokens.",
             kv_st.prefix_hit_tokens);
  add_metric("bxd_kv_cow_copies_total", "counter", "Copy-on-Write tail page duplications.",
             kv_st.cow_copies);
  add_metric("bxd_kv_radix_evictions_total", "counter", "LRU Radix KV page evictions.",
             kv_st.radix_evictions);

  return send_http_response(csock, 200, "OK", "text/plain; version=0.0.4; charset=utf-8",
                            m, head_only, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_embeddings(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  auto& target = *rt->rt.target;
  const auto& tok = *rt->rt.tokenizer;
  const int max_ctx = rt->rt.max_context;

  std::vector<std::vector<int32_t>> inputs;
  std::string perr;
  if (!parse_prompt_list_or_token_arrays(body.find("input"), tok, inputs, nullptr, perr)) {
    return send_json_error(csock, 400, "Bad Request", perr, keep_alive, cfg_.cors_origin);
  }
  for (const auto& ids : inputs) {
    if (static_cast<int>(ids.size()) > max_ctx) {
      return send_json_error(csock, 400, "Bad Request",
                             "Embedding input exceeds server --ctx " + std::to_string(max_ctx),
                             keep_alive, cfg_.cors_origin);
    }
  }

  std::string enc_fmt = "float";
  if (const JsonValue* ef = body.find("encoding_format"); ef && !ef->is_null()) {
    if (!ef->is_string() || (ef->str != "float" && ef->str != "base64")) {
      return send_json_error(csock, 400, "Bad Request", "'encoding_format' must be 'float' or 'base64'",
                             keep_alive, cfg_.cors_origin);
    }
    enc_fmt = ef->str;
  }

  engine::EmbeddingPoolMode pool_mode = engine::EmbeddingPoolMode::LastToken;
  if (const JsonValue* pm = body.find("pooling"); pm && pm->is_string()) {
    if (pm->str == "mean") pool_mode = engine::EmbeddingPoolMode::Mean;
    else if (pm->str == "last") pool_mode = engine::EmbeddingPoolMode::LastToken;
    else return send_json_error(csock, 400, "Bad Request", "'pooling' must be 'last' or 'mean'",
                                keep_alive, cfg_.cors_origin);
  }
  const bool normalize = body.find("normalize") ? body.find("normalize")->as_bool(true) : true;
  int out_dims = target.spec().n_embd;
  if (const JsonValue* dv = body.find("dimensions"); dv && !dv->is_null()) {
    if (!dv->is_number()) return send_json_error(csock, 400, "Bad Request", "'dimensions' must be an integer",
                                                 keep_alive, cfg_.cors_origin);
    const int64_t d = dv->as_int64(0);
    if (d < 1 || d > target.spec().n_embd) {
      return send_json_error(csock, 400, "Bad Request", "'dimensions' out of range [1, n_embd]",
                             keep_alive, cfg_.cors_origin);
    }
    out_dims = static_cast<int>(d);
  }

  std::vector<std::vector<float>> vecs(inputs.size());
  uint64_t total_prompt_toks = 0;
  for (const auto& ids : inputs) total_prompt_toks += ids.size();

  if (rt->scheduler) {
    std::vector<std::shared_ptr<EmbeddingWorkItem>> jobs;
    jobs.reserve(inputs.size());
    {
      std::lock_guard<std::mutex> lk(rt->emb_mu);
      for (const auto& ids : inputs) {
        auto job = std::make_shared<EmbeddingWorkItem>();
        job->tokens = ids;
        job->pool_mode = pool_mode;
        job->normalize = normalize;
        rt->emb_queue.push_back(job);
        jobs.push_back(std::move(job));
      }
    }
    rt->scheduler->notify_work();

    for (size_t i = 0; i < jobs.size(); ++i) {
      auto& job = *jobs[i];
      std::unique_lock<std::mutex> jlk(job.mu);
      job.cv.wait(jlk, [&]() { return job.done; });
      if (!job.error.empty()) {
        return send_json_error(csock, 500, "Internal Server Error",
                               "Embedding extraction failed: " + job.error, keep_alive, cfg_.cors_origin);
      }
      vecs[i] = std::move(job.embedding);
    }
  } else {
    std::lock_guard<std::mutex> lk(rt->engine_mu);
    rt->cached_kv_tokens.clear();
    rt->cached_img_hashes.clear();
    rt->cached_img_results.clear();
    try {
      for (size_t i = 0; i < inputs.size(); ++i) {
        vecs[i] = target.extract_embeddings(inputs[i], pool_mode, normalize, 0);
      }
    } catch (const std::exception& e) {
      return send_json_error(csock, 500, "Internal Server Error",
                             std::string("Embedding extraction failed: ") + e.what(), keep_alive, cfg_.cors_origin);
    }
  }

  for (auto& v : vecs) {
    if (static_cast<int>(v.size()) > out_dims) {
      v.resize(static_cast<size_t>(out_dims));
      if (normalize) {
        double ss = 0.0;
        for (float x : v) ss += static_cast<double>(x) * x;
        if (ss > 1e-24) {
          const float inv = static_cast<float>(1.0 / std::sqrt(ss));
          for (float& x : v) x *= inv;
        }
      }
    }
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("object").value("list");
  jw.key("data").begin_array();
  for (size_t i = 0; i < vecs.size(); ++i) {
    jw.begin_object();
    jw.key("object").value("embedding");
    jw.key("index").value(static_cast<int64_t>(i));
    if (enc_fmt == "base64") {
      const std::span<const uint8_t> raw_bytes(
          reinterpret_cast<const uint8_t*>(vecs[i].data()),
          vecs[i].size() * sizeof(float));
      jw.key("embedding").value(vision::base64_encode(raw_bytes));
    } else {
      jw.key("embedding").begin_array();
      for (float x : vecs[i]) jw.value(static_cast<double>(x));
      jw.end_array();
    }
    jw.end_object();
  }
  jw.end_array();
  jw.key("model").value(rt->rt.model_id);
  jw.key("usage").begin_object();
  jw.key("prompt_tokens").value(total_prompt_toks);
  jw.key("total_tokens").value(total_prompt_toks);
  jw.end_object();
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_chat_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);

  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  auto& target_ = *rt->rt.target;
  auto* companion_drafter_ = rt->rt.companion_drafter;
  auto* dflash_drafter_ = rt->rt.dflash_drafter;
  auto* vision_encoder_ = rt->rt.vision_encoder;
  const auto& tok_ = *rt->rt.tokenizer;
  const std::string& active_model_id = rt->rt.model_id;
  const int max_ctx = rt->rt.max_context;
  const auto template_style_ = rt->template_style;
  const auto& extra_eos_ids_ = rt->extra_eos_ids;
  const auto& all_end_toks_ = rt->all_end_toks;
  const int32_t start_tok_id_ = rt->start_tok_id;
  const int32_t thought_end_tok_id_ = rt->thought_end_tok_id;
  const int32_t content_start_tok_id_ = rt->content_start_tok_id;
  const auto& gemma4_ctrl_ = rt->gemma4_ctrl;
  const int32_t think_open_tok_id_ = rt->think_open_tok_id;
  const int32_t think_close_tok_id_ = rt->think_close_tok_id;
  const int32_t thought_open_tok_id_ = rt->thought_open_tok_id;
  const int32_t thought_close_tok_id_ = rt->thought_close_tok_id;
  const int32_t tool_call_open_tok_id_ = rt->tool_call_open_tok_id;
  const int32_t tool_call_close_tok_id_ = rt->tool_call_close_tok_id;
  auto& scheduler_ = rt->scheduler;
  auto& vision_mu_ = rt->vision_mu;
  auto& vision_lru_ = rt->vision_lru;
  auto& trie_mu_ = rt->trie_mu;
  auto& vocab_trie_ = rt->vocab_trie;
  auto& engine_mu_ = rt->engine_mu;
  auto& cached_kv_tokens_ = rt->cached_kv_tokens;
  auto& cached_img_hashes_ = rt->cached_img_hashes;
  auto& cached_img_results_ = rt->cached_img_results;

  const JsonValue* msgs_val = body.find("messages");
  if (!msgs_val || !msgs_val->is_array() || msgs_val->arr.empty()) {
    return send_json_error(csock, 400, "Bad Request", "'messages' must be a non-empty array", keep_alive);
  }

  std::vector<ChatMessage> messages;
  messages.reserve(msgs_val->arr.size());
  for (const auto& item : msgs_val->arr) {
    if (!item.is_object()) {
      return send_json_error(csock, 400, "Bad Request", "Each entry in 'messages' must be an object", keep_alive);
    }
    const JsonValue* role_v = item.find("role");
    if (!role_v || !role_v->is_string()) {
      return send_json_error(csock, 400, "Bad Request", "Each message requires a string 'role'", keep_alive);
    }
    ChatMessage cm;
    cm.role = role_v->str;
    extract_message_content(item.find("content"), cm.content, cm.images);
    if (const JsonValue* rc = item.find("reasoning_content"); rc && rc->is_string()) {
      cm.reasoning_content = rc->str;
    } else if (const JsonValue* rs = item.find("reasoning"); rs && rs->is_string()) {
      cm.reasoning_content = rs->str;
    }
    if (const JsonValue* nm = item.find("name"); nm && nm->is_string()) {
      cm.name = nm->str;
    }
    if (const JsonValue* tcid = item.find("tool_call_id"); tcid && tcid->is_string()) {
      cm.tool_call_id = tcid->str;
    }
    if (const JsonValue* tcs = item.find("tool_calls"); tcs && tcs->is_array()) {
      for (const auto& tc_item : tcs->arr) {
        if (!tc_item.is_object()) continue;
        ToolCall tc;
        if (const JsonValue* idv = tc_item.find("id"); idv && idv->is_string()) tc.id = idv->str;
        const JsonValue* fn = tc_item.find("function");
        const JsonValue* src_fn = (fn && fn->is_object()) ? fn : &tc_item;
        if (const JsonValue* fn_name = src_fn->find("name"); fn_name && fn_name->is_string()) {
          tc.name = fn_name->str;
        }
        if (const JsonValue* fn_args = src_fn->find("arguments")) {
          if (fn_args->is_string()) tc.arguments = fn_args->str;
          else if (fn_args->is_object()) tc.arguments = fn_args->dump();
        }
        if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
      }
    }
    messages.push_back(std::move(cm));
  }

  // Parse OpenAI `tools`, `tool_choice`, and `parallel_tool_calls`.
  ChatFormatOptions fmt_opts;
  if (const JsonValue* tools_v = body.find("tools"); tools_v && !tools_v->is_null()) {
    if (!tools_v->is_array()) {
      return send_json_error(csock, 400, "Bad Request", "'tools' must be an array", keep_alive);
    }
    for (const auto& tv : tools_v->arr) {
      if (!tv.is_object()) {
        return send_json_error(csock, 400, "Bad Request", "Each entry in 'tools' must be an object", keep_alive);
      }
      const std::string ttype = tv.find("type") ? tv.find("type")->as_string("function") : "function";
      if (ttype == "namespace") {
        const std::string ns_name = tv.find("name") ? tv.find("name")->as_string("") : "";
        const bool ns_def = tv.find("defer_loading") ? tv.find("defer_loading")->as_bool(false) : false;
        if (const JsonValue* members = tv.find("tools"); members && members->is_array()) {
          for (const auto& mv : members->arr) {
            if (!mv.is_object()) continue;
            const JsonValue* mfn = mv.find("function");
            const JsonValue* fobj = (mfn && mfn->is_object()) ? mfn : &mv;
            ToolDef td;
            td.namespace_name = ns_name;
            td.name = fobj->find("name") ? fobj->find("name")->as_string("") : "";
            td.description = fobj->find("description") ? fobj->find("description")->as_string("") : "";
            if (const JsonValue* pv = fobj->find("parameters"); pv && pv->is_object()) td.parameters = *pv;
            td.defer_loading = fobj->find("defer_loading") ? fobj->find("defer_loading")->as_bool(ns_def) : ns_def;
            if (!td.name.empty()) fmt_opts.tools.push_back(std::move(td));
          }
        }
        continue;
      }
      const JsonValue* fn = tv.find("function");
      const JsonValue* fobj = (fn && fn->is_object()) ? fn : &tv;
      ToolDef td;
      td.name = fobj->find("name") ? fobj->find("name")->as_string("") : "";
      if (td.name.empty()) {
        return send_json_error(csock, 400, "Bad Request", "Each tool function requires a non-empty string 'name'", keep_alive);
      }
      td.description = fobj->find("description") ? fobj->find("description")->as_string("") : "";
      if (const JsonValue* pv = fobj->find("parameters"); pv && pv->is_object()) td.parameters = *pv;
      td.defer_loading = fobj->find("defer_loading") ? fobj->find("defer_loading")->as_bool(false) : false;
      fmt_opts.tools.push_back(std::move(td));
    }
  }

  if (const JsonValue* ptc = body.find("parallel_tool_calls"); ptc && ptc->is_bool()) {
    fmt_opts.parallel_tool_calls = ptc->b;
  }

  if (const JsonValue* tc_val = body.find("tool_choice"); tc_val && !tc_val->is_null()) {
    if (tc_val->is_string()) {
      if (tc_val->str == "auto") fmt_opts.tool_choice = ToolChoiceMode::Auto;
      else if (tc_val->str == "none") fmt_opts.tool_choice = ToolChoiceMode::None;
      else if (tc_val->str == "required") fmt_opts.tool_choice = ToolChoiceMode::Required;
      else {
        return send_json_error(csock, 400, "Bad Request",
                               "Invalid 'tool_choice': expected 'auto', 'none', 'required', or function object", keep_alive);
      }
    } else if (tc_val->is_object()) {
      const JsonValue* fn = tc_val->find("function");
      const JsonValue* name_v = (fn && fn->is_object()) ? fn->find("name") : tc_val->find("name");
      if (!name_v || !name_v->is_string() || name_v->str.empty()) {
        return send_json_error(csock, 400, "Bad Request", "Object 'tool_choice' requires function.name", keep_alive);
      }
      fmt_opts.tool_choice = ToolChoiceMode::Named;
      fmt_opts.forced_tool_name = name_v->str;
    } else {
      return send_json_error(csock, 400, "Bad Request", "Invalid 'tool_choice' type", keep_alive);
    }
  }
  if (fmt_opts.tool_choice == ToolChoiceMode::Required && fmt_opts.tools.empty()) {
    return send_json_error(csock, 400, "Bad Request", "tool_choice='required' requires a non-empty 'tools' array", keep_alive);
  }
  if (fmt_opts.tool_choice == ToolChoiceMode::Named &&
      find_tool_def(fmt_opts.tools, fmt_opts.forced_tool_name) == nullptr) {
    return send_json_error(csock, 400, "Bad Request",
                           "tool_choice function '" + fmt_opts.forced_tool_name + "' is not declared in 'tools'", keep_alive);
  }

  const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
  bool include_usage_chunk = false;
  if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
    if (const JsonValue* iu = so->find("include_usage")) include_usage_chunk = iu->as_bool(false);
  }

  int n_completions = 1;
  if (const JsonValue* nv = body.find("n"); nv && !nv->is_null()) {
    if (!nv->is_number()) return send_json_error(csock, 400, "Bad Request", "'n' must be an integer", keep_alive);
    const int64_t n64 = nv->as_int64(0);
    if (n64 < 1 || n64 > 16) {
      return send_json_error(csock, 400, "Bad Request", "'n' must be in [1, 16]", keep_alive);
    }
    n_completions = static_cast<int>(n64);
  }

  spec::SpecConfig scfg;
  scfg.extra_eos_ids = extra_eos_ids_;
  int max_tokens = resolve_default_max_tokens();
  std::string samp_err;
  if (!parse_sampling_params(body, scfg, max_tokens, samp_err)) {
    return send_json_error(csock, 400, "Bad Request", samp_err, keep_alive);
  }

  if (const JsonValue* lpv = body.find("logprobs"); lpv && !lpv->is_null()) {
    if (lpv->is_bool()) {
      scfg.collect_logprobs = lpv->b;
    } else if (lpv->is_number()) {
      const int64_t k = lpv->as_int64(-1);
      if (k < 0 || k > 20) return send_json_error(csock, 400, "Bad Request", "'logprobs' out of range [0, 20]", keep_alive);
      scfg.collect_logprobs = true;
      scfg.top_logprobs = static_cast<int>(k);
    } else {
      return send_json_error(csock, 400, "Bad Request", "'logprobs' must be a boolean", keep_alive);
    }
  }
  if (const JsonValue* tlp = body.find("top_logprobs"); tlp && !tlp->is_null()) {
    if (!tlp->is_number()) return send_json_error(csock, 400, "Bad Request", "'top_logprobs' must be an integer", keep_alive);
    const int64_t k = tlp->as_int64(-1);
    if (k < 0 || k > 20) {
      return send_json_error(csock, 400, "Bad Request", "'top_logprobs' must be in [0, 20]", keep_alive);
    }
    if (k > 0 && !scfg.collect_logprobs) {
      return send_json_error(csock, 400, "Bad Request", "'top_logprobs' requires 'logprobs': true", keep_alive);
    }
    scfg.top_logprobs = static_cast<int>(k);
  }

  const bool is_muse = (target_.spec().family == model::Family::MuseGlimmer);
  const bool is_gemma4 = (target_.spec().family == model::Family::Gemma4);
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
  if (const JsonValue* r_obj = body.find("reasoning"); r_obj && r_obj->is_object()) {
    if (const JsonValue* ef = r_obj->find("effort"); ef && ef->is_string() && !ef->str.empty()) {
      reasoning_effort = ef->str;
      if (reasoning_effort != "auto") {
        enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
        explicit_thinking = true;
      }
    }
  }
  if (const JsonValue* reas = body.find("enable_thinking"); reas && reas->is_bool()) {
    enable_thinking = reas->b;
    explicit_thinking = true;
  }
  if (const JsonValue* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
    if (const JsonValue* re = ctk->find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
      reasoning_effort = re->str;
      if (reasoning_effort != "auto") {
        enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
        explicit_thinking = true;
      }
    }
    if (const JsonValue* et = ctk->find("enable_thinking"); et && et->is_bool()) {
      enable_thinking = et->b;
      explicit_thinking = true;
    }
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

  const bool tools_active = (!fmt_opts.tools.empty() && fmt_opts.tool_choice != ToolChoiceMode::None);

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
        return send_json_error(csock, 400, "Bad Request",
                               "response_format.type='json_schema' requires a 'json_schema.schema' object", keep_alive);
      }
      schema_json = schema_obj->dump();
      fmt_opts.response_schema_json = schema_json;
      if (!explicit_thinking && !tools_active) {
        enable_thinking = false;
        explicit_thinking = true;
      }
    } else if (rf_type == "json_object") {
      if (const JsonValue* schema_obj = rf->find("schema"); schema_obj && schema_obj->is_object()) {
        schema_json = schema_obj->dump();
      } else {
        schema_json = R"({"type":"object"})";
      }
      fmt_opts.response_schema_json = schema_json;
      if (!explicit_thinking && !tools_active) {
        enable_thinking = false;
        explicit_thinking = true;
      }
    } else if (rf_type != "text") {
      return send_json_error(csock, 400, "Bad Request", "Unsupported response_format.type: " + rf_type, keep_alive);
    }
  }

  std::vector<std::string> all_image_sources;
  for (const auto& m : messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty() && !vision_encoder_) {
    return send_json_error(csock, 400, "Bad Request",
                           "Image inputs require starting bxd serve with --mmproj <vision.gguf>", keep_alive);
  }

  if (is_muse && !explicit_thinking) {
    enable_thinking = tools_active ? true : should_use_muse_thinking_auto(messages, !schema_json.empty());
  }
  fmt_opts.enable_thinking = enable_thinking;
  fmt_opts.reasoning_effort = reasoning_effort;
  fmt_opts.template_style = template_style_;

  MuseInitialChannel muse_init_chan = MuseInitialChannel::User;
  const std::string formatted_prompt =
      format_chat_messages(target_.spec().family, messages, fmt_opts, &muse_init_chan);
  const std::vector<int32_t> raw_prompt_ids = tok_.encode(formatted_prompt);
  if (raw_prompt_ids.empty()) {
    return send_json_error(csock, 400, "Bad Request", "Encoded prompt is empty", keep_alive);
  }

  const uint64_t req_num = ++req_seq_;
  const std::string cmpl_id = "chatcmpl-bxd-" + std::to_string(req_num);
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

  std::vector<int32_t> prompt_ids;
  std::vector<uint64_t> req_img_hashes;
  std::vector<std::shared_ptr<const vision::VisionEncodeResult>> req_img_results;
  std::vector<engine::MultimodalEmbedSpan> mm_spans;
  std::vector<uint64_t> pos_mm_hashes;
  if (!all_image_sources.empty()) {
    req_img_hashes.reserve(all_image_sources.size());
    req_img_results.reserve(all_image_sources.size());
    try {
      {
        std::lock_guard<std::mutex> vlk(vision_mu_);
        for (size_t i = 0; i < all_image_sources.size(); ++i) {
          const uint64_t h = hash_image_source_key(all_image_sources[i], cfg_.allow_local_images);
          req_img_hashes.push_back(h);
          std::shared_ptr<const vision::VisionEncodeResult> hit;
          for (auto it = vision_lru_.begin(); it != vision_lru_.end(); ++it) {
            if (it->first == h) {
              hit = it->second;
              auto entry = std::move(*it);
              vision_lru_.erase(it);
              vision_lru_.push_back(std::move(entry));
              break;
            }
          }
          if (!hit) {
            hit = std::make_shared<vision::VisionEncodeResult>(
                vision_encoder_->encode_source(all_image_sources[i], cfg_.allow_local_images, cfg_.allow_remote_images));
            if (vision_lru_.size() >= 16) vision_lru_.erase(vision_lru_.begin());
            vision_lru_.emplace_back(h, hit);
          }
          req_img_results.push_back(std::move(hit));
        }
      }
      expand_vision_placeholders(raw_prompt_ids, req_img_results, vision_encoder_->spec(), prompt_ids, mm_spans);
      pos_mm_hashes.assign(prompt_ids.size(), 0ull);
      for (size_t si = 0; si < mm_spans.size() && si < req_img_hashes.size(); ++si) {
        const uint64_t base_h = req_img_hashes[si] ? req_img_hashes[si] : 1ull;
        for (int t = 0; t < mm_spans[si].num_tokens; ++t) {
          const int pos = mm_spans[si].token_offset + t;
          if (pos >= 0 && static_cast<size_t>(pos) < pos_mm_hashes.size()) {
            const uint32_t tidx = static_cast<uint32_t>(t + 1);
            pos_mm_hashes[static_cast<size_t>(pos)] = fnv1a_hash_bytes(&tidx, sizeof(tidx), base_h);
          }
        }
      }
    } catch (const std::exception& e) {
      return send_json_error(csock, 400, "Bad Request", std::string("Vision encoding failed: ") + e.what(), keep_alive);
    }
  } else {
    prompt_ids = raw_prompt_ids;
  }

  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int avail_gen = max_ctx - prompt_len - 16;
  if (avail_gen < 1) {
    return send_json_error(csock, 400, "Bad Request",
                           "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                               std::to_string(max_ctx), keep_alive, cfg_.cors_origin);
  }
  max_tokens = std::min(max_tokens, avail_gen);

  std::shared_ptr<const spec::VocabByteTrie> local_trie;
  if (!schema_json.empty() || (tools_active && !is_muse && !is_gemma4)) {
    std::lock_guard<std::mutex> tlk(trie_mu_);
    if (!vocab_trie_) vocab_trie_ = spec::VocabByteTrie::build(tok_);
    local_trie = vocab_trie_;
  }

  std::shared_ptr<spec::JsonSchemaGrammar> resp_grammar;
  if (!schema_json.empty()) {
    try {
      resp_grammar = std::make_shared<spec::JsonSchemaGrammar>(schema_json, local_trie, all_end_toks_);
    } catch (const std::exception& e) {
      return send_json_error(csock, 400, "Bad Request", std::string("Invalid JSON Schema: ") + e.what(), keep_alive);
    }
  }

  // Constrained Tool Calling grammars for Hermes / ChatML / Qwen / Llama 3 / Mistral / Phi `<tool_call>` JSON:
  std::shared_ptr<spec::JsonSchemaGrammar> tool_dispatch_grammar;
  std::vector<std::shared_ptr<spec::JsonSchemaGrammar>> per_tool_grammars;
  if (tools_active && !is_muse && !is_gemma4) {
    std::vector<const ToolDef*> allowed_tools;
    for (const auto& td : fmt_opts.tools) {
      if (is_tool_call_permitted(td.name, fmt_opts.tools, true, fmt_opts.tool_choice, fmt_opts.forced_tool_name)) {
        allowed_tools.push_back(&td);
      }
    }
    if (!allowed_tools.empty()) {
      std::vector<int32_t> tool_ends = all_end_toks_;
      if (tool_call_close_tok_id_ >= 0 &&
          std::find(tool_ends.begin(), tool_ends.end(), tool_call_close_tok_id_) == tool_ends.end()) {
        tool_ends.push_back(tool_call_close_tok_id_);
      }
      try {
        for (const ToolDef* td : allowed_tools) {
          per_tool_grammars.push_back(std::make_shared<spec::JsonSchemaGrammar>(
              build_single_tool_call_schema_json(*td), local_trie, tool_ends));
        }
        if (allowed_tools.size() == 1) {
          tool_dispatch_grammar = per_tool_grammars[0];
        } else {
          tool_dispatch_grammar = std::make_shared<spec::JsonSchemaGrammar>(
              build_multi_tool_dispatch_schema_json(allowed_tools), local_trie, tool_ends);
        }
      } catch (const std::exception& e) {
        return send_json_error(csock, 400, "Bad Request",
                               std::string("Invalid tool parameter JSON Schema: ") + e.what(), keep_alive);
      }
    }
  }

  const bool tool_call_mandatory =
      tools_active &&
      (fmt_opts.tool_choice == ToolChoiceMode::Required || fmt_opts.tool_choice == ToolChoiceMode::Named);

  const spec::JsonSchemaGrammar* initial_grammar = nullptr;
  if (resp_grammar) {
    if (is_muse) {
      if (!tools_active && muse_init_chan == MuseInitialChannel::User) initial_grammar = resp_grammar.get();
    } else if (is_gemma4) {
      if (!tools_active && !enable_thinking) initial_grammar = resp_grammar.get();
    } else {
      if (!tools_active && !enable_thinking) initial_grammar = resp_grammar.get();
    }
  }

  const bool need_dynamic_grammar =
      (tool_dispatch_grammar != nullptr) || (resp_grammar != nullptr && initial_grammar == nullptr) ||
      (is_muse && resp_grammar != nullptr);

  auto make_switcher_for_comp = [rt, is_muse, is_gemma4, enable_thinking, tools_active, tool_call_mandatory,
                                 muse_init_chan, resp_grammar, tool_dispatch_grammar, per_tool_grammars](int /*comp_idx*/)
      -> spec::GrammarSwitchCallback {
    if (!resp_grammar && !tool_dispatch_grammar) return {};
    const auto& tok_ref = *rt->rt.tokenizer;
    if (is_muse) {
      struct MuseGramTrack {
        bool in_hdr = false;
        std::string hdr_buf;
      };
      auto tr = std::make_shared<MuseGramTrack>();
      tr->in_hdr = (muse_init_chan == MuseInitialChannel::Header);
      return [rt, &tok_ref, tr, resp_grammar, tool_call_mandatory](
                 int32_t emitted_tok,
                 const spec::JsonSchemaGrammar* cur_grammar,
                 const spec::JsonGrammarState& /*cur_state*/,
                 spec::DynamicGrammarSwitch& out_switch) -> bool {
        if (!resp_grammar) return false;
        if ((rt->thought_end_tok_id >= 0 && emitted_tok == rt->thought_end_tok_id) ||
            (rt->start_tok_id >= 0 && emitted_tok == rt->start_tok_id)) {
          tr->in_hdr = true;
          tr->hdr_buf.clear();
          if (cur_grammar != nullptr) {
            out_switch = {nullptr, {}};
            return true;
          }
          return false;
        }
        if (rt->content_start_tok_id >= 0 && emitted_tok == rt->content_start_tok_id) {
          if (tr->in_hdr) {
            std::string_view recipient;
            if (const size_t tp = tr->hdr_buf.find("to="); tp != std::string::npos) {
              recipient = trim_sv(std::string_view(tr->hdr_buf).substr(tp + 3));
              size_t sp = 0;
              while (sp < recipient.size() && !std::isspace(static_cast<unsigned char>(recipient[sp]))) ++sp;
              recipient = recipient.substr(0, sp);
            }
            tr->in_hdr = false;
            tr->hdr_buf.clear();
            if (!tool_call_mandatory && (recipient.empty() || recipient == "user")) {
              out_switch = {resp_grammar.get(), resp_grammar->start_state()};
              return true;
            }
          }
          return false;
        }
        if (tr->in_hdr) {
          tr->hdr_buf += tok_ref.decode(std::vector<int32_t>{emitted_tok}, true);
        }
        return false;
      };
    }

    if (is_gemma4) {
      struct G4GramTrack {
        bool in_thought = false;
        bool in_tool_call = false;
        bool engaged_resp = false;
        std::string lead_buf;
      };
      auto tr = std::make_shared<G4GramTrack>();
      tr->in_thought = enable_thinking;
      return [rt, &tok_ref, tr, resp_grammar, tools_active, tool_call_mandatory](
                 int32_t emitted_tok,
                 const spec::JsonSchemaGrammar* cur_grammar,
                 const spec::JsonGrammarState& /*cur_state*/,
                 spec::DynamicGrammarSwitch& out_switch) -> bool {
        if (!resp_grammar) return false;
        if (rt->gemma4_ctrl.channel_open_id >= 0 && emitted_tok == rt->gemma4_ctrl.channel_open_id) {
          tr->in_thought = true;
          if (cur_grammar) { out_switch = {nullptr, {}}; return true; }
          return false;
        }
        if (rt->gemma4_ctrl.channel_close_id >= 0 && emitted_tok == rt->gemma4_ctrl.channel_close_id) {
          tr->in_thought = false;
          tr->lead_buf.clear();
          if (!tools_active && !tool_call_mandatory) {
            tr->engaged_resp = true;
            out_switch = {resp_grammar.get(), resp_grammar->start_state()};
            return true;
          }
          return false;
        }
        if (rt->gemma4_ctrl.tool_call_open_id >= 0 && emitted_tok == rt->gemma4_ctrl.tool_call_open_id) {
          tr->in_tool_call = true;
          if (cur_grammar) { out_switch = {nullptr, {}}; return true; }
          return false;
        }
        if (rt->gemma4_ctrl.tool_call_close_id >= 0 && emitted_tok == rt->gemma4_ctrl.tool_call_close_id) {
          tr->in_tool_call = false;
          tr->lead_buf.clear();
          return false;
        }
        if (!tr->in_thought && !tr->in_tool_call && !tr->engaged_resp && cur_grammar == nullptr && !tool_call_mandatory) {
          if (!tok_ref.is_special(emitted_tok)) {
            tr->lead_buf.append(tok_ref.token_to_bytes(emitted_tok));
            const std::string_view sv = trim_sv(tr->lead_buf);
            if (!sv.empty() && sv.front() != '<') {
              auto st = resp_grammar->start_state();
              if (resp_grammar->step_bytes(st, sv)) {
                tr->engaged_resp = true;
                out_switch = {resp_grammar.get(), std::move(st)};
                return true;
              }
            }
          }
        }
        return false;
      };
    }

    struct TagGramTrack {
      bool in_think = false;
      bool in_tool_json = false;
      bool disambiguated = false;
      bool engaged_resp = false;
      std::string tail_buf;
      std::string tc_json_buf;
    };
    auto tr = std::make_shared<TagGramTrack>();
    return [rt, &tok_ref, tr, resp_grammar, tool_dispatch_grammar, per_tool_grammars, tools_active, tool_call_mandatory](
               int32_t emitted_tok,
               const spec::JsonSchemaGrammar* cur_grammar,
               const spec::JsonGrammarState& cur_state,
               spec::DynamicGrammarSwitch& out_switch) -> bool {
      if (tr->in_tool_json && cur_grammar != nullptr && cur_grammar != resp_grammar.get()) {
        if (!tok_ref.is_special(emitted_tok)) {
          tr->tc_json_buf.append(tok_ref.token_to_bytes(emitted_tok));
        }
        if (cur_grammar->can_end(cur_state)) {
          tr->in_tool_json = false;
          tr->tc_json_buf.clear();
          tr->tail_buf.clear();
          out_switch = {nullptr, {}};
          return true;
        }
        if (!tr->disambiguated && per_tool_grammars.size() > 1) {
          int match_cnt = 0;
          size_t match_idx = 0;
          spec::JsonGrammarState matched_st{};
          for (size_t j = 0; j < per_tool_grammars.size(); ++j) {
            auto st_j = per_tool_grammars[j]->start_state();
            if (per_tool_grammars[j]->step_bytes(st_j, tr->tc_json_buf)) {
              ++match_cnt;
              match_idx = j;
              matched_st = std::move(st_j);
            }
          }
          if (match_cnt == 1) {
            tr->disambiguated = true;
            out_switch = {per_tool_grammars[match_idx].get(), std::move(matched_st)};
            return true;
          }
        }
        return false;
      }

      std::string piece;
      if (rt->think_open_tok_id >= 0 && emitted_tok == rt->think_open_tok_id) piece = "<think>";
      else if (rt->think_close_tok_id >= 0 && emitted_tok == rt->think_close_tok_id) piece = "</think>";
      else if (rt->thought_open_tok_id >= 0 && emitted_tok == rt->thought_open_tok_id) piece = "<thought>";
      else if (rt->thought_close_tok_id >= 0 && emitted_tok == rt->thought_close_tok_id) piece = "</thought>";
      else if (rt->tool_call_open_tok_id >= 0 && emitted_tok == rt->tool_call_open_tok_id) piece = "<tool_call>";
      else if (rt->tool_call_close_tok_id >= 0 && emitted_tok == rt->tool_call_close_tok_id) piece = "</tool_call>";
      else if (!tok_ref.is_special(emitted_tok)) piece = tok_ref.token_to_bytes(emitted_tok);

      if (!piece.empty()) {
        tr->tail_buf.append(piece);
        if (tr->tail_buf.size() > 128) tr->tail_buf.erase(0, tr->tail_buf.size() - 96);
      }

      if (!tr->in_think) {
        if (tr->tail_buf.find("<think>") != std::string::npos ||
            tr->tail_buf.find("<thought>") != std::string::npos) {
          tr->in_think = true;
          tr->tail_buf.clear();
          if (cur_grammar != nullptr) {
            out_switch = {nullptr, {}};
            return true;
          }
          return false;
        }
      } else {
        const size_t c1 = tr->tail_buf.find("</think>");
        const size_t c2 = tr->tail_buf.find("</thought>");
        if (c1 != std::string::npos || c2 != std::string::npos) {
          const size_t after_pos = (c1 != std::string::npos) ? (c1 + 8) : (c2 + 10);
          const std::string after = tr->tail_buf.substr(after_pos);
          tr->in_think = false;
          tr->tail_buf = after;
          if (resp_grammar && !tools_active && !tool_call_mandatory) {
            auto st = resp_grammar->start_state();
            if (after.empty() || resp_grammar->step_bytes(st, after)) {
              tr->engaged_resp = true;
              out_switch = {resp_grammar.get(), std::move(st)};
              return true;
            }
          }
        }
        return false;
      }

      if (tool_dispatch_grammar) {
        const size_t tc_pos = tr->tail_buf.find("<tool_call>");
        if (tc_pos != std::string::npos) {
          const std::string after = tr->tail_buf.substr(tc_pos + 11);
          const spec::JsonSchemaGrammar* g0 =
              (per_tool_grammars.size() == 1) ? per_tool_grammars[0].get() : tool_dispatch_grammar.get();
          auto st = g0->start_state();
          if (after.empty() || g0->step_bytes(st, after)) {
            tr->in_tool_json = true;
            tr->disambiguated = (per_tool_grammars.size() <= 1);
            tr->tc_json_buf = after;
            tr->tail_buf.clear();
            out_switch = {g0, std::move(st)};
            return true;
          }
        }
      }

      if (resp_grammar && !tr->engaged_resp && cur_grammar == nullptr && !tool_call_mandatory) {
        const std::string_view sv = trim_sv(tr->tail_buf);
        if (!sv.empty() && sv.front() != '<') {
          auto st = resp_grammar->start_state();
          if (resp_grammar->step_bytes(st, sv)) {
            tr->engaged_resp = true;
            out_switch = {resp_grammar.get(), std::move(st)};
            return true;
          }
        }
      }
      return false;
    };
  };

  const bool parse_think_tags = (!is_muse && !is_gemma4 && (schema_json.empty() || tools_active || enable_thinking));

  struct CompStreamBox {
    tok::StreamDecoder content_dec;
    StopSequenceFilter stop_filter;
    std::unique_ptr<MuseOutputStreamParser> muse_parser;
    std::unique_ptr<Gemma4OutputStreamParser> gemma4_parser;
    std::unique_ptr<TagOutputStreamParser> tag_parser;
    std::string acc_content;
    std::string acc_reasoning;
    std::vector<ToolCall> acc_tool_calls;
    std::vector<spec::TokenLogprob> emitted_logprobs;
    spec::SpecResult res;
    bool role_sent = false;
    bool done = false;

    CompStreamBox(const tok::Tokenizer& t, const std::vector<std::string>& stops)
        : content_dec(t), stop_filter(stops) {}
  };

  std::vector<std::unique_ptr<CompStreamBox>> boxes;
  boxes.reserve(static_cast<size_t>(n_completions));
  for (int ci = 0; ci < n_completions; ++ci) {
    auto bx = std::make_unique<CompStreamBox>(tok_, stop_seqs);
    if (is_muse) {
      bx->muse_parser = std::make_unique<MuseOutputStreamParser>(
          tok_, start_tok_id_, thought_end_tok_id_, content_start_tok_id_,
          muse_init_chan,
          (muse_init_chan == MuseInitialChannel::Tool) ? fmt_opts.forced_tool_name : "",
          fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name, fmt_opts.parallel_tool_calls);
    } else if (is_gemma4 && (schema_json.empty() || tools_active || enable_thinking)) {
      bx->gemma4_parser = std::make_unique<Gemma4OutputStreamParser>(
          &tok_, gemma4_ctrl_,
          /*parse_channels=*/(schema_json.empty() || enable_thinking || tools_active),
          /*initial_in_thought=*/false,
          fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name, fmt_opts.parallel_tool_calls);
    } else if (parse_think_tags || tools_active) {
      bx->tag_parser = std::make_unique<TagOutputStreamParser>(
          parse_think_tags, /*initial_in_think=*/false,
          fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name, fmt_opts.parallel_tool_calls);
    }
    boxes.push_back(std::move(bx));
  }

  std::mutex sse_mu;
  bool sse_headers_sent = false;
  bool sse_chunked_ka = keep_alive;
  std::atomic<bool> client_disconnected{false};
  AsyncSseStream async_sse(csock, sse_chunked_ka, client_disconnected);
  bool use_async_sse = false;

  auto emit_sse_frame = [&](std::string frame) -> bool {
    if (use_async_sse) return async_sse.enqueue_frame(std::move(frame));
    if (!send_sse_payload(csock, frame, sse_chunked_ka)) {
      client_disconnected.store(true);
      return false;
    }
    return true;
  };

  auto ensure_sse_headers_locked = [&](int comp_idx) -> bool {
    if (client_disconnected.load()) return false;
    if (!sse_headers_sent) {
      sse_headers_sent = true;
      const std::string hdr = build_stream_http_headers("text/event-stream; charset=utf-8", sse_chunked_ka, cfg_.cors_origin);
      if (!send_all(csock, hdr)) {
        client_disconnected.store(true);
        return false;
      }
    }
    auto& bx = *boxes[static_cast<size_t>(comp_idx)];
    if (!bx.role_sent) {
      bx.role_sent = true;
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(cmpl_id);
      jw.key("object").value("chat.completion.chunk");
      jw.key("created").value(created_ts);
      jw.key("model").value(active_model_id);
      jw.key("choices").begin_array();
      jw.begin_object();
      jw.key("index").value(comp_idx);
      jw.key("delta").begin_object();
      jw.key("role").value("assistant");
      if (!tools_active) jw.key("content").value("");
      jw.end_object();
      jw.key("finish_reason").null();
      jw.end_object();
      jw.end_array();
      jw.end_object();
      if (!emit_sse_frame("data: " + jw.str() + "\n\n")) {
        return false;
      }
    }
    return true;
  };

  auto send_sse_delta = [&](int comp_idx,
                            std::string_view field_name,
                            std::string_view text,
                            const spec::TokenLogprob* lp) -> bool {
    if (text.empty() && lp == nullptr) return true;
    std::lock_guard<std::mutex> slk(sse_mu);
    if (!ensure_sse_headers_locked(comp_idx)) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(active_model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(comp_idx);
    jw.key("delta").begin_object();
    if (!text.empty()) jw.key(field_name).value(text);
    jw.end_object();
    if (lp && scfg.collect_logprobs) {
      jw.key("logprobs").begin_object();
      jw.key("content").begin_array();
      write_chat_token_logprob_json(jw, tok_, *lp);
      jw.end_array();
      jw.end_object();
    }
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();

    return emit_sse_frame("data: " + jw.str() + "\n\n");
  };

  auto emit_tool_calls = [&](int comp_idx, std::vector<ToolCall>& parsed_tcs) -> bool {
    auto& bx = *boxes[static_cast<size_t>(comp_idx)];
    for (auto& tc : parsed_tcs) {
      if (!fmt_opts.parallel_tool_calls && !bx.acc_tool_calls.empty()) break;
      if (!is_tool_call_permitted(tc.name, fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name)) {
        continue;
      }
      const size_t tc_idx = bx.acc_tool_calls.size();
      if (tc.id.empty()) {
        tc.id = "call_bxd_" + std::to_string(req_num) + "_" + std::to_string(comp_idx) + "_" + std::to_string(tc_idx);
      }
      bx.acc_tool_calls.push_back(tc);
      if (stream) {
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!ensure_sse_headers_locked(comp_idx)) return false;
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("id").value(cmpl_id);
        jw.key("object").value("chat.completion.chunk");
        jw.key("created").value(created_ts);
        jw.key("model").value(active_model_id);
        jw.key("choices").begin_array();
        jw.begin_object();
        jw.key("index").value(comp_idx);
        jw.key("delta").begin_object();
        jw.key("tool_calls").begin_array();
        jw.begin_object();
        jw.key("index").value(static_cast<int64_t>(tc_idx));
        jw.key("id").value(tc.id);
        jw.key("type").value("function");
        jw.key("function").begin_object();
        jw.key("name").value(tc.name);
        jw.key("arguments").value(tc.arguments);
        jw.end_object();
        jw.end_object();
        jw.end_array();
        jw.end_object();
        jw.key("finish_reason").null();
        jw.end_object();
        jw.end_array();
        jw.end_object();
        if (!emit_sse_frame("data: " + jw.str() + "\n\n")) {
          return false;
        }
      }
    }
    return true;
  };

  auto dispatch_parsed_chunk = [&](int comp_idx, MuseParsedChunk& chunk, const spec::TokenLogprob* lp) -> bool {
    auto& bx = *boxes[static_cast<size_t>(comp_idx)];
    bool lp_sent = false;
    if (!chunk.reasoning_delta.empty()) {
      bx.acc_reasoning += chunk.reasoning_delta;
      if (stream && !send_sse_delta(comp_idx, "reasoning_content", chunk.reasoning_delta, lp)) return false;
      lp_sent = true;
    }
    if (!chunk.content_delta.empty()) {
      std::string emit_chunk;
      const bool matched_stop = bx.stop_filter.push(chunk.content_delta, emit_chunk);
      if (!emit_chunk.empty()) {
        bx.acc_content += emit_chunk;
        if (stream && !send_sse_delta(comp_idx, "content", emit_chunk, lp_sent ? nullptr : lp)) return false;
        lp_sent = true;
      }
      if (matched_stop) return false;
    }
    if (!chunk.tool_calls.empty()) {
      if (!emit_tool_calls(comp_idx, chunk.tool_calls)) return false;
      if (!fmt_opts.parallel_tool_calls && !bx.acc_tool_calls.empty()) return false;
    }
    if (stream && scfg.collect_logprobs && lp != nullptr && !lp_sent) {
      if (!send_sse_delta(comp_idx, "content", "", lp)) return false;
    }
    return true;
  };

  auto is_active_tag_token = [&](int32_t tid) -> bool {
    if (tid < 0) return false;
    if (parse_think_tags &&
        (tid == think_open_tok_id_ || tid == think_close_tok_id_ ||
         tid == thought_open_tok_id_ || tid == thought_close_tok_id_)) {
      return true;
    }
    if (tools_active && (tid == tool_call_open_tok_id_ || tid == tool_call_close_tok_id_)) {
      return true;
    }
    return false;
  };

  auto on_comp_tok = [&](int comp_idx, int32_t tok_id, const spec::TokenLogprob* lp) -> bool {
    auto& bx = *boxes[static_cast<size_t>(comp_idx)];
    if (scfg.collect_logprobs && lp != nullptr) {
      bx.emitted_logprobs.push_back(*lp);
    }
    if (bx.muse_parser) {
      MuseParsedChunk chunk;
      bx.muse_parser->push_token(tok_id, chunk);
      return dispatch_parsed_chunk(comp_idx, chunk, lp);
    }
    if (bx.gemma4_parser) {
      MuseParsedChunk chunk;
      bx.gemma4_parser->push_token(tok_id, chunk);
      return dispatch_parsed_chunk(comp_idx, chunk, lp);
    }
    const bool keep_special = is_active_tag_token(tok_id);
    const std::string piece = bx.content_dec.push(tok_id, /*skip_special=*/!keep_special);
    if (piece.empty()) {
      if (stream && scfg.collect_logprobs && lp != nullptr) {
        return send_sse_delta(comp_idx, "content", "", lp);
      }
      return true;
    }
    if (bx.tag_parser) {
      MuseParsedChunk chunk;
      bx.tag_parser->push_text(piece, chunk);
      return dispatch_parsed_chunk(comp_idx, chunk, lp);
    }
    std::string emit_chunk;
    const bool matched_stop = bx.stop_filter.push(piece, emit_chunk);
    if (!emit_chunk.empty()) {
      bx.acc_content += emit_chunk;
      if (stream && !send_sse_delta(comp_idx, "content", emit_chunk, lp)) return false;
    } else if (stream && scfg.collect_logprobs && lp != nullptr) {
      if (!send_sse_delta(comp_idx, "content", "", lp)) return false;
    }
    return !matched_stop;
  };

  const bool allow_relax =
      (scfg.temperature <= 0.0f && !resp_grammar && !tool_dispatch_grammar && !scfg.collect_logprobs);
  scfg.window_size = (rt->rt.default_spec_window > 0) ? rt->rt.default_spec_window : cfg_.default_spec_window;
  scfg.relax_r = allow_relax ? cfg_.default_relax_r : 0.0f;
  scfg.relax_r_prose = allow_relax ? cfg_.default_relax_r_prose : 0.0f;
  scfg.adaptive_relax = true;
  scfg.grammar = initial_grammar;
  scfg.tokenizer = &tok_;
  scfg.mm_spans = std::move(mm_spans);
  scfg.pos_mm_hashes = std::move(pos_mm_hashes);
  scfg.is_cancelled = [this, csock, &client_disconnected]() -> bool {
    if (stop_requested_.load() || client_disconnected.load()) return true;
    if (is_socket_disconnected_nonblocking(csock)) {
      client_disconnected.store(true);
      return true;
    }
    return false;
  };

  if (stream) {
    std::lock_guard<std::mutex> slk(sse_mu);
    if (!ensure_sse_headers_locked(0)) {
      return false;
    }
  }

  if (scheduler_) {
    auto done_latch = std::make_shared<CompletionDoneLatch>();
    use_async_sse = stream;

    spec::BatchRequestSpec breq;
    breq.request_id = req_num;
    breq.prompt = prompt_ids;
    breq.max_new_tokens = max_tokens;
    breq.eos_id = tok_.eos_id();
    breq.num_completions = n_completions;
    breq.cfg = scfg;
    breq.cfg.preserve_kv_on_exit = (scheduler_->max_slots() == 1 && n_completions == 1);
    if (need_dynamic_grammar) {
      breq.make_grammar_switcher = make_switcher_for_comp;
    }
    breq.on_completion_token = on_comp_tok;
    breq.on_completion_done = [&, done_latch](int comp_idx, spec::SpecResult&& r) {
      std::lock_guard<std::mutex> dlk(done_latch->mu);
      boxes[static_cast<size_t>(comp_idx)]->res = std::move(r);
      boxes[static_cast<size_t>(comp_idx)]->done = true;
      ++done_latch->done_count;
      if (done_latch->done_count >= static_cast<size_t>(n_completions) && stream) {
        async_sse.mark_producer_done();
      }
      done_latch->cv.notify_all();
    };
    scheduler_->enqueue_request(std::move(breq));

    if (use_async_sse) {
      if (!async_sse.drain_until_done()) {
        scheduler_->notify_work();
      }
    }
    done_latch->wait_all(static_cast<size_t>(n_completions));
    use_async_sse = false;
  } else {
    std::lock_guard<std::mutex> lock(engine_mu_);
    size_t lcp = 0;
    size_t img_safe_limit = prompt_ids.size() - 1;
    if (!req_img_hashes.empty() || !cached_img_hashes_.empty()) {
      size_t match_imgs = 0;
      while (match_imgs < req_img_hashes.size() && match_imgs < cached_img_hashes_.size() &&
             req_img_hashes[match_imgs] == cached_img_hashes_[match_imgs]) {
        ++match_imgs;
      }
      if (match_imgs < scfg.mm_spans.size()) {
        img_safe_limit = std::min(img_safe_limit, static_cast<size_t>(std::max(0, scfg.mm_spans[match_imgs].token_offset - 1)));
      } else if (match_imgs < cached_img_hashes_.size()) {
        img_safe_limit = 0;
      }
    }
    const size_t max_lcp = std::min(cached_kv_tokens_.size(), img_safe_limit);
    while (lcp < max_lcp && cached_kv_tokens_[lcp] == prompt_ids[lcp]) ++lcp;

    cached_kv_tokens_.clear();
    cached_img_hashes_.clear();
    cached_img_results_.clear();
    try {
      for (int ci = 0; ci < n_completions; ++ci) {
        spec::SpecConfig c_cfg = scfg;
        c_cfg.reuse_prefix_len = (ci == 0) ? static_cast<int>(lcp) : 0;
        c_cfg.preserve_kv_on_exit = (n_completions == 1);
        c_cfg.seed = scfg.seed + static_cast<uint64_t>(ci) * 0x9E3779B97F4A7C15ULL;
        if (need_dynamic_grammar) c_cfg.on_grammar_switch = make_switcher_for_comp(ci);
        c_cfg.on_token_ex = [&](int32_t tid, const spec::TokenLogprob* lp) {
          return on_comp_tok(ci, tid, lp);
        };
        boxes[static_cast<size_t>(ci)]->res = spec::generate_speculative(
            target_, companion_drafter_, prompt_ids, max_tokens, tok_.eos_id(), c_cfg, dflash_drafter_);
      }
    } catch (const std::exception& e) {
      if (!sse_headers_sent) {
        return send_json_error(csock, 500, "Internal Server Error", std::string("Inference failed: ") + e.what(), keep_alive);
      }
      return false;
    }
    if (n_completions == 1 && boxes[0]->res.committed_kv_len > 0) {
      cached_kv_tokens_.assign(prompt_ids.begin(), prompt_ids.end());
      cached_kv_tokens_.insert(cached_kv_tokens_.end(), boxes[0]->res.tokens.begin(), boxes[0]->res.tokens.end());
      if (static_cast<size_t>(boxes[0]->res.committed_kv_len) <= cached_kv_tokens_.size()) {
        cached_kv_tokens_.resize(static_cast<size_t>(boxes[0]->res.committed_kv_len));
        cached_img_hashes_ = std::move(req_img_hashes);
        cached_img_results_ = std::move(req_img_results);
      } else {
        cached_kv_tokens_.clear();
      }
    }
  }

  bool any_failed = false;
  bool any_kv_exh = false;
  bool any_cancelled = false;
  std::string first_err_msg;
  for (int ci = 0; ci < n_completions; ++ci) {
    const auto& r = boxes[static_cast<size_t>(ci)]->res;
    if (r.failed) {
      any_failed = true;
      any_kv_exh = any_kv_exh || r.kv_exhausted;
      if (first_err_msg.empty()) first_err_msg = r.error_message;
    }
    if (r.cancelled) any_cancelled = true;
  }
  if (client_disconnected.load() || any_cancelled) {
    return false;
  }
  if (any_failed) {
    const std::string msg = first_err_msg.empty() ? "Inference failed" : first_err_msg;
    if (!stream || !sse_headers_sent) {
      return send_json_error(csock, any_kv_exh ? 503 : 500,
                             any_kv_exh ? "Service Unavailable" : "Internal Server Error", msg, keep_alive);
    }
    vx::JsonWriter ejw;
    ejw.begin_object();
    ejw.key("error").begin_object();
    ejw.key("message").value(msg);
    ejw.key("type").value(any_kv_exh ? "server_overloaded" : "server_error");
    ejw.end_object();
    ejw.end_object();
    (void)send_sse_payload(csock, "data: " + ejw.str() + "\n\ndata: [DONE]\n\n", sse_chunked_ka);
    if (sse_chunked_ka) (void)send_all(csock, "0\r\n\r\n");
    return false;
  }

  // Flush trailing decoder/parser state for every completion:
  int total_completion_tokens = 0;
  std::vector<std::string_view> finish_reasons(static_cast<size_t>(n_completions), "length");
  for (int ci = 0; ci < n_completions; ++ci) {
    auto& bx = *boxes[static_cast<size_t>(ci)];
    auto flush_parsed_tail = [&](MuseParsedChunk& tail) {
      if (bx.stop_filter.hit_stop()) return;
      if (!tail.reasoning_delta.empty()) {
        bx.acc_reasoning += tail.reasoning_delta;
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "reasoning_content", tail.reasoning_delta, nullptr);
      }
      if (!tail.content_delta.empty()) {
        std::string emit_tail;
        (void)bx.stop_filter.push(tail.content_delta, emit_tail);
        if (!emit_tail.empty()) {
          bx.acc_content += emit_tail;
          if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", emit_tail, nullptr);
        }
      }
      if (!tail.tool_calls.empty() && !client_disconnected.load() && !bx.stop_filter.hit_stop()) {
        (void)emit_tool_calls(ci, tail.tool_calls);
      }
    };

    if (bx.muse_parser) {
      MuseParsedChunk tail;
      bx.muse_parser->finish(tail);
      flush_parsed_tail(tail);
    } else if (bx.gemma4_parser) {
      MuseParsedChunk tail;
      bx.gemma4_parser->finish(tail);
      flush_parsed_tail(tail);
    } else if (bx.tag_parser) {
      const std::string ctail = bx.content_dec.flush();
      if (!ctail.empty() && !bx.stop_filter.hit_stop()) {
        MuseParsedChunk ch;
        bx.tag_parser->push_text(ctail, ch);
        flush_parsed_tail(ch);
      }
      MuseParsedChunk fin;
      bx.tag_parser->finish(fin);
      flush_parsed_tail(fin);
    } else {
      const std::string ctail = bx.content_dec.flush();
      if (!ctail.empty()) {
        std::string emit_tail;
        (void)bx.stop_filter.push(ctail, emit_tail);
        if (!emit_tail.empty()) {
          bx.acc_content += emit_tail;
          if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", emit_tail, nullptr);
        }
      }
    }
    const std::string held_tail = bx.stop_filter.flush();
    if (!held_tail.empty()) {
      bx.acc_content += held_tail;
      if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", held_tail, nullptr);
    }

    const int comp_toks = std::max(0, static_cast<int>(bx.res.tokens.size()) - (bx.res.hit_stop_token ? 1 : 0));
    total_completion_tokens += comp_toks;
    const bool natural_stop = (bx.res.hit_stop_token || bx.stop_filter.hit_stop());

    if (tool_call_mandatory && natural_stop && bx.acc_tool_calls.empty()) {
      const std::string err_msg =
          (fmt_opts.tool_choice == ToolChoiceMode::Named)
              ? ("Model finished without invoking required tool '" + fmt_opts.forced_tool_name + "'")
              : "Model finished without invoking any required tool";
      if (!stream || !sse_headers_sent) {
        return send_json_error(csock, 502, "Bad Gateway", err_msg, keep_alive);
      }
      if (!client_disconnected.load()) {
        vx::JsonWriter ejw;
        ejw.begin_object();
        ejw.key("error").begin_object();
        ejw.key("message").value(err_msg);
        ejw.key("type").value("server_error");
        ejw.key("code").value("required_tool_not_called");
        ejw.end_object();
        ejw.end_object();
        (void)send_sse_payload(csock, "data: " + ejw.str() + "\n\ndata: [DONE]\n\n", sse_chunked_ka);
        if (sse_chunked_ka) (void)send_all(csock, "0\r\n\r\n");
      }
      return sse_chunked_ka && !client_disconnected.load();
    }

    finish_reasons[static_cast<size_t>(ci)] =
        !bx.acc_tool_calls.empty() ? "tool_calls" : (natural_stop ? "stop" : "length");
  }

  const auto& r0 = boxes[0]->res;
  std::printf("[REQ #%llu] prompt=%d (reused=%d, prefill=%d in %.1f ms) | n=%d gen=%d tok in %.1f ms (%.2f tok/s, E[tau]=%.2f) | stream=%s%s%s\n",
              static_cast<unsigned long long>(req_num),
              prompt_len,
              r0.reused_prefix_tokens,
              r0.prefilled_tokens,
              r0.prefill_ms,
              n_completions,
              total_completion_tokens,
              r0.gen_ms,
              r0.tok_per_sec(),
              r0.mean_tau(),
              stream ? "yes" : "no",
              resp_grammar ? " | json_schema" : "",
              !boxes[0]->acc_tool_calls.empty() ? " | tool_calls" : "");

  if (stream) {
    if (client_disconnected.load()) return false;
    std::lock_guard<std::mutex> slk(sse_mu);
    std::string tail_frames;
    for (int ci = 0; ci < n_completions; ++ci) {
      if (!ensure_sse_headers_locked(ci)) return false;
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(cmpl_id);
      jw.key("object").value("chat.completion.chunk");
      jw.key("created").value(created_ts);
      jw.key("model").value(active_model_id);
      jw.key("choices").begin_array();
      jw.begin_object();
      jw.key("index").value(ci);
      jw.key("delta").begin_object().end_object();
      jw.key("finish_reason").value(finish_reasons[static_cast<size_t>(ci)]);
      jw.end_object();
      jw.end_array();
      if (!include_usage_chunk && ci + 1 == n_completions) {
        write_usage_and_telemetry(jw, prompt_len, total_completion_tokens, r0);
      }
      jw.end_object();
      tail_frames += "data: " + jw.str() + "\n\n";
    }
    if (include_usage_chunk) {
      vx::JsonWriter ujw;
      ujw.begin_object();
      ujw.key("id").value(cmpl_id);
      ujw.key("object").value("chat.completion.chunk");
      ujw.key("created").value(created_ts);
      ujw.key("model").value(active_model_id);
      ujw.key("choices").begin_array().end_array();
      write_usage_and_telemetry(ujw, prompt_len, total_completion_tokens, r0);
      ujw.end_object();
      tail_frames += "data: " + ujw.str() + "\n\n";
    }
    tail_frames += "data: [DONE]\n\n";
    if (!send_sse_payload(csock, tail_frames, sse_chunked_ka)) return false;
    if (sse_chunked_ka && !send_all(csock, "0\r\n\r\n")) return false;
    return sse_chunked_ka;
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(cmpl_id);
  jw.key("object").value("chat.completion");
  jw.key("created").value(created_ts);
  jw.key("model").value(active_model_id);
  jw.key("choices").begin_array();
  for (int ci = 0; ci < n_completions; ++ci) {
    const auto& bx = *boxes[static_cast<size_t>(ci)];
    jw.begin_object();
    jw.key("index").value(ci);
    jw.key("message").begin_object();
    jw.key("role").value("assistant");
    if (!bx.acc_tool_calls.empty() && bx.acc_content.empty()) {
      jw.key("content").null();
    } else {
      jw.key("content").value(bx.acc_content);
    }
    if (!bx.acc_reasoning.empty()) {
      jw.key("reasoning_content").value(bx.acc_reasoning);
    }
    if (!bx.acc_tool_calls.empty()) {
      jw.key("tool_calls").begin_array();
      for (const auto& tc : bx.acc_tool_calls) {
        jw.begin_object();
        jw.key("id").value(tc.id);
        jw.key("type").value("function");
        jw.key("function").begin_object();
        jw.key("name").value(tc.name);
        jw.key("arguments").value(tc.arguments);
        jw.end_object();
        jw.end_object();
      }
      jw.end_array();
    }
    jw.end_object();
    if (scfg.collect_logprobs) {
      jw.key("logprobs").begin_object();
      jw.key("content").begin_array();
      for (const auto& lp : bx.emitted_logprobs) {
        write_chat_token_logprob_json(jw, tok_, lp);
      }
      jw.end_array();
      jw.end_object();
    } else {
      jw.key("logprobs").null();
    }
    jw.key("finish_reason").value(finish_reasons[static_cast<size_t>(ci)]);
    jw.end_object();
  }
  jw.end_array();
  write_usage_and_telemetry(jw, prompt_len, total_completion_tokens, r0);
  jw.end_object();

  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_text_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);

  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  auto& target_ = *rt->rt.target;
  auto* companion_drafter_ = rt->rt.companion_drafter;
  auto* dflash_drafter_ = rt->rt.dflash_drafter;
  const auto& tok_ = *rt->rt.tokenizer;
  const std::string& active_model_id = rt->rt.model_id;
  const int max_ctx = rt->rt.max_context;
  const auto& extra_eos_ids_ = rt->extra_eos_ids;
  auto& scheduler_ = rt->scheduler;
  auto& engine_mu_ = rt->engine_mu;
  auto& cached_kv_tokens_ = rt->cached_kv_tokens;
  auto& cached_img_hashes_ = rt->cached_img_hashes;
  auto& cached_img_results_ = rt->cached_img_results;

  std::vector<std::vector<int32_t>> prompts;
  std::vector<std::string> prompt_texts;
  std::string perr;
  if (!parse_prompt_list_or_token_arrays(body.find("prompt"), tok_, prompts, &prompt_texts, perr)) {
    return send_json_error(csock, 400, "Bad Request", perr, keep_alive);
  }
  if (prompts.size() > 64) {
    return send_json_error(csock, 400, "Bad Request", "Batched /v1/completions supports at most 64 prompts per call", keep_alive);
  }

  int n_completions = 1;
  if (const JsonValue* nv = body.find("n"); nv && !nv->is_null()) {
    if (!nv->is_number()) return send_json_error(csock, 400, "Bad Request", "'n' must be an integer", keep_alive);
    const int64_t n64 = nv->as_int64(0);
    if (n64 < 1 || n64 > 16) return send_json_error(csock, 400, "Bad Request", "'n' must be in [1, 16]", keep_alive);
    n_completions = static_cast<int>(n64);
  }

  const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
  bool include_usage_chunk = false;
  if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
    if (const JsonValue* iu = so->find("include_usage")) include_usage_chunk = iu->as_bool(false);
  }
  const bool echo = body.find("echo") ? body.find("echo")->as_bool(false) : false;
  spec::SpecConfig scfg;
  scfg.extra_eos_ids = extra_eos_ids_;
  int max_tokens = resolve_default_max_tokens();
  std::string samp_err;
  if (!parse_sampling_params(body, scfg, max_tokens, samp_err)) {
    return send_json_error(csock, 400, "Bad Request", samp_err, keep_alive);
  }

  if (const JsonValue* lpv = body.find("logprobs"); lpv && !lpv->is_null()) {
    if (lpv->is_number()) {
      const int64_t k = lpv->as_int64(-1);
      if (k < 0 || k > 20) return send_json_error(csock, 400, "Bad Request", "'logprobs' must be in [0, 20]", keep_alive);
      scfg.collect_logprobs = true;
      scfg.top_logprobs = static_cast<int>(k);
    } else if (lpv->is_bool() && lpv->b) {
      scfg.collect_logprobs = true;
      scfg.top_logprobs = 0;
    } else if (!lpv->is_bool()) {
      return send_json_error(csock, 400, "Bad Request", "'logprobs' must be an integer in [0, 20] or null", keep_alive);
    }
  }

  std::vector<std::string> stop_seqs;
  if (const JsonValue* st = body.find("stop")) {
    if (st->is_string() && !st->str.empty()) stop_seqs.push_back(st->str);
    else if (st->is_array()) {
      for (const auto& elem : st->arr) {
        if (elem.is_string() && !elem.str.empty()) stop_seqs.push_back(elem.str);
      }
    }
  }

  int total_prompt_tokens = 0;
  int min_avail_gen = max_ctx;
  for (const auto& pids : prompts) {
    const int plen = static_cast<int>(pids.size());
    total_prompt_tokens += plen;
    const int avail = max_ctx - plen - 16;
    if (avail < 1) {
      return send_json_error(csock, 400, "Bad Request",
                             "Prompt length (" + std::to_string(plen) + " tokens) exceeds server --ctx " +
                                 std::to_string(max_ctx), keep_alive, cfg_.cors_origin);
    }
    min_avail_gen = std::min(min_avail_gen, avail);
  }
  max_tokens = std::min(max_tokens, min_avail_gen);

  const uint64_t req_num = ++req_seq_;
  const std::string cmpl_id = "cmpl-bxd-" + std::to_string(req_num);
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

  const size_t total_choices = prompts.size() * static_cast<size_t>(n_completions);
  struct TextChoiceBox {
    tok::StreamDecoder dec;
    StopSequenceFilter stop_filter;
    std::string acc_text;
    std::vector<spec::TokenLogprob> emitted_logprobs;
    spec::SpecResult res;
    int text_offset_cursor = 0;
    bool echo_sent = false;
    bool done = false;

    TextChoiceBox(const tok::Tokenizer& t, const std::vector<std::string>& stops)
        : dec(t), stop_filter(stops) {}
  };
  std::vector<std::unique_ptr<TextChoiceBox>> choices;
  choices.reserve(total_choices);
  for (size_t p = 0; p < prompts.size(); ++p) {
    for (int c = 0; c < n_completions; ++c) {
      auto bx = std::make_unique<TextChoiceBox>(tok_, stop_seqs);
      if (echo && p < prompt_texts.size()) {
        bx->acc_text = prompt_texts[p];
        bx->text_offset_cursor = static_cast<int>(prompt_texts[p].size());
      }
      choices.push_back(std::move(bx));
    }
  }

  std::mutex sse_mu;
  bool sse_headers_sent = false;
  bool sse_chunked_ka = keep_alive;
  std::atomic<bool> client_disconnected{false};
  AsyncSseStream async_text_sse(csock, sse_chunked_ka, client_disconnected);
  bool use_async_text_sse = false;

  auto send_text_sse = [&](int choice_idx,
                           std::string_view text,
                           const spec::TokenLogprob* lp,
                           std::string_view finish_r) -> bool {
    std::lock_guard<std::mutex> slk(sse_mu);
    if (client_disconnected.load()) return false;
    if (!sse_headers_sent) {
      sse_headers_sent = true;
      const std::string hdr = build_stream_http_headers("text/event-stream; charset=utf-8", sse_chunked_ka, cfg_.cors_origin);
      if (!send_all(csock, hdr)) {
        client_disconnected.store(true);
        return false;
      }
    }
    auto& bx = *choices[static_cast<size_t>(choice_idx)];
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("text_completion");
    jw.key("created").value(created_ts);
    jw.key("model").value(active_model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(choice_idx);
    jw.key("text").value(text);
    if (scfg.collect_logprobs && lp != nullptr) {
      write_text_completions_logprobs_json(jw, tok_, std::span<const spec::TokenLogprob>(lp, 1), bx.text_offset_cursor);
      bx.text_offset_cursor += static_cast<int>(text.size());
    } else {
      jw.key("logprobs").null();
    }
    if (finish_r.empty()) jw.key("finish_reason").null();
    else jw.key("finish_reason").value(finish_r);
    jw.end_object();
    jw.end_array();
    jw.end_object();
    if (use_async_text_sse) {
      return async_text_sse.enqueue_frame("data: " + jw.str() + "\n\n");
    }
    if (!send_sse_payload(csock, "data: " + jw.str() + "\n\n", sse_chunked_ka)) {
      client_disconnected.store(true);
      return false;
    }
    return true;
  };

  const bool allow_relax = (scfg.temperature <= 0.0f && !scfg.collect_logprobs);
  scfg.window_size = (rt->rt.default_spec_window > 0) ? rt->rt.default_spec_window : cfg_.default_spec_window;
  scfg.relax_r = allow_relax ? cfg_.default_relax_r : 0.0f;
  scfg.relax_r_prose = allow_relax ? cfg_.default_relax_r_prose : 0.0f;
  scfg.adaptive_relax = true;
  scfg.tokenizer = &tok_;
  scfg.is_cancelled = [this, csock, &client_disconnected]() -> bool {
    if (stop_requested_.load() || client_disconnected.load()) return true;
    if (is_socket_disconnected_nonblocking(csock)) {
      client_disconnected.store(true);
      return true;
    }
    return false;
  };

  auto on_choice_tok = [&](int choice_idx, int32_t tok_id, const spec::TokenLogprob* lp) -> bool {
    auto& bx = *choices[static_cast<size_t>(choice_idx)];
    if (echo && stream && !bx.echo_sent) {
      bx.echo_sent = true;
      if (!bx.acc_text.empty() && !send_text_sse(choice_idx, bx.acc_text, nullptr, "")) return false;
    }
    if (scfg.collect_logprobs && lp != nullptr) {
      bx.emitted_logprobs.push_back(*lp);
    }
    const std::string piece = bx.dec.push(tok_id, /*skip_special=*/true);
    if (piece.empty()) {
      if (stream && scfg.collect_logprobs && lp != nullptr) {
        return send_text_sse(choice_idx, "", lp, "");
      }
      return true;
    }
    std::string emit_chunk;
    const bool matched_stop = bx.stop_filter.push(piece, emit_chunk);
    if (!emit_chunk.empty()) {
      bx.acc_text += emit_chunk;
      if (stream && !send_text_sse(choice_idx, emit_chunk, lp, "")) return false;
    } else if (stream && scfg.collect_logprobs && lp != nullptr) {
      if (!send_text_sse(choice_idx, "", lp, "")) return false;
    }
    return !matched_stop;
  };

  if (stream) {
    std::lock_guard<std::mutex> slk(sse_mu);
    sse_headers_sent = true;
    const std::string hdr = build_stream_http_headers("text/event-stream; charset=utf-8", sse_chunked_ka, cfg_.cors_origin);
    if (!send_all(csock, hdr)) {
      client_disconnected.store(true);
      return false;
    }
  }

  if (scheduler_) {
    auto done_latch = std::make_shared<CompletionDoneLatch>();
    use_async_text_sse = stream;

    for (size_t p = 0; p < prompts.size(); ++p) {
      spec::BatchRequestSpec breq;
      breq.request_id = req_num * 1000 + p;
      breq.prompt = prompts[p];
      breq.max_new_tokens = max_tokens;
      breq.eos_id = tok_.eos_id();
      breq.num_completions = n_completions;
      breq.cfg = scfg;
      breq.cfg.preserve_kv_on_exit = (scheduler_->max_slots() == 1 && total_choices == 1);
      breq.on_completion_token = [p, n_completions, &on_choice_tok](
                                     int comp_idx, int32_t tid, const spec::TokenLogprob* lp) {
        return on_choice_tok(static_cast<int>(p) * n_completions + comp_idx, tid, lp);
      };
      breq.on_completion_done = [&, p, n_completions, done_latch](int comp_idx, spec::SpecResult&& r) {
        const size_t cidx = p * static_cast<size_t>(n_completions) + static_cast<size_t>(comp_idx);
        std::lock_guard<std::mutex> dlk(done_latch->mu);
        choices[cidx]->res = std::move(r);
        choices[cidx]->done = true;
        ++done_latch->done_count;
        if (done_latch->done_count >= total_choices && stream) {
          async_text_sse.mark_producer_done();
        }
        done_latch->cv.notify_all();
      };
      scheduler_->enqueue_request(std::move(breq));
    }

    if (use_async_text_sse) {
      if (!async_text_sse.drain_until_done()) {
        scheduler_->notify_work();
      }
    }
    done_latch->wait_all(total_choices);
    use_async_text_sse = false;
  } else {
    std::lock_guard<std::mutex> lock(engine_mu_);
    cached_kv_tokens_.clear();
    cached_img_hashes_.clear();
    cached_img_results_.clear();
    try {
      for (size_t p = 0; p < prompts.size(); ++p) {
        for (int c = 0; c < n_completions; ++c) {
          const int cidx = static_cast<int>(p) * n_completions + c;
          spec::SpecConfig c_cfg = scfg;
          c_cfg.seed = scfg.seed + static_cast<uint64_t>(cidx) * 0x9E3779B97F4A7C15ULL;
          c_cfg.on_token_ex = [&](int32_t tid, const spec::TokenLogprob* lp) {
            return on_choice_tok(cidx, tid, lp);
          };
          choices[static_cast<size_t>(cidx)]->res = spec::generate_speculative(
              target_, companion_drafter_, prompts[p], max_tokens, tok_.eos_id(), c_cfg, dflash_drafter_);
        }
      }
    } catch (const std::exception& e) {
      if (!sse_headers_sent) {
        return send_json_error(csock, 500, "Internal Server Error", std::string("Inference failed: ") + e.what(), keep_alive);
      }
      return false;
    }
  }

  bool any_failed = false;
  bool any_kv_exh = false;
  bool any_cancelled = false;
  std::string first_err_msg;
  for (size_t idx = 0; idx < total_choices; ++idx) {
    const auto& r = choices[idx]->res;
    if (r.failed) {
      any_failed = true;
      any_kv_exh = any_kv_exh || r.kv_exhausted;
      if (first_err_msg.empty()) first_err_msg = r.error_message;
    }
    if (r.cancelled) any_cancelled = true;
  }
  if (client_disconnected.load() || any_cancelled) {
    return false;
  }
  if (any_failed) {
    const std::string msg = first_err_msg.empty() ? "Inference failed" : first_err_msg;
    if (!stream || !sse_headers_sent) {
      return send_json_error(csock, any_kv_exh ? 503 : 500,
                             any_kv_exh ? "Service Unavailable" : "Internal Server Error", msg, keep_alive);
    }
    vx::JsonWriter ejw;
    ejw.begin_object();
    ejw.key("error").begin_object();
    ejw.key("message").value(msg);
    ejw.key("type").value(any_kv_exh ? "server_overloaded" : "server_error");
    ejw.end_object();
    ejw.end_object();
    (void)send_sse_payload(csock, "data: " + ejw.str() + "\n\ndata: [DONE]\n\n", sse_chunked_ka);
    if (sse_chunked_ka) (void)send_all(csock, "0\r\n\r\n");
    return false;
  }

  int total_completion_tokens = 0;
  std::vector<std::string_view> finish_reasons(total_choices, "length");
  for (size_t idx = 0; idx < total_choices; ++idx) {
    auto& bx = *choices[idx];
    const std::string ctail = bx.dec.flush();
    if (!ctail.empty()) {
      std::string emit_tail;
      (void)bx.stop_filter.push(ctail, emit_tail);
      if (!emit_tail.empty()) {
        bx.acc_text += emit_tail;
        if (stream && !client_disconnected.load()) (void)send_text_sse(static_cast<int>(idx), emit_tail, nullptr, "");
      }
    }
    const std::string held_tail = bx.stop_filter.flush();
    if (!held_tail.empty()) {
      bx.acc_text += held_tail;
      if (stream && !client_disconnected.load()) (void)send_text_sse(static_cast<int>(idx), held_tail, nullptr, "");
    }
    total_completion_tokens += std::max(0, static_cast<int>(bx.res.tokens.size()) - (bx.res.hit_stop_token ? 1 : 0));
    finish_reasons[idx] = (bx.res.hit_stop_token || bx.stop_filter.hit_stop()) ? "stop" : "length";
  }

  if (stream) {
    if (client_disconnected.load()) return false;
    for (size_t idx = 0; idx < total_choices; ++idx) {
      if (!send_text_sse(static_cast<int>(idx), "", nullptr, finish_reasons[idx])) return false;
    }
    std::lock_guard<std::mutex> slk(sse_mu);
    std::string tail;
    if (include_usage_chunk) {
      vx::JsonWriter ujw;
      ujw.begin_object();
      ujw.key("id").value(cmpl_id);
      ujw.key("object").value("text_completion");
      ujw.key("created").value(created_ts);
      ujw.key("model").value(active_model_id);
      ujw.key("choices").begin_array().end_array();
      write_usage_and_telemetry(ujw, total_prompt_tokens, total_completion_tokens, choices[0]->res);
      ujw.end_object();
      tail += "data: " + ujw.str() + "\n\n";
    }
    tail += "data: [DONE]\n\n";
    if (!send_sse_payload(csock, tail, sse_chunked_ka)) return false;
    if (sse_chunked_ka && !send_all(csock, "0\r\n\r\n")) return false;
    return sse_chunked_ka;
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(cmpl_id);
  jw.key("object").value("text_completion");
  jw.key("created").value(created_ts);
  jw.key("model").value(active_model_id);
  jw.key("choices").begin_array();
  for (size_t idx = 0; idx < total_choices; ++idx) {
    const auto& bx = *choices[idx];
    const size_t p_idx = idx / static_cast<size_t>(n_completions);
    const int base_off = (echo && p_idx < prompt_texts.size()) ? static_cast<int>(prompt_texts[p_idx].size()) : 0;
    jw.begin_object();
    jw.key("index").value(static_cast<int64_t>(idx));
    jw.key("text").value(bx.acc_text);
    if (scfg.collect_logprobs) {
      write_text_completions_logprobs_json(jw, tok_, bx.emitted_logprobs, base_off);
    } else {
      jw.key("logprobs").null();
    }
    jw.key("finish_reason").value(finish_reasons[idx]);
    jw.end_object();
  }
  jw.end_array();
  write_usage_and_telemetry(jw, total_prompt_tokens, total_completion_tokens, choices[0]->res);
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

struct OpenAIServer::PreparedCanonicalPrompt {
  ChatFormatOptions fmt_opts;
  bool is_muse = false;
  bool is_gemma4 = false;
  bool tools_active = false;
  bool enable_thinking = false;
  MuseInitialChannel muse_init_chan = MuseInitialChannel::User;
  std::vector<int32_t> prompt_ids;
  std::vector<std::shared_ptr<const vision::VisionEncodeResult>> req_img_results;
  std::vector<engine::MultimodalEmbedSpan> mm_spans;
  std::vector<uint64_t> pos_mm_hashes;
};

bool OpenAIServer::prepare_canonical_prompt(ActiveRuntime& rt,
                                            const CanonicalChatInput& cin,
                                            PreparedCanonicalPrompt& out,
                                            std::string& err_out) {
  out = PreparedCanonicalPrompt{};
  auto& target = *rt.rt.target;
  auto* vision_encoder = rt.rt.vision_encoder;
  const auto& tok = *rt.rt.tokenizer;

  out.fmt_opts.tools = cin.tools;
  out.fmt_opts.tool_choice = cin.tool_choice;
  out.fmt_opts.forced_tool_name = cin.forced_tool_name;
  out.fmt_opts.parallel_tool_calls = cin.parallel_tool_calls;
  out.fmt_opts.response_schema_json = cin.response_schema_json;
  out.fmt_opts.template_style = rt.template_style;

  out.is_muse = (target.spec().family == model::Family::MuseGlimmer);
  out.is_gemma4 = (target.spec().family == model::Family::Gemma4);
  out.tools_active = (!out.fmt_opts.tools.empty() && out.fmt_opts.tool_choice != ToolChoiceMode::None);

  out.enable_thinking = cin.has_explicit_thinking ? cin.explicit_thinking : false;
  std::string reasoning_effort = cin.reasoning_effort;
  if (reasoning_effort.empty() && out.is_muse) reasoning_effort = "auto";
  if (!cin.has_explicit_thinking) {
    if (!cin.response_schema_json.empty() && !out.tools_active) {
      out.enable_thinking = false;
    } else if (out.is_muse) {
      out.enable_thinking =
          out.tools_active ? true : should_use_muse_thinking_auto(cin.messages, !cin.response_schema_json.empty());
    }
  }
  out.fmt_opts.enable_thinking = out.enable_thinking;
  out.fmt_opts.reasoning_effort = reasoning_effort;

  std::vector<std::string> all_image_sources;
  for (const auto& m : cin.messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty() && !vision_encoder) {
    err_out = "Image inputs require starting bxd serve with --mmproj <vision.gguf>";
    return false;
  }

  const std::string formatted_prompt =
      format_chat_messages(target.spec().family, cin.messages, out.fmt_opts, &out.muse_init_chan);
  const std::vector<int32_t> raw_prompt_ids = tok.encode(formatted_prompt);
  if (raw_prompt_ids.empty()) {
    err_out = "Encoded prompt is empty";
    return false;
  }

  if (!all_image_sources.empty()) {
    std::vector<uint64_t> req_img_hashes;
    req_img_hashes.reserve(all_image_sources.size());
    out.req_img_results.reserve(all_image_sources.size());
    try {
      {
        std::lock_guard<std::mutex> vlk(rt.vision_mu);
        for (const auto& src : all_image_sources) {
          const uint64_t h = hash_image_source_key(src, cfg_.allow_local_images);
          req_img_hashes.push_back(h);
          std::shared_ptr<const vision::VisionEncodeResult> hit;
          for (auto it = rt.vision_lru.begin(); it != rt.vision_lru.end(); ++it) {
            if (it->first == h) {
              hit = it->second;
              auto entry = std::move(*it);
              rt.vision_lru.erase(it);
              rt.vision_lru.push_back(std::move(entry));
              break;
            }
          }
          if (!hit) {
            hit = std::make_shared<vision::VisionEncodeResult>(
                vision_encoder->encode_source(src, cfg_.allow_local_images, cfg_.allow_remote_images));
            if (rt.vision_lru.size() >= 16) rt.vision_lru.erase(rt.vision_lru.begin());
            rt.vision_lru.emplace_back(h, hit);
          }
          out.req_img_results.push_back(std::move(hit));
        }
      }
      expand_vision_placeholders(raw_prompt_ids, out.req_img_results, vision_encoder->spec(), out.prompt_ids, out.mm_spans);
      out.pos_mm_hashes.assign(out.prompt_ids.size(), 0ull);
      for (size_t si = 0; si < out.mm_spans.size() && si < req_img_hashes.size(); ++si) {
        const uint64_t base_h = req_img_hashes[si] ? req_img_hashes[si] : 1ull;
        for (int t = 0; t < out.mm_spans[si].num_tokens; ++t) {
          const int pos = out.mm_spans[si].token_offset + t;
          if (pos >= 0 && static_cast<size_t>(pos) < out.pos_mm_hashes.size()) {
            const uint32_t tidx = static_cast<uint32_t>(t + 1);
            out.pos_mm_hashes[static_cast<size_t>(pos)] = fnv1a_hash_bytes(&tidx, sizeof(tidx), base_h);
          }
        }
      }
    } catch (const std::exception& e) {
      err_out = std::string("Vision encoding failed: ") + e.what();
      return false;
    }
  } else {
    out.prompt_ids = raw_prompt_ids;
  }
  return true;
}

bool OpenAIServer::run_canonical_chat(ActiveRuntime& rt,
                                      uintptr_t sock_handle,
                                      const CanonicalChatInput& cin,
                                      CanonicalWire wire,
                                      bool keep_alive,
                                      CanonicalChatOutcome* out_outcome) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  auto send_err = [&](int code, std::string_view text, std::string_view msg) -> bool {
    if (wire == CanonicalWire::Anthropic) {
      return send_anthropic_error(csock, code, text, msg, keep_alive, cfg_.cors_origin);
    }
    return send_json_error(csock, code, text, msg, keep_alive, cfg_.cors_origin);
  };

  auto& target = *rt.rt.target;
  auto* companion_drafter = rt.rt.companion_drafter;
  auto* dflash_drafter = rt.rt.dflash_drafter;
  const auto& tok = *rt.rt.tokenizer;
  const std::string& active_model_id = rt.rt.model_id;
  const int max_ctx = rt.rt.max_context;

  PreparedCanonicalPrompt prep;
  std::string prep_err;
  if (!prepare_canonical_prompt(rt, cin, prep, prep_err)) {
    return send_err(400, "Bad Request", prep_err);
  }
  const auto& fmt_opts = prep.fmt_opts;
  const bool is_muse = prep.is_muse;
  const bool is_gemma4 = prep.is_gemma4;
  const bool tools_active = prep.tools_active;
  const bool enable_thinking = prep.enable_thinking;
  const MuseInitialChannel muse_init_chan = prep.muse_init_chan;
  auto& prompt_ids = prep.prompt_ids;
  auto& req_img_results = prep.req_img_results;
  auto& mm_spans = prep.mm_spans;
  auto& pos_mm_hashes = prep.pos_mm_hashes;
  (void)req_img_results;

  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int avail_gen = max_ctx - prompt_len - 16;
  if (avail_gen < 1) {
    return send_err(400, "Bad Request",
                    "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                        std::to_string(max_ctx));
  }
  const int max_tokens = std::min(cin.max_tokens > 0 ? cin.max_tokens : resolve_default_max_tokens(), avail_gen);

  std::shared_ptr<const spec::VocabByteTrie> local_trie;
  if (!cin.response_schema_json.empty() || (tools_active && !is_muse && !is_gemma4)) {
    std::lock_guard<std::mutex> tlk(rt.trie_mu);
    if (!rt.vocab_trie) rt.vocab_trie = spec::VocabByteTrie::build(tok);
    local_trie = rt.vocab_trie;
  }

  std::shared_ptr<spec::JsonSchemaGrammar> resp_grammar;
  if (!cin.response_schema_json.empty()) {
    try {
      resp_grammar = std::make_shared<spec::JsonSchemaGrammar>(cin.response_schema_json, local_trie, rt.all_end_toks);
    } catch (const std::exception& e) {
      return send_err(400, "Bad Request", std::string("Invalid JSON Schema: ") + e.what());
    }
  }

  std::shared_ptr<spec::JsonSchemaGrammar> tool_dispatch_grammar;
  std::vector<std::shared_ptr<spec::JsonSchemaGrammar>> per_tool_grammars;
  if (tools_active && !is_muse && !is_gemma4) {
    std::vector<const ToolDef*> allowed_tools;
    for (const auto& td : fmt_opts.tools) {
      if (is_tool_call_permitted(td.name, fmt_opts.tools, true, fmt_opts.tool_choice, fmt_opts.forced_tool_name)) {
        allowed_tools.push_back(&td);
      }
    }
    if (!allowed_tools.empty()) {
      std::vector<int32_t> tool_ends = rt.all_end_toks;
      if (rt.tool_call_close_tok_id >= 0 &&
          std::find(tool_ends.begin(), tool_ends.end(), rt.tool_call_close_tok_id) == tool_ends.end()) {
        tool_ends.push_back(rt.tool_call_close_tok_id);
      }
      try {
        for (const ToolDef* td : allowed_tools) {
          per_tool_grammars.push_back(std::make_shared<spec::JsonSchemaGrammar>(
              build_single_tool_call_schema_json(*td), local_trie, tool_ends));
        }
        tool_dispatch_grammar = (allowed_tools.size() == 1)
                                    ? per_tool_grammars[0]
                                    : std::make_shared<spec::JsonSchemaGrammar>(
                                          build_multi_tool_dispatch_schema_json(allowed_tools), local_trie, tool_ends);
      } catch (const std::exception& e) {
        return send_err(400, "Bad Request", std::string("Invalid tool parameter JSON Schema: ") + e.what());
      }
    }
  }

  const bool tool_call_mandatory =
      tools_active && (fmt_opts.tool_choice == ToolChoiceMode::Required || fmt_opts.tool_choice == ToolChoiceMode::Named);
  const spec::JsonSchemaGrammar* initial_grammar = nullptr;
  if (resp_grammar && !tools_active) {
    if (is_muse) {
      if (muse_init_chan == MuseInitialChannel::User) initial_grammar = resp_grammar.get();
    } else if (!enable_thinking) {
      initial_grammar = resp_grammar.get();
    }
  }

  const bool need_dynamic_grammar =
      (tool_dispatch_grammar != nullptr) || (resp_grammar != nullptr && initial_grammar == nullptr) ||
      (is_muse && resp_grammar != nullptr);

  auto make_switcher_for_comp = [&rt, is_muse, is_gemma4, enable_thinking, tools_active, tool_call_mandatory,
                                 muse_init_chan, resp_grammar, tool_dispatch_grammar, per_tool_grammars](int /*comp_idx*/)
      -> spec::GrammarSwitchCallback {
    if (!resp_grammar && !tool_dispatch_grammar) return {};
    const auto& tok_ref = *rt.rt.tokenizer;
    if (is_muse) {
      struct MuseGramTrack { bool in_hdr = false; std::string hdr_buf; };
      auto tr = std::make_shared<MuseGramTrack>();
      tr->in_hdr = (muse_init_chan == MuseInitialChannel::Header);
      return [&rt, &tok_ref, tr, resp_grammar, tool_call_mandatory](
                 int32_t emitted_tok, const spec::JsonSchemaGrammar* cur_grammar,
                 const spec::JsonGrammarState&, spec::DynamicGrammarSwitch& out_switch) -> bool {
        if (!resp_grammar) return false;
        if ((rt.thought_end_tok_id >= 0 && emitted_tok == rt.thought_end_tok_id) ||
            (rt.start_tok_id >= 0 && emitted_tok == rt.start_tok_id)) {
          tr->in_hdr = true; tr->hdr_buf.clear();
          if (cur_grammar != nullptr) { out_switch = {nullptr, {}}; return true; }
          return false;
        }
        if (rt.content_start_tok_id >= 0 && emitted_tok == rt.content_start_tok_id) {
          if (tr->in_hdr) {
            std::string_view recipient;
            if (const size_t tp = tr->hdr_buf.find("to="); tp != std::string::npos) {
              recipient = trim_sv(std::string_view(tr->hdr_buf).substr(tp + 3));
              size_t sp = 0;
              while (sp < recipient.size() && !std::isspace(static_cast<unsigned char>(recipient[sp]))) ++sp;
              recipient = recipient.substr(0, sp);
            }
            tr->in_hdr = false; tr->hdr_buf.clear();
            if (!tool_call_mandatory && (recipient.empty() || recipient == "user")) {
              out_switch = {resp_grammar.get(), resp_grammar->start_state()};
              return true;
            }
          }
          return false;
        }
        if (tr->in_hdr) tr->hdr_buf += tok_ref.decode(std::vector<int32_t>{emitted_tok}, true);
        return false;
      };
    }
    if (is_gemma4) {
      struct G4GramTrack { bool in_thought = false; bool in_tool_call = false; bool engaged_resp = false; std::string lead_buf; };
      auto tr = std::make_shared<G4GramTrack>();
      tr->in_thought = enable_thinking;
      return [&rt, &tok_ref, tr, resp_grammar, tools_active, tool_call_mandatory](
                 int32_t emitted_tok, const spec::JsonSchemaGrammar* cur_grammar,
                 const spec::JsonGrammarState&, spec::DynamicGrammarSwitch& out_switch) -> bool {
        if (!resp_grammar) return false;
        if (rt.gemma4_ctrl.channel_open_id >= 0 && emitted_tok == rt.gemma4_ctrl.channel_open_id) {
          tr->in_thought = true;
          if (cur_grammar) { out_switch = {nullptr, {}}; return true; }
          return false;
        }
        if (rt.gemma4_ctrl.channel_close_id >= 0 && emitted_tok == rt.gemma4_ctrl.channel_close_id) {
          tr->in_thought = false; tr->lead_buf.clear();
          if (!tools_active && !tool_call_mandatory) {
            tr->engaged_resp = true; out_switch = {resp_grammar.get(), resp_grammar->start_state()}; return true;
          }
          return false;
        }
        if (rt.gemma4_ctrl.tool_call_open_id >= 0 && emitted_tok == rt.gemma4_ctrl.tool_call_open_id) {
          tr->in_tool_call = true;
          if (cur_grammar) { out_switch = {nullptr, {}}; return true; }
          return false;
        }
        if (rt.gemma4_ctrl.tool_call_close_id >= 0 && emitted_tok == rt.gemma4_ctrl.tool_call_close_id) {
          tr->in_tool_call = false; tr->lead_buf.clear(); return false;
        }
        if (!tr->in_thought && !tr->in_tool_call && !tr->engaged_resp && !cur_grammar && !tool_call_mandatory &&
            !tok_ref.is_special(emitted_tok)) {
          tr->lead_buf.append(tok_ref.token_to_bytes(emitted_tok));
          const std::string_view sv = trim_sv(tr->lead_buf);
          if (!sv.empty() && sv.front() != '<') {
            auto st = resp_grammar->start_state();
            if (resp_grammar->step_bytes(st, sv)) {
              tr->engaged_resp = true; out_switch = {resp_grammar.get(), std::move(st)}; return true;
            }
          }
        }
        return false;
      };
    }
    struct TagGramTrack { bool in_think = false; bool in_tool_json = false; bool disambiguated = false; bool engaged_resp = false; std::string tail_buf; std::string tc_json_buf; };
    auto tr = std::make_shared<TagGramTrack>();
    return [&rt, &tok_ref, tr, resp_grammar, tool_dispatch_grammar, per_tool_grammars, tools_active, tool_call_mandatory](
               int32_t emitted_tok, const spec::JsonSchemaGrammar* cur_grammar,
               const spec::JsonGrammarState& cur_state, spec::DynamicGrammarSwitch& out_switch) -> bool {
      if (tr->in_tool_json && cur_grammar != nullptr && cur_grammar != resp_grammar.get()) {
        if (!tok_ref.is_special(emitted_tok)) tr->tc_json_buf.append(tok_ref.token_to_bytes(emitted_tok));
        if (cur_grammar->can_end(cur_state)) {
          tr->in_tool_json = false; tr->tc_json_buf.clear(); tr->tail_buf.clear();
          out_switch = {nullptr, {}}; return true;
        }
        if (!tr->disambiguated && per_tool_grammars.size() > 1) {
          int match_cnt = 0; size_t match_idx = 0; spec::JsonGrammarState matched_st{};
          for (size_t j = 0; j < per_tool_grammars.size(); ++j) {
            auto st_j = per_tool_grammars[j]->start_state();
            if (per_tool_grammars[j]->step_bytes(st_j, tr->tc_json_buf)) {
              ++match_cnt; match_idx = j; matched_st = std::move(st_j);
            }
          }
          if (match_cnt == 1) {
            tr->disambiguated = true;
            out_switch = {per_tool_grammars[match_idx].get(), std::move(matched_st)};
            return true;
          }
        }
        return false;
      }
      std::string piece;
      if (rt.think_open_tok_id >= 0 && emitted_tok == rt.think_open_tok_id) piece = "<think>";
      else if (rt.think_close_tok_id >= 0 && emitted_tok == rt.think_close_tok_id) piece = "</think>";
      else if (rt.thought_open_tok_id >= 0 && emitted_tok == rt.thought_open_tok_id) piece = "<thought>";
      else if (rt.thought_close_tok_id >= 0 && emitted_tok == rt.thought_close_tok_id) piece = "</thought>";
      else if (rt.tool_call_open_tok_id >= 0 && emitted_tok == rt.tool_call_open_tok_id) piece = "<tool_call>";
      else if (rt.tool_call_close_tok_id >= 0 && emitted_tok == rt.tool_call_close_tok_id) piece = "</tool_call>";
      else if (!tok_ref.is_special(emitted_tok)) piece = tok_ref.token_to_bytes(emitted_tok);
      if (!piece.empty()) {
        tr->tail_buf.append(piece);
        if (tr->tail_buf.size() > 128) tr->tail_buf.erase(0, tr->tail_buf.size() - 96);
      }
      if (!tr->in_think) {
        if (tr->tail_buf.find("<think>") != std::string::npos || tr->tail_buf.find("<thought>") != std::string::npos) {
          tr->in_think = true; tr->tail_buf.clear();
          if (cur_grammar != nullptr) { out_switch = {nullptr, {}}; return true; }
          return false;
        }
      } else {
        const size_t c1 = tr->tail_buf.find("</think>");
        const size_t c2 = tr->tail_buf.find("</thought>");
        if (c1 != std::string::npos || c2 != std::string::npos) {
          const std::string after = tr->tail_buf.substr((c1 != std::string::npos) ? (c1 + 8) : (c2 + 10));
          tr->in_think = false; tr->tail_buf = after;
          if (resp_grammar && !tools_active && !tool_call_mandatory) {
            auto st = resp_grammar->start_state();
            if (after.empty() || resp_grammar->step_bytes(st, after)) {
              tr->engaged_resp = true; out_switch = {resp_grammar.get(), std::move(st)}; return true;
            }
          }
        }
        return false;
      }
      if (tool_dispatch_grammar) {
        if (const size_t tc_pos = tr->tail_buf.find("<tool_call>"); tc_pos != std::string::npos) {
          const std::string after = tr->tail_buf.substr(tc_pos + 11);
          const spec::JsonSchemaGrammar* g0 =
              (per_tool_grammars.size() == 1) ? per_tool_grammars[0].get() : tool_dispatch_grammar.get();
          auto st = g0->start_state();
          if (after.empty() || g0->step_bytes(st, after)) {
            tr->in_tool_json = true; tr->disambiguated = (per_tool_grammars.size() <= 1);
            tr->tc_json_buf = after; tr->tail_buf.clear();
            out_switch = {g0, std::move(st)}; return true;
          }
        }
      }
      if (resp_grammar && !tr->engaged_resp && !cur_grammar && !tool_call_mandatory) {
        const std::string_view sv = trim_sv(tr->tail_buf);
        if (!sv.empty() && sv.front() != '<') {
          auto st = resp_grammar->start_state();
          if (resp_grammar->step_bytes(st, sv)) {
            tr->engaged_resp = true; out_switch = {resp_grammar.get(), std::move(st)}; return true;
          }
        }
      }
      return false;
    };
  };

  spec::SpecConfig scfg;
  scfg.extra_eos_ids = rt.extra_eos_ids;
  scfg.temperature = cin.temperature;
  scfg.top_p = cin.top_p;
  scfg.top_k = cin.top_k;
  scfg.min_p = cin.min_p;
  scfg.repetition_penalty = cin.repetition_penalty;
  scfg.presence_penalty = cin.presence_penalty;
  scfg.frequency_penalty = cin.frequency_penalty;
  if (cin.has_seed) {
    scfg.seed = cin.seed;
  } else if (scfg.temperature > 0.0f) {
    scfg.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  } else {
    scfg.seed = 42;
  }
  const bool allow_relax = (scfg.temperature <= 0.0f && !resp_grammar && !tool_dispatch_grammar);
  scfg.window_size = (rt.rt.default_spec_window > 0) ? rt.rt.default_spec_window : cfg_.default_spec_window;
  scfg.relax_r = allow_relax ? cfg_.default_relax_r : 0.0f;
  scfg.relax_r_prose = allow_relax ? cfg_.default_relax_r_prose : 0.0f;
  scfg.adaptive_relax = true;
  scfg.grammar = initial_grammar;
  scfg.tokenizer = &tok;
  scfg.mm_spans = std::move(mm_spans);
  scfg.pos_mm_hashes = std::move(pos_mm_hashes);

  const uint64_t req_num = ++req_seq_;
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
  const std::string req_id = (wire == CanonicalWire::Anthropic)
                                 ? ("msg_bxd_" + std::to_string(req_num))
                                 : (wire == CanonicalWire::Responses ? ("resp_bxd_" + std::to_string(req_num))
                                                                     : ("bxd_" + std::to_string(req_num)));

  const bool parse_think_tags = (!is_muse && !is_gemma4 && (cin.response_schema_json.empty() || tools_active || enable_thinking));
  tok::StreamDecoder content_dec(tok);
  StopSequenceFilter stop_filter(cin.stop_sequences);
  std::unique_ptr<MuseOutputStreamParser> muse_parser;
  std::unique_ptr<Gemma4OutputStreamParser> gemma4_parser;
  std::unique_ptr<TagOutputStreamParser> tag_parser;
  if (is_muse) {
    muse_parser = std::make_unique<MuseOutputStreamParser>(
        tok, rt.start_tok_id, rt.thought_end_tok_id, rt.content_start_tok_id,
        muse_init_chan,
        (muse_init_chan == MuseInitialChannel::Tool) ? fmt_opts.forced_tool_name : "",
        fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name, fmt_opts.parallel_tool_calls);
  } else if (is_gemma4 && (cin.response_schema_json.empty() || tools_active || enable_thinking)) {
    gemma4_parser = std::make_unique<Gemma4OutputStreamParser>(
        &tok, rt.gemma4_ctrl,
        (cin.response_schema_json.empty() || enable_thinking || tools_active),
        false, fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name, fmt_opts.parallel_tool_calls);
  } else if (parse_think_tags || tools_active) {
    tag_parser = std::make_unique<TagOutputStreamParser>(
        parse_think_tags, false, fmt_opts.tools, tools_active, fmt_opts.tool_choice,
        fmt_opts.forced_tool_name, fmt_opts.parallel_tool_calls);
  }

  std::string acc_content;
  std::string acc_reasoning;
  std::vector<ToolCall> acc_tool_calls;
  spec::SpecResult res;

  std::mutex stream_mu;
  bool stream_headers_sent = false;
  const bool stream = cin.stream;
  const bool chunked_ka = keep_alive;
  std::atomic<bool> client_disconnected{false};
  AsyncSseStream async_stream(csock, chunked_ka, client_disconnected);
  bool use_async_stream = false;

  std::unique_ptr<AnthropicSseFormatter> anth_sse;
  std::unique_ptr<ResponsesSseFormatter> resp_sse;
  if (stream && wire == CanonicalWire::Anthropic) {
    anth_sse = std::make_unique<AnthropicSseFormatter>(req_id, active_model_id, prompt_len, 0);
  } else if (stream && wire == CanonicalWire::Responses) {
    resp_sse = std::make_unique<ResponsesSseFormatter>(req_id, active_model_id, created_ts);
  }

  auto emit_frame = [&](std::string frame) -> bool {
    if (frame.empty()) return true;
    if (use_async_stream) return async_stream.enqueue_frame(std::move(frame));
    if (!send_sse_payload(csock, frame, chunked_ka)) {
      client_disconnected.store(true);
      return false;
    }
    return true;
  };

  auto ensure_stream_started_locked = [&]() -> bool {
    if (client_disconnected.load()) return false;
    if (stream_headers_sent) return true;
    stream_headers_sent = true;
    const std::string_view ctype =
        (wire == CanonicalWire::OllamaChat || wire == CanonicalWire::OllamaGenerate)
            ? std::string_view("application/x-ndjson; charset=utf-8")
            : std::string_view("text/event-stream; charset=utf-8");
    const std::string hdr = build_stream_http_headers(ctype, chunked_ka, cfg_.cors_origin);
    if (!send_all(csock, hdr)) {
      client_disconnected.store(true);
      return false;
    }
    if (anth_sse) {
      if (!emit_frame(anth_sse->emit_start())) return false;
    } else if (resp_sse) {
      if (!emit_frame(resp_sse->emit_start())) return false;
    }
    return true;
  };

  auto emit_delta_locked = [&](std::string_view think_delta,
                               std::string_view text_delta,
                               const std::vector<ToolCall>& tcs) -> bool {
    if (!stream) return true;
    if (!ensure_stream_started_locked()) return false;
    if (wire == CanonicalWire::Anthropic) {
      if (!think_delta.empty() && !emit_frame(anth_sse->emit_thinking_delta(think_delta))) return false;
      if (!text_delta.empty() && !emit_frame(anth_sse->emit_text_delta(text_delta))) return false;
      for (const auto& tc : tcs) {
        if (!emit_frame(anth_sse->emit_tool_call(tc))) return false;
      }
      return true;
    }
    if (wire == CanonicalWire::Responses) {
      if (!think_delta.empty() && !emit_frame(resp_sse->emit_reasoning_delta(think_delta))) return false;
      if (!text_delta.empty() && !emit_frame(resp_sse->emit_text_delta(text_delta))) return false;
      for (const auto& tc : tcs) {
        if (!emit_frame(resp_sse->emit_tool_call(tc))) return false;
      }
      return true;
    }
    if (wire == CanonicalWire::OllamaChat) {
      if (!think_delta.empty() || !text_delta.empty() || !tcs.empty()) {
        return emit_frame(format_ollama_chat_chunk_ndjson(active_model_id, text_delta, think_delta, tcs, false));
      }
      return true;
    }
    if (!think_delta.empty() || !text_delta.empty()) {
      return emit_frame(format_ollama_generate_chunk_ndjson(active_model_id, text_delta, think_delta, false));
    }
    return true;
  };

  auto dispatch_chunk = [&](MuseParsedChunk& chunk) -> bool {
    std::string emit_text;
    bool matched_stop = false;
    if (!chunk.content_delta.empty()) {
      matched_stop = stop_filter.push(chunk.content_delta, emit_text);
      if (!emit_text.empty()) acc_content += emit_text;
    }
    if (!chunk.reasoning_delta.empty()) acc_reasoning += chunk.reasoning_delta;

    std::vector<ToolCall> accepted_tcs;
    for (auto& tc : chunk.tool_calls) {
      if (!fmt_opts.parallel_tool_calls && !acc_tool_calls.empty()) break;
      if (!is_tool_call_permitted(tc.name, fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name)) {
        continue;
      }
      if (tc.id.empty()) {
        tc.id = "toolu_bxd_" + std::to_string(req_num) + "_" + std::to_string(acc_tool_calls.size());
      }
      acc_tool_calls.push_back(tc);
      accepted_tcs.push_back(std::move(tc));
    }

    if (stream && (!chunk.reasoning_delta.empty() || !emit_text.empty() || !accepted_tcs.empty())) {
      std::lock_guard<std::mutex> slk(stream_mu);
      if (!emit_delta_locked(chunk.reasoning_delta, emit_text, accepted_tcs)) return false;
    }
    if (matched_stop) return false;
    if (!fmt_opts.parallel_tool_calls && !acc_tool_calls.empty()) return false;
    return true;
  };

  auto is_active_tag_token = [&](int32_t tid) -> bool {
    if (tid < 0) return false;
    if (parse_think_tags &&
        (tid == rt.think_open_tok_id || tid == rt.think_close_tok_id ||
         tid == rt.thought_open_tok_id || tid == rt.thought_close_tok_id)) {
      return true;
    }
    if (tools_active && (tid == rt.tool_call_open_tok_id || tid == rt.tool_call_close_tok_id)) return true;
    return false;
  };

  auto on_tok = [&](int /*comp_idx*/, int32_t tok_id, const spec::TokenLogprob* /*lp*/) -> bool {
    if (muse_parser) {
      MuseParsedChunk chunk;
      muse_parser->push_token(tok_id, chunk);
      return dispatch_chunk(chunk);
    }
    if (gemma4_parser) {
      MuseParsedChunk chunk;
      gemma4_parser->push_token(tok_id, chunk);
      return dispatch_chunk(chunk);
    }
    const bool keep_special = is_active_tag_token(tok_id);
    const std::string piece = content_dec.push(tok_id, !keep_special);
    if (piece.empty()) return true;
    if (tag_parser) {
      MuseParsedChunk chunk;
      tag_parser->push_text(piece, chunk);
      return dispatch_chunk(chunk);
    }
    MuseParsedChunk chunk;
    chunk.content_delta = piece;
    return dispatch_chunk(chunk);
  };

  scfg.is_cancelled = [this, csock, &client_disconnected]() -> bool {
    if (stop_requested_.load() || client_disconnected.load()) return true;
    if (is_socket_disconnected_nonblocking(csock)) {
      client_disconnected.store(true);
      return true;
    }
    return false;
  };

  if (stream) {
    std::lock_guard<std::mutex> slk(stream_mu);
    if (!ensure_stream_started_locked()) return false;
  }

  if (rt.scheduler) {
    auto done_latch = std::make_shared<CompletionDoneLatch>();
    use_async_stream = stream;

    spec::BatchRequestSpec breq;
    breq.request_id = req_num;
    breq.prompt = prompt_ids;
    breq.max_new_tokens = max_tokens;
    breq.eos_id = tok.eos_id();
    breq.num_completions = 1;
    breq.cfg = scfg;
    breq.cfg.preserve_kv_on_exit = (rt.scheduler->max_slots() == 1);
    if (need_dynamic_grammar) breq.make_grammar_switcher = make_switcher_for_comp;
    breq.on_completion_token = on_tok;
    breq.on_completion_done = [&, done_latch](int /*comp_idx*/, spec::SpecResult&& r) {
      std::lock_guard<std::mutex> dlk(done_latch->mu);
      res = std::move(r);
      ++done_latch->done_count;
      if (stream) async_stream.mark_producer_done();
      done_latch->cv.notify_all();
    };
    rt.scheduler->enqueue_request(std::move(breq));
    if (use_async_stream && !async_stream.drain_until_done()) {
      rt.scheduler->notify_work();
    }
    done_latch->wait_all(1);
    use_async_stream = false;
  } else {
    std::lock_guard<std::mutex> lock(rt.engine_mu);
    rt.cached_kv_tokens.clear();
    rt.cached_img_hashes.clear();
    rt.cached_img_results.clear();
    try {
      spec::SpecConfig c_cfg = scfg;
      c_cfg.preserve_kv_on_exit = true;
      if (need_dynamic_grammar) c_cfg.on_grammar_switch = make_switcher_for_comp(0);
      c_cfg.on_token_ex = [&](int32_t tid, const spec::TokenLogprob* lp) { return on_tok(0, tid, lp); };
      res = spec::generate_speculative(target, companion_drafter, prompt_ids, max_tokens, tok.eos_id(), c_cfg, dflash_drafter);
    } catch (const std::exception& e) {
      if (!stream_headers_sent) return send_err(500, "Internal Server Error", std::string("Inference failed: ") + e.what());
      return false;
    }
  }

  if (client_disconnected.load() || res.cancelled) return false;
  if (res.failed) {
    const std::string msg = res.error_message.empty() ? "Inference failed" : res.error_message;
    if (!stream || !stream_headers_sent) {
      return send_err(res.kv_exhausted ? 503 : 500,
                      res.kv_exhausted ? "Service Unavailable" : "Internal Server Error", msg);
    }
    if (chunked_ka) (void)send_all(csock, "0\r\n\r\n");
    return false;
  }

  // Flush parser & stop filter tails:
  if (muse_parser) {
    MuseParsedChunk tail;
    muse_parser->finish(tail);
    (void)dispatch_chunk(tail);
  } else if (gemma4_parser) {
    MuseParsedChunk tail;
    gemma4_parser->finish(tail);
    (void)dispatch_chunk(tail);
  } else if (tag_parser) {
    const std::string ctail = content_dec.flush();
    if (!ctail.empty() && !stop_filter.hit_stop()) {
      MuseParsedChunk ch;
      tag_parser->push_text(ctail, ch);
      (void)dispatch_chunk(ch);
    }
    MuseParsedChunk fin;
    tag_parser->finish(fin);
    (void)dispatch_chunk(fin);
  } else {
    const std::string ctail = content_dec.flush();
    if (!ctail.empty() && !stop_filter.hit_stop()) {
      MuseParsedChunk ch;
      ch.content_delta = ctail;
      (void)dispatch_chunk(ch);
    }
  }
  const std::string held = stop_filter.flush();
  if (!held.empty()) {
    acc_content += held;
    if (stream && !client_disconnected.load()) {
      std::lock_guard<std::mutex> slk(stream_mu);
      (void)emit_delta_locked("", held, {});
    }
  }

  const int comp_toks = std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
  CanonicalChatOutcome outcome;
  outcome.id = req_id;
  outcome.model = active_model_id;
  outcome.created_unix = created_ts;
  outcome.content = std::move(acc_content);
  outcome.reasoning = std::move(acc_reasoning);
  outcome.tool_calls = std::move(acc_tool_calls);
  if (!outcome.tool_calls.empty()) outcome.stop_reason = "tool_calls";
  else if (stop_filter.hit_stop()) outcome.stop_reason = "stop_sequence";
  else if (res.hit_stop_token) outcome.stop_reason = "stop";
  else outcome.stop_reason = "length";
  outcome.prompt_tokens = prompt_len;
  outcome.cached_prompt_tokens = res.reused_prefix_tokens;
  outcome.completion_tokens = comp_toks;
  outcome.prefill_ms = res.prefill_ms;
  outcome.gen_ms = res.gen_ms;
  if (out_outcome) *out_outcome = outcome;

  // Store Responses API state BEFORE emitting final SSE `response.completed` or HTTP 200 body
  // so immediate follow-up `GET /v1/responses/{id}` or `previous_response_id` requests never race with storage!
  std::string prebuilt_response_json;
  if (wire == CanonicalWire::Responses) {
    prebuilt_response_json = format_openai_response_object(outcome);
    if (cin.store_response && !outcome.id.empty() && response_store_) {
      StoredResponseRecord rec;
      rec.response_id = outcome.id;
      rec.model = outcome.model;
      rec.conversation = cin.messages;
      ChatMessage am;
      am.role = "assistant";
      am.content = outcome.content;
      am.reasoning_content = outcome.reasoning;
      am.tool_calls = outcome.tool_calls;
      rec.conversation.push_back(std::move(am));
      rec.response_json = prebuilt_response_json;
      response_store_->put(std::move(rec));
    }
  }

  if (stream) {
    if (client_disconnected.load()) return false;
    std::lock_guard<std::mutex> slk(stream_mu);
    std::string final_frame;
    if (wire == CanonicalWire::Anthropic) {
      final_frame = anth_sse->emit_finish(outcome.stop_reason, comp_toks);
    } else if (wire == CanonicalWire::Responses) {
      final_frame = resp_sse->emit_completed(outcome);
    } else if (wire == CanonicalWire::OllamaChat) {
      final_frame = format_ollama_chat_chunk_ndjson(active_model_id, "", "", {}, true, &outcome);
    } else {
      final_frame = format_ollama_generate_chunk_ndjson(active_model_id, "", "", true, &outcome);
    }
    if (!send_sse_payload(csock, final_frame, chunked_ka)) return false;
    if (chunked_ka && !send_all(csock, "0\r\n\r\n")) return false;
    return chunked_ka;
  }

  std::string body_out;
  if (wire == CanonicalWire::Anthropic) {
    body_out = format_anthropic_message_response(outcome);
  } else if (wire == CanonicalWire::Responses) {
    body_out = std::move(prebuilt_response_json);
  } else if (wire == CanonicalWire::OllamaChat) {
    body_out = format_ollama_chat_chunk_ndjson(active_model_id, outcome.content, outcome.reasoning,
                                               outcome.tool_calls, true, &outcome);
  } else {
    body_out = format_ollama_generate_chunk_ndjson(active_model_id, outcome.content, outcome.reasoning, true, &outcome);
  }
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            body_out, false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_anthropic_messages(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_anthropic_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                                keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  std::string err;
  if (!parse_anthropic_messages_request(body, resolve_default_max_tokens(), cin, err)) {
    return send_anthropic_error(csock, 400, "Bad Request", err, keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt)) return false;
  return run_canonical_chat(*rt, sock_handle, cin, CanonicalWire::Anthropic, keep_alive, nullptr);
}

bool OpenAIServer::handle_anthropic_count_tokens(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_anthropic_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                                keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  std::string err;
  if (!parse_anthropic_messages_request(body, resolve_default_max_tokens(), cin, err)) {
    return send_anthropic_error(csock, 400, "Bad Request", err, keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt)) return false;
  PreparedCanonicalPrompt prep;
  std::string prep_err;
  if (!prepare_canonical_prompt(*rt, cin, prep, prep_err)) {
    return send_anthropic_error(csock, 400, "Bad Request", prep_err, keep_alive, cfg_.cors_origin);
  }
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("input_tokens").value(static_cast<int64_t>(prep.prompt_ids.size()));
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_openai_responses_post(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  int err_code = 400;
  std::string err;
  if (!parse_openai_responses_request(body, *response_store_, resolve_default_max_tokens(), cin, err_code, err)) {
    return send_json_error(csock, err_code, err_code == 404 ? "Not Found" : "Bad Request", err,
                           keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt)) return false;
  return run_canonical_chat(*rt, sock_handle, cin, CanonicalWire::Responses, keep_alive, nullptr);
}

bool OpenAIServer::handle_ollama_chat(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  std::string err;
  if (!parse_ollama_chat_request(body, resolve_default_max_tokens(), cin, err)) {
    return send_json_error(csock, 400, "Bad Request", err, keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt)) return false;
  return run_canonical_chat(*rt, sock_handle, cin, CanonicalWire::OllamaChat, keep_alive, nullptr);
}

bool OpenAIServer::handle_ollama_generate(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  std::string err;
  if (!parse_ollama_generate_request(body, resolve_default_max_tokens(), cin, err)) {
    return send_json_error(csock, 400, "Bad Request", err, keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt)) return false;
  return run_canonical_chat(*rt, sock_handle, cin, CanonicalWire::OllamaGenerate, keep_alive, nullptr);
}

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
