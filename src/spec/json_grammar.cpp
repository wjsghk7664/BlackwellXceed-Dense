#include "spec/json_grammar.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "core/error.h"

namespace axd::spec {

namespace {

enum Phase : uint8_t {
  kArrOpen = 1,
  kArrFirstOrEnd,
  kArrAfterElem,
  kArrNextElem,

  kObjOpen,
  kObjFirstKeyOrEnd,
  kObjInKey,
  kObjColon,
  kObjVal,
  kObjAfterVal,
  kObjNextKey,

  kStrOpen,
  kStrBody,
  kStrEsc,
  kStrHex,

  kIntStart,
  kIntAfterSign,
  kIntZeroDone,
  kIntDigits,

  kNumStart,
  kNumAfterSign,
  kNumIntZero,
  kNumIntDigits,
  kNumDot,
  kNumFracDigits,
  kNumExpSign,
  kNumExpAfterSign,
  kNumExpDigits,

  kBoolOpen,
  kBoolTrue,
  kBoolFalse,

  kNullOpen,
  kNullBody,

  kAnyStart,
};

constexpr uint8_t kMaxWsRun = 8;

inline bool is_json_ws(uint8_t b) {
  return b == ' ' || b == '\n' || b == '\r' || b == '\t';
}

inline bool is_hex_digit(uint8_t b) {
  return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

// Minimal recursive JSON DOM used solely for compiling `json_schema` objects at prompt load time.
struct MiniJson {
  enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool bval = false;
  double nval = 0.0;
  std::string sval;
  std::vector<MiniJson> arr;
  std::vector<std::pair<std::string, MiniJson>> obj;

  const MiniJson* find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(std::string_view src) : s_(src) {}

  MiniJson parse() {
    skip_ws();
    MiniJson v = parse_val();
    skip_ws();
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && is_json_ws(static_cast<uint8_t>(s_[pos_]))) ++pos_;
  }

  char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
  char get() {
    if (pos_ >= s_.size()) vx::fail("json_schema parser: unexpected EOF");
    return s_[pos_++];
  }

  std::string parse_str() {
    if (get() != '"') vx::fail("json_schema parser: expected '\"'");
    std::string out;
    while (pos_ < s_.size()) {
      const char c = get();
      if (c == '"') return out;
      if (c == '\\') {
        const char e = get();
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4 > s_.size()) vx::fail("json_schema parser: truncated \\u escape");
            const uint32_t cp = static_cast<uint32_t>(
                std::stoul(std::string(s_.substr(pos_, 4)), nullptr, 16));
            pos_ += 4;
            if (cp < 0x80) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    vx::fail("json_schema parser: unterminated string");
  }

  MiniJson parse_val() {
    skip_ws();
    const char c = peek();
    if (c == '"') {
      MiniJson v;
      v.type = MiniJson::Type::String;
      v.sval = parse_str();
      return v;
    }
    if (c == '{') {
      get();
      MiniJson v;
      v.type = MiniJson::Type::Object;
      skip_ws();
      if (peek() == '}') {
        get();
        return v;
      }
      while (true) {
        skip_ws();
        std::string k = parse_str();
        skip_ws();
        if (get() != ':') vx::fail("json_schema parser: expected ':'");
        MiniJson child = parse_val();
        v.obj.emplace_back(std::move(k), std::move(child));
        skip_ws();
        const char sep = get();
        if (sep == '}') break;
        if (sep != ',') vx::fail("json_schema parser: expected ',' or '}}'");
      }
      return v;
    }
    if (c == '[') {
      get();
      MiniJson v;
      v.type = MiniJson::Type::Array;
      skip_ws();
      if (peek() == ']') {
        get();
        return v;
      }
      while (true) {
        v.arr.push_back(parse_val());
        skip_ws();
        const char sep = get();
        if (sep == ']') break;
        if (sep != ',') vx::fail("json_schema parser: expected ',' or ']'");
      }
      return v;
    }
    if (s_.substr(pos_, 4) == "true") {
      pos_ += 4;
      MiniJson v;
      v.type = MiniJson::Type::Bool;
      v.bval = true;
      return v;
    }
    if (s_.substr(pos_, 5) == "false") {
      pos_ += 5;
      MiniJson v;
      v.type = MiniJson::Type::Bool;
      v.bval = false;
      return v;
    }
    if (s_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return MiniJson{};
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const size_t start = pos_;
      if (peek() == '-') ++pos_;
      while (pos_ < s_.size() && ((s_[pos_] >= '0' && s_[pos_] <= '9') || s_[pos_] == '.' ||
                                  s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
        ++pos_;
      }
      MiniJson v;
      v.type = MiniJson::Type::Number;
      v.nval = std::stod(std::string(s_.substr(start, pos_ - start)));
      return v;
    }
    vx::fail("json_schema parser: unexpected character '{}'", c);
  }

  std::string_view s_;
  size_t pos_ = 0;
};

}  // namespace

std::shared_ptr<const VocabByteTrie> VocabByteTrie::build(const tok::Tokenizer& tokenizer) {
  auto tr = std::make_shared<VocabByteTrie>();
  const int32_t V = tokenizer.vocab_size();
  tr->n_vocab_ = V;
  tr->offsets_.resize(static_cast<size_t>(V) + 1, 0);
  tr->special_.resize(static_cast<size_t>(V), 0);

  std::vector<std::string> raw_bytes(static_cast<size_t>(V));
  size_t total_blob = 0;
  for (int32_t id = 0; id < V; ++id) {
    const bool sp = tokenizer.is_special(id);
    tr->special_[static_cast<size_t>(id)] = sp ? 1 : 0;
    if (!sp) {
      raw_bytes[static_cast<size_t>(id)] = tokenizer.token_to_bytes(id);
      total_blob += raw_bytes[static_cast<size_t>(id)].size();
    }
  }

  tr->blob_.reserve(total_blob);
  std::vector<int32_t> sorted_ids;
  sorted_ids.reserve(static_cast<size_t>(V));
  for (int32_t id = 0; id < V; ++id) {
    tr->offsets_[static_cast<size_t>(id)] = static_cast<uint32_t>(tr->blob_.size());
    const auto& s = raw_bytes[static_cast<size_t>(id)];
    tr->blob_.append(s);
    if (!tr->special_[static_cast<size_t>(id)] && !s.empty()) {
      sorted_ids.push_back(id);
      tr->max_depth_ = std::max<uint32_t>(tr->max_depth_, static_cast<uint32_t>(s.size()));
    }
  }
  tr->offsets_[static_cast<size_t>(V)] = static_cast<uint32_t>(tr->blob_.size());

  std::sort(sorted_ids.begin(), sorted_ids.end(), [&](int32_t a, int32_t b) {
    const auto sa = tr->token_bytes(a);
    const auto sb = tr->token_bytes(b);
    if (sa != sb) return sa < sb;
    return a < b;
  });

  // Build flat preorder trie from lexicographically sorted byte strings.
  std::vector<uint32_t> open_stack;  // node indices at depths `1 .. cur_depth`
  open_stack.reserve(tr->max_depth_ + 1);

  for (int32_t id : sorted_ids) {
    const std::string_view s = tr->token_bytes(id);
    size_t lcp = 0;
    while (lcp < open_stack.size() && lcp < s.size() &&
           tr->nodes_[open_stack[lcp]].byte == static_cast<uint8_t>(s[lcp])) {
      ++lcp;
    }
    while (open_stack.size() > lcp) {
      const uint32_t closed_idx = open_stack.back();
      open_stack.pop_back();
      tr->nodes_[closed_idx].skip = static_cast<uint32_t>(tr->nodes_.size());
    }
    for (size_t d = lcp; d < s.size(); ++d) {
      const uint32_t new_idx = static_cast<uint32_t>(tr->nodes_.size());
      Node nd{};
      nd.byte = static_cast<uint8_t>(s[d]);
      nd.depth = static_cast<uint16_t>(d + 1);
      nd.tok_beg = static_cast<uint32_t>(tr->tok_ids_.size());
      nd.tok_end = nd.tok_beg;
      tr->nodes_.push_back(nd);
      open_stack.push_back(new_idx);
    }
    if (!open_stack.empty()) {
      Node& leaf = tr->nodes_[open_stack.back()];
      tr->tok_ids_.push_back(id);
      leaf.tok_end = static_cast<uint32_t>(tr->tok_ids_.size());
    }
  }
  while (!open_stack.empty()) {
    const uint32_t closed_idx = open_stack.back();
    open_stack.pop_back();
    tr->nodes_[closed_idx].skip = static_cast<uint32_t>(tr->nodes_.size());
  }

  return tr;
}

std::string_view VocabByteTrie::token_bytes(int32_t token_id) const {
  if (token_id < 0 || token_id >= n_vocab_) return {};
  const uint32_t b = offsets_[static_cast<size_t>(token_id)];
  const uint32_t e = offsets_[static_cast<size_t>(token_id) + 1];
  return std::string_view(blob_).substr(b, e - b);
}

bool VocabByteTrie::is_special(int32_t token_id) const {
  if (token_id < 0 || token_id >= n_vocab_) return true;
  return special_[static_cast<size_t>(token_id)] != 0;
}

JsonSchemaGrammar::JsonSchemaGrammar(std::string_view schema_json,
                                     std::shared_ptr<const VocabByteTrie> trie,
                                     std::vector<int32_t> end_token_ids)
    : trie_(std::move(trie)), end_tokens_(std::move(end_token_ids)) {
  if (!trie_) vx::fail("JsonSchemaGrammar: null VocabByteTrie");

  // Reserve shared generic fallback nodes (`Any`, `String`, `Number`, `Boolean`, `Null`).
  SchemaNode any_nd{};
  any_nd.kind = Kind::Any;
  any_val_idx_ = 0;
  nodes_.push_back(any_nd);

  MiniJsonParser parser(schema_json);
  const MiniJson root_dom = parser.parse();

  auto compile_rec = [&](auto& self, const MiniJson& dom) -> int {
    if (dom.type != MiniJson::Type::Object) return any_val_idx_;
    const MiniJson* tnode = dom.find("type");
    const std::string tstr = (tnode && tnode->type == MiniJson::Type::String) ? tnode->sval : "";

    const int my_idx = static_cast<int>(nodes_.size());
    nodes_.push_back(SchemaNode{});

    if (tstr == "array") {
      int item_idx = any_val_idx_;
      if (const MiniJson* it = dom.find("items")) {
        item_idx = self(self, *it);
      }
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Array;
      nodes_[static_cast<size_t>(my_idx)].items_idx = item_idx;
      return my_idx;
    }
    if (tstr == "object" || dom.find("properties") != nullptr) {
      std::vector<std::string> req_names;
      if (const MiniJson* req = dom.find("required"); req && req->type == MiniJson::Type::Array) {
        for (const auto& elem : req->arr) {
          if (elem.type == MiniJson::Type::String) req_names.push_back(elem.sval);
        }
      }
      bool add_props = true;
      if (const MiniJson* ap = dom.find("additionalProperties"); ap && ap->type == MiniJson::Type::Bool) {
        add_props = ap->bval;
      }

      std::vector<Prop> props;
      uint64_t req_mask = 0;
      if (const MiniJson* pr = dom.find("properties"); pr && pr->type == MiniJson::Type::Object) {
        for (const auto& kv : pr->obj) {
          if (props.size() >= 64) break;
          Prop p;
          p.name = kv.first;
          p.schema_idx = self(self, kv.second);
          p.required = std::find(req_names.begin(), req_names.end(), p.name) != req_names.end();
          if (p.required) req_mask |= (1ull << props.size());
          props.push_back(std::move(p));
        }
      }
      auto& dst = nodes_[static_cast<size_t>(my_idx)];
      dst.kind = Kind::Object;
      dst.props = std::move(props);
      dst.required_mask = req_mask;
      dst.additional_props = add_props;
      return my_idx;
    }
    if (tstr == "string") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::String;
      return my_idx;
    }
    if (tstr == "integer") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Integer;
      return my_idx;
    }
    if (tstr == "number") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Number;
      return my_idx;
    }
    if (tstr == "boolean") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Boolean;
      return my_idx;
    }
    if (tstr == "null") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Null;
      return my_idx;
    }
    nodes_[static_cast<size_t>(my_idx)].kind = Kind::Any;
    return my_idx;
  };

  root_idx_ = compile_rec(compile_rec, root_dom);
}

void JsonSchemaGrammar::push_node(JsonGrammarState& st, int idx) const {
  const auto& sn = nodes_[static_cast<size_t>(idx)];
  JsonGrammarFrame f{};
  f.node_idx = static_cast<int16_t>(idx);
  switch (sn.kind) {
    case Kind::Array:   f.phase = kArrOpen; break;
    case Kind::Object:  f.phase = kObjOpen; break;
    case Kind::String:  f.phase = kStrOpen; break;
    case Kind::Integer: f.phase = kIntStart; break;
    case Kind::Number:  f.phase = kNumStart; break;
    case Kind::Boolean: f.phase = kBoolOpen; break;
    case Kind::Null:    f.phase = kNullOpen; break;
    case Kind::Any:     f.phase = kAnyStart; break;
  }
  st.frames.push_back(f);
}

JsonGrammarState JsonSchemaGrammar::start_state() const {
  JsonGrammarState st{};
  push_node(st, root_idx_);
  return st;
}

bool JsonSchemaGrammar::step_byte(JsonGrammarState& st, uint8_t b) const {
  if (st.dead) return false;
  auto fail = [&]() -> bool {
    st.dead = true;
    return false;
  };
  auto accept_ws = [&]() -> bool {
    if (st.ws_run >= kMaxWsRun) return fail();
    ++st.ws_run;
    return true;
  };

  for (int hop = 0; hop < 24; ++hop) {
    if (st.frames.empty()) {
      if (is_json_ws(b)) return accept_ws();
      return fail();
    }

    JsonGrammarFrame& f = st.frames.back();
    const SchemaNode& sn = nodes_[static_cast<size_t>(f.node_idx)];

    switch (f.phase) {
      case kArrOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '[') {
          st.ws_run = 0;
          f.phase = kArrFirstOrEnd;
          return true;
        }
        return fail();
      }
      case kArrFirstOrEnd: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == ']') {
          st.frames.pop_back();
          return true;
        }
        f.phase = kArrAfterElem;
        push_node(st, sn.items_idx);
        continue;
      }
      case kArrAfterElem: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == ',') {
          f.phase = kArrNextElem;
          return true;
        }
        if (b == ']') {
          st.frames.pop_back();
          return true;
        }
        return fail();
      }
      case kArrNextElem: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        f.phase = kArrAfterElem;
        push_node(st, sn.items_idx);
        continue;
      }

      case kObjOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '{') {
          st.ws_run = 0;
          f.phase = kObjFirstKeyOrEnd;
          return true;
        }
        return fail();
      }
      case kObjFirstKeyOrEnd: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '}') {
          if ((f.seen_mask & sn.required_mask) != sn.required_mask) return fail();
          st.frames.pop_back();
          return true;
        }
        if (b == '"') {
          const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
          const uint64_t avail = all_p & ~f.seen_mask;
          if (!sn.additional_props && avail == 0) return fail();
          f.cand_mask = avail;
          f.key_pos = 0;
          f.sub = 0xFF;
          f.phase = kObjInKey;
          return true;
        }
        return fail();
      }
      case kObjAfterVal: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '}') {
          if ((f.seen_mask & sn.required_mask) != sn.required_mask) return fail();
          st.frames.pop_back();
          return true;
        }
        if (b == ',') {
          const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
          const uint64_t avail = all_p & ~f.seen_mask;
          if (!sn.additional_props && avail == 0) return fail();
          f.phase = kObjNextKey;
          return true;
        }
        return fail();
      }
      case kObjNextKey: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '"') {
          const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
          const uint64_t avail = all_p & ~f.seen_mask;
          if (!sn.additional_props && avail == 0) return fail();
          f.cand_mask = avail;
          f.key_pos = 0;
          f.sub = 0xFF;
          f.phase = kObjInKey;
          return true;
        }
        return fail();
      }
      case kObjInKey: {
        if (b == '"') {
          for (size_t p = 0; p < sn.props.size(); ++p) {
            if ((f.cand_mask & (1ull << p)) && sn.props[p].name.size() == f.key_pos) {
              f.sub = static_cast<uint8_t>(p);
              f.phase = kObjColon;
              return true;
            }
          }
          if (sn.additional_props && f.key_pos > 0 && f.key_pos <= 64) {
            f.sub = 0xFF;
            f.phase = kObjColon;
            return true;
          }
          return fail();
        }
        if (b < 0x20 || b == '\\' || f.key_pos >= 128) return fail();
        uint64_t next_cand = 0;
        for (size_t p = 0; p < sn.props.size(); ++p) {
          if ((f.cand_mask & (1ull << p)) &&
              f.key_pos < sn.props[p].name.size() &&
              static_cast<uint8_t>(sn.props[p].name[f.key_pos]) == b) {
            next_cand |= (1ull << p);
          }
        }
        if (!sn.additional_props && next_cand == 0) return fail();
        f.cand_mask = next_cand;
        ++f.key_pos;
        return true;
      }
      case kObjColon: {
        if (is_json_ws(b)) return accept_ws();
        if (b == ':') {
          st.ws_run = 0;
          f.phase = kObjVal;
          return true;
        }
        return fail();
      }
      case kObjVal: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        int child_idx = any_val_idx_;
        if (f.sub != 0xFF && f.sub < sn.props.size()) {
          f.seen_mask |= (1ull << f.sub);
          child_idx = sn.props[f.sub].schema_idx;
        }
        f.phase = kObjAfterVal;
        push_node(st, child_idx);
        continue;
      }

      case kStrOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '"') {
          st.ws_run = 0;
          st.utf8_rem = 0;
          f.phase = kStrBody;
          return true;
        }
        return fail();
      }
      case kStrBody: {
        if (st.utf8_rem > 0) {
          if (b < st.utf8_min || b > st.utf8_max) return fail();
          --st.utf8_rem;
          st.utf8_min = 0x80;
          st.utf8_max = 0xBF;
          return true;
        }
        if (b == '"') {
          st.frames.pop_back();
          return true;
        }
        if (b == '\\') {
          f.phase = kStrEsc;
          return true;
        }
        if (b >= 0x20 && b <= 0x7F) return true;
        if (b >= 0xC2 && b <= 0xDF) {
          st.utf8_rem = 1; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xE0) {
          st.utf8_rem = 2; st.utf8_min = 0xA0; st.utf8_max = 0xBF; return true;
        }
        if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
          st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xED) {
          st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0x9F; return true;
        }
        if (b == 0xF0) {
          st.utf8_rem = 3; st.utf8_min = 0x90; st.utf8_max = 0xBF; return true;
        }
        if (b >= 0xF1 && b <= 0xF3) {
          st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xF4) {
          st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0x8F; return true;
        }
        return fail();
      }
      case kStrEsc: {
        if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
          f.phase = kStrBody;
          return true;
        }
        if (b == 'u') {
          f.phase = kStrHex;
          f.sub = 0;
          return true;
        }
        return fail();
      }
      case kStrHex: {
        if (!is_hex_digit(b)) return fail();
        if (++f.sub >= 4) f.phase = kStrBody;
        return true;
      }

      case kIntStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '-') { f.phase = kIntAfterSign; return true; }
        if (b == '0') { f.phase = kIntZeroDone; return true; }
        if (b >= '1' && b <= '9') { f.phase = kIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kIntAfterSign: {
        if (b == '0') { f.phase = kIntZeroDone; return true; }
        if (b >= '1' && b <= '9') { f.phase = kIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kIntZeroDone: {
        if ((b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E') return fail();
        st.frames.pop_back();
        continue;
      }
      case kIntDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 18) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == '.' || b == 'e' || b == 'E') return fail();
        st.frames.pop_back();
        continue;
      }

      case kNumStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '-') { f.phase = kNumAfterSign; return true; }
        if (b == '0') { f.phase = kNumIntZero; return true; }
        if (b >= '1' && b <= '9') { f.phase = kNumIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumAfterSign: {
        if (b == '0') { f.phase = kNumIntZero; return true; }
        if (b >= '1' && b <= '9') { f.phase = kNumIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumIntZero: {
        if (b >= '0' && b <= '9') return fail();
        if (b == '.') { f.phase = kNumDot; return true; }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumIntDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 18) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == '.') { f.phase = kNumDot; return true; }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumDot: {
        if (b >= '0' && b <= '9') { f.phase = kNumFracDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumFracDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 16) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumExpSign: {
        if (b == '+' || b == '-') { f.phase = kNumExpAfterSign; return true; }
        if (b >= '0' && b <= '9') { f.phase = kNumExpDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumExpAfterSign: {
        if (b >= '0' && b <= '9') { f.phase = kNumExpDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumExpDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 6) return fail();
          ++f.key_pos;
          return true;
        }
        st.frames.pop_back();
        continue;
      }

      case kBoolOpen: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == 't') { f.phase = kBoolTrue; f.sub = 1; return true; }
        if (b == 'f') { f.phase = kBoolFalse; f.sub = 1; return true; }
        return fail();
      }
      case kBoolTrue: {
        constexpr char kLit[5] = "true";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 4) st.frames.pop_back();
        return true;
      }
      case kBoolFalse: {
        constexpr char kLit[6] = "false";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 5) st.frames.pop_back();
        return true;
      }

      case kNullOpen: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == 'n') { f.phase = kNullBody; f.sub = 1; return true; }
        return fail();
      }
      case kNullBody: {
        constexpr char kLit[5] = "null";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 4) st.frames.pop_back();
        return true;
      }

      case kAnyStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '"') { f.phase = kStrBody; st.utf8_rem = 0; return true; }
        if (b == 't') { f.phase = kBoolTrue; f.sub = 1; return true; }
        if (b == 'f') { f.phase = kBoolFalse; f.sub = 1; return true; }
        if (b == 'n') { f.phase = kNullBody; f.sub = 1; return true; }
        if (b == '-' || (b >= '0' && b <= '9')) { f.phase = kNumStart; continue; }
        if (b == '[') { f.phase = kArrFirstOrEnd; return true; }
        if (b == '{') { f.phase = kObjFirstKeyOrEnd; return true; }
        return fail();
      }
      default:
        return fail();
    }
  }
  return fail();
}

bool JsonSchemaGrammar::step_bytes(JsonGrammarState& st, std::string_view bytes) const {
  for (char c : bytes) {
    if (!step_byte(st, static_cast<uint8_t>(c))) return false;
  }
  return true;
}

bool JsonSchemaGrammar::can_end(const JsonGrammarState& st) const {
  if (st.dead || st.utf8_rem != 0) return false;
  if (st.frames.empty()) return true;
  if (st.frames.size() == 1) {
    const uint8_t ph = st.frames[0].phase;
    return ph == kIntZeroDone || ph == kIntDigits ||
           ph == kNumIntZero  || ph == kNumIntDigits ||
           ph == kNumFracDigits || ph == kNumExpDigits;
  }
  return false;
}

bool JsonSchemaGrammar::is_token_allowed(const JsonGrammarState& st, int32_t token_id) const {
  if (st.dead || token_id < 0 || token_id >= trie_->vocab_size()) return false;
  if (std::find(end_tokens_.begin(), end_tokens_.end(), token_id) != end_tokens_.end()) {
    return can_end(st);
  }
  if (trie_->is_special(token_id)) return false;
  const std::string_view bytes = trie_->token_bytes(token_id);
  if (bytes.empty()) return false;
  JsonGrammarState copy = st;
  return step_bytes(copy, bytes);
}

JsonGrammarState JsonSchemaGrammar::advance(const JsonGrammarState& st, int32_t token_id) const {
  if (std::find(end_tokens_.begin(), end_tokens_.end(), token_id) != end_tokens_.end()) {
    return st;
  }
  JsonGrammarState nxt = st;
  if (trie_->is_special(token_id)) {
    nxt.dead = true;
    return nxt;
  }
  const std::string_view bytes = trie_->token_bytes(token_id);
  if (bytes.empty() || !step_bytes(nxt, bytes)) {
    nxt.dead = true;
  }
  return nxt;
}

std::string JsonSchemaGrammar::serialize_state(const JsonGrammarState& st) {
  std::string key;
  key.resize(5 + st.frames.size() * sizeof(JsonGrammarFrame));
  key[0] = st.dead ? 1 : 0;
  key[1] = static_cast<char>(st.utf8_rem);
  key[2] = static_cast<char>(st.utf8_min);
  key[3] = static_cast<char>(st.utf8_max);
  key[4] = static_cast<char>(st.ws_run);
  if (!st.frames.empty()) {
    std::memcpy(key.data() + 5, st.frames.data(), st.frames.size() * sizeof(JsonGrammarFrame));
  }
  return key;
}

const std::vector<uint64_t>& JsonSchemaGrammar::allowed_bitset(const JsonGrammarState& st) const {
  const std::string key = serialize_state(st);
  if (auto it = mask_cache_.find(key); it != mask_cache_.end()) {
    return it->second;
  }

  const int32_t V = trie_->vocab_size();
  std::vector<uint64_t> bits(static_cast<size_t>((V + 63) / 64), 0ull);

  if (!st.dead) {
    const auto& nodes = trie_->nodes();
    const auto& tids = trie_->tok_ids();
    std::vector<JsonGrammarState> depth_states(trie_->max_depth() + 1);
    depth_states[0] = st;

    uint32_t idx = 0;
    const uint32_t n = static_cast<uint32_t>(nodes.size());
    while (idx < n) {
      const auto& nd = nodes[idx];
      JsonGrammarState cur = depth_states[nd.depth - 1];
      if (!step_byte(cur, nd.byte)) {
        idx = nd.skip;
        continue;
      }
      depth_states[nd.depth] = std::move(cur);
      for (uint32_t k = nd.tok_beg; k < nd.tok_end; ++k) {
        const int32_t tid = tids[k];
        bits[static_cast<size_t>(tid >> 6)] |= (1ull << (tid & 63));
      }
      ++idx;
    }

    if (can_end(st)) {
      for (int32_t eid : end_tokens_) {
        if (eid >= 0 && eid < V) {
          bits[static_cast<size_t>(eid >> 6)] |= (1ull << (eid & 63));
        }
      }
    }
  }

  auto [ins, _] = mask_cache_.emplace(key, std::move(bits));
  return ins->second;
}

int32_t JsonSchemaGrammar::mask_logits(const JsonGrammarState& st, float* logits, int V) const {
  const auto& bits = allowed_bitset(st);
  const int lim = std::min(V, trie_->vocab_size());
  int32_t best_id = 0;
  float best_val = -1e38f;
  bool any_allowed = false;

  for (int i = 0; i < lim; ++i) {
    const bool ok = (bits[static_cast<size_t>(i >> 6)] & (1ull << (i & 63))) != 0;
    if (!ok) {
      logits[i] = -1e38f;
    } else if (!any_allowed || logits[i] > best_val) {
      best_val = logits[i];
      best_id = i;
      any_allowed = true;
    }
  }
  for (int i = lim; i < V; ++i) logits[i] = -1e38f;

  if (!any_allowed && !end_tokens_.empty() && end_tokens_[0] >= 0 && end_tokens_[0] < V) {
    best_id = end_tokens_[0];
    logits[best_id] = 0.0f;
  }
  return best_id;
}

int32_t JsonSchemaGrammar::single_allowed_token(const JsonGrammarState& st) const {
  if (st.dead) return -1;
  const auto& bits = allowed_bitset(st);
  int32_t found = -1;
  for (size_t w = 0; w < bits.size(); ++w) {
    uint64_t m = bits[w];
    if (m == 0) continue;
    if (found >= 0 || (m & (m - 1)) != 0) return -1;
    int bit = 0;
    while (((m >> bit) & 1ull) == 0) ++bit;
    found = static_cast<int32_t>(w * 64 + static_cast<size_t>(bit));
  }
  return found;
}

std::vector<int32_t> JsonSchemaGrammar::forced_tokens(const JsonGrammarState& st, int max_tokens) const {
  std::vector<int32_t> out;
  if (st.dead || max_tokens <= 0) return out;

  auto match_longest_trie_tok = [&](std::string_view lit) -> int32_t {
    if (lit.empty()) return -1;
    const auto& nodes = trie_->nodes();
    const auto& tids = trie_->tok_ids();
    uint32_t idx = 0;
    const uint32_t n = static_cast<uint32_t>(nodes.size());
    uint32_t cur_end = n;
    int32_t best_tok = -1;
    for (size_t d = 0; d < lit.size(); ++d) {
      const uint8_t want = static_cast<uint8_t>(lit[d]);
      bool found_child = false;
      while (idx < cur_end) {
        const auto& nd = nodes[idx];
        if (nd.depth != d + 1) {
          idx = nd.skip;
          continue;
        }
        if (nd.byte == want) {
          if (nd.tok_beg < nd.tok_end) {
            best_tok = tids[nd.tok_beg];
          }
          cur_end = nd.skip;
          idx = idx + 1;
          found_child = true;
          break;
        }
        if (nd.byte > want) break;
        idx = nd.skip;
      }
      if (!found_child) break;
    }
    return best_tok;
  };

  JsonGrammarState cur = st;
  while (static_cast<int>(out.size()) < max_tokens && !cur.dead) {
    // 1) Check mandatory deterministic literal byte suffix from current PDA state (O(1)):
    std::string literal;
    if (!cur.frames.empty()) {
      const JsonGrammarFrame& f = cur.frames.back();
      const SchemaNode& sn = nodes_[static_cast<size_t>(f.node_idx)];
      if (f.phase == kObjInKey && !sn.additional_props &&
          f.cand_mask != 0 && (f.cand_mask & (f.cand_mask - 1)) == 0) {
        int p = 0;
        while (((f.cand_mask >> p) & 1ull) == 0) ++p;
        if (static_cast<size_t>(p) < sn.props.size() && f.key_pos <= sn.props[static_cast<size_t>(p)].name.size()) {
          literal = sn.props[static_cast<size_t>(p)].name.substr(f.key_pos);
          literal.push_back('"');
          literal.push_back(':');
        }
      } else if (f.phase == kBoolTrue && f.sub < 4) {
        literal = std::string("true").substr(f.sub);
      } else if (f.phase == kBoolFalse && f.sub < 5) {
        literal = std::string("false").substr(f.sub);
      } else if (f.phase == kNullBody && f.sub < 4) {
        literal = std::string("null").substr(f.sub);
      } else if ((f.phase == kObjFirstKeyOrEnd || f.phase == kObjNextKey) && !sn.additional_props) {
        const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
        const uint64_t avail = all_p & ~f.seen_mask;
        const bool must_add_key = (f.phase == kObjNextKey) || ((f.seen_mask & sn.required_mask) != sn.required_mask);
        if (must_add_key && avail != 0 && (avail & (avail - 1)) == 0) {
          int p = 0;
          while (((avail >> p) & 1ull) == 0) ++p;
          if (static_cast<size_t>(p) < sn.props.size()) {
            literal.push_back('"');
            literal += sn.props[static_cast<size_t>(p)].name;
            literal.push_back('"');
            literal.push_back(':');
          }
        }
      } else if (f.phase == kObjColon) {
        literal = ":";
      }
    }

    int32_t next_tok = -1;
    if (!literal.empty()) {
      const int32_t mt = match_longest_trie_tok(literal);
      if (mt >= 0 && is_token_allowed(cur, mt)) {
        next_tok = mt;
      }
    }
    if (next_tok < 0) {
      next_tok = single_allowed_token(cur);
    }
    if (next_tok < 0) break;

    out.push_back(next_tok);
    if (std::find(end_tokens_.begin(), end_tokens_.end(), next_tok) != end_tokens_.end()) {
      break;
    }
    cur = advance(cur, next_tok);
  }
  return out;
}

bool JsonSchemaGrammar::validate_complete_json(std::string_view json_text) const {
  JsonGrammarState st = start_state();
  if (!step_bytes(st, json_text)) return false;
  return can_end(st);
}

std::string extract_json_schema_field(std::string_view raw_prompt_json) {
  const size_t key_pos = raw_prompt_json.find("\"json_schema\"");
  if (key_pos == std::string_view::npos) return {};
  const size_t colon = raw_prompt_json.find(':', key_pos + 13);
  if (colon == std::string_view::npos) return {};
  size_t brace = colon + 1;
  while (brace < raw_prompt_json.size() && is_json_ws(static_cast<uint8_t>(raw_prompt_json[brace]))) {
    ++brace;
  }
  if (brace >= raw_prompt_json.size() || raw_prompt_json[brace] != '{') return {};

  int depth = 0;
  bool in_str = false;
  for (size_t i = brace; i < raw_prompt_json.size(); ++i) {
    const char c = raw_prompt_json[i];
    if (in_str) {
      if (c == '\\') {
        ++i;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}') {
      if (--depth == 0) {
        return std::string(raw_prompt_json.substr(brace, i - brace + 1));
      }
    }
  }
  return {};
}

}  // namespace axd::spec
