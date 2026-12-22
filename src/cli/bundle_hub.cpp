#include "cli/bundle_hub.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>

#include "core/error.h"
#include "gguf/gguf.h"
#include "platform/platform.h"
#include "server/openai_server.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace axd::cli {

namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string trim_ws(std::string_view s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

std::string getenv_str(const char* name) {
  if (const char* v = std::getenv(name); v && *v) return std::string(v);
  return {};
}

bool is_safe_hf_component(std::string_view s) {
  if (s.empty() || s.size() > 128) return false;
  if (s == "." || s == ".." || s.front() == '-' || s.front() == '.') return false;
  if (s.find("..") != std::string_view::npos) return false;
  for (char c : s) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
    if (!ok) return false;
  }
  return true;
}

bool is_safe_remote_filename(std::string_view s) {
  if (s.empty() || s.size() > 260) return false;
  if (s.front() == '/' || s.front() == '\\' || s.front() == '-') return false;
  if (s.find("..") != std::string_view::npos) return false;
  if (s.find('\\') != std::string_view::npos) return false;
  if (s.find(':') != std::string_view::npos) return false;
  for (unsigned char c : s) {
    if (c < 0x20 || c == 0x7f) return false;
  }
  return true;
}

std::string infer_quant_hint_from_name(std::string_view fname_lower) {
  static constexpr std::array<std::pair<const char*, const char*>, 22> kHints = {{
      {"win16g-dflash", "Win16G-DFlash"},
      {"win12g-dflash", "Win12G-DFlash"},
      {"win32g", "Win32G-NVFP4-VTQ"},
      {"win16g", "Win16G-NVFP4-VTQ"},
      {"win12g", "Win12G-NVFP4-VTQ"},
      {"nvfp4", "NVFP4"},
      {"mxfp4", "MXFP4"},
      {"mxfp8", "MXFP8"},
      {"vtq_t4", "VTQ_T4"},
      {"vtq-t4", "VTQ_T4"},
      {"vtq_t3", "VTQ_T3"},
      {"vtq-t3", "VTQ_T3"},
      {"vtq", "VTQ"},
      {"fitq", "FITQ"},
      {"q8_0", "Q8_0"},
      {"q6_k", "Q6_K"},
      {"q5_k_m", "Q5_K_M"},
      {"q4_k_m", "Q4_K_M"},
      {"iq4_xs", "IQ4_XS"},
      {"bf16", "BF16"},
      {"f16", "F16"},
      {"f32", "F32"},
  }};
  for (const auto& [needle, label] : kHints) {
    if (fname_lower.find(needle) != std::string_view::npos) return label;
  }
  return "GGUF";
}

// Detects split GGUF naming `stem-00001-of-00003.gguf`; returns `{true, stem, shard_idx(1-based), total}`.
struct SplitNameInfo {
  bool is_split = false;
  std::string base_stem;
  int shard_no = 1;
  int shard_total = 1;
};

SplitNameInfo parse_split_gguf_name(const std::string& filename) {
  static const std::regex kSplitRe(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
  std::smatch m;
  if (std::regex_match(filename, m, kSplitRe)) {
    SplitNameInfo info;
    info.is_split = true;
    info.base_stem = m[1].str();
    info.shard_no = std::atoi(m[2].str().c_str());
    info.shard_total = std::max(1, std::atoi(m[3].str().c_str()));
    return info;
  }
  return {};
}

// Pure C++20 FIPS 180-4 SHA-256 implementation (zero external deps).
class Sha256Ctx {
 public:
  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        compress(buf_);
        total_bits_ += 512;
        buf_len_ = 0;
      }
    }
  }

  std::string finish_hex() {
    total_bits_ += static_cast<uint64_t>(buf_len_) * 8ull;
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      compress(buf_);
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
    }
    compress(buf_);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t w : h_) {
      for (int s = 28; s >= 0; s -= 4) {
        out.push_back(kHex[(w >> s) & 0xFu]);
      }
    }
    return out;
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void compress(const uint8_t blk[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
             (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf_[64]{};
  size_t buf_len_ = 0;
  uint64_t total_bits_ = 0;
};

// Argv-safe curl execution (no shell invocation; optional stdin config `-K -` keeps HF_TOKEN out of argv/ps!).
int run_curl_process(const std::vector<std::string>& args,
                     std::string_view stdin_config,
                     std::string* stdout_capture,
                     bool inherit_stderr) {
#if defined(_WIN32)
  auto quote_win_arg = [](const std::string& a) -> std::string {
    if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
    std::string out = "\"";
    size_t bs = 0;
    for (char c : a) {
      if (c == '\\') {
        ++bs;
      } else if (c == '"') {
        out.append(bs * 2 + 1, '\\');
        out.push_back('"');
        bs = 0;
      } else {
        out.append(bs, '\\');
        out.push_back(c);
        bs = 0;
      }
    }
    out.append(bs * 2, '\\');
    out.push_back('"');
    return out;
  };
  std::string cmd = "curl.exe";
  for (const auto& a : args) {
    cmd += ' ';
    cmd += quote_win_arg(a);
  }
  const int wlen = MultiByteToWideChar(CP_UTF8, 0, cmd.c_str(), -1, nullptr, 0);
  if (wlen <= 0) return -1;
  std::wstring wcmd(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, cmd.c_str(), -1, wcmd.data(), wlen);

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;

  HANDLE in_rd = nullptr, in_wr = nullptr;
  HANDLE out_rd = nullptr, out_wr = nullptr;
  if (!stdin_config.empty()) {
    if (!CreatePipe(&in_rd, &in_wr, &sa, 0)) return -1;
    SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
  }
  if (stdout_capture) {
    if (!CreatePipe(&out_rd, &out_wr, &sa, 0)) {
      if (in_rd) CloseHandle(in_rd);
      if (in_wr) CloseHandle(in_wr);
      return -1;
    }
    SetHandleInformation(out_rd, HANDLE_FLAG_INHERIT, 0);
  }

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = in_rd ? in_rd : GetStdHandle(STD_INPUT_HANDLE);
  si.hStdOutput = out_wr ? out_wr : GetStdHandle(STD_OUTPUT_HANDLE);
  si.hStdError = inherit_stderr ? GetStdHandle(STD_ERROR_HANDLE) : GetStdHandle(STD_ERROR_HANDLE);

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
  if (in_rd) CloseHandle(in_rd);
  if (out_wr) CloseHandle(out_wr);
  if (!ok) {
    if (in_wr) CloseHandle(in_wr);
    if (out_rd) CloseHandle(out_rd);
    return -1;
  }
  if (in_wr) {
    DWORD written = 0;
    size_t off = 0;
    while (off < stdin_config.size()) {
      const DWORD chunk = static_cast<DWORD>(std::min<size_t>(stdin_config.size() - off, 65536));
      if (!WriteFile(in_wr, stdin_config.data() + off, chunk, &written, nullptr) || written == 0) break;
      off += written;
    }
    CloseHandle(in_wr);
  }
  if (out_rd) {
    char buf[8192];
    DWORD nread = 0;
    while (ReadFile(out_rd, buf, sizeof(buf), &nread, nullptr) && nread > 0) {
      stdout_capture->append(buf, nread);
    }
    CloseHandle(out_rd);
  }
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return static_cast<int>(code);
#else
  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  if (!stdin_config.empty() && ::pipe(in_pipe) != 0) return -1;
  if (stdout_capture && ::pipe(out_pipe) != 0) {
    if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
    return -1;
  }
  const pid_t pid = ::fork();
  if (pid < 0) {
    if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
    if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
    return -1;
  }
  if (pid == 0) {
    if (in_pipe[0] >= 0) {
      ::dup2(in_pipe[0], STDIN_FILENO);
      ::close(in_pipe[0]);
      ::close(in_pipe[1]);
    }
    if (out_pipe[1] >= 0) {
      ::dup2(out_pipe[1], STDOUT_FILENO);
      ::close(out_pipe[0]);
      ::close(out_pipe[1]);
    }
    if (!inherit_stderr) {
      int devnull = ::open("/dev/null", O_WRONLY);
      if (devnull >= 0) {
        ::dup2(devnull, STDERR_FILENO);
        ::close(devnull);
      }
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    std::string prog = "curl";
    argv.push_back(prog.data());
    std::vector<std::string> copy_args = args;
    for (auto& a : copy_args) argv.push_back(a.data());
    argv.push_back(nullptr);
    ::execvp("curl", argv.data());
    ::_exit(127);
  }
  if (in_pipe[0] >= 0) ::close(in_pipe[0]);
  if (out_pipe[1] >= 0) ::close(out_pipe[1]);
  if (in_pipe[1] >= 0) {
    size_t off = 0;
    while (off < stdin_config.size()) {
      const ssize_t w = ::write(in_pipe[1], stdin_config.data() + off, stdin_config.size() - off);
      if (w <= 0) break;
      off += static_cast<size_t>(w);
    }
    ::close(in_pipe[1]);
  }
  if (out_pipe[0] >= 0) {
    char buf[8192];
    while (true) {
      const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
      if (n <= 0) break;
      stdout_capture->append(buf, static_cast<size_t>(n));
    }
    ::close(out_pipe[0]);
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return 1;
#endif
}

std::string build_curl_auth_stdin(std::string_view token) {
  if (token.empty()) return {};
  // Strip any CR/LF/quotes to keep `-K -` syntax airtight.
  std::string clean;
  clean.reserve(token.size());
  for (char c : token) {
    if (c != '\r' && c != '\n' && c != '"') clean.push_back(c);
  }
  if (clean.empty()) return {};
  return "header = \"Authorization: Bearer " + clean + "\"\n";
}

struct ScannedGgufEntry {
  fs::path path;  // Primary shard path (shard 1 for split GGUF)
  std::string base_name;
  GgufRole role = GgufRole::Unknown;
  std::string arch;
  std::string quant_hint;
  std::string norm_family;      // Canonical family token (e.g. "gemma4", "muse_glimmer", "qwen", "llama")
  int n_embd = 0;               // LLM or DFlash hidden size
  int n_layer = 0;              // LLM block count
  int max_target_layer = -1;    // DFlash max(dflash.target_layer_ids)
  int text_hidden_size = 0;     // Vision mmproj projected text hidden size
  uint64_t total_bytes = 0;
  int num_shards = 1;
  bool is_split = false;
};

std::string normalize_family_token(std::string_view arch, std::string_view name_or_stem) {
  auto check = [](const std::string& s) -> std::string {
    if (s.find("muse_glimmer") != std::string::npos || s.find("muse-glimmer") != std::string::npos ||
        s.find("muse_") != std::string::npos || s.find("muse-") != std::string::npos || s == "muse") {
      return "muse_glimmer";
    }
    if (s.find("gemma4") != std::string::npos || s.find("gemma-4") != std::string::npos ||
        s.find("gemma_4") != std::string::npos) {
      return "gemma4";
    }
    if (s.find("gemma3") != std::string::npos || s.find("gemma-3") != std::string::npos) return "gemma3";
    if (s.find("gemma2") != std::string::npos || s.find("gemma-2") != std::string::npos) return "gemma2";
    if (s.find("qwen3") != std::string::npos || s.find("qwen-3") != std::string::npos) return "qwen3";
    if (s.find("qwen2") != std::string::npos || s.find("qwen-2") != std::string::npos) return "qwen2";
    if (s.find("qwen") != std::string::npos) return "qwen";
    if (s.find("llama") != std::string::npos) return "llama";
    if (s.find("mistral") != std::string::npos || s.find("ministral") != std::string::npos ||
        s.find("devstral") != std::string::npos || s.find("codestral") != std::string::npos) {
      return "mistral";
    }
    if (s.find("phi") != std::string::npos) return "phi";
    if (s.find("exaone") != std::string::npos) return "exaone";
    return {};
  };
  const std::string al = to_lower_ascii(arch);
  if (auto f = check(al); !f.empty()) return f;
  const std::string nl = to_lower_ascii(name_or_stem);
  return check(nl);
}

void populate_gguf_compat_metadata(ScannedGgufEntry& e) {
  std::string gen_name;
  try {
    const auto sh = vx::gguf::read_shard(e.path, 0);
    auto find_kv = [&](std::string_view k) -> const vx::gguf::Value* {
      for (const auto& [kk, vv] : sh.kv) {
        if (kk == k) return &vv;
      }
      return nullptr;
    };
    auto kv_int = [&](std::string_view k) -> int {
      const auto* v = find_kv(k);
      return (v && v->is_int()) ? static_cast<int>(v->as_int()) : 0;
    };
    if (const auto* nv = find_kv("general.name"); nv && nv->type == vx::gguf::ValueType::STRING) {
      gen_name = nv->s;
    }
    if (e.role == GgufRole::MainModel && !e.arch.empty()) {
      e.n_embd = kv_int(e.arch + ".embedding_length");
      e.n_layer = kv_int(e.arch + ".block_count");
    } else if (e.role == GgufRole::DFlashDrafter) {
      e.n_embd = kv_int("dflash.embedding_length");
      if (const auto* tids = find_kv("dflash.target_layer_ids"); tids && !tids->ints.empty()) {
        int mx = -1;
        for (int64_t tid : tids->ints) mx = std::max(mx, static_cast<int>(tid));
        e.max_target_layer = mx;
      }
    } else if (e.role == GgufRole::VisionMmproj) {
      const std::string al = to_lower_ascii(e.arch);
      if (!e.arch.empty()) {
        e.text_hidden_size = kv_int(e.arch + ".text_hidden_size");
      }
      if (e.text_hidden_size <= 0) e.text_hidden_size = kv_int("clip.vision.projection_dim");
      if (e.text_hidden_size <= 0) {
        if (al == "gemma4_vision") e.text_hidden_size = 5376;
        else if (al == "muse_glimmer_vision") e.text_hidden_size = 6656;
      }
    }
  } catch (const std::exception&) {
  }
  e.norm_family = normalize_family_token(e.arch, gen_name + " " + e.base_name);
}

std::vector<ScannedGgufEntry> scan_gguf_entries_from_paths(const std::vector<fs::path>& paths) {
  std::vector<ScannedGgufEntry> out;
  std::error_code ec;

  struct SplitGroup {
    fs::path shard1_path;
    uint64_t total_bytes = 0;
    std::set<int> seen_shards;
    bool inconsistent = false;
  };
  // Key split groups by `(base_stem, shard_total)` so coexisting V1 (e.g. 2 shards) and V2 (e.g. 3 shards)
  // sharing a stem remain independent valid groups instead of poisoning each other!
  std::map<std::pair<std::string, int>, SplitGroup> split_groups;
  std::vector<fs::path> single_files;

  for (const auto& p : paths) {
    if (!fs::is_regular_file(p, ec)) continue;
    const std::string fn = vx::platform::path_to_utf8(p.filename());
    if (to_lower_ascii(fn).size() < 6 || !to_lower_ascii(fn).ends_with(".gguf")) continue;
    const SplitNameInfo si = parse_split_gguf_name(fn);
    const uint64_t fsz = fs::file_size(p, ec);
    if (si.is_split) {
      auto& g = split_groups[{si.base_stem, si.shard_total}];
      if (si.shard_no < 1 || si.shard_no > si.shard_total) {
        g.inconsistent = true;
      } else {
        g.seen_shards.insert(si.shard_no);
      }
      g.total_bytes += fsz;
      if (si.shard_no == 1) g.shard1_path = p;
    } else {
      single_files.push_back(p);
    }
  }

  std::sort(single_files.begin(), single_files.end());
  for (const auto& p : single_files) {
    ScannedGgufEntry e;
    e.path = p;
    e.base_name = vx::platform::path_to_utf8(p.stem());
    e.total_bytes = fs::file_size(p, ec);
    e.num_shards = 1;
    e.is_split = false;
    e.role = classify_gguf_role(p, &e.arch, &e.quant_hint);
    populate_gguf_compat_metadata(e);
    out.push_back(std::move(e));
  }
  for (const auto& [key, g] : split_groups) {
    const auto& [stem, shard_total] = key;
    // Reject incomplete or inconsistent split GGUF groups (must have exact shards `1..shard_total` on disk!).
    if (g.inconsistent || shard_total < 1 || g.shard1_path.empty()) continue;
    if (static_cast<int>(g.seen_shards.size()) != shard_total ||
        *g.seen_shards.begin() != 1 || *g.seen_shards.rbegin() != shard_total) {
      continue;
    }
    ScannedGgufEntry e;
    e.path = g.shard1_path;
    e.base_name = stem;
    e.total_bytes = g.total_bytes;
    e.num_shards = shard_total;
    e.is_split = true;
    e.role = classify_gguf_role(g.shard1_path, &e.arch, &e.quant_hint);
    populate_gguf_compat_metadata(e);
    out.push_back(std::move(e));
  }
  return out;
}

std::vector<ScannedGgufEntry> scan_gguf_entries_in_dir(const fs::path& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return {};
  std::vector<fs::path> paths;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    if (ent.is_regular_file(ec)) paths.push_back(ent.path());
  }
  return scan_gguf_entries_from_paths(paths);
}

bool dir_has_mixed_main_models(const std::vector<ScannedGgufEntry>& entries) {
  std::set<std::string> families;
  std::set<int> embds;
  for (const auto& e : entries) {
    if (e.role != GgufRole::MainModel) continue;
    if (!e.norm_family.empty()) families.insert(e.norm_family);
    if (e.n_embd > 0) embds.insert(e.n_embd);
  }
  return families.size() > 1 || embds.size() > 1;
}

bool is_companion_compatible(const ScannedGgufEntry& comp,
                             const ScannedGgufEntry& main_e,
                             bool mixed_dir,
                             int* out_affinity_score = nullptr) {
  int score = 0;
  if (!comp.norm_family.empty() && !main_e.norm_family.empty()) {
    if (comp.norm_family != main_e.norm_family) return false;
    score += 50;
  }
  if (comp.role == GgufRole::VisionMmproj) {
    // Only Gemma 4 and Muse-Glimmer vision encoders are supported in bxd; never cross-attach to Llama/Qwen/etc.
    if (!main_e.norm_family.empty() && main_e.norm_family != "gemma4" && main_e.norm_family != "muse_glimmer") {
      return false;
    }
    if (comp.text_hidden_size > 0 && main_e.n_embd > 0) {
      if (comp.text_hidden_size != main_e.n_embd) return false;
      score += 100;
    }
  } else if (comp.role == GgufRole::DFlashDrafter) {
    if (comp.n_embd > 0 && main_e.n_embd > 0) {
      if (comp.n_embd != main_e.n_embd) return false;
      score += 100;
    }
    if (comp.max_target_layer >= 0 && main_e.n_layer > 0) {
      if (comp.max_target_layer >= main_e.n_layer) return false;
      score += 20;
    }
  }
  // In a shared directory holding multiple distinct models (e.g. `./out` with both Gemma 4 and Muse),
  // require at least one positive compatibility signal (family or hidden-dim match) instead of guessing!
  if (mixed_dir && score == 0) return false;
  if (out_affinity_score) *out_affinity_score = score;
  return true;
}

const ScannedGgufEntry* pick_best_drafter(const std::vector<ScannedGgufEntry>& entries,
                                          const ScannedGgufEntry& main_e,
                                          uint64_t avail_vram_bytes) {
  const bool mixed_dir = dir_has_mixed_main_models(entries);
  std::vector<std::pair<const ScannedGgufEntry*, int>> cands;
  for (const auto& e : entries) {
    if (e.role != GgufRole::DFlashDrafter || e.path == main_e.path) continue;
    int aff = 0;
    if (is_companion_compatible(e, main_e, mixed_dir, &aff)) {
      cands.emplace_back(&e, aff);
    }
  }
  if (cands.empty()) return nullptr;
  if (cands.size() == 1) return cands[0].first;

  const uint64_t kv_floor = 1536ull << 20;
  auto score_drafter = [&](const std::pair<const ScannedGgufEntry*, int>& p) -> int {
    const ScannedGgufEntry* e = p.first;
    const std::string low = to_lower_ascii(e->base_name);
    const bool is_nvfp4 = (low.find("nvfp4") != std::string::npos);
    const bool fits = (avail_vram_bytes == 0) || (main_e.total_bytes + e->total_bytes + kv_floor <= avail_vram_bytes);
    const int fit_score = fits ? (is_nvfp4 ? 100 : 80) : (is_nvfp4 ? 10 : 30);
    return p.second * 4 + fit_score;
  };
  std::sort(cands.begin(), cands.end(), [&](const auto& a, const auto& b) {
    const int sa = score_drafter(a);
    const int sb = score_drafter(b);
    if (sa != sb) return sa > sb;
    return a.first->total_bytes < b.first->total_bytes;
  });
  return cands[0].first;
}

const ScannedGgufEntry* pick_best_vision(const std::vector<ScannedGgufEntry>& entries,
                                         const ScannedGgufEntry& main_e) {
  const bool mixed_dir = dir_has_mixed_main_models(entries);
  const ScannedGgufEntry* best = nullptr;
  int best_aff = -1;
  for (const auto& e : entries) {
    if (e.role != GgufRole::VisionMmproj || e.path == main_e.path) continue;
    int aff = 0;
    if (!is_companion_compatible(e, main_e, mixed_dir, &aff)) continue;
    if (!best || aff > best_aff) {
      best = &e;
      best_aff = aff;
      continue;
    }
    if (aff == best_aff) {
      const std::string lb = to_lower_ascii(best->base_name);
      const std::string lc = to_lower_ascii(e.base_name);
      if (lc.find("f16") != std::string::npos && lb.find("f16") == std::string::npos) {
        best = &e;
      }
    }
  }
  return best;
}

const ScannedGgufEntry* pick_best_main_model(const std::vector<ScannedGgufEntry>& entries,
                                             uint64_t avail_vram_bytes,
                                             std::string_view preferred_filter) {
  std::vector<const ScannedGgufEntry*> mains;
  for (const auto& e : entries) {
    if (e.role == GgufRole::MainModel) mains.push_back(&e);
  }
  if (mains.empty()) return nullptr;

  if (!preferred_filter.empty()) {
    const SplitNameInfo fsi = parse_split_gguf_name(std::string(preferred_filter));
    std::vector<const ScannedGgufEntry*> matched;
    if (fsi.is_split) {
      // Explicit split filename filter (`m-Q4-00001-of-00002.gguf`): match EXACT `(base_stem, shard_total)`
      // so it can NEVER accidentally match a larger unrelated model like `m-Q4_K_M.gguf`!
      const std::string stem_low = to_lower_ascii(fsi.base_stem);
      for (const auto* e : mains) {
        if (e->is_split && to_lower_ascii(e->base_name) == stem_low && e->num_shards == fsi.shard_total) {
          matched.push_back(e);
        }
      }
    } else {
      const std::string fl = to_lower_ascii(preferred_filter);
      // Prefer exact filename / base_name match before substring fallback:
      for (const auto* e : mains) {
        const std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(e->path.filename()));
        if (to_lower_ascii(e->base_name) == fl || fn_low == fl) {
          matched.push_back(e);
        }
      }
      if (matched.empty()) {
        for (const auto* e : mains) {
          const std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(e->path.filename()));
          if (to_lower_ascii(e->base_name).find(fl) != std::string::npos || fn_low.find(fl) != std::string::npos) {
            matched.push_back(e);
          }
        }
      }
    }
    if (matched.empty()) {
      return nullptr;  // Never silently pick an unrelated MainModel when user gave an explicit :filter!
    }
    mains = std::move(matched);
  }
  if (mains.size() == 1) return mains[0];

  if (avail_vram_bytes > 0) {
    const uint64_t headroom = 2048ull << 20;
    const ScannedGgufEntry* best_fit = nullptr;
    const ScannedGgufEntry* smallest = mains[0];
    for (const auto* e : mains) {
      if (e->total_bytes < smallest->total_bytes) smallest = e;
      if (e->total_bytes + headroom <= avail_vram_bytes) {
        if (!best_fit || e->total_bytes > best_fit->total_bytes) best_fit = e;
      }
    }
    return best_fit ? best_fit : smallest;
  }

  std::sort(mains.begin(), mains.end(), [](const ScannedGgufEntry* a, const ScannedGgufEntry* b) {
    return a->total_bytes > b->total_bytes;
  });
  return mains[0];
}

size_t levenshtein_distance(std::string_view a, std::string_view b) {
  const size_t n = a.size(), m = b.size();
  std::vector<size_t> prev(m + 1), cur(m + 1);
  for (size_t j = 0; j <= m; ++j) prev[j] = j;
  for (size_t i = 1; i <= n; ++i) {
    cur[0] = i;
    for (size_t j = 1; j <= m; ++j) {
      const size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
    }
    std::swap(prev, cur);
  }
  return prev[m];
}

fs::path strip_trailing_separators(const fs::path& p) {
  // Strip ONLY trailing empty filename components from trailing `/` or `\` while preserving
  // filesystem roots (`/` or `C:\`) — NEVER collapses `..` lexically before OS symlink resolution!
  fs::path out = p;
  while (!out.has_filename() && out.has_parent_path() && out.parent_path() != out) {
    out = out.parent_path();
  }
  return out;
}

fs::path resolve_existing_dir_canonical(const fs::path& raw, bool fail_on_error, std::string_view op_label) {
  std::error_code ec;
  if (!fs::is_directory(raw, ec)) return {};
  const fs::path canon = fs::canonical(raw, ec);
  if (ec || canon.empty()) {
    if (fail_on_error) {
      vx::fail("{}: cannot resolve canonical directory '{}': {}",
               op_label, vx::platform::path_to_utf8(raw), ec.message());
    }
    return strip_trailing_separators(raw);
  }
  return strip_trailing_separators(canon);
}

std::string dir_label_for_model_id(const fs::path& dir) {
  const fs::path clean = strip_trailing_separators(dir);
  const std::string fn = vx::platform::path_to_utf8(clean.filename());
  if (fn.empty() || fn == "." || fn == "..") return {};
  return fn;
}

bool is_direct_child_of_canonical_root(const fs::path& child, const fs::path& canon_root) {
  const fs::path c = strip_trailing_separators(child);
  const fs::path r = strip_trailing_separators(canon_root);
  if (c.empty() || r.empty()) return false;
  std::error_code ec;
  if (fs::equivalent(c, r, ec) && !ec) return false;
  if (!c.has_parent_path()) return false;
  ec.clear();
  if (fs::equivalent(c.parent_path(), r, ec) && !ec) return true;
  return c.parent_path() == r;
}

}  // namespace

std::filesystem::path default_bxd_cache_dir() {
  if (const std::string env = getenv_str("BXD_CACHE_DIR"); !env.empty()) {
    return vx::platform::utf8_path(env);
  }
#if defined(_WIN32)
  if (const std::string la = getenv_str("LOCALAPPDATA"); !la.empty()) {
    return vx::platform::utf8_path(la) / "bxd" / "models";
  }
  if (const std::string up = getenv_str("USERPROFILE"); !up.empty()) {
    return vx::platform::utf8_path(up) / ".cache" / "bxd" / "models";
  }
  return fs::temp_directory_path() / "bxd" / "models";
#else
  if (const std::string xdg = getenv_str("XDG_CACHE_HOME"); !xdg.empty()) {
    return vx::platform::utf8_path(xdg) / "bxd" / "models";
  }
  if (const std::string home = getenv_str("HOME"); !home.empty()) {
    return vx::platform::utf8_path(home) / ".cache" / "bxd" / "models";
  }
  return fs::temp_directory_path() / "bxd" / "models";
#endif
}

HfRepoSpec parse_hf_spec(std::string_view raw, bool allow_bare) {
  HfRepoSpec out{};
  std::string s = trim_ws(raw);
  if (s.empty()) return out;

  bool explicit_hf = false;
  if (s.starts_with("hf://")) {
    s = s.substr(5);
    explicit_hf = true;
  } else if (s.starts_with("hf:")) {
    s = s.substr(3);
    explicit_hf = true;
  } else if (s.starts_with("https://huggingface.co/")) {
    s = s.substr(std::strlen("https://huggingface.co/"));
    explicit_hf = true;
  } else if (s.starts_with("http://huggingface.co/")) {
    s = s.substr(std::strlen("http://huggingface.co/"));
    explicit_hf = true;
  }

  if (!explicit_hf && !allow_bare) return out;
  if (!explicit_hf) {
    // Reject local paths (drive letters, leading dot/slash, backslashes, .gguf suffix, or existing local paths).
    if (s.find('\\') != std::string::npos || s.starts_with(".") || s.starts_with("/") ||
        to_lower_ascii(s).ends_with(".gguf")) {
      return out;
    }
    std::error_code ec;
    if (fs::exists(vx::platform::utf8_path(s), ec)) return out;
  }

  // Strip trailing slash / query / `/tree/main` if pasted from browser URL.
  while (!s.empty() && s.back() == '/') s.pop_back();
  if (const size_t q = s.find('?'); q != std::string::npos) s.resize(q);
  if (const size_t t = s.find("/tree/"); t != std::string::npos) s.resize(t);

  std::string filter;
  if (const size_t colon = s.find(':'); colon != std::string::npos) {
    filter = s.substr(colon + 1);
    s.resize(colon);
  }
  const size_t slash = s.find('/');
  if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) {
    return out;
  }
  const std::string org = s.substr(0, slash);
  const std::string repo = s.substr(slash + 1);
  if (!is_safe_hf_component(org) || !is_safe_hf_component(repo)) return out;
  if (!filter.empty() && !is_safe_remote_filename(filter)) return out;

  out.valid = true;
  out.org = org;
  out.repo = repo;
  out.filter = filter;
  return out;
}

GgufRole classify_gguf_role(const std::filesystem::path& path,
                            std::string* out_arch,
                            std::string* out_quant_hint) {
  std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(path.filename()));
  if (fn_low.ends_with(".bxd_dl")) fn_low.resize(fn_low.size() - 7);
  if (out_quant_hint) *out_quant_hint = infer_quant_hint_from_name(fn_low);

  // Peek lightweight GGUF header metadata (read-only mmap; touches header only).
  try {
    const auto sh = vx::gguf::read_shard(path, 0);
    auto find_kv = [&](std::string_view k) -> const vx::gguf::Value* {
      for (const auto& [kk, vv] : sh.kv) {
        if (kk == k) return &vv;
      }
      return nullptr;
    };
    std::string arch;
    if (const auto* av = find_kv("general.architecture"); av && av->type == vx::gguf::ValueType::STRING) {
      arch = av->s;
    }
    if (out_arch) *out_arch = arch;
    const std::string arch_low = to_lower_ascii(arch);

    if (const auto* gt = find_kv("general.type"); gt && gt->type == vx::gguf::ValueType::STRING) {
      if (to_lower_ascii(gt->s) == "adapter") return GgufRole::LoraAdapter;
    }
    if (find_kv("adapter.type") != nullptr || find_kv("adapter.lora.alpha") != nullptr) {
      return GgufRole::LoraAdapter;
    }
    if (arch_low == "clip" || arch_low.find("vision") != std::string::npos ||
        find_kv("clip.has_vision_encoder") != nullptr || find_kv("vision.block_count") != nullptr ||
        find_kv("clip.vision.block_count") != nullptr || find_kv("gemma4.vision.block_count") != nullptr ||
        find_kv("muse.vision.block_count") != nullptr) {
      return GgufRole::VisionMmproj;
    }
    if (arch_low.find("dflash") != std::string::npos ||
        find_kv("dflash.block_count") != nullptr || find_kv("dflash.target_layer_ids") != nullptr ||
        find_kv("dflash.target_layers") != nullptr || find_kv("dflash.mask_token_id") != nullptr) {
      return GgufRole::DFlashDrafter;
    }
    // Check if the GGUF header declares a full LLM architecture (`<arch>.block_count` or `tokenizer.ggml.tokens`)
    // without DFlash/Vision/Adapter markers -> definitively a MainModel (even if filename contains `-win16g-dflash`!).
    if (!arch.empty()) {
      const std::string blk_key = arch + ".block_count";
      if (find_kv(blk_key) != nullptr || find_kv("tokenizer.ggml.tokens") != nullptr) {
        // Vision towers sometimes embed base arch name in `general.architecture` without `vision.block_count`;
        // distinguish by checking whether `mmproj` / `vision` appears in filename and no `tokenizer.ggml.tokens`.
        if (find_kv("tokenizer.ggml.tokens") == nullptr &&
            (fn_low.find("mmproj") != std::string::npos || fn_low.find("vision") != std::string::npos)) {
          return GgufRole::VisionMmproj;
        }
        return GgufRole::MainModel;
      }
    }
    if (find_kv("tokenizer.ggml.tokens") != nullptr) {
      return GgufRole::MainModel;
    }
  } catch (const std::exception&) {
    // Fallback purely to filename heuristics if file isn't readable yet (e.g., synthetic test path).
  }

  if (fn_low.find("lora") != std::string::npos) return GgufRole::LoraAdapter;
  if (fn_low.find("mmproj") != std::string::npos || fn_low.find("vision") != std::string::npos) {
    return GgufRole::VisionMmproj;
  }
  const bool is_main_dflash_preset =
      (fn_low.find("win16g-dflash") != std::string::npos || fn_low.find("win12g-dflash") != std::string::npos ||
       fn_low.find("win16g_dflash") != std::string::npos || fn_low.find("win12g_dflash") != std::string::npos);
  if (!is_main_dflash_preset &&
      (fn_low.find("dflash") != std::string::npos || fn_low.find("drafter") != std::string::npos)) {
    return GgufRole::DFlashDrafter;
  }
  if (fn_low.ends_with(".gguf")) return GgufRole::MainModel;
  return GgufRole::Unknown;
}

DiscoveredBundle discover_model_bundle(const std::filesystem::path& path_or_dir,
                                       uint64_t avail_vram_bytes,
                                       std::string_view preferred_filter,
                                       bool auto_drafter,
                                       bool auto_vision) {
  std::error_code ec;
  if (!fs::exists(path_or_dir, ec)) {
    vx::fail("Model path '{}' does not exist", vx::platform::path_to_utf8(path_or_dir));
  }

  DiscoveredBundle b{};
  if (fs::is_regular_file(path_or_dir, ec)) {
    const fs::path parent = path_or_dir.has_parent_path() ? path_or_dir.parent_path() : fs::path(".");
    const auto siblings = scan_gguf_entries_in_dir(parent);
    const std::string fn = vx::platform::path_to_utf8(path_or_dir.filename());
    const SplitNameInfo si = parse_split_gguf_name(fn);
    b.main_path = path_or_dir;
    b.id = si.is_split ? si.base_stem : vx::platform::path_to_utf8(path_or_dir.stem());
    b.display_name = b.id;
    b.source_dir = vx::platform::path_to_utf8(parent);
    b.main_bytes = fs::file_size(path_or_dir, ec);
    b.num_shards = si.is_split ? si.shard_total : 1;
    (void)classify_gguf_role(path_or_dir, &b.family, &b.quant_hint);
    ScannedGgufEntry self_entry{};
    self_entry.path = path_or_dir;
    self_entry.base_name = b.id;
    self_entry.role = GgufRole::MainModel;
    self_entry.arch = b.family;
    self_entry.quant_hint = b.quant_hint;
    self_entry.total_bytes = b.main_bytes;
    self_entry.num_shards = b.num_shards;
    populate_gguf_compat_metadata(self_entry);
    for (const auto& s : siblings) {
      if (s.base_name == b.id && s.role == GgufRole::MainModel) {
        b.main_bytes = s.total_bytes;
        b.num_shards = s.num_shards;
        self_entry = s;
        break;
      }
    }
    if (auto_drafter) {
      if (const auto* df = pick_best_drafter(siblings, self_entry, avail_vram_bytes)) {
        b.drafter_path = df->path;
        b.drafter_bytes = df->total_bytes;
      }
    }
    if (auto_vision) {
      if (const auto* vis = pick_best_vision(siblings, self_entry)) {
        b.mmproj_path = vis->path;
        b.mmproj_bytes = vis->total_bytes;
      }
    }
    return b;
  }

  if (fs::is_directory(path_or_dir, ec)) {
    auto entries = scan_gguf_entries_in_dir(path_or_dir);
    if (entries.empty()) {
      // Check 1 level deeper if the user pointed at a parent folder containing a single model folder.
      for (const auto& sub : fs::directory_iterator(path_or_dir, ec)) {
        if (sub.is_directory(ec)) {
          auto sub_entries = scan_gguf_entries_in_dir(sub.path());
          entries.insert(entries.end(), sub_entries.begin(), sub_entries.end());
        }
      }
    }
    const auto* main_ent = pick_best_main_model(entries, avail_vram_bytes, preferred_filter);
    if (!main_ent) {
      if (!preferred_filter.empty()) {
        std::string avail;
        for (const auto& e : entries) {
          if (e.role != GgufRole::MainModel) continue;
          if (!avail.empty()) avail += ", ";
          avail += e.base_name;
        }
        vx::fail("No main GGUF model matching ':{}' in '{}' (available: {})",
                 preferred_filter, vx::platform::path_to_utf8(path_or_dir),
                 avail.empty() ? "none" : avail);
      }
      vx::fail("No runnable main GGUF model found inside directory '{}'",
               vx::platform::path_to_utf8(path_or_dir));
    }
    b.main_path = main_ent->path;
    b.id = main_ent->base_name;
    b.display_name = main_ent->base_name;
    b.main_bytes = main_ent->total_bytes;
    b.num_shards = main_ent->num_shards;
    b.family = main_ent->arch;
    b.quant_hint = main_ent->quant_hint;
    b.source_dir = vx::platform::path_to_utf8(main_ent->path.parent_path());

    // Search companions within the chosen main model's exact directory so sibling models don't cross-wire!
    const auto same_dir = scan_gguf_entries_in_dir(main_ent->path.parent_path());
    if (auto_drafter) {
      if (const auto* df = pick_best_drafter(same_dir, *main_ent, avail_vram_bytes)) {
        b.drafter_path = df->path;
        b.drafter_bytes = df->total_bytes;
      }
    }
    if (auto_vision) {
      if (const auto* vis = pick_best_vision(same_dir, *main_ent)) {
        b.mmproj_path = vis->path;
        b.mmproj_bytes = vis->total_bytes;
      }
    }
    return b;
  }

  vx::fail("Model path '{}' is neither a regular file nor a directory",
           vx::platform::path_to_utf8(path_or_dir));
}

std::vector<DiscoveredBundle> discover_all_models_in_dirs(const std::vector<std::filesystem::path>& dirs,
                                                          uint64_t avail_vram_bytes) {
  std::vector<DiscoveredBundle> result;
  std::set<std::string> seen_main_paths;
  std::set<std::string> used_ids;
  std::error_code ec;

  auto collect_dir = [&](const fs::path& raw_d, bool is_root_dir) {
    const fs::path d = strip_trailing_separators(raw_d);
    const auto entries = scan_gguf_entries_in_dir(d);
    // Every model's intrinsic ID is its own primary filename stem (`e.path.stem()`):
    // - single file `m.gguf` -> `m`
    // - split group `m-00001-of-00002.gguf` -> `m-00001-of-00002` (NEVER shifts to `m` when siblings are deleted!)
    // On case-sensitive Linux filesystems where `m.GGUF` and `m.gguf` share the exact same stem in one dir:
    // - in cache root: BOTH receive their full `e.path.filename()` (`m.GGUF`, `m.gguf`)
    // - in child subdirs: BOTH receive `<dir>/<filename>` from the start (`org__repo/m.GGUF`, `org__repo/m.gguf`)
    //   so adding a new file to root can NEVER steal a subdirectory model's existing ID!
    std::unordered_map<std::string, int> single_stem_counts;
    for (const auto& e : entries) {
      if (e.role == GgufRole::MainModel && !e.is_split) {
        single_stem_counts[vx::platform::path_to_utf8(e.path.stem())]++;
      }
    }
    const std::string parent_name = dir_label_for_model_id(d);
    for (const auto& e : entries) {
      if (e.role != GgufRole::MainModel) continue;
      const fs::path canon = fs::weakly_canonical(e.path, ec);
      const std::string key = vx::platform::path_to_utf8(ec ? e.path : canon);
      if (!seen_main_paths.insert(key).second) continue;

      DiscoveredBundle b{};
      b.main_path = e.path;
      b.main_bytes = e.total_bytes;
      b.num_shards = e.num_shards;
      b.family = e.arch;
      b.quant_hint = e.quant_hint;
      b.source_dir = vx::platform::path_to_utf8(d);
      b.display_name = e.base_name;

      const std::string raw_stem = vx::platform::path_to_utf8(e.path.stem());
      const std::string raw_filename = vx::platform::path_to_utf8(e.path.filename());
      const bool dup_ext_single = (!e.is_split && single_stem_counts[raw_stem] > 1);
      std::string intrinsic_name = raw_stem;
      if (dup_ext_single) {
        intrinsic_name = (!is_root_dir && !parent_name.empty()) ? (parent_name + "/" + raw_filename) : raw_filename;
      }

      std::string id = intrinsic_name;
      if (!used_ids.insert(id).second) {
        int suffix = 2;
        if (!parent_name.empty() && intrinsic_name.find('/') == std::string::npos) {
          id = parent_name + "/" + intrinsic_name;
        } else {
          id = intrinsic_name + "-" + std::to_string(suffix++);
        }
        while (!used_ids.insert(id).second) {
          id = intrinsic_name + "-" + std::to_string(suffix++);
        }
      }
      if (!e.is_split) {
        // Always reserve this single file's full filename (root: `m.gguf`, subdir: `<dir>/m.gguf`) so that
        // deleting a same-dir case-ext sibling never lets another directory steal its prior ID!
        if (is_root_dir) {
          used_ids.insert(raw_filename);
        } else if (!parent_name.empty()) {
          used_ids.insert(parent_name + "/" + raw_filename);
        }
        if (dup_ext_single) {
          used_ids.insert(raw_stem);
        }
      }
      b.id = id;

      if (const auto* df = pick_best_drafter(entries, e, avail_vram_bytes)) {
        b.drafter_path = df->path;
        b.drafter_bytes = df->total_bytes;
      }
      if (const auto* vis = pick_best_vision(entries, e)) {
        b.mmproj_path = vis->path;
        b.mmproj_bytes = vis->total_bytes;
      }
      result.push_back(std::move(b));
    }
  };

  for (const auto& root_raw : dirs) {
    const fs::path root = resolve_existing_dir_canonical(root_raw, /*fail_on_error=*/false, "bxd list");
    if (root.empty()) continue;
    collect_dir(root, /*is_root_dir=*/true);
    std::vector<fs::path> subdirs;
    for (const auto& ent : fs::directory_iterator(root, ec)) {
      if (ent.is_directory(ec)) subdirs.push_back(root / ent.path().filename());
    }
    std::sort(subdirs.begin(), subdirs.end());
    for (const auto& sd : subdirs) collect_dir(sd, /*is_root_dir=*/false);
  }
  return result;
}

std::string sha256_file_hex(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) vx::fail("sha256: cannot open '{}'", vx::platform::path_to_utf8(path));
  Sha256Ctx ctx;
  std::vector<uint8_t> buf(1u << 20);
  while (in) {
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const auto got = in.gcount();
    if (got > 0) ctx.update(buf.data(), static_cast<size_t>(got));
  }
  return ctx.finish_hex();
}

namespace {

class RepoPullLock {
 public:
  explicit RepoPullLock(const fs::path& repo_dir) {
    const fs::path lock_path = repo_dir / ".bxd_pull.lock";
#if defined(_WIN32)
    h_ = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                     FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                     FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_ == INVALID_HANDLE_VALUE) {
      vx::fail("bxd pull: failed opening repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
    OVERLAPPED ov{};
    if (!LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov)) {
      CloseHandle(h_);
      h_ = INVALID_HANDLE_VALUE;
      vx::fail("bxd pull: failed acquiring repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
#else
    fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (fd_ < 0) {
      vx::fail("bxd pull: failed opening repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
    while (::flock(fd_, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      ::close(fd_);
      fd_ = -1;
      vx::fail("bxd pull: failed acquiring repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
#endif
  }

  ~RepoPullLock() {
#if defined(_WIN32)
    if (h_ != INVALID_HANDLE_VALUE) {
      OVERLAPPED ov{};
      (void)UnlockFileEx(h_, 0, MAXDWORD, MAXDWORD, &ov);
      CloseHandle(h_);
    }
#else
    if (fd_ >= 0) {
      (void)::flock(fd_, LOCK_UN);
      ::close(fd_);
    }
#endif
  }

  RepoPullLock(const RepoPullLock&) = delete;
  RepoPullLock& operator=(const RepoPullLock&) = delete;

 private:
#if defined(_WIN32)
  HANDLE h_ = INVALID_HANDLE_VALUE;
#else
  int fd_ = -1;
#endif
};

bool replace_file_no_predelete(const fs::path& src, const fs::path& dst, std::string& err_msg) {
#if defined(_WIN32)
  if (MoveFileExW(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
    return true;
  }
  err_msg = "MoveFileExW error " + std::to_string(GetLastError());
  return false;
#else
  if (::rename(src.c_str(), dst.c_str()) == 0) return true;
  err_msg = std::strerror(errno);
  return false;
#endif
}

}  // namespace

void commit_staged_files_atomic(const std::vector<std::pair<fs::path, fs::path>>& swaps,
                                const std::vector<fs::path>& removals) {
  if (swaps.empty() && removals.empty()) return;
  std::error_code ec;
  auto dedup_path_key = [](const fs::path& p) {
    std::error_code kec;
    if (p.has_parent_path()) {
      const fs::path cp = fs::canonical(p.parent_path(), kec);
      if (!kec && !cp.empty()) return vx::platform::path_to_utf8(cp / p.filename());
    }
    return vx::platform::path_to_utf8(p);
  };
  std::set<std::string> swap_dst_keys;
  for (const auto& [tmp_p, dst_p] : swaps) {
    if (!fs::is_regular_file(tmp_p, ec)) {
      vx::fail("bxd pull: staged file '{}' missing before atomic commit", vx::platform::path_to_utf8(tmp_p));
    }
    swap_dst_keys.insert(dedup_path_key(dst_p));
  }

  std::vector<fs::path> dedup_removals;
  std::set<std::string> seen_rem_keys;
  for (const auto& rem_p : removals) {
    const std::string rk = dedup_path_key(rem_p);
    if (swap_dst_keys.count(rk) > 0 || !seen_rem_keys.insert(rk).second) continue;
    dedup_removals.push_back(rem_p);
  }

  // Single-file fast path: OS-native atomic replace with zero pre-delete window (only when no removals are bundled).
  if (swaps.size() == 1 && dedup_removals.empty()) {
    std::string err;
    if (!replace_file_no_predelete(swaps[0].first, swaps[0].second, err)) {
      vx::fail("bxd pull: failed committing '{}' -> '{}': {}",
               vx::platform::path_to_utf8(swaps[0].first), vx::platform::path_to_utf8(swaps[0].second), err);
    }
    return;
  }

  // Multi-file transactional commit: move every existing target (and every invalidated sidecar in `removals`)
  // to a sibling `.bxd_bak` backup first, move every staged file into place, and roll back 100% of both
  // backups & moved files if ANY step fails!
  std::vector<std::pair<fs::path, fs::path>> backups;   // {dst, bak}
  std::vector<std::pair<fs::path, fs::path>> committed; // {tmp, dst}

  auto rollback_all = [&]() {
    std::string ign;
    for (auto it = committed.rbegin(); it != committed.rend(); ++it) {
      (void)replace_file_no_predelete(it->second, it->first, ign);
    }
    for (auto it = backups.rbegin(); it != backups.rend(); ++it) {
      (void)replace_file_no_predelete(it->second, it->first, ign);
    }
  };

  auto backup_if_exists = [&](const fs::path& dst_p) {
    if (fs::exists(dst_p, ec)) {
      fs::path bak_p = dst_p;
      bak_p += ".bxd_bak";
      std::string err;
      if (!replace_file_no_predelete(dst_p, bak_p, err)) {
        rollback_all();
        vx::fail("bxd pull: failed backing up '{}' before multi-file commit: {}",
                 vx::platform::path_to_utf8(dst_p), err);
      }
      backups.emplace_back(dst_p, bak_p);
    }
  };

  for (const auto& [tmp_p, dst_p] : swaps) {
    (void)tmp_p;
    backup_if_exists(dst_p);
  }
  for (const auto& rem_p : dedup_removals) {
    backup_if_exists(rem_p);
  }

  for (const auto& [tmp_p, dst_p] : swaps) {
    std::string err;
    if (!replace_file_no_predelete(tmp_p, dst_p, err)) {
      rollback_all();
      vx::fail("bxd pull: failed committing '{}' -> '{}' (rolled back previous cached files): {}",
               vx::platform::path_to_utf8(tmp_p), vx::platform::path_to_utf8(dst_p), err);
    }
    committed.emplace_back(tmp_p, dst_p);
  }

  for (const auto& [dst_p, bak_p] : backups) {
    (void)dst_p;
    fs::remove(bak_p, ec);
  }
}

std::vector<std::string> expand_and_validate_split_selection(
    const std::vector<std::string>& all_repo_files,
    const std::vector<std::string>& initial_selected) {
  std::set<std::pair<std::string, int>> wanted_groups;
  std::set<std::string> result_set(initial_selected.begin(), initial_selected.end());
  for (const auto& fn : initial_selected) {
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split) wanted_groups.insert({si.base_stem, si.shard_total});
  }
  if (!wanted_groups.empty()) {
    std::map<std::pair<std::string, int>, std::set<int>> groups;
    for (const auto& fn : all_repo_files) {
      const SplitNameInfo si = parse_split_gguf_name(fn);
      const std::pair<std::string, int> gk{si.base_stem, si.shard_total};
      if (!si.is_split || wanted_groups.count(gk) == 0) continue;
      result_set.insert(fn);
      groups[gk].insert(si.shard_no);
    }
    for (const auto& gk : wanted_groups) {
      const auto& [stem, shard_total] = gk;
      const auto it = groups.find(gk);
      if (it == groups.end() || shard_total <= 0) {
        vx::fail("bxd pull: split GGUF group '{}' ({} shards) has no valid shards", stem, shard_total);
      }
      for (int s = 1; s <= shard_total; ++s) {
        if (it->second.count(s) == 0) {
          vx::fail("bxd pull: split GGUF '{}' is incomplete in repository (missing shard {:05d}-of-{:05d})",
                   stem, s, shard_total);
        }
      }
    }
  }
  std::vector<std::string> out;
  out.reserve(result_set.size());
  for (const auto& fn : all_repo_files) {
    if (result_set.count(fn) > 0) out.push_back(fn);
  }
  return out;
}

namespace {

bool is_hex_str_of_len(std::string_view s, size_t expected_len) {
  if (s.size() != expected_len) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
  }
  return true;
}

DiscoveredBundle discover_model_bundle_from_paths(const fs::path& dir,
                                                  const std::vector<fs::path>& verified_paths,
                                                  std::string_view preferred_filter) {
  // Build candidates directly from the exact verified file paths (never re-enumerating unrelated stale shards
  // and avoiding Windows case-preserving directory enumeration vs remote case mismatches!).
  const auto entries = scan_gguf_entries_from_paths(verified_paths);
  const ScannedGgufEntry* main_e = pick_best_main_model(entries, 0, preferred_filter);
  if (!main_e) {
    if (!preferred_filter.empty()) {
      vx::fail("No runnable MainModel GGUF matching ':{}' found in '{}'",
               preferred_filter, vx::platform::path_to_utf8(dir));
    }
    vx::fail("No runnable MainModel GGUF found in '{}'", vx::platform::path_to_utf8(dir));
  }
  const ScannedGgufEntry* dr = pick_best_drafter(entries, *main_e, 0);
  const ScannedGgufEntry* vi = pick_best_vision(entries, *main_e);

  DiscoveredBundle b;
  b.id = main_e->base_name;
  b.display_name = main_e->base_name;
  b.main_path = main_e->path;
  b.main_bytes = main_e->total_bytes;
  b.num_shards = main_e->num_shards;
  b.family = main_e->arch;
  b.quant_hint = main_e->quant_hint;
  b.source_dir = vx::platform::path_to_utf8(dir);
  if (dr) { b.drafter_path = dr->path; b.drafter_bytes = dr->total_bytes; }
  if (vi) { b.mmproj_path = vi->path; b.mmproj_bytes = vi->total_bytes; }
  return b;
}

}  // namespace

std::string resolve_verified_expected_sha(std::string_view sha256sums_hex,
                                          std::string_view lfs_oid_hex,
                                          bool verify_enabled,
                                          std::string_view filename) {
  if (!verify_enabled) return {};
  const std::string s_hex = is_hex_str_of_len(sha256sums_hex, 64) ? to_lower_ascii(sha256sums_hex) : std::string();
  const std::string l_hex = is_hex_str_of_len(lfs_oid_hex, 64) ? to_lower_ascii(lfs_oid_hex) : std::string();
  if (!s_hex.empty() && !l_hex.empty() && s_hex != l_hex) {
    vx::fail("bxd pull: checksum conflict for '{}' (SHA256SUMS.txt={} != HuggingFace LFS OID={}); refusing mixed revision",
             filename, s_hex, l_hex);
  }
  return !s_hex.empty() ? s_hex : l_hex;
}

void require_verifiable_pull_identity(std::string_view expected_sha_hex,
                                      std::string_view provenance_token,
                                      std::string_view filename) {
  if (!is_hex_str_of_len(expected_sha_hex, 64) && trim_ws(provenance_token).empty()) {
    vx::fail("bxd pull: refusing to install '{}' without a verifiable 64-hex SHA-256 checksum or immutable HuggingFace commit revision",
             filename);
  }
}

DiscoveredBundle pull_hf_model(const HfRepoSpec& spec, const PullOptions& opts) {
  if (!spec.valid) vx::fail("pull_hf_model: invalid HuggingFace repo spec");
  const fs::path cache_root = opts.cache_dir.empty() ? default_bxd_cache_dir() : opts.cache_dir;
  const fs::path repo_dir = cache_root / vx::platform::utf8_path(spec.cache_slug());
  std::error_code ec;

  // Defer directory creation and write-lock acquisition until cache mutation is actually needed so
  // read-only mounted caches work cleanly for both offline fallback and already-complete online pulls!
  std::string token = opts.hf_token;
  if (token.empty()) token = getenv_str("HF_TOKEN");
  if (token.empty()) token = getenv_str("HUGGING_FACE_HUB_TOKEN");
  const std::string auth_cfg = build_curl_auth_stdin(token);

  auto run_hf_get = [&](const std::string& url, std::string& out_body) -> int {
    std::vector<std::string> args = {"-fsSL", "--retry", "3", "--connect-timeout", "15", "-A", "BlackwellXceed-Dense/0.4"};
    if (!auth_cfg.empty()) {
      args.push_back("-K");
      args.push_back("-");
    }
    args.push_back(url);
    out_body.clear();
    return run_curl_process(args, auth_cfg, &out_body, /*inherit_stderr=*/false);
  };

  // Pin an immutable Git commit SHA (`revision`) before listing or fetching ANY shard so all shards of a
  // split model come from the EXACT same immutable revision and cannot mix across concurrent upstream pushes!
  std::string pinned_rev = "main";
  bool has_immutable_rev = false;
  {
    const std::string meta_url = "https://huggingface.co/api/models/" + spec.repo_id();
    std::string meta_json;
    const int mrc = run_hf_get(meta_url, meta_json);
    if (mrc == 0 && !meta_json.empty()) {
      try {
        const auto mobj = axd::server::JsonValue::parse(meta_json);
        if (mobj.is_object()) {
          if (const auto* sv = mobj.find("sha"); sv && sv->is_string() && is_hex_str_of_len(sv->str, 40)) {
            pinned_rev = to_lower_ascii(sv->str);
            has_immutable_rev = true;
          }
        }
      } catch (const std::exception&) {
      }
    }
  }

  const std::string api_url = "https://huggingface.co/api/models/" + spec.repo_id() + "/tree/" + pinned_rev;
  std::string api_json;
  const int rc = run_hf_get(api_url, api_json);
  if (rc != 0 || api_json.empty()) {
    // Read-only safe offline fallback: if repo is already cached locally with complete shards, serve without writing!
    if (fs::is_directory(repo_dir, ec)) {
      const auto existing = scan_gguf_entries_in_dir(repo_dir);
      if (!existing.empty()) {
        if (!opts.quiet) {
          std::fprintf(stderr, "[HUB] Offline fallback: using cached bundle in '%s'\n",
                       vx::platform::path_to_utf8(repo_dir).c_str());
        }
        return discover_model_bundle(repo_dir, 0, spec.filter);
      }
    }
    vx::fail("bxd pull: failed querying HuggingFace API '{}' (curl rc={}). Set HF_TOKEN for gated repos or check network.",
             api_url, rc);
  }

  const auto tree = axd::server::JsonValue::parse(api_json);
  if (!tree.is_array()) {
    vx::fail("bxd pull: unexpected response from HuggingFace API '{}'", api_url);
  }

  struct RemoteFile {
    std::string rpath;
    std::string local_name;
    uint64_t size = 0;
    std::string lfs_sha256;  // Exact 64-hex SHA-256 from HF Git LFS `lfs.oid` (available even without SHA256SUMS.txt!)
    std::string git_oid;     // Fallback 40/64-hex object OID from HF tree API
  };
  std::vector<RemoteFile> gguf_files;
  bool has_sha_file = false;
  RemoteFile sha_file{};

  for (const auto& item : tree.arr) {
    if (!item.is_object()) continue;
    const auto* tp = item.find("type");
    if (!tp || tp->as_string() != "file") continue;
    const auto* pp = item.find("path");
    if (!pp || !pp->is_string()) continue;
    const std::string rp = pp->str;
    if (!is_safe_remote_filename(rp) || rp.find('/') != std::string::npos) continue;

    uint64_t sz = 0;
    std::string lfs_sha;
    std::string git_oid;
    if (const auto* ov = item.find("oid"); ov && ov->is_string()) {
      git_oid = to_lower_ascii(ov->str);
    }
    if (const auto* lfs = item.find("lfs"); lfs && lfs->is_object()) {
      if (const auto* lsz = lfs->find("size"); lsz && lsz->is_number()) {
        sz = static_cast<uint64_t>(std::max<int64_t>(0, lsz->as_int64()));
      }
      if (const auto* loid = lfs->find("oid"); loid && loid->is_string() && is_hex_str_of_len(loid->str, 64)) {
        lfs_sha = to_lower_ascii(loid->str);
      }
    }
    if (sz == 0) {
      if (const auto* s = item.find("size"); s && s->is_number()) sz = static_cast<uint64_t>(std::max<int64_t>(0, s->as_int64()));
    }

    const std::string low = to_lower_ascii(rp);
    if (low == "sha256sums.txt") {
      has_sha_file = true;
      sha_file = {rp, rp, sz, lfs_sha, git_oid};
    } else if (low.ends_with(".gguf")) {
      gguf_files.push_back({rp, rp, sz, lfs_sha, git_oid});
    }
  }

  if (gguf_files.empty()) {
    vx::fail("bxd pull: repository '{}' contains no top-level .gguf files", spec.repo_id());
  }

  // Filter `.gguf` files when `:filter` is provided, then expand ANY selected split shard to its
  // complete `1..N` shard group so a partial filter (e.g. `:...-00001-of-00002.gguf`) can NEVER mix versions!
  std::vector<std::string> all_gguf_names;
  all_gguf_names.reserve(gguf_files.size());
  std::unordered_map<std::string, RemoteFile> by_name;
  for (const auto& rf : gguf_files) {
    all_gguf_names.push_back(rf.local_name);
    by_name[rf.local_name] = rf;
  }

  std::vector<std::string> initial_sel_names;
  std::set<std::string> filter_matched_names;
  if (!spec.filter.empty()) {
    const SplitNameInfo fsi = parse_split_gguf_name(spec.filter);
    const std::string fl = to_lower_ascii(spec.filter);
    const std::string fstem_low = to_lower_ascii(fsi.base_stem);
    std::string avail_files;
    for (const auto& rf : gguf_files) {
      if (!avail_files.empty()) avail_files += ", ";
      avail_files += rf.local_name;
      const std::string low = to_lower_ascii(rf.local_name);
      bool matches_filter = false;
      if (fsi.is_split) {
        const SplitNameInfo rsi = parse_split_gguf_name(rf.local_name);
        matches_filter = rsi.is_split && to_lower_ascii(rsi.base_stem) == fstem_low &&
                         rsi.shard_total == fsi.shard_total;
      } else {
        matches_filter = (low.find(fl) != std::string::npos);
      }
      const bool is_main_preset =
          (low.find("win16g-dflash") != std::string::npos || low.find("win12g-dflash") != std::string::npos ||
           low.find("win16g_dflash") != std::string::npos || low.find("win12g_dflash") != std::string::npos);
      const bool likely_comp = ((!is_main_preset && (low.find("dflash") != std::string::npos ||
                                                     low.find("drafter") != std::string::npos)) ||
                                low.find("mmproj") != std::string::npos ||
                                low.find("vision") != std::string::npos);
      if (matches_filter) {
        initial_sel_names.push_back(rf.local_name);
        filter_matched_names.insert(rf.local_name);
      } else if (likely_comp) {
        initial_sel_names.push_back(rf.local_name);
      }
    }
    if (filter_matched_names.empty()) {
      vx::fail("bxd pull: no GGUF file matching ':{}' in '{}' (available: {})",
               spec.filter, spec.repo_id(), avail_files.empty() ? "none" : avail_files);
    }
  } else {
    initial_sel_names = all_gguf_names;
  }

  const std::vector<std::string> expanded_names = expand_and_validate_split_selection(all_gguf_names, initial_sel_names);
  std::vector<RemoteFile> selected;
  selected.reserve(expanded_names.size());
  for (const auto& fn : expanded_names) {
    selected.push_back(by_name.at(fn));
  }
  // If `:filter` matched any split shard, include all shards of that `(base_stem, shard_total)` group in
  // `filter_matched_names` so GGUF metadata header verification checks shard 1 carrying model architecture/tokens!
  if (!filter_matched_names.empty()) {
    std::set<std::pair<std::string, int>> matched_groups;
    for (const auto& fn : filter_matched_names) {
      const SplitNameInfo si = parse_split_gguf_name(fn);
      if (si.is_split) matched_groups.insert({si.base_stem, si.shard_total});
    }
    for (const auto& fn : expanded_names) {
      const SplitNameInfo si = parse_split_gguf_name(fn);
      if (si.is_split && matched_groups.count({si.base_stem, si.shard_total}) > 0) {
        filter_matched_names.insert(fn);
      }
    }
  }

  // Fetch SHA256SUMS.txt from the SAME immutable revision into memory (zero disk writes for read-only caches!):
  std::string sha_text;
  std::unordered_map<std::string, std::string> expected_sha;
  if (has_sha_file) {
    const std::string sha_url = "https://huggingface.co/" + spec.repo_id() + "/resolve/" + pinned_rev + "/" + sha_file.rpath;
    const int src = run_hf_get(sha_url, sha_text);
    if (src != 0) {
      vx::fail("bxd pull: failed downloading '{}' (curl rc={})", sha_url, src);
    }
    std::istringstream sf(sha_text);
    std::string line;
    while (std::getline(sf, line)) {
      const std::string t = trim_ws(line);
      if (t.size() < 66) continue;
      const std::string hex = to_lower_ascii(t.substr(0, 64));
      if (!is_hex_str_of_len(hex, 64)) continue;
      std::string fname = trim_ws(t.substr(64));
      if (!fname.empty() && fname.front() == '*') fname.erase(fname.begin());
      if (fname.starts_with("./")) fname = fname.substr(2);
      expected_sha[fname] = hex;
    }
  }

  // Resolve and cross-check expected SHA-256 across SHA256SUMS.txt and HF Git LFS `lfs.oid` UPFRONT before
  // touching any cached file — immediately failing if both sources exist and disagree on any selected file!
  std::unordered_map<std::string, std::string> resolved_sha_by_name;
  for (const auto& rf : selected) {
    const auto it = expected_sha.find(rf.local_name);
    const std::string_view sum_hex = (it != expected_sha.end()) ? std::string_view(it->second) : std::string_view();
    resolved_sha_by_name[rf.local_name] =
        resolve_verified_expected_sha(sum_hex, rf.lfs_sha256, opts.verify_sha256, rf.local_name);
  }

  auto expected_sha_for = [&](const RemoteFile& rf) -> std::string {
    const auto it = resolved_sha_by_name.find(rf.local_name);
    return (it != resolved_sha_by_name.end()) ? it->second : std::string();
  };

  auto provenance_token_for = [&](const RemoteFile& rf, const std::string& exp_sha) -> std::string {
    const std::string content_id = !exp_sha.empty() ? exp_sha : (!rf.lfs_sha256.empty() ? rf.lfs_sha256 : rf.git_oid);
    if (!has_immutable_rev || content_id.empty() || rf.size == 0) return {};
    return pinned_rev + "|" + content_id + "|" + std::to_string(rf.size);
  };

  auto read_sidecar_token = [&](const fs::path& meta_p) -> std::string {
    if (!fs::is_regular_file(meta_p, ec)) return {};
    std::ifstream mf(meta_p);
    std::string saved;
    std::getline(mf, saved);
    return trim_ws(saved);
  };

  auto is_live_file_valid = [&](const RemoteFile& rf, bool announce) -> bool {
    const fs::path dst = repo_dir / vx::platform::utf8_path(rf.local_name);
    if (!fs::is_regular_file(dst, ec) || rf.size == 0 || fs::file_size(dst, ec) != rf.size) return false;
    const std::string exp = expected_sha_for(rf);
    if (!exp.empty()) {
      if (announce && !opts.quiet) {
        std::printf("[HUB] Verifying cached SHA-256: %s...\n", rf.local_name.c_str());
        std::fflush(stdout);
      }
      return sha256_file_hex(dst) == exp;
    }
    // No 64-hex cryptographic SHA-256 available (e.g. non-LFS file without SHA256SUMS.txt, or `--no-verify`):
    // NEVER approve a cached file by size alone — require exact provenance sidecar `(rev|oid|size)` match!
    const std::string want_prov = provenance_token_for(rf, exp);
    if (want_prov.empty()) return false;
    const fs::path prov_p = repo_dir / vx::platform::utf8_path(rf.local_name + ".bxd_rev");
    return read_sidecar_token(prov_p) == want_prov;
  };

  auto check_filter_main_model = [&](const std::unordered_map<std::string, fs::path>& paths_map) -> bool {
    if (spec.filter.empty()) return true;
    for (const auto& fn : filter_matched_names) {
      const auto it = paths_map.find(fn);
      if (it == paths_map.end()) continue;
      if (classify_gguf_role(it->second) == GgufRole::MainModel) return true;
    }
    return false;
  };

  std::vector<fs::path> verified_selected_paths;
  verified_selected_paths.reserve(selected.size());
  for (const auto& rf : selected) {
    verified_selected_paths.push_back(repo_dir / vx::platform::utf8_path(rf.local_name));
  }

  // Read-only fast path: if every selected file is ALREADY cryptographically/provenance-verified on disk,
  // build the bundle directly from `verified_selected_paths` WITHOUT creating lockfiles or writing to disk!
  if (fs::is_directory(repo_dir, ec)) {
    bool all_cached = true;
    std::unordered_map<std::string, fs::path> cached_paths;
    for (const auto& rf : selected) {
      if (!is_live_file_valid(rf, /*announce=*/true)) {
        all_cached = false;
        break;
      }
      cached_paths[rf.local_name] = repo_dir / vx::platform::utf8_path(rf.local_name);
    }
    if (all_cached) {
      if (!check_filter_main_model(cached_paths)) {
        vx::fail("bxd pull: files matching ':{}' in '{}' do not include a main GGUF model (GGUF header check failed)",
                 spec.filter, spec.repo_id());
      }
      if (!opts.quiet) {
        for (const auto& rf : selected) {
          std::printf("[HUB] Cached: %s (%.2f MiB)\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
        }
      }
      return discover_model_bundle_from_paths(repo_dir, verified_selected_paths, spec.filter);
    }
  }

  // Cache mutation required: ensure writable directory and acquire per-repo exclusive lock!
  fs::create_directories(repo_dir, ec);
  if (ec) {
    vx::fail("bxd pull: cannot create cache directory '{}': {}", vx::platform::path_to_utf8(repo_dir), ec.message());
  }
  RepoPullLock repo_lock(repo_dir);

  auto fetch_to_temp = [&](const RemoteFile& rf, const fs::path& dl_tmp, bool allow_resume) {
    if (!allow_resume && fs::exists(dl_tmp, ec)) fs::remove(dl_tmp, ec);
    const std::string url = "https://huggingface.co/" + spec.repo_id() + "/resolve/" + pinned_rev + "/" + rf.rpath;
    if (!opts.quiet) {
      std::printf("[HUB] Downloading %s (%.2f MiB)...\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
      std::fflush(stdout);
    }
    std::vector<std::string> dargs = {"-fL", "--retry", "3", "--connect-timeout", "20",
                                      "-A", "BlackwellXceed-Dense/0.4"};
    if (allow_resume) {
      dargs.push_back("-C");
      dargs.push_back("-");
    }
    dargs.push_back(opts.quiet ? "-sS" : "--progress-bar");
    if (!auth_cfg.empty()) {
      dargs.push_back("-K");
      dargs.push_back("-");
    }
    dargs.push_back("-o");
    dargs.push_back(vx::platform::path_to_utf8(dl_tmp));
    dargs.push_back(url);

    const int drc = run_curl_process(dargs, auth_cfg, nullptr, /*inherit_stderr=*/true);
    if (drc != 0) {
      vx::fail("bxd pull: download failed for '{}' (curl rc={})", url, drc);
    }
  };

  // Pre-evaluate under lock which files need downloading; for any split GGUF `(base_stem, shard_total)` group
  // where ANY shard needs updating AND cryptographic SHA-256 does not cover every shard in that group,
  // force re-downloading the ENTIRE split group from the immutable revision so stale shards can NEVER mix!
  std::unordered_map<std::string, bool> file_valid;
  std::set<std::pair<std::string, int>> split_groups_needing_update;
  std::set<std::pair<std::string, int>> split_groups_missing_sha;
  for (const auto& rf : selected) {
    const bool ok = is_live_file_valid(rf, /*announce=*/true);
    file_valid[rf.local_name] = ok;
    const SplitNameInfo si = parse_split_gguf_name(rf.local_name);
    if (si.is_split) {
      const std::pair<std::string, int> gk{si.base_stem, si.shard_total};
      if (!ok) split_groups_needing_update.insert(gk);
      if (expected_sha_for(rf).empty()) split_groups_missing_sha.insert(gk);
    }
  }
  for (const auto& rf : selected) {
    const SplitNameInfo si = parse_split_gguf_name(rf.local_name);
    const std::pair<std::string, int> gk{si.base_stem, si.shard_total};
    if (si.is_split && split_groups_needing_update.count(gk) > 0 &&
        split_groups_missing_sha.count(gk) > 0) {
      file_valid[rf.local_name] = false;
    }
  }

  // Before downloading or mutating cache, refuse to install any uncached file that lacks BOTH a verifiable
  // 64-hex SHA-256 checksum AND an immutable pinned revision provenance token!
  for (const auto& rf : selected) {
    if (file_valid[rf.local_name]) continue;
    const std::string exp_sha = expected_sha_for(rf);
    const std::string want_id = provenance_token_for(rf, exp_sha);
    require_verifiable_pull_identity(exp_sha, want_id, rf.local_name);
  }

  auto write_staged_text_strict = [](const fs::path& tmp_p, std::string_view content, std::string_view label) {
    std::ofstream out(tmp_p, std::ios::binary | std::ios::trunc);
    if (!out) {
      vx::fail("bxd pull: failed creating staged {} '{}'", label, vx::platform::path_to_utf8(tmp_p));
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    out.close();
    if (!out) {
      std::error_code rec;
      fs::remove(tmp_p, rec);
      vx::fail("bxd pull: failed writing staged {} '{}'", label, vx::platform::path_to_utf8(tmp_p));
    }
  };

  std::vector<std::pair<fs::path, fs::path>> staged_swaps;
  std::vector<fs::path> staged_removals;
  std::vector<fs::path> temp_meta_files;
  std::unordered_map<std::string, fs::path> staged_or_live_path;

  if (has_sha_file) {
    const fs::path sha_dst = repo_dir / vx::platform::utf8_path(sha_file.local_name);
    const fs::path sha_tmp = repo_dir / vx::platform::utf8_path(sha_file.local_name + ".bxd_dl");
    write_staged_text_strict(sha_tmp, sha_text, "SHA256SUMS.txt");
    staged_swaps.emplace_back(sha_tmp, sha_dst);
  }

  // Stage & verify EVERY selected file (including all split shards) BEFORE mutating any live cached file!
  for (const auto& rf : selected) {
    const fs::path dst = repo_dir / vx::platform::utf8_path(rf.local_name);
    const std::string exp_sha = expected_sha_for(rf);
    const bool has_expected_sha = !exp_sha.empty();

    if (file_valid[rf.local_name]) {
      if (!opts.quiet) {
        std::printf("[HUB] Cached: %s (%.2f MiB)\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
      }
      staged_or_live_path[rf.local_name] = dst;
      continue;
    }

    const fs::path dl_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".bxd_dl");
    const fs::path dl_meta = repo_dir / vx::platform::utf8_path(rf.local_name + ".bxd_dl.meta");
    const std::string want_id = provenance_token_for(rf, exp_sha);

    // NEVER resume an unverified partial `.bxd_dl` from a different/unknown revision!
    // Resume ONLY when immutable revision + content OID + size sidecar matches AND final SHA-256 will be verified.
    const bool meta_matches = !want_id.empty() && (read_sidecar_token(dl_meta) == want_id);

    bool already_staged_ok = false;
    bool can_resume = false;
    if (fs::is_regular_file(dl_tmp, ec)) {
      const uint64_t tmp_sz = fs::file_size(dl_tmp, ec);
      if (rf.size > 0 && tmp_sz == rf.size && has_expected_sha && sha256_file_hex(dl_tmp) == exp_sha) {
        already_staged_ok = true;
      } else if (meta_matches && has_expected_sha && rf.size > 0 && tmp_sz > 0 && tmp_sz < rf.size) {
        can_resume = true;
      } else {
        fs::remove(dl_tmp, ec);
        fs::remove(dl_meta, ec);
      }
    }

    if (!already_staged_ok) {
      if (!want_id.empty()) {
        std::ofstream mf(dl_meta, std::ios::binary | std::ios::trunc);
        if (mf) {
          mf << want_id << "\n";
          mf.flush();
          mf.close();
        }
        if (!mf) fs::remove(dl_meta, ec);
      } else {
        fs::remove(dl_meta, ec);
      }
      fetch_to_temp(rf, dl_tmp, /*allow_resume=*/can_resume);
      if (rf.size > 0) {
        const uint64_t got_sz = fs::file_size(dl_tmp, ec);
        if (ec || got_sz != rf.size) {
          fs::remove(dl_tmp, ec);
          fs::remove(dl_meta, ec);
          vx::fail("bxd pull: size mismatch on '{}' (expected {} bytes, got {}); previous cached files preserved",
                   rf.local_name, rf.size, got_sz);
        }
      }
      if (has_expected_sha) {
        if (!opts.quiet) {
          std::printf("[HUB] Verifying SHA-256: %s...\n", rf.local_name.c_str());
          std::fflush(stdout);
        }
        const std::string got = sha256_file_hex(dl_tmp);
        if (got != exp_sha) {
          fs::remove(dl_tmp, ec);
          fs::remove(dl_meta, ec);
          vx::fail("bxd pull: SHA-256 mismatch on '{}' (expected {}, got {}); previous cached files preserved",
                   rf.local_name, exp_sha, got);
        }
      }
    }
    staged_swaps.emplace_back(dl_tmp, dst);
    // Keep `.bxd_rev` strictly synchronized with the weight swap in the EXACT same atomic transaction:
    // either write+validate the new provenance sidecar (failing before commit on any I/O error) OR
    // atomically invalidate/remove any pre-existing stale `.bxd_rev` when `want_id` is unavailable!
    const fs::path prov_dst = repo_dir / vx::platform::utf8_path(rf.local_name + ".bxd_rev");
    if (!want_id.empty()) {
      const fs::path prov_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".bxd_rev.bxd_dl");
      write_staged_text_strict(prov_tmp, want_id + "\n", "provenance sidecar");
      staged_swaps.emplace_back(prov_tmp, prov_dst);
    } else {
      staged_removals.push_back(prov_dst);
    }
    temp_meta_files.push_back(dl_meta);
    staged_or_live_path[rf.local_name] = dl_tmp;
  }

  // Verify via REAL GGUF header metadata (before committing!) that `:filter` includes a genuine MainModel!
  if (!check_filter_main_model(staged_or_live_path)) {
    for (const auto& [tmp_p, dst_p] : staged_swaps) {
      (void)dst_p;
      fs::remove(tmp_p, ec);
    }
    for (const auto& mp : temp_meta_files) fs::remove(mp, ec);
    vx::fail("bxd pull: files matching ':{}' in '{}' do not include a main GGUF model (GGUF header check failed)",
             spec.filter, spec.repo_id());
  }

  // Atomically commit all verified staged files (all split shards + companions + SHA256SUMS.txt + provenance updates/invalidations)!
  commit_staged_files_atomic(staged_swaps, staged_removals);
  for (const auto& mp : temp_meta_files) fs::remove(mp, ec);

  return discover_model_bundle_from_paths(repo_dir, verified_selected_paths, spec.filter);
}

std::vector<DiscoveredBundle> list_cached_bundles(const std::filesystem::path& cache_dir) {
  const fs::path root = cache_dir.empty() ? default_bxd_cache_dir() : cache_dir;
  return discover_all_models_in_dirs({root}, 0);
}

bool remove_cached_bundle(std::string_view query, const std::filesystem::path& cache_dir) {
  const fs::path raw_root = cache_dir.empty() ? default_bxd_cache_dir() : cache_dir;
  // Resolve via OS filesystem (`fs::canonical`) BEFORE iterating or deleting so POSIX symlinks + `..`
  // (e.g. `/app/current/../cache`), trailing `/`, and `.` always resolve to the exact OS target!
  const fs::path root = resolve_existing_dir_canonical(raw_root, /*fail_on_error=*/true, "bxd rm");
  if (root.empty()) return false;
  std::error_code ec;

  std::string q = trim_ws(query);
  if (q.empty()) return false;
  bool is_hf_prefix = false;
  if (q.starts_with("hf://")) { q = q.substr(5); is_hf_prefix = true; }
  else if (q.starts_with("hf:")) { q = q.substr(3); is_hf_prefix = true; }

  std::string q_slug = q;
  if (const size_t sl = q_slug.find('/'); sl != std::string::npos) {
    q_slug.replace(sl, 1, "__");
  }
  const std::string q_low = to_lower_ascii(q);
  const std::string q_slug_low = to_lower_ascii(q_slug);

  // Resolve matching top-level repository directories in `root` ONLY when query has explicit `hf:` prefix,
  // `/` (`org/repo`), or `__` (`org__repo`), preferring exact case-sensitive directory names before CI match!
  std::vector<fs::path> repo_exact_matches;
  std::vector<fs::path> repo_ci_matches;
  if (is_hf_prefix || q.find('/') != std::string::npos || q.find("__") != std::string::npos) {
    for (const auto& ent : fs::directory_iterator(root, ec)) {
      if (!ent.is_directory(ec)) continue;
      const std::string dn_exact = vx::platform::path_to_utf8(ent.path().filename());
      const std::string dn_low = to_lower_ascii(dn_exact);
      if (dn_exact == q || dn_exact == q_slug) repo_exact_matches.push_back(ent.path());
      if (dn_low == q_low || dn_low == q_slug_low) repo_ci_matches.push_back(ent.path());
    }
  }
  auto resolve_unique_repo_dir = [&]() -> fs::path {
    if (repo_exact_matches.size() == 1) return repo_exact_matches[0];
    if (repo_exact_matches.size() > 1) {
      vx::fail("bxd rm: ambiguous repository specifier '{}' matches multiple directories", query);
    }
    if (repo_ci_matches.size() == 1) return repo_ci_matches[0];
    if (repo_ci_matches.size() > 1) {
      vx::fail("bxd rm: ambiguous repository specifier '{}' matches {} directories with different casing; specify exact case",
               query, repo_ci_matches.size());
    }
    return {};
  };

  // ONLY an explicit `hf:` / `hf://` prefix unambiguously targets repository directory deletion!
  // Bare `org/m` can also be a disambiguated model ID emitted by `bxd list` (`parent_name/model_name`),
  // so non-`hf:` queries ALWAYS check both model IDs and repository directories and reject conflicts!
  if (is_hf_prefix) {
    const fs::path rd = resolve_unique_repo_dir();
    if (rd.empty()) return false;
    fs::remove_all(rd, ec);
    return !ec;
  }

  const auto bundles = discover_all_models_in_dirs({root}, 0);
  // Two-pass ID/alias resolution:
  // Pass 1 finalizes ALL display IDs and global/per-dir stem counts first so NO alias from one bundle
  // can EVER collide with or block another bundle's listed display ID!
  std::set<std::string> all_display_ids_exact;
  std::set<std::string> all_display_ids_ci;
  std::unordered_map<std::string, int> global_stem_counts_exact;
  std::unordered_map<std::string, int> global_stem_counts_ci;
  std::unordered_map<std::string, int> single_filename_counts_exact;
  std::unordered_map<std::string, int> single_filename_counts_ci;
  std::map<std::pair<std::string, std::string>, int> dir_stem_counts;
  for (const auto& b : bundles) {
    all_display_ids_exact.insert(b.id);
    all_display_ids_ci.insert(to_lower_ascii(b.id));
    global_stem_counts_exact[b.display_name]++;
    global_stem_counts_ci[to_lower_ascii(b.display_name)]++;
    if (b.num_shards == 1) {
      const std::string fn = vx::platform::path_to_utf8(b.main_path.filename());
      single_filename_counts_exact[fn]++;
      single_filename_counts_ci[to_lower_ascii(fn)]++;
    }
    dir_stem_counts[{b.source_dir, b.display_name}]++;
  }

  std::vector<const DiscoveredBundle*> display_exact_matches;
  std::vector<const DiscoveredBundle*> alias_exact_matches;
  std::vector<const DiscoveredBundle*> combined_ci_matches;
  bool has_repo_conflict_model = false;

  for (const auto& b : bundles) {
    const fs::path sd = vx::platform::utf8_path(b.source_dir);
    const bool in_subdir = is_direct_child_of_canonical_root(sd, root);
    const std::string dir_lbl = dir_label_for_model_id(sd);
    const std::string shard1_stem = vx::platform::path_to_utf8(b.main_path.stem());
    const std::string raw_filename = vx::platform::path_to_utf8(b.main_path.filename());
    const bool stem_unique_in_dir = (dir_stem_counts[{b.source_dir, b.display_name}] == 1);

    // 1. Primary display ID exact match (always unique per bundle in `discover_all_models_in_dirs`):
    if (b.id == q) display_exact_matches.push_back(&b);

    // 2. Non-colliding physical & short aliases (NEVER allowed to shadow any bundle's primary display ID!):
    std::set<std::string> exact_aliases;
    std::set<std::string> exact_only_aliases;
    std::set<std::string> ci_aliases;
    auto add_alias = [&](const std::string& a, bool allow_exact, bool allow_ci) {
      if (a.empty() || a == b.id) return;
      if (allow_exact && all_display_ids_exact.count(a) == 0) exact_aliases.insert(a);
      const std::string al = to_lower_ascii(a);
      if (allow_ci && all_display_ids_ci.count(al) == 0) ci_aliases.insert(al);
    };
    auto add_exact_only_alias = [&](const std::string& a) {
      if (a.empty() || a == b.id) return;
      if (all_display_ids_exact.count(a) == 0) exact_only_aliases.insert(a);
    };
    if (in_subdir && !dir_lbl.empty()) {
      if (b.id.find('/') == std::string::npos) {
        add_alias(dir_lbl + "/" + b.id, true, true);
      }
      add_alias(dir_lbl + "/" + shard1_stem, true, true);
      if (stem_unique_in_dir) {
        add_alias(dir_lbl + "/" + b.display_name, true, true);
      }
      if (b.num_shards == 1) {
        add_exact_only_alias(dir_lbl + "/" + raw_filename);
        // Preserve exact-only bare `raw_filename` alias for unique non-dup-ext subdir singles (`bxd rm m.gguf`),
        // without granting bare `raw_filename` to subdir dup-ext singles (whose `b.id` is `<dir>/<filename>`).
        if (b.id.find('/') == std::string::npos && single_filename_counts_exact[raw_filename] == 1) {
          add_exact_only_alias(raw_filename);
        }
      }
    } else if (b.num_shards == 1) {
      // Cache-root single file preserves bare `raw_filename` (`m.gguf`) as an exact-only deletion alias after
      // a same-dir case-ext sibling (`m.GGUF`) is deleted; subdir dup-ext singles always use `<dir>/<filename>`.
      add_exact_only_alias(raw_filename);
    }
    if (b.num_shards > 1) {
      // Short `base_name` alias for split models ONLY when globally unique across stems AND NOT colliding
      // with any single model's actual filename (e.g. `m.gguf` vs `m.gguf-00001-of-00002.gguf`)!
      const std::string low_dn = to_lower_ascii(b.display_name);
      const bool glob_exact = (global_stem_counts_exact[b.display_name] == 1) &&
                              (single_filename_counts_exact.count(b.display_name) == 0);
      const bool glob_ci = (global_stem_counts_ci[low_dn] == 1) &&
                           (single_filename_counts_ci.count(low_dn) == 0);
      add_alias(b.display_name, glob_exact, glob_ci);
    }

    if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0) {
      alias_exact_matches.push_back(&b);
    }

    // Case-insensitive stage combines `b.id`, every valid `exact_aliases` entry (lowered), AND `ci_aliases`
    // so an ambiguous CI query (e.g. `GEMMA4` when `Gemma4` split + `gemma4` single coexist) is ALWAYS rejected!
    bool hit_ci = (to_lower_ascii(b.id) == q_low) || (ci_aliases.count(q_low) > 0);
    if (!hit_ci) {
      for (const auto& ea : exact_aliases) {
        if (to_lower_ascii(ea) == q_low) {
          hit_ci = true;
          break;
        }
      }
    }
    if (hit_ci) combined_ci_matches.push_back(&b);

    // 3. Repo-conflict protection IDs: ALWAYS include `b.id` AND `b.display_name` (independent of short-alias
    //    gating!) plus unified root/subdir qualified IDs and every registered alias so bare `org__demo` or `org/m`
    //    can NEVER silently `remove_all` a repo directory when any colliding model exists!
    if (!has_repo_conflict_model) {
      if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0 || ci_aliases.count(q_low) > 0) {
        has_repo_conflict_model = true;
      } else {
        std::set<std::string> conflict_ids;
        conflict_ids.insert(b.id);
        conflict_ids.insert(b.display_name);
        if (b.num_shards == 1) {
          conflict_ids.insert(raw_filename);
        }
        if (!dir_lbl.empty()) {
          conflict_ids.insert(dir_lbl + "/" + shard1_stem);
          conflict_ids.insert(dir_lbl + "/" + b.display_name);
          if (b.num_shards == 1) conflict_ids.insert(dir_lbl + "/" + raw_filename);
          if (b.id.find('/') == std::string::npos) conflict_ids.insert(dir_lbl + "/" + b.id);
        }
        for (const auto& cid : conflict_ids) {
          if (cid == q || to_lower_ascii(cid) == q_low) {
            has_repo_conflict_model = true;
            break;
          }
        }
      }
    }
  }

  const bool has_repo_candidate = (!repo_exact_matches.empty() || !repo_ci_matches.empty());
  if (has_repo_candidate && has_repo_conflict_model) {
    vx::fail("bxd rm: '{}' matches both a cached repository directory and a model ID; "
             "use explicit 'hf:org/repo' to delete the entire repository",
             query);
  }

  const DiscoveredBundle* target = nullptr;
  if (display_exact_matches.size() == 1) {
    target = display_exact_matches[0];
  } else if (display_exact_matches.size() > 1) {
    vx::fail("bxd rm: ambiguous model ID '{}' matches {} cached models; use the exact listed ID or 'hf:org/repo'",
             query, display_exact_matches.size());
  } else if (alias_exact_matches.size() == 1) {
    // Guard bare exact alias (e.g. single filename `m.gguf`) against colliding with a split model's gated-off
    // short stem (`m.gguf-00001-of-00002.gguf` -> `display_name == "m.gguf"`), while keeping qualified
    // `<dir>/<stem>` (`org/m`) unambiguous when a single `org/m.gguf` coexists with `org/m-00001-of-00002.gguf`!
    const DiscoveredBundle* cand = alias_exact_matches[0];
    if (q.find('/') == std::string::npos) {
      size_t split_stem_conflicts = 0;
      for (const auto& other : bundles) {
        if (&other != cand && other.num_shards > 1 && other.display_name == q) {
          ++split_stem_conflicts;
        }
      }
      if (split_stem_conflicts > 0) {
        vx::fail("bxd rm: ambiguous model ID '{}' matches {} cached models; use the exact listed ID or 'hf:org/repo'",
                 query, split_stem_conflicts + 1);
      }
    }
    target = cand;
  } else if (alias_exact_matches.size() > 1) {
    vx::fail("bxd rm: ambiguous model ID '{}' matches {} cached models; use the exact listed ID or 'hf:org/repo'",
             query, alias_exact_matches.size());
  } else if (combined_ci_matches.size() == 1) {
    // Before accepting a case-insensitive fallback match, ensure NO OTHER bundle collides with `q_low` via
    // its `display_name`, `filename`, or `<dir>/<display_name>` (e.g. reserved stems of `Gemma4.GGUF`/`Gemma4.gguf`
    // or duplicate `Gemma4` split groups whose short aliases were gated off)!
    const DiscoveredBundle* cand = combined_ci_matches[0];
    size_t ci_conflicts = 0;
    for (const auto& other : bundles) {
      if (&other == cand) continue;
      const fs::path osd = vx::platform::utf8_path(other.source_dir);
      const std::string odir = is_direct_child_of_canonical_root(osd, root) ? dir_label_for_model_id(osd) : std::string();
      const std::string ofn = vx::platform::path_to_utf8(other.main_path.filename());
      bool collides = (to_lower_ascii(other.display_name) == q_low) || (to_lower_ascii(ofn) == q_low);
      if (!collides && !odir.empty()) {
        collides = (to_lower_ascii(odir + "/" + other.display_name) == q_low) ||
                   (to_lower_ascii(odir + "/" + ofn) == q_low);
      }
      if (collides) ++ci_conflicts;
    }
    if (ci_conflicts > 0) {
      vx::fail("bxd rm: ambiguous model ID '{}' matches {} cached models with different casing; "
               "specify exact case or 'hf:org/repo'",
               query, ci_conflicts + 1);
    }
    target = cand;
  } else if (combined_ci_matches.size() > 1) {
    vx::fail("bxd rm: ambiguous model ID '{}' matches {} cached models with different casing; "
             "specify exact case or 'hf:org/repo'",
             query, combined_ci_matches.size());
  }

  if (target != nullptr) {
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(target->source_dir));
    const std::string main_fn = vx::platform::path_to_utf8(target->main_path.filename());
    const SplitNameInfo target_si = parse_split_gguf_name(main_fn);
    bool removed_any = false;
    if (target_si.is_split) {
      for (const auto& ent : fs::directory_iterator(sd, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const SplitNameInfo si = parse_split_gguf_name(vx::platform::path_to_utf8(ent.path().filename()));
        if (si.is_split && si.base_stem == target_si.base_stem && si.shard_total == target_si.shard_total) {
          std::error_code rec;
          if (fs::remove(ent.path(), rec) && !rec) {
            removed_any = true;
            fs::path rev_p = ent.path();
            rev_p += ".bxd_rev";
            (void)fs::remove(rev_p, rec);
          }
        }
      }
    } else {
      std::error_code rec;
      removed_any = fs::remove(target->main_path, rec) && !rec;
      if (removed_any) {
        fs::path rev_p = target->main_path;
        rev_p += ".bxd_rev";
        (void)fs::remove(rev_p, rec);
      }
    }
    if (removed_any && is_direct_child_of_canonical_root(sd, root)) {
      std::error_code eec;
      if (fs::is_empty(sd, eec) && !eec) (void)fs::remove(sd, eec);
    }
    return removed_any;
  }

  // Unambiguous `org/repo` or `org__repo` directory with ZERO colliding model IDs:
  if (has_repo_candidate) {
    const fs::path rd = resolve_unique_repo_dir();
    if (rd.empty()) return false;
    fs::remove_all(rd, ec);
    return !ec;
  }
  return false;
}

std::unordered_map<std::string, std::string> load_bxd_config_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) vx::fail("--config: cannot open '{}'", vx::platform::path_to_utf8(path));
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::string trimmed = trim_ws(content);
  std::unordered_map<std::string, std::string> kv;
  if (trimmed.empty()) return kv;

  auto norm_key = [](std::string_view k) {
    std::string out = to_lower_ascii(trim_ws(k));
    for (char& c : out) {
      if (c == '-') c = '_';
    }
    return out;
  };

  if (trimmed.front() == '{') {
    const auto jv = axd::server::JsonValue::parse(trimmed);
    if (!jv.is_object()) vx::fail("--config: JSON root must be an object");
    auto ingest_obj = [&](const axd::server::JsonValue& obj) {
      for (const auto& [k, v] : obj.obj) {
        const std::string nk = norm_key(k);
        if (v.is_string()) kv[nk] = v.str;
        else if (v.is_bool()) kv[nk] = v.b ? "true" : "false";
        else if (v.is_number()) kv[nk] = v.is_int ? std::to_string(v.i64) : std::to_string(v.num);
        else if (v.is_array()) {
          std::string joined;
          for (size_t i = 0; i < v.arr.size(); ++i) {
            if (i > 0) joined += ",";
            const auto& el = v.arr[i];
            if (el.is_string()) joined += el.str;
            else if (el.is_number()) joined += el.is_int ? std::to_string(el.i64) : std::to_string(el.num);
          }
          kv[nk] = joined;
        }
      }
    };
    ingest_obj(jv);
    for (const auto& [k, v] : jv.obj) {
      if (v.is_object() && (norm_key(k) == "serve" || norm_key(k) == "server" || norm_key(k) == "bxd")) {
        ingest_obj(v);
      }
    }
    return kv;
  }

  // Lightweight TOML / INI (`key = value`, `[section]`, `# comment`)
  size_t pos = 0;
  int line_no = 0;
  while (pos < content.size()) {
    size_t nl = content.find('\n', pos);
    if (nl == std::string::npos) nl = content.size();
    std::string line = content.substr(pos, nl - pos);
    pos = (nl < content.size()) ? (nl + 1) : content.size();
    ++line_no;

    // Strip unquoted `#` comments
    bool in_dq = false, in_sq = false;
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] == '"' && !in_sq && (i == 0 || line[i - 1] != '\\')) in_dq = !in_dq;
      else if (line[i] == '\'' && !in_dq) in_sq = !in_sq;
      else if (line[i] == '#' && !in_dq && !in_sq) {
        line.resize(i);
        break;
      }
    }
    line = trim_ws(line);
    if (line.empty()) continue;
    if (line.front() == '[' && line.back() == ']') continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) {
      vx::fail("--config:{}: expected 'key = value' syntax", line_no);
    }
    const std::string k = norm_key(line.substr(0, eq));
    std::string v = trim_ws(line.substr(eq + 1));
    if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
      v = v.substr(1, v.size() - 2);
    } else if (v.size() >= 2 && v.front() == '[' && v.back() == ']') {
      std::string inner = v.substr(1, v.size() - 2);
      std::string joined;
      size_t p = 0;
      while (p < inner.size()) {
        size_t cm = inner.find(',', p);
        if (cm == std::string::npos) cm = inner.size();
        std::string tok = trim_ws(inner.substr(p, cm - p));
        if (tok.size() >= 2 && ((tok.front() == '"' && tok.back() == '"') || (tok.front() == '\'' && tok.back() == '\''))) {
          tok = tok.substr(1, tok.size() - 2);
        }
        if (!tok.empty()) {
          if (!joined.empty()) joined += ",";
          joined += tok;
        }
        p = (cm < inner.size()) ? (cm + 1) : inner.size();
      }
      v = joined;
    }
    if (!k.empty()) kv[k] = v;
  }
  return kv;
}

int parse_int_flag(std::string_view raw, std::string_view flag_name, int min_v, int max_v) {
  const std::string s = trim_ws(raw);
  if (s.empty()) vx::fail("{}: empty integer value", flag_name);
  size_t parsed = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &parsed);
  } catch (const std::exception&) {
    vx::fail("{}: invalid integer '{}'", flag_name, raw);
  }
  if (parsed != s.size()) vx::fail("{}: invalid integer '{}'", flag_name, raw);
  if (v < min_v || v > max_v) {
    vx::fail("{}: value {} out of range [{}, {}]", flag_name, v, min_v, max_v);
  }
  return static_cast<int>(v);
}

float parse_float_flag(std::string_view raw, std::string_view flag_name, float min_v, float max_v) {
  const std::string s = trim_ws(raw);
  if (s.empty()) vx::fail("{}: empty numeric value", flag_name);
  size_t parsed = 0;
  float v = 0.0f;
  try {
    v = std::stof(s, &parsed);
  } catch (const std::exception&) {
    vx::fail("{}: invalid float '{}'", flag_name, raw);
  }
  if (parsed != s.size() || !std::isfinite(v)) vx::fail("{}: invalid float '{}'", flag_name, raw);
  if (v < min_v || v > max_v) {
    vx::fail("{}: value {} out of range [{}, {}]", flag_name, v, min_v, max_v);
  }
  return v;
}

uint64_t parse_u64_flag(std::string_view raw, std::string_view flag_name, uint64_t min_v, uint64_t max_v) {
  const std::string s = trim_ws(raw);
  if (s.empty() || s.front() == '-') vx::fail("{}: invalid unsigned integer '{}'", flag_name, raw);
  size_t parsed = 0;
  unsigned long long v = 0;
  try {
    v = std::stoull(s, &parsed);
  } catch (const std::exception&) {
    vx::fail("{}: invalid unsigned integer '{}'", flag_name, raw);
  }
  if (parsed != s.size()) vx::fail("{}: invalid unsigned integer '{}'", flag_name, raw);
  if (v < min_v || v > max_v) {
    vx::fail("{}: value {} out of range [{}, {}]", flag_name, v, min_v, max_v);
  }
  return static_cast<uint64_t>(v);
}

int parse_ctx_flag(std::string_view raw, std::string_view flag_name, bool& out_auto) {
  const std::string low = to_lower_ascii(trim_ws(raw));
  if (low == "auto") {
    out_auto = true;
    return 32768;
  }
  out_auto = false;
  return parse_int_flag(raw, flag_name, 128, 4194304);
}

std::vector<float> parse_tensor_split_flag(std::string_view raw, bool& out_auto) {
  const std::string low = to_lower_ascii(trim_ws(raw));
  if (low.empty() || low == "auto") {
    out_auto = true;
    return {};
  }
  out_auto = false;
  std::vector<float> weights;
  size_t pos = 0;
  while (pos < low.size()) {
    size_t cm = low.find(',', pos);
    if (cm == std::string::npos) cm = low.size();
    const std::string tok = trim_ws(low.substr(pos, cm - pos));
    if (tok.empty()) vx::fail("--tensor-split: empty ratio entry in '{}'", raw);
    const float w = parse_float_flag(tok, "--tensor-split", 0.001f, 100000.0f);
    weights.push_back(w);
    pos = (cm < low.size()) ? (cm + 1) : low.size();
  }
  if (weights.size() < 2) {
    vx::fail("--tensor-split: expected 'auto' or at least 2 comma-separated positive weights (e.g. '75,25')");
  }
  return weights;
}

std::string suggest_closest_flag(std::string_view unknown_flag,
                                 const std::vector<std::string_view>& known_flags) {
  std::string_view best;
  size_t best_d = 4;  // Max threshold = 3 edits
  for (std::string_view cand : known_flags) {
    const size_t d = levenshtein_distance(unknown_flag, cand);
    if (d < best_d) {
      best_d = d;
      best = cand;
    }
  }
  return std::string(best);
}

}  // namespace axd::cli
