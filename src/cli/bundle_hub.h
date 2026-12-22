#pragma once
// Zero-friction CLI Model Bundle Auto-Discovery, HuggingFace Hub Pull/Cache,
// Config File (.json / .toml) Loader, and Strict Flag Parsing for BlackwellXceed-Dense (`bxd`).
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace axd::cli {

enum class GgufRole : uint8_t {
  Unknown = 0,
  MainModel = 1,
  DFlashDrafter = 2,
  VisionMmproj = 3,
  LoraAdapter = 4,
};

struct DiscoveredBundle {
  std::string id;                   // Clean model ID (alias / stem / repo name)
  std::string display_name;         // Human-friendly label
  std::filesystem::path main_path;  // Primary GGUF (shard 1 for split GGUF)
  std::filesystem::path drafter_path;
  std::filesystem::path mmproj_path;
  uint64_t main_bytes = 0;
  uint64_t drafter_bytes = 0;
  uint64_t mmproj_bytes = 0;
  int num_shards = 1;
  std::string family;
  std::string quant_hint;
  std::string source_dir;
};

struct HfRepoSpec {
  bool valid = false;
  std::string org;
  std::string repo;
  std::string filter;  // Optional `:tag` / quant / filename filter (e.g. `Win16G` or `Q4_K_M`)

  std::string repo_id() const { return org + "/" + repo; }
  std::string cache_slug() const { return org + "__" + repo; }
};

struct PullOptions {
  bool verify_sha256 = true;
  bool quiet = false;
  std::filesystem::path cache_dir;  // Empty -> `default_bxd_cache_dir()`
  std::string hf_token;             // Empty -> reads `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`
};

// Default local model cache directory: `$BXD_CACHE_DIR`, else `%LOCALAPPDATA%\bxd\models` (Windows)
// or `$XDG_CACHE_HOME/bxd/models` / `$HOME/.cache/bxd/models` (POSIX).
std::filesystem::path default_bxd_cache_dir();

// Parses `hf:org/repo[:filter]`, `hf://org/repo[:filter]`, `https://huggingface.co/org/repo`,
// or bare `org/repo[:filter]` (when `allow_bare == true` and not an existing local path).
// Validates strict character sets and rejects path traversal (`..`, slashes, leading `-`).
HfRepoSpec parse_hf_spec(std::string_view raw, bool allow_bare = true);

// Classifies a GGUF file into MainModel / DFlashDrafter / VisionMmproj / LoraAdapter using
// lightweight GGUF header metadata + filename heuristics.
GgufRole classify_gguf_role(const std::filesystem::path& path,
                            std::string* out_arch = nullptr,
                            std::string* out_quant_hint = nullptr);

// Discovers a runnable model bundle from either:
//   - a single `.gguf` file (auto-finding sibling DFlash drafter & Vision mmproj in its folder), OR
//   - a directory (grouping split GGUFs and picking the best-fitting MainModel + DFlash + Vision).
// When `avail_vram_bytes > 0`, prefers NVFP4 drafters/quants that fit VRAM and falls back to compact VTQ tiers.
DiscoveredBundle discover_model_bundle(const std::filesystem::path& path_or_dir,
                                       uint64_t avail_vram_bytes = 0,
                                       std::string_view preferred_filter = "",
                                       bool auto_drafter = true,
                                       bool auto_vision = true);

// Scans one or more directories (including 1-level subdirectories) and returns all runnable model bundles
// (used by `bxd list` and Router Mode `bxd serve --models-dir`).
std::vector<DiscoveredBundle> discover_all_models_in_dirs(const std::vector<std::filesystem::path>& dirs,
                                                          uint64_t avail_vram_bytes = 0);

// Downloads (or resumes from cache) a HuggingFace GGUF repo/bundle using zero-dependency argv-safe `curl`
// with optional SHA-256 verification against `SHA256SUMS.txt`, returning the discovered runnable bundle.
DiscoveredBundle pull_hf_model(const HfRepoSpec& spec, const PullOptions& opts = {});

// Lists all cached bundles in `cache_dir` (defaults to `default_bxd_cache_dir()`).
std::vector<DiscoveredBundle> list_cached_bundles(const std::filesystem::path& cache_dir = {});

// Removes a cached bundle matching `query` (slug, `org/repo`, or model ID). Returns true if removed.
bool remove_cached_bundle(std::string_view query, const std::filesystem::path& cache_dir = {});

// Computes lowercase hex SHA-256 of a file (pure C++20 FIPS 180-4, zero external dependencies).
std::string sha256_file_hex(const std::filesystem::path& path);

// Transactionally commits staged temp files `{tmp_path, dst_path}` into place (and optionally
// invalidates/removes obsolete sidecar paths in `removals`) with backup + rollback:
// never deletes live targets before replacement, and restores all prior targets & sidecars if any step fails.
void commit_staged_files_atomic(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& swaps,
    const std::vector<std::filesystem::path>& removals = {});

// Expands any selected split GGUF shard filename (`*-NNNNN-of-MMMMM.gguf`) to the full `1..MMMMM`
// shard group from `all_repo_files`, validating shard completeness (`1..MMMMM` all present).
std::vector<std::string> expand_and_validate_split_selection(
    const std::vector<std::string>& all_repo_files,
    const std::vector<std::string>& initial_selected);

// Resolves the expected 64-hex SHA-256 from `SHA256SUMS.txt` and HuggingFace Git LFS `lfs.oid`.
// Throws immediately if both sources are present and disagree (preventing mixed-revision reuse).
std::string resolve_verified_expected_sha(std::string_view sha256sums_hex,
                                          std::string_view lfs_oid_hex,
                                          bool verify_enabled,
                                          std::string_view filename);

// Validates that a file to be downloaded/installed has EITHER a 64-hex cryptographic SHA-256
// checksum OR an immutable provenance token (`rev|oid|size`), throwing if both are absent.
void require_verifiable_pull_identity(std::string_view expected_sha_hex,
                                      std::string_view provenance_token,
                                      std::string_view filename);

// Loads flat/sectioned `.json` or `.toml` config file into normalized lowercase snake_case keys
// (e.g., `ctx`, `parallel`, `kv_mode`, `host`, `port`, `api_key`, `model`, `drafter`, `mmproj`, ...).
std::unordered_map<std::string, std::string> load_bxd_config_file(const std::filesystem::path& path);

// Strict numeric CLI parsers that always name the offending flag on error.
int parse_int_flag(std::string_view raw, std::string_view flag_name, int min_v, int max_v);
float parse_float_flag(std::string_view raw, std::string_view flag_name, float min_v, float max_v);
uint64_t parse_u64_flag(std::string_view raw, std::string_view flag_name, uint64_t min_v, uint64_t max_v);

// Parses `--ctx` value: `"auto"` sets `out_auto = true`, otherwise validates `[128, 4194304]`.
int parse_ctx_flag(std::string_view raw, std::string_view flag_name, bool& out_auto);

// Parses `--tensor-split` value: `"auto"` returns empty vector (auto VRAM/BW proportional),
// otherwise parses positive comma-separated weights (e.g. `"75,25"` or `"32,16"`).
std::vector<float> parse_tensor_split_flag(std::string_view raw, bool& out_auto);

// Returns the closest known flag within edit distance <= 3 (empty if none close).
std::string suggest_closest_flag(std::string_view unknown_flag,
                                 const std::vector<std::string_view>& known_flags);

}  // namespace axd::cli
