#pragma once
// Runtime KV-cache element precision mode.
// Supports FP16 (`f16`), K32V16 (`k32`), FP32 (`f32`), INT8 (`int8`),
// raw 4-bit block-16 NVFP4 (`nvfp4`, 0.5625 B/elem), and FWHT-128 rotated 4-bit NVFP4 (`nvfp4_fwht`, 0.5625 B/elem).
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vx {

enum class KvMode : uint8_t {
  F16 = 0,         // K fp16 (2 B) + V fp16 (2 B): 2.0000 B/elem
  K32V16 = 1,      // K fp32 (4 B) + V fp16 (2 B): 3.0000 B/elem
  F32 = 2,         // K fp32 (4 B) + V fp32 (4 B): 4.0000 B/elem
  Int8 = 3,        // K int8 (1 B) + V int8 (1 B) + fp16 head scale: ~1.0156-1.03125 B/elem
  NvFp4 = 4,       // Block-16 E2M1x2 (0.5 B) + UE4M3 scale (0.0625 B), no FWHT: 0.5625 B/elem
  NvFp4Fwht = 5,   // Block-16 E2M1x2 + UE4M3 scale with orthogonal FWHT-128 rotation: 0.5625 B/elem
};

inline constexpr KvMode kDefaultKvMode =
#if defined(VX_KV_NVFP4_FWHT)
    KvMode::NvFp4Fwht;
#elif defined(VX_KV_INT8)
    KvMode::Int8;
#elif defined(VX_KV_FP32) || (defined(VX_K_FP32) && defined(VX_V_FP32))
    KvMode::F32;
#elif defined(VX_K_FP32)
    KvMode::K32V16;
#else
    KvMode::F16;
#endif

#if defined(__CUDACC__)
#define VX_KV_HD __host__ __device__
#else
#define VX_KV_HD
#endif

VX_KV_HD inline constexpr bool is_nvfp4_kv(KvMode m) noexcept {
  return m == KvMode::NvFp4 || m == KvMode::NvFp4Fwht;
}

VX_KV_HD inline constexpr bool is_fwht_kv(KvMode m) noexcept {
  return m == KvMode::NvFp4Fwht;
}

VX_KV_HD inline constexpr double kv_elem_bytes(KvMode m) noexcept {
  switch (m) {
    case KvMode::F16: return 2.0;
    case KvMode::K32V16: return 3.0;
    case KvMode::F32: return 4.0;
    case KvMode::Int8: return 1.03125;
    case KvMode::NvFp4:
    case KvMode::NvFp4Fwht: return 0.5625;  // 8 B E2M1x2 + 1 B UE4M3 per 16 elements
  }
  return 2.0;
}

VX_KV_HD inline constexpr int kv_k_bytes(KvMode m) {
  return (m == KvMode::F32 || m == KvMode::K32V16) ? 4 : (m == KvMode::Int8 ? 1 : 2);
}

VX_KV_HD inline constexpr int kv_v_bytes(KvMode m) {
  return (m == KvMode::F32) ? 4 : (m == KvMode::Int8 ? 1 : 2);
}

VX_KV_HD inline constexpr int kv_group_scale_bytes(KvMode m) {
  return (m == KvMode::Int8) ? 2 : (is_nvfp4_kv(m) ? 1 : 0);
}

// ggml type id: F32 = 0, F16 = 1, I8 = 24, GGML_NVFP4 = 40
VX_KV_HD inline constexpr uint32_t kv_k_type_id(KvMode m) {
  if (is_nvfp4_kv(m)) return 40u;
  return (m == KvMode::F32 || m == KvMode::K32V16) ? 0u : (m == KvMode::Int8 ? 24u : 1u);
}

VX_KV_HD inline constexpr uint32_t kv_v_type_id(KvMode m) {
  if (is_nvfp4_kv(m)) return 40u;
  return (m == KvMode::F32) ? 0u : (m == KvMode::Int8 ? 24u : 1u);
}

#undef VX_KV_HD

inline constexpr const char* kv_mode_name(KvMode m) {
  switch (m) {
    case KvMode::F16: return "f16";
    case KvMode::K32V16: return "k32";
    case KvMode::F32: return "f32";
    case KvMode::Int8: return "int8";
    case KvMode::NvFp4: return "nvfp4";
    case KvMode::NvFp4Fwht: return "nvfp4_fwht";
  }
  return "f16";
}

inline std::optional<KvMode> parse_kv_mode(std::string_view raw) {
  std::string s;
  s.reserve(raw.size());
  for (char c : raw) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  if (s.empty() || s == "auto") return std::nullopt;
  if (s == "f16" || s == "fp16" || s == "kv_fp16" || s == "kv-fp16") return KvMode::F16;
  if (s == "k32" || s == "k32v16" || s == "kv_k32" || s == "kv-k32") return KvMode::K32V16;
  if (s == "f32" || s == "fp32" || s == "exact") return KvMode::F32;
  if (s == "i8" || s == "int8" || s == "q8" || s == "fp8" || s == "kv_int8" || s == "kv-int8") return KvMode::Int8;
  if (s == "nvfp4" || s == "nvfp4_raw" || s == "nvfp4-raw" || s == "fp4_raw") return KvMode::NvFp4;
  if (s == "nvfp4_fwht" || s == "nvfp4-fwht" || s == "fp4" || s == "fp4_fwht" || s == "kv_nvfp4" || s == "kv-nvfp4") {
    return KvMode::NvFp4Fwht;
  }
  return std::nullopt;
}

inline KvMode parse_kv_mode_str(std::string_view raw) {
  if (auto parsed = parse_kv_mode(raw)) return *parsed;
  throw std::runtime_error("Unknown KV cache mode '" + std::string(raw) +
                           "' (expected f16, k32, f32, int8, nvfp4, or nvfp4_fwht)");
}

inline KvMode resolve_bxd_env_kv_mode(KvMode fallback = KvMode::Int8) {
  if (const char* ev = std::getenv("BXD_KV_MODE"); ev && *ev) {
    if (auto parsed = parse_kv_mode(ev)) return *parsed;
  }
  if (const char* ev2 = std::getenv("VX_KV_DTYPE"); ev2 && *ev2) {
    if (auto parsed = parse_kv_mode(ev2)) return *parsed;
  }
  return fallback;
}

}  // namespace vx
