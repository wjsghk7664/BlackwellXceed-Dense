#pragma once
// Reference dequantizers and host helpers for AmpereXceed-Dense:
// Supports F32 (0), F16 (1), Q4_0 (2), Q8_0 (8), BF16 (30), and FITQ_T2..FITQ_T5 (58..63).
#include <cstddef>
#include <cstdint>

namespace vx::quant {

// Convert IEEE-754 binary16 <-> float32 and bfloat16 <-> float32 on host.
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float bf16_to_fp32(uint16_t b);
uint16_t fp32_to_bf16(float f);

// Returns true if dequant_row supports `type`.
bool can_dequant_type(uint32_t type);

// Byte stride of one row of `ncols` elements in format `type`. Throws vx::Error if unsupported or misaligned.
size_t row_bytes(uint32_t type, int ncols);

// Dequantizes one contiguous row of `ncols` elements into `dst[0..ncols)`.
void dequant_row(uint32_t type, const uint8_t* src, int ncols, float* dst);
// Same as `dequant_row`, applying an optional per-tensor `scale2` multiplier (used by ModelOpt NVFP4 `weight_scale_2`).
void dequant_row_scaled(uint32_t type, const uint8_t* src, int ncols, float scale2, float* dst);

// Quantizes one FP32 row (`ncols` multiple of 32) to Q8_0 (34 bytes per 32 elems).
void quantize_row_q8_0(const float* src, int ncols, uint8_t* dst);

// Lightweight deterministic host FITQ-128 block encoder (greedy coordinate pass) for CPU-only host CTests
// when running without a CUDA device. Production quantization uses CUDA fitq128_encode_f32 (beam + ring 1-opt).
void encode_fitq128_host_test(uint32_t type, const float* src, int ncols, uint8_t* dst);

}  // namespace vx::quant
