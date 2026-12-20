#pragma once

#include <cstdint>

#include "core/ggml_types.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace axd::spec {

enum class DFlashActF16Kind : uint8_t {
  None = 0,
  RawF16,      // Unrotated FP16 activation (NVFP4 / MXFP4 / MXFP8 / F16)
  FitqRot128,  // BS=128 FWHT-rotated FP16 activation (Volta FITQ WMMA)
  VtqRot64,    // 2x64 Quadpair-rotated FP16 activation (VTQ TC)
};

struct DFlashSharedActState {
  DFlashActF16Kind f16 = DFlashActF16Kind::None;
  bool xq_fitq = false;
};

struct DFlashActPrepPlan {
  bool run_quant_act = false;
  bool quant_vtq_r64 = false;
  bool run_cast_raw_f16 = false;
};

inline constexpr bool df_type_is_fitq(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t));
}

inline constexpr bool df_type_is_vtq(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool df_type_is_trellis128(uint32_t t) {
  return df_type_is_fitq(t) || df_type_is_vtq(t);
}

inline constexpr bool df_type_needs_raw_f16(uint32_t t) {
  return vx::quant::nvfp4::is_blackwell_fp(static_cast<int>(t)) ||
         (t == static_cast<uint32_t>(vx::GgmlType::F16));
}

// Computes the minimal activation conversion required before running a linear projection of
// `weight_type` from a shared FP32 buffer `d_in`, updating `st` to reflect the resulting
// `d_x_rot_f16` representation and `d_xq` validity.
inline DFlashActPrepPlan plan_dflash_shared_act(uint32_t weight_type,
                                                bool use_wmma_fp16,
                                                bool fitq_uses_wmma,
                                                bool has_d_xq,
                                                DFlashSharedActState& st) {
  DFlashActPrepPlan plan;
  if (df_type_is_trellis128(weight_type)) {
    const bool is_vtq = df_type_is_vtq(weight_type);
    const DFlashActF16Kind want_f16 =
        use_wmma_fp16
            ? (is_vtq ? DFlashActF16Kind::VtqRot64
                      : (fitq_uses_wmma ? DFlashActF16Kind::FitqRot128 : DFlashActF16Kind::None))
            : DFlashActF16Kind::None;
    const bool need_xq = (!is_vtq && !fitq_uses_wmma && has_d_xq);
    if ((want_f16 != DFlashActF16Kind::None && st.f16 != want_f16) || (need_xq && !st.xq_fitq)) {
      plan.run_quant_act = true;
      plan.quant_vtq_r64 = is_vtq;
      if (want_f16 != DFlashActF16Kind::None) st.f16 = want_f16;
      if (need_xq) st.xq_fitq = true;
    }
    return plan;
  }
  if (df_type_needs_raw_f16(weight_type) && use_wmma_fp16) {
    if (st.f16 != DFlashActF16Kind::RawF16) {
      plan.run_cast_raw_f16 = true;
      st.f16 = DFlashActF16Kind::RawF16;
    }
  }
  return plan;
}

}  // namespace axd::spec
