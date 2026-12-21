#include "quant/dequant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/error.h"
#include "core/ggml_types.h"
#include "quant/fitq.h"
#include "quant/ggml_tables.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace vx::quant {

namespace {

inline uint16_t ggml_rd16(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t ggml_rd32(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
inline float ggml_sgn(uint8_t signs, int j) {
  return 1.0f - 2.0f * static_cast<float>((signs >> j) & 1u);
}
inline const uint8_t* ggml_grid8(const uint64_t* g, int i) {
  return reinterpret_cast<const uint8_t*>(g + i);
}
inline const uint8_t* ggml_grid4(const uint32_t* g, int i) {
  return reinterpret_cast<const uint8_t*>(g + i);
}
inline void ggml_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = static_cast<uint8_t>(q[j] & 63u);
    m = static_cast<uint8_t>(q[j + 4] & 63u);
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

void deq_blk_q4_1(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b)), m = fp16_to_fp32(ggml_rd16(b + 2));
  for (int j = 0; j < 16; ++j) {
    y[j] = static_cast<float>(b[4 + j] & 0xFu) * d + m;
    y[j + 16] = static_cast<float>(b[4 + j] >> 4) * d + m;
  }
}
void deq_blk_q5_0(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  const uint32_t qh = ggml_rd32(b + 2);
  for (int j = 0; j < 16; ++j) {
    const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
    const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
    y[j] = static_cast<float>(static_cast<int>((b[6 + j] & 0xFu) | xh0) - 16) * d;
    y[j + 16] = static_cast<float>(static_cast<int>((b[6 + j] >> 4) | xh1) - 16) * d;
  }
}
void deq_blk_q5_1(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b)), m = fp16_to_fp32(ggml_rd16(b + 2));
  const uint32_t qh = ggml_rd32(b + 4);
  for (int j = 0; j < 16; ++j) {
    const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
    const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
    y[j] = static_cast<float>((b[8 + j] & 0xFu) | xh0) * d + m;
    y[j + 16] = static_cast<float>((b[8 + j] >> 4) | xh1) * d + m;
  }
}
void deq_blk_q8_1(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  for (int j = 0; j < 32; ++j) y[j] = static_cast<float>(static_cast<int8_t>(b[4 + j])) * d;
}
void deq_blk_q1_0(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b)), neg_d = -d;
  for (int j = 0; j < 128; ++j) y[j] = ((b[2 + (j >> 3)] >> (j & 7)) & 1u) ? d : neg_d;
}
void deq_blk_q2_0(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  for (int j = 0; j < 64; ++j) {
    y[j] = static_cast<float>(static_cast<int>((b[2 + j / 4] >> ((j % 4) * 2)) & 3u) - 1) * d;
  }
}
void deq_blk_q2_k(const uint8_t* b, float* y) {
  const uint8_t* sc = b;
  const uint8_t* qs = b + 16;
  const float dall = fp16_to_fp32(ggml_rd16(b + 80));
  const float dmin = fp16_to_fp32(ggml_rd16(b + 82));
  for (int n = 0; n < 2; ++n) {
    for (int j = 0; j < 4; ++j) {
      const int shift = 2 * j;
      for (int l = 0; l < 32; ++l) {
        const uint8_t s = sc[8 * n + 2 * j + (l >> 4)];
        const uint8_t q = static_cast<uint8_t>((qs[32 * n + l] >> shift) & 3u);
        *y++ = dall * static_cast<float>(s & 0xFu) * static_cast<float>(q) - dmin * static_cast<float>(s >> 4);
      }
    }
  }
}
void deq_blk_q3_k(const uint8_t* b, float* y) {
  const uint8_t* hm = b;
  const uint8_t* qs = b + 32;
  const uint8_t* sc = b + 96;
  const float dall = fp16_to_fp32(ggml_rd16(b + 108));
  auto unpack_sc = [&](int is) -> int {
    if (is < 4) return static_cast<int>((sc[is] & 0xFu) | (((sc[is + 8] >> 0) & 3u) << 4));
    if (is < 8) return static_cast<int>((sc[is] & 0xFu) | (((sc[is + 4] >> 2) & 3u) << 4));
    if (is < 12) return static_cast<int>((sc[is - 8] >> 4) | (((sc[is] >> 4) & 3u) << 4));
    return static_cast<int>((sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3u) << 4));
  };
  for (int sub = 0; sub < 8; ++sub) {
    const int n = sub >> 2, j = sub & 3, shift = 2 * j;
    const uint8_t m = static_cast<uint8_t>(1u << sub);
    const float dl0 = dall * static_cast<float>(unpack_sc(2 * sub + 0) - 32);
    const float dl1 = dall * static_cast<float>(unpack_sc(2 * sub + 1) - 32);
    for (int l = 0; l < 32; ++l) {
      const float dl = (l < 16) ? dl0 : dl1;
      const int q = static_cast<int>((qs[32 * n + l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
      *y++ = dl * static_cast<float>(q);
    }
  }
}
void deq_blk_q4_k(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b)), mn = fp16_to_fp32(ggml_rd16(b + 2));
  const uint8_t* sc = b + 4;
  const uint8_t* q = b + 16;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    uint8_t s = 0, m = 0;
    ggml_scale_min_k4(is, sc, s, m);
    const float d1 = d * static_cast<float>(s), m1 = mn * static_cast<float>(m);
    ggml_scale_min_k4(is + 1, sc, s, m);
    const float d2 = d * static_cast<float>(s), m2 = mn * static_cast<float>(m);
    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0xFu) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
    q += 32;
    is += 2;
  }
}
void deq_blk_q5_k(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b)), mn = fp16_to_fp32(ggml_rd16(b + 2));
  const uint8_t* sc = b + 4;
  const uint8_t* qh = b + 16;
  const uint8_t* ql = b + 48;
  int is = 0;
  uint8_t u1 = 1, u2 = 2;
  for (int j = 0; j < 256; j += 64) {
    uint8_t s = 0, m = 0;
    ggml_scale_min_k4(is, sc, s, m);
    const float d1 = d * static_cast<float>(s), m1 = mn * static_cast<float>(m);
    ggml_scale_min_k4(is + 1, sc, s, m);
    const float d2 = d * static_cast<float>(s), m2 = mn * static_cast<float>(m);
    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>((ql[l] & 0xFu) + ((qh[l] & u1) ? 16u : 0u)) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u)) - m2;
    ql += 32;
    is += 2;
    u1 = static_cast<uint8_t>(u1 << 2);
    u2 = static_cast<uint8_t>(u2 << 2);
  }
}
void deq_blk_q6_k(const uint8_t* b, float* y) {
  const uint8_t* ql = b;
  const uint8_t* qh = b + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
  const float d = fp16_to_fp32(ggml_rd16(b + 208));
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      y[l] = d * static_cast<float>(sc[is]) * static_cast<float>(q1);
      y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
      y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
      y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}
void deq_blk_q8_k(const uint8_t* b, float* y) {
  float d = 0.0f;
  std::memcpy(&d, b, sizeof(d));
  for (int j = 0; j < 256; ++j) y[j] = d * static_cast<float>(static_cast<int8_t>(b[4 + j]));
}
void deq_blk_iq1_s(const uint8_t* b, float* y) {
  const float dall = fp16_to_fp32(ggml_rd16(b));
  const uint8_t* qs = b + 2;
  for (int ib = 0; ib < 8; ++ib) {
    const uint16_t qh = ggml_rd16(b + 34 + 2 * ib);
    const float dl = dall * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
    const float delta = (qh & 0x8000u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
    for (int il = 0; il < 4; ++il) {
      const uint32_t idx = qs[4 * ib + il] | (static_cast<uint32_t>((qh >> (3 * il)) & 7u) << 8);
      const uint32_t g = iq1s_grid_gpu[idx];
      for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (g >> (((j & 3) * 8) + ((j >> 2) * 4))) & 0xFu;
        y[j] = dl * (static_cast<float>(nib) + delta);
      }
      y += 8;
    }
  }
}
void deq_blk_iq1_m(const uint8_t* b, float* y) {
  const uint8_t* qs = b;
  const uint8_t* qh = b + 32;
  const uint16_t sc0 = ggml_rd16(b + 48), sc1 = ggml_rd16(b + 50), sc2 = ggml_rd16(b + 52), sc3 = ggml_rd16(b + 54);
  const uint16_t sc[4] = {sc0, sc1, sc2, sc3};
  const uint16_t scale_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
  const float dall = fp16_to_fp32(scale_u16);
  for (int ib = 0; ib < 8; ++ib) {
    const uint16_t s16 = sc[ib >> 1];
    const int sh_base = 6 * (ib & 1);
    for (int il = 0; il < 4; ++il) {
      const float dl = dall * static_cast<float>(2 * ((s16 >> (sh_base + 3 * (il >> 1))) & 7u) + 1);
      const uint8_t qhb = qh[2 * ib + (il >> 1)];
      const float delta = (qhb & (0x08u << (4 * (il & 1)))) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
      const uint32_t idx = qs[4 * ib + il] | (static_cast<uint32_t>((qhb >> (4 * (il & 1))) & 7u) << 8);
      const uint32_t g = iq1s_grid_gpu[idx];
      for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (g >> (((j & 3) * 8) + ((j >> 2) * 4))) & 0xFu;
        y[j] = dl * (static_cast<float>(nib) + delta);
      }
      y += 8;
    }
  }
}
void deq_blk_iq2_xxs(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  const uint8_t* qs = b + 2;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const uint8_t* aux8 = qs + 8 * ib32;
    const uint32_t a1 = ggml_rd32(qs + 8 * ib32 + 4);
    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t* g = ggml_grid8(iq2xxs_grid, aux8[l]);
      const uint8_t signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
      for (int j = 0; j < 8; ++j) y[j] = db * static_cast<float>(g[j]) * ggml_sgn(signs, j);
      y += 8;
    }
  }
}
void deq_blk_iq2_xs(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  const uint8_t* q8 = b + 2;
  const uint8_t* scales = b + 66;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xFu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const uint16_t q = ggml_rd16(q8 + 2 * (4 * ib32 + l));
      const uint8_t* g = ggml_grid8(iq2xs_grid, q & 511u);
      const uint8_t signs = ksigns_iq2xs[q >> 9];
      const float db = (l < 2) ? db0 : db1;
      for (int j = 0; j < 8; ++j) y[j] = db * static_cast<float>(g[j]) * ggml_sgn(signs, j);
      y += 8;
    }
  }
}
void deq_blk_iq2_s(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  const uint8_t* qs = b + 2;
  const uint8_t* qh = b + 66;
  const uint8_t* scales = b + 74;
  const uint8_t* signs = qs + 32;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xFu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const float dl = (l < 2) ? db0 : db1;
      const uint8_t* g = ggml_grid8(iq2s_grid, qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300));
      for (int j = 0; j < 8; ++j) y[j] = dl * static_cast<float>(g[j]) * ggml_sgn(signs[l], j);
      y += 8;
    }
    qs += 4;
    signs += 4;
  }
}
void deq_blk_iq3_xxs(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  const uint8_t* qs = b + 2;
  const uint8_t* sas = b + 66;
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    const uint32_t aux32 = ggml_rd32(sas + 4 * ib32);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
      const uint8_t* g1 = ggml_grid4(iq3xxs_grid, qs[2 * l + 0]);
      const uint8_t* g2 = ggml_grid4(iq3xxs_grid, qs[2 * l + 1]);
      for (int j = 0; j < 4; ++j) {
        y[j + 0] = db * static_cast<float>(g1[j]) * ggml_sgn(signs, j + 0);
        y[j + 4] = db * static_cast<float>(g2[j]) * ggml_sgn(signs, j + 4);
      }
      y += 8;
    }
    qs += 8;
  }
}
void deq_blk_iq3_s(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  const uint8_t* qs = b + 2;
  const uint8_t* qh = b + 66;
  const uint8_t* signs = b + 74;
  const uint8_t* scales = b + 106;
  for (int ib32 = 0; ib32 < 8; ib32 += 2) {
    const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] & 0xFu));
    const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] >> 4));
    for (int half = 0; half < 2; ++half) {
      const float db = half ? db2 : db1;
      for (int l = 0; l < 4; ++l) {
        const uint8_t* g1 = ggml_grid4(iq3s_grid, qs[2 * l + 0] | ((qh[half] << (8 - 2 * l)) & 256));
        const uint8_t* g2 = ggml_grid4(iq3s_grid, qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256));
        for (int j = 0; j < 4; ++j) {
          y[j + 0] = db * static_cast<float>(g1[j]) * ggml_sgn(signs[l], j + 0);
          y[j + 4] = db * static_cast<float>(g2[j]) * ggml_sgn(signs[l], j + 4);
        }
        y += 8;
      }
      qs += 8;
      signs += 4;
    }
    qh += 2;
  }
}
void deq_blk_iq4_nl(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  for (int j = 0; j < 16; ++j) {
    y[j] = d * static_cast<float>(kvalues_iq4nl[b[2 + j] & 0xFu]);
    y[j + 16] = d * static_cast<float>(kvalues_iq4nl[b[2 + j] >> 4]);
  }
}
void deq_blk_iq4_xs(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b));
  const uint16_t sh = ggml_rd16(b + 2);
  const uint8_t* sl = b + 4;
  const uint8_t* qs = b + 8;
  for (int ib = 0; ib < 8; ++ib) {
    const int ls = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
    const float dl = d * static_cast<float>(ls - 32);
    for (int j = 0; j < 16; ++j) {
      y[j] = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0xFu]);
      y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
    }
    y += 32;
    qs += 16;
  }
}
void deq_blk_tq1_0(const uint8_t* b, float* y) {
  static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
  const float d = fp16_to_fp32(ggml_rd16(b + 52));
  for (int j = 0; j < 256; ++j) {
    int byte_idx = 0, digit = 0;
    if (j < 160) {
      byte_idx = j & 31;
      digit = j >> 5;
    } else if (j < 240) {
      byte_idx = 32 + ((j - 160) & 15);
      digit = (j - 160) >> 4;
    } else {
      byte_idx = 48 + ((j - 240) & 3);
      digit = (j - 240) >> 2;
    }
    const uint8_t shifted = static_cast<uint8_t>(b[byte_idx] * kPow3[digit]);
    const int code = static_cast<int>((static_cast<uint16_t>(shifted) * 3u) >> 8) - 1;
    y[j] = d * static_cast<float>(code);
  }
}
void deq_blk_tq2_0(const uint8_t* b, float* y) {
  const float d = fp16_to_fp32(ggml_rd16(b + 64));
  for (int j = 0; j < 256; ++j) {
    const int byte_idx = (j >> 7) * 32 + (j & 31);
    const int shift = 2 * ((j & 127) >> 5);
    const int code = static_cast<int>((b[byte_idx] >> shift) & 3u) - 1;
    y[j] = d * static_cast<float>(code);
  }
}

}  // namespace

float fp16_to_fp32(uint16_t h) {
  return fitq::f16_to_f32(h);
}

uint16_t fp32_to_fp16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    const uint32_t half_bit = 1u << (shift - 1);
    uint32_t sub = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
    return static_cast<uint16_t>(sign | sub);
  }
  if (exp >= 31) {
    if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x800000u) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float bf16_to_fp32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

uint16_t fp32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

bool can_dequant_type(uint32_t type) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q4_0:
    case GgmlType::Q4_1:
    case GgmlType::Q5_0:
    case GgmlType::Q5_1:
    case GgmlType::Q8_0:
    case GgmlType::Q8_1:
    case GgmlType::Q1_0:
    case GgmlType::Q2_0:
    case GgmlType::Q2_K:
    case GgmlType::Q3_K:
    case GgmlType::Q4_K:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K:
    case GgmlType::Q8_K:
    case GgmlType::IQ1_S:
    case GgmlType::IQ1_M:
    case GgmlType::IQ2_XXS:
    case GgmlType::IQ2_XS:
    case GgmlType::IQ2_S:
    case GgmlType::IQ3_XXS:
    case GgmlType::IQ3_S:
    case GgmlType::IQ4_NL:
    case GgmlType::IQ4_XS:
    case GgmlType::TQ1_0:
    case GgmlType::TQ2_0:
    case GgmlType::FITQ_T2:
    case GgmlType::FITQ_T2P5:
    case GgmlType::FITQ_T3:
    case GgmlType::FITQ_T3P5:
    case GgmlType::FITQ_T4:
    case GgmlType::FITQ_T5:
    case GgmlType::VTQ_T2:
    case GgmlType::VTQ_T2P5:
    case GgmlType::VTQ_T3:
    case GgmlType::VTQ_T3P5:
    case GgmlType::VTQ_T4:
    case GgmlType::VTQ_T5:
    case GgmlType::MXFP4:
    case GgmlType::GGML_NVFP4:
    case GgmlType::MXFP8:
      return true;
    default:
      return false;
  }
}

size_t row_bytes(uint32_t type, int ncols) {
  if (ncols < 0) fail("quant::row_bytes: negative ncols={}", ncols);
  auto ti = ggml_type_info(type);
  if (!ti.has_value()) fail("quant::row_bytes: unknown ggml type {}", type);
  if (static_cast<uint32_t>(ncols) % ti->block_elems != 0) {
    fail("quant::row_bytes: ncols={} is not divisible by block_elems={} for {}",
         ncols, ti->block_elems, ti->name);
  }
  return (static_cast<size_t>(ncols) / ti->block_elems) * ti->block_bytes;
}

void dequant_row(uint32_t type, const uint8_t* src, int ncols, float* dst) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::F32: {
      std::memcpy(dst, src, static_cast<size_t>(ncols) * sizeof(float));
      return;
    }
    case GgmlType::F16: {
      for (int i = 0; i < ncols; ++i) {
        dst[i] = fp16_to_fp32(fitq::rd_u16_le(src + 2 * static_cast<size_t>(i)));
      }
      return;
    }
    case GgmlType::BF16: {
      for (int i = 0; i < ncols; ++i) {
        dst[i] = bf16_to_fp32(fitq::rd_u16_le(src + 2 * static_cast<size_t>(i)));
      }
      return;
    }
    case GgmlType::Q8_0: {
      if (ncols % 32 != 0) fail("dequant_row Q8_0: ncols={} % 32 != 0", ncols);
      const int nb = ncols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 34;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int j = 0; j < 32; ++j) {
          dst[b * 32 + j] = static_cast<float>(qs[j]) * d;
        }
      }
      return;
    }
    case GgmlType::Q4_0: {
      if (ncols % 32 != 0) fail("dequant_row Q4_0: ncols={} % 32 != 0", ncols);
      const int nb = ncols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
          const int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
          const int hi = static_cast<int>(qs[j] >> 4) - 8;
          dst[b * 32 + j] = static_cast<float>(lo) * d;
          dst[b * 32 + j + 16] = static_cast<float>(hi) * d;
        }
      }
      return;
    }
    case GgmlType::FITQ_T2: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T2: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t2(src + static_cast<size_t>(b) * 34, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T2P5: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T2P5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t2p5(src + static_cast<size_t>(b) * 42, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T3: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T3: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t3(src + static_cast<size_t>(b) * 50, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T3P5: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T3P5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t3p5(src + static_cast<size_t>(b) * 58, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T4: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T4: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t4(src + static_cast<size_t>(b) * 66, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T5: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t5(src + static_cast<size_t>(b) * 82, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T2: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T2: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t2(src + static_cast<size_t>(b) * 34, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T2P5: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T2P5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t2p5(src + static_cast<size_t>(b) * 42, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T3: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T3: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t3(src + static_cast<size_t>(b) * 50, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T3P5: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T3P5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t3p5(src + static_cast<size_t>(b) * 58, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T4: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T4: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t4(src + static_cast<size_t>(b) * 66, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T5: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t5(src + static_cast<size_t>(b) * 82, dst + b * 128);
      }
      return;
    }
    case GgmlType::GGML_NVFP4: {
      if (ncols % 64 != 0) fail("dequant_row GGML_NVFP4: ncols={} % 64 != 0", ncols);
      for (int b = 0; b < ncols / 64; ++b) {
        nvfp4::decode_block_nvfp4(src + static_cast<size_t>(b) * 36, 1.0f, dst + b * 64);
      }
      return;
    }
    case GgmlType::MXFP4: {
      if (ncols % 32 != 0) fail("dequant_row MXFP4: ncols={} % 32 != 0", ncols);
      for (int b = 0; b < ncols / 32; ++b) {
        nvfp4::decode_block_mxfp4(src + static_cast<size_t>(b) * 17, dst + b * 32);
      }
      return;
    }
    case GgmlType::MXFP8: {
      if (ncols % 32 != 0) fail("dequant_row MXFP8: ncols={} % 32 != 0", ncols);
      for (int b = 0; b < ncols / 32; ++b) {
        nvfp4::decode_block_mxfp8(src + static_cast<size_t>(b) * 33, dst + b * 32);
      }
      return;
    }
    default: {
      void (*blk_fn)(const uint8_t*, float*) = nullptr;
      switch (static_cast<GgmlType>(type)) {
        case GgmlType::Q4_1: blk_fn = deq_blk_q4_1; break;
        case GgmlType::Q5_0: blk_fn = deq_blk_q5_0; break;
        case GgmlType::Q5_1: blk_fn = deq_blk_q5_1; break;
        case GgmlType::Q8_1: blk_fn = deq_blk_q8_1; break;
        case GgmlType::Q1_0: blk_fn = deq_blk_q1_0; break;
        case GgmlType::Q2_0: blk_fn = deq_blk_q2_0; break;
        case GgmlType::Q2_K: blk_fn = deq_blk_q2_k; break;
        case GgmlType::Q3_K: blk_fn = deq_blk_q3_k; break;
        case GgmlType::Q4_K: blk_fn = deq_blk_q4_k; break;
        case GgmlType::Q5_K: blk_fn = deq_blk_q5_k; break;
        case GgmlType::Q6_K: blk_fn = deq_blk_q6_k; break;
        case GgmlType::Q8_K: blk_fn = deq_blk_q8_k; break;
        case GgmlType::IQ1_S: blk_fn = deq_blk_iq1_s; break;
        case GgmlType::IQ1_M: blk_fn = deq_blk_iq1_m; break;
        case GgmlType::IQ2_XXS: blk_fn = deq_blk_iq2_xxs; break;
        case GgmlType::IQ2_XS: blk_fn = deq_blk_iq2_xs; break;
        case GgmlType::IQ2_S: blk_fn = deq_blk_iq2_s; break;
        case GgmlType::IQ3_XXS: blk_fn = deq_blk_iq3_xxs; break;
        case GgmlType::IQ3_S: blk_fn = deq_blk_iq3_s; break;
        case GgmlType::IQ4_NL: blk_fn = deq_blk_iq4_nl; break;
        case GgmlType::IQ4_XS: blk_fn = deq_blk_iq4_xs; break;
        case GgmlType::TQ1_0: blk_fn = deq_blk_tq1_0; break;
        case GgmlType::TQ2_0: blk_fn = deq_blk_tq2_0; break;
        default:
          fail("dequant_row: unsupported ggml type {}", type);
      }
      const auto ti = ggml_type_info(type);
      if (!ti.has_value() || ncols < 0 || (static_cast<uint32_t>(ncols) % ti->block_elems) != 0) {
        fail("dequant_row {}: ncols={} misaligned with block_elems={}",
             ggml_type_name(type), ncols, ti.has_value() ? ti->block_elems : 0u);
      }
      const int nb = ncols / static_cast<int>(ti->block_elems);
      for (int b = 0; b < nb; ++b) {
        blk_fn(src + static_cast<size_t>(b) * ti->block_bytes, dst + static_cast<size_t>(b) * ti->block_elems);
      }
      return;
    }
  }
}

void dequant_row_scaled(uint32_t type, const uint8_t* src, int ncols, float scale2, float* dst) {
  if (static_cast<GgmlType>(type) == GgmlType::GGML_NVFP4) {
    if (ncols % 64 != 0) fail("dequant_row_scaled GGML_NVFP4: ncols={} % 64 != 0", ncols);
    for (int b = 0; b < ncols / 64; ++b) {
      nvfp4::decode_block_nvfp4(src + static_cast<size_t>(b) * 36, scale2, dst + b * 64);
    }
    return;
  }
  dequant_row(type, src, ncols, dst);
  if (scale2 != 1.0f) {
    for (int i = 0; i < ncols; ++i) dst[i] *= scale2;
  }
}

void quantize_row_q8_0(const float* src, int ncols, uint8_t* dst) {
  if (ncols % 32 != 0) fail("quantize_row_q8_0: ncols={} % 32 != 0", ncols);
  const int nb = ncols / 32;
  for (int b = 0; b < nb; ++b) {
    const float* x = src + b * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const uint16_t dh = fp32_to_fp16(d);
    const float df = fp16_to_fp32(dh);
    const float id = (df > 0.0f) ? (1.0f / df) : 0.0f;
    uint8_t* blk = dst + static_cast<size_t>(b) * 34;
    blk[0] = static_cast<uint8_t>(dh & 0xFFu);
    blk[1] = static_cast<uint8_t>(dh >> 8);
    int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
    for (int j = 0; j < 32; ++j) {
      int q = static_cast<int>(std::nearbyint(x[j] * id));
      q = std::clamp(q, -127, 127);
      qs[j] = static_cast<int8_t>(q);
    }
  }
}

namespace {

template <int TYPE>
void encode_blk_host_1opt(const float* x128, uint8_t* out_blk) {
  using Tr = fitq::Traits<TYPE>;
  float rot[128];
  std::memcpy(rot, x128, sizeof(rot));
  fitq::rot128_fwd(rot);

  double sq = 0.0;
  for (int i = 0; i < 128; ++i) sq += static_cast<double>(rot[i]) * rot[i];
  const float rms = static_cast<float>(std::sqrt(sq / 128.0));
  float d = rms * Tr::kDefaultUnit;
  if (d < 6.0e-8f) {
    std::memset(out_blk, 0, Tr::kBlockBytes);
    return;
  }

  uint32_t w[Tr::kW128] = {};
  // Seed pseudo-random bits deterministically from input sign pattern, then 3 rounds of bit-flip coordinate descent.
  for (int i = 0; i < Tr::kW128; ++i) {
    uint32_t seed = 0x9E3779B9u ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
    for (int k = 0; k < 4; ++k) {
      uint32_t bits = 0;
      std::memcpy(&bits, &rot[(i * 4 + k) & 127], 4);
      seed ^= bits + 0x9E3779B9u + (seed << 6) + (seed >> 2);
    }
    w[i] = seed;
  }

  auto eval_mse = [&](const uint32_t* cw, float scale) -> double {
    double err = 0.0;
    for (int t = 0; t < 32; ++t) {
      const uint32_t q = Tr::decode_step(cw, t);
      for (int v = 0; v < 4; ++v) {
        const float qf = (static_cast<float>((q >> (8 * v)) & 0xFFu) - Tr::kCentre) * scale;
        const double df = static_cast<double>(rot[4 * t + v]) - qf;
        err += df * df;
      }
    }
    return err;
  };

  // Coarse bits only in coordinate pass; fine bits solved analytically if TYPE >= FITQ_T3P5.
  const int coarse_words = (TYPE == fitq::kFITQ_T3P5) ? 6 :
                           ((TYPE == fitq::kFITQ_T4 || TYPE == fitq::kFITQ_T5) ? 8 : Tr::kW128);
  auto solve_fine = [&]() {
    if constexpr (TYPE == fitq::kFITQ_T3P5 || TYPE == fitq::kFITQ_T4) {
      for (int i = 0; i < 8; ++i) w[coarse_words + i] = 0u;
      for (int t = 0; t < 32; ++t) {
        const uint32_t q0 = Tr::decode_step(w, t);
        uint32_t fpack = 0u;
        for (int v = 0; v < 4; ++v) {
          const float base = static_cast<float>((q0 >> (8 * v)) & 0xFFu) - Tr::kCentre;
          const float target = rot[4 * t + v] / d;
          int fv = static_cast<int>(std::nearbyint((target - base) * 0.25f));
          fv = std::clamp(fv, 0, 3);
          fpack |= static_cast<uint32_t>(fv) << (8 * v);
        }
        // Pack 2-bit fine codes for step t into w[coarse_words + (t >> 2)].
        uint32_t word_bits = 0u;
        for (int v = 0; v < 4; ++v) {
          word_bits |= ((fpack >> (8 * v)) & 3u) << (8 * v + 2 * (t & 3));
        }
        w[coarse_words + (t >> 2)] |= word_bits;
      }
    } else if constexpr (TYPE == fitq::kFITQ_T5) {
      uint32_t* wf = w + 8;
      for (int i = 0; i < 12; ++i) wf[i] = 0u;
      for (int t = 0; t < 32; ++t) {
        const uint32_t q0 = Tr::decode_step(w, t);
        uint32_t fv4 = 0u;
        for (int v = 0; v < 4; ++v) {
          const float base = static_cast<float>((q0 >> (8 * v)) & 0xFFu) - Tr::kCentre;
          const float target = rot[4 * t + v] / d;
          int fv = static_cast<int>(std::nearbyint((target - base) / 7.0f));
          fv = std::clamp(fv, 0, 7);
          fv4 |= static_cast<uint32_t>(fv) << (8 * v);
        }
        const int g = t >> 3;
        const int s = t & 7;
        switch (s) {
          case 0: wf[3 * g + 0] |= fv4 & 0x07070707u; break;
          case 1: wf[3 * g + 0] |= (fv4 & 0x07070707u) << 3; break;
          case 2: wf[3 * g + 1] |= fv4 & 0x07070707u; break;
          case 3: wf[3 * g + 1] |= (fv4 & 0x07070707u) << 3; break;
          case 4: wf[3 * g + 2] |= fv4 & 0x07070707u; break;
          case 5: wf[3 * g + 2] |= (fv4 & 0x07070707u) << 3; break;
          case 6:
            wf[3 * g + 0] |= (fv4 & 0x03030303u) << 6;
            wf[3 * g + 1] |= (fv4 & 0x04040404u) << 4;
            break;
          default:
            wf[3 * g + 1] |= (fv4 & 0x01010101u) << 7;
            wf[3 * g + 2] |= (fv4 & 0x06060606u) << 5;
            break;
        }
      }
    }
  };

  solve_fine();
  double best = eval_mse(w, d);
  for (int round = 0; round < 2; ++round) {
    for (int wi = 0; wi < coarse_words; ++wi) {
      for (int bit = 0; bit < 32; ++bit) {
        w[wi] ^= (1u << bit);
        solve_fine();
        const double cand = eval_mse(w, d);
        if (cand < best) {
          best = cand;
        } else {
          w[wi] ^= (1u << bit);
        }
      }
    }
    solve_fine();
  }

  // Least-squares FP16 scale refit.
  double xy = 0.0, yy = 0.0;
  for (int t = 0; t < 32; ++t) {
    const uint32_t q = Tr::decode_step(w, t);
    for (int v = 0; v < 4; ++v) {
      const double y = static_cast<double>((q >> (8 * v)) & 0xFFu) - Tr::kCentre;
      xy += static_cast<double>(rot[4 * t + v]) * y;
      yy += y * y;
    }
  }
  const float d_opt = (yy > 1e-20 && xy > 0.0) ? static_cast<float>(xy / yy) : d;
  const uint16_t dh = fp32_to_fp16(d_opt);
  out_blk[0] = static_cast<uint8_t>(dh & 0xFFu);
  out_blk[1] = static_cast<uint8_t>(dh >> 8);
  for (int i = 0; i < Tr::kW128; ++i) {
    out_blk[2 + 4 * i + 0] = static_cast<uint8_t>(w[i] & 0xFFu);
    out_blk[2 + 4 * i + 1] = static_cast<uint8_t>((w[i] >> 8) & 0xFFu);
    out_blk[2 + 4 * i + 2] = static_cast<uint8_t>((w[i] >> 16) & 0xFFu);
    out_blk[2 + 4 * i + 3] = static_cast<uint8_t>((w[i] >> 24) & 0xFFu);
  }
}

}  // namespace

void encode_fitq128_host_test(uint32_t type, const float* src, int ncols, uint8_t* dst) {
  if (ncols % 128 != 0) fail("encode_fitq128_host_test: ncols={} % 128 != 0", ncols);
  const int nb = ncols / 128;
  for (int b = 0; b < nb; ++b) {
    switch (type) {
      case fitq::kFITQ_T2: encode_blk_host_1opt<fitq::kFITQ_T2>(src + b * 128, dst + static_cast<size_t>(b) * 34); break;
      case fitq::kFITQ_T2P5: encode_blk_host_1opt<fitq::kFITQ_T2P5>(src + b * 128, dst + static_cast<size_t>(b) * 42); break;
      case fitq::kFITQ_T3: encode_blk_host_1opt<fitq::kFITQ_T3>(src + b * 128, dst + static_cast<size_t>(b) * 50); break;
      case fitq::kFITQ_T3P5: encode_blk_host_1opt<fitq::kFITQ_T3P5>(src + b * 128, dst + static_cast<size_t>(b) * 58); break;
      case fitq::kFITQ_T4: encode_blk_host_1opt<fitq::kFITQ_T4>(src + b * 128, dst + static_cast<size_t>(b) * 66); break;
      case fitq::kFITQ_T5: encode_blk_host_1opt<fitq::kFITQ_T5>(src + b * 128, dst + static_cast<size_t>(b) * 82); break;
      default: fail("encode_fitq128_host_test: unsupported type={}", type);
    }
  }
}

}  // namespace vx::quant
