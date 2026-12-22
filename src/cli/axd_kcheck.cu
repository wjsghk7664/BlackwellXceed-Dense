#include "cli/axd_kcheck.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/ggml_types.h"
#include "engine/hybrid_engine.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_tp2_nvlink.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "plan/dense_planner.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/fitq_encoder_128.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"
#include "ref/dense_ref.h"
#include "spec/speculative.h"

namespace axd::cli {

namespace {

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 0.0;
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 0.0;
    ab += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  if (!std::isfinite(ab) || !std::isfinite(aa) || !std::isfinite(bb)) return 0.0;
  if (aa <= 1e-30 && bb <= 1e-30) return 1.0;
  if (aa <= 1e-30 || bb <= 1e-30) return 0.0;
  return ab / (std::sqrt(aa) * std::sqrt(bb));
}

double kl_divergence_logits(const float* p_logits, const float* q_logits, int V) {
  float mp = -1e38f, mq = -1e38f;
  for (int i = 0; i < V; ++i) {
    mp = std::max(mp, p_logits[i]);
    mq = std::max(mq, q_logits[i]);
  }
  double sp = 0.0, sq = 0.0;
  for (int i = 0; i < V; ++i) {
    sp += std::exp(static_cast<double>(p_logits[i] - mp));
    sq += std::exp(static_cast<double>(q_logits[i] - mq));
  }
  const double log_zp = mp + std::log(sp);
  const double log_zq = mq + std::log(sq);
  double kl = 0.0;
  for (int i = 0; i < V; ++i) {
    const double lp = p_logits[i] - log_zp;
    const double lq = q_logits[i] - log_zq;
    const double p = std::exp(lp);
    if (p > 1e-15) kl += p * (lp - lq);
  }
  return std::max(0.0, kl);
}

}  // namespace

int run_gpu_kcheck(int device) {
  int failures = 0;
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaSetDevice(%d) failed\n", device);
    return 1;
  }
  cudaDeviceProp prop{};
  (void)cudaGetDeviceProperties(&prop, device);
  std::printf("================================================================================\n");
  std::printf(" BlackwellXceed-Dense Hardware & Kernel Verification (`bxd kcheck`)\n");
  std::printf(" Device %d: %s (sm_%d%d, %zu MiB VRAM, AVX2=%s)\n",
              device, prop.name, prop.major, prop.minor,
              prop.totalGlobalMem / (1024 * 1024),
              kern::cpu::host_has_avx2_fma() ? "ON" : "OFF");
  std::printf("================================================================================\n");

  std::mt19937 rng(1337);
  std::normal_distribution<float> nd(0.0f, 0.05f);

  // ---- Suite 1: All 6 FITQ-128 Tiers (Encoder SQNR + AVX2 Bit-Invariance + Volta sm_70 FP16 WMMA + dp4a + sm_86 IMMA) ----
  const int N = 128;
  const int K = 512;
  const int M = 16;
  std::vector<float> w_f32(static_cast<size_t>(N) * K);
  std::vector<float> x_f32(static_cast<size_t>(M) * K);
  for (float& v : w_f32) v = nd(rng);
  for (float& v : x_f32) v = nd(rng) * 8.0f;

  float *d_x = nullptr, *d_y_imma = nullptr, *d_y_wmma = nullptr, *d_y_dp4a = nullptr, *d_y_exact = nullptr, *d_x_rot = nullptr, *d_x_sum = nullptr;
  __half* d_x_rot_f16 = nullptr;
  kern::gpu::FitqAct128* d_xq = nullptr;
  (void)cudaMalloc(&d_x, x_f32.size() * sizeof(float));
  (void)cudaMalloc(&d_y_imma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_wmma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_dp4a, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_exact, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_xq, static_cast<size_t>(M) * (K / 128) * sizeof(kern::gpu::FitqAct128));
  (void)cudaMalloc(&d_x_rot, static_cast<size_t>(M) * K * sizeof(float));
  (void)cudaMalloc(&d_x_sum, static_cast<size_t>(M) * (K / 128) * sizeof(float));
  (void)cudaMalloc(&d_x_rot_f16, static_cast<size_t>(M) * K * sizeof(__half));
  (void)cudaMemcpy(d_x, x_f32.data(), x_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
  kern::gpu::launch_quantize_fitq_act(nullptr, d_x, K, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16);

  const uint32_t fitq_types[6] = {58, 59, 60, 61, 62, 63};
  const double min_sqnr[6] = {9.5, 12.0, 14.8, 18.0, 21.0, 26.8};

  for (int ti = 0; ti < 6; ++ti) {
    const uint32_t tp = fitq_types[ti];
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    const int rc = fitq128_encode_f32(device, static_cast<int>(tp), w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    // Golden reference dequantized matmul (+ CPU SQNR cross-check!)
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> row_deq(static_cast<size_t>(K));
    double cpu_err2 = 0.0, cpu_sig2 = 0.0;
    for (int r = 0; r < N; ++r) {
      vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K, row_deq.data());
      for (int k = 0; k < K; ++k) {
        const double wv = w_f32[static_cast<size_t>(r) * K + k];
        const double dv = row_deq[k] - wv;
        cpu_err2 += dv * dv;
        cpu_sig2 += wv * wv;
      }
      for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(row_deq[k]) * x_f32[static_cast<size_t>(m) * K + k];
        y_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
      }
    }
    const double cpu_sqnr = (cpu_err2 > 1e-30) ? (10.0 * std::log10(cpu_sig2 / cpu_err2)) : 99.0;

    // CPU AVX2 M=16 batched vs M=1 row-by-row strict bit invariance (BOTH Exact FP32 FMA & Fast vpmaddubsw INT8!)
    std::vector<float> y_avx_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_avx_m1(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m1(static_cast<size_t>(M) * N, 0.0f);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_avx_m16.data(), N, false, /*exact_fp32=*/true);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_i8_m16.data(), N, false, /*exact_fp32=*/false);
    for (int m = 0; m < M; ++m) {
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_avx_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/true);
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_i8_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/false);
    }
    float max_batch_invar_diff = 0.0f;
    float max_avx_vs_ref_diff = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_avx_m16[i] - y_avx_m1[i]));
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_i8_m16[i] - y_i8_m1[i]));
      max_avx_vs_ref_diff = std::max(max_avx_vs_ref_diff, std::fabs(y_avx_m16[i] - y_ref[i]));
    }
    const double cos_avx_i8 = cosine_similarity(y_i8_m16, y_ref);

    // GPU Exact FP32, dp4a, and sm_86 INT8 IMMA Tensor Core (mma.m16n8k32.u8.s8)
    uint8_t* d_w = nullptr;
    uint8_t* d_w_sp = nullptr;
    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(tp, w_q.data(), rb, w_sp.data(), N, K / 128);
    (void)cudaMalloc(&d_w, w_q.size() + 64);
    (void)cudaMalloc(&d_w_sp, w_sp.size() + 64);
    (void)cudaMemset(d_w + w_q.size(), 0, 64);
    (void)cudaMemset(d_w_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(d_w, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);

    float *d_y_sp_m16 = nullptr, *d_y_sp_m1 = nullptr;
    (void)cudaMalloc(&d_y_sp_m16, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp_m1, static_cast<size_t>(M) * N * sizeof(float));

    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_exact, N, false, /*exact_fp32=*/true, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_dp4a, N, false, /*exact_fp32=*/false, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_imma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_wmma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true);
    // FITQ-SP + Volta m8n8k4 Tensor Core: M=16 (NP=2) vs 16 x M=1 (NP=1) strict batch invariance!
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K, d_x, K, nullptr, nullptr, nullptr,
                                        M, d_y_sp_m16, N, false, false, true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    for (int m = 0; m < M; ++m) {
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K,
                                          d_x + static_cast<size_t>(m) * K, K, nullptr, nullptr, nullptr,
                                          1, d_y_sp_m1 + static_cast<size_t>(m) * N, N,
                                          false, false, true, d_x_rot_f16 + static_cast<size_t>(m) * K,
                                          /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    }
    (void)cudaDeviceSynchronize();

    std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_imma(y_ref.size()), h_wmma(y_ref.size());
    std::vector<float> h_sp_m16(y_ref.size()), h_sp_m1(y_ref.size());
    (void)cudaMemcpy(h_exact.data(), d_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_dp4a.data(), d_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_imma.data(), d_y_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_wmma.data(), d_y_wmma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m16.data(), d_y_sp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m1.data(), d_y_sp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaFree(d_w);
    (void)cudaFree(d_w_sp);
    (void)cudaFree(d_y_sp_m16);
    (void)cudaFree(d_y_sp_m1);

    float max_gpu_exact_diff = 0.0f;
    float max_sp_vs_ref_diff = 0.0f;
    float max_sp_invar_diff = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_gpu_exact_diff = std::max(max_gpu_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
      max_sp_vs_ref_diff = std::max(max_sp_vs_ref_diff, std::fabs(h_sp_m16[i] - y_ref[i]));
      max_sp_invar_diff = std::max(max_sp_invar_diff, std::fabs(h_sp_m16[i] - h_sp_m1[i]));
    }
    const double cos_tc = cosine_similarity(h_imma, y_ref);
    const double cos_wmma = cosine_similarity(h_wmma, y_ref);
    const double cos_sp = cosine_similarity(h_sp_m16, y_ref);

    const bool ok = (rc == 0) &&
                    (sqnr >= min_sqnr[ti]) &&
                    (max_batch_invar_diff == 0.0f) &&
                    (max_avx_vs_ref_diff < 1e-4f) &&
                    (cos_avx_i8 > 0.99992) &&
                    (max_gpu_exact_diff < 1e-4f) &&
                    (cos_tc > 0.99992) &&
                    (cos_wmma > 0.999995) &&
                    (cos_sp > 0.999995) &&
                    (max_sp_invar_diff == 0.0f);
    if (!ok) {
      ++failures;
      const uint16_t d0 = static_cast<uint16_t>(w_q[0]) | (static_cast<uint16_t>(w_q[1]) << 8);
      std::printf("   [DIAG] cpu_SQNR=%.2f dB, blk0_d_bits=0x%04x, w_f32[0]=%.4f, deq[0]=%.4f\n",
                  cpu_sqnr, static_cast<unsigned>(d0), w_f32[0], row_deq[0]);
    }
    std::printf(" [%s] %-10s SQNR=%5.2f dB | FITQ-SP-m8n8k4 cos=%.7f (err=%.1e, M1/M16_diff=%.1e) | TC cos=%.7f\n",
                ok ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                sqnr, cos_sp, max_sp_vs_ref_diff, max_sp_invar_diff, cos_tc);
  }

  // Also test M = 140 Strip-Unpacked Prefill Tensor Core (`k_wmma_gemm_f16_sm70` 128x128x32 & `k_imma_gemm_u8_sm86` 64x64)!
  {
    const int M_pf = 140;  // Non-multiple of 128 & 64 to exercise boundary predicates + multi-strip unpacking!
    std::vector<float> x_pf(static_cast<size_t>(M_pf) * K);
    for (float& v : x_pf) v = nd(rng) * 5.0f;
    const size_t rb = vx::quant::row_bytes(62, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    (void)fitq128_encode_f32(device, 62, w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(62, w_q.data(), rb, w_sp.data(), N, K / 128);

    float *dx64 = nullptr, *dy64 = nullptr, *dy64_wmma = nullptr;
    __half* dxr64 = nullptr;
    kern::gpu::FitqAct128* dxq64 = nullptr;
    uint8_t *dw64 = nullptr, *dw64_sp = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_b = static_cast<size_t>(K) * sizeof(__half) * 128;
    (void)cudaMalloc(&dx64, x_pf.size() * sizeof(float));
    (void)cudaMalloc(&dy64, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dy64_wmma, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dxq64, static_cast<size_t>(M_pf) * (K / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dxr64, x_pf.size() * sizeof(__half));
    (void)cudaMalloc(&dw64, w_q.size() + 64);
    (void)cudaMalloc(&dw64_sp, w_sp.size() + 64);
    (void)cudaMalloc(&d_scratch, scratch_b);
    (void)cudaMemset(dw64 + w_q.size(), 0, 64);
    (void)cudaMemset(dw64_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(dx64, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dx64, K, M_pf, K, dxq64, nullptr, nullptr, dxr64);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64, rb, N, K, dx64, K, dxq64, nullptr, nullptr,
                                        M_pf, dy64, N, false, false, true, dxr64, /*force_wmma_fp16=*/false,
                                        d_scratch, scratch_b, /*fitq_sp=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, nullptr, nullptr, nullptr,
                                        M_pf, dy64_wmma, N, false, false, true, dxr64, /*force_wmma_fp16=*/true,
                                        d_scratch, scratch_b, /*fitq_sp=*/true);
    (void)cudaDeviceSynchronize();
    std::vector<float> hy64(static_cast<size_t>(M_pf) * N), hy64_wmma(static_cast<size_t>(M_pf) * N), href64(static_cast<size_t>(M_pf) * N);
    (void)cudaMemcpy(hy64.data(), dy64, hy64.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hy64_wmma.data(), dy64_wmma, hy64_wmma.size() * sizeof(float), cudaMemcpyDeviceToHost);
    kern::cpu::dense_linear_cpu(62, w_q.data(), rb, 0, N, K, x_pf.data(), K, M_pf, href64.data(), N, false, /*exact_fp32=*/true);
    const double cos64 = cosine_similarity(hy64, href64);
    const double cos64_wmma = cosine_similarity(hy64_wmma, href64);
    const bool ok64 = (cos64 > 0.99992) && (cos64_wmma > 0.999995);
    if (!ok64) ++failures;
    std::printf(" [%s] FITQ-SP Strip-Unpacked Prefill Tensor Core (M=%d): Volta cuBLAS/WMMA-sm70 cos=%.7f | Ampere IMMA cos=%.7f\n",
                ok64 ? "PASS" : "FAIL", M_pf, cos64_wmma, cos64);
    (void)cudaFree(dx64); (void)cudaFree(dy64); (void)cudaFree(dy64_wmma);
    (void)cudaFree(dxq64); (void)cudaFree(dxr64); (void)cudaFree(dw64); (void)cudaFree(dw64_sp); (void)cudaFree(d_scratch);
  }

  (void)cudaFree(d_x); (void)cudaFree(d_y_imma); (void)cudaFree(d_y_wmma); (void)cudaFree(d_y_dp4a);
  (void)cudaFree(d_y_exact); (void)cudaFree(d_xq); (void)cudaFree(d_x_rot); (void)cudaFree(d_x_sum); (void)cudaFree(d_x_rot_f16);

  // ---- Suite 2: End-to-End Heterogeneous Gemma-4-Topology 3-Way Hybrid + SWA Ring Wrap + B=16 Speculative Tree ----
  {
    // 4 layers: L0, L1 Local SWA (window=8, D=256), L2, L3 Global Unified K==V (D=512, p-RoPE=128), GeGLU, 4-Norm, QK-Norm!
    // n_ff = 1536 (12 FITQ-128 blocks -> forced 3-Way split: 4 VRAM blocks + 4 PCIe DMA blocks + 4 CPU AVX2 blocks!)
    auto synth = ref::make_synthetic_gemma4_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                 /*fitq_type=*/62, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan forced_plan{};
    forced_plan.attn_layers_in_vram = synth.spec.n_layer;
    forced_plan.pinned_head_vram_bytes = synth.spec.bytes_head + synth.spec.bytes_norms;
    forced_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      forced_plan.layers[l].layer_idx = l;
      forced_plan.layers[l].attn_in_vram = true;
      forced_plan.layers[l].total_ffn_blocks128 = 12;
      forced_plan.layers[l].vram_ffn_blocks128 = 4;  // 512 neurons Static GPU VRAM
      forced_plan.layers[l].dma_ffn_blocks128 = 4;   // 512 neurons Async PCIe Ping-Pong H2D DMA
      forced_plan.layers[l].cpu_ffn_blocks128 = 4;   // 512 neurons Multi-Core 8-Wide AVX2 Zero-Copy
    }

    // 2a) Golden CPU FP32 vs v0.2 3-Way Hybrid Engine (INT8 KV + Dual-NUMA vpmaddubsw INT8-AVX2 + Exact Gemma-4 v_norm/layer_scalar!)
    ref::GoldenCpuReference golden(synth, 128, /*kv_int8=*/true);
    engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = 128;
    ecfg.cpu_threads = 4;
    ecfg.exact_fp32_fitq = false;  // Fast INT8 IMMA / dp4a + vpmaddubsw INT8-AVX2 + INT8 KV mode!
    ecfg.allow_imma = true;
    engine::HybridDenseEngine eng(synth, forced_plan, ecfg);

    const std::vector<int32_t> seq_tokens = {
        3, 17, 42, 9, 17, 42, 9, 88, 17, 42, 9, 88, 5, 19, 23, 64, 17, 42, 9, 88, 5, 19, 101, 77
    };
    double max_kl = 0.0;
    int greedy_matches = 0;
    std::vector<float> ref_logits(256), hyb_logits(256);
    for (size_t t = 0; t < seq_tokens.size(); ++t) {
      golden.forward_token(seq_tokens[t], ref_logits.data());
      const int32_t hyb_top = eng.decode_one(seq_tokens[t], hyb_logits.data());
      const int32_t ref_top = static_cast<int32_t>(
          std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
      if (hyb_top == ref_top) ++greedy_matches;
      max_kl = std::max(max_kl, kl_divergence_logits(ref_logits.data(), hyb_logits.data(), 256));
    }
    const bool ok_gold = (max_kl < 1.5e-3) && (greedy_matches >= static_cast<int>(seq_tokens.size()) - 1);
    if (!ok_gold) ++failures;
    std::printf(" [%s] 3-Way Hybrid Gemma-4 (SWA Ring Wrap + Global K==V + p-RoPE + 4-Norm + GeGLU): max_KL=%.2e, greedy=%d/%zu\n",
                ok_gold ? "PASS" : "FAIL", max_kl, greedy_matches, seq_tokens.size());

    // 2b) Chunked Prefill (M=24 > 16 -> triggers double-buffered H2D streaming of CPU FFN slab into Volta WMMA / Ampere IMMA!)
    eng.reset_kv();
    std::vector<float> pf_logits(256);
    const int32_t pf_top = eng.prefill(seq_tokens, pf_logits.data());
    const double pf_kl = kl_divergence_logits(hyb_logits.data(), pf_logits.data(), 256);
    const double pf_gold_kl = kl_divergence_logits(ref_logits.data(), pf_logits.data(), 256);
    const int32_t seq_top = static_cast<int32_t>(
        std::max_element(hyb_logits.begin(), hyb_logits.end()) - hyb_logits.begin());
    const bool ok_pf = (pf_kl < 5e-4) && (pf_gold_kl < 1e-3) && (pf_top == seq_top);
    if (!ok_pf) ++failures;
    std::printf(" [%s] Double-Buffered H2D + Tensor-Core Prefill Parity: KL=%.2e (gold=%.2e), top1=%d (expected %d)\n",
                ok_pf ? "PASS" : "FAIL", pf_kl, pf_gold_kl, pf_top, seq_top);

    // 2b-2) VRAM-Gated GeGLU Router + Transposed W_down^T Sparse Mode (`skip_ratio = 0.0` lossless & `0.45` sparse!)
    plan::SplitPlan router_plan = forced_plan;
    router_plan.opts.cpu_geglu_skip_ratio = 0.0;  // First verify transposed W_down^T + VRAM Gate Router at 0% skip!
    for (auto& lp : router_plan.layers) lp.cpu_gate_in_vram = true;
    engine::HybridDenseEngine eng_router(synth, router_plan, ecfg);
    std::vector<float> router_logits(256);
    int32_t router_top = 0;
    for (int32_t tk : seq_tokens) router_top = eng_router.decode_one(tk, router_logits.data());
    const double router_kl = kl_divergence_logits(hyb_logits.data(), router_logits.data(), 256);
    const bool ok_router = (router_kl < 1.5e-3) && (router_top == seq_top);
    if (!ok_router) ++failures;
    std::printf(" [%s] VRAM-Gated GeGLU Router + Transposed W_down^T Parity: KL=%.2e, top1=%d (expected %d)\n",
                ok_router ? "PASS" : "FAIL", router_kl, router_top, seq_top);

    // 2c) Strict Speculative Tree B=16 Invariance (`exact_fp32_fitq = true` guarantees 0 batch-size quantization drift,
    //     and we also check default fast IMMA/dp4a mode!)
    engine::EngineConfig exact_cfg = ecfg;
    exact_cfg.exact_fp32_fitq = true;
    engine::HybridDenseEngine eng_exact(synth, forced_plan, exact_cfg);

    // Pure M=1 greedy sequence of 20 tokens
    const std::vector<int32_t> prompt = {7, 14, 21, 28, 14, 21, 28, 35, 14, 21};
    eng_exact.reset_kv();
    std::vector<int32_t> ar_out;
    int32_t cur = eng_exact.prefill(prompt, nullptr);
    ar_out.push_back(cur);
    while (ar_out.size() < 20) {
      cur = eng_exact.decode_one(cur, nullptr);
      ar_out.push_back(cur);
    }

    // Companion all-VRAM drafter (self-copy or smaller model) + SuffixTree B=16 verification!
    plan::SplitPlan all_vram_plan = forced_plan;
    for (auto& lp : all_vram_plan.layers) {
      lp.vram_ffn_blocks128 = 12;
      lp.dma_ffn_blocks128 = 0;
      lp.cpu_ffn_blocks128 = 0;
    }
    engine::HybridDenseEngine drafter_vram(synth, all_vram_plan, exact_cfg);

    spec::SpecConfig scfg;
    scfg.window_size = 16;
    scfg.draft_chain_len = 6;
    scfg.temperature = 0.0f;
    const auto spec_res = spec::generate_speculative(eng_exact, &drafter_vram, prompt, 20, -1, scfg);

    int mismatches = 0;
    for (size_t i = 0; i < ar_out.size(); ++i) {
      if (i >= spec_res.tokens.size() || ar_out[i] != spec_res.tokens[i]) ++mismatches;
    }
    const bool ok_spec = (mismatches == 0) && (spec_res.mean_tau() > 4.0);
    if (!ok_spec) ++failures;
    std::printf(" [%s] Speculative Tree B=16 Lossless Verification: invariance_mismatches=%d/%zu, E[tau]=%.2f (%llu rounds)\n",
                ok_spec ? "PASS" : "FAIL", mismatches, ar_out.size(), spec_res.mean_tau(),
                static_cast<unsigned long long>(spec_res.rounds));
  }

  // ---- Suite 3: End-to-End Muse Glimmer 1.5 Topology (embed_norm + Sigmoid Attn Gate + QK-Scale 3.87 + NoPE + Volta WMMA-sm70) ----
  {
    auto muse = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                      /*fitq_type=*/61, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan v100_plan{};
    v100_plan.attn_layers_in_vram = muse.spec.n_layer;
    v100_plan.pinned_head_vram_bytes = muse.spec.bytes_head + muse.spec.bytes_norms;
    v100_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      v100_plan.layers[l].layer_idx = l;
      v100_plan.layers[l].attn_in_vram = true;
      v100_plan.layers[l].total_ffn_blocks128 = 12;
      v100_plan.layers[l].vram_ffn_blocks128 = 12;  // 100% Full-VRAM like V100 16GB!
      v100_plan.layers[l].dma_ffn_blocks128 = 0;
      v100_plan.layers[l].cpu_ffn_blocks128 = 0;
    }

    ref::GoldenCpuReference muse_golden(muse, 128, /*kv_int8=*/true);
    engine::EngineConfig mcfg;
    mcfg.device = device;
    mcfg.max_context = 128;
    mcfg.allow_imma = true;
    mcfg.force_wmma_fp16 = true;  // Force Volta sm_70 FP16 WMMA Tensor Core execution!
    engine::HybridDenseEngine muse_eng(muse, v100_plan, mcfg);

    const std::vector<int32_t> m_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_m_kl = 0.0;
    int m_greedy_ok = 0;
    std::vector<float> m_ref_l(256), m_gpu_l(256);
    for (int32_t tk : m_toks) {
      muse_golden.forward_token(tk, m_ref_l.data());
      const int32_t g_top = muse_eng.decode_one(tk, m_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
      if (g_top == r_top) ++m_greedy_ok;
      max_m_kl = std::max(max_m_kl, kl_divergence_logits(m_ref_l.data(), m_gpu_l.data(), 256));
    }

    // Verify M=20 prefill via Volta sm_70 FP16 WMMA Tensor Core (`MTILE=64`) against exact Golden CPU FP32 & M=1 dp4a!
    muse_eng.reset_kv();
    std::vector<float> m_pf_l(256);
    const int32_t m_pf_top = muse_eng.prefill(m_toks, m_pf_l.data());
    const int32_t m_ref_last_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
    const double m_pf_vs_gold_kl = kl_divergence_logits(m_ref_l.data(), m_pf_l.data(), 256);
    const double m_pf_vs_dp4a_kl = kl_divergence_logits(m_gpu_l.data(), m_pf_l.data(), 256);

    const bool ok_muse = (max_m_kl < 1.5e-3) &&
                         (m_greedy_ok >= static_cast<int>(m_toks.size()) - 1) &&
                         (m_pf_vs_gold_kl < 2e-4) &&
                         (m_pf_vs_dp4a_kl < 1.5e-3) &&
                         (m_pf_top == m_ref_last_top);

    // Also verify Volta FITQ-SP m8n8k4 M=1 Pure AR vs B=16 Speculative Tree strict bit-invariance on Muse-Glimmer!
    muse_eng.reset_kv();
    std::vector<int32_t> muse_ar;
    int32_t mc = muse_eng.prefill(m_toks, nullptr);
    muse_ar.push_back(mc);
    while (muse_ar.size() < 16) {
      mc = muse_eng.decode_one(mc, nullptr);
      muse_ar.push_back(mc);
    }
    engine::HybridDenseEngine muse_drafter(muse, v100_plan, mcfg);
    spec::SpecConfig mscfg;
    mscfg.window_size = 16;
    mscfg.draft_chain_len = 7;
    mscfg.temperature = 0.0f;
    const auto mspec_res = spec::generate_speculative(muse_eng, &muse_drafter, m_toks, 16, -1, mscfg);
    int m_spec_mm = 0;
    for (size_t i = 0; i < muse_ar.size(); ++i) {
      if (i >= mspec_res.tokens.size() || muse_ar[i] != mspec_res.tokens[i]) ++m_spec_mm;
    }
    const bool ok_muse_all = ok_muse && (m_spec_mm == 0);
    if (!ok_muse_all) ++failures;
    std::printf(" [%s] Muse Glimmer 1.5 + Volta FITQ-SP m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e, pf_KL=%.2e, spec_mm=%d/%zu\n",
                ok_muse_all ? "PASS" : "FAIL", max_m_kl, m_pf_vs_gold_kl, m_spec_mm, muse_ar.size());
  }

  // ---- Suite 4: Native Volta `sm_70` `VTQ 1.0` (`VTQ_T2..VTQ_T5`, Quadpair m8n8k4 + Non-Mult-8 Tail + Strip-Unpack + Muse SpecTree) ----
  {
    const int N_vtq = 131;  // Exercises both 8-row Quadpair super-tiles (0..127) AND canonical 3-row tail (128..130)!
    const int K_vtq = 512;
    const int M_vtq = 16;
    std::vector<float> vw_f32(static_cast<size_t>(N_vtq) * K_vtq);
    std::vector<float> vx_f32(static_cast<size_t>(M_vtq) * K_vtq);
    for (float& v : vw_f32) v = nd(rng);
    for (float& v : vx_f32) v = nd(rng) * 8.0f;

    float *dv_x = nullptr, *dv_x_rot = nullptr, *dv_y_exact = nullptr, *dv_y_dp4a = nullptr, *dv_y_qp_m16 = nullptr, *dv_y_qp_m1 = nullptr;
    __half* dv_x_rot_f16 = nullptr;
    kern::gpu::FitqAct128* dv_xq = nullptr;
    (void)cudaMalloc(&dv_x, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot_f16, vx_f32.size() * sizeof(__half));
    (void)cudaMalloc(&dv_xq, static_cast<size_t>(M_vtq) * (K_vtq / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dv_y_exact, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_dp4a, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m16, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m1, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMemcpy(dv_x, vx_f32.data(), vx_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dv_x, K_vtq, M_vtq, K_vtq, dv_xq, dv_x_rot, nullptr, dv_x_rot_f16, /*vtq_r64=*/true);

    const uint32_t vtq_types[6] = {64, 65, 66, 67, 68, 69};
    const double vtq_min_sqnr[6] = {10.0, 12.5, 15.8, 18.8, 21.8, 27.5};

    for (int ti = 0; ti < 6; ++ti) {
      const uint32_t tp = vtq_types[ti];
      const size_t rb = vx::quant::row_bytes(tp, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      const int rc = vtq128_encode_f32(device, static_cast<int>(tp), vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);

      std::vector<float> y_ref(static_cast<size_t>(M_vtq) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_vtq; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * vx_f32[static_cast<size_t>(m) * K_vtq + k];
          y_ref[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      std::vector<uint8_t> w_qp(w_q.size());
      kern::vtq_gpu::pack_vtq_qp(tp, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      uint8_t *dw_canon = nullptr, *dw_qp = nullptr;
      (void)cudaMalloc(&dw_canon, w_q.size() + 64);
      (void)cudaMalloc(&dw_qp, w_qp.size() + 64);
      (void)cudaMemset(dw_canon + w_q.size(), 0, 64);
      (void)cudaMemset(dw_qp + w_qp.size(), 0, 64);
      (void)cudaMemcpy(dw_canon, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, dv_x_rot, nullptr,
                                          M_vtq, dv_y_exact, N_vtq, false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_canon, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, nullptr, nullptr,
                                          M_vtq, dv_y_dp4a, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, nullptr, nullptr, nullptr,
                                          M_vtq, dv_y_qp_m16, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          dv_x_rot_f16, /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      // Check M=2..8 vs M=16 strict HMMA.884 batch invariance (`0.0f` diff) AND M=1 power-cool HFMA2 fast path (`cos > 0.999995`):
      float* dv_y_qp_m2 = nullptr;
      (void)cudaMalloc(&dv_y_qp_m2, y_ref.size() * sizeof(float));
      for (int m = 0; m < M_vtq; m += 2) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            2, dv_y_qp_m2 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      }
      for (int m = 0; m < M_vtq; ++m) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            1, dv_y_qp_m1 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      }
      // Verify GPU VTQ batch embedding dequant (`launch_dequant_vtq_rows_f32`) vs CPU `dequant_row`:
      float* dv_emb_gpu = nullptr;
      (void)cudaMalloc(&dv_emb_gpu, static_cast<size_t>(N_vtq) * K_vtq * sizeof(float));
      (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(nullptr, tp, dw_canon, N_vtq, K_vtq, 1.5f, dv_emb_gpu);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_qp_m16(y_ref.size()),
          h_qp_m2(y_ref.size()), h_qp_m1(y_ref.size()), h_emb_gpu(static_cast<size_t>(N_vtq) * K_vtq);
      (void)cudaMemcpy(h_exact.data(), dv_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_dp4a.data(), dv_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m16.data(), dv_y_qp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m2.data(), dv_y_qp_m2, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m1.data(), dv_y_qp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_emb_gpu.data(), dv_emb_gpu, h_emb_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(dv_y_qp_m2);
      (void)cudaFree(dv_emb_gpu);
      (void)cudaFree(dw_canon);
      (void)cudaFree(dw_qp);

      float max_emb_diff = 0.0f;
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int k = 0; k < K_vtq; ++k) {
          max_emb_diff = std::max(max_emb_diff, std::fabs(h_emb_gpu[static_cast<size_t>(r) * K_vtq + k] - row_deq[k] * 1.5f));
        }
      }

      float max_exact_diff = 0.0f, max_qp_vs_ref = 0.0f, max_qp_m2_invar = 0.0f;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_exact_diff = std::max(max_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
        max_qp_vs_ref = std::max(max_qp_vs_ref, std::fabs(h_qp_m16[i] - y_ref[i]));
        max_qp_m2_invar = std::max(max_qp_m2_invar, std::fabs(h_qp_m16[i] - h_qp_m2[i]));
      }
      const double cos_qp = cosine_similarity(h_qp_m16, y_ref);
      const double cos_m1 = cosine_similarity(h_qp_m1, y_ref);
      const double cos_dp4a = cosine_similarity(h_dp4a, y_ref);
      const bool ok_v = (rc == 0) &&
                        (sqnr >= vtq_min_sqnr[ti]) &&
                        (max_exact_diff < 1e-4f) &&
                        (max_emb_diff < 1e-5f) &&
                        (cos_qp > 0.999995) &&
                        (cos_m1 > 0.999995) &&
                        (cos_dp4a > 0.99992) &&
                        (max_qp_m2_invar == 0.0f);
      if (!ok_v) ++failures;
      std::printf(" [%s] %-10s SQNR=%5.2f dB | QP-m8n8k4 cos=%.7f (M2/M16=%.1e) | M1-f16dot cos=%.7f | gpu_deq=%.1e | dp4a=%.7f\n",
                  ok_v ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                  sqnr, cos_qp, max_qp_m2_invar, cos_m1, max_emb_diff, cos_dp4a);
    }

    // M = 140 VTQ-QP Strip-Unpacked Prefill Tensor Core (`k_unpack_vtq_strip_f16` + cuBLAS/WMMA-sm70, N = 131 non-mult-8!):
    {
      const int M_pf = 140;
      std::vector<float> x_pf(static_cast<size_t>(M_pf) * K_vtq);
      for (float& v : x_pf) v = nd(rng) * 5.0f;
      const size_t rb = vx::quant::row_bytes(68, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb), w_qp(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      (void)vtq128_encode_f32(device, 68, vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);
      kern::vtq_gpu::pack_vtq_qp(68, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      std::vector<float> y_ref_pf(static_cast<size_t>(M_pf) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(68, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_pf; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * x_pf[static_cast<size_t>(m) * K_vtq + k];
          y_ref_pf[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      float *dx_pf = nullptr, *dy_pf = nullptr;
      __half* dxr_pf = nullptr;
      uint8_t* dw_qp_pf = nullptr;
      void* d_scratch = nullptr;
      const size_t scratch_b = static_cast<size_t>(K_vtq) * sizeof(__half) * 128;  // Forces 2 strips (128 + 3 tail rows!)
      (void)cudaMalloc(&dx_pf, x_pf.size() * sizeof(float));
      (void)cudaMalloc(&dy_pf, y_ref_pf.size() * sizeof(float));
      (void)cudaMalloc(&dxr_pf, x_pf.size() * sizeof(__half));
      (void)cudaMalloc(&dw_qp_pf, w_qp.size() + 64);
      (void)cudaMalloc(&d_scratch, scratch_b);
      (void)cudaMemset(dw_qp_pf + w_qp.size(), 0, 64);
      (void)cudaMemcpy(dx_pf, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp_pf, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);
      kern::gpu::launch_quantize_fitq_act(nullptr, dx_pf, K_vtq, M_pf, K_vtq, nullptr, nullptr, nullptr, dxr_pf, /*vtq_r64=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_qp_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, nullptr, nullptr, nullptr,
                                          M_pf, dy_pf, N_vtq, false, false, true, dxr_pf, /*force_wmma_fp16=*/true,
                                          d_scratch, scratch_b, /*fitq_sp=*/true);
      (void)cudaDeviceSynchronize();
      std::vector<float> hy_pf(y_ref_pf.size());
      (void)cudaMemcpy(hy_pf.data(), dy_pf, hy_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      const double cos_pf = cosine_similarity(hy_pf, y_ref_pf);
      const bool ok_vpf = (cos_pf > 0.999995);
      if (!ok_vpf) ++failures;
      std::printf(" [%s] VTQ-QP Strip-Unpacked Prefill Tensor Core (M=%d, N=%d): Volta cuBLAS/WMMA-sm70 cos=%.7f\n",
                  ok_vpf ? "PASS" : "FAIL", M_pf, N_vtq, cos_pf);
      (void)cudaFree(dx_pf); (void)cudaFree(dy_pf); (void)cudaFree(dxr_pf); (void)cudaFree(dw_qp_pf); (void)cudaFree(d_scratch);
    }

    (void)cudaFree(dv_x); (void)cudaFree(dv_x_rot); (void)cudaFree(dv_x_rot_f16); (void)cudaFree(dv_xq);
    (void)cudaFree(dv_y_exact); (void)cudaFree(dv_y_dp4a); (void)cudaFree(dv_y_qp_m16); (void)cudaFree(dv_y_qp_m1);

    // End-to-End Muse Glimmer 1.5 All-`VTQ_T4` (`4.125 bpw`) Golden Parity + Prefill + B=16 SpecTree Invariance:
    auto muse_vtq = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                          /*fitq_type=*/68, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan vtq_plan{};
    vtq_plan.attn_layers_in_vram = muse_vtq.spec.n_layer;
    vtq_plan.pinned_head_vram_bytes = muse_vtq.spec.bytes_head + muse_vtq.spec.bytes_norms;
    vtq_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      vtq_plan.layers[l].layer_idx = l;
      vtq_plan.layers[l].attn_in_vram = true;
      vtq_plan.layers[l].total_ffn_blocks128 = 12;
      vtq_plan.layers[l].vram_ffn_blocks128 = 12;
    }
    ref::GoldenCpuReference vtq_golden(muse_vtq, 128, /*kv_int8=*/true);
    engine::EngineConfig vcfg;
    vcfg.device = device;
    vcfg.max_context = 128;
    vcfg.allow_imma = true;
    vcfg.force_wmma_fp16 = true;
    engine::HybridDenseEngine vtq_eng(muse_vtq, vtq_plan, vcfg);

    const std::vector<int32_t> v_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_v_kl = 0.0;
    int v_greedy_ok = 0;
    std::vector<float> v_ref_l(256), v_gpu_l(256);
    for (int32_t tk : v_toks) {
      vtq_golden.forward_token(tk, v_ref_l.data());
      const int32_t g_top = vtq_eng.decode_one(tk, v_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
      if (g_top == r_top) ++v_greedy_ok;
      max_v_kl = std::max(max_v_kl, kl_divergence_logits(v_ref_l.data(), v_gpu_l.data(), 256));
    }
    vtq_eng.reset_kv();
    std::vector<float> v_pf_l(256);
    const int32_t v_pf_top = vtq_eng.prefill(v_toks, v_pf_l.data());
    const int32_t v_ref_last_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
    const double v_pf_kl = kl_divergence_logits(v_ref_l.data(), v_pf_l.data(), 256);

    vtq_eng.reset_kv();
    std::vector<int32_t> vtq_ar;
    int32_t vc = vtq_eng.prefill(v_toks, nullptr);
    vtq_ar.push_back(vc);
    while (vtq_ar.size() < 16) {
      vc = vtq_eng.decode_one(vc, nullptr);
      vtq_ar.push_back(vc);
    }
    engine::HybridDenseEngine vtq_drafter(muse_vtq, vtq_plan, vcfg);
    spec::SpecConfig vscfg;
    vscfg.window_size = 16;
    vscfg.draft_chain_len = 7;
    vscfg.temperature = 0.0f;
    const auto vspec_res = spec::generate_speculative(vtq_eng, &vtq_drafter, v_toks, 16, -1, vscfg);
    int v_spec_mm = 0;
    for (size_t i = 0; i < vtq_ar.size(); ++i) {
      if (i >= vspec_res.tokens.size() || vtq_ar[i] != vspec_res.tokens[i]) ++v_spec_mm;
    }
    const bool ok_vtq_muse = (max_v_kl < 1.5e-3) &&
                             (v_greedy_ok >= static_cast<int>(v_toks.size()) - 1) &&
                             (v_pf_kl < 2e-4) &&
                             (v_pf_top == v_ref_last_top) &&
                             (v_spec_mm == 0);
    if (!ok_vtq_muse) ++failures;
    std::printf(" [%s] Muse Glimmer 1.5 + Volta VTQ_T4 Quadpair m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e, pf_KL=%.2e, spec_mm=%d/%zu\n",
                ok_vtq_muse ? "PASS" : "FAIL", max_v_kl, v_pf_kl, v_spec_mm, vtq_ar.size());

    // Regression Test for Global-KV Multi-Branch Commit Race (`k_commit_kv_all_layers`, accepted_nodes = {0, 2, 3, 4} & {0, 4, 5, 6}):
    {
      const std::vector<int32_t> path1 = {11, 22, 33, 44};
      const std::vector<int32_t> path2 = {55, 66, 77, 88};
      const std::vector<int32_t> probe = {99, 101, 102, 103};

      // Reference 1: contiguous linear M=8 tree commits `{0, 1, 2, 3}` (same `m8n8k4` kernel -> exact 0.0 KL parity!).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow ref_tw1;
      ref_tw1.tokens = {path1[0], path1[1], path1[2], path1[3], 1, 2, 3, 4};
      ref_tw1.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      std::vector<int32_t> ref_am(8);
      vtq_eng.evaluate_tree(ref_tw1, ref_am.data(), nullptr, nullptr);
      const std::array<int32_t, 4> ref_acc = {0, 1, 2, 3};
      vtq_eng.commit_tree_path(ref_acc);
      engine::TreeWindow ref_tw2;
      ref_tw2.tokens = {path2[0], path2[1], path2[2], path2[3], 7, 8, 9, 10};
      ref_tw2.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      vtq_eng.evaluate_tree(ref_tw2, ref_am.data(), nullptr, nullptr);
      vtq_eng.commit_tree_path(ref_acc);
      std::vector<float> ref_tree_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_tree_logits.data() + i * 256);
      }

      // Reference 2: sequential `decode_one` (`m1` kernel -> cross-kernel KL < 1e-4).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      for (int32_t tk : path1) (void)vtq_eng.decode_one(tk, nullptr);
      for (int32_t tk : path2) (void)vtq_eng.decode_one(tk, nullptr);
      std::vector<float> ref_seq_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_seq_logits.data() + i * 256);
      }

      // Test: multi-branch tree commit with non-contiguous Global-KV indices `{0, 2, 3, 4}` then `{0, 4, 5, 6}`:
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow tw1;
      tw1.tokens = {path1[0], 1, path1[1], path1[2], path1[3], 2, 3, 4};
      tw1.parent = {-1,       0, 0,        2,        3,        1, 0, 6};
      std::vector<int32_t> am1(tw1.tokens.size());
      vtq_eng.evaluate_tree(tw1, am1.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc1 = {0, 2, 3, 4};
      vtq_eng.commit_tree_path(acc1);

      engine::TreeWindow tw2;
      tw2.tokens = {path2[0], 7, 8, 9, path2[1], path2[2], path2[3], 10};
      tw2.parent = {-1,       0, 1, 2, 0,        4,        5,        0};
      std::vector<int32_t> am2(tw2.tokens.size());
      vtq_eng.evaluate_tree(tw2, am2.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc2 = {0, 4, 5, 6};
      vtq_eng.commit_tree_path(acc2);

      double max_tree_kl = 0.0, max_seq_kl = 0.0;
      std::vector<float> test_l(256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], test_l.data());
        max_tree_kl = std::max(max_tree_kl,
                               kl_divergence_logits(ref_tree_logits.data() + i * 256, test_l.data(), 256));
        max_seq_kl = std::max(max_seq_kl,
                              kl_divergence_logits(ref_seq_logits.data() + i * 256, test_l.data(), 256));
      }
      const bool ok_commit = (max_tree_kl < 1e-5) && (max_seq_kl < 1e-4);
      if (!ok_commit) ++failures;
      std::printf(" [%s] Global-KV Multi-Branch Commit Race Regression ({0,2,3,4}+{0,4,5,6}): tree_KL=%.2e, seq_KL=%.2e\n",
                  ok_commit ? "PASS" : "FAIL", max_tree_kl, max_seq_kl);
    }

    // GPU Zero-Full-Vocab-D2H Top-20 (`launch_logit_softcap_and_topk20`) Bit-Exact Parity Check (`M=4, V=202048`):
    {
      const int M_tk = 4;
      const int V_tk = 202048;
      std::vector<float> h_log(static_cast<size_t>(M_tk) * V_tk);
      for (float& v : h_log) v = nd(rng) * 3.0f;
      // Inject exact tie pair to verify ascending token-ID tie-breaking!
      h_log[1234] = 25.0f;
      h_log[99999] = 25.0f;
      float *d_log = nullptr, *d_s1v = nullptr, *d_ov = nullptr;
      int32_t *d_s1i = nullptr, *d_oi = nullptr, *d_am = nullptr;
      (void)cudaMalloc(&d_log, h_log.size() * sizeof(float));
      (void)cudaMalloc(&d_s1v, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_s1i, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_ov, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_oi, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_am, static_cast<size_t>(M_tk) * sizeof(int32_t));
      (void)cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_logit_softcap_and_topk20(nullptr, d_log, M_tk, V_tk, /*softcap=*/30.0f, /*mult=*/0.8f,
                                                 /*need_scaled_logits=*/false, d_s1v, d_s1i, d_ov, d_oi, d_am);
      (void)cudaDeviceSynchronize();
      std::vector<float> h_ov(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_oi(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_am(static_cast<size_t>(M_tk));
      (void)cudaMemcpy(h_ov.data(), d_ov, h_ov.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_oi.data(), d_oi, h_oi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_am.data(), d_am, h_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_log); (void)cudaFree(d_s1v); (void)cudaFree(d_s1i);
      (void)cudaFree(d_ov); (void)cudaFree(d_oi); (void)cudaFree(d_am);

      int tk_mismatches = 0;
      float tk_max_vdiff = 0.0f;
      for (int m = 0; m < M_tk; ++m) {
        std::vector<std::pair<float, int32_t>> ref_row(static_cast<size_t>(V_tk));
        for (int i = 0; i < V_tk; ++i) {
          float v = h_log[static_cast<size_t>(m) * V_tk + i] * 0.8f;
          v = 30.0f * std::tanh(v / 30.0f);
          ref_row[static_cast<size_t>(i)] = {v, i};
        }
        std::partial_sort(ref_row.begin(), ref_row.begin() + kern::gpu::kTopK20, ref_row.end(),
                          [](const auto& a, const auto& b) {
                            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                          });
        if (h_am[static_cast<size_t>(m)] != ref_row[0].second) ++tk_mismatches;
        for (int k = 0; k < kern::gpu::kTopK20; ++k) {
          const int32_t gi = h_oi[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          const float gv = h_ov[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          if (gi != ref_row[static_cast<size_t>(k)].second) ++tk_mismatches;
          tk_max_vdiff = std::max(tk_max_vdiff, std::fabs(gv - ref_row[static_cast<size_t>(k)].first));
        }
      }
      const bool ok_tk = (tk_mismatches == 0) && (tk_max_vdiff < 1e-5f);
      if (!ok_tk) ++failures;
      std::printf(" [%s] GPU Top-20 Relaxed Verifier (M=%d, V=%d, softcap=30, ties): id_mm=%d/84, max_vdiff=%.1e\n",
                  ok_tk ? "PASS" : "FAIL", M_tk, V_tk, tk_mismatches, tk_max_vdiff);
    }
  }

  // ---- Suite 5: Blackwell `sm_120a` Native `NVFP4-SP` / `MXFP4` / `MXFP8` + Mixed `NVFP4+VTQ` Muse SpecTree ----
  std::printf("\n[5/5] Blackwell sm_120a NVFP4-SP / MXFP4 / MXFP8 & Mixed NVFP4+VTQ Muse-Glimmer Check:\n");
  {
    const int K = 256;
    const int N_tail = 133;
    const int N_al = 128;
    const int M_pf = 48;
    const float scale2_test = 0.037f;

    // 5a) NVFP4-SP (M=1, M=6 vs M=16 batch invariance, M=48 cuBLAS strip-unpack, non-mult-8 tail, GPU embd dequant)
    {
      const uint32_t nv_t = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
      const size_t rb = vx::quant::row_bytes(nv_t, K);
      std::vector<float> w_f32(static_cast<size_t>(N_tail) * K);
      for (float& v : w_f32) v = nd(rng) * 0.2f;
      std::vector<uint8_t> w_raw(static_cast<size_t>(N_tail) * rb);
      for (int r = 0; r < N_tail; ++r) {
        for (int b = 0; b < K / 64; ++b) {
          vx::quant::nvfp4::encode_block_nvfp4(
              w_f32.data() + static_cast<size_t>(r) * K + b * 64,
              scale2_test,
              w_raw.data() + static_cast<size_t>(r) * rb + b * 36);
        }
      }
      std::vector<uint8_t> w_sp(w_raw.size());
      kern::nvfp4_gpu::pack_nvfp4_sp(w_raw.data(), N_tail, rb, w_sp.data(), K / 64);

      std::vector<float> w_deq(static_cast<size_t>(N_tail) * K);
      for (int r = 0; r < N_tail; ++r) {
        vx::quant::dequant_row_scaled(nv_t, w_raw.data() + static_cast<size_t>(r) * rb, K, scale2_test,
                                      w_deq.data() + static_cast<size_t>(r) * K);
      }
      std::vector<float> x_h(static_cast<size_t>(M_pf) * K);
      for (float& v : x_h) v = nd(rng);
      std::vector<float> y_ref(static_cast<size_t>(M_pf) * N_tail, 0.0f);
      for (int m = 0; m < M_pf; ++m) {
        for (int r = 0; r < N_tail; ++r) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(w_deq[static_cast<size_t>(r) * K + k]) * x_h[static_cast<size_t>(m) * K + k];
          }
          y_ref[static_cast<size_t>(m) * N_tail + r] = static_cast<float>(acc);
        }
      }

      uint8_t *d_w_sp = nullptr, *d_w_raw = nullptr;
      float *d_x = nullptr, *d_y1 = nullptr, *d_y6 = nullptr, *d_y16 = nullptr, *d_y32 = nullptr, *d_ypf = nullptr, *d_embd = nullptr;
      __half* d_x16 = nullptr;
      void* d_scr = nullptr;
      const size_t scr_b = static_cast<size_t>(N_al) * K * sizeof(__half) * 2;
      (void)cudaMalloc(&d_w_sp, w_sp.size() + 64);
      (void)cudaMalloc(&d_w_raw, w_raw.size() + 64);
      (void)cudaMalloc(&d_x, x_h.size() * sizeof(float));
      (void)cudaMalloc(&d_x16, x_h.size() * sizeof(__half));
      (void)cudaMalloc(&d_y1, static_cast<size_t>(N_tail) * sizeof(float));
      (void)cudaMalloc(&d_y6, static_cast<size_t>(6) * N_tail * sizeof(float));
      (void)cudaMalloc(&d_y16, static_cast<size_t>(16) * N_tail * sizeof(float));
      (void)cudaMalloc(&d_y32, static_cast<size_t>(32) * N_tail * sizeof(float));
      (void)cudaMalloc(&d_ypf, static_cast<size_t>(M_pf) * N_al * sizeof(float));
      (void)cudaMalloc(&d_embd, static_cast<size_t>(8) * K * sizeof(float));
      (void)cudaMalloc(&d_scr, scr_b);

      (void)cudaMemcpy(d_w_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_w_raw, w_raw.data(), w_raw.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(nullptr, d_x, K, M_pf, K, d_x16);

      kern::gpu::launch_dense_linear_cuda(nullptr, nv_t, d_w_sp, rb, N_tail, K, d_x, K, nullptr, nullptr, nullptr,
                                          1, d_y1, N_tail, false, false, true, d_x16, false, d_scr, scr_b, true, scale2_test);
      kern::gpu::launch_dense_linear_cuda(nullptr, nv_t, d_w_sp, rb, N_tail, K, d_x, K, nullptr, nullptr, nullptr,
                                          6, d_y6, N_tail, false, false, true, d_x16, false, d_scr, scr_b, true, scale2_test);
      kern::gpu::launch_dense_linear_cuda(nullptr, nv_t, d_w_sp, rb, N_tail, K, d_x, K, nullptr, nullptr, nullptr,
                                          16, d_y16, N_tail, false, false, true, d_x16, false, d_scr, scr_b, true, scale2_test);
      kern::gpu::launch_dense_linear_cuda(nullptr, nv_t, d_w_sp, rb, N_tail, K, d_x, K, nullptr, nullptr, nullptr,
                                          32, d_y32, N_tail, false, false, true, d_x16, false, d_scr, scr_b, true, scale2_test);
      kern::gpu::launch_dense_linear_cuda(nullptr, nv_t, d_w_sp, rb, N_al, K, d_x, K, nullptr, nullptr, nullptr,
                                          M_pf, d_ypf, N_al, false, false, true, d_x16, false, d_scr, scr_b, true, scale2_test);
      (void)kern::nvfp4_gpu::launch_dequant_nvfp4_rows_f32(nullptr, d_w_raw, 8, K, scale2_test, 1.0f, d_embd);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_y1(N_tail), h_y6(6 * N_tail), h_y16(16 * N_tail), h_y32(32 * N_tail), h_ypf(M_pf * N_al), h_embd(8 * K);
      (void)cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y6.data(), d_y6, h_y6.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y16.data(), d_y16, h_y16.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y32.data(), d_y32, h_y32.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_ypf.data(), d_ypf, h_ypf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_embd.data(), d_embd, h_embd.size() * sizeof(float), cudaMemcpyDeviceToHost);

      (void)cudaFree(d_w_sp); (void)cudaFree(d_w_raw); (void)cudaFree(d_x); (void)cudaFree(d_x16);
      (void)cudaFree(d_y1); (void)cudaFree(d_y6); (void)cudaFree(d_y16); (void)cudaFree(d_y32); (void)cudaFree(d_ypf);
      (void)cudaFree(d_embd); (void)cudaFree(d_scr);

      std::vector<float> ref1(y_ref.begin(), y_ref.begin() + N_tail);
      std::vector<float> ref16(y_ref.begin(), y_ref.begin() + 16 * N_tail);
      std::vector<float> ref32(y_ref.begin(), y_ref.begin() + 32 * N_tail);
      std::vector<float> ref_pf(M_pf * N_al);
      for (int m = 0; m < M_pf; ++m) {
        std::memcpy(ref_pf.data() + static_cast<size_t>(m) * N_al,
                    y_ref.data() + static_cast<size_t>(m) * N_tail, static_cast<size_t>(N_al) * sizeof(float));
      }
      const double cos1 = cosine_similarity(ref1, h_y1);
      const double cos16 = cosine_similarity(ref16, h_y16);
      const double cos32 = cosine_similarity(ref32, h_y32);
      const double cospf = cosine_similarity(ref_pf, h_ypf);
      float m6_m16_diff = 0.0f;
      for (size_t i = 0; i < h_y6.size(); ++i) m6_m16_diff = std::max(m6_m16_diff, std::fabs(h_y6[i] - h_y16[i]));
      float m16_m32_diff = 0.0f;
      for (size_t i = 0; i < h_y16.size(); ++i) m16_m32_diff = std::max(m16_m32_diff, std::fabs(h_y16[i] - h_y32[i]));
      float embd_diff = 0.0f;
      for (int i = 0; i < 8 * K; ++i) embd_diff = std::max(embd_diff, std::fabs(h_embd[i] - w_deq[i]));

      const bool w4a4_active = kern::gpu::device_supports_sm120a_fp4() && (kern::gpu::bxd_w4a4_mode() != 0);
      const double pf_min_cos = w4a4_active ? 0.975 : 0.99995;
      const bool ok_nv = (cos1 > 0.99995) && (cos16 > 0.99995) && (cos32 > 0.99995) && (cospf > pf_min_cos) &&
                         (m6_m16_diff < 1e-5f) && (m16_m32_diff < 1e-5f) && (embd_diff < 1e-5f);
      if (!ok_nv) ++failures;
      std::printf(" [%s] NVFP4-SP (scale2=%.3f, N=%d): M1=%.7f | M16=%.7f | M32=%.7f (M6/16/32=%.1e/%.1e) | Prefill(%s)=%.7f | gpu_deq=%.1e\n",
                  ok_nv ? "PASS" : "FAIL", scale2_test, N_tail, cos1, cos16, cos32, m6_m16_diff, m16_m32_diff,
                  w4a4_active ? "W4A4" : "FP16", cospf, embd_diff);
    }

    // 5b) MXFP4 & MXFP8 (M=1 GEMV + M=32 Strip-Unpack cuBLAS Prefill)
    for (uint32_t mxt : {static_cast<uint32_t>(vx::GgmlType::MXFP4), static_cast<uint32_t>(vx::GgmlType::MXFP8)}) {
      const size_t rb = vx::quant::row_bytes(mxt, K);
      const int bb = (mxt == static_cast<uint32_t>(vx::GgmlType::MXFP8)) ? 33 : 17;
      std::vector<uint8_t> w_raw(static_cast<size_t>(N_al) * rb);
      for (int r = 0; r < N_al; ++r) {
        for (int b = 0; b < K / 32; ++b) {
          uint8_t* blk = w_raw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb;
          blk[0] = static_cast<uint8_t>(124 + ((r + b) & 3));  // 2^-3 .. 2^0
          for (int j = 1; j < bb; ++j) {
            uint8_t byte = static_cast<uint8_t>((rng() & 0xFFu));
            if (mxt == static_cast<uint32_t>(vx::GgmlType::MXFP8) && ((byte & 0x7Fu) == 0x7Fu)) byte = 0x38u;
            blk[j] = byte;
          }
        }
      }
      std::vector<float> w_deq(static_cast<size_t>(N_al) * K);
      for (int r = 0; r < N_al; ++r) {
        vx::quant::dequant_row(mxt, w_raw.data() + static_cast<size_t>(r) * rb, K, w_deq.data() + static_cast<size_t>(r) * K);
      }
      const int M_mx = 32;
      std::vector<float> x_h(static_cast<size_t>(M_mx) * K);
      for (float& v : x_h) v = nd(rng);
      std::vector<float> y_ref(static_cast<size_t>(M_mx) * N_al, 0.0f);
      for (int m = 0; m < M_mx; ++m) {
        for (int r = 0; r < N_al; ++r) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) acc += static_cast<double>(w_deq[r * K + k]) * x_h[m * K + k];
          y_ref[m * N_al + r] = static_cast<float>(acc);
        }
      }
      uint8_t* d_w = nullptr;
      float *d_x = nullptr, *d_y1 = nullptr, *d_y32 = nullptr;
      __half* d_x16 = nullptr;
      void* d_scr = nullptr;
      const size_t scr_b = static_cast<size_t>(N_al) * K * sizeof(__half);
      (void)cudaMalloc(&d_w, w_raw.size() + 64);
      (void)cudaMalloc(&d_x, x_h.size() * sizeof(float));
      (void)cudaMalloc(&d_x16, x_h.size() * sizeof(__half));
      (void)cudaMalloc(&d_y1, static_cast<size_t>(N_al) * sizeof(float));
      (void)cudaMalloc(&d_y32, static_cast<size_t>(M_mx) * N_al * sizeof(float));
      (void)cudaMalloc(&d_scr, scr_b);
      (void)cudaMemcpy(d_w, w_raw.data(), w_raw.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(nullptr, d_x, K, M_mx, K, d_x16);

      kern::gpu::launch_dense_linear_cuda(nullptr, mxt, d_w, rb, N_al, K, d_x, K, nullptr, nullptr, nullptr,
                                          1, d_y1, N_al, false, false, true, d_x16, false, d_scr, scr_b, false, 1.0f);
      kern::gpu::launch_dense_linear_cuda(nullptr, mxt, d_w, rb, N_al, K, d_x, K, nullptr, nullptr, nullptr,
                                          M_mx, d_y32, N_al, false, false, true, d_x16, false, d_scr, scr_b, false, 1.0f);
      (void)cudaDeviceSynchronize();
      std::vector<float> h_y1(N_al), h_y32(M_mx * N_al);
      (void)cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y32.data(), d_y32, h_y32.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_w); (void)cudaFree(d_x); (void)cudaFree(d_x16); (void)cudaFree(d_y1); (void)cudaFree(d_y32); (void)cudaFree(d_scr);

      std::vector<float> ref1(y_ref.begin(), y_ref.begin() + N_al);
      const double c1 = cosine_similarity(ref1, h_y1);
      const double c32 = cosine_similarity(y_ref, h_y32);
      const bool native_mx8 = (mxt == static_cast<uint32_t>(vx::GgmlType::MXFP8)) &&
                              kern::gpu::device_supports_sm120a_fp4() && kern::gpu::bxd_mxfp8_native_gemm();
      const double c32_min = native_mx8 ? 0.9980 : 0.99995;
      const bool ok_mx = (c1 > 0.99995) && (c32 > c32_min);
      if (!ok_mx) ++failures;
      std::printf(" [%s] %-10s M1-GEMV cos=%.7f | M32-%s cos=%.7f\n",
                  ok_mx ? "PASS" : "FAIL", std::string(vx::ggml_type_name(mxt)).c_str(), c1,
                  native_mx8 ? "MXFP8-TC" : "cuBLAS", c32);
    }

    // 5b2) Direct GGML_F16 Split-K / cuBLAS Tensor Core path (M=6, M=16, M=32, non-mult-64 N_tail — used by DFlash-2 conv_proj & selector_hidden!)
    {
      const uint32_t f16_t = static_cast<uint32_t>(vx::GgmlType::F16);
      const size_t rb = static_cast<size_t>(K) * sizeof(__half);
      const int M_f16 = 32;
      std::vector<__half> w_f16(static_cast<size_t>(N_tail) * K);
      for (auto& h : w_f16) h = __float2half_rn(nd(rng));
      std::vector<float> x_h(static_cast<size_t>(M_f16) * K);
      for (float& v : x_h) v = nd(rng);
      std::vector<float> y_ref(static_cast<size_t>(M_f16) * N_tail, 0.0f);
      for (int m = 0; m < M_f16; ++m) {
        for (int r = 0; r < N_tail; ++r) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(__half2float(w_f16[static_cast<size_t>(r) * K + k])) * x_h[static_cast<size_t>(m) * K + k];
          }
          y_ref[static_cast<size_t>(m) * N_tail + r] = static_cast<float>(acc);
        }
      }
      uint8_t* d_w = nullptr;
      float *d_x = nullptr, *d_y6 = nullptr, *d_y16 = nullptr, *d_y32 = nullptr;
      __half* d_x16 = nullptr;
      (void)cudaMalloc(&d_w, w_f16.size() * sizeof(__half));
      (void)cudaMalloc(&d_x, x_h.size() * sizeof(float));
      (void)cudaMalloc(&d_x16, x_h.size() * sizeof(__half));
      (void)cudaMalloc(&d_y6, static_cast<size_t>(6) * N_tail * sizeof(float));
      (void)cudaMalloc(&d_y16, static_cast<size_t>(16) * N_tail * sizeof(float));
      (void)cudaMalloc(&d_y32, y_ref.size() * sizeof(float));
      (void)cudaMemcpy(d_w, w_f16.data(), w_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(nullptr, d_x, K, M_f16, K, d_x16);
      kern::gpu::launch_dense_linear_cuda(nullptr, f16_t, d_w, rb, N_tail, K, d_x, K, nullptr, nullptr, nullptr,
                                          6, d_y6, N_tail, false, false, true, d_x16, false, nullptr, 0, false, 1.0f);
      kern::gpu::launch_dense_linear_cuda(nullptr, f16_t, d_w, rb, N_tail, K, d_x, K, nullptr, nullptr, nullptr,
                                          16, d_y16, N_tail, false, false, true, d_x16, false, nullptr, 0, false, 1.0f);
      kern::gpu::launch_dense_linear_cuda(nullptr, f16_t, d_w, rb, N_tail, K, d_x, K, nullptr, nullptr, nullptr,
                                          M_f16, d_y32, N_tail, false, false, true, d_x16, false, nullptr, 0, false, 1.0f);
      (void)cudaDeviceSynchronize();
      std::vector<float> h_y6(6 * N_tail), h_y16(16 * N_tail), h_y32(y_ref.size());
      (void)cudaMemcpy(h_y6.data(), d_y6, h_y6.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y16.data(), d_y16, h_y16.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y32.data(), d_y32, h_y32.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_w); (void)cudaFree(d_x); (void)cudaFree(d_x16);
      (void)cudaFree(d_y6); (void)cudaFree(d_y16); (void)cudaFree(d_y32);
      const std::vector<float> ref6(y_ref.begin(), y_ref.begin() + 6 * N_tail);
      const std::vector<float> ref16(y_ref.begin(), y_ref.begin() + 16 * N_tail);
      const double c6 = cosine_similarity(ref6, h_y6);
      const double c16 = cosine_similarity(ref16, h_y16);
      const double c32 = cosine_similarity(y_ref, h_y32);
      const bool ok_f16 = (c6 > 0.99999) && (c16 > 0.99999) && (c32 > 0.99999);
      if (!ok_f16) ++failures;
      std::printf(" [%s] F16-Direct TC (N=%d, K=%d): M6=%.7f | M16=%.7f | M32=%.7f\n",
                  ok_f16 ? "PASS" : "FAIL", N_tail, K, c6, c16, c32);
    }

    // 5c) End-to-End Muse-Glimmer: Pure NVFP4 + Windows 16GB Mixed (NVFP4 Attn/Head + VTQ_T3P5 FFN)
    struct BlackwellMuseCase { const char* label; uint32_t attn_t; uint32_t ffn_t; };
    const BlackwellMuseCase bm_cases[2] = {
        {"Pure QAT NVFP4 (W4A16)", static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4), static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)},
        {"Win16G Mixed (NVFP4 Attn/Head + VTQ_T3P5 FFN)", static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4), static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5)},
    };
    for (const auto& mc : bm_cases) {
      auto muse_bw = ref::make_synthetic_muse_glimmer_fitq(
          /*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
          mc.attn_t, /*swa_window=*/8, /*use_gpu_encoder=*/true, mc.ffn_t);
      auto bw_hw = plan::make_preset_card("rtx5060ti-16g-win");
      plan::PlanOptions bpo;
      bpo.max_context = 128;
      bpo.drafter_vram_bytes = 0;
      const auto bw_plan = plan::build_split_plan(muse_bw.spec, bw_hw, bpo);

      ref::GoldenCpuReference bw_gold(muse_bw, 128, /*kv_int8=*/true);
      engine::EngineConfig bcfg;
      bcfg.device = device;
      bcfg.max_context = 128;
      bcfg.allow_imma = true;
      engine::HybridDenseEngine bw_eng(muse_bw, bw_plan, bcfg);

      const std::vector<int32_t> b_toks = {3, 14, 27, 55, 14, 27, 55, 88, 19, 63, 14, 27, 55, 88, 102, 41};
      double max_b_kl = 0.0;
      int b_greedy_ok = 0;
      std::vector<float> b_ref_l(256), b_gpu_l(256);
      for (int32_t tk : b_toks) {
        bw_gold.forward_token(tk, b_ref_l.data());
        const int32_t g_top = bw_eng.decode_one(tk, b_gpu_l.data());
        const int32_t r_top = static_cast<int32_t>(std::max_element(b_ref_l.begin(), b_ref_l.end()) - b_ref_l.begin());
        if (g_top == r_top) ++b_greedy_ok;
        max_b_kl = std::max(max_b_kl, kl_divergence_logits(b_ref_l.data(), b_gpu_l.data(), 256));
      }
      bw_eng.reset_kv();
      std::vector<float> b_pf_l(256);
      const int32_t b_pf_top = bw_eng.prefill(b_toks, b_pf_l.data());
      const int32_t b_ref_last = static_cast<int32_t>(std::max_element(b_ref_l.begin(), b_ref_l.end()) - b_ref_l.begin());
      const double b_pf_kl = kl_divergence_logits(b_ref_l.data(), b_pf_l.data(), 256);

      // For strict M=1 vs B=16 SpecTree bit-invariance, VTQ's fast M=1 HFMA2 (`M1-f16dot`, cos=0.9999999) can differ by
      // ~1e-5 from M=16 m8n8k4 Tensor Core on near-tied random synthetic logits; mirror Suite 2 by verifying VTQ SpecTree
      // bit-invariance under exact FP32 accumulation while keeping Pure NVFP4 in full fast W4A16 mode.
      engine::EngineConfig bsc_cfg = bcfg;
      if (vx::quant::vtq::is_vtq(static_cast<int>(mc.ffn_t))) {
        bsc_cfg.exact_fp32_fitq = true;
      }
      engine::HybridDenseEngine bw_spec_eng(muse_bw, bw_plan, bsc_cfg);
      std::vector<int32_t> bw_ar;
      int32_t bc = bw_spec_eng.prefill(b_toks, nullptr);
      bw_ar.push_back(bc);
      while (bw_ar.size() < 16) {
        bc = bw_spec_eng.decode_one(bc, nullptr);
        bw_ar.push_back(bc);
      }
      bw_spec_eng.reset_kv();
      engine::HybridDenseEngine bw_drafter(muse_bw, bw_plan, bsc_cfg);
      spec::SpecConfig bscfg;
      bscfg.window_size = 16;
      bscfg.draft_chain_len = 7;
      bscfg.temperature = 0.0f;
      const auto bspec_res = spec::generate_speculative(bw_spec_eng, &bw_drafter, b_toks, 16, -1, bscfg);
      int b_spec_mm = 0;
      for (size_t i = 0; i < bw_ar.size(); ++i) {
        if (i >= bspec_res.tokens.size() || bw_ar[i] != bspec_res.tokens[i]) ++b_spec_mm;
      }
      const bool ok_bm = (max_b_kl < 1.5e-3) && (b_greedy_ok >= static_cast<int>(b_toks.size()) - 1) &&
                         (b_pf_kl < 2e-4) && (b_pf_top == b_ref_last) && (b_spec_mm == 0);
      if (!ok_bm) ++failures;
      std::printf(" [%s] Muse-Glimmer %s: gold_KL=%.2e (greedy=%d/%zu), pf_KL=%.2e (top=%d/%d), spec_mm=%d/%zu\n",
                  ok_bm ? "PASS" : "FAIL", mc.label, max_b_kl, b_greedy_ok, b_toks.size(),
                  b_pf_kl, b_pf_top, b_ref_last, b_spec_mm, bw_ar.size());
    }

    // 5d) Sprint B Blackwell sm_120a Native Prefill Kernels:
    //     - NVFP4-SP W4A4 (1-Term vs Two-Term Residual, 2-segment OutSeg4, accumulate)
    //     - VTQ_T3P5 -> MXFP8 185-TFLOPS Strip GEMM (2-segment OutSeg4)
    //     - Native 33B GGML_MXFP8 185-TFLOPS GEMM (both 64x64 and 128x128 tiles!)
    //     - FlashAttention-2 m16n8k16 d128 sm_80+ (FP16 & INT8 KV, Global + SWA + Softcap!)
    if (kern::gpu::device_supports_sm120a_fp4()) {
      std::printf("\n[Suite 5d] Blackwell sm_120a Sprint B Native W4A4 / MXFP8 / FlashPrefill Kernels\n");
      const int M_b = 160;
      const int N_b = 256;
      const int K_b = 512;

      // 5d.1) NVFP4-SP W4A4 1-Term & Two-Term Residual (2-segment OutSeg4 with distinct scale2s + accumulate!)
      {
        const uint32_t nv_t = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
        const size_t rb = vx::quant::row_bytes(nv_t, K_b);
        const float s2_0 = 0.0175f, s2_1 = 0.03125f;
        std::vector<uint8_t> w_raw(static_cast<size_t>(N_b) * rb);
        for (int r = 0; r < N_b; ++r) {
          for (int b = 0; b < K_b / 64; ++b) {
            uint8_t* blk = w_raw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 36;
            for (int sb = 0; sb < 4; ++sb) blk[sb] = static_cast<uint8_t>(0x30u + ((r + b + sb) & 0x1Fu));
            for (int j = 0; j < 32; ++j) blk[4 + j] = static_cast<uint8_t>(rng() & 0xFFu);
          }
        }
        std::vector<uint8_t> w_sp(w_raw.size());
        kern::nvfp4_gpu::pack_nvfp4_sp(w_raw.data(), N_b, rb, w_sp.data(), K_b / 64);

        std::vector<float> w_deq(static_cast<size_t>(N_b) * K_b);
        for (int r = 0; r < N_b; ++r) {
          const float s2 = (r < 128) ? s2_0 : s2_1;
          vx::quant::dequant_row_scaled(nv_t, w_raw.data() + static_cast<size_t>(r) * rb, K_b, s2,
                                        w_deq.data() + static_cast<size_t>(r) * K_b);
        }
        std::vector<float> x_h(static_cast<size_t>(M_b) * K_b);
        for (float& v : x_h) v = nd(rng) * 1.7f;
        std::vector<float> y_ref0(static_cast<size_t>(M_b) * 128, 0.0f);
        std::vector<float> y_ref1(static_cast<size_t>(M_b) * 128, 0.0f);
        for (int m = 0; m < M_b; ++m) {
          for (int r = 0; r < N_b; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K_b; ++k) acc += static_cast<double>(w_deq[r * K_b + k]) * x_h[m * K_b + k];
            if (r < 128) y_ref0[m * 128 + r] = static_cast<float>(acc);
            else y_ref1[m * 128 + (r - 128)] = static_cast<float>(acc);
          }
        }
        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
        __half* d_x16 = nullptr;
        void* d_scr = nullptr;
        const size_t scr_b = kern::nvfp4_w4a4::required_act_scratch_bytes(M_b, K_b, true) + 4096;
        (void)cudaMalloc(&d_w, w_sp.size() + 64);
        (void)cudaMalloc(&d_x, x_h.size() * sizeof(float));
        (void)cudaMalloc(&d_x16, x_h.size() * sizeof(__half));
        (void)cudaMalloc(&d_y0, y_ref0.size() * sizeof(float));
        (void)cudaMalloc(&d_y1, y_ref1.size() * sizeof(float));
        (void)cudaMalloc(&d_scr, scr_b);
        (void)cudaMemcpy(d_w, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice);
        kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(nullptr, d_x, K_b, M_b, K_b, d_x16);

        kern::gpu::OutSeg4 segs;
        segs.y[0] = d_y0; segs.end_row[0] = 128; segs.ldy[0] = 128; segs.scale[0] = s2_0;
        segs.y[1] = d_y1; segs.end_row[1] = 256; segs.ldy[1] = 128; segs.scale[1] = s2_1;
        segs.nseg = 2;

        // 1-Term W4A4
        const bool ok_l1 = kern::nvfp4_w4a4::launch_nvfp4_w4a4_gemm_sm120(
            nullptr, d_w, N_b, K_b, d_x16, d_x, K_b, M_b, segs, false, d_scr, scr_b, false);
        (void)cudaDeviceSynchronize();
        std::vector<float> h1_0(y_ref0.size()), h1_1(y_ref1.size());
        (void)cudaMemcpy(h1_0.data(), d_y0, h1_0.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h1_1.data(), d_y1, h1_1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const double c1_0 = cosine_similarity(y_ref0, h1_0);
        const double c1_1 = cosine_similarity(y_ref1, h1_1);

        // 2-Term Residual W4A4 + accumulate=true test (2x result!)
        const bool ok_l2 = kern::nvfp4_w4a4::launch_nvfp4_w4a4_gemm_sm120(
            nullptr, d_w, N_b, K_b, d_x16, d_x, K_b, M_b, segs, false, d_scr, scr_b, true);
        (void)cudaDeviceSynchronize();
        std::vector<float> h2_0(y_ref0.size()), h2_1(y_ref1.size());
        (void)cudaMemcpy(h2_0.data(), d_y0, h2_0.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h2_1.data(), d_y1, h2_1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const double c2_0 = cosine_similarity(y_ref0, h2_0);
        const double c2_1 = cosine_similarity(y_ref1, h2_1);

        (void)kern::nvfp4_w4a4::launch_nvfp4_w4a4_gemm_sm120(
            nullptr, d_w, N_b, K_b, d_x16, d_x, K_b, M_b, segs, true, d_scr, scr_b, true);
        (void)cudaDeviceSynchronize();
        std::vector<float> h2_acc(y_ref0.size());
        (void)cudaMemcpy(h2_acc.data(), d_y0, h2_acc.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_acc_err = 0.0f;
        for (size_t i = 0; i < h2_0.size(); ++i) max_acc_err = std::max(max_acc_err, std::fabs(h2_acc[i] - 2.0f * h2_0[i]));

        (void)cudaFree(d_w); (void)cudaFree(d_x); (void)cudaFree(d_x16);
        (void)cudaFree(d_y0); (void)cudaFree(d_y1); (void)cudaFree(d_scr);

        // Also verify Large 3-Stage Ring Buffer tiles (`128x256` 1-Term & `128x128` 2-Term) with odd `M` (`137` -> tests
        // transposed `a_scales` tail zeroing + boundary predication across both `OutSeg4` and `OutSeg2F16`!).
        bool ok_large = true;
        double c1_lg = 0.0, c2_lg = 0.0;
        {
          const int M_l = 137, N_l = 512, K_l = 384;
          const size_t rb_l = vx::quant::row_bytes(nv_t, K_l);
          const float s2_l = 0.0235f;
          std::vector<uint8_t> w_rl(static_cast<size_t>(N_l) * rb_l);
          for (int r = 0; r < N_l; ++r) {
            for (int b = 0; b < K_l / 64; ++b) {
              uint8_t* blk = w_rl.data() + static_cast<size_t>(r) * rb_l + static_cast<size_t>(b) * 36;
              for (int sb = 0; sb < 4; ++sb) blk[sb] = static_cast<uint8_t>(0x30u + ((r + b + sb) & 0x1Fu));
              for (int j = 0; j < 32; ++j) blk[4 + j] = static_cast<uint8_t>(rng() & 0xFFu);
            }
          }
          std::vector<uint8_t> w_spl(w_rl.size());
          kern::nvfp4_gpu::pack_nvfp4_sp(w_rl.data(), N_l, rb_l, w_spl.data(), K_l / 64);
          std::vector<float> w_dl(static_cast<size_t>(N_l) * K_l);
          for (int r = 0; r < N_l; ++r) {
            vx::quant::dequant_row_scaled(nv_t, w_rl.data() + static_cast<size_t>(r) * rb_l, K_l, s2_l,
                                          w_dl.data() + static_cast<size_t>(r) * K_l);
          }
          std::vector<float> x_l(static_cast<size_t>(M_l) * K_l);
          for (float& v : x_l) v = nd(rng);
          std::vector<float> y_rl(static_cast<size_t>(M_l) * N_l, 0.0f);
          for (int m = 0; m < M_l; ++m) {
            for (int r = 0; r < N_l; ++r) {
              double acc = 0.0;
              for (int k = 0; k < K_l; ++k) acc += static_cast<double>(w_dl[r * K_l + k]) * x_l[m * K_l + k];
              y_rl[m * N_l + r] = static_cast<float>(acc);
            }
          }
          uint8_t* dw = nullptr;
          float *dx = nullptr, *dy = nullptr;
          void* dsc = nullptr;
          const size_t sb = kern::nvfp4_w4a4::required_act_scratch_bytes(M_l, K_l, true) + 4096;
          (void)cudaMalloc(&dw, w_spl.size() + 64);
          (void)cudaMalloc(&dx, x_l.size() * sizeof(float));
          (void)cudaMalloc(&dy, y_rl.size() * sizeof(float));
          (void)cudaMalloc(&dsc, sb);
          (void)cudaMemcpy(dw, w_spl.data(), w_spl.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dx, x_l.data(), x_l.size() * sizeof(float), cudaMemcpyHostToDevice);
          // Poison scratch with 0x7F (E4M3 NaN!) to verify tail zero-padding catches every OOB lane!
          (void)cudaMemset(dsc, 0x7F, sb);

          kern::gpu::OutSeg4 sg;
          sg.y[0] = dy; sg.end_row[0] = N_l; sg.ldy[0] = N_l; sg.scale[0] = s2_l; sg.nseg = 1;
          const auto bufs1 = kern::nvfp4_w4a4::slice_act_scratch(dsc, M_l, K_l, false);
          kern::nvfp4_w4a4::k_quantize_act_nvfp4_sm120<float, false><<<static_cast<unsigned>(M_l), 256>>>(
              dx, K_l, M_l, K_l, bufs1.a_scale2, bufs1.a1_codes, bufs1.a1_scales, nullptr, nullptr);
          (void)cudaFuncSetAttribute(kern::nvfp4_w4a4::k_nvfp4_w4a4_gemm_1t_128x256_s3_sm120<kern::gpu::OutSeg4>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(sizeof(kern::nvfp4_w4a4::Nvfp4W4A4SmemLarge1T)));
          const int tt1 = (M_l + 127) / 128, rt1 = (N_l + 255) / 256;
          kern::nvfp4_w4a4::k_nvfp4_w4a4_gemm_1t_128x256_s3_sm120<kern::gpu::OutSeg4>
              <<<static_cast<unsigned>(tt1 * rt1), 512, sizeof(kern::nvfp4_w4a4::Nvfp4W4A4SmemLarge1T)>>>(
                  dw, N_l, K_l, bufs1.a1_codes, bufs1.a1_scales, bufs1.a_scale2,
                  M_l, bufs1.a_scale_stride, 2, sg, false);
          (void)cudaDeviceSynchronize();
          std::vector<float> hl1(y_rl.size());
          (void)cudaMemcpy(hl1.data(), dy, hl1.size() * sizeof(float), cudaMemcpyDeviceToHost);
          c1_lg = cosine_similarity(y_rl, hl1);

          (void)cudaMemset(dsc, 0x7F, sb);
          const auto bufs2 = kern::nvfp4_w4a4::slice_act_scratch(dsc, M_l, K_l, true);
          kern::nvfp4_w4a4::k_quantize_act_nvfp4_sm120<float, true><<<static_cast<unsigned>(M_l), 256>>>(
              dx, K_l, M_l, K_l, bufs2.a_scale2, bufs2.a1_codes, bufs2.a1_scales, bufs2.a2_codes, bufs2.a2_scales);
          (void)cudaFuncSetAttribute(kern::nvfp4_w4a4::k_nvfp4_w4a4_gemm_2t_128x128_s3_sm120<kern::gpu::OutSeg4>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(sizeof(kern::nvfp4_w4a4::Nvfp4W4A4SmemLarge2T)));
          const int tt2 = (M_l + 127) / 128, rt2 = (N_l + 127) / 128;
          kern::nvfp4_w4a4::k_nvfp4_w4a4_gemm_2t_128x128_s3_sm120<kern::gpu::OutSeg4>
              <<<static_cast<unsigned>(tt2 * rt2), 512, sizeof(kern::nvfp4_w4a4::Nvfp4W4A4SmemLarge2T)>>>(
                  dw, N_l, K_l, bufs2.a1_codes, bufs2.a1_scales, bufs2.a2_codes, bufs2.a2_scales,
                  bufs2.a_scale2, M_l, bufs2.a_scale_stride, 2, sg, false);
          (void)cudaDeviceSynchronize();
          std::vector<float> hl2(y_rl.size());
          (void)cudaMemcpy(hl2.data(), dy, hl2.size() * sizeof(float), cudaMemcpyDeviceToHost);
          c2_lg = cosine_similarity(y_rl, hl2);

          (void)cudaFree(dw); (void)cudaFree(dx); (void)cudaFree(dy); (void)cudaFree(dsc);
          ok_large = (c1_lg > 0.980) && (c2_lg > 0.9985);
          std::printf(" [%s] NVFP4-SP W4A4 Large Ring (M=%d, N=%d, K=%d): 1T-128x256 cos=%.6f | 2T-128x128 cos=%.6f\n",
                      ok_large ? "PASS" : "FAIL", M_l, N_l, K_l, c1_lg, c2_lg);
        }

        const bool ok_w4 = ok_l1 && ok_l2 && ok_large && (c1_0 > 0.980) && (c1_1 > 0.980) &&
                           (c2_0 > 0.9985) && (c2_1 > 0.9985) && (max_acc_err < 1e-4f);
        if (!ok_w4) ++failures;
        std::printf(" [%s] NVFP4-SP W4A4 (M=%d, N=%d, K=%d): 1-Term cos=(%.6f, %.6f) | 2-Term cos=(%.6f, %.6f) | acc_err=%.1e\n",
                    ok_w4 ? "PASS" : "FAIL", M_b, N_b, K_b, c1_0, c1_1, c2_0, c2_1, max_acc_err);
      }

      // 5d.2) VTQ_T3P5 -> MXFP8 185-TFLOPS Strip Prefill (2-segment OutSeg4)
      {
        const int vtype = vx::quant::vtq::kVTQ_T3P5;
        const size_t rb = vx::quant::row_bytes(static_cast<uint32_t>(vtype), K_b);
        std::vector<float> w_src(static_cast<size_t>(N_b) * K_b);
        for (float& v : w_src) v = nd(rng) * 0.25f;
        std::vector<uint8_t> w_raw(static_cast<size_t>(N_b) * rb);
        double sqnr_v = 0.0;
        (void)vtq128_encode_f32(device, vtype, w_src.data(), (static_cast<int64_t>(N_b) * K_b) / 128, w_raw.data(), &sqnr_v);
        std::vector<uint8_t> w_qp(w_raw.size());
        kern::vtq_gpu::pack_vtq_qp(static_cast<uint32_t>(vtype), w_raw.data(), N_b, rb, w_qp.data(), K_b / 128);

        std::vector<float> w_deq(static_cast<size_t>(N_b) * K_b);
        for (int r = 0; r < N_b; ++r) {
          vx::quant::dequant_row(static_cast<uint32_t>(vtype), w_raw.data() + static_cast<size_t>(r) * rb, K_b,
                                 w_deq.data() + static_cast<size_t>(r) * K_b);
        }
        std::vector<float> x_h(static_cast<size_t>(M_b) * K_b);
        for (float& v : x_h) v = nd(rng);
        std::vector<float> y_ref0(static_cast<size_t>(M_b) * 128, 0.0f);
        std::vector<float> y_ref1(static_cast<size_t>(M_b) * 128, 0.0f);
        for (int m = 0; m < M_b; ++m) {
          for (int r = 0; r < N_b; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K_b; ++k) acc += static_cast<double>(w_deq[r * K_b + k]) * x_h[m * K_b + k];
            if (r < 128) y_ref0[m * 128 + r] = static_cast<float>(acc);
            else y_ref1[m * 128 + (r - 128)] = static_cast<float>(acc);
          }
        }
        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
        __half* d_x16 = nullptr;
        void* d_scr = nullptr;
        const size_t scr_b = 4ull * 1024 * 1024;
        (void)cudaMalloc(&d_w, w_qp.size() + 64);
        (void)cudaMalloc(&d_x, x_h.size() * sizeof(float));
        (void)cudaMalloc(&d_x16, x_h.size() * sizeof(__half));
        (void)cudaMalloc(&d_y0, y_ref0.size() * sizeof(float));
        (void)cudaMalloc(&d_y1, y_ref1.size() * sizeof(float));
        (void)cudaMalloc(&d_scr, scr_b);
        (void)cudaMemcpy(d_w, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice);
        kern::gpu::launch_quantize_fitq_act(nullptr, d_x, K_b, M_b, K_b, nullptr, nullptr, nullptr, d_x16, /*vtq_r64=*/true);

        kern::gpu::OutSeg4 segs;
        segs.y[0] = d_y0; segs.end_row[0] = 128; segs.ldy[0] = 128; segs.scale[0] = 1.0f;
        segs.y[1] = d_y1; segs.end_row[1] = 256; segs.ldy[1] = 128; segs.scale[1] = 1.0f;
        segs.nseg = 2;
        const bool ok_lv = kern::mxfp8_gpu::launch_vtq_mxfp8_prefill_sm120<vx::quant::vtq::kVTQ_T3P5>(
            nullptr, d_w, N_b, K_b, d_x16, M_b, segs, false, d_scr, scr_b, true);
        (void)cudaDeviceSynchronize();
        std::vector<float> h0(y_ref0.size()), h1(y_ref1.size());
        (void)cudaMemcpy(h0.data(), d_y0, h0.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h1.data(), d_y1, h1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaFree(d_w); (void)cudaFree(d_x); (void)cudaFree(d_x16);
        (void)cudaFree(d_y0); (void)cudaFree(d_y1); (void)cudaFree(d_scr);

        const double c0 = cosine_similarity(y_ref0, h0);
        const double c1 = cosine_similarity(y_ref1, h1);
        const bool ok_vm = ok_lv && (c0 > 0.9985) && (c1 > 0.9985);
        if (!ok_vm) ++failures;
        std::printf(" [%s] VTQ_T3P5->MXFP8 Strip GEMM (M=%d, N=%d, K=%d): seg0=%.6f | seg1=%.6f\n",
                    ok_vm ? "PASS" : "FAIL", M_b, N_b, K_b, c0, c1);
      }

      // 5d.3) Native 33B GGML_MXFP8 GEMM (tests BOTH 64x64 small tile AND 128x64 large tile: N>1536, M>=128!)
      for (int m_case : {64, 160}) {
        const uint32_t mxt = static_cast<uint32_t>(vx::GgmlType::MXFP8);
        const int n_case = (m_case == 64) ? 128 : 1600;
        const int k_case = 256;
        const size_t rb = vx::quant::row_bytes(mxt, k_case);
        std::vector<uint8_t> w_raw(static_cast<size_t>(n_case) * rb);
        for (int r = 0; r < n_case; ++r) {
          for (int b = 0; b < k_case / 32; ++b) {
            uint8_t* blk = w_raw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 33;
            blk[0] = static_cast<uint8_t>(124 + ((r + b) & 3));
            for (int j = 1; j < 33; ++j) {
              uint8_t byte = static_cast<uint8_t>(rng() & 0xFFu);
              if ((byte & 0x7Fu) == 0x7Fu) byte = 0x38u;
              blk[j] = byte;
            }
          }
        }
        std::vector<float> w_deq(static_cast<size_t>(n_case) * k_case);
        for (int r = 0; r < n_case; ++r) {
          vx::quant::dequant_row(mxt, w_raw.data() + static_cast<size_t>(r) * rb, k_case,
                                 w_deq.data() + static_cast<size_t>(r) * k_case);
        }
        std::vector<float> x_h(static_cast<size_t>(m_case) * k_case);
        for (float& v : x_h) v = nd(rng);
        std::vector<float> y_ref(static_cast<size_t>(m_case) * n_case, 0.0f);
        for (int m = 0; m < m_case; ++m) {
          for (int r = 0; r < n_case; ++r) {
            double acc = 0.0;
            for (int k = 0; k < k_case; ++k) acc += static_cast<double>(w_deq[r * k_case + k]) * x_h[m * k_case + k];
            y_ref[m * n_case + r] = static_cast<float>(acc);
          }
        }
        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        void* d_scr = nullptr;
        const size_t scr_b = 2ull * 1024 * 1024;
        (void)cudaMalloc(&d_w, w_raw.size() + 64);
        (void)cudaMalloc(&d_x, x_h.size() * sizeof(float));
        (void)cudaMalloc(&d_y, y_ref.size() * sizeof(float));
        (void)cudaMalloc(&d_scr, scr_b);
        (void)cudaMemcpy(d_w, w_raw.data(), w_raw.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice);

        const bool ok_lm = kern::mxfp8_gpu::launch_native_mxfp8_gemm_sm120(
            nullptr, d_w, rb, n_case, k_case, nullptr, d_x, k_case, m_case,
            kern::gpu::OutSeg4::single(d_y, n_case, n_case, 1.0f), false, d_scr, scr_b);
        (void)cudaDeviceSynchronize();
        std::vector<float> h_y(y_ref.size());
        (void)cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaFree(d_w); (void)cudaFree(d_x); (void)cudaFree(d_y); (void)cudaFree(d_scr);

        const double cm = cosine_similarity(y_ref, h_y);
        const bool ok_mn = ok_lm && (cm > 0.9985);
        if (!ok_mn) ++failures;
        std::printf(" [%s] Native 33B MXFP8 GEMM (M=%d, N=%d, K=%d): cos=%.6f\n",
                    ok_mn ? "PASS" : "FAIL", m_case, n_case, k_case, cm);
      }

      // 5d.4) FlashAttention-2 m16n8k16 d128 sm_80+ (FP16 & INT8 KV, Global + SWA + Softcap!)
      {
        const int M_fa = 160;
        const int prefix = 32;
        const int total_t = prefix + M_fa;
        const int n_h = 8, n_hkv = 2, D = 128;
        const int gqa = n_h / n_hkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float> q_h(static_cast<size_t>(M_fa) * n_h * D);
        std::vector<float> k_f32(static_cast<size_t>(total_t) * n_hkv * D);
        std::vector<float> v_f32(static_cast<size_t>(total_t) * n_hkv * D);
        for (float& x : q_h) x = nd(rng) * 0.7f;
        for (float& x : k_f32) x = nd(rng) * 0.7f;
        for (float& x : v_f32) x = nd(rng) * 0.7f;

        std::vector<__half> k_f16(k_f32.size()), v_f16(v_f32.size());
        for (size_t i = 0; i < k_f32.size(); ++i) {
          k_f16[i] = __float2half_rn(k_f32[i]);
          v_f16[i] = __float2half_rn(v_f32[i]);
        }
        std::vector<int8_t> k_i8(k_f32.size()), v_i8(v_f32.size());
        std::vector<__half> ks_h(static_cast<size_t>(total_t) * n_hkv), vs_h(static_cast<size_t>(total_t) * n_hkv);
        for (int t = 0; t < total_t; ++t) {
          for (int hk = 0; hk < n_hkv; ++hk) {
            const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
            float km = 0.0f, vm = 0.0f;
            for (int d = 0; d < D; ++d) {
              km = std::max(km, std::fabs(k_f32[hidx * D + d]));
              vm = std::max(vm, std::fabs(v_f32[hidx * D + d]));
            }
            const float ksc = (km > 0.0f) ? (km / 127.0f) : 1.0f;
            const float vsc = (vm > 0.0f) ? (vm / 127.0f) : 1.0f;
            ks_h[hidx] = __float2half_rn(ksc);
            vs_h[hidx] = __float2half_rn(vsc);
            for (int d = 0; d < D; ++d) {
              k_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(k_f32[hidx * D + d] / ksc)), -127, 127));
              v_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(v_f32[hidx * D + d] / vsc)), -127, 127));
            }
          }
        }

        float *d_q = nullptr, *d_out = nullptr;
        __half *d_kf = nullptr, *d_vf = nullptr, *d_ks = nullptr, *d_vs = nullptr;
        int8_t *d_ki = nullptr, *d_vi = nullptr;
        (void)cudaMalloc(&d_q, q_h.size() * sizeof(float));
        (void)cudaMalloc(&d_out, q_h.size() * sizeof(float));
        (void)cudaMalloc(&d_kf, k_f16.size() * sizeof(__half));
        (void)cudaMalloc(&d_vf, v_f16.size() * sizeof(__half));
        (void)cudaMalloc(&d_ki, k_i8.size());
        (void)cudaMalloc(&d_vi, v_i8.size());
        (void)cudaMalloc(&d_ks, ks_h.size() * sizeof(__half));
        (void)cudaMalloc(&d_vs, vs_h.size() * sizeof(__half));
        (void)cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_kf, k_f16.data(), k_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_vf, v_f16.data(), v_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_ki, k_i8.data(), k_i8.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_vi, v_i8.data(), v_i8.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_ks, ks_h.data(), ks_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_vs, vs_h.data(), vs_h.size() * sizeof(__half), cudaMemcpyHostToDevice);

        struct FaCase { const char* name; bool kv_int8; bool is_swa; int win; float softcap; };
        const FaCase cases[4] = {
            {"FP16-Global", false, false, 0, 0.0f},
            {"INT8-Global", true,  false, 0, 0.0f},
            {"INT8-SWA64",  true,  true,  64, 0.0f},
            {"INT8-Soft30", true,  false, 0, 30.0f},
        };
        for (const auto& fc : cases) {
          std::vector<float> ref_o(q_h.size(), 0.0f);
          for (int m = 0; m < M_fa; ++m) {
            const int pos_q = prefix + m;
            const int min_p = fc.is_swa ? std::max(0, pos_q - fc.win + 1) : 0;
            for (int h = 0; h < n_h; ++h) {
              const int hk = h / gqa;
              const float* qp = q_h.data() + (static_cast<size_t>(m) * n_h + h) * D;
              std::vector<double> scores(static_cast<size_t>(pos_q - min_p + 1));
              double mx = -1e30;
              for (int t = min_p; t <= pos_q; ++t) {
                const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                  const double kv = fc.kv_int8 ? (static_cast<double>(k_i8[hidx * D + d]) * __half2float(ks_h[hidx]))
                                               : static_cast<double>(__half2float(k_f16[hidx * D + d]));
                  dot += static_cast<double>(qp[d]) * kv;
                }
                double s = dot * scale;
                if (fc.softcap > 0.0f) s = fc.softcap * std::tanh(s / fc.softcap);
                scores[static_cast<size_t>(t - min_p)] = s;
                mx = std::max(mx, s);
              }
              double lsum = 0.0;
              std::vector<double> out_d(D, 0.0);
              for (int t = min_p; t <= pos_q; ++t) {
                const double p = std::exp(scores[static_cast<size_t>(t - min_p)] - mx);
                lsum += p;
                const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
                for (int d = 0; d < D; ++d) {
                  const double vv = fc.kv_int8 ? (static_cast<double>(v_i8[hidx * D + d]) * __half2float(vs_h[hidx]))
                                               : static_cast<double>(__half2float(v_f16[hidx * D + d]));
                  out_d[d] += p * vv;
                }
              }
              float* op = ref_o.data() + (static_cast<size_t>(m) * n_h + h) * D;
              for (int d = 0; d < D; ++d) op[d] = static_cast<float>(out_d[d] / lsum);
            }
          }
          if (fc.kv_int8) {
            kern::gpu::launch_flash_attention<true>(
                nullptr, d_q, d_ki, d_vi, M_fa, prefix, n_h, n_hkv, D,
                scale, fc.softcap, fc.is_swa, fc.win, total_t,
                nullptr, nullptr, nullptr, d_out, d_ks, d_vs, nullptr);
          } else {
            kern::gpu::launch_flash_attention<false>(
                nullptr, d_q, d_kf, d_vf, M_fa, prefix, n_h, n_hkv, D,
                scale, fc.softcap, fc.is_swa, fc.win, total_t,
                nullptr, nullptr, nullptr, d_out, nullptr, nullptr, nullptr);
          }
          (void)cudaDeviceSynchronize();
          std::vector<float> got_o(q_h.size());
          (void)cudaMemcpy(got_o.data(), d_out, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost);
          const double cfa = cosine_similarity(ref_o, got_o);
          float max_e = 0.0f;
          for (size_t i = 0; i < ref_o.size(); ++i) max_e = std::max(max_e, std::fabs(ref_o[i] - got_o[i]));
          const bool ok_fa = (cfa > 0.9999) && (max_e < 3e-3f);
          if (!ok_fa) ++failures;
          std::printf(" [%s] FlashPrefill m16n8k16 d128 (%-11s, M=%d+pfx=%d): cos=%.7f | max_err=%.2e\n",
                      ok_fa ? "PASS" : "FAIL", fc.name, M_fa, prefix, cfa, max_e);
        }
        (void)cudaFree(d_q); (void)cudaFree(d_out);
        (void)cudaFree(d_kf); (void)cudaFree(d_vf);
        (void)cudaFree(d_ki); (void)cudaFree(d_vi);
        (void)cudaFree(d_ks); (void)cudaFree(d_vs);
      }

      // 5e) Gemma 4 31B Specialized Blackwell Kernels (`d256`/`d512_keqv` QKV-Prep, `m16n8k16` FlashPrefill
      //     with bidirectional SWA vision blocks, Register-Pipelined Wide Decode, and Split-KV FlashDecoding!)
      {
        // 5e.1) Zero-SMEM `k_qkv_prep_gemma4_d256_fast` & `k_qkv_prep_gemma4_d512_keqv_fast` vs generic kernel
        for (int is_d512 : {0, 1}) {
          const int D = is_d512 ? 512 : 256;
          const int M_p = 19;
          const int n_h = 8;
          const int n_hkv = is_d512 ? 2 : 4;
          const int q_dim = n_h * D;
          const int kv_dim = n_hkv * D;
          const int ld_packed = q_dim + kv_dim + (is_d512 ? 0 : kv_dim);
          const int rope_dim = is_d512 ? 128 : 256;
          const float rope_base = is_d512 ? 1000000.0f : 10000.0f;
          const bool rope_prop = (is_d512 != 0);
          const bool k_eq_v = (is_d512 != 0);

          std::vector<float> h_packed(static_cast<size_t>(M_p) * ld_packed);
          std::vector<float> h_q_sep(static_cast<size_t>(M_p) * q_dim);
          std::vector<float> h_k_sep(static_cast<size_t>(M_p) * kv_dim);
          std::vector<float> h_v_sep(static_cast<size_t>(M_p) * kv_dim);
          std::vector<float> h_qn(static_cast<size_t>(D)), h_kn(static_cast<size_t>(D));
          std::vector<int32_t> h_pos(static_cast<size_t>(M_p));
          for (float& x : h_packed) x = nd(rng) * 4.0f;
          for (float& x : h_qn) x = 0.8f + nd(rng);
          for (float& x : h_kn) x = 0.8f + nd(rng);
          for (int m = 0; m < M_p; ++m) {
            h_pos[static_cast<size_t>(m)] = 37 + m;
            std::memcpy(h_q_sep.data() + static_cast<size_t>(m) * q_dim,
                        h_packed.data() + static_cast<size_t>(m) * ld_packed,
                        static_cast<size_t>(q_dim) * sizeof(float));
            std::memcpy(h_k_sep.data() + static_cast<size_t>(m) * kv_dim,
                        h_packed.data() + static_cast<size_t>(m) * ld_packed + q_dim,
                        static_cast<size_t>(kv_dim) * sizeof(float));
            if (!k_eq_v) {
              std::memcpy(h_v_sep.data() + static_cast<size_t>(m) * kv_dim,
                          h_packed.data() + static_cast<size_t>(m) * ld_packed + q_dim + kv_dim,
                          static_cast<size_t>(kv_dim) * sizeof(float));
            }
          }

          const int kv_cap = 128;
          float *dp_pack = nullptr, *dp_qf = nullptr, *dp_qg = nullptr, *dp_ks = nullptr, *dp_vs = nullptr;
          float *dp_qn = nullptr, *dp_kn = nullptr;
          int32_t* dp_pos = nullptr;
          int8_t *dp_kf = nullptr, *dp_vf = nullptr, *dp_kg = nullptr, *dp_vg = nullptr;
          __half *dp_ksf = nullptr, *dp_vsf = nullptr, *dp_ksg = nullptr, *dp_vsg = nullptr;
          (void)cudaMalloc(&dp_pack, h_packed.size() * sizeof(float));
          (void)cudaMalloc(&dp_qf, h_q_sep.size() * sizeof(float));
          (void)cudaMalloc(&dp_qg, h_q_sep.size() * sizeof(float));
          (void)cudaMalloc(&dp_ks, h_k_sep.size() * sizeof(float));
          (void)cudaMalloc(&dp_vs, h_v_sep.size() * sizeof(float));
          (void)cudaMalloc(&dp_qn, static_cast<size_t>(D) * sizeof(float));
          (void)cudaMalloc(&dp_kn, static_cast<size_t>(D) * sizeof(float));
          (void)cudaMalloc(&dp_pos, static_cast<size_t>(M_p) * sizeof(int32_t));
          const size_t kv_el = static_cast<size_t>(kv_cap) * kv_dim;
          const size_t sc_el = static_cast<size_t>(kv_cap) * n_hkv;
          (void)cudaMalloc(&dp_kf, kv_el); (void)cudaMalloc(&dp_vf, kv_el);
          (void)cudaMalloc(&dp_kg, kv_el); (void)cudaMalloc(&dp_vg, kv_el);
          (void)cudaMalloc(&dp_ksf, sc_el * sizeof(__half)); (void)cudaMalloc(&dp_vsf, sc_el * sizeof(__half));
          (void)cudaMalloc(&dp_ksg, sc_el * sizeof(__half)); (void)cudaMalloc(&dp_vsg, sc_el * sizeof(__half));
          (void)cudaMemset(dp_kf, 0, kv_el); (void)cudaMemset(dp_vf, 0, kv_el);
          (void)cudaMemset(dp_kg, 0, kv_el); (void)cudaMemset(dp_vg, 0, kv_el);
          (void)cudaMemset(dp_ksf, 0, sc_el * sizeof(__half)); (void)cudaMemset(dp_vsf, 0, sc_el * sizeof(__half));
          (void)cudaMemset(dp_ksg, 0, sc_el * sizeof(__half)); (void)cudaMemset(dp_vsg, 0, sc_el * sizeof(__half));
          (void)cudaMemcpy(dp_pack, h_packed.data(), h_packed.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dp_qg, h_q_sep.data(), h_q_sep.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dp_ks, h_k_sep.data(), h_k_sep.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dp_vs, h_v_sep.data(), h_v_sep.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dp_qn, h_qn.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dp_kn, h_kn.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dp_pos, h_pos.data(), static_cast<size_t>(M_p) * sizeof(int32_t), cudaMemcpyHostToDevice);

          const int pgrid = (M_p * (n_h + n_hkv) + 7) / 8;
          kern::gpu::launch_qkv_prep_and_cache_write<true>(
              nullptr, pgrid, dp_qf, dp_pack + q_dim, k_eq_v ? nullptr : (dp_pack + q_dim + kv_dim),
              nullptr, nullptr, nullptr, dp_qn, dp_kn,
              M_p, n_h, n_hkv, D, rope_dim, rope_base, true, rope_prop, 1e-6f, false,
              k_eq_v, true, false, kv_cap, dp_pos, nullptr, dp_kf, dp_vf, dp_ksf, dp_vsf,
              dp_pack, ld_packed, ld_packed);
          kern::gpu::k_qkv_prep_and_cache_write<true><<<pgrid, 256>>>(
              dp_qg, dp_ks, k_eq_v ? nullptr : dp_vs,
              nullptr, nullptr, nullptr, dp_qn, dp_kn,
              M_p, n_h, n_hkv, D, rope_dim, rope_base, true, rope_prop, 1e-6f, false,
              k_eq_v, true, false, kv_cap, dp_pos, nullptr, dp_kg, dp_vg, dp_ksg, dp_vsg);
          (void)cudaDeviceSynchronize();

          std::vector<float> h_qf(h_q_sep.size()), h_qg(h_q_sep.size());
          std::vector<int8_t> h_kf(kv_el), h_vf(kv_el), h_kg(kv_el), h_vg(kv_el);
          std::vector<__half> h_ksf(sc_el), h_vsf(sc_el), h_ksg(sc_el), h_vsg(sc_el);
          (void)cudaMemcpy(h_qf.data(), dp_qf, h_qf.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_qg.data(), dp_qg, h_qg.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_kf.data(), dp_kf, kv_el, cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_vf.data(), dp_vf, kv_el, cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_kg.data(), dp_kg, kv_el, cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_vg.data(), dp_vg, kv_el, cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_ksf.data(), dp_ksf, sc_el * sizeof(__half), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_vsf.data(), dp_vsf, sc_el * sizeof(__half), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_ksg.data(), dp_ksg, sc_el * sizeof(__half), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_vsg.data(), dp_vsg, sc_el * sizeof(__half), cudaMemcpyDeviceToHost);
          (void)cudaFree(dp_pack); (void)cudaFree(dp_qf); (void)cudaFree(dp_qg);
          (void)cudaFree(dp_ks); (void)cudaFree(dp_vs); (void)cudaFree(dp_qn); (void)cudaFree(dp_kn);
          (void)cudaFree(dp_pos); (void)cudaFree(dp_kf); (void)cudaFree(dp_vf);
          (void)cudaFree(dp_kg); (void)cudaFree(dp_vg); (void)cudaFree(dp_ksf);
          (void)cudaFree(dp_vsf); (void)cudaFree(dp_ksg); (void)cudaFree(dp_vsg);

          float max_q_err = 0.0f;
          for (size_t i = 0; i < h_qf.size(); ++i) max_q_err = std::max(max_q_err, std::fabs(h_qf[i] - h_qg[i]));
          int max_kv_i8_diff = 0;
          for (size_t i = 0; i < kv_el; ++i) {
            max_kv_i8_diff = std::max(max_kv_i8_diff, std::abs(static_cast<int>(h_kf[i]) - static_cast<int>(h_kg[i])));
            max_kv_i8_diff = std::max(max_kv_i8_diff, std::abs(static_cast<int>(h_vf[i]) - static_cast<int>(h_vg[i])));
          }
          float max_sc_err = 0.0f;
          for (size_t i = 0; i < sc_el; ++i) {
            max_sc_err = std::max(max_sc_err, std::fabs(__half2float(h_ksf[i]) - __half2float(h_ksg[i])));
            max_sc_err = std::max(max_sc_err, std::fabs(__half2float(h_vsf[i]) - __half2float(h_vsg[i])));
          }
          const bool ok_prep = (max_q_err < 1e-5f) && (max_kv_i8_diff <= 1) && (max_sc_err < 1e-4f);
          if (!ok_prep) ++failures;
          std::printf(" [%s] Gemma4 Zero-SMEM QKV-Prep (%s, packed): q_err=%.2e | kv_i8_diff=%d | sc_err=%.2e\n",
                      ok_prep ? "PASS" : "FAIL", is_d512 ? "d512_keqv_pRoPE" : "d256_vnorm",
                      max_q_err, max_kv_i8_diff, max_sc_err);
        }

        // 5e.2) Gemma 4 `m16n8k16` FlashPrefill (`d256` SWA + Bidirectional Vision Blocks & `d512` Global)
        for (int is_d512 : {0, 1}) {
          const int D = is_d512 ? 512 : 256;
          const int M_fa = is_d512 ? 96 : 140;
          const int prefix = 32;
          const int total_t = prefix + M_fa;
          const int n_h = 16;
          const int n_hkv = is_d512 ? 2 : 8;  // gqa=8 for d512, gqa=2 for d256 (exact Gemma 4 31B ratios!)
          const int gqa = n_h / n_hkv;
          const float scale = 1.0f;           // Gemma 4 uses attn_scale = 1.0 (QK-norm handles scale)!

          std::vector<float> q_h(static_cast<size_t>(M_fa) * n_h * D);
          std::vector<float> k_f32(static_cast<size_t>(total_t) * n_hkv * D);
          std::vector<float> v_f32(static_cast<size_t>(total_t) * n_hkv * D);
          for (float& x : q_h) x = nd(rng) * 0.25f;
          for (float& x : k_f32) x = nd(rng) * 0.25f;
          for (float& x : v_f32) x = nd(rng) * 0.5f;

          std::vector<__half> k_f16(k_f32.size()), v_f16(v_f32.size());
          for (size_t i = 0; i < k_f32.size(); ++i) {
            k_f16[i] = __float2half_rn(k_f32[i]);
            v_f16[i] = __float2half_rn(v_f32[i]);
          }
          std::vector<int8_t> k_i8(k_f32.size()), v_i8(v_f32.size());
          std::vector<__half> ks_h(static_cast<size_t>(total_t) * n_hkv), vs_h(static_cast<size_t>(total_t) * n_hkv);
          for (int t = 0; t < total_t; ++t) {
            for (int hk = 0; hk < n_hkv; ++hk) {
              const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
              float km = 0.0f, vm = 0.0f;
              for (int d = 0; d < D; ++d) {
                km = std::max(km, std::fabs(k_f32[hidx * D + d]));
                vm = std::max(vm, std::fabs(v_f32[hidx * D + d]));
              }
              const float ksc = (km > 0.0f) ? (km / 127.0f) : 1.0f;
              const float vsc = (vm > 0.0f) ? (vm / 127.0f) : 1.0f;
              ks_h[hidx] = __float2half_rn(ksc);
              vs_h[hidx] = __float2half_rn(vsc);
              for (int d = 0; d < D; ++d) {
                k_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(k_f32[hidx * D + d] / ksc)), -127, 127));
                v_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(v_f32[hidx * D + d] / vsc)), -127, 127));
              }
            }
          }

          // Two contiguous bidirectional vision blocks inside chunk (`[10..55]` and `[72..120]`) for d256 SWA test!
          std::vector<int32_t> h_vbid(static_cast<size_t>(M_fa), -1);
          for (int m = 10; m <= 55 && m < M_fa; ++m) h_vbid[static_cast<size_t>(m)] = 0;
          for (int m = 72; m <= 120 && m < M_fa; ++m) h_vbid[static_cast<size_t>(m)] = 1;

          float *d_q = nullptr, *d_out = nullptr;
          __half *d_kf = nullptr, *d_vf = nullptr, *d_ks = nullptr, *d_vs = nullptr;
          int8_t *d_ki = nullptr, *d_vi = nullptr;
          int32_t* d_vbid = nullptr;
          (void)cudaMalloc(&d_q, q_h.size() * sizeof(float));
          (void)cudaMalloc(&d_out, q_h.size() * sizeof(float));
          (void)cudaMalloc(&d_kf, k_f16.size() * sizeof(__half));
          (void)cudaMalloc(&d_vf, v_f16.size() * sizeof(__half));
          (void)cudaMalloc(&d_ki, k_i8.size());
          (void)cudaMalloc(&d_vi, v_i8.size());
          (void)cudaMalloc(&d_ks, ks_h.size() * sizeof(__half));
          (void)cudaMalloc(&d_vs, vs_h.size() * sizeof(__half));
          (void)cudaMalloc(&d_vbid, h_vbid.size() * sizeof(int32_t));
          (void)cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_kf, k_f16.data(), k_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_vf, v_f16.data(), v_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_ki, k_i8.data(), k_i8.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_vi, v_i8.data(), v_i8.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_ks, ks_h.data(), ks_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_vs, vs_h.data(), vs_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_vbid, h_vbid.data(), h_vbid.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

          struct G4FaCase { const char* name; bool kv_int8; bool is_swa; int win; float softcap; bool bidir_vis; };
          std::vector<G4FaCase> g4_cases;
          if (!is_d512) {
            g4_cases = {
                {"d256-FP16-SWA64",   false, true,  64, 0.0f, false},
                {"d256-INT8-SWA64",   true,  true,  64, 0.0f, false},
                {"d256-INT8-VisBidir",true,  true,  64, 0.0f, true},
            };
          } else {
            g4_cases = {
                {"d512-FP16-Global",  false, false, 0,  0.0f, false},
                {"d512-INT8-Global",  true,  false, 0,  0.0f, false},
                {"d512-INT8-Soft30",  true,  false, 0, 30.0f, false},
            };
          }

          for (const auto& fc : g4_cases) {
            std::vector<float> ref_o(q_h.size(), 0.0f);
            for (int m = 0; m < M_fa; ++m) {
              const int pos_q = prefix + m;
              const int min_p = fc.is_swa ? std::max(0, pos_q - fc.win + 1) : 0;
              const int vb_q = fc.bidir_vis ? h_vbid[static_cast<size_t>(m)] : -1;
              int max_t = pos_q;
              if (vb_q >= 0) {
                for (int t = pos_q + 1; t < total_t; ++t) {
                  if (h_vbid[static_cast<size_t>(t - prefix)] == vb_q && (!fc.is_swa || (t - pos_q < fc.win))) {
                    max_t = t;
                  }
                }
              }
              for (int h = 0; h < n_h; ++h) {
                const int hk = h / gqa;
                const float* qp = q_h.data() + (static_cast<size_t>(m) * n_h + h) * D;
                std::vector<double> scores(static_cast<size_t>(max_t - min_p + 1), -1e30);
                double mx = -1e30;
                for (int t = min_p; t <= max_t; ++t) {
                  const int vb_t = (fc.bidir_vis && t >= prefix) ? h_vbid[static_cast<size_t>(t - prefix)] : -1;
                  const bool vis = (t <= pos_q) || (vb_q >= 0 && vb_t == vb_q && (!fc.is_swa || (t - pos_q < fc.win)));
                  if (!vis) continue;
                  const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
                  double dot = 0.0;
                  for (int d = 0; d < D; ++d) {
                    const double kv = fc.kv_int8 ? (static_cast<double>(k_i8[hidx * D + d]) * __half2float(ks_h[hidx]))
                                                 : static_cast<double>(__half2float(k_f16[hidx * D + d]));
                    dot += static_cast<double>(qp[d]) * kv;
                  }
                  double s = dot * scale;
                  if (fc.softcap > 0.0f) s = fc.softcap * std::tanh(s / fc.softcap);
                  scores[static_cast<size_t>(t - min_p)] = s;
                  mx = std::max(mx, s);
                }
                double lsum = 0.0;
                std::vector<double> out_d(static_cast<size_t>(D), 0.0);
                for (int t = min_p; t <= max_t; ++t) {
                  const double sv = scores[static_cast<size_t>(t - min_p)];
                  if (sv <= -1e29) continue;
                  const double p = std::exp(sv - mx);
                  lsum += p;
                  const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
                  for (int d = 0; d < D; ++d) {
                    const double vv = fc.kv_int8 ? (static_cast<double>(v_i8[hidx * D + d]) * __half2float(vs_h[hidx]))
                                                 : static_cast<double>(__half2float(v_f16[hidx * D + d]));
                    out_d[static_cast<size_t>(d)] += p * vv;
                  }
                }
                float* op = ref_o.data() + (static_cast<size_t>(m) * n_h + h) * D;
                for (int d = 0; d < D; ++d) op[d] = static_cast<float>(out_d[static_cast<size_t>(d)] / lsum);
              }
            }
            if (fc.kv_int8) {
              kern::gpu::launch_flash_attention<true>(
                  nullptr, d_q, d_ki, d_vi, M_fa, prefix, n_h, n_hkv, D,
                  scale, fc.softcap, fc.is_swa, fc.win, total_t,
                  nullptr, nullptr, nullptr, d_out, d_ks, d_vs, nullptr,
                  nullptr, nullptr, 0, -1, fc.bidir_vis ? d_vbid : nullptr);
            } else {
              kern::gpu::launch_flash_attention<false>(
                  nullptr, d_q, d_kf, d_vf, M_fa, prefix, n_h, n_hkv, D,
                  scale, fc.softcap, fc.is_swa, fc.win, total_t,
                  nullptr, nullptr, nullptr, d_out, nullptr, nullptr, nullptr,
                  nullptr, nullptr, 0, -1, fc.bidir_vis ? d_vbid : nullptr);
            }
            (void)cudaDeviceSynchronize();
            std::vector<float> got_o(q_h.size());
            (void)cudaMemcpy(got_o.data(), d_out, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const double cfa = cosine_similarity(ref_o, got_o);
            float max_e = 0.0f;
            for (size_t i = 0; i < ref_o.size(); ++i) max_e = std::max(max_e, std::fabs(ref_o[i] - got_o[i]));
            const bool ok_fa = (cfa > 0.9999) && (max_e < 3e-3f);
            if (!ok_fa) ++failures;
            std::printf(" [%s] Gemma4 FlashPrefill m16n8k16 (%-18s, M=%d+pfx=%d): cos=%.7f | max_err=%.2e\n",
                        ok_fa ? "PASS" : "FAIL", fc.name, M_fa, prefix, cfa, max_e);
          }
          (void)cudaFree(d_q); (void)cudaFree(d_out);
          (void)cudaFree(d_kf); (void)cudaFree(d_vf);
          (void)cudaFree(d_ki); (void)cudaFree(d_vi);
          (void)cudaFree(d_ks); (void)cudaFree(d_vs);
          (void)cudaFree(d_vbid);
        }

        // 5e.3) Wide FlashDecoding (`d256`/`d512`) & Long-Context Split-KV FlashDecoding (`prefix=2048`, `M=1` & `M=6` tree!)
        for (int D : {128, 256, 512}) {
          const int prefix = 2048;
          const int M_dec = 6;
          const int total_t = prefix + M_dec;
          const int n_h = 8;
          const int n_hkv = 2;
          const float scale = 1.0f / std::sqrt(static_cast<float>(D));

          std::vector<float> q_h(static_cast<size_t>(M_dec) * n_h * D);
          std::vector<float> k_f32(static_cast<size_t>(total_t) * n_hkv * D);
          std::vector<float> v_f32(static_cast<size_t>(total_t) * n_hkv * D);
          for (float& x : q_h) x = nd(rng) * 0.6f;
          for (float& x : k_f32) x = nd(rng) * 0.6f;
          for (float& x : v_f32) x = nd(rng) * 0.6f;
          std::vector<int8_t> k_i8(k_f32.size()), v_i8(v_f32.size());
          std::vector<__half> ks_h(static_cast<size_t>(total_t) * n_hkv), vs_h(static_cast<size_t>(total_t) * n_hkv);
          for (int t = 0; t < total_t; ++t) {
            for (int hk = 0; hk < n_hkv; ++hk) {
              const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
              float km = 0.0f, vm = 0.0f;
              for (int d = 0; d < D; ++d) {
                km = std::max(km, std::fabs(k_f32[hidx * D + d]));
                vm = std::max(vm, std::fabs(v_f32[hidx * D + d]));
              }
              const float ksc = (km > 0.0f) ? (km / 127.0f) : 1.0f;
              const float vsc = (vm > 0.0f) ? (vm / 127.0f) : 1.0f;
              ks_h[hidx] = __float2half_rn(ksc);
              vs_h[hidx] = __float2half_rn(vsc);
              for (int d = 0; d < D; ++d) {
                k_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(k_f32[hidx * D + d] / ksc)), -127, 127));
                v_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(v_f32[hidx * D + d] / vsc)), -127, 127));
              }
            }
          }
          // Non-linear tree: 0 -> 1 -> 2, 0 -> 3 -> 4, 1 -> 5
          const std::vector<int32_t> h_pos = {prefix, prefix + 1, prefix + 2, prefix + 1, prefix + 2, prefix + 2};
          const std::vector<int32_t> h_slots = {prefix, prefix + 1, prefix + 2, prefix + 3, prefix + 4, prefix + 5};
          const std::vector<uint32_t> h_tmask = {0x1u, 0x3u, 0x7u, 0x9u, 0x19u, 0x23u};

          float *d_q = nullptr, *d_ref = nullptr, *d_wide = nullptr, *d_split = nullptr, *d_sk_out = nullptr;
          float2* d_sk_ml = nullptr;
          int8_t *d_ki = nullptr, *d_vi = nullptr;
          __half *d_ks = nullptr, *d_vs = nullptr;
          int32_t *d_pos = nullptr, *d_slots = nullptr;
          uint32_t* d_tmask = nullptr;
          const int max_sk_slots = 1024;
          (void)cudaMalloc(&d_q, q_h.size() * sizeof(float));
          (void)cudaMalloc(&d_ref, q_h.size() * sizeof(float));
          (void)cudaMalloc(&d_wide, q_h.size() * sizeof(float));
          (void)cudaMalloc(&d_split, q_h.size() * sizeof(float));
          (void)cudaMalloc(&d_sk_out, static_cast<size_t>(max_sk_slots) * D * sizeof(float));
          (void)cudaMalloc(&d_sk_ml, static_cast<size_t>(max_sk_slots) * sizeof(float2));
          (void)cudaMalloc(&d_ki, k_i8.size()); (void)cudaMalloc(&d_vi, v_i8.size());
          (void)cudaMalloc(&d_ks, ks_h.size() * sizeof(__half)); (void)cudaMalloc(&d_vs, vs_h.size() * sizeof(__half));
          (void)cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t));
          (void)cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t));
          (void)cudaMalloc(&d_tmask, h_tmask.size() * sizeof(uint32_t));
          (void)cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_ki, k_i8.data(), k_i8.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_vi, v_i8.data(), v_i8.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_ks, ks_h.data(), ks_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_vs, vs_h.data(), vs_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_tmask, h_tmask.data(), h_tmask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

          const dim3 dgrid(static_cast<unsigned>(n_h), static_cast<unsigned>(M_dec));
          kern::gpu::k_flash_tree_attention<true><<<dgrid, 256>>>(
              d_q, d_ki, d_vi, M_dec, prefix, n_h, n_hkv, D, scale, 0.0f,
              false, 0, total_t, d_pos, d_slots, d_tmask, d_ref, d_ks, d_vs, nullptr);
          // Single-CTA specialized wide path (no split-KV buffer)
          kern::gpu::launch_flash_attention<true>(
              nullptr, d_q, d_ki, d_vi, M_dec, prefix, n_h, n_hkv, D, scale, 0.0f,
              false, 0, total_t, d_pos, d_slots, d_tmask, d_wide, d_ks, d_vs, nullptr);
          // Multi-CTA Split-KV FlashDecoding path
          kern::gpu::launch_flash_attention<true>(
              nullptr, d_q, d_ki, d_vi, M_dec, prefix, n_h, n_hkv, D, scale, 0.0f,
              false, 0, total_t, d_pos, d_slots, d_tmask, d_split, d_ks, d_vs, nullptr,
              d_sk_out, d_sk_ml, max_sk_slots, prefix);
          (void)cudaDeviceSynchronize();

          std::vector<float> h_ref(q_h.size()), h_wide(q_h.size()), h_split(q_h.size());
          (void)cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_wide.data(), d_wide, h_wide.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_split.data(), d_split, h_split.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaFree(d_q); (void)cudaFree(d_ref); (void)cudaFree(d_wide); (void)cudaFree(d_split);
          (void)cudaFree(d_sk_out); (void)cudaFree(d_sk_ml);
          (void)cudaFree(d_ki); (void)cudaFree(d_vi); (void)cudaFree(d_ks); (void)cudaFree(d_vs);
          (void)cudaFree(d_pos); (void)cudaFree(d_slots); (void)cudaFree(d_tmask);

          float e_wide = 0.0f, e_split = 0.0f;
          for (size_t i = 0; i < h_ref.size(); ++i) {
            e_wide = std::max(e_wide, std::fabs(h_ref[i] - h_wide[i]));
            e_split = std::max(e_split, std::fabs(h_ref[i] - h_split[i]));
          }
          const double c_wide = cosine_similarity(h_ref, h_wide);
          const double c_split = cosine_similarity(h_ref, h_split);
          const bool ok_dec = (c_wide > 0.99999) && (c_split > 0.99999) && (e_wide < 1e-3f) && (e_split < 1e-3f);
          if (!ok_dec) ++failures;
          std::printf(" [%s] FlashDecoding Wide & Split-KV (d=%d, INT8-KV, pfx=%d, M=%d tree): wide_err=%.2e | split_err=%.2e\n",
                      ok_dec ? "PASS" : "FAIL", D, prefix, M_dec, e_wide, e_split);
        }
      }
    }
  }

  // ---- Suite 6: Standard GGML 28-Format Blackwell GPU Kernels (M=1 Warp GEMV + M=32 cuBLAS Strip) & Heterogeneous Dense ----
  {
    const uint32_t ggml_types[] = {
        static_cast<uint32_t>(vx::GgmlType::F32),
        static_cast<uint32_t>(vx::GgmlType::F16),
        static_cast<uint32_t>(vx::GgmlType::BF16),
        static_cast<uint32_t>(vx::GgmlType::Q4_0),
        static_cast<uint32_t>(vx::GgmlType::Q4_1),
        static_cast<uint32_t>(vx::GgmlType::Q5_0),
        static_cast<uint32_t>(vx::GgmlType::Q5_1),
        static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_1),
        static_cast<uint32_t>(vx::GgmlType::Q1_0),
        static_cast<uint32_t>(vx::GgmlType::Q2_0),
        static_cast<uint32_t>(vx::GgmlType::Q2_K),
        static_cast<uint32_t>(vx::GgmlType::Q3_K),
        static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q5_K),
        static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::Q8_K),
        static_cast<uint32_t>(vx::GgmlType::IQ1_S),
        static_cast<uint32_t>(vx::GgmlType::IQ1_M),
        static_cast<uint32_t>(vx::GgmlType::IQ2_XXS),
        static_cast<uint32_t>(vx::GgmlType::IQ2_XS),
        static_cast<uint32_t>(vx::GgmlType::IQ2_S),
        static_cast<uint32_t>(vx::GgmlType::IQ3_XXS),
        static_cast<uint32_t>(vx::GgmlType::IQ3_S),
        static_cast<uint32_t>(vx::GgmlType::IQ4_NL),
        static_cast<uint32_t>(vx::GgmlType::IQ4_XS),
        static_cast<uint32_t>(vx::GgmlType::TQ1_0),
        static_cast<uint32_t>(vx::GgmlType::TQ2_0),
    };
    const int N_g = 64;   // Aligned multiple of 8 so M=32 exercises k_unpack_ggml_strip_f16 + cuBLAS Tensor Core
    const int K_g = 512;
    const int M_g = 32;
    std::vector<float> xg_h(static_cast<size_t>(M_g) * K_g);
    for (float& v : xg_h) v = nd(rng) * 3.0f;
    std::vector<__half> xg_f16(xg_h.size());
    for (size_t i = 0; i < xg_h.size(); ++i) xg_f16[i] = __float2half_rn(xg_h[i]);

    float *dg_x = nullptr, *dg_y1 = nullptr, *dg_y32 = nullptr;
    __half* dg_x16 = nullptr;
    void* dg_scr = nullptr;
    const size_t scr_bytes = static_cast<size_t>(K_g) * sizeof(__half) * 64;
    (void)cudaMalloc(&dg_x, xg_h.size() * sizeof(float));
    (void)cudaMalloc(&dg_x16, xg_f16.size() * sizeof(__half));
    (void)cudaMalloc(&dg_y1, static_cast<size_t>(N_g) * sizeof(float));
    (void)cudaMalloc(&dg_y32, static_cast<size_t>(M_g) * N_g * sizeof(float));
    (void)cudaMalloc(&dg_scr, scr_bytes);
    (void)cudaMemcpy(dg_x, xg_h.data(), xg_h.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dg_x16, xg_f16.data(), xg_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);

    auto fill_safe_ggml_weights = [&](uint32_t tp, std::vector<uint8_t>& w_raw, int nrows, int ncols, size_t rb) {
      auto wr16 = [](uint8_t* p, uint16_t v) {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>(v >> 8);
      };
      auto wrf32 = [](uint8_t* p, float v) { std::memcpy(p, &v, sizeof(v)); };
      std::uniform_real_distribution<float> ud_w(-0.5f, 0.5f);
      std::uniform_real_distribution<float> ud_sc(0.005f, 0.03f);
      std::uniform_real_distribution<float> ud_sc_k(0.0005f, 0.003f);
      const auto gt = static_cast<vx::GgmlType>(tp);
      if (gt == vx::GgmlType::F32) {
        auto* fp = reinterpret_cast<float*>(w_raw.data());
        for (size_t i = 0; i < static_cast<size_t>(nrows) * ncols; ++i) fp[i] = ud_w(rng);
        return;
      }
      if (gt == vx::GgmlType::F16) {
        for (size_t i = 0; i < static_cast<size_t>(nrows) * ncols; ++i) {
          wr16(w_raw.data() + i * 2, vx::quant::fp32_to_fp16(ud_w(rng)));
        }
        return;
      }
      if (gt == vx::GgmlType::BF16) {
        for (size_t i = 0; i < static_cast<size_t>(nrows) * ncols; ++i) {
          wr16(w_raw.data() + i * 2, vx::quant::fp32_to_bf16(ud_w(rng)));
        }
        return;
      }
      for (uint8_t& b : w_raw) b = static_cast<uint8_t>(rng() & 0xFFu);
      int blk_elems = 32;
      switch (gt) {
        case vx::GgmlType::Q1_0: blk_elems = 128; break;
        case vx::GgmlType::Q2_0: blk_elems = 64; break;
        case vx::GgmlType::Q2_K:
        case vx::GgmlType::Q3_K:
        case vx::GgmlType::Q4_K:
        case vx::GgmlType::Q5_K:
        case vx::GgmlType::Q6_K:
        case vx::GgmlType::Q8_K:
        case vx::GgmlType::IQ1_S:
        case vx::GgmlType::IQ1_M:
        case vx::GgmlType::IQ2_XXS:
        case vx::GgmlType::IQ2_XS:
        case vx::GgmlType::IQ2_S:
        case vx::GgmlType::IQ3_XXS:
        case vx::GgmlType::IQ3_S:
        case vx::GgmlType::IQ4_XS:
        case vx::GgmlType::TQ1_0:
        case vx::GgmlType::TQ2_0: blk_elems = 256; break;
        default: blk_elems = 32; break;
      }
      const int nblk = ncols / blk_elems;
      const size_t blk_b = rb / static_cast<size_t>(nblk);
      for (int r = 0; r < nrows; ++r) {
        uint8_t* rowp = w_raw.data() + static_cast<size_t>(r) * rb;
        for (int bi = 0; bi < nblk; ++bi) {
          uint8_t* bp = rowp + static_cast<size_t>(bi) * blk_b;
          switch (gt) {
            case vx::GgmlType::Q4_0:
            case vx::GgmlType::Q5_0:
            case vx::GgmlType::Q8_0:
            case vx::GgmlType::Q1_0:
            case vx::GgmlType::Q2_0:
            case vx::GgmlType::IQ4_NL:
              wr16(bp, vx::quant::fp32_to_fp16(ud_sc(rng)));
              break;
            case vx::GgmlType::Q4_1:
            case vx::GgmlType::Q5_1:
            case vx::GgmlType::Q8_1:
              wr16(bp, vx::quant::fp32_to_fp16(ud_sc(rng)));
              wr16(bp + 2, vx::quant::fp32_to_fp16(ud_sc(rng)));
              break;
            case vx::GgmlType::Q2_K:
              wr16(bp + 80, vx::quant::fp32_to_fp16(ud_sc_k(rng)));
              wr16(bp + 82, vx::quant::fp32_to_fp16(ud_sc_k(rng)));
              break;
            case vx::GgmlType::Q3_K:
              wr16(bp + 108, vx::quant::fp32_to_fp16(ud_sc_k(rng)));
              break;
            case vx::GgmlType::Q4_K:
            case vx::GgmlType::Q5_K:
              wr16(bp, vx::quant::fp32_to_fp16(ud_sc_k(rng)));
              wr16(bp + 2, vx::quant::fp32_to_fp16(ud_sc_k(rng)));
              break;
            case vx::GgmlType::Q6_K:
              wr16(bp + 208, vx::quant::fp32_to_fp16(ud_sc_k(rng)));
              break;
            case vx::GgmlType::Q8_K:
              wrf32(bp, ud_sc_k(rng));
              break;
            case vx::GgmlType::IQ1_S:
            case vx::GgmlType::IQ2_XXS:
            case vx::GgmlType::IQ2_XS:
            case vx::GgmlType::IQ2_S:
            case vx::GgmlType::IQ3_XXS:
            case vx::GgmlType::IQ3_S:
            case vx::GgmlType::IQ4_XS:
              wr16(bp, vx::quant::fp32_to_fp16(ud_sc_k(rng)));
              break;
            case vx::GgmlType::IQ1_M: {
              const uint16_t h16 = vx::quant::fp32_to_fp16(ud_sc_k(rng));
              bp[49] = static_cast<uint8_t>((bp[49] & 0x0Fu) | ((h16 & 0x000Fu) << 4));
              bp[51] = static_cast<uint8_t>((bp[51] & 0x0Fu) | (h16 & 0x00F0u));
              bp[53] = static_cast<uint8_t>((bp[53] & 0x0Fu) | ((h16 >> 4) & 0x00F0u));
              bp[55] = static_cast<uint8_t>((bp[55] & 0x0Fu) | ((h16 >> 8) & 0x00F0u));
              break;
            }
            case vx::GgmlType::TQ1_0:
              wr16(bp + 52, vx::quant::fp32_to_fp16(ud_sc(rng)));
              break;
            case vx::GgmlType::TQ2_0:
              wr16(bp + 64, vx::quant::fp32_to_fp16(ud_sc(rng)));
              break;
            default:
              break;
          }
        }
      }
    };

    int ggml_pass_cnt = 0;
    int ggml_total_cnt = 0;
    for (uint32_t tp : ggml_types) {
      ++ggml_total_cnt;
      const size_t rb = vx::quant::row_bytes(tp, K_g);
      std::vector<uint8_t> w_raw(static_cast<size_t>(N_g) * rb);
      fill_safe_ggml_weights(tp, w_raw, N_g, K_g, rb);
      std::vector<float> y_ref32(static_cast<size_t>(M_g) * N_g, 0.0f);
      std::vector<float> row_dq(static_cast<size_t>(K_g));
      for (int r = 0; r < N_g; ++r) {
        vx::quant::dequant_row(tp, w_raw.data() + static_cast<size_t>(r) * rb, K_g, row_dq.data());
        for (int m = 0; m < M_g; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_g; ++k) acc += static_cast<double>(row_dq[k]) * xg_h[static_cast<size_t>(m) * K_g + k];
          y_ref32[static_cast<size_t>(m) * N_g + r] = static_cast<float>(acc);
        }
      }
      uint8_t* dg_w = nullptr;
      (void)cudaMalloc(&dg_w, w_raw.size() + 64);
      (void)cudaMemset(dg_w + w_raw.size(), 0, 64);
      (void)cudaMemcpy(dg_w, w_raw.data(), w_raw.size(), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dg_w, rb, N_g, K_g, dg_x, K_g, nullptr, nullptr, nullptr,
                                          1, dg_y1, N_g, false, /*exact_fp32=*/true, /*allow_tc=*/true,
                                          dg_x16, /*force_wmma_fp16=*/true, dg_scr, scr_bytes, false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dg_w, rb, N_g, K_g, dg_x, K_g, nullptr, nullptr, nullptr,
                                          M_g, dg_y32, N_g, false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          dg_x16, /*force_wmma_fp16=*/true, dg_scr, scr_bytes, false);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_y1(N_g), h_y32(static_cast<size_t>(M_g) * N_g);
      (void)cudaMemcpy(h_y1.data(), dg_y1, h_y1.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y32.data(), dg_y32, h_y32.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(dg_w);

      std::vector<float> y_ref1(y_ref32.begin(), y_ref32.begin() + N_g);
      const double c1 = cosine_similarity(y_ref1, h_y1);
      const double c32 = cosine_similarity(y_ref32, h_y32);
      const bool ok_t = (c1 > 0.99999) && (c32 > 0.9999);
      if (ok_t) {
        ++ggml_pass_cnt;
      } else {
        ++failures;
        std::printf(" [FAIL] Standard GGML %-8s (N=%d, K=%d): M=1 cos=%.7f | M=32 cos=%.7f\n",
                    std::string(vx::ggml_type_name(tp)).c_str(), N_g, K_g, c1, c32);
      }
    }
    (void)cudaFree(dg_x); (void)cudaFree(dg_x16); (void)cudaFree(dg_y1); (void)cudaFree(dg_y32); (void)cudaFree(dg_scr);
    std::printf(" [%s] Standard GGML GPU Kernels (M=1 Warp GEMV + M=32 cuBLAS Strip): %d/%d formats passed\n",
                (ggml_pass_cnt == ggml_total_cnt) ? "PASS" : "FAIL", ggml_pass_cnt, ggml_total_cnt);

    // End-to-End Heterogeneous Mixed-Quant Dense Model (Q4_K/Q6_K/IQ4_XS/Q8_0/BF16, head_dim=80 Linear & head_dim=128 YaRN)
    for (int mode = 0; mode < 2; ++mode) {
      const int hd = (mode == 0) ? 80 : 128;
      const auto rscale = (mode == 0) ? model::RopeScalingType::Linear : model::RopeScalingType::Yarn;
      const auto syn_het = ref::make_synthetic_heterogeneous_dense(2, 256, 512, 64, hd, rscale);
      plan::SplitPlan hp{};
      hp.attn_layers_in_vram = syn_het.spec.n_layer;
      hp.pinned_head_vram_bytes = syn_het.spec.bytes_head + syn_het.spec.bytes_norms;
      hp.layers.resize(2);
      for (int l = 0; l < 2; ++l) {
        hp.layers[l].layer_idx = l;
        hp.layers[l].attn_in_vram = true;
        hp.layers[l].ffn_unit_neurons = 256;
        hp.layers[l].total_ffn_blocks128 = 2;
        hp.layers[l].vram_ffn_blocks128 = 2;
      }
      ref::GoldenCpuReference het_gold(syn_het, 64, /*kv_int8=*/true);
      engine::EngineConfig hcfg;
      hcfg.device = device;
      hcfg.max_context = 64;
      engine::HybridDenseEngine het_eng(syn_het, hp, hcfg);

      const std::vector<int32_t> htoks = {2, 9, 17, 25, 33, 41, 17, 25, 55, 11};
      std::vector<float> rl(64), gl(64), pl(64);
      double max_kl_h = 0.0;
      for (int32_t tk : htoks) {
        het_gold.forward_token(tk, rl.data());
        (void)het_eng.decode_one(tk, gl.data());
        max_kl_h = std::max(max_kl_h, kl_divergence_logits(rl.data(), gl.data(), 64));
      }
      het_eng.reset_kv();
      (void)het_eng.prefill(htoks, pl.data());
      const double pf_kl_h = kl_divergence_logits(rl.data(), pl.data(), 64);
      const bool ok_het = (max_kl_h < 2e-3) && (pf_kl_h < 2e-3);
      if (!ok_het) ++failures;
      std::printf(" [%s] Heterogeneous Mixed-GGUF Dense (head_dim=%d, %s RoPE): decode_KL=%.2e, prefill_KL=%.2e\n",
                  ok_het ? "PASS" : "FAIL", hd, (mode == 0) ? "Linear" : "YaRN", max_kl_h, pf_kl_h);
    }
  }

  std::printf("================================================================================\n");
  std::printf(" kcheck summary: %d failure(s)\n", failures);
  std::printf("================================================================================\n");
  return failures == 0 ? 0 : 1;
}

// Wave 3B: Force real CUDA 12.9 SASS compilation of all new/modified kernels for ptxas zero-spill auditing.
[[maybe_unused]] void axd_hyper_w3_link_verify_kernels(cudaStream_t stream) {
  if (stream != reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1))) return;
  axd::multi::ExecTopologyDesc topo{};
  topo.world = 4;
  topo.sm_count = 170;
  topo.link_kind = axd::multi::CommLinkKind::NvLinkMesh;
  axd::kern::tp2::TpPeerPtrs4 peers{};
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, true, 2, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, false, 3, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, true, 4, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, false, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, true, true, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  // Non-128-aligned NVLink fallback (exercises k_tp_ll16_elem_allreduce for world in {2,3,4})
  for (int w = 2; w <= 4; ++w) {
    topo.world = w;
    axd::kern::tp2::launch_tp_collective_fused(
        stream, topo, false, false, nullptr, nullptr, 1, 192, peers, 0, nullptr, 0,
        nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, false, nullptr, 1e-6f, false,
        nullptr, nullptr, nullptr, nullptr, false);
    axd::kern::tp2::launch_tp_collective_fused(
        stream, topo, true, false, nullptr, nullptr, 1, 192, peers, 0, nullptr, 0,
        nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, false, nullptr, 1e-6f, false,
        nullptr, nullptr, nullptr, nullptr, false);
  }
  topo.world = 4;
  topo.link_kind = axd::multi::CommLinkKind::PcieP2P;
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, false, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  topo.link_kind = axd::multi::CommLinkKind::HostMailbox;
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, true, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 2, 0, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 3, 1, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 4, 2, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::nvfp4_gpu::launch_nvfp4_direct_push_ll16_epilogue(stream, true, 2, nullptr, 1, 128, 1, nullptr, nullptr, nullptr, nullptr, 0);
  axd::kern::nvfp4_gpu::launch_nvfp4_direct_push_ll16_epilogue(stream, false, 4, nullptr, 1, 128, 1, nullptr, nullptr, nullptr, nullptr, 0);
  axd::kern::gpu::launch_logit_softcap_and_topk64_lse(
      stream, nullptr, 1, 1024, 0.0f, 1.0f, false,
      nullptr, nullptr, nullptr, static_cast<double*>(nullptr),
      nullptr, nullptr, nullptr, static_cast<double*>(nullptr), nullptr, nullptr);
  axd::kern::gpu::launch_flash_paged_splitk_d128(
      stream, 170, nullptr, nullptr, nullptr, 4, 1024, 8, 2, 0.088f, 0.0f,
      false, 0, 0, nullptr, nullptr, 16, 0, 2, nullptr, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr);
  axd::kern::gpu::launch_dcp_merge_lse_shards(stream, nullptr, nullptr, 3, 1, 8, 128, nullptr);
}

}  // namespace axd::cli
