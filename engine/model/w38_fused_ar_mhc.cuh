// W38-4: Port of Bonelli Wave 5G strictly 0-ULP FUSED_AR_MHC (DSGB10_FUSED_AR_MHC=1, default 0).
// Single-launch 1-CTA-per-row fused persistent kernel for solo/low-R decode (1 <= R <= kLowRows = 8):
//   RoCE AllReduce-Sum + mHC (hc_post + hc_comb + hc_pre) + RMSNorm(5120) + MXFP8 (/ optional MXFP4) Quant
//
// Key properties:
//   - grid = (R, 1, 1), block = (640, 1, 1) (20 warps/row, __launch_bounds__(640, 1), 0 STACK / 0 LOCAL).
//   - At R=1: gridDim.x == 1 eliminates all 3 inter-CTA atomics/fences/spins in post_grid/wait_all/finish_grid.
//   - At R=2..8: R parallel CTAs (1 CTA/row <= 8 <= 48 SMs), zero cross-CTA RMSNorm barrier.
//   - 100% coalesced 512B/warp contiguous host-ring loads (1 pass for BF16 attn, 2 passes for FP32 FFN with 8x MLP).
//   - Overlaps static norm_w, all 4 mHC residual stream copies (40 KB/row), and mHC coeffs with RoCE flight.
//   - Zero intermediate yraw DRAM round-trip; skips dead y_norm BF16 store when caller passes y_norm_opt == nullptr.
//   - Strict 0-ULP bit-for-bit parity:
//       * kNorm256 = true  (default): matches dsk::rmsnorm_scale (256 threads, c = t, t+256, t+512, 8 warps)
//         used by gemv_fp8_norm / gemv_fp8w_f32_norm / gemv_bf16_norm on R=1..8.
//       * kNorm256 = false: matches standalone dsk::k_rmsnorm_5120 (320 threads, c = t, t+320, 10 warps).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/launch.h"
#include "attn/mhc_dev.cuh"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "model/ops.h"

namespace model::ops::w38 {

inline constexpr int kThreads = 640;
inline constexpr int kMaxChunks = kDim / 512;

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ void launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ float chunk_sum(const float* chunks, int nchunks, int R, int r, int v) {
  float pc[kMaxChunks], m = 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) pc[c] = c < nchunks ? chunks[((size_t)c * R + r) * 25 + v] : 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) m = __fadd_rn(m, pc[c]);
  return m;
}

// Bit-exact hc_post + hc_comb + hc_pre on 4 contiguous columns (kF32 path); supports in-place stream == res.
__device__ __forceinline__ uint2 hc_post_pre_u2(uint2 sv, uint2 rx0, uint2 rx1, uint2 rx2, uint2 rx3,
                                                const float* __restrict__ s_mhc_r, uint16_t* stream_r, int d0) {
  const float v0 = dsk::bf16_lo(sv.x), v1 = dsk::bf16_hi(sv.x);
  const float v2 = dsk::bf16_lo(sv.y), v3 = dsk::bf16_hi(sv.y);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    const float poc = s_mhc_r[c];
    const float c0 = s_mhc_r[4 + c], c1 = s_mhc_r[8 + c], c2 = s_mhc_r[12 + c], c3 = s_mhc_r[16 + c];
    const float prc = s_mhc_r[20 + c];
    auto one = [&](float u0, float u1, float u2, float u3, float vm) -> uint16_t {
      float acc = __fadd_rn(__fmul_rn(c0, u0), __fmul_rn(c1, u1));
      acc = __fadd_rn(acc, __fmul_rn(c2, u2));
      acc = __fadd_rn(acc, __fmul_rn(c3, u3));
      return f2bf(__fadd_rn(__fmul_rn(poc, vm), acc));
    };
    const uint16_t y0 = one(dsk::bf16_lo(rx0.x), dsk::bf16_lo(rx1.x), dsk::bf16_lo(rx2.x), dsk::bf16_lo(rx3.x), v0);
    const uint16_t y1 = one(dsk::bf16_hi(rx0.x), dsk::bf16_hi(rx1.x), dsk::bf16_hi(rx2.x), dsk::bf16_hi(rx3.x), v1);
    const uint16_t y2 = one(dsk::bf16_lo(rx0.y), dsk::bf16_lo(rx1.y), dsk::bf16_lo(rx2.y), dsk::bf16_lo(rx3.y), v2);
    const uint16_t y3 = one(dsk::bf16_hi(rx0.y), dsk::bf16_hi(rx1.y), dsk::bf16_hi(rx2.y), dsk::bf16_hi(rx3.y), v3);
    *reinterpret_cast<uint2*>(stream_r + (size_t)c * kDim + d0) =
        make_uint2((uint32_t)y0 | ((uint32_t)y1 << 16), (uint32_t)y2 | ((uint32_t)y3 << 16));
    const float t0 = __fmul_rn(prc, bf2f(y0)), t1 = __fmul_rn(prc, bf2f(y1));
    const float t2 = __fmul_rn(prc, bf2f(y2)), t3 = __fmul_rn(prc, bf2f(y3));
    a0 = (c == 0) ? t0 : __fadd_rn(a0, t0);
    a1 = (c == 0) ? t1 : __fadd_rn(a1, t1);
    a2 = (c == 0) ? t2 : __fadd_rn(a2, t2);
    a3 = (c == 0) ? t3 : __fadd_rn(a3, t3);
  }
  return make_uint2((uint32_t)f2bf(a0) | ((uint32_t)f2bf(a1) << 16), (uint32_t)f2bf(a2) | ((uint32_t)f2bf(a3) << 16));
}

// Bit-exact hc_post + hc_comb + hc_pre on 8 contiguous columns (BF16 path); supports in-place stream == res.
__device__ __forceinline__ uint4 hc_post_pre_u4(uint4 sv, uint4 rx0, uint4 rx1, uint4 rx2, uint4 rx3,
                                                const float* __restrict__ s_mhc_r, uint16_t* stream_r, int d0) {
  const float v0 = dsk::bf16_lo(sv.x), v1 = dsk::bf16_hi(sv.x);
  const float v2 = dsk::bf16_lo(sv.y), v3 = dsk::bf16_hi(sv.y);
  const float v4 = dsk::bf16_lo(sv.z), v5 = dsk::bf16_hi(sv.z);
  const float v6 = dsk::bf16_lo(sv.w), v7 = dsk::bf16_hi(sv.w);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    const float poc = s_mhc_r[c];
    const float c0 = s_mhc_r[4 + c], c1 = s_mhc_r[8 + c], c2 = s_mhc_r[12 + c], c3 = s_mhc_r[16 + c];
    const float prc = s_mhc_r[20 + c];
    auto one = [&](float u0, float u1, float u2, float u3, float vm) -> uint16_t {
      float acc = __fadd_rn(__fmul_rn(c0, u0), __fmul_rn(c1, u1));
      acc = __fadd_rn(acc, __fmul_rn(c2, u2));
      acc = __fadd_rn(acc, __fmul_rn(c3, u3));
      return f2bf(__fadd_rn(__fmul_rn(poc, vm), acc));
    };
    const uint16_t y0 = one(dsk::bf16_lo(rx0.x), dsk::bf16_lo(rx1.x), dsk::bf16_lo(rx2.x), dsk::bf16_lo(rx3.x), v0);
    const uint16_t y1 = one(dsk::bf16_hi(rx0.x), dsk::bf16_hi(rx1.x), dsk::bf16_hi(rx2.x), dsk::bf16_hi(rx3.x), v1);
    const uint16_t y2 = one(dsk::bf16_lo(rx0.y), dsk::bf16_lo(rx1.y), dsk::bf16_lo(rx2.y), dsk::bf16_lo(rx3.y), v2);
    const uint16_t y3 = one(dsk::bf16_hi(rx0.y), dsk::bf16_hi(rx1.y), dsk::bf16_hi(rx2.y), dsk::bf16_hi(rx3.y), v3);
    const uint16_t y4 = one(dsk::bf16_lo(rx0.z), dsk::bf16_lo(rx1.z), dsk::bf16_lo(rx2.z), dsk::bf16_lo(rx3.z), v4);
    const uint16_t y5 = one(dsk::bf16_hi(rx0.z), dsk::bf16_hi(rx1.z), dsk::bf16_hi(rx2.z), dsk::bf16_hi(rx3.z), v5);
    const uint16_t y6 = one(dsk::bf16_lo(rx0.w), dsk::bf16_lo(rx1.w), dsk::bf16_lo(rx2.w), dsk::bf16_lo(rx3.w), v6);
    const uint16_t y7 = one(dsk::bf16_hi(rx0.w), dsk::bf16_hi(rx1.w), dsk::bf16_hi(rx2.w), dsk::bf16_hi(rx3.w), v7);
    *reinterpret_cast<uint4*>(stream_r + (size_t)c * kDim + d0) =
        make_uint4((uint32_t)y0 | ((uint32_t)y1 << 16), (uint32_t)y2 | ((uint32_t)y3 << 16),
                   (uint32_t)y4 | ((uint32_t)y5 << 16), (uint32_t)y6 | ((uint32_t)y7 << 16));
    const float t0 = __fmul_rn(prc, bf2f(y0)), t1 = __fmul_rn(prc, bf2f(y1));
    const float t2 = __fmul_rn(prc, bf2f(y2)), t3 = __fmul_rn(prc, bf2f(y3));
    const float t4 = __fmul_rn(prc, bf2f(y4)), t5 = __fmul_rn(prc, bf2f(y5));
    const float t6 = __fmul_rn(prc, bf2f(y6)), t7 = __fmul_rn(prc, bf2f(y7));
    a0 = (c == 0) ? t0 : __fadd_rn(a0, t0);
    a1 = (c == 0) ? t1 : __fadd_rn(a1, t1);
    a2 = (c == 0) ? t2 : __fadd_rn(a2, t2);
    a3 = (c == 0) ? t3 : __fadd_rn(a3, t3);
    a4 = (c == 0) ? t4 : __fadd_rn(a4, t4);
    a5 = (c == 0) ? t5 : __fadd_rn(a5, t5);
    a6 = (c == 0) ? t6 : __fadd_rn(a6, t6);
    a7 = (c == 0) ? t7 : __fadd_rn(a7, t7);
  }
  return make_uint4((uint32_t)f2bf(a0) | ((uint32_t)f2bf(a1) << 16), (uint32_t)f2bf(a2) | ((uint32_t)f2bf(a3) << 16),
                    (uint32_t)f2bf(a4) | ((uint32_t)f2bf(a5) << 16), (uint32_t)f2bf(a6) | ((uint32_t)f2bf(a7) << 16));
}

__device__ __forceinline__ void acc8_ss(uint4 v, float& ss) {
  float a, b;
  a = dsk::bf16_lo(v.x), b = dsk::bf16_hi(v.x);
  ss = fmaf(a, a, ss);
  ss = fmaf(b, b, ss);
  a = dsk::bf16_lo(v.y), b = dsk::bf16_hi(v.y);
  ss = fmaf(a, a, ss);
  ss = fmaf(b, b, ss);
  a = dsk::bf16_lo(v.z), b = dsk::bf16_hi(v.z);
  ss = fmaf(a, a, ss);
  ss = fmaf(b, b, ss);
  a = dsk::bf16_lo(v.w), b = dsk::bf16_hi(v.w);
  ss = fmaf(a, a, ss);
  ss = fmaf(b, b, ss);
}

template <bool kEmitFp4>
__device__ __forceinline__ void emit4_norm_quant(size_t r, uint2 v, uint2 wv, int d0, float inv_rms,
                                                 uint16_t* __restrict__ y_norm, uint8_t* __restrict__ xq,
                                                 uint8_t* __restrict__ xs, uint8_t* __restrict__ xq4,
                                                 uint8_t* __restrict__ xs4, int lane) {
  const uint32_t p0 = dsk::pack_bf16x2(dsk::bf16_lo(wv.x) * (dsk::bf16_lo(v.x) * inv_rms),
                                       dsk::bf16_hi(wv.x) * (dsk::bf16_hi(v.x) * inv_rms));
  const uint32_t p1 = dsk::pack_bf16x2(dsk::bf16_lo(wv.y) * (dsk::bf16_lo(v.y) * inv_rms),
                                       dsk::bf16_hi(wv.y) * (dsk::bf16_hi(v.y) * inv_rms));
  if (y_norm) *reinterpret_cast<uint2*>(y_norm + r * kDim + d0) = make_uint2(p0, p1);
  if (xq || (kEmitFp4 && xq4)) {
    const float y0 = dsk::bf16_lo(p0), y1 = dsk::bf16_hi(p0);
    const float y2 = dsk::bf16_lo(p1), y3 = dsk::bf16_hi(p1);
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    if (xq) {
      const uint32_t e = dsk::act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      *reinterpret_cast<uint32_t*>(xq + r * kDim + d0) = dsk::e4m3x4_hw(y0, y1, y2, y3, inv);
      if ((lane & 7) == 0 && xs) xs[r * (kDim / 32) + (d0 >> 5)] = (uint8_t)e;
    }
    if constexpr (kEmitFp4) {
      if (xq4) {
        const uint32_t ex = dsk::act_scale_byte_fp4(amax);
        const float inv4 = __uint_as_float((254u - ex) << 23);
        const uint16_t w2 = static_cast<uint16_t>(dsk::e2m1x2_pack(y0 * inv4, y1 * inv4) |
                                                  (dsk::e2m1x2_pack(y2 * inv4, y3 * inv4) << 8));
        reinterpret_cast<uint16_t*>(xq4 + r * (kDim / 2) + (d0 >> 5) * 16)[lane & 7] = w2;
        if ((lane & 7) == 0 && xs4) xs4[r * (kDim / 32) + (d0 >> 5)] = (uint8_t)ex;
      }
    }
  }
}

template <bool kEmitFp4>
__device__ __forceinline__ void emit8_norm_quant(size_t r, uint4 v, uint4 wv, int d0, float inv_rms,
                                                 uint16_t* __restrict__ y_norm, uint8_t* __restrict__ xq,
                                                 uint8_t* __restrict__ xs, uint8_t* __restrict__ xq4,
                                                 uint8_t* __restrict__ xs4, int lane) {
  const uint32_t p0 = dsk::pack_bf16x2(dsk::bf16_lo(wv.x) * (dsk::bf16_lo(v.x) * inv_rms),
                                       dsk::bf16_hi(wv.x) * (dsk::bf16_hi(v.x) * inv_rms));
  const uint32_t p1 = dsk::pack_bf16x2(dsk::bf16_lo(wv.y) * (dsk::bf16_lo(v.y) * inv_rms),
                                       dsk::bf16_hi(wv.y) * (dsk::bf16_hi(v.y) * inv_rms));
  const uint32_t p2 = dsk::pack_bf16x2(dsk::bf16_lo(wv.z) * (dsk::bf16_lo(v.z) * inv_rms),
                                       dsk::bf16_hi(wv.z) * (dsk::bf16_hi(v.z) * inv_rms));
  const uint32_t p3 = dsk::pack_bf16x2(dsk::bf16_lo(wv.w) * (dsk::bf16_lo(v.w) * inv_rms),
                                       dsk::bf16_hi(wv.w) * (dsk::bf16_hi(v.w) * inv_rms));
  if (y_norm) *reinterpret_cast<uint4*>(y_norm + r * kDim + d0) = make_uint4(p0, p1, p2, p3);
  if (xq || (kEmitFp4 && xq4)) {
    const float y0 = dsk::bf16_lo(p0), y1 = dsk::bf16_hi(p0);
    const float y2 = dsk::bf16_lo(p1), y3 = dsk::bf16_hi(p1);
    const float y4 = dsk::bf16_lo(p2), y5 = dsk::bf16_hi(p2);
    const float y6 = dsk::bf16_lo(p3), y7 = dsk::bf16_hi(p3);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                       fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (xq) {
      const uint32_t e = dsk::act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(dsk::e4m3x4_hw(y0, y1, y2, y3, inv), dsk::e4m3x4_hw(y4, y5, y6, y7, inv));
      *reinterpret_cast<uint2*>(xq + r * kDim + d0) = qv;
      if ((lane & 3) == 0 && xs) xs[r * (kDim / 32) + (d0 >> 5)] = (uint8_t)e;
    }
    if constexpr (kEmitFp4) {
      if (xq4) {
        const uint32_t ex = dsk::act_scale_byte_fp4(amax);
        const float inv4 = __uint_as_float((254u - ex) << 23);
        const uint32_t w4 = dsk::e2m1x2_pack(y0 * inv4, y1 * inv4) |
                            (dsk::e2m1x2_pack(y2 * inv4, y3 * inv4) << 8) |
                            (dsk::e2m1x2_pack(y4 * inv4, y5 * inv4) << 16) |
                            (dsk::e2m1x2_pack(y6 * inv4, y7 * inv4) << 24);
        reinterpret_cast<uint32_t*>(xq4 + r * (kDim / 2) + (d0 >> 5) * 16)[lane & 3] = w4;
        if ((lane & 3) == 0 && xs4) xs4[r * (kDim / 32) + (d0 >> 5)] = (uint8_t)ex;
      }
    }
  }
}

template <bool kF32, bool kMixes, bool kNorm256 = true, bool kEmitFp4 = false>
__global__ void __launch_bounds__(kThreads, 1)
    k_fused_ar_mhc_rmsnorm_quant(comm::DevChannel ch, const uint8_t* __restrict__ part, int R,
                                 const float* __restrict__ chunks, int nchunks, const float* __restrict__ scale,
                                 const float* __restrict__ base, const uint16_t* res, float* pre, float* post,
                                 float* comb, const uint16_t* __restrict__ norm_w, float eps, uint16_t* stream,
                                 uint8_t* __restrict__ xq, uint8_t* __restrict__ xs, uint8_t* __restrict__ xq4,
                                 uint8_t* __restrict__ xs4, uint16_t* __restrict__ y_norm, uint16_t* __restrict__ yraw,
                                 uint16_t* __restrict__ sub) {
  constexpr int ES = kF32 ? 4 : 2;
  constexpr int kSmemVecs = kNorm256 ? (kF32 ? 640 : 384) : 320;
  __shared__ float s_mhc[24];          // [0..3]: post, [4..19]: comb, [20..23]: pre
  __shared__ float s_red[10];          // 8-warp (kNorm256) or 10-warp (!kNorm256) RMSNorm reduction
  __shared__ uint4 s_yv[kSmemVecs];    // 6 KB (BF16) or 10 KB (FP32) SMEM for 0-ULP variance reduction
  const int r = (int)blockIdx.x;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // Preload static gamma weights (and Sinkhorn weights when kMixes) before PDL wait.
  float sc = 0.f, bs = 0.f;
  if constexpr (kMixes) {
    if (r == 0 && warp < R) {
      sc = attn::hc_lane_scale(scale, lane);
      bs = attn::hc_lane_base(base, lane);
    }
  }
  uint4 w_bf{};
  uint2 w_f0{}, w_f1{};
  if constexpr (kF32) {
    w_f0 = *reinterpret_cast<const uint2*>(norm_w + 4 * tid);
    w_f1 = *reinterpret_cast<const uint2*>(norm_w + 2560 + 4 * tid);
  } else {
    w_bf = *reinterpret_cast<const uint4*>(norm_w + 8 * tid);
  }

  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  if constexpr (kF32) {
    const size_t off0 = ((size_t)r * kDim + 4 * tid) * 4;
    const size_t off1 = ((size_t)r * kDim + 2560 + 4 * tid) * 4;
    *reinterpret_cast<uint4*>(sb + off0) = *reinterpret_cast<const uint4*>(part + off0);
    *reinterpret_cast<uint4*>(sb + off1) = *reinterpret_cast<const uint4*>(part + off1);
  } else {
    const size_t off0 = ((size_t)r * kDim + 8 * tid) * 2;
    *reinterpret_cast<uint4*>(sb + off0) = *reinterpret_cast<const uint4*>(part + off0);
  }
  const size_t moff = (size_t)R * kDim * ES;
  if constexpr (kMixes) {
    if (tid < 25)
      reinterpret_cast<float*>(sb + moff)[r * kMixStride + tid] = chunk_sum(chunks, nchunks, R, r, tid);
  }
  comm::post_grid(ch, s, (uint32_t)(moff + (kMixes ? (size_t)R * kMixStride * 4 : 0)));
  launch_dependents();

  // Overlap ALL residual stream copies & mHC coefficient preloads with RoCE collective flight.
  const uint16_t* res_r = res + (size_t)r * kHcDim;
  uint4 rx0_bf{}, rx1_bf{}, rx2_bf{}, rx3_bf{};
  uint2 rx0_f0{}, rx1_f0{}, rx2_f0{}, rx3_f0{};
  uint2 rx0_f1{}, rx1_f1{}, rx2_f1{}, rx3_f1{};
  if constexpr (kF32) {
    rx0_f0 = *reinterpret_cast<const uint2*>(res_r + (size_t)0 * kDim + 4 * tid);
    rx1_f0 = *reinterpret_cast<const uint2*>(res_r + (size_t)1 * kDim + 4 * tid);
    rx2_f0 = *reinterpret_cast<const uint2*>(res_r + (size_t)2 * kDim + 4 * tid);
    rx3_f0 = *reinterpret_cast<const uint2*>(res_r + (size_t)3 * kDim + 4 * tid);
    rx0_f1 = *reinterpret_cast<const uint2*>(res_r + (size_t)0 * kDim + 2560 + 4 * tid);
    rx1_f1 = *reinterpret_cast<const uint2*>(res_r + (size_t)1 * kDim + 2560 + 4 * tid);
    rx2_f1 = *reinterpret_cast<const uint2*>(res_r + (size_t)2 * kDim + 2560 + 4 * tid);
    rx3_f1 = *reinterpret_cast<const uint2*>(res_r + (size_t)3 * kDim + 2560 + 4 * tid);
  } else {
    rx0_bf = *reinterpret_cast<const uint4*>(res_r + (size_t)0 * kDim + 8 * tid);
    rx1_bf = *reinterpret_cast<const uint4*>(res_r + (size_t)1 * kDim + 8 * tid);
    rx2_bf = *reinterpret_cast<const uint4*>(res_r + (size_t)2 * kDim + 8 * tid);
    rx3_bf = *reinterpret_cast<const uint4*>(res_r + (size_t)3 * kDim + 8 * tid);
  }
  if constexpr (!kMixes) {
    if (tid < 4) s_mhc[tid] = post[r * 4 + tid];
    else if (tid < 20) s_mhc[tid] = comb[r * 16 + (tid - 4)];
    else if (tid < 24) s_mhc[tid] = pre[r * 4 + (tid - 20)];
  }

  if constexpr (kMixes) {
    comm::wait_all(ch, s, [&] {
      if (warp >= R) return;
      float mv = 0.f;
      if (lane < 25) {
        const size_t o = moff + ((size_t)warp * kMixStride + lane) * 4;
        mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
        for (int k = 1; k < kRanks; ++k)
          mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
      }
      const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
      if (lane < kHc) pre[warp * kHc + lane] = m;
      else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
      else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
    });
    if (tid < 4) s_mhc[tid] = __ldcg(post + r * 4 + tid);
    else if (tid < 20) s_mhc[tid] = __ldcg(comb + r * 16 + (tid - 4));
    else if (tid < 24) s_mhc[tid] = __ldcg(pre + r * 4 + (tid - 20));
    __syncthreads();
  } else {
    comm::wait_all(ch, s);  // ends with __syncthreads(): s_mhc[0..23] is visible to all warps
  }

  uint16_t* stream_r = stream + (size_t)r * kHcDim;
  if constexpr (kF32) {
    const size_t off0 = ((size_t)r * kDim + 4 * tid) * 4;
    const size_t off1 = ((size_t)r * kDim + 2560 + 4 * tid) * 4;
    const int p = comm::slot(s);
    // 8x MLP: hoist all 4 ranks x 2 halves ld.global.cv loads upfront, then sum in strict rank order 0..3.
    const uint4 p00 = comm::ld_cv16(ch.src[p][0] + off0);
    const uint4 p01 = comm::ld_cv16(ch.src[p][1] + off0);
    const uint4 p02 = comm::ld_cv16(ch.src[p][2] + off0);
    const uint4 p03 = comm::ld_cv16(ch.src[p][3] + off0);
    const uint4 p10 = comm::ld_cv16(ch.src[p][0] + off1);
    const uint4 p11 = comm::ld_cv16(ch.src[p][1] + off1);
    const uint4 p12 = comm::ld_cv16(ch.src[p][2] + off1);
    const uint4 p13 = comm::ld_cv16(ch.src[p][3] + off1);
    auto sum4_v = [](uint4 v0, uint4 v1, uint4 v2, uint4 v3) -> uint2 {
      float x = __uint_as_float(v0.x);
      x += __uint_as_float(v1.x);
      x += __uint_as_float(v2.x);
      x += __uint_as_float(v3.x);
      float y = __uint_as_float(v0.y);
      y += __uint_as_float(v1.y);
      y += __uint_as_float(v2.y);
      y += __uint_as_float(v3.y);
      float z = __uint_as_float(v0.z);
      z += __uint_as_float(v1.z);
      z += __uint_as_float(v2.z);
      z += __uint_as_float(v3.z);
      float w = __uint_as_float(v0.w);
      w += __uint_as_float(v1.w);
      w += __uint_as_float(v2.w);
      w += __uint_as_float(v3.w);
      return make_uint2((uint32_t)f2bf(x) | ((uint32_t)f2bf(y) << 16),
                        (uint32_t)f2bf(z) | ((uint32_t)f2bf(w) << 16));
    };
    const uint2 sv0 = sum4_v(p00, p01, p02, p03);
    const uint2 sv1 = sum4_v(p10, p11, p12, p13);
    comm::finish_grid(ch, s);
    if (sub) {
      *reinterpret_cast<uint2*>(sub + (size_t)r * kDim + 4 * tid) = sv0;
      *reinterpret_cast<uint2*>(sub + (size_t)r * kDim + 2560 + 4 * tid) = sv1;
    }
    const uint2 yv0 = hc_post_pre_u2(sv0, rx0_f0, rx1_f0, rx2_f0, rx3_f0, s_mhc, stream_r, 4 * tid);
    const uint2 yv1 = hc_post_pre_u2(sv1, rx0_f1, rx1_f1, rx2_f1, rx3_f1, s_mhc, stream_r, 2560 + 4 * tid);
    if (yraw) {
      *reinterpret_cast<uint2*>(yraw + (size_t)r * kDim + 4 * tid) = yv0;
      *reinterpret_cast<uint2*>(yraw + (size_t)r * kDim + 2560 + 4 * tid) = yv1;
    }

    const uint32_t e45 = __shfl_down_sync(0xffffffffu, yv0.x, 1);
    const uint32_t e67 = __shfl_down_sync(0xffffffffu, yv0.y, 1);
    const uint32_t f45 = __shfl_down_sync(0xffffffffu, yv1.x, 1);
    const uint32_t f67 = __shfl_down_sync(0xffffffffu, yv1.y, 1);
    float inv_rms;
    if constexpr (kNorm256) {
      // Exact 0-ULP parity with dsk::rmsnorm_scale (256 threads: c = tid, tid+256, tid+512, 8 warps).
      if ((lane & 1) == 0) {
        s_yv[tid >> 1] = make_uint4(yv0.x, yv0.y, e45, e67);
        s_yv[320 + (tid >> 1)] = make_uint4(yv1.x, yv1.y, f45, f67);
      }
      __syncthreads();
      if (tid < 256) {
        float ss = 0.f;
        acc8_ss(s_yv[tid], ss);
        acc8_ss(s_yv[tid + 256], ss);
        if (tid < 128) acc8_ss(s_yv[tid + 512], ss);
        ss = dsk::warp_sum(ss);
        if (lane == 0) s_red[warp] = ss;
      }
      __syncthreads();
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) tot += s_red[i];
      inv_rms = rsqrtf(tot * (1.0f / (float)kDim) + eps);
    } else {
      // Exact 0-ULP parity with standalone dsk::k_rmsnorm_5120 (320 threads: c = tid, tid+320, 10 warps).
      float* s_ss_t = reinterpret_cast<float*>(s_yv);
      if ((lane & 1) == 0) {
        float ss = 0.f;
        acc8_ss(make_uint4(yv0.x, yv0.y, e45, e67), ss);
        acc8_ss(make_uint4(yv1.x, yv1.y, f45, f67), ss);
        s_ss_t[tid >> 1] = ss;
      }
      __syncthreads();
      if (tid < 320) {
        const float ws = dsk::warp_sum(s_ss_t[tid]);
        if (lane == 0) s_red[warp] = ws;
      }
      __syncthreads();
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 10; ++i) tot += s_red[i];
      inv_rms = rsqrtf(tot * (1.0f / (float)kDim) + eps);
    }

    emit4_norm_quant<kEmitFp4>((size_t)r, yv0, w_f0, 4 * tid, inv_rms, y_norm, xq, xs, xq4, xs4, lane);
    emit4_norm_quant<kEmitFp4>((size_t)r, yv1, w_f1, 2560 + 4 * tid, inv_rms, y_norm, xq, xs, xq4, xs4, lane);
  } else {
    const size_t off0 = ((size_t)r * kDim + 8 * tid) * 2;
    float f[8];
    comm::sum8_bf16(ch, s, off0, f);
    comm::finish_grid(ch, s);
    const uint4 sv = make_uint4((uint32_t)f2bf(f[0]) | ((uint32_t)f2bf(f[1]) << 16),
                                (uint32_t)f2bf(f[2]) | ((uint32_t)f2bf(f[3]) << 16),
                                (uint32_t)f2bf(f[4]) | ((uint32_t)f2bf(f[5]) << 16),
                                (uint32_t)f2bf(f[6]) | ((uint32_t)f2bf(f[7]) << 16));
    if (sub) *reinterpret_cast<uint4*>(sub + (size_t)r * kDim + 8 * tid) = sv;
    const uint4 yv = hc_post_pre_u4(sv, rx0_bf, rx1_bf, rx2_bf, rx3_bf, s_mhc, stream_r, 8 * tid);
    if (yraw) *reinterpret_cast<uint4*>(yraw + (size_t)r * kDim + 8 * tid) = yv;

    float inv_rms;
    if constexpr (kNorm256) {
      // Exact 0-ULP parity with dsk::rmsnorm_scale (256 threads: c = tid, tid+256, tid+512, 8 warps).
      if (tid >= 256) s_yv[tid - 256] = yv;
      __syncthreads();
      if (tid < 256) {
        float ss = 0.f;
        acc8_ss(yv, ss);
        acc8_ss(s_yv[tid], ss);
        if (tid < 128) acc8_ss(s_yv[tid + 256], ss);
        ss = dsk::warp_sum(ss);
        if (lane == 0) s_red[warp] = ss;
      }
      __syncthreads();
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) tot += s_red[i];
      inv_rms = rsqrtf(tot * (1.0f / (float)kDim) + eps);
    } else {
      // Exact 0-ULP parity with standalone dsk::k_rmsnorm_5120 (320 threads: c = tid, tid+320, 10 warps).
      if (tid >= 320) s_yv[tid - 320] = yv;
      __syncthreads();
      if (tid < 320) {
        float ss = 0.f;
        acc8_ss(yv, ss);
        acc8_ss(s_yv[tid], ss);
        ss = dsk::warp_sum(ss);
        if (lane == 0) s_red[warp] = ss;
      }
      __syncthreads();
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 10; ++i) tot += s_red[i];
      inv_rms = rsqrtf(tot * (1.0f / (float)kDim) + eps);
    }

    emit8_norm_quant<kEmitFp4>((size_t)r, yv, w_bf, 8 * tid, inv_rms, y_norm, xq, xs, xq4, xs4, lane);
  }
}

template <bool kF32, bool kMixes>
inline void launch_fused_ar_mhc(const comm::DevChannel& ch, const void* part, int R, const float* chunks, int nchunks,
                                const float* scale, const float* base, const bf16* res, float* pre, float* post,
                                float* comb, const bf16* norm_w, float eps, bf16* stream, uint8_t* xq, uint8_t* xs,
                                uint8_t* xq4, uint8_t* xs4, bf16* y_norm_opt, bf16* yraw_opt, bf16* sub_opt,
                                bool norm256, cudaStream_t s) {
  const size_t bytes = (size_t)R * kDim * (kF32 ? 4 : 2) + (kMixes ? (size_t)R * kMixStride * 4 : 0);
  // W42_FUSED_AR_MHC_MAXR_CHECK (up to 48 SMs resident 1 CTA/row)
  if (R < 1 || R > 48 || bytes > ch.cap || (kMixes && (nchunks < 1 || nchunks > kMaxChunks)))
    die("allreduce_hc_rmsnorm_quant: R=%d chunks=%d bytes=%zu cap=%u", R, nchunks, bytes, ch.cap);
  const uint8_t* p = static_cast<const uint8_t*>(part);
  const uint16_t* r = reinterpret_cast<const uint16_t*>(res);
  const uint16_t* nw = reinterpret_cast<const uint16_t*>(norm_w);
  uint16_t* st_o = reinterpret_cast<uint16_t*>(stream);
  uint16_t* yn_o = reinterpret_cast<uint16_t*>(y_norm_opt);
  uint16_t* yr_o = reinterpret_cast<uint16_t*>(yraw_opt);
  uint16_t* sb_o = reinterpret_cast<uint16_t*>(sub_opt);
  const bool fp4 = (xq4 != nullptr);
  if (norm256) {
    if (fp4)
      attn::launch(k_fused_ar_mhc_rmsnorm_quant<kF32, kMixes, true, true>, dim3(R), dim3(kThreads), 0, s, true, ch, p,
                   R, chunks, nchunks, scale, base, r, pre, post, comb, nw, eps, st_o, xq, xs, xq4, xs4, yn_o, yr_o,
                   sb_o);
    else
      attn::launch(k_fused_ar_mhc_rmsnorm_quant<kF32, kMixes, true, false>, dim3(R), dim3(kThreads), 0, s, true, ch, p,
                   R, chunks, nchunks, scale, base, r, pre, post, comb, nw, eps, st_o, xq, xs, nullptr, nullptr, yn_o,
                   yr_o, sb_o);
  } else {
    if (fp4)
      attn::launch(k_fused_ar_mhc_rmsnorm_quant<kF32, kMixes, false, true>, dim3(R), dim3(kThreads), 0, s, true, ch, p,
                   R, chunks, nchunks, scale, base, r, pre, post, comb, nw, eps, st_o, xq, xs, xq4, xs4, yn_o, yr_o,
                   sb_o);
    else
      attn::launch(k_fused_ar_mhc_rmsnorm_quant<kF32, kMixes, false, false>, dim3(R), dim3(kThreads), 0, s, true, ch, p,
                   R, chunks, nchunks, scale, base, r, pre, post, comb, nw, eps, st_o, xq, xs, nullptr, nullptr, yn_o,
                   yr_o, sb_o);
  }
}

}  // namespace model::ops::w38
