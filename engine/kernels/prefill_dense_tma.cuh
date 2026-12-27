#pragma once
// W38_2_PREFILL_DENSE_TMA_CUH: Persistent 3-stage (and optional 4-stage) Warp-Specialized
// 128x128x128 Blackwell sm_121a Dense MXFP4 TMA GEMM (DSGB10_PF_DENSE_TMA=1, default 0).
//
// Reads Pico/DSGB10's EXACT existing L3 MXFP4 weights [N/16][K/64][32 lanes][16 B] and
// scales [N/16][K/64][8 g][4 B], plus row-major MXFP4 activations [M][K/2] and scales
// [M][K/32] — ZERO weight repacking, ZERO extra GPU RAM, strictly 0-ULP bit-exact with
// k_gemm_mxf4_k128_p / _qpack_p / _swiglu_128_p / _woa_128_p / _f32_p!
//
// Architecture:
//   - 288 threads/CTA (8 compute warps + 1 TMA producer warp), persistent 1 CTA/SM.
//   - 16,384 B/stage (8,192 B SWIZZLE_64B A + 8,192 B linear 4D TMA B).
//   - 3 stages = 49,216 B dynamic SMEM (leaves >50 KiB SMEM + ~78 KiB L1 free per SM so
//     concurrent RoCE AllGather comm CTAs co-reside cleanly without SM stalls).
//   - Optional 4 stages (DSGB10_PF_DENSE_TMA=2) = 65,664 B dynamic SMEM.
//   - 100% register-only epilogues (4-lane qmask BF16 butterfly shuffle, ZERO SMEM, ZERO
//     __syncthreads() between tiles -> TMA pipeline stays warm across tile boundaries!).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/w4p_tma.cuh"

namespace dsk {
namespace mxf4_ws128 {

using u32 = uint32_t;

constexpr int kAStageBytes = 128 * 64;   // 8,192 B (128 rows x 64 B = 128 MXFP4 K)
constexpr int kBStageBytes = 8 * 1024;   // 8,192 B (8 b_tiles x 2 p x 512 B)
constexpr int kStageBytes = kAStageBytes + kBStageBytes;  // 16,384 B

template <int STAGES>
constexpr int smem_bytes_for() {
  return STAGES * kStageBytes + 64;  // 3 stages -> 49,216 B; 4 stages -> 65,600 B
}

__device__ __forceinline__ u32 sm_u32(const void* p) {
  return u32(__cvta_generic_to_shared(p));
}

// CU_TENSOR_MAP_SWIZZLE_64B (box_w = 64): XORs 16B chunk c of row r with ((r >> 1) & 3).
__device__ __forceinline__ u32 swz64(int row, int chunk) {
  return u32(row * 64 + 16 * (chunk ^ ((row >> 1) & 3)));
}

__device__ __forceinline__ uint4 ldm_x4(u32 addr) {
  uint4 a;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
               : "r"(addr)
               : "memory");
  return a;
}

__device__ __forceinline__ uint4 lds_u4(u32 addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_u4_cs(void* p, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

__device__ __forceinline__ void st_u4_wb(void* p, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

// Exact bit-for-bit match with k_gemm_mxf4_swiglu_128_p line 3179 (__expf on FP32 accs).
__device__ __forceinline__ float swiglu_fp4_exact(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.f + __expf(-gt)) * up;
}

// 4-lane qmask butterfly shuffle: transforms m16n8k64 per-lane [c0,c1,c2,c3] bf16x2 pairs
// into 8 contiguous BF16 values [8*q .. 8*q+7] per lane q in {0,1,2,3} (zero SMEM).
__device__ __forceinline__ void shuffle_bf16x8(u32 (&p)[4], int q, unsigned qmask) {
  {
    u32 t0 = (q & 2) ? p[0] : p[2], t1 = (q & 2) ? p[1] : p[3];
    u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4), s1 = __shfl_xor_sync(qmask, t1, 2, 4);
    if (!(q & 2)) {
      p[2] = s0;
      p[3] = s1;
    } else {
      p[0] = s0;
      p[1] = s1;
    }
  }
  {
    u32 u0 = (q & 1) ? p[0] : p[1], u1 = (q & 1) ? p[2] : p[3];
    u32 r0 = __shfl_xor_sync(qmask, u0, 1, 4), r1 = __shfl_xor_sync(qmask, u1, 1, 4);
    if (!(q & 1)) {
      p[1] = r0;
      p[3] = r1;
    } else {
      p[0] = r0;
      p[2] = r1;
    }
  }
}

template <int Group, bool SwizzleN>
__device__ __forceinline__ void decode_tile(int tile_id, int tiles_m, int tiles_n, int& tm_i, int& tn_i) {
  if constexpr (!SwizzleN) {
    const int gt = Group * tiles_n;
    const int grp = tile_id / gt;
    const int rem = tile_id - grp * gt;
    const int m0 = grp * Group;
    const int span = min(Group, tiles_m - m0);
    tm_i = m0 + (rem % span);
    tn_i = rem / span;
  } else {
    const int gt = Group * tiles_m;
    const int grp = tile_id / gt;
    const int rem = tile_id - grp * gt;
    const int n0 = grp * Group;
    const int span = min(Group, tiles_n - n0);
    tn_i = n0 + (rem % span);
    tm_i = rem / span;
  }
}

// Core 128-K MXFP4 MMA body for 4x4 (64x32) warp tile using double-buffered ldmatrix_x4 + LDS.128 B.
__device__ __forceinline__ void mxf4_mma_stage(
    float (&acc)[4][4][4], u32 abuf, u32 bbuf,
    u32 lm_u0_off, u32 lm_u1_off, u32 b0_off, u32 b1_off,
    const u32 (&sa)[4], u32 s0_u0, u32 s1_u0, u32 s0_u1, u32 s1_u1) {
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const uint4 w0 = lds_u4(bbuf + b0_off + u32(u * 512));
    const uint4 w1 = lds_u4(bbuf + b1_off + u32(u * 512));
    const u32 s0 = (u == 0) ? s0_u0 : s0_u1;
    const u32 s1 = (u == 0) ? s1_u0 : s1_u1;
    const u32 sf00 = s0 & 0xFFFFu, sf01 = s0 >> 16;
    const u32 sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
    const u32 base_a = abuf + ((u == 0) ? lm_u0_off : lm_u1_off);
    uint4 af[2];
    af[0] = ldm_x4(base_a);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < 3) af[(mi + 1) & 1] = ldm_x4(base_a + u32((mi + 1) * 1024));
      const uint4 a = af[mi & 1];
      const u32 sfa = (u == 0) ? (sa[mi] & 0xFFFFu) : (sa[mi] >> 16);
      mma_mxf4_k64(acc[mi][0], a.x, a.y, a.z, a.w, w0.x, w0.y, sfa, sf00);
      mma_mxf4_k64(acc[mi][1], a.x, a.y, a.z, a.w, w0.z, w0.w, sfa, sf01);
      mma_mxf4_k64(acc[mi][2], a.x, a.y, a.z, a.w, w1.x, w1.y, sfa, sf10);
      mma_mxf4_k64(acc[mi][3], a.x, a.y, a.z, a.w, w1.z, w1.w, sfa, sf11);
    }
  }
}

// ---------- 1. Persistent WS128 MXFP4 GEMM: EPI=0 BF16 (wo_b, sh_w2, wq_b), EPI=1 FP4 (wo_a), EPI=2 FP32 ----------
template <int STAGES, int EPI, int Group, bool SwizzleN, bool StreamStore>
__global__ __launch_bounds__(288, 1) void k_mxf4_ws128(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB,
    const uint8_t* __restrict__ xs4,
    const uint8_t* __restrict__ S4,
    void* __restrict__ D_out,
    uint8_t* __restrict__ D_sf,
    int M, int N, int K, int group_rows) {
  static_assert(EPI == 0 || EPI == 1 || EPI == 2, "EPI: 0=BF16, 1=wo_a FP4, 2=FP32");
  extern __shared__ __align__(1024) uint8_t smem[];

  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, q = lane & 3;
  const u32 base = sm_u32(smem);
  const u32 full_bar_base = base + u32(STAGES * kStageBytes);
  const u32 empty_bar_base = full_bar_base + u32(STAGES * 8);
  const int k_tiles = K >> 7;
  const int P = K >> 6;
  const int kb32 = K >> 5;
  const int k_half = K >> 1;
  const int ngrp = (group_rows > 0) ? (N / group_rows) : 1;
  const int lds = ngrp * kb32;
  const int tiles_m = (M + 127) >> 7, tiles_n = N >> 7;
  const int n_per_g = (group_rows > 0) ? (group_rows >> 7) : tiles_n;
  const int total_tiles = tiles_m * tiles_n;

  if (!t) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      w4p::mbar_init(full_bar_base + u32(s * 8), 1u);
      w4p::mbar_init(empty_bar_base + u32(s * 8), 256u);
    }
    w4p::fence_proxy_async_cta();
  }
  __syncthreads();

  auto map_tile = [&](int tile_id, int& tm_i, int& tn_i, int& grp) {
    if (group_rows > 0) {
      const int g_tiles = tiles_m * n_per_g;
      grp = tile_id / g_tiles;
      const int rem = tile_id - grp * g_tiles;
      tm_i = rem / n_per_g;
      tn_i = grp * n_per_g + (rem - tm_i * n_per_g);
    } else {
      grp = 0;
      decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
    }
  };

  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      int stage = 0;
      u32 empty_phase = 0u;
      bool wrapped = false;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i, grp;
        map_tile(tile_id, tm_i, tn_i, grp);
        const int m0 = tm_i << 7, n16_0 = tn_i << 3;
        const int a_x0 = grp * k_half;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          if (wrapped) w4p::mbar_wait_parity(empty_bar_base + u32(stage * 8), empty_phase);
          const u32 dst = base + u32(stage * kStageBytes);
          const u32 fb = full_bar_base + u32(stage * 8);
          w4p::mbar_arrive_expect_tx(fb, u32(kStageBytes));
          w4p::tma_load_2d(dst, &tmA, a_x0 + (kt << 6), m0, fb);
          w4p::tma_load_4d(dst + u32(kAStageBytes), &tmB, 0, 0, kt << 1, n16_0, fb);
          if (++stage == STAGES) {
            stage = 0;
            if (wrapped) empty_phase ^= 1u;
            wrapped = true;
          }
        }
      }
    }
    return;
  }

  const int wm = warp >> 2, wn = warp & 3;
  const int m_off = wm * 64, n_off = wn * 32;
  const int lm_r = m_off + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const u32 lm_u0_off = swz64(lm_r, lm_c);
  const u32 lm_u1_off = swz64(lm_r, 2 + lm_c);
  const u32 b0_off = u32((2 * wn) * 1024 + lane * 16);
  const u32 b1_off = u32((2 * wn + 1) * 1024 + lane * 16);
  const unsigned qmask = 15u << (lane & 28);

  int stage = 0;
  u32 full_phase = 0u;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i, grp;
    map_tile(tile_id, tm_i, tn_i, grp);
    const int m0 = tm_i << 7, n0 = tn_i << 7, n16_0 = tn_i << 3;

    const u32* sfa_p[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = min(m0 + m_off + 16 * r + g + (q & 1) * 8, M - 1);
      sfa_p[r] = reinterpret_cast<const u32*>(xs4 + (size_t)row * lds + (size_t)grp * kb32);
    }
    const u32* sb0_p = reinterpret_cast<const u32*>(S4 + ((size_t)(n16_0 + 2 * wn) * P * 8 + g) * 4);
    const u32* sb1_p = reinterpret_cast<const u32*>(S4 + ((size_t)(n16_0 + 2 * wn + 1) * P * 8 + g) * 4);

    float acc[4][4][4] = {};
    u32 sa_n[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r]);
    u32 s0_u0_n = __ldg(sb0_p);
    u32 s1_u0_n = __ldg(sb1_p);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      u32 sa[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) sa[r] = sa_n[r];
      const u32 s0_u0 = s0_u0_n, s1_u0 = s1_u0_n;
      const u32 s0_u1 = __ldg(sb0_p + (kt << 4) + 8);
      const u32 s1_u1 = __ldg(sb1_p + (kt << 4) + 8);
      if (kt + 1 < k_tiles) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r] + kt + 1);
        s0_u0_n = __ldg(sb0_p + ((kt + 1) << 4));
        s1_u0_n = __ldg(sb1_p + ((kt + 1) << 4));
      }

      w4p::mbar_wait_parity(full_bar_base + u32(stage * 8), full_phase);
      const u32 abuf = base + u32(stage * kStageBytes);
      mxf4_mma_stage(acc, abuf, abuf + u32(kAStageBytes), lm_u0_off, lm_u1_off, b0_off, b1_off,
                     sa, s0_u0, s1_u0, s0_u1, s1_u1);
      w4p::fence_proxy_async_cta();
      w4p::mbar_arrive(empty_bar_base + u32(stage * 8));
      if (++stage == STAGES) {
        stage = 0;
        full_phase ^= 1u;
      }
    }

    if constexpr (EPI == 0) {
      __nv_bfloat16* D = reinterpret_cast<__nv_bfloat16*>(D_out);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row_g = m0 + m_off + 16 * r + 8 * half + g;
          u32 p[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) p[c] = pack_bf16x2(acc[r][c][2 * half + 0], acc[r][c][2 * half + 1]);
          shuffle_bf16x8(p, q, qmask);
          if (row_g < M) {
            __nv_bfloat16* dst = D + (size_t)row_g * (size_t)N + n0 + n_off + 8 * q;
            if constexpr (StreamStore) st_u4_cs(dst, p[0], p[1], p[2], p[3]);
            else st_u4_wb(dst, p[0], p[1], p[2], p[3]);
          }
        }
      }
    } else if constexpr (EPI == 1) {
      // Exact BF16-rounded MXFP4 act_quant matching k_gemm_mxf4_woa_128_p bit-for-bit.
      uint8_t* D = reinterpret_cast<uint8_t*>(D_out);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row_g = m0 + m_off + 16 * r + 8 * half + g;
          u32 p[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) p[c] = pack_bf16x2(acc[r][c][2 * half + 0], acc[r][c][2 * half + 1]);
          shuffle_bf16x8(p, q, qmask);
          float v[8];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            v[2 * c + 0] = bf16_lo(p[c]);
            v[2 * c + 1] = bf16_hi(p[c]);
          }
          float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                             fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
          amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1, 4));
          amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2, 4));
          const u32 ex = act_scale_byte_fp4(amax);
          const float inv = __uint_as_float((254u - ex) << 23);
          const u32 b0 = e2m1x2_pack(v[0] * inv, v[1] * inv);
          const u32 b1 = e2m1x2_pack(v[2] * inv, v[3] * inv);
          const u32 b2 = e2m1x2_pack(v[4] * inv, v[5] * inv);
          const u32 b3 = e2m1x2_pack(v[6] * inv, v[7] * inv);
          if (row_g < M) {
            *reinterpret_cast<u32*>(D + (size_t)row_g * (N >> 1) + ((n0 + n_off) >> 1) + 4 * q) =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if (q == 0) D_sf[(size_t)row_g * (N >> 5) + ((n0 + n_off) >> 5)] = uint8_t(ex);
          }
        }
      }
    } else {
      // EPI == 2: Direct FP32 output matching k_gemm_mxf4_k128_f32_p bit-for-bit.
      float* Df = reinterpret_cast<float*>(D_out);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int r0 = m0 + m_off + 16 * r + g, r1 = r0 + 8;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int col = n0 + n_off + 8 * c + 2 * q;
          if (r0 < M) *reinterpret_cast<float2*>(Df + (size_t)r0 * N + col) = make_float2(acc[r][c][0], acc[r][c][1]);
          if (r1 < M) *reinterpret_cast<float2*>(Df + (size_t)r1 * N + col) = make_float2(acc[r][c][2], acc[r][c][3]);
        }
      }
    }
  }
}

// ---------- 2. Persistent WS128 MXFP4 wq_b + Fused RoPE + MXFP8 (+ optional NVFP4) QPack ----------
template <int STAGES, int Group, bool SwizzleN, bool WriteFp4>
__global__ __launch_bounds__(288, 1) void k_mxf4_ws128_qpack(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB,
    const uint8_t* __restrict__ xs4,
    const uint8_t* __restrict__ S4,
    const int* __restrict__ q_pos,
    const float2* __restrict__ q_table,
    uint8_t* __restrict__ qpack,
    int M, int N, int K) {
  extern __shared__ __align__(1024) uint8_t smem[];

  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, q = lane & 3;
  const u32 base = sm_u32(smem);
  const u32 full_bar_base = base + u32(STAGES * kStageBytes);
  const u32 empty_bar_base = full_bar_base + u32(STAGES * 8);
  const int k_tiles = K >> 7;
  const int P = K >> 6;
  const int kb32 = K >> 5;
  const int tiles_m = (M + 127) >> 7, tiles_n = N >> 7;
  const int total_tiles = tiles_m * tiles_n;

  if (!t) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      w4p::mbar_init(full_bar_base + u32(s * 8), 1u);
      w4p::mbar_init(empty_bar_base + u32(s * 8), 256u);
    }
    w4p::fence_proxy_async_cta();
  }
  __syncthreads();

  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      int stage = 0;
      u32 empty_phase = 0u;
      bool wrapped = false;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i;
        decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
        const int m0 = tm_i << 7, n16_0 = tn_i << 3;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          if (wrapped) w4p::mbar_wait_parity(empty_bar_base + u32(stage * 8), empty_phase);
          const u32 dst = base + u32(stage * kStageBytes);
          const u32 fb = full_bar_base + u32(stage * 8);
          w4p::mbar_arrive_expect_tx(fb, u32(kStageBytes));
          w4p::tma_load_2d(dst, &tmA, kt << 6, m0, fb);
          w4p::tma_load_4d(dst + u32(kAStageBytes), &tmB, 0, 0, kt << 1, n16_0, fb);
          if (++stage == STAGES) {
            stage = 0;
            if (wrapped) empty_phase ^= 1u;
            wrapped = true;
          }
        }
      }
    }
    return;
  }

  const int wm = warp >> 2, wn = warp & 3;
  const int m_off = wm * 64, n_off = wn * 32;
  const int lm_r = m_off + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const u32 lm_u0_off = swz64(lm_r, lm_c);
  const u32 lm_u1_off = swz64(lm_r, 2 + lm_c);
  const u32 b0_off = u32((2 * wn) * 1024 + lane * 16);
  const u32 b1_off = u32((2 * wn + 1) * 1024 + lane * 16);
  const unsigned qmask = 15u << (lane & 28);

  int stage = 0;
  u32 full_phase = 0u;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i;
    decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
    const int m0 = tm_i << 7, n0 = tn_i << 7, n16_0 = tn_i << 3;

    const u32* sfa_p[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = min(m0 + m_off + 16 * r + g + (q & 1) * 8, M - 1);
      sfa_p[r] = reinterpret_cast<const u32*>(xs4 + (size_t)row * kb32);
    }
    const u32* sb0_p = reinterpret_cast<const u32*>(S4 + ((size_t)(n16_0 + 2 * wn) * P * 8 + g) * 4);
    const u32* sb1_p = reinterpret_cast<const u32*>(S4 + ((size_t)(n16_0 + 2 * wn + 1) * P * 8 + g) * 4);

    float acc[4][4][4] = {};
    u32 sa_n[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r]);
    u32 s0_u0_n = __ldg(sb0_p);
    u32 s1_u0_n = __ldg(sb1_p);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      u32 sa[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) sa[r] = sa_n[r];
      const u32 s0_u0 = s0_u0_n, s1_u0 = s1_u0_n;
      const u32 s0_u1 = __ldg(sb0_p + (kt << 4) + 8);
      const u32 s1_u1 = __ldg(sb1_p + (kt << 4) + 8);
      if (kt + 1 < k_tiles) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r] + kt + 1);
        s0_u0_n = __ldg(sb0_p + ((kt + 1) << 4));
        s1_u0_n = __ldg(sb1_p + ((kt + 1) << 4));
      }

      w4p::mbar_wait_parity(full_bar_base + u32(stage * 8), full_phase);
      const u32 abuf = base + u32(stage * kStageBytes);
      mxf4_mma_stage(acc, abuf, abuf + u32(kAStageBytes), lm_u0_off, lm_u1_off, b0_off, b1_off,
                     sa, s0_u0, s1_u0, s0_u1, s1_u1);
      w4p::fence_proxy_async_cta();
      w4p::mbar_arrive(empty_bar_base + u32(stage * 8));
      if (++stage == STAGES) {
        stage = 0;
        full_phase ^= 1u;
      }
    }

    // Exact 0-ULP fused RoPE + MXFP8 (+ optional NVFP4) QPack epilogue matching k_gemm_mxf4_k128_qpack_p.
    const int head_global = n0 >> 9;
    const int hg = head_global >> 4, h = head_global & 15;
    const int d_tile = n0 & 511;
    const bool is_rope_warp = (d_tile == 384) && (wn >= 2);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row_g = m0 + m_off + 16 * r + 8 * half + g;
        const bool valid = (row_g < M);
        u32 p[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) p[c] = pack_bf16x2(acc[r][c][2 * half + 0], acc[r][c][2 * half + 1]);
        shuffle_bf16x8(p, q, qmask);
        float v[8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          v[2 * c + 0] = bf16_lo(p[c]);
          v[2 * c + 1] = bf16_hi(p[c]);
        }
        if (is_rope_warp && valid) {
          const int pos_i = __ldg(q_pos + row_g);
          const float2* tb = q_table + (size_t)pos_i * 32;
          const int pair0 = ((wn - 2) << 4) + (q << 2);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const float2 cs = __ldg(tb + pair0 + jj);
            const float rx = __fmaf_rn(v[2 * jj], cs.x, -__fmul_rn(v[2 * jj + 1], cs.y));
            const float ry = __fmaf_rn(v[2 * jj + 1], cs.x, __fmul_rn(v[2 * jj], cs.y));
            v[2 * jj] = rx;
            v[2 * jj + 1] = ry;
          }
        }
        const float mx8 = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                                fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        const float mx16 = fmaxf(mx8, __shfl_xor_sync(qmask, mx8, 1, 4));
        const float mx32 = fmaxf(mx16, __shfl_xor_sync(qmask, mx16, 2, 4));
        const u32 sb8 = act_scale_byte(mx32);
        const float inv8 = __uint_as_float((254u - sb8) << 23);
        const uint2 q8 = make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv8),
                                    e4m3x4_hw(v[4], v[5], v[6], v[7], inv8));
        uint8_t* hg_dst = valid ? (qpack + ((size_t)row_g * 4 + hg) * 13056u) : nullptr;
        if (valid) {
          *reinterpret_cast<uint2*>(hg_dst + h * 512 + d_tile + n_off + 8 * q) = q8;
          if (q == 0) hg_dst[8192 + h * 16 + (d_tile >> 5) + wn] = uint8_t(sb8);
        }
        if constexpr (WriteFp4) {
          const float s_arg = mx16 * (1.f / 6.f);
          u32 sc16 = 0;
          asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
              : "=r"(sc16)
              : "f"(s_arg), "f"(s_arg));
          float sf;
          asm("{.reg .b16 lo; .reg .b32 h2; .reg .b16 h0, h1; "
              "cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 h2, lo; "
              "mov.b32 {h0, h1}, h2; cvt.f32.f16 %0, h0;}"
              : "=f"(sf)
              : "r"(sc16));
          float inv4 = 0.f;
          if (sf > 0.f) {
            float rc;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(sf));
            inv4 = rc * (2.0f - sf * rc);
          }
          const u32 b0 = e2m1x2_pack(v[0] * inv4, v[1] * inv4);
          const u32 b1 = e2m1x2_pack(v[2] * inv4, v[3] * inv4);
          const u32 b2 = e2m1x2_pack(v[4] * inv4, v[5] * inv4);
          const u32 b3 = e2m1x2_pack(v[6] * inv4, v[7] * inv4);
          if (valid) {
            *reinterpret_cast<u32*>(hg_dst + 8448 + h * 256 + (d_tile >> 1) + 16 * wn + 4 * q) =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if ((q & 1) == 0)
              hg_dst[12544 + h * 32 + (d_tile >> 4) + 2 * wn + (q >> 1)] = uint8_t(sc16 & 0xffu);
          }
        }
      }
    }
  }
}

// ---------- 3. Persistent WS128 MXFP4 Fused W1/W3 SwiGLU -> MXFP4 (sh_w1/w3, BN=64, 4x2 warp layout) ----------
template <int STAGES, int Group, bool SwizzleN>
__global__ __launch_bounds__(288, 1) void k_mxf4_ws128_swiglu(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmW1,
    const __grid_constant__ CUtensorMap tmW3,
    const uint8_t* __restrict__ xs4,
    const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ S3,
    uint8_t* __restrict__ hq4,
    uint8_t* __restrict__ hs4,
    int M, int N, int K) {
  constexpr int kBHStage = 4 * 1024;  // 4,096 B per weight (4 b_tiles = 64 cols x K=128)
  extern __shared__ __align__(1024) uint8_t smem[];

  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, q = lane & 3;
  const u32 base = sm_u32(smem);
  const u32 full_bar_base = base + u32(STAGES * kStageBytes);
  const u32 empty_bar_base = full_bar_base + u32(STAGES * 8);
  const int k_tiles = K >> 7;
  const int P = K >> 6;
  const int kb32 = K >> 5;
  const int tiles_m = (M + 127) >> 7, tiles_n = N >> 6;  // BN = 64 output cols per tile
  const int total_tiles = tiles_m * tiles_n;

  if (!t) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      w4p::mbar_init(full_bar_base + u32(s * 8), 1u);
      w4p::mbar_init(empty_bar_base + u32(s * 8), 256u);
    }
    w4p::fence_proxy_async_cta();
  }
  __syncthreads();

  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      int stage = 0;
      u32 empty_phase = 0u;
      bool wrapped = false;
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i;
        decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
        const int m0 = tm_i << 7, n16_0 = tn_i << 2;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          if (wrapped) w4p::mbar_wait_parity(empty_bar_base + u32(stage * 8), empty_phase);
          const u32 dst = base + u32(stage * kStageBytes);
          const u32 fb = full_bar_base + u32(stage * 8);
          w4p::mbar_arrive_expect_tx(fb, u32(kStageBytes));
          w4p::tma_load_2d(dst, &tmA, kt << 6, m0, fb);
          w4p::tma_load_4d(dst + u32(kAStageBytes), &tmW1, 0, 0, kt << 1, n16_0, fb);
          w4p::tma_load_4d(dst + u32(kAStageBytes + kBHStage), &tmW3, 0, 0, kt << 1, n16_0, fb);
          if (++stage == STAGES) {
            stage = 0;
            if (wrapped) empty_phase ^= 1u;
            wrapped = true;
          }
        }
      }
    }
    return;
  }

  // 4 M-warps (32 rows each = 2 m16) x 2 N-warps (32 cols each = 2 b_tiles = 1 full MXFP4 scale block!).
  const int wm = warp >> 1, wn = warp & 1;
  const int m_off = wm * 32, n_off = wn * 32;
  const int lm_r = m_off + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const u32 lm_u0_off = swz64(lm_r, lm_c);
  const u32 lm_u1_off = swz64(lm_r, 2 + lm_c);
  const u32 b0_off = u32((2 * wn) * 1024 + lane * 16);
  const u32 b1_off = u32((2 * wn + 1) * 1024 + lane * 16);
  const unsigned qmask = 15u << (lane & 28);

  int stage = 0;
  u32 full_phase = 0u;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i;
    decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
    const int m0 = tm_i << 7, n0 = tn_i << 6, n16_0 = tn_i << 2;

    const u32* sfa_p[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = min(m0 + m_off + 16 * r + g + (q & 1) * 8, M - 1);
      sfa_p[r] = reinterpret_cast<const u32*>(xs4 + (size_t)row * kb32);
    }
    const size_t sb_off0 = ((size_t)(n16_0 + 2 * wn) * P * 8 + g) * 4;
    const size_t sb_off1 = ((size_t)(n16_0 + 2 * wn + 1) * P * 8 + g) * 4;
    const u32* s1_p0 = reinterpret_cast<const u32*>(S1 + sb_off0);
    const u32* s1_p1 = reinterpret_cast<const u32*>(S1 + sb_off1);
    const u32* s3_p0 = reinterpret_cast<const u32*>(S3 + sb_off0);
    const u32* s3_p1 = reinterpret_cast<const u32*>(S3 + sb_off1);

    float ag[2][4][4] = {};
    float au[2][4][4] = {};
    u32 sa_n[2] = {__ldg(sfa_p[0]), __ldg(sfa_p[1])};

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      const u32 sa0 = sa_n[0], sa1 = sa_n[1];
      if (kt + 1 < k_tiles) {
        sa_n[0] = __ldg(sfa_p[0] + kt + 1);
        sa_n[1] = __ldg(sfa_p[1] + kt + 1);
      }
      const int k16 = kt << 4;
      const u32 g0_u0 = __ldg(s1_p0 + k16);
      const u32 g1_u0 = __ldg(s1_p1 + k16);
      const u32 u0_u0 = __ldg(s3_p0 + k16);
      const u32 u1_u0 = __ldg(s3_p1 + k16);

      w4p::mbar_wait_parity(full_bar_base + u32(stage * 8), full_phase);
      const u32 abuf = base + u32(stage * kStageBytes);
      const u32 b1buf = abuf + u32(kAStageBytes);
      const u32 b3buf = b1buf + u32(kBHStage);

      // u = 0
      {
        const u32 g0_u1 = __ldg(s1_p0 + k16 + 8);
        const u32 g1_u1 = __ldg(s1_p1 + k16 + 8);
        const u32 u0_u1 = __ldg(s3_p0 + k16 + 8);
        const u32 u1_u1 = __ldg(s3_p1 + k16 + 8);
        {
          const uint4 gw0 = lds_u4(b1buf + b0_off);
          const uint4 gw1 = lds_u4(b1buf + b1_off);
          const uint4 uw0 = lds_u4(b3buf + b0_off);
          const uint4 uw1 = lds_u4(b3buf + b1_off);
          const u32 base_a = abuf + lm_u0_off;
          const uint4 a0 = ldm_x4(base_a);
          const uint4 a1 = ldm_x4(base_a + 1024u);
          const u32 sfa0 = sa0 & 0xFFFFu, sfa1 = sa1 & 0xFFFFu;
          const u32 sg00 = g0_u0 & 0xFFFFu, sg01 = g0_u0 >> 16;
          const u32 sg10 = g1_u0 & 0xFFFFu, sg11 = g1_u0 >> 16;
          const u32 su00 = u0_u0 & 0xFFFFu, su01 = u0_u0 >> 16;
          const u32 su10 = u1_u0 & 0xFFFFu, su11 = u1_u0 >> 16;
          mma_mxf4_k64(ag[0][0], a0.x, a0.y, a0.z, a0.w, gw0.x, gw0.y, sfa0, sg00);
          mma_mxf4_k64(ag[0][1], a0.x, a0.y, a0.z, a0.w, gw0.z, gw0.w, sfa0, sg01);
          mma_mxf4_k64(ag[0][2], a0.x, a0.y, a0.z, a0.w, gw1.x, gw1.y, sfa0, sg10);
          mma_mxf4_k64(ag[0][3], a0.x, a0.y, a0.z, a0.w, gw1.z, gw1.w, sfa0, sg11);
          mma_mxf4_k64(au[0][0], a0.x, a0.y, a0.z, a0.w, uw0.x, uw0.y, sfa0, su00);
          mma_mxf4_k64(au[0][1], a0.x, a0.y, a0.z, a0.w, uw0.z, uw0.w, sfa0, su01);
          mma_mxf4_k64(au[0][2], a0.x, a0.y, a0.z, a0.w, uw1.x, uw1.y, sfa0, su10);
          mma_mxf4_k64(au[0][3], a0.x, a0.y, a0.z, a0.w, uw1.z, uw1.w, sfa0, su11);
          mma_mxf4_k64(ag[1][0], a1.x, a1.y, a1.z, a1.w, gw0.x, gw0.y, sfa1, sg00);
          mma_mxf4_k64(ag[1][1], a1.x, a1.y, a1.z, a1.w, gw0.z, gw0.w, sfa1, sg01);
          mma_mxf4_k64(ag[1][2], a1.x, a1.y, a1.z, a1.w, gw1.x, gw1.y, sfa1, sg10);
          mma_mxf4_k64(ag[1][3], a1.x, a1.y, a1.z, a1.w, gw1.z, gw1.w, sfa1, sg11);
          mma_mxf4_k64(au[1][0], a1.x, a1.y, a1.z, a1.w, uw0.x, uw0.y, sfa1, su00);
          mma_mxf4_k64(au[1][1], a1.x, a1.y, a1.z, a1.w, uw0.z, uw0.w, sfa1, su01);
          mma_mxf4_k64(au[1][2], a1.x, a1.y, a1.z, a1.w, uw1.x, uw1.y, sfa1, su10);
          mma_mxf4_k64(au[1][3], a1.x, a1.y, a1.z, a1.w, uw1.z, uw1.w, sfa1, su11);
        }
        // u = 1
        {
          const uint4 gw0 = lds_u4(b1buf + b0_off + 512u);
          const uint4 gw1 = lds_u4(b1buf + b1_off + 512u);
          const uint4 uw0 = lds_u4(b3buf + b0_off + 512u);
          const uint4 uw1 = lds_u4(b3buf + b1_off + 512u);
          const u32 base_a = abuf + lm_u1_off;
          const uint4 a0 = ldm_x4(base_a);
          const uint4 a1 = ldm_x4(base_a + 1024u);
          const u32 sfa0 = sa0 >> 16, sfa1 = sa1 >> 16;
          const u32 sg00 = g0_u1 & 0xFFFFu, sg01 = g0_u1 >> 16;
          const u32 sg10 = g1_u1 & 0xFFFFu, sg11 = g1_u1 >> 16;
          const u32 su00 = u0_u1 & 0xFFFFu, su01 = u0_u1 >> 16;
          const u32 su10 = u1_u1 & 0xFFFFu, su11 = u1_u1 >> 16;
          mma_mxf4_k64(ag[0][0], a0.x, a0.y, a0.z, a0.w, gw0.x, gw0.y, sfa0, sg00);
          mma_mxf4_k64(ag[0][1], a0.x, a0.y, a0.z, a0.w, gw0.z, gw0.w, sfa0, sg01);
          mma_mxf4_k64(ag[0][2], a0.x, a0.y, a0.z, a0.w, gw1.x, gw1.y, sfa0, sg10);
          mma_mxf4_k64(ag[0][3], a0.x, a0.y, a0.z, a0.w, gw1.z, gw1.w, sfa0, sg11);
          mma_mxf4_k64(au[0][0], a0.x, a0.y, a0.z, a0.w, uw0.x, uw0.y, sfa0, su00);
          mma_mxf4_k64(au[0][1], a0.x, a0.y, a0.z, a0.w, uw0.z, uw0.w, sfa0, su01);
          mma_mxf4_k64(au[0][2], a0.x, a0.y, a0.z, a0.w, uw1.x, uw1.y, sfa0, su10);
          mma_mxf4_k64(au[0][3], a0.x, a0.y, a0.z, a0.w, uw1.z, uw1.w, sfa0, su11);
          mma_mxf4_k64(ag[1][0], a1.x, a1.y, a1.z, a1.w, gw0.x, gw0.y, sfa1, sg00);
          mma_mxf4_k64(ag[1][1], a1.x, a1.y, a1.z, a1.w, gw0.z, gw0.w, sfa1, sg01);
          mma_mxf4_k64(ag[1][2], a1.x, a1.y, a1.z, a1.w, gw1.x, gw1.y, sfa1, sg10);
          mma_mxf4_k64(ag[1][3], a1.x, a1.y, a1.z, a1.w, gw1.z, gw1.w, sfa1, sg11);
          mma_mxf4_k64(au[1][0], a1.x, a1.y, a1.z, a1.w, uw0.x, uw0.y, sfa1, su00);
          mma_mxf4_k64(au[1][1], a1.x, a1.y, a1.z, a1.w, uw0.z, uw0.w, sfa1, su01);
          mma_mxf4_k64(au[1][2], a1.x, a1.y, a1.z, a1.w, uw1.x, uw1.y, sfa1, su10);
          mma_mxf4_k64(au[1][3], a1.x, a1.y, a1.z, a1.w, uw1.z, uw1.w, sfa1, su11);
        }
      }

      w4p::fence_proxy_async_cta();
      w4p::mbar_arrive(empty_bar_base + u32(stage * 8));
      if (++stage == STAGES) {
        stage = 0;
        full_phase ^= 1u;
      }
    }

    // Zero-SMEM register-only SwiGLU -> BF16 round -> MXFP4 act_quant (0-ULP vs k_gemm_mxf4_swiglu_128_p).
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row_g = m0 + m_off + 16 * r + 8 * half + g;
        u32 p[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          p[c] = pack_bf16x2(
              swiglu_fp4_exact(ag[r][c][2 * half + 0], au[r][c][2 * half + 0]),
              swiglu_fp4_exact(ag[r][c][2 * half + 1], au[r][c][2 * half + 1]));
        }
        shuffle_bf16x8(p, q, qmask);
        float v[8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          v[2 * c + 0] = bf16_lo(p[c]);
          v[2 * c + 1] = bf16_hi(p[c]);
        }
        float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                           fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2, 4));
        const u32 ex = act_scale_byte_fp4(amax);
        const float inv = __uint_as_float((254u - ex) << 23);
        const u32 b0 = e2m1x2_pack(v[0] * inv, v[1] * inv);
        const u32 b1 = e2m1x2_pack(v[2] * inv, v[3] * inv);
        const u32 b2 = e2m1x2_pack(v[4] * inv, v[5] * inv);
        const u32 b3 = e2m1x2_pack(v[6] * inv, v[7] * inv);
        if (row_g < M) {
          *reinterpret_cast<u32*>(hq4 + (size_t)row_g * (N >> 1) + ((n0 + n_off) >> 1) + 4 * q) =
              b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
          if (q == 0) hs4[(size_t)row_g * (N >> 5) + ((n0 + n_off) >> 5)] = uint8_t(ex);
        }
      }
    }
  }
}

// ---------- Host Dispatch & Configuration ----------

inline int pf_dense_tma_mode() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_PF_DENSE_TMA");
    const int m = (e && *e) ? std::atoi(e) : 0;
    if (m > 0) {
      std::fprintf(stderr,
                   "dsk(fp4): DSGB10_PF_DENSE_TMA=%d (W38-2 %d-stage persistent 288T TMA WS dense MXFP4, 0-ULP)\n",
                   m, (m >= 2) ? 4 : 3);
    }
    return m;
  }();
  return v;
}

inline int pf_dense_tma_min_m() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_PF_DENSE_TMA_MINM");
    return (e && *e) ? std::max(1, std::atoi(e)) : 128;
  }();
  return v;
}

inline int pf_dense_tma_max_ctas() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_PF_DENSE_TMA_CTAS");
    if (e && *e) {
      const int c = std::atoi(e);
      if (c > 0) return c;
    }
    int dev = 0, sms = 48;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      int n = 0;
      if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) sms = n;
    }
    return sms;
  }();
  return v;
}

inline int pf_dense_tma_max_smem() {
  static const int v = [] {
    int dev = 0, ms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&ms, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return 0;
    return ms;
  }();
  return v;
}

inline bool enc_a_mxf4(CUtensorMap& tm, const uint8_t* xq4, int M, int ldx_bytes) {
  return w4p::encode_tma_2d_u8_swz_cached(&tm, xq4, (uint64_t)ldx_bytes, (uint64_t)M, (uint64_t)ldx_bytes,
                                          64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
}

inline bool enc_b_mxf4(CUtensorMap& tm, const uint8_t* W4, int N, int K, uint32_t box_n16) {
  const uint64_t P = (uint64_t)(K >> 6);
  const uint64_t n16 = (uint64_t)(N >> 4);
  if (P < 2ull || n16 < (uint64_t)box_n16) return false;
  return w4p::encode_tma_4d_u8_swz_cached(&tm, W4,
                                          128ull, 4ull, P, n16,
                                          128ull, 512ull, P * 512ull,
                                          128u, 4u, 2u, box_n16,
                                          CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE);
}

template <int STAGES, int EPI, bool SwzN, bool CS>
inline bool launch_mxf4_ws128(
    const uint8_t* xq4, const uint8_t* xs4, int M,
    const uint8_t* W4, const uint8_t* S4, int N, int K, int group_rows,
    void* D_out, uint8_t* D_sf, cudaStream_t st) {
  constexpr int SMEM = smem_bytes_for<STAGES>();
  if (pf_dense_tma_max_smem() < SMEM) return false;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_mxf4_ws128<STAGES, EPI, 8, SwzN, CS>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  const int ngrp = (group_rows > 0) ? (N / group_rows) : 1;
  const int ldx = ngrp * (K >> 1);
  CUtensorMap tmA{}, tmB{};
  if (!enc_a_mxf4(tmA, xq4, M, ldx)) return false;
  if (!enc_b_mxf4(tmB, W4, N, K, 8u)) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  const int grid = std::min(pf_dense_tma_max_ctas(), total_tiles);
  k_mxf4_ws128<STAGES, EPI, 8, SwzN, CS><<<grid, 288, SMEM, st>>>(
      tmA, tmB, xs4, S4, D_out, D_sf, M, N, K, group_rows);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

inline bool try_gemm_mxf4_bf16_tma(
    const uint8_t* xq4, const uint8_t* xs4, int M,
    const uint8_t* W4, const uint8_t* S4, int N, int K,
    __nv_bfloat16* y, cudaStream_t st) {
  const int mode = pf_dense_tma_mode();
  if (mode <= 0) return false;
  if (M < pf_dense_tma_min_m() || N < 128 || K < 128 || (N & 127) != 0 || (K & 127) != 0) return false;
  if (((uintptr_t(xq4) | uintptr_t(W4) | uintptr_t(y)) & 15u) != 0) return false;
  if (((uintptr_t(xs4) | uintptr_t(S4)) & 3u) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  if (total_tiles < 32) return false;
  const size_t w_bytes = (size_t)N * (size_t)(K >> 1);
  const size_t a_bytes = (size_t)M * (size_t)(K >> 1);
  const bool swz_n = (w_bytes > (16ull << 20)) && (a_bytes <= (18ull << 20));
  const bool cs = ((size_t)M * (size_t)N * 2ull) > (24ull << 20);
  if (mode >= 2) {
    if (swz_n && cs) return launch_mxf4_ws128<4, 0, true, true>(xq4, xs4, M, W4, S4, N, K, 0, y, nullptr, st);
    if (swz_n) return launch_mxf4_ws128<4, 0, true, false>(xq4, xs4, M, W4, S4, N, K, 0, y, nullptr, st);
    if (cs) return launch_mxf4_ws128<4, 0, false, true>(xq4, xs4, M, W4, S4, N, K, 0, y, nullptr, st);
    return launch_mxf4_ws128<4, 0, false, false>(xq4, xs4, M, W4, S4, N, K, 0, y, nullptr, st);
  }
  if (swz_n && cs) return launch_mxf4_ws128<3, 0, true, true>(xq4, xs4, M, W4, S4, N, K, 0, y, nullptr, st);
  if (swz_n) return launch_mxf4_ws128<3, 0, true, false>(xq4, xs4, M, W4, S4, N, K, 0, y, nullptr, st);
  if (cs) return launch_mxf4_ws128<3, 0, false, true>(xq4, xs4, M, W4, S4, N, K, 0, y, nullptr, st);
  return launch_mxf4_ws128<3, 0, false, false>(xq4, xs4, M, W4, S4, N, K, 0, y, nullptr, st);
}

inline bool try_gemm_mxf4_woa_tma(
    const uint8_t* xq4, const uint8_t* xs4, int M,
    const uint8_t* W4, const uint8_t* S4, int N, int K, int group_rows,
    uint8_t* oq4, uint8_t* os4, cudaStream_t st) {
  const int mode = pf_dense_tma_mode();
  if (mode <= 0) return false;
  if (M < pf_dense_tma_min_m() || N < 128 || K < 128 || group_rows < 128) return false;
  if ((N & 127) != 0 || (K & 127) != 0 || (group_rows & 127) != 0 || (N % group_rows) != 0) return false;
  if (((uintptr_t(xq4) | uintptr_t(W4)) & 15u) != 0) return false;
  if (((uintptr_t(xs4) | uintptr_t(S4) | uintptr_t(oq4)) & 3u) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  if (total_tiles < 32) return false;
  if (mode >= 2)
    return launch_mxf4_ws128<4, 1, false, false>(xq4, xs4, M, W4, S4, N, K, group_rows, oq4, os4, st);
  return launch_mxf4_ws128<3, 1, false, false>(xq4, xs4, M, W4, S4, N, K, group_rows, oq4, os4, st);
}

inline bool try_gemm_mxf4_f32_tma(
    const uint8_t* xq4, const uint8_t* xs4, int M,
    const uint8_t* W4, const uint8_t* S4, int N, int K,
    float* yf, cudaStream_t st) {
  const int mode = pf_dense_tma_mode();
  if (mode <= 0) return false;
  if (M < pf_dense_tma_min_m() || N < 128 || K < 128 || (N & 127) != 0 || (K & 127) != 0) return false;
  if (((uintptr_t(xq4) | uintptr_t(W4)) & 15u) != 0) return false;
  if (((uintptr_t(xs4) | uintptr_t(S4) | uintptr_t(yf)) & 7u) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  if (total_tiles < 32) return false;
  if (mode >= 2)
    return launch_mxf4_ws128<4, 2, true, false>(xq4, xs4, M, W4, S4, N, K, 0, yf, nullptr, st);
  return launch_mxf4_ws128<3, 2, true, false>(xq4, xs4, M, W4, S4, N, K, 0, yf, nullptr, st);
}

template <int STAGES, bool WriteFp4>
inline bool launch_mxf4_ws128_qpack(
    const uint8_t* xq4, const uint8_t* xs4, int M,
    const uint8_t* W4, const uint8_t* S4, int N, int K,
    const int* pos, const float2* table, uint8_t* qpack, cudaStream_t st) {
  constexpr int SMEM = smem_bytes_for<STAGES>();
  if (pf_dense_tma_max_smem() < SMEM) return false;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_mxf4_ws128_qpack<STAGES, 8, true, WriteFp4>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  CUtensorMap tmA{}, tmB{};
  if (!enc_a_mxf4(tmA, xq4, M, K >> 1)) return false;
  if (!enc_b_mxf4(tmB, W4, N, K, 8u)) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  const int grid = std::min(pf_dense_tma_max_ctas(), total_tiles);
  k_mxf4_ws128_qpack<STAGES, 8, true, WriteFp4><<<grid, 288, SMEM, st>>>(
      tmA, tmB, xs4, S4, pos, table, qpack, M, N, K);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

inline bool try_gemm_mxf4_wqb_qpack_tma(
    const uint8_t* xq4, const uint8_t* xs4, int M,
    const uint8_t* W4, const uint8_t* S4, int N, int K,
    const int* pos, const float2* table, uint8_t* qpack, bool write_fp4, cudaStream_t st) {
  const int mode = pf_dense_tma_mode();
  if (mode <= 0) return false;
  if (M < pf_dense_tma_min_m() || N != 32768 || K < 128 || (K & 127) != 0) return false;
  if (((uintptr_t(xq4) | uintptr_t(W4)) & 15u) != 0) return false;
  if (((uintptr_t(xs4) | uintptr_t(S4)) & 3u) != 0) return false;
  if ((uintptr_t(qpack) & 7u) != 0) return false;
  if (mode >= 2) {
    return write_fp4 ? launch_mxf4_ws128_qpack<4, true>(xq4, xs4, M, W4, S4, N, K, pos, table, qpack, st)
                     : launch_mxf4_ws128_qpack<4, false>(xq4, xs4, M, W4, S4, N, K, pos, table, qpack, st);
  }
  return write_fp4 ? launch_mxf4_ws128_qpack<3, true>(xq4, xs4, M, W4, S4, N, K, pos, table, qpack, st)
                   : launch_mxf4_ws128_qpack<3, false>(xq4, xs4, M, W4, S4, N, K, pos, table, qpack, st);
}

template <int STAGES>
inline bool launch_mxf4_ws128_swiglu(
    const uint8_t* xq4, const uint8_t* xs4, int M,
    const uint8_t* W1, const uint8_t* S1, const uint8_t* W3, const uint8_t* S3,
    int N, int K, uint8_t* hq4, uint8_t* hs4, cudaStream_t st) {
  constexpr int SMEM = smem_bytes_for<STAGES>();
  if (pf_dense_tma_max_smem() < SMEM) return false;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_mxf4_ws128_swiglu<STAGES, 8, false>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  CUtensorMap tmA{}, tmW1{}, tmW3{};
  if (!enc_a_mxf4(tmA, xq4, M, K >> 1)) return false;
  if (!enc_b_mxf4(tmW1, W1, N, K, 4u)) return false;
  if (!enc_b_mxf4(tmW3, W3, N, K, 4u)) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 6);
  const int grid = std::min(pf_dense_tma_max_ctas(), total_tiles);
  k_mxf4_ws128_swiglu<STAGES, 8, false><<<grid, 288, SMEM, st>>>(
      tmA, tmW1, tmW3, xs4, S1, S3, hq4, hs4, M, N, K);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

inline bool try_gemm_mxf4_swiglu_tma(
    const uint8_t* xq4, const uint8_t* xs4, int M,
    const uint8_t* W1, const uint8_t* S1, const uint8_t* W3, const uint8_t* S3,
    int N, int K, uint8_t* hq4, uint8_t* hs4, cudaStream_t st) {
  const int mode = pf_dense_tma_mode();
  if (mode <= 0) return false;
  if (M < pf_dense_tma_min_m() || N < 64 || K < 128 || (N & 63) != 0 || (K & 127) != 0) return false;
  if (((uintptr_t(xq4) | uintptr_t(W1) | uintptr_t(W3)) & 15u) != 0) return false;
  if (((uintptr_t(xs4) | uintptr_t(S1) | uintptr_t(S3) | uintptr_t(hq4)) & 3u) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 6);
  if (total_tiles < 32) return false;
  if (mode >= 2)
    return launch_mxf4_ws128_swiglu<4>(xq4, xs4, M, W1, S1, W3, S3, N, K, hq4, hs4, st);
  return launch_mxf4_ws128_swiglu<3>(xq4, xs4, M, W1, S1, W3, S3, N, K, hq4, hs4, st);
}

}  // namespace mxf4_ws128
}  // namespace dsk
