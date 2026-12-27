#pragma once
// WAVE36B_PREFILL_FP8_WS128_CUH: Warp-Specialized 128x128x128 (BK=128, 3-stage, 288T)
// Blackwell sm_121a MXFP8 TMA GEMM reading Pico's EXACT existing (N/8, K/64, 8, 64) L1
// weights and row-major UE8M0 scales (ZERO weight repacking, strictly 0-ULP bit-exact vs
// k_gemm_fp8 across EPI=0 BF16, EPI=2 FP8 act_quant, EPI=3 FP4 act_quant, EPI=4 qpack,
// 2-segment BF16 wqa+wkv, and SwiGLU).
//
// Architecture credit (Apache-2.0): Bonelli Wave 6 / Aldrise v2.0.1 WS128 S3 design.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "kernels/common.cuh"
#include "kernels/w4p_tma.cuh"

namespace dsk {
namespace ws128 {

using u32 = uint32_t;
using u64 = unsigned long long;

constexpr int kStages = 3;
constexpr int kStageBytes = 32768;
constexpr int kMbarOff = kStages * kStageBytes;          // 98,304 (8B-aligned)
constexpr int kSmemBytes = kMbarOff + 64;                // 98,368 B dynamic SMEM (0 static SMEM!)

__device__ __forceinline__ u32 sm_u32(const void* p) {
  return u32(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ u32 swz128(int row, int chunk) {
  return u32(row * 128 + 16 * (chunk ^ (row & 7)));
}
__device__ __forceinline__ u32 swz64(int row, int chunk) {
  return u32(row * 64 + 16 * (chunk ^ ((row >> 1) & 3)));
}

template <int J>
__device__ __forceinline__ void mma_mxfp8_j(float (&d)[4], uint4 a, u32 b0, u32 b1, u32 sa, u32 sb) {
  mma_e4m3_e4m3_b<J>(d, a.x, a.y, a.z, a.w, b0, b1, sa, sb);
}

__device__ __forceinline__ uint4 ldm_x4(u32 addr) {
  uint4 a;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
               : "r"(addr)
               : "memory");
  return a;
}

__device__ __forceinline__ void st_u4_cs(void* p, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void st_u4_wb(void* p, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

__device__ __forceinline__ float ws_swiglu(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.0f + expf(-gt)) * up;
}

// 4-lane qmask butterfly shuffle: transforms m16n8k32 per-lane [c0,c1,c2,c3] bf16x2 pairs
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

// Core 128-K MMA body for 4x4 (64x32) warp tile using double-buffered ldmatrix + immediate {J,0} scales.
__device__ __forceinline__ void ws128_mma_stage(
    float (&acc)[4][4][4], u32 abuf, u32 bbuf, int m_off, int n_off, int l, int b_row_in_16,
    const u32 (&sa)[4], u32 sb) {
  uint4 a_cur[4], bv0_cur, bv1_cur;
  {
    const int chunk_a = (l >> 4), chunk_b = ((l >> 3) & 1);
#pragma unroll
    for (int r = 0; r < 4; ++r)
      a_cur[r] = ldm_x4(abuf + swz128(m_off + 16 * r + (l & 15), chunk_a));
    bv0_cur = ldm_x4(bbuf + swz64(n_off + b_row_in_16, chunk_b));
    bv1_cur = ldm_x4(bbuf + swz64(n_off + 16 + b_row_in_16, chunk_b));
  }
  auto step_j = [&](auto jc) {
    constexpr int j = decltype(jc)::value;
    uint4 a_nxt[4], bv0_nxt, bv1_nxt;
    if constexpr (j < 3) {
      const int chunk_a = 2 * (j + 1) + (l >> 4);
      const int chunk_b = 2 * ((j + 1) & 1) + ((l >> 3) & 1);
      const u32 boff = u32(((j + 1) >> 1) * 8192);
#pragma unroll
      for (int r = 0; r < 4; ++r)
        a_nxt[r] = ldm_x4(abuf + swz128(m_off + 16 * r + (l & 15), chunk_a));
      bv0_nxt = ldm_x4(bbuf + boff + swz64(n_off + b_row_in_16, chunk_b));
      bv1_nxt = ldm_x4(bbuf + boff + swz64(n_off + 16 + b_row_in_16, chunk_b));
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      mma_mxfp8_j<j>(acc[r][0], a_cur[r], bv0_cur.x, bv0_cur.y, sa[r], sb);
      mma_mxfp8_j<j>(acc[r][1], a_cur[r], bv0_cur.z, bv0_cur.w, sa[r], sb);
      mma_mxfp8_j<j>(acc[r][2], a_cur[r], bv1_cur.x, bv1_cur.y, sa[r], sb);
      mma_mxfp8_j<j>(acc[r][3], a_cur[r], bv1_cur.z, bv1_cur.w, sa[r], sb);
    }
    if constexpr (j < 3) {
#pragma unroll
      for (int r = 0; r < 4; ++r) a_cur[r] = a_nxt[r];
      bv0_cur = bv0_nxt;
      bv1_cur = bv1_nxt;
    }
  };
  step_j(std::integral_constant<int, 0>{});
  step_j(std::integral_constant<int, 1>{});
  step_j(std::integral_constant<int, 2>{});
  step_j(std::integral_constant<int, 3>{});
}

// ---------- 1. Single-Segment 128x128x128 Persistent WS Kernel (EPI=0 BF16, EPI=2 FP8, EPI=3 FP4) ----------
template <int STAGES, int EPI, int Group, bool SwizzleN, bool StreamStore>
__global__ __launch_bounds__(288, 1) void k_fp8_ws128(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ sB,
    void* __restrict__ D_out,
    uint8_t* __restrict__ D_sf,
    int M, int N, int K, int ldx, int group_rows, int ld_out) {
  static_assert(EPI == 0 || EPI == 2 || EPI == 3, "k_fp8_ws128 supports EPI=0 (BF16), 2 (FP8), 3 (FP4)");
  constexpr int AStage = 128 * 128;  // 16,384 B
  constexpr int BStage = 128 * 128;  // 16,384 B (two 64-K halves of 8,192 B)
  constexpr int StageBytes = AStage + BStage;
  extern __shared__ __align__(1024) uint8_t smem[];

  const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
  const u32 base = sm_u32(smem);
  const u32 full_bar_base = base + u32(STAGES * StageBytes);
  const u32 empty_bar_base = full_bar_base + u32(STAGES * 8);
  const int k_tiles = K >> 7;
  const int kb32 = K >> 5;
  const int lds = ldx >> 5;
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

  int iter = 0;
  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i, grp;
        map_tile(tile_id, tm_i, tn_i, grp);
        const int m0 = tm_i << 7, n8 = tn_i << 4;
        const int a_x0 = grp * K;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          const int cur = iter + kt;
          const int s = cur % STAGES;
          if (cur >= STAGES) w4p::mbar_wait_parity(empty_bar_base + u32(s * 8), u32(((cur - STAGES) / STAGES) & 1));
          const u32 dst = base + u32(s * StageBytes);
          const u32 fb = full_bar_base + u32(s * 8);
          w4p::mbar_arrive_expect_tx(fb, u32(StageBytes));
          w4p::tma_load_2d(dst, &tmA, a_x0 + (kt << 7), m0, fb);
          w4p::tma_load_4d(dst + u32(AStage), &tmB, 0, 0, kt * 2, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + 8192), &tmB, 0, 0, kt * 2 + 1, n8, fb);
        }
        iter += k_tiles;
      }
    }
    return;
  }

  const int wm = warp >> 2, wn = warp & 3;
  const int m_off = wm * 64, n_off = wn * 32;
  const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
  const unsigned qmask = 15u << (l & 28);

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i, grp;
    map_tile(tile_id, tm_i, tn_i, grp);
    const int m0 = tm_i << 7, n0 = tn_i << 7;
    const uint32_t* sfa_p[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = min(m0 + m_off + 16 * r + g + (q & 1) * 8, M - 1);
      sfa_p[r] = reinterpret_cast<const uint32_t*>(xs + (size_t)row * lds + (size_t)grp * kb32);
    }
    const uint32_t* sfb_p = reinterpret_cast<const uint32_t*>(sB + (size_t)((n0 + n_off) >> 5) * kb32);

    float acc[4][4][4] = {};
    u32 sa_n[4], sb_n;
#pragma unroll
    for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r]);
    sb_n = __ldg(sfb_p);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = iter + kt;
      const int s = cur % STAGES;
      const u32 phase = u32((cur / STAGES) & 1);
      u32 sa[4], sb = sb_n;
#pragma unroll
      for (int r = 0; r < 4; ++r) sa[r] = sa_n[r];
      if (kt + 1 < k_tiles) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r] + kt + 1);
        sb_n = __ldg(sfb_p + kt + 1);
      }

      w4p::mbar_wait_parity(full_bar_base + u32(s * 8), phase);
      const u32 abuf = base + u32(s * StageBytes);
      ws128_mma_stage(acc, abuf, abuf + u32(AStage), m_off, n_off, l, b_row_in_16, sa, sb);
      w4p::fence_proxy_async_cta();
      w4p::mbar_arrive(empty_bar_base + u32(s * 8));
    }
    iter += k_tiles;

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
            __nv_bfloat16* dst = D + (size_t)row_g * (size_t)ld_out + n0 + n_off + 8 * q;
            if constexpr (StreamStore) st_u4_cs(dst, p[0], p[1], p[2], p[3]);
            else st_u4_wb(dst, p[0], p[1], p[2], p[3]);
          }
        }
      }
    } else if constexpr (EPI == 2) {
      // Exact BF16-rounded MXFP8 act_quant matching k_gemm_fp8<..., kEpiActQuant> bit-for-bit.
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
          float mx = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                           fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
          mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, 1, 4));
          mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, 2, 4));
          const u32 e = act_scale_byte(mx);
          const float inv = __uint_as_float((254u - e) << 23);
          const uint2 qv = make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv),
                                      e4m3x4_hw(v[4], v[5], v[6], v[7], inv));
          if (row_g < M) {
            *reinterpret_cast<uint2*>(D + (size_t)row_g * ld_out + n0 + n_off + 8 * q) = qv;
            if (q == 0) D_sf[(size_t)row_g * (ld_out >> 5) + ((n0 + n_off) >> 5)] = uint8_t(e);
          }
        }
      }
    } else {
      // EPI == 3: Exact BF16-rounded MXFP4 act_quant matching k_gemm_fp8<..., kEpiActQuantFp4> bit-for-bit
      // (used by wo_a under PF_DENSE_FP4=12 when wo_b runs in MXFP4).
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
            *reinterpret_cast<u32*>(D + (size_t)row_g * (ld_out >> 1) + ((n0 + n_off) >> 1) + 4 * q) =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if (q == 0) D_sf[(size_t)row_g * (ld_out >> 5) + ((n0 + n_off) >> 5)] = uint8_t(ex);
          }
        }
      }
    }
  }
}

// ---------- 2. Two-Segment BF16 128x128x128 Persistent WS Kernel (for wqa + wkv) ----------
template <int STAGES, int Group, bool SwizzleN, bool StreamStore>
__global__ __launch_bounds__(288, 1) void k_fp8_ws128_2seg(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB0,
    const __grid_constant__ CUtensorMap tmB1,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ sB0,
    const uint8_t* __restrict__ sB1,
    __nv_bfloat16* __restrict__ D0,
    __nv_bfloat16* __restrict__ D1,
    int M, int N0, int N1, int K, int ldx, int ld0, int ld1) {
  constexpr int AStage = 128 * 128;
  constexpr int BStage = 128 * 128;
  constexpr int StageBytes = AStage + BStage;
  extern __shared__ __align__(1024) uint8_t smem[];

  const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
  const u32 base = sm_u32(smem);
  const u32 full_bar_base = base + u32(STAGES * StageBytes);
  const u32 empty_bar_base = full_bar_base + u32(STAGES * 8);
  const int k_tiles = K >> 7;
  const int kb32 = K >> 5;
  const int lds = ldx >> 5;
  const int tiles_m = (M + 127) >> 7;
  const int tiles_n0 = N0 >> 7, tiles_n = tiles_n0 + (N1 >> 7);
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

  int iter = 0;
  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i;
        decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
        const bool is1 = (tn_i >= tiles_n0);
        const int tn_loc = is1 ? (tn_i - tiles_n0) : tn_i;
        const int m0 = tm_i << 7, n8 = tn_loc << 4;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          const int cur = iter + kt;
          const int s = cur % STAGES;
          if (cur >= STAGES) w4p::mbar_wait_parity(empty_bar_base + u32(s * 8), u32(((cur - STAGES) / STAGES) & 1));
          const u32 dst = base + u32(s * StageBytes);
          const u32 fb = full_bar_base + u32(s * 8);
          w4p::mbar_arrive_expect_tx(fb, u32(StageBytes));
          w4p::tma_load_2d(dst, &tmA, kt << 7, m0, fb);
          if (!is1) {
            w4p::tma_load_4d(dst + u32(AStage), &tmB0, 0, 0, kt * 2, n8, fb);
            w4p::tma_load_4d(dst + u32(AStage + 8192), &tmB0, 0, 0, kt * 2 + 1, n8, fb);
          } else {
            w4p::tma_load_4d(dst + u32(AStage), &tmB1, 0, 0, kt * 2, n8, fb);
            w4p::tma_load_4d(dst + u32(AStage + 8192), &tmB1, 0, 0, kt * 2 + 1, n8, fb);
          }
        }
        iter += k_tiles;
      }
    }
    return;
  }

  const int wm = warp >> 2, wn = warp & 3;
  const int m_off = wm * 64, n_off = wn * 32;
  const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
  const unsigned qmask = 15u << (l & 28);

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i;
    decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
    const bool is1 = (tn_i >= tiles_n0);
    const int tn_loc = is1 ? (tn_i - tiles_n0) : tn_i;
    const int m0 = tm_i << 7, n0_loc = tn_loc << 7;
    const uint32_t* sfa_p[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = min(m0 + m_off + 16 * r + g + (q & 1) * 8, M - 1);
      sfa_p[r] = reinterpret_cast<const uint32_t*>(xs + (size_t)row * lds);
    }
    const uint8_t* sB = is1 ? sB1 : sB0;
    const uint32_t* sfb_p = reinterpret_cast<const uint32_t*>(sB + (size_t)((n0_loc + n_off) >> 5) * kb32);

    float acc[4][4][4] = {};
    u32 sa_n[4], sb_n;
#pragma unroll
    for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r]);
    sb_n = __ldg(sfb_p);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = iter + kt;
      const int s = cur % STAGES;
      const u32 phase = u32((cur / STAGES) & 1);
      u32 sa[4], sb = sb_n;
#pragma unroll
      for (int r = 0; r < 4; ++r) sa[r] = sa_n[r];
      if (kt + 1 < k_tiles) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r] + kt + 1);
        sb_n = __ldg(sfb_p + kt + 1);
      }

      w4p::mbar_wait_parity(full_bar_base + u32(s * 8), phase);
      const u32 abuf = base + u32(s * StageBytes);
      ws128_mma_stage(acc, abuf, abuf + u32(AStage), m_off, n_off, l, b_row_in_16, sa, sb);
      w4p::fence_proxy_async_cta();
      w4p::mbar_arrive(empty_bar_base + u32(s * 8));
    }
    iter += k_tiles;

    __nv_bfloat16* D = is1 ? D1 : D0;
    const int ld_out = is1 ? ld1 : ld0;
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
          __nv_bfloat16* dst = D + (size_t)row_g * (size_t)ld_out + n0_loc + n_off + 8 * q;
          if constexpr (StreamStore) st_u4_cs(dst, p[0], p[1], p[2], p[3]);
          else st_u4_wb(dst, p[0], p[1], p[2], p[3]);
        }
      }
    }
  }
}

// ---------- 3. EPI=4 QPack 128x128x128 Persistent WS Kernel (for wqb under PF_WQB_FUSE_ROPE_FP8=1) ----------
template <int STAGES, int Group, bool SwizzleN, bool WriteFp4>
__global__ __launch_bounds__(288, 1) void k_fp8_ws128_qpack(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ sB,
    const int* __restrict__ q_pos,
    const float2* __restrict__ q_table,
    uint8_t* __restrict__ qpack,
    int M, int N, int K) {
  constexpr int AStage = 128 * 128;
  constexpr int BStage = 128 * 128;
  constexpr int StageBytes = AStage + BStage;
  extern __shared__ __align__(1024) uint8_t smem[];

  const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
  const u32 base = sm_u32(smem);
  const u32 full_bar_base = base + u32(STAGES * StageBytes);
  const u32 empty_bar_base = full_bar_base + u32(STAGES * 8);
  const int k_tiles = K >> 7;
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

  int iter = 0;
  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i;
        decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
        const int m0 = tm_i << 7, n8 = tn_i << 4;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          const int cur = iter + kt;
          const int s = cur % STAGES;
          if (cur >= STAGES) w4p::mbar_wait_parity(empty_bar_base + u32(s * 8), u32(((cur - STAGES) / STAGES) & 1));
          const u32 dst = base + u32(s * StageBytes);
          const u32 fb = full_bar_base + u32(s * 8);
          w4p::mbar_arrive_expect_tx(fb, u32(StageBytes));
          w4p::tma_load_2d(dst, &tmA, kt << 7, m0, fb);
          w4p::tma_load_4d(dst + u32(AStage), &tmB, 0, 0, kt * 2, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + 8192), &tmB, 0, 0, kt * 2 + 1, n8, fb);
        }
        iter += k_tiles;
      }
    }
    return;
  }

  const int wm = warp >> 2, wn = warp & 3;
  const int m_off = wm * 64, n_off = wn * 32;
  const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
  const unsigned qmask = 15u << (l & 28);

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i;
    decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
    const int m0 = tm_i << 7, n0 = tn_i << 7;
    const uint32_t* sfa_p[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = min(m0 + m_off + 16 * r + g + (q & 1) * 8, M - 1);
      sfa_p[r] = reinterpret_cast<const uint32_t*>(xs + (size_t)row * kb32);
    }
    const uint32_t* sfb_p = reinterpret_cast<const uint32_t*>(sB + (size_t)((n0 + n_off) >> 5) * kb32);

    float acc[4][4][4] = {};
    u32 sa_n[4], sb_n;
#pragma unroll
    for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r]);
    sb_n = __ldg(sfb_p);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = iter + kt;
      const int s = cur % STAGES;
      const u32 phase = u32((cur / STAGES) & 1);
      u32 sa[4], sb = sb_n;
#pragma unroll
      for (int r = 0; r < 4; ++r) sa[r] = sa_n[r];
      if (kt + 1 < k_tiles) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r] + kt + 1);
        sb_n = __ldg(sfb_p + kt + 1);
      }

      w4p::mbar_wait_parity(full_bar_base + u32(s * 8), phase);
      const u32 abuf = base + u32(s * StageBytes);
      ws128_mma_stage(acc, abuf, abuf + u32(AStage), m_off, n_off, l, b_row_in_16, sa, sb);
      w4p::fence_proxy_async_cta();
      w4p::mbar_arrive(empty_bar_base + u32(s * 8));
    }
    iter += k_tiles;

    // Exact 0-ULP fused RoPE + MXFP8 + optional NVFP4 QPack epilogue matching k_gemm_fp8_qpack<..., kEpiQPackFp8>.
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

// ---------- 4. SwiGLU 128x64x128 (64 gate + 64 up cols) Persistent WS Kernel ----------
template <int STAGES, int Group>
__global__ __launch_bounds__(288, 1) void k_fp8_ws128_swiglu(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB0,
    const __grid_constant__ CUtensorMap tmB1,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ s3,
    uint8_t* __restrict__ hq,
    uint8_t* __restrict__ hs,
    int M, int N, int K) {
  constexpr int AStage = 128 * 128;
  constexpr int BHStage = 64 * 128;
  constexpr int StageBytes = AStage + 2 * BHStage;  // 32,768 B
  extern __shared__ __align__(1024) uint8_t smem[];

  const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
  const u32 base = sm_u32(smem);
  const u32 full_bar_base = base + u32(STAGES * StageBytes);
  const u32 empty_bar_base = full_bar_base + u32(STAGES * 8);
  const int k_tiles = K >> 7;
  const int kb32 = K >> 5;
  const int tiles_m = (M + 127) >> 7, tiles_n = N >> 6;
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

  int iter = 0;
  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i;
        decode_tile<Group, false>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
        const int m0 = tm_i << 7, n8 = tn_i << 3;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          const int cur = iter + kt;
          const int s = cur % STAGES;
          if (cur >= STAGES) w4p::mbar_wait_parity(empty_bar_base + u32(s * 8), u32(((cur - STAGES) / STAGES) & 1));
          const u32 dst = base + u32(s * StageBytes);
          const u32 fb = full_bar_base + u32(s * 8);
          w4p::mbar_arrive_expect_tx(fb, u32(StageBytes));
          w4p::tma_load_2d(dst, &tmA, kt << 7, m0, fb);
          w4p::tma_load_4d(dst + u32(AStage), &tmB0, 0, 0, kt * 2, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + 4096), &tmB0, 0, 0, kt * 2 + 1, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + BHStage), &tmB1, 0, 0, kt * 2, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + BHStage + 4096), &tmB1, 0, 0, kt * 2 + 1, n8, fb);
        }
        iter += k_tiles;
      }
    }
    return;
  }

  const int wm = warp >> 1, wn = warp & 1;
  const int m_off = wm * 32, n_off = wn * 32;
  const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
  const unsigned qmask = 15u << (l & 28);

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i;
    decode_tile<Group, false>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
    const int m0 = tm_i << 7, n0 = tn_i << 6;
    const uint32_t* sfa_p[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = min(m0 + m_off + 16 * r + g + (q & 1) * 8, M - 1);
      sfa_p[r] = reinterpret_cast<const uint32_t*>(xs + (size_t)row * kb32);
    }
    const uint32_t* sf1_p = reinterpret_cast<const uint32_t*>(s1 + (size_t)((n0 + n_off) >> 5) * kb32);
    const uint32_t* sf3_p = reinterpret_cast<const uint32_t*>(s3 + (size_t)((n0 + n_off) >> 5) * kb32);

    float ag[2][4][4] = {}, au[2][4][4] = {};
    u32 sa_n[2], sg_n, su_n;
    sa_n[0] = __ldg(sfa_p[0]);
    sa_n[1] = __ldg(sfa_p[1]);
    sg_n = __ldg(sf1_p);
    su_n = __ldg(sf3_p);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = iter + kt;
      const int s = cur % STAGES;
      const u32 phase = u32((cur / STAGES) & 1);
      u32 sa0 = sa_n[0], sa1 = sa_n[1], sg = sg_n, su = su_n;
      if (kt + 1 < k_tiles) {
        sa_n[0] = __ldg(sfa_p[0] + kt + 1);
        sa_n[1] = __ldg(sfa_p[1] + kt + 1);
        sg_n = __ldg(sf1_p + kt + 1);
        su_n = __ldg(sf3_p + kt + 1);
      }

      w4p::mbar_wait_parity(full_bar_base + u32(s * 8), phase);
      const u32 abuf = base + u32(s * StageBytes);
      const u32 b0buf = abuf + u32(AStage);
      const u32 b1buf = b0buf + u32(BHStage);

      auto step_j = [&](auto jc) {
        constexpr int j = decltype(jc)::value;
        const int chunk_a = 2 * j + (l >> 4);
        const int chunk_b = 2 * (j & 1) + ((l >> 3) & 1);
        const u32 boff = u32((j >> 1) * 4096);
        const uint4 a0 = ldm_x4(abuf + swz128(m_off + (l & 15), chunk_a));
        const uint4 a1 = ldm_x4(abuf + swz128(m_off + 16 + (l & 15), chunk_a));
        const uint4 g0 = ldm_x4(b0buf + boff + swz64(n_off + b_row_in_16, chunk_b));
        const uint4 g1 = ldm_x4(b0buf + boff + swz64(n_off + 16 + b_row_in_16, chunk_b));
        const uint4 u0 = ldm_x4(b1buf + boff + swz64(n_off + b_row_in_16, chunk_b));
        const uint4 u1 = ldm_x4(b1buf + boff + swz64(n_off + 16 + b_row_in_16, chunk_b));

        mma_mxfp8_j<j>(ag[0][0], a0, g0.x, g0.y, sa0, sg);
        mma_mxfp8_j<j>(ag[0][1], a0, g0.z, g0.w, sa0, sg);
        mma_mxfp8_j<j>(ag[0][2], a0, g1.x, g1.y, sa0, sg);
        mma_mxfp8_j<j>(ag[0][3], a0, g1.z, g1.w, sa0, sg);
        mma_mxfp8_j<j>(ag[1][0], a1, g0.x, g0.y, sa1, sg);
        mma_mxfp8_j<j>(ag[1][1], a1, g0.z, g0.w, sa1, sg);
        mma_mxfp8_j<j>(ag[1][2], a1, g1.x, g1.y, sa1, sg);
        mma_mxfp8_j<j>(ag[1][3], a1, g1.z, g1.w, sa1, sg);
        mma_mxfp8_j<j>(au[0][0], a0, u0.x, u0.y, sa0, su);
        mma_mxfp8_j<j>(au[0][1], a0, u0.z, u0.w, sa0, su);
        mma_mxfp8_j<j>(au[0][2], a0, u1.x, u1.y, sa0, su);
        mma_mxfp8_j<j>(au[0][3], a0, u1.z, u1.w, sa0, su);
        mma_mxfp8_j<j>(au[1][0], a1, u0.x, u0.y, sa1, su);
        mma_mxfp8_j<j>(au[1][1], a1, u0.z, u0.w, sa1, su);
        mma_mxfp8_j<j>(au[1][2], a1, u1.x, u1.y, sa1, su);
        mma_mxfp8_j<j>(au[1][3], a1, u1.z, u1.w, sa1, su);
      };
      step_j(std::integral_constant<int, 0>{});
      step_j(std::integral_constant<int, 1>{});
      step_j(std::integral_constant<int, 2>{});
      step_j(std::integral_constant<int, 3>{});
      w4p::fence_proxy_async_cta();
      w4p::mbar_arrive(empty_bar_base + u32(s * 8));
    }
    iter += k_tiles;

#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row_g = m0 + m_off + 16 * r + 8 * half + g;
        u32 p[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float gf0 = __bfloat162float(__float2bfloat16_rn(ag[r][c][2 * half + 0]));
          const float gf1 = __bfloat162float(__float2bfloat16_rn(ag[r][c][2 * half + 1]));
          const float uf0 = __bfloat162float(__float2bfloat16_rn(au[r][c][2 * half + 0]));
          const float uf1 = __bfloat162float(__float2bfloat16_rn(au[r][c][2 * half + 1]));
          p[c] = pack_bf16x2(ws_swiglu(gf0, uf0), ws_swiglu(gf1, uf1));
        }
        shuffle_bf16x8(p, q, qmask);
        float v[8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          v[2 * c + 0] = bf16_lo(p[c]);
          v[2 * c + 1] = bf16_hi(p[c]);
        }
        float mx = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                         fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, 1, 4));
        mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, 2, 4));
        const u32 e = act_scale_byte(mx);
        const float inv = __uint_as_float((254u - e) << 23);
        const uint2 qv = make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv),
                                    e4m3x4_hw(v[4], v[5], v[6], v[7], inv));
        if (row_g < M) {
          *reinterpret_cast<uint2*>(hq + (size_t)row_g * N + n0 + n_off + 8 * q) = qv;
          if (q == 0) hs[(size_t)row_g * (N >> 5) + ((n0 + n_off) >> 5)] = uint8_t(e);
        }
      }
    }
  }
}

}  // namespace ws128
}  // namespace dsk
