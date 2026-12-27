#pragma once
// ============================================================================
// w38_c32_kernels.cuh — W38-3 C32 2,500+ 0-ULP Throughput Accelerators
//
// Three strictly 0-ULP, toggleable (all default OFF = 0) accelerators ported
// into an isolated header with minimal hooks for exp-rd-mega36b-fix:
//
//   1. DSGB10_LMHEAD_G16_MP=1 (default 0) [+ DSGB10_LMHEAD_G16=1]:
//      knapcio/ds41-fast Multi-Part LMHEAD_G16 for M=65..192 (chunks <= 64
//      rows reusing the existing 64-row Scratch + 1-slot HeadCtaPart L2
//      reduction; 0 extra VRAM, 0-ULP bit-exact).
//      Optional cap: DSGB10_LMHEAD_G16_MP_MAXR (default 192, range [64, 192]).
//
//   2. DSGB10_WIDE_CERT=1 (default 0) [+ DSGB10_CERT=1|2]:
//      bonellisystems Wave 4B WIDE_CERT for R=65..640:
//        - Fused 2-term FP8 RMSNorm (k_rmsnorm_5120_cert_fp8_2t; optional
//          DSGB10_WIDE_CERT_2T=0 for 1-term)
//        - Adaptive skip_coarse + FP8xFP8 coarse GEMM (k_gemm_fp8_cert_coarse_w4b)
//        - 2D tile mask + coalesced -INF dead fill (k_cert_mask_wide)
//        - Compact active-tile sparse BF16X GEMM (k_cert_bf16x_sparse, BG=8)
//        - 128x64x32 2D-tiled dense BF16X GEMM (k_cert_bf16x_dense64)
//        - 0-ULP bit-exact vs gemm_bf16x_head, 0 STACK / 0 LOCAL on sm_121a.
//
//   3. DSGB10_MOE_TETRIS=1 (default 0):
//      knapcio/ds41-fast MoE-TETRIS expert bin-packing & tile scheduling:
//        - Path A (moe.cu, R=17..64): O(U.n) 4-tier in-SMEM Tetris packer for
//          build_union_w (Up kernels only: k_moe_up_rg / k_moe_up_rg_2cta) +
//          automatic dynamic work-stealing; Down kernels keep canonical
//          ascending-ID fold order -> 100% 0-ULP.
//        - Path B (prefill.cu, R=65..640 / C32 / C64): k_moe_bucket_tetris<K>
//          keeps multi-tile heavy experts strictly contiguous (100% L2 weight
//          reuse) while wave-interleaving cold 1-tile streaming experts for
//          concurrent DRAM + Tensor Core utilization -> 100% 0-ULP.
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace dsk {
namespace w38 {

// ---- Runtime Feature Toggles (ALL default 0 = OFF) --------------------------

inline bool g16_mp_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_LMHEAD_G16_MP");
    return (e != nullptr && std::atoi(e) != 0);
  }();
  return on;
}

inline int g16_mp_maxr() {
  static const int cap = [] {
    if (!g16_mp_enabled()) return 64;
    const char* e = std::getenv("DSGB10_LMHEAD_G16_MP_MAXR");
    int v = (e != nullptr && std::atoi(e) > 0) ? std::atoi(e) : 192;
    if (v < 64) v = 64;
    if (v > 192) v = 192;
    return v;
  }();
  return cap;
}

inline bool wide_cert_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_WIDE_CERT");
    return (e != nullptr && std::atoi(e) != 0);
  }();
  return on;
}

inline bool wide_cert_2t() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_WIDE_CERT_2T");
    return (e == nullptr || std::atoi(e) != 0);
  }();
  return on;
}

inline bool moe_tetris_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_MOE_TETRIS");
    const bool v = (e != nullptr && std::atoi(e) != 0);
    if (v) {
      std::fprintf(stderr,
                   "w38: DSGB10_MOE_TETRIS=1 (4-tier O(n) Tetris union packing in moe_rows Up + "
                   "L2-contiguous wave-interleaved k_moe_bucket_tetris for C32/C64, 0-ULP)\n");
    }
    return v;
  }();
  return on;
}

// ============================================================================
// SECTION 2: MoE-TETRIS Expert Bin-Packing & Tile Scheduling (moe.cu / prefill.cu)
// ============================================================================
#if defined(W38_C32_INCLUDE_MOE_TETRIS) && defined(__CUDACC__)

// Path A (moe.cu): O(U.n) 4-tier in-SMEM Tetris expert bin-packing for Up kernels
// (k_moe_up_rg / k_moe_up_rg_2cta). Reuses dead U.rlo/U.rhi/U.pre[0..7] (0 extra SMEM),
// preserves exact canonical ascending expert ID order within each tier, 0-ULP bit-exact.
//   Tier 0: cnt >= 17  (heavy multi-pass Zipf experts -> launched FIRST at t=0)
//   Tier 1: cnt 9..16  (full m16 tile experts)
//   Tier 2: cnt 4..8   (medium fast_m8 experts)
//   Tier 3: cnt 1..3   (cold streaming tail fillers via dynamic work-stealing)
template <typename UnionT>
__device__ __forceinline__ void tetris_pack_union_w(UnionT& U, int tid, int nt) {
  const int n = U.n;
  if (n <= 1) return;
  const int n_pk = U.off[n];

  // Snapshot (id, old_o0, cnt, tier) into dead U.rlo / U.rhi scratch.
  for (int r = tid; r < n; r += nt) {
    const int o0 = U.off[r];
    const int c = U.off[r + 1] - o0;
    const uint32_t tier = (c >= 17) ? 0u : ((c >= 9) ? 1u : ((c >= 4) ? 2u : 3u));
    U.rlo[r] = static_cast<uint32_t>(U.id[r]);
    U.rhi[r] = (tier << 30) | (static_cast<uint32_t>(o0) << 16) | static_cast<uint32_t>(c);
  }
  __syncthreads();

  // 4-thread parallel tier counting (one thread per tier, linear scan over n <= 384).
  if (tid < 4) {
    int cnt_t = 0;
    const uint32_t my_t = static_cast<uint32_t>(tid);
    for (int r = 0; r < n; ++r) {
      if ((U.rhi[r] >> 30) == my_t) ++cnt_t;
    }
    U.pre[tid] = cnt_t;
  }
  __syncthreads();

  if (tid == 0) {
    int acc = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      U.pre[4 + b] = acc;
      acc += U.pre[b];
    }
  }
  __syncthreads();

  // 4-thread parallel stable placement into U.id (packed with old_o0) and U.off[pos+1] = cnt.
  if (tid < 4) {
    int pos = U.pre[4 + tid];
    const uint32_t my_t = static_cast<uint32_t>(tid);
    for (int r = 0; r < n; ++r) {
      const uint32_t h = U.rhi[r];
      if ((h >> 30) == my_t) {
        const uint32_t o0 = (h >> 16) & 0x3FFFu;
        const uint32_t c = h & 0xFFFFu;
        U.id[pos] = static_cast<int>((o0 << 16) | (U.rlo[r] & 0xFFFFu));
        U.off[pos + 1] = static_cast<int>(c);
        ++pos;
      }
    }
  }
  __syncthreads();

  // Copy old U.pk -> U.rlo, unpack clean U.id and save packed info into U.rhi.
  for (int i = tid; i < n_pk; i += nt) U.rlo[i] = static_cast<uint32_t>(U.pk[i]);
  for (int r = tid; r < n; r += nt) {
    const uint32_t packed = static_cast<uint32_t>(U.id[r]);
    U.rhi[r] = packed;
    U.id[r] = static_cast<int>(packed & 0xFFFFu);
  }
  __syncthreads();

  // Prefix-sum new offsets.
  if (tid == 0) {
    U.off[0] = 0;
    for (int r = 0; r < n; ++r) U.off[r + 1] += U.off[r];
  }
  __syncthreads();

  // Scatter picks into new contiguous expert ranges (preserving exact within-expert order).
  for (int r = tid; r < n; r += nt) {
    const int old_o0 = static_cast<int>(U.rhi[r] >> 16);
    const int new_o0 = U.off[r];
    const int cnt = U.off[r + 1] - new_o0;
    for (int j = 0; j < cnt; ++j) U.pk[new_o0 + j] = static_cast<uint16_t>(U.rlo[old_o0 + j]);
  }
  __syncthreads();
}

// Path B (prefill.cu): Wide MoE (R=65..640 / C32 / C64) L2-Contiguous Tetris Wave Bin-Packer.
// Drop-in 0-ULP replacement for k_moe_bucket<K>:
//   1. Exact same histogram, cnt[], off[], cursor[], done[] initialization.
//   2. Keeps all nt tiles of every multi-tile heavy expert STRICTLY CONTIGUOUS (100% L2 weight
//      reuse on tiles 1..nt-1, eliminating tile_pos scatter thrash).
//   3. Interleaves 1 Heavy compute/L2-reusing expert block with kFill=2 Light cold 1-tile
//      streaming experts so DRAM and Tensor Cores run side-by-side across 48 SMs on GB10,
//      while heavy experts always start early to eliminate tail stragglers.
template <int K = 6>
__global__ void __launch_bounds__(1024)
    k_moe_bucket_tetris(const int* __restrict__ idx, int P, int E, int* __restrict__ cnt,
                        int* __restrict__ off, int* __restrict__ cursor, int* __restrict__ ntiles,
                        int4* __restrict__ tiles, int* __restrict__ done, int ndone, int tile_rows) {
  constexpr int kColBlocks = 5120 / 128;  // 40
  constexpr int kGroupRows = 64;
  __shared__ int sc[1024], s_ex[1024], s_exp[1024], s_pos[1024], wsum[32];
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  sc[e] = 0;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int i = e; i < ndone; i += 1024) done[i] = 0;
  __syncthreads();

  const int ngroups = ndone / kColBlocks;
  for (int i = e; i < P; i += 1024) {
    const int x = idx[i];
    if (x >= 0) {
      const unsigned peers = __match_any_sync(__activemask(), x);
      if (lane == __ffs(peers) - 1) atomicAdd(&sc[x], __popc(peers));
    } else if (ngroups > 0) {
      const int grp = (i / K) / kGroupRows;
      for (int cb = 0; cb < kColBlocks; ++cb) atomicAdd(&done[cb * ngroups + grp], 1);
    }
  }
  __syncthreads();

  const int c = sc[e];
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += u;
  }
  if (lane == 31) wsum[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int w = wsum[lane], wi = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += u;
    }
    wsum[lane] = wi - w;
  }
  __syncthreads();
  const int ex = incl - c + wsum[warp];
  s_ex[e] = ex;
  if (e < E) {
    cnt[e] = c;
    off[e] = ex;
    cursor[e] = 0;
    if (e == E - 1) off[E] = ex + c;
  }
  __syncthreads();

  // Exact deterministic descending-count rank (tie-break: ascending expert id) among active experts.
  if (e < E && c > 0) {
    int r = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = sc[j];
      if (cj > 0) r += (cj > c || (cj == c && j < e));
    }
    s_exp[r] = e;
  }
  __syncthreads();

  // Single-thread Tetris contiguous-block + wave-interleaved slot assignment (< 1 us for E <= 384).
  if (e == 0) {
    int n_act = 0;
    for (int j = 0; j < E; ++j) n_act += (sc[j] > 0);
    const int light_thresh = max(1, tile_rows >> 1);
    int n_heavy = 0;
    while (n_heavy < n_act && sc[s_exp[n_heavy]] > light_thresh) ++n_heavy;

    int hi = 0;
    int lo = n_act - 1;
    int out_tile = 0;
    constexpr int kFill = 2;  // 1 Heavy contiguous block : 2 Light cold tiles (DRAM + TC overlap)
    while (hi < n_heavy || lo >= n_heavy) {
      if (hi < n_heavy) {
        const int he = s_exp[hi++];
        const int hc = sc[he];
        const int hnt = (hc + tile_rows - 1) / tile_rows;
        s_pos[he] = out_tile;
        out_tile += hnt;
      }
      for (int f = 0; f < kFill && lo >= n_heavy; ++f) {
        const int le = s_exp[lo--];
        s_pos[le] = out_tile;
        out_tile += 1;  // light_thresh <= tile_rows -> strictly 1 tile
      }
    }
    *ntiles = out_tile;
  }
  __syncthreads();

  if (e < E && c > 0) {
    const int nt = (c + tile_rows - 1) / tile_rows;
    const int base_tile = s_pos[e];
    for (int j = 0; j < nt; ++j) {
      tiles[base_tile + j] = make_int4(e, ex + j * tile_rows, min(tile_rows, c - j * tile_rows), c);
    }
  }
}

#endif  // W38_C32_INCLUDE_MOE_TETRIS

// ============================================================================
// SECTION 3: Multi-Part LMHEAD_G16 (M=65..192) + Wave 4B WIDE_CERT (R=65..640)
// Included by engine/model/model.cu (after impl.h, lmhead_g16.cuh, ops.h).
// ============================================================================
#if defined(W38_C32_INCLUDE_MODEL_HEAD) && defined(__CUDACC__)

namespace detail {

// Self-contained PTX helpers (0 collisions with model.cu or common.cuh).
__device__ __forceinline__ uint64_t w38_l2_policy_ef() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t w38_l2_policy_norm() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void w38_cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void w38_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void w38_cp_async16_pred(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void w38_ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ float w38_ue8m0_to_f32(uint32_t e) { return __uint_as_float(e << 23); }
__device__ __forceinline__ float w38_bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float w38_bf16_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t w38_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t w38_act_scale_byte(float amax) {
  const float s = fmaxf(amax, 1e-30f) * (1.f / 448.f);
  const uint32_t bits = __float_as_uint(s);
  uint32_t e = (bits >> 23) & 0xFFu;
  if (bits & 0x7FFFFFu) ++e;
  return min(max(e, 1u), 254u);
}
__device__ __forceinline__ uint32_t w38_e4m3x4_hw(float a, float b, float c, float d, float inv) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a * inv), "f"(b * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c * inv), "f"(d * inv));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ void w38_mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int B>
__device__ __forceinline__ void w38_mma_e4m3_e4m3_b(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "n"(B), "n"(0), "r"(sfb), "n"(B), "n"(0));
}
__host__ __device__ constexpr size_t w38_bf16x_raw_off(size_t T) { return (T * 388 + 255) & ~static_cast<size_t>(255); }
template <uint32_t M>
__device__ __forceinline__ uint32_t w38_mad_imm(uint32_t a, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
  return d;
}
__device__ __forceinline__ uint4 w38_bf16x_dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
  const uint32_t e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | w38_mad_imm<128>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | w38_mad_imm<8>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | w38_mad_imm<128>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | w38_mad_imm<8>(e2 & 0x00F000F0u, hb);
  return o;
}
__device__ __forceinline__ uint4 w38_ldg_bf16x(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e,
                                               uint64_t pol) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%5], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%6], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %2, [%7], %8;\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 w38_ldg_bf16x_norm(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\n\t"
      "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\n\t"
      "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e));
  return v;
}
__device__ __forceinline__ uint64_t w38_pack_argmax(float v, int idx) {
  const uint32_t u = __float_as_uint(v);
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint32_t>(~static_cast<uint32_t>(idx));
}
__device__ __forceinline__ uint64_t w38_pack_neg_inf() { return w38_pack_argmax(-INFINITY, 0x7fffffff); }
__device__ __forceinline__ comm::ArgMax w38_unpack_argmax(uint64_t key) {
  const uint32_t ord = static_cast<uint32_t>(key >> 32);
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
  return comm::ArgMax{__uint_as_float(u), static_cast<int>(~static_cast<uint32_t>(key))};
}

}  // namespace detail

// ============================================================================
// 3A. Multi-Part LMHEAD_G16 (M = 65..192, DSGB10_LMHEAD_G16_MP=1)
// ============================================================================

// Offset-aware row norm + StepIn metadata prep for LMHEAD_G16 chunk [row0, row0 + chunk_R).
// Strictly 0-ULP, STACK: 0, LOCAL: 0.
__global__ void __launch_bounds__(256)
    k_cert_g16_meta_part(const __nv_bfloat16* __restrict__ x_part, int row0, int R_total, int chunk_R, int ncand,
                         int vocab0, int vocab_part, float bscale, const ::model::ops::StepIn* __restrict__ in_d, bool sampled,
                         bool relax_ok, float* __restrict__ xn_part, dsk::lmhead_g16::RowMeta* __restrict__ meta,
                         int32_t* __restrict__ n_surv, uint32_t* __restrict__ stats, comm::ArgMax* __restrict__ cand) {
  __shared__ float sv[8];
  const int b = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (b == 0 && t == 0) {
    n_surv[0] = 0;
    n_surv[1] = 0;
    if (row0 == 0) stats[0] += 1u;
    for (int k = chunk_R; k < ncand; ++k) cand[k] = comm::ArgMax{-INFINITY, INT_MAX};
  }
  if (b >= chunk_R) return;
  float s = 0.f;
  for (int i = t; i < 5120; i += 256) {
    const float v = __bfloat162float(x_part[static_cast<size_t>(b) * 5120 + i]);
    s = fmaf(v, v, s);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
  if (lane == 0) sv[warp] = s;
  __syncthreads();
  if (t == 0) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) a += sv[w];
    const float n = sqrtf(a) * 1.001f * bscale;
    xn_part[b] = n;
    const int gr = row0 + b;
    bool use_gum = false;
    float invT = 1.f;
    uint64_t base = 0ull;
    if (sampled && in_d) {
      const ::model::ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[gr], 0), ::model::ops::kMaxSess - 1)];
      if (sp.temperature > 0.f) {
        use_gum = true;
        invT = 1.f / sp.temperature;
        base = ::model::ops::mix64(sp.seed) ^
               (static_cast<uint64_t>(static_cast<uint32_t>(in_d->pos[gr])) * 0x9E3779B97F4A7C15ull);
      }
    }
    const float nscale = n * invT * 1.0001f;
    const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
    int32_t draft_col = -1;
    if (relax_ok && !use_gum && in_d && in_d->spec == ::model::ops::kSpecVerify && !in_d->sbatch && gr + 1 < R_total) {
      const int d = in_d->tokens[gr + 1];
      if (d >= vocab0 && d < vocab0 + vocab_part) draft_col = d - vocab0;
    }
    const uint32_t flags = (use_gum ? dsk::lmhead_g16::kRowFlagGumbel : 0u) |
                           ((n < INFINITY && nscale < INFINITY) ? dsk::lmhead_g16::kRowFlagFiniteOk : 0u);
    meta[b] = dsk::lmhead_g16::RowMeta{base, invT, nscale, eps, draft_col, flags, 0u};
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Multi-Part LMHEAD_G16 orchestrator (M = 65..192 in <=64-row chunks).
// Uses hred_ctas = 1 when use_hred=true (6 KiB total in HeadCtaPart tail -> 0 extra VRAM, 0 overflow!).
inline void launch_cert_g16_multipart(const __nv_bfloat16* yraw, const __nv_bfloat16* norm_w, float norm_eps,
                                      __nv_bfloat16* hfin, int R, int max_chunk, int vocab0, int vocab_part,
                                      const dsk::lmhead_g16::Planes& pl, const uint8_t* head, bool head_coded,
                                      dsk::lmhead_g16::Scratch& sc, const comm::DevChannel& ch,
                                      comm::ArgMax* cert_cand, comm::ArgMax* cert_gcand, float* cert_xn,
                                      uint32_t* cert_stats, float bscale, int force, bool sampled, bool relax_ok,
                                      const ::model::ops::StepIn* in_d, bool use_hred, float* logits, dsk::GemvCfg chead,
                                      cudaStream_t st) {
  const int chunk_lim =
      (max_chunk > 0 && max_chunk <= dsk::lmhead_g16::kMaxRows) ? max_chunk : dsk::lmhead_g16::kMaxRows;
  dsk::rmsnorm(yraw, norm_w, R, dsk::lmhead_g16::kHidden, norm_eps, hfin, nullptr, nullptr, st,
               32 * chead.wn * chead.wk);
  dsk::lmhead_g16::ArgMax* cand_g = reinterpret_cast<dsk::lmhead_g16::ArgMax*>(cert_cand);
  const dsk::lmhead_g16::ArgMax* gcand_g = reinterpret_cast<const dsk::lmhead_g16::ArgMax*>(cert_gcand);
  constexpr int kMpHredCtas = 1;  // k_g16_hred_finalize writes full reduced summary to slot 0

  for (int r0 = 0; r0 < R; r0 += chunk_lim) {
    const int m = (R - r0 < chunk_lim) ? (R - r0) : chunk_lim;
    const int ncand = (m + 1) & ~1;
    const __nv_bfloat16* hp = hfin + static_cast<size_t>(r0) * dsk::lmhead_g16::kHidden;
    float* lp = logits + static_cast<size_t>(r0) * vocab_part;

    attn::launch(k_cert_g16_meta_part, dim3(m), dim3(256), 0, st, true, hp, r0, R, m, ncand, vocab0, vocab_part,
                 bscale, in_d, sampled, relax_ok, cert_xn, sc.meta, sc.n_surv, cert_stats, cert_cand);
    dsk::lmhead_g16::stage1_and_seed(hp, m, pl, head, head_coded, vocab0, sc.meta, sc, cand_g, st);
    comm::argmax_rows(ch, cert_cand, cert_gcand, ncand, st);
    const dsk::HeadRedArgs hred{
        use_hred ? reinterpret_cast<dsk::HeadCtaPart*>(logits + static_cast<size_t>(::model::ops::kHeadPartRowOff) * vocab_part)
                 : nullptr,
        use_hred ? reinterpret_cast<const dsk::HeadRowInfo*>(logits + static_cast<size_t>(::model::ops::kHeadInfoRowOff) * vocab_part)
                 : nullptr,
        vocab0, r0};
    dsk::lmhead_g16::filter_stage2_exact(hp, m, pl, head, head_coded, vocab0, sc.meta, gcand_g, sc, lp, cert_stats,
                                         force, relax_ok, use_hred, hred, kMpHredCtas, st);
  }
  ::model::ops::g_head_part_ctas = use_hred ? kMpHredCtas : 0;
}

// ============================================================================
// 3B. bonellisystems Wave 4B WIDE_CERT (R = 65..640, DSGB10_WIDE_CERT=1)
// ============================================================================

inline constexpr int kWideMaxRows = 640;
inline constexpr int kWideVocabPart = 32320;
inline constexpr int kWideTiles8 = kWideVocabPart / 8;    // 4040
inline constexpr int kWideTiles64 = kWideVocabPart / 64;  // 505

struct alignas(16) CertWideRow {
  float xn;       // ||x||_2 * 1.001 * bscale * invT * 1.0005
  float xd;       // ||x - x8||_2 * 1.001 * bscale * invT * 1.0005
  float invT;     // greedy ? 1.f : 1.f / T
  float eps;      // rounding margin
  uint64_t base;  // Gumbel hash base
  uint32_t flags; // bit 0: use_gumbel, bit 1: fallback_all
  uint32_t pad;
};
static_assert(sizeof(CertWideRow) == 32, "CertWideRow");

struct alignas(16) CertWorkMeta {
  uint32_t n_active;
  uint32_t tot_tg;
  uint32_t dense_mode;
  uint32_t skip_coarse;
};

struct WideCertState {
  bool on = false;
  bool use_2t = true;
  int vocab_part = 0;
  float* Bw8 = nullptr;          // [V]
  float* xn = nullptr;           // [kWideMaxRows]
  float* xd = nullptr;           // [kWideMaxRows]
  uint8_t* yq1 = nullptr;        // [kWideMaxRows * 5120] (2nd FP8 residual term)
  uint8_t* ys1 = nullptr;        // [kWideMaxRows * 160]
  CertWideRow* wrow = nullptr;   // [kWideMaxRows]
  uint64_t* cand64 = nullptr;    // [kWideMaxRows]
  comm::ArgMax* cand = nullptr;  // [kWideMaxRows]
  comm::ArgMax* gcand = nullptr; // [kWideMaxRows]
  float* htile = nullptr;        // [kWideMaxRows * kWideTiles8]
  uint64_t* mask2d = nullptr;    // [kWideTiles8]
  int* active_tiles = nullptr;   // [kWideTiles8]
  uint64_t* g64_mask = nullptr;  // [kWideTiles64]
  CertWorkMeta* meta = nullptr;  // [1]
  float* logits2 = nullptr;      // [kWideMaxRows * V] (only if cert.check=1)
};

inline WideCertState& wide_cert_state() {
  static WideCertState st{};
  return st;
}

// 1-term fused RMSNorm(5120) -> BF16 + FP8 + exact ||x||_2 & ||x - x8||_2 (STACK: 0).
__global__ void __launch_bounds__(320, 4)
    k_rmsnorm_5120_cert_fp8_1t(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int M,
                               float eps, float bscale, __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q,
                               uint8_t* __restrict__ qs, float* __restrict__ xn, float* __restrict__ xd) {
  __shared__ float ws[10], wn[10], wd[10];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row = blockIdx.x;
  if (row >= M) return;
  const uint4 v0 = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 5120 + 8 * tid);
  const uint4 v1 = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 5120 + 8 * (tid + 320));
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w + 8 * tid));
  const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w + 8 * (tid + 320)));

  auto sq8 = [](const uint4& v) {
    const uint32_t* p = &v.x;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = detail::w38_bf16_lo(p[j]), b = detail::w38_bf16_hi(p[j]);
      s = fmaf(a, a, fmaf(b, b, s));
    }
    return s;
  };
  float s = sq8(v0) + sq8(v1);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) ws[warp] = s;
  __syncthreads();
  if (tid == 0) {
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) t += ws[i];
    ws[0] = rsqrtf(t * (1.f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];

  float sn2 = 0.f, sd2 = 0.f;
  auto emit_1t = [&](const uint4& v, const uint4& wv, int c) {
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    uint32_t p[4];
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = detail::w38_pack_bf16x2(detail::w38_bf16_lo(wp[j]) * (detail::w38_bf16_lo(vv[j]) * r),
                                     detail::w38_bf16_hi(wp[j]) * (detail::w38_bf16_hi(vv[j]) * r));
      y[2 * j] = detail::w38_bf16_lo(p[j]);
      y[2 * j + 1] = detail::w38_bf16_hi(p[j]);
    }
    *reinterpret_cast<uint4*>(yb + static_cast<size_t>(row) * 5120 + 8 * c) = make_uint4(p[0], p[1], p[2], p[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                       fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t e = detail::w38_act_scale_byte(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    const uint32_t q0 = detail::w38_e4m3x4_hw(y[0], y[1], y[2], y[3], inv);
    const uint32_t q1 = detail::w38_e4m3x4_hw(y[4], y[5], y[6], y[7], inv);
    *reinterpret_cast<uint2*>(q + static_cast<size_t>(row) * 5120 + 8 * c) = make_uint2(q0, q1);
    if ((tid & 3) == 0) qs[static_cast<size_t>(row) * 160 + (c >> 2)] = static_cast<uint8_t>(e);
    const float sc = detail::w38_ue8m0_to_f32(e);
    const uint32_t qw[2] = {q0, q1};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = static_cast<uint16_t>(qw[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float a = y[2 * j], b = y[2 * j + 1];
      const float da = a - dq.x * sc, db = b - dq.y * sc;
      sn2 = fmaf(a, a, fmaf(b, b, sn2));
      sd2 = fmaf(da, da, fmaf(db, db, sd2));
    }
  };
  emit_1t(v0, w0, tid);
  emit_1t(v1, w1, tid + 320);

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sn2 += __shfl_xor_sync(0xffffffffu, sn2, o);
    sd2 += __shfl_xor_sync(0xffffffffu, sd2, o);
  }
  if (lane == 0) wn[warp] = sn2, wd[warp] = sd2;
  __syncthreads();
  if (tid == 0) {
    float tn = 0.f, td = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tn += wn[i], td += wd[i];
    const float rn = sqrtf(tn) * 1.001f * bscale;
    const float rd = sqrtf(td) * 1.001f * bscale;
    xn[row] = isfinite(rn) ? nextafterf(rn, INFINITY) : INFINITY;
    xd[row] = isfinite(rd) ? nextafterf(rd, INFINITY) : INFINITY;
  }
}

// Wave 4B: Fused 2-term RMSNorm(5120) -> BF16 + FP8 x8_0 + residual FP8 x8_1 + exact ||x||_2 & ||x - x8_0 - x8_1||_2.
__global__ void __launch_bounds__(320, 4)
    k_rmsnorm_5120_cert_fp8_2t(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int M,
                               float eps, float bscale, __nv_bfloat16* __restrict__ yb,
                               uint8_t* __restrict__ q0_out, uint8_t* __restrict__ qs0_out,
                               uint8_t* __restrict__ q1_out, uint8_t* __restrict__ qs1_out,
                               float* __restrict__ xn, float* __restrict__ xd2) {
  __shared__ float ws[10], wn[10], wd[10];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row = blockIdx.x;
  if (row >= M) return;
  const uint4 v0 = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 5120 + 8 * tid);
  const uint4 v1 = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 5120 + 8 * (tid + 320));
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w + 8 * tid));
  const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w + 8 * (tid + 320)));

  auto sq8 = [](const uint4& v) {
    const uint32_t* p = &v.x;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = detail::w38_bf16_lo(p[j]), b = detail::w38_bf16_hi(p[j]);
      s = fmaf(a, a, fmaf(b, b, s));
    }
    return s;
  };
  float s = sq8(v0) + sq8(v1);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) ws[warp] = s;
  __syncthreads();
  if (tid == 0) {
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) t += ws[i];
    ws[0] = rsqrtf(t * (1.f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];

  float sn2 = 0.f, sd2 = 0.f;
  auto emit_2t = [&](const uint4& v, const uint4& wv, int c) {
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    uint32_t p[4];
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = detail::w38_pack_bf16x2(detail::w38_bf16_lo(wp[j]) * (detail::w38_bf16_lo(vv[j]) * r),
                                     detail::w38_bf16_hi(wp[j]) * (detail::w38_bf16_hi(vv[j]) * r));
      y[2 * j] = detail::w38_bf16_lo(p[j]);
      y[2 * j + 1] = detail::w38_bf16_hi(p[j]);
    }
    *reinterpret_cast<uint4*>(yb + static_cast<size_t>(row) * 5120 + 8 * c) = make_uint4(p[0], p[1], p[2], p[3]);

    float amax0 = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                        fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
    const uint32_t e0 = detail::w38_act_scale_byte(amax0);
    const float inv0 = __uint_as_float((254u - e0) << 23);
    const uint32_t q00 = detail::w38_e4m3x4_hw(y[0], y[1], y[2], y[3], inv0);
    const uint32_t q01 = detail::w38_e4m3x4_hw(y[4], y[5], y[6], y[7], inv0);
    *reinterpret_cast<uint2*>(q0_out + static_cast<size_t>(row) * 5120 + 8 * c) = make_uint2(q00, q01);
    if ((tid & 3) == 0) qs0_out[static_cast<size_t>(row) * 160 + (c >> 2)] = static_cast<uint8_t>(e0);

    const float sc0 = detail::w38_ue8m0_to_f32(e0);
    const uint32_t qw0[2] = {q00, q01};
    float d[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = static_cast<uint16_t>(qw0[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float a = y[2 * j], b = y[2 * j + 1];
      sn2 = fmaf(a, a, fmaf(b, b, sn2));
      d[2 * j] = a - dq.x * sc0;
      d[2 * j + 1] = b - dq.y * sc0;
    }

    float amax1 = fmaxf(fmaxf(fmaxf(fabsf(d[0]), fabsf(d[1])), fmaxf(fabsf(d[2]), fabsf(d[3]))),
                        fmaxf(fmaxf(fabsf(d[4]), fabsf(d[5])), fmaxf(fabsf(d[6]), fabsf(d[7]))));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
    const uint32_t e1 = detail::w38_act_scale_byte(amax1);
    const float inv1 = __uint_as_float((254u - e1) << 23);
    const uint32_t q10 = detail::w38_e4m3x4_hw(d[0], d[1], d[2], d[3], inv1);
    const uint32_t q11 = detail::w38_e4m3x4_hw(d[4], d[5], d[6], d[7], inv1);
    *reinterpret_cast<uint2*>(q1_out + static_cast<size_t>(row) * 5120 + 8 * c) = make_uint2(q10, q11);
    if ((tid & 3) == 0) qs1_out[static_cast<size_t>(row) * 160 + (c >> 2)] = static_cast<uint8_t>(e1);

    const float sc1 = detail::w38_ue8m0_to_f32(e1);
    const uint32_t qw1[2] = {q10, q11};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = static_cast<uint16_t>(qw1[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float ra = d[2 * j] - dq.x * sc1;
      const float rb = d[2 * j + 1] - dq.y * sc1;
      sd2 = fmaf(ra, ra, fmaf(rb, rb, sd2));
    }
  };
  emit_2t(v0, w0, tid);
  emit_2t(v1, w1, tid + 320);

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sn2 += __shfl_xor_sync(0xffffffffu, sn2, o);
    sd2 += __shfl_xor_sync(0xffffffffu, sd2, o);
  }
  if (lane == 0) wn[warp] = sn2, wd[warp] = sd2;
  __syncthreads();
  if (tid == 0) {
    float tn = 0.f, td = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tn += wn[i], td += wd[i];
    const float rn = sqrtf(tn) * 1.001f * bscale;
    const float rd = sqrtf(td) * 1.001f * bscale;
    xn[row] = isfinite(rn) ? nextafterf(rn, INFINITY) : INFINITY;
    xd2[row] = isfinite(rd) ? nextafterf(rd, INFINITY) : INFINITY;
  }
}

// 1-CTA setup for Wave 4B WIDE_CERT: per-row CertWideRow + adaptive skip_coarse selector.
__global__ void __launch_bounds__(512)
    k_cert_wide_init(const float* __restrict__ xn, const float* __restrict__ xd, int R, int R_even,
                     const ::model::ops::StepIn* __restrict__ in_d, bool sampled, bool relax_ok, int force, bool allow_skip,
                     CertWideRow* __restrict__ wrow, uint64_t* __restrict__ cand64, uint64_t* __restrict__ mask2d,
                     uint64_t* __restrict__ g64_mask, CertWorkMeta* __restrict__ meta, uint32_t* __restrict__ stats) {
  const int t = threadIdx.x;
  __shared__ uint32_t s_forced, s_fb_cnt, s_gum_cnt, s_live_cnt;
  if (t == 0) {
    const uint32_t step = stats[0] + 1u;
    stats[0] = step;
    const bool f = (force > 0) && (step % static_cast<uint32_t>(force) == 0u);
    s_forced = f ? 1u : 0u;
    if (f) stats[6] += 1u;
    s_fb_cnt = 0u;
    s_gum_cnt = 0u;
    s_live_cnt = 0u;
  }
  __syncthreads();
  const bool forced = s_forced != 0u;
  const uint64_t neg_inf = detail::w38_pack_neg_inf();
  for (int b = t; b < R_even; b += blockDim.x) cand64[b] = neg_inf;
  uint32_t my_fb = 0u, my_gum = 0u, my_live = 0u;
  for (int b = t; b < R; b += blockDim.x) {
    bool use_gum = false;
    bool fb = forced;
    bool is_live = true;
    float invT = 1.f;
    uint64_t base = 0ull;
    if (in_d) {
      const int live_R = in_d->rows;
      if (b < live_R) {
        const ::model::ops::StepSamp sp = in_d->samp[min(max(in_d->sess[b], 0), ::model::ops::kMaxSess - 1)];
        const float T = sp.temperature;
        const bool greedy = !(T > 0.f);
        const int top_k = sp.top_k > 0 ? (sp.top_k & (::model::ops::kSampMaximal - 1)) : 0;
        const bool is_max = sp.top_k > 0 && (sp.top_k & ::model::ops::kSampMaximal) != 0;
        const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f || is_max);
        const int n_top = min(max(sp.n_top, 0), ::model::ops::kTopLogprobs);
        if (trunc || n_top > 0 || (!greedy && !sampled) || (relax_ok && in_d->spec == ::model::ops::kSpecVerify)) {
          fb = true;
        } else if (!greedy) {
          use_gum = true;
          invT = 1.f / T;
          base = ::model::ops::mix64(sp.seed) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(in_d->pos[b])) * 0x9E3779B97F4A7C15ull);
        }
      } else {
        is_live = false;
      }
    }
    const float xn_s = xn[b] * invT * 1.0005f;
    const float xd_s = xd[b] * invT * 1.0005f;
    const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
    if (!(xn_s < INFINITY) || !(xd_s < INFINITY) || !(invT < INFINITY) || !(eps < INFINITY)) fb = true;
    CertWideRow rm;
    rm.xn = xn_s;
    rm.xd = xd_s;
    rm.invT = invT;
    rm.eps = eps;
    rm.base = base;
    rm.flags = (use_gum ? 1u : 0u) | (fb ? 2u : 0u);
    rm.pad = 0u;
    wrow[b] = rm;
    if (is_live) {
      ++my_live;
      if (fb) ++my_fb;
      if (use_gum) ++my_gum;
    }
  }
  if (my_live) atomicAdd(&s_live_cnt, my_live);
  if (my_fb) atomicAdd(&s_fb_cnt, my_fb);
  if (my_gum) atomicAdd(&s_gum_cnt, my_gum);
  __syncthreads();

  const bool all_fb = (s_live_cnt > 0u && s_fb_cnt == s_live_cnt) || forced;
  const bool skip_coarse = allow_skip && (all_fb || R >= 256 || (R > 64 && (s_fb_cnt > 0u || s_gum_cnt >= 16u)));
  const uint64_t fill_val = skip_coarse ? ~0ull : 0ull;
  for (int i = t; i < kWideTiles8; i += blockDim.x) mask2d[i] = fill_val;
  if (skip_coarse) {
    for (int i = t; i < kWideTiles64; i += blockDim.x) g64_mask[i] = ~0ull;
  }
  if (t == 0) {
    meta->n_active = skip_coarse ? static_cast<uint32_t>(kWideTiles8) : 0u;
    meta->tot_tg = 0u;
    meta->dense_mode = skip_coarse ? 1u : 0u;
    meta->skip_coarse = skip_coarse ? 1u : 0u;
  }
}

// Wave 4B: Unified 1-term & 2-term FP8xFP8 coarse LM-head GEMM with instant skip_coarse exit.
template <int BM, int BN, int WM, int WN, int STAGES, bool TWO_TERM>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32, 2)
    k_gemm_fp8_cert_coarse_w4b(const uint8_t* __restrict__ xq0, const uint8_t* __restrict__ xs0,
                               const uint8_t* __restrict__ xq1, const uint8_t* __restrict__ xs1, int M,
                               const uint8_t* __restrict__ W8, const uint8_t* __restrict__ S8, int N, int K,
                               int vocab0, const float* __restrict__ Bw, const float* __restrict__ Bw8,
                               const CertWideRow* __restrict__ row_meta, const CertWorkMeta* __restrict__ meta,
                               uint64_t* __restrict__ cand64, float* __restrict__ htile, float* __restrict__ clog_out) {
  if (meta->skip_coarse != 0u) return;
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = (TWO_TERM ? 2 * SA : SA) + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  extern __shared__ __align__(128) uint8_t smem_c4[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int KT = K / 64, KB = K / 32;
  const int m0 = static_cast<int>(blockIdx.x) * BM;
  const int n_base = static_cast<int>(blockIdx.y) * BN;

  const uint8_t *a0src[ACH], *a1src[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    const size_t off = static_cast<size_t>(aok[j] ? row : 0) * K + 16 * c;
    a0src[j] = xq0 + off;
    if constexpr (TWO_TERM) a1src[j] = xq1 + off;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n_base + r;
    bsrc[j] = W8 + static_cast<size_t>(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = (TWO_TERM ? 2 * SA : SA) + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint16_t *sfa0_p[MI], *sfa1_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa0_p[mi] = reinterpret_cast<const uint16_t*>(xs0 + static_cast<size_t>(row) * KB);
    if constexpr (TWO_TERM) sfa1_p[mi] = reinterpret_cast<const uint16_t*>(xs1 + static_cast<size_t>(row) * KB);
  }
  constexpr int NSFB = (NI + 3) / 4;
  const uint16_t* sfb_p[NSFB];
#pragma unroll
  for (int s = 0; s < NSFB; ++s) {
    const int n = n_base + wn * WN + s * 32;
    sfb_p[s] = reinterpret_cast<const uint16_t*>(S8 + static_cast<size_t>(n >> 5) * KB);
  }
  uint32_t sfa0_n[MI], sfa1_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      sfa0_n[mi] = __ldg(sfa0_p[mi] + kt);
      if constexpr (TWO_TERM) sfa1_n[mi] = __ldg(sfa1_p[mi] + kt);
    }
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb_n[s] = __ldg(sfb_p[s] + kt);
  };
  const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_c4));
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) {
      detail::w38_cp_async16_pred(s0 + adst[j], a0src[j] + kt * 64, aok[j]);
      if constexpr (TWO_TERM) detail::w38_cp_async16_pred(s0 + SA + adst[j], a1src[j] + kt * 64, aok[j]);
    }
#pragma unroll
    for (int j = 0; j < BCH; ++j) detail::w38_cp_async16_pred(s0 + bdst[j], bsrc[j] + static_cast<size_t>(kt) * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    detail::w38_cp_async_commit();
  }
  load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa0[MI], sfa1[MI], sfb[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      sfa0[mi] = sfa0_n[mi];
      if constexpr (TWO_TERM) sfa1[mi] = sfa1_n[mi];
    }
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb[s] = sfb_n[s];
    if (kt + 1 < KT) load_sf(kt + 1);
    detail::w38_cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      detail::w38_cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG;
    const uint32_t sa1 = sa0 + SA;
    const uint32_t sb0 = TWO_TERM ? (sa1 + SA) : (sa0 + SA);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t bfr[NI][2];
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        detail::w38_ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1],
                          bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);
      }
      uint32_t af[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        detail::w38_ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          if (kb == 0)
            detail::w38_mma_e4m3_e4m3_b<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0],
                                           bfr[ni][1], sfa0[mi], sfb[ni >> 2]);
          else
            detail::w38_mma_e4m3_e4m3_b<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0],
                                           bfr[ni][1], sfa0[mi], sfb[ni >> 2]);
        }
      if constexpr (TWO_TERM) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
          detail::w38_ldsm4(sa1 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            if (kb == 0)
              detail::w38_mma_e4m3_e4m3_b<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0],
                                             bfr[ni][1], sfa1[mi], sfb[ni >> 2]);
            else
              detail::w38_mma_e4m3_e4m3_b<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0],
                                             bfr[ni][1], sfa1[mi], sfb[ni >> 2]);
          }
      }
    }
  }
  detail::w38_cp_async_wait<0>();

  const int n_tiles_tot = N >> 3;
  const int nt_base = (n_base + wn * WN) >> 3;
  const uint32_t qmask = 0xFu << (4 * g);
  float2 bw_v[NI], b8_v[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
    bw_v[ni] = __ldg(reinterpret_cast<const float2*>(Bw + v0));
    b8_v[ni] = __ldg(reinterpret_cast<const float2*>(Bw8 + v0));
  }
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = m0 + wm * WM + mi * 16 + g + 8 * h;
      if (r < M) {
        const CertWideRow rm = row_meta[r];
        const bool skip_fb = (rm.flags & 2u) != 0u;
        const bool use_gum = (rm.flags & 1u) != 0u;
        if (clog_out) {
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const float c0 = (h == 0) ? acc[mi][ni][0] : acc[mi][ni][2];
            const float c1 = (h == 0) ? acc[mi][ni][1] : acc[mi][ni][3];
            const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
            *reinterpret_cast<float2*>(clog_out + static_cast<size_t>(r) * N + v0) = make_float2(c0, c1);
          }
        }
        if (!skip_fb) {
          float best_lo = -INFINITY;
          int best_id = 0x7fffffff;
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const float c0 = (h == 0) ? acc[mi][ni][0] : acc[mi][ni][2];
            const float c1 = (h == 0) ? acc[mi][ni][1] : acc[mi][ni][3];
            const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
            float s0 = c0, s1 = c1;
            if (use_gum) {
              s0 = c0 * rm.invT +
                   ::model::ops::gumbel_noise(::model::ops::mix64(rm.base + static_cast<uint64_t>(vocab0 + v0) * 0xD1B54A32D192ED03ull));
              s1 = c1 * rm.invT +
                   ::model::ops::gumbel_noise(::model::ops::mix64(rm.base + static_cast<uint64_t>(vocab0 + v0 + 1) * 0xD1B54A32D192ED03ull));
            }
            const float e0 = fmaf(rm.xn, bw_v[ni].x, rm.xd * b8_v[ni].x);
            const float e1 = fmaf(rm.xn, bw_v[ni].y, rm.xd * b8_v[ni].y);
            const float lo0 = s0 - e0, lo1 = s1 - e1;
            if (lo0 > best_lo || (lo0 == best_lo && vocab0 + v0 < best_id)) best_lo = lo0, best_id = vocab0 + v0;
            if (lo1 > best_lo || (lo1 == best_lo && vocab0 + v0 + 1 < best_id)) best_lo = lo1, best_id = vocab0 + v0 + 1;
            float hi_t = fmaxf(s0 + e0 + rm.eps, s1 + e1 + rm.eps);
            hi_t = fmaxf(hi_t, __shfl_xor_sync(qmask, hi_t, 1));
            hi_t = fmaxf(hi_t, __shfl_xor_sync(qmask, hi_t, 2));
            if (t == 0) htile[static_cast<size_t>(r) * n_tiles_tot + nt_base + ni] = hi_t;
          }
#pragma unroll
          for (int o = 1; o <= 2; o <<= 1) {
            const float ov = __shfl_xor_sync(qmask, best_lo, o);
            const int oi = __shfl_xor_sync(qmask, best_id, o);
            if (ov > best_lo || (ov == best_lo && oi < best_id)) best_lo = ov, best_id = oi;
          }
          if (t == 0) {
            const float vc = best_lo - rm.eps;
            if (vc > -INFINITY && !isnan(vc)) {
              const uint64_t key = detail::w38_pack_argmax(vc, best_id);
              if (key > *reinterpret_cast<const volatile uint64_t*>(cand64 + r))
                atomicMax(reinterpret_cast<unsigned long long*>(cand64 + r), static_cast<unsigned long long>(key));
            }
          }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(512)
    k_cert_wide_unpack(const uint64_t* __restrict__ cand64, comm::ArgMax* __restrict__ cand, int R_even) {
  for (int b = threadIdx.x; b < R_even; b += blockDim.x) cand[b] = detail::w38_unpack_argmax(cand64[b]);
}

// 2D-mask + coalesced float4(-INFINITY) dead-tile writer for WIDE_CERT: G * 4 CTAs.
__global__ void __launch_bounds__(256)
    k_cert_mask_wide(const float* __restrict__ htile, const comm::ArgMax* __restrict__ gcand,
                     const CertWideRow* __restrict__ wrow, const CertWorkMeta* __restrict__ meta, int R,
                     float* __restrict__ logits, uint64_t* __restrict__ mask2d) {
  if (meta->skip_coarse != 0u) return;
  const int q = blockIdx.x >> 2;
  const int sub = blockIdx.x & 3;
  const int r0 = q * 16;
  if (r0 >= R) return;
  const int nr = min(16, R - r0);

  __shared__ float s_T[16];
  __shared__ uint32_t s_group_fb;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) s_group_fb = 0u;
  __syncthreads();
  if (tid < nr) {
    const float Tv = gcand[r0 + tid].v;
    s_T[tid] = Tv;
    const bool fb = ((wrow[r0 + tid].flags & 2u) != 0u) || !(fabsf(Tv) < INFINITY);
    if (fb) atomicOr(&s_group_fb, 1u);
  }
  __syncthreads();

  const bool group_fb = s_group_fb != 0u;
  const uint64_t qbit = 1ull << q;
  const int t_start = (kWideTiles8 * sub) / 4;
  const int t_end = (kWideTiles8 * (sub + 1)) / 4;
  const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

  for (int tb = t_start + warp * 16; tb < t_end; tb += 8 * 16) {
    const int n_rem = min(16, t_end - tb);
    bool alive = false;
    if (lane < n_rem) {
      const int ti = tb + lane;
      if (group_fb) {
        alive = true;
      } else {
        for (int dr = 0; dr < nr; ++dr) {
          if (!(htile[static_cast<size_t>(r0 + dr) * kWideTiles8 + ti] < s_T[dr])) {
            alive = true;
            break;
          }
        }
      }
      if (alive) atomicOr(reinterpret_cast<unsigned long long*>(mask2d + ti), static_cast<unsigned long long>(qbit));
    }
    const uint32_t amask = __ballot_sync(0xffffffffu, alive);
    if (amask != 0xFFFFu) {
      const int t_off = lane >> 1;
      if (t_off < n_rem && ((amask >> t_off) & 1u) == 0u) {
        const int col = 8 * tb + 4 * lane;
        for (int dr = 0; dr < nr; ++dr) {
          *reinterpret_cast<float4*>(logits + static_cast<size_t>(r0 + dr) * kWideVocabPart + col) = neg_inf4;
        }
      }
    }
  }
}

// 1-CTA compact active-tile list + 64-vocab super-tile mask + adaptive sparse/dense64 selector.
__global__ void __launch_bounds__(512)
    k_cert_compact_wide(const uint64_t* __restrict__ mask2d, int M, int* __restrict__ active_tiles,
                        uint64_t* __restrict__ g64_mask, CertWorkMeta* __restrict__ meta) {
  if (meta->skip_coarse != 0u) return;
  const int tid = threadIdx.x;
  __shared__ uint32_t s_cnt, s_tg;
  if (tid == 0) {
    s_cnt = 0u;
    s_tg = 0u;
  }
  __syncthreads();
  uint32_t my_tg = 0u;
  for (int b = tid; b < kWideTiles64; b += 512) {
    uint64_t om = 0ull;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ti = b * 8 + j;
      const uint64_t m = mask2d[ti];
      if (m != 0ull) {
        om |= m;
        my_tg += static_cast<uint32_t>(__popcll(m));
        const uint32_t idx = atomicAdd(&s_cnt, 1u);
        active_tiles[idx] = ti;
      }
    }
    g64_mask[b] = om;
  }
  if (my_tg) atomicAdd(&s_tg, my_tg);
  __syncthreads();
  if (tid == 0) {
    meta->n_active = s_cnt;
    meta->tot_tg = s_tg;
    const uint32_t dense_thresh = 5000u + 25u * static_cast<uint32_t>(M);
    meta->dense_mode = (M >= 64 && s_tg > dense_thresh) ? 1u : 0u;
  }
}

// Wave 4B: Compact active-tile sparse BF16X GEMM (grid=192 strided, BG=8 groups/pass, 0 STACK / 0 LOCAL).
__global__ void __launch_bounds__(256, 2)
    k_cert_bf16x_sparse(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W, int N, int K,
                        const uint64_t* __restrict__ mask2d, const int* __restrict__ active_tiles,
                        const CertWorkMeta* __restrict__ meta, float* __restrict__ yf) {
  if (meta->dense_mode != 0u) return;
  const uint32_t n_active = meta->n_active;
  if (blockIdx.x >= n_active) return;

  constexpr int BG = 8;
  __shared__ float red[8][4][16][8];
  __shared__ int s_qg[BG];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int P = K / 32;
  const size_t T = static_cast<size_t>(N / 8) * P;
  const int p0 = (warp * P) >> 3, p1 = ((warp + 1) * P) >> 3;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + detail::w38_bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint64_t pol_ef = detail::w38_l2_policy_ef();
  const uint64_t pol_norm = detail::w38_l2_policy_norm();

  for (uint32_t idx = blockIdx.x; idx < n_active; idx += gridDim.x) {
    const int ti = active_tiles[idx];
    uint64_t m = mask2d[ti];
    const int n0 = ti * 8;
    const uint8_t* wrow = W + static_cast<size_t>(ti) * P * 256 + 8 * lane;
    const uint8_t* srow = W + T * 256 + static_cast<size_t>(ti) * P * 128 + 4 * lane;
    const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + static_cast<size_t>(ti) * P;

    auto load_w = [&](int p, uint32_t& h_out, uint64_t pol) -> uint4 {
      const uint32_t h = __ldg(hrow + p);
      h_out = h;
      return detail::w38_ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + static_cast<uint64_t>(h) * 512),
                                   wrow + static_cast<size_t>(p) * 256, srow + static_cast<size_t>(p) * 128, pol);
    };

    while (m != 0ull) {
      int qg[BG];
      int nb = 0;
#pragma unroll
      for (int bi = 0; bi < BG; ++bi) {
        if (m != 0ull) {
          const int q = __ffsll(static_cast<long long>(m)) - 1;
          m &= m - 1ull;
          qg[bi] = q;
          if (tid == 0) s_qg[bi] = q;
          ++nb;
        } else {
          qg[bi] = 0;
        }
      }
      const uint64_t pol = (m == 0ull) ? pol_ef : pol_norm;
      float c[BG][4];
#pragma unroll
      for (int bi = 0; bi < BG; ++bi) c[bi][0] = c[bi][1] = c[bi][2] = c[bi][3] = 0.f;

      uint32_t h_cur = 0;
      uint4 b_cur = load_w(p0, h_cur, pol);
      if (nb == 1) {
        const int gr0 = qg[0] * 16 + g, gr1 = gr0 + 8;
        const bool ok0 = gr0 < M, ok1 = gr1 < M;
        const __nv_bfloat16* x0 = x + static_cast<size_t>(ok0 ? gr0 : 0) * K + 8 * t;
        const __nv_bfloat16* x1 = x + static_cast<size_t>(ok1 ? gr1 : 0) * K + 8 * t;
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = (static_cast<int>(h_cur) >= 0) ? detail::w38_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt;
          h_cur = h_nxt;
          const uint4 a = ok0 ? __ldg(reinterpret_cast<const uint4*>(x0 + p * 32)) : make_uint4(0, 0, 0, 0);
          const uint4 a2 = ok1 ? __ldg(reinterpret_cast<const uint4*>(x1 + p * 32)) : make_uint4(0, 0, 0, 0);
          detail::w38_mma_bf16(c[0], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
          detail::w38_mma_bf16(c[0], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
        }
      } else if (nb <= 4) {
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = (static_cast<int>(h_cur) >= 0) ? detail::w38_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt;
          h_cur = h_nxt;
#pragma unroll
          for (int bi = 0; bi < 4; ++bi) {
            if (bi < nb) {
              const int gr0 = qg[bi] * 16 + g, gr1 = gr0 + 8;
              const uint4 a = gr0 < M ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr0) * K + p * 32 + 8 * t))
                                      : make_uint4(0, 0, 0, 0);
              const uint4 a2 = gr1 < M ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr1) * K + p * 32 + 8 * t))
                                       : make_uint4(0, 0, 0, 0);
              detail::w38_mma_bf16(c[bi], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
              detail::w38_mma_bf16(c[bi], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
            }
          }
        }
      } else {
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = (static_cast<int>(h_cur) >= 0) ? detail::w38_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt;
          h_cur = h_nxt;
#pragma unroll
          for (int bi = 0; bi < BG; ++bi) {
            if (bi < nb) {
              const int gr0 = qg[bi] * 16 + g, gr1 = gr0 + 8;
              const uint4 a = gr0 < M ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr0) * K + p * 32 + 8 * t))
                                      : make_uint4(0, 0, 0, 0);
              const uint4 a2 = gr1 < M ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr1) * K + p * 32 + 8 * t))
                                       : make_uint4(0, 0, 0, 0);
              detail::w38_mma_bf16(c[bi], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
              detail::w38_mma_bf16(c[bi], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
            }
          }
        }
      }
      for (int base = 0; base < nb; base += 4) {
        const int cnt = (nb - base < 4) ? (nb - base) : 4;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int bi = base + sub;
          if (bi < nb) {
            float c0, c1, c2, c3;
            switch (bi) {
              case 0: c0 = c[0][0]; c1 = c[0][1]; c2 = c[0][2]; c3 = c[0][3]; break;
              case 1: c0 = c[1][0]; c1 = c[1][1]; c2 = c[1][2]; c3 = c[1][3]; break;
              case 2: c0 = c[2][0]; c1 = c[2][1]; c2 = c[2][2]; c3 = c[2][3]; break;
              case 3: c0 = c[3][0]; c1 = c[3][1]; c2 = c[3][2]; c3 = c[3][3]; break;
              case 4: c0 = c[4][0]; c1 = c[4][1]; c2 = c[4][2]; c3 = c[4][3]; break;
              case 5: c0 = c[5][0]; c1 = c[5][1]; c2 = c[5][2]; c3 = c[5][3]; break;
              case 6: c0 = c[6][0]; c1 = c[6][1]; c2 = c[6][2]; c3 = c[6][3]; break;
              default: c0 = c[7][0]; c1 = c[7][1]; c2 = c[7][2]; c3 = c[7][3]; break;
            }
            red[warp][sub][g][2 * t] = c0;
            red[warp][sub][g][2 * t + 1] = c1;
            red[warp][sub][g + 8][2 * t] = c2;
            red[warp][sub][g + 8][2 * t + 1] = c3;
          }
        }
        __syncthreads();
        for (int j = tid; j < cnt * 128; j += 256) {
          const int sub = j >> 7, r = (j >> 3) & 15, col = j & 7;
          const int gr = s_qg[base + sub] * 16 + r;
          if (gr < M) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += red[w][sub][r][col];
            yf[static_cast<size_t>(gr) * N + n0 + col] = sum;
          }
        }
        __syncthreads();
      }
    }
  }
}

// Wave 4B: 2D-Tiled High-Occupancy (BM=128, BN=64, 4-slot sA + 2-slot sB = 40 KB) BF16X GEMM.
// Exact ascending K mma_bf16 order -> 0-ULP bit-identical to gemm_bf16x_head!
__global__ void __launch_bounds__(256, 2)
    k_cert_bf16x_dense64(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W, int N, int K,
                         const uint64_t* __restrict__ mask2d, const uint64_t* __restrict__ g64_mask,
                         const CertWorkMeta* __restrict__ meta, float* __restrict__ yf) {
  if (meta && meta->dense_mode == 0u) return;
  const int mb = static_cast<int>(blockIdx.x), nb = static_cast<int>(blockIdx.y);
  const int m0 = mb * 128, n_base = nb * 64;
  if (g64_mask) {
    const uint64_t om = (g64_mask[nb] >> (mb * 8)) & 0xFFull;
    if (om == 0ull) return;
  }

  __shared__ __align__(16) __nv_bfloat16 sA[4][128][32];
  __shared__ __align__(16) uint4 sB[2][64][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp & 3, wn = warp >> 2;
  const int P = K / 32;
  const size_t T = static_cast<size_t>(N / 8) * P;
  const int ti_load = nb * 8 + warp;
  const uint8_t* wrow = W + static_cast<size_t>(ti_load) * P * 256 + 8 * lane;
  const uint8_t* srow = W + T * 256 + static_cast<size_t>(ti_load) * P * 128 + 4 * lane;
  const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + static_cast<size_t>(ti_load) * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + detail::w38_bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const bool last_mb = (mb + 1 == static_cast<int>(gridDim.x));
  const uint64_t pol_ef = detail::w38_l2_policy_ef();

  auto load_w = [&](int p, uint32_t& h_out) -> uint4 {
    const uint32_t h = __ldg(hrow + p);
    h_out = h;
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(rawq + static_cast<uint64_t>(h) * 512);
    const uint8_t* sp = wrow + static_cast<size_t>(p) * 256;
    const uint8_t* ep = srow + static_cast<size_t>(p) * 128;
    return last_mb ? detail::w38_ldg_bf16x(h, rp, sp, ep, pol_ef) : detail::w38_ldg_bf16x_norm(h, rp, sp, ep);
  };

  auto stage_a = [&](int sl, int p) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + j * 256, sr = i >> 2, sc = (i & 3) * 8, gr = m0 + sr;
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[sl][sr][sc]));
      detail::w38_cp_async16_pred(dst, x + static_cast<size_t>(gr < M ? gr : 0) * K + p * 32 + sc, gr < M);
    }
    detail::w38_cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  stage_a(0, 0);
  if (P > 1) stage_a(1, 1);
  uint32_t h_cur = 0;
  uint4 b_cur = load_w(0, h_cur);

  int aslot = 0, bslot = 0;
  for (int p = 0; p < P; ++p) {
    uint32_t h_nxt = 0;
    uint4 b_nxt = (p + 1 < P) ? load_w(p + 1, h_nxt) : make_uint4(0, 0, 0, 0);
    const uint4 wv = (static_cast<int>(h_cur) >= 0) ? detail::w38_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
    b_cur = b_nxt;
    h_cur = h_nxt;
    sB[bslot][warp * 8 + g][t] = wv;

    if (p + 2 < P) {
      stage_a((aslot + 2) & 3, p + 2);
      detail::w38_cp_async_wait<2>();
    } else if (p + 1 < P) {
      detail::w38_cp_async_wait<1>();
    } else {
      detail::w38_cp_async_wait<0>();
    }
    __syncthreads();

    uint4 bv[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) bv[ni] = sB[bslot][wn * 32 + ni * 8 + g][t];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[aslot][wm * 32 + mi * 16 + g][8 * t]);
      const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[aslot][wm * 32 + mi * 16 + g + 8][8 * t]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        detail::w38_mma_bf16(acc[mi][ni], a0.x, a1.x, a0.y, a1.y, bv[ni].x, bv[ni].y);
        detail::w38_mma_bf16(acc[mi][ni], a0.z, a1.z, a0.w, a1.w, bv[ni].z, bv[ni].w);
      }
    }
    aslot = (aslot + 1) & 3;
    bslot ^= 1;
  }

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int ti = nb * 8 + wn * 4 + ni;
    const uint64_t tm = mask2d ? mask2d[ti] : ~0ull;
    const int col = n_base + wn * 32 + ni * 8 + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int q = mb * 8 + wm * 2 + mi;
      if ((tm >> q) & 1ull) {
        const int r0 = m0 + wm * 32 + mi * 16 + g;
        if (r0 < M) *reinterpret_cast<float2*>(yf + static_cast<size_t>(r0) * N + col) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        const int r1 = r0 + 8;
        if (r1 < M) *reinterpret_cast<float2*>(yf + static_cast<size_t>(r1) * N + col) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

__global__ void __launch_bounds__(1024)
    k_cert_check_wide(const float* __restrict__ logits, const float* __restrict__ l2, int R, uint32_t* __restrict__ stats,
                      const comm::ArgMax* __restrict__ g, const ::model::ops::StepIn* __restrict__ in_d, int vocab0, bool sampled) {
  __shared__ float sv[1024], sw[1024];
  __shared__ int si[1024], sj[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b >= R) return;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0ull;
  if (sampled && in_d && b < in_d->rows) {
    const ::model::ops::StepSamp sp = in_d->samp[min(max(in_d->sess[b], 0), ::model::ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ::model::ops::mix64(sp.seed) ^
             (static_cast<uint64_t>(static_cast<uint32_t>(in_d->pos[b])) * 0x9E3779B97F4A7C15ull);
    }
  }
  const float* a = logits + static_cast<size_t>(b) * kWideVocabPart;
  const float* e = l2 + static_cast<size_t>(b) * kWideVocabPart;
  float m1 = -INFINITY, m2 = -INFINITY;
  int i1 = INT_MAX, i2 = INT_MAX;
  for (int i = t; i < kWideVocabPart; i += 1024) {
    const float gn =
        use_gum ? ::model::ops::gumbel_noise(::model::ops::mix64(base + static_cast<uint64_t>(vocab0 + i) * 0xD1B54A32D192ED03ull)) : 0.f;
    const float v1 = use_gum ? (a[i] > -INFINITY ? a[i] * invT + gn : -INFINITY) : a[i];
    const float v2 = use_gum ? (e[i] * invT + gn) : e[i];
    if (v1 > m1) m1 = v1, i1 = i;
    if (v2 > m2) m2 = v2, i2 = i;
  }
  sv[t] = m1, si[t] = i1, sw[t] = m2, sj[t] = i2;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i) {
      if (sv[i] > m1 || (sv[i] == m1 && si[i] < i1)) m1 = sv[i], i1 = si[i];
      if (sw[i] > m2 || (sw[i] == m2 && sj[i] < i2)) m2 = sw[i], i2 = sj[i];
    }
    atomicAdd(stats + 1, 1u);
    const bool same = (i1 == i2) && (fabsf(m1 - m2) <= 1e-2f);
    if (same) atomicAdd(stats + 7, 1u);
    else if (!(m2 < g[b].v)) atomicAdd(stats + 2, 1u);
  }
}

template <typename T>
inline T* w38_dalloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return static_cast<T*>(p);
}

inline void init_wide_cert(int rank, int vocab_part, int dim, const double* h_acc3, bool check_on) {
  if (!wide_cert_enabled()) return;
  if (vocab_part != kWideVocabPart || dim != 5120) return;
  WideCertState& wc = wide_cert_state();
  if (wc.on) return;
  wc.vocab_part = vocab_part;
  wc.use_2t = wide_cert_2t();
  std::vector<float> Bw8(vocab_part);
  for (int v = 0; v < vocab_part; ++v) {
    const double b8 = 1.001 * (1.0 + static_cast<double>(dim) * 0x1p-21) * std::sqrt(h_acc3[3 * v + 2]);
    Bw8[v] = std::nextafter(static_cast<float>(b8), INFINITY);
  }
  wc.Bw8 = w38_dalloc<float>(vocab_part);
  CUDA_CHECK(cudaMemcpy(wc.Bw8, Bw8.data(), static_cast<size_t>(vocab_part) * sizeof(float), cudaMemcpyHostToDevice));
  wc.xn = w38_dalloc<float>(kWideMaxRows);
  wc.xd = w38_dalloc<float>(kWideMaxRows);
  if (wc.use_2t) {
    wc.yq1 = w38_dalloc<uint8_t>(static_cast<size_t>(kWideMaxRows) * dim);
    wc.ys1 = w38_dalloc<uint8_t>(static_cast<size_t>(kWideMaxRows) * (dim / 32));
  }
  wc.wrow = w38_dalloc<CertWideRow>(kWideMaxRows);
  wc.cand64 = w38_dalloc<uint64_t>(kWideMaxRows);
  wc.cand = w38_dalloc<comm::ArgMax>(kWideMaxRows);
  wc.gcand = w38_dalloc<comm::ArgMax>(kWideMaxRows);
  wc.htile = w38_dalloc<float>(static_cast<size_t>(kWideMaxRows) * kWideTiles8);
  wc.mask2d = w38_dalloc<uint64_t>(kWideTiles8);
  wc.active_tiles = w38_dalloc<int>(kWideTiles8);
  wc.g64_mask = w38_dalloc<uint64_t>(kWideTiles64);
  wc.meta = w38_dalloc<CertWorkMeta>(1);
  if (check_on) wc.logits2 = w38_dalloc<float>(static_cast<size_t>(kWideMaxRows) * vocab_part);
  wc.on = true;
  if (rank == 0) {
    std::fprintf(stderr,
                 "w38: DSGB10_WIDE_CERT=1 (Wave 4B 2D-masked certified wide LM head for R=65..%d, "
                 "2-term FP8=%d, adaptive sparse/dense64, 0-ULP)\n",
                 kWideMaxRows, static_cast<int>(wc.use_2t));
  }
}

inline void launch_cert_head_wide(const __nv_bfloat16* yraw, const __nv_bfloat16* norm_w, float norm_eps,
                                  __nv_bfloat16* hfin, uint8_t* yq, uint8_t* ys, int R, int vocab0,
                                  const uint8_t* head, const uint8_t* h8, const uint8_t* h8s, const float* Bw,
                                  const comm::DevChannel& ch, const ::model::ops::StepIn* in_d, bool sampled, bool relax_ok,
                                  int force, float bscale, bool check_on, uint32_t* stats, float* logits,
                                  cudaStream_t st) {
  WideCertState& wc = wide_cert_state();
  ::model::ops::g_head_part_ctas = 0;

  // Wave 4B fast path: at R >= 256 (95-100% tile union), direct 128x64x32 dense64 BF16X GEMM dominates
  // coarse + RoCE + sparse while preserving 0-ULP bit-exactness vs gemm_bf16x_head!
  if (R >= 256 && !check_on) {
    dsk::rmsnorm(yraw, norm_w, R, 5120, norm_eps, hfin, nullptr, nullptr, st, 0);
    k_cert_bf16x_dense64<<<dim3((R + 127) / 128, kWideVocabPart / 64), 256, 0, st>>>(
        hfin, R, head, kWideVocabPart, 5120, nullptr, nullptr, nullptr, logits);
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int R_even = (R + 1) & ~1;
  const int G = (R + 15) / 16;
  const bool use_2t = wc.use_2t && wc.yq1 && wc.ys1;
  if (use_2t) {
    k_rmsnorm_5120_cert_fp8_2t<<<dim3(R), dim3(320), 0, st>>>(
        yraw, norm_w, R, norm_eps, bscale, hfin, yq, ys, wc.yq1, wc.ys1, wc.xn, wc.xd);
  } else {
    k_rmsnorm_5120_cert_fp8_1t<<<dim3(R), dim3(320), 0, st>>>(
        yraw, norm_w, R, norm_eps, bscale, hfin, yq, ys, wc.xn, wc.xd);
  }
  CUDA_CHECK(cudaGetLastError());

  const bool allow_skip = !check_on;
  k_cert_wide_init<<<1, 512, 0, st>>>(wc.xn, wc.xd, R, R_even, in_d, sampled, relax_ok, force, allow_skip,
                                      wc.wrow, wc.cand64, wc.mask2d, wc.g64_mask, wc.meta, stats);
  CUDA_CHECK(cudaGetLastError());

  if (use_2t) {
    if (R <= 64) {
      constexpr int BM = 64, BN = 64, WM = 32, WN = 32, STG = 3;
      k_gemm_fp8_cert_coarse_w4b<BM, BN, WM, WN, STG, true>
          <<<dim3((R + BM - 1) / BM, kWideVocabPart / BN), (BM / WM) * (BN / WN) * 32, STG * (2 * BM + BN) * 64, st>>>(
              yq, ys, wc.yq1, wc.ys1, R, h8, h8s, kWideVocabPart, 5120, vocab0, Bw, wc.Bw8, wc.wrow, wc.meta,
              wc.cand64, wc.htile, nullptr);
    } else {
      constexpr int BM = 128, BN = 64, WM = 32, WN = 32, STG = 2;
      k_gemm_fp8_cert_coarse_w4b<BM, BN, WM, WN, STG, true>
          <<<dim3((R + BM - 1) / BM, kWideVocabPart / BN), (BM / WM) * (BN / WN) * 32, STG * (2 * BM + BN) * 64, st>>>(
              yq, ys, wc.yq1, wc.ys1, R, h8, h8s, kWideVocabPart, 5120, vocab0, Bw, wc.Bw8, wc.wrow, wc.meta,
              wc.cand64, wc.htile, nullptr);
    }
  } else {
    constexpr int BM = 128, BN = 64, WM = 32, WN = 32, STG = 3;
    k_gemm_fp8_cert_coarse_w4b<BM, BN, WM, WN, STG, false>
        <<<dim3((R + BM - 1) / BM, kWideVocabPart / BN), (BM / WM) * (BN / WN) * 32, STG * (BM + BN) * 64, st>>>(
            yq, ys, nullptr, nullptr, R, h8, h8s, kWideVocabPart, 5120, vocab0, Bw, wc.Bw8, wc.wrow, wc.meta,
            wc.cand64, wc.htile, nullptr);
  }
  CUDA_CHECK(cudaGetLastError());

  k_cert_wide_unpack<<<1, 512, 0, st>>>(wc.cand64, wc.cand, R_even);
  CUDA_CHECK(cudaGetLastError());
  comm::argmax_rows(ch, wc.cand, wc.gcand, R_even, st);

  k_cert_mask_wide<<<dim3(G * 4), dim3(256), 0, st>>>(wc.htile, wc.gcand, wc.wrow, wc.meta, R, logits, wc.mask2d);
  k_cert_compact_wide<<<1, 512, 0, st>>>(wc.mask2d, R, wc.active_tiles, wc.g64_mask, wc.meta);
  k_cert_bf16x_sparse<<<192, 256, 0, st>>>(hfin, R, head, kWideVocabPart, 5120, wc.mask2d, wc.active_tiles, wc.meta,
                                           logits);
  k_cert_bf16x_dense64<<<dim3((R + 127) / 128, kWideVocabPart / 64), 256, 0, st>>>(
      hfin, R, head, kWideVocabPart, 5120, wc.mask2d, wc.g64_mask, wc.meta, logits);
  CUDA_CHECK(cudaGetLastError());

  if (check_on && wc.logits2) {
    dsk::gemm_bf16x_head(yraw, norm_w, norm_eps, R, head, kWideVocabPart, 5120, wc.logits2, hfin, st);
    k_cert_check_wide<<<dim3(R), dim3(1024), 0, st>>>(logits, wc.logits2, R, stats, wc.gcand, in_d, vocab0, sampled);
    CUDA_CHECK(cudaGetLastError());
  }
}

#endif  // W38_C32_INCLUDE_MODEL_HEAD

}  // namespace w38
}  // namespace dsk
